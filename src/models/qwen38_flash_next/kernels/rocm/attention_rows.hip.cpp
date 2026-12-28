// Sparse prompt attention of Qwen4 and Flash-Next (16 and 24 query heads, 2 key
// / value heads of 256 values), with each row of the score matrix kept in the
// registers of one wave.
//
// WmmaCausalAttentionKernel (kernels.hip.cpp) moves every score, weight and
// scale through shared memory. Here a lane owns one row (a query under one
// head) from the score to the output, as in the prompt attention of the dense
// models (src/models/qwen/hip/kernels/attention_prompt_rows.hip):
//   scores[key][row]  = K x Q^T    (a lane holds the keys of its row)
//   output[dim][row] += V^T x P^T  (a lane holds the values of its row)
// Two waves share 16 rows, which belong to two queries: each scores 128 of the
// 256 dimensions, both read both halves, and each sums 128 dimensions of the
// output.
//
// A block serves eight neighbouring queries under one key / value head. It
// sweeps the union of their eight selections, about three times one selection
// on real text, so what it reads from the cache serves eight. What it
// multiplies serves two: the waves of 16 rows sit out the tiles that hold no
// block of theirs. For that the list is sorted by the pairs that need a block,
// but only inside each wave's part of the context: blocks of this kernel that
// run beside each other should read the same part of the cache at one time.
//
// The result is that of the older kernel, but not in the last bits: the blocks
// come in another order, and the weights of a row are taken relative to a score
// that moves rarely.
#include "src/models/qwen38_flash_next/kernels/rocm/attention_rows.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "src/core/amd/wmma.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v2h = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;
using v8u =
    __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;
using v4u =
    __attribute__((__vector_size__(4 * sizeof(std::uint32_t)))) std::uint32_t;

constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 256;
constexpr std::uint32_t kKvWidth = kKvHeads * kHeadDim;
constexpr std::uint32_t kRatio = 4;    // keys per selection block
constexpr std::uint32_t kQueries = 8;  // per block
constexpr std::uint32_t kPairs = kQueries / 2;
constexpr std::uint32_t kTiles = 8;  // dimension tiles per wave
// Waves that bring the cache rows of a tile to shared memory, and a block's
// waves for `kGqa` query heads per key / value head.
constexpr std::uint32_t kStageWaves = 8;
template<std::uint32_t kGqa>
constexpr std::uint32_t kWavesFor = 2 * (kQueries * kGqa / 16);
constexpr std::uint32_t kListCapacity = kQueries * 512 + 4;
// An entry of the list holds a block and, above it, which queries selected it.
constexpr std::uint32_t kMemberShift = 24;
constexpr std::uint32_t kBlockMask = (1U << kMemberShift) - 1U;

// A tile holds 16 keys (or dimensions) x 16 values of the summed axis: its
// first eight values and its last eight lie in two runs of 16 x 16 bytes, so
// neighbouring lanes of a fragment read hit different memory banks. The eight
// halves between tiles spread the stores of a cache row.
constexpr std::uint32_t kTileHalf = 128;
constexpr std::uint32_t kTile = 264;

__device__ __forceinline__ v16h LoadTileRow(const __half* p) {
  union {
    v16h f;
    v4u u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const v4u*>(p);
  cvt.u[1] = *reinterpret_cast<const v4u*>(p + kTileHalf);
  return cvt.f;
}

// The value of the same lane in the other half of the wave.
__device__ __forceinline__ std::uint32_t Peer(std::uint32_t x) {
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xfedcba98U, false,
                                      false);
}
__device__ __forceinline__ float Peer(float x) {
  return __builtin_bit_cast(float, Peer(__builtin_bit_cast(std::uint32_t, x)));
}

// Orders shared memory only: loads from global memory stay in flight.
__device__ __forceinline__ void SharedBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void KeepOrder() {
  __builtin_amdgcn_sched_barrier(0);
}

// The sets of pairs that can need a block, the fullest first.
constexpr std::uint32_t kClasses = (1U << kPairs) - 1U;
__device__ constexpr std::uint32_t PairClass(std::uint32_t slot) {
  constexpr std::uint32_t order[kClasses] = {15, 7,  11, 13, 14, 3, 5, 9,
                                             6,  10, 12, 1,  2,  4, 8};
  return order[slot];
}

}  // namespace

// External linkage, so that profiles show the kernel's name.
template<std::uint32_t kGqa>
__launch_bounds__(32 * kWavesFor<kGqa>, 2) __global__
    void SparseRowsAttention(const float* __restrict__ q,
                             const float* __restrict__ gate,
                             const __half* __restrict__ k_cache,
                             const __half* __restrict__ v_cache,
                             const std::uint32_t* __restrict__ mask,
                             std::uint32_t mask_words, float* __restrict__ out,
                             std::uint32_t start_pos, std::uint32_t n_tokens) {
  constexpr std::uint32_t kWidth = kGqa * kKvWidth;
  constexpr std::uint32_t kWaves = kWavesFor<kGqa>;
  constexpr std::uint32_t kThreads = 32 * kWaves;
  static_assert(kQueries * kGqa % 16 == 0 && kWaves >= kStageWaves);

  __shared__ __align__(16) __half k_lds[kHeadDim / 16 * kTile];
  __shared__ __align__(16) __half v_lds[kHeadDim / 16 * kTile];
  // A wave's scores in four runs of 16 rows x 4 keys.
  __shared__ __align__(16) float s_lds[kWaves][256];
  __shared__ __align__(16) std::uint32_t list[kListCapacity + 8];
  __shared__ __align__(16) std::uint32_t counts[kWaves];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const bool low = half_id == 0U;
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5U);
  const std::uint32_t row0 = wave / 2U * 16U;  // of the block's rows
  const std::uint32_t dim_tile0 = (wave & 1U) * kTiles;
  const std::uint32_t kv_head = blockIdx.x & 1U;

  const std::uint32_t query0 = (blockIdx.x >> 1U) * kQueries;
  const std::uint32_t local_query = (row0 + sub) / kGqa;
  const std::uint32_t query = query0 + local_query;
  const std::uint32_t head = kv_head * kGqa + (row0 + sub) % kGqa;
  const bool live = query < n_tokens;
  const std::uint32_t pos = start_pos + query;
  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t last_pos = start_pos + query0 + kQueries;
  const std::uint32_t max_visible =
      last_pos < context_end ? last_pos : context_end;
  const std::uint32_t n_blocks = (max_visible + kRatio - 1U) / kRatio;
  const std::uint32_t tail_block = (start_pos + query0 + 1U) / kRatio;
  const std::uint32_t tail = n_blocks > tail_block ? n_blocks - tail_block : 0U;

  // --- The list: consecutive mask words per thread. Each word is read twice,
  // to count and to write. `plain` blocks end before the first query's
  // position: there a row's selection alone decides what it sees.
  std::uint32_t plain = 0;
  {
    const std::uint32_t live_rows =
        n_tokens - query0 < kQueries ? n_tokens - query0 : kQueries;
    const std::uint32_t words = (tail_block + 31U) / 32U;
    const std::uint32_t per_thread = (words + kThreads - 1U) / kThreads;
    const auto read = [&](std::uint32_t w, std::uint32_t (&rows)[kQueries]) {
      const std::uint32_t keep =
          (w + 1U) * 32U > tail_block ? (1U << (tail_block % 32U)) - 1U : ~0U;
#pragma unroll
      for (std::uint32_t r = 0; r < kQueries; ++r)
        rows[r] = r < live_rows
                      ? mask[std::size_t{query0 + r} * mask_words + w] & keep
                      : 0U;
    };
    const auto of_class = [&](const std::uint32_t (&rows)[kQueries],
                              std::uint32_t c) {
      std::uint32_t bits = ~0U;
#pragma unroll
      for (std::uint32_t i = 0; i < kPairs; ++i) {
        const std::uint32_t either_row = rows[2U * i] | rows[2U * i + 1U];
        bits &= (c >> i & 1U) != 0U ? either_row : ~either_row;
      }
      return bits;
    };
    // Two counters of 16 bits a word.
    std::uint32_t count[8] = {};
    for (std::uint32_t j = 0; j < per_thread; ++j) {
      const std::uint32_t w = tid * per_thread + j;
      if (w < words) {
        std::uint32_t rows[kQueries];
        read(w, rows);
#pragma unroll
        for (std::uint32_t c = 0; c < kClasses; ++c)
          count[c / 2U] +=
              static_cast<std::uint32_t>(__popc(of_class(rows, PairClass(c))))
              << (c % 2U * 16U);
      }
    }
    std::uint32_t at[kClasses];
    // Where this thread's blocks of each class go: behind all blocks of the
    // waves before, then class by class in the order of the threads.
    std::uint32_t scan[8];
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i)
      scan[i] = count[i];
#pragma unroll
    for (std::uint32_t offset = 1; offset < 32U; offset *= 2U) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i) {
        const std::uint32_t before = __shfl_up(scan[i], offset, 32);
        if (lane >= offset)
          scan[i] += before;
      }
    }
    std::uint32_t in_wave[8], wave_total = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i) {
      in_wave[i] = __shfl(scan[i], 31, 32);
      wave_total += (in_wave[i] & 0xffffU) + (in_wave[i] >> 16U);
    }
    if (lane == 0U)
      counts[wave] = wave_total;
    SharedBarrier();
    std::uint32_t base = 0;
#pragma unroll
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      const std::uint32_t n = counts[w];
      plain += n;
      base += w < wave ? n : 0U;
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kClasses; ++c) {
      const std::uint32_t shift = c % 2U * 16U;
      at[c] = base + ((scan[c / 2U] - count[c / 2U]) >> shift & 0xffffU);
      base += in_wave[c / 2U] >> shift & 0xffffU;
    }
    for (std::uint32_t j = 0; j < per_thread; ++j) {
      const std::uint32_t w = tid * per_thread + j;
      if (w >= words)
        break;
      std::uint32_t rows[kQueries];
      read(w, rows);
      const auto write = [&](std::uint32_t bits, std::uint32_t& to) {
        while (bits != 0U && to < kListCapacity) {
          const std::uint32_t bit = __builtin_ctz(bits);
          std::uint32_t members = 0;
#pragma unroll
          for (std::uint32_t r = 0; r < kQueries; ++r)
            members |= (rows[r] >> bit & 1U) << r;
          list[to++] = (w * 32U + bit) | members << kMemberShift;
          bits &= bits - 1U;
        }
      };
#pragma unroll
      for (std::uint32_t c = 0; c < kClasses; ++c)
        write(of_class(rows, PairClass(c)), at[c]);
    }
    // The blocks that end behind the first query, and blocks that no row sees
    // to fill the last tile.
    if (tid < 4U + tail) {
      std::uint32_t entry = kBlockMask;
      if (tid < tail) {
        const std::uint32_t block = tail_block + tid;
        std::uint32_t members = 0;
#pragma unroll
        for (std::uint32_t r = 0; r < kQueries; ++r)
          members |=
              (r < live_rows
                   ? mask[std::size_t{query0 + r} * mask_words + block / 32U] >>
                             (block % 32U) &
                         1U
                   : 0U)
              << r;
        entry = block | members << kMemberShift;
      }
      if (plain <= kListCapacity)
        list[plain + tid] = entry;
    }
    SharedBarrier();
  }
  plain = __builtin_amdgcn_readfirstlane(plain < kListCapacity ? plain
                                                               : kListCapacity);
  const std::uint32_t tiles =
      __builtin_amdgcn_readfirstlane((plain + tail + 3U) / 4U);
  const std::uint32_t plain_tiles = plain / 4U;

  v16h q_frag[kTiles];
  {
    const auto* src = reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(live ? query : 0U) * kWidth +
        (live ? head : 0U) * kHeadDim + dim_tile0 * 16U);
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
      for (std::uint32_t j = 0; j < 4U; ++j) {
        const float4 f = src[t * 4U + j];
        q_frag[t][j * 4U + 0U] = static_cast<_Float16>(f.x * 0.0625F);
        q_frag[t][j * 4U + 1U] = static_cast<_Float16>(f.y * 0.0625F);
        q_frag[t][j * 4U + 2U] = static_cast<_Float16>(f.z * 0.0625F);
        q_frag[t][j * 4U + 3U] = static_cast<_Float16>(f.w * 0.0625F);
      }
      asm volatile("" : "+v"(q_frag[t]));
    }
  }

  // --- Staging. A tile is 16 halves of cache rows (512 bytes) for keys and as
  // much for values, 512 pieces of 16 bytes each. All reads are unconditional:
  // with branches around them the compiler can only wait for all reads in
  // flight.
  constexpr std::uint32_t kPer = 512U / (32U * kStageWaves);
  // The four list entries of a tile, the same in every lane.
  struct Blocks {
    std::uint32_t entry[4];
  };
  const auto read_list = [&](std::uint32_t tile) {
    const v4u e = *reinterpret_cast<const v4u*>(
        &list[(tile < tiles ? tile : tiles - 1U) * 4U]);
    Blocks b;
#pragma unroll
    for (std::uint32_t i = 0; i < 4U; ++i)
      b.entry[i] = __builtin_amdgcn_readfirstlane(e[i]);
    return b;
  };
  // By masks: a choice between two members would become one address in memory.
  const auto either = [](std::uint32_t x, std::uint32_t y,
                         std::uint32_t take_y) {
    const std::uint32_t m = 0U - take_y;
    return (x & ~m) | (y & m);
  };
  const auto pick = [&](const Blocks& b, std::uint32_t i) {
    return either(either(b.entry[0], b.entry[1], i & 1U),
                  either(b.entry[2], b.entry[3], i & 1U), i >> 1U & 1U);
  };
  const auto cache_row = [&](std::uint32_t entry, std::uint32_t key) {
    return (entry & kBlockMask) * kRatio + key;
  };
  const auto in_cache = [&](std::uint32_t at) {
    return static_cast<std::size_t>(at < context_end ? at : context_end - 1U) *
               kKvWidth +
           kv_head * kHeadDim;
  };
  v4u k_next[kPer] = {};
  v4u v_next[kPer] = {};
  // Keys: a wave reads its half of a cache row.
  const auto fetch_k = [&](const Blocks& b) {
#pragma unroll
    for (std::uint32_t n = 0; n < kPer; ++n) {
      const std::uint32_t key = wave + n * kStageWaves;
      k_next[n] = reinterpret_cast<const v4u*>(
          k_cache +
          in_cache(cache_row(pick(b, key / kRatio), key % kRatio)))[lane];
    }
  };
  const auto stage_k = [&]() {
#pragma unroll
    for (std::uint32_t n = 0; n < kPer; ++n) {
      const std::uint32_t key = wave + n * kStageWaves;
      *reinterpret_cast<v4u*>(
          &k_lds[lane / 2U * kTile + lane % 2U * kTileHalf + key * 8U]) =
          k_next[n];
    }
  };
  // Values: a lane per key, so that neighbouring lanes can trade halves and
  // each store two keys of one dimension as a word.
  const std::uint32_t v_column = tid / 16U;
  const std::uint32_t v_select = (sub & 1U) != 0U ? 0x03020706U : 0x05040100U;

  const auto value_row = [&](const Blocks& b) {
    return cache_row(pick(b, sub / kRatio), sub % kRatio);
  };
  const auto fetch_v = [&](const Blocks& b) {
    const auto* src =
        reinterpret_cast<const v4u*>(v_cache + in_cache(value_row(b))) +
        v_column;
#pragma unroll
    for (std::uint32_t n = 0; n < kPer; ++n)
      v_next[n] = src[n * (2U * kStageWaves)];
  };
  const auto stage_v = [&](auto edge, const Blocks& b) {
    if constexpr (decltype(edge)::value) {
      const bool dead = value_row(b) >= context_end;
#pragma unroll
      for (std::uint32_t n = 0; n < kPer; ++n)
#pragma unroll
        for (std::uint32_t w = 0; w < 4U; ++w)
          v_next[n][w] = dead ? 0U : v_next[n][w];
    }
    const bool odd = (sub & 1U) != 0U;
#pragma unroll
    for (std::uint32_t n = 0; n < kPer; ++n) {
      const std::uint32_t d8 = v_column + n * (2U * kStageWaves);
#pragma unroll
      for (std::uint32_t w = 0; w < 4U; ++w) {
        const std::uint32_t own = v_next[n][w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t both =
            __builtin_amdgcn_perm(partner, own, v_select);
        const std::uint32_t dim = d8 * 8U + 2U * w + (odd ? 1U : 0U);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[dim / 16U * kTile + sub / 8U * kTileHalf + dim % 16U * 8U +
                   (sub & 6U)]) = both;
      }
    }
  };
  constexpr std::uint32_t kAhead = 2U;
  const auto fragment = [&](const __half* tile, std::uint32_t t) {
    return LoadTileRow(&tile[(dim_tile0 + t) * kTile + sub * 8U]);
  };

  v8f acc[kTiles] = {};
  float top = -INFINITY;
  float sum = 0.0F;

  // The queries of this wave's rows, as members of an entry.
  const std::uint32_t own = __builtin_amdgcn_readfirstlane(
      ((2U << ((row0 + 15U) / kGqa)) - (1U << (row0 / kGqa))) << kMemberShift);
  // `stages`: whether this wave brings cache rows. Known when compiled, so that
  // the reads stay unconditional in the code of either kind.
  const auto sweep = [&](auto stages) {
    constexpr bool kStages = decltype(stages)::value;
    Blocks b0 = read_list(0U);
    Blocks b1 = read_list(1U);
    if constexpr (kStages) {
      fetch_k(b0);
      fetch_v(b0);
      stage_k();
      fetch_k(b1);
    }
    SharedBarrier();
    const auto step = [&](auto edge, std::uint32_t tile) {
      const bool takes_part =
          decltype(edge)::value ||
          ((b0.entry[0] | b0.entry[1] | b0.entry[2] | b0.entry[3]) & own) != 0U;
      if (takes_part) {
        v16h ahead[kAhead];
#pragma unroll
        for (std::uint32_t t = 0; t < kAhead; ++t)
          ahead[t] = fragment(k_lds, t);
        KeepOrder();
        v8f half = {};
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t) {
          half = SR_WMMA_F16(ahead[t % kAhead], q_frag[t], half);
          if (t + kAhead < kTiles)
            ahead[t % kAhead] = fragment(k_lds, t + kAhead);
          KeepOrder();
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          s_lds[wave][i / 2U * 64U + sub * 4U + i % 2U * 2U + half_id] =
              half[i];
      }
      if constexpr (kStages) {
        stage_v(edge, b0);
        fetch_v(b1);
      }
      SharedBarrier();

      if (takes_part) {
        const auto* a = reinterpret_cast<const float4*>(
            &s_lds[wave][half_id * 128U + sub * 4U]);
        const auto* b = reinterpret_cast<const float4*>(
            &s_lds[wave ^ 1U][half_id * 128U + sub * 4U]);
        const float4 s0 = a[0], s1 = a[16], r0 = b[0], r1 = b[16];
        v16h ahead[kAhead];
#pragma unroll
        for (std::uint32_t t = 0; t < kAhead; ++t)
          ahead[t] = fragment(v_lds, t);
        KeepOrder();
        float s[8] = {s0.x + r0.x, s0.y + r0.y, s0.z + r0.z, s0.w + r0.w,
                      s1.x + r1.x, s1.y + r1.y, s1.z + r1.z, s1.w + r1.w};
#pragma unroll
        for (std::uint32_t j = 0; j < 2U; ++j) {
          const std::uint32_t entry =
              either(b0.entry[j], b0.entry[2U + j], half_id);
          bool see = (entry >> (kMemberShift + local_query) & 1U) != 0U;
          if constexpr (decltype(edge)::value) {
            const std::uint32_t key0 = (entry & kBlockMask) * kRatio;
            see = see || key0 >= (pos + 1U) / kRatio * kRatio;
#pragma unroll
            for (std::uint32_t m = 0; m < kRatio; ++m)
              s[j * 4U + m] =
                  see && key0 + m <= pos ? s[j * 4U + m] : -INFINITY;
          } else {
#pragma unroll
            for (std::uint32_t m = 0; m < kRatio; ++m)
              s[j * 4U + m] = see ? s[j * 4U + m] : -INFINITY;
          }
        }
        float best = s[0];
#pragma unroll
        for (std::uint32_t i = 1; i < 8U; ++i)
          best = fmaxf(best, s[i]);
        best = fmaxf(best, Peer(best));
        // Weights are relative to `top`, a score near the highest one so far.
        // It moves only when a score is e^6 above it: a half-precision weight
        // holds that as exactly, and moving it rescales the sum of the row.
        float scale = 1.0F;
        if (best > top + 6.0F) {
          scale = __expf(top - best);
          top = best;
#pragma unroll
          for (std::uint32_t t = 0; t < kTiles; ++t)
            acc[t] *= scale;
        }
        const float base = fmaxf(top, -std::numeric_limits<float>::max());
        float w[8];
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          w[i] = __expf(s[i] - base);
        // The row's sum takes the weights as rounded to half precision, as its
        // values do: what rounding does to the heaviest key cancels.
        float part = 0.0F;
        v8u words;
#pragma unroll
        for (std::uint32_t j = 0; j < 4U; ++j) {
          const v2h two = {static_cast<_Float16>(w[2U * j]),
                           static_cast<_Float16>(w[2U * j + 1U])};
          std::uint32_t mine = __builtin_bit_cast(std::uint32_t, two);
          asm volatile("" : "+v"(mine));  // keeps the rounding
          const v2h rounded = __builtin_bit_cast(v2h, mine);
          part +=
              static_cast<float>(rounded[0]) + static_cast<float>(rounded[1]);
          const std::uint32_t other = Peer(mine);
          words[j] = low ? mine : other;
          words[j + 4U] = low ? other : mine;
        }
        part += Peer(part);
        asm volatile("" : "+v"(part));
        sum = __fmaf_rn(scale, sum, part);
        const v16h p_frag = __builtin_bit_cast(v16h, words);
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t) {
          acc[t] = SR_WMMA_F16(ahead[t % kAhead], p_frag, acc[t]);
          asm volatile("" : "+v"(acc[t]));
          if (t + kAhead < kTiles)
            ahead[t % kAhead] = fragment(v_lds, t + kAhead);
          KeepOrder();
        }
      }
      if constexpr (kStages)
        stage_k();
      b0 = b1;
      b1 = read_list(tile + 2U);
      if constexpr (kStages)
        fetch_k(b1);
      SharedBarrier();
    };
    std::uint32_t tile = 0;
    for (; tile < plain_tiles; ++tile)
      step(std::false_type{}, tile);
    for (; tile < tiles; ++tile)
      step(std::true_type{}, tile);
  };
  if (tiles != 0U) {
    if constexpr (kWaves == kStageWaves)
      sweep(std::true_type{});
    else if (wave < kStageWaves)
      sweep(std::true_type{});
    else
      sweep(std::false_type{});
  }

  const std::size_t out_at = static_cast<std::size_t>(query) * kWidth +
                             head * kHeadDim + dim_tile0 * 16U + half_id * 8U;
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    KeepOrder();
    v8f a = acc[t];
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i)
      a[i] = sum > 0.0F ? a[i] / sum : 0.0F;
    float o[8];
#pragma unroll
    for (std::uint32_t i = 0; i < 4U; ++i) {
      const float other = Peer(low ? a[i + 4U] : a[i]);
      o[2U * i] = low ? a[i] : other;
      o[2U * i + 1U] = low ? other : a[i + 4U];
    }
    if (live) {
      const std::size_t at = out_at + t * 16U;
      if (gate != nullptr) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          o[i] *= 1.0F / (1.0F + __expf(-gate[at + i]));
      }
      auto* dst = reinterpret_cast<float4*>(out + at);
      dst[0] = make_float4(o[0], o[1], o[2], o[3]);
      dst[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
  }
}

bool SparseRowsAttentionFits(std::uint32_t heads, std::uint32_t kv_heads,
                             std::uint32_t row_blocks) {
  // Eight selections. The blocks behind them have their own room in the list.
  return kv_heads == kKvHeads && (heads == 16U || heads == 24U) &&
         row_blocks != 0U &&
         std::uint64_t{kQueries} * row_blocks <= kListCapacity;
}

void LaunchSparseRowsAttention(const float* q, const float* gate,
                               const __half* k_cache, const __half* v_cache,
                               const std::uint32_t* mask,
                               std::uint32_t mask_words, float* out,
                               std::uint32_t n_tokens, std::uint32_t start_pos,
                               std::uint32_t heads, hipStream_t stream) {
  const dim3 grid((n_tokens + kQueries - 1U) / kQueries * kKvHeads);
  if (heads == 16U)
    hipLaunchKernelGGL(SparseRowsAttention<8U>, grid, dim3(32U * kWavesFor<8U>),
                       0, stream, q, gate, k_cache, v_cache, mask, mask_words,
                       out, start_pos, n_tokens);
  else
    hipLaunchKernelGGL(SparseRowsAttention<12U>, grid,
                       dim3(32U * kWavesFor<12U>), 0, stream, q, gate, k_cache,
                       v_cache, mask, mask_words, out, start_pos, n_tokens);
}

}  // namespace superroc::models::qwen38_flash_next::rocm
