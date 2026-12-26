// Sparse prompt attention of Qwen4 (16 query heads, 2 key / value heads of 256
// values), with each row of the score matrix kept in the registers of one wave.
//
// WmmaCausalAttentionKernel (kernels.hip.cpp) moves every score, weight and
// scale through shared memory. Here a lane owns one row (a query under one
// head) from the score to the output, as in the prompt attention of the dense
// models (src/models/qwen/hip/kernels/attention_prompt_rows.hip):
//   scores[key][row]  = K x Q^T    (a lane holds the keys of its row)
//   output[dim][row] += V^T x P^T  (a lane holds the values of its row)
// Two waves share 16 rows: each scores 128 of the 256 dimensions, both read
// both halves, and each sums 128 dimensions of the output.
//
// A block serves the same four queries for both key / value heads. Both sweep
// the same keys (the union of the four selections), so the list is built once
// and one read of a cache row serves both. The keys come in the same tiles and
// the arithmetic in the same order as in the older kernel: same bits.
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
constexpr std::uint32_t kGqa = 8;  // query heads per key / value head
constexpr std::uint32_t kHeadDim = 256;
constexpr std::uint32_t kKvWidth = kKvHeads * kHeadDim;
constexpr std::uint32_t kWidth = kGqa * kKvWidth;
constexpr std::uint32_t kRatio = 4;    // keys per selection block
constexpr std::uint32_t kQueries = 4;  // per block
constexpr std::uint32_t kTiles = 8;    // dimension tiles per wave
constexpr std::uint32_t kRowTiles = kQueries * kGqa / 16;  // per K/V head
constexpr std::uint32_t kThreads = 32 * 2 * kKvHeads * kRowTiles;
constexpr std::uint32_t kWaves = kThreads / 32;
constexpr std::uint32_t kListCapacity = kQueries * 512 + 4;
constexpr std::uint32_t kMemberShift = 28;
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

}  // namespace

// External linkage, so that profiles show the kernel's name.
__launch_bounds__(256, 2) __global__ void SparseRowsAttention(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_group) {
  static_assert(kThreads == 256, "launch bounds");

  __shared__ __align__(16) __half k_lds[kKvHeads][kHeadDim / 16 * kTile];
  __shared__ __align__(16) __half v_lds[kKvHeads][kHeadDim / 16 * kTile];
  // A wave's scores in four runs of 16 rows x 4 keys.
  __shared__ __align__(16) float s_lds[kWaves][256];
  // The union of the four selections in key order. An entry holds the block
  // and, above it, which queries selected it.
  __shared__ __align__(16) std::uint32_t list[kListCapacity + 4];
  __shared__ std::uint32_t wave_counts[kWaves];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const bool low = half_id == 0U;
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5U);
  const std::uint32_t kv_head = wave / (2U * kRowTiles);
  const std::uint32_t row_tile = wave / 2U % kRowTiles;
  const std::uint32_t dim_tile0 = (wave & 1U) * kTiles;

  const std::uint32_t query0 = (first_group + blockIdx.x) * kQueries;
  const std::uint32_t row_in_group = row_tile * 16U + sub;
  const std::uint32_t local_query = row_in_group / kGqa;
  const std::uint32_t query = query0 + local_query;
  const std::uint32_t head = kv_head * kGqa + row_in_group % kGqa;
  const bool live = query < n_tokens;
  const std::uint32_t pos = start_pos + query;
  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t last_pos = start_pos + query0 + kQueries;
  const std::uint32_t max_visible =
      last_pos < context_end ? last_pos : context_end;
  const std::uint32_t n_blocks = (max_visible + kRatio - 1U) / kRatio;
  // From here on every row looks at all blocks up to its own position.
  const std::uint32_t tail_block = (start_pos + query0 + 1U) / kRatio;

  // --- The list: consecutive mask words per thread, so that a prefix scan
  // keeps the blocks in order. Each word is read twice, to count and to write.
  std::uint32_t selected = 0;
  {
    const std::uint32_t live_rows =
        n_tokens - query0 < kQueries ? n_tokens - query0 : kQueries;
    const std::uint32_t words = (n_blocks + 31U) / 32U;
    const std::uint32_t per_thread = (words + kThreads - 1U) / kThreads;
    const auto union_bits = [&](std::uint32_t w,
                                std::uint32_t (&rows)[kQueries]) {
      std::uint32_t bits = 0;
#pragma unroll
      for (std::uint32_t r = 0; r < kQueries; ++r) {
        rows[r] =
            r < live_rows ? mask[std::size_t{query0 + r} * mask_words + w] : 0U;
        bits |= rows[r];
      }
      if (w * 32U >= tail_block)
        bits = ~0U;
      else if ((w + 1U) * 32U > tail_block)
        bits |= ~0U << (tail_block % 32U);
      if ((w + 1U) * 32U > n_blocks)
        bits &= (1U << (n_blocks % 32U)) - 1U;
      return bits;
    };
    std::uint32_t count = 0;
    for (std::uint32_t j = 0; j < per_thread; ++j) {
      const std::uint32_t w = tid * per_thread + j;
      if (w < words) {
        std::uint32_t rows[kQueries];
        count += __popc(union_bits(w, rows));
      }
    }
    std::uint32_t scan = count;
#pragma unroll
    for (std::uint32_t offset = 1; offset < 32U; offset *= 2U) {
      const std::uint32_t before = __shfl_up(scan, offset, 32);
      if (lane >= offset)
        scan += before;
    }
    if (lane == 31U)
      wave_counts[wave] = scan;
    SharedBarrier();
    std::uint32_t at = scan - count;
#pragma unroll
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      if (w < wave)
        at += wave_counts[w];
      selected += wave_counts[w];
    }
    for (std::uint32_t j = 0; j < per_thread; ++j) {
      const std::uint32_t w = tid * per_thread + j;
      if (w >= words)
        break;
      std::uint32_t rows[kQueries];
      std::uint32_t bits = union_bits(w, rows);
      while (bits != 0U && at < kListCapacity) {
        const std::uint32_t bit = __builtin_ctz(bits);
        std::uint32_t members = 0;
#pragma unroll
        for (std::uint32_t r = 0; r < kQueries; ++r)
          members |= (rows[r] >> bit & 1U) << r;
        list[at++] = (w * 32U + bit) | members << kMemberShift;
        bits &= bits - 1U;
      }
    }
    // The last tile may run past the list: blocks that no row sees.
    if (tid < 4U && selected <= kListCapacity)
      list[selected + tid] = kBlockMask;
    SharedBarrier();
  }
  selected = __builtin_amdgcn_readfirstlane(
      selected < kListCapacity ? selected : kListCapacity);
  const std::uint32_t tiles = (selected + 3U) / 4U;
  // The first tiles hold only blocks that end before the first row's position:
  // there a row's selection alone decides what it sees.
  const std::uint32_t plain_tiles =
      __builtin_amdgcn_readfirstlane((selected - (n_blocks - tail_block)) / 4U);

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

  // --- Staging. A tile is 16 cache rows of 1 KB for keys and as much for
  // values, 1,024 pieces of 16 bytes each. All reads are unconditional: with
  // branches around them the compiler can only wait for all reads in flight.
  constexpr std::uint32_t kPer = 1024U / kThreads;  // pieces per thread
  struct Blocks {
    std::uint32_t entry[4];
  };
  // The four list entries of a tile, the same in every lane.
  const auto uniform = [&](v4u e) {
    Blocks b;
#pragma unroll
    for (std::uint32_t i = 0; i < 4U; ++i)
      b.entry[i] = __builtin_amdgcn_readfirstlane(e[i]);
    return b;
  };
  // By masks: a choice between two members would become one address in memory.
  const auto either = [](std::uint32_t x, std::uint32_t y,
                         std::uint32_t take_y) {
    const std::uint32_t mask = 0U - take_y;
    return (x & ~mask) | (y & mask);
  };
  const auto pick = [&](const Blocks& b, std::uint32_t i) {
    return either(either(b.entry[0], b.entry[1], i & 1U),
                  either(b.entry[2], b.entry[3], i & 1U), i >> 1U & 1U);
  };
  const auto last_at_most = [&](std::uint32_t tile) {
    return tile < tiles ? tile : tiles - 1U;
  };
  const auto read_list = [&](std::uint32_t tile) {
    return *reinterpret_cast<const v4u*>(&list[last_at_most(tile) * 4U]);
  };
  const auto cache_row = [&](std::uint32_t entry, std::uint32_t key) {
    return (entry & kBlockMask) * kRatio + key;
  };
  const auto in_cache = [&](std::uint32_t at) {
    return static_cast<std::size_t>(at < context_end ? at : context_end - 1U) *
           kKvWidth;
  };
  v4u k_next[kPer] = {};
  v4u v_next[kPer] = {};
  // Keys: two waves read one cache row.
  const auto fetch_k = [&](const Blocks& b) {
#pragma unroll
    for (std::uint32_t n = 0; n < kPer; ++n) {
      const std::uint32_t key = wave / 2U + n * (kThreads / 64U);
      k_next[n] = reinterpret_cast<const v4u*>(
          k_cache +
          in_cache(cache_row(pick(b, key / kRatio), key % kRatio)))[tid % 64U];
    }
  };
  const auto stage_k = [&] {
#pragma unroll
    for (std::uint32_t n = 0; n < kPer; ++n) {
      const std::uint32_t key = wave / 2U + n * (kThreads / 64U);
      const std::uint32_t d8 = tid % 32U;
      *reinterpret_cast<v4u*>(
          &k_lds[wave % 2U][d8 / 2U * kTile + d8 % 2U * kTileHalf + key * 8U]) =
          k_next[n];
    }
  };
  // Values: a lane per key, so that neighbouring lanes can trade halves and
  // each store two keys of one dimension as a word.
  const std::uint32_t v_column = tid / 16U;
  const auto value_row = [&](const Blocks& b) {
    return cache_row(pick(b, sub / kRatio), sub % kRatio);
  };
  const auto fetch_v = [&](const Blocks& b) {
    const auto* src =
        reinterpret_cast<const v4u*>(v_cache + in_cache(value_row(b))) +
        v_column;
#pragma unroll
    for (std::uint32_t n = 0; n < kPer; ++n)
      v_next[n] = src[n * (kThreads / 16U)];
  };
  const auto stage_v = [&](auto edge, const Blocks& b) {
    if constexpr (decltype(edge)::value) {
      // A key past the end is zero: a matrix instruction can round differently
      // when its zero weight meets another value.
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
      const std::uint32_t d8 = v_column + n * (kThreads / 16U);
#pragma unroll
      for (std::uint32_t w = 0; w < 4U; ++w) {
        const std::uint32_t own = v_next[n][w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t pair =
            odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
                : __builtin_amdgcn_perm(partner, own, 0x05040100U);
        const std::uint32_t dim = d8 % 32U * 8U + 2U * w + (odd ? 1U : 0U);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[d8 / 32U % 2U][dim / 16U * kTile + sub / 8U * kTileHalf +
                                  dim % 16U * 8U + (sub & 6U)]) = pair;
      }
    }
  };
  // Reads fragments of a staged tile `kAhead` before they are used.
  constexpr std::uint32_t kAhead = 3U;
  const auto fragment = [&](const __half* tile, std::uint32_t t) {
    return LoadTileRow(&tile[(dim_tile0 + t) * kTile + sub * 8U]);
  };

  v8f acc[kTiles] = {};
  float top = -INFINITY;
  float sum = 0.0F;

  // --- The sweep, two barriers per 16 keys. Reads past the last tile repeat
  // it.
  if (tiles != 0U) {
    Blocks b0 = uniform(read_list(0U));
    Blocks b1 = uniform(read_list(1U));
    fetch_k(b0);
    fetch_v(b0);
    stage_k();
    fetch_k(b1);
    SharedBarrier();
    const auto step = [&](auto edge, std::uint32_t tile) {
      const __half* k_tile = k_lds[kv_head];
      const __half* v_tile = v_lds[kv_head];
      {
        v16h ahead[kAhead];
#pragma unroll
        for (std::uint32_t t = 0; t < kAhead; ++t)
          ahead[t] = fragment(k_tile, t);
        KeepOrder();
        v8f half = {};
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t) {
          half = SR_WMMA_F16(ahead[t % kAhead], q_frag[t], half);
          if (t + kAhead < kTiles)
            ahead[t % kAhead] = fragment(k_tile, t + kAhead);
          KeepOrder();
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          s_lds[wave][i / 2U * 64U + sub * 4U + i % 2U * 2U + half_id] =
              half[i];
      }
      stage_v(edge, b0);
      fetch_v(b1);
      SharedBarrier();

      // This lane's keys are the two blocks at 2 * half_id of the tile.
      const v4u later = read_list(tile + 2U);
      const auto* a = reinterpret_cast<const float4*>(
          &s_lds[wave][half_id * 128U + sub * 4U]);
      const auto* b = reinterpret_cast<const float4*>(
          &s_lds[wave ^ 1U][half_id * 128U + sub * 4U]);
      const float4 s0 = a[0], s1 = a[16], r0 = b[0], r1 = b[16];
      v16h ahead[kAhead];
#pragma unroll
      for (std::uint32_t t = 0; t < kAhead; ++t)
        ahead[t] = fragment(v_tile, t);
      KeepOrder();
      float s[8] = {s0.x + r0.x, s0.y + r0.y, s0.z + r0.z, s0.w + r0.w,
                    s1.x + r1.x, s1.y + r1.y, s1.z + r1.z, s1.w + r1.w};
#pragma unroll
      for (std::uint32_t j = 0; j < 2U; ++j) {
        const std::uint32_t entry =
            either(b0.entry[j], b0.entry[2U + j], half_id);
        bool see = (entry >> (kMemberShift + local_query) & 1U) != 0U;
        if constexpr (decltype(edge)::value) {
          // Blocks before the query's own incomplete one follow the selection.
          const std::uint32_t key0 = (entry & kBlockMask) * kRatio;
          see = see || key0 >= (pos + 1U) / kRatio * kRatio;
#pragma unroll
          for (std::uint32_t m = 0; m < kRatio; ++m)
            s[j * 4U + m] = see && key0 + m <= pos ? s[j * 4U + m] : -INFINITY;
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
      float scale = 1.0F;
      if (best > top) {
        // A new largest score: bring what is summed so far to its scale (zero
        // for the first one).
        scale = __expf(top - best);
        top = best;
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t)
          acc[t] *= scale;
      }
      // A row that has seen no key yet has all weights zero.
      const float base = fmaxf(top, -std::numeric_limits<float>::max());
      float w[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i)
        w[i] = __expf(s[i] - base);
      // Four keys at a time. Kept apart from the update below: fast-math may
      // regroup what it sees in one expression.
      float first = w[0], second = w[4];
#pragma unroll
      for (std::uint32_t i = 1; i < 4U; ++i) {
        first += w[i];
        asm volatile("" : "+v"(first));
        second += w[4U + i];
        asm volatile("" : "+v"(second));
      }
      float part = first + second;
      asm volatile("" : "+v"(part));
      part += Peer(part);
      asm volatile("" : "+v"(part));
      sum = __fmaf_rn(scale, sum, part);
      v8u words;
#pragma unroll
      for (std::uint32_t j = 0; j < 4U; ++j) {
        const v2h pair = {static_cast<_Float16>(w[2U * j]),
                          static_cast<_Float16>(w[2U * j + 1U])};
        const std::uint32_t own = __builtin_bit_cast(std::uint32_t, pair);
        const std::uint32_t other = Peer(own);
        words[j] = low ? own : other;
        words[j + 4U] = low ? other : own;
      }
      const v16h p_frag = __builtin_bit_cast(v16h, words);
#pragma unroll
      for (std::uint32_t t = 0; t < kTiles; ++t) {
        acc[t] = SR_WMMA_F16(ahead[t % kAhead], p_frag, acc[t]);
        // Done here: the compiler moves these past the barrier otherwise.
        asm volatile("" : "+v"(acc[t]));
        if (t + kAhead < kTiles)
          ahead[t % kAhead] = fragment(v_tile, t + kAhead);
        KeepOrder();
      }
      stage_k();
      b0 = b1;
      b1 = uniform(later);
      fetch_k(b1);
      SharedBarrier();
    };
    std::uint32_t tile = 0;
    for (; tile < plain_tiles; ++tile)
      step(std::false_type{}, tile);
    for (; tile < tiles; ++tile)
      step(std::true_type{}, tile);
  }

  // --- Normalize and apply the sigmoid gate.
  const std::size_t out_at = static_cast<std::size_t>(query) * kWidth +
                             head * kHeadDim + dim_tile0 * 16U + half_id * 8U;
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    KeepOrder();
    v8f a = acc[t];
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i)
      a[i] = sum > 0.0F ? a[i] / sum : 0.0F;
    // This lane holds the values 2 * i + half_id of a group of 16. Trade four
    // with the other lane of the row, then write eight in a row.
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
  // Four selections and the blocks that all four rows see.
  return kv_heads == kKvHeads && heads == kGqa * kKvHeads && row_blocks != 0U &&
         std::uint64_t{kQueries} * row_blocks + 2U <= kListCapacity;
}

void LaunchSparseRowsAttention(const float* q, const float* gate,
                               const __half* k_cache, const __half* v_cache,
                               const std::uint32_t* mask,
                               std::uint32_t mask_words, float* out,
                               std::uint32_t n_tokens, std::uint32_t start_pos,
                               std::uint32_t first_group, hipStream_t stream) {
  const dim3 grid((n_tokens + kQueries - 1U) / kQueries - first_group);
  hipLaunchKernelGGL(SparseRowsAttention, grid, dim3(kThreads), 0, stream, q,
                     gate, k_cache, v_cache, mask, mask_words, out, start_pos,
                     n_tokens, first_group);
}

}  // namespace superroc::models::qwen38_flash_next::rocm
