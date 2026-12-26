// Full prompt attention over the packed key and value workspace, with each
// row of the score matrix kept in the registers of one wave.
//
// The older kernel in attention_wmma.hip moves every score, weight and scale
// through shared memory: four barriers per 16 keys, and two of the phases
// between them hold no matrix instruction. Here the matrix products are laid
// out so that a lane owns one prompt row from the score to the output:
//   scores[key][row]  = K x Q^T    (a lane holds the keys of its row)
//   output[dim][row] += V^T x P^T  (a lane holds the values of its row)
// Softmax, rescale and the causal edge then stay inside the lane, with one
// exchange between the two lanes of a row.
//
// A wave has room for Q and the output sums of 16 rows x 128 dimensions. With
// 128-wide heads it owns its rows alone, keys and values sit in two buffers,
// and one barrier per 16 keys swaps them. With 256-wide heads two waves share
// the rows: each scores its half of the dimensions, both read both halves and
// compute the same weights, and each sums its half of the output. That takes
// two barriers per 16 keys: one after the scores, one after the output.
//
// The arithmetic and its order are those of the older kernel: the two halves
// of a score are summed as there, the weights of a row are added in groups of
// four keys, and the last keys of a row are summed one by one, so the results
// are the same bits.
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/core/amd/wmma.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/models/qwen/hip/detail/attention_prompt_rows.hpp"

namespace superroc::hip {
namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v2h = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;
using v8u =
    __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;
// Sixteen bytes on their way from global to shared memory. A plain vector:
// one compiler keeps a `uint4` that lambdas capture in scratch memory.
using v4u =
    __attribute__((__vector_size__(4 * sizeof(std::uint32_t)))) std::uint32_t;

// One tile holds 16 keys (or dimensions) x 16 values of the summed axis. Its
// first eight values and its last eight lie in two runs of 16 x 16 bytes, so
// neighbouring lanes of a fragment read hit different memory banks.
constexpr std::uint32_t kTileHalf = 128U;  // halves between the two runs
constexpr std::uint32_t kValueTile = 256U;
// Eight more halves per key tile keep the stores of one key row, which go to
// 16 different tiles, off a single bank.
constexpr std::uint32_t kKeyTile = 264U;

__device__ __forceinline__ v16h LoadTileRow(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + kTileHalf);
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

// Orders shared memory only, so loads from global memory stay in flight. No
// wave reads what another one wrote to global memory here.
__device__ __forceinline__ void SharedBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Keeps the scheduler from loading for later tiles early, which would need
// registers the kernel does not have.
__device__ __forceinline__ void KeepOrder() {
  __builtin_amdgcn_sched_barrier(0);
}

}  // namespace

// External linkage, so that profiles show the kernel's name.
template<std::uint32_t kHq, std::uint32_t kHkv, std::uint32_t kHeadDim>
struct PromptRowsShape {
  static constexpr std::uint32_t kSplit = kHeadDim / 128U;  // waves per rows
  static constexpr std::uint32_t kThreads = 256U * kSplit;
  // Eight tiles of 16 rows per block: four query heads x 32 prompt rows, or
  // two x 64 where four do not divide the heads of a key / value head.
  static constexpr std::uint32_t kRowTiles = 8U;
  static constexpr std::uint32_t kHeads = kHq / kHkv % 4U == 0U ? 4U : 2U;
  static constexpr std::uint32_t kQueries = kRowTiles / kHeads * 16U;
};

template<std::uint32_t kHq, std::uint32_t kHkv, std::uint32_t kHeadDim>
__launch_bounds__(2U * kHeadDim, 8) __global__ void PromptRowsAttention(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_packed, const __half* __restrict__ v_packed,
    float* __restrict__ out, const float* __restrict__ sinks,
    std::uint32_t start_pos, std::uint32_t batch, std::uint32_t key_rows,
    std::uint32_t value_rows, bool fast_edge) {
  using Shape = PromptRowsShape<kHq, kHkv, kHeadDim>;
  constexpr std::uint32_t kSplit = Shape::kSplit;
  constexpr std::uint32_t kThreads = Shape::kThreads;
  constexpr std::uint32_t kRowTiles = Shape::kRowTiles;
  constexpr std::uint32_t kHeads = Shape::kHeads;
  constexpr std::uint32_t kQueries = Shape::kQueries;
  constexpr std::uint32_t kWaves = kThreads / 32U;
  constexpr std::uint32_t kGroup = kHq / kHkv;
  constexpr std::uint32_t kWidth = kHq * kHeadDim;
  constexpr std::uint32_t kTiles = 8U;  // dimension tiles per wave
  constexpr std::uint32_t kBuffers = kSplit == 1U ? 2U : 1U;
  static_assert(kSplit == 1U || kSplit == 2U, "head dim 128 or 256");
  static_assert(kHq % kHkv == 0U && kGroup % kHeads == 0U,
                "a block serves query heads of one key / value head");
  static_assert(kRowTiles * kSplit == kWaves, "every wave owns rows");
  static_assert(kThreads == 2U * kHeadDim,
                "a thread carries 16 bytes of keys and of values per tile");

  __shared__ __align__(16) __half k_lds[kBuffers][kHeadDim / 16U * kKeyTile];
  __shared__ __align__(16) __half v_lds[kBuffers][kHeadDim / 16U * kValueTile];
  // A wave's scores in four runs of 16 rows x 4 keys, for the same reason.
  __shared__ __align__(
      16) float s_lds[kSplit == 2U ? kWaves : 1U][kSplit == 2U ? 256U : 4U];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const bool low = half_id == 0U;
  // The same in every lane of a wave: what follows from it needs no vector
  // registers.
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5U);
  const std::uint32_t row_tile = wave / kSplit;
  const std::uint32_t dim_tile0 = (wave % kSplit) * kTiles;

  const std::uint32_t head_block = blockIdx.y;
  const std::uint32_t kv_head = head_block / (kGroup / kHeads);
  const std::uint32_t head = head_block * kHeads + row_tile % kHeads;
  const std::uint32_t block_row0 = blockIdx.x * kQueries;
  const std::uint32_t row0 = block_row0 + row_tile / kHeads * 16U;
  const std::uint32_t length = start_pos + batch;
  const bool wave_live = row0 < batch;
  const bool row_live = row0 + sub < batch;
  // Lanes past the last row repeat it and write nothing.
  const std::uint32_t row = row_live ? row0 + sub : batch - 1U;
  const std::uint32_t pos = start_pos + row;
  const std::uint32_t block_end = start_pos + block_row0 + kQueries < length
                                      ? start_pos + block_row0 + kQueries
                                      : length;
  const std::uint32_t tiles = (block_end + 15U) / 16U;

  // 1/sqrt(head dim) as a factor FP16 holds exactly, times an FP32 factor.
  constexpr float kQScale = 0.0625F;
  constexpr float kScoreScale = kSplit == 2U ? 1.0F : 1.4142135623730951F;
  v16h q_frag[kTiles];
  {
    const auto* src = reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(wave_live ? row : 0U) * kWidth +
        head * kHeadDim + dim_tile0 * 16U);
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
      for (std::uint32_t j = 0; j < 4U; ++j) {
        const float4 f = src[t * 4U + j];
        q_frag[t][j * 4U + 0U] = static_cast<_Float16>(f.x * kQScale);
        q_frag[t][j * 4U + 1U] = static_cast<_Float16>(f.y * kQScale);
        q_frag[t][j * 4U + 2U] = static_cast<_Float16>(f.z * kQScale);
        q_frag[t][j * 4U + 3U] = static_cast<_Float16>(f.w * kQScale);
      }
      // Finish one tile before the next is read: FP32 values of all tiles at
      // once do not fit.
      asm volatile("" : "+v"(q_frag[t]));
    }
  }

  // A block reads each tile of its key / value head once, a wave whole rows.
  const __half* k_head =
      k_packed + static_cast<std::size_t>(kv_head) * key_rows * kHeadDim;
  const __half* v_head =
      v_packed + static_cast<std::size_t>(kv_head) * value_rows * kHeadDim;
  const std::uint32_t unit_key = tid / (kHeadDim / 8U);
  const std::uint32_t unit_dim = tid % (kHeadDim / 8U);
  v4u k_next = {};
  v4u v_next = {};
  const auto fetch_k = [&](std::uint32_t tile) {
    const std::uint32_t key0 = tile * 16U;
    // The last tile can end past the prompt: those keys repeat the last one
    // and the causal mask drops them.
    std::uint32_t key = unit_key;
    if (key0 + 16U > length) {
      const std::uint32_t last = length - 1U - key0;
      key = key < last ? key : last;
    }
    const auto* src = reinterpret_cast<const v4u*>(
        k_head + static_cast<std::size_t>(key0) * kHeadDim);
    k_next = src[key * (kHeadDim / 8U) + unit_dim];
  };
  const auto fetch_v = [&](std::uint32_t tile) {
    const auto* src = reinterpret_cast<const v4u*>(
        v_head + static_cast<std::size_t>(tile) * 16U * kHeadDim);
    v_next = src[tid];
  };
  const std::uint32_t k_at =
      unit_dim / 2U * kKeyTile + unit_dim % 2U * kTileHalf + unit_key * 8U;
  const std::uint32_t v_at =
      tid / 32U * kValueTile + tid % 2U * kTileHalf + tid / 2U % 16U * 8U;
  const auto stage_k = [&](std::uint32_t buffer) {
    *reinterpret_cast<v4u*>(&k_lds[buffer][k_at]) = k_next;
  };
  const auto stage_v = [&](std::uint32_t buffer) {
    *reinterpret_cast<v4u*>(&v_lds[buffer][v_at]) = v_next;
  };

  v8f acc[kTiles] = {};
  float top = -INFINITY;
  float sum = 0.0F;

  // The scores of tile `tile` over this wave's dimensions, four at a time.
  const auto score = [&](std::uint32_t buffer, std::uint32_t first,
                         std::uint32_t count) {
    v8f s = {};
#pragma unroll
    for (std::uint32_t t = first; t < first + count; ++t) {
      const v16h k_frag =
          LoadTileRow(&k_lds[buffer][(dim_tile0 + t) * kKeyTile + sub * 8U]);
      s = SR_WMMA_F16(k_frag, q_frag[t], s);
    }
    asm volatile("" : "+v"(s));
    return s;
  };

  // `s` holds this lane's scores of keys key0 + 8 * half_id + 0..7.
  const auto weigh_and_sum = [&](auto edge, std::uint32_t buffer,
                                 std::uint32_t key0, float (&s)[8]) {
    constexpr bool kEdge = decltype(edge)::value;
    if constexpr (kEdge) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i)
        s[i] = key0 + 8U * half_id + i > pos ? -INFINITY : s[i];
    }
    float best = s[0];
#pragma unroll
    for (std::uint32_t i = 1; i < 8U; ++i)
      best = fmaxf(best, s[i]);
    best = fmaxf(best, Peer(best));
    float scale = 1.0F;
    if (best > top) {
      // A new largest score: bring what is summed so far to its scale.
      scale = isfinite(top) ? __expf(top - best) : 0.0F;
      top = best;
#pragma unroll
      for (std::uint32_t t = 0; t < kTiles; ++t)
        acc[t] *= scale;
    }
    float w[8];
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i)
      w[i] = __expf(s[i] - top);
    const float part =
        (((w[0] + w[1]) + w[2]) + w[3]) + (((w[4] + w[5]) + w[6]) + w[7]);
    sum = fmaf(sum, scale, part + Peer(part));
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
    // The FP32 weights end here, before the values need registers.
    asm volatile("" : "+v"(sum));
#pragma unroll
    for (std::uint32_t j = 0; j < 8U; ++j)
      asm volatile("" : "+v"(words[j]));
    KeepOrder();
    const v16h p_frag = __builtin_bit_cast(v16h, words);
    const auto value_row = [&](std::uint32_t t) {
      return LoadTileRow(
          &v_lds[buffer][(dim_tile0 + t) * kValueTile + sub * 8U]);
    };
    if constexpr (!kEdge) {
#pragma unroll
      for (std::uint32_t t = 0; t < kTiles; ++t) {
        acc[t] = SR_WMMA_F16(value_row(t), p_frag, acc[t]);
        // Done here: the compiler moves these past the barrier otherwise, and
        // the values they wait with take the registers of eight tiles.
        asm volatile("" : "+v"(acc[t]));
      }
      return;
    }
    // A matrix instruction can round differently when a zero weight meets the
    // value of a later key instead of padding. Rows that do not see the whole
    // tile therefore add their keys one by one, whatever the chunk size
    // (`fast_edge` leaves that out).
    const bool partial = !fast_edge && pos < key0 + 15U;
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
      const v8f next = SR_WMMA_F16(value_row(t), p_frag, acc[t]);
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i)
        acc[t][i] = partial ? acc[t][i] : next[i];
      asm volatile("" : "+v"(acc[t]));
    }
    if (partial) {
      for (std::uint32_t key = 0; key < 16U && key0 + key <= pos; ++key) {
        const float p =
            static_cast<float>(__builtin_bit_cast(v2h, words[0])[0]);
        const __half* column =
            &v_lds[buffer][dim_tile0 * kValueTile + key / 8U * kTileHalf +
                           key % 8U + half_id * 8U];
        for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
          for (std::uint32_t i = 0; i < 8U; ++i)
            acc[t][i] = fmaf(p, __half2float(column[t * kValueTile + i * 16U]),
                             acc[t][i]);
          KeepOrder();
        }
        // The next key's weight moves to the front.
#pragma unroll
        for (std::uint32_t j = 0; j < 7U; ++j)
          words[j] = words[j] >> 16U | words[j + 1U] << 16U;
        words[7] >>= 16U;
      }
    }
  };

  // All rows of the block see all 16 keys of these tiles. The two or three
  // after them hold the causal edge of its rows.
  const std::uint32_t plain_tiles = (start_pos + block_row0 + 1U) / 16U;
  fetch_k(0U);
  fetch_v(0U);
  if constexpr (kSplit == 2U) {
    stage_k(0U);
    fetch_k(tiles > 1U ? 1U : 0U);
    SharedBarrier();
    const auto step = [&](auto edge, std::uint32_t tile) {
      const v8f half = score(0U, 0U, kTiles);
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i)
        s_lds[wave][i / 2U * 64U + sub * 4U + i % 2U * 2U + half_id] = half[i];
      stage_v(0U);
      // Past the end a tile is read again: no branch, no second home for the
      // registers.
      fetch_v(tile + 1U < tiles ? tile + 1U : tile);
      SharedBarrier();
      const auto* a = reinterpret_cast<const float4*>(
          &s_lds[wave][half_id * 128U + sub * 4U]);
      const auto* b = reinterpret_cast<const float4*>(
          &s_lds[wave ^ 1U][half_id * 128U + sub * 4U]);
      const float4 a0 = a[0], a1 = a[16], b0 = b[0], b1 = b[16];
      float s[8] = {a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w,
                    a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w};
      weigh_and_sum(edge, 0U, tile * 16U, s);
      stage_k(0U);
      fetch_k(tile + 2U < tiles ? tile + 2U : tile);
      SharedBarrier();
    };
    std::uint32_t tile = 0;
    for (; tile < plain_tiles; ++tile)
      step(std::false_type{}, tile);
    for (; tile < tiles; ++tile)
      step(std::true_type{}, tile);
  } else {
    stage_k(0U);
    stage_v(0U);
    if (tiles > 1U) {
      fetch_k(1U);
      fetch_v(1U);
    }
    SharedBarrier();
    const auto step = [&](auto edge, std::uint32_t tile) {
      const std::uint32_t buffer = tile & 1U;
      const v8f s0 = score(buffer, 0U, kTiles / 2U);
      const v8f s1 = score(buffer, kTiles / 2U, kTiles / 2U);
      float mine[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i) {
        // Two rounded products, then their sum: no fused multiply-add.
        float x = s0[i] * kScoreScale;
        float y = s1[i] * kScoreScale;
        asm volatile("" : "+v"(x), "+v"(y));
        mine[i] = x + y;
      }
      // mine[i] is key 2 * i + half_id. Trade four with the other lane of the
      // row, so that each holds eight keys in a row.
      float s[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 4U; ++i) {
        const float other = Peer(low ? mine[i + 4U] : mine[i]);
        s[2U * i] = low ? mine[i] : other;
        s[2U * i + 1U] = low ? other : mine[i + 4U];
      }
      weigh_and_sum(edge, buffer, tile * 16U, s);
      if (tile + 1U < tiles) {
        // The other buffer held the keys before these: no wave reads it now.
        stage_k(buffer ^ 1U);
        stage_v(buffer ^ 1U);
        if (tile + 2U < tiles) {
          fetch_k(tile + 2U);
          fetch_v(tile + 2U);
        }
        SharedBarrier();
      }
    };
    std::uint32_t tile = 0;
    for (; tile < plain_tiles; ++tile)
      step(std::false_type{}, tile);
    for (; tile < tiles; ++tile)
      step(std::true_type{}, tile);
  }

  if (!wave_live)
    return;
  const float denominator =
      sum + (sinks != nullptr ? __expf(sinks[head] - top) : 0.0F);
  const std::size_t out_at = static_cast<std::size_t>(row) * kWidth +
                             head * kHeadDim + dim_tile0 * 16U + half_id * 8U;
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    KeepOrder();
    v8f a = acc[t];
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i)
      a[i] = a[i] / denominator;
    // This lane holds the values 2 * i + half_id of a group of 16. Trade four
    // with the other lane of the row, then write eight in a row.
    float o[8];
#pragma unroll
    for (std::uint32_t i = 0; i < 4U; ++i) {
      const float other = Peer(low ? a[i + 4U] : a[i]);
      o[2U * i] = low ? a[i] : other;
      o[2U * i + 1U] = low ? other : a[i + 4U];
    }
    if (row_live) {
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

namespace {

template<std::uint32_t kHq, std::uint32_t kHkv, std::uint32_t kHeadDim>
bool Launch(const PromptRowsArgs& a, hipStream_t stream) {
  using Shape = PromptRowsShape<kHq, kHkv, kHeadDim>;
  const dim3 grid((a.batch + Shape::kQueries - 1U) / Shape::kQueries,
                  a.kv_heads * (kHq / kHkv / Shape::kHeads));
  PromptRowsAttention<kHq, kHkv, kHeadDim>
      <<<grid, Shape::kThreads, 0, stream>>>(
          a.q, a.gate, static_cast<const __half*>(a.k_packed),
          static_cast<const __half*>(a.v_packed), a.out, a.sinks, a.start_pos,
          a.batch, a.key_rows, a.value_rows, a.fast_edge);
  return !::superroc::hip_check::LaunchFailed();
}

}  // namespace

namespace {

template<std::uint32_t kHq, std::uint32_t kHkv, std::uint32_t kHeadDim>
bool Faster(std::uint32_t batch) {
  using Shape = PromptRowsShape<kHq, kHkv, kHeadDim>;
  if constexpr (Shape::kSplit == 1U)
    return true;
  // A block of 512 threads takes a whole compute unit, so blocks run in turns
  // of kUnits. The smaller blocks of the older kernel win where a turn stays
  // more than a quarter empty; up to one block per pair of units they do not.
  constexpr std::uint32_t kUnits = 40U;
  constexpr std::uint32_t kHeadBlocks = kHq / Shape::kHeads;
  const std::uint32_t blocks =
      (batch + Shape::kQueries - 1U) / Shape::kQueries * kHeadBlocks;
  const std::uint32_t turns = (blocks + kUnits - 1U) / kUnits;
  return blocks <= kUnits / 2U ||
         std::uint64_t{4} * batch * kHeadBlocks >
             std::uint64_t{3} * turns * kUnits * Shape::kQueries;
}

}  // namespace

bool PromptRowsAttentionIsFaster(std::uint32_t heads, std::uint32_t kv_heads,
                                 std::uint32_t head_dim, std::uint32_t batch) {
  if (head_dim == 256U && heads == 24U && kv_heads == 4U)
    return Faster<24, 4, 256>(batch);
  if (head_dim == 256U && heads == 16U && kv_heads == 2U)
    return Faster<16, 2, 256>(batch);
  if (head_dim == 128U && heads == 32U && (kv_heads == 2U || kv_heads == 4U))
    return Faster<32, 2, 128>(batch);
  return false;
}

bool LaunchPromptRowsAttention(const PromptRowsArgs& a, hipStream_t stream) {
  if (a.q == nullptr || a.k_packed == nullptr || a.v_packed == nullptr ||
      a.out == nullptr || a.batch == 0U || a.kv_heads == 0U) {
    return false;
  }
  const auto is = [&](std::uint32_t hq, std::uint32_t hkv, std::uint32_t hd) {
    return a.heads == hq && a.model_kv_heads == hkv && a.head_dim == hd;
  };
  if (is(24, 4, 256))
    return Launch<24, 4, 256>(a, stream);
  if (is(16, 2, 256))
    return Launch<16, 2, 256>(a, stream);
  if (is(32, 2, 128))
    return Launch<32, 2, 128>(a, stream);
  if (is(32, 4, 128))
    return Launch<32, 4, 128>(a, stream);
  return false;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
