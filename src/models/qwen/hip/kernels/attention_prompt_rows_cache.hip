// Prompt attention straight from the position-major FP16 cache, for 32 query
// and 4 key / value heads of 128 values, with each row in one wave.
//
// The layout is that of attention_prompt_rows.hip in blocks of 16 waves: four
// query heads x 64 prompt rows of one key / value head. A block reads each key
// and value once for all of them and needs one barrier per 32 keys. The
// arithmetic is that of attention_wmma.hip with SUPERROC_ATTN_FASTEDGE=1.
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
// Eight more halves per tile keep the stores of one key row, which go to eight
// different tiles, off a single bank.
constexpr std::uint32_t kTile = 264U;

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

constexpr std::uint32_t kHq = 32U;
constexpr std::uint32_t kHkv = 4U;
constexpr std::uint32_t kHeadDim = 128U;
constexpr std::uint32_t kWidth = kHq * kHeadDim;
constexpr std::uint32_t kStride = kHkv * kHeadDim;
constexpr std::uint32_t kThreads = 512U;
constexpr std::uint32_t kHeads = 4U;     // query heads per block
constexpr std::uint32_t kQueries = 64U;  // prompt rows per block
constexpr std::uint32_t kGroupKeys = 32U;
constexpr std::uint32_t kTiles = kHeadDim / 16U;

}  // namespace

// External linkage, so that profiles show the kernel's name. `Out` is float, or
// __half for the same values as the next product reads them.
template<typename Out>
__launch_bounds__(512, 8) __global__
    void PromptRowsCacheAttention(const float* __restrict__ q,
                                  const __half* __restrict__ k_cache,
                                  const __half* __restrict__ v_cache,
                                  Out* __restrict__ out,
                                  const float* __restrict__ sinks,
                                  std::uint32_t start_pos,
                                  std::uint32_t batch) {
  // Two buffers of two 16-key tiles.
  __shared__ __align__(16) __half k_lds[2][2][kTiles * kTile];
  __shared__ __align__(16) __half v_lds[2][2][kTiles * kTile];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const bool low = half_id == 0U;
  // The same in every lane of a wave: what follows from it needs no vector
  // registers.
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5U);

  const std::uint32_t kv_head = blockIdx.y / (kHq / kHkv / kHeads);
  const std::uint32_t head = blockIdx.y * kHeads + wave % kHeads;
  const std::uint32_t block_row0 = blockIdx.x * kQueries;
  const std::uint32_t row0 = block_row0 + wave / kHeads * 16U;
  const std::uint32_t length = start_pos + batch;
  const bool wave_live = row0 < batch;
  const bool row_live = row0 + sub < batch;
  // Lanes past the last row repeat it and write nothing.
  const std::uint32_t row = row_live ? row0 + sub : batch - 1U;
  const std::uint32_t pos = start_pos + row;
  const std::uint32_t first_pos = start_pos + block_row0;
  const std::uint32_t block_end =
      first_pos + kQueries < length ? first_pos + kQueries : length;
  const std::uint32_t tiles = (block_end + 15U) / 16U;
  const std::uint32_t groups = (block_end + kGroupKeys - 1U) / kGroupKeys;
  // Every row of the block sees the first `plain` groups of 32 keys.
  const std::uint32_t plain = (first_pos + 1U) / kGroupKeys;

  // 1/sqrt(128) as a factor FP16 holds exactly, times an FP32 factor.
  constexpr float kQScale = 0.0625F;
  constexpr float kScoreScale = 1.4142135623730951F;
  v16h q_frag[kTiles];
  {
    const auto* src = reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(wave_live ? row : 0U) * kWidth +
        head * kHeadDim);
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

  // --- Staging: 16 bytes of keys and of values per thread and group. A key
  // past the prompt repeats the last one; the causal mask drops it.
  const __half* k_head = k_cache + kv_head * kHeadDim;
  const __half* v_head = v_cache + kv_head * kHeadDim;
  v4u k_next = {};
  v4u v_next = {};
  const auto in_prompt = [&](std::uint32_t key) {
    return static_cast<std::size_t>(key < length ? key : length - 1U);
  };
  // The lane's place, computed anew at every use: kept across the loop, the
  // addresses below would take registers that the tiles need.
  const auto place = [&] {
    std::uint32_t at = lane;
    asm volatile("" : "+v"(at));
    return at;
  };
  const auto fetch_k = [&](std::uint32_t group) {
    const std::uint32_t at = place();
    k_next = reinterpret_cast<const v4u*>(
        k_head + in_prompt(group * kGroupKeys + 2U * wave + at / 16U) *
                     kStride)[at % 16U];
  };
  const auto stage_k = [&](std::uint32_t buffer) {
    const std::uint32_t at = place();
    *reinterpret_cast<v4u*>(
        &k_lds[buffer][wave / 8U][at % 16U / 2U * kTile + at % 2U * kTileHalf +
                                  (2U * wave + at / 16U) % 16U * 8U]) = k_next;
  };
  // Values: a lane per key, so that neighbouring lanes can trade halves
  // and each store two keys of one dimension as a word.
  const std::uint32_t v_tile = wave / 8U;
  const auto fetch_v = [&](std::uint32_t group) {
    const std::uint32_t at = place();
    const std::uint32_t v_piece = wave % 8U * 32U + at;
    v_next = reinterpret_cast<const v4u*>(
        v_head + in_prompt((group * 2U + v_tile) * 16U + at % 16U) *
                     kStride)[v_piece / 16U];
  };
  const auto stage_v = [&](std::uint32_t buffer, std::uint32_t group) {
    __half* tile = v_lds[buffer][v_tile];
    const std::uint32_t at = place();
    const std::uint32_t v_piece = wave % 8U * 32U + at;
    const std::uint32_t v_key = at % 16U;
    if ((group + 1U) * kGroupKeys > length) {
      // A key past the prompt is zero: a matrix instruction can round
      // differently when its zero weight meets another value.
      const bool dead = (group * 2U + v_tile) * 16U + v_key >= length;
#pragma unroll
      for (std::uint32_t w = 0; w < 4U; ++w)
        v_next[w] = dead ? 0U : v_next[w];
    }
    const bool odd = (v_key & 1U) != 0U;
#pragma unroll
    for (std::uint32_t w = 0; w < 4U; ++w) {
      const std::uint32_t own = v_next[w];
      const auto partner = static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
          static_cast<int>(own), 0xB1, 0xF, 0xF, false));
      const std::uint32_t pair =
          odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
              : __builtin_amdgcn_perm(partner, own, 0x05040100U);
      const std::uint32_t dim = v_piece / 16U * 8U + 2U * w + (odd ? 1U : 0U);
      *reinterpret_cast<std::uint32_t*>(
          &tile[dim / 16U * kTile + v_key / 8U * kTileHalf + dim % 16U * 8U +
                (v_key & 6U)]) = pair;
    }
  };

  v8f acc[kTiles] = {};
  float top = -INFINITY;
  float sum = 0.0F;

  const auto step = [&](auto edge, std::uint32_t buffer, std::uint32_t half,
                        std::uint32_t key0) __attribute__((always_inline)) {
    constexpr bool kEdge = decltype(edge)::value;
    const __half* k_tile = k_lds[buffer][half];
    const __half* v_tile_lds = v_lds[buffer][half];
    const auto fragment = [&](const __half* tile, std::uint32_t t) {
      return LoadTileRow(&tile[t * kTile + sub * 8U]);
    };
    // The two halves of the dimensions are two chains, summed at the end.
    v8f chain[2] = {};
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; t += 2U) {
      const std::uint32_t d = t / 2U;
      const v16h k0 = fragment(k_tile, d);
      const v16h k1 = fragment(k_tile, d + 4U);
      chain[0] = SR_WMMA_F16(k0, q_frag[d], chain[0]);
      chain[1] = SR_WMMA_F16(k1, q_frag[d + 4U], chain[1]);
      KeepOrder();
    }
    float mine[8];
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i) {
      // Two rounded products, then their sum: no fused multiply-add.
      float x = chain[0][i] * kScoreScale;
      float y = chain[1][i] * kScoreScale;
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
    if constexpr (kEdge) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i) {
        const std::uint32_t key = key0 + 8U * half_id + i;
        s[i] = key <= pos ? s[i] : -INFINITY;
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
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; t += 2U) {
      const v16h v0 = fragment(v_tile_lds, t);
      const v16h v1 = fragment(v_tile_lds, t + 1U);
      acc[t] = SR_WMMA_F16(v0, p_frag, acc[t]);
      acc[t + 1U] = SR_WMMA_F16(v1, p_frag, acc[t + 1U]);
      // Done here: the compiler moves these past the barrier otherwise.
      asm volatile("" : "+v"(acc[t]), "+v"(acc[t + 1U]));
      KeepOrder();
    }
  };

  // --- The sweep. One buffer is computed on while the other one fills.
  fetch_k(0U);
  fetch_v(0U);
  stage_k(0U);
  stage_v(0U, 0U);
  fetch_k(1U);
  fetch_v(1U);
  SharedBarrier();
  const auto sweep = [&](auto edge, std::uint32_t from,
                         std::uint32_t to) __attribute__((always_inline)) {
    for (std::uint32_t group = from; group < to; ++group) {
      const std::uint32_t buffer = group & 1U;
      const std::uint32_t halves =
          !decltype(edge)::value || group * 2U + 1U < tiles ? 2U : 1U;
#pragma clang loop unroll(disable)
      for (std::uint32_t half = 0; half < halves; ++half)
        step(edge, buffer, half, group * kGroupKeys + half * 16U);
      // The other buffer held the keys before these: no wave reads it now.
      stage_k(buffer ^ 1U);
      stage_v(buffer ^ 1U, group + 1U);
      fetch_k(group + 2U);
      fetch_v(group + 2U);
      SharedBarrier();
    }
  };
  sweep(std::false_type{}, 0U, plain);
  sweep(std::true_type{}, plain, groups);

  if (!wave_live)
    return;
  const float denominator =
      sum + (sinks != nullptr ? __expf(sinks[head] - top) : 0.0F);
  const std::size_t out_at =
      static_cast<std::size_t>(row) * kWidth + head * kHeadDim + half_id * 8U;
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
      if constexpr (std::is_same_v<Out, float>) {
        auto* dst = reinterpret_cast<float4*>(out + at);
        dst[0] = make_float4(o[0], o[1], o[2], o[3]);
        dst[1] = make_float4(o[4], o[5], o[6], o[7]);
      } else {
        __half h[8];
#pragma unroll
        for (std::uint32_t i = 0; i < 8U; ++i)
          h[i] = __float2half_rn(o[i]);
        *reinterpret_cast<uint4*>(out + at) = __builtin_bit_cast(uint4, h);
      }
    }
  }
}

bool LaunchPromptRowsCacheAttention(const float* q, const void* k_cache,
                                    const void* v_cache, void* out,
                                    const float* sinks, std::uint32_t start_pos,
                                    std::uint32_t batch, hipStream_t stream,
                                    bool half_out) {
  const dim3 grid((batch + kQueries - 1U) / kQueries, kHq / kHeads);
  const auto* k = static_cast<const __half*>(k_cache);
  const auto* v = static_cast<const __half*>(v_cache);
  if (half_out) {
    PromptRowsCacheAttention<__half><<<grid, kThreads, 0, stream>>>(
        q, k, v, static_cast<__half*>(out), sinks, start_pos, batch);
  } else {
    PromptRowsCacheAttention<float><<<grid, kThreads, 0, stream>>>(
        q, k, v, static_cast<float*>(out), sinks, start_pos, batch);
  }
  return !::superroc::hip_check::LaunchFailed();
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
