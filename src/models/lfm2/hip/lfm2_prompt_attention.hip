// LFM2 prompt attention for long contexts: 32 query heads, 8 key / value
// heads, 64 values per head, over the fp16 token-major cache.
//
// One block of eight waves serves 64 prompt rows x the four query heads that
// share a key / value head, so every key and value it reads serves 256 rows
// of the score matrix. A wave owns 16 prompt rows x 2 query heads and does all
// their work in registers. The matrix products are laid out so that a lane
// owns one prompt row from the score to the output:
//   scores[key][row]  = K x Q^T   (lane r of the wave holds the keys of row r)
//   output[dim][row] += V^T x P^T (lane r of the wave holds the values of row
//   r)
// The softmax of a row then needs no shared memory and no barrier, only one
// exchange between the two lanes of a row. Shared memory holds the keys and
// the transposed values, in two buffers of 32 keys: while the waves compute on
// one, the next 32 keys are on their way from memory into registers, and one
// barrier per 32 keys swaps the buffers.
//
// The result of a row does not depend on how the prompt is cut into passes:
// blocks begin at fixed places in the context, and the one tile of 16 keys
// that a row does not see whole is added in fp32.
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/core/amd/wmma.hpp"
#include "src/models/lfm2/hip/lfm2_kernels.hpp"

namespace superroc::hip {
namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v2h = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;
using v4u =
    __attribute__((__vector_size__(4 * sizeof(std::uint32_t)))) std::uint32_t;
using v8u =
    __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;

constexpr std::uint32_t kPaHeads = 32U;
constexpr std::uint32_t kPaKvHeads = 8U;
constexpr std::uint32_t kPaHeadDim = 64U;
constexpr std::uint32_t kPaGroup = kPaHeads / kPaKvHeads;
constexpr std::uint32_t kPaRows = 64U;  // prompt rows per block
constexpr std::uint32_t kPaKeys = 32U;  // keys per buffer
constexpr std::uint32_t kPaTiles = kPaHeadDim / 16U;
constexpr std::uint32_t kPaKeyTiles = kPaKeys / 16U;
constexpr std::uint32_t kPaAttnWidth = kPaHeads * kPaHeadDim;
constexpr std::uint32_t kPaKvWidth = kPaKvHeads * kPaHeadDim;
// The row padding spreads the 16-byte reads of a wave over the memory banks.
constexpr std::uint32_t kPaKStride = kPaHeadDim + 8U;
constexpr std::uint32_t kPaVStride = kPaKeys + 8U;
constexpr float kPaQScale = 0.125F;  // 1/sqrt(64), exact in fp16
constexpr float kPaLog2E = 1.4426950408889634F;
// Weights enter the fp16 product times 2^15: the largest is 32768, and the
// small ones, which add up over a long context, keep their bits.
constexpr float kPaWeightBits = 15.0F;

static_assert(kPaGroup == 4U, "a wave serves two of the four query heads");
static_assert(kPaKeys * kPaHeadDim == 256U * 8U,
              "each lane carries 16 bytes of keys and of values per buffer");

__device__ __forceinline__ v16h PaLoad(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// The value of the same lane in the other half of the wave.
__device__ __forceinline__ std::uint32_t PaPeer(std::uint32_t x) {
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xfedcba98U, false,
                                      false);
}
__device__ __forceinline__ float PaPeer(float x) {
  return __builtin_bit_cast(float,
                            PaPeer(__builtin_bit_cast(std::uint32_t, x)));
}

// Orders shared memory only, so loads from global memory stay in flight.
__device__ __forceinline__ void PaBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__launch_bounds__(256, 8) __global__ void Lfm2PromptAttentionKernel(
    const float* __restrict__ q, const __half* __restrict__ k_layer,
    const __half* __restrict__ v_layer, float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch) {
  __shared__ __align__(16) __half k_lds[2][kPaKeys][kPaKStride];
  __shared__ __align__(16) __half v_lds[2][kPaHeadDim][kPaVStride];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  // The same in every lane of a wave, so it and what follows from it live in
  // scalar registers.
  const std::uint32_t wave =
      static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 5U));
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  // The eight key / value heads of a row range are neighbouring blocks, so
  // whole cache rows are read at once; the longest ranges start first.
  const std::uint32_t kv_head = blockIdx.x;
  // Blocks begin at multiples of 64 in the context, wherever the prompt was
  // cut, so a wave serves the rows 16 * own_tile to 16 * own_tile + 15.
  const std::uint32_t block_first =
      (start_pos / kPaRows + gridDim.y - 1U - blockIdx.y) * kPaRows;
  const std::uint32_t wave_first = block_first + (wave & 3U) * 16U;
  const std::uint32_t own_tile = wave_first / 16U;
  const std::uint32_t head0 = kv_head * kPaGroup + (wave >> 2U) * 2U;
  const std::uint32_t context_end = start_pos + batch;
  const bool wave_live =
      wave_first < context_end && wave_first + 16U > start_pos;
  const std::uint32_t pos = wave_first + sub;
  const bool row_live = pos >= start_pos && pos < context_end;
  // Lanes before the first row and past the last one compute with the first
  // row and write nothing.
  const std::uint32_t row = row_live ? pos - start_pos : 0U;
  const std::uint32_t block_end =
      block_first + kPaRows < context_end ? block_first + kPaRows : context_end;
  const std::uint32_t steps = (block_end + kPaKeys - 1U) / kPaKeys;

  v16h q_frag[2][kPaTiles];
#pragma unroll
  for (std::uint32_t h = 0; h < 2U; ++h) {
    const auto* src = reinterpret_cast<const float4*>(
        q + static_cast<std::size_t>(row) * kPaAttnWidth +
        static_cast<std::size_t>(head0 + h) * kPaHeadDim);
#pragma unroll
    for (std::uint32_t t = 0; t < kPaTiles; ++t) {
#pragma unroll
      for (std::uint32_t j = 0; j < 4U; ++j) {
        const float4 f = src[t * 4U + j];
        q_frag[h][t][j * 4U + 0U] = static_cast<_Float16>(f.x * kPaQScale);
        q_frag[h][t][j * 4U + 1U] = static_cast<_Float16>(f.y * kPaQScale);
        q_frag[h][t][j * 4U + 2U] = static_cast<_Float16>(f.z * kPaQScale);
        q_frag[h][t][j * 4U + 3U] = static_cast<_Float16>(f.w * kPaQScale);
      }
    }
  }

  // Keys: a wave reads four whole 128-byte rows. Values: a lane reads eight
  // values of its own key, so the transposing stores hit different banks. Keys
  // past the prompt read the last one; the causal mask drops them.
  const __half* k_head = k_layer + kv_head * kPaHeadDim;
  const __half* v_head = v_layer + kv_head * kPaHeadDim + wave * 8U;
  const std::uint32_t last_key = context_end - 1U;
  v4u k_next;
  v4u v_next;
  const auto fetch = [&](std::uint32_t step) {
    const std::uint32_t k_key = step * kPaKeys + (tid >> 3U);
    const std::uint32_t v_key = step * kPaKeys + lane;
    k_next = *reinterpret_cast<const v4u*>(
        k_head +
        static_cast<std::size_t>(k_key < last_key ? k_key : last_key) *
            kPaKvWidth +
        (tid & 7U) * 8U);
    v_next = *reinterpret_cast<const v4u*>(
        v_head + static_cast<std::size_t>(v_key < last_key ? v_key : last_key) *
                     kPaKvWidth);
  };
  // Inside a tile of 16 keys the even ones come first: that is the order in
  // which the two lanes of a row hold their weights.
  const std::uint32_t v_col =
      (lane & 16U) + ((lane & 15U) >> 1U) + ((lane & 1U) << 3U);
  const auto stage = [&](std::uint32_t buffer) {
    *reinterpret_cast<v4u*>(&k_lds[buffer][tid >> 3U][(tid & 7U) * 8U]) =
        k_next;
#pragma unroll
    for (std::uint32_t j = 0; j < 4U; ++j) {
      auto* lo = reinterpret_cast<std::uint16_t*>(
          &v_lds[buffer][wave * 8U + 2U * j][v_col]);
      auto* hi = reinterpret_cast<std::uint16_t*>(
          &v_lds[buffer][wave * 8U + 2U * j + 1U][v_col]);
      *lo = static_cast<std::uint16_t>(v_next[j]);
      *hi = static_cast<std::uint16_t>(v_next[j] >> 16U);
    }
  };

  v8f acc[2][kPaTiles] = {};
  float top[2] = {-INFINITY, -INFINITY};
  float sum[2] = {0.0F, 0.0F};

  fetch(0U);
  stage(0U);
  PaBarrier();
  if (steps > 1U) {
    fetch(1U);
  }

  // s[h][i] is the score of key 16 * tile + 2 * i + half_id for this lane's
  // row. It becomes the weight of that key.
  const auto weigh = [&](std::uint32_t h, v8f& s) {
    float best = s[0];
#pragma unroll
    for (std::uint32_t i = 1; i < 8U; ++i) {
      best = fmaxf(best, s[i]);
    }
    best = fmaxf(best, PaPeer(best));
    if (best > top[h]) {
      // A new largest score: bring what is summed so far to its scale.
      const float scale = __builtin_amdgcn_exp2f((top[h] - best) * kPaLog2E);
      top[h] = best;
      sum[h] *= scale;
#pragma unroll
      for (std::uint32_t t = 0; t < kPaTiles; ++t) {
        acc[h][t] *= scale;
      }
    }
    const float bias = kPaWeightBits - top[h] * kPaLog2E;
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i) {
      s[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(s[i], kPaLog2E, bias));
      sum[h] += s[i];
    }
  };
  // The two lanes of a row hold the weights of its even and of its odd keys:
  // trade them, so both have all sixteen, in half precision.
  const auto half_weights = [&](const v8f& s) {
    v8u words;
#pragma unroll
    for (std::uint32_t j = 0; j < 4U; ++j) {
      const v2h pair = {static_cast<_Float16>(s[2U * j]),
                        static_cast<_Float16>(s[2U * j + 1U])};
      const std::uint32_t own = __builtin_bit_cast(std::uint32_t, pair);
      const std::uint32_t other = PaPeer(own);
      words[j] = half_id == 0U ? own : other;
      words[j + 4U] = half_id == 0U ? other : own;
    }
    return __builtin_bit_cast(v16h, words);
  };

  for (std::uint32_t step = 0; step < steps; ++step) {
    const std::uint32_t buffer = step & 1U;
#pragma unroll
    for (std::uint32_t kt = 0; kt < kPaKeyTiles; ++kt) {
      // The tiles before the wave's own: all its rows see all their keys.
      if (step * kPaKeyTiles + kt >= own_tile || !wave_live) {
        continue;
      }
      v8f s[2] = {};
#pragma unroll
      for (std::uint32_t t = 0; t < kPaTiles; ++t) {
        const v16h k_frag = PaLoad(&k_lds[buffer][kt * 16U + sub][t * 16U]);
        s[0] = SR_WMMA_F16(k_frag, q_frag[0][t], s[0]);
        s[1] = SR_WMMA_F16(k_frag, q_frag[1][t], s[1]);
      }
      // Holds back the loads of the values, which else take registers that
      // the scores still need.
      asm volatile("" : "+v"(s[0]), "+v"(s[1]) : : "memory");
      weigh(0U, s[0]);
      weigh(1U, s[1]);
      const v16h p_frag[2] = {half_weights(s[0]), half_weights(s[1])};
#pragma unroll
      for (std::uint32_t t = 0; t < kPaTiles; ++t) {
        const v16h v_frag = PaLoad(&v_lds[buffer][t * 16U + sub][kt * 16U]);
        acc[0][t] = SR_WMMA_F16(v_frag, p_frag[0], acc[0][t]);
        acc[1][t] = SR_WMMA_F16(v_frag, p_frag[1], acc[1][t]);
      }
    }
    if (step + 1U < steps) {
      // The other buffer held the keys before these: no wave reads it now.
      stage(buffer ^ 1U);
      PaBarrier();
      if (step + 2U < steps) {
        fetch(step + 2U);
      }
    }
  }

  if (!wave_live) {
    return;
  }
  // Last the wave's own tile, in which its rows end; the two buffers now hold
  // the 64 keys of the block's rows. The matrix instruction aligns a sum by
  // the size of all its products, also of those with weight zero, so the
  // values of keys that a row does not see would move its last bits, and with
  // them the place where a prompt is cut into passes. These sums run in fp32,
  // where a weight of zero adds nothing.
  const std::uint32_t own_buffer = (own_tile / kPaKeyTiles) & 1U;
  const std::uint32_t own_col = (own_tile % kPaKeyTiles) * 16U;
#pragma unroll
  for (std::uint32_t h = 0; h < 2U; ++h) {
    v8f s = {};
#pragma unroll
    for (std::uint32_t t = 0; t < kPaTiles; ++t) {
      const v16h k_frag = PaLoad(&k_lds[own_buffer][own_col + sub][t * 16U]);
      s = SR_WMMA_F16(k_frag, q_frag[h][t], s);
      asm volatile("" : "+v"(s) : : "memory");
    }
#pragma unroll
    for (std::uint32_t i = 0; i < 8U; ++i) {
      if (2U * i + half_id > sub) {
        s[i] = -INFINITY;
      }
    }
    weigh(h, s);
    const v16h weight = half_weights(s);
#pragma unroll
    for (std::uint32_t t = 0; t < kPaTiles; ++t) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i) {
        // The values of one dimension, in the order of the weights. The two
        // clobbers keep the compiler from working on many of them at once.
        asm volatile("" : : : "memory");
        const v16h value =
            PaLoad(&v_lds[own_buffer][t * 16U + 2U * i + half_id][own_col]);
        float a = acc[h][t][i];
#pragma unroll
        for (std::uint32_t j = 0; j < 16U; ++j) {
          a = __builtin_fmaf(static_cast<float>(weight[j]),
                             static_cast<float>(value[j]), a);
        }
        asm volatile("" : "+v"(a) : : "memory");
        acc[h][t][i] = a;
      }
    }
  }
#pragma unroll
  for (std::uint32_t h = 0; h < 2U; ++h) {
    const float inv = 1.0F / (sum[h] + PaPeer(sum[h]));
    auto* dst = reinterpret_cast<float4*>(
        out + static_cast<std::size_t>(row) * kPaAttnWidth +
        static_cast<std::size_t>(head0 + h) * kPaHeadDim + half_id * 8U);
#pragma unroll
    for (std::uint32_t t = 0; t < kPaTiles; ++t) {
      // This lane holds the values 2 * i + half_id of a group of 16. Trade
      // four with the other lane of the row, then write eight in a row.
      const v8f a = acc[h][t] * inv;
      float o[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 4U; ++i) {
        const float other = PaPeer(half_id == 0U ? a[i + 4U] : a[i]);
        o[2U * i] = half_id == 0U ? a[i] : other;
        o[2U * i + 1U] = half_id == 0U ? other : a[i + 4U];
      }
      if (row_live) {
        dst[t * 4U] = make_float4(o[0], o[1], o[2], o[3]);
        dst[t * 4U + 1U] = make_float4(o[4], o[5], o[6], o[7]);
      }
    }
  }
}

}  // namespace

Lfm2LaunchStatus LaunchLfm2PromptAttention64(
    const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
    float* out, std::uint32_t layer, std::uint32_t start_pos,
    std::uint32_t batch, std::uint32_t max_ctx, hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      out == nullptr) {
    return {false, "lfm2 prompt attention refused: null pointer"};
  }
  if (batch == 0 || start_pos >= max_ctx || batch > max_ctx - start_pos) {
    return {false, "lfm2 prompt attention refused: range"};
  }
  const std::size_t plane =
      static_cast<std::size_t>(max_ctx) * kPaKvHeads * kPaHeadDim * layer;
  const auto* k = reinterpret_cast<const __half*>(k_cache) + plane;
  const auto* v = reinterpret_cast<const __half*>(v_cache) + plane;
  // Blocks of 64 rows that begin at multiples of 64 in the context.
  const std::uint32_t blocks =
      (start_pos + batch - 1U) / kPaRows - start_pos / kPaRows + 1U;
  const dim3 grid(kPaKvHeads, blocks);
  Lfm2PromptAttentionKernel<<<grid, 256, 0, stream>>>(q, k, v, out, start_pos,
                                                      batch);
  if (hipGetLastError() != hipSuccess) {
    return {false, "lfm2 prompt attention launch failed"};
  }
  return {true, nullptr};
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
