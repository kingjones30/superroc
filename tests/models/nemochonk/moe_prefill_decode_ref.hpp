// The decode router's f16 math as a test reference (SPEC step 9): the score
// pass stages the token's activations in shared and runs one dot per expert
// against the engine's f16 gate copy — fmaf of the f32 activation against
// the converted f16 value, the decode kernel's lane-strided k accumulation
// and xor-tree wave sum — then the decode top-10 (ties to the lower expert
// id, weights p / sum p * 3.16). The prompt router's rechecked logits use
// the same math, so its selected ids and weights must match this
// reference's exactly. Included by the moe_prefill tests and benches; every
// including translation unit is built as HIP.

#ifndef SUPERROC_TESTS_MODELS_NEMOCHONK_MOE_PREFILL_DECODE_REF_HPP_
#define SUPERROC_TESTS_MODELS_NEMOCHONK_MOE_PREFILL_DECODE_REF_HPP_

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk/kernels/rocm/moe.hpp"

namespace superroc::models::nemochonk::rocm::moe_prefill_test {

constexpr std::uint32_t kLanes = 32;
constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kWarps = kThreads / kLanes;

__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

/// One block per token, one expert per warp iteration: the decode score
/// pass on the f16 gate copy. `prob` and `score` are [tokens][512].
__global__ void DecodeF16ScoreKernel(const float* __restrict__ sc,
                                      const std::uint16_t* __restrict__ gate_f16,
                                      const float* __restrict__ bias,
                                      float* __restrict__ prob,
                                      float* __restrict__ score) {
  __shared__ float scs[kMoeRouterIn];
  const std::uint32_t t = blockIdx.x;
  const float* row = sc + static_cast<std::size_t>(t) * kMoeRouterIn;
  for (std::uint32_t i = threadIdx.x; i < kMoeRouterIn; i += blockDim.x) {
    scs[i] = row[i];
  }
  __syncthreads();
  const std::uint32_t warp = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  for (std::uint32_t e = warp; e < kMoeExperts; e += kWarps) {
    const auto* g = reinterpret_cast<const __half*>(
        gate_f16 + static_cast<std::size_t>(e) * kMoeRouterIn);
    float acc = 0.0f;
    for (std::uint32_t d = lane; d < kMoeRouterIn; d += kLanes) {
      acc = fmaf(scs[d], __half2float(g[d]), acc);
    }
    const float total = WaveSum(acc);
    if (lane == 0) {
      const std::size_t at = static_cast<std::size_t>(t) * kMoeExperts + e;
      const float p = Sigmoid(total);
      prob[at] = p;
      score[at] = p + bias[e];
    }
  }
}

/// One block per token: ten rounds each pick the largest unused score, ties
/// to the lower expert id; weights close over p / sum p * 3.16.
__global__ void DecodeTopKKernel(const float* __restrict__ prob,
                                 const float* __restrict__ score,
                                 std::int32_t* __restrict__ ids,
                                 float* __restrict__ weights) {
  __shared__ float s_prob[kMoeExperts];
  __shared__ float s_score[kMoeExperts];
  __shared__ std::uint8_t s_used[kMoeExperts];
  __shared__ float s_val[kWarps];
  __shared__ std::int32_t s_idx[kWarps];
  __shared__ std::int32_t s_ids[kMoeTopK];
  const std::uint32_t t = blockIdx.x;
  const float* p_row = prob + static_cast<std::size_t>(t) * kMoeExperts;
  const float* s_row = score + static_cast<std::size_t>(t) * kMoeExperts;
  for (std::uint32_t e = threadIdx.x; e < kMoeExperts; e += blockDim.x) {
    s_prob[e] = p_row[e];
    s_score[e] = s_row[e];
    s_used[e] = 0;
  }
  __syncthreads();
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t warp = threadIdx.x / kLanes;
  for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
    float best = -INFINITY;
    std::int32_t best_i = -1;
    for (std::uint32_t o = 0; o < kMoeExperts / kThreads; ++o) {
      const std::uint32_t e = threadIdx.x + o * kThreads;
      if (s_used[e] != 0) {
        continue;
      }
      const float v = s_score[e];
      if (v > best || (v == best && (best_i < 0 ||
                                     static_cast<std::int32_t>(e) < best_i))) {
        best = v;
        best_i = static_cast<std::int32_t>(e);
      }
    }
    for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
      const float ov = __shfl_down(best, offset);
      const std::int32_t oi = __shfl_down(best_i, offset);
      if (ov > best ||
          (ov == best && oi >= 0 && (best_i < 0 || oi < best_i))) {
        best = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = best;
      s_idx[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float top = s_val[0];
      std::int32_t top_i = s_idx[0];
      for (std::uint32_t w = 1; w < kWarps; ++w) {
        if (s_val[w] > top ||
            (s_val[w] == top && s_idx[w] >= 0 &&
             (top_i < 0 || s_idx[w] < top_i))) {
          top = s_val[w];
          top_i = s_idx[w];
        }
      }
      s_ids[k] = top_i;
      if (top_i >= 0) {
        s_used[static_cast<std::uint32_t>(top_i)] = 1;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
      if (s_ids[k] >= 0) {
        sum += s_prob[static_cast<std::uint32_t>(s_ids[k])];
      }
    }
    const float norm = sum > 0.0f ? kMoeWeightsScale / sum : 0.0f;
    std::int32_t* out_ids = ids + static_cast<std::size_t>(t) * kMoeTopK;
    float* out_w = weights + static_cast<std::size_t>(t) * kMoeTopK;
    for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
      const std::uint32_t e =
          static_cast<std::uint32_t>(s_ids[k] >= 0 ? s_ids[k] : 0);
      out_ids[k] = static_cast<std::int32_t>(e);
      out_w[k] = s_prob[e] * norm;
    }
  }
}

/// The decode router's f16 math over `tokens` tokens: fills prob/score
/// ([tokens][512] each) and the selected ids/weights ([tokens][10]).
inline bool MoeDecodeF16Router(const float* sc,
                               const std::uint16_t* gate_f16,
                               const float* bias, float* prob, float* score,
                               std::int32_t* ids, float* weights,
                               std::uint32_t tokens, hipStream_t stream) {
  if (sc == nullptr || gate_f16 == nullptr || bias == nullptr ||
      prob == nullptr || score == nullptr || ids == nullptr ||
      weights == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(DecodeF16ScoreKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, sc, gate_f16, bias, prob, score);
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  hipLaunchKernelGGL(DecodeTopKKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, prob, score, ids, weights);
  return hipGetLastError() == hipSuccess;
}

}  // namespace superroc::models::nemochonk::rocm::moe_prefill_test

#endif  // SUPERROC_TESTS_MODELS_NEMOCHONK_MOE_PREFILL_DECODE_REF_HPP_
