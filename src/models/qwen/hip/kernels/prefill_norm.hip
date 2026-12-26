#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/qwen/hip/kernels/held_row_norm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"
#include "src/core/hip_launch_check.hpp"

namespace superroc::hip {

template<std::size_t CachedDim = 0>
__global__ void BatchedRMSNormKernel(const float* __restrict__ x,
                                     const float* __restrict__ weight,
                                     float* __restrict__ out,
                                     hip_bfloat16* __restrict__ out_bf16,
                                     std::size_t batch_size, std::size_t dim,
                                     float eps) {
  const std::size_t b = blockIdx.x;
  if (b >= batch_size) {
    return;
  }

  const std::size_t tid = threadIdx.x;
  const std::size_t block_size = blockDim.x;
  const float* in_row = x + (b * dim);
  float* out_row = (out != nullptr) ? out + (b * dim) : nullptr;
  hip_bfloat16* out_bf16_row =
      (out_bf16 != nullptr) ? out_bf16 + (b * dim) : nullptr;

  static_assert(CachedDim % 256 == 0);
  constexpr std::size_t cached_items = CachedDim == 0 ? 1 : CachedDim / 256;
  float values[cached_items];
  float weights[cached_items];
  float sum_sq = 0.0F;
  if constexpr (CachedDim != 0) {
#pragma unroll
    for (std::size_t item = 0; item < cached_items; ++item) {
      const std::size_t i = tid + item * 256;
      const float val = in_row[i];
      values[item] = val;
      weights[item] = weight != nullptr ? weight[i] : 1.0F;
      // Unrolling must retain the generic loop's fused accumulation.
      sum_sq = __fmaf_rn(val, val, sum_sq);
    }
  } else {
    for (std::size_t i = tid; i < dim; i += block_size) {
      const float val = in_row[i];
      sum_sq += val * val;
    }
  }

  __shared__ float s_sum[256];
  s_sum[tid] = sum_sq;
  __syncthreads();

  for (std::size_t stride = block_size / 2;
       stride > (CachedDim != 0 ? 16U : 0U); stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  if constexpr (CachedDim != 0) {
    // Finish the same descending tree in its first wave.
    if (tid < 32) {
      float sum = s_sum[tid];
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down(sum, offset);
      }
      if (tid == 0)
        s_sum[0] = sum;
    }
    __syncthreads();
  }

  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);

  if constexpr (CachedDim != 0) {
#pragma unroll
    for (std::size_t item = 0; item < cached_items; ++item) {
      const std::size_t i = tid + item * 256;
      const float normed = (values[item] * inv_rms) * weights[item];
      if (out_row != nullptr)
        out_row[i] = normed;
      if (out_bf16_row != nullptr)
        out_bf16_row[i] = hip_bfloat16(normed);
    }
  } else {
    for (std::size_t i = tid; i < dim; i += block_size) {
      const float w = (weight != nullptr) ? weight[i] : 1.0F;
      const float normed = (in_row[i] * inv_rms) * w;
      if (out_row != nullptr)
        out_row[i] = normed;
      if (out_bf16_row != nullptr)
        out_bf16_row[i] = hip_bfloat16(normed);
    }
  }
}

void LaunchBatchedRMSNorm(const float* x, const float* weight, float* out,
                          void* out_bf16, std::size_t batch_size,
                          std::size_t dim, float eps, hipStream_t stream) {
  // Verification and draft rows can retain the hidden vector across the
  // reduction. Large prefill batches keep the generic occupancy profile.
  if (batch_size <= 64 && TryLaunchHeldRMSNorm(x, weight, out, out_bf16,
                                               batch_size, dim, eps, stream)) {
    return;
  }
  if (dim == 5120 && batch_size <= 64) {
    BatchedRMSNormKernel<5120><<<batch_size, 256, 0, stream>>>(
        x, weight, out, static_cast<hip_bfloat16*>(out_bf16), batch_size, dim,
        eps);
    SUPERROC_CHECK_LAUNCH("BatchedRMSNormKernel<5120>");
    return;
  }
  BatchedRMSNormKernel<><<<batch_size, 256, 0, stream>>>(
      x, weight, out, static_cast<hip_bfloat16*>(out_bf16), batch_size, dim,
      eps);
  SUPERROC_CHECK_LAUNCH("BatchedRMSNormKernel<>");
}

__global__ void BatchedPerHeadRMSNormKernel(const float* __restrict__ x,
                                            const float* __restrict__ weight,
                                            float* __restrict__ out,
                                            std::size_t batch_size,
                                            std::uint32_t num_heads,
                                            std::uint32_t head_dim, float eps) {
  const std::size_t b = blockIdx.y;
  const std::uint32_t h = blockIdx.x;
  if (b >= batch_size || h >= num_heads)
    return;

  const std::size_t tid = threadIdx.x;
  const std::size_t head_total = static_cast<std::size_t>(num_heads) * head_dim;
  const float* x_head =
      x + (b * head_total) + (static_cast<std::size_t>(h) * head_dim);
  float* out_head =
      out + (b * head_total) + (static_cast<std::size_t>(h) * head_dim);

  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float val = x_head[i];
    sum_sq += val * val;
  }

  __shared__ float s_sum[256];
  s_sum[tid] = sum_sq;
  __syncthreads();

  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }

  const float mean_sq = s_sum[0] / static_cast<float>(head_dim);
  const float inv_rms = rsqrtf(mean_sq + eps);

  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    out_head[i] = (x_head[i] * inv_rms) * w;
  }
}

void LaunchBatchedPerHeadRMSNorm(const float* x, const float* weight,
                                 float* out, std::size_t batch_size,
                                 std::uint32_t num_heads,
                                 std::uint32_t head_dim, float eps,
                                 hipStream_t stream) {
  const dim3 grid(num_heads, static_cast<unsigned int>(batch_size));
  BatchedPerHeadRMSNormKernel<<<grid, 256, 0, stream>>>(
      x, weight, out, batch_size, num_heads, head_dim, eps);
  SUPERROC_CHECK_LAUNCH("BatchedPerHeadRMSNormKernel");
}

// One warp per (token, head), head_dim == 128: each lane owns one float4,
// so the head is loaded once, reduced with shuffles, and written once.
// The block kernel above spends 256 threads and 8 shared-memory rounds on
// the same 128 elements (measured 849us per 2048-token launch on flint).
__global__ void BatchedPerHeadRMSNormWarpKernel(const float* __restrict__ x,
                                                const float* __restrict__ weight,
                                                float* __restrict__ out,
                                                std::size_t total_heads,
                                                float eps) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t warp =
      (static_cast<std::size_t>(blockIdx.x) * (blockDim.x >> 5U)) +
      (threadIdx.x >> 5U);
  if (warp >= total_heads) {
    return;
  }
  const std::size_t base = warp * 128U + lane * 4U;
  const float4 v = *reinterpret_cast<const float4*>(x + base);
  float sum_sq = __fmaf_rn(v.x, v.x, 0.0F);
  sum_sq = __fmaf_rn(v.y, v.y, sum_sq);
  sum_sq = __fmaf_rn(v.z, v.z, sum_sq);
  sum_sq = __fmaf_rn(v.w, v.w, sum_sq);
#pragma unroll
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_xor(sum_sq, offset);
  }
  const float inv_rms = rsqrtf(sum_sq * (1.0F / 128.0F) + eps);
  // Scalar weight loads: the norm-weight tensor pointer carries no 16-byte
  // alignment guarantee, and all warps broadcast the same 512 bytes.
  const std::size_t wbase = lane * 4U;
  float4 r;
  if (weight != nullptr) {
    r.x = (v.x * inv_rms) * weight[wbase];
    r.y = (v.y * inv_rms) * weight[wbase + 1];
    r.z = (v.z * inv_rms) * weight[wbase + 2];
    r.w = (v.w * inv_rms) * weight[wbase + 3];
  } else {
    r.x = v.x * inv_rms;
    r.y = v.y * inv_rms;
    r.z = v.z * inv_rms;
    r.w = v.w * inv_rms;
  }
  *reinterpret_cast<float4*>(out + base) = r;
}

void LaunchBatchedPerHeadRMSNormWarp(const float* x, const float* weight,
                                     float* out, std::size_t batch_size,
                                     std::uint32_t num_heads,
                                     std::uint32_t head_dim, float eps,
                                     hipStream_t stream) {
  if (head_dim != 128U || batch_size == 0 || num_heads == 0) {
    LaunchBatchedPerHeadRMSNorm(x, weight, out, batch_size, num_heads,
                                 head_dim, eps, stream);
    return;
  }
  const std::size_t total_heads = batch_size * num_heads;
  constexpr std::size_t kThreads = 256;
  const std::size_t warps_per_block = kThreads / 32;
  const std::size_t grid =
      (total_heads + warps_per_block - 1) / warps_per_block;
  BatchedPerHeadRMSNormWarpKernel<<<static_cast<unsigned int>(grid), kThreads,
                                     0, stream>>>(
      x, weight, out, total_heads, eps);
  SUPERROC_CHECK_LAUNCH("BatchedPerHeadRMSNormWarpKernel");
}
}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
