#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/models/qwen/hip/kernels/held_row_norm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/core/rocm_fp4/superroc_fp4_q8_row.hpp"

namespace superroc::hip {

template<std::size_t CachedDim = 0>
__global__ void RMSNormKernel(const float* __restrict__ x,
                              const float* __restrict__ weight,
                              float* __restrict__ out, std::size_t dim,
                              float eps) {
  __shared__ float s_sum[256];
  const std::size_t tid = threadIdx.x;
  static_assert(CachedDim % 256 == 0);
  constexpr std::size_t cached_items = CachedDim == 0 ? 1 : CachedDim / 256;
  float values[cached_items];
  float weights[cached_items];
  float sum_sq = 0.0F;
  if constexpr (CachedDim != 0) {
#pragma unroll
    for (std::size_t item = 0; item < cached_items; ++item) {
      const std::size_t i = tid + item * 256;
      const float val = x[i];
      values[item] = val;
      weights[item] = weight != nullptr ? weight[i] : 1.0F;
      // Keep the generic loop's FMA when the compiler unrolls the row.
      sum_sq = __fmaf_rn(val, val, sum_sq);
    }
  } else {
    for (std::size_t i = tid; i < dim; i += blockDim.x) {
      const float val = x[i];
      sum_sq += val * val;
    }
  }
  s_sum[tid] = sum_sq;
  __syncthreads();

  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }

  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);

  if constexpr (CachedDim != 0) {
#pragma unroll
    for (std::size_t item = 0; item < cached_items; ++item) {
      out[tid + item * 256] = (values[item] * inv_rms) * weights[item];
    }
  } else {
    for (std::size_t i = tid; i < dim; i += blockDim.x) {
      const float w = (weight != nullptr) ? weight[i] : 1.0F;
      out[i] = (x[i] * inv_rms) * w;
    }
  }
}
__global__ void PerHeadRMSNormKernel(const float* __restrict__ x,
                                     const float* __restrict__ weight,
                                     float* __restrict__ out,
                                     std::uint32_t num_heads,
                                     std::uint32_t head_dim, float eps) {
  const std::uint32_t h = blockIdx.x;
  if (h >= num_heads)
    return;

  const float* x_head = x + (static_cast<std::size_t>(h) * head_dim);
  float* out_head = out + (static_cast<std::size_t>(h) * head_dim);

  __shared__ float s_sum[256];
  const std::size_t tid = threadIdx.x;

  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float val = x_head[i];
    sum_sq += val * val;
  }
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
void LaunchRMSNorm(const float* x, const float* weight, float* out,
                   std::size_t dim, float eps, hipStream_t stream) {
  if (TryLaunchHeldRMSNorm(x, weight, out, nullptr, 1, dim, eps, stream))
    return;
  // Qwen27B decode reuses this complete row after the reduction. Retain it
  // in registers, including its weights, without changing the sum tree.
  if (dim == 5120) {
    RMSNormKernel<5120><<<1, 256, 0, stream>>>(x, weight, out, dim, eps);
    SUPERROC_CHECK_LAUNCH("RMSNormKernel<5120>");
  } else {
    RMSNormKernel<><<<1, 256, 0, stream>>>(x, weight, out, dim, eps);
    SUPERROC_CHECK_LAUNCH("RMSNormKernel<>");
  }
}

// The generic RMSNormKernel<> body, then the Q8_1 block loop. The 5120
// specialisation is not this kernel: LaunchRMSNormQ8 refuses that width so
// the cached-row sum stays on RMSNormKernel<5120>.
__global__ void RMSNormQ8Kernel(const float* __restrict__ x,
                                const float* __restrict__ weight,
                                float* __restrict__ out,
                                int8_t* __restrict__ qs, float* __restrict__ ds,
                                std::size_t dim, float eps) {
  __shared__ float s_sum[256];
  const std::size_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < dim; i += blockDim.x) {
    const float val = x[i];
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();

  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }

  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);

  for (std::size_t i = tid; i < dim; i += blockDim.x) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    out[i] = (x[i] * inv_rms) * w;
  }
  __syncthreads();
  if (qs != nullptr && ds != nullptr && (dim % 32) == 0) {
    const int nb = static_cast<int>(dim / 32);
    for (int b = static_cast<int>(tid); b < nb; b += static_cast<int>(blockDim.x)) {
      superroc_fp4_q8_1_quant_block(out, qs, ds, b);
    }
  }
}

void LaunchRMSNormQ8(const float* x, const float* weight, float* out,
                     std::int8_t* qs, float* ds, std::size_t dim, float eps,
                     hipStream_t stream) {
  if (dim == 0 || dim == 5120 || (dim % 32) != 0 || qs == nullptr ||
      ds == nullptr) {
    throw std::runtime_error(
        "LaunchRMSNormQ8: dim must be a positive multiple of 32 and not 5120");
  }
  RMSNormQ8Kernel<<<1, 256, 0, stream>>>(x, weight, out, qs, ds, dim, eps);
  SUPERROC_CHECK_LAUNCH("RMSNormQ8Kernel");
}

// R-row (1..8) RMSNormQ8. Grid (1, rows); block (0, r) is the
// single-row kernel's body on row r (x/out/qs/ds row blocks, shared
// weight), so row r's F32 and Q8 outputs are bit-identical by construction.
__global__ void RMSNormQ8KernelRows(const float* __restrict__ x,
                                    std::size_t x_stride,
                                    const float* __restrict__ weight,
                                    float* __restrict__ out,
                                    std::size_t out_stride,
                                    int8_t* __restrict__ qs,
                                    std::size_t qs_stride,
                                    float* __restrict__ ds,
                                    std::size_t ds_stride, std::size_t dim,
                                    float eps) {
  __shared__ float s_sum[256];
  const std::size_t r = blockIdx.y;
  const std::size_t tid = threadIdx.x;
  const float* xr = x + r * x_stride;
  float* outr = out + r * out_stride;
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < dim; i += blockDim.x) {
    const float val = xr[i];
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();

  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }

  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);

  for (std::size_t i = tid; i < dim; i += blockDim.x) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    outr[i] = (xr[i] * inv_rms) * w;
  }
  __syncthreads();
  if (qs != nullptr && ds != nullptr && (dim % 32) == 0) {
    int8_t* qsr = qs + r * qs_stride;
    float* dsr = ds + r * ds_stride;
    const int nb = static_cast<int>(dim / 32);
    for (int b = static_cast<int>(tid); b < nb; b += static_cast<int>(blockDim.x)) {
      superroc_fp4_q8_1_quant_block(outr, qsr, dsr, b);
    }
  }
}

void LaunchRMSNormQ8Rows(const float* x, std::size_t x_stride,
                         const float* weight, float* out,
                         std::size_t out_stride, std::int8_t* qs,
                         std::size_t qs_stride, float* ds,
                         std::size_t ds_stride, std::size_t dim,
                         std::uint32_t rows, float eps, hipStream_t stream) {
  if (rows < 1 || rows > 8) {
    throw std::runtime_error("LaunchRMSNormQ8Rows: rows outside 1..8");
  }
  if (dim == 0 || dim == 5120 || (dim % 32) != 0 || qs == nullptr ||
      ds == nullptr) {
    throw std::runtime_error(
        "LaunchRMSNormQ8Rows: dim must be a positive multiple of 32 and not "
        "5120");
  }
  if (x == nullptr || out == nullptr) {
    throw std::runtime_error("LaunchRMSNormQ8Rows: null pointer");
  }
  RMSNormQ8KernelRows<<<dim3(1, rows), 256, 0, stream>>>(
      x, x_stride, weight, out, out_stride, qs, qs_stride, ds, ds_stride, dim,
      eps);
  SUPERROC_CHECK_LAUNCH("RMSNormQ8KernelRows");
}
void LaunchPerHeadRMSNorm(const float* x, const float* weight, float* out,
                          std::uint32_t num_heads, std::uint32_t head_dim,
                          float eps, hipStream_t stream) {
  PerHeadRMSNormKernel<<<num_heads, 256, 0, stream>>>(x, weight, out, num_heads,
                                                      head_dim, eps);
  SUPERROC_CHECK_LAUNCH("PerHeadRMSNormKernel");
}
}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
