#include "src/models/nemochonk/kernels/rocm/glue.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk/kernels/rocm/gdp.hpp"

namespace superroc::models::nemochonk::rocm {
namespace {

constexpr int kThreads = 256;

[[nodiscard]] bool Launched(hipError_t status) noexcept {
  return status == hipSuccess;
}

/// mixed[t][c] from the three projection buffers of the same token.
__global__ void QkvPackKernel(const float* __restrict__ q,
                              const float* __restrict__ k,
                              const float* __restrict__ v,
                              float* __restrict__ mixed) {
  const std::size_t t = blockIdx.y;
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= static_cast<std::uint32_t>(kGdpChannels)) {
    return;
  }
  float value;
  if (c < static_cast<std::uint32_t>(kGdpQWidth)) {
    value = q[t * kGdpQWidth + c];
  } else if (c < static_cast<std::uint32_t>(kGdpVOffset)) {
    value = k[t * kGdpKWidth + (c - kGdpQWidth)];
  } else {
    value = v[t * kGdpVWidth + (c - kGdpVOffset)];
  }
  mixed[t * kGdpChannels + c] = value;
}

/// mixed[t][c] packed four floats at a time; one thread per float4 of a row.
__global__ void QkvPackVec4Kernel(const float* __restrict__ q,
                                  const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  float* __restrict__ mixed) {
  constexpr std::uint32_t kQ4 = kGdpQWidth / 4;
  constexpr std::uint32_t kK4 = kGdpKWidth / 4;
  constexpr std::uint32_t kV4 = kGdpVWidth / 4;
  constexpr std::uint32_t kC4 = kGdpChannels / 4;
  static_assert(kC4 == kQ4 + kK4 + kV4, "vector widths must sum to the row");
  static_assert(kGdpQWidth % 4 == 0 && kGdpKWidth % 4 == 0 &&
                    kGdpVWidth % 4 == 0 && kGdpChannels % 4 == 0,
                "row widths must be multiples of four");
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kC4) {
    return;
  }
  const std::size_t t = blockIdx.y;
  const float4* src;
  std::uint32_t off;
  if (i < kQ4) {
    src = reinterpret_cast<const float4*>(q) + t * kQ4;
    off = i;
  } else if (i < kQ4 + kK4) {
    src = reinterpret_cast<const float4*>(k) + t * kK4;
    off = i - kQ4;
  } else {
    src = reinterpret_cast<const float4*>(v) + t * kV4;
    off = i - kQ4 - kK4;
  }
  reinterpret_cast<float4*>(mixed)[t * kC4 + i] = src[off];
}

__device__ __forceinline__ double WaveSum(double value) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset);
  }
  return value;
}

/// Sum over the block; every thread receives the total. The caller may call it
/// a second time on the same array: the second call's first barrier ends the
/// first call's read.
__device__ __forceinline__ double BlockSum(double value, double* shared) {
  value = WaveSum(value);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  double total = 0.0;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
  }
  return total;
}

/// One block per row. The mean is a float of the double row sum; the variance
/// is a second double pass about that rounded mean; the scale is one float
/// reciprocal of the square root.
__global__ void LayerNormKernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b,
                                float* __restrict__ out, std::uint32_t dim,
                                float eps) {
  __shared__ double shared[32];
  const std::size_t row = blockIdx.x;
  const float* xr = x + row * dim;
  const std::size_t stride = blockDim.x;
  double sum = 0.0;
  for (std::uint32_t i = threadIdx.x; i < dim; i += stride) {
    sum += static_cast<double>(xr[i]);
  }
  sum = BlockSum(sum, shared);
  const float mean = static_cast<float>(sum / static_cast<double>(dim));
  double variance = 0.0;
  for (std::uint32_t i = threadIdx.x; i < dim; i += stride) {
    const double d = static_cast<double>(xr[i]) - static_cast<double>(mean);
    variance += d * d;
  }
  variance = BlockSum(variance, shared) / static_cast<double>(dim);
  const float inv = 1.0F / sqrtf(static_cast<float>(variance) + eps);
  float* out_row = out + row * dim;
  for (std::uint32_t i = threadIdx.x; i < dim; i += stride) {
    out_row[i] = (xr[i] - mean) * inv * w[i] + b[i];
  }
}

__global__ void ClampedSquaredReluKernel(float* __restrict__ x,
                                         std::uint64_t count, float limit) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
       i < count; i += stride) {
    const float clamped = fmaxf(0.0F, limit * tanhf(x[i] / limit));
    x[i] = clamped * clamped;
  }
}

__global__ void ClampedSquaredReluToFp16Kernel(float* __restrict__ x,
                                              __half* __restrict__ out,
                                              std::uint64_t count,
                                              float limit) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
       i < count; i += stride) {
    const float clamped = fmaxf(0.0F, limit * tanhf(x[i] / limit));
    const float value = clamped * clamped;
    x[i] = value;
    out[i] = __float2half_rn(value);
  }
}

__device__ __forceinline__ std::uint32_t PackHalf2(float lo, float hi) {
  return static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(lo))) |
         (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hi)))
          << 16);
}

__global__ void CastToFp16Vec8Kernel(const float* __restrict__ x,
                                    __half* __restrict__ out,
                                    std::uint64_t count8) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  uint4* out4 = reinterpret_cast<uint4*>(out);
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
       i < count8; i += stride) {
    const float4 a = x4[2 * i];
    const float4 b = x4[2 * i + 1];
    out4[i] = make_uint4(PackHalf2(a.x, a.y), PackHalf2(a.z, a.w),
                          PackHalf2(b.x, b.y), PackHalf2(b.z, b.w));
  }
}

__global__ void ScaleKernel(float* __restrict__ x, std::uint64_t count,
                            float scale) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
       i < count; i += stride) {
    x[i] *= scale;
  }
}

/// The element-wise kernels take a capped grid and walk the buffer.
constexpr std::uint32_t kElementBlocks = 4096;

}  // namespace

bool QkvPack(const float* q, const float* k, const float* v, float* mixed,
             std::uint32_t tokens, hipStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || mixed == nullptr ||
      tokens == 0) {
    return false;
  }
  const dim3 grid((kGdpChannels + kThreads - 1) / kThreads, tokens);
  QkvPackKernel<<<grid, kThreads, 0, stream>>>(q, k, v, mixed);
  return Launched(hipGetLastError());
}

bool QkvPackVec4(const float* q, const float* k, const float* v, float* mixed,
                 std::uint32_t tokens, hipStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || mixed == nullptr ||
      tokens == 0) {
    return false;
  }
  const dim3 grid((kGdpChannels / 4 + kThreads - 1) / kThreads, tokens);
  QkvPackVec4Kernel<<<grid, kThreads, 0, stream>>>(q, k, v, mixed);
  return Launched(hipGetLastError());
}

bool LayerNorm(const float* x, const float* w, const float* b, float* out,
               std::uint32_t rows, std::uint32_t dim, float eps,
               hipStream_t stream) {
  if (x == nullptr || w == nullptr || b == nullptr || out == nullptr ||
      rows == 0 || dim == 0) {
    return false;
  }
  LayerNormKernel<<<rows, kThreads, 0, stream>>>(x, w, b, out, dim, eps);
  return Launched(hipGetLastError());
}

bool ClampedSquaredRelu(float* x, std::uint64_t count, float limit,
                        hipStream_t stream) {
  if (x == nullptr || count == 0 || limit <= 0.0F) {
    return false;
  }
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      (count + kThreads - 1) / kThreads < kElementBlocks
          ? (count + kThreads - 1) / kThreads
          : kElementBlocks);
  ClampedSquaredReluKernel<<<blocks, kThreads, 0, stream>>>(x, count, limit);
  return Launched(hipGetLastError());
}

bool ClampedSquaredReluToFp16(float* x, __half* out, std::uint64_t count,
                              float limit, hipStream_t stream) {
  if (x == nullptr || out == nullptr || count == 0 || limit <= 0.0F) {
    return false;
  }
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      (count + kThreads - 1) / kThreads < kElementBlocks
          ? (count + kThreads - 1) / kThreads
          : kElementBlocks);
  ClampedSquaredReluToFp16Kernel<<<blocks, kThreads, 0, stream>>>(x, out,
                                                                  count, limit);
  return Launched(hipGetLastError());
}

bool Scale(float* x, std::uint64_t count, float scale, hipStream_t stream) {
  if (x == nullptr || count == 0) {
    return false;
  }
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      (count + kThreads - 1) / kThreads < kElementBlocks
          ? (count + kThreads - 1) / kThreads
          : kElementBlocks);
  ScaleKernel<<<blocks, kThreads, 0, stream>>>(x, count, scale);
  return Launched(hipGetLastError());
}

bool CastToFp16Vec8(const float* x, __half* out, std::uint64_t count,
                    hipStream_t stream) {
  if (x == nullptr || out == nullptr || count == 0 || (count & 7) != 0) {
    return false;
  }
  const std::uint64_t count8 = count / 8;
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      (count8 + kThreads - 1) / kThreads < kElementBlocks
          ? (count8 + kThreads - 1) / kThreads
          : kElementBlocks);
  CastToFp16Vec8Kernel<<<blocks, kThreads, 0, stream>>>(x, out, count8);
  return Launched(hipGetLastError());
}

}  // namespace superroc::models::nemochonk::rocm
