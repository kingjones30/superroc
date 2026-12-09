// gemma4_ops.hip — implementations of gemma4_ops.hpp. Every operator follows
// the CPU reference's arithmetic order (reference.cpp): f32 multiplies in the
// written order, the square sum of the norm in a fixed tree.

#include <cmath>

#include "src/models/gemma4/hip/gemma4_ops.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

constexpr int kThreads = 256;

__global__ void ScaleKernel(float* x, std::size_t n, float s) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] = x[i] * s;
  }
}

/// One block per row: the square sum in a fixed reduction tree.
__global__ void RouterInputKernel(const float* x, const float* vec, float s,
                                  float eps, std::size_t dim, float* out) {
  __shared__ float red[kThreads];
  const float* row = x + static_cast<std::size_t>(blockIdx.x) * dim;
  float* dst = out + static_cast<std::size_t>(blockIdx.x) * dim;
  float acc = 0.0F;
  for (std::size_t i = threadIdx.x; i < dim; i += kThreads) {
    acc += row[i] * row[i];
  }
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      red[threadIdx.x] += red[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = red[0] / static_cast<float>(dim);
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t i = threadIdx.x; i < dim; i += kThreads) {
    dst[i] = ((row[i] * scale) * s) * vec[i];
  }
}

__global__ void AddScaleKernel(const float* a, const float* b,
                               const float* scale, std::size_t n, float* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = (a[i] + b[i]) * scale[0];
  }
}

__global__ void SoftcapKernel(float* x, std::size_t n, float cap,
                              float inv_cap) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] = tanhf(x[i] * inv_cap) * cap;
  }
}

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

Gemma4Status Launched() {
  return hipGetLastError() == hipSuccess ? Gemma4Status::kOk
                                         : Gemma4Status::kLaunchFailed;
}

}  // namespace

Gemma4Status Gemma4Scale(float* x, std::size_t n, float s, hipStream_t stream) {
  if (x == nullptr || n == 0) {
    return Gemma4Status::kBadArgument;
  }
  ScaleKernel<<<Blocks(n), kThreads, 0, stream>>>(x, n, s);
  return Launched();
}

Gemma4Status Gemma4RouterInput(const float* x, const float* vec, float s,
                               float eps, std::size_t dim, std::size_t rows,
                               float* out, hipStream_t stream) {
  if (x == nullptr || vec == nullptr || out == nullptr || dim == 0 ||
      rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  RouterInputKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      x, vec, s, eps, dim, out);
  return Launched();
}

Gemma4Status Gemma4AddScale(const float* a, const float* b, const float* scale,
                            std::size_t n, float* out, hipStream_t stream) {
  if (a == nullptr || b == nullptr || scale == nullptr || out == nullptr ||
      n == 0) {
    return Gemma4Status::kBadArgument;
  }
  AddScaleKernel<<<Blocks(n), kThreads, 0, stream>>>(a, b, scale, n, out);
  return Launched();
}

Gemma4Status Gemma4Softcap(float* x, std::size_t n, float cap,
                           hipStream_t stream) {
  if (x == nullptr || n == 0 || !(cap > 0.0F)) {
    return Gemma4Status::kBadArgument;
  }
  SoftcapKernel<<<Blocks(n), kThreads, 0, stream>>>(x, n, cap, 1.0F / cap);
  return Launched();
}

}  // namespace superroc::models::gemma4::gpu
