#include <cstddef>
#include <cstdint>

#include "src/models/hy4_flash/kernels/rocm/hc4.hpp"

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kFlat = kHc4Streams * kHc4Hidden;
constexpr float kEps = 1e-5f;

__device__ __forceinline__ float WaveSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

__device__ __forceinline__ float BlockSum(float v, float* shared) {
  v = WaveSum(v);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
  }
  return total;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

// One token per block. Streams stay in shared between the flat pass and the
// folded pass, so global memory sees each stream value once.
__global__ void Hc4ReadKernel(const float* __restrict__ x,
                              const float* __restrict__ fn,
                              const float* __restrict__ base,
                              const float* __restrict__ scale,
                              const float* __restrict__ norm,
                              float* __restrict__ out,
                              float* __restrict__ post) {
  __shared__ float xs[kFlat];
  __shared__ float red[32];
  const std::size_t base_tok = static_cast<std::size_t>(blockIdx.x) * kFlat;
  const float* xt = x + base_tok;
  for (std::uint32_t i = threadIdx.x; i < kFlat; i += blockDim.x) {
    xs[i] = xt[i];
  }
  __syncthreads();
  float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kFlat; i += blockDim.x) {
    const float v = xs[i];
    ss += v * v;
    for (std::uint32_t k = 0; k < 8; ++k) {
      dot[k] += fn[static_cast<std::size_t>(k) * kFlat + i] * v;
    }
  }
  const float flat_scale =
      rsqrtf(BlockSum(ss, red) / static_cast<float>(kFlat) + kEps);
  float mix[8];
  for (std::uint32_t k = 0; k < 8; ++k) {
    mix[k] = BlockSum(dot[k], red) * flat_scale;
  }
  // The two scale reads stay in order: pre uses scale[0], post scale[1].
  const float s0 = scale[0];
  const float s1 = scale[1];
  float pre[4];
  float pst[4];
  for (std::uint32_t s = 0; s < 4; ++s) {
    pre[s] = Sigmoid(mix[s] * s0 + base[s]) + 1e-6f;
    pst[s] = 2.0f * Sigmoid(mix[4 + s] * s1 + base[4 + s]) + 1e-6f;
  }
  if (threadIdx.x < 4) {
    post[static_cast<std::size_t>(blockIdx.x) * 4 + threadIdx.x] =
        pst[threadIdx.x];
  }
  __syncthreads();
  float ssy = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float y = pre[0] * xs[i] + pre[1] * xs[kHc4Hidden + i] +
                    pre[2] * xs[2 * kHc4Hidden + i] +
                    pre[3] * xs[3 * kHc4Hidden + i];
    ssy += y * y;
  }
  const float y_scale =
      rsqrtf(BlockSum(ssy, red) / static_cast<float>(kHc4Hidden) + kEps);
  float* orow = out + static_cast<std::size_t>(blockIdx.x) * kHc4Hidden;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float y = pre[0] * xs[i] + pre[1] * xs[kHc4Hidden + i] +
                    pre[2] * xs[2 * kHc4Hidden + i] +
                    pre[3] * xs[3 * kHc4Hidden + i];
    orow[i] = y * y_scale * norm[i];
  }
}

__global__ void Hc4WriteKernel(float* __restrict__ x,
                               const float* __restrict__ post,
                               const float* __restrict__ u,
                               const float* __restrict__ u_norm) {
  __shared__ float red[32];
  const std::size_t tok = blockIdx.x;
  const float p0 = post[tok * 4 + 0];
  const float p1 = post[tok * 4 + 1];
  const float p2 = post[tok * 4 + 2];
  const float p3 = post[tok * 4 + 3];
  const float* ut = u + tok * kHc4Hidden;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float v = ut[i];
    ss += v * v;
  }
  const float scale =
      rsqrtf(BlockSum(ss, red) / static_cast<float>(kHc4Hidden) + kEps);
  float* x0 = x + tok * kFlat;
  float* x1 = x0 + kHc4Hidden;
  float* x2 = x1 + kHc4Hidden;
  float* x3 = x2 + kHc4Hidden;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float v = ut[i] * scale * u_norm[i];
    x0[i] += p0 * v;
    x1[i] += p1 * v;
    x2[i] += p2 * v;
    x3[i] += p3 * v;
  }
}

// Fused write then read. The updated streams stay in shared between the two
// halves; the arithmetic matches Hc4Write then Hc4Read exactly.
__global__ void Hc4WriteReadKernel(
    float* __restrict__ x, float* __restrict__ post,
    const float* __restrict__ u, const float* __restrict__ u_norm,
    const float* __restrict__ fn, const float* __restrict__ base,
    const float* __restrict__ scale, const float* __restrict__ norm,
    float* __restrict__ out) {
  __shared__ float xs[kFlat];
  __shared__ float red[32];
  const std::size_t tok = blockIdx.x;
  float* xg = x + tok * kFlat;
  for (std::uint32_t i = threadIdx.x; i < kFlat; i += blockDim.x) {
    xs[i] = xg[i];
  }
  __syncthreads();
  const float p0 = post[tok * 4 + 0];
  const float p1 = post[tok * 4 + 1];
  const float p2 = post[tok * 4 + 2];
  const float p3 = post[tok * 4 + 3];
  const float* ut = u + tok * kHc4Hidden;
  float ssu = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float v = ut[i];
    ssu += v * v;
  }
  const float uscale =
      rsqrtf(BlockSum(ssu, red) / static_cast<float>(kHc4Hidden) + kEps);
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float v = ut[i] * uscale * u_norm[i];
    xs[i] += p0 * v;
    xs[kHc4Hidden + i] += p1 * v;
    xs[2 * kHc4Hidden + i] += p2 * v;
    xs[3 * kHc4Hidden + i] += p3 * v;
  }
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < kFlat; i += blockDim.x) {
    xg[i] = xs[i];
  }
  float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kFlat; i += blockDim.x) {
    const float v = xs[i];
    ss += v * v;
    for (std::uint32_t k = 0; k < 8; ++k) {
      dot[k] += fn[static_cast<std::size_t>(k) * kFlat + i] * v;
    }
  }
  const float flat_scale =
      rsqrtf(BlockSum(ss, red) / static_cast<float>(kFlat) + kEps);
  float mix[8];
  for (std::uint32_t k = 0; k < 8; ++k) {
    mix[k] = BlockSum(dot[k], red) * flat_scale;
  }
  const float s0 = scale[0];
  const float s1 = scale[1];
  float pre[4];
  float pst[4];
  for (std::uint32_t s = 0; s < 4; ++s) {
    pre[s] = Sigmoid(mix[s] * s0 + base[s]) + 1e-6f;
    pst[s] = 2.0f * Sigmoid(mix[4 + s] * s1 + base[4 + s]) + 1e-6f;
  }
  if (threadIdx.x < 4) {
    post[tok * 4 + threadIdx.x] = pst[threadIdx.x];
  }
  __syncthreads();
  float ssy = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float y = pre[0] * xs[i] + pre[1] * xs[kHc4Hidden + i] +
                    pre[2] * xs[2 * kHc4Hidden + i] +
                    pre[3] * xs[3 * kHc4Hidden + i];
    ssy += y * y;
  }
  const float y_scale =
      rsqrtf(BlockSum(ssy, red) / static_cast<float>(kHc4Hidden) + kEps);
  float* orow = out + tok * kHc4Hidden;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float y = pre[0] * xs[i] + pre[1] * xs[kHc4Hidden + i] +
                    pre[2] * xs[2 * kHc4Hidden + i] +
                    pre[3] * xs[3 * kHc4Hidden + i];
    orow[i] = y * y_scale * norm[i];
  }
}

__global__ void Hc4HeadKernel(const float* __restrict__ x,
                              const float* __restrict__ fn,
                              const float* __restrict__ base,
                              const float* __restrict__ scale,
                              const float* __restrict__ norm,
                              float* __restrict__ out) {
  __shared__ float xs[kFlat];
  __shared__ float red[32];
  const float* xt = x + static_cast<std::size_t>(blockIdx.x) * kFlat;
  for (std::uint32_t i = threadIdx.x; i < kFlat; i += blockDim.x) {
    xs[i] = xt[i];
  }
  __syncthreads();
  float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kFlat; i += blockDim.x) {
    const float v = xs[i];
    ss += v * v;
    for (std::uint32_t k = 0; k < 4; ++k) {
      dot[k] += fn[static_cast<std::size_t>(k) * kFlat + i] * v;
    }
  }
  const float flat_scale =
      rsqrtf(BlockSum(ss, red) / static_cast<float>(kFlat) + kEps);
  float mix[4];
  for (std::uint32_t k = 0; k < 4; ++k) {
    mix[k] = BlockSum(dot[k], red) * flat_scale;
  }
  const float s0 = scale[0];
  float pre[4];
  for (std::uint32_t s = 0; s < 4; ++s) {
    pre[s] = Sigmoid(mix[s] * s0 + base[s]) + 1e-6f;
  }
  __syncthreads();
  float ssy = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float y = pre[0] * xs[i] + pre[1] * xs[kHc4Hidden + i] +
                    pre[2] * xs[2 * kHc4Hidden + i] +
                    pre[3] * xs[3 * kHc4Hidden + i];
    ssy += y * y;
  }
  const float y_scale =
      rsqrtf(BlockSum(ssy, red) / static_cast<float>(kHc4Hidden) + kEps);
  float* orow = out + static_cast<std::size_t>(blockIdx.x) * kHc4Hidden;
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float y = pre[0] * xs[i] + pre[1] * xs[kHc4Hidden + i] +
                    pre[2] * xs[2 * kHc4Hidden + i] +
                    pre[3] * xs[3 * kHc4Hidden + i];
    orow[i] = y * y_scale * norm[i];
  }
}

}  // namespace

bool Hc4Read(const float* x, const Hc4Site& site, float* out, float* post,
             std::uint32_t tokens, hipStream_t stream) {
  if (x == nullptr || site.fn == nullptr || site.base == nullptr ||
      site.scale == nullptr || site.norm == nullptr || out == nullptr ||
      post == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(Hc4ReadKernel, dim3(tokens), dim3(kThreads), 0, stream, x,
                     site.fn, site.base, site.scale, site.norm, out, post);
  return Launched(hipPeekAtLastError());
}

bool Hc4Write(float* x, const float* post, const float* u, const float* u_norm,
              std::uint32_t tokens, hipStream_t stream) {
  if (x == nullptr || post == nullptr || u == nullptr || u_norm == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(Hc4WriteKernel, dim3(tokens), dim3(kThreads), 0, stream, x,
                     post, u, u_norm);
  return Launched(hipPeekAtLastError());
}

bool Hc4WriteRead(float* x, float* post, const float* u, const float* u_norm,
                  const Hc4Site& next, float* out, std::uint32_t tokens,
                  hipStream_t stream) {
  if (x == nullptr || post == nullptr || u == nullptr || u_norm == nullptr ||
      next.fn == nullptr || next.base == nullptr || next.scale == nullptr ||
      next.norm == nullptr || out == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(Hc4WriteReadKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, x, post, u, u_norm, next.fn, next.base, next.scale,
                     next.norm, out);
  return Launched(hipPeekAtLastError());
}

bool Hc4Head(const float* x, const float* fn, const float* base,
             const float* scale, const float* norm, float* out,
             std::uint32_t tokens, hipStream_t stream) {
  if (x == nullptr || fn == nullptr || base == nullptr || scale == nullptr ||
      norm == nullptr || out == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(Hc4HeadKernel, dim3(tokens), dim3(kThreads), 0, stream, x,
                     fn, base, scale, norm, out);
  return Launched(hipPeekAtLastError());
}

}  // namespace superroc::models::hy4_flash::rocm
