#include <cstddef>
#include <cstdint>

#include "src/models/hy4_flash/kernels/rocm/engram.hpp"
#include "src/models/hy4_flash/kernels/rocm/hc4.hpp"

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr float kNormEps = 0x1p-23f;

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

// One token per block. Each head of 96 values normalizes on its own.
__global__ void EngramNormKernel(const float* __restrict__ e,
                                 const float* __restrict__ lookup_norm,
                                 float* __restrict__ n) {
  __shared__ float red[32];
  const std::size_t tok = blockIdx.x;
  const float* et = e + tok * kEngramWidth;
  float* nt = n + tok * kEngramWidth;
  float ss[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (std::uint32_t i = threadIdx.x; i < kEngramWidth; i += blockDim.x) {
    const float v = et[i];
    ss[i / kEngramDim] += v * v;
  }
  float rms[16];
  for (std::uint32_t h = 0; h < kEngramHeads; ++h) {
    rms[h] =
        sqrtf(BlockSum(ss[h], red) / static_cast<float>(kEngramDim) + kNormEps);
  }
  for (std::uint32_t i = threadIdx.x; i < kEngramWidth; i += blockDim.x) {
    nt[i] = et[i] / rms[i / kEngramDim] * lookup_norm[i];
  }
}

// One token per block. The value row feeds every stream, so one block keeps
// the shared scale and gate decisions together.
__global__ void EngramApplyKernel(float* __restrict__ x,
                                  const float* __restrict__ kv,
                                  const float* __restrict__ kv_b,
                                  const float* __restrict__ gate,
                                  const float* __restrict__ pre_gamma,
                                  const float* __restrict__ hc_scale,
                                  const std::uint8_t* __restrict__ live) {
  __shared__ float red[32];
  const std::size_t tok = blockIdx.x;
  if (live[tok] == 0) {
    return;
  }
  const float* kvt = kv + tok * 5 * kHc4Hidden;
  float* xt = x + tok * 4 * kHc4Hidden;
  float ss_key[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ss_val = 0.0f;
  float ss_x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float val = kvt[4 * kHc4Hidden + i] + kv_b[4 * kHc4Hidden + i];
    ss_val += val * val;
    for (std::uint32_t s = 0; s < 4; ++s) {
      const float key = kvt[s * kHc4Hidden + i] + kv_b[s * kHc4Hidden + i];
      ss_key[s] += key * key;
      const float xv = xt[s * kHc4Hidden + i];
      ss_x[s] += xv * xv;
    }
  }
  float rms_key[4];
  for (std::uint32_t s = 0; s < 4; ++s) {
    rms_key[s] = sqrtf(
        BlockSum(ss_key[s], red) / static_cast<float>(kHc4Hidden) + kNormEps);
  }
  const float rms_val =
      sqrtf(BlockSum(ss_val, red) / static_cast<float>(kHc4Hidden) + kNormEps);
  float rms_x[4];
  for (std::uint32_t s = 0; s < 4; ++s) {
    rms_x[s] = sqrtf(BlockSum(ss_x[s], red) / static_cast<float>(kHc4Hidden) +
                     kNormEps);
  }
  float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float val = kvt[4 * kHc4Hidden + i] + kv_b[4 * kHc4Hidden + i];
    (void)val;
    for (std::uint32_t s = 0; s < 4; ++s) {
      const float key = kvt[s * kHc4Hidden + i] + kv_b[s * kHc4Hidden + i];
      const float xv = xt[s * kHc4Hidden + i];
      dot[s] += gate[s * kHc4Hidden + i] * (key / rms_key[s]) * (xv / rms_x[s]);
    }
  }
  float ds[4];
  const float inv_sqrt = rsqrtf(static_cast<float>(kHc4Hidden));
  for (std::uint32_t s = 0; s < 4; ++s) {
    ds[s] = BlockSum(dot[s], red) * inv_sqrt;
  }
  float gs[4];
  for (std::uint32_t s = 0; s < 4; ++s) {
    const float d = ds[s];
    const float ad = d >= 0.0f ? d : -d;
    const float mag = ad > 1e-6f ? ad : 1e-6f;
    const float sign = d >= 0.0f ? 1.0f : -1.0f;
    gs[s] = Sigmoid(sign * sqrtf(mag));
  }
  for (std::uint32_t i = threadIdx.x; i < kHc4Hidden; i += blockDim.x) {
    const float val = kvt[4 * kHc4Hidden + i] + kv_b[4 * kHc4Hidden + i];
    const float m = pre_gamma[i] * val / rms_val;
    for (std::uint32_t s = 0; s < 4; ++s) {
      xt[s * kHc4Hidden + i] += (gs[s] + hc_scale[s * kHc4Hidden + i]) * m;
    }
  }
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

}  // namespace

bool EngramNorm(const float* e, const float* lookup_norm, float* n,
                std::uint32_t tokens, hipStream_t stream) {
  if (e == nullptr || lookup_norm == nullptr || n == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(EngramNormKernel, dim3(tokens), dim3(kThreads), 0, stream,
                     e, lookup_norm, n);
  return Launched(hipPeekAtLastError());
}

bool EngramApply(float* x, const float* kv, const EngramWeights& weights,
                 const std::uint8_t* live, std::uint32_t tokens,
                 hipStream_t stream) {
  if (x == nullptr || kv == nullptr || weights.kv_b == nullptr ||
      weights.gate == nullptr || weights.pre_gamma == nullptr ||
      weights.hc_scale == nullptr || live == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(EngramApplyKernel, dim3(tokens), dim3(kThreads), 0, stream,
                     x, kv, weights.kv_b, weights.gate, weights.pre_gamma,
                     weights.hc_scale, live);
  return Launched(hipPeekAtLastError());
}

}  // namespace superroc::models::hy4_flash::rocm
