#pragma once
// The root-mean-square norm of one row that stays in registers between its sum
// and its output.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "src/core/env.hpp"
#include "src/core/hip_launch_check.hpp"

namespace superroc::hip {
namespace {

// Orders shared memory between the waves of a group. The vector caches keep
// their lines, unlike with __syncthreads.
__device__ __forceinline__ void NormMeet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// 1 / sqrt(mean of the squares + eps) of a row that a group of 256 threads
// holds, thread t the values t, t + 256, ... `sums` is the group's memory. The
// sums and the tree over the 256 of them keep the order of RMSNormKernel, so
// the results are the same bits; the width comes in as a number for the same
// reason: with loose arithmetic a division by a constant would round another
// way.
template<int Items>
__device__ __forceinline__ float HeldInverseRms(const float (&value)[Items],
                                                float* sums, int tid,
                                                std::size_t dim, float eps) {
  float sum = 0.0F;
#pragma unroll
  for (int i = 0; i < Items; ++i)
    sum = __fmaf_rn(value[i], value[i], sum);
  sums[tid] = sum;
  NormMeet();
  if (tid < 32) {
    // Sums 128, 64 and 32 apart, then those within the wave.
    float part[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      part[i] = sums[tid + 32 * i];
#pragma unroll
    for (int half = 4; half > 0; half /= 2) {
#pragma unroll
      for (int i = 0; i < half; ++i)
        part[i] = part[i] + part[i + half];
    }
    float all = part[0];
#pragma unroll
    for (unsigned down = 16; down > 0; down /= 2)
      all += __shfl_down(all, down);
    if (tid == 0)
      sums[0] = all;
  }
  NormMeet();
  const float mean_sq = sums[0] / static_cast<float>(dim);
  return rsqrtf(mean_sq + eps);
}

// One row per group of 256 threads. Reading a row twice and meeting nine times
// to fold it made the generic kernel the longest one between the matrices of a
// wide model's reply step.
template<int Items>
__global__ void __launch_bounds__(256, 1)
    HeldRMSNormKernel(const float* __restrict__ x,
                      const float* __restrict__ weight, float* __restrict__ out,
                      hip_bfloat16* __restrict__ out_bf16, std::size_t dim,
                      float eps) {
  __shared__ float sums[256];
  const auto tid = static_cast<int>(threadIdx.x);
  const std::size_t base = blockIdx.x * dim;
  const float* row = x + base;
  float value[Items];
  float scale[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i)
    value[i] = row[tid + 256 * i];
  if (weight != nullptr) {
#pragma unroll
    for (int i = 0; i < Items; ++i)
      scale[i] = weight[tid + 256 * i];
  }
  const float inv_rms = HeldInverseRms(value, sums, tid, dim, eps);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    value[i] = value[i] * inv_rms;
  }
  if (weight != nullptr) {
#pragma unroll
    for (int i = 0; i < Items; ++i)
      value[i] = value[i] * scale[i];
  }
  if (out != nullptr) {
#pragma unroll
    for (int i = 0; i < Items; ++i)
      out[base + tid + 256 * i] = value[i];
  }
  if (out_bf16 != nullptr) {
#pragma unroll
    for (int i = 0; i < Items; ++i)
      out_bf16[base + tid + 256 * i] = hip_bfloat16(value[i]);
  }
}

template<int... Items>
bool LaunchHeldNormOfWidth(const float* x, const float* weight, float* out,
                           void* out_bf16, std::size_t rows, std::size_t dim,
                           float eps, hipStream_t stream) {
  const auto go = [&]<int N>() {
    if (dim != static_cast<std::size_t>(N) * 256)
      return false;
    HeldRMSNormKernel<N><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        x, weight, out, static_cast<hip_bfloat16*>(out_bf16), dim, eps);
    SUPERROC_CHECK_LAUNCH("HeldRMSNormKernel");
    return true;
  };
  return (go.template operator()<Items>() || ...);
}

// False for a width without a kernel. SUPERROC_HELD_NORM=0 turns all off.
inline bool TryLaunchHeldRMSNorm(const float* x, const float* weight,
                                 float* out, void* out_bf16, std::size_t rows,
                                 std::size_t dim, float eps,
                                 hipStream_t stream) {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_HELD_NORM");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on &&
         LaunchHeldNormOfWidth<4, 6, 8, 9, 10, 11, 12, 16, 20, 21, 24, 26>(
             x, weight, out, out_bf16, rows, dim, eps, stream);
}

}  // namespace
}  // namespace superroc::hip
