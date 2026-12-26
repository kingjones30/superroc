#ifndef SUPERROC_MODELS_QWEN_HIP_KERNELS_NORM_LOOPS_HPP_
#define SUPERROC_MODELS_QWEN_HIP_KERNELS_NORM_LOOPS_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>

namespace superroc::hip {

/// Values a thread asks for before it uses the first of them. A row norm is
/// one 256-thread block, so each thread walks dim / 256 values. Asking for one
/// value, adding it and asking for the next waits for memory at every value.
inline constexpr std::size_t kNormAhead = 8;

/// Calls body(i, v) for i = first, first + step, ... below dim, in that order,
/// with v = load(i); the loads of kNormAhead values are issued together.
template<typename Load, typename Body>
__device__ __forceinline__ void ForNormValues(std::size_t first,
                                              std::size_t step, std::size_t dim,
                                              Load load, Body body) {
  std::size_t i = first;
  for (; i + (kNormAhead - 1) * step < dim; i += kNormAhead * step) {
    decltype(load(i)) values[kNormAhead];
#pragma unroll
    for (std::size_t j = 0; j < kNormAhead; ++j) {
      values[j] = load(i + j * step);
    }
#pragma unroll
    for (std::size_t j = 0; j < kNormAhead; ++j) {
      body(i + j * step, values[j]);
    }
  }
  for (; i < dim; i += step) {
    body(i, load(i));
  }
}

/// Orders shared memory between the waves of a block. Unlike __syncthreads it
/// leaves the vector caches alone.
__device__ __forceinline__ void NormMeet() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/// The sum of one value of each of 256 threads in the order of the row norms:
/// values 128 apart first, then 64, down to neighbours. The first wave does all
/// of it. `slots` may be used again when the call returns.
__device__ __forceinline__ float NormBlockSum(float value, float* slots) {
  const unsigned tid = threadIdx.x;
  slots[tid] = value;
  NormMeet();
  if (tid < 32) {
    float part[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      part[i] = slots[tid + 32 * i];
    }
#pragma unroll
    for (unsigned half = 4; half > 0; half /= 2) {
#pragma unroll
      for (unsigned i = 0; i < half; ++i) {
        part[i] = part[i] + part[i + half];
      }
    }
    float sum = part[0];
#pragma unroll
    for (unsigned apart = 16; apart > 0; apart /= 2) {
      sum += __shfl_down(sum, apart);
    }
    if (tid == 0) {
      slots[0] = sum;
    }
  }
  NormMeet();
  const float sum = slots[0];
  NormMeet();
  return sum;
}

struct NormPair {
  float value;
  float weight;
};

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // SUPERROC_MODELS_QWEN_HIP_KERNELS_NORM_LOOPS_HPP_
