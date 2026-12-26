#ifndef SUPERROC_CORE_HIP_ROWS_EPILOGUE_HPP_
#define SUPERROC_CORE_HIP_ROWS_EPILOGUE_HPP_

// The end of a launch over a few rows: the workgroup that finishes last adds
// the launch's output to the residual rows and runs the RMSNorm (and the Q8_1
// copy) that the next launch reads. Device code only.
//
// Every row keeps the arithmetic of the one-row kernels, which split the sum of
// squares over 256 threads and fold it in halves. All rows go through the same
// barriers together, so the end of four rows takes about as long as the end of
// one.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/rocm_fp4/superroc_fp4_q8_row.hpp"

namespace superroc::hip::rows_epilogue {

/// Threads that share the sum of one row.
inline constexpr std::uint32_t kRowThreads = 256;

/// hidden += a (+ b), normed = rmsnorm(hidden) * weight. Rows lie `dim` apart.
struct AddNorm {
  float* hidden;
  const float* weight;  // null = 1
  float* normed;
  std::uint32_t dim;
  float eps;
};

/// True in every thread of the workgroup that finishes last. The caller fences
/// its writes before the call. `counter` is zero between launches; two launches
/// that share it must not overlap.
__device__ __forceinline__ bool FinishedLast(unsigned int* counter,
                                             unsigned int blocks) {
  __shared__ int last;
  __syncthreads();
  if (threadIdx.x == 0U) {
    const unsigned int before = atomicAdd(counter, 1U);
    last = before == blocks - 1U ? 1 : 0;
    if (last != 0) {
      *counter = 0U;
    }
  }
  __syncthreads();
  if (last == 0) {
    return false;
  }
  __threadfence();
  return true;
}

__device__ __forceinline__ float ReadOther(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// Runs `n` for kRows rows in a workgroup of kThreads threads (a multiple of
/// 256). The rows of `a` and `b` lie `n.dim` apart; `b` may be null. The normed
/// rows are visible to the workgroup when it returns.
template<int kRows, std::uint32_t kThreads>
__device__ __forceinline__ void RunAddNorm(const AddNorm& n, const float* a,
                                           const float* b) {
  constexpr int kGroups = static_cast<int>(kThreads / kRowThreads);
  constexpr int kTurns = (kRows + kGroups - 1) / kGroups;
  static_assert(kGroups >= 1 && kThreads % kRowThreads == 0U);
  __shared__ float sums[kTurns][kThreads];
  const std::uint32_t tid = threadIdx.x % kRowThreads;
  const int group = static_cast<int>(threadIdx.x / kRowThreads);
#pragma unroll
  for (int turn = 0; turn < kTurns; ++turn) {
    const int row = turn * kGroups + group;
    float sum_sq = 0.0F;
    if (row < kRows) {
      const std::size_t at = static_cast<std::size_t>(row) * n.dim;
      for (std::uint32_t i = tid; i < n.dim; i += kRowThreads) {
        const float add = b != nullptr
                              ? ReadOther(a + at + i) + ReadOther(b + at + i)
                              : ReadOther(a + at + i);
        const float value = n.hidden[at + i] + add;
        n.hidden[at + i] = value;
        sum_sq += value * value;
      }
    }
    sums[turn][threadIdx.x] = sum_sq;
  }
  __syncthreads();
  for (std::uint32_t half = kRowThreads / 2U; half > 0U; half /= 2U) {
    if (tid < half) {
#pragma unroll
      for (int turn = 0; turn < kTurns; ++turn) {
        sums[turn][threadIdx.x] += sums[turn][threadIdx.x + half];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int turn = 0; turn < kTurns; ++turn) {
    const int row = turn * kGroups + group;
    if (row < kRows) {
      const std::size_t at = static_cast<std::size_t>(row) * n.dim;
      const float mean_sq =
          sums[turn][static_cast<std::uint32_t>(group) * kRowThreads] /
          static_cast<float>(n.dim);
      const float inv_rms = rsqrtf(mean_sq + n.eps);
      for (std::uint32_t i = tid; i < n.dim; i += kRowThreads) {
        const float w = n.weight != nullptr ? n.weight[i] : 1.0F;
        n.normed[at + i] = (n.hidden[at + i] * inv_rms) * w;
      }
    }
  }
  __syncthreads();
}

/// The Q8_1 copy of kRows rows of `dim` values that this workgroup wrote.
template<int kRows>
__device__ __forceinline__ void RunQuantize(const float* x, std::int8_t* qs,
                                            float* ds, std::uint32_t dim) {
  const std::uint32_t blocks = static_cast<std::uint32_t>(kRows) * (dim / 32U);
  for (std::uint32_t b = threadIdx.x; b < blocks; b += blockDim.x) {
    superroc_fp4_q8_1_quant_block(x, qs, ds, static_cast<int>(b));
  }
}

}  // namespace superroc::hip::rows_epilogue

#endif  // SUPERROC_CORE_HIP_ROWS_EPILOGUE_HPP_
