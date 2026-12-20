#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::nemochonk::rocm {

__device__ __forceinline__ std::uint32_t ScoreKey(float v) {
  const std::uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

// Ordered compaction for gfx1151 wave32. Each wave owns a contiguous range.
// Count first, then scatter by wave prefix and lane rank. This fixes both
// the tie break and the order of the subsequent floating-point reduction.
template<unsigned Threads, unsigned Shift>
__device__ __forceinline__ void DsaCompact(const float* row, unsigned n,
                                           unsigned threshold, unsigned keep,
                                           unsigned ties, std::int32_t* dst) {
  constexpr unsigned waves = Threads / 32;
  __shared__ unsigned above[waves], equal[waves];
  const unsigned wave = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  const unsigned width = ((n + Threads - 1) / Threads) * 32;
  const unsigned begin = wave * width;
  const unsigned end = min(begin + width, n);
  unsigned gt = 0, eq = 0;
  for (unsigned i = begin; i < end; i += 32) {
    const unsigned j = i + lane;
    const unsigned key = j < end ? ScoreKey(row[j]) >> Shift : 0u;
    gt += __popc(static_cast<unsigned>(__ballot(j < end && key > threshold)));
    eq += __popc(static_cast<unsigned>(__ballot(j < end && key == threshold)));
  }
  if (lane == 0) {
    above[wave] = gt;
    equal[wave] = eq;
  }
  __syncthreads();
  gt = 0;
  eq = 0;
  for (unsigned w = 0; w < wave; ++w) {
    gt += above[w];
    eq += equal[w];
  }
  const unsigned lower = (1u << lane) - 1;
  for (unsigned i = begin; i < end; i += 32) {
    const unsigned j = i + lane;
    const unsigned key = j < end ? ScoreKey(row[j]) >> Shift : 0u;
    const unsigned a =
        static_cast<unsigned>(__ballot(j < end && key > threshold));
    const unsigned b =
        static_cast<unsigned>(__ballot(j < end && key == threshold));
    const unsigned rank = eq + __popc(b & lower);
    if (j < end && key > threshold)
      dst[gt + __popc(a & lower)] = static_cast<std::int32_t>(j);
    if (j < end && key == threshold && rank < ties)
      dst[keep - ties + rank] = static_cast<std::int32_t>(j);
    gt += __popc(a);
    eq += __popc(b);
  }
}

}  // namespace superroc::models::nemochonk::rocm
