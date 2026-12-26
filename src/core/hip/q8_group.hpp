#pragma once
// Groups of 32 neighbouring values, one per lane, as eight-bit codes and a
// scale each.

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/core/hip/matrix_rows.hpp"

namespace superroc::hip {

// The codes of superroc_fp4_k_q8_1_quant, which one thread computes there: the
// first value of the largest magnitude sets the scale with its sign, and a NaN
// is never the largest. Every stage runs over all groups before the next one
// starts, so that no group waits for the results of another. `code` are the
// lane's codes; `scale` is the same in every lane.
template<int Groups>
__device__ __forceinline__ void Q8Groups(const float (&value)[Groups],
                                         std::int8_t (&code)[Groups],
                                         float (&scale)[Groups]) {
  using matrix_rows::Neighbour;
  float largest[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g)
    largest[g] = fmaxf(fabsf(value[g]), 0.0F);
#pragma unroll
  for (int g = 0; g < Groups; ++g)
    largest[g] = fmaxf(largest[g], Neighbour<16>(largest[g]));
#pragma unroll
  for (int g = 0; g < Groups; ++g)
    largest[g] = fmaxf(largest[g], Neighbour<8>(largest[g]));
#pragma unroll
  for (int g = 0; g < Groups; ++g)
    largest[g] = fmaxf(largest[g], Neighbour<4>(largest[g]));
#pragma unroll
  for (int g = 0; g < Groups; ++g)
    largest[g] = fmaxf(largest[g], Neighbour<2>(largest[g]));
#pragma unroll
  for (int g = 0; g < Groups; ++g)
    largest[g] = fmaxf(largest[g], Neighbour<1>(largest[g]));
  std::uint32_t first[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    // The top bit stands in when no lane has it: a group of NaNs.
    const std::uint32_t at =
        __builtin_amdgcn_ballot_w32(fabsf(value[g]) == largest[g]);
    first[g] = static_cast<std::uint32_t>(__builtin_ctz(at | 0x80000000U));
  }
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const float peak = __builtin_bit_cast(
        float, __builtin_amdgcn_readlane(
                   __builtin_bit_cast(std::uint32_t, value[g]), first[g]));
    // A group of zeros or NaNs: the scale is +0.
    scale[g] = largest[g] > 0.0F ? peak / 127.F : 0.0F;
  }
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const float id = scale[g] != 0.F ? 1.0F / scale[g] : 0.F;
    code[g] = static_cast<std::int8_t>(roundf(value[g] * id));
  }
}

}  // namespace superroc::hip
