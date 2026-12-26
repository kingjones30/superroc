// The 8-bit block format written by the kernel that made the values.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_QFOLD_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_QFOLD_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::hip {

// QFOLD_ATTN: write the Q8_1 block a wave owns, from the wave's own 32
// final out values. `out_index` is this lane's element index in the float
// buffer (blocks are out_index/32); every lane of the wave holds one
// consecutive, 32-aligned element, so lane j == element j of the block.
// The reduction reproduces superroc_fp4_k_q8_1_quant / the shared
// superroc_fp4_q8_1_quant_block byte for byte: amax starts at 0 and only
// updates on a strict |v| > amax, so zeros and NaN never compete (the (a > 0)
// guard is that rule); |v| ties resolve to the lowest lane = the serial
// first-wins order; d = signed_max / 127; codes = roundf(v * 1/d); no sum.
// Caller guarantees the whole wave is active (the launch sites keep
// block/warp strides 32-aligned and the pair count a multiple of 32).
__device__ __forceinline__ void Inkling2QFoldAttnWave(float v,
                                                      std::uint32_t out_index,
                                                      std::int8_t* qs,
                                                      float* ds) {
  const float a = fabsf(v);
  const float ai = (a > 0.0F) ? a : 0.0F;  // serial amax's competitor
  float m = ai;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffULL, m, off));
  }
  const unsigned ballot =
      static_cast<unsigned>(__ballot_sync(0xffffffffULL, ai == m));
  const int winner = __ffs(ballot) - 1;
  const float vmax = __shfl_sync(0xffffffffULL, v, winner);
  const float mx = (m > 0.0F) ? vmax : 0.0F;  // all-zero block: max stays +0
  const float d = mx / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const std::uint32_t b = out_index >> 5;
  const std::uint32_t lane = out_index & 31U;
  if (lane == 0U) {
    ds[b] = d;
  }
  qs[static_cast<std::size_t>(b) * 32U + lane] =
      static_cast<std::int8_t>(roundf(v * id));
}

}  // namespace superroc::hip
#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_QFOLD_HPP_
