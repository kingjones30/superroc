// SPDX-License-Identifier: MIT
// Include inside a private namespace in HIP code with the FP4 steps in scope.
#pragma once

__device__ __forceinline__ int2 xp_fp4_codebook16(int q4) {
  const uint32_t values0 = SUPERROC_FP4_STEPS.code[0];
  const uint32_t values1 = SUPERROC_FP4_STEPS.code[1];
  const uint32_t values2 = SUPERROC_FP4_STEPS.code[2];
  const uint32_t values3 = SUPERROC_FP4_STEPS.code[3];

  const uint32_t q_even = (uint32_t)q4;
  const uint32_t q_odd = (uint32_t)q4 >> 4;

  const uint32_t v_even_low =
      __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
  const uint32_t v_odd_low =
      __builtin_amdgcn_perm(values1, values0, q_odd & 0x07070707u);
  const uint32_t v_even_high =
      __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
  const uint32_t v_odd_high =
      __builtin_amdgcn_perm(values3, values2, q_odd & 0x07070707u);

  const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
  const uint32_t mask_odd = 0x03020100u | ((q_odd & 0x08080808u) >> 1);

  return make_int2(__builtin_amdgcn_perm(v_even_high, v_even_low, mask_even),
                   __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd));
}

__device__ __forceinline__ int2 xp_fp5_codes(uint32_t word, uint32_t high,
                                             int l) {
  const uint32_t xl = ::superroc::core::Fp5Levels(word, high >> (4 * l));
  const uint32_t yl =
      ::superroc::core::Fp5Levels(word >> 4, high >> (16 + 4 * l));
  return make_int2((int)::superroc::core::Fp5Codes(xl),
                   (int)::superroc::core::Fp5Codes(yl));
}

__device__ __forceinline__ int xp_ld32(const uint8_t* p) {
  return (int)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24));
}
