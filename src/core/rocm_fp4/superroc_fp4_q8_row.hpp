#pragma once
// One 32-value block of ggml quantize_row_q8_1. The loop is the body of
// superroc_fp4_k_q8_1_quant: the signed maximum sets the scale, codes are
// round(v / d) stored as int8. One thread owns block b. A caller that
// just wrote x from other threads must syncthreads first.

#include <hip/hip_runtime.h>

#include <cstdint>

__device__ __forceinline__ void superroc_fp4_q8_1_quant_block(const float* x,
                                                              int8_t* qs,
                                                              float* ds,
                                                              int b) {
  const float* xb = x + (size_t)b * 32;
  float amax = 0.f;
  float max = 0.f;
  for (int j = 0; j < 32; ++j) {
    const float v = xb[j];
    const float a = fabsf(v);
    if (a > amax) {
      amax = a;
      max = v;
    }
  }
  const float d = max / 127.f;
  const float id = d != 0.f ? 1.0f / d : 0.f;
  ds[b] = d;
  int8_t* qb = qs + (size_t)b * 32;
  for (int j = 0; j < 32; ++j) {
    qb[j] = (int8_t)roundf(xb[j] * id);
  }
}
