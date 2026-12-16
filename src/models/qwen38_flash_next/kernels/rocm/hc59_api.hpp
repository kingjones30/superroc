// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <cstdlib>

namespace hc59 {
// The caller must already have selected hc56::Use(n) and its packed weights.
inline int Mode(int n) {
  static const int mode = [] {
    const auto* v = std::getenv("SUPERROC_FN_FUSE59");
    return v && *v >= '1' && *v <= '3' && !v[1] ? *v - '0' : 0;
  }();
  if (mode == 3)
    return n == 2 || n == 3 ? 1 : 0;
  return n >= 1 && n <= 4 ? mode : 0;
}
}  // namespace hc59

// Flash Next hc56::Pack weights, 320 -> 4 x 2560. Low-rank input has 16 Q8_1
// blocks per row, the first ten live. Optional debug gates are for fixture use
// only.
extern "C" int qfn_hc59(const void* weights, const void* low, const float* xn,
                        const float* inject_w, float* mixed, float* inject,
                        void* mixed_q8, int8_t* fp4_q, float* fp4_d, int tokens,
                        hipStream_t stream, float* debug_gates);
