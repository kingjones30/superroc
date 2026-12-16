// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

// Flash Next hc56::Pack weights, 320 -> 4 x 2560. Low-rank input has 16 Q8_1
// blocks per row, the first ten live. Optional debug gates are for fixture use
// only.
extern "C" int qfn_hc56(const void* weights, const void* low, const float* xn,
                        const float* inject_w, float* mixed, float* inject,
                        void* mixed_q8, int8_t* fp4_q, float* fp4_d, int tokens,
                        hipStream_t stream, float* debug_gates);
