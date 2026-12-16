// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

// Qwen4 q4mix62::Pack weights, 256 -> 4 x 2048. Low-rank input has 16 Q8_1
// blocks per row, the first eight live. Optional debug gates are for fixture
// use only.
extern "C" int qfn_q4mix62(const void* weights, const void* low,
                           const float* xn, const float* inject_w, float* mixed,
                           float* inject, void* mixed_q8, int8_t* fp4_q,
                           float* fp4_d, int tokens, hipStream_t stream,
                           float* debug_gates);

namespace superroc::models::qwen38_flash_next::rocm {
bool Q4Norm62(float* res, const float* block, const float* inject,
              const float* gamma, float* xn, void* q8, float eps,
              const float* shared_out, const float* gate, bool moe, unsigned n,
              hipStream_t stream);
}
