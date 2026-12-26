// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::qwen38_flash_next::rocm {
// File types 101 and 131 share the fast block layout. The reader selects
// the codebook for the entire model. Inputs here are FP4 GEMV Q8 rows.
// rank = hidden / 8. A quantized inject is four additional down rows.
// Output lo includes SiLU(x / 4); inject never passes through SiLU.
bool Hc267Down(const void* down, const void* inject_w, const std::int8_t* q,
               const float* d, float* lo, float* inject, unsigned rows,
               unsigned hidden, hipStream_t stream);
// One block emits 32 mixed values and their optional cached copies.
// F32 injection keeps the unfused 256-element partials and wave order.
bool Hc267Up(const void* up, const std::int8_t* q, const float* d,
             const float* xn, const float* inject_w, float* mixed,
             float* inject, void* mixed_q8, std::int8_t* mixed_fp4_q,
             float* mixed_fp4_d, unsigned rows, unsigned hidden,
             hipStream_t stream);
}  // namespace superroc::models::qwen38_flash_next::rocm
