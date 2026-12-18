#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace superroc::models::qwen38_flash_next::rocm::pack63 {
// Private handoff only. Callers require 128-row multiples, 4 x 2048,
// 2 injection parts, 8 routed experts, 257 gate stride and Q8 256 x 8192.
// Returns true when `inv_rms` was written and the F16 norm rows were not.
bool Vec(float* res, const float* block, const float* inject,
         const float* gamma, __half* xn, void* packed, unsigned n, float eps,
         hipStream_t stream, float* defer, float* out, const float* w,
         const void* view85 = nullptr, bool reference95 = false,
         void* res16 = nullptr, float* inv_rms = nullptr);
bool Moe(float* res, const __half* rows, const float* weights, const float* sh,
         const float* gate, const float* inject, const float* gamma, __half* xn,
         void* packed, unsigned n, float eps, hipStream_t stream,
         const float* prior, const float* prior_w, const float* w, float* out,
         const void* view85 = nullptr, bool reference95 = false,
         void* res16 = nullptr, float* inv_rms = nullptr);
void Scaled96(const float4* values, const float* inv, unsigned* packed,
              unsigned* native, unsigned* prior, unsigned count);
void Edge95(const float4* x, unsigned* out, unsigned count);
void Down(const void* w, const void* packed, __half* y, unsigned n,
          hipStream_t stream);
}  // namespace superroc::models::qwen38_flash_next::rocm::pack63
