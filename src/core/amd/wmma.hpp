#pragma once

// Public kernel contract: gfx11 replicated A/B, interleaved C/D.
// Vendor MMQ uses its own architecture-specific fragment layouts.
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1200__) || defined(__gfx1201__))
#include <hip/hip_runtime.h>

#include "src/core/amd/wmma_layout.hpp"
namespace superroc::amd::wmma {
template <int Wave>
__device__ __forceinline__ unsigned lane() {
  unsigned n = __builtin_amdgcn_mbcnt_lo(~0u, 0);
  if constexpr (Wave == 64) n = __builtin_amdgcn_mbcnt_hi(~0u, n);
  return n;
}

// The column is lane % 16 on both architectures. Gfx11 distributes a
// column round-robin across 16-lane groups. Gfx12 assigns contiguous
// chunks. All lanes execute the same shuffles, including both wave sizes.
template <int Wave, bool ToNative, typename Vec>
__device__ __forceinline__ Vec transpose(Vec x, unsigned l) {
  return reorder<Wave, ToNative>(x, l, [](auto value, unsigned mask, unsigned) {
    return __shfl_xor(value, mask, Wave);
  });
}

template <class Half, class Full>
__device__ __forceinline__ Half part(Full x, unsigned group) {
  Half p;
  __builtin_memcpy(
      &p, reinterpret_cast<const unsigned char*>(&x) + sizeof(Half) * group,
      sizeof(Half));
  return p;
}

template <bool BF, class V, class C>
// Keep large unrolled attention kernels from duplicating both lane
// permutations in every tile (pathological compile time on ROCm 7.2).
__device__ __attribute__((noinline)) C floating(V a, V b, C c) {
  static_assert(sizeof(V) == 32);
  using F = _Float16 __attribute__((ext_vector_type(8)));
  using B = short __attribute__((ext_vector_type(8)));
  const unsigned l = lane<32>(), g = l / 16;
  c = transpose<32, true>(c, l);
  if constexpr (BF) {
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(part<B>(a, g),
                                                          part<B>(b, g), c);
  } else {
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(part<F>(a, g),
                                                         part<F>(b, g), c);
  }
  return transpose<32, false>(c, l);
}

template <int Wave, int Bits, bool SA, bool SB, bool Clamp, class V, class C>
__device__ __forceinline__ C integer(V a, V b, C c) {
  static_assert(sizeof(V) == Bits * 2);
  const unsigned l = lane<Wave>(), g = l / 16;
  c = transpose<Wave, true>(c, l);
  if constexpr (Wave == 64) {
    static_assert(Bits == 8);
    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(
        SA, part<int>(a, g), SB, part<int>(b, g), c, Clamp);
  } else if constexpr (Bits == 4) {
    c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(
        SA, part<int>(a, g), SB, part<int>(b, g), c, Clamp);
  } else {
    using I = int __attribute__((ext_vector_type(2)));
    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        SA, part<I>(a, g), SB, part<I>(b, g), c, Clamp);
  }
  return transpose<Wave, false>(c, l);
}
}  // namespace superroc::amd::wmma
#define SR_WMMA_F16 ::superroc::amd::wmma::floating<false>
#define SR_WMMA_BF16 ::superroc::amd::wmma::floating<true>
#define SR_WMMA_I4(sa, a, sb, b, c, cl) \
  ::superroc::amd::wmma::integer<32, 4, sa, sb, cl>(a, b, c)
#define SR_WMMA_I8(sa, a, sb, b, c, cl) \
  ::superroc::amd::wmma::integer<32, 8, sa, sb, cl>(a, b, c)
#define SR_WMMA_I8_64(sa, a, sb, b, c, cl) \
  ::superroc::amd::wmma::integer<64, 8, sa, sb, cl>(a, b, c)
#else
#define SR_WMMA_F16 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#define SR_WMMA_BF16 __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
#define SR_WMMA_I4 __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32
#define SR_WMMA_I8 __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
#define SR_WMMA_I8_64 __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64
#endif
