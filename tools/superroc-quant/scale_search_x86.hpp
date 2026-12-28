// superroc-quant fast exact scale search (SPEC-FQ1 part 2).
//
// Provides AVX2 and AVX-512F versions of the two exhaustive searches in
// rocmfp4_encode.hpp, chosen once at run time by cpuid
// (__builtin_cpu_supports). All functions here are exact: the vector unit
// only pre-filters candidates; every surviving candidate runs today's scalar
// BlockMseForScale / ...Weighted and applies today's comparison and tie rule.
// Visiting order, the lower_done rule and the NaN / infinity / zero handling
// are unchanged.
//
// How to include: rocmfp4_encode.hpp defines the scalar functions first and
// then includes this file, so the scalar symbols below are already declared.
// Standalone users include rocmfp4_encode.hpp (which pulls this file in).
// This header never includes rocmfp4_encode.hpp itself.
//
// Margin proof (approx pre-filter). For one candidate scale the vector unit
// computes the 32 (or 16) codes by vector compares and the squared errors by
// vector multiplies, then sums them in any order into a float `approx`. Each
// square needs one rounding and each addition needs one rounding; with at most
// 32 terms the accumulated relative rounding on either side (scalar
// sequential sum vs vector tree sum) is below 32 * 2^-24 (about 1.9e-6 per
// side, under 4e-6 combined for the comparison, plus one multiply rounding
// each — still two orders of magnitude below the 1e-4 margin). Concretely let
// S be the exact real sum, F_s the scalar float sum and F_v the vector float
// sum: |F_s - S| / S and |F_v - S| / S are each < 32 * 2^-24 when the sum is
// finite and normal (no overflow to infinity, no NaN input). Then
//   F_v > best * (1 + 1e-4)  implies  S > best  implies  F_s > best,
// because the two float sums cannot disagree by more than ~4e-6 relative
// while the threshold demands a 1e-4 relative excess. Hence a pruned
// candidate would also have lost in the scalar loop (its exact err exceeds
// best_err, so the scalar early-exit would have returned > best_err and the
// comparison `err < best_err` would be false, with `err == best_err` also
// false). Non-finite cases are safe by construction: a NaN approx never
// satisfies `>` so it falls through to the scalar path, and an infinite
// approx only prunes when the scalar sum is also infinite (finite inputs with
// an overflowing square, or infinite inputs whose scalar error is likewise
// infinite), which also loses. Zero stays exact (all terms zero on both
// sides).
//
// Upward early stop (exact). On the upward side (increasing scale byte e, and
// therefore non-decreasing scale_half over 1..126) stop once
// scale_half * 0.5 >= max_abs. Then for every element |x| <= max_abs we have
// |x| / scale_half <= 0.5, so BestIndexScaled returns 0 for every element
// (the NaN / infinite inputs return 0 by the same guard on both paths) and
// DecodedMagScaled returns 0, hence y = 0 and the block error is the constant
// sum x_i^2 (unweighted) or sum w_i * x_i^2 (weighted), independent of the
// scale. Every larger scale satisfies the same inequality (scales only grow),
// so every larger scale has the same constant error. The tie rule keeps the
// smaller index (`err == best_err && e < best_e`), therefore no larger index
// can ever replace the first all-zero scale: if the constant is strictly
// better it is already the best after the first such scale, and later ties
// lose; if it is not better, it and all later ties lose. So processing the
// first all-zero scale and then ignoring the rest of the upward side is
// exact. Applies identically to the weighted search (weights are fixed for
// the block; y = 0 gives sum w_i * x_i^2 regardless of scale).

#ifndef SUPERROC_QUANT_SCALE_SEARCH_X86_HPP_
#define SUPERROC_QUANT_SCALE_SEARCH_X86_HPP_

#include <cmath>
#include <cstdint>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace superroc {
namespace quant_tool {

// Scalar functions defined in rocmfp4_encode.hpp (already declared when this
// file is included from there; re-declared here for standalone use).
[[nodiscard]] inline float ScaleFromByte(std::uint8_t e) noexcept;
[[nodiscard]] inline int NearestScaleUe4M3(float target_scale_half) noexcept;
inline float BlockMseForScale(const float* x, int n, int e,
                              float best_err) noexcept;
inline float BlockMseForScaleWeighted(const float* x, const float* w, int n,
                                       int e, float best_err) noexcept;
[[nodiscard]] inline std::uint8_t BestIndexScaled(float x,
                                                 float inv_scale_half) noexcept;
inline void PrepareMseWeights(const float* __restrict x, int n,
                              const float* __restrict quant_weights,
                              float sigma2, float* __restrict out,
                              float& max_abs, float& max_abs_weight,
                              bool& all_finite) noexcept;
[[nodiscard]] inline std::uint8_t ChooseScaleExhaustive(
    const float* x, int n, float max_abs) noexcept;
[[nodiscard]] inline std::uint8_t ChooseScaleExhaustiveWeighted(
    const float* x, const float* mse_weights, int n, float max_abs,
    float max_abs_weight) noexcept;

namespace x86 {

// Test hook (FQ2 part 3): force the dispatch path. Production never sets it.
// A test whose threads force different paths defines
// SUPERROC_QUANT_PATH_PER_THREAD.
inline int& ForcedPath() noexcept {
#ifdef SUPERROC_QUANT_PATH_PER_THREAD
  static thread_local int forced = -1;
#else
  static int forced = -1;
#endif
  return forced;
}

// Runtime path, chosen once: 0 = scalar, 1 = AVX2, 2 = AVX-512F.
inline int Path() noexcept {
  if (ForcedPath() >= 0) return ForcedPath();
#if defined(__x86_64__) || defined(__i386__)
  static int cached = -1;
  if (cached < 0) {
    __builtin_cpu_init();
#if defined(__AVX512F__) || 1
    if (__builtin_cpu_supports("avx512f"))
      cached = 2;
    else
#endif
        if (__builtin_cpu_supports("avx2"))
      cached = 1;
    else
      cached = 0;
  }
  return cached;
#else
  return 0;
#endif
}

#if defined(__x86_64__) || defined(__i386__)

// ---- AVX2 approx errors ----
// Fused mag-output variant for n == 32 (FAST): fills signed mags (32 floats)
// while computing the approx sum; on prune the mags are partial and ignored,
// on success they are complete and reused for the exact scalar sum, saving
// the BestCodes recompute. Exact: mags are the same byte-equal levels.
__attribute__((target("avx2"))) inline float ApproxErrAvx2Mags(
    const float* x, float scale_half, float inv, float prune_above,
    float* mags_out) noexcept {
  const __m256 vscale = _mm256_set1_ps(scale_half);
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 v0p5 = _mm256_set1_ps(0.5f);
  const __m256 v1p5 = _mm256_set1_ps(1.5f);
  const __m256 v2p5 = _mm256_set1_ps(2.5f);
  const __m256 v3p5 = _mm256_set1_ps(3.5f);
  const __m256 v5 = _mm256_set1_ps(5.0f);
  const __m256 v7 = _mm256_set1_ps(7.0f);
  const __m256 v9 = _mm256_set1_ps(9.0f);
  const __m256 v1 = _mm256_set1_ps(1.0f);
  const __m256 v2 = _mm256_set1_ps(2.0f);
  const __m256 v3 = _mm256_set1_ps(3.0f);
  const __m256 v4 = _mm256_set1_ps(4.0f);
  const __m256 v6 = _mm256_set1_ps(6.0f);
  const __m256 v8 = _mm256_set1_ps(8.0f);
  const __m256 v10 = _mm256_set1_ps(10.0f);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vbig = _mm256_set1_ps(3.0e38f);
  const __m256 vsignbit = _mm256_set1_ps(-0.0f);
  __m256 vsum = _mm256_setzero_ps();
  for (int i = 0; i < 32; i += 8) {
    const __m256 vx = _mm256_loadu_ps(x + i);
    const __m256 vax = _mm256_andnot_ps(vsignbit, vx);
    const __m256 va = _mm256_mul_ps(vax, vinv);
    const __m256 vnan = _mm256_cmp_ps(vx, vx, _CMP_NEQ_UQ);
    const __m256 vover = _mm256_cmp_ps(vax, vbig, _CMP_GT_OQ);
    const __m256 vbad = _mm256_or_ps(vnan, vover);
    __m256 vmag = vzero;
    vmag = _mm256_blendv_ps(vmag, v1, _mm256_cmp_ps(va, v0p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v2, _mm256_cmp_ps(va, v1p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v3, _mm256_cmp_ps(va, v2p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v4, _mm256_cmp_ps(va, v3p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v6, _mm256_cmp_ps(va, v5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v8, _mm256_cmp_ps(va, v7, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v10, _mm256_cmp_ps(va, v9, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, vzero, vbad);
    const __m256 vneg = _mm256_cmp_ps(vx, vzero, _CMP_LT_OQ);
    const __m256 vsmag =
        _mm256_blendv_ps(vmag, _mm256_sub_ps(vzero, vmag), vneg);
    _mm256_storeu_ps(mags_out + i, vsmag);
    const __m256 vy = _mm256_mul_ps(vsmag, vscale);
    const __m256 vd = _mm256_sub_ps(vx, vy);
    vsum = _mm256_add_ps(vsum, _mm256_mul_ps(vd, vd));
    {
      __m128 lo = _mm256_castps256_ps128(vsum);
      __m128 hi = _mm256_extractf128_ps(vsum, 1);
      __m128 s = _mm_add_ps(lo, hi);
      s = _mm_hadd_ps(s, s);
      s = _mm_hadd_ps(s, s);
      if (_mm_cvtss_f32(s) > prune_above) return _mm_cvtss_f32(s);
    }
  }
  __m128 lo = _mm256_castps256_ps128(vsum);
  __m128 hi = _mm256_extractf128_ps(vsum, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

// prune_above: when the partial sum already exceeds this, return early: the
// remaining terms are non-negative (w >= 0, d^2 >= 0; NaN inputs make the full
// sum NaN, which also loses), so the full sum would exceed it too.
__attribute__((target("avx2"))) inline float ApproxErrAvx2(
    const float* x, int n, float scale_half, float inv,
    float prune_above) noexcept {
  const __m256 vscale = _mm256_set1_ps(scale_half);
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 v0p5 = _mm256_set1_ps(0.5f);
  const __m256 v1p5 = _mm256_set1_ps(1.5f);
  const __m256 v2p5 = _mm256_set1_ps(2.5f);
  const __m256 v3p5 = _mm256_set1_ps(3.5f);
  const __m256 v5 = _mm256_set1_ps(5.0f);
  const __m256 v7 = _mm256_set1_ps(7.0f);
  const __m256 v9 = _mm256_set1_ps(9.0f);
  const __m256 v1 = _mm256_set1_ps(1.0f);
  const __m256 v2 = _mm256_set1_ps(2.0f);
  const __m256 v3 = _mm256_set1_ps(3.0f);
  const __m256 v4 = _mm256_set1_ps(4.0f);
  const __m256 v6 = _mm256_set1_ps(6.0f);
  const __m256 v8 = _mm256_set1_ps(8.0f);
  const __m256 v10 = _mm256_set1_ps(10.0f);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vbig = _mm256_set1_ps(3.0e38f);
  const __m256 vsignbit = _mm256_set1_ps(-0.0f);
  __m256 vsum = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) {
    const __m256 vx = _mm256_loadu_ps(x + i);
    const __m256 vax = _mm256_andnot_ps(vsignbit, vx);
    const __m256 va = _mm256_mul_ps(vax, vinv);
    const __m256 vnan = _mm256_cmp_ps(vx, vx, _CMP_NEQ_UQ);
    const __m256 vover = _mm256_cmp_ps(vax, vbig, _CMP_GT_OQ);
    const __m256 vbad = _mm256_or_ps(vnan, vover);
    __m256 vmag = vzero;
    vmag = _mm256_blendv_ps(vmag, v1, _mm256_cmp_ps(va, v0p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v2, _mm256_cmp_ps(va, v1p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v3, _mm256_cmp_ps(va, v2p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v4, _mm256_cmp_ps(va, v3p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v6, _mm256_cmp_ps(va, v5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v8, _mm256_cmp_ps(va, v7, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v10, _mm256_cmp_ps(va, v9, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, vzero, vbad);
    const __m256 vneg = _mm256_cmp_ps(vx, vzero, _CMP_LT_OQ);
    const __m256 vsmag =
        _mm256_blendv_ps(vmag, _mm256_sub_ps(vzero, vmag), vneg);
    const __m256 vy = _mm256_mul_ps(vsmag, vscale);
    const __m256 vd = _mm256_sub_ps(vx, vy);
    vsum = _mm256_add_ps(vsum, _mm256_mul_ps(vd, vd));
    // Early exit: hadd the running sum and stop when it already exceeds the
    // prune threshold. Remaining terms are >= 0, so the full sum would too.
    {
      __m128 lo = _mm256_castps256_ps128(vsum);
      __m128 hi = _mm256_extractf128_ps(vsum, 1);
      __m128 s = _mm_add_ps(lo, hi);
      s = _mm_hadd_ps(s, s);
      s = _mm_hadd_ps(s, s);
      if (_mm_cvtss_f32(s) > prune_above) return _mm_cvtss_f32(s);
    }
  }
  __m128 lo = _mm256_castps256_ps128(vsum);
  __m128 hi = _mm256_extractf128_ps(vsum, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

__attribute__((target("avx2"))) inline float ApproxErrWeightedAvx2(
    const float* x, const float* w, int n, float scale_half, float inv,
    float prune_above) noexcept {
  const __m256 vscale = _mm256_set1_ps(scale_half);
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 v0p5 = _mm256_set1_ps(0.5f);
  const __m256 v1p5 = _mm256_set1_ps(1.5f);
  const __m256 v2p5 = _mm256_set1_ps(2.5f);
  const __m256 v3p5 = _mm256_set1_ps(3.5f);
  const __m256 v5 = _mm256_set1_ps(5.0f);
  const __m256 v7 = _mm256_set1_ps(7.0f);
  const __m256 v9 = _mm256_set1_ps(9.0f);
  const __m256 v1 = _mm256_set1_ps(1.0f);
  const __m256 v2 = _mm256_set1_ps(2.0f);
  const __m256 v3 = _mm256_set1_ps(3.0f);
  const __m256 v4 = _mm256_set1_ps(4.0f);
  const __m256 v6 = _mm256_set1_ps(6.0f);
  const __m256 v8 = _mm256_set1_ps(8.0f);
  const __m256 v10 = _mm256_set1_ps(10.0f);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vbig = _mm256_set1_ps(3.0e38f);
  const __m256 vsignbit = _mm256_set1_ps(-0.0f);
  __m256 vsum = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) {
    const __m256 vx = _mm256_loadu_ps(x + i);
    const __m256 vw = _mm256_loadu_ps(w + i);
    const __m256 vax = _mm256_andnot_ps(vsignbit, vx);
    const __m256 va = _mm256_mul_ps(vax, vinv);
    const __m256 vnan = _mm256_cmp_ps(vx, vx, _CMP_NEQ_UQ);
    const __m256 vover = _mm256_cmp_ps(vax, vbig, _CMP_GT_OQ);
    const __m256 vbad = _mm256_or_ps(vnan, vover);
    __m256 vmag = vzero;
    vmag = _mm256_blendv_ps(vmag, v1, _mm256_cmp_ps(va, v0p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v2, _mm256_cmp_ps(va, v1p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v3, _mm256_cmp_ps(va, v2p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v4, _mm256_cmp_ps(va, v3p5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v6, _mm256_cmp_ps(va, v5, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v8, _mm256_cmp_ps(va, v7, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, v10, _mm256_cmp_ps(va, v9, _CMP_GT_OQ));
    vmag = _mm256_blendv_ps(vmag, vzero, vbad);
    const __m256 vneg = _mm256_cmp_ps(vx, vzero, _CMP_LT_OQ);
    const __m256 vsmag =
        _mm256_blendv_ps(vmag, _mm256_sub_ps(vzero, vmag), vneg);
    const __m256 vy = _mm256_mul_ps(vsmag, vscale);
    const __m256 vd = _mm256_sub_ps(vx, vy);
    vsum = _mm256_add_ps(vsum, _mm256_mul_ps(vw, _mm256_mul_ps(vd, vd)));
    {
      __m128 lo = _mm256_castps256_ps128(vsum);
      __m128 hi = _mm256_extractf128_ps(vsum, 1);
      __m128 s = _mm_add_ps(lo, hi);
      s = _mm_hadd_ps(s, s);
      s = _mm_hadd_ps(s, s);
      if (_mm_cvtss_f32(s) > prune_above) return _mm_cvtss_f32(s);
    }
  }
  __m128 lo = _mm256_castps256_ps128(vsum);
  __m128 hi = _mm256_extractf128_ps(vsum, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

// ---- AVX-512F approx errors (16 floats per step) ----
__attribute__((target("avx512f"))) inline float ApproxErrAvx512(
    const float* x, int n, float scale_half, float inv,
    float prune_above) noexcept {
  const __m512 vscale = _mm512_set1_ps(scale_half);
  const __m512 vinv = _mm512_set1_ps(inv);
  const __m512 vzero = _mm512_setzero_ps();
  const __m512 vbig = _mm512_set1_ps(3.0e38f);
  __m512 vsum = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m512 vx = _mm512_loadu_ps(x + i);
    const __m512 vax = _mm512_castsi512_ps(_mm512_and_si512(
        _mm512_castps_si512(vx), _mm512_set1_epi32(0x7fffffff)));
    const __m512 va = _mm512_mul_ps(vax, vinv);
    const __mmask16 mbad =
        (__mmask16)(_mm512_cmp_ps_mask(vx, vx, _CMP_NEQ_UQ) |
                    _mm512_cmp_ps_mask(vax, vbig, _CMP_GT_OQ));
    __m512 vmag = vzero;
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(0.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(1.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(1.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(2.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(2.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(3.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(3.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(4.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(5.0f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(6.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(7.0f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(8.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(9.0f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(10.0f));
    vmag = _mm512_mask_blend_ps(mbad, vmag, vzero);
    const __mmask16 mneg =
        _mm512_cmp_ps_mask(vx, vzero, _CMP_LT_OQ);
    const __m512 vsmag = _mm512_mask_blend_ps(
        mneg, vmag, _mm512_sub_ps(vzero, vmag));
    const __m512 vy = _mm512_mul_ps(vsmag, vscale);
    const __m512 vd = _mm512_sub_ps(vx, vy);
    vsum = _mm512_add_ps(vsum, _mm512_mul_ps(vd, vd));
    if (_mm512_reduce_add_ps(vsum) > prune_above)
      return _mm512_reduce_add_ps(vsum);
  }
  return _mm512_reduce_add_ps(vsum);
}

__attribute__((target("avx512f"))) inline float ApproxErrWeightedAvx512(
    const float* x, const float* w, int n, float scale_half, float inv,
    float prune_above) noexcept {
  const __m512 vscale = _mm512_set1_ps(scale_half);
  const __m512 vinv = _mm512_set1_ps(inv);
  const __m512 vzero = _mm512_setzero_ps();
  const __m512 vbig = _mm512_set1_ps(3.0e38f);
  __m512 vsum = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m512 vx = _mm512_loadu_ps(x + i);
    const __m512 vw = _mm512_loadu_ps(w + i);
    const __m512 vax = _mm512_castsi512_ps(_mm512_and_si512(
        _mm512_castps_si512(vx), _mm512_set1_epi32(0x7fffffff)));
    const __m512 va = _mm512_mul_ps(vax, vinv);
    const __mmask16 mbad =
        (__mmask16)(_mm512_cmp_ps_mask(vx, vx, _CMP_NEQ_UQ) |
                    _mm512_cmp_ps_mask(vax, vbig, _CMP_GT_OQ));
    __m512 vmag = vzero;
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(0.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(1.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(1.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(2.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(2.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(3.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(3.5f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(4.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(5.0f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(6.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(7.0f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(8.0f));
    vmag = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(9.0f), _CMP_GT_OQ), vmag,
        _mm512_set1_ps(10.0f));
    vmag = _mm512_mask_blend_ps(mbad, vmag, vzero);
    const __mmask16 mneg =
        _mm512_cmp_ps_mask(vx, vzero, _CMP_LT_OQ);
    const __m512 vsmag = _mm512_mask_blend_ps(
        mneg, vmag, _mm512_sub_ps(vzero, vmag));
    const __m512 vy = _mm512_mul_ps(vsmag, vscale);
    const __m512 vd = _mm512_sub_ps(vx, vy);
    vsum = _mm512_add_ps(
        vsum, _mm512_mul_ps(vw, _mm512_mul_ps(vd, vd)));
    if (_mm512_reduce_add_ps(vsum) > prune_above)
      return _mm512_reduce_add_ps(vsum);
  }
  return _mm512_reduce_add_ps(vsum);
}

// Single-element exact bound: the block error is the sum of non-negative
// per-element terms, so it is at least the max-abs element's term.
// For scale s let a = max_abs / s and L the nearest level (0,1,2,3,4,6,8,10)
// by the same thresholds; the max element decodes to sign*L*s, so its term is
// (max_abs - L*s)^2 (times max_abs_weight when weighted). If that alone
// exceeds best_err the whole block loses, without any vector or scalar work.
// For saturated small scales (L = 10) this is exactly the clip prune already
// in the scalar loop; for larger scales it prunes individual far candidates
// cheaply (7 scalar compares). Exact: sum >= single term.
inline float SingleBoundUnweighted(float max_abs, float sh) noexcept {
  const float a = max_abs / sh;
  float l = 0.0f;
  if (a > 0.5f) l = 1.0f;
  if (a > 1.5f) l = 2.0f;
  if (a > 2.5f) l = 3.0f;
  if (a > 3.5f) l = 4.0f;
  if (a > 5.0f) l = 6.0f;
  if (a > 7.0f) l = 8.0f;
  if (a > 9.0f) l = 10.0f;
  const float d = max_abs - l * sh;
  return d * d;
}
inline float SingleBoundWeighted(float max_abs, float sh,
                                 float wmax) noexcept {
  return wmax * SingleBoundUnweighted(max_abs, sh);
}

// Exact error from vector codes (branchless code selection + scalar sum).
// Codes must be the byte-equal BestIndexScaled results (via BestCodes32Avx2/
// Avx512 or scalar); the sum runs in scalar order with the same early exit as
// BlockMseForScale, so the float result is bit-identical while avoiding the
// per-element branches. Mag table: code->signed level (8 unused).
//
// noinline (FQ2): the search bodies below carry target("avx2")/target("avx512f").
// Inlined there, `err += d * d` contracts to VFMADD (part of AVX-512F), which
// changes rounding by ~1 ulp and flips the argmin on near-ties. Out-of-line
// pins the sum to this TU's generic codegen, the same code the scalar search
// runs, so the result is bit-exact on every path.
__attribute__((noinline)) inline float ExactErrFromCodes(
    const float* x, const std::uint8_t* codes, int n, float sh,
    float best_err) noexcept {
  static const float kMag[16] = {0, 1, 2, 3, 4, 6, 8, 10,
                                 0, -1, -2, -3, -4, -6, -8, -10};
  float err = 0.0f;
  for (int i = 0; i < n; ++i) {
    const float y = kMag[codes[i]] * sh;
    const float d = x[i] - y;
    err += d * d;
    if (err > best_err) return err;
  }
  return err;
}
__attribute__((noinline)) inline float ExactErrWeightedFromCodes(
    const float* x, const float* w, const std::uint8_t* codes, int n, float sh,
    float best_err) noexcept {
  static const float kMag[16] = {0, 1, 2, 3, 4, 6, 8, 10,
                                 0, -1, -2, -3, -4, -6, -8, -10};
  float err = 0.0f;
  for (int i = 0; i < n; ++i) {
    const float y = kMag[codes[i]] * sh;
    const float d = x[i] - y;
    err += w[i] * d * d;
    if (err > best_err) return err;
  }
  return err;
}
// Out-of-line scalar sums for the n == 16 exact checks below. BlockMseForScale
// lives in rocmfp4_encode.hpp; called directly from a target("avx512f") body
// it inlines and its accumulation contracts to VFMADD (same FQ2 issue as
// above). These wrappers pin it to generic codegen; the scalar search calls
// the same code, so both paths agree bit for bit.
__attribute__((noinline)) inline float BlockMsePinned(const float* x, int n,
                                                     int e,
                                                     float best_err) noexcept {
  return BlockMseForScale(x, n, e, best_err);
}
__attribute__((noinline)) inline float BlockMseWeightedPinned(
    const float* x, const float* w, int n, int e,
    float best_err) noexcept {
  return BlockMseForScaleWeighted(x, w, n, e, best_err);
}
// Exact sum from fused signed mags (n == 32): same ops and order as
// BlockMseForScale, so bit-identical, but no code-selection branches.
inline float ExactErrFromMags(const float* x, const float* mags, float sh,
                              float best_err) noexcept {
  float err = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const float y = mags[i] * sh;
    const float d = x[i] - y;
    err += d * d;
    if (err > best_err) return err;
  }
  return err;
}

// Forward declarations for code selection (defined below).
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2"))) inline void BestCodes32Avx2(const float* x, float inv, std::uint8_t out[32]) noexcept;
__attribute__((target("avx512f"))) inline void BestCodes32Avx512(const float* x, float inv, std::uint8_t out[32]) noexcept;
#endif

// ---- Exhaustive searches: AVX2 versions ----
__attribute__((target("avx2"))) inline std::uint8_t ChooseScaleExhaustiveAvx2(
    const float* x, int n, float max_abs) noexcept {
  const int start_e = NearestScaleUe4M3(max_abs / 10.0f);
  int best_e = 0;
  float best_err = 3.0e38f;
  bool lower_done = false;
  bool upper_done = false;

  for (int delta = 0; delta <= 125; ++delta) {
    const int e0 = start_e - delta;
    if (!lower_done && e0 >= 1 && e0 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e0);
      const float clip = max_abs - 10.0f * sh;
      if (clip > 0.0f && clip * clip > best_err) {
        lower_done = true;
      } else {
        const float approx = ApproxErrAvx2(x, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx2(x, 1.0f / sh, cc);
              return ExactErrFromCodes(x, cc, n, sh, best_err);
            }()) : BlockMsePinned(x, n, e0, best_err));
          if (err < best_err || (err == best_err && e0 < best_e)) {
            best_err = err;
            best_e = e0;
          }
        }
      }
    }
    const int e1 = start_e + delta;
    if (!upper_done && delta != 0 && e1 >= 1 && e1 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e1);
      if (sh * 0.5f >= max_abs) {
        const float approx = ApproxErrAvx2(x, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx2(x, 1.0f / sh, cc);
              return ExactErrFromCodes(x, cc, n, sh, best_err);
            }()) : BlockMsePinned(x, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
        upper_done = true;
      } else {
        const float approx = ApproxErrAvx2(x, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx2(x, 1.0f / sh, cc);
              return ExactErrFromCodes(x, cc, n, sh, best_err);
            }()) : BlockMsePinned(x, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
      }
    }
    if ((lower_done || e0 <= 1) && (upper_done || e1 >= 126)) break;
  }
  return (std::uint8_t)best_e;
}

__attribute__((target("avx2"))) inline std::uint8_t
ChooseScaleExhaustiveWeightedAvx2(const float* x, const float* w, int n,
                                  float max_abs,
                                  float max_abs_weight) noexcept {
  const int start_e = NearestScaleUe4M3(max_abs / 10.0f);
  int best_e = 0;
  float best_err = 3.0e38f;
  bool lower_done = false;
  bool upper_done = false;
  for (int delta = 0; delta <= 125; ++delta) {
    const int e0 = start_e - delta;
    if (!lower_done && e0 >= 1 && e0 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e0);
      const float clip = max_abs - 10.0f * sh;
      if (max_abs_weight > 0.0f && clip > 0.0f &&
          max_abs_weight * clip * clip > best_err) {
        lower_done = true;
      } else {
        const float approx = ApproxErrWeightedAvx2(x, w, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx2(x, 1.0f / sh, cc);
              return ExactErrWeightedFromCodes(x, w, cc, n, sh, best_err);
            }()) : BlockMseWeightedPinned(x, w, n, e0, best_err));
          if (err < best_err || (err == best_err && e0 < best_e)) {
            best_err = err;
            best_e = e0;
          }
        }
      }
    }
    const int e1 = start_e + delta;
    if (!upper_done && delta != 0 && e1 >= 1 && e1 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e1);
      if (sh * 0.5f >= max_abs) {
        const float approx = ApproxErrWeightedAvx2(x, w, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx2(x, 1.0f / sh, cc);
              return ExactErrWeightedFromCodes(x, w, cc, n, sh, best_err);
            }()) : BlockMseWeightedPinned(x, w, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
        upper_done = true;
      } else {
        const float approx = ApproxErrWeightedAvx2(x, w, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx2(x, 1.0f / sh, cc);
              return ExactErrWeightedFromCodes(x, w, cc, n, sh, best_err);
            }()) : BlockMseWeightedPinned(x, w, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
      }
    }
    if ((lower_done || e0 <= 1) && (upper_done || e1 >= 126)) break;
  }
  return (std::uint8_t)best_e;
}

// ---- Exhaustive searches: AVX-512F versions ----
// fp-contract=off (FQ2): keeps scalar ops such as max_abs - 10*sh unfused,
// matching the scalar search bit for bit (see PrepareMseWeightsAvx512 note).
__attribute__((target("avx512f"), optimize("fp-contract=off"))) inline std::uint8_t
ChooseScaleExhaustiveAvx512(const float* x, int n,
                            float max_abs) noexcept {
  const int start_e = NearestScaleUe4M3(max_abs / 10.0f);
  int best_e = 0;
  float best_err = 3.0e38f;
  bool lower_done = false;
  bool upper_done = false;
  for (int delta = 0; delta <= 125; ++delta) {
    const int e0 = start_e - delta;
    if (!lower_done && e0 >= 1 && e0 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e0);
      const float clip = max_abs - 10.0f * sh;
      if (clip > 0.0f && clip * clip > best_err) {
        lower_done = true;
      } else {
        const float approx = ApproxErrAvx512(x, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx512(x, 1.0f / sh, cc);
              return ExactErrFromCodes(x, cc, n, sh, best_err);
            }()) : BlockMsePinned(x, n, e0, best_err));
          if (err < best_err || (err == best_err && e0 < best_e)) {
            best_err = err;
            best_e = e0;
          }
        }
      }
    }
    const int e1 = start_e + delta;
    if (!upper_done && delta != 0 && e1 >= 1 && e1 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e1);
      if (sh * 0.5f >= max_abs) {
        const float approx = ApproxErrAvx512(x, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx512(x, 1.0f / sh, cc);
              return ExactErrFromCodes(x, cc, n, sh, best_err);
            }()) : BlockMsePinned(x, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
        upper_done = true;
      } else {
        const float approx = ApproxErrAvx512(x, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx512(x, 1.0f / sh, cc);
              return ExactErrFromCodes(x, cc, n, sh, best_err);
            }()) : BlockMsePinned(x, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
      }
    }
    if ((lower_done || e0 <= 1) && (upper_done || e1 >= 126)) break;
  }
  return (std::uint8_t)best_e;
}

__attribute__((target("avx512f"), optimize("fp-contract=off"))) inline std::uint8_t
ChooseScaleExhaustiveWeightedAvx512(const float* x, const float* w, int n,
                                    float max_abs,
                                    float max_abs_weight) noexcept {
  const int start_e = NearestScaleUe4M3(max_abs / 10.0f);
  int best_e = 0;
  float best_err = 3.0e38f;
  bool lower_done = false;
  bool upper_done = false;
  for (int delta = 0; delta <= 125; ++delta) {
    const int e0 = start_e - delta;
    if (!lower_done && e0 >= 1 && e0 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e0);
      const float clip = max_abs - 10.0f * sh;
      if (max_abs_weight > 0.0f && clip > 0.0f &&
          max_abs_weight * clip * clip > best_err) {
        lower_done = true;
      } else {
        const float approx = ApproxErrWeightedAvx512(x, w, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx512(x, 1.0f / sh, cc);
              return ExactErrWeightedFromCodes(x, w, cc, n, sh, best_err);
            }()) : BlockMseWeightedPinned(x, w, n, e0, best_err));
          if (err < best_err || (err == best_err && e0 < best_e)) {
            best_err = err;
            best_e = e0;
          }
        }
      }
    }
    const int e1 = start_e + delta;
    if (!upper_done && delta != 0 && e1 >= 1 && e1 <= 126) {
      const float sh = ScaleFromByte((std::uint8_t)e1);
      if (sh * 0.5f >= max_abs) {
        const float approx = ApproxErrWeightedAvx512(x, w, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx512(x, 1.0f / sh, cc);
              return ExactErrWeightedFromCodes(x, w, cc, n, sh, best_err);
            }()) : BlockMseWeightedPinned(x, w, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
        upper_done = true;
      } else {
        const float approx = ApproxErrWeightedAvx512(x, w, n, sh, 1.0f / sh, best_err * (1.0f + 1e-4f));
        if (!(approx > best_err * (1.0f + 1e-4f))) {
          const float err = (n == 32 ? ([&]() {
              std::uint8_t cc[32]; BestCodes32Avx512(x, 1.0f / sh, cc);
              return ExactErrWeightedFromCodes(x, w, cc, n, sh, best_err);
            }()) : BlockMseWeightedPinned(x, w, n, e1, best_err));
          if (err < best_err || (err == best_err && e1 < best_e)) {
            best_err = err;
            best_e = e1;
          }
        }
      }
    }
    if ((lower_done || e0 <= 1) && (upper_done || e1 >= 126)) break;
  }
  return (std::uint8_t)best_e;
}

#endif  // x86 AVX paths
}  // namespace x86

#if defined(__x86_64__) || defined(__i386__)

namespace x86 {
// ---- Vectorized final code selection (32 values) ----
__attribute__((target("avx2"))) inline void BestCodes32Avx2(
    const float* x, float inv, std::uint8_t out[32]) noexcept {
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vbig = _mm256_set1_ps(3.0e38f);
  const __m256 vsignbit = _mm256_set1_ps(-0.0f);
  const __m256 v8f = _mm256_set1_ps(8.0f);
  for (int i = 0; i < 32; i += 8) {
    const __m256 vx = _mm256_loadu_ps(x + i);
    const __m256 vax = _mm256_andnot_ps(vsignbit, vx);
    const __m256 va = _mm256_mul_ps(vax, vinv);
    const __m256 vnan = _mm256_cmp_ps(vx, vx, _CMP_NEQ_UQ);
    const __m256 vover = _mm256_cmp_ps(vax, vbig, _CMP_GT_OQ);
    const __m256 vbad = _mm256_or_ps(vnan, vover);
    __m256 vc = vzero;
    vc = _mm256_blendv_ps(vc, _mm256_set1_ps(1.0f),
                          _mm256_cmp_ps(va, _mm256_set1_ps(0.5f), _CMP_GT_OQ));
    vc = _mm256_blendv_ps(vc, _mm256_set1_ps(2.0f),
                          _mm256_cmp_ps(va, _mm256_set1_ps(1.5f), _CMP_GT_OQ));
    vc = _mm256_blendv_ps(vc, _mm256_set1_ps(3.0f),
                          _mm256_cmp_ps(va, _mm256_set1_ps(2.5f), _CMP_GT_OQ));
    vc = _mm256_blendv_ps(vc, _mm256_set1_ps(4.0f),
                          _mm256_cmp_ps(va, _mm256_set1_ps(3.5f), _CMP_GT_OQ));
    vc = _mm256_blendv_ps(vc, _mm256_set1_ps(5.0f),
                          _mm256_cmp_ps(va, _mm256_set1_ps(5.0f), _CMP_GT_OQ));
    vc = _mm256_blendv_ps(vc, _mm256_set1_ps(6.0f),
                          _mm256_cmp_ps(va, _mm256_set1_ps(7.0f), _CMP_GT_OQ));
    vc = _mm256_blendv_ps(vc, _mm256_set1_ps(7.0f),
                          _mm256_cmp_ps(va, _mm256_set1_ps(9.0f), _CMP_GT_OQ));
    vc = _mm256_blendv_ps(vc, vzero, vbad);
    const __m256 vneg = _mm256_cmp_ps(vx, vzero, _CMP_LT_OQ);
    const __m256 vpos = _mm256_cmp_ps(vc, vzero, _CMP_GT_OQ);
    const __m256 vnegpos = _mm256_and_ps(vneg, vpos);
    vc = _mm256_blendv_ps(vc, _mm256_add_ps(vc, v8f), vnegpos);
    __m256i vi = _mm256_cvtps_epi32(vc);
    alignas(32) int tmp[8];
    _mm256_store_si256((__m256i*)tmp, vi);
    for (int k = 0; k < 8; ++k) out[i + k] = (std::uint8_t)tmp[k];
  }
}

__attribute__((target("avx512f"))) inline void BestCodes32Avx512(
    const float* x, float inv, std::uint8_t out[32]) noexcept {
  const __m512 vinv = _mm512_set1_ps(inv);
  const __m512 vzero = _mm512_setzero_ps();
  const __m512 vbig = _mm512_set1_ps(3.0e38f);
  for (int i = 0; i < 32; i += 16) {
    const __m512 vx = _mm512_loadu_ps(x + i);
    const __m512 vax = _mm512_castsi512_ps(_mm512_and_si512(
        _mm512_castps_si512(vx), _mm512_set1_epi32(0x7fffffff)));
    const __m512 va = _mm512_mul_ps(vax, vinv);
    const __mmask16 mbad =
        (__mmask16)(_mm512_cmp_ps_mask(vx, vx, _CMP_NEQ_UQ) |
                    _mm512_cmp_ps_mask(vax, vbig, _CMP_GT_OQ));
    __m512 vc = vzero;
    vc = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(0.5f), _CMP_GT_OQ), vc,
        _mm512_set1_ps(1.0f));
    vc = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(1.5f), _CMP_GT_OQ), vc,
        _mm512_set1_ps(2.0f));
    vc = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(2.5f), _CMP_GT_OQ), vc,
        _mm512_set1_ps(3.0f));
    vc = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(3.5f), _CMP_GT_OQ), vc,
        _mm512_set1_ps(4.0f));
    vc = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(5.0f), _CMP_GT_OQ), vc,
        _mm512_set1_ps(5.0f));
    vc = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(7.0f), _CMP_GT_OQ), vc,
        _mm512_set1_ps(6.0f));
    vc = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(va, _mm512_set1_ps(9.0f), _CMP_GT_OQ), vc,
        _mm512_set1_ps(7.0f));
    vc = _mm512_mask_blend_ps(mbad, vc, vzero);
    const __mmask16 mneg = _mm512_cmp_ps_mask(vx, vzero, _CMP_LT_OQ);
    const __mmask16 mpos = _mm512_cmp_ps_mask(vc, vzero, _CMP_GT_OQ);
    vc = _mm512_mask_blend_ps((__mmask16)(mneg & mpos), vc,
                              _mm512_add_ps(vc, _mm512_set1_ps(8.0f)));
    alignas(64) int tmp[16];
    _mm512_store_si512((__m512i*)tmp, _mm512_cvtps_epi32(vc));
    for (int k = 0; k < 16; ++k) out[i + k] = (std::uint8_t)tmp[k];
  }
}

// ---- Vectorized PrepareMseWeights (weight math; max reduction scalar) ----
__attribute__((target("avx2"))) inline void PrepareMseWeightsAvx2(
    const float* x, int n, const float* qw_in, float sigma2, float* out,
    float& max_abs, float& max_abs_weight, bool& all_finite) noexcept {
  const __m256 vsig = _mm256_set1_ps(sigma2);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vsignbit = _mm256_set1_ps(-0.0f);
  for (int i = 0; i < n; i += 8) {
    const __m256 vx = _mm256_loadu_ps(x + i);
    const __m256 vqw = _mm256_loadu_ps(qw_in + i);
    const __m256 vxx = _mm256_mul_ps(vx, vx);
    const __m256 vs = _mm256_sqrt_ps(_mm256_add_ps(vsig, vxx));
    const __m256 vw = _mm256_mul_ps(vqw, vs);
    const __m256 vok = _mm256_and_ps(
        _mm256_cmp_ps(vqw, vqw, _CMP_EQ_OQ),
        _mm256_cmp_ps(vqw, vzero, _CMP_GT_OQ));
    const __m256 vr = _mm256_blendv_ps(vzero, vw, vok);
    _mm256_storeu_ps(out + i, vr);
  }
  max_abs = 0.0f;
  max_abs_weight = 0.0f;
  all_finite = true;
  for (int i = 0; i < n; ++i) {
    const float ax = x[i] < 0 ? -x[i] : x[i];
    (void)vsignbit;
    all_finite = all_finite && (x[i] == x[i]) && (x[i] <= 3.0e38f) &&
                 (x[i] >= -3.0e38f);
    if (ax > max_abs) {
      max_abs = ax;
      max_abs_weight = out[i];
    } else if (ax == max_abs && out[i] > max_abs_weight) {
      max_abs_weight = out[i];
    }
  }
}

// fp-contract=off (FQ2): the add(mul) below fused to VFMADD on this path
// (separate intrinsics are no barrier to the backend peephole), shifting the
// weight by ~1 ulp vs scalar. The exact search compares these weights
// bitwise, so the fusion must stay off here. The approx errors keep FMA:
// their 1e-4 prune margin covers either rounding.
__attribute__((target("avx512f"), optimize("fp-contract=off"))) inline void
PrepareMseWeightsAvx512(
    const float* x, int n, const float* qw_in, float sigma2, float* out,
    float& max_abs, float& max_abs_weight, bool& all_finite) noexcept {
  const __m512 vsig = _mm512_set1_ps(sigma2);
  const __m512 vzero = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m512 vx = _mm512_loadu_ps(x + i);
    const __m512 vqw = _mm512_loadu_ps(qw_in + i);
    const __m512 vs =
        _mm512_sqrt_ps(_mm512_add_ps(vsig, _mm512_mul_ps(vx, vx)));
    const __m512 vw = _mm512_mul_ps(vqw, vs);
    const __mmask16 mok = (__mmask16)(
        _mm512_cmp_ps_mask(vqw, vqw, _CMP_EQ_OQ) &
        _mm512_cmp_ps_mask(vqw, vzero, _CMP_GT_OQ));
    _mm512_storeu_ps(out + i, _mm512_mask_blend_ps(mok, vzero, vw));
  }
  max_abs = 0.0f;
  max_abs_weight = 0.0f;
  all_finite = true;
  for (int i = 0; i < n; ++i) {
    const float ax = x[i] < 0 ? -x[i] : x[i];
    all_finite = all_finite && (x[i] == x[i]) && (x[i] <= 3.0e38f) &&
                 (x[i] >= -3.0e38f);
    if (ax > max_abs) {
      max_abs = ax;
      max_abs_weight = out[i];
    } else if (ax == max_abs && out[i] > max_abs_weight) {
      max_abs_weight = out[i];
    }
  }
}

}  // namespace x86
#endif  // x86 vector code selection + weights (the brace above belongs to the
        // x86-only `namespace x86` at :805: on another arch that namespace is
        // not compiled, so the brace must not be either)

// ---- Dispatch wrappers (exact; scalar fallback elsewhere) ----
[[nodiscard]] inline std::uint8_t ChooseScaleExhaustiveFast(
    const float* x, int n, float max_abs) noexcept {
#if defined(__x86_64__) || defined(__i386__)
  const int p = x86::Path();
  if (p == 2) return x86::ChooseScaleExhaustiveAvx512(x, n, max_abs);
  if (p == 1) return x86::ChooseScaleExhaustiveAvx2(x, n, max_abs);
#endif
  return ChooseScaleExhaustive(x, n, max_abs);
}

[[nodiscard]] inline std::uint8_t ChooseScaleExhaustiveWeightedFast(
    const float* x, const float* w, int n, float max_abs,
    float max_abs_weight) noexcept {
#if defined(__x86_64__) || defined(__i386__)
  const int p = x86::Path();
  if (p == 2)
    return x86::ChooseScaleExhaustiveWeightedAvx512(x, w, n, max_abs,
                                                   max_abs_weight);
  if (p == 1)
    return x86::ChooseScaleExhaustiveWeightedAvx2(x, w, n, max_abs,
                                                 max_abs_weight);
#endif
  return ChooseScaleExhaustiveWeighted(x, w, n, max_abs, max_abs_weight);
}

[[nodiscard]] inline std::uint8_t ChooseScaleFast(const float* x, int n,
                                                 float max_abs) noexcept {
  if (!(max_abs > 0.0f) || !(max_abs == max_abs) || max_abs > 1e38f) return 0;
  return ChooseScaleExhaustiveFast(x, n, max_abs);
}

inline void BestCodes32Fast(const float* x, float inv,
                            std::uint8_t out[32]) noexcept {
#if defined(__x86_64__) || defined(__i386__)
  const int p = x86::Path();
  if (p == 2) return x86::BestCodes32Avx512(x, inv, out);
  if (p == 1) return x86::BestCodes32Avx2(x, inv, out);
#endif
  for (int i = 0; i < 32; ++i) out[i] = BestIndexScaled(x[i], inv);
}

inline void PrepareMseWeightsFast(
    const float* x, int n, const float* qw_in, float sigma2, float* out,
    float& max_abs, float& max_abs_weight, bool& all_finite) noexcept {
#if defined(__x86_64__) || defined(__i386__)
  const int p = x86::Path();
  if (p == 2)
    return x86::PrepareMseWeightsAvx512(x, n, qw_in, sigma2, out, max_abs,
                                        max_abs_weight, all_finite);
  if (p == 1)
    return x86::PrepareMseWeightsAvx2(x, n, qw_in, sigma2, out, max_abs,
                                      max_abs_weight, all_finite);
#endif
  PrepareMseWeights(x, n, qw_in, sigma2, out, max_abs, max_abs_weight,
                    all_finite);
}

}  // namespace quant_tool
}  // namespace superroc

#endif  // SUPERROC_QUANT_SCALE_SEARCH_X86_HPP_


