// Device helpers shared by the grouped expert FFN kernels: the FP4 codebook,
// row dots, reductions, once-record walkers and Q4_65 bodies used by both
// superroc_fp4_gemv_q8.hip and superroc_fp4_gemv_placed.hip. One copy lives
// here so the two translation units build the same machine code.
#ifndef SUPERROC_CORE_ROCM_FP4_SUPERROC_FP4_MOE_DEVICE_HPP_
#define SUPERROC_CORE_ROCM_FP4_SUPERROC_FP4_MOE_DEVICE_HPP_

#include <hip/hip_runtime.h>

#include "superroc_fp4_quant.hpp"

namespace superroc_fp4_ks {

// ---------------------------------------------------------------------------
// FP4 nibble -> int8 codebook.
//
// Verbatim from the fork, ggml/rocmfp4/rocmfp4_hip_codebook.cuh
// (rocmfp4_get_int_from_codebook_16, its GGML_USE_HIP branch). Four nibbles go
// in; int2 of eight int8 comes out: .x is the LOW nibbles of bytes 0..3, which
// are elements 0..3 of the block, .y is the HIGH nibbles, elements 16..19. The
// table (fp4_steps.hpp) is exactly superroc_fp4_rocmfp4_code(nib), and
// tools/superroc_fp4_gemv_q8_test.cpp checks all 65536 four-nibble words
// against that predicate on the device.
//
// Two things about the expression that look wrong and are not, both confirmed
// on the GPU (a perm probe and the exhaustive selftest):
//   * the perm's LOW selector is its SECOND argument and its HIGH selector is
//   its
//     FIRST (indices 0..3 from arg2, 4..7 from arg1), which is why the fork
//     passes (values1, values0) and not the other way round;
//   * `q_odd = q4 >> 4` shifts across byte boundaries, but both uses mask with
//     0x07070707 / 0x08080808, which land entirely inside the source byte, so
//     the nibbles it reads are still the high ones. v_odd_low / v_odd_high
//     below are computed and never used -- that is the fork's code, kept so the
//     two stay line-for-line comparable.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int2 ls1_fp4_codebook16(int q4) {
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

// Read the 4 nibble bytes at p as a little-endian 32-bit word.
//
// The fork does this with one direct `*(const int *)p` (its
// GGML_ROCMFP4_UNALIGNED_QS_DWORD_LOAD, on for HIP), which depends on the
// hardware accepting an unaligned 32-bit global load. The first revision of
// this file did exactly that and produced a GEMV wrong against the CPU
// reference by factors of 3 to 20 on every shape, with no fault and nothing in
// the log to point at it -- the compiler will not tell you whether it honoured
// the alignment, and the address is only 4-aligned for one block in four. Four
// byte loads instead, assembled explicitly; the compiler is free to fold them
// back into whatever it likes, and the byte order no longer depends on the
// pointer.
__device__ __forceinline__ int ls1_ld32(const uint8_t* p) {
  return (int)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24));
}

// One weight block, decoded once: the two packed int8 halves and the two FP4
// scales.
//
// The codebook expansion (four v_perm) is the expensive half of a block, and in
// the small-m matvec below it is done ONCE per block and reused for every
// activation column. That sharing is the whole point of the m-column form: at m
// = 3 the weight bytes and the perms are paid for once and only the eight
// sudot4 per column are extra. FOUR dwords, not one: the block's 16 nibble
// bytes are four independent groups of four elements, so each dword carries its
// own codes. An earlier version of this struct held a single vx/vy expanded
// from bytes 0..3 and reused it for all four dwords, which silently scaled
// every row by ~4 on three quarters of the elements -- the phase-1 GEMV gate
// caught it immediately, and that is the only reason this comment exists.
struct ls1_blk32 {
  int vx[4],
      vy[4];  // per dword: codes of its 4 low-nibble and 4 high-nibble elements
  float slo, shi;
};

// A 21-byte block of 5-bit weights (file type 141): signed bytes -31 to 31,
// one scale. The 16 nibble bytes, the four fifth-bit bytes and the scale
// byte, read as fp5_block.hpp reads them: byte i of the block holds weight i
// in its low half and weight i + 16 in its high half, the word at byte 16
// holds the fifth bits (weight i in bit i & 7 of the word), and byte 20 is
// the scale. Offsets 0..20 of a 21 byte block, and nothing else, so a row
// touches exactly row_bytes bytes.
__device__ __forceinline__ ls1_blk32 ls1_load_blk32_five(const uint8_t* blk) {
  ls1_blk32 c;
  const unsigned high = unsigned(ls1_ld32(blk + 16));
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const unsigned w = unsigned(ls1_ld32(blk + 4 * l));
    c.vx[l] = int(::superroc::core::Fp5Codes(
        ::superroc::core::Fp5Levels(w, high >> (4 * l))));
    c.vy[l] = int(::superroc::core::Fp5Codes(
        ::superroc::core::Fp5Levels(w >> 4, high >> (16 + 4 * l))));
  }
  c.slo = c.shi = ::superroc::core::Fp5ScaleOf(blk[20]);
  return c;
}

// Reads the block's 16 nibble bytes and its 1 or 2 scale bytes -- offsets 0..17
// of a 17 or 18 byte block, and nothing else, so a row touches exactly
// row_bytes bytes and can never read past the last row of a tightly sized
// tensor.
template<bool FINE = false>
__device__ __forceinline__ ls1_blk32 ls1_load_blk32(int qtype,
                                                    const uint8_t* blk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  ls1_blk32 c;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int2 v = ls1_fp4_codebook16(ls1_ld32(blk + 4 * l));
    c.vx[l] = v.x;
    c.vy[l] = v.y;
  }
  c.slo =
      FINE ? superroc_fp4_fine_half(blk[16]) : superroc_fp4_ue4m3_half(blk[16]);
  c.shi = FINE ? superroc_fp4_fine_half(blk[17])
               : ((qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
                      ? superroc_fp4_ue4m3_half(blk[17])
                      : c.slo);
  return c;
}

// The decoded block dotted with one activation block. The codebook is unscaled,
// so the only factor left is the activation's own.
__device__ __forceinline__ float ls1_dot_blk32(const ls1_blk32& c,
                                               const int8_t* xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int* q8 = (const int*)xq32;
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    // sudot4, not sdot4: this ROCm's clang gates sdot4 behind a target feature
    // the project's flags do not set, and the fork uses the same call
    // (ggml_cuda_dp4a, ggml/src/ggml-cuda/common.cuh:720, RDNA3/RDA4 branch).
    // Verified on the device as a bilinear form -- lane i pairs with lane i,
    // both operands signed: sudot4(true, 0x01020304, true, 0x04030201, 0,
    // false) == 20 == 4 + 6 + 6 + 4. .x against the first 16 elements of the
    // block, .y against the last 16 -- which is why the second dot takes v.y
    // and not v.x. Getting that wrong is silent: it scales every row by roughly
    // 4 and faults nothing.
    sumi0 = (int)__builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0], sumi0,
                                         false);
    sumi1 = (int)__builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4], sumi1,
                                         false);
  }
  return xd * (c.slo * (float)sumi0 + c.shi * (float)sumi1);
}

// One weight block (32 values, tsz bytes) dotted with one activation block:
// decode and dot in one call. This is the m = 1 path, and the small-m kernel
// below is the same maths with the decode hoisted out of the column loop.
//
// FINE is type 136 (two fine scale bytes), FIVE is type 141 (a 21-byte block
// with one scale, so both halves share it). Both are template switches: the
// kernels of today keep their machine code.
template<bool FINE = false, bool FIVE = false>
__device__ __forceinline__ float ls1_dot_fp4_blk32_q8(int qtype,
                                                      const uint8_t* blk,
                                                      const int8_t* xq32,
                                                      float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int* q8 = (const int*)xq32;
  if constexpr (FIVE) {
    // Type 141: the same eight sudot4 the FP4 path uses, over the FP5
    // decode. One scale for the whole block, so slo == shi.
    const ls1_blk32 c = ls1_load_blk32_five(blk);
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      sumi0 = (int)__builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0],
                                           sumi0, false);
      sumi1 = (int)__builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4],
                                           sumi1, false);
    }
    return xd * (c.slo * (float)sumi0 + c.shi * (float)sumi1);
  }
  if (qtype == SUPERROC_FP4_Q8_0) {
    // block_q8_0: f16 d + 32 int8, value = d*q. W8A8 against the Q8_1
    // activation block: d * xd * sum(qw * xq), one scale multiply per 32.
    // ls1_ld32 reassembles the four weight bytes explicitly (same
    // alignment reason as the FP4 path above); sudot4 is the same signed
    // bilinear form the FP4 path uses. The FP4 path below is untouched.
    const float dw = superroc_fp4_fp16_to_fp32(superroc_fp4_ld16(blk));
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      sumi = (int)__builtin_amdgcn_sudot4(true, ls1_ld32(blk + 2 + 4 * l), true,
                                          q8[l], sumi, false);
    }
    return xd * (dw * (float)sumi);
  }
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int2 v = ls1_fp4_codebook16(ls1_ld32(blk + 4 * l));
    // sudot4, not sdot4: this ROCm's clang gates sdot4 behind a target feature
    // the project's flags do not set, and the fork uses the same call
    // (ggml_cuda_dp4a, ggml/src/ggml-cuda/common.cuh:720, RDNA3/RDA4 branch).
    // Verified on the device as a bilinear form -- lane i pairs with lane i,
    // both operands signed: sudot4(true, 0x01020304, true, 0x04030201, 0,
    // false) == 20 == 4 + 6 + 6 + 4. .x against the first 16 elements of the
    // block, .y against the last 16 -- which is why the second dot takes v.y
    // and not v.x. Getting that wrong is silent: it scales every row by roughly
    // 4 and faults nothing.
    sumi0 =
        (int)__builtin_amdgcn_sudot4(true, v.x, true, q8[l + 0], sumi0, false);
    sumi1 =
        (int)__builtin_amdgcn_sudot4(true, v.y, true, q8[l + 4], sumi1, false);
  }
  const float slo =
      FINE ? superroc_fp4_fine_half(blk[16]) : superroc_fp4_ue4m3_half(blk[16]);
  const float shi = FINE ? superroc_fp4_fine_half(blk[17])
                         : ((qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
                                ? superroc_fp4_ue4m3_half(blk[17])
                                : slo);
  // The codebook is unscaled, so the only factor left is the activation's own.
  return xd * (slo * (float)sumi0 + shi * (float)sumi1);
}

// ls1_dot_row_q8 for a row whose 32-value blocks are `stride` bytes apart.
__device__ __forceinline__ float ls1_dot_row_q8_stride(int qtype,
                                                       const uint8_t* w,
                                                       const int8_t* xq,
                                                       const float* xd, int k,
                                                       int stride) {
  const int nblk = k / 32;
  float s = 0.f;
  for (int qb = (int)threadIdx.x; qb < nblk; qb += (int)blockDim.x) {
    s += ls1_dot_fp4_blk32_q8(qtype, w + (size_t)qb * (size_t)stride,
                              xq + (size_t)qb * 32, xd[qb]);
  }
  return s;
}

// Byte offset of row j of expert id when K blocks interleave inside groups of
// `group` rows (a power of two): inside a group a row's blocks are group * tsz
// bytes apart, and group = 1 is row-major.
__device__ __forceinline__ size_t ls1_grouped_row(int id, int n_rows, int j,
                                                  size_t rb, int tsz,
                                                  int group) {
  return ((size_t)id * (size_t)n_rows + (size_t)(j & -group)) * rb +
         (size_t)(j & (group - 1)) * (size_t)tsz;
}

__device__ __forceinline__ float ls1_warp_sum(float s) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_down(s, off);
  }
  return s;
}

// Sum over the whole CTA, in EVERY thread.
//
// ls1_warp_sum on its own is only a 32-lane reduction: __shfl_down with
// offsets 16..1 brings lanes 0..31 together and thread 0 never sees
// lanes 32..63. That is fine inside k_gemv_wide_q8, which follows it with the
// LDS slots and a __syncthreads, and it is exactly what the two grouped MoE
// kernels were missing in phase 2 -- they are launched with 64-thread CTAs, so
// every row silently dropped half its work. At k = 2560 that is 80 blocks
// spread over all 64 lanes and the result was wrong by 3-6x with no fault; at k
// = 512 it is 16 blocks, all on lanes 0-15, and the bug is invisible. Hence
// this helper, and hence the test running n_used = 1 AND n_used = 8 at the SAME
// real shape.
//
// `red` needs blockDim.x/32 floats and is reusable across calls: the trailing
// __syncthreads() is what frees it. Both barriers are reached by every thread,
// so the caller must not return early around a call.
__device__ __forceinline__ float ls1_block_sum(float s, float* red) {
  const int nw = (int)blockDim.x >> 5;
  s = ls1_warp_sum(s);
  if ((int)(threadIdx.x & 31) == 0) {
    red[threadIdx.x >> 5] = s;
  }
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; ++i) {
    t += red[i];
  }
  __syncthreads();
  return t;
}

// The 32-lane tree of ls1_warp_sum with row permutes in place of the LDS
// shuffles: the same additions in the same order, and only lane 0 of the result
// means anything. Every lane must be active.
__device__ __forceinline__ float ls1_lane0_sum(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  union Bits {
    float f;
    unsigned u;
  };
  Bits a;
  Bits b;
  a.f = s;
  b.u = __builtin_amdgcn_permlanex16(0u, a.u, 0x76543210u, 0xfedcba98u, false,
                                     false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false,
                                    false);
  a.f = a.f + b.f;
  return a.f;
}

// A row's two trees summed the way ls1_block_sum sums its two waves. With 32
// blocks or fewer no thread past 31 has work, so the second tree is a sum of
// +0: adding it changes nothing, since 0 + x is never -0.
__device__ __forceinline__ float ls1_row_sum(float even, float odd, int nblk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float r = 0.f + ls1_lane0_sum(even);
  if (nblk > 32) {
    r = r + ls1_lane0_sum(odd);
  }
  return r;
}

template<int M>
__device__ __forceinline__ void ls1_verify_dot2(
    int qtype, const uint8_t* w0, const uint8_t* w1, bool has1,
    const int8_t* xq, const float* xd, int k, int nblk, int tsz, int qb,
    float* s0, float* s1, bool early_sums = false) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  {
    const ls1_blk32 c = ls1_load_blk32(qtype, w0 + (size_t)qb * (size_t)tsz);
    const size_t xo = (size_t)qb * 32;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      s0[t] += ls1_dot_blk32(c, xq + (size_t)t * (size_t)k + xo,
                             xd[(size_t)t * (size_t)nblk + (size_t)qb]);
      if (early_sums)
        asm volatile("" : "+v"(s0[t]));
    }
  }
  if (has1) {
    const ls1_blk32 c = ls1_load_blk32(qtype, w1 + (size_t)qb * (size_t)tsz);
    const size_t xo = (size_t)qb * 32;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      s1[t] += ls1_dot_blk32(c, xq + (size_t)t * (size_t)k + xo,
                             xd[(size_t)t * (size_t)nblk + (size_t)qb]);
      if (early_sums)
        asm volatile("" : "+v"(s1[t]));
    }
  }
}

// The 64-thread walk of one pair of rows, played by one wave. At step c the
// wave holds qb = lane + 32c, and thread qb mod 64 is lane + 32(c & 1), so even
// and odd steps keep their own accumulators. Each lane still sees its blocks in
// ascending qb order.
template<int M>
__device__ __forceinline__ void ls1_wave_walk2(
    int qtype, const uint8_t* w0, const uint8_t* w1, bool has1,
    const int8_t* xq, const float* xd, int k, int nblk, int tsz, int lane,
    float* even0, float* even1, float* odd0, float* odd1,
    bool early_sums = false) {
  const int nsteps = nblk >> 5;
  const int tail = nblk & 31;
  int c = 0;
  for (; c + 1 < nsteps; c += 2) {
    ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz,
                       lane + (c << 5), even0, even1, early_sums);
    ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz,
                       lane + ((c + 1) << 5), odd0, odd1, early_sums);
  }
  if (c < nsteps) {
    ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz,
                       lane + (c << 5), even0, even1, early_sums);
    ++c;
  }
  // The blocks left over are the first ones of a step; c is uniform, tail too.
  if (tail != 0 && lane < tail) {
    if ((c & 1) == 0) {
      ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz,
                         lane + (c << 5), even0, even1, early_sums);
    } else {
      ls1_verify_dot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz,
                         lane + (c << 5), odd0, odd1, early_sums);
    }
  }
}

enum {
  SUPERROC_FP4_ONCE_MAX_SLOTS = 120,
  SUPERROC_FP4_ONCE_MAX_EXPERTS = 1024
};

__device__ __forceinline__ void ls1_once_rec(const unsigned long long* p,
                                             unsigned& lo, unsigned& hi) {
  const unsigned long long r = *p;
  lo = __builtin_amdgcn_readfirstlane((unsigned)r);
  hi = __builtin_amdgcn_readfirstlane((unsigned)(r >> 32));
}

__device__ __forceinline__ void ls1_once_fans(unsigned lo, unsigned hi,
                                              int* f) {
  f[0] = (int)(lo >> 24);
  f[1] = (int)(hi & 0xffu);
  f[2] = (int)((hi >> 8) & 0xffu);
  f[3] = (int)((hi >> 16) & 0xffu);
}

template<bool Int35>
__device__ __forceinline__ float ls1_once_dot(const ls1_blk32& c, const int* q8,
                                              float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    sumi0 = (int)__builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0], sumi0,
                                         false);
    sumi1 = (int)__builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4], sumi1,
                                         false);
  }
  if constexpr (Int35)
    return xd * superroc_fp4_scaled35(c.slo, sumi0, sumi1);
  return xd * (c.slo * (float)sumi0 + c.shi * (float)sumi1);
}

template<int F, bool Int35 = false>
__device__ __forceinline__ void ls1_once_gu_step(
    int qtype, const uint8_t* g0, const uint8_t* u0, const uint8_t* g1,
    const uint8_t* u1, const int8_t* xq, const float* xd, int k, int nblk,
    int tsz, int qb, const int* t, float* sg0, float* su0, float* sg1,
    float* su1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const size_t bo = (size_t)qb * (size_t)tsz;
  const ls1_blk32 cg0 = ls1_load_blk32(qtype, g0 + bo);
  const ls1_blk32 cu0 = ls1_load_blk32(qtype, u0 + bo);
  const ls1_blk32 cg1 = ls1_load_blk32(qtype, g1 + bo);
  const ls1_blk32 cu1 = ls1_load_blk32(qtype, u1 + bo);
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const int* q8 =
        (const int*)(xq + (size_t)t[m] * (size_t)k + (size_t)qb * 32);
    int q[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      q[l] = q8[l];
    }
    const float d = xd[(size_t)t[m] * (size_t)nblk + (size_t)qb];
    sg0[m] += ls1_once_dot<Int35>(cg0, q, d);
    su0[m] += ls1_once_dot<Int35>(cu0, q, d);
    sg1[m] += ls1_once_dot<Int35>(cg1, q, d);
    su1[m] += ls1_once_dot<Int35>(cu1, q, d);
  }
}

// Blocks 64..79 of a FAST pair used to issue four half-wave decodes.
// The low half now computes both matrices for the even row and the high
// half does so for the odd row. No change to the two full 32-block passes.
template<int F, bool Int35>
__device__ __forceinline__ void fn_gu_tail35(
    const uint8_t* g0, const uint8_t* u0, const int8_t* xq, const float* xd,
    int lane, const int* t, float* eg0, float* eu0, float* eg1, float* eu1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  const int qb = 64 + (lane & 15);
  const int offset = qb * 34 + (lane >> 4) * 17;
  const ls1_blk32 cg = ls1_load_blk32(type, g0 + offset);
  const ls1_blk32 cu = ls1_load_blk32(type, u0 + offset);
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const int block = t[m] * 80 + qb;
    const auto* q = reinterpret_cast<const int*>(xq + block * 32);
    const float d = xd[block];
    const float g = ls1_once_dot<Int35>(cg, q, d);
    const float u = ls1_once_dot<Int35>(cu, q, d);
    float g1 = __uint_as_float(__builtin_amdgcn_permlanex16(
        0u, __float_as_uint(g), 0x76543210u, 0xfedcba98u, false, false));
    float u1 = __uint_as_float(__builtin_amdgcn_permlanex16(
        0u, __float_as_uint(u), 0x76543210u, 0xfedcba98u, false, false));
    // Keep both exchanges before the predicate with all 32 lanes live.
    asm volatile("" : "+v"(g1), "+v"(u1));
    if (lane < 16) {
      eg0[m] += g;
      eu0[m] += u;
      eg1[m] += g1;
      eu1[m] += u1;
    }
  }
}

template<int F, bool Local32 = false, bool Tail35 = false, bool Int35 = false>
__device__ __forceinline__ void ls1_once_gu_body(
    int qtype, const uint8_t* gate, const uint8_t* up, size_t rb_k, int id,
    const int8_t* xq, const float* xd, float* hs, float limit, int n_used,
    int recip, int n_ff, int k, int j0, const int* f, int lane, int group) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k >> 5;
  const int nsteps = nblk >> 5;
  const int tail = nblk & 31;
  const int stride = tsz * group;
  const size_t base0 = ls1_grouped_row(id, n_ff, j0, rb_k, tsz, group);
  const size_t base1 = ls1_grouped_row(id, n_ff, j0 + 1, rb_k, tsz, group);
  const uint8_t* g0 = gate + base0;
  const uint8_t* u0 = up + base0;
  const uint8_t* g1 = gate + base1;
  const uint8_t* u1 = up + base1;
  int t[F];
#pragma unroll
  for (int m = 0; m < F; ++m) {
    t[m] = (f[m] * recip) >> 16;
  }
  float eg0[F], eu0[F], eg1[F], eu1[F], og0[F], ou0[F], og1[F], ou1[F];
#pragma unroll
  for (int m = 0; m < F; ++m) {
    eg0[m] = eu0[m] = eg1[m] = eu1[m] = og0[m] = ou0[m] = og1[m] = ou1[m] = 0.f;
  }
  int c = 0;
  for (; c + 1 < nsteps; c += 2) {
    ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride,
                               lane + (c << 5), t, eg0, eu0, eg1, eu1);
    ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride,
                               lane + ((c + 1) << 5), t, og0, ou0, og1, ou1);
  }
  if (c < nsteps) {
    ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride,
                               lane + (c << 5), t, eg0, eu0, eg1, eu1);
    ++c;
  }
  if constexpr (Tail35) {
    fn_gu_tail35<F, Int35>(g0, u0, xq, xd, lane, t, eg0, eu0, eg1, eu1);
  } else if (tail != 0 && lane < tail) {
    if ((c & 1) == 0) {
      ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride,
                                 lane + (c << 5), t, eg0, eu0, eg1, eu1);
    } else {
      ls1_once_gu_step<F, Int35>(qtype, g0, u0, g1, u1, xq, xd, k, nblk, stride,
                                 lane + (c << 5), t, og0, ou0, og1, ou1);
    }
  }
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const float rg0 = ls1_row_sum(eg0[m], og0[m], nblk);
    const float ru0 = ls1_row_sum(eu0[m], ou0[m], nblk);
    const float rg1 = ls1_row_sum(eg1[m], og1[m], nblk);
    const float ru1 = ls1_row_sum(eu1[m], ou1[m], nblk);
    if (lane == 0) {
      const size_t out = Local32 ? (size_t)(m * 32 + (j0 & 31))
                                 : (size_t)f[m] * (size_t)n_ff + (size_t)j0;
      hs[out] = superroc_fp4_swiglu_elem(rg0, ru0, limit);
      hs[out + 1] = superroc_fp4_swiglu_elem(rg1, ru1, limit);
    }
  }
}

__device__ __forceinline__ float fn_gu_sum16_38(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  union Bits {
    float f;
    unsigned u;
  };
  Bits a;
  Bits b;
  a.f = s;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false,
                                    false);
  a.f = a.f + b.f;
  return a.f;
}

template<int F, bool Int35 = false>
__device__ __forceinline__ void ls1_once_down_step(
    int qtype, const uint8_t* w0, const uint8_t* w1, bool has1,
    const int8_t* hq, const float* hd, int n_ff, int nb, int tsz, int qb,
    const int* f, float* s0, float* s1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const size_t bo = (size_t)qb * (size_t)tsz;
  const ls1_blk32 c0 = ls1_load_blk32(qtype, w0 + bo);
  const ls1_blk32 c1 = has1 ? ls1_load_blk32(qtype, w1 + bo) : c0;
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const int* q8 =
        (const int*)(hq + (size_t)f[m] * (size_t)n_ff + (size_t)qb * 32);
    int q[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      q[l] = q8[l];
    }
    const float d = hd[(size_t)f[m] * (size_t)nb + (size_t)qb];
    s0[m] += ls1_once_dot<Int35>(c0, q, d);
    if (has1) {
      s1[m] += ls1_once_dot<Int35>(c1, q, d);
    }
  }
}

template<int F, bool Int35 = false>
__device__ __forceinline__ void ls1_once_down_rec(int qtype, const uint8_t* w0,
                                                  const uint8_t* w1, bool has1,
                                                  const int8_t* hq,
                                                  const float* hd, int n_ff,
                                                  int nb, int tsz, int lane,
                                                  const int* f, float* parts) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int nsteps = nb >> 5;
  const int tail = nb & 31;
  float e0[F], e1[F], o0[F], o1[F];
#pragma unroll
  for (int m = 0; m < F; ++m) {
    e0[m] = e1[m] = o0[m] = o1[m] = 0.f;
  }
  int c = 0;
  for (; c + 1 < nsteps; c += 2) {
    ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz,
                                 lane + (c << 5), f, e0, e1);
    ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz,
                                 lane + ((c + 1) << 5), f, o0, o1);
  }
  if (c < nsteps) {
    ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz,
                                 lane + (c << 5), f, e0, e1);
    ++c;
  }
  if (tail != 0 && lane < tail) {
    if ((c & 1) == 0) {
      ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz,
                                   lane + (c << 5), f, e0, e1);
    } else {
      ls1_once_down_step<F, Int35>(qtype, w0, w1, has1, hq, hd, n_ff, nb, tsz,
                                   lane + (c << 5), f, o0, o1);
    }
  }
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const float p0 = ls1_row_sum(e0[m], o0[m], nb);
    const float p1 = has1 ? ls1_row_sum(e1[m], o1[m], nb) : 0.f;
    if (lane == 0) {
      parts[f[m]] = p0;
      parts[SUPERROC_FP4_ONCE_MAX_SLOTS + f[m]] = p1;
    }
  }
}

// Qwen4 FAST stores 32 values as 4 packed dwords and one scale byte.
// Every interleaved row pair starts on a dword boundary and its length is
// a multiple of four. The five aligned words enclosing any one block
// therefore lie wholly inside the pair, even for its first and last block.
// No pointer assumes vector alignment, and no read needs tail padding.
__device__ __forceinline__ ls1_blk32 q4_load83(const uint8_t* p) {
  const unsigned shift = unsigned(reinterpret_cast<uintptr_t>(p) & 3u);
  const auto* a =
      static_cast<const uint8_t*>(__builtin_assume_aligned(p - shift, 4));
  uint32_t w[5];
  __builtin_memcpy(w, a, 4 * sizeof(uint32_t));
  __builtin_memcpy(w + 4, a + 16, sizeof(uint32_t));
  ls1_blk32 out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int v = __builtin_amdgcn_alignbyte(w[i + 1], w[i], shift);
    const int2 codes = ls1_fp4_codebook16(v);
    out.vx[i] = codes.x;
    out.vy[i] = codes.y;
  }
  out.shi = out.slo = superroc_fp4_ue4m3_half(uint8_t(w[4] >> (shift * 8)));
  return out;
}

// Each FAST matrix stores 256*512*2048/32 contiguous 16-byte code
// vectors followed by one 8-bit scale per vector, in identical row order.
// Both projection shapes have exactly this many blocks.
__device__ __forceinline__ ls1_blk32 q4_panel129(const uint8_t* packed,
                                                 int index) {
  constexpr int scale_offset = 256 * 512 * 2048 / 2;
  const uint4 payload = reinterpret_cast<const uint4*>(packed)[index];
  const unsigned words[] = {payload.x, payload.y, payload.z, payload.w};
  ls1_blk32 c;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int2 codes = ls1_fp4_codebook16(words[i]);
    c.vx[i] = codes.x;
    c.vy[i] = codes.y;
  }
  c.slo = c.shi = superroc_fp4_ue4m3_half(packed[scale_offset + index]);
  return c;
}

// A 21-byte block of 5-bit weights: signed bytes -31 to 31, one scale.
__device__ __forceinline__ ls1_blk32 q4_load5(const uint8_t* blk) {
  return ls1_load_blk32_five(blk);
}

// One half-wave per gate/up row. A full 2048-element input spans
// exactly two 32-block reductions, with no partial third pass.
template<int F, bool Aligned83, bool Panel, bool AddUpper = false,
         bool Five = false>
__device__ __forceinline__ void q4_gu_step65(const uint8_t* w, const int8_t* xq,
                                             const float* xd, int qb,
                                             const int* token, float* acc,
                                             int first) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  ls1_blk32 c;
  if constexpr (Five) {
    c = q4_load5(w + qb * 42);
  } else {
    c = Panel ? q4_panel129(w, first + qb)
        : Aligned83
            ? q4_load83(w + qb * 34)
            : ls1_load_blk32(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w + qb * 34);
  }
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const int b = token[m] * 64 + qb;
    const int* q = reinterpret_cast<const int*>(xq + b * 32);
    const float d = ls1_once_dot<false>(c, q, xd[b]);
    // The upper 16 lanes of each original wave had their own zero seed.
    acc[m] += AddUpper ? (0.f + d) : d;
    // With more than two inputs the registers can run out when every
    // block is loaded first, see early_sums of ls1_verify_dot2.
    if constexpr (F > 2)
      asm volatile("" : "+v"(acc[m]));
  }
}

template<int F, bool Aligned83, bool Panel, bool Five = false>
__device__ __forceinline__ void q4_gu_body65(
    const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
    float* hs, float limit, const int* f, int j, int l, int first) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static_assert(F >= 1 && F <= 4);
  int token[F];
#pragma unroll
  for (int m = 0; m < F; ++m)
    token[m] = f[m] >> 3;

  // Keep only the reduced gate across projections. Trade a second read of
  // the small Q8 input for shorter live ranges of the unpacked weight data.
  float g[F]{};
#pragma unroll 1
  for (int proj = 0; proj < 2; ++proj) {
    const uint8_t* w = proj ? up : gate;
    float even[F]{}, odd[F]{};
    q4_gu_step65<F, Aligned83, Panel, false, Five>(w, xq, xd, l, token, even,
                                                   first);
    q4_gu_step65<F, Aligned83, Panel, true, Five>(w, xq, xd, l + 16, token,
                                                  even, first);
    q4_gu_step65<F, Aligned83, Panel, false, Five>(w, xq, xd, l + 32, token,
                                                   odd, first);
    q4_gu_step65<F, Aligned83, Panel, true, Five>(w, xq, xd, l + 48, token, odd,
                                                  first);
#pragma unroll
    for (int m = 0; m < F; ++m) {
      const float v = (0.f + fn_gu_sum16_38(even[m])) + fn_gu_sum16_38(odd[m]);
      if (!proj)
        g[m] = v;
      else if (!l)
        hs[f[m] * 512 + j] = superroc_fp4_swiglu_elem(g[m], v, limit);
    }
  }
}

// Exactly 16 hidden blocks per down row. A half-wave takes each
// interleaved row. Retain both the seed and the zero-partner addition
// from the first step of the 32-lane reduction.
template<int F, bool Aligned83, bool Five = false>
__device__ __forceinline__ void q4_down_rec65(const uint8_t* w,
                                              const int8_t* hq, const float* hd,
                                              int lane, const int* f,
                                              float* parts) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int qb = lane & 15;
  const int row = lane >> 4;
  ls1_blk32 c;
  if constexpr (Five) {
    c = q4_load5(w + qb * 42 + row * 21);
  } else {
    c = Aligned83 ? q4_load83(w + qb * 34 + row * 17)
                  : ls1_load_blk32(SUPERROC_FP4_Q4_0_ROCMFP4_FAST,
                                   w + qb * 34 + row * 17);
  }
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const int b = f[m] * 16 + qb;
    const int* q = reinterpret_cast<const int*>(hq + b * 32);
    const float v = 0.f + ls1_once_dot<false>(c, q, hd[b]);
    const float p = 0.f + fn_gu_sum16_38(v + 0.f);
    if (!qb)
      parts[row * SUPERROC_FP4_ONCE_MAX_SLOTS + f[m]] = p;
  }
}

}  // namespace superroc_fp4_ks

#endif  // SUPERROC_CORE_ROCM_FP4_SUPERROC_FP4_MOE_DEVICE_HPP_
