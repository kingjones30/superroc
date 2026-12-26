// The decode-step GEMV as an integer dot against a Q8_1
// activation.
//
// Why this is faster than k_gemv_wide (which stays for the non-FP4 types):
// per 32 weights the float path issued 32 separate byte loads (the ROCmFP4 block
// is 17 bytes, so no wider load is legal at the block level) plus a ue4m3 decode
// and an FMA for each one. This path issues FOUR 32-bit loads of the block's 16
// nibble bytes, expands them to int8 through the fork's perm codebook, and does
// EIGHT sdot4. That is roughly a third of the instructions for the same bytes,
// and the FP4 scale is applied once per 32 instead of once per element.
//
// Numerics: the activation is quantised to int8 with ggml's quantize_row_q8_1
// recipe (max|x| over each 32, scale = max/127, round(x/scale)), and the FP4 code
// table is exactly ling3_rocmfp4_code (0,1,2,3,4,6,8,10 / -...), unscaled. This is
// the fork's / ggml's computation, not superroc's float one.
//
// There is deliberately NO cache of "which vector is currently quantised". A
// pointer-keyed one would be wrong: rocm_backend.cpp reuses st->normed for every
// layer, so the second layer's rms_norm overwrites the bytes behind the pointer
// the first layer quantised, and a pointer match would then mean the wrong data.
// Every entry point here either quantises the vector it was handed or is handed
// a buffer that the caller filled for that exact call. Slots exist only so the
// expert FFN can reuse one quantisation across several matvecs it owns itself.

#include "ling3_quant.hpp"
#include "src/core/hip_launch_check.hpp"

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "src/core/rocm_fp4/fp4_steps.hpp"

static int ls1_chk(const char * what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        fprintf(stderr, "ling3 q8 %s: %s\n", what, hipGetErrorString(e));
        return LING3_ERR_HIP;
    }
    return LING3_OK;
}

// SUPERROC_LING3_MROW_DBG=1 makes the small-m FFN entries report each launch and wait
// for it. A launch that returns does not prove the kernel finished, so a hang
// inside a batch of four launches cannot be attributed to one of them without
// this: the gate run that first hit it (2026-11-30T08:33:55Z) stopped after
// "MRF begin Q8_0/Q8_0 k=2560 n_ff=768 m=2" with the process spinning in a HIP
// wait. Off by default, one cached branch per launch when unset.
static int ls1_dbg(void) {
    static int on = -1;
    if (on < 0) {
        const char * e = getenv("SUPERROC_LING3_MROW_DBG");
        on = (e != NULL && e[0] == '1') ? 1 : 0;
    }
    return on;
}

static void ls1_dbg_sync(const char * what) {
    if (!ls1_dbg()) return;
    fprintf(stderr, "  l10dbg %s launched, syncing\n", what);
    const hipError_t e = hipDeviceSynchronize();
    fprintf(stderr, "  l10dbg %s synced rc=%d\n", what, (int) e);
}

// ---------------------------------------------------------------------------
// FP4 nibble -> int8 codebook.
//
// Verbatim from the fork, ggml/rocmfp4/rocmfp4_hip_codebook.cuh
// (rocmfp4_get_int_from_codebook_16, its GGML_USE_HIP branch). Four nibbles go
// in; int2 of eight int8 comes out: .x is the LOW nibbles of bytes 0..3, which
// are elements 0..3 of the block, .y is the HIGH nibbles, elements 16..19. The
// table [0,1,2,3],[4,6,8,10],[0,-1,-2,-3],[-4,-6,-8,-10] is exactly
// ling3_rocmfp4_code(nib), and tools/ling3_gemv_q8_test.cpp checks all 65536
// four-nibble words against that predicate on the device.
//
// Two things about the expression that look wrong and are not, both confirmed on
// the GPU (a perm probe and the exhaustive selftest):
//   * the perm's LOW selector is its SECOND argument and its HIGH selector is its
//     FIRST (indices 0..3 from arg2, 4..7 from arg1), which is why the fork passes
//     (values1, values0) and not the other way round;
//   * `q_odd = q4 >> 4` shifts across byte boundaries, but both uses mask with
//     0x07070707 / 0x08080808, which land entirely inside the source byte, so the
//     nibbles it reads are still the high ones. v_odd_low / v_odd_high below are
//     computed and never used -- that is the fork's code, kept so the two stay
//     line-for-line comparable.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int2 ls1_fp4_codebook16(int q4) {
    const uint32_t values0 = SUPERROC_FP4_STEPS.code[0];
    const uint32_t values1 = SUPERROC_FP4_STEPS.code[1];
    const uint32_t values2 = SUPERROC_FP4_STEPS.code[2];
    const uint32_t values3 = SUPERROC_FP4_STEPS.code[3];

    const uint32_t q_even = (uint32_t) q4;
    const uint32_t q_odd  = (uint32_t) q4 >> 4;

    const uint32_t v_even_low  = __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
    const uint32_t v_odd_low   = __builtin_amdgcn_perm(values1, values0, q_odd  & 0x07070707u);
    const uint32_t v_even_high = __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
    const uint32_t v_odd_high  = __builtin_amdgcn_perm(values3, values2, q_odd  & 0x07070707u);

    const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    const uint32_t mask_odd  = 0x03020100u | ((q_odd  & 0x08080808u) >> 1);

    return make_int2(
        __builtin_amdgcn_perm(v_even_high, v_even_low, mask_even),
        __builtin_amdgcn_perm(v_odd_high,  v_odd_low,  mask_odd));
}

// Read the 4 nibble bytes at p as a little-endian 32-bit word.
//
// The fork does this with one direct `*(const int *)p` (its
// GGML_ROCMFP4_UNALIGNED_QS_DWORD_LOAD, on for HIP), which depends on the
// hardware accepting an unaligned 32-bit global load. The first revision of this
// file did exactly that and produced a GEMV wrong against the CPU reference by
// factors of 3 to 20 on every shape, with no fault and nothing in the log to
// point at it -- the compiler will not tell you whether it honoured the
// alignment, and the address is only 4-aligned for one block in four. Four byte
// loads instead, assembled explicitly; the compiler is free to fold them back
// into whatever it likes, and the byte order no longer depends on the pointer.
__device__ __forceinline__ int ls1_ld32(const uint8_t * p) {
    return (int) ((uint32_t) p[0] | ((uint32_t) p[1] << 8) |
                  ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24));
}

// One weight block, decoded once: the two packed int8 halves and the two FP4 scales.
//
// The codebook expansion (four v_perm) is the expensive half of a block, and in the
// small-m matvec below it is done ONCE per block and reused for every activation column.
// That sharing is the whole point of the m-column form: at m = 3 the weight bytes and
// the perms are paid for once and only the eight sudot4 per column are extra.
// FOUR dwords, not one: the block's 16 nibble bytes are four independent groups of four
// elements, so each dword carries its own codes. An earlier version of this struct held a
// single vx/vy expanded from bytes 0..3 and reused it for all four dwords, which silently
// scaled every row by ~4 on three quarters of the elements -- the phase-1 GEMV gate caught
// it immediately, and that is the only reason this comment exists.
struct ls1_blk32 {
    int vx[4], vy[4];    // per dword: codes of its 4 low-nibble and 4 high-nibble elements
    float slo, shi;
};

// Reads the block's 16 nibble bytes and its 1 or 2 scale bytes -- offsets 0..17 of a 17
// or 18 byte block, and nothing else, so a row touches exactly row_bytes bytes and can
// never read past the last row of a tightly sized tensor.
__device__ __forceinline__ ls1_blk32 ls1_load_blk32(int qtype, const uint8_t * blk) {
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
    c.slo = ling3_ue4m3_half(blk[16]);
    c.shi = (qtype == LING3_Q4_0_ROCMFP4) ? ling3_ue4m3_half(blk[17]) : c.slo;
    return c;
}

// The decoded block dotted with one activation block. The codebook is unscaled, so the
// only factor left is the activation's own.
__device__ __forceinline__ float ls1_dot_blk32(const ls1_blk32 & c, const int8_t * xq32,
                                               float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        // sudot4, not sdot4: this ROCm's clang gates sdot4 behind a target feature the
        // project's flags do not set, and the fork uses the same call (ggml_cuda_dp4a,
        // ggml/src/ggml-cuda/common.cuh:720, RDNA3/RDA4 branch). Verified on the device as
        // a bilinear form -- lane i pairs with lane i, both operands signed:
        // sudot4(true, 0x01020304, true, 0x04030201, 0, false) == 20 == 4 + 6 + 6 + 4.
        // .x against the first 16 elements of the block, .y against the last 16 --
        // which is why the second dot takes v.y and not v.x. Getting that wrong is
        // silent: it scales every row by roughly 4 and faults nothing.
        sumi0 = (int) __builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0], sumi0, false);
        sumi1 = (int) __builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4], sumi1, false);
    }
    return xd * (c.slo * (float) sumi0 + c.shi * (float) sumi1);
}

// One weight block (32 values, tsz bytes) dotted with one activation block: decode and
// dot in one call. This is the m = 1 path, and the small-m kernel below is the same maths
// with the decode hoisted out of the column loop.
__device__ __forceinline__ float ls1_dot_fp4_blk32_q8(int qtype, const uint8_t * blk,
                                                      const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int2 v = ls1_fp4_codebook16(ls1_ld32(blk + 4 * l));
        // sudot4, not sdot4: this ROCm's clang gates sdot4 behind a target feature the
        // project's flags do not set, and the fork uses the same call (ggml_cuda_dp4a,
        // ggml/src/ggml-cuda/common.cuh:720, RDNA3/RDA4 branch). Verified on the device as
        // a bilinear form -- lane i pairs with lane i, both operands signed:
        // sudot4(true, 0x01020304, true, 0x04030201, 0, false) == 20 == 4 + 6 + 6 + 4.
        // .x against the first 16 elements of the block, .y against the last 16 --
        // which is why the second dot takes v.y and not v.x. Getting that wrong is
        // silent: it scales every row by roughly 4 and faults nothing.
        sumi0 = (int) __builtin_amdgcn_sudot4(true, v.x, true, q8[l + 0], sumi0, false);
        sumi1 = (int) __builtin_amdgcn_sudot4(true, v.y, true, q8[l + 4], sumi1, false);
    }
    const float slo = ling3_ue4m3_half(blk[16]);
    const float shi = (qtype == LING3_Q4_0_ROCMFP4) ? ling3_ue4m3_half(blk[17]) : slo;
    // The codebook is unscaled, so the only factor left is the activation's own.
    return xd * (slo * (float) sumi0 + shi * (float) sumi1);
}

// ---------------------------------------------------------------------------
// The plain ggml quants of the Ling-3.2-air artifact, on the SAME integer path.
//
// One block-dot per type, each modeled on ls1_dot_fp4_blk32_q8 above: one
// 32-value weight block against its Q8_1 activation block, the same four
// 32-bit reads of the nibble bytes (ls1_ld32, so no alignment assumption),
// the same sudot4 lanes (.x against elements 0..15, the other four against
// 16..31), the same scale-once-per-block. They plug into every kernel that
// calls ls1_dot_blk32_q8, so the block / thread mapping (k_gemv_wide_q8_cta64,
// its warp-per-row and grid-strided forms, the grouped MoE kernels) and the
// activation quantisation (k_q8_1_quant: signed max / 127, roundf(x * id)) are
// literally the ones the FP4 matvec uses. That is also ggml's numerics for these
// types: its mul_mat_vec_q quantises the activation to Q8_1 and runs
// vec_dot_q4_{0,1}_q8_1 / vec_dot_q5_0_q8_1, which is what these reproduce.
//
// The nibbles are unsigned codes, so no codebook is needed: the bias (8 for
// Q4_0, 16 for Q5_0) and the additive minimum (m for Q4_1) are folded through
// the activation block's code sum, exactly the "second part" of ggml's
// vec_dot_*_q8_1_impl (sumi * d - bias * sumy, and d * sumi + m * sumy).
// The integer dot of a whole block is exact in int32 (32 * 127 * 31).
//
// Q8_0 rides the same path (Ling-3.2-air: the KDA k/v projections, 35 layers,
// and the shared expert of 20). Its weights are already signed int8, so its
// block is the bare sudot4 sum with no code sum at all; the 34-byte block is
// the only one here that is not a nibble format, and the row strides take it
// from ling3_type_size like every other type.
// ---------------------------------------------------------------------------

// sum of the 32 signed codes of one activation block, four dwords at a time.
__device__ __forceinline__ int ls1_sum_codes(const int * q8) {
    int suma = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        suma = (int) __builtin_amdgcn_sudot4(true, 0x01010101, true, q8[l + 0], suma, false);
        suma = (int) __builtin_amdgcn_sudot4(true, 0x01010101, true, q8[l + 4], suma, false);
    }
    return suma;
}

// Integer dot of the eight packed unsigned-nibble dwords against the block.
__device__ __forceinline__ int ls1_dot_nibbles(const int * v, const int * q8) {
    int sumq = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        sumq = (int) __builtin_amdgcn_sudot4(true, v[2 * l + 0], true, q8[l + 0], sumq, false);
        sumq = (int) __builtin_amdgcn_sudot4(true, v[2 * l + 1], true, q8[l + 4], sumq, false);
    }
    return sumq;
}

// ggml block_q4_0: d fp16 | qs[16]. value = d * (nibble - 8).
__device__ __forceinline__ float ls1_dot_q4_0_blk32_q8(const uint8_t * blk,
                                                       const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int v[8];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int w = ls1_ld32(blk + 2 + 4 * l);
        v[2 * l + 0] = w & 0x0f0f0f0f;
        v[2 * l + 1] = (w >> 4) & 0x0f0f0f0f;
    }
    const int sumq = ls1_dot_nibbles(v, q8);
    const int suma = ls1_sum_codes(q8);
    const float d = ling3_fp16_to_fp32(ling3_ld16(blk));
    return (d * xd) * (float) (sumq - 8 * suma);
}

// ggml block_q4_1: d fp16 | m fp16 | qs[16]. value = d * nibble + m. The
// minimum rides the activation block's code sum: (d * xd) * sum(q a) +
// (m * xd) * sum(a) -- ggml's vec_dot_q4_1_q8_1 "d * sumi + m * sumy" term.
__device__ __forceinline__ float ls1_dot_q4_1_blk32_q8(const uint8_t * blk,
                                                       const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int v[8];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int w = ls1_ld32(blk + 4 + 4 * l);
        v[2 * l + 0] = w & 0x0f0f0f0f;
        v[2 * l + 1] = (w >> 4) & 0x0f0f0f0f;
    }
    const int sumq = ls1_dot_nibbles(v, q8);
    const int suma = ls1_sum_codes(q8);
    const float d4d8 = ling3_fp16_to_fp32(ling3_ld16(blk)) * xd;
    const float m4s8 = ling3_fp16_to_fp32(ling3_ld16(blk + 2)) * xd;
    return d4d8 * (float) sumq + m4s8 * (float) suma;
}

// ggml block_q5_0: d fp16 | qh[4] | qs[16]. value = d * (code - 16), code =
// nibble | (qh bit << 4), element i taking qh bit i -- the layout
// quantize_row_q5_0_ref writes and dequantize_row_q5_0 reads. The bit
// spreading follows ggml's vec_dot_q5_0_q8_1_impl shape (vh = qh >> 4 * l)
// with one correction: lane 0 of the high half reads vh bit 16 (element
// 16 + 4l), where ggml's CUDA code has `>> 12` under a comment that says
// "16 -> 4". That slip in the deprecated type's GPU path is not reproduced;
// the file's bytes are decoded as its quantizer wrote them, and the same way
// on the CPU (ling3_term_block, core DequantizeQ5_0), so the prompt pass and
// the decode agree. uint32 so the left shifts stay defined.
__device__ __forceinline__ float ls1_dot_q5_0_blk32_q8(const uint8_t * blk,
                                                       const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    const uint32_t qh = (uint32_t) ls1_ld32(blk + 2);
    int v[8];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t w = (uint32_t) ls1_ld32(blk + 6 + 4 * l);
        const uint32_t vh = qh >> (4 * l);
        uint32_t lo = w & 0x0f0f0f0fu;               // elements 4l .. 4l+3
        uint32_t hi = (w >> 4) & 0x0f0f0f0fu;        // elements 16+4l .. 16+4l+3
        lo |= (vh << 4)  & 0x00000010u;              // qh bit 4l+0 -> lane 0
        lo |= (vh << 11) & 0x00001000u;              // qh bit 4l+1 -> lane 1
        lo |= (vh << 18) & 0x00100000u;              // qh bit 4l+2 -> lane 2
        lo |= (vh << 25) & 0x10000000u;              // qh bit 4l+3 -> lane 3
        hi |= (vh >> 12) & 0x00000010u;              // qh bit 4l+16 -> lane 0
        hi |= (vh >> 5)  & 0x00001000u;              // qh bit 4l+17 -> lane 1
        hi |= (vh << 2)  & 0x00100000u;              // qh bit 4l+18 -> lane 2
        hi |= (vh << 9)  & 0x10000000u;              // qh bit 4l+19 -> lane 3
        v[2 * l + 0] = (int) lo;
        v[2 * l + 1] = (int) hi;
    }
    const int sum5 = ls1_dot_nibbles(v, q8);
    const int suma = ls1_sum_codes(q8);
    const float d = ling3_fp16_to_fp32(ling3_ld16(blk));
    return (d * xd) * (float) (sum5 - 16 * suma);
}

// ggml block_q8_0: d fp16 | qs[32] int8. value = d * q. Nothing to fold: no
// bias, no minimum, so the integer dot of the 32 signed weights against the 32
// signed activation codes IS the block -- eight sudot4 over the eight packed
// dwords, then d_w * d_x * sum, ggml's vec_dot_q8_0_q8_1 (its HIP branch is the
// same sudot4(true, v, true, u, 0, false) call). The block is 34 B, so a row's
// blocks sit at 34-byte strides and the int8 region (offset 2) is 4-aligned for
// one block in two at best: ls1_ld32's four byte loads, never a typed load.
__device__ __forceinline__ float ls1_dot_q8_0_blk32_q8(const uint8_t * blk,
                                                       const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        sumi = (int) __builtin_amdgcn_sudot4(true, ls1_ld32(blk + 2 + 4 * l), true, q8[l], sumi, false);
    }
    const float d = ling3_fp16_to_fp32(ling3_ld16(blk));
    return (d * xd) * (float) sumi;
}

// ---------------------------------------------------------------------------
// SUPERROC_LING3_DENSE_BW: the same four plain-quant block dots with ordinary
// scale loads (the head method: grid, loads and scheduling only).
//
// What limits the dense row GEMVs (k_gemv_wide_q8_cta64 via
// ling3_gemv_fp4_q8, 186 GB/s vs the reference's 196 on the same bytes) is
// the scale read: d (and m for Q4_1) go through ling3_ld16, two ordered
// volatile byte loads with a waitcnt each, per 32-value block -- the same
// disease the Q6_K head had. The nibble bytes already go through the
// ordinary ls1_ld32, which the compiler merges into wide loads. An ordinary
// 16-bit load reads the same two bytes with the same value, so the dot is
// bit-identical; the compiler may then issue it as one load and merge it
// with the neighbours. The FP4 pair needs no variant (its scales are already
// ordinary blk[16] / blk[17] reads). Same pieces, same order, same tails;
// only the load spelling changes.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint16_t ls1_ld16_ord(const uint8_t * p) {
    return (uint16_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8));
}

__device__ __forceinline__ float ls1_dot_q4_0_blk32_q8_bw(const uint8_t * blk,
                                                          const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int v[8];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int w = ls1_ld32(blk + 2 + 4 * l);
        v[2 * l + 0] = w & 0x0f0f0f0f;
        v[2 * l + 1] = (w >> 4) & 0x0f0f0f0f;
    }
    const int sumq = ls1_dot_nibbles(v, q8);
    const int suma = ls1_sum_codes(q8);
    const float d = ling3_fp16_to_fp32(ls1_ld16_ord(blk));
    return (d * xd) * (float) (sumq - 8 * suma);
}

__device__ __forceinline__ float ls1_dot_q4_1_blk32_q8_bw(const uint8_t * blk,
                                                          const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int v[8];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int w = ls1_ld32(blk + 4 + 4 * l);
        v[2 * l + 0] = w & 0x0f0f0f0f;
        v[2 * l + 1] = (w >> 4) & 0x0f0f0f0f;
    }
    const int sumq = ls1_dot_nibbles(v, q8);
    const int suma = ls1_sum_codes(q8);
    const float d4d8 = ling3_fp16_to_fp32(ls1_ld16_ord(blk)) * xd;
    const float m4s8 = ling3_fp16_to_fp32(ls1_ld16_ord(blk + 2)) * xd;
    return d4d8 * (float) sumq + m4s8 * (float) suma;
}

__device__ __forceinline__ float ls1_dot_q5_0_blk32_q8_bw(const uint8_t * blk,
                                                          const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    const uint32_t qh = (uint32_t) ls1_ld32(blk + 2);
    int v[8];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t w = (uint32_t) ls1_ld32(blk + 6 + 4 * l);
        const uint32_t vh = qh >> (4 * l);
        uint32_t lo = w & 0x0f0f0f0fu;
        uint32_t hi = (w >> 4) & 0x0f0f0f0fu;
        lo |= (vh << 4)  & 0x00000010u;
        lo |= (vh << 11) & 0x00001000u;
        lo |= (vh << 18) & 0x00100000u;
        lo |= (vh << 25) & 0x10000000u;
        hi |= (vh >> 12) & 0x00000010u;
        hi |= (vh >> 5)  & 0x00001000u;
        hi |= (vh << 2)  & 0x00100000u;
        hi |= (vh << 9)  & 0x10000000u;
        v[2 * l + 0] = (int) lo;
        v[2 * l + 1] = (int) hi;
    }
    const int sum5 = ls1_dot_nibbles(v, q8);
    const int suma = ls1_sum_codes(q8);
    const float d = ling3_fp16_to_fp32(ls1_ld16_ord(blk));
    return (d * xd) * (float) (sum5 - 16 * suma);
}

__device__ __forceinline__ float ls1_dot_q8_0_blk32_q8_bw(const uint8_t * blk,
                                                          const int8_t * xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = (const int *) xq32;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        sumi = (int) __builtin_amdgcn_sudot4(true, ls1_ld32(blk + 2 + 4 * l), true, q8[l], sumi, false);
    }
    const float d = ling3_fp16_to_fp32(ls1_ld16_ord(blk));
    return (d * xd) * (float) sumi;
}

__device__ __forceinline__ float ls1_dot_blk32_q8_bw(int qtype, const uint8_t * blk,
                                                    const int8_t * xq32, float xd) {
    if (qtype == LING3_Q4_0) return ls1_dot_q4_0_blk32_q8_bw(blk, xq32, xd);
    if (qtype == LING3_Q4_1) return ls1_dot_q4_1_blk32_q8_bw(blk, xq32, xd);
    if (qtype == LING3_Q5_0) return ls1_dot_q5_0_blk32_q8_bw(blk, xq32, xd);
    if (qtype == LING3_Q8_0) return ls1_dot_q8_0_blk32_q8_bw(blk, xq32, xd);
    return 0.f;
}

template <bool kFp4Pair>
__device__ __forceinline__ float ls1_dot_blk32_q8t_bw(int qtype, const uint8_t * blk,
                                                     const int8_t * xq32, float xd) {
    if constexpr (kFp4Pair) {
        return ls1_dot_fp4_blk32_q8(qtype, blk, xq32, xd);
    } else {
        return ls1_dot_blk32_q8_bw(qtype, blk, xq32, xd);
    }
}

// True for every type the Q8_1-activation matvec carries: the ROCmFP4 pair and
// the Ling-3.2-air plain quants Q4_0 / Q4_1 / Q5_0 / Q8_0. Host and device.
static inline int ls1_q8act_type(int qtype) {
    return qtype == LING3_Q4_0_ROCMFP4 || qtype == LING3_Q4_0_ROCMFP4_FAST ||
           qtype == LING3_Q4_0 || qtype == LING3_Q4_1 || qtype == LING3_Q5_0 ||
           qtype == LING3_Q8_0;
}

// True only for the original ROCmFP4 pair. A kernel whose type can be either the
// pair or one of the 3.2 plain quants is templated on this: the FP4 instantiation
// emits exactly the pre-existing expression (a direct ls1_dot_fp4_blk32_q8 call
// inside the loop, no per-block type branch), which is what the bit-identity
// gates compare, while the other instantiation takes the type dispatcher.
static inline int ls1_is_fp4(int qtype) {
    return qtype == LING3_Q4_0_ROCMFP4 || qtype == LING3_Q4_0_ROCMFP4_FAST;
}

// One 32-value weight block of any Q8_1-activation type against its block.
__device__ __forceinline__ float ls1_dot_blk32_q8(int qtype, const uint8_t * blk,
                                                  const int8_t * xq32, float xd) {
    if (qtype == LING3_Q4_0_ROCMFP4 || qtype == LING3_Q4_0_ROCMFP4_FAST) {
        return ls1_dot_fp4_blk32_q8(qtype, blk, xq32, xd);
    }
    if (qtype == LING3_Q4_0) return ls1_dot_q4_0_blk32_q8(blk, xq32, xd);
    if (qtype == LING3_Q4_1) return ls1_dot_q4_1_blk32_q8(blk, xq32, xd);
    if (qtype == LING3_Q5_0) return ls1_dot_q5_0_blk32_q8(blk, xq32, xd);
    if (qtype == LING3_Q8_0) return ls1_dot_q8_0_blk32_q8(blk, xq32, xd);
    // Unreachable: every entry point refuses a type outside ls1_q8act_type
    // before launching. A zero block keeps the row finite rather than garbage.
    return 0.f;
}

// Compile-time choice between the two above, for the kernels that serve both the
// FP4 pair and the plain quants.
template <bool kFp4Pair>
__device__ __forceinline__ float ls1_dot_blk32_q8t(int qtype, const uint8_t * blk,
                                                   const int8_t * xq32, float xd) {
    if constexpr (kFp4Pair) {
        return ls1_dot_fp4_blk32_q8(qtype, blk, xq32, xd);
    } else {
        return ls1_dot_blk32_q8(qtype, blk, xq32, xd);
    }
}

// How the m-column kernels below stay bit-identical to their m = 1 kernels.
//
// The per-column dot is NOT re-expressed in those kernels: each one calls the
// same inlined block-dot that the m = 1 kernel's loop body calls
// (ls1_dot_blk32_q8t for k_gemv_wide_q8_cta64's shape), with the same 32-value
// weight block and the same Q8_1 activation block. That is deliberate. This file
// is compiled with -ffast-math, so the backend is free to reassociate a
// source-level product chain -- on this target (d * xd) * s is emitted as
// (d * s) * xd -- and a hand-written m-column spelling of an expression cannot
// be trusted to round like the m = 1 spelling of it. Sharing the inlined
// function makes the column arithmetic literally the m = 1 arithmetic, whatever
// the backend does to it.
//
// The hoisted-decode form this replaced (one decoded block per weight block, m
// columns dotted from it) is the same arithmetic spelled differently, and under
// -ffast-math that is not guaranteed to round the same way: the ISA of the m = 1
// kernel (k_gemv_wide_q8_cta64<false>) shows the factored form, so a second
// spelling would have to be argued identical, and could not be proven identical
// by reading it. Sharing the inlined block-dot leaves nothing to argue about.

// ---------------------------------------------------------------------------
// Q8_1 activation buffers, one pair per slot.
//
//   qs[0 .. k)     int8, element i at qs[i]
//   ds[0 .. k/32)  float, the scale of qs[32*b .. 32*b+32)
//
// The ROCmFP4 weight block is also 32 values, so weight block b pairs with ds[b].
// ---------------------------------------------------------------------------
enum {
    LS1_SLOT_GENERIC = 0,   // ling3_gemv_fp4()'s own scratch
    LS1_SLOT_FFN_X  = 1,    // the expert FFN's input, shared by gate and up
    LS1_SLOT_FFN_H  = 2,    // the expert FFN's SwiGLU output, input to down
    LS1_SLOT_MOE_H  = 3,    // the grouped expert FFN's SwiGLU output, input to down
    LS1_SLOT_ATTN   = 4,    // st->normed, once per layer, shared by its projections
    LS1_NSLOT      = 5
};

namespace {

int8_t * g_qs[LS1_NSLOT] = {nullptr, nullptr, nullptr};
float * g_ds[LS1_NSLOT] = {nullptr, nullptr, nullptr};
int g_cap[LS1_NSLOT] = {0, 0, 0};

// ggml's quantize_row_q8_1, one THREAD per 32 values.
//
// Deliberately the plainest possible transcription of the reference recipe:
// serial loop, no warp shuffle, no cross-lane anything. A revision that reduced
// the maximum with __shfl_down produced the right ds but codes that disagreed
// with the CPU reference on roughly a quarter of the elements, so the bug lived
// somewhere in the shuffle that a straight transcription cannot have. This
// kernel runs at most 9 times per decoded token over at most 10 KB, so the
// coalescing it gives up is worth far less than being wrong.
//
// The signed maximum (not the magnitude) sets the scale, exactly as ggml does,
// so a block that is entirely negative gets a negative scale and its codes come
// out positive. Which of two equal-magnitude elements wins the tie does not
// matter: the two choices give scales that differ by a sign and codes that
// differ by that same sign, so the product ds * qs is the same.
__global__ void k_q8_1_quant(const float * x, int8_t * qs, float * ds, int nb) {
    // One WARP (32 lanes, one per value) per 32-value block, eight warps per
    // CTA, instead of one thread scanning the block serially. The old layout ran
    // one thread per block, so a k=2560 row quantised with only 80 active threads.
    // Same recipe and same arithmetic, bit-identical:
    //   * the scale is the signed value at the LOWEST index attaining the max |x|
    //     (the serial scan took the first max it saw; a warp butterfly resolves
    //     the tie to the same lowest index, and (amp, idx) is a total order, so
    //     the reduction order cannot change the outcome),
    //   * each lane j computes qb[j] = roundf(xb[j] * id) for its own element --
    //     the identical expression the serial loop used,
    //   * an all-zero block still gets d = 0, id = 0, codes all 0.
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = (int) blockIdx.x * 8 + warp;
    if (b >= nb) {
        return;
    }
    const float * xb = x + (size_t) b * 32;

    const float v = xb[lane];
    float ma = fabsf(v), mv = v;
    int   mi = lane;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl_down(ma, off);
        const float ov = __shfl_down(mv, off);
        const int   oi = __shfl_down(mi, off);
        if (oa > ma || (oa == ma && oi < mi)) {
            ma = oa; mv = ov; mi = oi;
        }
    }
    const float d  = mv / 127.f;
    const float id = d != 0.f ? 1.0f / d : 0.f;
    if (lane == 0) {
        ds[b] = d;
    }
    const float id_b = __shfl(id, 0);
    int8_t * qb = qs + (size_t) b * 32;
    qb[lane] = (int8_t) roundf(xb[lane] * id_b);
}

}  // namespace

// Quantise x[0..k) into slot `slot`. Returns 0 on success.
extern "C" int ling3_quant_q8(const float * x, int k, int slot, hipStream_t stream) {
    if (x == nullptr || k <= 0 || (k % 32) != 0 || slot < 0 || slot >= LS1_NSLOT) {
        return LING3_ERR_ARG;
    }
    if (k > g_cap[slot] || g_qs[slot] == nullptr || g_ds[slot] == nullptr) {
        if (g_qs[slot]) { hipFree(g_qs[slot]); g_qs[slot] = nullptr; }
        if (g_ds[slot]) { hipFree(g_ds[slot]); g_ds[slot] = nullptr; }
        g_cap[slot] = 0;
        // +LING3_TAIL_PAD so a widened tail load still has readable bytes behind
        // the last element, the same contract every other activation has here.
        if (hipMalloc(&g_qs[slot], (size_t) k + LING3_TAIL_PAD) != hipSuccess) return LING3_ERR_HIP;
        if (hipMalloc(&g_ds[slot], (size_t) (k / 32) * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            hipFree(g_qs[slot]); g_qs[slot] = nullptr; return LING3_ERR_HIP;
        }
        g_cap[slot] = k;
    }
    const int nb = k / 32;
    // The kernel runs one warp per 32-value block, eight warps per CTA, so
    // the grid is ceil(nb/8), not ceil(nb/(blockDim)). blockDim stays 256.
    const int threads = 256;
    const int blocks = (nb + 7) / 8;
    k_q8_1_quant<<<blocks, threads, 0, stream>>>(x, g_qs[slot], g_ds[slot], nb);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("q8 quant");
}

// Hand the caller the slot buffers the wo GEMV will read. Same allocation
// as ling3_quant_q8, no kernel. The fused KDA epilogue fills them.
extern "C" int ling3_q8_slot_device(int slot, int k, int8_t ** qs, float ** ds) {
    if (qs == nullptr || ds == nullptr || k <= 0 || (k % 32) != 0 ||
        slot < 0 || slot >= LS1_NSLOT) {
        return LING3_ERR_ARG;
    }
    if (k > g_cap[slot] || g_qs[slot] == nullptr || g_ds[slot] == nullptr) {
        if (g_qs[slot]) { hipFree(g_qs[slot]); g_qs[slot] = nullptr; }
        if (g_ds[slot]) { hipFree(g_ds[slot]); g_ds[slot] = nullptr; }
        g_cap[slot] = 0;
        if (hipMalloc(&g_qs[slot], (size_t) k + LING3_TAIL_PAD) != hipSuccess) return LING3_ERR_HIP;
        if (hipMalloc(&g_ds[slot], (size_t) (k / 32) * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            hipFree(g_qs[slot]); g_qs[slot] = nullptr; return LING3_ERR_HIP;
        }
        g_cap[slot] = k;
    }
    *qs = g_qs[slot];
    *ds = g_ds[slot];
    return LING3_OK;
}

// One row of the integer matvec, before the cross-lane reduction: thread `threadIdx.x` and
// its stride partners walk the row's 32-value blocks. Kept separate from the kernel so the
// grouped expert FFN can use the same dot with a different thread mapping -- and, in phase 3,
// so that mapping's reduction goes through the same ls1_block_sum rather than a 32-lane one.
// kFp4Pair is a compile-time constant at every call site: the small-m grouped
// kernels (k_moe_gu_m / k_moe_down_m) are refused for anything but the FP4 pair
// at entry, so they bind ls1_dot_fp4_blk32_q8 directly and keep the exact
// per-block expression they had before the plain quants existed -- their
// bit-identity gate compares kernels built from it. The dev kernels, which can
// see the 3.2 types, bind the type dispatcher instead.
template <bool kFp4Pair>
__device__ __forceinline__ float ls1_dot_row_q8(int qtype, const uint8_t * w,
                                                const int8_t * xq, const float * xd,
                                                int k) {
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const uint8_t * blk = w + (size_t) qb * (size_t) tsz;
        const int8_t * xq32 = xq + (size_t) qb * 32;
        s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, blk, xq32, xd[qb]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// The matvec itself.
//
// One 64-thread CTA per output row: 64x the parallelism of a thread per row, the
// same shape k_gemv_wide uses, so the only thing that changes is what happens
// inside the loop. Threads stride over the row's 32-value blocks, so the 64
// lanes of one step cover 64 consecutive blocks = 1088 contiguous bytes; each
// lane's four 32-bit loads land in those same lines, so nothing is fetched
// twice and nothing is fetched that is not used.
//
// The reduction is warp shuffles plus one LDS slot per warp, not the five
// __syncthreads of the LDS tree: with nblk small relative to the CTA the tree
// was costing more than the loop it was reducing.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ls1_warp_sum(float s) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down(s, off);
    }
    return s;
}

// Sum over the whole CTA, in EVERY thread.
//
// ls1_warp_sum on its own is only a 32-lane reduction: __shfl_down with offsets 16..1
// brings lanes 0..31 together and thread 0 never sees lanes 32..63. That is fine inside
// k_gemv_wide_q8, which follows it with the LDS slots and a __syncthreads, and it is
// exactly what the two grouped MoE kernels were missing in phase 2 -- they are launched
// with 64-thread CTAs, so every row silently dropped half its work. At k = 2560 that is
// 80 blocks spread over all 64 lanes and the result was wrong by 3-6x with no fault;
// at k = 512 it is 16 blocks, all on lanes 0-15, and the bug is invisible. Hence this
// helper, and hence the test running n_used = 1 AND n_used = 8 at the SAME real shape.
//
// `red` needs blockDim.x/32 floats and is reusable across calls: the trailing
// __syncthreads() is what frees it. Both barriers are reached by every thread, so the
// caller must not return early around a call.
__device__ __forceinline__ float ls1_block_sum(float s, float * red) {
    const int nw = (int) blockDim.x >> 5;
    s = ls1_warp_sum(s);
    if ((int) (threadIdx.x & 31) == 0) {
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

// The phase-1 kernel, kept because it is what the unit test compares the warp-per-row
// one against: k_gemv_wide_q8_rows must be BIT-IDENTICAL to this.
template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_cta64(int qtype, const uint8_t * W, size_t row_bytes,
                               const int8_t * xq, const float * xd,
                               float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = s;
    }
}

// The same accumulation with a STORE that reproduces the unfused
// pair hipMemset(y, 0) ; k_axpy(1.0f, p, y) bit for bit. That pair computes
//     y[i] = (+0.0f) + (1.0f * s) = 0.0f + s
// and the "0.0f +" is load-bearing: for s == -0.0f it yields +0.0f, which is what
// the memset+axpy pair produced. A raw `y[row] = s` would store -0.0f and change
// the bytes. Nothing else differs -- same accumulation order, same
// #pragma clang fp contract(off), same ls1_block_sum reduction.
template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_cta64_zp(int qtype, const uint8_t * W, size_t row_bytes,
                               const int8_t * xq, const float * xd,
                               float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = 0.0f + s;
    }
}

// ---------------------------------------------------------------------------
// SUPERROC_LING3_DENSE_BW: the two CTA-per-row matvecs above with the ordinary
// scale loads (ls1_dot_blk32_q8t_bw). Same grid, same pieces per thread in
// the same order, same ls1_block_sum reduction tree, same stores: the only
// thing that changes is what happens inside a block's scale read. Reached
// only through ling3_gemv_fp4_q8 / ling3_gemv_fp4_q8_zp with the switch on;
// the FP4 pair runs the same dots either way (its scales were never
// volatile), so its bytes cannot change.
// ---------------------------------------------------------------------------
template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_cta64_bw(int qtype, const uint8_t * W, size_t row_bytes,
                               const int8_t * xq, const float * xd,
                               float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_blk32_q8t_bw<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = s;
    }
}

template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_cta64_zp_bw(int qtype, const uint8_t * W, size_t row_bytes,
                               const int8_t * xq, const float * xd,
                               float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_blk32_q8t_bw<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = 0.0f + s;
    }
}

// ---------------------------------------------------------------------------
// One WARP per row, several consecutive rows per CTA.
//
// The measured shape of the two weak decode GEMVs (from an earlier profile)
// is a lane-utilisation problem, not a bandwidth one:
//
//   k_moe_down_weighted   n_ff = 768  -> 24 blocks of 32 values, spread over a 64-lane
//                                     CTA: 24 of 64 lanes load anything, 37.5 %.
//   k_gemv_wide_q8        k    = 2560 -> 80 blocks over 64 lanes: 80 of 128 lane-slots,
//                                     62.5 %, the tail wasted on a second iteration.
//
// One warp per row fixes both: 24/32 = 75 % and 80/96 = 83 % lane occupancy. It
// also drops the CTA-wide reduction entirely -- a warp reduction is a shuffle tree
// with no LDS and no __syncthreads -- and because a CTA's warps take CONSECUTIVE
// rows, its reads span 8 x 1360 = 10,880 contiguous bytes instead of 8 separate
// 1360-byte strided ones, which is what keeps the 64-byte lines fully used even
// though a 1360-byte row is not a multiple of 64 and so straddles lines.
//
// The row loop is a grid-stride, so the grid can be sized to the machine rather
// than to n. No CTA-wide barrier exists here, which is also why `row >= n` may
// return per warp without any risk of a hang -- the old CTA-per-row kernels had
// to keep that check uniform for the sake of their __syncthreads.
template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_rows(int qtype, const uint8_t * W, size_t row_bytes,
                                    const int8_t * xq, const float * xd,
                                    float * y, int k, int n, int grid_rows) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    const int stride = grid_rows * nwarps;
    for (int row = blockIdx.x * nwarps + sub; row < n; row += stride) {
        const uint8_t * w = W + (size_t) row * row_bytes;
        float s = 0.f;
        for (int qb = lane; qb < nblk; qb += 32) {
            s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                      xq + (size_t) qb * 32, xd[qb]);
        }
        s = ls1_warp_sum(s);
        if (lane == 0) {
            y[row] = s;
        }
    }
}

// k_gemv_wide_q8_rows with the same 0.0f + store as
// k_gemv_wide_q8_cta64_zp above. Only reached when LING3_GEMV_GEMV / LING3_GEMV_VARIANT
// selects the warp-per-row matvec; it must carry the same bit-identity.
template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_rows_zp(int qtype, const uint8_t * W, size_t row_bytes,
                                    const int8_t * xq, const float * xd,
                                    float * y, int k, int n, int grid_rows) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    const int stride = grid_rows * nwarps;
    for (int row = blockIdx.x * nwarps + sub; row < n; row += stride) {
        const uint8_t * w = W + (size_t) row * row_bytes;
        float s = 0.f;
        for (int qb = lane; qb < nblk; qb += 32) {
            s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                      xq + (size_t) qb * 32, xd[qb]);
        }
        s = ls1_warp_sum(s);
        if (lane == 0) {
            y[row] = 0.0f + s;
        }
    }
}

// ---------------------------------------------------------------------------
// The Q6_K matvecs of the Ling artifacts (the VL LM head [157184 x 2560] and
// the 3.2 attention q projection [4096 x 2560]) on the Q8_1-integer form.
//
// The float form of this kernel was bandwidth-bound at ~107 GB/s on the LM
// head: per 256-element block it read the 210-byte weights AND 1024 bytes of
// fp32 activations, and every element paid its own scale and its own float
// multiply. ggml's vec_dot_q6_K_q8_1 recipe instead treats q6 - 32 as int8,
// dots it against the int8 Q8_1 activation in int32, and applies the 16 int8
// sub-scales and the fp16 block scale once:
//
//   contribution = d_w * d_x * sum_g( sc[g] * sum_{i in g}( q_i * x_i ) )
//
// with g = 0..15 sixteen-element groups, two groups per Q8_1 block. The int8
// products are exact in int32 (16 * 63 * 128), so only the final scaling is
// fp32, and the activation is read as 256 int8 bytes instead of 1024.
//
// Shape: one 64-thread CTA per output row (the k_gemv_wide_q8_cta64 grid), a
// thread per 32-value piece (k/32 units, the same stride the Q8_0 form walks),
// the same CTA-wide reduction. A piece is one Q8_1 block: two 16-value groups
// sharing one activation scale. Element g*16+i maps to the
// ggml Q6_K layout through half = g>>3, piece = (g>>1)&3 and the 16-lane half:
// ql[half*64 + (piece&1)*32 + l], qh[half*32 + l] bits piece*2..piece*2+1,
// scales[half*8 + (g&1) + piece*2]. Four consecutive elements are packed and
// dot-producted with sudot4; the -32 of every q is folded in by a second
// sudot4 against 0xE0E0E0E0, exactly ggml's vec_dot_q6_K_q8_1 second dp4a.
// ---------------------------------------------------------------------------
#define LVL_Q6K_TSZ 210         // bytes per 256-element Q6_K block

__global__ __launch_bounds__(64) void lvl_gemv_q6k_cta64_q8(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const int nb32 = k >> 5;                       // 32-value pieces per row
    const uint8_t * w =
        W + (size_t) row * (size_t) (nb32 >> 3) * (size_t) LVL_Q6K_TSZ;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nb32; qb += (int) blockDim.x) {
        const int b = qb >> 3;                      // 256-element block
        const int p = qb & 7;                       // 32-value piece in it
        const int half = p >> 2;
        const int piece = p & 3;
        const uint8_t * blk = w + (size_t) b * (size_t) LVL_Q6K_TSZ;
        const float d = ling3_fp16_to_fp32(ling3_ld16(blk + 208));
        const uint8_t * qlp =
            blk + (size_t) half * 64u + (size_t) (piece & 1) * 32u;
        const uint8_t * qhp = blk + 128u + (size_t) half * 32u;
        // Two 16-value groups per piece: scales[half*8 + (g&1) + piece*2].
        const int sc0 = (int) (int8_t) ling3_ld8(
            blk + 192u + (size_t) half * 8u + (size_t) (piece * 2));
        const int sc1 = (int) (int8_t) ling3_ld8(
            blk + 193u + (size_t) half * 8u + (size_t) (piece * 2));
        const int8_t * xg = xq + (size_t) qb * 32u;
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh4 = ls1_ld32(qhp + 4 * j);
            const uint32_t ql4 = ls1_ld32(qlp + 4 * j);
            const uint32_t nib0 = (piece >= 2) ? ((ql4 >> 4) & 0x0f0f0f0fu)
                                               : (ql4 & 0x0f0f0f0fu);
            const uint32_t hb0 = (qh4 >> (piece * 2)) & 0x03030303u;
            const int q0 = (int) (nib0 | (hb0 << 4));
            const int x0 = (int) ls1_ld32((const uint8_t *) (xg + 4 * j));
            s0 = (int) __builtin_amdgcn_sudot4(true, q0, true, x0, s0, false);
            s0 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x0,
                                               s0, false);
            const uint32_t qh4b = ls1_ld32(qhp + 16 + 4 * j);
            const uint32_t ql4b = ls1_ld32(qlp + 16 + 4 * j);
            const uint32_t nib1 = (piece >= 2) ? ((ql4b >> 4) & 0x0f0f0f0fu)
                                               : (ql4b & 0x0f0f0f0fu);
            const uint32_t hb1 = (qh4b >> (piece * 2)) & 0x03030303u;
            const int q1 = (int) (nib1 | (hb1 << 4));
            const int x1 = (int) ls1_ld32((const uint8_t *) (xg + 16 + 4 * j));
            s1 = (int) __builtin_amdgcn_sudot4(true, q1, true, x1, s1, false);
            s1 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x1,
                                               s1, false);
        }
        const float dd = d * xd[(size_t) qb];
        s += ((dd * (float) sc0) * (float) s0) +
             ((dd * (float) sc1) * (float) s1);
    }
    const float tot = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = 0.0f + tot;
    }
}

// ---------------------------------------------------------------------------
// SUPERROC_LING3_HEAD_BW: the Q6_K matvec with the same pieces in the same
// order per thread and the same 64-thread reduction, loading differently.
//
// In lvl_gemv_q6k_cta64_q8 the block's three small loads -- d through
// ling3_ld16, the two sub-scales through ling3_ld8 -- read through a volatile
// pointer, and the ISA of that kernel shows what that costs per piece:
// flat_load_u8 (d.lo), s_waitcnt vmcnt(0), flat_load_d16_u8 (d.hi),
// s_waitcnt vmcnt(0), flat_load_i8 (sc0), s_waitcnt vmcnt(0), flat_load_i8
// (sc1), s_waitcnt vmcnt(0), and only then the six 16-byte weight and
// activation loads. Four ordered round trips, the first of them the block's
// DRAM miss, before any of the row's bulk is requested; and the piece loop is
// a runtime-trip loop, so a thread's second piece (threads 0..15 have two)
// starts its round trips only after its first is computed. Nothing writes the
// weights during the call, so the ordering bought nothing. Here the three are
// ordinary loads the compiler batches with the rest, and a thread's two
// pieces (qb and qb + 64) are loaded before either is dotted. The arithmetic
// of a piece is the base kernel's text under the same contract(off): the
// sixteen sudot4 in the same order, then ((dd * sc0) * s0) + ((dd * sc1) * s1)
// added to the thread's sum in the same piece order; ls1_block_sum is the
// base kernel's tree. Only what is loaded how, and when, differs.
// ---------------------------------------------------------------------------
// The base kernel's text with the three small loads as ordinary loads, and
// its float tail written as the backend actually emits it for the base. The
// backend chooses which product of ((dd * sc0) * s0) + ((dd * sc1) * s1) to
// fold into which fma from the expression's context (a re-spelling with the
// same words came out as s + dd * t where the base is fma(dd, t, s)), so the
// tail is pinned to the base's form with explicit fmaf: in the base's ISA the
// piece contributes t = fma(s0, sc0, s1 * sc1) through s = fma(dd, t, s) with
// dd = xd[qb] * d (lvl_gemv_q6k_cta64_q8: v_dual_fmac v7, v6, v11 after
// v_mul v7, v7, v9; v_dual_mul v8, v36, v8; v_fmac v3, v8, v7). The int dot
// is the base's text and exact; ls1_block_sum is the base's tree.
__global__ __launch_bounds__(64) void lvl_gemv_q6k_cta64_q8_bw(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const int nb32 = k >> 5;                       // 32-value pieces per row
    const uint8_t * w =
        W + (size_t) row * (size_t) (nb32 >> 3) * (size_t) LVL_Q6K_TSZ;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nb32; qb += (int) blockDim.x) {
        const int b = qb >> 3;                      // 256-element block
        const int p = qb & 7;                       // 32-value piece in it
        const int half = p >> 2;
        const int piece = p & 3;
        const uint8_t * blk = w + (size_t) b * (size_t) LVL_Q6K_TSZ;
        const uint8_t * qlp =
            blk + (size_t) half * 64u + (size_t) (piece & 1) * 32u;
        const uint8_t * qhp = blk + 128u + (size_t) half * 32u;
        // The block's scale: two bytes as one little-endian half, the value
        // ling3_ld16 assembles; the two sub-scales as plain byte loads.
        const float d = ling3_fp16_to_fp32(
            (uint16_t) ((uint32_t) blk[208] | ((uint32_t) blk[209] << 8)));
        const int sc0 = (int) (int8_t) blk[192u + (size_t) half * 8u + (size_t) (piece * 2)];
        const int sc1 = (int) (int8_t) blk[193u + (size_t) half * 8u + (size_t) (piece * 2)];
        const int8_t * xg = xq + (size_t) qb * 32u;
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh4 = ls1_ld32(qhp + 4 * j);
            const uint32_t ql4 = ls1_ld32(qlp + 4 * j);
            const uint32_t nib0 = (piece >= 2) ? ((ql4 >> 4) & 0x0f0f0f0fu)
                                               : (ql4 & 0x0f0f0f0fu);
            const uint32_t hb0 = (qh4 >> (piece * 2)) & 0x03030303u;
            const int q0 = (int) (nib0 | (hb0 << 4));
            const int x0 = (int) ls1_ld32((const uint8_t *) (xg + 4 * j));
            s0 = (int) __builtin_amdgcn_sudot4(true, q0, true, x0, s0, false);
            s0 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x0,
                                               s0, false);
            const uint32_t qh4b = ls1_ld32(qhp + 16 + 4 * j);
            const uint32_t ql4b = ls1_ld32(qlp + 16 + 4 * j);
            const uint32_t nib1 = (piece >= 2) ? ((ql4b >> 4) & 0x0f0f0f0fu)
                                               : (ql4b & 0x0f0f0f0fu);
            const uint32_t hb1 = (qh4b >> (piece * 2)) & 0x03030303u;
            const int q1 = (int) (nib1 | (hb1 << 4));
            const int x1 = (int) ls1_ld32((const uint8_t *) (xg + 16 + 4 * j));
            s1 = (int) __builtin_amdgcn_sudot4(true, q1, true, x1, s1, false);
            s1 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x1,
                                               s1, false);
        }
        const float dd = d * xd[(size_t) qb];
        const float t = fmaf((float) s0, (float) sc0, (float) s1 * (float) sc1);
        s = fmaf(dd, t, s);
    }
    const float tot = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        y[row] = 0.0f + tot;
    }
}

// SUPERROC_LING3_HEAD_BW: 0 (unset) = the base kernel; 1 = the form above;
// 2 = the form above, and every call is repeated with the base kernel on the
// same activation into a private buffer and the two logits rows compared
// byte for byte on the host (one sync per call; a diagnostic, like the
// norms' verifier). Tallies every 64 calls; the first differing element of
// each of the first eight bad calls. With SUPERROC_LING3_BW_DUMP=<dir> the
// first call's activation and both rows are written there.
namespace {

struct HeadBwCheck {
    float * yb = nullptr;
    float * hy = nullptr;
    float * hb = nullptr;
    int    cap = 0;
    long   calls = 0;
    long   head_calls = 0;
    long   bad = 0;
    long   diff_bytes = 0;
    bool   dumped = false;
};

HeadBwCheck & head_bw_check() {
    static HeadBwCheck s;
    return s;
}

int ls1_env_int(const char * name, int dflt) {
    const char * e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return dflt;
    }
    return atoi(e);
}

int g_head_bw = -1;   // -1 = read the environment on first use

int ls1_head_bw() {
    if (g_head_bw < 0) {
        g_head_bw = ls1_env_int("SUPERROC_LING3_HEAD_BW", 0);
    }
    return g_head_bw;
}

// Write host bytes to <SUPERROC_LING3_BW_DUMP>/<name>.bin; nothing when unset.
void ls1_bw_write(const char * name, const void * host, size_t bytes) {
    const char * dir = getenv("SUPERROC_LING3_BW_DUMP");
    if (dir == nullptr || dir[0] == '\0') return;
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.bin", dir, name);
    FILE * f = fopen(path, "wb");
    if (f == nullptr) return;
    fwrite(host, 1, bytes, f);
    fclose(f);
}

// The same for a device buffer, through a scratch the caller owns.
void ls1_bw_dump(const char * name, const void * dptr, size_t bytes, void ** host) {
    if (*host == nullptr) *host = std::malloc(bytes ? bytes : 1);
    if (*host == nullptr) return;
    if (hipMemcpy(*host, dptr, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    ls1_bw_write(name, *host, bytes);
}

}  // namespace

static int ls1_head_launch(const uint8_t * W, const int8_t * xq, const float * xd,
                           float * y, int k, int n, hipStream_t stream) {
    const int mode = ls1_head_bw();
    if (mode == 0) {
        lvl_gemv_q6k_cta64_q8<<<n, 64, 0, stream>>>(W, xq, xd, y, k, n);
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
        return LING3_OK;
    }
    HeadBwCheck & c = head_bw_check();
    if (mode == 2) {
        // The same kernel serves the attn_q projections (n = 6144) and the
        // LM head (n = 157184): the buffers grow to the largest n seen.
        if (n > c.cap) {
            float * nb = nullptr;
            if (hipMalloc(&nb, (size_t) n * sizeof(float)) != hipSuccess) return LING3_ERR_HIP;
            if (c.yb != nullptr) hipFree(c.yb);
            c.yb = nb;
            float * nh = (float *) std::realloc(c.hy, (size_t) n * sizeof(float));
            float * nhb = (float *) std::realloc(c.hb, (size_t) n * sizeof(float));
            if (nh == nullptr || nhb == nullptr) return LING3_ERR_HIP;
            c.hy = nh; c.hb = nhb;
            c.cap = n;
        }
        lvl_gemv_q6k_cta64_q8<<<n, 64, 0, stream>>>(W, xq, xd, c.yb, k, n);
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    }
    lvl_gemv_q6k_cta64_q8_bw<<<n, 64, 0, stream>>>(W, xq, xd, y, k, n);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if (mode == 2) {
        if (hipDeviceSynchronize() != hipSuccess) return LING3_ERR_HIP;
        ++c.calls;
        const size_t bytes = (size_t) n * sizeof(float);
        if (hipMemcpy(c.hy, y, bytes, hipMemcpyDeviceToHost) != hipSuccess) return LING3_ERR_HIP;
        if (hipMemcpy(c.hb, c.yb, bytes, hipMemcpyDeviceToHost) != hipSuccess) return LING3_ERR_HIP;
        if (n > 100000) ++c.head_calls;
        if (!c.dumped && n > 100000) {   // the LM head's call, not an attn_q projection
            static void * hxq = nullptr, * hxd = nullptr, * hw = nullptr;
            ls1_bw_dump("head-xq", xq, (size_t) k, &hxq);
            ls1_bw_dump("head-xd", xd, (size_t) (k / 32) * sizeof(float), &hxd);
            ls1_bw_dump("head-W-first64k", W, 65536, &hw);
            ls1_bw_write("head-y-base", c.hb, bytes);
            ls1_bw_write("head-y-bw", c.hy, bytes);
            c.dumped = true;
        }
        long first = -1;
        long nb = 0;
        const unsigned char * a = (const unsigned char *) c.hy;
        const unsigned char * b = (const unsigned char *) c.hb;
        for (size_t i = 0; i < bytes; ++i) {
            if (a[i] != b[i]) {
                ++nb;
                if (first < 0) first = (long) (i / 4);
            }
        }
        if (nb != 0) {
            ++c.bad;
            c.diff_bytes += nb;
            if (c.bad <= 8) {
                fprintf(stderr, "ling3 HEAD_BW check call %ld: %ld differing bytes, first float %ld"
                        " (base %a bw %a)\n", c.calls, nb, first,
                        c.hb[first], c.hy[first]);
            }
        }
        if (c.calls % 64 == 0) {
            fprintf(stderr, "ling3 HEAD_BW check: %ld calls (%ld of them the LM head), %ld bad, %ld differing bytes\n",
                    c.calls, c.head_calls, c.bad, c.diff_bytes);
        }
    }
    return LING3_OK;
}

extern "C" int ling3_gemv_q6k(int qtype, const void * W, const float * x, float * y,
                              int k, int n, hipStream_t stream) {
    if (qtype != LING3_Q6_K) {
        return LING3_ERR_TYPE;
    }
    if (W == nullptr || x == nullptr || y == nullptr || n <= 0 || (k & 255) != 0) {
        return LING3_ERR_ARG;
    }
    // The integer dot needs the activation as Q8_1. One tiny quantiser launch
    // per call; the LM head is one call per token and attn_q one per layer.
    const int rc = ling3_quant_q8(x, k, LS1_SLOT_GENERIC, stream);
    if (rc != LING3_OK) {
        return rc;
    }
    const int lrc = ls1_head_launch((const uint8_t *) W, g_qs[LS1_SLOT_GENERIC],
                                    g_ds[LS1_SLOT_GENERIC], y, k, n, stream);
    if (lrc != LING3_OK) return lrc;
    return ls1_chk("gemv q6k q8");
}

// ---------------------------------------------------------------------------
// Matvec against a slot the caller filled. Same kernels as the entry points
// that quantise for themselves (k_gemv_wide_q8_cta64 / k_gemv_wide_q8_gs via
// ling3_gemv_fp4_q8, lvl_gemv_q6k_cta64_q8 here on the slot's pair), so the
// result is what ling3_gemv_q8act / ling3_gemv_q6k produce on the same
// activation: they quantise it into GENERIC with the same k_q8_1_quant the
// caller's slot went through.
// ---------------------------------------------------------------------------
extern "C" int ling3_gemv_fp4_q8(int qtype, const void * W, int slot,
                                 float * y, int k, int n, hipStream_t stream);

extern "C" int ling3_gemv_slot(int qtype, const void * W, int slot, float * y,
                               int k, int n, hipStream_t stream) {
    if (qtype == LING3_Q6_K) {
        if (W == nullptr || y == nullptr || n <= 0 || (k & 255) != 0) return LING3_ERR_ARG;
        if (slot < 0 || slot >= LS1_NSLOT || g_qs[slot] == nullptr || g_cap[slot] < k) {
            return LING3_ERR_ARG;
        }
        const int lrc = ls1_head_launch((const uint8_t *) W, g_qs[slot], g_ds[slot], y, k, n, stream);
        if (lrc != LING3_OK) return lrc;
        return ls1_chk("gemv q6k slot");
    }
    if (!ls1_q8act_type(qtype)) return LING3_ERR_TYPE;
    return ling3_gemv_fp4_q8(qtype, W, slot, y, k, n, stream);
}

// The same shape for the down projection: one warp per output row, the n_used
// slots looped in slot order with a warp reduction and no CTA barrier.
template <bool kFp4Pair>
__global__ void k_moe_down_weighted_rows(int qtype, const uint8_t * down, size_t rb_ff,
                                         const int * ids, const float * weights,
                                         const int8_t * hq, const float * hd,
                                         float * y, int n_used, int n_expert,
                                         int k, int n_ff, int grid_rows, int * rc) {
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = n_ff / 32;
    const int stride = grid_rows * nwarps;
    for (int j = blockIdx.x * nwarps + sub; j < k; j += stride) {
        float acc = 0.f;
        for (int s = 0; s < n_used; ++s) {
            const int id = ids[s];
            const bool ok = (id >= 0 && id < n_expert);
            if (!ok && lane == 0) {
                *rc = LING3_ERR_ARG;
            }
            const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
            const uint8_t * drow = down + base;
            float part = 0.f;
            for (int qb = lane; qb < nb; qb += 32) {
                part += ls1_dot_blk32_q8t<kFp4Pair>(qtype, drow + (size_t) qb * (size_t) ling3_type_size(qtype),
                                            hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                                            hd[(size_t) s * (size_t) nb + (size_t) qb]);
            }
            part = ls1_warp_sum(part);
            if (lane == 0) {
                acc += weights[s] * part;
            }
        }
        if (lane == 0) {
            y[j] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// SUPERROC_LING3_DOWN_BW: the routed down rows, same shape and same
// arithmetic, loaded differently.
//
// The base kernel walks a row's eight slots one after the other, and every
// slot is a chain: ids[s] (a load the ISA waits for at once), the row's
// blocks behind it, then d.lo, s_waitcnt, d.hi, s_waitcnt, m.lo, s_waitcnt,
// m.hi, s_waitcnt -- the fp16 pair through the volatile ling3_ld16 -- then
// the dot, the five-step warp sum and the lane-0 fma before the next slot's
// id is even requested. Eight slots x four ordered round trips per row.
// Here the eight ids and weights are read once into registers, every slot's
// block is loaded D slots ahead of its dot (all eight up front at D = 8),
// d / m are ordinary two-byte loads, and the dot is ls1_dot_q4_{0,1}_blk32_q8's
// text on the loaded words: contract(off), one fmul per product, the add
// last, then the same ls1_warp_sum tree and the same `acc += weights[s] *
// part` in slot order. Lanes >= n_ff/32, which load nothing in the base
// loop, contribute 0 as they did. Q4_0 / Q4_1 and n_used <= 8; anything
// else and the launcher returns 1 for the caller to run the base kernel.
// ---------------------------------------------------------------------------
struct Ls1DownBlk {
    uint32_t q[4];   // the block's sixteen nibble bytes, four words
    uint16_t d, m;   // the fp16 scale and minimum (Q4_0 reads d only)
    int      x8[8];  // the slot's activation block: this lane's 32 codes
    float    xd;
};

__device__ __forceinline__ void ls1_down_blk_load(int qtype, const uint8_t * drow,
                                                  const int8_t * hq_s, const float * hd_s,
                                                  int lane, int nb, Ls1DownBlk & p) {
    const int tsz = ling3_type_size(qtype);
    const bool live = lane < nb;
    const uint8_t * blk = drow + (live ? (size_t) lane * (size_t) tsz : 0);
    const uint8_t * xb = (const uint8_t *) (hq_s + (live ? lane * 32 : 0));
    // Q4_0's nibbles sit at bytes 2..17 (d at 0..1); Q4_1's at 4..19 (d at
    // 0..1, m at 2..3) -- the same offsets ls1_dot_q4_{0,1}_blk32_q8 reads.
    const int qo = (qtype == LING3_Q4_0) ? 2 : 4;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        p.q[l] = (uint32_t) ls1_ld32(blk + qo + 4 * l);
        p.x8[l]     = ls1_ld32(xb + 4 * l);
        p.x8[4 + l] = ls1_ld32(xb + 16 + 4 * l);
    }
    p.d = (uint16_t) ((uint32_t) blk[0] | ((uint32_t) blk[1] << 8));
    p.m = (uint16_t) ((uint32_t) blk[2] | ((uint32_t) blk[3] << 8));
    p.xd = live ? hd_s[lane] : 0.f;
}

// The int part is ls1_dot_q4_{0,1}_blk32_q8's (exact). The float tail is
// written as the backend emits it for the base kernel, not as the source of
// the base spells it: under -ffast-math the base's `d4d8 * sumq + m4s8 * suma`
// (d4d8 = d * xd, m4s8 = m * xd) is emitted as fma(m, suma, d * sumq) * xd
// and its `(d * xd) * (sumq - 8 * suma)` as (xd * sumq') * d
// (k_moe_down_weighted_rows<false>: v_mul v0, v3, v0; v_fmac v0, v2, v1;
// v_mul v0, v0, v43 at the Q4_1 branch, v_mul v0, v43, v0; v_mul v0, v0, v1
// at Q4_0's; both orders confirmed bitwise on the dumped inputs on the host).
// fmaf is opaque to the optimizer, so the Q4_1 tail holds. __fmul_rn is NOT:
// the backend re-associates a three-factor product through it (and folds
// fmaf(a, b, 0.f) back to a * b), so every spelling of `(xd * I) * d` with
// __fmul_rn came out as (d * I) * xd here -- 1,758 of 2,560 rows off by up
// to a few ulp. The first rounding is therefore pinned through a VGPR.
__device__ __forceinline__ float ls1_mul_rn(float a, float b) {
    float t = a * b;
    asm volatile("" : "+v"(t));
    return t;
}

__device__ __forceinline__ float ls1_down_blk_dot(int qtype, const Ls1DownBlk & p) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int * q8 = p.x8;
    int v[8];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int w = (int) p.q[l];
        v[2 * l + 0] = w & 0x0f0f0f0f;
        v[2 * l + 1] = (w >> 4) & 0x0f0f0f0f;
    }
    const int sumq = ls1_dot_nibbles(v, q8);
    const int suma = ls1_sum_codes(q8);
    if (qtype == LING3_Q4_1) {
        const float d = ling3_fp16_to_fp32(p.d);
        const float m = ling3_fp16_to_fp32(p.m);
        const float t = fmaf(m, (float) suma, ls1_mul_rn(d, (float) sumq));
        return ls1_mul_rn(t, p.xd);
    }
    // Q4_0: (xd * I) * d, the base backend's order, each of the two roundings
    // pinned (see ls1_mul_rn).
    const float d = ling3_fp16_to_fp32(p.d);
    const float fi = (float) (sumq - 8 * suma);
    return ls1_mul_rn(ls1_mul_rn(p.xd, fi), d);
}

template <bool kFp4Pair, int D>
__global__ void k_moe_down_weighted_rows_bw(int qtype, const uint8_t * down, size_t rb_ff,
                                            const int * ids, const float * weights,
                                            const int8_t * hq, const float * hd,
                                            float * y, int n_used, int n_expert,
                                            int k, int n_ff, int grid_rows, int * rc) {
    constexpr int NU = 8;
    const int lane = threadIdx.x & 31;
    const int sub = (int) (threadIdx.x >> 5);
    const int nwarps = (int) blockDim.x >> 5;
    const int nb = n_ff / 32;
    const int stride = grid_rows * nwarps;
    for (int j = blockIdx.x * nwarps + sub; j < k; j += stride) {
        // The slots' ids and weights, once, all eight requested together;
        // the status word is written after the loads (a store between them
        // would order them: rc may alias ids as far as the compiler knows).
        int idv[NU];
        float wv[NU];
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            if (s < n_used) {
                idv[s] = ids[s];
                wv[s] = weights[s];
            }
        }
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            if (s < n_used) {
                if (!(idv[s] >= 0 && idv[s] < n_expert) && lane == 0) {
                    *rc = LING3_ERR_ARG;
                }
            }
        }
        float acc = 0.f;
        Ls1DownBlk ring[D + 1];
#pragma unroll
        for (int s = 0; s < D; ++s) {
            if (s < n_used) {
                const size_t base = (idv[s] >= 0 && idv[s] < n_expert)
                                        ? (((size_t) idv[s] * (size_t) k + (size_t) j) * rb_ff) : 0;
                ls1_down_blk_load(qtype, down + base, hq + (size_t) s * (size_t) n_ff,
                                  hd + (size_t) s * (size_t) nb, lane, nb, ring[s]);
            }
        }
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            if (s < n_used) {
                if (s + D < n_used) {
                    const size_t base = (idv[s + D] >= 0 && idv[s + D] < n_expert)
                                            ? (((size_t) idv[s + D] * (size_t) k + (size_t) j) * rb_ff) : 0;
                    ls1_down_blk_load(qtype, down + base, hq + (size_t) (s + D) * (size_t) n_ff,
                                      hd + (size_t) (s + D) * (size_t) nb, lane, nb,
                                      ring[(s + D) % (D + 1)]);
                }
                const Ls1DownBlk & p = ring[s % (D + 1)];
                float part = (lane < nb) ? ls1_down_blk_dot(qtype, p) : 0.f;
                part = ls1_warp_sum(part);
                if (lane == 0) {
                    // The base's `acc += weights[s] * part` is a single fma
                    // in its ISA (v_fmac v37, w, acc): the same one here.
                    acc = fmaf(wv[s], part, acc);
                }
            }
        }
        if (lane == 0) {
            y[j] = acc;
        }
    }
}

namespace {

int g_down_bw = -1;      // -1 = read the environment on first use
int g_down_bw_d = -1;

int ls1_down_bw() {
    if (g_down_bw < 0) {
        g_down_bw = ls1_env_int("SUPERROC_LING3_DOWN_BW", 0);
    }
    return g_down_bw;
}

// The prefetch depth D of the form above (SUPERROC_LING3_DOWN_BW_D: 1, 2, 4 or 8; default 2,
// the measured best: 61.4 -> 52.8 us per call, where depth 8 gave 60.3).
int ls1_down_bw_depth() {
    if (g_down_bw_d < 0) {
        g_down_bw_d = ls1_env_int("SUPERROC_LING3_DOWN_BW_D", 2);
        if (g_down_bw_d != 1 && g_down_bw_d != 2 && g_down_bw_d != 4 && g_down_bw_d != 8) {
            g_down_bw_d = 2;
        }
    }
    return g_down_bw_d;
}

struct DownBwCheck {
    float * yb = nullptr;
    float * hy = nullptr;
    float * hb = nullptr;
    int    cap = 0;
    long   calls = 0;
    long   bad = 0;
    long   diff_bytes = 0;
    bool   dumped = false;
};

DownBwCheck & down_bw_check() {
    static DownBwCheck s;
    return s;
}

}  // namespace

// Launch the bw form of depth `depth` (1, 2, 4, 8); 1 when it does not serve
// this call (type or n_used), so the caller runs the base kernel.
static int ls1_gemv_blocks(int n, int nwarps);

static int ls1_down_bw_launch(int depth, int qtype, const uint8_t * down, size_t rb_ff,
                              const int * ids, const float * weights,
                              const int8_t * hq, const float * hd, float * y,
                              int n_used, int n_expert, int k, int n_ff,
                              int grid_rows, int * rc, hipStream_t stream) {
    if (depth != 1 && depth != 2 && depth != 4 && depth != 8) return 1;
    if (n_used > 8 || (qtype != LING3_Q4_0 && qtype != LING3_Q4_1)) return 1;
    if (ls1_is_fp4(qtype)) return 1;
    const int nwarps = 8;
    const int block = nwarps * 32;
    const unsigned grid = (unsigned) ls1_gemv_blocks(k, nwarps);
    switch (depth) {
        case 1: k_moe_down_weighted_rows_bw<false, 1><<<grid, block, 0, stream>>>(
                    qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc); break;
        case 2: k_moe_down_weighted_rows_bw<false, 2><<<grid, block, 0, stream>>>(
                    qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc); break;
        case 4: k_moe_down_weighted_rows_bw<false, 4><<<grid, block, 0, stream>>>(
                    qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc); break;
        default: k_moe_down_weighted_rows_bw<false, 8><<<grid, block, 0, stream>>>(
                    qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc); break;
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return LING3_OK;
}

// The down launch of ling3_expert_ffn_dev2_x with SUPERROC_LING3_DOWN_BW:
// 0 = the base kernel; 1 = the bw form (depth SUPERROC_LING3_DOWN_BW_D, 8);
// 2 = the bw form, every call repeated with the base kernel on the same
// inputs into a private buffer and compared byte for byte (the head's
// verifier's shape). `check` is the in-model verifier's enable so the forms
// test can run the plain form under mode 2.
static int ls1_down_launch(int qtype, const uint8_t * down, size_t rb_ff,
                           const int * ids, const float * weights,
                           const int8_t * hq, const float * hd, float * y,
                           int n_used, int n_expert, int k, int n_ff,
                           int grid_rows, int * rc, hipStream_t stream) {
    const int mode = ls1_down_bw();
    const bool fp4 = ls1_is_fp4(qtype) != 0;
    if (mode == 0) {
        if (fp4) {
            k_moe_down_weighted_rows<true><<<ls1_gemv_blocks(k, 8), 256, 0, stream>>>(
                qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc);
        } else {
            k_moe_down_weighted_rows<false><<<ls1_gemv_blocks(k, 8), 256, 0, stream>>>(
                qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
        return LING3_OK;
    }
    DownBwCheck & c = down_bw_check();
    const size_t bytes = (size_t) k * sizeof(float);
    if (mode == 2) {
        if (c.cap != k) {
            if (c.yb != nullptr) return LING3_ERR_ARG;
            if (hipMalloc(&c.yb, bytes) != hipSuccess) return LING3_ERR_HIP;
            c.hy = (float *) std::malloc(bytes);
            c.hb = (float *) std::malloc(bytes);
            if (c.hy == nullptr || c.hb == nullptr) return LING3_ERR_HIP;
            c.cap = k;
        }
        if (fp4) {
            k_moe_down_weighted_rows<true><<<ls1_gemv_blocks(k, 8), 256, 0, stream>>>(
                qtype, down, rb_ff, ids, weights, hq, hd, c.yb, n_used, n_expert, k, n_ff, grid_rows, rc);
        } else {
            k_moe_down_weighted_rows<false><<<ls1_gemv_blocks(k, 8), 256, 0, stream>>>(
                qtype, down, rb_ff, ids, weights, hq, hd, c.yb, n_used, n_expert, k, n_ff, grid_rows, rc);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    }
    const int lrc = ls1_down_bw_launch(ls1_down_bw_depth(), qtype, down, rb_ff, ids, weights,
                                       hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc, stream);
    if (lrc == 1) {
        // Not served by the bw form: the base kernel, and nothing to compare.
        if (fp4) {
            k_moe_down_weighted_rows<true><<<ls1_gemv_blocks(k, 8), 256, 0, stream>>>(
                qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc);
        } else {
            k_moe_down_weighted_rows<false><<<ls1_gemv_blocks(k, 8), 256, 0, stream>>>(
                qtype, down, rb_ff, ids, weights, hq, hd, y, n_used, n_expert, k, n_ff, grid_rows, rc);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
        return LING3_OK;
    }
    if (lrc != LING3_OK) return lrc;
    if (mode == 2) {
        if (hipDeviceSynchronize() != hipSuccess) return LING3_ERR_HIP;
        ++c.calls;
        if (hipMemcpy(c.hy, y, bytes, hipMemcpyDeviceToHost) != hipSuccess) return LING3_ERR_HIP;
        if (hipMemcpy(c.hb, c.yb, bytes, hipMemcpyDeviceToHost) != hipSuccess) return LING3_ERR_HIP;
        if (!c.dumped) {
            static void * hq8 = nullptr, * hdd = nullptr, * hids = nullptr, * hww = nullptr;
            ls1_bw_dump("down-hq", hq, (size_t) n_used * (size_t) n_ff, &hq8);
            ls1_bw_dump("down-hd", hd, (size_t) n_used * (size_t) (n_ff / 32) * sizeof(float), &hdd);
            ls1_bw_dump("down-ids", ids, (size_t) n_used * sizeof(int), &hids);
            ls1_bw_dump("down-weights", weights, (size_t) n_used * sizeof(float), &hww);
            ls1_bw_write("down-y-base", c.hb, bytes);
            ls1_bw_write("down-y-bw", c.hy, bytes);
            c.dumped = true;
        }
        long first = -1;
        long nb = 0;
        const unsigned char * a = (const unsigned char *) c.hy;
        const unsigned char * b = (const unsigned char *) c.hb;
        for (size_t i = 0; i < bytes; ++i) {
            if (a[i] != b[i]) {
                ++nb;
                if (first < 0) first = (long) (i / 4);
            }
        }
        if (nb != 0) {
            ++c.bad;
            c.diff_bytes += nb;
            if (c.bad <= 8) {
                fprintf(stderr, "ling3 DOWN_BW check call %ld: %ld differing bytes, first float %ld"
                        " (base %a bw %a)\n", c.calls, nb, first, c.hb[first], c.hy[first]);
            }
        }
        if (c.calls % 64 == 0) {
            fprintf(stderr, "ling3 DOWN_BW check: %ld calls, %ld bad, %ld differing bytes\n",
                    c.calls, c.bad, c.diff_bytes);
        }
    }
    return LING3_OK;
}

// The forms test's and the verifier's entry: form 0 = the base kernel, 1..4 =
// the bw form of depth 1 / 2 / 4 / 8. Same arguments as the kernel; `hq` /
// `hd` are a filled Q8_1 slot's pair (LING3_SLOT_MOE_H). No check here.
extern "C" int ling3_bw_down_rows(int form, int qtype, const void * down, size_t rb_ff,
                                  const int * ids, const float * weights,
                                  const int8_t * hq, const float * hd, float * y,
                                  int n_used, int n_expert, int k, int n_ff, int * rc,
                                  hipStream_t stream) {
    if (!down || !ids || !weights || !hq || !hd || !y || !rc) return LING3_ERR_ARG;
    if (form == 0) {
        return ls1_down_launch(qtype, (const uint8_t *) down, rb_ff, ids, weights, hq, hd, y,
                               n_used, n_expert, k, n_ff, 1 << 20, rc, stream);
    }
    const int depth = (form == 1) ? 1 : (form == 2) ? 2 : (form == 3) ? 4 : 8;
    const int lrc = ls1_down_bw_launch(depth, qtype, (const uint8_t *) down, rb_ff, ids, weights,
                                       hq, hd, y, n_used, n_expert, k, n_ff, 1 << 20, rc, stream);
    return lrc;
}

// The forms test picks the two switches for one process: head mode, down
// mode and the down depth, as the environment would set them (0 = off).
extern "C" void ling3_bw_test_pick_u(int head_mode, int down_mode, int down_depth, int head_unroll) {
    (void) head_unroll;
    g_head_bw = head_mode;
    g_down_bw = down_mode;
    g_down_bw_d = (down_depth == 1 || down_depth == 2 || down_depth == 4 || down_depth == 8)
                      ? down_depth : 8;
}

extern "C" void ling3_bw_test_pick(int head_mode, int down_mode, int down_depth) {
    ling3_bw_test_pick_u(head_mode, down_mode, down_depth, 0);
}

// The LM head: n = 157184, so one CTA per row would be 157k CTAs of 64 threads
// for a 1360-byte job each and the scheduling cost would dominate. A fixed grid
// loops over rows, the way k_gemv_wide_gs does.
template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_gs(int qtype, const uint8_t * W, size_t row_bytes,
                                  const int8_t * xq, const float * xd,
                                  float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    for (int row = (int) blockIdx.x; row < n; row += (int) gridDim.x) {
        const uint8_t * w = W + (size_t) row * row_bytes;
        float s = 0.f;
        for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
            s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                      xq + (size_t) qb * 32, xd[qb]);
        }
        // ls1_block_sum's own barriers handle red's reuse between rows.
        s = ls1_block_sum(s, red);
        if (threadIdx.x == 0) {
            y[row] = s;
        }
    }
}

// Below this many output rows a CTA per row still beats a grid-strided loop;
// above it there is already plenty of parallelism. Same cut as ling3_gemv.
#define LS1_GEMV_WIDE_MAX 8192
#define LS1_GEMV_GS_BLOCKS 2048

// Matvec against an activation the caller already quantised into `slot`.
// ---------------------------------------------------------------------------
// PHASE6 selection. Variant 0 is the phase-1 CTA-per-row kernel, unchanged; variant 1
// is the warp-per-row kernel. LING3_GEMV_VARIANT picks it and DEFAULTS TO 0, so a
// build with no environment set behaves exactly as it did before this phase. The
// unit test runs both and requires them to agree bit-for-bit.
// ---------------------------------------------------------------------------
// The flag is SPLIT, because its two halves are not the same claim.
//
//   LING3_GEMV_DOWN  (default ON)  -- the warp-per-row grouped expert FFN. MEASURED
//       bit-identical: max_rel_diff 0, 0 differing of 2560, in all three
//       configurations. There is no numerical risk in it.
//
//   LING3_GEMV_GEMV  (default OFF) -- the warp-per-row plain matvec. It regroups a
//       row's float additions (float addition is not associative), so ~60 % of
//       output elements differ in their low bits and the greedy text diverges
//       from the earlier kernel at character 194. Its error against the CPU
//       integer reference is the same ~1e-6 band as the kernel it replaces,
//       and the perplexity gates pass (step 6.1014 vs
//       batched 6.1037 on positions 4096-8191; 4096-token step 9.2905 vs batched
//       9.3094) -- but end to end it bought 0.1 % (37.90/37.95 tok/s against 37.89/37.87
//       with it off), which does not pay for changing greedy output.
static int ls1_env_on(const char * name, int dflt) {
    const char * e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return dflt;
    }
    return (e[0] == '1') ? 1 : 0;
}
static int ls1_variant_down() {
    static int v = -1;
    if (v < 0) {
        v = ls1_env_on("LING3_GEMV_DOWN", 1);
        if (!v && ls1_env_on("LING3_GEMV_VARIANT", 0)) {
            v = 1;   // the old single switch still turns both on
        }
    }
    return v;
}
static int ls1_variant_gemv() {
    static int v = -1;
    if (v < 0) {
        v = ls1_env_on("LING3_GEMV_GEMV", 0);
        if (v == 0 && ls1_env_on("LING3_GEMV_VARIANT", 0)) {
            v = 1;   // the old single switch still turns both on
        }
    }
    return v;
}

static int ls1_gemv_blocks(int n, int nwarps) {
    if (nwarps <= 0) return 1;
    const int want = (n + nwarps - 1) / nwarps;
    return want < 1 ? 1 : want;
}

// Variant 1 of the plain matvec, called directly so the test can time it against
// the CTA-per-row form at the same shapes. slot must already hold the Q8_1 vector.
extern "C" int ling3_gemv_fp4_q8_rows(int qtype, const void * W, int slot, float * y,
                                      int k, int n, int block, hipStream_t stream) {
    const size_t rb = ling3_row_bytes(qtype, k);
    if (!W || !y || rb == 0 || n <= 0 || (k % 32) != 0 || block < 32) return LING3_ERR_ARG;
    if (slot < 0 || slot >= LS1_NSLOT || g_qs[slot] == nullptr || g_cap[slot] < k) return LING3_ERR_ARG;
    const int nwarps = block >> 5;
    if (ls1_is_fp4(qtype)) {
        k_gemv_wide_q8_rows<true><<<ls1_gemv_blocks(n, nwarps), block, 0, stream>>>(
            qtype, (const uint8_t *) W, rb, g_qs[slot], g_ds[slot], y, k, n, 1 << 20);
    } else {
        k_gemv_wide_q8_rows<false><<<ls1_gemv_blocks(n, nwarps), block, 0, stream>>>(
            qtype, (const uint8_t *) W, rb, g_qs[slot], g_ds[slot], y, k, n, 1 << 20);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("gemv rows");
}

// Quantise into an explicitly named slot, for the call sites
// that run several matvecs against ONE activation. ling3_gemv_fp4 still quantises for
// itself; this is the opt-in that lets a caller pay once.
extern "C" int ling3_act_prepare(const float * x, int k, int slot, hipStream_t stream) {
    return ling3_quant_q8(x, k, slot, stream);
}

// SUPERROC_LING3_DENSE_BW: 0 (unset) = today's CTA-per-row kernels; 1 = the
// _bw forms (ordinary scale loads); 2 = the _bw forms, and every CTA-per-row
// call is repeated with the base kernel on the same activation into a
// private buffer and the two rows compared byte for byte on the host (one
// sync per call, a diagnostic). Tallies every 64 calls; the first differing
// element of each of the first eight bad calls. With
// SUPERROC_LING3_BW_DUMP=<dir> the first call's weight, activation and both
// rows are written there. The grid-strided (n > LS1_GEMV_WIDE_MAX) and the
// warp-per-row variant paths keep their kernels in every mode.
namespace {

struct DenseBwCheck {
    float * yb = nullptr;
    float * hy = nullptr;
    float * hb = nullptr;
    int    cap = 0;
    long   calls = 0;
    long   bad = 0;
    long   diff_bytes = 0;
    bool   dumped = false;
};

DenseBwCheck & dense_bw_check() {
    static DenseBwCheck s;
    return s;
}

int g_dense_bw = -1;   // -1 = read the environment on first use
int g_dense_bw_test = -1; // test override: ling3_dense_fuse_test_pick sets it (>= 0
                          // wins over the environment; the forms test is the
                          // only caller)

int ls1_dense_bw() {
    if (g_dense_bw_test >= 0) return g_dense_bw_test;
    if (g_dense_bw < 0) {
        g_dense_bw = ls1_env_int("SUPERROC_LING3_DENSE_BW", 0);
    }
    return g_dense_bw;
}

// Mode-2 compare of one call: y holds the _bw row, yb the base row.
void ls1_dense_bw_cmp(DenseBwCheck & c, float * y, int n, hipStream_t stream) {
    if (hipDeviceSynchronize() != hipSuccess) return;
    ++c.calls;
    const size_t bytes = (size_t) n * sizeof(float);
    if (hipMemcpy(c.hy, y, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    if (hipMemcpy(c.hb, c.yb, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    long first = -1;
    long nb = 0;
    const unsigned char * a = (const unsigned char *) c.hy;
    const unsigned char * b = (const unsigned char *) c.hb;
    for (size_t i = 0; i < bytes; ++i) {
        if (a[i] != b[i]) {
            ++nb;
            if (first < 0) first = (long) (i / 4);
        }
    }
    if (nb != 0) {
        ++c.bad;
        c.diff_bytes += nb;
        if (c.bad <= 8) {
            fprintf(stderr, "ling3 DENSE_BW check call %ld: %ld differing bytes, first float %ld"
                    " (base %a bw %a)\n", c.calls, nb, first,
                    c.hb[first], c.hy[first]);
        }
    }
    if (c.calls % 64 == 0) {
        fprintf(stderr, "ling3 DENSE_BW check: %ld calls, %ld bad, %ld differing bytes\n",
                c.calls, c.bad, c.diff_bytes);
    }
    (void) stream;
}

void ls1_dense_bw_grow(DenseBwCheck & c, int n) {
    if (n <= c.cap) return;
    float * nb = nullptr;
    if (hipMalloc(&nb, (size_t) n * sizeof(float)) != hipSuccess) return;
    if (c.yb != nullptr) hipFree(c.yb);
    c.yb = nb;
    float * nh = (float *) std::realloc(c.hy, (size_t) n * sizeof(float));
    float * nhb = (float *) std::realloc(c.hb, (size_t) n * sizeof(float));
    if (nh == nullptr || nhb == nullptr) return;
    c.hy = nh; c.hb = nhb;
    c.cap = n;
}

}  // namespace

extern "C" int ling3_gemv_fp4_q8(int qtype, const void * W, int slot,
                                 float * y, int k, int n, hipStream_t stream) {
    size_t rb = ling3_row_bytes(qtype, k);
    if (W == nullptr || y == nullptr || rb == 0 || n <= 0 || (k % 32) != 0 ||
        slot < 0 || slot >= LS1_NSLOT || g_qs[slot] == nullptr || g_cap[slot] < k) {
        return LING3_ERR_ARG;
    }
    const int8_t * qs = g_qs[slot];
    const float * ds = g_ds[slot];
    const bool fp4 = ls1_is_fp4(qtype) != 0;
    if (ls1_variant_gemv() && n <= LS1_GEMV_WIDE_MAX) {
        if (fp4) {
            k_gemv_wide_q8_rows<true><<<ls1_gemv_blocks(n, 8), 256, 0, stream>>>(
                qtype, (const uint8_t *) W, rb, qs, ds, y, k, n, 1 << 20);
        } else {
            k_gemv_wide_q8_rows<false><<<ls1_gemv_blocks(n, 8), 256, 0, stream>>>(
                qtype, (const uint8_t *) W, rb, qs, ds, y, k, n, 1 << 20);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
        return ls1_chk("gemv rows sel");
    }
    if (n <= LS1_GEMV_WIDE_MAX) {
        const int bw = ls1_dense_bw();
        if (bw == 2) {
            DenseBwCheck & c = dense_bw_check();
            ls1_dense_bw_grow(c, n);
            if (fp4) {
                k_gemv_wide_q8_cta64<true><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, c.yb, k, n);
            } else {
                k_gemv_wide_q8_cta64<false><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, c.yb, k, n);
            }
            if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
            if (fp4) {
                k_gemv_wide_q8_cta64_bw<true><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            } else {
                k_gemv_wide_q8_cta64_bw<false><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            }
            if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
            ls1_dense_bw_cmp(c, y, n, stream);
            if (!c.dumped && getenv("SUPERROC_LING3_BW_DUMP") != nullptr) {
                static void * hw = nullptr, * hxq = nullptr, * hxd = nullptr;
                ls1_bw_dump("dense-W", W, (size_t) n * rb, &hw);
                ls1_bw_dump("dense-xq", qs, (size_t) k, &hxq);
                ls1_bw_dump("dense-xd", ds, (size_t) (k / 32) * sizeof(float), &hxd);
                ls1_bw_write("dense-y-base", c.hb, (size_t) n * sizeof(float));
                ls1_bw_write("dense-y-bw", c.hy, (size_t) n * sizeof(float));
                c.dumped = true;
            }
            return ls1_chk("gemv q8 bwchk");
        }
        if (bw == 1) {
            if (fp4) {
                k_gemv_wide_q8_cta64_bw<true><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            } else {
                k_gemv_wide_q8_cta64_bw<false><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            }
            if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
            return ls1_chk("gemv q8 bw");
        }
        if (fp4) {
            k_gemv_wide_q8_cta64<true><<<n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
        } else {
            k_gemv_wide_q8_cta64<false><<<n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    } else {
        const int blocks = n < LS1_GEMV_GS_BLOCKS ? n : LS1_GEMV_GS_BLOCKS;
        if (fp4) {
            k_gemv_wide_q8_gs<true><<<blocks, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
        } else {
            k_gemv_wide_q8_gs<false><<<blocks, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    }
    return ls1_chk("gemv q8");
}

// Matvec whose STORE is y[row] = 0.0f + s, so a down projection can
// write the caller's output directly and take the place of
//     hipMemset(y, 0, ...) ; <gemv -> p> ; k_axpy(1.0f, p, y)
// with no second launch and no scratch. `slot` must already hold the Q8_1 vector,
// exactly like ling3_gemv_fp4_q8; the accumulation is the same kernel body.
// Decode only: n <= LS1_GEMV_WIDE_MAX (a down projection has n = hidden = 2560; the
// LM head is the only n > 8192 matvec and it is not a down projection).
extern "C" int ling3_gemv_fp4_q8_zp(int qtype, const void * W, int slot,
                                    float * y, int k, int n, hipStream_t stream) {
    size_t rb = ling3_row_bytes(qtype, k);
    if (W == nullptr || y == nullptr || rb == 0 || n <= 0 || (k % 32) != 0 ||
        slot < 0 || slot >= LS1_NSLOT || g_qs[slot] == nullptr || g_cap[slot] < k) {
        return LING3_ERR_ARG;
    }
    const int8_t * qs = g_qs[slot];
    const float * ds = g_ds[slot];
    const bool fp4 = ls1_is_fp4(qtype) != 0;
    if (ls1_variant_gemv() && n <= LS1_GEMV_WIDE_MAX) {
        if (fp4) {
            k_gemv_wide_q8_rows_zp<true><<<ls1_gemv_blocks(n, 8), 256, 0, stream>>>(
                qtype, (const uint8_t *) W, rb, qs, ds, y, k, n, 1 << 20);
        } else {
            k_gemv_wide_q8_rows_zp<false><<<ls1_gemv_blocks(n, 8), 256, 0, stream>>>(
                qtype, (const uint8_t *) W, rb, qs, ds, y, k, n, 1 << 20);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
        return ls1_chk("gemv rows zp");
    }
    if (n > LS1_GEMV_WIDE_MAX) {
        return LING3_ERR_ARG;
    }
    {
        const int bw = ls1_dense_bw();
        if (bw == 2) {
            DenseBwCheck & c = dense_bw_check();
            ls1_dense_bw_grow(c, n);
            if (fp4) {
                k_gemv_wide_q8_cta64_zp<true><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, c.yb, k, n);
            } else {
                k_gemv_wide_q8_cta64_zp<false><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, c.yb, k, n);
            }
            if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
            if (fp4) {
                k_gemv_wide_q8_cta64_zp_bw<true><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            } else {
                k_gemv_wide_q8_cta64_zp_bw<false><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            }
            if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
            ls1_dense_bw_cmp(c, y, n, stream);
            if (!c.dumped && getenv("SUPERROC_LING3_BW_DUMP") != nullptr) {
                static void * hw = nullptr, * hxq = nullptr, * hxd = nullptr;
                ls1_bw_dump("dense-zp-W", W, (size_t) n * rb, &hw);
                ls1_bw_dump("dense-zp-xq", qs, (size_t) k, &hxq);
                ls1_bw_dump("dense-zp-xd", ds, (size_t) (k / 32) * sizeof(float), &hxd);
                ls1_bw_write("dense-zp-y-base", c.hb, (size_t) n * sizeof(float));
                ls1_bw_write("dense-zp-y-bw", c.hy, (size_t) n * sizeof(float));
                c.dumped = true;
            }
            return ls1_chk("gemv q8 zp bwchk");
        }
        if (bw == 1) {
            if (fp4) {
                k_gemv_wide_q8_cta64_zp_bw<true><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            } else {
                k_gemv_wide_q8_cta64_zp_bw<false><<<n, 64, 0, stream>>>(
                    qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
            }
            if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
            return ls1_chk("gemv q8 zp bw");
        }
    }
    if (fp4) {
        k_gemv_wide_q8_cta64_zp<true><<<n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
    } else {
        k_gemv_wide_q8_cta64_zp<false><<<n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, qs, ds, y, k, n);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("gemv q8 zp");
}

// Matvec that quantises the activation itself. One extra tiny kernel per call;
// the caller gets the right answer with no cooperation.
//
// The name predates the plain quants: it carries every ls1_q8act_type (the
// ROCmFP4 pair and Q4_0 / Q4_1 / Q5_0 / Q8_0), and ling3_gemv_q8act below is the
// type-neutral spelling. ling3_row_bytes refuses anything else, so an unknown
// type still returns LING3_ERR_ARG before any launch.
extern "C" int ling3_gemv_q8act(int qtype, const void * W, const float * x,
                                float * y, int k, int n, hipStream_t stream) {
    if (!ls1_q8act_type(qtype)) return LING3_ERR_TYPE;
    const int rc = ling3_quant_q8(x, k, LS1_SLOT_GENERIC, stream);
    if (rc != LING3_OK) {
        return rc;
    }
    return ling3_gemv_fp4_q8(qtype, W, LS1_SLOT_GENERIC, y, k, n, stream);
}

// The historical name, same function.
extern "C" int ling3_gemv_fp4(int qtype, const void * W, const float * x,
                              float * y, int k, int n, hipStream_t stream) {
    return ling3_gemv_q8act(qtype, W, x, y, k, n, stream);
}

// Copy a slot's quantised activation back to the host. Test-only: it exists so
// tools/ling3_gemv_q8_test.cpp can tell a wrong quantisation from a wrong dot
// without having to guess which one it is looking at.
extern "C" int ling3_q8_peek(int slot, int8_t * qs_out, float * ds_out, int k) {
    if (slot < 0 || slot >= LS1_NSLOT || k <= 0 || g_qs[slot] == nullptr ||
        g_cap[slot] < k) {
        return LING3_ERR_ARG;
    }
    hipError_t e = hipMemcpy(qs_out, g_qs[slot], (size_t) k, hipMemcpyDeviceToHost);
    if (e != hipSuccess) return LING3_ERR_HIP;
    e = hipMemcpy(ds_out, g_ds[slot], (size_t) (k / 32) * sizeof(float), hipMemcpyDeviceToHost);
    return e == hipSuccess ? LING3_OK : LING3_ERR_HIP;
}

// ---------------------------------------------------------------------------
// Exhaustively check that the perm codebook above really is
// ling3_rocmfp4_code, for all 65536 four-nibble words. Returns the number of
// byte lanes that disagree; 0 means the table is a faithful transcription. This
// is the one piece of the integer path that cannot be checked by comparing
// against a float reference, because a wrong code permutes the products instead
// of scaling them, and a float reference would just look like quantisation noise.
// (It is also the check that caught a 2x error in an earlier revision of this
// file, which a float comparison would have read as ordinary quantisation noise.)
// ---------------------------------------------------------------------------
__global__ void k_cb_selftest(int * bad) {
    const int w = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= 65536) {
        return;
    }
    const int2 v = ls1_fp4_codebook16(w);
    const int8_t * o = (const int8_t *) &v;
    const uint8_t * qb = (const uint8_t *) &w;
    int local = 0;
    for (int i = 0; i < 4; ++i) {
        // lane i of .x is the LOW nibble of byte i, which is element i of the block;
        // lane i of .y is the HIGH nibble of byte i, which is element 16 + i.
        if ((int) o[i] != ling3_rocmfp4_code(qb[i] & 0x0fu)) local++;
        if ((int) o[4 + i] != ling3_rocmfp4_code(qb[i] >> 4)) local++;
    }
    if (local != 0) {
        atomicAdd(bad, local);
    }
}

extern "C" int ling3_gemv_q8_codebook_check(void) {
    int * d_bad = nullptr;
    if (hipMalloc(&d_bad, sizeof(int)) != hipSuccess) {
        return -1;
    }
    hipMemset(d_bad, 0, sizeof(int));
    k_cb_selftest<<<65536 / 256, 256, 0, (hipStream_t) nullptr>>>(d_bad);
    if (::superroc::hip_check::LaunchFailed()) return -1;
    int bad = -1;
    if (hipDeviceSynchronize() != hipSuccess || hipMemcpy(&bad, d_bad, sizeof(int),
                                                         hipMemcpyDeviceToHost) != hipSuccess) {
        bad = -1;
    }
    hipFree(d_bad);
    return bad;
}
// ---------------------------------------------------------------------------
// Grouped, device-routed expert FFN.
//
// The per-expert host loop this replaces did, per MoE layer, two blocking D2H copies of
// the router's 8 ids and 8 weights -- 40 GPU syncs per token -- and then roughly 56 kernel
// launches, ~2,240 of them per token across the 40 MoE layers, each a full round trip
// through the scheduler for about 1.3 MB of work.
//
// This is three launches per layer and zero syncs:
//
//   1. k_moe_gate_up_swiglu -- one CTA per (selected expert slot, output row). The CTA
//      reads its slot's id from DEVICE memory, dots the gate row and the up row against
//      the ONE quantisation of the FFN input, and fuses SwiGLU into its epilogue.
//   2. k_q8_1_quant over hs -- the down projection needs Q8_1, and a 32-value group's
//      scale spans 32 different CTAs of step 1, so it cannot be formed there.
//   3. k_moe_down_weighted -- one CTA per output row, looping the n_used slots IN SLOT
//      ORDER and accumulating in a register: the weighted sum is in a fixed order every
//      run, with no float atomics and no dependence on scheduling.
//
// One quantisation of the FFN input serves every expert and the weight bytes read are
// unchanged: 8 experts x (2 x 768 x 2560 + 2560 x 768) values per layer, the same 25 MB,
// now in three launches instead of ~56.
// ---------------------------------------------------------------------------
template <bool kFp4Pair>
__global__ void k_moe_gate_up_swiglu(int qtype, const uint8_t * gate, const uint8_t * up,
                                     size_t rb_k, const int * ids,
                                     const int8_t * xq, const float * xd,
                                     float * hs, float limit,
                                     int n_ff, int n_expert, int k, int * rc) {
    // One flat grid over (slot, row) rather than a 2D one, so the slot stays in the same
    // expression as the row. The division is once per CTA on ~6k CTAs.
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;                  // which selected expert
    const int j = r - s * n_ff;              // output row inside that expert
    __shared__ float red[32];

    // Every thread reads the same ids[s], so `ok` is uniform across the CTA and every
    // thread reaches both barriers inside ls1_block_sum. A bad id still dots a real (if
    // meaningless) row rather than returning, because a divergent return around a
    // __syncthreads is a hang, and the status is reported through *rc instead.
    const int id = ids[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;

    const float g = ls1_block_sum(ls1_dot_row_q8<kFp4Pair>(qtype, gate + base, xq, xd, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8<kFp4Pair>(qtype, up + base, xq, xd, k), red);
    if (threadIdx.x == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = ling3_swiglu_elem(g, u, limit);
    }
}

// ---------------------------------------------------------------------------
// SUPERROC_LING3_GATEUP_FUSE: the routed gate/up/GLU and the shared expert's
// gate/up/GLU in ONE launch per layer (the reference's fused mul_mat_vec_q
// with its shared-expert block, ggml/src/ggml-cuda/mmvq.cu:706/:733 at
// b80ec40: one grid, the shared rows in the last grid-y block).
//
// First n_ff * n_used CTAs: k_moe_gate_up_swiglu's body verbatim (same
// slot/row split, same dots, same block_sum, same swiglu). Last n_ffs CTAs:
// the shared expert's gate row and up row dotted like k_gemv_wide_q8_cta64's
// body (same pieces, same order, same block_sum) with the swiglu folded in
// its epilogue the way k_gemv_wide_q8_cta64_sw does -- each output element
// computed with today's add order. The fusion removes launches and
// re-reads, not arithmetic: the shared gate's dots read the same FFN_X slot
// the separate launches read. Reached only when the shared rows fit the same
// grid (n_ffs rows of 64 threads next to the routed rows).
// ---------------------------------------------------------------------------
template <bool kFp4Pair, bool kFp4Shared>
__global__ void k_moe_gate_up_swiglu_fused(
        int qtype, const uint8_t * gate, const uint8_t * up, size_t rb_k,
        const int * ids, const int8_t * xq, const float * xd,
        float * hs, float limit, int n_ff, int n_expert, int k, int n_used, int * rc,
        int sqtype, const uint8_t * sgate, const uint8_t * sup, size_t srb_k,
        float * shs, float slimit, int n_ffs) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int r = (int) blockIdx.x;
    __shared__ float red[32];
    if (r < n_ff * n_used) {
        const int s = r / n_ff;                  // which selected expert
        const int j = r - s * n_ff;              // output row inside that expert
        const int id = ids[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && threadIdx.x == 0) {
            *rc = LING3_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
        const float g = ls1_block_sum(ls1_dot_row_q8<kFp4Pair>(qtype, gate + base, xq, xd, k), red);
        const float u = ls1_block_sum(ls1_dot_row_q8<kFp4Pair>(qtype, up + base, xq, xd, k), red);
        if (threadIdx.x == 0) {
            hs[(size_t) s * (size_t) n_ff + (size_t) j] = ling3_swiglu_elem(g, u, limit);
        }
        return;
    }
    const int j = r - n_ff * n_used;             // shared row
    if (j >= n_ffs) {
        return;
    }
    const uint8_t * gw = sgate + (size_t) j * srb_k;
    const uint8_t * uw = sup + (size_t) j * srb_k;
    const int tsz = ling3_type_size(sqtype);
    const int nblk = k / 32;
    float g = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        g += ls1_dot_blk32_q8t<kFp4Shared>(sqtype, gw + (size_t) qb * (size_t) tsz,
                                           xq + (size_t) qb * 32, xd[qb]);
    }
    g = ls1_block_sum(g, red);
    float u = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        u += ls1_dot_blk32_q8t<kFp4Shared>(sqtype, uw + (size_t) qb * (size_t) tsz,
                                           xq + (size_t) qb * 32, xd[qb]);
    }
    u = ls1_block_sum(u, red);
    if (threadIdx.x == 0) {
        shs[j] = ling3_swiglu_elem(g, u, slimit);
    }
}

template <bool kFp4Pair>
__global__ void k_moe_down_weighted(int qtype, const uint8_t * down, size_t rb_ff,
                                    const int * ids, const float * weights,
                                    const int8_t * hq, const float * hd,
                                    float * y, int n_used, int n_expert,
                                    int k, int n_ff, int * rc) {
    const int j = (int) blockIdx.x;          // output row of the down projection
    __shared__ float red[32];
    float acc = 0.f;
    // Fixed slot order: this is what makes the sum deterministic. Do NOT reorder this loop
    // and do NOT replace acc with an atomicAdd -- both silently make the result depend on
    // which CTA wins, which is the property this path exists to have.
    for (int s = 0; s < n_used; ++s) {
        const int id = ids[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && threadIdx.x == 0) {
            *rc = LING3_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
        const float part = ls1_block_sum(ls1_dot_row_q8<kFp4Pair>(qtype, down + base,
                                                         hq + (size_t) s * (size_t) n_ff,
                                                         hd + (size_t) s * (size_t) (n_ff / 32),
                                                         n_ff),
                                          red);
        if (threadIdx.x == 0) {
            acc += weights[s] * part;
        }
    }
    if (threadIdx.x == 0) {
        y[j] = acc;
    }
}

// Scratch for hs / its Q8_1 form, and the status word. n_used * n_ff floats is 24 KiB at
// Ling's sizes.
static float * ls1_moe_hs = nullptr;
static int ls1_moe_hs_cap = 0;
static int * ls1_moe_rc = nullptr;
// The router's own status word, registered by ling3_route (which cannot free it -- it owns
// the allocation) so that ONE read covers the whole decode token. See ling3_moe_dev_check.
static int * ls1_route_rc_d = nullptr;

// Device-routed grouped expert FFN for ONE token. `ids` and `weights` are DEVICE pointers
// (what ling3_route wrote); nothing is read back to the host and NOTHING SYNCS. The status
// word is left on the device for ling3_moe_dev_check() to read once per token -- reading it
// here would put back exactly the per-layer drain this path exists to remove.
// Any ls1_q8act_type (ROCmFP4 100/101, and the 3.2 artifact's Q4_0 / Q4_1 / Q5_0 / Q8_0) and a
// single token; anything else returns LING3_ERR_ARG so the caller can fall back to
// ling3_expert_ffn.
//
// The two-type form: gate and up share `qtype`, `down` may be stored differently --
// Ling-3.2-air's routed stacks are Q4_0 gate/up with a Q4_1 down in blocks 2-6, so one
// type cannot stride all three tensors. ling3_expert_ffn_dev is the same-type case.
//
// xq_ready (the _x form): the caller says `x` is ALREADY in LING3_SLOT_FFN_X
// -- the add_rms_norm that produced it wrote the slot -- and the quantise
// launch below is skipped; the gate/up kernel then reads the same bytes the
// launch would have written (same kernel, same input). 0 is the old behaviour.
extern "C" int ling3_expert_ffn_dev2_x(
        int qtype, int dqtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        int xq_ready, hipStream_t stream) {
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(dqtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return LING3_ERR_ARG;
    if (!ls1_q8act_type(qtype) || !ls1_q8act_type(dqtype)) return LING3_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0 || n_used <= 0 || n_expert <= 0 || k <= 0 || n_ff <= 0) {
        return LING3_ERR_ARG;
    }
    if ((k % 32) != 0 || (n_ff % 32) != 0) return LING3_ERR_ARG;
    if (xq_ready && (g_qs[LS1_SLOT_FFN_X] == nullptr || g_cap[LS1_SLOT_FFN_X] < k)) {
        return LING3_ERR_ARG;
    }

    const size_t nn = (size_t) n_used * (size_t) n_ff;
    if ((int) nn > ls1_moe_hs_cap || ls1_moe_hs == nullptr || ls1_moe_rc == nullptr) {
        if (ls1_moe_hs) { hipFree(ls1_moe_hs); ls1_moe_hs = nullptr; }
        if (ls1_moe_rc) { hipFree(ls1_moe_rc); ls1_moe_rc = nullptr; }
        ls1_moe_hs_cap = 0;
        if (hipMalloc(&ls1_moe_hs, nn * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            return LING3_ERR_HIP;
        }
        if (hipMalloc(&ls1_moe_rc, sizeof(int)) != hipSuccess) {
            hipFree(ls1_moe_hs); ls1_moe_hs = nullptr; return LING3_ERR_HIP;
        }
        ls1_moe_hs_cap = (int) nn;
        hipMemset(ls1_moe_rc, 0, sizeof(int));
    }

    int rc = LING3_OK;
    if (!xq_ready) {
        rc = ling3_quant_q8(x, k, LS1_SLOT_FFN_X, stream);
        if (rc != LING3_OK) return rc;
    }
    const int8_t * xq = g_qs[LS1_SLOT_FFN_X];
    const float * xd = g_ds[LS1_SLOT_FFN_X];

    // One CTA per (slot, row): the kernel takes its slot from blockIdx / n_ff, so the
    // grid is exactly n_ff * n_used (n_ff need not be a multiple of 64).
    if (ls1_is_fp4(qtype)) {
        k_moe_gate_up_swiglu<true><<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
            ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, ls1_moe_rc);
    } else {
        k_moe_gate_up_swiglu<false><<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
            ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, ls1_moe_rc);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if ((rc = ls1_chk("moe gate/up")) != LING3_OK) return rc;

    rc = ling3_quant_q8(ls1_moe_hs, (int) nn, LS1_SLOT_MOE_H, stream);
    if (rc != LING3_OK) return rc;

    // The down half defaults ON. It is MEASURED bit-identical
    // (max_rel_diff 0, 0 differing of 2560, all three configurations), so it carries no
    // numerical risk, and it is 1.22x faster on the isolated A/B.
    // (An earlier revision of this file had lost the branch here entirely, which is why
    // the first phase-7 "variant ON" numbers turned out to have exercised ONLY the
    // plain-GEMV half.)
    if (ls1_variant_down()) {
        // SUPERROC_LING3_DOWN_BW selects the base rows kernel or its bw form here.
        const int drc = ls1_down_launch(dqtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                                        g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H], y, n_used,
                                        n_expert, k, n_ff, 1 << 20, ls1_moe_rc, stream);
        if (drc != LING3_OK) return drc;
        return ls1_chk("moe down rows");
    }
    if (ls1_is_fp4(dqtype)) {
        k_moe_down_weighted<true><<<(unsigned) k, 64, 0, stream>>>(dqtype, (const uint8_t *) down, rb_ff,
                                              ids_d, weights_d,
                                              g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H],
                                              y, n_used, n_expert, k, n_ff, ls1_moe_rc);
    } else {
        k_moe_down_weighted<false><<<(unsigned) k, 64, 0, stream>>>(dqtype, (const uint8_t *) down, rb_ff,
                                              ids_d, weights_d,
                                              g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H],
                                              y, n_used, n_expert, k, n_ff, ls1_moe_rc);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("moe down");
}

extern "C" int ling3_expert_ffn_dev2(
        int qtype, int dqtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream) {
    return ling3_expert_ffn_dev2_x(qtype, dqtype, gate, up, down, x, ids_d, weights_d,
                                    n_used, n_expert, k, n_ff, limit, y, 0, stream);
}

extern "C" int ling3_expert_ffn_dev(
        int qtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        hipStream_t stream) {
    return ling3_expert_ffn_dev2_x(qtype, qtype, gate, up, down, x, ids_d, weights_d,
                                    n_used, n_expert, k, n_ff, limit, y, 0, stream);
}

// SUPERROC_LING3_GATEUP_FUSE: 0 (unset) = today's launches (the grouped
// gate/up plus the shared expert's own three); 1 = the fused gate/up launch
// (k_moe_gate_up_swiglu_fused: routed gate/up/GLU and the shared gate/up/GLU
// in one grid) with the shared down running separately; 2 = the fused
// launch, and every call is repeated with today's kernels on the same
// inputs into private buffers and the two hs rows plus the two shared rows
// compared byte for byte on the host (diagnostic). Tallies every 64 calls;
// the first differing element of each of the first eight bad calls. With
// SUPERROC_LING3_BW_DUMP=<dir> the first call's inputs and all four rows are
// written there.
namespace {

struct GateupFuseCheck {
    float * hsb = nullptr;
    float * shb = nullptr;
    float * hhy = nullptr;
    float * hhb = nullptr;
    float * hsy = nullptr;
    float * hsb2 = nullptr;
    int    cap_nn = 0;
    int    cap_ns = 0;
    long   calls = 0;
    long   bad = 0;
    long   diff_bytes = 0;
    bool   dumped = false;
};

GateupFuseCheck & gateup_fuse_check() {
    static GateupFuseCheck s;
    return s;
}

int g_gateup_fuse = -1;   // -1 = read the environment on first use
int g_gateup_fuse_test = -1; // test override: ling3_dense_fuse_test_pick sets it
                             // (>= 0 wins; the forms test is the only caller)

int ls1_gateup_fuse() {
    if (g_gateup_fuse_test >= 0) return g_gateup_fuse_test;
    if (g_gateup_fuse < 0) {
        g_gateup_fuse = ls1_env_int("SUPERROC_LING3_GATEUP_FUSE", 0);
    }
    return g_gateup_fuse;
}

// Test-only mode picker (tools/ling3_dense_fuse_forms_test.cpp): dense_mode /
// gateup_mode are the SUPERROC_LING3_DENSE_BW / SUPERROC_LING3_GATEUP_FUSE
// modes (0 base, 1 form, 2 form + per-call byte check), -1 to use the
// environment. Production never calls this.
extern "C" void ling3_dense_fuse_test_pick(int dense_mode, int gateup_mode) {
    g_dense_bw_test = dense_mode;
    g_gateup_fuse_test = gateup_mode;
}

}  // namespace

extern "C" int ling3_gateup_fuse_mode(void) {
    return ls1_gateup_fuse();
}

// File-scope shared-expert scratch, single definition: the fused gate/up
// entry writes the shared rows into ls1_shared_h, and the shared halves
// (defined with the shared section below) read them.
static float * ls1_shared_g = nullptr;
static float * ls1_shared_h = nullptr;
static int ls1_shared_cap = 0;

// (The fused tail ling3_shared_fused_tail is defined with the shared
// section below; nothing above needs it.)

// Forward: today's shared gate/up pair into caller buffers, defined after
// the sw kernel below; the fused entry's mode-2 check runs it.
static int ls1_shared_gateup_into(int sqtype, const void * sgate, const void * sup,
                                  size_t srb_k, const int8_t * xq, const float * xd,
                                  float * sh_g, float * sh_h, int k, int n_ffs,
                                  float slimit, hipStream_t stream);

namespace {

void ls1_gateup_fuse_cmp(GateupFuseCheck & c, float * hs, float * shs,
                         size_t nn, int n_ffs) {
    if (hipDeviceSynchronize() != hipSuccess) return;
    ++c.calls;
    const size_t nbytes = nn * sizeof(float);
    const size_t sbytes = (size_t) n_ffs * sizeof(float);
    if (hipMemcpy(c.hhy, hs, nbytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    if (hipMemcpy(c.hhb, c.hsb, nbytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    if (hipMemcpy(c.hsy, shs, sbytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    if (hipMemcpy(c.hsb2, c.shb, sbytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    long first = -1;
    long nb = 0;
    const unsigned char * a = (const unsigned char *) c.hhy;
    const unsigned char * b = (const unsigned char *) c.hhb;
    for (size_t i = 0; i < nbytes; ++i) {
        if (a[i] != b[i]) {
            ++nb;
            if (first < 0) first = (long) (i / 4);
        }
    }
    const unsigned char * sa = (const unsigned char *) c.hsy;
    const unsigned char * sb = (const unsigned char *) c.hsb2;
    long sfirst = -1;
    for (size_t i = 0; i < sbytes; ++i) {
        if (sa[i] != sb[i]) {
            ++nb;
            if (sfirst < 0) sfirst = (long) (i / 4);
        }
    }
    if (nb != 0) {
        ++c.bad;
        c.diff_bytes += nb;
        if (c.bad <= 8) {
            fprintf(stderr, "ling3 GATEUP_FUSE check call %ld: %ld differing bytes"
                    " (hs first %ld base %a fused %a; shared first %ld base %a fused %a)\n",
                    c.calls, nb, first,
                    first >= 0 ? c.hhb[first] : 0.f, first >= 0 ? c.hhy[first] : 0.f,
                    sfirst, sfirst >= 0 ? c.hsb2[sfirst] : 0.f,
                    sfirst >= 0 ? c.hsy[sfirst] : 0.f);
        }
    }
    if (c.calls % 64 == 0) {
        fprintf(stderr, "ling3 GATEUP_FUSE check: %ld calls, %ld bad, %ld differing bytes\n",
                c.calls, c.bad, c.diff_bytes);
    }
}

void ls1_gateup_fuse_grow(GateupFuseCheck & c, size_t nn, int n_ffs) {
    if ((int) nn > c.cap_nn || c.hsb == nullptr) {
        float * nb = nullptr;
        if (hipMalloc(&nb, nn * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) return;
        if (c.hsb != nullptr) hipFree(c.hsb);
        c.hsb = nb;
        float * nh = (float *) std::realloc(c.hhy, nn * sizeof(float) + LING3_TAIL_PAD);
        float * nhb = (float *) std::realloc(c.hhb, nn * sizeof(float) + LING3_TAIL_PAD);
        if (nh == nullptr || nhb == nullptr) return;
        c.hhy = nh; c.hhb = nhb;
        c.cap_nn = (int) nn;
    }
    if (n_ffs > c.cap_ns || c.shb == nullptr) {
        float * nb = nullptr;
        if (hipMalloc(&nb, (size_t) n_ffs * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) return;
        if (c.shb != nullptr) hipFree(c.shb);
        c.shb = nb;
        float * nh = (float *) std::realloc(c.hsy, (size_t) n_ffs * sizeof(float));
        float * nhb = (float *) std::realloc(c.hsb2, (size_t) n_ffs * sizeof(float));
        if (nh == nullptr || nhb == nullptr) return;
        c.hsy = nh; c.hsb2 = nhb;
        c.cap_ns = n_ffs;
    }
}

}  // namespace

// Routed gate/up/GLU and the shared expert's gate/up/GLU in one launch (see
// k_moe_gate_up_swiglu_fused), then the routed down exactly as dev2_x runs
// it. The shared tail is NOT run here: the caller runs
// ling3_shared_fused_tail (then the add) after this returns. Returns LING3_ERR_ARG when the shapes do not
// fit one grid (shared rows != routed rows, types outside the Q8_1 set, bad
// sizes) so the caller falls back to today's two calls; any other error is
// reported, never retried.
extern "C" int ling3_expert_ffn_dev2_xf(
        int qtype, int dqtype, const void * gate, const void * up, const void * down,
        const float * x, const int * ids_d, const float * weights_d,
        int n_used, int n_expert, int k, int n_ff, float limit, float * y,
        int xq_ready, hipStream_t stream,
        int sqtype, const void * sgate, const void * sup, int n_ffs, float slimit) {
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(dqtype, n_ff);
    const size_t srb_k = ling3_row_bytes(sqtype, k);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return LING3_ERR_ARG;
    if (!sgate || !sup) return LING3_ERR_ARG;
    if (!ls1_q8act_type(qtype) || !ls1_q8act_type(dqtype)) return LING3_ERR_ARG;
    if (!ls1_q8act_type(sqtype)) return LING3_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0 || srb_k == 0 || n_used <= 0 || n_expert <= 0 ||
        k <= 0 || n_ff <= 0 || n_ffs <= 0) {
        return LING3_ERR_ARG;
    }
    if ((k % 32) != 0 || (n_ff % 32) != 0 || (n_ffs % 32) != 0) return LING3_ERR_ARG;
    if (n_ffs != n_ff) return LING3_ERR_ARG;   // one grid: shared rows fit it
    if (xq_ready && (g_qs[LS1_SLOT_FFN_X] == nullptr || g_cap[LS1_SLOT_FFN_X] < k)) {
        return LING3_ERR_ARG;
    }

    const size_t nn = (size_t) n_used * (size_t) n_ff;
    if ((int) nn > ls1_moe_hs_cap || ls1_moe_hs == nullptr || ls1_moe_rc == nullptr) {
        if (ls1_moe_hs) { hipFree(ls1_moe_hs); ls1_moe_hs = nullptr; }
        if (ls1_moe_rc) { hipFree(ls1_moe_rc); ls1_moe_rc = nullptr; }
        ls1_moe_hs_cap = 0;
        if (hipMalloc(&ls1_moe_hs, nn * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            return LING3_ERR_HIP;
        }
        if (hipMalloc(&ls1_moe_rc, sizeof(int)) != hipSuccess) {
            hipFree(ls1_moe_hs); ls1_moe_hs = nullptr; return LING3_ERR_HIP;
        }
        ls1_moe_hs_cap = (int) nn;
        hipMemset(ls1_moe_rc, 0, sizeof(int));
    }
    // ls1_shared_h holds the fused shared rows; it is (re)allocated here so
    // the fused call never depends on the shared path having run first.
    if (n_ffs > ls1_shared_cap || ls1_shared_h == nullptr) {
        if (ls1_shared_h) { hipFree(ls1_shared_h); ls1_shared_h = nullptr; }
        ls1_shared_cap = 0;
        if (hipMalloc(&ls1_shared_h, (size_t) n_ffs * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            return LING3_ERR_HIP;
        }
        ls1_shared_cap = n_ffs;
    }

    int rc = LING3_OK;
    if (!xq_ready) {
        rc = ling3_quant_q8(x, k, LS1_SLOT_FFN_X, stream);
        if (rc != LING3_OK) return rc;
    }
    const int8_t * xq = g_qs[LS1_SLOT_FFN_X];
    const float * xd = g_ds[LS1_SLOT_FFN_X];
    const bool fp4 = ls1_is_fp4(qtype) != 0;
    const bool fp4s = ls1_is_fp4(sqtype) != 0;
    const unsigned grid = (unsigned) n_ff * (unsigned) n_used + (unsigned) n_ffs;

    const int fuse = ls1_gateup_fuse();
    if (fuse == 2) {
        GateupFuseCheck & c = gateup_fuse_check();
        ls1_gateup_fuse_grow(c, nn, n_ffs);
        // Today's routed gate/up into scratch.
        if (fp4) {
            k_moe_gate_up_swiglu<true><<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
                qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
                ids_d, xq, xd, c.hsb, limit, n_ff, n_expert, k, ls1_moe_rc);
        } else {
            k_moe_gate_up_swiglu<false><<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
                qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
                ids_d, xq, xd, c.hsb, limit, n_ff, n_expert, k, ls1_moe_rc);
        }
        if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
        // Today's shared gate into scratch, then up+swiglu into scratch
        // (row-exclusive, so the gate scratch doubles as the swiglu input).
        rc = ls1_shared_gateup_into(sqtype, sgate, sup, srb_k, xq, xd,
                                    c.shb, c.shb, k, n_ffs, slimit, stream);
        if (rc != LING3_OK) return rc;
        if ((rc = ls1_chk("gateup base")) != LING3_OK) return rc;
    }
    // The fused launch into the live buffers (the path mode 1 runs alone).
    if (fp4) {
        if (fp4s) {
            k_moe_gate_up_swiglu_fused<true, true><<<grid, 64, 0, stream>>>(
                qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
                ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, n_used, ls1_moe_rc,
                sqtype, (const uint8_t *) sgate, (const uint8_t *) sup, srb_k,
                ls1_shared_h, slimit, n_ffs);
        } else {
            k_moe_gate_up_swiglu_fused<true, false><<<grid, 64, 0, stream>>>(
                qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
                ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, n_used, ls1_moe_rc,
                sqtype, (const uint8_t *) sgate, (const uint8_t *) sup, srb_k,
                ls1_shared_h, slimit, n_ffs);
        }
    } else {
        if (fp4s) {
            k_moe_gate_up_swiglu_fused<false, true><<<grid, 64, 0, stream>>>(
                qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
                ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, n_used, ls1_moe_rc,
                sqtype, (const uint8_t *) sgate, (const uint8_t *) sup, srb_k,
                ls1_shared_h, slimit, n_ffs);
        } else {
            k_moe_gate_up_swiglu_fused<false, false><<<grid, 64, 0, stream>>>(
                qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
                ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, n_used, ls1_moe_rc,
                sqtype, (const uint8_t *) sgate, (const uint8_t *) sup, srb_k,
                ls1_shared_h, slimit, n_ffs);
        }
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if ((rc = ls1_chk("moe gate/up fused")) != LING3_OK) return rc;

    if (fuse == 2) {
        GateupFuseCheck & c = gateup_fuse_check();
        ls1_gateup_fuse_cmp(c, ls1_moe_hs, ls1_shared_h, nn, n_ffs);
        if (!c.dumped && getenv("SUPERROC_LING3_BW_DUMP") != nullptr) {
            static void * hxq = nullptr, * hxd = nullptr;
            ls1_bw_dump("gateup-xq", xq, (size_t) k, &hxq);
            ls1_bw_dump("gateup-xd", xd, (size_t) (k / 32) * sizeof(float), &hxd);
            ls1_bw_write("gateup-hs-base", c.hhb, nn * sizeof(float));
            ls1_bw_write("gateup-hs-fused", c.hhy, nn * sizeof(float));
            ls1_bw_write("gateup-shared-base", c.hsb2, (size_t) n_ffs * sizeof(float));
            ls1_bw_write("gateup-shared-fused", c.hsy, (size_t) n_ffs * sizeof(float));
            c.dumped = true;
        }
    }

    rc = ling3_quant_q8(ls1_moe_hs, (int) nn, LS1_SLOT_MOE_H, stream);
    if (rc != LING3_OK) return rc;

    // The routed down exactly as dev2_x runs it.
    if (ls1_variant_down()) {
        // SUPERROC_LING3_DOWN_BW selects the base rows kernel or its bw form here.
        const int drc = ls1_down_launch(dqtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
                                        g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H], y, n_used,
                                        n_expert, k, n_ff, 1 << 20, ls1_moe_rc, stream);
        if (drc != LING3_OK) return drc;
        return ls1_chk("moe down rows");
    }
    if (ls1_is_fp4(dqtype)) {
        k_moe_down_weighted<true><<<(unsigned) k, 64, 0, stream>>>(dqtype, (const uint8_t *) down, rb_ff,
                                              ids_d, weights_d,
                                              g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H],
                                              y, n_used, n_expert, k, n_ff, ls1_moe_rc);
    } else {
        k_moe_down_weighted<false><<<(unsigned) k, 64, 0, stream>>>(dqtype, (const uint8_t *) down, rb_ff,
                                              ids_d, weights_d,
                                              g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H],
                                              y, n_used, n_expert, k, n_ff, ls1_moe_rc);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("moe down");
}

// ---------------------------------------------------------------------------
// The shared expert in three launches (decode fusion). The kernels are
// k_gemv_wide_q8_cta64's body with the neighbouring small kernels folded in:
//
//   k_gemv_wide_q8_cta64_sw    the up row; thread 0 then writes
//                              h[row] = ling3_swiglu_elem(g[row], u, limit),
//                              g[row] loaded from the gate kernel's output and
//                              u the dot this thread just reduced -- the two
//                              operands k_swiglu loaded, both through a
//                              volatile round trip so the expression sees the
//                              stored floats.
//   k_gemv_wide_q8_cta64_pq_ad the down row. Prologue: k_q8_1_quant's recipe
//                              (its butterfly verbatim) on h[0..k) into shared
//                              memory, one warp per 32-value block, so every
//                              CTA holds the codes the separate launch would
//                              have written; the dot reads them from LDS.
//                              Epilogue: t = 0.0f + acc (the zp store), then
//                              y[row] = add[row] + t -- k_add's a + b on the
//                              same two floats -- or y[row] = t without add.
//
// The dot, its reduction and the #pragma clang fp contract(off) are the
// cta64 kernel's own; only what happens before and after the loop is new.
// ---------------------------------------------------------------------------
#define LS1_SHARED_K_MAX 2048

template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_cta64_sw(int qtype, const uint8_t * W, size_t row_bytes,
                                        const int8_t * xq, const float * xd,
                                        const float * g, float * h, int k, int n,
                                        float limit) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                  xq + (size_t) qb * 32, xd[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        volatile float vu = s;
        volatile float vg = g[row];
        volatile float vh = ling3_swiglu_elem(vg, vu, limit);
        h[row] = vh;
    }
}

// Today's shared gate/up pair into caller buffers (the fused entry's mode-2
// check runs this): gate rows through k_gemv_wide_q8_cta64, then up +
// swiglu through k_gemv_wide_q8_cta64_sw. sh_g may alias sh_h (access is
// row-exclusive: each CTA reads its gate row before writing its output row).
static int ls1_shared_gateup_into(int sqtype, const void * sgate, const void * sup,
                                  size_t srb_k, const int8_t * xq, const float * xd,
                                  float * sh_g, float * sh_h, int k, int n_ffs,
                                  float slimit, hipStream_t stream) {
    const bool fp4s = ls1_is_fp4(sqtype) != 0;
    if (fp4s) {
        k_gemv_wide_q8_cta64<true><<<n_ffs, 64, 0, stream>>>(
            sqtype, (const uint8_t *) sgate, srb_k, xq, xd, sh_g, k, n_ffs);
    } else {
        k_gemv_wide_q8_cta64<false><<<n_ffs, 64, 0, stream>>>(
            sqtype, (const uint8_t *) sgate, srb_k, xq, xd, sh_g, k, n_ffs);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if (fp4s) {
        k_gemv_wide_q8_cta64_sw<true><<<n_ffs, 64, 0, stream>>>(
            sqtype, (const uint8_t *) sup, srb_k, xq, xd, sh_g, sh_h, k, n_ffs, slimit);
    } else {
        k_gemv_wide_q8_cta64_sw<false><<<n_ffs, 64, 0, stream>>>(
            sqtype, (const uint8_t *) sup, srb_k, xq, xd, sh_g, sh_h, k, n_ffs, slimit);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return LING3_OK;
}

template <bool kFp4Pair>
__global__ void k_gemv_wide_q8_cta64_pq_ad(int qtype, const uint8_t * W, size_t row_bytes,
                                           const float * h, const float * add,
                                           float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[32];
    __shared__ int8_t xqs[LS1_SHARED_K_MAX];
    __shared__ float xds[LS1_SHARED_K_MAX / 32];

    // k_q8_1_quant, verbatim, over the blocks this warp owns.
    {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int nwarps = (int) blockDim.x >> 5;
        for (int b = warp; b < nblk; b += nwarps) {
            const volatile float * xb = h + (size_t) b * 32;
            const float v = xb[lane];
            float ma = fabsf(v), mv = v;
            int   mi = lane;
    #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float oa = __shfl_down(ma, off);
                const float ov = __shfl_down(mv, off);
                const int   oi = __shfl_down(mi, off);
                if (oa > ma || (oa == ma && oi < mi)) {
                    ma = oa; mv = ov; mi = oi;
                }
            }
            const float d  = mv / 127.f;
            const float id = d != 0.f ? 1.0f / d : 0.f;
            if (lane == 0) {
                xds[b] = d;
            }
            const float id_b = __shfl(id, 0);
            xqs[(size_t) b * 32 + lane] = (int8_t) roundf(v * id_b);
        }
    }
    __syncthreads();

    float s = 0.f;
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        s += ls1_dot_blk32_q8t<kFp4Pair>(qtype, w + (size_t) qb * (size_t) tsz,
                                  xqs + (size_t) qb * 32, xds[qb]);
    }
    s = ls1_block_sum(s, red);
    if (threadIdx.x == 0) {
        volatile float vt = 0.0f + s;
        if (add != nullptr) {
            volatile float va = add[row];
            y[row] = va + vt;
        } else {
            y[row] = vt;
        }
    }
}

// ls1_shared_g / ls1_shared_h / ls1_shared_cap are declared near the fused
// gate/up mode getter above (single definition); the halves below read the
// scratch, whichever entry filled it.
extern "C" int ling3_shared_ffn_d2(int qtype, int dqtype, const void * gate,
                                   const void * up, const void * down, int k, int n_ff,
                                   float limit, const float * add, float * y,
                                   hipStream_t stream) {
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(dqtype, n_ff);
    if (!gate || !up || !down || !y) return LING3_ERR_ARG;
    if (!ls1_q8act_type(qtype) || !ls1_q8act_type(dqtype)) return LING3_ERR_ARG;
    // The LDS the down kernel quantises into is bounded by its INPUT length,
    // n_ff; the gate / up dots read the slot.
    if (rb_k == 0 || rb_ff == 0 || k <= 0 || n_ff <= 0 || n_ff > LS1_SHARED_K_MAX) {
        return LING3_ERR_ARG;
    }
    if ((k % 32) != 0 || (n_ff % 32) != 0) return LING3_ERR_ARG;
    // The FFN_X slot must already hold the quantised input.
    if (g_qs[LS1_SLOT_FFN_X] == nullptr || g_cap[LS1_SLOT_FFN_X] < k) return LING3_ERR_ARG;
    if (n_ff > ls1_shared_cap || ls1_shared_g == nullptr || ls1_shared_h == nullptr) {
        if (ls1_shared_g) { hipFree(ls1_shared_g); ls1_shared_g = nullptr; }
        if (ls1_shared_h) { hipFree(ls1_shared_h); ls1_shared_h = nullptr; }
        ls1_shared_cap = 0;
        if (hipMalloc(&ls1_shared_g, (size_t) n_ff * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            return LING3_ERR_HIP;
        }
        if (hipMalloc(&ls1_shared_h, (size_t) n_ff * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            hipFree(ls1_shared_g); ls1_shared_g = nullptr;
            return LING3_ERR_HIP;
        }
        ls1_shared_cap = n_ff;
    }
    const int8_t * xq = g_qs[LS1_SLOT_FFN_X];
    const float * xd = g_ds[LS1_SLOT_FFN_X];
    const bool fp4 = ls1_is_fp4(qtype) != 0;
    const bool fp4d = ls1_is_fp4(dqtype) != 0;
    int rc = LING3_OK;
    if (fp4) {
        k_gemv_wide_q8_cta64<true><<<n_ff, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, rb_k, xq, xd, ls1_shared_g, k, n_ff);
    } else {
        k_gemv_wide_q8_cta64<false><<<n_ff, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, rb_k, xq, xd, ls1_shared_g, k, n_ff);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if ((rc = ls1_chk("shared gate")) != LING3_OK) return rc;
    if (fp4) {
        k_gemv_wide_q8_cta64_sw<true><<<n_ff, 64, 0, stream>>>(
            qtype, (const uint8_t *) up, rb_k, xq, xd, ls1_shared_g, ls1_shared_h, k, n_ff, limit);
    } else {
        k_gemv_wide_q8_cta64_sw<false><<<n_ff, 64, 0, stream>>>(
            qtype, (const uint8_t *) up, rb_k, xq, xd, ls1_shared_g, ls1_shared_h, k, n_ff, limit);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if ((rc = ls1_chk("shared up swiglu")) != LING3_OK) return rc;
    if (fp4d) {
        k_gemv_wide_q8_cta64_pq_ad<true><<<k, 64, 0, stream>>>(
            dqtype, (const uint8_t *) down, rb_ff, ls1_shared_h, add, y, n_ff, k);
    } else {
        k_gemv_wide_q8_cta64_pq_ad<false><<<k, 64, 0, stream>>>(
            dqtype, (const uint8_t *) down, rb_ff, ls1_shared_h, add, y, n_ff, k);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("shared down");
}

// The ffn_w1 tail for a fused shared SwiGLU row (SUPERROC_LING3_GATEUP_FUSE):
// the row is already in ls1_shared_h (the fused gate/up launch wrote it, in
// place of the gate + up + swiglu launches), so only the quantise and the
// zp down run -- the same two entries ffn_w1's tail calls on the same
// values, writing the same bytes. The caller adds the result into the routed
// sum itself (k_add below stays untouched). Returns LING3_ERR_ARG before
// launching anything when it does not apply.
extern "C" int ling3_shared_fused_tail(int dqtype, const void * down, int k, int n_ffs,
                                       float * f, hipStream_t stream) {
    const size_t rb_ff = ling3_row_bytes(dqtype, n_ffs);
    if (!down || !f) return LING3_ERR_ARG;
    if (!ls1_q8act_type(dqtype)) return LING3_ERR_ARG;
    if (rb_ff == 0 || k <= 0 || n_ffs <= 0) return LING3_ERR_ARG;
    if ((k % 32) != 0 || (n_ffs % 32) != 0) return LING3_ERR_ARG;
    if (ls1_shared_h == nullptr || n_ffs > ls1_shared_cap) return LING3_ERR_ARG;
    int rc = ling3_quant_q8(ls1_shared_h, n_ffs, LS1_SLOT_FFN_H, stream);
    if (rc != LING3_OK) return rc;
    rc = ling3_gemv_fp4_q8_zp(dqtype, down, LS1_SLOT_FFN_H, f, n_ffs, k, stream);
    if (rc != LING3_OK) return rc;
    return ls1_chk("shared fused tail");
}

// Called by ling3_route once, when it allocates its status word, so that the per-token
// check below can read it without ling3_route reading it on every one of the 40 layers.
extern "C" void ling3_moe_dev_register_route_rc(int * rc_d) {
    ls1_route_rc_d = rc_d;
}

// Read the decode step's device status words -- the grouped FFN's and the router's -- and
// clear them. Call ONCE per token, after the last MoE layer, never per layer: this is the
// only blocking read in the decode path, and 40 of them is exactly what phase 3 removed.
//
// Clearing here rather than at the start of the token is deliberate: a status word that is
// only ever written on error would otherwise carry one token's failure into every token
// after it, and clearing costs nothing extra because the read is already blocking.
extern "C" int ling3_moe_dev_check(void) {
    int rc = LING3_OK;
    if (ls1_moe_rc == nullptr && ls1_route_rc_d == nullptr) {
        return LING3_OK;
    }
    int words[2] = {LING3_OK, LING3_OK};
    int * src[2] = {ls1_moe_rc, ls1_route_rc_d};
    for (int i = 0; i < 2; ++i) {
        if (src[i] == nullptr) {
            continue;
        }
        if (hipMemcpy(&words[i], src[i], sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
            return LING3_ERR_HIP;
        }
        if (words[i] != LING3_OK && rc == LING3_OK) {
            rc = words[i];
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (src[i] != nullptr) {
            hipMemset(src[i], 0, sizeof(int));
        }
    }
    return rc;
}

// Test-only: copy the grouped FFN's hs scratch back to the host.
extern "C" int ling3_moe_hs_peek(float * out, int n) {
    if (ls1_moe_hs == nullptr || n <= 0) return -1;
    return hipMemcpy(out, ls1_moe_hs, (size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess ? 0 : -1;
}

// ---------------------------------------------------------------------------
// The small-m decode forward, for MTP verification.
//
// A speculative verify runs m = 2..4 rows of the SAME weights against m different
// activations. The m = 1 path reads every weight byte once per row, so m rows cost m times
// the bandwidth. This form reads each weight row ONCE and spends the extra work on m sets
// of dot products: the four v_perm of the codebook and the four 32-bit loads of the block
// are done once per 32 weights and reused for every column. That is llama.cpp's
// `mul_mat_vec_q` with ncols_dst <= 8, which is the model the fork uses too.
//
//   k_gemv_wide_q8_m  -- n CTAs, one per output row, m columns each, y is [m][n] token-major
//   k_moe_gu_m        -- the grouped expert FFN's gate+up+SwiGLU over (token x slot) pairs
//   k_moe_down_m      -- its down + weighted sum, m accumulators in one register set
//
// Both grouped kernels take the per-pair expert id from DEVICE memory and never sync, like
// their m = 1 counterparts. Nothing here is wired into Step; the multi-row verify calls it.
enum { LS1_MAX_M = 4 };

__global__ void k_gemv_wide_q8_m(int qtype, const uint8_t * W, size_t row_bytes,
                                 const int8_t * xq, const float * xd,
                                 float * y, int k, int n, int m) {
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    const int nb32 = k / 32;
    // One 32-float reduction slot per column: ls1_block_sum's trailing barrier makes red
    // reusable, so the columns are reduced one after another without extra sync.
    __shared__ float red[LS1_MAX_M * 32];

    float s[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        s[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        // Decode the block ONCE; the m columns share it.
        const ls1_blk32 c = ls1_load_blk32(qtype, w + (size_t) qb * (size_t) tsz);
        for (int t = 0; t < m; ++t) {
            s[t] += ls1_dot_blk32(c, xq + (size_t) t * (size_t) k + (size_t) qb * 32,
                                  xd[(size_t) t * (size_t) nb32 + (size_t) qb]);
        }
    }
    for (int t = 0; t < m; ++t) {
        const float r = ls1_block_sum(s[t], red + t * 32);
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) n + (size_t) row] = r;
        }
    }
}

// gate + up + SwiGLU for every (token, slot) pair. ids_d and weights_d are indexed by the
// flat slot s = token * n_used + slot, and are DEVICE pointers.
__global__ void k_moe_gu_m(int qtype, const uint8_t * gate, const uint8_t * up, size_t rb_k,
                           const int8_t * xq, const float * xd,
                           const int * ids_d, float * hs, float limit,
                           int n_used, int n_expert, int k, int n_ff, int n_slots,
                           int * rc) {
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;                  // flat (token, slot)
    const int j = r - s * n_ff;              // output row inside that expert
    const int t = s / n_used;                // which token
    __shared__ float red[LS1_MAX_M * 32];

    const int id = ids_d[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int8_t * xqt = xq + (size_t) t * (size_t) k;
    const float * xdt = xd + (size_t) t * (size_t) (k / 32);

    const float g = ls1_block_sum(ls1_dot_row_q8<true>(qtype, gate + base, xqt, xdt, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8<true>(qtype, up + base, xqt, xdt, k), red);
    if (threadIdx.x == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = ling3_swiglu_elem(g, u, limit);
    }
}

// down + the weighted sum over slots, m accumulators in one register set. The slot loop is
// in flat (token, slot) order and the tokens' accumulators are independent, so the order
// per token is fixed: the same determinism the m = 1 kernel has. The weight row is read
// ONCE per slot and the m tokens' hs rows each get their own dot, which is the same
// sharing the m-column matvec is built on.
__global__ void k_moe_down_m(int qtype, const uint8_t * down, size_t rb_ff,
                             const int * ids_d, const float * weights_d,
                             const int8_t * hq, const float * hd,
                             float * y, int n_used, int n_expert, int k, int n_ff,
                             int n_slots, int m, int * rc) {
    const int j = (int) blockIdx.x;          // output row of the down projection
    __shared__ float red[LS1_MAX_M * 32];
    float acc[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        acc[t] = 0.f;
    }
    for (int s = 0; s < n_slots; ++s) {
        // hs[s] belongs to ONE token, s / n_used, so its dot goes into that token's
        // accumulator and no other. Adding it to all m of them was the first version of
        // this kernel and every element came out wrong.
        const int t = s / n_used;
        const int id = ids_d[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && threadIdx.x == 0) {
            *rc = LING3_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
        const float part = ls1_block_sum(
            ls1_dot_row_q8<true>(qtype, down + base, hq + (size_t) s * (size_t) n_ff,
                           hd + (size_t) s * (size_t) (n_ff / 32), n_ff), red);
        if (threadIdx.x == 0) {
            acc[t] += weights_d[s] * part;
        }
    }
    for (int t = 0; t < m; ++t) {
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) k + (size_t) j] = acc[t];
        }
    }
}

// One expert, m rows. Each gate/up/down row is decoded once and dotted
// against every token. The per-thread block order, ls1_block_sum, SwiGLU and
// `acc += weight * part` match k_moe_gu_m / k_moe_down_m at n_used = 1.
__global__ void k_moe_gu_one_m(int qtype, const uint8_t * gate, const uint8_t * up,
                               size_t rb_k, const int8_t * xq, const float * xd,
                               const int * ids_d, float * hs, float limit,
                               int n_expert, int k, int n_ff, int m, int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
    for (int t = 1; t < m; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    const int nb32 = k / 32;
    const uint8_t * grow = gate + base;
    const uint8_t * urow = up + base;
    float sg[LS1_MAX_M], su[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        sg[t] = 0.f;
        su[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 cg = ls1_load_blk32(qtype, grow + (size_t) qb * (size_t) tsz);
        const ls1_blk32 cu = ls1_load_blk32(qtype, urow + (size_t) qb * (size_t) tsz);
        for (int t = 0; t < m; ++t) {
            const int8_t * xqt = xq + (size_t) t * (size_t) k + (size_t) qb * 32;
            const float xdt = xd[(size_t) t * (size_t) nb32 + (size_t) qb];
            sg[t] += ls1_dot_blk32(cg, xqt, xdt);
            su[t] += ls1_dot_blk32(cu, xqt, xdt);
        }
    }
    for (int t = 0; t < m; ++t) {
        const float g = ls1_block_sum(sg[t], red);
        const float u = ls1_block_sum(su[t], red);
        if (threadIdx.x == 0) {
            hs[(size_t) t * (size_t) n_ff + (size_t) j] = ling3_swiglu_elem(g, u, limit);
        }
    }
}

__global__ void k_moe_down_one_m(int qtype, const uint8_t * down, size_t rb_ff,
                                 const int * ids_d, const float * weights_d,
                                 const int8_t * hq, const float * hd, float * y,
                                 int n_expert, int k, int n_ff, int m, int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
    for (int t = 1; t < m; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
    const int tsz = ling3_type_size(qtype);
    const int nblk = n_ff / 32;
    const uint8_t * drow = down + base;
    float part[LS1_MAX_M];
    float acc[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        part[t] = 0.f;
        acc[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 c = ls1_load_blk32(qtype, drow + (size_t) qb * (size_t) tsz);
        for (int t = 0; t < m; ++t) {
            part[t] += ls1_dot_blk32(
                c, hq + (size_t) t * (size_t) n_ff + (size_t) qb * 32,
                hd[(size_t) t * (size_t) (n_ff / 32) + (size_t) qb]);
        }
    }
    for (int t = 0; t < m; ++t) {
        // n_used == 1, so slot s is the token and this is the only term.
        const float p = ls1_block_sum(part[t], red);
        if (threadIdx.x == 0) {
            acc[t] += weights_d[t] * p;
        }
    }
    if (threadIdx.x == 0) {
        for (int t = 0; t < m; ++t) {
            y[(size_t) t * (size_t) k + (size_t) j] = acc[t];
        }
    }
}

static float * ls1_moe_hs_m = nullptr;
// The ROCmFP4 m-row kernels of the verify (k_gemv_wide_q8_m, k_moe_gu_one_m,
// k_moe_down_one_m) with the row count a compile-time constant
// (SUPERROC_LING3_VERIFY_MT), so the per-row partials live in registers. The
// quant type stays a runtime argument and every expression is the runtime-m
// kernel's text.
template <int M>
__global__ __launch_bounds__(64) void k_gemv_wide_q8_mt(int qtype, const uint8_t * W, size_t row_bytes,
                                 const int8_t * xq, const float * xd,
                                 float * y, int k, int n) {
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    const int nb32 = k / 32;
    __shared__ float red[M * 32];

    float s[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        s[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 c = ls1_load_blk32(qtype, w + (size_t) qb * (size_t) tsz);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            s[t] += ls1_dot_blk32(c, xq + (size_t) t * (size_t) k + (size_t) qb * 32,
                                  xd[(size_t) t * (size_t) nb32 + (size_t) qb]);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float r = ls1_block_sum(s[t], red + t * 32);
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) n + (size_t) row] = r;
        }
    }
}

template <int M>
__global__ __launch_bounds__(64) void k_moe_gu_one_mt(int qtype, const uint8_t * gate, const uint8_t * up,
                               size_t rb_k, const int8_t * xq, const float * xd,
                               const int * ids_d, float * hs, float limit,
                               int n_expert, int k, int n_ff, int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
#pragma unroll
    for (int t = 1; t < M; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    const int nb32 = k / 32;
    const uint8_t * grow = gate + base;
    const uint8_t * urow = up + base;
    float sg[M], su[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        sg[t] = 0.f;
        su[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 cg = ls1_load_blk32(qtype, grow + (size_t) qb * (size_t) tsz);
        const ls1_blk32 cu = ls1_load_blk32(qtype, urow + (size_t) qb * (size_t) tsz);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int8_t * xqt = xq + (size_t) t * (size_t) k + (size_t) qb * 32;
            const float xdt = xd[(size_t) t * (size_t) nb32 + (size_t) qb];
            sg[t] += ls1_dot_blk32(cg, xqt, xdt);
            su[t] += ls1_dot_blk32(cu, xqt, xdt);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float g = ls1_block_sum(sg[t], red);
        const float u = ls1_block_sum(su[t], red);
        if (threadIdx.x == 0) {
            hs[(size_t) t * (size_t) n_ff + (size_t) j] = ling3_swiglu_elem(g, u, limit);
        }
    }
}

template <int M>
__global__ __launch_bounds__(64) void k_moe_down_one_mt(int qtype, const uint8_t * down, size_t rb_ff,
                                 const int * ids_d, const float * weights_d,
                                 const int8_t * hq, const float * hd, float * y,
                                 int n_expert, int k, int n_ff, int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
#pragma unroll
    for (int t = 1; t < M; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
    const int tsz = ling3_type_size(qtype);
    const int nblk = n_ff / 32;
    const uint8_t * drow = down + base;
    float part[M];
    float acc[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        part[t] = 0.f;
        acc[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const ls1_blk32 c = ls1_load_blk32(qtype, drow + (size_t) qb * (size_t) tsz);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            part[t] += ls1_dot_blk32(
                c, hq + (size_t) t * (size_t) n_ff + (size_t) qb * 32,
                hd[(size_t) t * (size_t) (n_ff / 32) + (size_t) qb]);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float p = ls1_block_sum(part[t], red);
        if (threadIdx.x == 0) {
            acc[t] += weights_d[t] * p;
        }
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            y[(size_t) t * (size_t) k + (size_t) j] = acc[t];
        }
    }
}

// The ROCmFP4 routed down for the verify rows with the slots spread over the
// eight warps of one CTA (SUPERROC_LING3_VERIFY_MT): each slot's partial is
// the plain step's k_moe_down_weighted_rows<true> partial (lane l sums the
// blocks qb = l, l + 32, ... with ls1_dot_blk32_q8t<true>, then ls1_warp_sum),
// and thread t adds its token's slots in slot order.
__global__ __launch_bounds__(256) void k_moe_down_m_warps_fp4(int qtype, const uint8_t * down,
                                                              size_t rb_ff, const int * ids_d,
                                                              const float * weights_d,
                                                              const int8_t * hq, const float * hd,
                                                              float * y, int n_used, int n_expert,
                                                              int k, int n_ff, int n_slots, int m,
                                                              int * rc) {
    const int j = (int) blockIdx.x;
    const int lane = (int) (threadIdx.x & 31);
    const int w = (int) (threadIdx.x >> 5);
    const int nb = n_ff / 32;
    __shared__ float parts[LS1_MAX_M * 16];
    for (int s = w; s < n_slots; s += 8) {
        const int id = ids_d[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
            *rc = LING3_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
        const uint8_t * drow = down + base;
        float part = 0.f;
        for (int qb = lane; qb < nb; qb += 32) {
            part += ls1_dot_blk32_q8t<true>(qtype, drow + (size_t) qb * (size_t) ling3_type_size(qtype),
                                            hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                                            hd[(size_t) s * (size_t) nb + (size_t) qb]);
        }
        part = ls1_warp_sum(part);
        if (lane == 0) {
            parts[s] = part;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < m) {
        const int t = (int) threadIdx.x;
        float acc = 0.f;
        for (int i = 0; i < n_used; ++i) {
            const int s = t * n_used + i;
            acc += weights_d[s] * parts[s];
        }
        y[(size_t) t * (size_t) k + (size_t) j] = acc;
    }
}

static int ls1_verify_mt() {
    static const int v = ls1_env_int("SUPERROC_LING3_VERIFY_MT", 0);
    return v;
}

static int ls1_moe_hs_m_cap = 0;
static int * ls1_moe_rc_m = nullptr;
static int8_t * g_qs_m = nullptr;
static float * g_ds_m = nullptr;
static int g_cap_m = 0;

// ---------------------------------------------------------------------------
// The same small-m form for the Ling-3.2-air plain quants
// (Q4_0 / Q4_1 / Q5_0 / Q8_0) and Q6_K.
//
// Each is its m = 1 kernel with one extra column loop, and each column's dot
// goes through the m = 1 block-dot function itself -- the first four call
// ls1_dot_blk32_q8t<false> (k_gemv_wide_q8_cta64<false>'s loop body); the Q6_K
// m kernel hoists the eight q words of the piece and dots them with the same
// expression. The per-column arithmetic, the block order and the reduction are
// the m = 1 kernel's, so row r of an m-row call is the m = 1 call on row r --
// which is what the verify's bit-identity gate compares, and the only reason a
// speculative verify may replace Step.
// ---------------------------------------------------------------------------

// k_gemv_wide_q8_cta64<false>'s m-column form: n CTAs, one per output row, the
// same 64 threads and the same qb stride.
__global__ void k_gemv_wide_q8_m_plain(int qtype, const uint8_t * W, size_t row_bytes,
                                       const int8_t * xq, const float * xd,
                                       float * y, int k, int n, int m) {
#if defined(__clang__)
#pragma clang fp contract(off)   // same fp mode as k_gemv_wide_q8_cta64
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const uint8_t * w = W + (size_t) row * row_bytes;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    __shared__ float red[LS1_MAX_M * 32];

    float s[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        s[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        // One weight block, m columns: the block is fetched once and the other
        // m - 1 columns read the same line out of cache. The dot is the m = 1
        // block-dot, so the column arithmetic is the m = 1 arithmetic.
        const uint8_t * blk = w + (size_t) qb * (size_t) tsz;
        for (int t = 0; t < m; ++t) {
            s[t] += ls1_dot_blk32_q8t<false>(
                qtype, blk, xq + (size_t) t * (size_t) k + (size_t) qb * 32,
                xd[(size_t) t * (size_t) nblk + (size_t) qb]);
        }
    }
    for (int t = 0; t < m; ++t) {
        const float r = ls1_block_sum(s[t], red + t * 32);
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) n + (size_t) row] = r;
        }
    }
}

// k_gemv_wide's float path (ling3_moe.hip) in m-column form. The one GEMV
// weight the Ling-3.2-air file keeps in F32 is ssm_beta [hidden x 32] of its 35
// KDA layers (the 3.0 file has it as ROCmFP4); Step sends it to k_gemv_wide
// with the float activation, never Q8_1. The m = 1 kernel strides the row by
// blockDim, accumulates `s += w[i] * x[i]` from 0.f per thread and tree-reduces
// the 64 partials in place; this is that body with the per-column offset, so a
// column's partial sequence and reduction are the m = 1 kernel's. The
// activation is the float row itself, y is [m][n] token-major.
__global__ void k_gemv_f32_m(const float * W, const float * x, float * y, int k, int n, int m) {
#if defined(__clang__)
#pragma clang fp contract(off)   // same fp mode as k_gemv_wide
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const float * w = W + (size_t) row * (size_t) k;
    __shared__ float red[64 * LS1_MAX_M];

    float s[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        s[t] = 0.f;
    }
    for (int i = (int) threadIdx.x; i < k; i += (int) blockDim.x) {
        const float wv = w[i];
        for (int t = 0; t < m; ++t) {
            s[t] += wv * x[(size_t) t * (size_t) k + (size_t) i];
        }
    }
    for (int t = 0; t < m; ++t) {
        float * r = red + t * 64;
        r[threadIdx.x] = s[t];
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
            if ((int) threadIdx.x < off) {
                r[threadIdx.x] += r[threadIdx.x + off];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) n + (size_t) row] = r[0];
        }
    }
}

// k_gemv_f32_m with a compile-time column count (SUPERROC_LING3_VERIFY_MT).
template <int M>
__global__ __launch_bounds__(64) void k_gemv_f32_mt(const float * W, const float * x, float * y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)   // same fp mode as k_gemv_wide
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const float * w = W + (size_t) row * (size_t) k;
    __shared__ float red[64 * M];

    float s[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        s[t] = 0.f;
    }
#pragma unroll 8
    for (int i = (int) threadIdx.x; i < k; i += 64) {
        const float wv = w[i];
#pragma unroll
        for (int t = 0; t < M; ++t) {
            s[t] += wv * x[(size_t) t * (size_t) k + (size_t) i];
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float * r = red + t * 64;
        r[threadIdx.x] = s[t];
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
            if ((int) threadIdx.x < off) {
                r[threadIdx.x] += r[threadIdx.x + off];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) n + (size_t) row] = r[0];
        }
    }
}

// lvl_gemv_q6k_cta64_q8's m-column form. The piece's eight q words and its two
// sub-scales are decoded once per 32-value piece, then dotted with each
// column's Q8_1 piece exactly as the m = 1 kernel does.
__global__ __launch_bounds__(64) void lvl_gemv_q6k_cta64_q8_m(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int k, int n,
        int m) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const int nb32 = k >> 5;
    const uint8_t * w =
        W + (size_t) row * (size_t) (nb32 >> 3) * (size_t) LVL_Q6K_TSZ;
    __shared__ float red[LS1_MAX_M * 32];

    float s[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        s[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nb32; qb += (int) blockDim.x) {
        const int b = qb >> 3;
        const int p = qb & 7;
        const int half = p >> 2;
        const int piece = p & 3;
        const uint8_t * blk = w + (size_t) b * (size_t) LVL_Q6K_TSZ;
        const float d = ling3_fp16_to_fp32(ling3_ld16(blk + 208));
        const uint8_t * qlp =
            blk + (size_t) half * 64u + (size_t) (piece & 1) * 32u;
        const uint8_t * qhp = blk + 128u + (size_t) half * 32u;
        const int sc0 = (int) (int8_t) ling3_ld8(
            blk + 192u + (size_t) half * 8u + (size_t) (piece * 2));
        const int sc1 = (int) (int8_t) ling3_ld8(
            blk + 193u + (size_t) half * 8u + (size_t) (piece * 2));
        // The piece's weight words, decoded ONCE and reused by every column.
        int q0[4], q1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh4 = ls1_ld32(qhp + 4 * j);
            const uint32_t ql4 = ls1_ld32(qlp + 4 * j);
            const uint32_t nib0 = (piece >= 2) ? ((ql4 >> 4) & 0x0f0f0f0fu)
                                               : (ql4 & 0x0f0f0f0fu);
            const uint32_t hb0 = (qh4 >> (piece * 2)) & 0x03030303u;
            q0[j] = (int) (nib0 | (hb0 << 4));
            const uint32_t qh4b = ls1_ld32(qhp + 16 + 4 * j);
            const uint32_t ql4b = ls1_ld32(qlp + 16 + 4 * j);
            const uint32_t nib1 = (piece >= 2) ? ((ql4b >> 4) & 0x0f0f0f0fu)
                                               : (ql4b & 0x0f0f0f0fu);
            const uint32_t hb1 = (qh4b >> (piece * 2)) & 0x03030303u;
            q1[j] = (int) (nib1 | (hb1 << 4));
        }
        for (int t = 0; t < m; ++t) {
            const int8_t * xg =
                xq + (size_t) t * (size_t) k + (size_t) qb * 32u;
            int s0 = 0;
            int s1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int x0 = (int) ls1_ld32((const uint8_t *) (xg + 4 * j));
                s0 = (int) __builtin_amdgcn_sudot4(true, q0[j], true, x0, s0, false);
                s0 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x0,
                                                   s0, false);
                const int x1 = (int) ls1_ld32((const uint8_t *) (xg + 16 + 4 * j));
                s1 = (int) __builtin_amdgcn_sudot4(true, q1[j], true, x1, s1, false);
                s1 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x1,
                                                   s1, false);
            }
            const float dd = d * xd[(size_t) t * (size_t) nb32 + (size_t) qb];
            s[t] += ((dd * (float) sc0) * (float) s0) +
                    ((dd * (float) sc1) * (float) s1);
        }
    }
    for (int t = 0; t < m; ++t) {
        const float tot = ls1_block_sum(s[t], red + t * 32);
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) n + (size_t) row] = 0.0f + tot;
        }
    }
}

// SUPERROC_LING3_VERIFY_MT: lvl_gemv_q6k_cta64_q8_m and k_gemv_f32_m with the
// column count a compile-time constant, so the per-column partials stay in
// registers. The text of every expression is the runtime-m kernel's.
template <int M>
__global__ __launch_bounds__(64) void lvl_gemv_q6k_cta64_q8_mt(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int k, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int row = (int) blockIdx.x;
    if (row >= n) {
        return;
    }
    const int nb32 = k >> 5;
    const uint8_t * w =
        W + (size_t) row * (size_t) (nb32 >> 3) * (size_t) LVL_Q6K_TSZ;
    __shared__ float red[M * 32];

    float s[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        s[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nb32; qb += (int) blockDim.x) {
        const int b = qb >> 3;
        const int p = qb & 7;
        const int half = p >> 2;
        const int piece = p & 3;
        const uint8_t * blk = w + (size_t) b * (size_t) LVL_Q6K_TSZ;
        const float d = ling3_fp16_to_fp32(ling3_ld16(blk + 208));
        const uint8_t * qlp =
            blk + (size_t) half * 64u + (size_t) (piece & 1) * 32u;
        const uint8_t * qhp = blk + 128u + (size_t) half * 32u;
        const int sc0 = (int) (int8_t) ling3_ld8(
            blk + 192u + (size_t) half * 8u + (size_t) (piece * 2));
        const int sc1 = (int) (int8_t) ling3_ld8(
            blk + 193u + (size_t) half * 8u + (size_t) (piece * 2));
        // The piece's weight words, decoded ONCE and reused by every column.
        int q0[4], q1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qh4 = ls1_ld32(qhp + 4 * j);
            const uint32_t ql4 = ls1_ld32(qlp + 4 * j);
            const uint32_t nib0 = (piece >= 2) ? ((ql4 >> 4) & 0x0f0f0f0fu)
                                               : (ql4 & 0x0f0f0f0fu);
            const uint32_t hb0 = (qh4 >> (piece * 2)) & 0x03030303u;
            q0[j] = (int) (nib0 | (hb0 << 4));
            const uint32_t qh4b = ls1_ld32(qhp + 16 + 4 * j);
            const uint32_t ql4b = ls1_ld32(qlp + 16 + 4 * j);
            const uint32_t nib1 = (piece >= 2) ? ((ql4b >> 4) & 0x0f0f0f0fu)
                                               : (ql4b & 0x0f0f0f0fu);
            const uint32_t hb1 = (qh4b >> (piece * 2)) & 0x03030303u;
            q1[j] = (int) (nib1 | (hb1 << 4));
        }
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const int8_t * xg =
                xq + (size_t) t * (size_t) k + (size_t) qb * 32u;
            int s0 = 0;
            int s1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int x0 = (int) ls1_ld32((const uint8_t *) (xg + 4 * j));
                s0 = (int) __builtin_amdgcn_sudot4(true, q0[j], true, x0, s0, false);
                s0 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x0,
                                                   s0, false);
                const int x1 = (int) ls1_ld32((const uint8_t *) (xg + 16 + 4 * j));
                s1 = (int) __builtin_amdgcn_sudot4(true, q1[j], true, x1, s1, false);
                s1 = (int) __builtin_amdgcn_sudot4(true, (int) 0xE0E0E0E0u, true, x1,
                                                   s1, false);
            }
            const float dd = d * xd[(size_t) t * (size_t) nb32 + (size_t) qb];
            s[t] += ((dd * (float) sc0) * (float) s0) +
                    ((dd * (float) sc1) * (float) s1);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float tot = ls1_block_sum(s[t], red + t * 32);
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) n + (size_t) row] = 0.0f + tot;
        }
    }
}

// k_moe_gate_up_swiglu<false>'s per-(token, slot) body with the plain block
// dispatcher. One CTA per (slot, row); no sharing is possible here (every pair
// has its own expert), so this is the m = 1 arithmetic under the m-row entry
// point's id/weights contract.
__global__ void k_moe_gu_m_plain(int qtype, const uint8_t * gate, const uint8_t * up,
                                 size_t rb_k, const int8_t * xq, const float * xd,
                                 const int * ids_d, float * hs, float limit,
                                 int n_used, int n_expert, int k, int n_ff,
                                 int n_slots, int * rc) {
    const int r = (int) blockIdx.x;
    const int s = r / n_ff;                  // flat (token, slot)
    const int j = r - s * n_ff;              // output row inside that expert
    const int t = s / n_used;                // which token
    __shared__ float red[LS1_MAX_M * 32];

    const int id = ids_d[s];
    const bool ok = (id >= 0 && id < n_expert);
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int8_t * xqt = xq + (size_t) t * (size_t) k;
    const float * xdt = xd + (size_t) t * (size_t) (k / 32);

    const float g = ls1_block_sum(ls1_dot_row_q8<false>(qtype, gate + base, xqt, xdt, k), red);
    const float u = ls1_block_sum(ls1_dot_row_q8<false>(qtype, up + base, xqt, xdt, k), red);
    if (threadIdx.x == 0) {
        hs[(size_t) s * (size_t) n_ff + (size_t) j] = ling3_swiglu_elem(g, u, limit);
    }
}

// k_moe_down_weighted<false>'s body over the flat slot order, m accumulators.
__global__ void k_moe_down_m_plain(int dqtype, const uint8_t * down, size_t rb_ff,
                                   const int * ids_d, const float * weights_d,
                                   const int8_t * hq, const float * hd,
                                   float * y, int n_used, int n_expert, int k,
                                   int n_ff, int n_slots, int m, int * rc) {
    const int j = (int) blockIdx.x;          // output row of the down projection
    __shared__ float red[LS1_MAX_M * 32];
    float acc[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        acc[t] = 0.f;
    }
    for (int s = 0; s < n_slots; ++s) {
        const int t = s / n_used;
        const int id = ids_d[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && threadIdx.x == 0) {
            *rc = LING3_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
        const float part = ls1_block_sum(
            ls1_dot_row_q8<false>(dqtype, down + base, hq + (size_t) s * (size_t) n_ff,
                            hd + (size_t) s * (size_t) (n_ff / 32), n_ff), red);
        if (threadIdx.x == 0) {
            acc[t] += weights_d[s] * part;
        }
    }
    for (int t = 0; t < m; ++t) {
        if (threadIdx.x == 0) {
            y[(size_t) t * (size_t) k + (size_t) j] = acc[t];
        }
    }
}

// SUPERROC_LING3_VERIFY_MT: k_moe_down_m_plain with the slots spread over
// the warps of one CTA instead of walked one after the other. One 256-thread
// CTA per output row j; warp w computes the slots w, w + 8, ... Each slot's
// partial is k_moe_down_weighted_rows' (the plain step's routed down): lane l
// sums the blocks qb = l, l + 32, ... with the same block-dot, then the same
// ls1_warp_sum. (k_moe_down_m_plain's 64-thread block sum equals that warp sum
// while n_ff / 32 <= 32: the second warp adds +0.) The partials meet in LDS
// and thread t adds its token's slots in slot order with the step's
// `acc += weights[s] * part`.
template <int QT>
__global__ __launch_bounds__(256) void k_moe_down_m_warps(const uint8_t * down, size_t rb_ff,
                                                          const int * ids_d,
                                                          const float * weights_d,
                                                          const int8_t * hq, const float * hd,
                                                          float * y, int n_used, int n_expert,
                                                          int k, int n_ff, int n_slots, int m,
                                                          int * rc) {
    const int j = (int) blockIdx.x;
    const int lane = (int) (threadIdx.x & 31);
    const int w = (int) (threadIdx.x >> 5);
    const int nb = n_ff / 32;
    const int tsz = ling3_type_size(QT);
    __shared__ float parts[LS1_MAX_M * 16];
    for (int s = w; s < n_slots; s += 8) {
        const int id = ids_d[s];
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
            *rc = LING3_ERR_ARG;
        }
        const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
        const uint8_t * drow = down + base;
        float part = 0.f;
        for (int qb = lane; qb < nb; qb += 32) {
            part += ls1_dot_blk32_q8t<false>(QT, drow + (size_t) qb * (size_t) tsz,
                                             hq + (size_t) s * (size_t) n_ff + (size_t) qb * 32,
                                             hd[(size_t) s * (size_t) nb + (size_t) qb]);
        }
        part = ls1_warp_sum(part);
        if (lane == 0) {
            parts[s] = part;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < m) {
        const int t = (int) threadIdx.x;
        float acc = 0.f;
        for (int i = 0; i < n_used; ++i) {
            const int s = t * n_used + i;
            acc += weights_d[s] * parts[s];
        }
        y[(size_t) t * (size_t) k + (size_t) j] = acc;
    }
}

// One expert (the shared expert / a dense FFN), m rows, plain quants. Each
// column's dot is k_gemv_wide_q8_cta64<false>'s block-dot called on the same
// weight block, so the per-column arithmetic is the m = 1 arithmetic; the block
// is fetched once and the remaining columns read it out of cache. Same
// per-thread block order, same ls1_block_sum, same SwiGLU and same
// `acc += weight * part` as the m = 1 shared-expert kernels.
__global__ void k_moe_gu_one_m_plain(int qtype, const uint8_t * gate,
                                     const uint8_t * up, size_t rb_k,
                                     const int8_t * xq, const float * xd,
                                     const int * ids_d, float * hs, float limit,
                                     int n_expert, int k, int n_ff, int m,
                                     int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
    for (int t = 1; t < m; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) n_ff + (size_t) j) * rb_k) : 0;
    const int tsz = ling3_type_size(qtype);
    const int nblk = k / 32;
    const uint8_t * grow = gate + base;
    const uint8_t * urow = up + base;
    float sg[LS1_MAX_M], su[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        sg[t] = 0.f;
        su[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const uint8_t * gb = grow + (size_t) qb * (size_t) tsz;
        const uint8_t * ub = urow + (size_t) qb * (size_t) tsz;
        for (int t = 0; t < m; ++t) {
            const int8_t * xqt = xq + (size_t) t * (size_t) k + (size_t) qb * 32;
            const float xdt = xd[(size_t) t * (size_t) nblk + (size_t) qb];
            sg[t] += ls1_dot_blk32_q8t<false>(qtype, gb, xqt, xdt);
            su[t] += ls1_dot_blk32_q8t<false>(qtype, ub, xqt, xdt);
        }
    }
    for (int t = 0; t < m; ++t) {
        const float g = ls1_block_sum(sg[t], red);
        const float u = ls1_block_sum(su[t], red);
        if (threadIdx.x == 0) {
            hs[(size_t) t * (size_t) n_ff + (size_t) j] = ling3_swiglu_elem(g, u, limit);
        }
    }
}

// The down half of it, `down` carrying its own type (3.2: Q4_1 while gate/up
// are Q4_0).
__global__ void k_moe_down_one_m_plain(int dqtype, const uint8_t * down,
                                       size_t rb_ff, const int * ids_d,
                                       const float * weights_d, const int8_t * hq,
                                       const float * hd, float * y, int n_expert,
                                       int k, int n_ff, int m, int * rc) {
    const int j = (int) blockIdx.x;
    __shared__ float red[32];
    const int id = ids_d[0];
    bool ok = (id >= 0 && id < n_expert);
    for (int t = 1; t < m; ++t) {
        if (ids_d[t] != id) ok = false;
    }
    if (!ok && threadIdx.x == 0) {
        *rc = LING3_ERR_ARG;
    }
    const size_t base = ok ? (((size_t) id * (size_t) k + (size_t) j) * rb_ff) : 0;
    const int tsz = ling3_type_size(dqtype);
    const int nblk = n_ff / 32;
    const uint8_t * drow = down + base;
    float part[LS1_MAX_M];
    float acc[LS1_MAX_M];
    for (int t = 0; t < LS1_MAX_M; ++t) {
        part[t] = 0.f;
        acc[t] = 0.f;
    }
    for (int qb = (int) threadIdx.x; qb < nblk; qb += (int) blockDim.x) {
        const uint8_t * db = drow + (size_t) qb * (size_t) tsz;
        for (int t = 0; t < m; ++t) {
            part[t] += ls1_dot_blk32_q8t<false>(
                dqtype, db, hq + (size_t) t * (size_t) n_ff + (size_t) qb * 32,
                hd[(size_t) t * (size_t) nblk + (size_t) qb]);
        }
    }
    for (int t = 0; t < m; ++t) {
        const float p = ls1_block_sum(part[t], red);
        if (threadIdx.x == 0) {
            acc[t] += weights_d[t] * p;
        }
    }
    if (threadIdx.x == 0) {
        for (int t = 0; t < m; ++t) {
            y[(size_t) t * (size_t) k + (size_t) j] = acc[t];
        }
    }
}

// Quantise n_tokens * k floats (token-major) into the small-m path's own Q8_1 pair.
static int ls1_quant_m(const float * x, int total, hipStream_t stream) {
    if (x == nullptr || total <= 0 || (total % 32) != 0) return LING3_ERR_ARG;
    if (total > g_cap_m || g_qs_m == nullptr || g_ds_m == nullptr) {
        if (g_qs_m) { hipFree(g_qs_m); g_qs_m = nullptr; }
        if (g_ds_m) { hipFree(g_ds_m); g_ds_m = nullptr; }
        g_cap_m = 0;
        if (hipMalloc(&g_qs_m, (size_t) total + LING3_TAIL_PAD) != hipSuccess) return LING3_ERR_HIP;
        if (hipMalloc(&g_ds_m, (size_t) (total / 32) * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            hipFree(g_qs_m); g_qs_m = nullptr; return LING3_ERR_HIP;
        }
        g_cap_m = total;
    }
    const int nb = total / 32;
    const int threads = 256;
    if (ls1_dbg()) fprintf(stderr, "  l10dbg quant_m total=%d nb=%d\n", total, nb);
    k_q8_1_quant<<<(nb + 7) / 8, threads, 0, stream>>>(x, g_qs_m, g_ds_m, nb);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("q8 quant m");
}

// Matvec of n rows against m activation columns, activations already in Q8_1.
// y is [m][n] token-major: y[t * n + row].
//
// Every decode type of the Ling-3.2-air file has an m-row form: the ROCmFP4
// pair through the codebook kernel, Q4_0 / Q4_1 / Q5_0 / Q8_0 through the plain
// block form, Q6_K through the 256-value block form. Row r of an m-row call is
// the m = 1 call on row r bit for bit.
extern "C" int ling3_gemv_q8_m(int qtype, const void * W, const int8_t * xq, const float * xd,
                               float * y, int k, int n, int m, hipStream_t stream) {
    size_t rb = ling3_row_bytes(qtype, k);
    if (!W || !xq || !xd || !y || rb == 0 || n <= 0) return LING3_ERR_ARG;
    if (m < 1 || m > LS1_MAX_M || (k % 32) != 0) return LING3_ERR_ARG;
    if (ls1_is_fp4(qtype)) {
        if (ls1_verify_mt() && m == 2) {
            k_gemv_wide_q8_mt<2><<<(unsigned) n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, xq, xd, y, k, n);
        } else if (ls1_verify_mt() && m == 3) {
            k_gemv_wide_q8_mt<3><<<(unsigned) n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, xq, xd, y, k, n);
        } else if (ls1_verify_mt() && m == 4) {
            k_gemv_wide_q8_mt<4><<<(unsigned) n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, xq, xd, y, k, n);
        } else {
            k_gemv_wide_q8_m<<<(unsigned) n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, xq, xd, y, k, n, m);
        }
    } else if (ls1_q8act_type(qtype)) {
        k_gemv_wide_q8_m_plain<<<(unsigned) n, 64, 0, stream>>>(qtype, (const uint8_t *) W, rb, xq, xd, y, k, n, m);
    } else if (qtype == LING3_Q6_K && (k % 256) == 0) {
        const uint8_t * Wb = (const uint8_t *) W;
        if (ls1_verify_mt() && m == 2) {
            lvl_gemv_q6k_cta64_q8_mt<2><<<(unsigned) n, 64, 0, stream>>>(Wb, xq, xd, y, k, n);
        } else if (ls1_verify_mt() && m == 3) {
            lvl_gemv_q6k_cta64_q8_mt<3><<<(unsigned) n, 64, 0, stream>>>(Wb, xq, xd, y, k, n);
        } else if (ls1_verify_mt() && m == 4) {
            lvl_gemv_q6k_cta64_q8_mt<4><<<(unsigned) n, 64, 0, stream>>>(Wb, xq, xd, y, k, n);
        } else {
            lvl_gemv_q6k_cta64_q8_m<<<(unsigned) n, 64, 0, stream>>>(Wb, xq, xd, y, k, n, m);
        }
    } else {
        return LING3_ERR_ARG;
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("gemv q8 m");
}

// F32 rows against m float activation columns, y[t * n + row]. The m = 1 form
// is ling3_gemv's k_gemv_wide for n <= LING3_GEMV_WIDE_MAX (the ssm_beta shape,
// n = 32); a longer n takes k_gemv_wide_gs there, whose per-row loop this does
// not restate, so it is refused rather than run in a different order.
extern "C" int ling3_gemv_f32_m(const float * W, const float * x, float * y, int k, int n,
                                int m, hipStream_t stream) {
    if (!W || !x || !y || k <= 0 || n <= 0) return LING3_ERR_ARG;
    if (m < 1 || m > LS1_MAX_M) return LING3_ERR_ARG;
    if (n > 8192) return LING3_ERR_ARG;
    if (ls1_verify_mt() && m == 2) {
        k_gemv_f32_mt<2><<<(unsigned) n, 64, 0, stream>>>(W, x, y, k, n);
    } else if (ls1_verify_mt() && m == 3) {
        k_gemv_f32_mt<3><<<(unsigned) n, 64, 0, stream>>>(W, x, y, k, n);
    } else if (ls1_verify_mt() && m == 4) {
        k_gemv_f32_mt<4><<<(unsigned) n, 64, 0, stream>>>(W, x, y, k, n);
    } else {
        k_gemv_f32_m<<<(unsigned) n, 64, 0, stream>>>(W, x, y, k, n, m);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return LING3_OK;
}

// True for every type ling3_gemv_q8_m / ling3_expert_ffn_m2 carry. Host and
// device: the verify's per-tensor gate (rocm_backend.cpp MultiWeightsSupported)
// reads it, and ling3_row_bytes still decides whether a given row length is
// readable (Q6_K needs k % 256).
extern "C" int ling3_multi_qtype_ok(int qtype) {
    return (ls1_q8act_type(qtype) || qtype == LING3_Q6_K) ? 1 : 0;
}

// Quantise-only entry. See the header for the sharing rule.
extern "C" int ling3_quant_m(const float * x, int n_tokens, int k, hipStream_t stream,
                             const int8_t ** xq, const float ** xd) {
    if (xq == nullptr || xd == nullptr) return LING3_ERR_ARG;
    if (n_tokens < 1 || n_tokens > LS1_MAX_M || k <= 0 || (k % 32) != 0) return LING3_ERR_ARG;
    const int rc = ls1_quant_m(x, n_tokens * k, stream);
    if (rc != LING3_OK) return rc;
    *xq = g_qs_m;
    *xd = g_ds_m;
    return LING3_OK;
}

// Same, but quantising m * k floats from float first.
extern "C" int ling3_gemv_m(int qtype, const void * W, const float * x, float * y,
                            int k, int n, int m, hipStream_t stream) {
    const int rc = ls1_quant_m(x, m * k, stream);
    if (rc != LING3_OK) return rc;
    return ling3_gemv_q8_m(qtype, W, g_qs_m, g_ds_m, y, k, n, m, stream);
}

// Grouped expert FFN over n_tokens * n_used (token, slot) pairs, for one token batch.
// ids_d / weights_d are DEVICE pointers, flat and indexed s = token * n_used + slot.
// y is [n_tokens][k] token-major. No sync, no host round trip.
extern "C" int ling3_expert_ffn_m(int qtype, const void * gate, const void * up,
                                 const void * down, const float * x,
                                 const int * ids_d, const float * weights_d,
                                 int n_tokens, int n_used, int n_expert,
                                 int k, int n_ff, float limit, float * y,
                                 hipStream_t stream) {
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(qtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return LING3_ERR_ARG;
    if (qtype != LING3_Q4_0_ROCMFP4 && qtype != LING3_Q4_0_ROCMFP4_FAST) return LING3_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return LING3_ERR_ARG;
    if (n_tokens < 1 || n_tokens > LS1_MAX_M || n_used <= 0 || n_expert <= 0) return LING3_ERR_ARG;
    if (k <= 0 || n_ff <= 0 || (k % 32) != 0 || (n_ff % 32) != 0) return LING3_ERR_ARG;

    const int n_slots = n_tokens * n_used;
    const size_t nn = (size_t) n_slots * (size_t) n_ff;
    if ((int) nn > ls1_moe_hs_m_cap || ls1_moe_hs_m == nullptr || ls1_moe_rc_m == nullptr) {
        if (ls1_moe_hs_m) { hipFree(ls1_moe_hs_m); ls1_moe_hs_m = nullptr; }
        if (ls1_moe_rc_m) { hipFree(ls1_moe_rc_m); ls1_moe_rc_m = nullptr; }
        ls1_moe_hs_m_cap = 0;
        if (hipMalloc(&ls1_moe_hs_m, nn * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            return LING3_ERR_HIP;
        }
        if (hipMalloc(&ls1_moe_rc_m, sizeof(int)) != hipSuccess) {
            hipFree(ls1_moe_hs_m); ls1_moe_hs_m = nullptr; return LING3_ERR_HIP;
        }
        ls1_moe_hs_m_cap = (int) nn;
        hipMemset(ls1_moe_rc_m, 0, sizeof(int));
    }

    int rc = ls1_quant_m(x, n_tokens * k, stream);
    if (rc != LING3_OK) return rc;

    k_moe_gu_m<<<(unsigned) (n_ff * n_slots), 64, 0, stream>>>(qtype, (const uint8_t *) gate,
                                                     (const uint8_t *) up, rb_k,
                                                     g_qs_m, g_ds_m, ids_d,
                                                     ls1_moe_hs_m, limit,
                                                     n_used, n_expert, k, n_ff, n_slots,
                                                     ls1_moe_rc_m);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if ((rc = ls1_chk("moe m gate/up")) != LING3_OK) return rc;

    rc = ls1_quant_m(ls1_moe_hs_m, (int) nn, stream);
    if (rc != LING3_OK) return rc;

    if (ls1_verify_mt() && n_slots <= LS1_MAX_M * 16 && n_ff <= 32 * 32) {
        k_moe_down_m_warps_fp4<<<(unsigned) k, 256, 0, stream>>>(qtype, (const uint8_t *) down,
            rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y, n_used, n_expert, k, n_ff, n_slots,
            n_tokens, ls1_moe_rc_m);
    } else {
        k_moe_down_m<<<(unsigned) k, 64, 0, stream>>>(qtype, (const uint8_t *) down, rb_ff,
                                           ids_d, weights_d, g_qs_m, g_ds_m, y,
                                           n_used, n_expert, k, n_ff, n_slots, n_tokens,
                                           ls1_moe_rc_m);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("moe m down");
}

// n_tokens == 1 and n_used != 1 stay on ling3_expert_ffn_m, so Step's
// single-token expert and the routed verify (n_used = 8) do not change.
extern "C" int ling3_expert_ffn_shared_m(int qtype, const void * gate, const void * up,
                                        const void * down, const float * x,
                                        const int * ids_d, const float * weights_d,
                                        int n_tokens, int n_used, int n_expert,
                                        int k, int n_ff, float limit, float * y,
                                        hipStream_t stream) {
    if (n_used != 1 || n_tokens <= 1) {
        return ling3_expert_ffn_m(qtype, gate, up, down, x, ids_d, weights_d,
                                 n_tokens, n_used, n_expert, k, n_ff, limit, y, stream);
    }
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(qtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return LING3_ERR_ARG;
    if (qtype != LING3_Q4_0_ROCMFP4 && qtype != LING3_Q4_0_ROCMFP4_FAST) return LING3_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return LING3_ERR_ARG;
    if (n_tokens > LS1_MAX_M || n_expert <= 0) return LING3_ERR_ARG;
    if (k <= 0 || n_ff <= 0 || (k % 32) != 0 || (n_ff % 32) != 0) return LING3_ERR_ARG;

    const size_t nn = (size_t) n_tokens * (size_t) n_ff;
    if ((int) nn > ls1_moe_hs_m_cap || ls1_moe_hs_m == nullptr || ls1_moe_rc_m == nullptr) {
        if (ls1_moe_hs_m) { hipFree(ls1_moe_hs_m); ls1_moe_hs_m = nullptr; }
        if (ls1_moe_rc_m) { hipFree(ls1_moe_rc_m); ls1_moe_rc_m = nullptr; }
        ls1_moe_hs_m_cap = 0;
        if (hipMalloc(&ls1_moe_hs_m, nn * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
            return LING3_ERR_HIP;
        }
        if (hipMalloc(&ls1_moe_rc_m, sizeof(int)) != hipSuccess) {
            hipFree(ls1_moe_hs_m); ls1_moe_hs_m = nullptr; return LING3_ERR_HIP;
        }
        ls1_moe_hs_m_cap = (int) nn;
        hipMemset(ls1_moe_rc_m, 0, sizeof(int));
    }

    int rc = ls1_quant_m(x, n_tokens * k, stream);
    if (rc != LING3_OK) return rc;

    if (ls1_verify_mt() && n_tokens == 2) {
        k_moe_gu_one_mt<2><<<(unsigned) n_ff, 64, 0, stream>>>(qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, g_qs_m, g_ds_m, ids_d, ls1_moe_hs_m, limit, n_expert, k, n_ff, ls1_moe_rc_m);
    } else if (ls1_verify_mt() && n_tokens == 3) {
        k_moe_gu_one_mt<3><<<(unsigned) n_ff, 64, 0, stream>>>(qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, g_qs_m, g_ds_m, ids_d, ls1_moe_hs_m, limit, n_expert, k, n_ff, ls1_moe_rc_m);
    } else if (ls1_verify_mt() && n_tokens == 4) {
        k_moe_gu_one_mt<4><<<(unsigned) n_ff, 64, 0, stream>>>(qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, g_qs_m, g_ds_m, ids_d, ls1_moe_hs_m, limit, n_expert, k, n_ff, ls1_moe_rc_m);
    } else {
        k_moe_gu_one_m<<<(unsigned) n_ff, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
            g_qs_m, g_ds_m, ids_d, ls1_moe_hs_m, limit, n_expert, k, n_ff, n_tokens,
            ls1_moe_rc_m);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if ((rc = ls1_chk("shared m gate/up")) != LING3_OK) return rc;

    rc = ls1_quant_m(ls1_moe_hs_m, (int) nn, stream);
    if (rc != LING3_OK) return rc;

    if (ls1_verify_mt() && n_tokens == 2) {
        k_moe_down_one_mt<2><<<(unsigned) k, 64, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y,
            n_expert, k, n_ff, ls1_moe_rc_m);
    } else if (ls1_verify_mt() && n_tokens == 3) {
        k_moe_down_one_mt<3><<<(unsigned) k, 64, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y,
            n_expert, k, n_ff, ls1_moe_rc_m);
    } else if (ls1_verify_mt() && n_tokens == 4) {
        k_moe_down_one_mt<4><<<(unsigned) k, 64, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y,
            n_expert, k, n_ff, ls1_moe_rc_m);
    } else {
        k_moe_down_one_m<<<(unsigned) k, 64, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y,
            n_expert, k, n_ff, n_tokens, ls1_moe_rc_m);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("shared m down");
}

// Grow the small-m path's hs scratch for nn floats. Same rule as the two
// entry points above: keep the larger buffer, and zero the status word on
// (re)allocation.
static int ls1_moe_m_scratch(size_t nn) {
    if ((int) nn <= ls1_moe_hs_m_cap && ls1_moe_hs_m != nullptr && ls1_moe_rc_m != nullptr) {
        return LING3_OK;
    }
    if (ls1_moe_hs_m) { hipFree(ls1_moe_hs_m); ls1_moe_hs_m = nullptr; }
    if (ls1_moe_rc_m) { hipFree(ls1_moe_rc_m); ls1_moe_rc_m = nullptr; }
    ls1_moe_hs_m_cap = 0;
    if (hipMalloc(&ls1_moe_hs_m, nn * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) {
        return LING3_ERR_HIP;
    }
    if (hipMalloc(&ls1_moe_rc_m, sizeof(int)) != hipSuccess) {
        hipFree(ls1_moe_hs_m); ls1_moe_hs_m = nullptr; return LING3_ERR_HIP;
    }
    ls1_moe_hs_m_cap = (int) nn;
    hipMemset(ls1_moe_rc_m, 0, sizeof(int));
    return LING3_OK;
}

// The two-type form of ling3_expert_ffn_m. Ling-3.2-air's routed experts are
// Q4_0 gate/up with a Q4_1 down in blocks 2-6, so an m-row FFN that read every
// weight with the gate's type would decode the down rows as the wrong format.
// `qtype` drives gate and up, `dqtype` the down projection.
//
// Same type and ROCmFP4 stays on ling3_expert_ffn_m unchanged -- that is the
// Ling-3.0-flash path. Same-type plain is the plain grouped kernels; a mixed
// FP4/plain pair is refused (ling3_multi_qtype_ok's callers check for it).
extern "C" int ling3_expert_ffn_m2(int qtype, int dqtype, const void * gate,
                                   const void * up, const void * down,
                                   const float * x, const int * ids_d,
                                   const float * weights_d, int n_tokens,
                                   int n_used, int n_expert, int k, int n_ff,
                                   float limit, float * y, hipStream_t stream) {
    if (qtype == dqtype && ls1_is_fp4(qtype)) {
        return ling3_expert_ffn_m(qtype, gate, up, down, x, ids_d, weights_d,
                                  n_tokens, n_used, n_expert, k, n_ff, limit, y, stream);
    }
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(dqtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return LING3_ERR_ARG;
    if (!ls1_q8act_type(qtype) || !ls1_q8act_type(dqtype)) return LING3_ERR_ARG;
    if (ls1_is_fp4(qtype) || ls1_is_fp4(dqtype)) return LING3_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return LING3_ERR_ARG;
    if (n_tokens < 1 || n_tokens > LS1_MAX_M || n_used <= 0 || n_expert <= 0) return LING3_ERR_ARG;
    if (k <= 0 || n_ff <= 0 || (k % 32) != 0 || (n_ff % 32) != 0) return LING3_ERR_ARG;

    const int n_slots = n_tokens * n_used;
    const size_t nn = (size_t) n_slots * (size_t) n_ff;
    int rc = ls1_moe_m_scratch(nn);
    if (rc != LING3_OK) return rc;

    rc = ls1_quant_m(x, n_tokens * k, stream);
    if (rc != LING3_OK) return rc;
    ls1_dbg_sync("m2 quant x");

    if (ls1_dbg()) {
        fprintf(stderr, "  l10dbg m2 q=%d dq=%d k=%d n_ff=%d slots=%d\n", qtype, dqtype, k, n_ff,
                n_slots);
    }
    k_moe_gu_m_plain<<<(unsigned) (n_ff * n_slots), 64, 0, stream>>>(
        qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, g_qs_m, g_ds_m,
        ids_d, ls1_moe_hs_m, limit, n_used, n_expert, k, n_ff, n_slots,
        ls1_moe_rc_m);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    ls1_dbg_sync("m2 gate/up");
    if ((rc = ls1_chk("moe m2 gate/up")) != LING3_OK) return rc;

    rc = ls1_quant_m(ls1_moe_hs_m, (int) nn, stream);
    if (rc != LING3_OK) return rc;
    ls1_dbg_sync("m2 quant hs");

    if (ls1_verify_mt() && n_slots <= LS1_MAX_M * 16 && n_ff <= 32 * 32 &&
        (dqtype == LING3_Q4_0 || dqtype == LING3_Q4_1 || dqtype == LING3_Q5_0 ||
         dqtype == LING3_Q8_0)) {
#define LS1_DOWNW(QT) k_moe_down_m_warps<QT><<<(unsigned) k, 256, 0, stream>>>( \
            (const uint8_t *) down, rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y, n_used, \
            n_expert, k, n_ff, n_slots, n_tokens, ls1_moe_rc_m)
        if (dqtype == LING3_Q4_0) LS1_DOWNW(LING3_Q4_0);
        else if (dqtype == LING3_Q4_1) LS1_DOWNW(LING3_Q4_1);
        else if (dqtype == LING3_Q5_0) LS1_DOWNW(LING3_Q5_0);
        else LS1_DOWNW(LING3_Q8_0);
#undef LS1_DOWNW
    } else {
        k_moe_down_m_plain<<<(unsigned) k, 64, 0, stream>>>(
            dqtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y,
            n_used, n_expert, k, n_ff, n_slots, n_tokens, ls1_moe_rc_m);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    ls1_dbg_sync("m2 down");
    return ls1_chk("moe m2 down");
}

// The two-type form of ling3_expert_ffn_shared_m: the shared expert (n_used =
// 1) or a dense FFN, gate/up under `qtype` and the down projection under
// `dqtype`.
extern "C" int ling3_expert_ffn_shared_m2(int qtype, int dqtype, const void * gate,
                                          const void * up, const void * down,
                                          const float * x, const int * ids_d,
                                          const float * weights_d, int n_tokens,
                                          int n_used, int n_expert, int k, int n_ff,
                                          float limit, float * y, hipStream_t stream) {
    if (qtype == dqtype && ls1_is_fp4(qtype)) {
        return ling3_expert_ffn_shared_m(qtype, gate, up, down, x, ids_d, weights_d,
                                         n_tokens, n_used, n_expert, k, n_ff, limit,
                                         y, stream);
    }
    if (n_used != 1 || n_tokens <= 1) {
        return ling3_expert_ffn_m2(qtype, dqtype, gate, up, down, x, ids_d, weights_d,
                                   n_tokens, n_used, n_expert, k, n_ff, limit, y, stream);
    }
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(dqtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return LING3_ERR_ARG;
    if (!ls1_q8act_type(qtype) || !ls1_q8act_type(dqtype)) return LING3_ERR_ARG;
    if (ls1_is_fp4(qtype) || ls1_is_fp4(dqtype)) return LING3_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return LING3_ERR_ARG;
    if (n_tokens > LS1_MAX_M || n_expert <= 0) return LING3_ERR_ARG;
    if (k <= 0 || n_ff <= 0 || (k % 32) != 0 || (n_ff % 32) != 0) return LING3_ERR_ARG;

    const size_t nn = (size_t) n_tokens * (size_t) n_ff;
    int rc = ls1_moe_m_scratch(nn);
    if (rc != LING3_OK) return rc;

    rc = ls1_quant_m(x, n_tokens * k, stream);
    if (rc != LING3_OK) return rc;
    ls1_dbg_sync("shared quant x");

    k_moe_gu_one_m_plain<<<(unsigned) n_ff, 64, 0, stream>>>(
        qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k, g_qs_m, g_ds_m,
        ids_d, ls1_moe_hs_m, limit, n_expert, k, n_ff, n_tokens, ls1_moe_rc_m);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    ls1_dbg_sync("shared gate/up");
    if ((rc = ls1_chk("shared m2 gate/up")) != LING3_OK) return rc;

    rc = ls1_quant_m(ls1_moe_hs_m, (int) nn, stream);
    if (rc != LING3_OK) return rc;
    ls1_dbg_sync("shared quant hs");

    k_moe_down_one_m_plain<<<(unsigned) k, 64, 0, stream>>>(
        dqtype, (const uint8_t *) down, rb_ff, ids_d, weights_d, g_qs_m, g_ds_m, y,
        n_expert, k, n_ff, n_tokens, ls1_moe_rc_m);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    ls1_dbg_sync("shared down");
    return ls1_chk("shared m2 down");
}

// Variant 1 of the grouped down projection. hs is already quantised into the MoE slot.
// The FULL grouped expert FFN with the warp-per-row down kernel, so the A/B in
// the test compares like with like: the previous version of that benchmark timed
// ling3_expert_ffn_dev (gate + up + quantise + down) against the down kernel
// alone and reported 0.26x, which is a comparison of three stages with one.
extern "C" int ling3_expert_ffn_dev_tuned(int qtype, const void * gate, const void * up,
                                         const void * down, const float * x,
                                         const int * ids_d, const float * weights_d,
                                         int n_used, int n_expert, int k, int n_ff,
                                         float limit, float * y, int block,
                                         hipStream_t stream) {
    const size_t rb_k = ling3_row_bytes(qtype, k);
    const size_t rb_ff = ling3_row_bytes(qtype, n_ff);
    if (!gate || !up || !down || !x || !ids_d || !weights_d || !y) return LING3_ERR_ARG;
    if (!ls1_q8act_type(qtype)) return LING3_ERR_ARG;
    if (rb_k == 0 || rb_ff == 0) return LING3_ERR_ARG;
    if (n_used <= 0 || n_expert <= 0 || k <= 0 || n_ff <= 0) return LING3_ERR_ARG;
    if ((k % 32) != 0 || (n_ff % 32) != 0 || block < 32) return LING3_ERR_ARG;

    const size_t nn = (size_t) n_used * (size_t) n_ff;
    if ((int) nn > ls1_moe_hs_cap || ls1_moe_hs == nullptr || ls1_moe_rc == nullptr) {
        if (ls1_moe_hs) { hipFree(ls1_moe_hs); ls1_moe_hs = nullptr; }
        if (ls1_moe_rc) { hipFree(ls1_moe_rc); ls1_moe_rc = nullptr; }
        ls1_moe_hs_cap = 0;
        if (hipMalloc(&ls1_moe_hs, nn * sizeof(float) + LING3_TAIL_PAD) != hipSuccess) return LING3_ERR_HIP;
        if (hipMalloc(&ls1_moe_rc, sizeof(int)) != hipSuccess) {
            hipFree(ls1_moe_hs); ls1_moe_hs = nullptr; return LING3_ERR_HIP;
        }
        ls1_moe_hs_cap = (int) nn;
        hipMemset(ls1_moe_rc, 0, sizeof(int));
    }
    int rc = ling3_quant_q8(x, k, LS1_SLOT_FFN_X, stream);
    if (rc != LING3_OK) return rc;
    const int8_t * xq = g_qs[LS1_SLOT_FFN_X];
    const float * xd = g_ds[LS1_SLOT_FFN_X];

    // One CTA per (slot, row): the kernel takes its slot from blockIdx / n_ff, so the
    // grid is exactly n_ff * n_used (n_ff need not be a multiple of 64).
    if (ls1_is_fp4(qtype)) {
        k_moe_gate_up_swiglu<true><<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
            ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, ls1_moe_rc);
    } else {
        k_moe_gate_up_swiglu<false><<<(unsigned) n_ff * (unsigned) n_used, 64, 0, stream>>>(
            qtype, (const uint8_t *) gate, (const uint8_t *) up, rb_k,
            ids_d, xq, xd, ls1_moe_hs, limit, n_ff, n_expert, k, ls1_moe_rc);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    if ((rc = ls1_chk("moe gate/up")) != LING3_OK) return rc;
    rc = ling3_quant_q8(ls1_moe_hs, (int) nn, LS1_SLOT_MOE_H, stream);
    if (rc != LING3_OK) return rc;
    const int nwarps = block >> 5;
    if (ls1_is_fp4(qtype)) {
        k_moe_down_weighted_rows<true><<<ls1_gemv_blocks(k, nwarps), block, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
            g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H], y, n_used, n_expert, k, n_ff,
            1 << 20, ls1_moe_rc);
    } else {
        k_moe_down_weighted_rows<false><<<ls1_gemv_blocks(k, nwarps), block, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
            g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H], y, n_used, n_expert, k, n_ff,
            1 << 20, ls1_moe_rc);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("moe down rows tuned");
}

extern "C" int ling3_expert_ffn_dev_rows(int qtype, const void * down,
                                         const int * ids_d, const float * weights_d,
                                         int n_used, int n_expert, int k, int n_ff,
                                         float * y, int block, hipStream_t stream) {
    const size_t rb_ff = ling3_row_bytes(qtype, n_ff);
    if (!down || !ids_d || !weights_d || !y || rb_ff == 0 || block < 32) return LING3_ERR_ARG;
    const int nwarps = block >> 5;
    if (ls1_is_fp4(qtype)) {
        k_moe_down_weighted_rows<true><<<ls1_gemv_blocks(k, nwarps), block, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
            g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H], y, n_used, n_expert, k, n_ff,
            1 << 20, ls1_moe_rc);
    } else {
        k_moe_down_weighted_rows<false><<<ls1_gemv_blocks(k, nwarps), block, 0, stream>>>(
            qtype, (const uint8_t *) down, rb_ff, ids_d, weights_d,
            g_qs[LS1_SLOT_MOE_H], g_ds[LS1_SLOT_MOE_H], y, n_used, n_expert, k, n_ff,
            1 << 20, ls1_moe_rc);
    }
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls1_chk("moe down rows");
}

// Read the small-m path's status word and clear it. Blocking; one call per verify batch.
extern "C" int ling3_expert_ffn_m_check(void) {
    if (ls1_moe_rc_m == nullptr) return LING3_OK;
    int rc = LING3_OK;
    if (hipMemcpy(&rc, ls1_moe_rc_m, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
        return LING3_ERR_HIP;
    }
    hipMemset(ls1_moe_rc_m, 0, sizeof(int));
    return rc;
}

// Test-only: the small-m path's hs scratch.
extern "C" int ling3_moe_hs_m_peek(float * out, int n) {
    if (ls1_moe_hs_m == nullptr || n <= 0) return -1;
    return hipMemcpy(out, ls1_moe_hs_m, (size_t) n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess ? 0 : -1;
}
