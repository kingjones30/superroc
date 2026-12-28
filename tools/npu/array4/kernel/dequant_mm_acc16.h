// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: MIT
//
// Changed by Super Roc: our 4-bit levels (decode_codes.h); one build, two kinds of result.

// 4-bit x bfp16 matmul, one core = 128 m x 128 n of a 512 x 1024 round, y_acc in bf16 between k slices.
//
// A round row pair (even core below, odd core above) shares the 128 weight rows of its column: 4 weight blocks
// (32 rows x 256 k each) per 256 k slice. Blocks 0 and 2 arrive in the even tile (qw_e), blocks 1 and 3 in the
// odd tile (qw_o), one block at a time. Each core dequantises its k half of every block (even: k 0-127, odd:
// k 128-255) into its own tile, as 4 half regions [kt 16][n8 4] of transposed bfp16 tiles, and both cores then
// multiply their own 128 x rows by all 128 n: kt 0-15 come from the even tile, kt 16-31 from the odd tile.
//
// x arrives already in bfp16: one chunk = one m8 row group x 256 k = [kt 32] A tiles of 72 B.
// y_acc: bf16 [m8 16][n8 16][64], lanes [r 8][n 8]; fp32 inside a k slice (the MMUL accumulators), bf16 between.
#pragma once
#include "aie_kernel_utils.h"
#include "lut_based_ops.h"
#include "common.hpp"
#include "decode_codes.h"

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int qw_prod_lock = 2;
constexpr int qw_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;
constexpr int sync_lock = 6;

static constexpr int HALF_REGION = 16 * 4 * TILE_BYTES;   // [kt 16][n8 4] = 4608 B
static constexpr int M8_GROUPS = 16;                      // 128 m rows per core
static constexpr int Y_ROW_GROUP = 16 * 64;               // one m8 group of y_acc: 16 n8 tiles (elements)
static constexpr int Y_CHUNK = 4 * Y_ROW_GROUP;           // one output DMA chunk: 4 m8 groups (elements)

// The lock intrinsics carry no memory attribute, so the compiler treats each acquire / release as touching
// all memory and does not move buffer loads or stores across it (this Peano cannot lower inline asm fences).

static inline __attribute__((always_inline)) aie::accum<accfloat, 64> acc_ld(const bf16 *p) {
    return aie::accum<accfloat, 64>(aie::load_v<64>(p));
}
static inline __attribute__((always_inline)) void acc_st(bf16 *p, const aie::accum<accfloat, 64> &c) {
    aie::store_v(p, c.template to_vector<bf16>());
}

// one m8 x chunk ([kt 32] A tiles) against the 4 blocks of the k slice; y8 = y_acc of the m8 group, the k
// halves in the order (x0, wh[2b]), (x1, wh[2b + 1]): x0 / x1 = the 16 A tiles of a k half, wh[2b + i] = the
// matching half region of block b. Out of line: inlined into the slice loop it spills (241 vs 172 bundles per
// 128 MMULs); a zero-initialised variant spills too, so the first k slice clears y8 in memory instead
// (zero_group). One body for both cores (a per-core template spilled on the odd core: 185 vs 172 bundles).
static __attribute__((noinline)) void
mac14u(bf16 *__restrict y8, const uint8 *__restrict x0, const uint8 *__restrict x1, const uint8 *const *__restrict wh) {
    AIE_LOOP_RANGE(4, 4)
    for (int b = 0; b < 4; b++) {
        bf16 *y = y8 + b * 4 * 64;
        aie::accum<accfloat, 64> c0 = acc_ld(y), c1 = acc_ld(y + 64), c2 = acc_ld(y + 128), c3 = acc_ld(y + 192);
        {
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x0);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wh[2 * b]);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; k++) {
                auto a = xs.pop();
                auto b0 = ws.pop(); auto b1 = ws.pop(); auto b2 = ws.pop(); auto b3 = ws.pop();
                c0 = mac_8x8_8x8T(a, b0, c0); c1 = mac_8x8_8x8T(a, b1, c1);
                c2 = mac_8x8_8x8T(a, b2, c2); c3 = mac_8x8_8x8T(a, b3, c3);
            }
        }
        {
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x1);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wh[2 * b + 1]);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; k++) {
                auto a = xs.pop();
                auto b0 = ws.pop(); auto b1 = ws.pop(); auto b2 = ws.pop(); auto b3 = ws.pop();
                c0 = mac_8x8_8x8T(a, b0, c0); c1 = mac_8x8_8x8T(a, b1, c1);
                c2 = mac_8x8_8x8T(a, b2, c2); c3 = mac_8x8_8x8T(a, b3, c3);
            }
        }
        acc_st(y, c0); acc_st(y + 64, c1); acc_st(y + 128, c2); acc_st(y + 192, c3);
    }
}

// rendezvous of the two cores of the row pair (sync lock 6 of both tiles)
template <bool EVEN>
static inline __attribute__((always_inline)) void pair_barrier() {
    if constexpr (EVEN) _up_lock_release(sync_lock, 1);
    else _down_lock_release(sync_lock, 1);
    _lock_acquire(sync_lock, 1);
}

// qw buffer of block parity p (0: even tile, 1: odd tile), seen from this core
template <bool EVEN, int P>
static inline __attribute__((always_inline)) void qw_acquire() {
    if constexpr (EVEN == (P == 0)) _lock_acquire(qw_cons_lock, 1);
    else if constexpr (EVEN) _up_lock_acquire(qw_cons_lock, 1);
    else _down_lock_acquire(qw_cons_lock, 1);
}
template <bool EVEN, int P>
static inline __attribute__((always_inline)) void qw_release() {
    if constexpr (EVEN == (P == 0)) _lock_release(qw_prod_lock, 1);
    else if constexpr (EVEN) _up_lock_release(qw_prod_lock, 1);
    else _down_lock_release(qw_prod_lock, 1);
}

static inline __attribute__((always_inline)) void zero_group(bf16 *__restrict y) {
    const aie::vector<bf16, 64> z = aie::zeros<bf16, 64>();
    for (int i = 0; i < Y_ROW_GROUP; i += 64) aie::store_v(y + i, z);
}

// act 5, GLU feeding a following mm: tiles 0-7 of an m8 group hold 64 up channels, tiles 8-15 the gate channels of
// the same hidden channels; silu(gate) * up of the 64 hidden channels of every m8 group leave as the 8
// bfp16 x tiles (72 B, [r 8][k 8]) that mm reads. The memtile sends row t of n8 tile n of a group (16 B) to byte
// 256 t + 16 n of the group's 2 KB in DDR, so unit m (16 B) of the 576 B goes to tile m % 16, row m / 16 and the
// tiles arrive contiguous at the start of each 2 KB. s = 576 B scratch (16 B aligned).
static __attribute__((noinline)) void glu_bfp_inplace(bf16 *__restrict y, uint8 *__restrict s) {
    constexpr int V = 64;
    for (int g = 0; g < 4; g++) {
        bf16 *u = y + g * Y_ROW_GROUP;
        {
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)s);
            for (int t = 0; t < 8; t += 4) {
                aie::vector<bf16, V> g0 = aie::load_v<V>(u + (t + 8) * V), u0 = aie::load_v<V>(u + t * V);
                aie::vector<bf16, V> g1 = aie::load_v<V>(u + (t + 9) * V), u1 = aie::load_v<V>(u + (t + 1) * V);
                aie::vector<bf16, V> g2 = aie::load_v<V>(u + (t + 10) * V), u2 = aie::load_v<V>(u + (t + 2) * V);
                aie::vector<bf16, V> g3 = aie::load_v<V>(u + (t + 11) * V), u3 = aie::load_v<V>(u + (t + 3) * V);
                aie::vector<bf16, V> s0 = getSiluBf16_nonLUT<V>(g0), s1 = getSiluBf16_nonLUT<V>(g1);
                aie::vector<bf16, V> s2 = getSiluBf16_nonLUT<V>(g2), s3 = getSiluBf16_nonLUT<V>(g3);
                so << ::to_v64bfp16ebs8(aie::mul(u0, s0));
                so << ::to_v64bfp16ebs8(aie::mul(u1, s1));
                so << ::to_v64bfp16ebs8(aie::mul(u2, s2));
                so << ::to_v64bfp16ebs8(aie::mul(u3, s3));
            }
        }
        uint8 *yb = (uint8 *)u;
#pragma clang loop unroll(full)
        for (int m = 0; m < 36; m++) aie::store_v(yb + 128 * (m % 16) + 16 * (m / 16), aie::load_v<16>(s + 16 * m));
    }
}

// scratch: 576 B for act 5 (the decoder's table: free after the k loop)
static inline __attribute__((always_inline)) void act_inplace(bf16 *__restrict y, int act, uint8 *scratch) {
    if (act == 5) glu_bfp_inplace(y, scratch);
}

template <bool EVEN>
static inline __attribute__((always_inline)) void
dequant_mm_acc16(bf16 *y_acc, uint8 *x_ping, uint8 *x_pong, uint8 *qw_e, uint8 *qw_o,
                 uint8 *w_e, uint8 *w_o, int *K_div_k, int *rtp_act, bf16 *tab_a) {
    // every conversion of the call (scale/min products, w and y narrowing) rounds to nearest even; the mode
    // is put back before returning
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    // The two cores of a pair run roughly in step: the even core takes the k halves in the order even tile, odd
    // tile, the odd core the other way round, so that mostly each core reads the w half region of a different tile
    // instead of both contending for the same memory.
    const uint8 *w_first = EVEN ? w_e : w_o, *w_second = EVEN ? w_o : w_e;
    constexpr int x_first = EVEN ? 0 : 16 * TILE_BYTES, x_second = 16 * TILE_BYTES - x_first;
    const uint8 *wh[8];
    for (int b = 0; b < 4; b++) { wh[2 * b] = w_first + b * HALF_REGION; wh[2 * b + 1] = w_second + b * HALF_REGION; }
    uint8 *w_mine = EVEN ? w_e : w_o;
    constexpr int kh = EVEN ? 0 : 1;
    bool is_x_ping = false;   // 16 chunks per k slice: false at every call start

    // the host writes the RTPs while this core may already wait in its next call, so K_div_k is read only
    // once the first weights of the dispatch have arrived
    int k_slices = 1;
    int k = 0;
    do {
        qw_acquire<EVEN, 0>();
        if (k == 0) k_slices = ((volatile int *)K_div_k)[0];
        dq_half2(w_mine + 0 * HALF_REGION, qw_e, kh, tab_a);
        qw_release<EVEN, 0>();
        qw_acquire<EVEN, 1>();
        dq_half2(w_mine + 1 * HALF_REGION, qw_o, kh, tab_a);
        qw_release<EVEN, 1>();
        // both cores hold their credit of blocks 0 / 1 before either takes one of blocks 2 / 3 (same buffers)
        pair_barrier<EVEN>();
        qw_acquire<EVEN, 0>();
        dq_half2(w_mine + 2 * HALF_REGION, qw_e, kh, tab_a);
        qw_release<EVEN, 0>();
        qw_acquire<EVEN, 1>();
        dq_half2(w_mine + 3 * HALF_REGION, qw_o, kh, tab_a);
        qw_release<EVEN, 1>();
        // Barrier A: both k halves of all 4 blocks are written
        pair_barrier<EVEN>();

        for (int g = 0; g < M8_GROUPS; g++) {
            // the previous call's output DMA has sent this chunk of y_acc before the first slice overwrites it
            if (k == 0) {
                if ((g & 3) == 0) _lock_acquire(y_prod_lock, 1);
                zero_group(y_acc + g * Y_ROW_GROUP);
            }
            _lock_acquire(x_cons_lock, 1);
            is_x_ping = !is_x_ping;
            const uint8 *xc = is_x_ping ? x_ping : x_pong;
            pair_barrier<EVEN>();
            mac14u(y_acc + g * Y_ROW_GROUP, xc + x_first, xc + x_second, wh);
            _lock_release(x_prod_lock, 1);
        }
        // Barrier B: neither core reads the w half regions any more
        pair_barrier<EVEN>();
        k += 1;
    } while (k < k_slices);

    const int act = rtp_act[0];
    for (int c = 0; c < M8_GROUPS / 4; c++) {
        act_inplace(y_acc + c * Y_CHUNK, act, (uint8 *)tab_a);
        _lock_release(y_cons_lock, 1);
    }
    aie::set_rounding(kernel_rnd);
}
