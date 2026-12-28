// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: MIT
//
// Changed by Super Roc: the block holds our 4-bit levels with one scale per 32
// weights, already in the order the multiplication reads them.
#pragma once
#include <aie_api/aie.hpp>  // The loop hints come with aie_kernel_utils.h.

#ifndef SUPERROC_STEP_SET
#define SUPERROC_STEP_SET 1
#endif

static constexpr int TILE_BYTES = 72;                     // one bfp16 8x8 tile

// One block holds 32 rows x 256 columns in 4,736 bytes: scales bf16 [group 8][row 32], codes [kt 32][row tile 4]
// [row 8][k 8] with two codes per byte (the lower one first), 128 bytes unused. That is the order of the B tiles, so
// that no core has to sort them. dq_half2 turns its half kh of the columns into a half region [kt 16][n8 4] of
// transposed bfp16 B tiles (lane n * 8 + k = row 8 j + n).
//
// A code stands for a level of the step set this image is built for
// (SUPERROC_STEP_SET, one set per image; the tables are in README.md).
// CodeToBf16 turns a code into the bf16 number kCodeBias + level, built as a
// bit pattern because shuffles, minimum and maximum share one slot, and
// weight = scale (kCodeBias + level) - kCodeBias scale, exact in fp32. Every
// kCodeBias + level lies in [128, 256), where bf16 numbers stand one apart,
// so each level is exact: for set 2, 192 + 20 and 192 - 20 are 212 and 172,
// both in that range with mantissas 84 and 44 of the 128 that fit.

// Table of a group: [row tile 4][64], the scale of row 8 j + n in lane n * 8 + k.
static inline __attribute__((always_inline)) void
scale_table(bf16 *__restrict tab, const bf16 *__restrict sc) {
    const aie::vector<bf16, 32> s = aie::load_v<32>(sc);
    auto v2 = aie::interleave_zip(s, s, 1);
    auto v4a = aie::interleave_zip(v2.first, v2.first, 1);
    auto v4b = aie::interleave_zip(v2.second, v2.second, 1);
    auto v8a = aie::interleave_zip(v4a.first, v4a.first, 1);
    auto v8b = aie::interleave_zip(v4a.second, v4a.second, 1);
    auto v8c = aie::interleave_zip(v4b.first, v4b.first, 1);
    auto v8d = aie::interleave_zip(v4b.second, v4b.second, 1);
    aie::store_v(tab + 0 * 64, aie::concat(v8a.first, v8a.second));
    aie::store_v(tab + 1 * 64, aie::concat(v8b.first, v8b.second));
    aie::store_v(tab + 2 * 64, aie::concat(v8c.first, v8c.second));
    aie::store_v(tab + 3 * 64, aie::concat(v8d.first, v8d.second));
}

#if SUPERROC_STEP_SET == 1
// Codes 0..14 for -10 -8 -6 -4 -3 -2 -1 0 1 2 3 4 6 8 10 (README.md). This
// set's decode_groups stands below as it was when its program was tested on
// the array; written like the others it gives the same numbers from other
// machine code.
#elif SUPERROC_STEP_SET == 2
// Codes 0..15 for -20 -16 -12 -10 -7 -5 -3 -1 1 3 5 7 10 12 16 20:
// level + 20 = 2 code + 2 min(code, 2) + bump(3, 4) + bump(11, 12)
// + 2 max(code - 13, 0), a bump(a, b) being max(min(code, b) - a, 0).
static constexpr float kCodeBias = 148.0F;
static inline __attribute__((always_inline)) aie::vector<bf16, 64>
CodeToBf16(const aie::vector<uint8, 64> &c) {
    const aie::vector<uint8, 64> high = aie::broadcast<uint8, 64>(0x43);
    const aie::vector<uint8, 64> two = aie::broadcast<uint8, 64>(2), three = aie::broadcast<uint8, 64>(3);
    const aie::vector<uint8, 64> four = aie::broadcast<uint8, 64>(4), eleven = aie::broadcast<uint8, 64>(11);
    const aie::vector<uint8, 64> twelve = aie::broadcast<uint8, 64>(12), thirteen = aie::broadcast<uint8, 64>(13);
    aie::vector<uint8, 64> low = aie::add(c, c);
    const aie::vector<uint8, 64> head = aie::min(c, two);
    low = aie::add(low, aie::add(head, head));
    low = aie::add(low, aie::maxdiff(aie::min(c, four), three));
    low = aie::add(low, aie::maxdiff(aie::min(c, twelve), eleven));
    const aie::vector<uint8, 64> tail = aie::maxdiff(c, thirteen);
    low = aie::add(low, aie::add(tail, tail));
    return aie::vector_cast<bf16>(aie::concat(aie::interleave_zip(low, high, 1)));
}
#elif SUPERROC_STEP_SET == 3
// Codes 0..14 for -8 -6 -5 -4 -3 -2 -1 0 1 2 3 4 5 6 8:
// level + 8 = code + min(code, 1) + max(code - 13, 0), four operations.
static constexpr float kCodeBias = 136.0F;
static inline __attribute__((always_inline)) aie::vector<bf16, 64>
CodeToBf16(const aie::vector<uint8, 64> &c) {
    const aie::vector<uint8, 64> high = aie::broadcast<uint8, 64>(0x43);
    const aie::vector<uint8, 64> one = aie::broadcast<uint8, 64>(1), thirteen = aie::broadcast<uint8, 64>(13);
    aie::vector<uint8, 64> low = aie::add(c, aie::min(c, one));
    low = aie::add(low, aie::maxdiff(c, thirteen));
    return aie::vector_cast<bf16>(aie::concat(aie::interleave_zip(low, high, 1)));
}
#elif SUPERROC_STEP_SET == 4
// Codes 0..14 for -12 -8 -6 -4 -3 -2 -1 0 1 2 3 4 6 8 12:
// level + 12 = 2 code + 2 min(code, 1) - bump(3, 11) + 2 max(code - 13, 0).
static constexpr float kCodeBias = 140.0F;
static inline __attribute__((always_inline)) aie::vector<bf16, 64>
CodeToBf16(const aie::vector<uint8, 64> &c) {
    const aie::vector<uint8, 64> high = aie::broadcast<uint8, 64>(0x43);
    const aie::vector<uint8, 64> one = aie::broadcast<uint8, 64>(1), three = aie::broadcast<uint8, 64>(3);
    const aie::vector<uint8, 64> eleven = aie::broadcast<uint8, 64>(11), thirteen = aie::broadcast<uint8, 64>(13);
    aie::vector<uint8, 64> low = aie::add(c, c);
    const aie::vector<uint8, 64> head = aie::min(c, one);
    low = aie::add(low, aie::add(head, head));
    low = aie::sub(low, aie::maxdiff(aie::min(c, eleven), three));
    const aie::vector<uint8, 64> tail = aie::maxdiff(c, thirteen);
    low = aie::add(low, aie::add(tail, tail));
    return aie::vector_cast<bf16>(aie::concat(aie::interleave_zip(low, high, 1)));
}
#else
#error SUPERROC_STEP_SET is 1, 2, 3 or 4
#endif

#if SUPERROC_STEP_SET == 1
// two groups: 32 tiles of 32 bytes of codes, tab = their two tables
static inline __attribute__((always_inline)) void
decode_groups(aie::block_vector_output_buffer_stream<bfp16ebs8, 64> &wo, const uint8 *__restrict qs, const bf16 *__restrict tab) {
    const aie::vector<uint8, 64> c3 = aie::broadcast<uint8, 64>(3), c11 = aie::broadcast<uint8, 64>(11);
    const aie::vector<uint8, 64> high = aie::broadcast<uint8, 64>(0x43);
    const bfloat16 bias = 138.0f;
    // the four row tiles, four times over, then the second table
    dims_3d_t walk = dims_3d_from_steps(4, 64, 4, 0, 4 * 64);
    const bf16 *__restrict row = tab;
    AIE_LOOP_RANGE(32, 32)
    for (unsigned i = 0; i < 32; i++) {
        const aie::vector<bf16, 64> scale = aie::load_v<64>(row);
        row = add_3d_ptr(row, walk);
        const aie::vector<uint8, 64> c = aie::unpack(aie::vector_cast<uint4>(aie::load_v<32>(qs)));
        qs += 32;
        // 10 + level = 2 code - max(min(code, 11) - 3, 0)
        const aie::vector<uint8, 64> low = aie::sub(aie::add(c, c), aie::maxdiff(aie::min(c, c11), c3));
        const aie::vector<bf16, 64> q = aie::vector_cast<bf16>(aie::concat(aie::interleave_zip(low, high, 1)));
        wo << ::to_v64bfp16ebs8(aie::msc(aie::mul(q, scale), scale, bias));
    }
}
#else
// two groups: 32 tiles of 32 bytes of codes, tab = their two tables
static inline __attribute__((always_inline)) void
decode_groups(aie::block_vector_output_buffer_stream<bfp16ebs8, 64> &wo, const uint8 *__restrict qs, const bf16 *__restrict tab) {
    const bfloat16 bias = kCodeBias;
    // the four row tiles, four times over, then the second table
    dims_3d_t walk = dims_3d_from_steps(4, 64, 4, 0, 4 * 64);
    const bf16 *__restrict row = tab;
    AIE_LOOP_RANGE(32, 32)
    for (unsigned i = 0; i < 32; i++) {
        const aie::vector<bf16, 64> scale = aie::load_v<64>(row);
        row = add_3d_ptr(row, walk);
        const aie::vector<uint8, 64> c = aie::unpack(aie::vector_cast<uint4>(aie::load_v<32>(qs)));
        qs += 32;
        const aie::vector<bf16, 64> q = CodeToBf16(c);
        wo << ::to_v64bfp16ebs8(aie::msc(aie::mul(q, scale), scale, bias));
    }
}
#endif

static __attribute__((noinline)) void
dq_half2(uint8 *__restrict out, const uint8 *__restrict blk, int kh, bf16 *__restrict tab) {
    constexpr int QS_G = 16 * 32;   // one group's codes
    const bf16 *sc = (const bf16 *)blk + kh * 4 * 32;
    const uint8 *qs = blk + 512 + kh * 4 * QS_G;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)out);
#pragma clang loop unroll(disable)
    for (int g = 0; g < 4; g += 2) {
        scale_table(tab, sc + g * 32);
        scale_table(tab + 256, sc + (g + 1) * 32);
        decode_groups(wo, qs + g * QS_G, tab);
    }
}
