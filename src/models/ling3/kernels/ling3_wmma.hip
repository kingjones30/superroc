// ling3_wmma.hip — W8A8 int8-WMMA GEMM for the ROCmFP4 and the ggml
// Q4_0 / Q8_0 / Q5_0 / Q6_K prefills.
// See ling3_wmma.hpp for the design and the contracts.
//
// Structure follows superroc's WKQuantA8BlockedWmmaGEMMKernel
// (src/models/qwen/hip/kernels/prefill_quant_gemm.hpp) — the kernel superroc's
// Qwen prefill runs on this exact GPU — reduced to what Ling needs:
//   * WaveSize 64 (the w64 builtin superroc's TryLaunchQuantPrefillWave64 uses),
//     raw __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64 — NOT rocWMMA/CK, which
//     silently no-op WMMA on gfx1151 under ROCm 7.2 (CK #3724).
//   * PerHalfScale = true, HasOffset = false: ROCmFP4's dual e[0]/e[1]
//     16-element scales are exactly the kernel's per-half-scale machinery;
//     for the FAST type the second half reuses e[0]. The ggml types share it:
//     every one of them stores one scale per 16-element sub-block.
//   * weights decoded -> int8 in registers by a per-type loader with
//     fp4_sub16's contract (16 codes + one float scale per 16-element
//     sub-block), selected by k_wmma_grp's weight-type template parameter:
//     the fork's Codebook10 perm for ROCmFP4
//     (rocmfp4_get_low_int_from_codebook_16, rocmfp4_hip_codebook.cuh; the
//     perm's selector order was verified exhaustively on this box), and the
//     plain ggml block layouts for Q4_0 / Q8_0 / Q5_0 / Q6_K / Q4_1
//     (Ling-3.2-air:
//     routed experts, KDA q/k/v, f_a/g_a, attn_output, shared/dense down, MLA
//     q, LM head). Nothing is repacked at load — the GGUF stays packed for
//     the decode path.
//   * activations pre-quantised to the 704-byte tiled Q8_1 layout by
//     ling3_wmma_quant (superroc's QuantizeActivationToQ8_1Kernel plus the
//     Q8_1 sum sidecar: 16 token scales, then 32 per-16 sums. Q4_1's
//     additive minimum is the one type that reads the sums; the shared
//     stride keeps one tile layout for every type).
//   * out-of-range rows / k-blocks are clamped and their scale zeroed by a
//     multiply (superroc opt-c179): bit-identical to zero-filling the operands,
//     and every load stays inside a real block of a real row.
//   * the epilogue writes straight from the WMMA accumulator registers:
//     with our y layout (slot/token-major, y[j*n + r]) lane (sub_lane,
//     half_id) of element l owns C(row = (WS/16)*l + half_id, tok =
//     sub_lane) — the same ownership superroc's scratch dance implements — so
//     no LDS round trip and no wave barrier are needed.
//
// Instantiations (tile <BM, BN, BK, WM, WN, WaveSize>, weight type Wt*):
//   * grouped MoE: <64, 16, 2|4|8, 4, 1, 64> — 64 weight rows x 16 slots x k
//     (Q4_0: <128, 16, 2|4|8, 4, 1, 64>, the 128-row tile for both expert
//     shapes; see GrpTile<WtQ4_0>).
//     Real routing (512 experts, 8 used) gives ~13 slots per used expert, so
//     a 16-wide token tile is the "2x the mean bucket" rule; the launch grid
//     is exactly the tiles the per-group counts imply (RW3 step 1's MoE-aware
//     grid, built in from the start), flattened through the grp_zp prefix so
//     no block is ever dispatched unused.
//   * dense: <128, 64, 2, 4, 1, 64> for the KDA/MLA-out/shared/dense
//     projections.

#include "src/core/amd/wmma.hpp"
#include "ling3_wmma.hpp"
#include "src/core/hip_launch_check.hpp"

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <cstdlib>

#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace ls3w {

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;

constexpr int kActTileTokens = 16;
// One activation tile: 16 tokens x 32 int8 codes (512 B), 16 fp32 token
// scales (64 B), then the Q8_1 sum sidecar: 32 fp32, [token * 2 + half] =
// dx * sum16(qx) of that 16-element half (128 B). Q4_1's additive minimum
// needs the sidecar (its K-loop term is m(row, sub) * s16(token, sub)); the
// other types never read it, but the stride is shared.
constexpr int kActTileBytes = LING3_WMMA_ACT_TILE_BYTES;
constexpr int kActScaleOffset = 512;
constexpr int kActSumOffset = 576;
static_assert(kActTileBytes == kActSumOffset + 32 * 4,
              "tile = codes + scales + the 32 per-16 sums");

// ---------------------------------------------------------------------------
// FP4 -> int8 decode of one 16-element sub-block (the fork's Codebook10).
// ---------------------------------------------------------------------------
// Byte layout of one 32-element block (both ROCmFP4 types):
//   bytes 0..15 : 32 packed nibbles, element i = byte i&15, low nibble for
//                 i < 16, high nibble for i >= 16
//   byte 16     : ue4m3 half-scale of elements 0..15
//   byte 17     : type 100: half-scale of elements 16..31; type 101: absent.
// `sub16` indexes 16-element sub-blocks of the ROW; sub16 & 1 selects the
// half. The 16-byte qs load is a memcpy from inside the block and cannot
// walk off the row; the scale bytes are read at block offsets 16/17, which
// every block of both types has.
__device__ __forceinline__ void fp4_sub16(int fast, const uint8_t * __restrict__ row,
                                         int sub16, int32x4_t & q, float & scale) {
    const int tsz = fast ? 17 : 18;
    const int b = sub16 >> 1;
    const int half = sub16 & 1;
    const uint8_t * blk = row + (size_t) b * (size_t) tsz;

    uint32_t packed[4];
    __builtin_memcpy(packed, blk, 16);

    const uint32_t values0 = SUPERROC_FP4_STEPS.code[0];
    const uint32_t values1 = SUPERROC_FP4_STEPS.code[1];
    const uint32_t values2 = SUPERROC_FP4_STEPS.code[2];
    const uint32_t values3 = SUPERROC_FP4_STEPS.code[3];

    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // One nibble per byte, in element order: half 0 keeps the low
        // nibbles (elements 0..15 of the block), half 1 shifts the high
        // nibbles down (elements 16..31).
        const uint32_t nib = half ? (packed[i] >> 4) : packed[i];
        const uint32_t v_low = __builtin_amdgcn_perm(values1, values0,
                                                     nib & 0x07070707u);
        const uint32_t v_high = __builtin_amdgcn_perm(values3, values2,
                                                     nib & 0x07070707u);
        const uint32_t mask = 0x03020100u | ((nib & 0x08080808u) >> 1);
        w[i] = __builtin_amdgcn_perm(v_high, v_low, mask);
    }
    __builtin_memcpy(&q, w, 16);
    scale = ling3_ue4m3_half(blk[16 + ((half != 0 && !fast) ? 1 : 0)]);
}

// ---------------------------------------------------------------------------
// One aligned 16-bit load for the ggml block headers. Every ggml block these
// loaders decode has an even byte size (Q4_0 18, Q4_1 20, Q5_0 22, Q8_0 34,
// Q6_K 210) and ling3_row_bytes is a whole number of blocks, so with rows
// starting at row_bytes multiples a block's fp16 scale (offset 0; 208 for
// Q6_K) and Q4_1's m (offset 2) are 2-byte aligned. ling3_ld16 reads its two
// bytes through volatile pointers, so neither can be merged or widened; that
// measured as the whole Q4_0-vs-FP4 gap (132 vs 171 GB/s at the same
// bytes, 3862 vs 2984 us/call). The ggml loaders below use this instead; the
// FP4 block (17 B) keeps its byte loads.
// ---------------------------------------------------------------------------
static_assert(18 % 2 == 0 && 20 % 2 == 0 && 22 % 2 == 0 && 34 % 2 == 0 &&
                  210 % 2 == 0,
              "ggml block sizes are even: their fp16 headers are 2-byte aligned");
__device__ __forceinline__ uint16_t ld16_even(const uint8_t * __restrict__ p) {
    uint16_t h;
    __builtin_memcpy(&h, p, 2);
    return h;
}

// ---------------------------------------------------------------------------
// ggml Q4_0 / Q8_0 / Q5_0 / Q6_K -> int8 decode of one 16-element sub-block,
// with fp4_sub16's contract: `sub16` indexes 16-element sub-blocks of the ROW
// (sub16 >> 1 is the 32-element block for Q4_0/Q8_0/Q5_0, sub16 >> 4 the
// 256-element block for Q6_K); the 16 codes land in q's bytes in element
// order (signed int8) and the ONE scale they share in dw. Layouts and values
// are ggml-quants.c dequantize_row_{q4_0,q8_0,q5_0,q6_K}, i.e. the same
// decoded values ling3_elem produces for these types.
// ---------------------------------------------------------------------------
// block_q4_0: fp16 d | qs[16] (18 B). Element i < 16 is the low nibble of
// qs[i], element 16 + i the high nibble; int8 = nibble - 8; scale d.
__device__ __forceinline__ void q4_0_sub16(const uint8_t * __restrict__ row,
                                           int sub16, int32x4_t & q, float & dw) {
    const uint8_t * blk = row + (size_t) (sub16 >> 1) * 18u;
    const int half = sub16 & 1;

    uint32_t packed[4];
    __builtin_memcpy(packed, blk + 2, 16);

    // The same two-level byte table as fp4_sub16, holding nibble - 8:
    // nibble & 7 selects the entry, nibble & 8 the table half.
    constexpr uint32_t values0 = 0xfbfaf9f8u;   // -8, -7, -6, -5
    constexpr uint32_t values1 = 0xfffefdfcu;   // -4, -3, -2, -1
    constexpr uint32_t values2 = 0x03020100u;   //  0,  1,  2,  3
    constexpr uint32_t values3 = 0x07060504u;   //  4,  5,  6,  7

    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t nib = half ? (packed[i] >> 4) : packed[i];
        const uint32_t v_low = __builtin_amdgcn_perm(values1, values0,
                                                     nib & 0x07070707u);
        const uint32_t v_high = __builtin_amdgcn_perm(values3, values2,
                                                      nib & 0x07070707u);
        const uint32_t mask = 0x03020100u | ((nib & 0x08080808u) >> 1);
        w[i] = __builtin_amdgcn_perm(v_high, v_low, mask);
    }
    __builtin_memcpy(&q, w, 16);
    dw = ling3_fp16_to_fp32(ld16_even(blk));
}

// block_q8_0: fp16 d | qs[32] int8 (34 B). The codes are the bytes themselves.
__device__ __forceinline__ void q8_0_sub16(const uint8_t * __restrict__ row,
                                           int sub16, int32x4_t & q, float & dw) {
    const uint8_t * blk = row + (size_t) (sub16 >> 1) * 34u;
    __builtin_memcpy(&q, blk + 2 + (sub16 & 1) * 16, 16);
    dw = ling3_fp16_to_fp32(ld16_even(blk));
}

// block_q5_0: fp16 d | qh[4] | qs[16] (22 B). Element i takes nibble i of qs
// (low for i < 16, high for i >= 16) and its 5th bit from qh bit i; int8 =
// (nibble | bit << 4) - 16, i.e. the 5-bit value with bit 4 as its sign bit.
// Byte-wise: the fifth bits sit at every 4th position of one 16-bit word,
// which no per-byte perm or multiply spreads in fewer ops than this.
__device__ __forceinline__ void q5_0_sub16(const uint8_t * __restrict__ row,
                                           int sub16, int32x4_t & q, float & dw) {
    const uint8_t * blk = row + (size_t) (sub16 >> 1) * 22u;
    const int half = sub16 & 1;

    uint8_t qs[16];
    __builtin_memcpy(qs, blk + 6, 16);
    // the 16 fifth-bits of this sub-block, bit j <-> element j
    const uint32_t qh = ling3_ld16(blk + 2 + half * 2);

    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = i * 4 + j;
            const int nib = half ? (qs[e] >> 4) : (qs[e] & 0xf);
            const int bit = (int) ((qh >> e) & 1u);
            v |= ((uint32_t) ((nib | (bit << 4)) - 16) & 0xffu) << (8 * j);
        }
        w[i] = v;
    }
    __builtin_memcpy(&q, w, 16);
    dw = ling3_fp16_to_fp32(ld16_even(blk));
}

// block_q6_K: ql[128] | qh[64] | int8 scales[16] | fp16 d (210 B), 256
// elements in two 128-element halves. Within a half, element 32*p + l
// (p = piece 0..3, l = 0..31) is (low nibble of ql[l + 32*(p&1)] for p < 2,
// high nibble for p >= 2) | (qh[l] >> 2p & 3) << 4, minus 32, with scale
// d * scales[8*half + 2p + l/16]. So the 16-element sub-block sb of a block
// (0..15) is (half = sb >> 3, p = (sb >> 1) & 3, l/16 = sb & 1).
__device__ __forceinline__ void q6_k_sub16(const uint8_t * __restrict__ row,
                                           int sub16, int32x4_t & q, float & dw) {
    const uint8_t * blk = row + (size_t) (sub16 >> 4) * 210u;
    const int sb = sub16 & 15;
    const int half = sb >> 3;
    const int piece = (sb >> 1) & 3;
    const int is = sb & 1;

    uint8_t lo[16];
    uint8_t hi[16];
    __builtin_memcpy(lo, blk + half * 64 + is * 16 + ((piece & 1) ? 32 : 0), 16);
    __builtin_memcpy(hi, blk + 128 + half * 32 + is * 16, 16);

    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = i * 4 + j;
            const int nib = (piece >= 2) ? (lo[e] >> 4) : (lo[e] & 0xf);
            const int hbits = (hi[e] >> (piece * 2)) & 3;
            v |= ((uint32_t) ((nib | (hbits << 4)) - 32) & 0xffu) << (8 * j);
        }
        w[i] = v;
    }
    __builtin_memcpy(&q, w, 16);
    dw = ling3_fp16_to_fp32(ld16_even(blk + 208)) *
         (float) (int8_t) blk[192 + half * 8 + piece * 2 + is];
}

// block_q4_1: fp16 d | fp16 m | qs[16] (20 B). Element i < 16 is the low
// nibble of qs[i], element 16 + i the high nibble; value = nibble * d + m
// (ggml dequantize_row_q4_1, the same decoded value ling3_q4_1_value gives).
// The loader yields the UNSIGNED nibble 0..15 as the int8 code and d as dw;
// the additive m is a second per-16 value the tag hands out separately
// (q4_1_m16) because the K loop applies it as m * sum(activation), not as a
// per-code product.
__device__ __forceinline__ void q4_1_sub16(const uint8_t * __restrict__ row,
                                           int sub16, int32x4_t & q, float & dw) {
    const uint8_t * blk = row + (size_t) (sub16 >> 1) * 20u;
    const int half = sub16 & 1;

    uint32_t packed[4];
    __builtin_memcpy(packed, blk + 4, 16);

    // q4_0_sub16's two-level table with the bias removed: the low table holds
    // 0..7 and the high table 8..15, so the same bit-3 select yields the
    // plain nibble.
    constexpr uint32_t values0 = 0x03020100u;   //  0,  1,  2,  3
    constexpr uint32_t values1 = 0x07060504u;   //  4,  5,  6,  7
    constexpr uint32_t values2 = 0x0b0a0908u;   //  8,  9, 10, 11
    constexpr uint32_t values3 = 0x0f0e0d0cu;   // 12, 13, 14, 15

    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t nib = half ? (packed[i] >> 4) : packed[i];
        const uint32_t v_low = __builtin_amdgcn_perm(values1, values0,
                                                     nib & 0x07070707u);
        const uint32_t v_high = __builtin_amdgcn_perm(values3, values2,
                                                      nib & 0x07070707u);
        const uint32_t mask = 0x03020100u | ((nib & 0x08080808u) >> 1);
        w[i] = __builtin_amdgcn_perm(v_high, v_low, mask);
    }
    __builtin_memcpy(&q, w, 16);
    dw = ling3_fp16_to_fp32(ld16_even(blk));
}

// Q4_1's additive per-16 minimum (block offset 2), the value the K loop
// multiplies by the activation's per-16 sum.
__device__ __forceinline__ void q4_1_m16(const uint8_t * __restrict__ row,
                                         int sub16, float & m) {
    const uint8_t * blk = row + (size_t) (sub16 >> 1) * 20u;
    m = ling3_fp16_to_fp32(ld16_even(blk + 2));
}

// ---------------------------------------------------------------------------
// Weight types of k_wmma_grp (its last template parameter): each binds the
// row loader the fetch stage calls. `fast` is ROCmFP4's dual/FAST switch and
// stays a run-time kernel argument, so the FP4 instantiation is unchanged
// (both ROCmFP4 types share it); every other loader ignores it.
// ---------------------------------------------------------------------------
struct WtFp4 {
    static constexpr bool kHasOffset = false;
    __device__ __forceinline__ static void sub16(const uint8_t * __restrict__ row,
                                                 int sub16, int32x4_t & q,
                                                 float & dw, int fast) {
        fp4_sub16(fast, row, sub16, q, dw);
    }
};
struct WtQ4_0 {
    static constexpr bool kHasOffset = false;
    __device__ __forceinline__ static void sub16(const uint8_t * __restrict__ row,
                                                 int sub16, int32x4_t & q,
                                                 float & dw, int) {
        q4_0_sub16(row, sub16, q, dw);
    }
};
struct WtQ8_0 {
    static constexpr bool kHasOffset = false;
    __device__ __forceinline__ static void sub16(const uint8_t * __restrict__ row,
                                                 int sub16, int32x4_t & q,
                                                 float & dw, int) {
        q8_0_sub16(row, sub16, q, dw);
    }
};
struct WtQ5_0 {
    static constexpr bool kHasOffset = false;
    __device__ __forceinline__ static void sub16(const uint8_t * __restrict__ row,
                                                 int sub16, int32x4_t & q,
                                                 float & dw, int) {
        q5_0_sub16(row, sub16, q, dw);
    }
};
struct WtQ6_K {
    static constexpr bool kHasOffset = false;
    __device__ __forceinline__ static void sub16(const uint8_t * __restrict__ row,
                                                 int sub16, int32x4_t & q,
                                                 float & dw, int) {
        q6_k_sub16(row, sub16, q, dw);
    }
};
struct WtQ4_1 {
    static constexpr bool kHasOffset = true;
    __device__ __forceinline__ static void sub16(const uint8_t * __restrict__ row,
                                                 int sub16, int32x4_t & q,
                                                 float & dw, int) {
        q4_1_sub16(row, sub16, q, dw);
    }
    __device__ __forceinline__ static void m16(const uint8_t * __restrict__ row,
                                               int sub16, float & m) {
        q4_1_m16(row, sub16, m);
    }
};

// Grouped-launch row tile per weight type. Q4_0 takes the 128-row tile; every
// other type keeps BM 64. BK stays the LING3_MOE_V2 choice for every type:
// BK changes the -ffast-math accumulator reassociation (see MoeV2), so the
// tile must not force it if the production arithmetic is to stay identical.
// BN stays 16 (the grouping's token tile is unchanged), so only grid.x's row
// tiling differs.
constexpr int kQ4_0GroupedBM = 128;
template <typename Wt>
struct GrpTile {
    static constexpr int BM = 64;
};
template <>
struct GrpTile<WtQ4_0> {
    static constexpr int BM = kQ4_0GroupedBM;
};

__device__ __forceinline__ int32x4_t wmma_w64(int32x4_t a, int32x4_t b, int32x4_t c) {
    return SR_WMMA_I8_64(true, a, true, b, c, true);
}

// ---------------------------------------------------------------------------
// activation quantiser: one warp per (row, 32-block), superroc's
// QuantizeActivationToQ8_1Kernel (max-abs/127, roundf) into the 704-byte
// tile layout (codes | token scales | the 32 per-16 sums), at the (possibly
// group-remapped) destination tile.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_q8_quant(
        const float * __restrict__ x, const int * __restrict__ x_rows,
        const int * __restrict__ dest, int8_t * __restrict__ q8,
        int n_rows, int num_blocks) {
    const long long w =
        (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= (long long) n_rows * num_blocks) {
        return;
    }
    const int r = (int) (w / num_blocks);
    const int blk = (int) (w % num_blocks);
    const int lane = (int) threadIdx.x & 31;
    const int src = x_rows != nullptr ? x_rows[r] : r;
    const int dp = dest != nullptr ? dest[r] : r;
    const int k = num_blocks * 32;
    const float val = x[(size_t) src * (size_t) k + (size_t) blk * 32 + lane];
    float max_abs = fabsf(val);
    // Width 32 explicitly: this file compiles with -mwavefrontsize64 (the
    // WMMA builtin needs it), where the two-argument form would reduce
    // across the whole 64-lane wave and mix two work items.
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off, 32));
    }
    const float d = max_abs / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int8_t q = (int8_t) roundf(val * id);

    // tile[(k-half * 256) + (token * 16) + element-within-16], scale at
    // tile+512 + token*4 — superroc's StoreQ8ActLane.
    int8_t * tile =
        q8 + ((size_t) ((dp >> 4) * num_blocks + blk) * (size_t) kActTileBytes);
    tile[((lane >> 4) * 256) + ((dp & 15) * 16) + (lane & 15)] = q;
    if (lane == 0) {
        reinterpret_cast<float *>(tile + kActScaleOffset)[dp & 15] = d;
    }
    // Q8_1 "s" sidecar: this 16-element half's sum of int8 codes, times the
    // 32-block scale. Lanes 0..15 hold elements 0..15 and lanes 16..31 hold
    // 16..31, so the 16 lanes of a half reduce among themselves (shfl width
    // 16 -- a width-32 reduce would mix the halves). Lane (lane & 15) == 0
    // of each half stores it at [token * 2 + half] -- the s16 that Q4_1's
    // K loop multiplies by the weight block's m.
    int qsum = (int) q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        qsum += __shfl_xor(qsum, off, 16);
    }
    if ((lane & 15) == 0) {
        reinterpret_cast<float *>(tile + kActSumOffset)[(dp & 15) * 2 +
                                                        (lane >> 4)] =
            d * (float) qsum;
    }
}
// NOTE (measured, see the unit gate): this file compiles with -ffast-math,
// and on gfx11 that lowers `max_abs / 127.0f` to a reciprocal multiply --
// the same compiled form as superroc's own QuantizeActivationToQ8_1Kernel and
// The shipped ling3_gemv_q8 quantizer (same flags), 1 ulp from the exact
// division. The quantise arithmetic is otherwise the same recipe verbatim
// (max|x| per 32, d = max/127, q = roundf(x/d)). Deterministic: same binary,
// same bytes.

// ---------------------------------------------------------------------------
// SUPERROC_LING3_PF_FUSE_SWIGLU: the routed swiglu and the Q8_1
// quantise of its output in one pass over the slots. The float fed to the
// reduce/round is ling3_swiglu_elem(gate, up, limit) -- the same call the
// separate k_swiglu pass makes on the same two floats -- and the tile bytes
// are written by k_q8_quant's expressions verbatim, so the resulting Q8_1
// tiles are bit-identical; the only change is that the intermediate float row
// is never stored and read back. gate_rows is the same row map ling3_wmma_quant
// takes (nullptr = identity; the routed use is identity because eg / eu are
// slot-major); dest is the quant destination tile slot (slot_dest).
__global__ __launch_bounds__(256) void k_swiglu_q8_quant(
        const float * __restrict__ gate, const float * __restrict__ up,
        const int * __restrict__ gate_rows, const int * __restrict__ dest,
        int8_t * __restrict__ q8, int n_rows, int num_blocks, float limit) {
    const long long w =
        (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= (long long) n_rows * num_blocks) {
        return;
    }
    const int r = (int) (w / num_blocks);
    const int blk = (int) (w % num_blocks);
    const int lane = (int) threadIdx.x & 31;
    const int src = gate_rows != nullptr ? gate_rows[r] : r;
    const int dp = dest != nullptr ? dest[r] : r;
    const int k = num_blocks * 32;
    const size_t at = (size_t) src * (size_t) k + (size_t) blk * 32 + lane;
    const float val = ling3_swiglu_elem(gate[at], up[at], limit);
    float max_abs = fabsf(val);
    // Width 32 explicitly, as in k_q8_quant (this file is wavefront-64).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off, 32));
    }
    const float d = max_abs / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int8_t q = (int8_t) roundf(val * id);

    int8_t * tile =
        q8 + ((size_t) ((dp >> 4) * num_blocks + blk) * (size_t) kActTileBytes);
    tile[((lane >> 4) * 256) + ((dp & 15) * 16) + (lane & 15)] = q;
    if (lane == 0) {
        reinterpret_cast<float *>(tile + kActScaleOffset)[dp & 15] = d;
    }
    int qsum = (int) q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        qsum += __shfl_xor(qsum, off, 16);
    }
    if ((lane & 15) == 0) {
        reinterpret_cast<float *>(tile + kActSumOffset)[(dp & 15) * 2 +
                                                        (lane >> 4)] =
            d * (float) qsum;
    }
}

// ---------------------------------------------------------------------------
// the GEMM kernel
// ---------------------------------------------------------------------------
// `Gran` (SUPERROC_LING3_PF_BK4_GRAN) stages a BK-4 group in two 2-sub-block
// granules instead of all four at once: the shared arrays and the register
// prefetch halve (LDS 22,784 -> 11,392 B, VGPR 201 -> ~101 at <128,16,4>, so
// 2 -> 5 blocks/CU).  The accumulator still gets one += per 32-block with the
// same per-element fma shape (mul dw0*c0, fmac dw1*c1, fmac dx -- the
// disassembly of both instantiations) and in the same sequence as the BK-4
// kernel it replaces: that kernel's unrolled loop adds its four k-blocks in
// the order 3, 1, 2, 0 (the compiler's schedule under -ffast-math, not the
// source's ascending one), so the granules are staged as (3, 1) then (2, 0).
// The outer step is the granule, so the pipeline (commit / sync / prefetch /
// consume / sync) runs once per two k-blocks; `BK` keeps its meaning for every
// other tile choice.
template <int BM, int BN, int BK, int WM, int WN, int WaveSize, typename Wt,
          bool Gran = false>
__global__ __launch_bounds__(WM * WN * WaveSize, 1) void k_wmma_grp(
        int fast, const uint8_t * __restrict__ W, size_t row_bytes,
        size_t expert_stride, const int * __restrict__ grp_expert,
        const int * __restrict__ grp_off, const int * __restrict__ grp_cnt,
        const int * __restrict__ grp_zp, int n_groups, int m,
        const int8_t * __restrict__ x_blocks, float * __restrict__ y,
        const float * __restrict__ y_scale, int k, int n) {
    static_assert(WaveSize == 64 && WM * WN == 4, "w64 instantiation only");
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
    static_assert(!Gran || BK == 4, "the granule order is the compiled BK-4 sequence");
    constexpr int kThreads = WM * WN * WaveSize;
    constexpr int kAcc = 256 / WaveSize;
    constexpr int kStageBK = Gran ? 2 : BK;
    // Q4_1 (Wt::kHasOffset): the tag also loads a per-16 additive minimum m
    // that the K loop applies as m * s16. The shared arrays only grow for
    // that instantiation, so every other type keeps its LDS footprint (and
    // every resource number) exactly.
    constexpr bool kOffW = Wt::kHasOffset;
    constexpr int kRowTiles = BM / 16;
    constexpr int kTokTiles = BN / 16;
    constexpr int kWaveRowTiles = kRowTiles / WM;
    constexpr int kWaveTokTiles = kTokTiles / WN;
    constexpr int kStageWaves = kThreads / 32;
    static_assert(kTokTiles <= kStageWaves);
    constexpr int kStageTiles = 1;
    constexpr int kFetchUnits = BM * kStageBK;
    constexpr int kPrefetch = (kFetchUnits + kThreads - 1) / kThreads;
    constexpr bool kPartialFetch = (kPrefetch * kThreads) != kFetchUnits;

    const int num_kb = k / 32;

    // ---- which (group, token-tile) this block is ----
    int expert, off, cnt, z, act_tile0;
    if (grp_zp != nullptr) {
        // swap so the inner-loop grid dim carries the row tile.
        // binary search the 16-token-tile prefix for this block's group;
        // grp_zp[g] <= blockIdx.y < grp_zp[g+1]
        int lo = 0;
        int hi = n_groups;
        const int bflat = (int) blockIdx.y;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (grp_zp[mid] <= bflat) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const int g = lo;
        z = bflat - grp_zp[g];
        expert = grp_expert[g];
        off = grp_off[g];
        cnt = grp_cnt[g];
        act_tile0 = grp_zp[g] + z * kTokTiles;
    } else {
        // dense (LING3_WMMA_GEMM_DENSE) launch transposed; z uses blockIdx.y.
        z = (int) blockIdx.y;
        expert = 0;
        off = 0;
        cnt = m;
        act_tile0 = z * kTokTiles;
    }
    const int t_local = z * BN;   // group-local token base of this block
    if (t_local >= cnt) {
        return;   // the grouped grid is exact; this is dense-tail safety only
    }
    const uint8_t * Wg = W + (size_t) expert * expert_stride;

    const int tid = (int) threadIdx.x;
    const int wave_id = tid / WaveSize;
    const int lane_id = tid % WaveSize;
    const int stage_wave = tid >> 5;
    const int stage_lane = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int wave_row = wave_id / WN;
    const int wave_tok = wave_id % WN;

    // row tiles are now the inner-loop grid dim.
    const size_t r_block = (size_t) blockIdx.x * (size_t) BM;

    float acc[kWaveRowTiles][kWaveTokTiles][kAcc];
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
            for (int l = 0; l < kAcc; ++l) {
                acc[i][j][l] = 0.0f;
            }
        }
    }

    __shared__ int32x4_t s_a[kStageBK][kRowTiles][32];
    __shared__ float s_dw[kStageBK][2][kRowTiles][16 + (kOffW ? 16 : 0)];
    __shared__ int32x4_t s_b[kStageBK][kTokTiles][32];
    __shared__ float s_dx[kStageBK][kTokTiles][16 + (kOffW ? 32 : 0)];

    // ---- persistent weight-row pointers (clamped, opt-c179) ----
    const uint8_t * w_row[kPrefetch];
    float row_live[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
        const int idx = (p * kThreads) + tid;
        const bool unit_live = !kPartialFetch || idx < kFetchUnits;
        const int idx_c = unit_live ? idx : 0;
        const int r = (int) r_block + (idx_c / kStageBK);
        const int r_c = (r < n) ? r : (n - 1);
        w_row[p] = Wg + (size_t) r_c * row_bytes;
        row_live[p] = (r < n && unit_live) ? 1.0f : 0.0f;
    }

    // ---- activation tile pointers for this block's token span ----
    // One 16-token tile per (block, k-block); a BN-block covers kTokTiles
    // consecutive group-local tiles starting at act_tile0.
    int b_tile[kStageTiles];
    const int8_t * b_base[kStageTiles];
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
        b_tile[t] = stage_wave + (t * kStageWaves);
        b_base[t] = (b_tile[t] < kTokTiles)
                        ? x_blocks + (size_t) (act_tile0 + b_tile[t]) *
                                          (size_t) num_kb * (size_t) kActTileBytes
                        : x_blocks;
    }

    int32x4_t r_q0[kPrefetch];
    int32x4_t r_q1[kPrefetch];
    float r_dw0[kPrefetch];
    float r_dw1[kPrefetch];
    int32x4_t r_b[kStageTiles][kStageBK];
    float r_dx[kStageTiles][kStageBK];
    // Q4_1 only (never touched by the other tags): the additive per-16 m of
    // both k halves, and the two s16 values of each staged activation k-block.
    [[maybe_unused]] float r_dm0[kOffW ? kPrefetch : 1];
    [[maybe_unused]] float r_dm1[kOffW ? kPrefetch : 1];
    [[maybe_unused]] float r_s16[kOffW ? kStageTiles : 1][kStageBK][2];

    // k-block index staged in slot i of the granule at kb0: the BK-4 group's
    // order 3, 1, 2, 0 as two pairs, {3, 1} for the first granule of the
    // group and {2, 0} for the second (Gran; otherwise the ascending slot).
    const auto slot_kb = [&](int kb0, int i) -> int {
        return Gran ? (kb0 & ~3) + ((kb0 & 3) == 0 ? 3 : 2) - 2 * (i & 1) : kb0 + i;
    };

    const auto fetch_stage = [&](int kb0) {
#pragma unroll
        for (int p = 0; p < kPrefetch; ++p) {
            const int idx = (p * kThreads) + tid;
            const int idx_c = (!kPartialFetch || idx < kFetchUnits) ? idx : 0;
            const int kb = slot_kb(kb0, idx_c % kStageBK);
            const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
            const float live = (kb < num_kb) ? row_live[p] : 0.0f;
            Wt::sub16(w_row[p], kb_c * 2, r_q0[p], r_dw0[p], fast);
            Wt::sub16(w_row[p], kb_c * 2 + 1, r_q1[p], r_dw1[p], fast);
            r_dw0[p] *= live;
            r_dw1[p] *= live;
            if constexpr (kOffW) {
                // same clamp + zero-out discipline as the block scales
                Wt::m16(w_row[p], kb_c * 2, r_dm0[p]);
                Wt::m16(w_row[p], kb_c * 2 + 1, r_dm1[p]);
                r_dm0[p] *= live;
                r_dm1[p] *= live;
            }
        }
#pragma unroll
        for (int t = 0; t < kStageTiles; ++t) {
            if (b_tile[t] >= kTokTiles) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < kStageBK; ++i) {
                const int kb = slot_kb(kb0, i);
                const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
                const int8_t * tile =
                    b_base[t] + (size_t) kb_c * (size_t) kActTileBytes;
                // 16 bytes per lane: lanes 0..15 read the k-half-0 tokens,
                // 16..31 the k-half-1 tokens (the tile's code area).
                r_b[t][i] = reinterpret_cast<const int32x4_t *>(tile)[stage_lane];
                const float live_k = (kb < num_kb) ? 1.0f : 0.0f;
                r_dx[t][i] = live_k *
                             reinterpret_cast<const float *>(
                                 tile + kActScaleOffset)[lane_id & 15];
                if constexpr (kOffW) {
                    // the tile's Q8_1 sums, [token * 2 + half]
                    const float * sums =
                        reinterpret_cast<const float *>(tile + kActSumOffset);
                    r_s16[t][i][0] = live_k * sums[(lane_id & 15) * 2 + 0];
                    r_s16[t][i][1] = live_k * sums[(lane_id & 15) * 2 + 1];
                }
            }
        }
    };

    const auto commit_stage = [&]() {
#pragma unroll
        for (int p = 0; p < kPrefetch; ++p) {
            const int idx = (p * kThreads) + tid;
            if constexpr (kPartialFetch) {
                if (idx >= kFetchUnits) {
                    continue;
                }
            }
            const int rr = idx / kStageBK;
            const int kk = idx % kStageBK;
            const int rs = rr / 16;
            const int rl = rr % 16;
            // w64 D-fragment lane ownership (superroc, verbatim)
            const int slot = (rl % 4) * 4 + rl / 4;
            s_a[kk][rs][rl] = r_q0[p];
            s_a[kk][rs][16 + rl] = r_q1[p];
            s_dw[kk][0][rs][slot] = r_dw0[p];
            s_dw[kk][1][rs][slot] = r_dw1[p];
            if constexpr (kOffW) {
                // m rides the same D-fragment slot as the block scale: the
                // K loop reads row (4*l + half_id) of the tile at index
                // slot = (rl % 4) * 4 + rl / 4.
                s_dw[kk][0][rs][16 + slot] = r_dm0[p];
                s_dw[kk][1][rs][16 + slot] = r_dm1[p];
            }
        }
#pragma unroll
        for (int t = 0; t < kStageTiles; ++t) {
            if (b_tile[t] >= kTokTiles) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < kStageBK; ++i) {
                s_b[i][b_tile[t]][stage_lane] = r_b[t][i];
                if (stage_lane < 16) {
                    s_dx[i][b_tile[t]][stage_lane] = r_dx[t][i];
                    if constexpr (kOffW) {
                        s_dx[i][b_tile[t]][16 + stage_lane] = r_s16[t][i][0];
                        s_dx[i][b_tile[t]][32 + stage_lane] = r_s16[t][i][1];
                    }
                }
            }
        }
    };

    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += kStageBK) {
        commit_stage();
        __syncthreads();
        if (kb0 + kStageBK < num_kb) {
            fetch_stage(kb0 + kStageBK);
        }

#pragma unroll
        for (int kb = 0; kb < kStageBK; ++kb) {
            int32x4_t a0[kWaveRowTiles];
            int32x4_t a1[kWaveRowTiles];
            float dw0[kWaveRowTiles][kAcc];
            float dw1[kWaveRowTiles][kAcc];
#pragma unroll
            for (int i = 0; i < kWaveRowTiles; ++i) {
                const int rs = (wave_row * kWaveRowTiles) + i;
                a0[i] = s_a[kb][rs][sub_lane];
                a1[i] = s_a[kb][rs][16 + sub_lane];
#pragma unroll
                for (int l = 0; l < kAcc; ++l) {
                    dw0[i][l] = s_dw[kb][0][rs][(half_id * kAcc) + l];
                    dw1[i][l] = s_dw[kb][1][rs][(half_id * kAcc) + l];
                }
            }
#pragma unroll
            for (int j = 0; j < kWaveTokTiles; ++j) {
                const int ts = (wave_tok * kWaveTokTiles) + j;
                const int32x4_t b0 = s_b[kb][ts][sub_lane];
                const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
                const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
                for (int i = 0; i < kWaveRowTiles; ++i) {
                    int32x4_t c0{};
                    int32x4_t c1{};
                    c0 = wmma_w64(a0[i], b0, c0);
                    c1 = wmma_w64(a1[i], b1, c1);
#pragma unroll
                    for (int l = 0; l < kAcc; ++l) {
                        // fork semantics per 32-block:
                        //   db * (e0 * sumi0 + e1 * sumi1)
                        acc[i][j][l] += (dw0[i][l] * dx) * (float) c0[l] +
                                        (dw1[i][l] * dx) * (float) c1[l];
                    }
                    if constexpr (kOffW) {
                        // Q4_1 only: value = q * d + m, so the 16-element
                        // half contributes sum(q) * m * d = m * s16 with s16
                        // the tile's per-half sum. Same per-32-block +=.
                        const int rsl = (wave_row * kWaveRowTiles) + i;
                        const float s0 = s_dx[kb][ts][16 + sub_lane];
                        const float s1 = s_dx[kb][ts][32 + sub_lane];
#pragma unroll
                        for (int l = 0; l < kAcc; ++l) {
                            const int o = half_id * kAcc + l;
                            acc[i][j][l] += s_dw[kb][0][rsl][16 + o] * s0 +
                                            s_dw[kb][1][rsl][16 + o] * s1;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // ---- epilogue: straight from the accumulator registers ----
    // Lane (sub_lane, half_id) of accumulator element l owns
    // C(row = (WaveSize/16)*l + half_id, tok = sub_lane) of its wave's
    // 16x16 tile — the ownership superroc's scratch dance implements, written
    // here directly because y is slot/token-major already.
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
            const int ts = (wave_tok * kWaveTokTiles) + j;
#pragma unroll
            for (int l = 0; l < kAcc; ++l) {
                const int row = (int) r_block + rs * 16 +
                               ((WaveSize / 16) * l) + half_id;
                const int tok = t_local + ts * 16 + sub_lane;
                if (row < n && tok < cnt) {
                    const size_t jrow = (size_t) (off + tok);
                    const float sc = y_scale != nullptr ? y_scale[jrow] : 1.0f;
                    y[jrow * (size_t) n + (size_t) row] = sc * acc[i][j][l];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// on-device exhaustive codebook / scale check
// ---------------------------------------------------------------------------
// Every 16-bit four-nibble pattern, both halves, both block types, both
// blocks of a 2-block row: byte i of qs = pattern nibble i&3 replicated into
// both nibbles (so the half-0 and half-1 decodes see the same pattern), and
// the two scale bytes differ so the e[0]/e[1] split is checked too.
__global__ void k_codebook_check(int * bad) {
    const int stride = (int) (blockDim.x * gridDim.x);
    for (int w = (int) threadIdx.x + (int) blockIdx.x * (int) blockDim.x;
         w < 65536; w += stride) {
        for (int fast = 0; fast < 2; ++fast) {
            const int tsz = fast ? 17 : 18;
            for (int b = 0; b < 2; ++b) {
                uint8_t row[40];
                for (int i = 0; i < 16; ++i) {
                    const uint32_t nib = (w >> (4 * (i & 3))) & 0xfu;
                    row[b * tsz + i] = (uint8_t) (nib | (nib << 4));
                }
                row[b * tsz + 16] = 0x5au;
                row[b * tsz + 17] = 0x23u;
                for (int half = 0; half < 2; ++half) {
                    int32x4_t q{};
                    float sc;
                    fp4_sub16(fast, row, b * 2 + half, q, sc);
                    uint32_t wq[4];
                    __builtin_memcpy(wq, &q, 16);
                    for (int i = 0; i < 4; ++i) {
                        for (int byi = 0; byi < 4; ++byi) {
                            const uint8_t byte =
                                (uint8_t) ((wq[i] >> (8 * byi)) & 0xff);
                            const uint32_t nib = (w >> (4 * byi)) & 0xfu;
                            const int8_t got = (int8_t) byte;
                            const int8_t want =
                                (int8_t) ling3_rocmfp4_code(nib);
                            if (got != want) {
                                atomicAdd(bad, 1);
                            }
                        }
                    }
                    const float want_sc = ling3_ue4m3_half(
                        row[b * tsz + 16 + ((half != 0 && !fast) ? 1 : 0)]);
                    if (sc != want_sc) {
                        atomicAdd(bad, 1);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// on-device check of the ggml loaders against ling3_term_block, the scalar
// decode the GEMV and float GEMM paths use: every thread builds one random
// block per type from its seed (finite, non-zero fp16 d; Q6_K with any int8
// scales, 0 included) and compares, for every 16-element sub-block, the 16
// codes and the scale (dw * code against the decoded value). Returns the
// number of mismatches; 0 = every loader is exactly the scalar decode.
// ---------------------------------------------------------------------------
__global__ void k_loader_check(int * bad, int * shown) {
    const int nthreads = (int) (blockDim.x * gridDim.x);
    const int tid = (int) threadIdx.x + (int) blockIdx.x * (int) blockDim.x;
    for (int s = tid; s < 4096; s += nthreads) {
        uint32_t rng = 0x9e3779b9u * (uint32_t) (s + 1) + 12345u;
        const int types[5] = {LING3_Q4_0, LING3_Q8_0, LING3_Q5_0, LING3_Q6_K,
                              LING3_Q4_1};
        for (int t = 0; t < 5; ++t) {
            const int qtype = types[t];
            const int bsz = ling3_blck_size(qtype);
            const int tsz = ling3_type_size(qtype);
            uint8_t blk[224];
            for (int i = 0; i < tsz; ++i) {
                rng = rng * 1664525u + 1013904223u;
                blk[i] = (uint8_t) (rng >> 24);
            }
            const int doff = (qtype == LING3_Q6_K) ? 208 : 0;
            rng = rng * 1664525u + 1013904223u;
            const uint16_t dh = (uint16_t) (0x3000u | ((rng >> 20) & 0x0fffu));
            blk[doff] = (uint8_t) dh;
            blk[doff + 1] = (uint8_t) (dh >> 8);
            if (qtype == LING3_Q4_1) {
                // m (bytes 2..3) is a loader output the check compares
                // exactly, so it must be a finite fp16 of either sign -- the
                // raw random bytes could be NaN, and NaN != NaN would count a
                // correct decode as a mismatch.
                rng = rng * 1664525u + 1013904223u;
                const uint16_t mh = (uint16_t) (0x3000u |
                                                ((rng >> 20) & 0x0fffu) |
                                                (rng & 0x8000u));
                blk[2] = (uint8_t) mh;
                blk[3] = (uint8_t) (mh >> 8);
            }
            for (int sb = 0; sb < bsz / 16; ++sb) {
                int32x4_t q{};
                float dw = 0.f;
                switch (qtype) {
                    case LING3_Q4_0:
                        q4_0_sub16(blk, sb, q, dw);
                        break;
                    case LING3_Q8_0:
                        q8_0_sub16(blk, sb, q, dw);
                        break;
                    case LING3_Q5_0:
                        q5_0_sub16(blk, sb, q, dw);
                        break;
                    case LING3_Q4_1:
                        q4_1_sub16(blk, sb, q, dw);
                        break;
                    default:
                        q6_k_sub16(blk, sb, q, dw);
                        break;
                }
                int8_t codes[16];
                __builtin_memcpy(codes, &q, 16);
                if (qtype == LING3_Q4_1) {
                    // Q4_1's decode is d * nibble + m, so the loader is exact
                    // iff the three loaded fields are: codes = the unsigned
                    // nibbles, dw = d, m16 = m (ling3_q4_1_value's inputs).
                    float m = 0.f;
                    q4_1_m16(blk, sb, m);
                    const float d = ling3_fp16_to_fp32(ling3_ld16(blk));
                    const float ms = ling3_fp16_to_fp32(ling3_ld16(blk + 2));
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = blk[4 + j];
                        const int nib = (sb & 1) ? (int) (byte >> 4)
                                                 : (int) (byte & 0x0f);
                        if (codes[j] != (int8_t) nib || dw != d || m != ms) {
                            atomicAdd(&bad[t], 1);
                            if (atomicAdd(shown, 1) < 16) {
                                printf("loader Q4_1 sb=%d j=%d code got=%d want=%d "
                                       "dw=%.6g d=%.6g m=%.6g ms=%.6g\n",
                                       sb, j, (int) codes[j], nib, dw, d, m, ms);
                            }
                        }
                    }
                    continue;
                }
                for (int j = 0; j < 16; ++j) {
                    const struct ling3_term tm =
                        ling3_term_block(qtype, blk, sb * 16 + j);
                    const float scale = (tm.c1 == 1) ? tm.f : tm.f * (float) tm.c1;
                    if (codes[j] != (int8_t) tm.c0 || dw != scale ||
                        dw * (float) codes[j] != ling3_term_f32(tm)) {
                        atomicAdd(&bad[t], 1);
                        if (atomicAdd(shown, 1) < 16) {
                            printf("loader type=%d sb=%d j=%d code got=%d want=%d "
                                   "dw=%.6g scale=%.6g term=%.6g\n",
                                   qtype, sb, j, (int) codes[j], tm.c0, dw, scale,
                                   ling3_term_f32(tm));
                        }
                    }
                }
            }
        }
    }
}

}  // namespace ls3w

// ---------------------------------------------------------------------------
// host entry points
// ---------------------------------------------------------------------------
static int ls3w_chk(const char * what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        fprintf(stderr, "ling3_wmma %s: %s\n", what, hipGetErrorString(e));
        return LING3_ERR_HIP;
    }
    return LING3_OK;
}

// LING3_ERR_TYPE is the "not handled" code: the caller keeps its float GEMM.
// The WMMA path decodes ROCmFP4 (both types), Q4_0, Q8_0, Q5_0, Q6_K and
// Q4_1; Q6_K only when k is a whole number of its 256-element blocks (the
// kernel's k-block unit is 32 elements, the loader maps 8 of them onto one
// block), and Q4_1 by its d * q + m decode with the tile's sum sidecar.
static int ls3w_args(int qtype, int k, int n, int m) {
    switch (qtype) {
        case LING3_Q4_0_ROCMFP4:
        case LING3_Q4_0_ROCMFP4_FAST:
        case LING3_Q4_0:
        case LING3_Q8_0:
        case LING3_Q5_0:
        case LING3_Q4_1:
            break;
        case LING3_Q6_K:
            if ((k % 256) != 0) {
                return LING3_ERR_TYPE;
            }
            break;
        default:
            return LING3_ERR_TYPE;
    }
    if (k <= 0 || (k % 32) != 0 || n <= 0 || m <= 0) {
        return LING3_ERR_ARG;
    }
    return LING3_OK;
}

// Weight type -> instantiation: runs f.operator()<Wt>() with the type's tag.
// Every other type is "not handled" (LING3_ERR_TYPE).
template <typename F>
static int ls3w_with_wt(int qtype, const F & f) {
    switch (qtype) {
        case LING3_Q4_0_ROCMFP4:
        case LING3_Q4_0_ROCMFP4_FAST:
            return f.template operator()<ls3w::WtFp4>();
        case LING3_Q4_0:
            return f.template operator()<ls3w::WtQ4_0>();
        case LING3_Q8_0:
            return f.template operator()<ls3w::WtQ8_0>();
        case LING3_Q5_0:
            return f.template operator()<ls3w::WtQ5_0>();
        case LING3_Q6_K:
            return f.template operator()<ls3w::WtQ6_K>();
        case LING3_Q4_1:
            return f.template operator()<ls3w::WtQ4_1>();
        default:
            return LING3_ERR_TYPE;
    }
}

extern "C" int ling3_wmma_quant(const float * x, const int * x_rows, const int * dest,
                               void * q8, int n_rows, int k) {
    if (x == nullptr || q8 == nullptr || n_rows <= 0 || k <= 0 || (k % 32) != 0) {
        return LING3_ERR_ARG;
    }
    const int num_blocks = k / 32;
    const long long total_warps = (long long) n_rows * num_blocks;
    const int grid = (int) ((total_warps + 7) / 8);
    if (grid <= 0) {
        return LING3_ERR_ARG;
    }
    ls3w::k_q8_quant<<<(unsigned) grid, 256>>>(x, x_rows, dest,
                                               (int8_t *) q8, n_rows, num_blocks);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls3w_chk("quant");
}

// Fused swiglu + Q8_1 quantise: h[r][j] =
// ling3_swiglu_elem(gate[src(r)][j], up[src(r)][j], limit) quantised straight
// into the tile at dest[r]. Same n_rows/k/grid contract as ling3_wmma_quant;
// x_rows plays the gate_rows role. Bit-identical to ling3_swiglu followed by
// ling3_wmma_quant on its output (see k_swiglu_q8_quant).
extern "C" int ling3_wmma_swiglu_quant(const float * gate, const float * up,
                                       const int * x_rows, const int * dest,
                                       void * q8, int n_rows, int k,
                                       float limit) {
    if (gate == nullptr || up == nullptr || q8 == nullptr || n_rows <= 0 ||
        k <= 0 || (k % 32) != 0) {
        return LING3_ERR_ARG;
    }
    const int num_blocks = k / 32;
    const long long total_warps = (long long) n_rows * num_blocks;
    const int grid = (int) ((total_warps + 7) / 8);
    if (grid <= 0) {
        return LING3_ERR_ARG;
    }
    ls3w::k_swiglu_q8_quant<<<(unsigned) grid, 256>>>(
        gate, up, x_rows, dest, (int8_t *) q8, n_rows, num_blocks, limit);
    if (::superroc::hip_check::LaunchFailed()) return LING3_ERR_HIP;
    return ls3w_chk("swiglu_quant");
}

// Raise BK for the grouped MoE expert GEMM,
// behind LING3_MOE_V2 (0 = int27 BK=2, the default; 1 = BK=8; 4 = BK=4).
// Fewer K-stage turnarounds (fetch + commit + two __syncthreads per stage:
// 40 -> 20 stages at K=2560 with BK=4, -> 10 with BK=8) and kPartialFetch
// goes false (BM*BK is a multiple of 256), so no thread runs the dead-lane
// fp4_sub16 decode. The inner kb loop stays ascending over the same kb
// sequence. Stacks on the transposed grid. Measured on a
// Strix Halo machine: BK=8 REGRESSES (+52 ms/chunk vs BK=2 -- VGPR 108 -> 208
// and LDS 6,656 -> 25,088 B cost more occupancy than the barriers save);
// BK=4 wins (-27..-32 ms/chunk vs BK=2, -26..-28 % on the moe section vs
// int27). NOT bit-identical to BK=2: -ffast-math reassociates the float
// accumulator chain differently across the wider unrolled loop; the unit
// gate (wmma_test --dump) shows all cases PASS at err/rms ~1e-6 vs the
// exact fork-semantics oracle, and the numerics gates decide.
static int MoeV2(void) {
    // 0 = BK=2 (int27), 1 = BK=8, 4 = BK=4, for every grouped weight type
    // (Q4_0 keeps this BK and takes BM 128 from GrpTile<WtQ4_0>).
    static const int v = [] {
        const char * e = std::getenv("LING3_MOE_V2");
        if (e == nullptr || e[0] == 0 || e[0] == 48) return 0;
        const long x = std::strtol(e, nullptr, 10);
        return x == 4 ? 4 : 1;
    }();
    return v;
}

// The grouped tile <BM, 16, BK, 4, 1, 64> for one weight type (BM = 64 for
// every type but Q4_0, whose 128-row tile is GrpTile<WtQ4_0>). `Gran` selects
// the 2-sub-block staging instantiation of the same kernel.
template <int BM, int BK, typename Wt, bool Gran = false>
static void ls3w_launch_grp(int fast, const uint8_t * W, size_t rb,
                            size_t expert_stride, const int * grp_expert,
                            const int * grp_off, const int * grp_cnt,
                            const int * grp_zp, int n_groups, const int8_t * q8_x,
                            float * y, const float * y_scale, int k, int n,
                            const dim3 & grid) {
    ls3w::k_wmma_grp<BM, 16, BK, 4, 1, 64, Wt, Gran><<<grid, 256>>>(
        fast, W, rb, expert_stride, grp_expert, grp_off, grp_cnt, grp_zp,
        n_groups, /*m=*/0, q8_x, y, y_scale, k, n);
}

// SUPERROC_LING3_PF_BK4_GRAN: stage the BK-4 group in two 2-sub-block
// granules (see k_wmma_grp): same accumulator sequence as the BK-4 kernel,
// bit-identical; LDS drops from 4 staged k-blocks to 2 and the per-thread
// fetch registers halve, so more blocks fit per CU. Only meaningful at BK 4
// (the seat's LING3_MOE_V2=4); default off. Q4_1 is not staged: its offset
// term (m * s16) is contracted differently by the compiler in every
// instantiation, so no granule order reproduces the BK-4 Q4_1 kernel's bits.
static bool PfBk4Gran(void) {
    static const bool v = [] {
        const char * e = std::getenv("SUPERROC_LING3_PF_BK4_GRAN");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

// The two launch bodies ls3w_with_wt instantiates per weight type (file
// scope: a member template cannot be declared inside an extern "C" function).
struct Ls3wGrpLaunch {
    int fast, v2, gran;
    const uint8_t * w;
    size_t rb, expert_stride;
    const int * grp_expert, * grp_off, * grp_cnt, * grp_zp;
    int n_groups;
    const int8_t * x;
    float * y;
    const float * y_scale;
    int k, n;
    dim3 grid;
    template <typename Wt> int operator()() const {
        constexpr int BM = ls3w::GrpTile<Wt>::BM;
        if (v2 == 4 && gran && !Wt::kHasOffset) {
            ls3w_launch_grp<BM, 4, Wt, true>(fast, w, rb, expert_stride,
                                             grp_expert, grp_off, grp_cnt,
                                             grp_zp, n_groups, x, y, y_scale,
                                             k, n, grid);
        } else if (v2 == 4) {
            ls3w_launch_grp<BM, 4, Wt>(fast, w, rb, expert_stride, grp_expert,
                                       grp_off, grp_cnt, grp_zp, n_groups, x, y,
                                       y_scale, k, n, grid);
        } else if (v2 == 1) {
            ls3w_launch_grp<BM, 8, Wt>(fast, w, rb, expert_stride, grp_expert,
                                       grp_off, grp_cnt, grp_zp, n_groups, x, y,
                                       y_scale, k, n, grid);
        } else {
            ls3w_launch_grp<BM, 2, Wt>(fast, w, rb, expert_stride, grp_expert,
                                       grp_off, grp_cnt, grp_zp, n_groups, x, y,
                                       y_scale, k, n, grid);
        }
        return ::superroc::hip_check::LaunchFailed() ? LING3_ERR_HIP : LING3_OK;
    }
};

struct Ls3wDenseLaunch {
    int fast;
    const uint8_t * w;
    size_t rb;
    const int8_t * x;
    float * y;
    int k, n, m;
    dim3 grid;
    template <typename Wt> int operator()() const {
        ls3w::k_wmma_grp<128, 64, 2, 4, 1, 64, Wt><<<grid, 256>>>(
            fast, w, rb, /*expert_stride=*/0, /*grp_expert=*/nullptr,
            /*grp_off=*/nullptr, /*grp_cnt=*/nullptr, /*grp_zp=*/nullptr,
            /*n_groups=*/0, m, x, y, /*y_scale=*/nullptr, k, n);
        return ::superroc::hip_check::LaunchFailed() ? LING3_ERR_HIP : LING3_OK;
    }
};

extern "C" int ling3_wmma_gemm_grp(int qtype, const void * W, size_t expert_stride,
                                   const int * grp_expert, const int * grp_off,
                                   const int * grp_cnt, const int * grp_zp,
                                   int n_groups, int total_tiles,
                                   const void * q8_x, float * y,
                                   const float * y_scale, int k, int n) {
    int rc = ls3w_args(qtype, k, n, /*m=*/1);
    if (rc != LING3_OK) {
        return rc;
    }
    if (W == nullptr || grp_expert == nullptr || grp_off == nullptr ||
        grp_cnt == nullptr || grp_zp == nullptr || q8_x == nullptr || y == nullptr ||
        n_groups <= 0 || total_tiles <= 0) {
        return LING3_ERR_ARG;
    }
    const size_t rb = ling3_row_bytes(qtype, k);
    if (rb == 0) {
        return LING3_ERR_TYPE;
    }
    // transpose grid so consecutive blocks share one expert y-slice.
    // grid.x covers n rows: Q4_0's tile is BM 128 (GrpTile<WtQ4_0>), the
    // other types' BM 64 (the granule staging keeps each type's tile).
    // grid.y is exactly the per-group BN-16 tiles.
    const int v2 = MoeV2();
    const bool gran = PfBk4Gran() && v2 == 4;
    const int row_bm = qtype == LING3_Q4_0 ? ls3w::kQ4_0GroupedBM : 64;
    const int row_tiles = (n + row_bm - 1) / row_bm;
    const dim3 grid((unsigned) row_tiles, (unsigned) total_tiles);
    rc = ls3w_with_wt(qtype, Ls3wGrpLaunch{qtype == LING3_Q4_0_ROCMFP4_FAST ? 1 : 0,
                                           v2, gran ? 1 : 0, (const uint8_t *) W, rb,
                                           expert_stride, grp_expert, grp_off,
                                           grp_cnt, grp_zp, n_groups,
                                           (const int8_t *) q8_x, y, y_scale, k, n,
                                           grid});
    if (rc != LING3_OK) {
        return rc;
    }
    return ls3w_chk("gemm_grp");
}

extern "C" int ling3_wmma_gemm_dense(int qtype, const void * W, const void * q8_x,
                                     float * y, int k, int n, int m) {
    int rc = ls3w_args(qtype, k, n, m);
    if (rc != LING3_OK) {
        return rc;
    }
    if (W == nullptr || q8_x == nullptr || y == nullptr) {
        return LING3_ERR_ARG;
    }
    const size_t rb = ling3_row_bytes(qtype, k);
    if (rb == 0) {
        return LING3_ERR_TYPE;
    }
    const int tok_tiles = (m + 63) / 64;   // BN = 64
    const int row_tiles = (n + 127) / 128; // BM = 128
    // transpose dim3 so the inner-loop grid dim carries the row tile.
    const dim3 grid((unsigned) row_tiles, (unsigned) tok_tiles);
    rc = ls3w_with_wt(qtype, Ls3wDenseLaunch{qtype == LING3_Q4_0_ROCMFP4_FAST ? 1 : 0,
                                             (const uint8_t *) W, rb,
                                             (const int8_t *) q8_x, y, k, n, m,
                                             grid});
    if (rc != LING3_OK) {
        return rc;
    }
    return ls3w_chk("gemm_dense");
}

#ifdef LING3_WMMA_TILE_SWEEP
// ---------------------------------------------------------------------------
// tile sweep, for the microbench only (tools/ling3_moe_wmma_bench.cpp compiles
// this file with -DLING3_WMMA_TILE_SWEEP; the library never does, so none of
// this reaches a shipped binary): the grouped tile with an explicit
// <BM, BN, BK>. BN 16 is the production tile (WN = 1, WM = 4); BN 32 / 64 take
// WN = 2 / 4 and WM = 2 / 1, the other wave splits the template allows
// (WM * WN == 4, BN % (16 * WN) == 0, BM % (16 * WM) == 0). Same grouping
// contract as ling3_wmma_gemm_grp, with one reading the kernel's grouped
// mapping (act_tile0 = zp[g] + z * kTokTiles, t_local = z * BN) already has:
// for BN > 16 grp_zp is the prefix of BN-token tiles and the activation
// layout pads every group to whole BN tiles (16-token tile zp[g] + z * BN/16 +
// t for BN-tile z, sub-tile t). The bench builds both; at BN 16 they are the
// dumped arrays verbatim.
// ---------------------------------------------------------------------------
// Bench-only weight code: Q4_0 with its fp16 d read as ONE 16-bit load
// (__builtin_memcpy) where q4_0_sub16 reads it as ling3_ld16's two byte loads.
// Same bytes, same code path otherwise; the experiment that attributes the
// Q4_0-vs-FP4 time gap to the scale load's instruction count (fp4_sub16 reads
// its one scale byte with a single load per sub-block, q4_0_sub16 issues two).
constexpr int LS3W_BENCH_Q4_0_L16 = 1002;

namespace ls3w {

__device__ __forceinline__ void q4_0_sub16_l16(const uint8_t * __restrict__ row,
                                               int sub16, int32x4_t & q,
                                               float & dw) {
    const uint8_t * blk = row + (size_t) (sub16 >> 1) * 18u;
    const int half = sub16 & 1;

    uint32_t packed[4];
    __builtin_memcpy(packed, blk + 2, 16);

    constexpr uint32_t values0 = 0xfbfaf9f8u;
    constexpr uint32_t values1 = 0xfffefdfcu;
    constexpr uint32_t values2 = 0x03020100u;
    constexpr uint32_t values3 = 0x07060504u;

    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t nib = half ? (packed[i] >> 4) : packed[i];
        const uint32_t v_low = __builtin_amdgcn_perm(values1, values0,
                                                     nib & 0x07070707u);
        const uint32_t v_high = __builtin_amdgcn_perm(values3, values2,
                                                      nib & 0x07070707u);
        const uint32_t mask = 0x03020100u | ((nib & 0x08080808u) >> 1);
        w[i] = __builtin_amdgcn_perm(v_high, v_low, mask);
    }
    __builtin_memcpy(&q, w, 16);
    uint16_t h;
    __builtin_memcpy(&h, blk, 2);
    dw = ling3_fp16_to_fp32(h);
}

struct WtQ4_0L16 {
    static constexpr bool kHasOffset = false;
    __device__ __forceinline__ static void sub16(const uint8_t * __restrict__ row,
                                                 int sub16, int32x4_t & q,
                                                 float & dw, int) {
        q4_0_sub16_l16(row, sub16, q, dw);
    }
};

}  // namespace ls3w

namespace {

template <int BM, int BN, int BK, typename Wt>
static int ls3w_tile_launch(const Ls3wGrpLaunch & a, int total_tiles) {
    constexpr int WN = BN / 16;
    constexpr int WM = 4 / WN;
    static_assert(WM * WN == 4 && BM % (16 * WM) == 0 && BN % (16 * WN) == 0,
                  "sweep tile: WM * WN == 4 and the 16-row/column granularity");
    const int row_tiles = (a.n + BM - 1) / BM;
    const dim3 grid((unsigned) row_tiles, (unsigned) total_tiles);
    ls3w::k_wmma_grp<BM, BN, BK, WM, WN, 64, Wt><<<grid, 256>>>(
        a.fast, a.w, a.rb, a.expert_stride, a.grp_expert, a.grp_off, a.grp_cnt,
        a.grp_zp, a.n_groups, /*m=*/0, a.x, a.y, a.y_scale, a.k, a.n);
    return ::superroc::hip_check::LaunchFailed() ? LING3_ERR_HIP : LING3_OK;
}

template <int BM, int BN, typename Wt>
static int ls3w_tile_bk(int bk, const Ls3wGrpLaunch & a, int total_tiles) {
    if (bk == 2) return ls3w_tile_launch<BM, BN, 2, Wt>(a, total_tiles);
    if (bk == 4) return ls3w_tile_launch<BM, BN, 4, Wt>(a, total_tiles);
    if (bk == 8) return ls3w_tile_launch<BM, BN, 8, Wt>(a, total_tiles);
    return LING3_ERR_ARG;
}

template <int BM, typename Wt>
static int ls3w_tile_bn(int bn, int bk, const Ls3wGrpLaunch & a,
                        int total_tiles) {
    // BN 16 is WN 1 / WM 4, which needs BM % 64 == 0: not instantiated for
    // BM 32 (a plain refusal, so the template's static_assert never fires).
    if constexpr (BM % 64 == 0) {
        if (bn == 16) return ls3w_tile_bk<BM, 16, Wt>(bk, a, total_tiles);
    }
    if (bn == 32) return ls3w_tile_bk<BM, 32, Wt>(bk, a, total_tiles);
    if (bn == 64) return ls3w_tile_bk<BM, 64, Wt>(bk, a, total_tiles);
    return LING3_ERR_ARG;
}

// Runtime-occupancy numbers of one instantiation, the way the HIP runtime
// sees it: blocks per CU at the kernel's 256 threads (occupancy API), LDS
// and spill bytes per block, VGPRs, the launch bounds' max threads.
template <int BM, int BN, int BK, typename Wt>
static int ls3w_tile_probe(int * out) {
    constexpr int WN = BN / 16;
    constexpr int WM = 4 / WN;
    auto kfn = ls3w::k_wmma_grp<BM, BN, BK, WM, WN, 64, Wt>;
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kfn, 256, 0) !=
        hipSuccess) {
        return LING3_ERR_HIP;
    }
    hipFuncAttributes fa{};
    if (hipFuncGetAttributes(&fa, reinterpret_cast<const void *>(kfn)) != hipSuccess) {
        return LING3_ERR_HIP;
    }
    out[0] = blocks;
    out[1] = static_cast<int>(fa.sharedSizeBytes);
    out[2] = static_cast<int>(fa.numRegs);
    out[3] = static_cast<int>(fa.localSizeBytes);
    out[4] = static_cast<int>(fa.maxThreadsPerBlock);
    return LING3_OK;
}

template <int BM, int BN, typename Wt>
static int ls3w_tile_probe_bk(int bk, int * out) {
    if (bk == 2) return ls3w_tile_probe<BM, BN, 2, Wt>(out);
    if (bk == 4) return ls3w_tile_probe<BM, BN, 4, Wt>(out);
    if (bk == 8) return ls3w_tile_probe<BM, BN, 8, Wt>(out);
    return LING3_ERR_ARG;
}

template <int BM, typename Wt>
static int ls3w_tile_probe_bn(int bn, int bk, int * out) {
    if constexpr (BM % 64 == 0) {
        if (bn == 16) return ls3w_tile_probe_bk<BM, 16, Wt>(bk, out);
    }
    if (bn == 32) return ls3w_tile_probe_bk<BM, 32, Wt>(bk, out);
    if (bn == 64) return ls3w_tile_probe_bk<BM, 64, Wt>(bk, out);
    return LING3_ERR_ARG;
}

struct Ls3wTileLaunch {
    int bm, bn, bk;
    Ls3wGrpLaunch a;
    int total_tiles;
    template <typename Wt> int operator()() const {
        if (bm == 32) return ls3w_tile_bn<32, Wt>(bn, bk, a, total_tiles);
        if (bm == 64) return ls3w_tile_bn<64, Wt>(bn, bk, a, total_tiles);
        if (bm == 128) return ls3w_tile_bn<128, Wt>(bn, bk, a, total_tiles);
        return LING3_ERR_ARG;
    }
};

struct Ls3wTileProbe {
    int bm, bn, bk;
    int * out;
    template <typename Wt> int operator()() const {
        if (bm == 32) return ls3w_tile_probe_bn<32, Wt>(bn, bk, out);
        if (bm == 64) return ls3w_tile_probe_bn<64, Wt>(bn, bk, out);
        if (bm == 128) return ls3w_tile_probe_bn<128, Wt>(bn, bk, out);
        return LING3_ERR_ARG;
    }
};

// The sweep decodes Q4_0 (the type under study) and FP4 (the reference);
// instantiating the other tags at every tile would add 100+ kernels for
// nothing, and the largest tile does not even fit them (<128, 64, 8, WtQ4_1>
// spills past the 64 KB local-memory limit).
template <typename F>
static int ls3w_sweep_with_wt(int qtype, const F & f) {
    switch (qtype) {
        case LING3_Q4_0:
            return f.template operator()<ls3w::WtQ4_0>();
        case LS3W_BENCH_Q4_0_L16:
            return f.template operator()<ls3w::WtQ4_0L16>();
        case LING3_Q4_0_ROCMFP4:
            return f.template operator()<ls3w::WtFp4>();
        default:
            return LING3_ERR_TYPE;
    }
}

}  // namespace

// The sweep launch: bm in {32, 64, 128}, bn in {16, 32, 64} (16 only with
// bm 64 / 128), bk in {2, 4, 8}; every other value is LING3_ERR_ARG.
// total_tiles is the block count of the grid's y dim (= grp_zp[n_groups],
// the prefix in BN-token tiles).
extern "C" int ling3_wmma_gemm_grp_tile(int bm, int bn, int bk, int qtype,
                                        const void * W, size_t expert_stride,
                                        const int * grp_expert,
                                        const int * grp_off,
                                        const int * grp_cnt,
                                        const int * grp_zp, int n_groups,
                                        int total_tiles, const void * q8_x,
                                        float * y, const float * y_scale,
                                        int k, int n) {
    // the bench code has Q4_0's layout and k rule
    const int vtype = (qtype == LS3W_BENCH_Q4_0_L16) ? LING3_Q4_0 : qtype;
    int rc = ls3w_args(vtype, k, n, /*m=*/1);
    if (rc != LING3_OK) {
        return rc;
    }
    if (W == nullptr || grp_expert == nullptr || grp_off == nullptr ||
        grp_cnt == nullptr || grp_zp == nullptr || q8_x == nullptr ||
        y == nullptr || n_groups <= 0 || total_tiles <= 0) {
        return LING3_ERR_ARG;
    }
    const size_t rb = ling3_row_bytes(vtype, k);
    if (rb == 0) {
        return LING3_ERR_TYPE;
    }
    rc = ls3w_sweep_with_wt(qtype, Ls3wTileLaunch{
        bm, bn, bk,
        Ls3wGrpLaunch{qtype == LING3_Q4_0_ROCMFP4_FAST ? 1 : 0, /*v2=*/0,
                      /*gran=*/0, (const uint8_t *) W, rb, expert_stride, grp_expert,
                      grp_off, grp_cnt, grp_zp, n_groups, (const int8_t *) q8_x,
                      y, y_scale, k, n, dim3()},
        total_tiles});
    if (rc != LING3_OK) {
        return rc;
    }
    return ls3w_chk("gemm_grp_tile");
}

// out[0] blocks/CU, out[1] LDS bytes per block, out[2] VGPRs, out[3] spill
// (local) bytes per thread, out[4] max threads per block (launch bounds).
extern "C" int ling3_wmma_grp_probe(int bm, int bn, int bk, int qtype,
                                    int * out) {
    return ls3w_sweep_with_wt(qtype, Ls3wTileProbe{bm, bn, bk, out});
}
#endif  // LING3_WMMA_TILE_SWEEP

extern "C" int ling3_wmma_codebook_check(void) {
    static const int kZero = 0;
    int * d_bad = nullptr;
    if (hipMalloc(&d_bad, sizeof(int)) != hipSuccess) {
        return LING3_ERR_HIP;
    }
    if (hipMemcpy(d_bad, &kZero, sizeof(int), hipMemcpyHostToDevice) !=
        hipSuccess) {
        hipFree(d_bad);
        return LING3_ERR_HIP;
    }
    ls3w::k_codebook_check<<<64, 256>>>(d_bad);
    if (::superroc::hip_check::LaunchFailed()) return -1;
    int bad = -1;
    const hipError_t e =
        hipMemcpy(&bad, d_bad, sizeof(int), hipMemcpyDeviceToHost);
    hipFree(d_bad);
    if (e != hipSuccess) {
        return LING3_ERR_HIP;
    }
    return bad == 0 ? LING3_OK : LING3_ERR_TYPE;
}

// Number of loader mismatches against ling3_term_block (0 = exact), -1 on a
// HIP error. The launch and the copy back follow ling3_wmma_codebook_check.
extern "C" int ling3_wmma_loader_check(void) {
    static const int kZero[6] = {0, 0, 0, 0, 0, 0};  // bad[5] per type, shown[1]
    int * d_bad = nullptr;
    if (hipMalloc(&d_bad, sizeof(kZero)) != hipSuccess) {
        return -1;
    }
    if (hipMemcpy(d_bad, kZero, sizeof(kZero), hipMemcpyHostToDevice) != hipSuccess) {
        (void) hipFree(d_bad);
        return -1;
    }
    ls3w::k_loader_check<<<64, 256>>>(d_bad, d_bad + 5);
    if (::superroc::hip_check::LaunchFailed()) {
        (void) hipFree(d_bad);
        return -1;
    }
    int bad[6] = {-1, -1, -1, -1, -1, -1};
    const hipError_t e = hipMemcpy(bad, d_bad, sizeof(bad), hipMemcpyDeviceToHost);
    (void) hipFree(d_bad);
    if (e != hipSuccess) {
        return -1;
    }
    fprintf(stderr,
            "ling3_wmma loader check: Q4_0 %d, Q8_0 %d, Q5_0 %d, Q6_K %d, Q4_1 %d "
            "mismatches\n",
            bad[0], bad[1], bad[2], bad[3], bad[4]);
    return bad[0] + bad[1] + bad[2] + bad[3] + bad[4];
}

const char * ling3_wmma_version(void) {
    return (PfBk4Gran() && MoeV2() == 4)
               ? "ling3-wmma/1.2-ls3p8-bk4-gran"
           : MoeV2() == 4 ? "ling3-wmma/1.2-ls3p8-bk4"
           : MoeV2() == 1 ? "ling3-wmma/1.1-ls3p8-bk8"
                  : "ling3-wmma/1.0-ls3p3";
}
