#pragma once
// ling3_wmma.hpp — W8A8 int8-WMMA GEMM for the ROCmFP4 prefill (Ling-3.0)
// and the ggml Q4_0 / Q8_0 / Q5_0 / Q6_K prefill (Ling-3.2-air).
//
// The phase-1/2 tiled kernel (ling3_gemm.hip) dequantises FP4 weights to float
// in LDS and does scalar float FMA: ~5-6 % of the box's fp32 peak, while the
// same silicon demonstrates 55 TOPS on the int8 WMMA matrix core (superroc's
// own Qwen W8A8 prefill, and the fork's ROCmFP4 prefill, which is W8A8 too: FP4
// nibbles -> int8 in registers, Q8_1 activations, one int32 dot per
// 16x16x16 tile, block scales applied in the epilogue).
//
// This file is the Ling instantiation of that design, built from superroc's
// WKQuantA8BlockedWmmaGEMMKernel skeleton (src/models/qwen/hip/kernels/
// prefill_quant_gemm.hpp) and the fork's FP4->int8 decode
// (ggml/rocmfp4/rocmfp4_hip_codebook.cuh). It is a NEW file:
// no qwen file, no other lane's file is touched.
//
// Layouts
//   * weights: ggml rows exactly as ling3_moe.hpp/ling3_gemm.hpp see them --
//     row r at r*ling3_row_bytes(qtype,k), an expert stack at expert_stride.
//     Decoded types: LING3_Q4_0_ROCMFP4 / _FAST (types 100/101, every weight
//     matrix Ling-3.0 projects through in prefill) and the ggml Q4_0 / Q8_0 /
//     Q5_0 / Q6_K blocks of Ling-3.2-air, each by its own 16-element loader
//     (one int8 code per weight, one float scale per 16: exactly the tile's
//     form). Q6_K needs k % 256 == 0. Q4_1 (unsigned nibble * d + m) rides
//     the same tile: the activation tiles carry a per-16 Q8_1 sum sidecar and
//     its K loop adds m(row, sub) * s16(token, sub). Every other type returns
//     LING3_ERR_TYPE, the "not handled" code, and the caller keeps its float
//     GEMM.
//   * activations: PRE-QUANTISED to the tiled Q8_1 layout of superroc's kernel
//     (LING3_WMMA_ACT_TILE_BYTES = 704-byte tiles: [b0: 16 tokens x 16 bytes]
//     [b1: same, k-half 1] [16 fp32 token scales] [32 fp32 per-16 sums, at
//     token * 2 + half]), by ling3_wmma_quant.
//     The tile ORDER for the grouped kernel is GROUP-LOCAL: slot j of group g
//     (local l = j - grp_off[g]) lives at tile dest = grp_zp[g] + l/16,
//     lane l % 16, so a 16-token WMMA tile never spans two experts and an
//     expert's weight stack is re-read once per ceil(cnt/16) tiles, not once
//     per arbitrary-alignment tile. For dense calls dest[r] = r.
//   * outputs: F32 slot/token-major y[row_tokens * n + r], same as the
//     existing grouped contract with y_rows = identity.
//
// Determinism: the only reductions are the WMMA instruction's own fixed
// int32 sum and one k-ascending float += per 32-block per output element.
// No atomics anywhere; same binary twice -> bit-identical output.
//
// Bounds discipline (these kernels fault no GPUs):
//   * weight reads: the fetch clamps row to n-1 and k-block to num_kb-1 and
//     zeroes the block scale by a multiply (superroc opt-c179: bit-identical to
//     zero-filling, and it keeps every load inside the row's blocks).
//     Every loader reads only inside the one block its sub-block belongs to:
//     the 16-byte qs load is a memcpy from a 17/18-byte block (FP4: scales at
//     block bytes 16/17), and the ggml loaders read the fp16 d / qh / qs /
//     ql / qh / scales fields of their 18 / 34 / 22 / 210-byte block (Q6_K:
//     k % 256 == 0 is checked on the host, so the clamped k-block stays in a
//     whole block of the row).
//   * activation reads: every tile the grid addresses is a tile the
//     quantiser wrote (the grid is exactly ceil(cnt/16) tiles per group);
//     padding lanes inside a tile are never written by the epilogue.
//   * y writes: (slot, row) with row < n and slot inside its group only.

#include <stddef.h>

#include "ling3_quant.hpp"

/// Bytes of one 16-token activation tile: 16 tokens x 32 int8 codes (512 B),
/// 16 fp32 token scales (64 B), 32 fp32 per-16 Q8_1 sums (128 B). The
/// quantiser writes it and every GEMM instantiation strides by it. C-safe on
/// purpose: the .hip derives its kActTileBytes from this.
#define LING3_WMMA_ACT_TILE_BYTES 704

#ifdef __cplusplus
extern "C" {
#endif

/// Quantise `n_rows` gathered rows of the F32 activation x into the tiled
/// Q8_1 layout. Row r reads x[x_rows ? x_rows[r] : r] * k floats and lands at
/// tile dest[r] >> 4, lane dest[r] & 15 (dest == nullptr -> identity, which
/// is also the correct dense mapping). One warp per (row, 32-block); the
/// scale is max-abs/127 with roundf, superroc's QuantizeActivationToQ8_1Kernel
/// verbatim.
int ling3_wmma_quant(const float* x, const int* x_rows, const int* dest,
                     void* q8, int n_rows, int k);

/// Fused silu(gate)*up + the Q8_1 quantise above, one pass over the slots.
/// h[r][j] = ling3_swiglu_elem(gate[src][j], up[src][j], limit) with
/// src = x_rows ? x_rows[r] : r, quantised into the tile at dest[r] -- the
/// same bytes ling3_swiglu into a scratch row followed by ling3_wmma_quant
/// produces. Same argument contract and codes as ling3_wmma_quant.
int ling3_wmma_swiglu_quant(const float* gate, const float* up,
                            const int* x_rows, const int* dest, void* q8,
                            int n_rows, int k, float limit);

/// Grouped W8A8 WMMA GEMM over the phase-2 grouping arrays (same contract as
/// ling3_gemm_grp, y_rows = identity): for every group g, local token
/// c in [0, grp_cnt[g]) -- global slot j = grp_off[g] + c --
///   y[j * n + r] = y_scale ? y_scale[j] : 1  *  sum_k W[expert_g][r][k] *
///   q8_x[j][k]
/// with the W8A8 arithmetic above. grp_zp is the device prefix array of
/// 16-token tiles: grp_zp[g] .. grp_zp[g+1] are g's ACTIVATION tiles and the
/// launch grid is exactly those tiles (only the blocks the counts imply).
/// total_tiles must equal grp_zp[n_groups] (the host builds the prefix, so
/// it already knows it). n must be <= the allocated rows; k a multiple of 32
/// (256 for Q6_K). LING3_ERR_TYPE for a weight type the path does not decode.
int ling3_wmma_gemm_grp(int qtype, const void* W, size_t expert_stride,
                        const int* grp_expert, const int* grp_off,
                        const int* grp_cnt, const int* grp_zp, int n_groups,
                        int total_tiles, const void* q8_x, float* y,
                        const float* y_scale, int k, int n);

/// Dense W8A8 WMMA GEMM: y[t * n + r] = dot(W_row_r, x_t) for t in [0, m),
/// x pre-quantised by ling3_wmma_quant(x, nullptr, nullptr, q8_x, m, k).
/// Same types and "not handled" code as ling3_wmma_gemm_grp.
int ling3_wmma_gemm_dense(int qtype, const void* W, const void* q8_x, float* y,
                          int k, int n, int m);

/// On-device exhaustive check of the FP4->int8 perm codebook and the ue4m3
/// half scales against ling3_rocmfp4_code / ling3_ue4m3_half: returns 0 when
/// every nibble of every 32-bit word decodes exactly like the scalar path.
int ling3_wmma_codebook_check(void);

/// On-device check of the ggml Q4_0 / Q8_0 / Q5_0 / Q6_K / Q4_1 loaders
/// against the scalar decode (codes and scales of every sub-block of random
/// blocks; Q4_1: codes, d and m): returns the number of mismatches (0 =
/// exact), -1 on a HIP error.
int ling3_wmma_loader_check(void);

const char* ling3_wmma_version(void);

#ifdef __cplusplus
}
#endif
