// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
extern "C" {
int qfn_mmq_init(int device);
int qfn_mmq_routed_vec_supported(int type, int k);
// DFlash2 private-stream gate/up. Scratch belongs to the draft executor.
int qfn_mmq_draft77_gate(const void* gate, const void* up, const void* q8,
                         float* out, int n, int32_t* groups, size_t group_bytes,
                         hipStream_t stream);

void qfn_mmq_set_routed_max_expert_rows(int rows);

void qfn_mmq_set_routed_tile_cols(int cols);

int qfn_mmq_routed_tile_cols_for_counts(const unsigned int *counts,
                                        int n_experts);

int qfn_mmq_q8_0_dense(
    const void  * W_q8_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    hipStream_t  stream);

int qfn_mmq_q4_K_moe_pair_unique(const void* W_a, const void* W_b,
                                 const float* X_f32, const int32_t* ids,
                                 float* out_a, float* out_b, int M, int K,
                                 int n_tokens, int n_experts, int n_expert_used,
                                 hipStream_t stream);

// Routed vector projection for GGML Q4_K/Q5_K/Q6_K/Q5_1/Q8_0. Optional paired
// weights use the same shape, routing and quantized input; both outputs are
// [n_tokens][n_expert_used][M]. W_b and out_b must be supplied together.
int qfn_mmq_moe_vec(int weight_type, const void* W, const float* X_f32,
                    const int32_t* ids, float* out, int M, int K, int n_tokens,
                    int n_experts, int n_expert_used, hipStream_t stream,
                    const void* W_b = nullptr, float* out_b = nullptr);

// Q4_K/Q5_K/Q6_K/Q8_0 gate/up for 1–8 tokens, with the SwiGLU result in out.
// Q4_K also accepts up to 64 independent rows, grouped by expert.
int qfn_mmq_moe_gated_vec(int weight_type, const void* gate, const void* up,
                          const float* x, const int32_t* ids, float* out, int m,
                          int k, int tokens, int experts, int experts_used,
                          hipStream_t stream);

// qfn_mmq_moe_gated_vec over x already in qfn_mmq_quantize_q8_1's layout.
int qfn_mmq_moe_gated_vec_preq(int weight_type, const void* gate,
                               const void* up, const void* x_q8,
                               const int32_t* ids, float* out, int m, int k,
                               int tokens, int experts, int experts_used,
                               hipStream_t stream);

size_t qfn_mmq_q8_1_bytes(int N, int K);

int qfn_mmq_quantize_q8_1(const float* X_f32, void* X_q8, int N, int K,
                          hipStream_t stream);

// Exact decode arithmetic for 1–8 rows, or up to 32 ungated rows.
// Wide projections (M >= 8192, K = 2560) accept up to 48 ungated rows.
// The 320×10240 HC projection also accepts larger multiples of eight.
// Only N output rows are written.
int qfn_mmq_q8_0_dense_vec_preq(const void* W_q8_0, const void* W_gate,
                                const void* X_q8, float* out_f32, int M, int N,
                                int K, hipStream_t stream);

// Flash Next Q8_0 [320,10240] down and its SiLU + Q8_1 epilogue.
// Reuse ten zero-initialized counters only in stream order. N in [1,8].
int qfn_mmq_hc50_preq(const void* weights, const void* input, float* output,
                      void* low_q8, unsigned* arrivals, int N, hipStream_t stream);

// Q8_0 [256,8192] down with its SiLU + Q8_1 epilogue. Reuse eight
// zero-initialized counters only in stream order. N in [1,8].
int qfn_mmq_fuse_down_preq(const void* weights, const void* input,
                           float* output, void* low_q8, unsigned* arrivals,
                           int N, hipStream_t stream);

// HC48 planar Q8_0 mixer, N in [1,8], no gate. See hc48.hpp.
int qfn_mmq_hc48_preq(const void* weights, const void* input, float* output,
                      int M, int N, int K, hipStream_t stream);

// Narrow Flash Next Q8_0 router (513) and shared SwiGLU (640) from
// N contiguous quantized K=2560 vectors. Output arrays are token-major.
int qfn_mmq_router_shared31(const void* router, const void* up,
                            const void* gate, const void* x,
                            float* logits, float* activated, int n,
                            hipStream_t stream);

// The same for the 2048-wide profile: Q8_0 router (257 rows) and shared
// SwiGLU (512) from N contiguous quantized K=2048 vectors.
int qfn_mmq_router_shared20(const void* router, const void* up,
                            const void* gate, const void* x,
                            float* logits, float* activated, int n,
                            hipStream_t stream);

// Two 512 x 2560 Q8_0 projections from the same 1–8 Q8_1 rows.
// Key and value each hold n contiguous 512-column FP32 output rows.
int qfn_mmq_kv32(const void* wk, const void* wv, const void* x,
                 float* key, float* value, int n, hipStream_t stream);

// ATTN48. A null second matrix selects output 6144->2560. Otherwise
// both matrices must be aligned K/V 2560->512 with separate outputs.
int qfn_mmq_attn48(const void* w, const void* wv, const void* x,
                    float* out, float* value, int n, hipStream_t stream);

// The one-wave-per-row decode kernel for 1-4 ungated rows on any shape: the
// reference the dispatch of qfn_mmq_q8_0_dense_vec_preq must equal.
int qfn_mmq_q8_0_dense_vec_one_wave_preq(const void* W_q8_0, const void* X_q8,
                                         float* out_f32, int M, int N, int K,
                                         hipStream_t stream);

// The 320x10240 HC down projection over FP4 FAST weights (17-byte blocks),
// 1-8 rows of pre-quantized Q8_1 activations. Only N output rows are written.
int qfn_mmq_fp4_hc_down_vec_preq(const void* W_fp4_fast, const void* X_q8,
                                 float* out_f32, int N, hipStream_t stream);

// Nine to 64 rows of a dense product in one launch that reads each weight row
// once. Every row has the bits of the 1-8 row forms. Q8_0 takes any shape and
// an optional gate (output = up * silu(gate)), Q6_K only the 248320-row
// vocabulary at K 2048 or 2560. Returns -1 for anything else.
int qfn_mmq_dense_tiles_preq(int weight_type, const void* W, const void* W_gate,
                             const void* X_q8, float* out_f32, int M, int N,
                             int K, hipStream_t stream);

// Dense Q6_K GEMV over pre-quantized Q8_1 activations (the ROC LM
// head on narrow batches). K is a multiple of 256, 1 <= N <= 32.
// Only N output rows are written.
int qfn_mmq_q6_K_dense_vec_preq(const void* W_q6_K, const void* X_q8,
                                float* out_f32, int M, int N, int K,
                                hipStream_t stream);

// Dense K-quant (Q4_K/Q5_K/Q6_K) projections, the Qwen4 Q4_K_M dense
// tensors. The vector form reads 1-8 rows of pre-quantized Q8_1 activations
// (qfn_mmq_quantize_q8_1's layout); K is a multiple of 256. Token-major
// output; only N rows are written.
int qfn_mmq_kquant_dense_vec_preq(int weight_type, const void* W,
                                  const void* X_q8, float* out_f32, int M,
                                  int N, int K, hipStream_t stream);
// silu(W_gate . x) * (W_up . x) for 1-8 pre-quantized rows of a dense
// Q4_K/Q5_K/Q6_K/Q8_0 pair of one shape (Qwen4's shared expert); output
// [N][M].
int qfn_mmq_kquant_gated_dense_vec_preq(int weight_type, const void* W_gate,
                                        const void* W_up, const void* X_q8,
                                        float* out_f32, int M, int N, int K,
                                        hipStream_t stream);
// The matrix form quantizes its N float rows itself (mmq tiles).
int qfn_mmq_kquant_dense(int weight_type, const void* W, const float* X_f32,
                         float* out_f32, int M, int N, int K,
                         hipStream_t stream);

int qfn_mmq_build_ids_maps(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, hipStream_t stream);

int qfn_mmq_q8_0_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q4_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q5_1_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q5_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q6_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

}
