// raon1_router_gemm.hpp — the prompt pass's router as one GEMM plus one
// top-k launch per MoE block and prompt chunk
// (SUPERROC_RAON1_PF_ROUTER_BATCH=2).
//
// Mode 1 (raon1_router_batch.hip) runs one 256-thread workgroup per token row
// and recomputes every expert score as single dots, re-reading the whole gate
// matrix per row. Mode 2 instead scores the chunk as one matrix multiply —
// tokens x 2560 times the gate transposed — with the prompt pass's pipelined
// F32 kernel (f32_gemm_s128, the mix kernel), then runs one top-k launch
// that only reads the scores. The GEMM accumulates in k order while mode 1
// chains 32-wide warp sums, so the dots agree to float noise (not bit-equal);
// the top-k keeps mode 1's rule (strict greater, lowest id on a tie, the same
// u-ascending weight sum and scale).

#ifndef SUPERROC_MODELS_RAON1_ROUTER_GEMM_HPP_
#define SUPERROC_MODELS_RAON1_ROUTER_GEMM_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::raon1::gpu {

/// Read once. SUPERROC_RAON1_PF_ROUTER_BATCH=2 routes the prompt pass's
/// router through router_gemm_topk below; =1 keeps mode 1 (router_batch);
/// unset keeps the eight-row dispatch. Returns 0, 1 or 2.
int RouterBatchMode();

/// scores = x * gate^T as one multiply: x [rows][k], gate [n_expert][k],
/// scores [rows][n_expert] (row-major, stride n_expert). The pipelined
/// 128-column F32 stage kernel, tile 32.
void router_gemm_scores(const float* x, const float* gate, float* scores,
                        std::uint32_t rows, std::uint32_t n_expert,
                        std::uint32_t k, hipStream_t stream);

/// Top-k over the scores of router_gemm_scores: one wave (32 threads) per
/// token row, no shared memory, no shuffle inside a ternary or a divergent
/// branch. Reads scores[row * score_stride + e] and bias[e] (or null),
/// writes ids/weights[row * out_stride + u] for u < n_used with mode 1's
/// rule and weight arithmetic. n_expert <= 256, n_used <= 32.
void router_gemm_topk(const float* scores, const float* bias, int* ids,
                      float* weights, std::uint32_t n_expert,
                      std::uint32_t n_used, float w_scale, float norm_eps,
                      std::uint32_t rows, std::uint32_t score_stride,
                      std::uint32_t out_stride, hipStream_t stream);

/// Both steps at once for the prompt pass: the scores land in `scores`
/// ([rows][n_expert], caller-owned scratch), then the top-k. x has
/// x_stride floats per row, ids/weights out_stride per row.
void router_gemm_topk_pass(const float* x, const float* gate, const float* bias,
                           float* scores, int* ids, float* weights,
                           std::uint32_t k, std::uint32_t n_expert,
                           std::uint32_t n_used, float w_scale, float norm_eps,
                           std::uint32_t rows, std::uint32_t x_stride,
                           std::uint32_t out_stride, hipStream_t stream);

}  // namespace superroc::models::raon1::gpu

#endif  // SUPERROC_MODELS_RAON1_ROUTER_GEMM_HPP_
