#pragma once

// Single-token (decode) fused entry points for the delta-rule layer. Each
// combines adjacent per-token steps into one launch with the same arithmetic
// as the separate kernels they replace.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::nemochonk::rocm {

/// Single-token delta-rule front end in one launch: the causal conv + SiLU
/// (GdpConvSiluLauncher), the conv state carry, the q/k L2 norms and the
/// beta/g scalars (GdpPrepLauncher), with the same arithmetic and layout.
///   x         [1][16896]        conv input (mixed q/k/v row)
///   weight    [16896][4]        ssm_conv1d
///   state     [3][16896]        conv state, updated in place (may alias
///                               nothing else)
///   out       [1][16896]        silu(conv) rows with q/k normalised in place
///   beta_in   [72]              ssm_beta x
///   alpha_in  [24]              ssm_alpha x
///   dt_b      [24]              ssm_dt bias
///   ssm_a     [24]              ssm_a
///   beta_out  [72]              sigmoid(beta_in); may alias beta_in
///   g_out     [24]              softplus(alpha + dt_b) * ssm_a
/// Returns false, launching nothing, on an unusable argument or launch error.
bool GdpFrontFused(const float* x, const float* weight, float* state,
                   float* out, const float* beta_in, const float* alpha_in,
                   const float* dt_b, const float* ssm_a, float* beta_out,
                   float* g_out, hipStream_t stream);

/// Single-token recurrence with the gated RMSNorm epilogue folded in: the
/// three gated-delta sub-steps over the 24 delta states followed by the
/// per-head gate / RMSNorm / ssm_norm epilogue, in one launch per head.
///   mixed   [1][16896]          normalised q/k, untouched v
///   beta    [72]                sigmoid beta, step-major
///   g       [24]                log decay
///   state   [24][64][128]       in/out delta state
///   gate    [1536]              attn_gate x, head-major
///   norm_w  [1536]              ssm_norm
///   out     [1536]              epilogue output
/// Returns false, launching nothing, on an unusable argument or launch error.
bool GdpRecurrentEpilogue(const float* mixed, const float* beta, const float* g,
                          float* state, const float* gate, const float* norm_w,
                          float* out, hipStream_t stream);

/// Converts a router gate matrix (gate_inp, F32, `count` elements) to a
/// half copy for the single-token decode path. `src` and `dst` must be
/// 16-byte aligned and `count` a multiple of 4 (the engine's gate matrix is
/// 512 x 3072). The conversion is round-to-nearest; every normal weight of
/// the shipped artifacts is exactly representable in f16.
bool RouterToFp16(const float* src, __half* dst, std::size_t count,
                  hipStream_t stream);

/// Single-token MoE router: the same sigmoid probabilities, biased scores,
/// top-10 ids and normalized weights as MoeRouter for one token.
///   sc        [3072]            pre-attention stream read
///   gate_inp  [512][3072]       router gate rows, F32 (16-byte aligned)
///   gate_fp16 [512][3072]       optional f16 copy of gate_inp (16-byte
///                               aligned rows); null selects the exact F32
///                               score pass. With a copy, the scores come from
///                               the half weights and, when the 10th and 11th
///                               scores are within 1e-3, the boundary band is
///                               recomputed in exact F32 before selection.
///   bias      [512]             expert bias
///   ids       [10]              selected expert ids
///   weights   [10]              normalized weights
/// floor and leave_out work as in MoeRouter: unset or 0 keeps every byte as
/// today.
/// Returns false, launching nothing, on an unusable argument or launch error.
bool MoeRouterDecode(const float* sc, const float* gate_inp,
                     const __half* gate_fp16, const float* bias,
                     std::int32_t* ids, float* weights, hipStream_t stream,
                     float floor = 0.0f, bool leave_out = false);

/// scores has 2 * kMoeExperts floats per input row. floor and leave_out work
/// as in MoeRouter: unset or 0 keeps every byte as today.
bool MoeRouterVerify(const float* sc, const float* gate_inp,
                     const __half* gate_fp16, const float* bias,
                     std::int32_t* ids, float* weights, float* scores,
                     unsigned rows, hipStream_t stream, float floor = 0.0f,
                     bool leave_out = false);

}  // namespace superroc::models::nemochonk::rocm
