// Inkling 2 Loop batched prompt pass: n <= 2048 tokens through the same walk
// as the decode step, every op batched over n. K/V planes are F16, shared
// with the decode path (see inkling2_prefill_attention.hpp).
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_PREFILL_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_PREFILL_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models {
struct QwenModelWeights;
}

namespace superroc::hip {

class QwenGpuArena;

/// Batched prompt pass over n <= 2048 tokens starting at pos0.
/// Runs the same walk as ExecuteInkling2DecodeStep (prelude, core passes with
/// control gates, outro) with every op batched over n: embedding + token
/// norm, depth mixes, norms, projections (batched GEMM), r/clips/tau, short
/// convolutions over the chunk (continuing each slot's conv state, leaving
/// the chunk's last tokens' state), K/V write for n rows (ring for local
/// slots), Inkling2WmmaPrefillAttention, output gate, router +
/// superroc_fp4_moe_prefill_situ, control combine, output head.
///
/// When want_all_logits is false, only the last token's logits are produced
/// (in the decode scratch logits + sampled, like the decode step). When true,
/// all n rows are written to logits_all_out [n][vocab] (device, must hold
/// n * vocab floats); the scratch logits still receive the last row.
///
/// `image_rows` is `[n_img][hidden]` F32 already on the device. `image_slots`
/// are chunk-relative row indices, host, ascending, one per row. Those rows
/// are copied raw over the token-norm output (token rows are the only ones
/// normalized). `n_img == 0` is the text path.
/// When row_conv_out is non-null it must hold n * LoopSlotCount(config) *
/// ConvStateFloats(config) floats; every LaunchPrefillConvChunk then also
/// records row t's history into
/// row_conv_out[t * stride + (slot * ConvStateFloats(config)) +
/// (seg_offset + c) * (width - 1) + j] with
/// stride = LoopSlotCount(config) * ConvStateFloats(config). Null keeps
/// today's launches bit-identical.
/// When tap_host_out is non-null it is HOST memory holding
/// n * tap_count * hidden floats (tap_count =
/// arena.GetTargetLayerCapture().size(), row-major per token). The pass
/// copies, per token row, the DSpark target taps (the
/// exact quantities): the residual entering each tapped walk visit, and
/// the final-norm row for tap id LoopSlotCount(). The copies complete
/// before the pass returns. Null keeps today's launches bit-identical.
/// Throws before any kernel on an illegal shape. Does not enter HIP graph
/// capture.

// INKPF Q8 measurement: per-op totals over the timed PrefillControl calls
// (see the .hip). All zero unless SUPERROC_INK_CONTROL_PROFILE=1 was set
// for those calls; the hooks that fill it are null by default.
struct InkpfControlSummary {
  long long calls = 0;
  double norm_ms = 0.0;
  double down_ms = 0.0;
  double gain_ms = 0.0;
  double forget_ms = 0.0;
  double combine_ms = 0.0;
};
void InkpfControlSummaryReset();
InkpfControlSummary InkpfControlSummaryGet();

// LDS-tiled F32 router GEMM, Y[n][128] = X[n][2304] * W[128][2304]^T
// (same outputs, bit for bit, as LaunchBatchedGEMM with an F32
// weight). SUPERROC_INK_ROUTER_TILE picks <TB>x<TE> ("0" = old call);
// unset picks the compiled default (the measured fastest tile).
void LaunchInkRouterTiledF32(const float* w, const float* x, float* y,
                             std::uint32_t n, hipStream_t stream);

/// The state of one row that a prompt pass keeps on its way, as if it had ended
/// there: `conv` receives the convolution history after `rows` tokens (all
/// slots, as in the arena), and `scored` runs while the arena's scratch holds
/// the logits and the token of that row. It may queue copies on the arena's
/// stream. The attention rows need no copy: the local rings hold a whole pass
/// more than their window.
struct InkPromptKeep {
  std::uint32_t rows = 0;
  float* conv = nullptr;
  std::function<void()> scored;
};

void Inkling2PromptPass(
    QwenGpuArena& arena, const models::QwenModelWeights& weights,
    const tokenization::TokenId* tokens, std::uint32_t n, std::uint32_t pos0,
    bool want_all_logits, float* logits_all_out_or_null,
    const float* image_rows = nullptr,
    const std::uint32_t* image_slots = nullptr, std::uint32_t n_img = 0,
    float* row_conv_out = nullptr, float* tap_host_out = nullptr,
    std::uint32_t tap_first_row = 0, const InkPromptKeep* keep = nullptr);

// F16 routed gate/up hook for superroc_fp4_moe_prefill_situ_ex. ctx is an
// InkMoeF16Ctx; writes gu_pos[p * m2 + c] for every live group position p.
// Runs every stage on the null stream; a synchronous hipMemcpy is fine there.
struct InkMoeF16Ctx {
  const void* w = nullptr;
  superroc::models::qwen38_flash_next::rocm::WeightType type =
      superroc::models::qwen38_flash_next::rocm::WeightType::kQ4_0_ROCMFP4;
  std::uint32_t tile_rows = 64;
  // Merged down stack (expert e owns k rows of n_ff) for InkMoeDownF16.
  const void* w_down = nullptr;
  // Expert SITU coefficients for the fused gate/up+SITU path.
  float situ_beta = 0.0f;
  float situ_linear_beta = 0.0f;
};

// SUPERROC_INK_MOE_SITU_FUSED (read once): =1 runs the kPair InkSitu kernel
// into position-major s.h16 instead of the F32 gu_pos store, =2 runs the exact
// exact non-paired remap kernel; the down hook skips NarrowActivations(hs)
// on either fused path. Default off (unset or "0").
bool InkMoeSituFusedOn();

// SUPERROC_INK_MOE_SITU_FUSED as an int (0 = off, 1 = kPair, 2 = remap).
int InkMoeSituFusedMode();

int InkMoeGateUpF16(void* ctx, const float* x, const int* ids,
                    const int* token_slots, int n_tokens, int n_used,
                    int n_expert, int k, int m2, float* gu_pos);

// The fused gate/up GEMM + SITU epilogue behind SUPERROC_INK_MOE_SITU_FUSED=1:
// the kPair InkSitu kernel over the merged gate/up stack (w_expert_rows =
// 2 * n_ff, up = w + n_ff rows), rows_token -> rows_pos, F16 h16 out. The
// down GEMM reads that h16 directly. Exposed for the exact test.
int InkMoeGateUpSituFused(const InkMoeF16Ctx* c, const __half* x16,
                          const int* tiles, std::uint32_t n_tiles,
                          const int* pad_bounds, const int* rows_token,
                          const int* rows_pos, __half* h16, int k, int n_ff,
                          hipStream_t stream);

// The exact gate/up GEMM + SITU epilogue behind SUPERROC_INK_MOE_SITU_FUSED=2:
// the non-paired kernel with the gate/up row remap over the merged gate/up
// stack (m = n_ff, w_expert_rows = 2 * n_ff), rows_token -> rows_pos,
// F16 h16 out, bit-identical to the old three steps. Exposed for the test.
int InkMoeGateUpSituRemap(const InkMoeF16Ctx* c, const __half* x16,
                          const int* tiles, std::uint32_t n_tiles,
                          const int* pad_bounds, const int* rows_token,
                          const int* rows_pos, __half* h16, int k, int n_ff,
                          hipStream_t stream);

// F16 routed down hook for superroc_fp4_moe_prefill_situ_ex. ctx is the SAME
// InkMoeF16Ctx the gate/up hook ran with in this MoE call (its compaction is
// reused); writes y[t * k + c] for every token.
int InkMoeDownF16(void* ctx, const float* hs, const float* slot_w,
                  const int* token_slots, int n_tokens, int n_used,
                  int n_expert, int n_ff, int k, float* down_pos, float* y);

// The F16 MoE pipeline without the int8 grouper. Same numerics as
// superroc_fp4_moe_prefill_situ_ex with InkMoeGateUpF16 + InkMoeDownF16,
// but the compaction (ExpertCounts + host tile map + RoutedCompact) feeds
// RoutedF16Gemm directly into slot-major rows, the SITU epilogue folds into
// InkSituSlotF16, and the weighted gather reads the router weights directly.
// Every stage runs on `stream` (not the null stream). Returns
// SUPERROC_FP4_OK (0) or a SUPERROC_FP4_ERR_* code.
int InkMoeF16Pipeline(
    const void* gate_up, const void* down,
    superroc::models::qwen38_flash_next::rocm::WeightType type, const float* x,
    const int* ids, const float* weights, int n, int n_used, int n_expert,
    int k, int n_ff, float beta, float lb, float* y, hipStream_t stream,
    const __half* x16_ready = nullptr);

// The attention prologue's six separate launches (q/k L2 clip, v per-head
// RMS, rel L2 clip, tau scale on q and rel), exposed for the exact test.
void LaunchPrefillL2Clip(const float* x, const float* scale, float* out,
                         std::uint32_t heads, std::uint32_t head_dim,
                         std::uint32_t n, float threshold, hipStream_t stream);
void LaunchPrefillPerHeadRmsNorm(const float* x, float* out,
                                 std::uint32_t heads, std::uint32_t head_dim,
                                 std::uint32_t n, float eps,
                                 hipStream_t stream);
void LaunchPrefillScaleByTau(float* x, const float* taus, std::uint32_t dim,
                             std::uint32_t n, hipStream_t stream);

// control-down on the matrix units (quality-gated, opt-in): the (a) row
// norms, the old (b) down kernel, the new fused norm+down launcher, and the
// F16 weight-copy builder the new path reads.
void LaunchPrefillControlNorm(const float* cur, const float* msg,
                              float* gate_pair, std::uint32_t hidden,
                              std::uint32_t n, hipStream_t stream);
void LaunchPrefillControlDownOld(const float* gate_pair, const float* down_w,
                                 float* gate_ranked, std::uint32_t n,
                                 std::uint32_t k2h, hipStream_t stream);
void LaunchPrefillControlDownMma(const float* cur, const float* msg,
                                 const void* down_f16, float* gate_ranked,
                                 std::uint32_t n, std::uint32_t hidden,
                                 hipStream_t stream);
// Test hook: the matrix-unit control down in a chosen form, two reads of
// cur / msg (one_read false) or one (SUPERROC_INK_CTRL_ONEREAD); hidden 2304.
void LaunchPrefillControlDownMmaForm(const float* cur, const float* msg,
                                     const void* down_f16, float* gate_ranked,
                                     std::uint32_t n, bool one_read,
                                     hipStream_t stream);
const void* Inkling2CtrlWeightF16(const void* f32_dev, std::size_t n,
                                  hipStream_t stream);

// gain/forget + combine on the matrix units (quality-gated, opt-in):
// the new fused launcher, and the fused old kernel (gain/forget<true> +
// combine) the extended test uses as the reference.
void LaunchPrefillControlGainForgetMma(
    const float* gate_ranked, const void* gain_f16, const void* forget_f16,
    const float* cur_src, float* cur_out, const float* msg, std::uint32_t n,
    std::uint32_t hidden, hipStream_t stream);
void LaunchPrefillControlGainForgetCombineRef(
    const float* gate_ranked, const float* gain_w, const float* forget_w,
    float* gain, float* forget, std::uint32_t n, std::uint32_t hidden,
    const float* cur_src, float* cur_out, const float* msg, hipStream_t stream);

// The same prologue as LaunchPrefillAttnPrologue, one wave per job and no
// barriers, bit-identical to it (SUPERROC_INK_PF_PROLOGUE_WAVE=1 selects it
// there). Returns false without launching unless head_dim is 128 and
// rel_dims is 16.
bool LaunchPrefillAttnPrologueWave(float* q, const float* q_scale, float* k,
                                   float* v, float* rel, const float* rel_scale,
                                   const float* taus_or_null, std::uint32_t n,
                                   std::uint32_t heads, std::uint32_t kv_heads,
                                   std::uint32_t head_dim,
                                   std::uint32_t rel_dims, float qk_clip,
                                   float rel_clip, float eps,
                                   hipStream_t stream, bool kv_in_conv);
// The fused attention prologue: one launch replacing the six above.
// taus_or_null is d_taus on global (!swa) visits, nullptr on swa visits;
// tau scales q and rel only, as a second multiply like ScaleByTau.
// kv_in_conv (SUPERROC_INK_LOOP_FUSE2=1): the K/V conv epilogue already ran
// the k clip / v RMS and wrote the F16 planes, so only the q and rel segments
// run (k / v are not read); default false = all four segments.
void LaunchPrefillAttnPrologue(float* q, const float* q_scale, float* k,
                               float* v, float* rel, const float* rel_scale,
                               const float* taus_or_null, std::uint32_t n,
                               std::uint32_t heads, std::uint32_t kv_heads,
                               std::uint32_t head_dim, std::uint32_t rel_dims,
                               float qk_clip, float rel_clip, float eps,
                               hipStream_t stream, bool kv_in_conv = false);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_PREFILL_HPP_
