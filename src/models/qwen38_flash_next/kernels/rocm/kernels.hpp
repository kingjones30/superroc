#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KERNELS_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KERNELS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/sampling.hpp"
#include "src/models/qwen/vision/rope.hpp"
// the FP4->F16 prefill launcher declarations moved to core.
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"

/// Model-private HIP launchers for everything outside the quantized GEMM
/// tier. Activations are row-major float32 [tokens][dim] unless noted; every
/// launch is asynchronous on `stream`. Weights referenced here are device
/// pointers in their GGUF encoding.
namespace superroc::models::qwen38_flash_next::rocm {

/// Widest speculative copy verification batch (
/// SUPERROC_FN_COPY_VERIFY_ROWS=16|32|64|96|128): a prompt-lookup copy may
/// propose up to this many source tokens, so the verify serves that many rows.
/// Neural (MTP) rounds stay at kMaxMtpDraftTokens; only copy rounds reach this
/// depth. 128 is the widest: the greedy prediction buffer and the per-row
/// rollback snapshot slots both hold one entry per verify row.
inline constexpr std::uint32_t kMaxCopyVerifyRows = 128;

/// Stable per-prefix rollback addresses. Growing the depth does not move
/// existing buffers or invalidate graphs captured for a smaller batch.
struct RollbackRows {
  float* rows[kMaxCopyVerifyRows]{};
};

// Recurrent rollback keeps exact FP32 keys/decays/betas/errors of each
// token but the last of a speculative batch. The batch reads the state
// before it and writes its final state to a second buffer, so the earlier
// state survives without a copy. No inverse or quantization. Rows round up
// to 16 bytes: the second state buffer follows them in one allocation and
// the row-split kernel reads the state with float4 loads.
constexpr std::size_t GdnRollbackRowFloats(std::uint32_t /*row*/,
                                           std::uint32_t k_heads,
                                           std::uint32_t v_heads,
                                           std::uint32_t dim) {
  return (std::size_t{k_heads} * dim + v_heads * (dim + 2) + 3) / 4 * 4;
}
/// Replays the first `keep` saved token updates onto `state`, the state
/// before the speculative batch, in place.
void RestoreGdnState(float* state, RollbackRows snapshots, std::uint32_t keep,
                     std::uint32_t k_heads, std::uint32_t v_heads,
                     hipStream_t stream);

/// Compact kernel arguments for restoring one or two accepted rows across
/// 30 Qwen4 or 36 Flash-Next linear layers. These are borrowed device pointers.
// Qwen4-only grouped replay with all seven possible kept prefixes.
struct GdnLayer79 {
  float* state;
  const float* rows[7];
  float* conv;
  const float* saved_conv;
};
struct GdnGroup79 {
  GdnLayer79 layers[32];
  unsigned count;
};
static_assert(sizeof(GdnGroup79) < 3072);
bool Restore79(const GdnGroup79& group, unsigned keep, hipStream_t stream);

struct GdnRestoreLayer {
  float* state;
  const float* rows[2];
  float* conv;
  const float* saved_conv;
};
struct GdnRestoreGroup {
  static constexpr std::uint32_t kCapacity = 36;
  GdnRestoreLayer layers[kCapacity];
  std::uint32_t count;
};
/// False declines the whole operation before launching any device work.
bool RestoreGdnGrouped(const GdnRestoreGroup& group, std::uint32_t keep,
                       std::uint32_t k_heads, std::uint32_t v_heads,
                       std::size_t conv_elems, hipStream_t stream);

/// GGUF type ids the runtime accepts for the small-matrix and lookup paths.
enum class WeightType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kBF16 = 30,
  // FLASHNEXT: superroc's ROC quantizer ROCmFP4 pair. Values must stay equal to
  // the core::GgmlType constants so a WeightType round-trips the GGUF type.
  kQ4_0_ROCMFP4 = 100,
  kQ4_0_ROCMFP4_FAST = 101,
  kQ4_0_ROCMFP4_FINE = 136,
  kQ5_0_ROCMFP5 = 141,
};

/// res[t][s][hidden] = table[tokens[t]] for every stream s (Q8_0 rows).
void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream);

/// out[t][d] = rmsnorm(x[t][d]) * gamma[d]; `groups` independent norms of
/// `dim/groups` elements each share the gamma row. gamma may be null.
void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream);

/// Hyper-connection mix epilogue: mixed[t][i] = mean_s xn[t][s][i] *
/// sigmoid(gate[t][s][i]); with `inject_w` ([streams][hc_dim] f32) also
/// inject[t][s] = dot(inject_w[s], xn[t]).
/// Partial sums per inject logit the fused epilogue emits; `inject` holds
/// n_tokens * streams * HcInjectParts(hidden) floats.
std::uint32_t HcInjectParts(std::uint32_t hidden);
std::uint32_t HcInjectPartsVec4(std::uint32_t hidden);
/// A non-null `mixed_q8` (hidden % 32 == 0) also receives mixed as the
/// small-batch projections' Q8_1 rows, byte-identical to
/// qfn_mmq_quantize_q8_1. Non-null `mixed_fp4_q`/`mixed_fp4_d` also receive
/// mixed in the FP4 GEMV's Q8_1 form (int8 codes, one float scale per 32),
/// byte-identical to superroc_fp4_k_q8_1_quant up to a sign that cancels
/// (QuantizeFp4Q8Rows).
void HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8 = nullptr,
                   std::int8_t* mixed_fp4_q = nullptr,
                   float* mixed_fp4_d = nullptr);
/// The producers' FP4-form quantization (HcMixEpilogue, the GDN epilogue)
/// over n contiguous values (n % 32 == 0): the same codes and scales as
/// superroc_fp4_k_q8_1_quant, up to a sign that cancels on a magnitude tie.
void QuantizeFp4Q8Rows(const float* x, std::size_t n, std::int8_t* qs,
                       float* ds, hipStream_t stream);
/// Four adjacent hidden lanes per thread. The model's four-stream geometry
/// emits HcInjectPartsVec4(hidden) partial sums per inject logit.
void HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream);
/// The vec4 epilogue over an F16 `xn` (the F16 mixer input route); the
/// four-stream geometry is the caller's contract. Non-null `mixed_half` /
/// `mixed_q8` also receive the mixed rows as F16 and in the W8A8 tiled Q8
/// layout (K = hidden).
void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream, std::size_t xn_pitch = 0);

/// Copy the attention mixer's projected F32 rows into one DFlash tap.
void DFlashMixedRows(const float* mixed, float* out, std::uint32_t rows,
                     std::uint32_t hidden, std::uint32_t taps,
                     hipStream_t stream);

/// Mean of four live HC streams, stored at a single tap in [row,tap,hidden].
/// When non-null res16 holds the live BF16 representation of the residual.
void DFlashStreamMean(const float* res, const void* res16, float* out,
                      std::uint32_t rows, std::uint32_t hidden,
                      std::uint32_t taps, hipStream_t stream);

/// res[t][s][i] += block_out[t][i] * 2*sigmoid(inject[t][s] / streams), and
/// when `gamma` is non-null also the next mixer's grouped RMSNorm of the
/// updated residual into `xn`.
/// `inject` is [t][s][inject_parts] partial sums (1 part for a plain GEMM).
/// Concatenated decode requests retain scalar reduction with `decode=true`.
void HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode = false);
/// The one-block-per-stream HcCombine that also writes xn's Q8_1 rows (as
/// qfn_mmq_quantize_q8_1 would) to `xn_q8` for a small-batch mixer down
/// projection. False, with nothing launched, without `gamma` or unless
/// hidden % 32 == 0.
bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream);
/// HcCombineQ8_1 with the decode MoE epilogue formed in registers: the
/// block output is MoeEpilogue's one-slot result over `down_e` (routed
/// output, weights 1.0f) and the gated shared expert (`shared_out`,
/// sigmoid of moe_gate[t * gate_stride]), never written. A null `gamma`
/// updates only the residual, as in HcCombine; otherwise xn and its Q8_1
/// rows are written (the caller guarantees hidden % 32 == 0 then).
void HcCombineMoeQ8_1(float* res, const float* down_e, const float* shared_out,
                      const float* moe_gate, std::uint32_t gate_stride,
                      const float* inject, std::uint32_t inject_parts,
                      const float* gamma, float* xn, void* xn_q8,
                      std::uint32_t n_tokens, std::uint32_t hidden,
                      std::uint32_t streams, float eps, hipStream_t stream);
/// HcCombineMoeQ8_1 with the eight-slot decode MoE epilogue formed in
/// registers: the block output is MoeEpilogueKernel's result over
/// `down_e` ([tokens][8][hidden] F32 rows), `weights` ([tokens][8]) and
/// the gated shared expert, never written.
void HcCombineMoe8Q8_1(float* res, const float* down_e, const float* weights,
                       const float* shared_out, const float* moe_gate,
                       std::uint32_t gate_stride, const float* inject,
                       std::uint32_t inject_parts, const float* gamma,
                       float* xn, void* xn_q8, std::uint32_t n_tokens,
                       std::uint32_t hidden, std::uint32_t streams, float eps,
                       hipStream_t stream);
/// HcCombine writing the normalized output as F16, the width the next
/// mixer's projection and epilogue consume on the F16 mixer input route.
/// A non-null `xn_q8` also receives the norm quantized into the tiled Q8
/// layout (`Q8TiledBytes(n_tokens, streams * hidden)`) for the W8A8 down
/// projection; hidden must be a multiple of 32. A non-null `defer_w`
/// ([tokens][streams]) defers the residual update: res is left unchanged,
/// the stream weights land in defer_w, and true is returned. The update is
/// then owed by HcCombineMoeF16 (prior_out, prior_w) or HcApplyDeferred.
/// A deferring combine given `inject_w` also writes the next mixer's
/// inject partials to `inject_out` (see HcCombineMoeF16).
bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w = nullptr, float* inject_out = nullptr,
                  const float* inject_w = nullptr, std::size_t xn_pitch = 0);
/// Applies the residual update a deferring HcCombineF16 left out (four
/// streams), with the same arithmetic.
void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream);
/// HcCombineF16 with the MoE epilogue fused in: the block output is
/// MoeEpilogueVec4F16's result over `expert_out` ([tokens][used][hidden]
/// F16 rows), `weights`, the gated shared expert; it is formed in
/// registers and never written. Returns false (launching nothing) for a
/// geometry the fused kernel does not cover (four 2,560-wide streams).
/// A null gamma updates only the residual; otherwise xn_q8 is required.
/// A non-null `prior_out` first applies a deferred HcCombineF16 update
/// (its block output and `prior_w` stream weights). A non-null `inject_w`
/// (with gamma and `prior_out`) also writes the next mixer's inject partials
/// to `inject_out`, as HcMixF16Gemm would from the F16 norm; they may
/// replace this combine's own `inject` logits.
bool HcCombineMoeF16(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream,
    const float* prior_out = nullptr, const float* prior_w = nullptr,
    float* inject_out = nullptr, const float* inject_w = nullptr,
    bool striped = false, std::size_t xn_pitch = 0);
/// HcCombineF16 with a deferred update and inject partials on the prompt pass
/// of the 2560-wide profile, in a kernel made for that shape. Same bytes.
/// HcCombineF16 calls it. The rows hold four streams: the caller has checked
/// that. For another width, other inject parts or a missing buffer it returns
/// false and launches nothing. The residual is only read.
bool HcCombineVec2560(const float* res, const float* block_out,
                      const float* inject, std::uint32_t inject_parts,
                      const float* gamma, __half* xn, void* xn_q8,
                      std::uint32_t n_tokens, std::uint32_t hidden, float eps,
                      hipStream_t stream, float* defer_w, float* inject_out,
                      const float* inject_w, std::size_t xn_pitch = 0);

/// The BF16 residual of the wide prompt pass (SUPERROC_FN_PF_RES_BF16): the
/// combines below keep it in BF16 between layers ([tokens][streams * hidden]
/// upper halves of the F32 bit patterns), accumulate in F32 and round to
/// nearest even only on store.
/// dst = src narrowed to BF16, `count` elements (a multiple of four).
void NarrowResidual(const float* src, void* dst, std::size_t count,
                    hipStream_t stream);
/// dst = src widened to F32, `count` elements (a multiple of four).
void WidenResidual(const void* src, float* dst, std::size_t count,
                   hipStream_t stream);
/// HcCombineF16 over a BF16 residual. Returns false, launching nothing,
/// unless streams == 4, hidden % 128 == 0 and hidden <= 2560; otherwise
/// true, with the update deferred exactly when `defer_w` is non-null.
bool HcCombineF16Res(void* res, const float* block_out, const float* inject,
                     std::uint32_t inject_parts, const float* gamma, __half* xn,
                     void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     float* defer_w = nullptr, float* inject_out = nullptr,
                     const float* inject_w = nullptr, float* inv_rms = nullptr,
                     bool half_rows = false);
/// F32 copy of `count` F16 elements (a multiple of four).
void WidenHalfRows(const __half* src, float* dst, std::size_t count,
                   hipStream_t stream);
/// HcApplyDeferred over a BF16 residual.
void HcApplyDeferredRes(void* res, const float* block_out, const float* w,
                        std::uint32_t n_tokens, std::uint32_t hidden,
                        hipStream_t stream);
/// HcCombineMoeF16 over a BF16 residual; a deferred update applied through
/// `prior_out` is rounded as its own store would have been.
bool HcCombineMoeF16Res(
    void* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t n_tokens,
    std::uint32_t hidden, std::uint32_t streams, float eps, hipStream_t stream,
    const float* prior_out = nullptr, const float* prior_w = nullptr,
    float* inject_out = nullptr, const float* inject_w = nullptr,
    float* inv_rms = nullptr, bool half_rows = false);

/// x[i] = silu(x[i] * scale), in place over `count` floats.
void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream);
/// Decode (1-8 rows) hyper-connection mixer projections over BF16 weights
/// (Qwen4-35B-A3B): lo[t][r] = W_down[r] . xn[t] for `rows` x `k` (k a
/// multiple of 8192, aligned rows), and gate[t][r] = W_up[r] .
/// silu(lo[t] * scale) for a rank of exactly 256 (SiluScale folded in; `lo`
/// keeps its pre-activation values). False, with nothing launched, when the
/// shape or alignment does not fit.
bool HcBf16DownGemv(const void* w, const float* xn, float* lo,
                    std::uint32_t tokens, std::uint32_t rows, std::uint32_t k,
                    hipStream_t stream);
bool HcBf16UpSiluGemv(const void* w, const float* lo, float scale, float* gate,
                      std::uint32_t tokens, std::uint32_t rows,
                      std::uint32_t rank, hipStream_t stream);
/// SiluScale over `rows` rows of `k` that also writes x's Q8_1 rows, each
/// `k_padded` wide, to `x_q8` as qfn_mmq_quantize_q8_1 would (the padding
/// blocks are left as they are). False, with nothing launched, unless k and
/// k_padded >= k are multiples of 32.
bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream);
/// gate[i] = silu(gate[i]) * up[i], in place in `gate`.
void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream);
/// Swiglu that also writes gate's FP4 GEMV Q8_1 rows (codes qs, one scale per
/// 32 in ds). False, with nothing launched, unless count % 32 == 0.
bool SwigluFp4Q8(float* gate, const float* up, std::size_t count,
                 std::int8_t* qs, float* ds, hipStream_t stream);
/// out[i] = silu(gate[i]) * up[i] as F16 (`count` elements).
void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream);
/// silu(gate) * up over n_rows rows of k elements, written only into the
/// W8A8 tiled Q8 layout `out_q8`; false (nothing launched) unless k % 32 == 0.
bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream);
/// x[i] *= sigmoid(g[i]).
void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream);
/// SigmoidMul that also writes x's Q8_1 rows to `x_q8` as
/// qfn_mmq_quantize_q8_1 would for unpadded rows. False, with nothing
/// launched, unless count is a multiple of 32.
bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream);

/// out[t][m] = sum_k W[m][k] * x[t][k] for F32/BF16/F16 weights; meant for
/// the narrow projections (routers, alpha/beta, indexer, inject) that the
/// quantized tier does not cover.
/// Converts `count` floats to BF16 (or F16) for a 16-bit hipBLAS GEMM.
void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream);
/// F16 or BF16 copies of `rows` F32 rows of `cols` elements (a multiple of
/// four), `pitch` elements apart.
void NarrowRows(const float* x, void* out, bool bf16, std::uint32_t rows,
                std::uint32_t cols, std::uint32_t pitch, hipStream_t stream);

/// W8A8 route for wide batches over Q8_0 weights: activations quantized per
/// 32-wide block into the tiled fragment layout (`Q8TiledBytes(batch, k)`
/// bytes, padded to the GEMM's 128-token macro tile), then an int8 WMMA
/// GEMM. out is [batch][m]. W8A8Gemm returns false, launching nothing, when
/// k is not a multiple of 32.
std::size_t Q8TiledBytes(std::size_t batch, std::size_t k);
void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream);
bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream,
              std::uint32_t order = kTokGroupDefault);

/// Gate and up projections over two Q8_0 tensors of shape [m][k] from one
/// tiled activation (as W8A8Gemm reads), with SwiGLU in the epilogue:
/// out[t][r] = F16(silu(gate) * up), bit-identical to two W8A8Gemm calls
/// followed by SwigluHalf. Needs batch >= 96, k % 32 == 0 and m % 64 == 0;
/// false, launching nothing, otherwise.
bool W8A8SwigluHalfGemm(const void* w_gate, const void* w_up,
                        const void* x_tiled, __half* out, std::size_t batch,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        std::uint32_t order = kTokGroupDefault);

/// Native wave64 launch, selected by W8A8Gemm for wide output projections.
/// Resolve the kernel before serving, without executing a projection.
hipError_t PrepareW8A8GemmWave64();
void W8A8GemmWave64(const void* w, const void* x_tiled, float* out,
                    std::size_t batch, std::size_t m, std::size_t k,
                    hipStream_t stream);

/// Q8_0 HC down projection [320,10240], SiLU(x / 4), then F16 output.
/// Matches the separate operators' rounding. Supports at least 96 tokens.
/// Flash-Next's 320 x 10240 mixer down projection only: any other `rows` x
/// `cols` (Qwen4's 256 x 8192) returns false and launches nothing.
/// `order`: the launch order (grid_tile.hpp); every order gives the same
/// bits.
bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, hipStream_t stream,
                   std::uint32_t rows = 320, std::uint32_t cols = 10240,
                   std::uint32_t order = kTokGroupDefault);

/// Stacked Q8_0 QKV projection, head normalization and RoPE in one launch.
/// Writes Q/gates in F32 and K/V caches in F16, preserving separate rounding.
/// Fixed geometry: [13312,2560] (24 query heads) or [9216,2048] (16), two KV
/// heads, 256 dimensions, 64 rotary, at least kF16WideRows tokens; cache
/// capacity must include position + tokens. `input_stride`: halves from one
/// input row to the next, zero for packed rows.
bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope = nullptr,
                      std::uint32_t rows = 13312, std::uint32_t cols = 2560,
                      std::size_t input_stride = 0);

/// Exact Q8_0 HC up projection and F16-input mixer for the Flash Next
/// 2560-hidden, rank-320 geometry. Returns false below 96 tokens or for other
/// shapes. low_rank must not overlap mixed_half; side outputs are optional.
/// `order`: the launch order (grid_tile.hpp); every order gives the same
/// bits.
/// A null `xn` with `res16`, `inv_rms` and `gamma` rebuilds each epilogue
/// sample as residual * inv_rms[token * 4 + stream] * gamma[stream * hidden +
/// h]. `block` and `defer_w` supply a deferred residual update (res + block *
/// w). A non-null `xn` ignores those pointers.
bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  std::uint32_t order = kTokGroupDefault,
                  const void* res16 = nullptr, const float* inv_rms = nullptr,
                  const float* gamma = nullptr, const float* block = nullptr,
                  const float* defer_w = nullptr, std::size_t half_pitch = 0,
                  const __half* block_half = nullptr, std::size_t xn_pitch = 0);

/// F16 activation rows [batch][k], Q8_0 weights dequantized to F16 in LDS,
/// F32 accumulation. out is [batch][m]. Unsupported shapes launch nothing.
bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, std::size_t input_stride = 0);
/// input_stride is in half elements; zero means k. Padded rows are supported
/// by the wide SSM output projection (batch >= 1024, m=2560, k=6144) and by
/// every k=2048 shape.
/// `order`: the launch order (grid_tile.hpp); every order gives the same
/// bits.
bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  std::size_t input_stride = 0,
                  std::uint32_t order = kTokGroupDefault,
                  __half* out_half = nullptr);
/// BF16 weight rows [m][k] times BF16 activation rows [batch][k] with one
/// F32 K16 chain per output. The chain of the token at place t of its text
/// starts ((t / 32) % 4) * 128 elements into K and wraps: hipBLASLt's
/// MT32x32x64 order (BlasLt::Gemm). `position` is the place of the first token.
/// out is [batch][m].
/// With fixed_order every chain starts at K element 0 instead: the result
/// of a token then does not depend on its place in the batch, and rows may
/// be padded: strides in elements from row to row, zero for packed.
bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   bool fixed_order = false, std::size_t input_stride = 0,
                   std::uint32_t weight_stride = 0, std::uint64_t position = 0);

/// SSM Q8_0 projection fused with its four-tap convolution. Supports
/// [m=16384,k=2560,channels=10240] and [m=12288,k=2048,channels=8192] from
/// kF16WideRows tokens. qkvz retains
/// every Z row plus the QKV rows required for tile boundaries and rolling
/// history; other QKV rows are not written. convolved is [tokens][channels].
/// history is read only; pass convolved=true to GatedDeltaNet to consume
/// this result and update history. Speculative snapshots need all raw QKV
/// rows and must use DenseF16Gemm instead. Unsupported shapes launch nothing.
bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, std::uint32_t checkpoint_tokens = 0,
                     std::uint32_t order = kTokGroupDefault,
                     std::size_t input_stride = 0);

/// Routed expert GEMMs. RoutedCompact sorts the (token, slot) assignments
/// by expert into `rows_token`/`rows_slot` (RoutedCompactRows(slots,
/// experts) entries, -1 for padding) with every bucket padded to 16 rows
/// (`pad_bounds`, experts + 1 entries) from the per-expert `counts`.
std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts);
void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream,
                   std::int32_t* short_tiles = nullptr,
                   std::uint32_t tile_capacity = 0,
                   std::uint32_t tile_rows = 16);

/// Routed expert GEMM on the F16 WMMA cores over F16 activation rows
/// `x` ([rows][k]): the weights are dequantized to F16 after the LDS read
/// and the whole K extent accumulates in F32. `tiles` (n_tiles entries)
/// packs each launched (expert, 48-row token tile) as expert | tile << 16,
/// so empty tiles cost nothing. Exactly one of `out` (F32) and `out_half`
/// (F16) receives the result; a non-null `swiglu_gate` (the gate
/// projection's F32 output over the same rows) turns it into
/// silu(gate) * result.
/// `tile_rows` is the token rows per tile the map was built with: 16 or 48,
/// or 64 for Q5_1/Q8_0/FP4.
/// Q4_K and Q5_K need k % 256 == 0, Q5_1, Q8_0 and FP4 (100/101) k % 64 == 0;
/// other types and tile widths return false.
/// FP4 tiles from a list of blocks in any order: expert | row tile << 10 |
/// tile << 16 per block. The results do not depend on the order.
/// Qwen4 FAST group-two tensors with 256 experts. A non-null up selects
/// the paired gate/up view. The other form packs the down matrix alone.
bool Q4Pack74(const void* w, const void* up, void* packed, hipStream_t stream);
bool Q4Pipe89(const void* w, const void* up, const __half* x,
              const std::int32_t* blocks, std::uint32_t count,
              const std::int32_t* bounds, const std::int32_t* rows_in,
              const std::int32_t* rows_out, __half* out, hipStream_t stream,
              unsigned mode, WeightType type = WeightType::kQ4_0_ROCMFP4_FAST);
// x_pitch of the mapped gate/up forms: halves from one token row to the next,
// 0 = packed rows. The products are the same.
// Qwen4 full Q4Map67 block list. Modes 1,2,4 share activations
// across two adjacent output channel tiles. Never pass a partial map.
bool Q4PF97(const void* w, const void* up, const __half* x,
            const std::int32_t* blocks, std::uint32_t count,
            const std::int32_t* bounds, const std::int32_t* rows_in,
            const std::int32_t* rows_out, __half* out, hipStream_t stream,
            unsigned mode, std::size_t x_pitch = 0,
            WeightType type = WeightType::kQ4_0_ROCMFP4_FAST);
/// Use with complete maps and the single-tile suffix from Q4Map98.
bool Q4PP98(const void* w, const void* up, const __half* x,
            const std::int32_t* blocks, std::uint32_t count,
            const std::int32_t* bounds, const std::int32_t* rows_in,
            const std::int32_t* rows_out, __half* out, hipStream_t stream,
            unsigned mode, unsigned small, std::size_t x_pitch = 0,
            WeightType type = WeightType::kQ4_0_ROCMFP4_FAST);
bool Q4Mapped81(const void* w, const void* up, const __half* x,
                const std::int32_t* blocks, std::uint32_t n_blocks,
                std::uint32_t wide, const std::int32_t* bounds,
                const std::int32_t* rows_in, const std::int32_t* rows_out,
                __half* out, hipStream_t stream, int row_group,
                std::size_t x_pitch = 0,
                WeightType type = WeightType::kQ4_0_ROCMFP4_FAST);
bool Q4Mapped74(const void* packed, bool pair, const __half* x,
                const std::int32_t* blocks, std::uint32_t n_blocks,
                const std::int32_t* bounds, const std::int32_t* rows_in,
                const std::int32_t* rows_out, __half* out, hipStream_t stream,
                std::size_t x_pitch = 0);

bool RoutedMappedF16Gemm(const void* w, WeightType type, const __half* x,
                         const std::int32_t* blocks, std::uint32_t n_blocks,
                         const std::int32_t* pad_bounds,
                         const std::int32_t* rows_in,
                         const std::int32_t* rows_out, __half* out_half,
                         std::size_t m, std::size_t k, hipStream_t stream,
                         int row_group = 1, bool striped = false);
void UnstripeQ4(const __half* src, __half* dst, std::uint32_t n_tokens,
                hipStream_t stream);
/// What stands between the paired (gate/up) projections and their output.
/// SwiGLU is Flash-Next's activation; InkSitu is the Inkling expert SITU
/// (softcapped SwiGLU variant) with the exact SituMergedKernel spelling, used
/// by the SUPERROC_INK_MOE_SITU_FUSED path; Gelu is the tanh form of GELU on
/// the gate (Gemma 4); SwiGLULimit bounds both factors of the product
/// (RoutedLimitedGatedF16Gemm).
enum class RoutedF16Epilogue { SwiGLU, InkSitu, Gelu, SwiGLULimit };
/// w_expert_rows: rows of one expert in the gate and up tensors, for a tensor
/// that keeps both behind each other (0 = m). Only with the Gelu activation.
/// x_pitch: halves between two activation rows (0 = k). Only with SwiGLU.
bool RoutedMappedGatedF16Gemm(
    const void* gate, const void* up, WeightType type, const __half* x,
    const std::int32_t* blocks, std::uint32_t n_blocks,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    hipStream_t stream, int row_group = 1, int pair_shift = 0,
    std::uint32_t pair_rows = 128,
    RoutedF16Epilogue act = RoutedF16Epilogue::SwiGLU,
    std::size_t w_expert_rows = 0, std::size_t x_pitch = 0);
bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   int row_group = 1, int bm = 128, bool reg_weights = false,
                   bool short_tiles = false);
bool RoutedF16DecodeCommitOn();

/// Paired Q4_K/Q5_K gate/up GEMM with SwiGLU and F16 output. FP4 needs
/// k % 64 == 0. Uses the same
/// routing layout as RoutedF16Gemm, with 128 token rows per tile (or 64 on
/// Q4_K/Q5_K: the high half of a tile code counts tiles of that size). The two
/// projections share one launch and never materialize the gate output.
bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        int row_group = 1, int bn = 128, bool ink_situ = false,
                        float situ_beta = 0.0f, float situ_lb = 0.0f,
                        std::size_t w_expert_rows = 0, int bm = 128,
                        std::size_t x_pitch = 0);

/// RoutedGatedF16Gemm at 128-token tiles with bounded factors:
/// min(silu(gate), limit) * clamp(up, -limit, limit), as F16. An infinite
/// limit leaves both free; a product beyond the F16 range is stored as the
/// largest F16 value. FP4 types only, m % 64 == 0, k % 256 == 0.
bool RoutedLimitedGatedF16Gemm(const void* gate, const void* up,
                               WeightType type, const __half* x,
                               const std::int32_t* tiles, std::uint32_t n_tiles,
                               const std::int32_t* pad_bounds,
                               const std::int32_t* rows_in,
                               const std::int32_t* rows_out, __half* out,
                               std::size_t m, std::size_t k, float limit,
                               hipStream_t stream);

/// exact gate/up+SITU fusion: the non-paired routed GEMM over the merged
/// gate/up stack (gate rows 0..m-1 then up rows m..w_expert_rows-1 per expert)
/// with the gate/up row remap, folding SituMergedKernel + NarrowActivations
/// into the epilogue. Writes F16 out_half[position][m] directly; every gate
/// and up accumulator is bit-identical to the F32 gu_pos value, so the h16
/// output matches the old three steps byte for byte. FP4 and Q8_0 (a row is
/// k/32 34-byte blocks: half scale, 32 int8), m % 64 == 0,
/// tile_rows in {16, 48, 64, 128}; returns false (no launch) otherwise.
bool RoutedF16SituRemapGemm(const void* w, WeightType type, const __half* x,
                            const std::int32_t* tiles, std::uint32_t n_tiles,
                            std::uint32_t tile_rows,
                            const std::int32_t* pad_bounds,
                            const std::int32_t* rows_in,
                            const std::int32_t* rows_out, __half* out_half,
                            std::size_t m, std::size_t k, hipStream_t stream,
                            int row_group, float situ_beta, float situ_lb,
                            std::size_t w_expert_rows);

/// Whether the packed-layout routed FP4 path is enabled
/// (SUPERROC_ROUTED_F16_V2=1, read once). The default keeps today's
/// row-major launches.
bool RoutedF16V2On();

/// Packed FP4 expert weights: per expert, a scale plane of (k/32) * rows
/// F16 half2 bit pairs followed by a code plane of the same number of
/// 16-byte code chunks, indexed ((kb / 2) * rows + row) * 2 + kb % 2, so
/// the GEMM fetch is one aligned 16-byte load per lane and K block.
/// RoutedF16PackFp4 repacks rows [row_begin, row_begin + rows) of every
/// expert of a row-major FP4 tensor (types 100/101, any power-of-two
/// row_group) into a fresh hipMalloc the caller owns; the stored scale
/// pair is the finished half2 the K loop computes from the scale byte(s),
/// so the packed GEMMs below are bit-identical to the row-major ones.
/// Returns nullptr (allocating nothing) for unsupported arguments.
std::size_t RoutedF16PackedFp4Bytes(std::uint32_t n_experts, std::size_t rows,
                                    std::size_t k);
void* RoutedF16PackFp4(const void* w, WeightType type, std::uint32_t n_experts,
                       std::size_t src_expert_rows, std::size_t row_begin,
                       std::size_t rows, std::size_t k, int row_group,
                       hipStream_t stream);

/// RoutedF16Gemm over packed weights (`m` = the packed row count per
/// expert). Register-resident weights; tile_rows 64 or 128, bm 128 or 256
/// (256 needs tile_rows 128). FP4 types only, k % 64 == 0.
bool RoutedF16GemmPacked(const void* packed, WeightType type, const __half* x,
                         const std::int32_t* tiles, std::uint32_t n_tiles,
                         std::uint32_t tile_rows,
                         const std::int32_t* pad_bounds,
                         const std::int32_t* rows_in,
                         const std::int32_t* rows_out, const float* swiglu_gate,
                         float* out, __half* out_half, std::size_t m,
                         std::size_t k, hipStream_t stream, int bm = 128);

/// RoutedGatedF16Gemm over separately packed gate and up tensors (each
/// packed with rows = m), at 64- or 128-token tiles. `bm` is the kernel's
/// row tile: 128 (64 output rows per block) or 256 (128 output rows).
bool RoutedGatedF16GemmPacked(const void* packed_gate, const void* packed_up,
                              WeightType type, const __half* x,
                              const std::int32_t* tiles, std::uint32_t n_tiles,
                              const std::int32_t* pad_bounds,
                              const std::int32_t* rows_in,
                              const std::int32_t* rows_out, __half* out,
                              std::size_t m, std::size_t k, hipStream_t stream,
                              int bn, bool ink_situ, float situ_beta,
                              float situ_lb, int bm = 128);

/// F32/BF16/F16 projection in groups of up to eight token rows. Each token
/// keeps the same accumulation order at every batch width.
void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream);

/// PLE gate: for every stream s, sc = dot(key_n[t][s], query_n[t][s]) /
/// sqrt(hidden); gated[t][s][i] = value[t][i] * sigmoid(sgn(sc) *
/// sqrt(max(|sc|, 1e-6))).
void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream);

/// Dilated depthwise causal conv over tokens with SiLU:
/// out[t][c] = silu(sum_k w[c*kernel+k] * in[t - (kernel-1-k)*dilation][c]),
/// where tokens before the chunk come from `history` ([hist][channels],
/// oldest first). `history` is then advanced past the chunk.
/// `snapshots`, when populated, receives the history as it stands after
/// each proper prefix: [n_tokens-1][hist][channels]. The full batch's
/// history remains in `history`.
void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream);

/// res[t][c] += gated[t][c] + conv[t][c] over hc_dim channels.
void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream);

/// Copies rolling history at a prefix without advancing the live history.
void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream);

struct GdnCheckpoint {
  float* state = nullptr;
  float* history = nullptr;
  std::uint32_t tokens = 0;
};
// GatedDeltaNet's `grid` names further rows of the same chunk whose state
// and history are kept: ascending, multiples of 32 (the fused projection
// leaves the raw rows its history needs there), all before `checkpoint2`
// and `checkpoint`. They need the row-split recurrence (a wide chunk). The
// recurrence runs once per span between them, on the same state and in the
// same token order, so no row's arithmetic depends on them.

/// Gated DeltaNet over a chunk of tokens for one layer. Runs the causal
/// conv (with rolling `conv_state`, [kernel-1][channels]) and the recurrence
/// on `state` ([v_heads][d][d]) sequentially over tokens, parallel over heads
/// and value dims. `alpha_beta` holds both projections per token:
/// [t][alpha(v_heads) | beta(v_heads)]. Outputs the normalized,
/// sigmoid-gated attention rows [tokens][v_heads*d] ready for the output
/// projection.
/// `state_snapshots` ([n_tokens-1] rows of GdnRollbackRowFloats) receive the
/// update of each token but the last, and `conv_snapshots`
/// ([n_tokens-1][(kernel-1)*channels]) the history after each proper prefix.
/// A non-null `state_out` receives the final state and `state` keeps the
/// state before the batch; otherwise `state` is updated in place.
/// Scratch: `conv_scratch` ((n_tokens + kernel) * channels), `qn`/`kn`
/// (n_tokens * k_heads * d), `raw` (n_tokens * v_heads * d).
/// `qkv` rows are `qkv_stride` floats apart and `z` rows `z_stride`, so a
/// stacked [qkv|z] projection feeds both without unpacking. A non-null
/// `out_q8` receives the rows quantized into the W8A8 tiled layout
/// (K = v_heads * d) instead of `out`. With null `out_q8`, a non-null
/// `out_half` receives F16 rows instead of `out`. With both null, a non-null
/// `out_q8_1` also receives the rows' unpadded Q8_1 rows (as
/// qfn_mmq_quantize_q8_1 writes them; d == 128). `convolved` consumes
/// convolution rows already in conv_scratch; it requires null speculative
/// snapshots. `checkpoint2` is the earlier boundary of a dual in-pass capture:
/// the recurrence freezes the state at both its token
/// count and `checkpoint`'s in the same scan, and the host wrapper copies both
/// conv-history prefixes before the conv; empty keeps single-capture
/// behaviour.
void GatedDeltaNet(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_scratch, float* qn, float* kn, float* raw, float* state,
    float* out, void* out_q8, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, std::uint32_t k_heads,
    std::uint32_t v_heads, std::uint32_t d, std::uint32_t kernel,
    bool row_split, bool convolved, float eps, hipStream_t stream,
    __half* out_half = nullptr, GdnCheckpoint checkpoint = {},
    std::uint32_t out_half_stride = 0, void* out_q8_1 = nullptr,
    GdnCheckpoint checkpoint2 = {}, std::int8_t* out_fp4_q = nullptr,
    float* out_fp4_d = nullptr, float* state_out = nullptr,
    const GdnCheckpoint* grid = nullptr, std::uint32_t grid_count = 0);

/// Fused decode form of GatedDeltaNet for 1..8 rows, 16 key heads, 32
/// value heads and 128-wide heads: the convolution, q/k normalization,
/// recurrence and epilogue of the plain decode launches, with the same
/// arithmetic and the same conv/state snapshot rows. `arrivals` holds 32
/// counters, zero-initialized once by the caller and never reset; four
/// increments per head and call wrap in the low two bits. A null `out`
/// is declined, as are tiled/F16/FP4 epilogue outputs (the caller keeps
/// the plain launches for those). Returns false without launching for
/// any other shape.
/// The two-launch form: a per-key-head conv+prep launch, then a
/// state launch whose last finisher per head writes the epilogue.
bool GatedDeltaNetFusedDecode(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_scratch, float* qn, float* kn, float* raw, float* state,
    float* out, void* out_q8_1, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, float eps,
    hipStream_t stream, unsigned* arrivals, float* state_out = nullptr);
/// The one-launch form of the same fused decode: one workgroup per key
/// head covers its two value heads end to end.
bool GatedDeltaNetFusedDecodeOneLaunch(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* state, float* out, void* out_q8_1, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, float eps,
    hipStream_t stream, float* state_out = nullptr);

/// GdnEpilogueKernel's F16 form, done inside the matrix recurrence: with
/// `out` set the kernel normalizes each head's row, gates it with
/// sigmoid(z) and stores the F16 row, and leaves `raw` unwritten. Strides
/// are in elements from token to token.
struct GdnWmmaEpilogue {
  const float* z = nullptr;
  std::size_t z_stride = 0;
  const float* norm = nullptr;
  __half* out = nullptr;
  std::size_t out_stride = 0;
};

/// Chunked prompt-pass form of the GatedDeltaNet recurrence on F16 matrix
/// instructions (SUPERROC_FN_GDN_WMMA): chunks of 32 rows, F32 state carried
/// across chunks. `conv_out` holds the convolved rows [n][channels] with
/// channels = 2 * k_heads * 128 + v_heads * 128 (q | k | v), `alpha_beta`
/// [n][alpha(v_heads) | beta(v_heads)]. Writes the unnormalized output rows
/// `raw` [n][v_heads][128] (GdnEpilogueKernel's input) and updates `state`
/// [v_heads][128][128] in place. A checkpoint with a non-null state and a
/// token count in 1..n_tokens receives the state after that many rows; it
/// does not change any other output. `mode` 1: F16 operands. Returns false
/// without device work for shapes it does not take (d != 128, k_heads != 16,
/// v_heads not 32 or 48, n_tokens 0, mode not 1).
bool GdnWmmaRecurrence(const float* conv_out, const float* alpha_beta,
                       const float* a, const float* dt, float* state,
                       float* raw, std::uint32_t n_tokens,
                       std::uint32_t k_heads, std::uint32_t v_heads,
                       std::uint32_t d, float eps, GdnCheckpoint checkpoint,
                       GdnCheckpoint checkpoint2, unsigned mode,
                       hipStream_t stream,
                       const GdnWmmaEpilogue& epilogue = {});

/// Private rows for one request in a decode batch. Scratch regions and all
/// recurrent/history/rollback buffers must be disjoint between requests.
struct GdnBatchItem {
  const float* qkv;
  const float* z;
  const float* alpha_beta;
  float* conv_state;
  float* conv_scratch;
  float* qn;
  float* kn;
  float* raw;
  float* state;
  float* out;
  RollbackRows state_snapshots;
  RollbackRows conv_snapshots;
  std::uint32_t n_tokens;
  /// Final state of a speculative batch; null updates `state` in place.
  float* state_out{nullptr};
};

/// Runs the decode arithmetic for 1–8 independent requests of 1–8 rows,
/// 128-wide heads and four convolution taps. `items` is device-accessible;
/// inactive requests are untouched. The caller zeros their output rows.
bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream);

/// Splits the interleaved [q|gate] projection (rows `qg_stride` apart) into
/// q [t][heads][d] and gate [t][heads*d]. With non-null `k`, the row
/// continues with k and v (`kv_width` each), copied out contiguously.
void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream);

/// Unpacks a stacked Q/gate/K/V projection, normalizes and rotates Q/K,
/// and writes the F16 caches. Returns false for heads wider than 256.
/// With zero query heads, packed contains only K/V and q/gate may be null.
bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope = nullptr,
                      bool prefill = false);

/// PrepareAttention for separate Q|gate, K and V projections: unpacks
/// `qg` (rows `qg_stride` apart), normalizes and rotates Q/K, and writes
/// the F16 caches from `k_in`/`v_in` ([t][kv_heads * d]). The arithmetic
/// matches UnpackQGate + RmsNormRows + Rope + StoreKv element for element.
/// Returns false for heads wider than 256.
bool PrepareAttentionSplit(const float* qg, std::uint32_t qg_stride,
                           const float* k_in, const float* v_in,
                           const float* q_gamma, const float* k_gamma, float* q,
                           float* gate, __half* k_cache, __half* v_cache,
                           std::uint32_t n_tokens, std::uint32_t heads,
                           std::uint32_t kv_heads, std::uint32_t d,
                           std::uint32_t rotary_dim,
                           const std::uint32_t* start_pos, float theta,
                           float eps, hipStream_t stream,
                           const qwen::vision::DeviceRope* rope = nullptr);

bool Prepare92(const float* k_in, const float* v_in, const float* q_gamma,
               const float* k_gamma, float* q, __half* k_cache, __half* v_cache,
               std::uint32_t n_tokens, const std::uint32_t* start_pos,
               float theta, float eps, hipStream_t stream,
               const qwen::vision::DeviceRope* rope, unsigned group);

/// NEOX partial rotary on x [t][heads][d] at positions start_pos + t.
/// Positions are read from device memory (`start_pos` points at the
/// session's control block) so a captured decode graph replays at any
/// position.
void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope = nullptr);

/// Stores f32 rows into the f16 cache at positions start_pos + t:
/// cache[(start_pos + t)][row_dim].
void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream);
/// Stores raw indexer rows in a power-of-two ring of `capacity` rows.
void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream);

/// Pools raw indexer keys ([pos % capacity][dim] f32) of the blocks the batch
/// completes, [*first_block, (*start_pos + n_tokens) / ratio), into block
/// keys: mean over `ratio` positions, RMSNorm with gamma, rotary at the
/// block start position, then round once to F16 for scoring.
/// `grid_blocks` bounds how many blocks one launch
/// can pool (a device-side bound is not available at launch time).
void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope = nullptr);

/// Whether IndexStep takes a batch of this shape. From 256 head rows up
/// RmsNormRows has a kernel of its own, and a head has at most 256 values.
constexpr bool IndexStepTakes(std::uint32_t n_tokens, std::uint32_t heads,
                              std::uint32_t ratio, std::uint32_t dim,
                              std::uint32_t rotary_dim) {
  return n_tokens != 0 && n_tokens * heads < 256 && ratio != 0 && dim <= 256 &&
         rotary_dim <= dim;
}

/// RmsNormRows and Rope of the indexer queries `q` (in place, [t][heads][dim]),
/// StoreRows of the raw keys `keys` and PoolIndexerBlocks of at most
/// `pool_grid` blocks in one launch, bit for bit. Needs a power-of-two ring
/// that holds the batch's rows apart from the earlier rows its blocks pool, as
/// PoolIndexerBlocks does. False, launching nothing, for a shape it does not
/// take.
bool IndexStep(float* q, const float* q_gamma, std::uint32_t heads,
               const float* keys, float* raw_keys, const float* k_gamma,
               __half* blocks, const std::uint32_t* first_block,
               const std::uint32_t* start_pos, std::uint32_t n_tokens,
               std::uint32_t pool_grid, std::uint32_t ratio, std::uint32_t dim,
               std::uint32_t rotary_dim, float theta, float eps,
               std::uint32_t capacity, hipStream_t stream,
               const qwen::vision::DeviceRope* rope = nullptr);

/// Per query t (position *start_pos + first_token + t): scores every
/// complete block below its own tail, keeps the `budget` highest, and
/// writes a visibility bitmap (`mask_words` uint32 per query, bit b = block
/// b visible). Every block is visible when the count fits the budget.
/// Queries retain F32 precision; pooled cache keys are F16. Scores
/// still accumulate in FP32. `scores` holds n_tokens * max_blocks floats.
/// `live_blocks`, when nonzero, bounds the complete blocks of the last
/// query (eager launches only: a captured graph must cover max_blocks).
/// With `lists` (first_token 0) the marking launch also writes each row's
/// marked blocks in ascending order to lists[t * list_capacity ..] and their
/// number to counts[t], ready for Attention(..., lists_ready = true).
void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks = 0, std::uint32_t* lists = nullptr,
                  std::uint32_t* counts = nullptr,
                  std::uint32_t list_capacity = 0);

/// Stored context, in tokens, from which a session switches its depth-gated
/// paths on (the bounded selection prefilter and the drafter selection
/// reuse) when their switches are unset. Below it they cost nothing.
inline constexpr std::uint32_t kDepthGateTokens = 500000;

/// Whether a session holding `context` tokens runs a depth-gated path:
/// `mode` -1 = automatic (at or above kDepthGateTokens), 0 = never,
/// 1 = always.
constexpr bool DepthGateActive(int mode, std::uint32_t context) {
  return mode > 0 || (mode < 0 && context >= kDepthGateTokens);
}

/// Writes the int8 copy and its error / key norms (`meta`, three floats per
/// block) of the pooled blocks [*first_block, (*start_pos + n_tokens) / ratio)
/// when `first_block` and `start_pos` are set (the pooling range), else of
/// [host_first, host_end). `grid_blocks` bounds the number converted.
void ShadowBlocks(const __half* blocks, std::int8_t* shadow, float* meta,
                  const std::uint32_t* first_block,
                  const std::uint32_t* start_pos, std::uint32_t n_tokens,
                  std::uint32_t ratio, std::uint32_t grid_blocks,
                  std::uint32_t host_first, std::uint32_t host_end,
                  hipStream_t stream);

/// SelectBlocks for 1..4 rows (decode, verify) through the bounded
/// prefilter: the same marks as SelectBlocks, bit for bit, from the int8
/// copies, an exact rescore of the blocks the bounds cannot rule out, and a
/// top-k over those candidates only. Scratch, all with the call's row
/// stride max_blocks: `upper` n_tokens rows of F16, `list` n_tokens rows of
/// (score bits, block); `q8` n_tokens * 128 ints and `q_meta` n_tokens * 12
/// floats (the int8 query copies); `hist` n_tokens * 4096 and `counts` n_tokens
/// counters, zero on entry and left zero; `tau` n_tokens floats. `stats`
/// (optional, 16 counters) accumulates the candidates per row in [0, 8) and
/// the selection rows in [8, 16). Returns false (and launches nothing)
/// outside its geometry.
bool SelectBlocksBounded(const float* q, const __half* blocks,
                         const std::int8_t* shadow, const float* meta,
                         std::uint32_t* mask, int* q8, float* q_meta,
                         __half* upper, std::uint32_t* hist, float* tau,
                         std::uint32_t* counts, uint2* list,
                         std::uint32_t* stats, std::uint32_t n_tokens,
                         const std::uint32_t* start_pos,
                         std::uint32_t first_token, std::uint32_t heads,
                         std::uint32_t dim, std::uint32_t ratio,
                         std::uint32_t budget, std::uint32_t mask_words,
                         std::uint32_t max_blocks, hipStream_t stream);

/// Sets the bit of the newest complete block of query row `row` (position
/// *start_pos + row) in one selection mask row, when the row is past the
/// budget (an all-visible row needs nothing).
void MarkNewestBlock(std::uint32_t* mask, const std::uint32_t* start_pos,
                     std::uint32_t row, std::uint32_t ratio,
                     std::uint32_t budget, hipStream_t stream);

/// Per-token attention (decode and narrow batches). With `partials`
/// (n_tokens * heads * splits * (d + 2) floats) the key tiles are split
/// across `splits` blocks per row and merged in a second launch.
/// With `lists` (n_tokens * list_capacity entries), `counts` (n_tokens) and a
/// mask at ratio 4, each row's selected blocks are first compacted once into
/// `lists`; `list_capacity` is the selection budget (blocks per row). The
/// output is bitwise identical to the mask walk. Null lists use the mask walk.
/// `lists_ready`: SelectBlocks has already written them.
/// With `shared_rows` and a dense sweep (no mask, so no lists) a batch of
/// 2..8 rows runs one block per (group of query heads, split) that reads each
/// K/V tile once for every row; its output is bitwise identical to the
/// per-row kernel. Any other geometry or an unset flag keeps the per-row
/// kernel.
/// A row whose position is below `dense_below` ignores `mask` and `lists`: it
/// equals the same row of a launch without a mask, bit for bit.
void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists = nullptr,
               std::uint32_t* counts = nullptr, std::uint32_t list_capacity = 0,
               bool shared_rows = false, std::uint32_t first_row = 0,
               std::uint32_t dense_below = 0, bool lists_ready = false);
/// With `first_row` (wide batches only, no partials) only rows
/// first_row .. first_row + n_tokens - 1 are attended, each exactly as in the
/// full launch of first_row + n_tokens rows; `q`, `mask` and `out` keep the
/// full batch's row indexing.

/// One request of a batched attention launch: the packed rows
/// [first, first + rows) are its next positions, from `position` on.
struct AttentionBatchItem {
  __half* k_cache;
  __half* v_cache;
  float* index_k;   ///< raw indexer ring of `index_capacity` rows
  __half* block_k;  ///< pooled indexer keys
  const qwen::vision::DeviceRope* rope;
  std::uint32_t first;
  std::uint32_t rows;
  std::uint32_t position;
  std::uint32_t origin;  ///< position - first: a packed row's position
  std::uint32_t index_capacity;
  std::uint32_t pool_first;   ///< its first block in the pooling grid
  std::uint32_t pool;         ///< blocks this pass completes
  std::uint32_t pool_origin;  ///< blocks pooled before, less pool_first
  std::uint32_t sparse;       ///< 0: every key; 1: the selected blocks
};

/// `items` is device memory with `count` entries in packed-row order; a clear
/// bit of `active` keeps that request's rows and caches untouched.
struct AttentionBatch {
  const AttentionBatchItem* items{nullptr};
  std::uint32_t count{0};
  std::uint32_t active{0};
};

/// Packed-row inputs and scratch of BatchedAttention, all [rows][...] with the
/// strides of the one-request functions above.
struct BatchedAttentionPlan {
  AttentionBatch batch;
  std::uint32_t rows;
  const float* qg;  ///< Q|gate rows `qg_stride` apart, K and V behind them
  std::uint32_t qg_stride;
  const float* k_in;  ///< separate K and V projections, or null
  const float* v_in;
  const float* q_gamma;
  const float* k_gamma;
  float* q;
  float* gate;
  const float* index_rows;  ///< raw indexer keys
  float* index_queries;     ///< indexer queries; normalized, rotated in place
  const float* index_q_gamma;
  const float* index_k_gamma;
  float* scores;               ///< rows * score_stride
  std::uint32_t score_stride;  ///< at least live_blocks, a multiple of 32
  std::uint32_t live_blocks;   ///< most complete blocks of a row that selects;
                               ///< 0: no request selects
  std::uint32_t pool_blocks;   ///< blocks completed by all requests
  std::uint32_t* mask;
  std::uint32_t mask_words;
  std::uint32_t* lists;  ///< rows * budget
  std::uint32_t* counts;
  std::uint32_t budget;
  std::uint32_t dense_below;  ///< as in Attention, for each request's rows
  float* partials;            ///< rows * heads * splits * (d + 2)
  std::uint32_t splits;
  float* out;  ///< gated context rows
  std::uint32_t heads, kv_heads, d, rotary_dim;
  std::uint32_t indexer_heads, indexer_dim;
  std::uint32_t ratio;
  float theta, eps;
};

/// PrepareAttention(Split), StoreRows, Rope, PoolIndexerBlocks, SelectBlocks,
/// Attention and SigmoidMul for the rows of several requests, one launch per
/// step whatever the number of requests. Every row keeps the bits of the
/// one-request functions. Returns false, launching nothing, for a geometry it
/// does not take. Rows of inactive requests hold no meaningful output.
bool BatchedAttention(const BatchedAttentionPlan& plan, hipStream_t stream);

/// Fused causal attention on the WMMA cores for wide batches: scores, online
/// softmax, PV and the sigmoid output gate in one launch. `mask` follows
/// Attention's block-selection contract (null for the dense window). Returns
/// false, launching nothing, when the geometry is not the model's 24 x 256
/// heads over two KV heads. `last_only` computes only the final dense query
/// tile, retaining its key sweep and leaving earlier output rows untouched.
bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only = false, std::uint32_t row_budget = 0,
                         bool force_long_union = false,
                         std::uint32_t row_blocks = 0);
/// `row_budget` (blocks selected per mask row, 0 = unknown) lets a sparse
/// pass past the 262,144-token union capacity run the long-union tiles
/// instead of being refused. `force_long_union` runs those tiles below the
/// capacity too (tests: they must match the register path bit for bit).
/// Whether WmmaCausalAttention serves this head geometry (it launches
/// nothing and returns false otherwise).
bool WmmaCausalAttentionSupports(std::uint32_t heads, std::uint32_t kv_heads,
                                 std::uint32_t d, std::uint32_t ratio);

/// counts[e] = number of (token, slot) pairs routed to expert e.
void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream);

/// Softmax over `n_experts` logits per token (rows `stride` apart), top-k
/// selection, weights normalized over k_select. ids [t][k] int32, weights
/// [t][k] f32.
/// 512 experts, stride 513, seven outputs. Pack independent shared rows
/// of width 640 into an alternating buffer with padded Q8_1 stride.
void RouterPack33(const float* logits, std::int32_t* ids, float* weights,
                  std::uint32_t rows, std::uint32_t k, std::uint32_t k_select,
                  const float* values, void* packed, unsigned padded,
                  hipStream_t stream, float floor = 0.0F,
                  bool leave_out = false, std::uint32_t keep = 32,
                  float tail = 0.0F);

/// The same with 256 experts, stride 257 and shared rows of width 512.
void RouterPack20(const float* logits, std::int32_t* ids, float* weights,
                  std::uint32_t rows, std::uint32_t k, std::uint32_t k_select,
                  const float* values, void* packed, unsigned padded,
                  hipStream_t stream, float floor = 0.0F,
                  bool leave_out = false, std::uint32_t keep = 32,
                  float tail = 0.0F);

/// SUPERROC_EXPERT_FLOOR: the least share of its token's experts that a routed
/// expert must weigh to count, 0 (default) for all of them. The router gives a
/// lighter one the weight zero; with `leave_out` also the id
/// SUPERROC_FP4_NO_EXPERT, so that its weights are not read. The heaviest
/// expert always stays, and the others keep the weights they had.
[[nodiscard]] float ExpertFloor();

/// SUPERROC_EXPERT_KEEP: at most this many of a token's routed experts count,
/// the heaviest ones; 32 (default) for all. As with the floor, the slots of the
/// file stay, so that every fused kernel that wants the file's count still
/// runs.
[[nodiscard]] std::uint32_t ExpertKeep();

/// SUPERROC_EXPERT_TAIL: the lightest experts of a token count as nothing
/// while together they weigh at most this share of the token's sum, the
/// heaviest one always stays. As with the floor, a left-out expert weighs
/// nothing, and in reply passes its weights are not read either. Off by
/// default. Replies change: check the model's perplexity before relying on a
/// value.
[[nodiscard]] float ExpertTail();

void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, std::uint32_t k_select, hipStream_t stream,
                float floor = 0.0F, bool leave_out = false,
                std::uint32_t keep = 32, float tail = 0.0F);

/// out[t][i] = sum_s weights[t][s] * expert_out[t*k + s][i]
///           + sigmoid(gate[t * gate_stride]) * shared[t][i].
void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream);
/// Same contract, four adjacent lanes per thread (`dim % 4 == 0`, else the
/// scalar kernel runs).
void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream);
/// MoeEpilogueVec4 over F16 expert rows.
void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream);

/// dst[t] = *row < 0 ? alt[t] : base[*row + t] (rows of `width` floats).
void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream);

/// Add the projected embedding once to each projected hidden branch.
void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream);

// Vocabulary-tile count for the argmax kernels. It also sizes the per-row
// result buffer `s_.mtp_argmax`: GatherArgmaxCandidates writes one entry per
// verify row, so kArgmaxParts must cover the widest copy verify
// (kMaxCopyVerifyRows - 1 proposals + the anchor = 128 rows). 128 <= kThreads,
// so the finish kernels still reduce every partial in one block.
inline constexpr std::uint32_t kArgmaxParts = 128;
struct ArgmaxCandidate {
  float value;
  std::int32_t index;
};
/// Full-vocabulary argmax into out[t], with the lowest index winning ties.
/// Matches std::max_element, including NaNs. Scratch holds
/// n_tokens * kArgmaxParts candidates.
void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream);

/// Gather selected IDs and their original logits from independent rows.
/// The caller checks finite values only for the verification prefix it visits.
// Sorted sparse histories, one per verification row. Penalty arithmetic is
// FP64, matching SamplerState; output values remain the original logits.
struct GreedyPenaltyRows {
  const sampling::TokenPenalty* penalties;
  std::uint32_t offsets[8]{};
};
struct PenaltyArgmaxCandidate {
  double value;
  std::int32_t index;
};
void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream);

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream);

/// Mask empty slots and any table IDs already covered by the prefix.
void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream, std::int32_t prefix = 0);

/// Full-vocabulary logits to the small-head layout, in place: row
/// prefix + i becomes logits[table[i]], or -infinity for an empty slot
/// (table[i] < 0). n is at most 1024 (one block).
void GatherDraftLogits(float* logits, const std::int32_t* table,
                       std::uint32_t prefix, std::uint32_t n,
                       hipStream_t stream);

/// Draft head rows back to token IDs: ids[i] >= prefix (a table row) becomes
/// table[ids[i] - prefix]; prefix rows are already token IDs.
void RemapDraftIds(std::uint32_t* ids, std::uint32_t n, std::uint32_t prefix,
                   const std::int32_t* table, hipStream_t stream);

/// Number of IDs in each of the two selection buffers.
std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab);

/// Exact MTP top-64 selection, descending score with lowest-token-ID ties.
/// Nonfinite scores become -infinity. Both ID buffers have room for
/// MtpCandidateWorkspaceSize(vocab); scores receives min(vocab, 64) values.
/// Scores may reuse the ID workspace starting at offset 64.
/// All candidate operations are graph-safe.
void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::uint32_t vocab, hipStream_t stream);

/// Only the greedy fork gate consumes this prefix. The stable radix order,
/// workspace allocation and score offset are the same as for MtpTopCandidates.
inline constexpr std::uint32_t kMtpGateCandidates = 10;
void MtpTopGateCandidates(const float* logits, std::uint32_t* ids,
                          std::uint32_t* scratch_ids, float* scores,
                          std::uint32_t vocab, hipStream_t stream);

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_KERNELS_HPP_
