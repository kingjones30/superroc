// Inkling 2 Loop GPU kernels: relative-bias attention with sinks, depth mix,
// short causal convolutions with per-slot state, the cross-pass control, the
// sigmoid-routed SITU MoE epilogue and the debug sums.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_KERNELS_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_KERNELS_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "src/core/model_config.hpp"
#include "src/models/inkling2/inkling2_state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// The depth-mix state list: up to six block vectors, the last one being the
/// current stream. Trailing pointers beyond `count` are ignored.
struct Inkling2MixArgs {
  const float* state[6];
  std::uint32_t count;
};
static_assert(sizeof(Inkling2MixArgs) == 56, "mix args cross the launch ABI");

/// The mix arguments of up to 8 rows by value: 448 bytes, well under the 4 KiB
/// kernel argument budget, so the rows mixes need no upload per launch.
struct Inkling2MixArgs8 {
  Inkling2MixArgs a[8];
};
static_assert(sizeof(Inkling2MixArgs8) == 448, "mix args8 cross the ABI");

/// out = RMSNorm(x) * rsqrt(mean(x^2) + eps), no gamma: the value norm, the
/// depth-mix states and the control gate inputs.
void LaunchInkling2RmsNorm(const float* x, float* out, std::uint32_t n,
                           float eps, hipStream_t stream);

/// The same, per head over head_dim lanes: inkling normalizes V with no gamma.
void LaunchInkling2PerHeadRmsNorm(const float* x, float* out,
                                  std::uint32_t heads, std::uint32_t head_dim,
                                  float eps, hipStream_t stream);

/// Scales each head down to an L2 norm of at most `threshold`, after the
/// optional per-element `scale` (F32 [head_dim, heads], same layout as x):
/// out = x * scale * clamp(threshold / (||x * scale|| + 1e-6), 0, 1).
void LaunchInkling2L2Clip(const float* x, const float* scale, float* out,
                          std::uint32_t heads, std::uint32_t head_dim,
                          float threshold, hipStream_t stream);

/// Attention over the depth: the states are RMS-normalized, scored against
/// `query` (n_cols columns of F32 [dim]) with 1/sqrt(dim) and softmaxed, and
/// the output is the weighted sum of the normalized states. out is
/// [n_cols][dim].
void LaunchInkling2DepthMix(const Inkling2MixArgs& args, const float* query,
                            float* out, std::uint32_t dim, std::uint32_t n_cols,
                            float eps, hipStream_t stream);

/// R-row (1..8) drop-in for LaunchInkling2DepthMix over R rows of one
/// sequence: the mix kernel with grid (n_cols, rows), block (col, r) mixing
/// row r's states against row r's query column. `args_rows` is a device
/// array of `rows` Inkling2MixArgs (same count in every row); row r owns
/// n_cols * dim contiguous floats at query_rows/out_rows + r * n_cols * dim.
/// Each row's output is bit-identical to one LaunchInkling2DepthMix call on
/// row r. Throws when rows is outside 1..8 or count is outside 1..6.
void LaunchInkling2DepthMixVerifyRows(std::uint32_t count,
                                      const Inkling2MixArgs* args_rows,
                                      const float* query_rows, float* out_rows,
                                      std::uint32_t dim, std::uint32_t n_cols,
                                      std::uint32_t rows, float eps,
                                      hipStream_t stream);

// Broadcast-query rows depth mix: query_single is one [n_cols][dim] block
// shared by all rows, and the rows' mix arguments travel by value. Same
// arithmetic as LaunchInkling2DepthMixVerifyRows, no staging launch, no upload.
void LaunchInkling2DepthMixVerifyRowsBC(
    std::uint32_t count, Inkling2MixArgs8 args, const float* query_single,
    float* out_rows, std::uint32_t dim, std::uint32_t n_cols,
    std::uint32_t rows, float eps, hipStream_t stream);

/// Causal short convolution of one token against its slot state. `state` is
/// the slot's whole conv buffer; the segment starts at `seg_offset` channels
/// and keeps width - 1 columns per channel, column 0 the oldest. `conv_w` is
/// F32 [channels][width] (tap k of channel c at c*width + k). `tap` is the
/// optional input-dependent projection F32 [width * heads] (heads =
/// channels / head_channels); when present the output scale is 1/sqrt(2*width
/// + 1) instead of 1/sqrt(width + 1) — pass `inv` from the host. Writes out
/// and shifts the state's segment by one token.
void LaunchInkling2Conv(const float* x, float* state, std::uint32_t seg_offset,
                        const float* conv_w, const float* tap,
                        std::uint32_t head_channels, float* out,
                        std::uint32_t channels, std::uint32_t width, float inv,
                        hipStream_t stream);

/// The K and V short convolutions of one slot in one launch (each half
/// reads its own tap; disjoint state and outputs, same per-channel operations
/// in the same order as two LaunchInkling2Conv calls). 8 blocks for the
/// 2048 K+V channels.
void LaunchInkling2ConvKV(const float* xk, const float* xv, float* state,
                          std::uint32_t seg_k, std::uint32_t seg_v,
                          const float* conv_wk, const float* conv_wv,
                          const float* tap_k, const float* tap_v,
                          std::uint32_t head_channels, float* outk, float* outv,
                          std::uint32_t kv_channels, std::uint32_t width,
                          float inv, hipStream_t stream);

/// A tap-free post conv folded into its consumer. Same convolution
/// operations in the same order, writes the post-conv row to conv_out, then
/// out[c] = add[c] + result (do_add, the residual) or out[c] = result
/// (!do_add, the block-start copy). 9 blocks for hidden 2304.
void LaunchInkling2ConvResid(const float* x, float* state,
                             std::uint32_t seg_offset, const float* conv_w,
                             float* conv_out, std::uint32_t channels,
                             std::uint32_t width, float inv, const float* add,
                             float* out, bool do_add, hipStream_t stream);

/// R-row (1..8) drop-in for LaunchInkling2Conv over R rows of one sequence:
/// row r's history for lag l is the input of row r - (3 - l) when that row
/// exists in the step, else the stored state's slot; no in-place shift of
/// the shared state during the compute (each thread runs the rows in order
/// against a local history copy). Writes the final state (what the
/// sequential run leaves) and, when row_state_out != nullptr, the state as
/// of row r into row_state_out + r * row_state_stride (same layout as
/// `state`). `x`/`tap`/`out` carry per-row strides; the inputs are loaded
/// up front so the production aliasing (out == x) stays exact. Throws when
/// rows is outside 1..8.
void LaunchInkling2ConvRows(const float* x, std::uint32_t x_stride,
                            float* state, std::uint32_t seg_offset,
                            const float* conv_w, const float* tap,
                            std::uint32_t tap_stride,
                            std::uint32_t head_channels, float* out,
                            std::uint32_t out_stride, std::uint32_t channels,
                            std::uint32_t rows, std::uint32_t width, float inv,
                            float* row_state_out,
                            std::uint32_t row_state_stride, hipStream_t stream,
                            float* const* state_rows = nullptr);

/// R-row (1..8) drop-in for LaunchInkling2ConvKV: same contract as
/// LaunchInkling2ConvRows, with per-half inputs, taps and outputs.
void LaunchInkling2ConvKVRows(
    const float* xk, std::uint32_t xk_stride, const float* xv,
    std::uint32_t xv_stride, float* state, std::uint32_t seg_k,
    std::uint32_t seg_v, const float* conv_wk, const float* conv_wv,
    const float* tap_k, std::uint32_t tap_k_stride, const float* tap_v,
    std::uint32_t tap_v_stride, std::uint32_t head_channels, float* outk,
    std::uint32_t outk_stride, float* outv, std::uint32_t outv_stride,
    std::uint32_t kv_channels, std::uint32_t rows, std::uint32_t width,
    float inv, float* row_state_out, std::uint32_t row_state_stride,
    hipStream_t stream, float* const* state_rows = nullptr);

/// R-row (1..8) drop-in for LaunchInkling2ConvResid: same contract as
/// LaunchInkling2ConvRows, plus the per-row conv_out/add/out strides and
/// the residual/copy select. The production aliasing (conv_out == x,
/// add == out) stays exact.
void LaunchInkling2ConvResidRows(
    const float* x, std::uint32_t x_stride, float* state,
    std::uint32_t seg_offset, const float* conv_w, float* conv_out,
    std::uint32_t conv_out_stride, std::uint32_t channels, std::uint32_t rows,
    std::uint32_t width, float inv, const float* add, std::uint32_t add_stride,
    float* out, std::uint32_t out_stride, bool do_add, float* row_state_out,
    std::uint32_t row_state_stride, hipStream_t stream,
    float* const* state_rows = nullptr);

/// Conv fusion, default on. SUPERROC_INK_CONV_FUSE=0 keeps the four
/// separate Inkling2ConvKernel launches per slot.
inline bool Inkling2ConvFuseEnabled() {
  const char* env = std::getenv("SUPERROC_INK_CONV_FUSE");
  if (env == nullptr || env[0] == '\0') {
    return true;
  }
  return std::strcmp(env, "0") != 0;
}

/// Writes the K and V rows of one token into a slot's head-major planes
/// ([head][row][head_dim], V plane after all K planes) at `row`.
void LaunchInkling2KvWrite(const float* k, const float* v, float* k_base,
                           float* v_base, std::uint32_t kv_heads,
                           std::uint32_t head_dim, std::uint32_t rows,
                           std::uint32_t row, hipStream_t stream);

/// table[b * heads + h] = <bias[:, b], r[:, h]> - sinks[h], with the padded
/// bucket b == extent left as -sinks[h]. bias is F32 [relative_dims][extent],
/// r is F32 [heads][relative_dims], sinks F32 [heads].
void LaunchInkling2RelTable(const float* bias, const float* r,
                            const float* sinks, float* table,
                            std::uint32_t rel_dims, std::uint32_t extent,
                            std::uint32_t heads, hipStream_t stream);

/// One query token's attention over one slot's cache. Cells are the distances
/// i = 0..n_cells-1 (cell i holds position pos - i, so its bias bucket is
/// min(i, extent)); the cache row of a cell is (pos - i) modulo `plane_rows`
/// when `ring` is set, or the plain position otherwise. The sink enters the
/// softmax denominator as the zero logit (the sink projection was already
/// subtracted from the table). `scores` is per-head scratch
/// [heads * scores_stride], scores_stride >= n_cells.
void LaunchInkling2DecodeAttention(
    const float* q, const float* k_base, const float* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t n_cells, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos, std::uint32_t extent, hipStream_t stream);

/// x *= sigmoid(g), elementwise: the attention output gate.
void LaunchInkling2SigmoidMul(float* x, const float* g, std::uint32_t n,
                              hipStream_t stream);

/// out = (cur - tanh(forget) * cur) + tanh(gain) * msg, the cross-pass
/// control's combine: both gates are tanh of their projections.
void LaunchInkling2ControlCombine(const float* cur, const float* msg,
                                  const float* gain, const float* forget,
                                  float* out, std::uint32_t n,
                                  hipStream_t stream);

/// Score tables in the route kernel are this wide. IsValidQwen rejects a
/// larger inkling expert_count. Both route launchers throw before launch
/// above it, so the kernel never indexes a score past this length.
inline constexpr std::uint32_t kInkling2RouterMaxExperts = 256;

/// Rejects a router wider than the 256-wide score tables, or a top-k that
/// cannot be filled with distinct experts. Call before any route launch.
inline void Inkling2RouterCheckShape(std::uint32_t n_expert,
                                     std::uint32_t n_used) {
  if (n_expert == 0 || n_expert > kInkling2RouterMaxExperts ||
      n_used > n_expert) {
    throw std::runtime_error(
        "inkling2 router: n_expert " + std::to_string(n_expert) + " n_used " +
        std::to_string(n_used) +
        " outside n_expert in 1..256 and n_used <= n_expert");
  }
}

/// Sigmoid router with a selection bias: logits = gate_inp * x, p = sigmoid,
/// selection by p + bias (ties to the lower expert id), weights are the
/// unbiased p of the selected experts normalized by their sum (+ `norm_eps`)
/// and scaled by `w_scale`. Writes ids and weights [n_used].
/// Throws if `n_expert` is outside 1..kInkling2RouterMaxExperts or
/// `n_used` exceeds `n_expert`.
void LaunchInkling2MoeRoute(const float* x, const float* gate_inp,
                            const float* bias, int* ids, float* weights,
                            std::uint32_t k, std::uint32_t n_expert,
                            std::uint32_t n_used, float w_scale, float norm_eps,
                            hipStream_t stream);

/// SITU on the merged expert output: gate is the first half of each slot's
/// `gate_up` rows, up the second; mid[s * n_ff + r] =
/// beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb).
void LaunchInkling2Situ(const float* gate_up, float* mid, std::uint32_t n_used,
                        std::uint32_t n_ff, float beta, float lb,
                        hipStream_t stream);

/// Grouped Q8_0 expert GEMV: for every row s of `n_rows`,
/// out[s * m_rows + m] = <W[ids[s]][m][:], x[s * x_stride : ...]>, with the
/// experts stacked [expert][m][k] in the file's block layout (Q8_0, 34-byte
/// blocks, k innermost). `x_stride` 0 shares the first x row across all rows
/// (the packed gate_up projection); the FFN's down projection passes the mid
/// row stride so every slot reads its own activation. One warp per output row.
void LaunchInkling2ExpertQ8(const void* weights, const float* x, const int* ids,
                            float* out, std::uint32_t n_rows,
                            std::uint32_t m_rows, std::uint32_t k_cols,
                            std::size_t x_stride, hipStream_t stream);

/// y = sum_s weights[s] * down[s * n + i], the router-weighted expert sum.
void LaunchInkling2MoeSum(const float* down, const float* weights, float* y,
                          std::uint32_t n_used, std::uint32_t n,
                          hipStream_t stream);

/// logits = cap * tanh(logits / cap), the final logit softcap. No-op when
/// `cap` is 0.
void LaunchInkling2Softcap(float* logits, std::uint32_t n, float cap,
                           hipStream_t stream);

/// x *= scale, elementwise (the full-attention layers' tau).
void LaunchInkling2ScaleBy(float* x, std::uint32_t n, float scale,
                           hipStream_t stream);

/// The q/k/rel L2 clips plus the full-slot tau post-scale in one
/// launch (2 * heads + kv_heads blocks). Same operations in the same order
/// as the separate kernels, so the output bits are identical.
void LaunchInkling2AttnPrologue(float* q, const float* q_scale, float* k,
                                float* rel, const float* rel_scale,
                                std::uint32_t heads, std::uint32_t kv_heads,
                                std::uint32_t head_dim, std::uint32_t rel_dims,
                                float qk_clip, float rel_clip, float tau,
                                bool apply_tau, hipStream_t stream);

/// R-row (1..8) drop-in for LaunchInkling2AttnPrologue. Grid
/// (2 * heads + kv_heads, rows); block (block, r) runs the single-row body
/// on row r's q/k/rel rows with row r's tau from `tau_rows` (one float per
/// row; tau is position-dependent so it varies across the step).
/// `q`/`k`/`rel` carry per-row strides; the clip scales stay shared.
/// Throws when rows is outside 1..8.
void LaunchInkling2AttnPrologueRows(
    float* q, std::uint32_t q_stride, const float* q_scale, float* k,
    std::uint32_t k_stride, float* rel, std::uint32_t rel_stride,
    const float* rel_scale, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t rel_dims, float qk_clip,
    float rel_clip, const float* tau_rows, bool apply_tau, std::uint32_t rows,
    hipStream_t stream);

/// R-row (1..8) drop-in for LaunchInkling2Softcap. Grid (blocks, rows);
/// block (b, r) runs the single-row body on row r. Same cap == 0 early
/// return (complete no-op). Throws when rows is outside 1..8.
void LaunchInkling2SoftcapRows(float* logits, std::uint32_t stride,
                               std::uint32_t n, float cap, std::uint32_t rows,
                               hipStream_t stream);

/// The value per-head norm + F16 KV write + relative table in one
/// launch (kv_heads + ceil(heads * (extent + 1) / 256) blocks). Same
/// operations in the same order as the separate kernels, so every written
/// bit is identical. Needs <hip/hip_fp16.h> for the plane pointers.
void LaunchInkling2RelNormKv(float* v, const float* k, __half* k_base,
                             __half* v_base, const float* bias,
                             const float* rel, const float* sinks, float* table,
                             std::uint32_t kv_heads, std::uint32_t head_dim,
                             std::uint32_t rel_dims, std::uint32_t extent,
                             std::uint32_t heads, std::uint32_t rows,
                             std::uint32_t row, float eps, hipStream_t stream);

/// R-row (1..8) drop-in for LaunchInkling2RelNormKv: the same kernel with
/// grid y = row. Row r uses v/k/rel/sinks/table at row r of the row-block
/// bases (v_stride floats of kv_heads * head_dim, k likewise, rel_stride of
/// heads * rel_dims, sinks_stride of heads, table_stride of
/// (extent + 1) * heads) and writes the shared KV planes at plane row
/// pos0 + r (ring: (pos0 + r) % plane_rows). The bias stays shared. Row r's
/// outputs are bit-identical to one LaunchInkling2RelNormKv call on row r.
/// Throws when rows is outside 1..8 or a per-row pointer is null.
void LaunchInkling2RelNormKvRows(
    float* v, std::uint32_t v_stride, const float* k, std::uint32_t k_stride,
    __half* k_base, __half* v_base, const float* bias, const float* rel,
    std::uint32_t rel_stride, const float* sinks, std::uint32_t sinks_stride,
    float* table, std::uint32_t table_stride, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t rel_dims, std::uint32_t heads,
    std::uint32_t extent, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos0, std::uint32_t rows, float eps, hipStream_t stream,
    __half* const* k_rows = nullptr, __half* const* v_rows = nullptr,
    const std::uint32_t* pos_rows = nullptr);

/// acc[index] += sum(x): the SUPERROC_INK_DUMP per-slot sums.
/// Debug sums kept per cache slot (see Scratch::dump for the layout).
using models::inkling2::kInkling2DumpPerSlot;

void LaunchInkling2AccumulateSum(const float* x, float* acc,
                                 std::uint32_t index, std::uint32_t n,
                                 hipStream_t stream);

/// Sums the selected expert ids of one slot's routing (the reference's
/// ffn_moe_topk sum) into `acc[index]`.
void LaunchInkling2AccumulateIdSum(const int* ids, float* acc,
                                   std::uint32_t index, std::uint32_t n,
                                   hipStream_t stream);

/// Quantizes `n` floats into n/32 ggml block_q8_0 rows exactly like
/// llama.cpp's quantize_row_q8_0 (d = amax/127, values rounded half away from
/// zero), so the Q8_0 matmuls below reproduce the reference's arithmetic.
void LaunchInkling2QuantRow(const float* x, void* dst, std::uint32_t n,
                            hipStream_t stream);

/// y[m] of a Q8_0 weight matrix against one quantized activation row.
void LaunchInkling2GemvQ8(const void* weights, const void* xq, float* y,
                          std::uint32_t m, std::uint32_t k, hipStream_t stream);

/// Grouped expert GEMM (n_used slots x m_rows outputs) against one quantized
/// activation row, the Q8_0 counterpart of LaunchInkling2ExpertQ8.
void LaunchInkling2ExpertQ8Quant(const void* weights, const void* xq,
                                 const int* ids, float* out,
                                 std::uint32_t n_rows, std::uint32_t m_rows,
                                 std::uint32_t k_cols, hipStream_t stream);

/// Q4 per-op dump: copies `count` floats of row `row` of a pitched buffer
/// into one snapshot stage. The decode walk passes row 0 with pitch == count
/// (a single vector); the prompt pass passes its row and the buffer pitch.
void LaunchInkling2OpSnap(const float* src, std::uint32_t pitch,
                          std::uint32_t row, float* dst_stage,
                          std::uint32_t count, hipStream_t stream);

/// The same for an int row (the router ids), converted to float.
void LaunchInkling2OpSnapIds(const int* src, std::uint32_t pitch,
                             std::uint32_t row, float* dst_stage,
                             std::uint32_t count, hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_KERNELS_HPP_
