// Flint split-K decode attention (fp32 head-major, head_dim 128, sinks).
//
// SUPERROC_FLINT_RING=0 keeps the linear KV layout of today for every Flint
// layer; unset and every other value stores each sliding-window layer as a
// mirrored ring (2R rows, R = window + largest prompt chunk rounded up to
// 256) when 2R fits below the context. Replies stay byte-identical.
#ifndef SUPERROC_MODELS_FLINT_HIP_FLINT_ATTENTION_HPP_
#define SUPERROC_MODELS_FLINT_HIP_FLINT_ATTENTION_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "src/models/flint/hip/flint_matrix_attention.hpp"
#include "src/models/flint/north_prefill_plan.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

struct FlintLaunchStatus {
  bool ok{false};
  const char* error{nullptr};
};

// FLINT_SPLITK=0 declines the split-K decode attention; unset and every
// other value take it.
inline bool FlintSplitKEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("FLINT_SPLITK");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// SUPERROC_FLINT_ROUTER_F16=0 declines the F16 router side copy for the
// decode router dot; unset and every other value take it.

// SUPERROC_FLINT_RING=0 declines the mirrored KV ring for Flint
// sliding-window layers (every layer keeps max_context rows, as today);
// unset and every other value takes it. Read once; default on.
inline bool FlintMirroredRingEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_RING");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}
inline bool FlintRouterF16Enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_ROUTER_F16");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// SUPERROC_FLINT_GRAPH=0 declines HIP graph capture of the flint decode
// step; unset and every other value allow it (capture also needs split-K).
inline bool FlintGraphEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_GRAPH");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// SUPERROC_FLINT_GRAPH_AUTO=1 enables four HIP graph executors for Flint
// decode under AUTO splits (one per full-layer split count 16/32/64/128,
// index = log2(splits) - 4), with the split count folded into the graph
// key. Read once; default off (today's single-graph / eager-when-AUTO).
inline bool FlintGraphAutoEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_GRAPH_AUTO");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// Index of the graph executor for a full-layer split count (16->0,
// 32->1, 64->2, 128->3; anything else clamps to the ends).
inline std::size_t FlintGraphAutoIndex(std::uint32_t splits) {
  std::size_t idx = 0;
  for (std::uint32_t s = 16U; s < splits; s <<= 1U)
    ++idx;
  if (idx > 3U)
    idx = 3U;
  return idx;
}

// SUPERROC_FLINT_KV16_DECODE=1 reads decode attention from the token-major
// F16 KV plane (opt-in, quality-gated). Read once; default off.
inline bool FlintKv16DecodeEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_KV16_DECODE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// North Mini Code (cohere2moe): SUPERROC_NORTH_PREFILL_ROWS=1 selects the
// rows prompt route (the exact one-token arithmetic per row); unset and
// every other value select the batched prompt route. Read once.
inline bool NorthPrefillRowsEnabled() {
  static const bool enabled = models::flint::NorthPrefillRowsSelected(
      std::getenv("SUPERROC_NORTH_PREFILL_ROWS"));
  return enabled;
}

// North Mini Code (cohere2moe): the KV planes are F16. Read once;
// SUPERROC_NORTH_KV_F16=0 keeps the fp32 plane (debug only).
inline bool Cohere2MoeKvF16Enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_NORTH_KV_F16");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// SUPERROC_FLINT_KV8_DECODE=1 reads decode attention from the token-major
// int8 KV plane (opt-in, quality-gated; takes precedence over KV16).
// Read once; default off.
inline bool FlintKv8DecodeEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_KV8_DECODE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_ATTN_SWAWIN=1 selects a sliding-window-specialised F16 KV
// split-K partial kernel for the SWA decode layers (window != 0, group == 8,
// per-split chunk <= 40 keys). Same block/split map, same per-team key
// assignment, same ascending-key score order, online softmax, team reduction
// and partial layout as FlintSplitKernelAF16, so partials stay bit-identical.
// It only changes how the split's K rows are fetched: all 128 threads stage
// the chunk into LDS with coalesced 16-byte loads (instead of the 32 live
// lanes gathering one 16-byte chunk per key in a dependent chain) and q is
// staged as float4. Read once; default off.
inline bool FlintAttnSwaWinEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_ATTN_SWAWIN");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_ATTN_WIDE=1 selects the wide-read F16 split-K partial
// kernel for the decode layers the window kernel above does not take (group
// 1, 2, 4 or 8). Same block/split map, same per-team key assignment, same
// ascending-key score order, online softmax, team reduction and partial
// layout as FlintSplitKernelAF16, so partials stay bit-identical. It only
// changes how K and V are read: each lane loads its whole K row (all 16
// loads issued before the math) and one 8-byte V quad per tile row. Read
// once; default off.
inline bool FlintAttnWideEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_ATTN_WIDE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_QKV_ONE=1 runs the q, k and v projections of a decode step
// as one launch when all three are Q8_0 (TryLaunchQ8_0Gemv3: the same
// per-output arithmetic as three separate GEMV launches). Read once; default
// off.
inline bool FlintQkvOneEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_QKV_ONE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_FFN_HEAD=1 runs the fused router and the shared expert's
// Q8_0 gate/up + SwiGLU of a MoE decode layer as one launch
// (LaunchFlintFfnHead: the same per-output arithmetic as the two launches).
// Read once; default off.
inline bool FlintFfnHeadEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_FFN_HEAD");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_QKV_HEADS=1 runs the q/k norm, rope and cache writes inside
// the launch of the Q8_0 q/k/v projections (LaunchFlintQkvHeads: the block that
// completes a head finishes it), for the one-token step and the check pass of
// two to four rows. Same bits as the two launches. Read once; default off.
inline bool FlintQkvHeadsEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_QKV_HEADS");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_ROWS_FUSED=1 gives the check pass of two to four rows the
// launches of the one-token step (the attention's output projection with the
// add, the norm and the Q8_1 copy; the router with the shared gate and up; the
// expert gate and up with the Q8_1 copy; the down projections with the add and
// the next norm), and the step itself that last one. Same bits as the separate
// launches. Read once; default off.
inline bool FlintRowsFusedEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_ROWS_FUSED");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_FFN_TAIL=1 runs the shared expert's Q8_0 down projection
// inside the routed experts' down launch (superroc_fp4_expert_ffn_dev_xq_side:
// the same per-output arithmetic as the separate GEMV). Read once; default
// off.
inline bool FlintFfnTailEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_FFN_TAIL");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_MOE_FOLD=1 quantises the routed experts' gate/up output for
// the down projection inside the gate/up launch (the block that completes a
// 32-value group runs the quant kernel's body on it), one launch fewer per
// MoE layer, same bytes. Read once; default off.
inline bool FlintMoeFoldEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_MOE_FOLD");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_OPROJ_NORM=1 runs a MoE layer's Q8_0 attention output
// projection and the residual add + RMSNorm + Q8_1 after it as one launch
// (LaunchFlintOprojNormQ8: the last block to finish runs the norm, same
// bytes). Read once; default off.
inline bool FlintOprojNormEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_OPROJ_NORM");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_SWA_WIDEV=1 (with SUPERROC_FLINT_ATTN_SWAWIN=1) gives the
// window kernel wide V reads: for a full tile every V quad is loaded before
// the first update. Bit-identical partials. Read once; default off.
inline bool FlintSwaWideVEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_SWA_WIDEV");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_COMBINE_PF=1 runs the split-K combine of the F16 decode
// attention with prefetched loads (m/l staged in LDS, value loads issued
// sixteen splits at a time). Bit-identical outputs. Read once; default off.
inline bool FlintCombinePfEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_COMBINE_PF");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_PF_ATTN=1 runs the full-attention layers of the prompt pass
// through LaunchFlintFullAttnPrefill (same bytes as the shared WMMA kernel
// with the causal-tail recompute off). It acts only together with
// SUPERROC_ATTN_FASTEDGE=1, whose arithmetic it reproduces. Read once;
// default off.
inline bool FlintPfAttnEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_PF_ATTN");
    const char* edge = std::getenv("SUPERROC_ATTN_FASTEDGE");
    return env != nullptr && env[0] == '1' && env[1] == '\0' &&
           edge != nullptr && edge[0] == '1' && edge[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_PF_SWA=1 runs the sliding-window layers of the prompt pass
// through LaunchFlintFullAttnPrefill as well (same bytes as the shared
// windowed WMMA kernel with SUPERROC_ATTN_FASTEDGE=1 and
// SUPERROC_ATTN_WIN_INTERIOR / SUPERROC_ATTN_WIN_HEADS unset, which this
// switch checks). Read once; default off.
inline bool FlintPfSwaEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_PF_SWA");
    const char* edge = std::getenv("SUPERROC_ATTN_FASTEDGE");
    const char* interior = std::getenv("SUPERROC_ATTN_WIN_INTERIOR");
    const char* heads = std::getenv("SUPERROC_ATTN_WIN_HEADS");
    const bool interior_on =
        interior != nullptr && interior[0] == '1' && interior[1] == '\0';
    const bool heads4 = heads != nullptr && heads[0] == '4' && heads[1] == '\0';
    return env != nullptr && env[0] == '1' && env[1] == '\0' &&
           edge != nullptr && edge[0] == '1' && edge[1] == '\0' &&
           !interior_on && !heads4;
  }();
  return enabled;
}

// SUPERROC_FLINT_SPLITS_FULL selects the split-K split count for full
// (unwindowed) Flint decode layers; unset (or unparseable) = today's 32.
// Read once. K3 sweep range: 32 / 64 / 128.
inline std::uint32_t FlintSplitsFull() {
  static const std::uint32_t splits = [] {
    const char* env = std::getenv("SUPERROC_FLINT_SPLITS_FULL");
    if (env == nullptr || env[0] == '\0')
      return 32U;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v <= 0 || v > 128)
      return 32U;
    return static_cast<std::uint32_t>(v);
  }();
  return splits;
}

// Full-layer split count for the fp16-mirror verification-rows attention
// when SUPERROC_FLINT_SPLITS_FULL is unset: 8. The 5-row launches give 20
// blocks per split (four waves at 8 on a 40-CU device) and each block's four
// teams cover whole 128-key tiles from 1K context up; measured faster per
// round than 32 at 16K and 32K. Single-row decode keeps FlintSplitsFull():
// one row with 8 splits fills too few blocks and measured slower at 16K/32K.
// The matrix unit's kernel takes 20 for a step and a pass alike: 40 blocks
// with two KV heads.
// An explicit SUPERROC_FLINT_SPLITS_FULL value wins (same parsing as
// FlintSplitsFull()). Read once.
inline std::uint32_t FlintSplitsFullKv16() {
  static const std::uint32_t splits = [] {
    const char* env = std::getenv("SUPERROC_FLINT_SPLITS_FULL");
    if (env == nullptr || env[0] == '\0')
      return FlintMatrixRowsOn() ? 20U : 8U;
    return FlintSplitsFull();
  }();
  return splits;
}

// SUPERROC_FLINT_SPLITS_SWA selects the split-K split count for
// sliding-window Flint decode layers; unset (or unparseable) = today's 16.
// Read once. K3 sweep range: 16 / 8.
inline std::uint32_t FlintSplitsSwa() {
  static const std::uint32_t splits = [] {
    const char* env = std::getenv("SUPERROC_FLINT_SPLITS_SWA");
    if (env == nullptr || env[0] == '\0')
      return 16U;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v <= 0 || v > 128)
      return 16U;
    return static_cast<std::uint32_t>(v);
  }();
  return splits;
}

// SUPERROC_FLINT_ROWS_HEADS selects how many query heads of a group one
// verification-rows block handles (group 16): 8 (default) or 4. The F16 rows
// path reads 16 as 8 because its 16-head block spills to scratch. Smaller
// sub-blocks split the group across blocks, cutting LDS and register use per
// block; each head's arithmetic is unchanged (bit for bit). Read once.
inline std::uint32_t FlintRowsHeads() {
  static const std::uint32_t heads = [] {
    const char* env = std::getenv("SUPERROC_FLINT_ROWS_HEADS");
    if (env == nullptr || env[0] == '\0')
      return 8U;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || (v != 4 && v != 8 && v != 16))
      return 8U;
    return static_cast<std::uint32_t>(v);
  }();
  return heads;
}

// SUPERROC_FLINT_SPLITS_AUTO=<keys per split> picks the full-layer split
// count from the live context: splits = clamp(next_pow2(ceil(ctx / kps)),
// 16, 128); window layers keep 16. Unset/empty/unparseable/<=0 = off (0),
// read once; split counts below come from the host pos argument, never from
// device memory (*d_pos) so the value is graph-shape-stable per launch.
inline std::uint32_t FlintSplitsAutoKps() {
  static const std::uint32_t kps = [] {
    const char* env = std::getenv("SUPERROC_FLINT_SPLITS_AUTO");
    if (env == nullptr || env[0] == '\0')
      return 0U;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v <= 0 || v > 65536)
      return 0U;
    return static_cast<std::uint32_t>(v);
  }();
  return kps;
}

inline bool FlintSplitsAutoEnabled() {
  return FlintSplitsAutoKps() != 0U;
}

// Full-layer splits for a decode position (ctx = pos + 1 live tokens).
inline std::uint32_t FlintSplitsFullForPos(std::uint32_t pos) {
  const std::uint32_t kps = FlintSplitsAutoKps();
  if (kps == 0U)
    return FlintSplitsFull();
  const std::uint32_t ctx = pos + 1U;
  std::uint32_t need = (ctx + kps - 1U) / kps;
  if (need < 1U)
    need = 1U;
  std::uint32_t p2 = 1U;
  while (p2 < need)
    p2 <<= 1U;
  if (p2 < 16U)
    p2 = 16U;
  if (p2 > 128U)
    p2 = 128U;
  return p2;
}

// Window-layer splits for a decode position (AUTO on keeps 16).
inline std::uint32_t FlintSplitsSwaForPos(std::uint32_t pos) {
  (void)pos;
  if (FlintSplitsAutoEnabled())
    return 16U;
  return FlintSplitsSwa();
}

// SUPERROC_FLINT_FUSE_QKROPE=1 folds, per attention layer, q per-head RMSNorm
// + k per-head RMSNorm + rope (q,k; skipped on NoPE layers) + the fp32 KV
// write + the F16 KV write into one launch. Each head keeps the exact
// per-head reduction, rope math and write of the five kernels it replaces.
// Read once; default off.
inline bool FlintFuseQkRopeEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_FUSE_QKROPE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_FUSE_ROUTER=1 folds the F16 router dot (one block per expert)
// and the top-k pick into one launch: the dot blocks write the logits, and the
// last block to finish (atomic counter, reset in-kernel) runs the same top-k
// code over them. Same logits, tie rules, experts and weights. Read once;
// default off.
inline bool FlintFuseRouterEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_FUSE_ROUTER");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_FUSE_QUANT=1 makes the post-attention residual-add + RMSNorm
// kernel (the one that feeds the FFN block) additionally write the Q8_1 copy of
// its output into the expert FFN input slot, with the same per-32-block loop as
// superroc_fp4_k_q8_1_quant, so the routed-expert gate_up reuses it and its
// separate quantise launch is dropped. Same norm output, same Q8_1 bytes. Read
// once; default off.
inline bool FlintFuseQuantEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_FUSE_QUANT");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// SUPERROC_FLINT_FUSE_RESADD=1 folds the routed/shared expert residual add into
// the following residual add + RMSNorm (hidden += (routed + shared) in the same
// operand order, then the same RMSNorm). Read once; default off.
inline bool FlintFuseResAddEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_FLINT_FUSE_RESADD");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return enabled;
}

// Flint: fp32 KV write with the position read from device memory (*d_pos),
// graph-capture-safe. Same cache layout as GlimmerWriteKvKernel: element
// ((layer * num_kv_heads + kv_h) * max_context + pos) * head_dim + d.
// ring_rows is the mirrored ring half R (0 = no ring): the row is also stored
// at its mirror (q < R ? q + R : q - R) in the same launch. Ringed callers
// pass the layer's own base pointer with layer 0, max_context 2R and the slot.
[[nodiscard]] FlintLaunchStatus LaunchFlintWriteKvDevPos(
    const float* k, const float* v, float* k_cache, float* v_cache,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, hipStream_t stream,
    std::uint32_t ring_rows = 0U);

// Flint: F16 KV write with the position read from device memory (*d_pos).
// Token-major F16 plane: element half*plane + layer*max_ctx*kv_heads*head_dim
// + (p*kv_heads + h)*head_dim + d (__float2half_rn). V half starts one full
// plane past K (plane = per-half element count). ring_rows mirrors like above.
[[nodiscard]] FlintLaunchStatus LaunchFlintWriteKvF16DevPos(
    const float* k, const float* v, void* kv_f16, std::uint32_t layer,
    const std::uint32_t* d_pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    hipStream_t stream, std::uint32_t ring_rows = 0U);

// Flint: host-position twin of the F16 write, for the verify row loop.
// Ringed callers pass the slot as pos.
[[nodiscard]] FlintLaunchStatus LaunchFlintWriteKvF16(
    const float* k, const float* v, void* kv_f16, std::uint32_t layer,
    std::uint32_t pos, std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t plane, hipStream_t stream,
    std::uint32_t ring_rows = 0U);

// Flint: split-K flash-decoding attention over the windowed range
// [begin, *d_pos+1). Sinks enter the combine once (not per split).
[[nodiscard]] FlintLaunchStatus LaunchFlintDecodeAttention(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t window,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream);

// Verification rows: LaunchFlintDecodeAttention (fp32 head-major KV) for
// `rows` (1..8) consecutive positions start_pos .. start_pos + rows - 1 in
// one split launch and one combine launch. q and out are row-major
// (rows * num_heads * head_dim); row r's partials sit at partial + r *
// num_heads * n_splits * (head_dim + 2), so rows * n_splits must fit
// kFlintAttnPartialSplits. Every row runs the one-token kernel bodies with
// the same split count, so each row is bit-identical to its own launch at
// position start_pos + r. The caller writes all rows' K/V first.
[[nodiscard]] FlintLaunchStatus LaunchFlintDecodeAttentionRows(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t rows,
    std::uint32_t window, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream);

// Flint: F16 split-K decode attention. Same splits, same online softmax,
// same combine and sinks as LaunchFlintDecodeAttention; K/V loads read
// __half from the token-major F16 plane (index above, __half2float).
// k_f16 points at the K half, v_f16 one full plane past K.
[[nodiscard]] FlintLaunchStatus LaunchFlintDecodeAttentionF16(
    const float* q, const void* k_f16, const void* v_f16, float* out,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t window,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream);

// Flint: int8 KV write with the position read from device memory (*d_pos).
// Token-major int8 plane: element half*plane + layer*max_ctx*kv_heads*head_dim
// + (p*kv_heads + h)*head_dim + d (values), with one float scale per
// (half, layer, pos, kv_head): scale = max|x| / 127 over the 128 dims
// (0 -> scale 1, values 0), values round(x / scale) clamped to [-127, 127].
// Scales live in a parallel token-major float plane. ring_rows mirrors like
// the fp32 write; ringed callers pass the slot as the position.
[[nodiscard]] FlintLaunchStatus LaunchFlintWriteKvI8DevPos(
    const float* k, const float* v, void* kv_i8, float* kv_scales,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    std::size_t scale_plane, hipStream_t stream, std::uint32_t ring_rows = 0U);

// Flint: host-position twin of the int8 write, for the verify row loop.
// Ringed callers pass the slot as pos.
[[nodiscard]] FlintLaunchStatus LaunchFlintWriteKvI8(
    const float* k, const float* v, void* kv_i8, float* kv_scales,
    std::uint32_t layer, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    std::size_t scale_plane, hipStream_t stream, std::uint32_t ring_rows = 0U);

// Flint: requantize fp32-cache rows [row_begin, valid_rows) into the
// token-major int8 plane (one layer block [layer_base, layer_base + layers),
// whole-plane strides plane / scale_plane). Used by prefill for the current
// layer's fresh rows and by snapshot restore for all layers' valid rows.
// ring_rows mirrors like the fp32 write (each row also lands at its mirror);
// `mirror_from` (default 0 = every row) mirrors only rows at or past it;
// prompt callers pass their last window + 64 rows' slot.
// ringed callers pass the layer's own base pointers with layer_base 0,
// max_context 2R and the slot range. plane_stride/scale_stride override the
// K/V half strides (0 = the layers * max_context formula as today); ringed
// callers pass the whole ringed half planes.
[[nodiscard]] FlintLaunchStatus LaunchFlintKv8QuantRange(
    const float* src, void* dst_i8, float* dst_scales, std::uint32_t layers,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t row_begin, std::uint32_t valid_rows,
    hipStream_t stream, std::uint32_t layer_base = 0,
    std::uint32_t plane_layers = 0, std::uint32_t ring_rows = 0U,
    std::size_t plane_stride = 0, std::size_t scale_stride = 0,
    std::uint32_t mirror_from = 0U);

// Flint: local-source int8 requantize for a compact per-layer fp32 cache
// (head-major K/V passed separately) into the shared token-major int8 plane.
[[nodiscard]] FlintLaunchStatus LaunchFlintKv8QuantLocal(
    const float* k, const float* v, void* dst_i8, float* dst_scales,
    std::uint32_t layer, std::uint32_t layer_rows, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t row_begin,
    std::uint32_t valid_rows, std::size_t plane, std::size_t scale_plane,
    hipStream_t stream);

// Flint: int8 split-K decode attention. Same splits, same online softmax,
// same combine and sinks as LaunchFlintDecodeAttentionF16; K/V loads read
// int8 from the token-major int8 plane scaled by the row-head float scale.
[[nodiscard]] FlintLaunchStatus LaunchFlintDecodeAttentionI8(
    const float* q, const void* k_i8, const float* k_scales, const void* v_i8,
    const float* v_scales, float* out, std::uint32_t layer,
    const std::uint32_t* d_pos, std::uint32_t window, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t n_splits, float* partial, const float* sinks,
    hipStream_t stream);

// SUPERROC_FLINT_QKV_HEADS: the Q8_0 projections w[0..2] (q, k, v) of `rows`
// (1..4) consecutive normed rows x and LaunchFlintFusedQkRopeRows behind them,
// in one launch. Refused (nothing queued) unless head_dim is 128, hidden a
// multiple of 32 and both widths at most 4096.
[[nodiscard]] FlintLaunchStatus LaunchFlintQkvHeads(
    const void* const w[3], const float* x, std::size_t hidden, float* q,
    float* k, float* v, const float* q_norm, const float* k_norm,
    float* k_cache, float* v_cache, void* kv_f16, std::uint32_t layer,
    const std::uint32_t* d_pos, std::uint32_t rows, bool use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    hipStream_t stream, const std::uint32_t* d_slot = nullptr,
    std::uint32_t ring_rows = 0U);

// Flint (SUPERROC_FLINT_FUSE_QKROPE): one launch replacing q per-head RMSNorm,
// k per-head RMSNorm, rope (q,k; skipped when use_rope is false), the fp32 KV
// write and the F16 KV write. q/k are normed and roped in place (scratch
// attention q/k buffers); k_cache/v_cache are the fp32 planes; kv_f16 may be
// null (then the F16 write is skipped, matching the unfused path). Position is
// read from device memory (*d_pos); the slot from *d_slot (defaults to the
// position) with ring_rows mirroring like the fp32 write. head_dim <= 128.
[[nodiscard]] FlintLaunchStatus LaunchFlintFusedQkRope(
    float* q, float* k, const float* v, const float* q_norm_w,
    const float* k_norm_w, float* k_cache, float* v_cache, void* kv_f16,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    hipStream_t stream, const std::uint32_t* d_slot = nullptr,
    std::uint32_t ring_rows = 0U);

// Split partials the decode-attention scratch holds (arena: num_heads x this
// x (head_dim + 2) floats): 128 splits for one row, times eight verify rows.
inline constexpr std::uint32_t kFlintAttnPartialSplits = 128U * 8U;

// Verification rows: LaunchFlintDecodeAttentionF16 for `rows` consecutive
// rows in one launch (split kernels: blockIdx.x = row, so the rows of one
// (KV head, split) tile run together; combine: blockIdx.z = row). Row r
// reads q + r * num_heads * head_dim and d_pos[r], uses partial block r and
// writes out + r * num_heads * head_dim; every row runs the one-token kernel
// body with the same split count, so each row is bit-identical to its own
// launch. rows * n_splits must fit kFlintAttnPartialSplits. Refused (nothing
// launched) when the one-token launcher would pick a kernel that has no rows
// form.
// Ring backup (group 16 only): when ring_chunk_rows != 0, positions older
// than ring_chunk_start whose ring slot falls in [ring_chunk_start,
// ring_chunk_start + ring_chunk_rows) are read from the rows-form fp16 backup
// planes ring_backup_k_f16 / ring_backup_v_f16 (backup row r is token-major:
// (r * num_kv_heads + kvh) * head_dim). ring_chunk_rows must equal rows.
[[nodiscard]] FlintLaunchStatus LaunchFlintDecodeAttentionF16Rows(
    const float* q, const void* k_f16, const void* v_f16, float* out,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t rows,
    std::uint32_t window, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream,
    const void* ring_backup_k_f16 = nullptr,
    const void* ring_backup_v_f16 = nullptr,
    std::uint32_t ring_chunk_start = 0U, std::uint32_t ring_chunk_rows = 0U);

// Flint (SUPERROC_FLINT_FUSE_ROUTER): one launch replacing the F16 router dot
// (one block per expert, logits written to `logits`) and the top-k pick (the
// last block to finish runs the same pick over `logits`). Same ids/weights as
// the two-kernel route. n_expert <= 256, n_used <= 16 and k % 8 == 0 are
// required.
[[nodiscard]] FlintLaunchStatus LaunchFlintFusedRouterF16(
    const float* x, const void* gate_inp_f16, const float* bias,
    std::uint32_t k, std::uint32_t n_expert, std::uint32_t n_used,
    float* logits, int* ids, float* weights, hipStream_t stream);

// Flint (SUPERROC_FLINT_FFN_HEAD): LaunchFlintFusedRouterF16 and the shared
// expert's Q8_0 gate/up + SwiGLU (LaunchFusedSwiGLUGEMV) in one launch; both
// read x. Router blocks first, then one row pair per wave of the shared
// expert. Same logits, ids, weights and activations as the two launches.
// Requires n_expert <= 256, k % 32 == 0 and an even shexp_ff; both shared
// expert matrices must be Q8_0 (the caller checks the types).
[[nodiscard]] FlintLaunchStatus LaunchFlintFfnHead(
    const float* x, const void* gate_inp_f16, const float* bias,
    std::uint32_t k, std::uint32_t n_expert, std::uint32_t n_used,
    float* logits, int* ids, float* weights, const void* shexp_gate_q8_0,
    const void* shexp_up_q8_0, float* shexp_out, std::size_t shexp_ff,
    hipStream_t stream);

// LaunchFlintFfnHead for two to four consecutive rows: x, logits, ids, weights
// and shexp_out hold one row after another, every matrix is read once, and each
// row has the bits of its own LaunchFlintFfnHead.
[[nodiscard]] FlintLaunchStatus LaunchFlintFfnHeadRows(
    const float* x, const void* gate_inp_f16, const float* bias,
    std::uint32_t k, std::uint32_t n_expert, std::uint32_t n_used,
    std::uint32_t rows, float* logits, int* ids, float* weights,
    const void* shexp_gate_q8_0, const void* shexp_up_q8_0, float* shexp_out,
    std::size_t shexp_ff, hipStream_t stream);

// Flint (SUPERROC_FLINT_OPROJ_NORM): the Q8_0 attention output projection
// (y = A[m][k] . x, LaunchGEMV) and LaunchLfm2AddRMSNormQ8(hidden, y, weight,
// out, qs, ds, m, eps) in one launch; the block that completes the
// projection runs the norm. Same y, hidden, out, qs and ds as the two
// launches. m (= the hidden width) even and a multiple of 32, k % 32 == 0.
[[nodiscard]] FlintLaunchStatus LaunchFlintOprojNormQ8(
    const void* a_q8_0, const float* x, float* y, std::size_t m, std::size_t k,
    float* hidden, const float* weight, float* out, std::int8_t* qs, float* ds,
    float eps, hipStream_t stream);

// Verification rows: LaunchFlintFusedQkRope for `rows` (1..8) rows in one
// launch. Row r uses q + r * num_heads * head_dim, k and v + r *
// num_kv_heads * head_dim and d_pos[r]; each row runs the one-token body, so
// its norms, rope and KV writes are bit-identical to its own launch.
[[nodiscard]] FlintLaunchStatus LaunchFlintFusedQkRopeRows(
    float* q, float* k, const float* v, const float* q_norm_w,
    const float* k_norm_w, float* k_cache, float* v_cache, void* kv_f16,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t rows,
    std::uint32_t use_rope, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    hipStream_t stream, const std::uint32_t* d_slot = nullptr,
    std::uint32_t ring_rows = 0U);

// Verification rows: LaunchFlintFusedRouterF16 for `rows` (1..8) rows in
// one launch. Row r reads x + r * k and writes logits + r * n_expert, ids and
// weights + r * n_used; each row runs the one-token kernel body with its own
// completion counter, so its ids and weights are bit-identical to its own
// launch.
[[nodiscard]] FlintLaunchStatus LaunchFlintFusedRouterF16Rows(
    const float* x, const void* gate_inp_f16, const float* bias,
    std::uint32_t k, std::uint32_t n_expert, std::uint32_t n_used,
    std::uint32_t rows, float* logits, int* ids, float* weights,
    hipStream_t stream);

// North Mini Code (cohere2moe): the fused router instantiation with no
// router bias and no top-k renormalisation. Same dot and pick as
// LaunchFlintFusedRouterF16; the file carries no bias tensor.
[[nodiscard]] FlintLaunchStatus LaunchCohere2MoeRouterF16(
    const float* x, const void* gate_inp_f16, std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_used, float* logits, int* ids,
    float* weights, hipStream_t stream);
[[nodiscard]] FlintLaunchStatus LaunchCohere2MoeRouterF16Rows(
    const float* x, const void* gate_inp_f16, std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_used, std::uint32_t rows,
    float* logits, int* ids, float* weights, hipStream_t stream);

// North Mini Code (cohere2moe): batched top-k pick over GEMM router logits
// (one block per token): sigmoid scores, no bias, weights are the sigmoid
// scores themselves (no renormalisation), same selection as the fused
// router's no-renorm pick.
[[nodiscard]] FlintLaunchStatus LaunchCohere2MoePickBatch(
    const float* logits, std::uint32_t n_expert, std::uint32_t n_tokens,
    std::uint32_t n_used, int* ids, float* weights, hipStream_t stream);

// Prompt-pass attention for a layer with 32 query heads, 4 KV heads and
// head_dim 128 (window 0 = full attention, else a sliding window of that many
// positions), reading the position-major F16 cache planes (layer `layer`,
// [position][kv_head][128]). Writes the same bytes as LaunchQwenWmmaAttention
// for these layers with SUPERROC_ATTN_FASTEDGE=1 and the window interior
// shortcut off (no gate, the per-head sink, no log-sum-exp); with `half_out`
// the same values rounded to F16. Refused (nothing launched) for another
// geometry or for batch < 256.
[[nodiscard]] FlintLaunchStatus LaunchFlintFullAttnPrefill(
    const float* q, const void* k_f16, const void* v_f16, void* out,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t batch,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t window,
    const float* sinks, hipStream_t stream, bool half_out = false);

// The query and key rows of a prompt pass between their products and the
// attention, head_dim 128, in one launch: LaunchBatchedPerHeadRMSNormWarp on
// both, LaunchBatchedRoPE over all 128 values (`rope`), and the keys and values
// in the cache as LaunchGlimmerBatchedWriteKv and, with `kv_f16`, as
// LaunchGlimmerCastKvFp16Range store them. `q` is rewritten in place; `k`
// keeps the product. Same bytes. `plane` is the distance from the keys to the
// values in both caches. `start_slot` (default: the position) with ring_rows
// stores each row at its slot and its mirror instead of its position.
// `mirror_from` (default 0 = every row) mirrors only slots at or past it;
// prompt callers pass the slot of their last window + 64 rows.
[[nodiscard]] FlintLaunchStatus LaunchFlintPromptQkKv(
    float* q, const float* k, const float* v, const float* q_norm,
    const float* k_norm, float* kv_f32, void* kv_f16, std::size_t plane,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t batch,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, bool rope,
    float rope_theta, float eps, hipStream_t stream,
    std::uint32_t start_slot = 0U, std::uint32_t ring_rows = 0U,
    std::uint32_t mirror_from = 0U);

// MiniCPM5 (minicpm5_moe): elementwise x[i] *= sigmoid(g[i]) over n floats
// (attention gate applied after the attention launcher, before attn_output).
[[nodiscard]] FlintLaunchStatus LaunchSigmoidMulInPlace(float* x,
                                                        const float* g,
                                                        std::size_t n,
                                                        hipStream_t stream);

// MiniCPM5 (minicpm5_moe): elementwise x[i] *= s over n floats (routed-expert
// weight scaling by config.expert_weights_scale after the router launch).
[[nodiscard]] FlintLaunchStatus LaunchScaleInPlace(float* x, float s,
                                                   std::size_t n,
                                                   hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_FLINT_HIP_FLINT_ATTENTION_HPP_
