// Inkling 2 Loop split-K decode attention over F16 K/V planes.
//
// Same math as LaunchInkling2DecodeAttentionF16 (per-cell logits
// q.K/sqrt(head_dim) + <bias_col, r> - sink with the zero-logit sink in the
// denominator, local ring or full planes, bucket = min(cell, extent)), but
// the position range is split across K blocks per KV head: each block serves
// its KV head's whole query group from one K/V read, writes per-split
// (max, sum, out) partials, and a combine kernel folds the splits with the
// sink term. V1 runs one block per query head (24 blocks on a 40-CU part,
// each re-reading the K/V planes per head); V2 reads each K/V row once per
// KV head and scales the grid with depth.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_DECODE_ATTENTION_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_DECODE_ATTENTION_HPP_

#include <cstddef>
#include <cstdint>

#include "src/models/inkling2/inkling2_state.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/models/inkling2/hip/inkling2_full_attention.hpp"

namespace superroc::hip {

// Partials elements for one launch:
// [heads][kInkling2DattnMaxSplits][head_dim + 2] (per head and split: max,
// sum, then the unnormalized out row).
[[nodiscard]] inline std::size_t Inkling2DattnV2PartialsElements(
    std::uint32_t heads, std::uint32_t head_dim,
    std::uint32_t max_cells = 65536U) noexcept {
  return static_cast<std::size_t>(heads) *
         models::inkling2::Inkling2DattnSplitRoom(max_cells) *
         (static_cast<std::size_t>(head_dim) + 2);
}

// Split-K decode over F16 planes. Same inputs/outputs as
// LaunchInkling2DecodeAttentionF16 plus a `partials` scratch buffer of at
// least Inkling2DattnV2PartialsElements(heads, head_dim, n_cells) floats
// (device).
// Supported geometry: heads a nonzero multiple of kv_heads with
// heads/kv_heads <= 8, head_dim <= 128 (throws otherwise; use the V1 kernel
// for other shapes). Path by cell count: S2 at n <= 1024 (single
// launch, K+V staged once per kv head through 32-cell shared tiles,
// last-finisher combine in the same launch, ceil(n/cells) splits capped at
// cap (defaults 64 / 15 via SUPERROC_INK_DATTN_S2_CELLS / _S2_CAP:
// 120 blocks max: exactly the 40-CU x 3-resident slots, no spillover wave);
// microbench-only probes via SUPERROC_INK_DATTN_PROBE (0 = today,
// 1 = no QK dots, 2 = no PV accumulate, 3 = no last-block combine);
// opt-in parallel score phase via SUPERROC_INK_DATTN_QKPAR=1 (default 0);
// opt-in 64-cell S2 tiles via SUPERROC_INK_DATTN_TILE64=1 (default 0,
// on top of QKPAR=1);
// SUPERROC_INK_DATTN_S2=0 = the M1 path below), M1 at 1024 < n <= 8192
// (256 threads, V staged once per block; n <= 1024 takes 16 fine splits;
// group <= 4 takes 2048-cell slices at 4608 <= n <= 8192 and 1024-cell
// slices below 4608; only reached with SUPERROC_INK_DATTN_V6=0),
// V6 above n = 1024 (V5's split-K structure with WMMA
// scores and WMMA P x V; SUPERROC_INK_DATTN_V6=0 = the M1/V5 paths below,
// SUPERROC_INK_DATTN_V6S=1 = the V6s kernel with V5's f32 P x V instead),
// V5 above n = 8192 at every group (V4's 64-cell tiles
// + register prefetch with the phase-A dot in packed FP16 pairs;
// SUPERROC_INK_DATTN_V5=0 = V4, which keeps its own =0 = V3 escape; V3 kept
// the range when M1-deep ran 2.4x slower than V3 at 32768). S2/M1
// need even head_dim (half2 loads; S2's float4 K/V tiles need head_dim % 8
// == 0), V4/V5 head_dim % 8 == 0 (float4 tiles / half2 pairs). The old S1
// kernel is kept but unrouted.
// Diagnostic: max active blocks per CU for the path n_cells would take.
[[nodiscard]] int Inkling2DattnV2MaxActiveBlocks(std::uint32_t n_cells);
// entry for tests: true when the V2 router takes the S2 kernel for
// (n_cells, head_dim) under the current SUPERROC_INK_DATTN_S2 setting.
[[nodiscard]] bool Inkling2DattnV2UsesS2(std::uint32_t n_cells,
                                         std::uint32_t head_dim);
// True when the V2 router takes the F16 V6 kernel for
// (n_cells, head_dim), i.e. the int8 V6 variant (and its lazy catch-up) is the
// path an int8 shadow would serve. Excludes the V6s opt-in.
[[nodiscard]] bool Inkling2DattnV2UsesKv8(std::uint32_t n_cells,
                                          std::uint32_t head_dim);
// Quantize F16 plane rows [row_begin, row_end) of one full slot
// into the int8 shadow (int8 = roundf(x / s), s = absmax(row-head) / 127,
// s = 1 when absmax = 0; one wave per (head, row)). k_plane/v_plane point at
// the slot's K/V F16 planes; k8/v8 at the slot's int8 blocks; k_scales/v_scales
// at the slot's [head][row] scale blocks.
void LaunchInkling2FullKvQuantRows(
    const __half* k_plane, const __half* v_plane, std::int8_t* k8,
    std::int8_t* v8, float* k_scales, float* v_scales, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t plane_rows, std::uint32_t row_begin,
    std::uint32_t row_end, hipStream_t stream);
// When `gate` is non-null the combine epilogue scales the output by
// sigmoid(gate) (the Inkling2SigmoidMulKernel multiply, same operations in
// the same order), so the separate sigmoid launch can be skipped. Null keeps
// the old epilogue exactly.
// QFOLD_ATTN: when `qs`/`ds` are non-null (the GENERIC Q8_1 slot mapped
// by the caller) the kernel that writes `out` also writes that row's Q8_1
// bytes, bit-identical to superroc_fp4_k_q8_1_quant, and the return value is
// true so the caller skips the standalone quant launch. False = the slot was
// NOT written (the caller must quantise as before).
bool LaunchInkling2DecodeAttentionV2(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr, std::int8_t* qs = nullptr,
    float* ds = nullptr,
    // Non-null int8 K/V planes + their [head][row] scales select
    // the int8 V6 variant (only when the F16 V6 path would run; any null
    // pointer or the V6s opt-in keeps the F16 kernel).
    const std::int8_t* k8 = nullptr, const std::int8_t* v8 = nullptr,
    const float* k8_scales = nullptr, const float* v8_scales = nullptr,
    // Non-null: the caller's session-owned S2 last-block counters (one buffer
    // per arena, zeroed once). Null keeps the single-session fallback for
    // tests; a server passes its arena's buffer so two sessions never share
    // the counters.
    std::uint32_t* owned_done = nullptr);
// Forced entries for A-B tests: same signature, checks and partials as
// V2, but fixed 512-cell slices running the V3, V4 or V5 split kernel
// (V4/V5 throw unless head_dim % 8 == 0).
void LaunchInkling2DecodeAttentionV3(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr);
void LaunchInkling2DecodeAttentionV4(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr);
// Test-only measurement variants (never routed in production; throw
// unless SUPERROC_INK_I15A=1): V4 with the phase-A dot (NoDot) or the
// phase-B O update (NoO) replaced by a trivial staged-tile read.
void LaunchInkling2DecodeAttentionV4NoDot(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr);
void LaunchInkling2DecodeAttentionV4NoO(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr);
// forced entry for A-B tests: the V6 split kernel with the same checks
// (plus head_dim == 128), fixed 512-cell slices and combine as V3/V4/V5.
void LaunchInkling2DecodeAttentionV6(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr);
// Forced entry for A-B tests: the V6s split kernel (WMMA scores, f32
// P x V) with the same checks (plus head_dim == 128), fixed 512-cell
// slices and combine as V3/V4/V5/V6.
void LaunchInkling2DecodeAttentionV6s(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr);
// Forced entry for A-B tests: the V5 split kernel with the same
// checks, fixed 512-cell slices and combine as V3/V4.
void LaunchInkling2DecodeAttentionV5(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate = nullptr);

// R-row (1..8) drop-in for LaunchInkling2DecodeAttentionV2: row r
// attends cells 0..n_r-1 with n_r = min(pos0 + r + 1, ring ? window :
// plane_rows) (its own causal end and window start) over the SAME KV planes
// (rows 0..R-1 already written), exactly like R single-row V2 calls at
// positions pos0 + r. Per-row buffers live at row r of the row-block bases
// (q_stride of heads * head_dim, table_stride of (extent + 1) * heads,
// scores_row_stride of heads * scores_stride, out_stride of heads *
// head_dim, gate_stride of heads * head_dim, partials_row_stride floats);
// the planes, heads, head_dim, plane_rows, ring, window, extent stay shared.
// `done` is device scratch of kv_heads * rows uint32 (zeroed once; each
// launch's last finisher per (kv head, row) resets its counter, like the
// S2 protocol). One launch per maximal consecutive same-path run of rows
// (S2, M1 or V6 split kernel with an in-launch combine tail; same
// split-ascending order, sink term and gate epilogue as the V2 combine).
// Throws the V2 shape errors, when rows is outside 1..8, on a null pointer,
// or when a row would take the V6s/V5/V4/V3 path (n > 8192 or the V6S
// opt-in); the rows launcher covers the S2/M1/V6 paths the lane's planes
// (<= 4096 cells) can reach.
// The production S2 decode attention (QKPAR scores, 32-cell tiles) for 2..8
// rows of one visit in one launch, rows at pos0 + r (window = the plane rows
// on a full-context visit, whose plane holds positions unwrapped): the rows'
// K and V tiles are staged once and each row runs the one-row kernel's
// arithmetic, so its bits equal those of LaunchInkling2DecodeAttentionV2 at
// that row's position (no Q8_1 fold). Per-row q, table, scores, out, partials
// and gate at the given strides. Returns false (nothing launched) when the
// shape, the S2 settings, or a row's split count (all rows must share it)
// fall outside that case.
// The production V6 decode attention (full-context visits past 1024 cells)
// for 2..8 rows in one split launch, rows at pos0 + r: the rows' K and V
// tiles are staged once and each row runs the one-row kernel's arithmetic;
// each row's combine then runs as the one-row path's does, so its bits equal
// those of LaunchInkling2DecodeAttentionV2 at that row's position (no Q8_1
// fold). Returns false (nothing launched) when the shape, the V6 settings or
// a row's split count (all rows must share it) fall outside that case.
// Non-null int8 K/V shadow planes + their [head][row] scales (the caller's
// lazy catch-up must cover [0, pos0 + rows) of the shared plane, on the same
// stream) select the int8 variant: each row's bits equal the one-row int8
// V6 path's (LaunchInkling2DecodeAttentionV2's k8 form) — the same contract
// the F16 kernel holds vs the F16 V6. Any null pointer keeps the F16 kernel.
bool LaunchInkling2DecodeAttentionV6SharedRows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride, std::uint32_t scores_row_stride,
    float* out, std::uint32_t out_stride, float* partials,
    std::uint32_t partials_row_stride, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t plane_rows,
    std::uint32_t pos0, std::uint32_t extent, std::uint32_t rows,
    hipStream_t stream, const float* gate = nullptr,
    std::uint32_t gate_stride = 0, const std::int8_t* k8 = nullptr,
    const std::int8_t* v8 = nullptr, const float* k8_scales = nullptr,
    const float* v8_scales = nullptr);

/// Rows of up to 1,024 cells each through the one-pass window kernel. False,
/// and nothing launched, when a row sees more or the kernel is off.
bool LaunchInkling2DecodeAttentionWindow(const Inkling2WindowAttention& x,
                                         hipStream_t stream);

bool LaunchInkling2DecodeAttentionS2SharedRows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride, std::uint32_t scores_row_stride,
    float* out, std::uint32_t out_stride, float* partials,
    std::uint32_t partials_row_stride, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t plane_rows,
    std::uint32_t window, std::uint32_t pos0, std::uint32_t extent,
    std::uint32_t rows, hipStream_t stream, const float* gate = nullptr,
    std::uint32_t gate_stride = 0, std::uint32_t* owned_done = nullptr);

void LaunchInkling2DecodeAttentionV2Rows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride, std::uint32_t scores_row_stride,
    float* out, std::uint32_t out_stride, float* partials,
    std::uint32_t partials_row_stride, std::uint32_t* done, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t window, std::uint32_t pos0,
    std::uint32_t extent, std::uint32_t rows, hipStream_t stream,
    const float* gate = nullptr, std::uint32_t gate_stride = 0,
    std::int8_t* qs_rows = nullptr, std::uint32_t qs_stride = 0,
    float* ds_rows = nullptr, std::uint32_t ds_stride = 0,
    const __half* const* k_rows = nullptr,
    const __half* const* v_rows = nullptr,
    const std::uint32_t* pos_rows = nullptr,
    const std::uint32_t* pos_host = nullptr);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_DECODE_ATTENTION_HPP_
