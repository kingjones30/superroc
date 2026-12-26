#ifndef SUPERROC_MODELS_QWEN_HIP_KERNELS_DFLASH_KERNELS_HPP_
#define SUPERROC_MODELS_QWEN_HIP_KERNELS_DFLASH_KERNELS_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip::kernels {

void LaunchDFlashGroupedDynamicConv(
    const float* input, const float* dynamic_coefficients,
    const float* base_kernel, float* output, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t kernel_size,
    std::uint32_t group_size, std::uint32_t side, hipStream_t stream);

void LaunchDFlashSiLUMul(float* gate, const float* up,
                         std::uint32_t total_elements, hipStream_t stream);

// Fused attention-output dynamic conv (side 1) + residual add + RMSNorm
//: one kernel per draft row computes
// the grouped dynamic conv over conv_input, adds residual_in, writes the
// sum to residual_out (may alias residual_in), then RMSNorms it with
// norm_weight/eps into normed_out. The conv accumulation order and the
// norm reduction order match the three separate launches, so the result
// is bitwise identical to them (inkling2_dflash_conv_resnorm_test).
// Measured without a gain: layers -0.02/-0.035 ms at 1.6K/29K, decode
// level, so the executor wiring was reverted; this stays as the exact
// form a wider fusion can reuse. num_tokens is the draft block width
// (<= 8 on this drafter); hidden_size must be a multiple of group_size.
void LaunchDFlashConvResidualRMSNorm(
    const float* conv_input, const float* dynamic_coefficients,
    const float* base_kernel, const float* residual_in, float* residual_out,
    const float* norm_weight, float* normed_out, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t kernel_size,
    std::uint32_t group_size, std::uint32_t side, float eps,
    hipStream_t stream);

/// x[i] = tanhf(x[i] * (1 / cap)) * cap for total_elements values: the
/// TARGET's final-logit softcap applied to the draft head's logits, so a
/// drafter tied to a softcapped target scores the distribution it was
/// trained on (the cap is monotone: greedy is unchanged).
void LaunchDFlashHeadSoftcap(float* x, std::size_t total_elements, float cap,
                             hipStream_t stream);

void LaunchDFlashNonCausalAttention(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* split_scratch = nullptr,
    std::size_t split_scratch_elements = 0, bool causal = false);

/// The same on the matrix unit, all rows of the block in one read of the
/// window's keys and values; drafts can differ in rare close calls. Takes four
/// query heads per KV head of 128 values and at most 8192 keys, with `scratch`
/// of DFlashAttentionSplitScratchElements floats; returns false, with nothing
/// launched, for another shape or under SUPERROC_DFLASH_ATTN_MATRIX=0. With
/// `d_current_pos` the launch serves every position (current_pos and
/// history_length then come from there).
[[nodiscard]] bool LaunchDFlashNonCausalAttentionMatrix(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* scratch,
    std::size_t scratch_elements, bool causal,
    const std::uint32_t* d_current_pos = nullptr);

/// Thread-per-key reference route of the call above. Exposed so an equivalence
/// test can run both routes in one process; the production entry point picks
/// between them.
void LaunchDFlashNonCausalAttentionScalar(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity);

/// Wave-per-key route of the call above. Requires `head_dim` to be a multiple
/// of four so a K row can be read as `float4`.
void LaunchDFlashNonCausalAttentionWave(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity);

/// Long-history route of the wave call: LDS holds `tile_keys` scores per query
/// head and an online softmax carries the result across tiles, so any history
/// length launches. The wave route switches to it (with
/// `kDFlashAttentionTileKeys`) when the whole score row would exceed the
/// workgroup's LDS; exposed so a test can force small tiles. Requires
/// `head_dim` to be a multiple of four and at most 1024.
void LaunchDFlashNonCausalAttentionTiled(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, std::uint32_t tile_keys);

/// Keys per LDS tile of the long-history route: 2048 keys for two query heads
/// is 16 KiB of scores.
inline constexpr std::uint32_t kDFlashAttentionTileKeys = 2048;

/// Split-K (flash-decoding) route for long histories. The routes above run one
/// workgroup per (draft token, query head pair), each streaming its KV head's
/// whole history; this one gives a workgroup one draft token and four query
/// heads of one KV head over one contiguous key range, spreads the ranges
/// across the GPU, and a combine pass merges them. `split_scratch` holds
/// DFlashAttentionSplitScratchElements floats; `keys_per_split` = 0 sizes the
/// ranges for this GPU. Requires `head_dim` to be a multiple of four and at
/// most 256, and num_q_heads / num_kv_heads to be a multiple of four. The
/// production entry point takes it for at least kDFlashSplitMinKeys attended
/// keys when scratch is passed; exposed so a test can force small ranges.
void LaunchDFlashNonCausalAttentionSplit(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* split_scratch,
    std::size_t split_scratch_elements, std::uint32_t keys_per_split);

/// Scratch floats the split route needs for `block_count` draft rows: partial
/// value rows plus a (max, sum) pair for each of at most 64 key ranges.
[[nodiscard]] std::size_t DFlashAttentionSplitScratchElements(
    std::uint32_t block_count, std::uint32_t num_q_heads,
    std::uint32_t head_dim) noexcept;

/// Rows-shared split-K route: one K/V
/// load shared by the block rows. Grid is (num_q_heads / 4, splits) with no
/// token dimension; each workgroup scores every block row from its single
/// key-range stream and writes per-row partials in the split route's exact
/// layout, so the same scratch sizing and the existing combine kernel apply.
/// `keys_per_split` = 0 takes `kDFlashSplitRowsKeysPerSplit`. Requires the
/// `DFlashAttentionSplitRowsFits` shape; throws otherwise.
void LaunchDFlashNonCausalAttentionSplitRows(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* split_scratch,
    std::size_t split_scratch_elements, std::uint32_t keys_per_split);

/// True when the rows-shared route serves this shape (at most 8 block rows,
/// four query heads per workgroup, head_dim a multiple of four up to 256).
[[nodiscard]] bool DFlashAttentionSplitRowsFits(
    std::uint32_t block_count, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim) noexcept;

/// Key-range length of the rows-shared route: 64-key ranges cover the
/// served setup's ~2K attended keys in ~26-33 ranges (sized to the
/// 2,048 window).
inline constexpr std::uint32_t kDFlashSplitRowsKeysPerSplit = 64;

/// Attended keys (history plus block) from which the production entry point
/// takes the split route.
inline constexpr std::uint32_t kDFlashSplitMinKeys = 4096;
/// Shortest key range of the split route, and how many ranges per row it aims
/// for at most: the 40-CU GPU measured fastest around 48 ranges at 13K-27K
/// keys, and 256-key ranges below that.
inline constexpr std::uint32_t kDFlashSplitKeysPerSplit = 256;
inline constexpr std::uint32_t kDFlashSplitTargetSplits = 48;
/// Score floats per split workgroup: 32 KiB of LDS.
inline constexpr std::uint32_t kDFlashSplitScoreFloats = 8192;

/// Quantizes a BF16 weight matrix into a Q8_0 copy for the draft-only LM head.
/// `total_elements` must be a multiple of the Q8_0 block size.
void LaunchDFlashQuantizeBf16ToQ8_0(const void* bf16_source,
                                    void* q8_destination,
                                    std::size_t total_elements,
                                    hipStream_t stream);

/// Builds a draft-only Q4_K copy of a Q8_0 LM head for the shortlist route
/// below: plain rounding (per-32 scale/min against one superblock scale
/// pair), because the copy only ranks rows; the selector rescues exact
/// scores from the Q8_0 head before any probability is formed
/// `row_elements` must be a multiple of 256 (one Q4_K superblock); the
/// destination holds `rows * (row_elements / 256)` 144-byte blocks.
void LaunchDFlashQuantizeQ8_0ToQ4K(const void* q8_source, void* q4k_destination,
                                   std::uint32_t rows,
                                   std::uint32_t row_elements,
                                   hipStream_t stream);

/// Builds a draft-only Q4_0_ROCMFP4_FAST copy of a Q8_0 matrix
/// (SUPERROC_DFLASH_BLOCK4): per-32 exhaustive UE4M3 scale search by
/// squared error, then the nearest E2M1-derived code, in the 17-byte
/// type-101 block layout the FP4 decode kernels read. `total_elements`
/// must be a multiple of 32.
void LaunchDFlashQuantizeQ8_0ToRocmFp4Fast(const void* q8_source,
                                           void* fp4_destination,
                                           std::size_t total_elements,
                                           hipStream_t stream);

/// Builds a draft-only Q2_K copy of a Q8_0 LM head for the 2-bit shortlist
/// route (SUPERROC_DFLASH_SHORTLIST=2): standard ggml block_q2_K layout
/// (84 bytes per 256 values: 16 scale bytes with a 4-bit scale and 4-bit
/// minimum per 16 values, 64 bytes of 2-bit values, half d, half dmin),
/// with a per-group scale/min search at load time: the copy's logits set
/// the selector's confidences, so its rounding quality moves the width
/// rule, not just the ranking.
/// `row_elements` must be a multiple of 256; the destination holds
/// `rows * (row_elements / 256)` 84-byte blocks.
void LaunchDFlashQuantizeQ8_0ToQ2K(const void* q8_source, void* q2k_destination,
                                   std::uint32_t rows,
                                   std::uint32_t row_elements,
                                   hipStream_t stream);

/// FP32-row variant of the 2-bit copy above (ffn_down
/// pilot): the source is row-major FP32 (host-dequantized from the served setup
/// file's Q6_K at load); search, layout and destination shape are shared.
/// `row_elements` must be a multiple of 256.
void LaunchDFlashQuantizeFp32ToQ2K(const void* fp32_source,
                                   void* q2k_destination, std::uint32_t rows,
                                   std::uint32_t row_elements,
                                   hipStream_t stream);

/// The FP32-activation 2-bit shortlist head GEMV: `logits` (slot-major,
/// `vocab_size` per row) = Q2_K head rows dotted with up to 8 FP32
/// `hidden` rows of `hidden_size` (a multiple of 256). Workgroups tile
/// 32 head rows over LDS-staged hidden superblocks, so the 151 MB served
/// copy and each hidden value are read once per tile. The executor now
/// calls the WMMA form below; this stays as its exactness reference
/// (inkling2_dflash_head2_test benches both when served shape).
void LaunchDFlashQ2KHeadGemv(const void* q2k_head, const float* hidden,
                             float* logits, std::uint32_t rows,
                             std::uint32_t vocab_size,
                             std::uint32_t hidden_size, hipStream_t stream);

/// Bytes of device scratch the WMMA form below needs for `hidden_size`
/// (a multiple of 256): one 16-row WMMA tile of per-32 int8 activations
/// plus their scales and exact 16-value sums.
[[nodiscard]] std::size_t DFlashQ2KWmmaScratchBytes(
    std::uint32_t hidden_size) noexcept;

/// int8 WMMA form of LaunchDFlashQ2KHeadGemv (same shapes and standard
/// Q2_K layout): the FP32 activations are first quantized per 32 values
/// into `scratch` (sized by DFlashQ2KWmmaScratchBytes), then each 2-bit
/// code times its 4-bit group scale (at most 45) is the WMMA operand
/// against the int8 activations; the affine minimum term keeps exact
/// activation sums. Logits differ from the FP32 form by that activation
/// rounding only, which is fine for a ranking-only draft head.
void LaunchDFlashQ2KHeadGemvWmma(const void* q2k_head, const float* hidden,
                                 float* logits, std::uint32_t rows,
                                 std::uint32_t vocab_size,
                                 std::uint32_t hidden_size, void* scratch,
                                 std::size_t scratch_bytes, hipStream_t stream);

[[nodiscard]] std::size_t DFlashSelectorScratchElements(
    std::uint32_t vocab_size) noexcept;

void LaunchDFlashSelectorStep(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    const std::uint32_t* predecessor_token, std::uint32_t* output_token,
    float* output_confidence, float* partial_scores, std::uint32_t* partial_ids,
    float temperature, const float* sample_uniform,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::uint32_t vocab_size, std::uint32_t selector_rank,
    std::uint32_t selector_top_k, hipStream_t stream);

struct DFlashSelectorSequence {
  std::uint32_t count;
  float temperature;
  /// Positive: sampled sequences draw from the capped corrected scores
  /// cap * tanh(score / cap) (the drafter's after-correction softcap). Greedy
  /// sequences ignore it: the cap is monotone and could only merge scores
  /// that round to the same value at saturation.
  float softcap{0.0F};
  // Greedy Qwen4 opt-in. Report confidence after the selector correction.
  bool path_share{false};
  const std::uint32_t* seen84{nullptr};
  float bias84{0.F};
};

// Proposal rows are contiguous by sequence. Each token sequence includes its
// anchor before the proposal slots; all other buffers contain proposals only.
// Partial buffers need DFlashSelectorScratchElements(vocab_size) per proposal.
// Requested candidates include one-hot probabilities for greedy sequences.
// head_rows != 0: `logits` holds rows [0, head_rows) and `tail_logits` holds
// rows [tail_start, vocab_size), each slot-major; candidates keep their
// vocabulary ids. `table_rows != 0` (trimmed mode only): `table_logits` holds
// table_rows gathered rows per slot whose vocabulary ids are `table_ids`
// (an id below zero masks the slot); used by the opt-in per-request
// rare-token table.
// `partial_max` / `partial_sumexp` (optional, both or neither): one float per
// (proposal row, partial block) receiving the row's chunk log-sum-exp while the
// block scans it. With them, the confidence output becomes the slot's top-1
// softmax probability over the whole scanned vocabulary, greedy or sampled (it
// does not depend on the draw); without them it is 1.0 for greedy and the share
// of the drawn candidate for sampled. Allocate
// DFlashSelectorPartialBlocks(vocab_size, head_rows, tail_start) floats per
// proposal row.
void LaunchDFlashSelectorBatch(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    std::uint32_t* tokens, float* confidences, float* partial_scores,
    std::uint32_t* partial_ids, const float* uniforms,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::span<const DFlashSelectorSequence> sequences, std::uint32_t vocab_size,
    std::uint32_t selector_rank, std::uint32_t selector_top_k,
    hipStream_t stream, std::uint32_t head_rows = 0U,
    const float* tail_logits = nullptr, std::uint32_t tail_start = 0U,
    float* partial_max = nullptr, float* partial_sumexp = nullptr,
    const float* table_logits = nullptr,
    const std::int32_t* table_ids = nullptr, std::uint32_t table_rows = 0U);

/// Partial blocks one row of the split selector below scans, and the
/// partial count its merged layout strides by: the split scan uses more,
/// smaller blocks per row than LaunchDFlashSelectorBatch, so the caller
/// can size the partial and log-sum-exp scratch before launching it.
[[nodiscard]] std::uint32_t DFlashSelectorMergedPartialBlocks(
    std::uint32_t vocab_size, std::uint32_t head_rows, std::uint32_t tail_start,
    std::uint32_t table_rows) noexcept;

/// Split form of LaunchDFlashSelectorBatch (selector_top_k up to 16;
/// wider selectors keep the unsplit launch) with the same inputs, outputs
/// and arithmetic: the vocabulary scan writes more, smaller partial top-k
/// blocks per row, one workgroup per row then merges every row's partial
/// lists in parallel, and a 256-thread finalize workgroup per sequence
/// only scores the merged selector_top_k candidates step by step. The
/// merged lists, tokens and candidate ids are bit-identical to
/// LaunchDFlashSelectorBatch, and so are confidences, except that a
/// whole-vocabulary (partial_max) confidence sums its log-sum-exp over
/// the smaller scan chunks; callers that need that exact grouping keep
/// the unsplit launch. The partial scratch needs
/// DFlashSelectorMergedPartialBlocks(...) * selector_top_k entries per
/// proposal row instead of the unsplit count.
void LaunchDFlashSelectorBatchMerged(
    const float* logits, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    std::uint32_t* tokens, float* confidences, float* partial_scores,
    std::uint32_t* partial_ids, const float* uniforms,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::span<const DFlashSelectorSequence> sequences, std::uint32_t vocab_size,
    std::uint32_t selector_rank, std::uint32_t selector_top_k,
    hipStream_t stream, std::uint32_t head_rows = 0U,
    const float* tail_logits = nullptr, std::uint32_t tail_start = 0U,
    float* partial_max = nullptr, float* partial_sumexp = nullptr,
    const float* table_logits = nullptr,
    const std::int32_t* table_ids = nullptr, std::uint32_t table_rows = 0U);

/// Shortlist form of LaunchDFlashSelectorBatch over a full (untrimmed)
/// vocabulary: `approx_logits` (slot-major, `vocab_size` per proposal row)
/// comes from a cheaper draft-only head copy. The usual per-chunk top-k
/// partials are taken over the approximate logits, every shortlisted row is
/// then rescored exactly against the Q8_0 head (`exact_head_q8_0`, rows of
/// `hidden_size` elements dotted with `logit_hidden` proposal rows), and the
/// unchanged finalize kernel forms candidates, probabilities and the token
/// from those exact scores. So candidate probabilities stay a distribution
/// of the real drafter head restricted to its shortlisted top-k, and only
/// which rows reach the top-k can differ from the full-head route.
/// `partial_max` / `partial_sumexp` keep their meaning but accumulate the
/// log-sum-exp of the approximate logits (greedy confidence only). A
/// measured variant that swapped each shortlisted term for its exact
/// value during the rescore narrowed the width policy's proposals and
/// lost end-to-end speed at 14K/29K, so the confidence stays the
/// self-consistent softmax-max of the ranking distribution.
/// `shortlist_cap` (0 = off, else a multiple of `selector_top_k` up to
/// 256): the per-chunk partials are first merged to the cap best
/// approximate rows per proposal row, and only those are rescored and
/// finalized - the 2-bit head's capped route (the executor passes 64
/// unless SUPERROC_DFLASH_SHORTLIST_CAP says otherwise). The
/// log-sum-exp confidences still cover every chunk. Drafting stays
/// lossless either way; only which rows can reach the candidate top-k
/// changes.
/// `radix_scratch` (optional): when the route is capped
/// and at least DFlashSelectorRadixScratchBytes(total proposal rows)
/// bytes are provided, the cap is formed by radix select over the
/// approximate logits (the exact global top-cap per row, streamed
/// histogram passes over the float bits) instead of the per-chunk
/// partial scan plus merge. The log-sum-exp then groups by the radix
/// scan's wider chunks, so greedy confidences round in a different
/// order than the partial scan's; tokens and candidate sets match the
/// full selector whenever the shortlist cap holds them, as before.
[[nodiscard]] std::size_t DFlashSelectorRadixScratchBytes(
    std::uint32_t rows) noexcept;

void LaunchDFlashSelectorShortlistBatch(
    const float* approx_logits, const void* exact_head_q8_0,
    const float* logit_hidden, const float* projected_hidden,
    const void* predecessor_codebook_bf16, const void* successor_codebook_bf16,
    std::uint32_t* tokens, float* confidences, float* partial_scores,
    std::uint32_t* partial_ids, const float* uniforms,
    std::uint32_t* candidate_ids, float* candidate_probabilities,
    std::span<const DFlashSelectorSequence> sequences, std::uint32_t vocab_size,
    std::uint32_t hidden_size, std::uint32_t selector_rank,
    std::uint32_t selector_top_k, hipStream_t stream,
    float* partial_max = nullptr, float* partial_sumexp = nullptr,
    std::uint32_t shortlist_cap = 0U, void* radix_scratch = nullptr,
    std::size_t radix_scratch_bytes = 0U);

/// Device-position forms of the block's position-dependent kernels: the
/// block position is read from `d_start_pos` / `d_current_pos` on the
/// device, so a captured proposal graph could replay at every position
/// (the DSpark graph's vary-struct pattern). They are exact stand-ins
/// for the host-position routes (inkling2_dflash_graph_test). No caller
/// uses them yet: a measured whole-proposal graph on this drafter was
/// neutral at full window and slower below it (window-maximum LDS), so
/// the executor launches directly; these stay for a future fused route.
/// The QK form reproduces the in-place, cache-free use of
/// LaunchBatchedFusedQKNormRoPEKvWrite (per-head RMSNorm, then RoPE at
/// `*d_start_pos + row`, plain positions); it requires head_dim <= 256,
/// like that kernel's shared row.
void LaunchDFlashQKNormRoPEDevicePos(
    float* q, float* k, const float* q_weight, const float* k_weight,
    const std::uint32_t* d_start_pos, std::uint32_t rows,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, hipStream_t stream);

/// True when the wave attention route serves every position of this shape
/// (window-bounded attended keys, below the split route's threshold, LDS
/// score row for the full window fits), so the device-position form below
/// can stand in for LaunchDFlashNonCausalAttention in a captured graph.
[[nodiscard]] bool DFlashAttentionDevicePosFits(
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim) noexcept;

/// Wave-route attention with `current_pos == history_length ==
/// *d_current_pos` (the executor's invariant: a block starts exactly at
/// the injected length). The launch reserves the window-maximum score
/// row, so the same launch is valid at every position. Requires
/// DFlashAttentionDevicePosFits for the shape. `causal` selects the
/// causal block mask of the host-position route's wave form.
void LaunchDFlashNonCausalAttentionDevicePos(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    const std::uint32_t* d_current_pos, std::uint32_t block_count,
    std::uint32_t sliding_window, std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, float scale,
    hipStream_t stream, std::uint32_t history_capacity, bool causal = false);

/// Copies one finished proposal into coherent host memory (a mapped
/// host allocation's device alias): tokens [0, count) from tokens + 1,
/// confidences, then candidate ids and probabilities, each segment at
/// its block_size-strided offset in `publish`. Segments whose source is
/// null are left untouched. Lets the host read drafts after one wait
/// instead of queueing device-to-host copies behind the pass.
void LaunchDFlashPublishDrafts(const std::uint32_t* tokens,
                               const float* confidences,
                               const std::uint32_t* candidate_ids,
                               const float* candidate_probabilities,
                               std::uint32_t* publish, std::uint32_t count,
                               std::uint32_t selector_top_k,
                               std::uint32_t block_size, hipStream_t stream);

/// Partial blocks the selector's vocabulary scan launches for one proposal row
/// with the same `head_rows` / `tail_start` trim the batch launch takes
/// (head_rows = 0 scans the whole vocabulary in `logits`). Sizes `partial_max`
/// and `partial_sumexp`.
[[nodiscard]] std::uint32_t DFlashSelectorPartialBlocks(
    std::uint32_t vocab_size, std::uint32_t head_rows,
    std::uint32_t tail_start) noexcept;

}  // namespace superroc::hip::kernels
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_KERNELS_DFLASH_KERNELS_HPP_
