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

void LaunchDFlashNonCausalAttention(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* split_scratch = nullptr,
    std::size_t split_scratch_elements = 0);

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
// block scans it. With them, a greedy sequence's confidence output becomes the
// slot's top-1 softmax probability over the whole scanned vocabulary
// (SUPERROC_DFLASH_P_MIN in the draft backend); without them confidence stays
// 1.0 for greedy, exactly as before. Allocate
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
