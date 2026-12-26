// Inkling 2 Loop decode step: one token through every cache slot of the
// re-entered core, each slot with its own KV and convolution state.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_DECODE_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_DECODE_HPP_

#include <cstdint>
#include <memory>
#include <span>

#include "src/core/hip/split_head.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::models {
struct QwenModelWeights;
namespace qwen::vision {
class DeviceInput;
}
}  // namespace superroc::models

namespace superroc::hip {

class QwenGpuArena;

/// Inkling 2: one decode step. Throws before any kernel if an index is
/// illegal. Does not enter HIP graph capture.
/// `step_row` is one image row already on the device (`hidden` floats), or
/// null. Null is the token lookup plus `token_embd_norm`. A row is copied
/// into the hidden state and the norm is skipped: llama.cpp applies
/// `tok_norm` only when `ubatch.token` is set.
void ExecuteInkling2DecodeStep(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               tokenization::TokenId token_id,
                               std::uint32_t pos, bool compute_logits,
                               models::qwen::vision::DeviceInput* image_input,
                               const float* step_row = nullptr);

/// Rows 1..8 through the exact one-token decode arithmetic, for the
/// speculative verifier. Row r embeds tokens[r] at pos0 + r, then every walk
/// visit runs the rows in order (each visit reads its own walk state, the KV
/// rows before its position and the conv state left by the previous row);
/// each row's conv history lands in
/// row_conv_out[r * LoopSlotCount * ConvStateFloats + slot * ConvStateFloats]
/// and its unpadded logits in logits_out[r * vocab_unpadded]. tap_host_out
/// (or null) is the prompt pass's [rows][taps][hidden] host tap buffer.
/// Profile/dump hooks stay off. Throws before any kernel on an illegal shape.
void ExecuteInkling2DecodeRows(QwenGpuArena& arena,
                               const models::QwenModelWeights& weights,
                               const tokenization::TokenId* tokens,
                               std::uint32_t rows, std::uint32_t pos0,
                               float* logits_out, float* row_conv_out,
                               float* tap_host_out_or_null = nullptr);

/// One session's next token for a cross-session batch: row r runs `token` at
/// `pos` against `arena`'s own KV / conv state (not pos0 + r of one arena).
struct Inkling2DecodeRow {
  QwenGpuArena* arena = nullptr;
  tokenization::TokenId token = 0;
  std::uint32_t pos = 0;
};

/// K (1..8) independent sessions' next tokens as ONE rows pass. Row r runs
/// against sessions[r].arena's KV / conv state at sessions[r].pos, all through
/// the same per-visit arithmetic as ExecuteInkling2DecodeRows (which is the
/// K-row, one-arena special case). The unpadded logits of row r land in
/// logits_staging[r * vocab_unpadded]; each row's softcapped logits are then
/// copied into that session's own arena->GetInkling2Scratch().logits and its
/// argmax into .sampled. For K >= 2 the rows conv and fused DattnV2 attention
/// families (SUPERROC_INK_ROWS_MULTI bits 32 and 64) must be on. Throws before
/// any kernel on an illegal shape or a session without the loop caches.
/// With `head_rows` the output head is left to the caller, who gets its input
/// rows [K][hidden]; LandInkling2DecodeRows does the rest for whole logits.
void ExecuteInkling2DecodeRowsMulti(QwenGpuArena& coordinator,
                                    const models::QwenModelWeights& weights,
                                    std::span<const Inkling2DecodeRow> sessions,
                                    float* logits_staging,
                                    float* taps = nullptr,
                                    const float** head_rows = nullptr);

/// Copies row r of the whole logits in `logits_staging` to session r and picks
/// its token there.
void LandInkling2DecodeRows(QwenGpuArena& coordinator,
                            const models::QwenModelWeights& weights,
                            std::span<const Inkling2DecodeRow> sessions,
                            const float* logits_staging);

/// The rows of this family's output head, its cap included, for the two-stage
/// head (src/core/hip/split_head.hpp). Null for a head without row code.
[[nodiscard]] std::unique_ptr<split_head::Rows> Inkling2SplitHeadRows(
    const void* weights, core::GgmlType type, std::size_t rows,
    std::size_t width, float cap);

/// Zeroes the SUPERROC_INK_DUMP accumulators: call once per prompt, before its
/// first token, when the sums are being recorded.
void ResetInkling2Dump(QwenGpuArena& arena);

/// Test-only per-slot hidden trace (Q3 slot profile). When non-null, both
/// ExecuteInkling2DecodeStep (cur after the FFN residual) and
/// Inkling2PromptPass (the last row of d_hidden after the FFN residual) copy
/// one hidden row per walk entry into dst[slot][hidden]; entries repeat
/// across passes, so the last write wins. Null (the default) disables the
/// copies. The buffer is device memory, slots*hidden floats, owned by the
/// caller; the setter never synchronizes.
void SetInkling2SlotTrace(float* dst_or_null);
float* GetInkling2SlotTrace();

/// Q4 per-op dump: stages captured at one walk slot, in walk order. The Q4
/// test owns the names and expected counts; both walks capture the same
/// stage ids (0 mix_in0, 1 mix_in1, 2 mix_in2, 3 norm_in0, 4 norm_in1,
/// 5 norm_in2, 6 q, 7 k, 8 v, 9 rel, 10 conv_k, 11 conv_v, 12 clip_q,
/// 13 clip_k, 14 norm_v, 15 clip_rel, 16 attn_pre_gate, 17 gate, 18 attn_gated,
/// 19 proj_pre_conv, 20 proj_post_conv, 21 ffn_mix, 22 ffn_norm, 23 ids,
/// 24 weights, 25 expert_out, 26 expert_post_conv, 27 residual, 28 ctrl_attn,
/// 29 ctrl_ffn; the control stages only fire on loop passes).
inline constexpr int kInkling2OpDumpStages = 30;

/// Q4 per-op dump sink: device buffer of stages*stage_dim floats owned by the
/// caller. When the base is non-null, both ExecuteInkling2DecodeStep (the
/// token's vectors) and Inkling2PromptPass (row `row` of each batched
/// buffer) copy every stage into base[stage][stage_dim] whenever the walk
/// reaches `slot`.
struct Inkling2OpDumpSink {
  float* base = nullptr;
  std::uint32_t slot = 0;
  std::uint32_t stage_dim = 0;
  std::uint32_t row = 0;
};
void SetInkling2OpDumpSink(const Inkling2OpDumpSink* sink_or_null);
Inkling2OpDumpSink GetInkling2OpDumpSink();

/// Q4 op-group profiler: groups of one Inkling2PromptPass, in the order the
/// Q4 test prints them. Spans never nest; the host sums hipEvent elapsed
/// time per group after the pass.
enum Inkling2ProfileGroup : std::uint8_t {
  kInkling2ProfileProj = 0,
  kInkling2ProfileAttn,
  kInkling2ProfileConv,
  kInkling2ProfileNormsMix,
  kInkling2ProfileRouter,
  kInkling2ProfileExperts,
  kInkling2ProfileControl,
  kInkling2ProfileHead,
  kInkling2ProfileGroups,
};
struct Inkling2ProfileSink {
  hipEvent_t* start = nullptr;
  hipEvent_t* stop = nullptr;
  std::uint8_t* group = nullptr;
  int capacity = 0;
};
void SetInkling2ProfileSink(const Inkling2ProfileSink* sink_or_null);
/// Starts one span; returns its token, or -1 when profiling is off or full.
/// Every Begin must be closed by End with the same token (spans never nest).
int Inkling2ProfileBegin(hipStream_t stream);
void Inkling2ProfileEnd(int token, int group, hipStream_t stream);
/// Spans recorded since the sink was armed.
int Inkling2ProfileSpanCount();

/// Q4 profile result: summed hipEvent milliseconds per group, the whole-pass
/// total, and the span count.
struct Inkling2PromptProfile {
  double groups[kInkling2ProfileGroups]{};
  double total_ms = 0.0;
  int spans = 0;
};

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_DECODE_HPP_
