// Flint decode step: one-token forward over GQA + sigmoid MoE + ungated shexp.
#ifndef SUPERROC_MODELS_FLINT_HIP_FLINT_DECODE_HPP_
#define SUPERROC_MODELS_FLINT_HIP_FLINT_DECODE_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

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

/// Flint: one decode step. Throws before any kernel if an index is illegal.
/// Graph-capture-safe when split-K attention is on: the caller stages
/// {token_id, pos} in the decode scratch first and every position read in
/// the step comes from that device buffer.
void ExecuteFlintDecodeStep(QwenGpuArena& arena,
                            const models::QwenModelWeights& weights,
                            tokenization::TokenId token_id, std::uint32_t pos,
                            bool compute_logits,
                            models::qwen::vision::DeviceInput* image_input);

/// Flint: build the F16 router side copy in the arena (d_flint_router_f16)
/// from the F32 ffn_gate_inp weights, on the arena stream, before any step
/// or graph capture. No-op unless the config is flint, every MoE layer's
/// router is F32, and SUPERROC_FLINT_ROUTER_F16 is not "0".
void PrepareFlintRouterF16(QwenGpuArena& arena,
                           const models::QwenModelWeights& weights);

/// One session's next token in a cross-session rows pass.
struct FlintDecodeRow {
  QwenGpuArena* arena = nullptr;
  tokenization::TokenId token = 0;
  std::uint32_t pos = 0;
};

/// Flint (SUPERROC_FLINT_BATCH_SESSIONS=1): K independent sessions' next
/// tokens as ONE rows pass. Row r runs against sessions[r].arena's own KV
/// planes at its own position, every stage through the same per-token
/// arithmetic as ExecuteFlintDecodeStep: the stateless projections (q/k/v/o,
/// dense up+down, LM head) run once for all K rows through the exact same
/// rows forms ForwardFlintVerificationRows already uses, and every stage that
/// mutates per-session state (qkrope + KV write, split-K attention, norm /
/// add, shared expert, router, routed experts, argmax) runs per row in row
/// order. The unpadded logits of row r are written to logits_staging[r *
/// vocab_size]; each row's logits are then copied into that session's own
/// decode scratch and its argmax into .sampled_token, so a rows step leaves
/// every session exactly as a serial step would. Returns each row's greedy
/// argmax. Throws before any kernel if a row is illegal.
[[nodiscard]] std::vector<tokenization::TokenId> ExecuteFlintDecodeRowsMulti(
    QwenGpuArena& scratch_arena, const models::QwenModelWeights& weights,
    std::span<const FlintDecodeRow> rows, float* logits_staging);

/// The output head of that pass and its argmaxes. ExecuteFlintDecodeRowsMulti
/// runs it, unless the arena defers the head: the rows' head inputs then stand
/// in `normed` and nothing is returned.
[[nodiscard]] std::vector<tokenization::TokenId> FinishFlintDecodeRows(
    QwenGpuArena& arena, const models::QwenModelWeights& weights,
    std::span<const FlintDecodeRow> rows, float* logits_staging);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_FLINT_HIP_FLINT_DECODE_HPP_
