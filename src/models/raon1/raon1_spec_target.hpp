// raon1_spec_target.hpp — the Raon-1 mini GPU engine as a speculative-decoding
// target (ISpeculativeTargetExecutor), so the DFlash drafter can draft for it
// through SpeculativeVerifier.
//
// The step path runs ForwardToken; Prime / ForwardPromptSuffix and
// ForwardVerificationChunk run the batched prompt pass (the same walk, with
// every position's logits). The target's taps are the 4-stream residual
// entering the drafter's source blocks (2 7 12 17 22), 4 x 2560 values per
// layer and 51200 per row, exactly as the batched pass hidden capture reports
// them. The recurrent state of the 18 delta blocks is saved and restored across
// a verification round; the MLA latent rows past the restored position are
// positional and the causal attention never reads them.

#ifndef SUPERROC_MODELS_RAON1_RAON1_SPEC_TARGET_HPP_
#define SUPERROC_MODELS_RAON1_RAON1_SPEC_TARGET_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/engine.hpp"

namespace superroc::models::raon1 {

class Raon1GpuSpeculativeTarget final
    : public speculative::ISpeculativeTargetExecutor {
public:
  /// Wall time of the two stateful target calls, for the runner's report.
  struct Timings {
    double verify_ms{0.0};
    std::uint64_t verify_calls{0};
    // Rows of the verification chunks (1 + drafted per non-empty round).
    std::uint64_t verify_rows{0};
    double commit_ms{0.0};
    std::uint64_t commit_calls{0};
  };

  /// `model` stays alive through the returned target; `tokenizer` is a
  /// non-owning pointer that must outlive it. The state is allocated for at
  /// most `max_context` positions and reset before the first call.
  [[nodiscard]] static std::unique_ptr<Raon1GpuSpeculativeTarget> Create(
      std::shared_ptr<Model> model, std::uint32_t max_context,
      const tokenization::QwenTokenizer* tokenizer,
      std::string* error_msg = nullptr);
  ~Raon1GpuSpeculativeTarget() override;

  Raon1GpuSpeculativeTarget(const Raon1GpuSpeculativeTarget&) = delete;
  Raon1GpuSpeculativeTarget& operator=(const Raon1GpuSpeculativeTarget&) =
      delete;

  void Reset() noexcept override;
  [[nodiscard]] tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens) override;
  [[nodiscard]] tokenization::TokenId ForwardPromptSuffix(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      bool compute_logits = true) override;
  [[nodiscard]] tokenization::TokenId ForwardToken(
      tokenization::TokenId token_id, std::uint32_t pos,
      bool compute_logits = true) override;
  void SaveState(std::uint32_t valid_context) override;
  void RestoreState() override;
  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids = {},
      std::uint32_t first_row = 0) override;
  [[nodiscard]] std::span<const float> GetPromptHiddenStates()
      const noexcept override;
  [[nodiscard]] std::span<const float> CopyLastHidden() override;
  [[nodiscard]] std::span<const float> CopyLastLogits() override;
  [[nodiscard]] std::span<const float> CopyVerificationLogits(
      std::size_t row) override;
  [[nodiscard]] speculative::VerificationChunkResult ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden,
      bool capture_logits) override;
  void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos) override;
  void FinishVerification() override {}
  [[nodiscard]] std::uint32_t MaxVerificationRows() const noexcept override {
    return 8;
  }
  [[nodiscard]] tokenization::TokenId GetEosTokenId() const noexcept override;
  [[nodiscard]] bool IsStopToken(
      tokenization::TokenId token) const noexcept override;
  [[nodiscard]] std::size_t VocabularySize() const noexcept override;
  [[nodiscard]] std::string_view DecodeToken(
      tokenization::TokenId token_id) const noexcept override;

  [[nodiscard]] const Timings& timings() const noexcept { return timings_; }
  void ResetTimings() noexcept { timings_ = {}; }

private:
  Raon1GpuSpeculativeTarget(std::shared_ptr<Model> model, void* state,
                            std::uint32_t max_context, std::uint32_t vocab_size,
                            const tokenization::QwenTokenizer* tokenizer);

  [[nodiscard]] std::vector<std::int32_t> Narrow(
      std::span<const tokenization::TokenId> tokens) const;
  [[nodiscard]] tokenization::TokenId Argmax(
      std::span<const float> logits) const noexcept;
  void RunPrefill(std::span<const tokenization::TokenId> tokens,
                  std::uint32_t position, std::string_view what);
  void CaptureLastRow();

  std::shared_ptr<Model> model_;
  void* state_{nullptr};
  std::uint32_t max_context_{0};
  std::uint32_t vocab_size_{0};
  std::uint32_t position_{0};
  std::uint32_t saved_position_{0};
  const tokenization::QwenTokenizer* tokenizer_{nullptr};

  // Hidden capture: the engine's tap list and whether the request wants it.
  std::vector<std::uint32_t> capture_layers_;
  bool hidden_capture_{false};
  /// First captured prompt row GetPromptHiddenStates hands back.
  std::uint32_t capture_first_row_{0};

  std::vector<float> last_logits_;
  std::vector<float> last_hidden_;
  std::vector<float> verification_logits_;
  std::uint32_t verification_width_{0};
  Timings timings_;
  mutable std::string piece_;
};

}  // namespace superroc::models::raon1

#endif  // SUPERROC_MODELS_RAON1_RAON1_SPEC_TARGET_HPP_
