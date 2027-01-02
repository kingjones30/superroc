#ifndef SUPERROC_SERVER_HY4_TEXT_RUNNER_HPP_
#define SUPERROC_SERVER_HY4_TEXT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/copy_drafts.hpp"
#include "src/cli/serve/hy4_words.hpp"
#include "src/cli/serve/reasoning_tags.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/speculative/spec_controller.hpp"
#include "src/models/hy4_flash/chat.hpp"
#include "src/models/hy4_flash/engine.hpp"

namespace superroc::models::hy4_flash {
class Hy4Drafter;
}

namespace superroc::tokenization {
class QwenTokenizer;
}

namespace superroc::server {

/// Per-request state for Hy4 Flash: the model session and the logits of its
/// last row, which the next selection samples.
class Hy4RunnerState final : public TextRunnerState {
public:
  explicit Hy4RunnerState(
      std::shared_ptr<models::hy4_flash::Hy4FlashSession> session,
      std::unique_ptr<CopyDrafts> copies = nullptr)
      : session_(std::move(session)), copies_(std::move(copies)) {}

  [[nodiscard]] models::hy4_flash::Hy4FlashSession& session() noexcept {
    return *session_;
  }
  [[nodiscard]] const models::hy4_flash::Hy4FlashSession& session()
      const noexcept {
    return *session_;
  }
  [[nodiscard]] std::vector<float>& logits() noexcept { return logits_; }
  [[nodiscard]] const std::vector<float>& logits() const noexcept {
    return logits_;
  }
  /// The logits of every row of the last decode step.
  [[nodiscard]] std::vector<float>& step_logits() noexcept {
    return step_logits_;
  }
  /// Drafts out of the conversation itself; null when they are off.
  [[nodiscard]] CopyDrafts* copies() const noexcept { return copies_.get(); }
  /// The price controller for the drafter, one per conversation. Null until
  /// the first priced round; -1 means the fixed confidence rule is back.
  [[nodiscard]] speculative::SpecController* spec_ctrl() noexcept {
    return spec_ctrl_.get();
  }
  [[nodiscard]] int& spec_state() noexcept { return spec_state_; }
  void EnsureSpecCtrl(const speculative::SpecConfig& config) {
    if (spec_ctrl_ == nullptr) {
      spec_ctrl_ = std::make_unique<speculative::SpecController>(config);
    }
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override;
  void Invalidate() noexcept override;

private:
  std::shared_ptr<models::hy4_flash::Hy4FlashSession> session_;
  std::vector<float> logits_;
  std::vector<float> step_logits_;
  std::unique_ptr<CopyDrafts> copies_;
  std::unique_ptr<speculative::SpecController> spec_ctrl_;
  int spec_state_{0};
};

/// Adapts Hy4 Flash to the serve text-runner contract: one sequence at a time,
/// live prefix reuse, and prompt snapshots in host memory.
///
/// The model's control words carry an ending of their own
/// ("<think:opensource>"). The prompt is written with their ids, and the reply
/// is published with the plain spellings of Hy4Words, which the reasoning and
/// tool-call readers of the server know.
class Hy4TextRunner final : public TextModelRunner {
public:
  /// `copies`: where a reply repeats its conversation, the tokens that followed
  /// there are drafted and checked in one pass. `drafter` is the DFly2.1
  /// sidecar (--speculative dflash2), `draft_count` how many drafts it may
  /// propose and `min_confidence` the least confidence kept.
  Hy4TextRunner(
      std::shared_ptr<models::hy4_flash::Hy4FlashModel> model,
      std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
      std::string model_name, std::uint32_t max_context, bool copies = false,
      std::shared_ptr<models::hy4_flash::Hy4Drafter> drafter = nullptr,
      std::uint32_t draft_count = 7, float min_confidence = 0.45F);
  ~Hy4TextRunner() override;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  [[nodiscard]] MakerModel Maker() const override {
    return MakerModel::kHy4Flash;
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return NativeCallReasoningTags("<tool_call>");
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override;
  /// The calls (<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>)
  /// are read after generation, as Ling 3's are.
  [[nodiscard]] bool UnconstrainedNativeTools() const override { return true; }
  /// The wire dialect is the Flint one (<tool_call>NAME<arg_key>...), so
  /// partial calls stream their argument text while it is written instead
  /// of arriving in one piece at the end.
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kFlint;
  }
  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    return "Hy4 models";
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override;
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  void Advance(TextRunnerState& state, TextRunnerToken token) const override;
  /// The next token and, where drafts hold, the ones behind it. Every token is
  /// drawn as plain decoding draws it: from the target's logits, in order, with
  /// the request's own generator.
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override;
  [[nodiscard]] bool TakeBack(TextRunnerState& state,
                              std::size_t tokens) const override;
  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override;

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override;
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override;
  [[nodiscard]] std::optional<std::size_t> SavedConversationBytes(
      std::size_t tokens, const TextRunnerState* state) const override;
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override;
  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override;

private:
  [[nodiscard]] bool IsStop(TextRunnerToken token) const;
  [[nodiscard]] std::string Piece(TextRunnerToken token) const;

  std::shared_ptr<models::hy4_flash::Hy4FlashModel> model_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::string model_name_;
  std::uint32_t max_context_{0};
  bool copies_{false};
  std::shared_ptr<models::hy4_flash::Hy4Drafter> drafter_;
  std::uint32_t draft_count_{7};
  float min_confidence_{0.45F};
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_HY4_TEXT_RUNNER_HPP_
