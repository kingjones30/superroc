#ifndef SUPERROC_SERVER_LING3_TEXT_RUNNER_HPP_
#define SUPERROC_SERVER_LING3_TEXT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "src/cli/serve/reasoning_tags.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/ling3/chat_template.hpp"
#include "src/models/ling3/engine.hpp"
#include "src/models/ling3/vision_prompt.hpp"

namespace superroc::models::ling3::vision {
class VisionTower;
}

namespace superroc::server {

/// Per-request state for Ling-3.0-flash. Holds only the model session plus the
/// position the scheduler believes it is at, which the runner cross-checks so a
/// scheduling bug surfaces instead of silently re-running tokens.
class Ling3RunnerState final : public TextRunnerState {
public:
  explicit Ling3RunnerState(std::shared_ptr<models::ling3::Session> session)
      : session_(std::move(session)) {}

  [[nodiscard]] models::ling3::Session& session() noexcept { return *session_; }
  [[nodiscard]] const models::ling3::Session& session() const noexcept {
    return *session_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  void set_position(std::uint32_t p) noexcept { position_ = p; }

  /// Set when a reused prefix arrived WITHOUT coherent MTP head state (the
  /// head was never primed for it, or the state does not line up with the
  /// prefix). While set, DecodeStep takes the plain one-token path -- an
  /// incoherent head is never drafted on. Cleared by a fresh prefill from
  /// offset 0 and by the next reuse that is coherent.
  [[nodiscard]] bool mtp_draft_latched() const noexcept {
    return mtp_draft_latched_;
  }
  void set_mtp_draft_latched(bool value) noexcept {
    mtp_draft_latched_ = value;
  }

  void SetVision(
      std::shared_ptr<const models::ling3::vision::PreparedPrompt> prompt) {
    vision_ = std::move(prompt);
  }
  [[nodiscard]] const models::ling3::vision::PreparedPrompt* Vision()
      const noexcept {
    return vision_.get();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override;

  /// ContinuationState: the scheduler drops a state it no longer needs. The
  /// Ling session is owned outright, so invalidating it is a reset -- there is
  /// nothing to hand back to a pool.
  void Invalidate() noexcept override;

private:
  std::shared_ptr<models::ling3::Session> session_;
  std::uint32_t position_{0};
  bool mtp_draft_latched_{false};
  std::shared_ptr<const models::ling3::vision::PreparedPrompt> vision_;
};

/// Adapts Ling-3.0-flash to the serve text-runner contract.
///
/// Serial plan only, no batching. Snapshots ride the session's host-side
/// save / restore (KDA conv/SSM state, MLA latent rows, token history, last
/// logits), so the scheduler can keep an immutable prompt-end snapshot and
/// serve a repeated or shorter-continuation request from it.
class Ling3TextRunner final : public TextModelRunner {
public:
  /// A non-empty `artifact_fingerprint` (SHA-256 hex of the GGUF) turns on the
  /// disk tier; with a vision tower its sidecar's fingerprint is required too.
  explicit Ling3TextRunner(
      std::shared_ptr<models::ling3::Model> model, std::uint32_t max_context,
      std::string artifact_fingerprint = {},
      std::shared_ptr<models::ling3::vision::VisionTower> vision = {},
      std::string vision_fingerprint = {});
  ~Ling3TextRunner() override;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;

  /// The Ling tokenizer's full vocabulary as constraint pieces: the raw
  /// decoded piece of each token and whether it ends a turn, so
  /// response_format and schema-constrained tool calls can decode under a
  /// grammar.
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  [[nodiscard]] MakerModel Maker() const override { return MakerModel::kLing3; }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return NativeCallReasoningTags(models::ling3::chat::markers::kToolCallOpen);
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override;

  /// Ling3: without a response_format, GLM-style <arg_key>/<arg_value> calls
  /// from the Bailing-V3 template are parsed after generation.
  [[nodiscard]] bool UnconstrainedNativeTools() const override { return true; }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  /// Thinking on renders a generation prompt that opens <think>, so the reply
  /// starts inside reasoning; off closes the block in the prompt and keeps the
  /// base runner's auto state.
  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    return "Ling 3 models";
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override;
  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override;

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  void Advance(TextRunnerState& state, TextRunnerToken token) const override;

  /// The speculative step. The default implementation in
  /// TextModelRunner is the one-token SelectNext/Advance loop; this override
  /// replaces it with Session::EvaluateSpeculative, which drafts with the MTP
  /// head, verifies the whole block in ONE batched ForwardBatch, and can
  /// therefore return several `selections` at once -- plus the
  /// draft_tokens / draft_accepted_tokens the scheduler reports.
  ///
  /// Every returned selection is a token the model itself chose or confirmed,
  /// so the emitted text is byte-identical to the non-speculative path at
  /// temperature 0.
  ///
  /// Falls back to the default one-token behaviour whenever speculation is off,
  /// cannot run, or the remaining budget cannot hold a whole block -- so the
  /// tail of a request decodes normally.
  /// Samples the first token without advancing, so the
  /// scheduler can publish it before the next forward. The scheduler passes a
  /// sampler copy; DecodeStep must reproduce this token first (it checks).
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override;

  /// With SUPERROC_LING3_MTP_CACHE=1 the reuse path hands back a live
  /// continuation of this Session, and the MTP head's latent cache, window
  /// flags and pending hidden are already at the prefix's position. Verify
  /// that here; if the head state did not travel with the prefix, latch
  /// drafting off for this request instead of drafting on stale rows.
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

  /// The disk tier (--cache-disk): the payload is the RAM snapshot's session
  /// image, byte for byte; it validates its own layout when restored. A
  /// sequence restored from disk does not draft: the MTP head is not in it.
  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override;
  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override;
  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override;
  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override;

  [[nodiscard]] const models::ling3::Model& model() const noexcept {
    return *model_;
  }

private:
  std::shared_ptr<models::ling3::Model> model_;
  std::uint32_t max_context_{0};
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  std::shared_ptr<models::ling3::vision::VisionTower> vision_;
};

/// Casts with a message that names the runner, matching the other runners.
[[nodiscard]] Ling3RunnerState& RequireLing3State(TextRunnerState& state);
[[nodiscard]] const Ling3RunnerState& RequireLing3State(
    const TextRunnerState& state);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_LING3_TEXT_RUNNER_HPP_
