#ifndef SUPERROC_SERVER_RAON1_TEXT_RUNNER_HPP_
#define SUPERROC_SERVER_RAON1_TEXT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/reasoning_tags.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/raon1/engine.hpp"

namespace superroc::tokenization {
class QwenTokenizer;
}

namespace superroc::server {

/// Per-request state for Raon-1 mini. Holds only the model session plus the
/// position the scheduler believes it is at, which the runner cross-checks so a
/// scheduling bug surfaces instead of silently re-running tokens.
class Raon1RunnerState final : public TextRunnerState {
public:
  explicit Raon1RunnerState(std::shared_ptr<models::raon1::Session> session)
      : session_(std::move(session)) {}

  [[nodiscard]] models::raon1::Session& session() noexcept { return *session_; }
  [[nodiscard]] const models::raon1::Session& session() const noexcept {
    return *session_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  void set_position(std::uint32_t p) noexcept { position_ = p; }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override;

  /// ContinuationState: the scheduler drops a state it no longer needs. The
  /// raon1 session is owned outright, so invalidating it is a reset -- there is
  /// nothing to hand back to a pool.
  void Invalidate() noexcept override;

private:
  std::shared_ptr<models::raon1::Session> session_;
  std::uint32_t position_{0};
};

/// Adapts Raon-1 mini to the serve text-runner contract.
///
/// Serial plan only, no batching: the engine's decode step is token-sequential.
/// Snapshots ride the engine's own host-side state save / restore (RDA conv
/// history and delta S, the MLA latent rows, the held tokens and the last
/// row's logits), so the scheduler keeps an immutable snapshot at the end of
/// the prompt and a later request restores it and prefills only the new
/// tokens. Prefix reuse rides the scheduler's live-continuation lease as well:
/// a finished turn keeps its session (and therefore its RDA state and MLA
/// latent rows), and the next turn restores that shared prefix instead of
/// re-prefilling it.
///
/// DFlash (superroc_raon1_spec_target) is not wired into serve yet: this runner
/// advertises no multi-token decode.
class Raon1TextRunner final : public TextModelRunner {
public:
  /// A non-empty `artifact_fingerprint` (SHA-256 hex of the GGUF) turns on the
  /// disk tier.
  Raon1TextRunner(std::shared_ptr<models::raon1::Model> model,
                  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
                  std::uint32_t max_context,
                  std::string artifact_fingerprint = {});
  ~Raon1TextRunner() override;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;

  /// The Qwen tokenizer's full vocabulary as constraint pieces: the raw
  /// decoded piece of each token and whether it ends a turn, so
  /// response_format and schema-constrained tool calls can decode under a
  /// grammar.
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  [[nodiscard]] MakerModel Maker() const override { return MakerModel::kRaon1; }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return NativeCallReasoningTags("<tool_call>");
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override;

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override;
  [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  /// Without a response_format: like Ling-3.0, its native
  /// tool calls (the template's Qwen-family `<tool_call><function=...>`
  /// framing) are parsed after generation.
  [[nodiscard]] bool UnconstrainedNativeTools() const override { return true; }
  /// The template's call syntax is the Qwen native one, so the
  /// post-generation parser reads the Qwen opener, not Ling's GLM spelling.
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  /// The stable snapshot boundary: the common prefix with the prompt an
  /// appended empty user message would produce, rounded down to a multiple
  /// of the engine's prefill chunk. A follow-up that rewrites the assistant
  /// framing (for example by dropping the reasoning) diverges after that
  /// boundary, while a restored state continues with exactly a cold run's
  /// chunk sequence. Prompts under one chunk report no boundary (zero), so
  /// only the complete prompt is snapshotted.
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;

  /// The rendered generation prompt opens ` thinking` when thinking is on, so
  /// the reply streams as reasoning until the model closes the block. This
  /// mirrors what the template actually wrote instead of sniffing the output.
  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    return "Raon 1 models";
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest&) const override;

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override;

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  /// Samples the first token without advancing, so the scheduler can publish
  /// it before the next forward. The scheduler passes a sampler copy.
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  void Advance(TextRunnerState& state, TextRunnerToken token) const override;

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override;

  /// The snapshot family: the payload is the engine's host-side snapshot at
  /// CheckpointPosition(state) (RDA state, MLA rows, tokens, logits), so a
  /// restored state is positioned exactly at the snapshot's tokens.
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override;
  [[nodiscard]] std::optional<std::size_t> SavedConversationBytes(
      std::size_t tokens, const TextRunnerState* state) const override;
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override;
  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override;

  /// The disk tier (--cache-disk): the payload is the RAM snapshot's engine
  /// image, byte for byte; it validates its own layout when restored.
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

  [[nodiscard]] const models::raon1::Model& model() const noexcept {
    return *model_;
  }

private:
  std::shared_ptr<models::raon1::Model> model_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::uint32_t max_context_{0};
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

/// Casts with a message that names the runner, matching the other runners.
[[nodiscard]] Raon1RunnerState& RequireRaon1State(TextRunnerState& state);
[[nodiscard]] const Raon1RunnerState& RequireRaon1State(
    const TextRunnerState& state);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_RAON1_TEXT_RUNNER_HPP_
