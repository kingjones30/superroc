#ifndef SUPERROC_SERVER_NEMOCHONK_TEXT_RUNNER_HPP_
#define SUPERROC_SERVER_NEMOCHONK_TEXT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/copy_drafts.hpp"
#include "src/cli/serve/reasoning_tags.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/nemochonk/call_names.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/nemochonk/draft_depth.hpp"
#include "src/models/nemochonk/engine.hpp"
#include "src/models/nemochonk/vision/prompt.hpp"

namespace superroc::tokenization {
class QwenTokenizer;
}

namespace superroc::server {

/// Per-request state for the NemoChonk family. Holds the engine session, the
/// position the scheduler believes it is at (cross-checked so a scheduling
/// bug surfaces instead of silently re-running tokens) and the logits the
/// last forward left, which SelectNext samples without executing again.
class NemochonkRunnerState final : public TextRunnerState {
public:
  explicit NemochonkRunnerState(
      std::shared_ptr<models::nemochonk::Session> session)
      : session_(std::move(session)) {}

  [[nodiscard]] models::nemochonk::Session& session() noexcept {
    return *session_;
  }
  [[nodiscard]] const models::nemochonk::Session& session() const noexcept {
    return *session_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  void set_position(std::uint32_t p) noexcept { position_ = p; }

  // How many tokens to draft. Never serialized into a continuation.
  models::nemochonk::DraftDepth policy;

  /// The names that a call of this reply may have. Of the request, so it is
  /// not serialized either.
  models::nemochonk::CallNames calls;

  /// Drafts copied from the conversation, null without them.
  std::unique_ptr<CopyDrafts> copies;

  /// Tokens that were copied and kept, each with the row in front of it. The
  /// prediction block reads them before it drafts again.
  struct Unread {
    std::uint32_t position{0};
    std::vector<std::uint32_t> tokens;
    std::vector<float> rows;
  } unread;

  /// The last long prompt was read in short passes for want of memory.
  bool narrow = false;
  std::optional<std::uint32_t> retained;
  [[nodiscard]] const std::vector<float>& logits() const {
    if (retained && logits_.empty() && !session_->ReadPrior(&logits_)) {
      logits_.clear();
      throw std::runtime_error("missing verified distribution");
    }
    return logits_;
  }
  /// The row with every token's own score. A check pass with the shortlist
  /// head (SUPERROC_NEMO_SHORT_HEAD) lowers the scores far below the best one:
  /// that row is good for this reply, not for a saved conversation or a
  /// request with other settings.
  [[nodiscard]] const std::vector<float>& full_logits() const {
    if (shortlist_) {
      std::string error;
      if (!session_->HeadRow(hidden, &logits_, &error)) {
        logits_.clear();
        throw std::runtime_error("nemochonk head row failed: " + error);
      }
      shortlist_ = false;
    }
    return logits();
  }
  void set_shortlist(bool on) noexcept { shortlist_ = on; }
  std::vector<float>
      hidden;  // Last target head row, absent on snapshot restore.
  void set_logits(std::vector<float> logits) {
    retained.reset();
    shortlist_ = false;
    logits_ = std::move(logits);
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override;

  /// The image tower polls the check between its blocks. The pool clears it
  /// where a request ends, however it ends: the pictures go with it instead of
  /// staying in an idle session. SetPromptContext comes after a new check.
  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
    if (!check)
      session_->SetImages(nullptr);
  }

  /// ContinuationState: the scheduler drops a state it no longer needs. The
  /// session is owned outright, so invalidating it is a reset -- there is
  /// nothing to hand back to a pool.
  void Invalidate() noexcept override;

private:
  std::shared_ptr<models::nemochonk::Session> session_;
  std::uint32_t position_{0};
  mutable std::vector<float> logits_;
  mutable bool shortlist_{false};
};

/// Adapts the NemoChonk family to the serve text-runner contract.
///
/// Serial plan only, no batching: the engine's forward path is prompt-pass or
/// one-token-step. The engine keeps every cache of a sequence in its session
/// (the three residual streams, the sparse-attention key/value rows and the
/// indexer keys, the gated-delta-product convolution history and delta state,
/// and the trailing prediction block's own cache), so the runner exposes the
/// session's position as the executed frontier and never reinterprets engine
/// memory.
///
/// Snapshots ride the engine's host-side session image (the residual
/// streams, the sparse-attention key/value and indexer rows, the delta-rule
/// convolution and delta state, and the position counters) plus the frontier
/// logits the session's last forward left, so a complete-prompt restore is
/// decode-ready without a prefill step. The RAM tier keeps the live
/// continuation of a finished turn (prompt plus the reply's tokens, at the
/// session's own position) and a later request with that exact prefix
/// prefills only the tokens past it. Prompts are rendered with the family's
/// pinned chat template, which writes every control string as its vocabulary
/// id.
class NemochonkTextRunner final : public TextModelRunner {
public:
  /// A non-empty `artifact_fingerprint` (SHA-256 hex of the GGUF) turns on the
  /// disk tier.
  NemochonkTextRunner(
      std::shared_ptr<models::nemochonk::Model> model,
      std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
      std::uint32_t max_context, std::string artifact_fingerprint = {},
      std::uint32_t depth = 0, std::uint32_t draft_limit = 0,
      bool copies = false);
  ~NemochonkTextRunner() override;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;

  /// The tokenizer's vocabulary as constraint pieces: the raw decoded piece
  /// of each token and whether it ends a turn.
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  [[nodiscard]] std::uint32_t VocabularySize() const override;

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override;
  /// The family's controls are single vocabulary entries that the tokenizer's
  /// pre-split rule does not register, so control text is their id, never the
  /// pieces of its spelling. The serve path tokenizes the reasoning tags this
  /// way when it builds a token budget.
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override;
  [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  /// Tool calls render in the pinned template and are parsed after
  /// generation, with no grammar, so nothing here constrains sampling.
  [[nodiscard]] bool UnconstrainedNativeTools() const override { return true; }
  /// The generation prompt ends the assistant opening with the template's own
  /// closing control; the reply is assistant bytes from the first token. A
  /// turn that thinks opens its thought block itself, so no reasoning phase is
  /// ever open in the prompt and the reply's own tags split it.
  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    return "NemoChonk models";
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override;
  [[nodiscard]] MakerModel Maker() const override {
    return MakerModel::kNemoChonk;
  }
  /// The JSON sampler holds the reply from its first token.
  [[nodiscard]] bool FormatHoldsThought() const override { return false; }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return NemoChonkReasoningTags();
  }
  /// A request with pictures needs a loaded projector. Each picture becomes
  /// rows of image tokens with a break after every row and an end token, and
  /// the prepared prompt carries the files and the cache identity.
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override;
  /// Counts the image tokens too, from the headers of the picture files.
  [[nodiscard]] std::optional<std::size_t> CountImagePromptTokens(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;

  /// The family's own output parse: [THINK]..[/THINK] -> reasoning_content
  /// (also when the closing control never comes before eos), [TOOL_CALLS]
  /// name[ARGS]{json} (one or more) -> tool_calls, eos (id 2) ends the turn.
  [[nodiscard]] tokenization::NemoChonkOutput ParseOutput(
      std::span<const TextRunnerToken> tokens) const;

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override;

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override;
  /// One slice of the image tower, when the prompt has reached a picture.
  [[nodiscard]] bool PreparePrefill(TextRunnerState& state,
                                    std::size_t offset) const override;
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  /// Samples the frontier token without advancing, so the scheduler can
  /// publish it before the next forward. The scheduler passes a sampler copy.
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override;
  void Advance(TextRunnerState& state, TextRunnerToken token) const override;

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override;

  /// The snapshot family: the payload is the engine session image at
  /// CheckpointPosition(state) plus the frontier logits, so a restored state
  /// is positioned exactly at the snapshot's tokens and can sample directly.
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override;
  [[nodiscard]] std::optional<std::size_t> SavedConversationBytes(
      std::size_t tokens, const TextRunnerState* state) const override;
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override;
  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override;
  /// A prompt that comes from the cache as a whole gets no prompt step: the
  /// copies learn its tokens here.
  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override;

  /// The disk tier (--cache-disk): the payload is the serialized snapshot
  /// (versioned header, frontier logits, engine session image); it validates
  /// its own layout when restored.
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

  [[nodiscard]] const models::nemochonk::Model& model() const noexcept {
    return *model_;
  }
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }

private:
  /// RenderAndTokenize, with the place of every picture.
  [[nodiscard]] std::vector<TextRunnerToken> Render(
      const ChatRequest& request,
      std::vector<tokenization::NemoChonkImageMarker>* images) const;
  /// Render for a request with pictures; false for a text request. Throws
  /// std::invalid_argument when no projector is loaded.
  [[nodiscard]] bool RenderImages(
      const ChatRequest& request, std::vector<TextRunnerToken>* tokens,
      std::vector<tokenization::NemoChonkImageMarker>* images) const;

  std::shared_ptr<models::nemochonk::Model> model_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::uint32_t max_context_{0};
  std::uint32_t depth_{0};
  std::uint32_t draft_limit_{0};
  bool copies_{false};
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  /// Made at the first call.
  [[nodiscard]] const models::nemochonk::TokensByText& tokens_by_text() const;
  mutable std::once_flag tokens_by_text_once_;
  mutable models::nemochonk::TokensByText tokens_by_text_;
};

/// Casts with a message that names the runner, matching the other runners.
[[nodiscard]] NemochonkRunnerState& RequireNemochonkState(
    TextRunnerState& state);
[[nodiscard]] const NemochonkRunnerState& RequireNemochonkState(
    const TextRunnerState& state);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_NEMOCHONK_TEXT_RUNNER_HPP_
