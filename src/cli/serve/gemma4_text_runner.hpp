#ifndef SUPERROC_SERVER_GEMMA4_TEXT_RUNNER_HPP_
#define SUPERROC_SERVER_GEMMA4_TEXT_RUNNER_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/copy_drafts.hpp"
#include "src/cli/serve/gemma4_draft_auto.hpp"
#include "src/cli/serve/gemma4_draft_context.hpp"
#include "src/cli/serve/gemma_thought_form.hpp"
#include "src/cli/serve/reasoning_tags.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/gemma4/hip/gemma4_engine.hpp"
#include "src/models/gemma4/hip/gemma4_mtp.hpp"

namespace superroc::tokenization {
class QwenTokenizer;
}

namespace superroc::hip {
class QwenDFlashGpuDraftBackend;
}

namespace superroc::server {

/// Stability identity for a retained gemma4 continuation. The snapshot bytes
/// are the engine's CONTRACT state (ring rows and V-hat plane rows, F16 as
/// stored), so this covers the model family, the tokenizer, the template and
/// the state layout.
inline constexpr std::string_view kGemma4StateAbi = "gemma4-gemma4-session-v1";

/// Per-request state for Gemma 4. The engine owns the single session state
/// (K/V rings on sliding blocks, V-hat planes on full blocks are built into
/// the Engine, like the raon1 engine), so the state holds the engine plus the
/// logits buffer and the position the scheduler believes it is at, which the
/// runner cross-checks so a scheduling bug surfaces instead of silently
/// re-running tokens. With a drafter the state also holds the drafted
/// decode cycle's per-row logits and the pending frontier: the sampled but
/// not yet published token after the cycle's last committed row (the next
/// cycle's row 0), like the Qwen sessions' frontier token.
class Gemma4RunnerState final : public TextRunnerState {
public:
  Gemma4RunnerState(std::shared_ptr<models::gemma4::gpu::Engine> engine,
                    std::vector<float> logits, std::vector<float> verify_logits,
                    std::unique_ptr<CopyDrafts> copies = nullptr)
      : engine_(std::move(engine)),
        logits_(std::move(logits)),
        verify_logits_(std::move(verify_logits)),
        copies_(std::move(copies)) {}

  [[nodiscard]] models::gemma4::gpu::Engine& engine() noexcept {
    return *engine_;
  }
  [[nodiscard]] const models::gemma4::gpu::Engine& engine() const noexcept {
    return *engine_;
  }
  [[nodiscard]] std::span<float> logits() noexcept { return logits_; }
  [[nodiscard]] std::span<const float> logits() const noexcept {
    return logits_;
  }
  /// The tokens near the best one of the last plain step, when the two-stage
  /// head computed it: `logits` then waits for a reader (Engine::StepLogits).
  [[nodiscard]] sampling::PartialLogitRow& kept() noexcept { return kept_; }
  [[nodiscard]] const sampling::PartialLogitRow& kept() const noexcept {
    return kept_;
  }
  /// False while `logits` belongs to an earlier position: a drafted cycle
  /// leaves its rows with the engine and its next token in `pending`. Whoever
  /// needs the row calls CurrentLogits.
  [[nodiscard]] bool logits_current() const noexcept { return logits_current_; }
  void set_logits_current(bool current) noexcept {
    logits_current_ = current;
    frontier_row_.reset();
  }
  /// The verify row of the last committed token, as long as it is one.
  [[nodiscard]] std::optional<std::uint32_t> frontier_row() const noexcept {
    return frontier_row_;
  }
  void set_frontier_row(std::optional<std::uint32_t> row) noexcept {
    frontier_row_ = row;
  }
  /// Per-row verify logits (Engine::kVerifyRows rows of the vocabulary),
  /// valid only while a drafter is loaded.
  [[nodiscard]] std::span<float> verify_logits() noexcept {
    return verify_logits_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  void set_position(std::uint32_t p) noexcept { position_ = p; }

  /// The drafted cycle's pending frontier: sampled after the last committed
  /// row, published and committed by the next decode step. `chain_row` is
  /// the verify row whose pre-output-norm hidden row drafts from; the rows
  /// survive the cycle's rollback and stay valid until the engine runs a
  /// plain decode step, Generate, a reset or a snapshot restore (the chain
  /// then restarts undrafted).
  struct PendingFrontier {
    bool valid{false};
    TextRunnerToken token{0};
    std::optional<sampling::CapturedTokenLogprobs> logprobs;
    std::uint32_t chain_row{0};
    bool chain_live{false};
  };
  [[nodiscard]] PendingFrontier& pending() noexcept { return pending_; }
  void ClearPending() noexcept { pending_ = PendingFrontier{}; }

  /// The engine position where the running drafted cycle began (rows before
  /// it are published state). Set by every drafted decode step; a stop
  /// sequence that lands inside the published block rolls back to it.
  [[nodiscard]] std::optional<std::uint32_t> cycle_start() const noexcept {
    return cycle_start_;
  }
  void set_cycle_start(std::optional<std::uint32_t> p) noexcept {
    cycle_start_ = p;
  }

  /// A prompt was read, or came whole from the cache, and no decode step ran
  /// since.
  [[nodiscard]] bool reply_begins() const noexcept { return reply_begins_; }
  void set_reply_begins(bool begins) noexcept { reply_begins_ = begins; }
  /// The running reply is sampled and has a seed: nothing but its request may
  /// change how many drafts are checked.
  [[nodiscard]] bool repeatable() const noexcept { return repeatable_; }
  void set_repeatable(bool repeatable) noexcept { repeatable_ = repeatable; }

  /// The AUTO drafter switch (SUPERROC_G4_DRAFT_AUTO=1, both drafters
  /// loaded): every request starts on DFlash2 and switches to MTP for the
  /// rest of the request when the mean accepted tokens per cycle over the
  /// last 8 cycles drops below 2.5. Idle unless both drafters are loaded.
  [[nodiscard]] Gemma4DraftAutoSwitch& draft_auto() noexcept {
    return draft_auto_;
  }
  /// The last committed tokens. The thought form looks at two of them to keep
  /// the line break behind `<|channel>thought`; a row that has to be computed
  /// again needs the last one. 0 = not known.
  [[nodiscard]] TextRunnerToken tail_before() const noexcept {
    return tail_.size() < 2 ? TextRunnerToken{0} : tail_[tail_.size() - 2];
  }
  [[nodiscard]] TextRunnerToken tail_last() const noexcept {
    return tail_.empty() ? TextRunnerToken{0} : tail_.back();
  }
  void Commit(TextRunnerToken token) {
    if (tail_.size() == 2 * kTail) {
      tail_.erase(tail_.begin(), tail_.begin() + kTail);
    }
    tail_.push_back(token);
  }
  void SetTail(std::span<const TextRunnerToken> prompt) {
    const auto from = prompt.size() > kTail ? prompt.size() - kTail : 0;
    tail_.assign(prompt.begin() + static_cast<std::ptrdiff_t>(from),
                 prompt.end());
  }
  /// The last `tokens` tokens are no longer part of the state.
  void DropTail(std::size_t tokens) noexcept {
    tail_.resize(tail_.size() - std::min(tail_.size(), tokens));
  }

  /// Drafts copied out of the conversation; null when they are off. Request
  /// state, not snapshot payload: a restored prompt is read in again.
  [[nodiscard]] CopyDrafts* copies() noexcept { return copies_.get(); }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override;

  /// ContinuationState: the scheduler drops a state it no longer needs. The
  /// engine is owned outright, so invalidating it is a reset -- there is
  /// nothing to hand back to a pool.
  void Invalidate() noexcept override;

  /// A prompt pass of the 31B takes nine seconds: it looks at the check
  /// between its layers.
  void SetCancellationCheck(const CancellationCheck& check) override {
    engine_->SetCancellationCheck(check);
  }

private:
  std::shared_ptr<models::gemma4::gpu::Engine> engine_;
  std::vector<float> logits_;
  std::vector<float> verify_logits_;
  bool logits_current_{true};
  std::optional<std::uint32_t> frontier_row_;
  sampling::PartialLogitRow kept_;
  std::uint32_t position_{0};
  PendingFrontier pending_;
  std::optional<std::uint32_t> cycle_start_;
  Gemma4DraftAutoSwitch draft_auto_;
  bool reply_begins_{false};
  bool repeatable_{false};
  std::unique_ptr<CopyDrafts> copies_;
  static constexpr std::size_t kTail = 256;
  std::vector<TextRunnerToken> tail_;
};

/// Immutable continuation: the engine snapshot at `position` (K/V ring rows
/// of the sliding blocks, V-hat plane rows of the full blocks, in the
/// engine's CONTRACT layout) plus the frontier logits. The rows stay on the
/// device. The pool retains these and restores them into a leased state,
/// which then prefills only the tokens past the snapshot. The logits matter
/// when the snapshot covers the whole prompt: the scheduler marks such a
/// request decode-ready without a prefill step, so the first token samples
/// the restored logits, like the Qwen sessions' frontier logits.
struct Gemma4RunnerSnapshot final : public TextRunnerSnapshot {
  Gemma4RunnerSnapshot(std::shared_ptr<models::gemma4::gpu::Engine> engine,
                       models::gemma4::gpu::StateCopy state,
                       std::uint32_t position,
                       std::vector<float> frontier_logits)
      : engine(std::move(engine)),
        state(std::move(state)),
        position(position),
        logits(std::move(frontier_logits)) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return state.size() + logits.size() * sizeof(float);
  }

  void AppendSharedPieces(std::vector<SharedPiece>& pieces) const override {
    if (state.prefix != nullptr)
      pieces.push_back({state.prefix.get(), state.SharedBytes()});
  }

  std::shared_ptr<models::gemma4::gpu::Engine> engine;
  models::gemma4::gpu::StateCopy state;
  std::uint32_t position{0};
  /// The logits of the row this snapshot ends on. Valid only at the prompt
  /// frontier (the capture there precedes the first decode step); at an
  /// interior position the buffer holds whatever the state last wrote, and
  /// every restore from an interior position prefills to the frontier, which
  /// overwrites it before anything samples it.
  std::vector<float> logits;
};

/// Adapts Gemma 4 to the serve text-runner contract.
///
/// Serial plan only, no batching: the engine's decode step is
/// token-sequential. Snapshots ride the engine's own device-side state
/// save/restore, so the scheduler keeps an immutable snapshot at the end of
/// the prompt and a later request restores it and prefills only the new
/// tokens; prefix reuse rides the scheduler's live-continuation lease the
/// same way.
///
/// One engine serves the whole runner: the weights are uploaded once and the
/// session state is built into the Engine, so the load path forces a single
/// pool state and CreateState fails loudly on a second one.
///
/// Gemma 4 reasoning is the `<|channel>thought ... <channel|>` channel, not
/// the Qwen <think> block; the runner reports the reply's initial phase and
/// the server's gemma4 channel parse splits it (models/gemma4/reasoning.hpp)
/// and the server's gemma4 tool parse lifts the template's
/// `<|tool_call>call:NAME{ARGS}<tool_call|>` blocks into OpenAI tool_calls,
/// so declared tools are offered in the prompt as the template's
/// declarations and answered calls come back structured.
///
/// Like the Ling-3.0 runner this extends TextModelRunner directly: the
/// engine's Prefill and DecodeStep are synchronous, so there is no device
/// probe to poll and a failed HIP call surfaces as a failed work unit.
class Gemma4TextRunner final : public TextModelRunner {
public:
  /// `drafter` is the MTP sidecar (--speculative mtp --mtp-model), null for
  /// plain serving. `max_draft_tokens` is the request's --draft-tokens,
  /// capped to Engine::kVerifyRows - 1 (one verify row is the confirmed
  /// frontier token, the rest are proposals). An MTP draft stops at the first
  /// proposal the draft head gives less than `draft_p_min` (0 = no gate).
  /// `copies` drafts out of the conversation where a reply repeats it, before
  /// it asks the drafter (which may be null).
  /// The fingerprints (GGUF identity hex of the target and of the drafter) feed
  /// the persistence descriptor: an empty target fingerprint leaves
  /// persistence unset, which refuses the disk tier (ValidateRunner) exactly
  /// like the refusals of the runners without persistence.
  Gemma4TextRunner(
      std::shared_ptr<models::gemma4::gpu::Engine> engine,
      std::shared_ptr<models::gemma4::gpu::MtpGpu> drafter,
      std::uint32_t max_draft_tokens,
      std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
      std::string model_name, std::uint32_t max_context,
      std::string artifact_fingerprint = {},
      std::string draft_artifact_fingerprint = {},
      std::shared_ptr<hip::QwenDFlashGpuDraftBackend> dflash = nullptr,
      float draft_p_min = 0.0F, bool copies = false);
  ~Gemma4TextRunner() override;

  /// The target has routed experts (the 26B; the 31B is dense).
  [[nodiscard]] bool RoutesExperts() const noexcept;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override;
  void PrepareNextTurn(bool room,
                       const std::function<bool()>& stop) const override;
  [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  /// Gemma 4's tool calls render in the model's own template (declarations in
  /// the system preamble) and are parsed after generation, with no grammar;
  /// a response_format still needs the vocabulary below.
  [[nodiscard]] bool UnconstrainedNativeTools() const override { return true; }
  [[nodiscard]] ForcedCall ForcedCallOpening(
      const ChatRequest& request) const override {
    ForcedCall opening{.control = "<|tool_call>", .text = "call:"};
    if (request.tools.size() == 1)
      opening.text += request.tools.front().name + "{";
    return opening;
  }
  /// The Gemma tokenizer's full vocabulary as constraint pieces: the decoded
  /// text of each token (word mark as a space, `<0xNN>` as its byte) and
  /// whether it ends a turn. Control and image tokens carry no text, so a
  /// grammar can only be satisfied by reply text; the end-of-turn stops stay
  /// legal ends. See models/gemma4/constraint.hpp.
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  /// The reply's thought channel (`<|channel>thought ... <channel|>`) is not
  /// the Qwen <think> block: the server's gemma4 parse splits it.
  [[nodiscard]] bool Gemma4ChannelParse() const override { return true; }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return Gemma4ReasoningTags();
  }
  [[nodiscard]] MakerModel Maker() const override {
    return MakerModel::kGemma4;
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
  }
  /// The stable snapshot boundary: the common prefix with the prompt an
  /// appended empty user message would produce, rounded down to a multiple
  /// of the engine's prefill chunk, so a restored state continues with
  /// exactly a cold run's chunk sequence.
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;

  /// Mirrors what the template wrote into the prompt instead of sniffing the
  /// output, see Gemma4InitialOutputState.
  [[nodiscard]] std::string_view ContinueRefusedOn() const override {
    return {};
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override;

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override;

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  /// The stable boundary inside a prompt chunk is saved behind it: the state
  /// keeps every row it needs, and the prompt is not cut for it.
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override;
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override;
  /// Samples the first token without advancing, so the scheduler can publish
  /// it before the next forward. The scheduler passes a sampler copy. With a
  /// drafter this reports the pending frontier when one is held (the token
  /// the next decode step publishes first).
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  /// One drafted decode cycle (drafter loaded): publish the frontier token,
  /// draft up to `max_draft_tokens_` proposals from the last committed row's
  /// pre-output-norm hidden row, verify frontier + proposals in one
  /// Engine::Verify, and keep the rows whose sampled token matches the
  /// proposal; the rest roll back. Each row is sampled through a copy of
  /// `sampler` and the RNG state is copied back, so the token sequence and
  /// the RNG consumption match plain serving exactly (greedy replies are
  /// identical; sampled requests draw in the same order). Without a drafter
  /// this is the base one-token step.
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override;
  /// A stop sequence can land inside a published drafted block (the
  /// scheduler publishes the committed tokens and stops partway): roll the
  /// engine back to where the cycle started, so the retained state never
  /// runs ahead of what the pool published. Plain serving commits one token
  /// per step and never needs this.
  void PrepareCancellation(TextRunnerState& state) const override;
  void Advance(TextRunnerState& state, TextRunnerToken token) const override;
  [[nodiscard]] std::string CallOpening(std::string_view name) const override;
  [[nodiscard]] bool TakeBack(TextRunnerState& state,
                              std::size_t tokens) const override;
  /// Brings the state's logits to its position when a drafted cycle left them
  /// behind: the engine still has that row, or the last token is read again.
  void CurrentLogits(Gemma4RunnerState& state) const;
  /// Advance for a reader that takes a row within `slack` of its best logit.
  void Step(TextRunnerState& state, TextRunnerToken token,
            std::optional<float> slack) const;

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override;

  /// The snapshot family: the payload is the engine's host-side snapshot at
  /// CheckpointPosition(state), so a restored state is positioned exactly at
  /// the snapshot's tokens.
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

  /// The disk payload: a versioned header naming the geometry and the
  /// frontier-logits count, then the engine snapshot bytes verbatim, then
  /// the frontier logits. RestorePersistentSnapshot validates the header
  /// against this engine's config before the engine's own geometry check.
  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override;
  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override;
  [[nodiscard]] std::vector<SnapshotRows> PersistentSnapshotRows(
      const TextRunnerSnapshot& snapshot) const override;
  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override;

  [[nodiscard]] const models::gemma4::gpu::Engine& engine() const noexcept {
    return *engine_;
  }

private:
  /// The runner commits several tokens per decode step.
  [[nodiscard]] bool Drafts() const noexcept {
    return drafter_ != nullptr || dflash_ != nullptr || copies_;
  }
  /// Feeds the committed verify rows' captured taps to the DFlash backend
  /// (rows [from, to) of the last verify pass).
  void FeedDFlashTaps(TextRunnerState& state, std::uint32_t from,
                      std::uint32_t to) const;
  /// The request's end-of-turn stop (honours the request's ignore-eos) plus
  /// the template's `<|tool_response>` control marker, which ends generation
  /// unconditionally: the model writes it after a call when it expects the
  /// tool result next, and it must never reach the reply. The server's gemma4
  /// parse cuts the reply at the same marker, so a marker that reaches the
  /// text another way (a piece split across tokens) is dropped there too.
  [[nodiscard]] bool IsStop(const Gemma4RunnerState& s,
                            TextRunnerToken token) const;

  std::shared_ptr<models::gemma4::gpu::Engine> engine_;
  std::shared_ptr<models::gemma4::gpu::MtpGpu> drafter_;
  std::uint32_t max_draft_tokens_{0};
  float draft_p_min_{0.0F};
  bool copies_{false};
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::string model_name_;
  std::uint32_t max_context_{0};
  /// The shared-target DFlash2 drafter (--speculative dflash2). With the
  /// MTP one unloaded the two are mutually exclusive; under
  /// SUPERROC_G4_DRAFT_AUTO=1 both are loaded and every request starts on
  /// this one, switching to the MTP drafter for the rest of the request
  /// when the state's draft_auto rule fires. It reads the engine's
  /// captured residual taps. Its history is request state, not snapshot
  /// payload: a restore resets it and the prompt step after it primes it.
  std::shared_ptr<hip::QwenDFlashGpuDraftBackend> dflash_;
  /// The vocabulary id of the template's `<|tool_response>` marker, resolved
  /// once at load (nullopt when the vocabulary has no single token for it:
  /// IsStop then compares the piece text).
  std::optional<TextRunnerToken> tool_response_token_;
  /// The three tokens that open a thought, resolved once at load (empty when
  /// the vocabulary has no such three tokens, or
  /// SUPERROC_GEMMA4_THOUGHT_FORM=0).
  std::optional<GemmaThoughtForm> thought_form_;
  /// The committed tokens the DFlash backend reads its draft anchor from, and
  /// the prompt's last captured taps ([row][tap][hidden] F32). Set with
  /// dflash_.
  mutable std::optional<Gemma4DraftContext> dflash_context_;
  /// The backend's history matches the engine's state, so it may draft.
  mutable bool dflash_armed_{false};
  /// Set from the artifact fingerprints; nullopt refuses the disk tier
  /// (the pool builds no disk store without it) while the RAM continuation
  /// cache keeps working.
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  mutable std::size_t states_created_{0};
};

/// Casts with a message that names the runner, matching the other runners.
[[nodiscard]] Gemma4RunnerState& RequireGemma4State(TextRunnerState& state);
[[nodiscard]] const Gemma4RunnerState& RequireGemma4State(
    const TextRunnerState& state);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GEMMA4_TEXT_RUNNER_HPP_
