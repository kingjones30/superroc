#ifndef SUPERROC_SERVER_GEMMA4_TEXT_RUNNER_HPP_
#define SUPERROC_SERVER_GEMMA4_TEXT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/gemma4_draft_auto.hpp"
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
                    std::vector<float> logits, std::vector<float> verify_logits)
      : engine_(std::move(engine)),
        logits_(std::move(logits)),
        verify_logits_(std::move(verify_logits)) {}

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

  /// The AUTO drafter switch (SUPERROC_G4_DRAFT_AUTO=1, both drafters
  /// loaded): every request starts on DFlash2 and switches to MTP for the
  /// rest of the request when the mean accepted tokens per cycle over the
  /// last 8 cycles drops below 2.5. Idle unless both drafters are loaded.
  [[nodiscard]] Gemma4DraftAutoSwitch& draft_auto() noexcept {
    return draft_auto_;
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override;

  /// ContinuationState: the scheduler drops a state it no longer needs. The
  /// engine is owned outright, so invalidating it is a reset -- there is
  /// nothing to hand back to a pool.
  void Invalidate() noexcept override;

private:
  std::shared_ptr<models::gemma4::gpu::Engine> engine_;
  std::vector<float> logits_;
  std::vector<float> verify_logits_;
  std::uint32_t position_{0};
  PendingFrontier pending_;
  std::optional<std::uint32_t> cycle_start_;
  Gemma4DraftAutoSwitch draft_auto_;
};

/// Immutable host-side continuation: the engine snapshot bytes at `position`
/// (K/V ring rows of the sliding blocks, V-hat plane rows of the full blocks,
/// in the engine's CONTRACT layout) plus the frontier logits. The pool
/// retains these and restores them into a leased state, which then prefills
/// only the tokens past the snapshot. The logits matter when the snapshot
/// covers the whole prompt: the scheduler marks such a request decode-ready
/// without a prefill step, so the first token samples the restored logits,
/// like the Qwen sessions' frontier logits.
struct Gemma4RunnerSnapshot final : public TextRunnerSnapshot {
  Gemma4RunnerSnapshot(std::shared_ptr<models::gemma4::gpu::Engine> engine,
                       std::vector<std::uint8_t> bytes, std::uint32_t position,
                       std::vector<float> frontier_logits)
      : engine(std::move(engine)),
        bytes(std::move(bytes)),
        position(position),
        logits(std::move(frontier_logits)) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return bytes.size() + logits.size() * sizeof(float);
  }

  std::shared_ptr<models::gemma4::gpu::Engine> engine;
  std::vector<std::uint8_t> bytes;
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
/// token-sequential. Snapshots ride the engine's own host-side state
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
  /// frontier token, the rest are proposals). The fingerprints (GGUF
  /// identity hex of the target and of the drafter) feed the persistence
  /// descriptor: an empty target fingerprint leaves persistence unset, which
  /// refuses the disk tier (ValidateRunner) exactly like the refusals of the
  /// runners without persistence.
  Gemma4TextRunner(std::shared_ptr<models::gemma4::gpu::Engine> engine,
                   std::shared_ptr<models::gemma4::gpu::MtpGpu> drafter,
                   std::uint32_t max_draft_tokens,
                   std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
                   std::string model_name, std::uint32_t max_context,
                   std::string artifact_fingerprint = {},
                   std::string draft_artifact_fingerprint = {},
                   std::shared_ptr<hip::QwenDFlashGpuDraftBackend> dflash =
                       nullptr);
  ~Gemma4TextRunner() override;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  /// Gemma 4 has no constraint vocabulary: like Ling-3.0, tools render in
  /// the model's own template (declarations in the system preamble) and are
  /// parsed after generation, with no grammar.
  [[nodiscard]] bool UnconstrainedNativeTools() const override { return true; }
  /// The reply's thought channel (`<|channel>thought ... <channel|>`) is not
  /// the Qwen <think> block: the server's gemma4 parse splits it.
  [[nodiscard]] bool Gemma4ChannelParse() const override { return true; }
  /// The stable snapshot boundary: the common prefix with the prompt an
  /// appended empty user message would produce, rounded down to a multiple
  /// of the engine's prefill chunk, so a restored state continues with
  /// exactly a cold run's chunk sequence.
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;

  /// Thinking on opens the reply with `<|channel>thought`; thinking off
  /// closes an empty thought block in the prompt itself, so the reply starts
  /// as content. This mirrors what the template actually wrote instead of
  /// sniffing the output.
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override;

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override;

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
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

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override;

  /// The snapshot family: the payload is the engine's host-side snapshot at
  /// CheckpointPosition(state), so a restored state is positioned exactly at
  /// the snapshot's tokens.
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override;
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override;
  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override;

  /// The disk payload: a versioned header naming the geometry and the
  /// frontier-logits count, then the engine snapshot bytes verbatim, then
  /// the frontier logits. RestorePersistentSnapshot validates the header
  /// against this engine's config before the engine's own geometry check.
  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override;
  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override;
  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override;

  [[nodiscard]] const models::gemma4::gpu::Engine& engine() const noexcept {
    return *engine_;
  }

private:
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
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::string model_name_;
  std::uint32_t max_context_{0};
  /// The shared-target DFlash2 drafter (--speculative dflash2). With the
  /// MTP one unloaded the two are mutually exclusive; under
  /// SUPERROC_G4_DRAFT_AUTO=1 both are loaded and every request starts on
  /// this one, switching to the MTP drafter for the rest of the request
  /// when the state's draft_auto rule fires. It reads the engine's
  /// captured residual taps; the capture arms on a fresh prefill and a
  /// snapshot restore disarms it until the next one (the drafter's history
  /// is request state, not snapshot payload).
  std::shared_ptr<hip::QwenDFlashGpuDraftBackend> dflash_;
  /// The vocabulary id of the template's `<|tool_response>` marker, resolved
  /// once at load (nullopt when the vocabulary has no single token for it:
  /// IsStop then compares the piece text).
  std::optional<TextRunnerToken> tool_response_token_;
  /// The request's committed tokens ([0, engine position)), the span the
  /// DFlash backend reads the draft anchor and its rare-token table from.
  mutable std::vector<TextRunnerToken> dflash_committed_;
  /// The prompt taps accumulated over a fresh prefill's chunks
  /// ([row][tap][hidden] F32), handed to the backend in one prime at the
  /// frontier.
  mutable std::vector<float> dflash_prompt_taps_;
  /// Drafting is armed from a fresh prefill's prime; a snapshot restore
  /// leaves the backend's history behind the restored engine, so it runs
  /// undrafted until the next fresh prefill re-primes it.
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
