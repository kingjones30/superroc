#ifndef SUPERROC_SERVER_RAON1_TEXT_RUNNER_HPP_
#define SUPERROC_SERVER_RAON1_TEXT_RUNNER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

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
/// Serial plan only, no snapshot, no batching: the engine's decode step is
/// token-sequential, and the snapshot family defaults in TextModelRunner throw
/// for runners that do not advertise the capability, so this deliberately
/// leaves `capabilities.snapshot` false. Prefix reuse rides the scheduler's
/// live-continuation lease: a finished turn keeps its session (and therefore
/// its RDA state and MLA latent rows), and the next turn restores that shared
/// prefix instead of re-prefilling it.
///
/// DFlash (superroc_raon1_spec_target) is not wired into serve yet: this runner
/// advertises no multi-token decode.
class Raon1TextRunner final : public TextModelRunner {
public:
  Raon1TextRunner(std::shared_ptr<models::raon1::Model> model,
                  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
                  std::uint32_t max_context);
  ~Raon1TextRunner() override;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::optional<TextRunnerToken> RawPromptBos() const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;

  /// The rendered generation prompt opens ` thinking` when thinking is on, so
  /// the reply streams as reasoning until the model closes the block. This
  /// mirrors what the template actually wrote instead of sniffing the output.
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

  [[nodiscard]] const models::raon1::Model& model() const noexcept {
    return *model_;
  }

private:
  std::shared_ptr<models::raon1::Model> model_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  std::uint32_t max_context_{0};
};

/// Casts with a message that names the runner, matching the other runners.
[[nodiscard]] Raon1RunnerState& RequireRaon1State(TextRunnerState& state);
[[nodiscard]] const Raon1RunnerState& RequireRaon1State(
    const TextRunnerState& state);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_RAON1_TEXT_RUNNER_HPP_
