#ifndef SUPERROC_CORE_SPECULATIVE_SPECULATIVE_VERIFIER_HPP_
#define SUPERROC_CORE_SPECULATIVE_SPECULATIVE_VERIFIER_HPP_

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/speculative/draft_backend.hpp"
#include "src/models/qwen/dflash_policy.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/executor.hpp"
#endif

namespace superroc::speculative {

struct SpeculativeOptions {
  std::uint32_t max_draft_tokens{4};
  std::uint32_t min_draft_tokens{1};
  std::uint32_t initial_draft_tokens{3};
  std::size_t rolling_window{16};
  float target_acceptance_rate{0.70F};
  bool enable_adaptive_draft_length{true};
  bool use_batched_verification{false};
  bool retain_frontier_logits{false};
  DFlashDraftPolicy dflash_policy{DFlashDraftPolicy::kAdaptive};
  bool prompt_lookup{false};
  /// Context gate: from this position on a step proposes no draft tokens and
  /// runs the plain target step (drafter upkeep continues, so the drafter
  /// stays consistent). 0 = no gate.
  std::uint32_t draft_context_limit{0};
  /// Draft only while the committed target position stays below this bound;
  /// 0 = unlimited. Past it every step verifies a single committed token, so
  /// the output stays byte-exact with a non-speculative session.
  std::uint32_t draft_max_context{0};
  /// Pair mode only: the second (MTP) drafter's own proposal cap.
  /// 0 = use max_draft_tokens, as every existing backend does.
  std::uint32_t second_max_draft_tokens{0};
  /// Inkling dual mode only. Select DSpark at this rendered prompt length.
  /// Zero keeps the existing single-backend and DFlash2+MTP modes unchanged.
  std::uint32_t dspark_threshold{0};
  /// Inkling pure lookup only. Copy proposals are verified one target row
  /// at a time. All other sampling policies take a plain target step.
  bool strict_greedy_lookup{false};
};

[[nodiscard]] inline bool StrictLookupCanPropose(
    const sampling::SamplingConfig& config, bool forced_token,
    bool guard_can_force) noexcept {
  // The normal argmax test deliberately ignores a word ban and a loop
  // guard, either of which can start diverting tokens within a proposal.
  return !forced_token && config.can_use_unmodified_argmax() &&
         !guard_can_force && !config.reasoning_word_ban;
}

inline void ValidateStrictLookup(const SpeculativeOptions& options,
                                 const IDraftBackend* backend) {
  if (options.strict_greedy_lookup &&
      (!options.prompt_lookup || options.use_batched_verification ||
       options.dspark_threshold != 0 || backend == nullptr ||
       !backend->IsStandaloneLookup())) {
    throw std::invalid_argument(
        "strict greedy lookup requires standalone sequential prompt lookup");
  }
}

struct SpeculativeStats {
  std::size_t total_draft_tokens{0};
  std::size_t total_accepted_tokens{0};
  std::size_t total_verification_steps{0};
  std::size_t total_emitted_tokens{0};
  [[nodiscard]] float AcceptanceRate() const noexcept {
    if (total_draft_tokens == 0)
      return 0.0F;
    return static_cast<float>(total_accepted_tokens) /
           static_cast<float>(total_draft_tokens);
  }
};

#if defined(ENGINE_ENABLE_HIP)

struct VerificationChunkResult {
  std::vector<tokenization::TokenId> predictions;
  std::vector<float> hidden_states;
  std::vector<float> logits;
  std::size_t hidden_width{0};
  std::size_t vocab_size{0};
  // Device-drafter-round device taps: the same rows as hidden_states would
  // hold, resident on the device ([row][hidden_width] F32). Null on today's
  // host path; valid until the target's next verification pass.
  const float* hidden_device{nullptr};
};

struct SampledVerificationResult {
  tokenization::TokenId token{0};
  bool accepted{false};
};

class ISpeculativeTargetExecutor;

struct TargetVerificationItem {
  ISpeculativeTargetExecutor* executor;
  std::span<const tokenization::TokenId> tokens;
  std::uint32_t position;
  bool capture_hidden;
  bool capture_logits;
};

struct TargetVerificationBatch {
  std::vector<VerificationChunkResult> chunks;
  std::size_t physical_width{1};
};

class ISpeculativeTargetExecutor {
public:
  virtual ~ISpeculativeTargetExecutor() = default;

  virtual void Reset() noexcept = 0;
  [[nodiscard]] virtual tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens) = 0;
  [[nodiscard]] virtual tokenization::TokenId ForwardPromptSuffix(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      bool compute_logits = true) {
    (void)compute_logits;
    if (position == 0)
      return ForwardPromptBatch(tokens);
    throw std::logic_error("target does not support batched prompt extension");
  }
  [[nodiscard]] virtual tokenization::TokenId ForwardToken(
      tokenization::TokenId token_id, std::uint32_t pos,
      bool compute_logits = true) = 0;
  virtual void SaveState(std::uint32_t valid_context) = 0;
  virtual void RestoreState() = 0;
  /// Closes the replay log once all chunks of a proposal have been processed.
  virtual void FinishVerification() {}
  virtual void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids = {},
      std::uint32_t first_row = 0) {
    (void)enabled;
    (void)target_layer_ids;
    (void)first_row;
  }
  [[nodiscard]] virtual std::span<const float> GetPromptHiddenStates()
      const noexcept {
    return {};
  }
  [[nodiscard]] virtual std::span<const float> CopyLastHidden() { return {}; }
  [[nodiscard]] virtual std::span<const float> CopyLastLogits() { return {}; }
  [[nodiscard]] virtual std::span<const float> CopyVerificationLogits(
      std::size_t row) {
    (void)row;
    return {};
  }
  /// What the output head read for the last row, or for one verification row,
  /// when the target computed only the top of that row and can compute the
  /// rest from this at any later time; empty when the whole row is there.
  [[nodiscard]] virtual std::span<const float> LastHeadInput() const {
    return {};
  }
  [[nodiscard]] virtual std::span<const float> VerificationHeadInput(
      std::size_t row) const {
    (void)row;
    return {};
  }
  [[nodiscard]] virtual bool SupportsDeviceResidentSampling() const noexcept {
    return false;
  }
  /// True when one verification pass costs the same however many proposal
  /// rows it carries (rows share a single weight pass), so the batched
  /// verifier keeps whole proposal blocks instead of splitting them into
  /// short row chunks that would repeat the pass.
  [[nodiscard]] virtual bool PrefersWholeBlockVerification() const noexcept {
    return false;
  }
  /// Zero is reserved for synthetic executors without a fixed vocabulary.
  [[nodiscard]] virtual std::size_t VocabularySize() const noexcept {
    return 0;
  }
  [[nodiscard]] virtual tokenization::TokenId SampleLastLogits(
      sampling::SamplerState& sampler) {
    const auto logits = CopyLastLogits();
    if (logits.empty()) {
      throw std::runtime_error(
          "target executor did not retain sampled decode logits");
    }
    return sampler.Sample(logits);
  }
  [[nodiscard]] virtual tokenization::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler) {
    const auto logits = CopyVerificationLogits(row);
    if (logits.empty()) {
      throw std::runtime_error(
          "target executor did not retain verification logits");
    }
    return sampler.Sample(logits);
  }
  [[nodiscard]] virtual SampledVerificationResult VerifySampledToken(
      std::size_t row, tokenization::TokenId draft_token,
      std::span<const tokenization::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability, sampling::SamplerState& sampler) {
    const auto logits = CopyVerificationLogits(row);
    if (logits.empty()) {
      throw std::runtime_error(
          "target executor did not retain verification logits");
    }
    const auto target_distribution = sampler.Distribution(logits);
    const double target_probability =
        target_distribution.probability(draft_token);
    if (sampler.Uniform() * draft_token_probability < target_probability) {
      sampler.Accept(draft_token);
      return {.token = draft_token, .accepted = true};
    }
    return {
        .token = target_distribution.SampleResidual(
            draft_candidate_ids, draft_candidate_probabilities,
            sampler.mutable_rng_state()),
        .accepted = false,
    };
  }
  [[nodiscard]] virtual VerificationChunkResult ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden, bool capture_logits) {
    VerificationChunkResult result;
    result.predictions.reserve(candidate_tokens.size());
    std::uint32_t pos = start_pos;
    for (auto tok : candidate_tokens) {
      result.predictions.push_back(ForwardToken(tok, pos++));
      if (!capture_hidden) {
      } else {
        const auto hidden = CopyLastHidden();
        if (hidden.empty()) {
          throw std::runtime_error(
              "target executor did not capture a verification hidden state");
        }
        if (result.hidden_width == 0) {
          result.hidden_width = hidden.size();
        } else if (result.hidden_width != hidden.size()) {
          throw std::runtime_error(
              "verification hidden-state width changed within a chunk");
        }
        result.hidden_states.insert(result.hidden_states.end(), hidden.begin(),
                                    hidden.end());
      }
      if (capture_logits) {
        const auto logits = CopyLastLogits();
        if (logits.empty()) {
          throw std::runtime_error(
              "target executor did not capture verification logits");
        }
        if (result.vocab_size == 0) {
          result.vocab_size = logits.size();
        } else if (result.vocab_size != logits.size()) {
          throw std::runtime_error(
              "verification vocabulary changed within a chunk");
        }
        result.logits.insert(result.logits.end(), logits.begin(), logits.end());
      }
    }
    return result;
  }
  /// Groups independent sequences while preserving each executor's state.
  [[nodiscard]] virtual TargetVerificationBatch ForwardVerificationBatch(
      std::span<const TargetVerificationItem> items) {
    TargetVerificationBatch result;
    result.chunks.reserve(items.size());
    for (const auto& item : items) {
      result.chunks.push_back(item.executor->ForwardVerificationChunk(
          item.tokens, item.position, item.capture_hidden,
          item.capture_logits));
    }
    return result;
  }
  virtual void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos) {
    std::uint32_t pos = start_pos;
    for (const auto token : committed_tokens) {
      (void)ForwardToken(token, pos++, false);
    }
  }
  /// Rows the target verifies in one chunk (anchor + drafts). The verifier
  /// sends this to the draft backend so wide-capable targets get wide drafts.
  [[nodiscard]] virtual std::uint32_t MaxVerificationRows() const noexcept {
    return 8;
  }
  /// What such a chunk costs, sent along with it.
  [[nodiscard]] virtual WideCheck WideCheckCost() const noexcept { return {}; }
  [[nodiscard]] virtual tokenization::TokenId GetEosTokenId()
      const noexcept = 0;
  [[nodiscard]] virtual bool IsStopToken(
      tokenization::TokenId token) const noexcept {
    return token == GetEosTokenId();
  }
  [[nodiscard]] virtual std::string_view DecodeToken(
      tokenization::TokenId token_id) const noexcept = 0;
};

class SpeculativeVerifierSnapshot final {
public:
  SpeculativeVerifierSnapshot(const SpeculativeVerifierSnapshot&) = delete;
  SpeculativeVerifierSnapshot& operator=(const SpeculativeVerifierSnapshot&) =
      delete;
  SpeculativeVerifierSnapshot(SpeculativeVerifierSnapshot&&) = delete;
  SpeculativeVerifierSnapshot& operator=(SpeculativeVerifierSnapshot&&) =
      delete;
  ~SpeculativeVerifierSnapshot() = default;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept;
  [[nodiscard]] std::size_t PersistentPayloadBytes() const;
  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const;

private:
  SpeculativeVerifierSnapshot() = default;

  std::unique_ptr<IDraftBackendSnapshot> draft_snapshot_;
  SpeculativeStats stats_;
  std::uint32_t current_draft_length_{0};
  std::deque<float> rolling_acceptance_;

  friend class SpeculativeVerifier;
};

/// High-throughput speculative decoding verifier with transactional state
/// management
class SpeculativeVerifier {
public:
  void BeginRequest() noexcept;
  SpeculativeVerifier(hip::QwenGpuExecutor& target_executor,
                      std::unique_ptr<IDraftBackend> draft_backend,
                      SpeculativeOptions options = {});
  SpeculativeVerifier(ISpeculativeTargetExecutor& target_executor,
                      std::unique_ptr<IDraftBackend> draft_backend,
                      SpeculativeOptions options = {});

  /// Runs speculative auto-regressive generation
  std::vector<tokenization::TokenId> Generate(
      std::span<const tokenization::TokenId> prompt_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  /// Resets target and draft state, prefills the prompt, and returns the first
  /// target token. This setup is outside benchmarked decode regions.
  /// total_prompt_tokens is the final prompt length this chunk belongs to
  /// (zero when unknown); with a bounded-window drafter it lets the verifier
  /// skip rows that can never enter the drafter's attention window.
  /// How many layers of the target the drafter reads of a prompt's rows. Zero:
  /// none, it goes by the tokens.
  [[nodiscard]] std::size_t PromptHiddenLayers() const noexcept {
    if (draft_backend_ == nullptr ||
        !draft_backend_->RequiresTargetHiddenStates())
      return 0;
    return std::max<std::size_t>(draft_backend_->TargetHiddenLayerIds().size(),
                                 1U);
  }

  /// Called by Prime and ExtendPrompt when the target's last logits are
  /// readable, before the drafter consumes the prompt.
  void SetTargetLogitsHook(std::function<void(tokenization::TokenId)> hook) {
    target_logits_hook_ = std::move(hook);
  }

  /// Installs this request's fixed sampling policy before its prompt runs.
  /// A request that can never receive a draft token (a greedy-only drafter
  /// and sampled, penalized, constrained or reasoning-budget decoding -- the
  /// same predicate that sets max_draft_tokens to zero during verification)
  /// skips every drafter-side prompt update, leaving the drafter context
  /// "not primed". The next greedy request then rebuilds it from scratch
  /// through the existing cold path. Call before Prime / ExtendPrompt /
  /// PromptThrough; the default (never called) keeps drafting.
  void SetRequestSampling(const sampling::SamplingConfig& sampling) noexcept;

  /// True when the installed request may receive draft tokens, so prefill
  /// feeds the drafter. Only meaningful between SetRequestSampling and the
  /// prompt pass; a fresh verifier reports true.
  [[nodiscard]] bool PrefillDraftUpkeepAllowed() const noexcept {
    return prefill_draft_upkeep_allowed_;
  }

  [[nodiscard]] tokenization::TokenId Prime(
      std::span<const tokenization::TokenId> prompt_tokens,
      bool compute_logits = true, std::uint32_t total_prompt_tokens = 0U);
  [[nodiscard]] tokenization::TokenId ExtendPrompt(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      bool compute_logits = true, std::uint32_t total_prompt_tokens = 0U);

  /// One target pass over the rest of the prompt, which holds a cache boundary.
  /// `save_target` runs when the first token is out and returns the target's
  /// frontier at the boundary. The drafter is fed up to the boundary, captured
  /// into `snapshot` (null: not captured, same feeds), then fed the rest. A
  /// copy that fails leaves `snapshot` empty and the pass as it is.
  [[nodiscard]] tokenization::TokenId PromptThrough(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      std::uint32_t boundary, std::uint32_t total_prompt_tokens,
      const std::function<tokenization::TokenId()>& save_target,
      std::unique_ptr<SpeculativeVerifierSnapshot>* snapshot);
  /// One target pass over `tokens` that stops on the way. After the pass, and
  /// after the first token is out, the drafter reads the prompt up to each of
  /// `rows` (absolute, ascending, inside the pass), as if the prompt ended
  /// there, and `stand` runs; Snapshot() then belongs to that row. `frontier`
  /// gives the target's token after a row.
  [[nodiscard]] tokenization::TokenId PromptStandingAt(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      bool compute_logits, std::uint32_t total_prompt_tokens,
      std::span<const std::uint32_t> rows,
      const std::function<tokenization::TokenId(std::uint32_t)>& frontier,
      const std::function<void(std::uint32_t)>& stand);
  /// Exact bytes of Snapshot() once PromptThrough has fed the drafter up to
  /// `boundary`. Empty when the drafter cannot say in advance.
  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t boundary, bool fresh_prompt) const;

  /// Commits one externally supplied continuation token through the target
  /// model and updates draft-provider state with the matching target features.
  /// skip_draft_upkeep runs exactly the plain target step (for sampled
  /// requests with no draft tokens); the next greedy request rebuilds drafter
  /// state through the normal prime path.
  [[nodiscard]] tokenization::TokenId AdvanceCommittedToken(
      tokenization::TokenId token, std::uint32_t position,
      bool skip_draft_upkeep = false);

  /// Performs a single speculative verification step
  struct StepResult {
    std::vector<tokenization::TokenId> emitted_tokens;
    /// Target-model logprobs parallel to `emitted_tokens`, filled only when
    /// the request armed logprobs; empty otherwise. A position the target
    /// never exposed on the host keeps a placeholder (token set, non-finite
    /// logprob, empty text and top).
    std::vector<sampling::CapturedTokenLogprobs> emitted_target_logprobs;
    std::size_t accepted_count{0};
    std::size_t draft_count{0};
    /// The drafts were copied from the request's own text (prompt lookup).
    bool copied{false};
    /// Of these: tokens the request's schema or tool grammar proposed.
    std::size_t grammar_accepted_count{0};
    std::size_t grammar_count{0};
    tokenization::TokenId next_token{0};
    /// The row that chose `next_token`: its logits or, when the target
    /// computed only the top of it, what its output head read.
    std::vector<float> next_token_logits;
    std::vector<float> next_token_head_input;
    bool hit_eos{false};
    std::size_t physical_width{1};
  };

  // One target row was already executed. Update this session's DFlash
  // context before the next call can switch back to speculative execution.
  StepResult AcceptInklingRow(tokenization::TokenId token,
                              tokenization::TokenId next, std::uint32_t pos,
                              std::span<const float> hidden,
                              std::span<const float> logits, std::size_t width);

  struct StepRequest {
    SpeculativeVerifier& verifier;
    std::span<const tokenization::TokenId> sequence;
    std::uint32_t position;
    tokenization::TokenId current_token;
    tokenization::TokenId eos_id;
    std::uint32_t max_emitted_tokens;
    sampling::SamplerState& sampler;
    /// Arms emitted_target_logprobs reporting (off by default).
    bool logprobs{false};
    /// Top-N depth for emitted_target_logprobs.
    std::uint32_t logprobs_top_n{0};
  };

  [[nodiscard]] static std::vector<StepResult> VerifyBatch(
      std::span<const StepRequest> requests);

  [[nodiscard]] std::span<const float> CopyLastTargetLogits() {
    return target_executor_->CopyLastLogits();
  }

  StepResult VerifyStep(std::vector<tokenization::TokenId>& current_sequence,
                        std::uint32_t cur_pos,
                        tokenization::TokenId current_token,
                        tokenization::TokenId eos_id);
  StepResult VerifyStep(std::vector<tokenization::TokenId>& current_sequence,
                        std::uint32_t cur_pos,
                        tokenization::TokenId current_token,
                        tokenization::TokenId eos_id,
                        std::uint32_t max_emitted_tokens);
  StepResult VerifyStep(std::vector<tokenization::TokenId>& current_sequence,
                        std::uint32_t cur_pos,
                        tokenization::TokenId current_token,
                        tokenization::TokenId eos_id,
                        std::uint32_t max_emitted_tokens, float temperature,
                        std::uint64_t* rng_state);
  StepResult VerifyStep(std::span<const tokenization::TokenId> current_sequence,
                        std::uint32_t cur_pos,
                        tokenization::TokenId current_token,
                        tokenization::TokenId eos_id,
                        std::uint32_t max_emitted_tokens,
                        sampling::SamplerState& sampler);

  [[nodiscard]] std::unique_ptr<SpeculativeVerifierSnapshot> Snapshot() const;
  void RestoreSnapshot(const SpeculativeVerifierSnapshot& snapshot);
  void RestorePersistentSnapshot(std::span<const std::uint8_t> payload);

  [[nodiscard]] const SpeculativeStats& GetStats() const noexcept {
    return stats_;
  }

  [[nodiscard]] std::uint32_t GetCurrentDraftLength() const noexcept {
    return current_draft_length_;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const;
  void Reset() noexcept;

private:
  std::function<void(tokenization::TokenId)> target_logits_hook_;
  /// What the target's last prompt pass left for the drafter: `width` floats
  /// for each of its rows.
  struct PromptFeatures {
    std::span<const float> hidden;
    std::size_t width{0};
  };
  [[nodiscard]] PromptFeatures CapturedPromptFeatures(std::size_t rows);
  /// Lets the drafter read `part`, the tokens from `at` on, out of a pass that
  /// began at `position`.
  void FeedPromptPart(const PromptFeatures& features, std::uint32_t position,
                      std::span<const tokenization::TokenId> part,
                      std::uint32_t at, std::uint32_t skip,
                      tokenization::TokenId first);
  [[nodiscard]] bool IsStopToken(tokenization::TokenId token,
                                 tokenization::TokenId eos_id) const noexcept;
  void ConfigureAdaptiveDraftPolicy();
  void ResetAdaptiveDraftLength() noexcept;
  void UpdateAdaptiveDraftLength(std::size_t accepted, std::size_t drafted);
  struct PreparedStep;
  [[nodiscard]] PreparedStep PrepareStep(const StepRequest& request,
                                         bool defer_target_only = false,
                                         bool defer_proposal = false);
  void PrepareTargetOnlyStep(PreparedStep& prepared, const StepRequest& request,
                             bool defer_target_only);
  void PrepareProposalVerification(PreparedStep& prepared,
                                   const StepRequest& request,
                                   bool defer_target_only);
  /// Cuts the draft where the request's grammar refuses it and appends the
  /// tokens the grammar expects next. False when the step has no draft at all.
  [[nodiscard]] bool AppendGrammar(PreparedStep& prepared,
                                   const StepRequest& request) const;
  void PrepareVerificationRows(PreparedStep& prepared,
                               const StepRequest& request);
  [[nodiscard]] std::optional<StepResult> ProcessVerificationChunk(
      PreparedStep& prepared, VerificationChunkResult verification,
      sampling::SamplerState& sampler);
  [[nodiscard]] StepResult VerifySequentialStep(
      std::span<const tokenization::TokenId> current_sequence,
      std::uint32_t cur_pos, tokenization::TokenId current_token,
      tokenization::TokenId eos_id, std::uint32_t max_emitted_tokens,
      sampling::SamplerState& sampler, std::uint32_t logprobs_top_n = 0,
      bool logprobs = false);

  std::unique_ptr<ISpeculativeTargetExecutor> owned_target_executor_;
  ISpeculativeTargetExecutor* target_executor_;
  std::unique_ptr<IDraftBackend> draft_backend_;
  SpeculativeOptions options_;
  SpeculativeStats stats_;
  std::uint32_t current_draft_length_{3};
  std::deque<float> rolling_acceptance_;
  bool use_batched_verification_{false};
  /// Set from SetRequestSampling; false skips drafter prompt upkeep and keeps
  /// the drafter context cold (Reset) for the next greedy request.
  bool prefill_draft_upkeep_allowed_{true};
};

#endif  // defined(ENGINE_ENABLE_HIP)

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_SPECULATIVE_VERIFIER_HPP_
