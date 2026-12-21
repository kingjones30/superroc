#include "src/core/speculative/speculative_verifier.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include "src/core/env.hpp"
#include "src/core/sampling.hpp"
#include "src/models/llama/spm_tokenizer.hpp"

namespace superroc::speculative {
namespace {

//. Optional per-step wall-clock accounting for
// the speculative loop, behind SUPERROC_SPEC_STEP_COST=1: milliseconds spent in
// the draft (Propose), the target verification forward, the rollback /
// re-feed bookkeeping (SaveState/RestoreState + CommitVerificationChunk +
// replay + AcceptFeedback), and plain autoregressive steps. Host-side read
// of the env once; process-wide (single-session serve is the measurement
// shape). Rows print to stderr every 64 speculative steps.
struct SpecStepCost {
  bool on = false;
  std::uint64_t spec_steps = 0;
  std::uint64_t ar_steps = 0;
  std::uint64_t proposed = 0;
  std::uint64_t accepted = 0;
  std::uint64_t prime_tokens = 0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double book_ms = 0.0;
  double ar_ms = 0.0;
  double prime_ms = 0.0;
};
SpecStepCost g_cost{.on = ::superroc::core::GetEnv("SUPERROC_SPEC_STEP_COST") !=
                          nullptr};

bool UpkeepTraceEnabled() {
  static const bool trace = [] {
    const char* e = std::getenv("SUPERROC_INK_DSPARK_TRACE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return trace;
}

//. SUPERROC_DRAFT_STEP_TRACE: one stderr row per completed draft step --
// the position, the requested draft length (the max_tokens handed to
// Propose), the proposal's token count, the accepted count and the proposer
// (0 = the drafter itself or the pair's first child, 1 = the pair's second
// child, 2 = a prompt-lookup copy). Off by default; a parity diagnostic, it
// changes no drafting behaviour.
void TraceDraftStep(std::uint32_t position, std::uint32_t requested,
                    std::size_t proposed, std::size_t accepted,
                    std::uint32_t proposer) {
  static const bool on =
      ::superroc::core::GetEnv("SUPERROC_DRAFT_STEP_TRACE") != nullptr;
  if (!on) {
    return;
  }
  std::fprintf(stderr,
               "[DraftStep] pos=%llu requested=%llu proposed=%llu "
               "accepted=%llu proposer=%llu\n",
               static_cast<unsigned long long>(position),
               static_cast<unsigned long long>(requested),
               static_cast<unsigned long long>(proposed),
               static_cast<unsigned long long>(accepted),
               static_cast<unsigned long long>(proposer));
}

class CostTimer {
public:
  explicit CostTimer(double& bucket) : bucket_(bucket) {
    if (g_cost.on) {
      start_ = std::chrono::steady_clock::now();
    }
  }
  ~CostTimer() {
    if (g_cost.on) {
      bucket_ += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start_)
                     .count();
    }
  }
  CostTimer(const CostTimer&) = delete;
  CostTimer& operator=(const CostTimer&) = delete;

private:
  std::chrono::steady_clock::time_point start_{};
  double& bucket_;
};

void CostRow(std::string_view backend) {
  if (!g_cost.on) {
    return;
  }
  std::fprintf(stderr,
               "[SpecCost] backend=%.*s spec_steps=%llu ar_steps=%llu "
               "proposed=%llu accepted=%llu draft_ms=%.1f verify_ms=%.1f "
               "book_ms=%.1f ar_ms=%.1f prime_ms=%.1f prime_tokens=%llu\n",
               static_cast<int>(backend.size()), backend.data(),
               static_cast<unsigned long long>(g_cost.spec_steps),
               static_cast<unsigned long long>(g_cost.ar_steps),
               static_cast<unsigned long long>(g_cost.proposed),
               static_cast<unsigned long long>(g_cost.accepted),
               g_cost.draft_ms, g_cost.verify_ms, g_cost.book_ms, g_cost.ar_ms,
               g_cost.prime_ms,
               static_cast<unsigned long long>(g_cost.prime_tokens));
}

constexpr std::array<std::uint8_t, 8> kVerifierPersistentMagic = {
    'G', 'S', 'P', 'V', 'E', 'R', '0', '1'};
constexpr std::uint32_t kVerifierPersistentVersion = 2;
constexpr std::size_t kVerifierPersistentHeaderBytes = 96;

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error(
        "speculative verifier persistent header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
[[nodiscard]] T GetLittleEndian(std::span<const std::uint8_t> source,
                                std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument(
        "speculative verifier persistent header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

[[nodiscard]] std::size_t CheckedPersistentAdd(std::size_t left,
                                               std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("speculative verifier persistent size overflows");
  }
  return left + right;
}

[[nodiscard]] std::size_t PersistentSizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("speculative verifier persistent size overflows");
  }
  return static_cast<std::size_t>(value);
}

class QwenGpuSpeculativeTarget final : public ISpeculativeTargetExecutor {
public:
  explicit QwenGpuSpeculativeTarget(hip::QwenGpuExecutor& executor)
      : executor_(executor) {}

  void Reset() noexcept override { executor_.Reset(); }

  tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens) override {
    return executor_.ForwardPromptBatch(prompt_tokens);
  }
  tokenization::TokenId ForwardPromptSuffix(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      bool compute_logits) override {
    return executor_.ForwardPromptBatch(tokens, position, compute_logits);
  }

  tokenization::TokenId ForwardToken(tokenization::TokenId token_id,
                                     std::uint32_t pos,
                                     bool compute_logits) override {
    return executor_.ForwardToken(token_id, pos, compute_logits);
  }

  void SaveState(std::uint32_t valid_context) override {
    executor_.SaveState(valid_context);
  }

  void RestoreState() override { executor_.RestoreState(); }

  void SetPromptHiddenCapture(bool enabled,
                              std::span<const std::uint32_t> target_layer_ids,
                              std::uint32_t first_row) override {
    executor_.SetPromptHiddenCapture(enabled, target_layer_ids, first_row);
  }

  std::span<const float> GetPromptHiddenStates() const noexcept override {
    return executor_.GetPromptHiddenStates();
  }

  std::span<const float> CopyLastHidden() override {
    return executor_.CopyLastHidden();
  }

  std::span<const float> CopyLastLogits() override {
    return executor_.CopyLastLogits();
  }

  std::span<const float> CopyVerificationLogits(std::size_t row) override {
    return executor_.CopyVerificationLogits(row);
  }

  bool SupportsDeviceResidentSampling() const noexcept override { return true; }

  bool PrefersWholeBlockVerification() const noexcept override {
    return executor_.GetConfig().attention_only;
  }

  tokenization::TokenId SampleLastLogits(
      sampling::SamplerState& sampler) override {
    return executor_.SampleLastLogits(sampler);
  }

  tokenization::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler) override {
    return executor_.SampleVerificationLogits(row, sampler);
  }

  SampledVerificationResult VerifySampledToken(
      std::size_t row, tokenization::TokenId draft_token,
      std::span<const tokenization::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability,
      sampling::SamplerState& sampler) override {
    const auto result = executor_.VerifySampledToken(
        row, draft_token, draft_candidate_ids, draft_candidate_probabilities,
        draft_token_probability, sampler);
    return {.token = result.token, .accepted = result.accepted};
  }

  VerificationChunkResult ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden,
      bool capture_logits) override {
    return CaptureVerification(executor_.ForwardVerificationChunk(
                                   candidate_tokens, start_pos, capture_logits),
                               capture_hidden, capture_logits);
  }

  std::uint32_t MaxVerificationRows() const noexcept override {
    return executor_.MaxVerificationRows();
  }

  TargetVerificationBatch ForwardVerificationBatch(
      std::span<const TargetVerificationItem> items) override {
    if (items.size() < 2)
      return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
    std::vector<QwenGpuSpeculativeTarget*> targets;
    std::vector<hip::QwenGpuVerificationItem> gpu_items;
    targets.reserve(items.size());
    gpu_items.reserve(items.size());
    std::size_t rows = 0;
    for (const auto& item : items) {
      auto* target = dynamic_cast<QwenGpuSpeculativeTarget*>(item.executor);
      // the static batched verifier runs the Qwen layer stack;
      // llama, inkling2 and flint targets verify per session through their
      // own paths.
      if (target == nullptr || target->executor_.GetConfig().llama ||
          target->executor_.GetConfig().inkling2 ||
          target->executor_.GetConfig().flint)
        return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
      targets.push_back(target);
      gpu_items.push_back({&target->executor_, item.tokens, item.position,
                           item.capture_logits});
      rows += item.tokens.size();
    }
    if (items.size() > 8 ||
        rows > targets.front()->executor_.GetMaxPromptBatch())
      return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
    auto predictions =
        hip::QwenGpuExecutor::ForwardVerificationBatch(gpu_items);
    TargetVerificationBatch result;
    result.physical_width = items.size();
    result.chunks.reserve(items.size());
    for (std::size_t index = 0; index < items.size(); ++index) {
      result.chunks.push_back(targets[index]->CaptureVerification(
          std::move(predictions[index]), items[index].capture_hidden,
          items[index].capture_logits));
    }
    return result;
  }

  void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos) override {
    executor_.CommitVerificationChunk(committed_tokens, start_pos);
  }

  void FinishVerification() override { executor_.FinishVerification(); }

  // llama executors have no Qwen tokenizer (GetTokenizer throws);
  // route through the SPM tokenizer when the target is a llama config.
  const models::llama::SpmTokenizer* LlamaTokenizer() const noexcept {
    return executor_.GetConfig().llama
               ? executor_.GetModel().GetLlamaTokenizer()
               : nullptr;
  }

  tokenization::TokenId GetEosTokenId() const noexcept override {
    if (executor_.GetConfig().llama) {
      const auto* tok = LlamaTokenizer();
      return tok != nullptr ? static_cast<tokenization::TokenId>(tok->Eos())
                            : 0;
    }
    return executor_.GetTokenizer().GetEosTokenId();
  }
  bool IsStopToken(tokenization::TokenId token) const noexcept override {
    if (executor_.GetConfig().llama) {
      const auto* tok = LlamaTokenizer();
      return tok != nullptr && tok->IsStop(static_cast<std::int32_t>(token));
    }
    return executor_.GetTokenizer().IsStopToken(token);
  }

  std::size_t VocabularySize() const noexcept override {
    return executor_.GetConfig().vocab_size;
  }

  std::string_view DecodeToken(
      tokenization::TokenId token_id) const noexcept override {
    if (executor_.GetConfig().llama) {
      // The caller consumes the piece before the next DecodeToken call.
      try {
        const auto* tok = LlamaTokenizer();
        llama_piece_ = tok != nullptr
                           ? tok->TokenText(static_cast<std::int32_t>(token_id))
                           : std::string{};
      } catch (...) {
        llama_piece_.clear();
      }
      return llama_piece_;
    }
    return executor_.GetTokenizer().DecodeToken(token_id);
  }

private:
  VerificationChunkResult CaptureVerification(
      std::vector<tokenization::TokenId> predictions, bool capture_hidden,
      bool capture_logits) {
    VerificationChunkResult result;
    result.predictions = std::move(predictions);
    if (capture_hidden) {
      // Device drafter round: the device pointer is null on today's host path;
      // the width rides along so the device rows are shaped without a host
      // copy.
      result.hidden_device = executor_.GetVerificationHiddenDevice();
      if (result.hidden_device != nullptr) {
        result.hidden_width = executor_.GetVerificationHiddenWidth();
      } else {
        const auto hidden = executor_.GetVerificationHiddenStates();
        result.hidden_states.assign(hidden.begin(), hidden.end());
      }
      if (!result.predictions.empty()) {
        if (result.hidden_device == nullptr &&
            result.hidden_states.size() % result.predictions.size() != 0) {
          throw std::runtime_error(
              "batched verification hidden-state capture is malformed");
        }
        if (result.hidden_device == nullptr) {
          result.hidden_width =
              result.hidden_states.size() / result.predictions.size();
        }
      }
    }
    if (capture_logits) {
      const auto logits = executor_.GetVerificationLogits();
      result.logits.assign(logits.begin(), logits.end());
      result.vocab_size = executor_.GetModel().GetConfig().vocab_size;
    }
    return result;
  }

  hip::QwenGpuExecutor& executor_;
  mutable std::string llama_piece_;
};

}  // namespace

// Rows of a prompt chunk that can never enter the drafter's attention
// window: the drafter attends only the last TargetHistoryCapacity rows of its
// history, so anything below total_prompt_tokens - window can be advanced
// over without injecting. Zero when the drafter has no bounded window or the
// final prompt length is unknown.
namespace {
[[nodiscard]] std::uint32_t PromptSkipTokens(
    const IDraftBackend& backend, std::uint32_t position,
    std::uint32_t chunk_tokens, std::uint32_t total_prompt_tokens) {
  const std::uint32_t window = backend.TargetHistoryCapacity();
  if (window == 0U || total_prompt_tokens <= window ||
      total_prompt_tokens - window <= position) {
    return 0U;
  }
  return std::min(chunk_tokens, total_prompt_tokens - window - position);
}
}  // namespace

bool SpeculativeVerifier::IsStopToken(
    tokenization::TokenId token, tokenization::TokenId eos_id) const noexcept {
  return token == eos_id || target_executor_->IsStopToken(token);
}

SpeculativeVerifier::SpeculativeVerifier(
    hip::QwenGpuExecutor& target_executor,
    std::unique_ptr<IDraftBackend> draft_backend, SpeculativeOptions options)
    : owned_target_executor_(
          std::make_unique<QwenGpuSpeculativeTarget>(target_executor)),
      target_executor_(owned_target_executor_.get()),
      draft_backend_(std::move(draft_backend)),
      options_(options),
      current_draft_length_(options_.initial_draft_tokens),
      use_batched_verification_(options_.use_batched_verification) {
  if (options_.strict_greedy_lookup && !target_executor.GetConfig().inkling2)
    throw std::invalid_argument("strict greedy lookup requires Inkling 2");
  ConfigureAdaptiveDraftPolicy();
}

SpeculativeVerifier::SpeculativeVerifier(
    ISpeculativeTargetExecutor& target_executor,
    std::unique_ptr<IDraftBackend> draft_backend, SpeculativeOptions options)
    : target_executor_(&target_executor),
      draft_backend_(std::move(draft_backend)),
      options_(options),
      current_draft_length_(options_.initial_draft_tokens),
      use_batched_verification_(options_.use_batched_verification) {
  ConfigureAdaptiveDraftPolicy();
}

void SpeculativeVerifier::Reset() noexcept {
  stats_ = {};
  ResetAdaptiveDraftLength();
  if (draft_backend_ != nullptr) {
    draft_backend_->Reset();
  }
}

void SpeculativeVerifier::BeginRequest() noexcept {
  stats_ = {};
  ResetAdaptiveDraftLength();
  if (draft_backend_ != nullptr)
    draft_backend_->BeginRequest();
}

void SpeculativeVerifier::SetRequestSampling(
    const sampling::SamplingConfig& sampling) noexcept {
  // The same predicate PrepareStep uses to refuse drafts: sampled draws,
  // penalties, a grammar or a reasoning budget need lossless sampled
  // proposals, and a greedy-only drafter (DSpark) supplies none.
  const bool otherwise_sampled =
      sampling.uses_random_sampling() || sampling.penalties_enabled() ||
      sampling.constraint != nullptr || sampling.reasoning_budget != nullptr;
  prefill_draft_upkeep_allowed_ =
      options_.strict_greedy_lookup
          ? StrictLookupCanPropose(sampling, false)
          : (draft_backend_ == nullptr || !otherwise_sampled ||
             draft_backend_->SupportsSampledProposals());
  if (!prefill_draft_upkeep_allowed_) {
    // Mark the drafter context "not primed" before the prompt pass: the next
    // greedy request rebuilds it through the existing cold path (Prime's
    // Reset + PrimeTargetContext, or a cold AppendTargetContext re-prime).
    draft_backend_->Reset();
  }
}

void SpeculativeVerifier::ConfigureAdaptiveDraftPolicy() {
  ValidateStrictLookup(options_, draft_backend_.get());
  if (draft_backend_ != nullptr)
    draft_backend_->SetTargetRowLimit(target_executor_->MaxVerificationRows());
  options_.max_draft_tokens = std::max(options_.max_draft_tokens, 1U);
  options_.min_draft_tokens =
      std::clamp(options_.min_draft_tokens, 1U, options_.max_draft_tokens);
  options_.initial_draft_tokens =
      std::clamp(options_.initial_draft_tokens, options_.min_draft_tokens,
                 options_.max_draft_tokens);
  ResetAdaptiveDraftLength();
}

void SpeculativeVerifier::ResetAdaptiveDraftLength() noexcept {
  rolling_acceptance_.clear();
  current_draft_length_ = options_.initial_draft_tokens;
}

void SpeculativeVerifier::UpdateAdaptiveDraftLength(std::size_t accepted,
                                                    std::size_t drafted) {
  if (!options_.enable_adaptive_draft_length || drafted == 0) {
    return;
  }

  const float rate = static_cast<float>(accepted) / static_cast<float>(drafted);
  rolling_acceptance_.push_back(rate);
  if (rolling_acceptance_.size() > options_.rolling_window) {
    rolling_acceptance_.pop_front();
  }

  const float avg_rate = std::accumulate(rolling_acceptance_.begin(),
                                         rolling_acceptance_.end(), 0.0F) /
                         static_cast<float>(rolling_acceptance_.size());

  if (avg_rate > options_.target_acceptance_rate &&
      current_draft_length_ < options_.max_draft_tokens) {
    ++current_draft_length_;
  } else if (avg_rate < (options_.target_acceptance_rate * 0.5F) &&
             current_draft_length_ > options_.min_draft_tokens) {
    --current_draft_length_;
  }
}

tokenization::TokenId SpeculativeVerifier::AdvanceCommittedToken(
    tokenization::TokenId token, std::uint32_t position,
    bool skip_draft_upkeep) {
  const auto next = target_executor_->ForwardToken(token, position);
  if (!skip_draft_upkeep && draft_backend_ != nullptr &&
      draft_backend_->RequiresTargetHiddenStates()) {
    const auto hidden = target_executor_->CopyLastHidden();
    if (hidden.empty() || !draft_backend_->AppendTargetContext(
                              {.prompt_tokens = std::span(&token, 1),
                               .prompt_hidden_states = hidden,
                               .hidden_size = hidden.size(),
                               .first_token = next},
                              position)) {
      throw std::runtime_error("draft failed to append committed target token");
    }
  }
  return next;
}

SpeculativeVerifier::StepResult SpeculativeVerifier::VerifyStep(
    std::vector<tokenization::TokenId>& current_sequence, std::uint32_t cur_pos,
    tokenization::TokenId current_token, tokenization::TokenId eos_id) {
  return VerifyStep(current_sequence, cur_pos, current_token, eos_id,
                    std::numeric_limits<std::uint32_t>::max());
}

SpeculativeVerifier::StepResult SpeculativeVerifier::VerifyStep(
    std::vector<tokenization::TokenId>& current_sequence, std::uint32_t cur_pos,
    tokenization::TokenId current_token, tokenization::TokenId eos_id,
    std::uint32_t max_emitted_tokens) {
  return VerifyStep(current_sequence, cur_pos, current_token, eos_id,
                    max_emitted_tokens, 0.0F, nullptr);
}

SpeculativeVerifier::StepResult SpeculativeVerifier::VerifyStep(
    std::vector<tokenization::TokenId>& current_sequence, std::uint32_t cur_pos,
    tokenization::TokenId current_token, tokenization::TokenId eos_id,
    std::uint32_t max_emitted_tokens, float temperature,
    std::uint64_t* rng_state) {
  if (!std::isfinite(temperature) || temperature < 0.0F) {
    throw std::invalid_argument(
        "speculative temperature must be finite and nonnegative");
  }
  if (temperature > 0.0F && rng_state == nullptr) {
    throw std::invalid_argument("sampled speculation requires RNG state");
  }
  sampling::SamplingConfig config;
  config.temperature = temperature;
  config.seed = 0;
  sampling::SamplerState sampler(config, current_sequence);
  if (rng_state != nullptr) {
    sampler.SetRngState(*rng_state);
  }
  auto result = VerifyStep(current_sequence, cur_pos, current_token, eos_id,
                           max_emitted_tokens, sampler);
  if (rng_state != nullptr) {
    *rng_state = sampler.rng_state();
  }
  return result;
}

struct SpeculativeVerifier::PreparedStep {
  DraftProposal proposal;
  std::vector<tokenization::TokenId> inputs;
  std::vector<double> token_probabilities;
  std::optional<sampling::SamplerState> working_sampler;
  std::optional<StepResult> immediate;
  std::uint32_t position{0};
  tokenization::TokenId eos_id{0};
  bool logprobs{false};
  std::uint32_t logprobs_top_n{0};
  bool sampled{false};
  bool random_sampling{false};
  bool capture_hidden{false};
  bool capture_logits{false};
  bool target_only{false};
  std::uint32_t max_draft_tokens{0};
  std::uint32_t proposer_child{0};
  std::size_t chunk_limit{std::numeric_limits<std::size_t>::max()};
  std::size_t verified_rows{0};
  std::size_t accepted_count{0};
  std::size_t physical_width{1};
  /// One target report per accepted row, in row order, across chunks.
  std::vector<sampling::CapturedTokenLogprobs> row_logprobs;
};

SpeculativeVerifier::StepResult SpeculativeVerifier::VerifyStep(
    std::span<const tokenization::TokenId> current_sequence,
    std::uint32_t cur_pos, tokenization::TokenId current_token,
    tokenization::TokenId eos_id, std::uint32_t max_emitted_tokens,
    sampling::SamplerState& sampler) {
  sampler.config().Validate();
  if (!use_batched_verification_ &&
      (options_.strict_greedy_lookup
           ? StrictLookupCanPropose(sampler.config(),
                                    sampler.ForcedToken().has_value())
           : (sampler.config().can_use_unmodified_argmax() &&
              !sampler.ForcedToken().has_value()))) {
    return VerifySequentialStep(
        current_sequence, cur_pos, current_token, eos_id, max_emitted_tokens,
        sampler, sampler.logprobs_top_n(), sampler.logprobs_enabled());
  }
  auto prepared =
      PrepareStep({*this, current_sequence, cur_pos, current_token, eos_id,
                   max_emitted_tokens, sampler, sampler.logprobs_enabled(),
                   sampler.logprobs_top_n()});
  if (prepared.immediate.has_value()) {
    // An empty proposal from a live drafter is still a draft step.
    if (prepared.max_draft_tokens > 0) {
      TraceDraftStep(prepared.position, prepared.max_draft_tokens, 0, 0,
                     prepared.proposer_child);
    }
    return std::move(*prepared.immediate);
  }
  const auto verification = [&prepared, this] {
    CostTimer cost_verify(g_cost.verify_ms);
    return target_executor_->ForwardVerificationChunk(
        prepared.inputs, prepared.position, prepared.capture_hidden,
        prepared.capture_logits);
  }();
  auto result =
      ProcessVerificationChunk(prepared, std::move(verification), sampler);
  if (!result.has_value())
    throw std::logic_error("complete verification still requires target rows");
  return std::move(*result);
}

SpeculativeVerifier::PreparedStep SpeculativeVerifier::PrepareStep(
    const StepRequest& request, bool defer_target_only, bool defer_proposal) {
  request.sampler.config().Validate();
  if (request.max_emitted_tokens == 0) {
    throw std::invalid_argument(
        "speculative verification must emit at least one token");
  }
  PreparedStep prepared;
  prepared.position = request.position;
  prepared.eos_id = request.eos_id;
  prepared.logprobs = request.logprobs;
  prepared.logprobs_top_n = request.logprobs_top_n;
  prepared.random_sampling = request.sampler.config().uses_random_sampling();
  // A reasoning budget can force a token the target never predicts, so its
  // greedy rows go through the sampler like penalties and constraints. A
  // fired loop guard forces the same way, but only from the step it fires on:
  // until then the request keeps the raw-argmax path.
  const bool loop_guard_forced = request.sampler.ForcedToken().has_value();
  const bool otherwise_sampled =
      prepared.random_sampling ||
      request.sampler.config().penalties_enabled() ||
      request.sampler.config().constraint != nullptr ||
      request.sampler.config().reasoning_budget != nullptr;
  prepared.sampled = otherwise_sampled || loop_guard_forced;
  if (prepared.sampled)
    prepared.working_sampler.emplace(request.sampler);
  if (options_.strict_greedy_lookup) {
    // Only VerifySequentialStep may propose in this mode. Even a batched
    // caller must run the ordinary target forward and sampler immediately.
    prepared.max_draft_tokens = 0;
    PrepareTargetOnlyStep(prepared, request, false);
    return prepared;
  }
  const bool past_context_gate =
      options_.draft_context_limit != 0 &&
      request.position >= options_.draft_context_limit;
  prepared.max_draft_tokens =
      request.max_emitted_tokens > 1 && draft_backend_ != nullptr &&
              !past_context_gate &&
              (!prepared.sampled || draft_backend_->SupportsSampledProposals())
          ? std::min(std::max(current_draft_length_,
                              draft_backend_->ExtraDraftCapacity()),
                     request.max_emitted_tokens - 1)
          : 0;
  // draft_max_context: past the bound the drafter conditions on history it
  // was never trained on, so stop proposing and verify plain single tokens.
  if (prepared.max_draft_tokens > 0 && options_.draft_max_context > 0 &&
      request.position >= options_.draft_max_context) {
    prepared.max_draft_tokens = 0;
  }
  if (draft_backend_ != nullptr)
    draft_backend_->SetAdaptiveDraftLimit(current_draft_length_);
  if (UpkeepTraceEnabled() && prepared.sampled) {
    static std::atomic<bool> reported{false};
    if (!reported.exchange(true)) {
      const bool supports = draft_backend_ != nullptr &&
                            draft_backend_->SupportsSampledProposals();
      std::fprintf(stderr,
                   "speculative sampled trace max_draft=%u supports=%d\n",
                   prepared.max_draft_tokens, supports ? 1 : 0);
    }
  }
  // KAT-MTP: a draft backend with no lossless sampled proposals (the MTP
  // head) is dropped for every sampled, penalized or constrained request --
  // drafting is greedy-only, and SUPERROC_MTP_PMIN is never consulted on those
  // requests. Say so once instead of silently losing the speedup; /health
  // carries the same fact for a running server.
  if (otherwise_sampled && prepared.max_draft_tokens == 0 &&
      draft_backend_ != nullptr &&
      !draft_backend_->SupportsSampledProposals() &&
      request.max_emitted_tokens > 1) {
    static std::atomic<bool> reported{false};
    if (!reported.exchange(true)) {
      const std::string_view draft_name = draft_backend_->Name();
      std::fprintf(stderr,
                   "speculative: draft backend '%.*s' has no lossless "
                   "sampled proposals; sampled/penalized/constrained "
                   "requests run WITHOUT drafting (greedy-only p-min "
                   "gate; see /health)\n",
                   static_cast<int>(draft_name.size()), draft_name.data());
    }
  }
  if (prepared.max_draft_tokens == 0) {
    PrepareTargetOnlyStep(prepared, request, defer_target_only);
    return prepared;
  }
  if (defer_proposal)
    return prepared;
  auto& working_sampler =
      prepared.sampled ? *prepared.working_sampler : request.sampler;
  {
    CostTimer cost_draft(g_cost.draft_ms);
    prepared.proposal =
        prepared.random_sampling
            ? draft_backend_->ProposeSampled(
                  request.sequence, request.position, prepared.max_draft_tokens,
                  request.sampler.config().temperature,
                  working_sampler.mutable_rng_state())
            : draft_backend_->Propose(request.sequence, request.position,
                                      prepared.max_draft_tokens);
    if (g_cost.on) {
      g_cost.proposed += prepared.proposal.tokens.size();
    }
  }
  PrepareProposalVerification(prepared, request, defer_target_only);
  return prepared;
}

void SpeculativeVerifier::PrepareTargetOnlyStep(PreparedStep& prepared,
                                                const StepRequest& request,
                                                bool defer_target_only) {
  // A sampled request with no draft tokens (greedy-only drafter) runs the
  // plain target step: skip every drafter-side update (context projection /
  // rolling cache / injection). Greedy budget-1 steps keep today's upkeep
  // (pinned by TestConcurrentTargetOnlySteps). The drafter state for the next
  // greedy request is rebuilt the way a new request already rebuilds it
  // (Prime Reset + PrimeTargetContext, or a cold AppendTargetContext re-prime).
  const bool supports_sampled =
      draft_backend_ != nullptr && draft_backend_->SupportsSampledProposals();
  const bool skip_draft_upkeep =
      options_.strict_greedy_lookup ||
      (prepared.sampled && prepared.max_draft_tokens == 0 && !supports_sampled);
  if (UpkeepTraceEnabled() && skip_draft_upkeep) {
    std::fprintf(stderr,
                 "speculative upkeep skip prepare sampled=1 max_draft=0\n");
  }
  auto& working_sampler =
      prepared.sampled ? *prepared.working_sampler : request.sampler;
  if (defer_target_only) {
    prepared.target_only = true;
    prepared.inputs = {request.current_token};
    prepared.capture_hidden = !skip_draft_upkeep && draft_backend_ != nullptr &&
                              draft_backend_->RequiresTargetHiddenStates();
    prepared.capture_logits =
        (prepared.sampled || options_.retain_frontier_logits ||
         prepared.logprobs) &&
        !target_executor_->SupportsDeviceResidentSampling();
    return;
  }
  tokenization::TokenId next = 0;
  {
    CostTimer cost_ar(g_cost.ar_ms);
    next = AdvanceCommittedToken(request.current_token, request.position,
                                 skip_draft_upkeep);
    if (prepared.sampled && !working_sampler.CanSelectArgmax(next))
      next = target_executor_->SampleLastLogits(working_sampler);
    // Without sampling the device argmax publishes as-is; a banned one diverts
    // to the sampler instead, exactly as a forced token would.
    if (!prepared.sampled && working_sampler.IsBanned(next))
      next = target_executor_->SampleLastLogits(working_sampler);
  }
  if (g_cost.on) {
    ++g_cost.ar_steps;
  }
  std::vector<float> logits;
  if (options_.retain_frontier_logits) {
    const auto row = target_executor_->CopyLastLogits();
    logits.assign(row.begin(), row.end());
  }
  request.sampler.SetRngState(working_sampler.rng_state());
  ++stats_.total_verification_steps;
  ++stats_.total_emitted_tokens;
  prepared.immediate = StepResult{
      .emitted_tokens = {next},
      .next_token = next,
      .next_token_logits = std::move(logits),
      .hit_eos = IsStopToken(next, request.eos_id),
  };
  if (prepared.logprobs) {
    // The row that produced `next` is still the target's last row; capture
    // before any later forward replaces it.
    const auto row = target_executor_->CopyLastLogits();
    sampling::CapturedTokenLogprobs logged;
    logged.token = next;
    logged.logprob = std::numeric_limits<double>::quiet_NaN();
    if (!row.empty()) {
      logged =
          working_sampler.CaptureLogprobs(row, next, prepared.logprobs_top_n);
    }
    prepared.immediate->emitted_target_logprobs.push_back(std::move(logged));
  }
}

void SpeculativeVerifier::PrepareProposalVerification(
    PreparedStep& prepared, const StepRequest& request,
    bool defer_target_only) {
  prepared.proposer_child =
      draft_backend_ != nullptr ? draft_backend_->LastProposerChild() : 0U;
  const auto& proposal = prepared.proposal;
  if (proposal.tokens.empty()) {
    PrepareTargetOnlyStep(prepared, request, defer_target_only);
    return;
  }
  const std::size_t num_draft = proposal.tokens.size();
  if (num_draft > prepared.max_draft_tokens ||
      proposal.start_pos != request.position) {
    throw std::runtime_error("draft backend returned a malformed proposal");
  }
  const bool random_sampling = prepared.random_sampling;
  if (random_sampling && (proposal.candidates_per_token == 0 ||
                          proposal.candidates_per_token >
                              proposal.candidate_ids.size() / num_draft ||
                          proposal.candidate_ids.size() !=
                              num_draft * proposal.candidates_per_token ||
                          proposal.candidate_probabilities.size() !=
                              proposal.candidate_ids.size())) {
    throw std::runtime_error(
        "draft backend returned a malformed sampled proposal");
  }

  const auto proposal_row = [&](std::size_t row) {
    const std::size_t offset = row * proposal.candidates_per_token;
    return std::pair{
        std::span<const tokenization::TokenId>(
            proposal.candidate_ids.data() + offset,
            proposal.candidates_per_token),
        std::span<const float>(proposal.candidate_probabilities.data() + offset,
                               proposal.candidates_per_token),
    };
  };
  const auto draft_token_probability = [&](std::size_t row) {
    const auto [ids, probabilities] = proposal_row(row);
    const auto vocab_size = target_executor_->VocabularySize();
    double row_sum = 0.0;
    double token_probability = 0.0;
    for (std::size_t index = 0; index < ids.size(); ++index) {
      const float probability = probabilities[index];
      if (!std::isfinite(probability) || probability < 0.0F ||
          probability > 1.0F || (vocab_size != 0 && ids[index] >= vocab_size) ||
          std::find(ids.begin(), ids.begin() + index, ids[index]) !=
              ids.begin() + index) {
        throw std::runtime_error(
            "draft backend returned an invalid sampled candidate");
      }
      row_sum += probability;
      if (ids[index] == proposal.tokens[row]) {
        token_probability += probability;
      }
    }
    constexpr double probability_tolerance = 1e-5;
    if (std::abs(row_sum - 1.0) > probability_tolerance ||
        !(token_probability > 0.0)) {
      throw std::runtime_error(
          "draft backend returned an unnormalized sampled proposal");
    }
    return token_probability;
  };
  // Validate every row before advancing target state, including rows that
  // would otherwise go unchecked after an early rejection.
  auto& token_probabilities = prepared.token_probabilities;
  token_probabilities.resize(num_draft);
  if (random_sampling) {
    for (std::size_t row = 0; row < num_draft; ++row)
      token_probabilities[row] = draft_token_probability(row);
  }

  prepared.inputs.reserve(num_draft + 1);
  prepared.inputs.push_back(request.current_token);
  prepared.inputs.insert(prepared.inputs.end(), proposal.tokens.begin(),
                         proposal.tokens.end());
  prepared.capture_hidden = draft_backend_->RequiresTargetHiddenStates();
  // An armed request needs every examined target row on the host for its
  // logprobs report; device-resident rows arrive through
  // CopyVerificationLogits instead (see the row helper below).
  prepared.capture_logits = (prepared.sampled || prepared.logprobs) &&
                            !target_executor_->SupportsDeviceResidentSampling();
  target_executor_->SaveState(request.position);
}

std::optional<SpeculativeVerifier::StepResult>
SpeculativeVerifier::ProcessVerificationChunk(
    PreparedStep& prepared, VerificationChunkResult verification,
    sampling::SamplerState& sampler) {
  const auto& proposal = prepared.proposal;
  const auto& verification_inputs = prepared.inputs;
  const std::size_t num_draft = proposal.tokens.size();
  const auto cur_pos = prepared.position;
  const auto eos_id = prepared.eos_id;
  const bool capture_target_hidden = prepared.capture_hidden;
  const bool random_sampling = prepared.random_sampling;
  const bool device_resident_sampling =
      target_executor_->SupportsDeviceResidentSampling();
  const std::size_t chunk_begin = prepared.verified_rows;
  const std::size_t chunk_rows =
      std::min(prepared.chunk_limit, verification_inputs.size() - chunk_begin);
  const std::size_t chunk_end = chunk_begin + chunk_rows;
  auto& working_sampler =
      prepared.sampled ? *prepared.working_sampler : sampler;
  // A greedy word ban is stateful: an accepted draft that ends reasoning must
  // disarm the ban before the following rows are examined, exactly as
  // undrafted decoding does when the runner accepts each published token. The
  // caller accepts this step's emitted tokens afterwards, so the state
  // advances on a private copy and never on the caller's sampler. Greedy
  // sampling draws no random numbers, so the copy keeps the caller's RNG.
  std::optional<sampling::SamplerState> greedy_ban_sampler;
  if (!prepared.sampled && sampler.config().reasoning_word_ban != nullptr)
    greedy_ban_sampler.emplace(sampler);
  auto& row_sampler =
      greedy_ban_sampler.has_value() ? *greedy_ban_sampler : working_sampler;
  const bool armed = prepared.logprobs;
  // One examined target row, whatever the forward downloaded or the device
  // still stages. Consumed synchronously: the device span aliases executor
  // scratch reused by the next row fetch.
  const auto target_row_span = [&](std::size_t local_row) {
    if (!verification.logits.empty() && verification.vocab_size > 0 &&
        (local_row + 1) * verification.vocab_size <=
            verification.logits.size()) {
      return std::span<const float>(verification.logits)
          .subspan(local_row * verification.vocab_size,
                   verification.vocab_size);
    }
    if (device_resident_sampling) {
      return target_executor_->CopyVerificationLogits(local_row);
    }
    return std::span<const float>{};
  };
  // Reports one emitted token from its target row, before the corresponding
  // Accept, so the report matches the distribution the decision drew from.
  // Anything without a host row keeps a placeholder, so the report stays
  // parallel to the emitted tokens.
  const auto capture_emitted = [&](std::size_t local_row,
                                   tokenization::TokenId emitted) {
    sampling::CapturedTokenLogprobs logged;
    logged.token = emitted;
    logged.logprob = std::numeric_limits<double>::quiet_NaN();
    if (armed) {
      const auto row = target_row_span(local_row);
      if (!row.empty()) {
        logged =
            row_sampler.CaptureLogprobs(row, emitted, prepared.logprobs_top_n);
      }
    }
    prepared.row_logprobs.push_back(std::move(logged));
  };
  const auto& token_probabilities = prepared.token_probabilities;
  const auto proposal_row = [&](std::size_t row) {
    const auto offset = row * proposal.candidates_per_token;
    return std::pair{std::span(proposal.candidate_ids)
                         .subspan(offset, proposal.candidates_per_token),
                     std::span(proposal.candidate_probabilities)
                         .subspan(offset, proposal.candidates_per_token)};
  };
  if ((!prepared.sampled || prepared.target_only) &&
      verification.predictions.size() != chunk_rows) {
    throw std::runtime_error(
        "target executor returned an incomplete verification chunk");
  }
  if (prepared.capture_logits &&
      (verification.vocab_size == 0 ||
       verification.logits.size() != chunk_rows * verification.vocab_size)) {
    throw std::runtime_error(
        "target executor returned incomplete verification logits");
  }
  // Device drafter round: device rows satisfy the capture with an empty host
  // vector.
  const bool use_device_hidden = capture_target_hidden &&
                                 draft_backend_ != nullptr &&
                                 draft_backend_->SupportsDeviceTargetHidden() &&
                                 verification.hidden_device != nullptr;
  if (capture_target_hidden && verification.hidden_width == 0) {
    throw std::runtime_error(
        "target executor returned incomplete verification hidden states");
  }
  if (capture_target_hidden && !use_device_hidden &&
      verification.hidden_states.size() !=
          chunk_rows * verification.hidden_width) {
    throw std::runtime_error(
        "target executor returned incomplete verification hidden states");
  }
  const auto select_row = [&](std::size_t row) {
    // The target already computed these unmodified argmaxes. A legal greedy
    // candidate is also the exact masked argmax; only forbidden candidates,
    // penalties or random sampling need the full distribution.
    if (row < verification.predictions.size() &&
        working_sampler.CanSelectArgmax(verification.predictions[row]))
      return verification.predictions[row];
    // A banned raw argmax must never be emitted: download this one row and
    // select host-side with the ban masked. Unbanned steps keep their path
    // and never download here.
    if (row < verification.predictions.size() &&
        working_sampler.IsBanned(verification.predictions[row])) {
      const auto host_row = target_row_span(row);
      if (host_row.empty())
        throw std::runtime_error(
            "target executor did not retain a banned verification row");
      return working_sampler.Sample(host_row);
    }
    return device_resident_sampling
               ? target_executor_->SampleVerificationLogits(row,
                                                            working_sampler)
               : working_sampler.Sample(
                     std::span<const float>(verification.logits)
                         .subspan(row * verification.vocab_size,
                                  verification.vocab_size));
  };
  if (prepared.target_only) {
    target_executor_->FinishVerification();
    const auto prediction = verification.predictions.front();
    const bool supports_sampled =
        draft_backend_ != nullptr && draft_backend_->SupportsSampledProposals();
    if (UpkeepTraceEnabled() && prepared.sampled &&
        prepared.max_draft_tokens == 0 && !supports_sampled) {
      std::fprintf(stderr,
                   "speculative upkeep skip process sampled=1 max_draft=0\n");
    }
    // A sampled request with no draft tokens skips the drafter append (same
    // rule as PrepareTargetOnlyStep): a governor-paused greedy step still
    // appends, as does a greedy budget-1 tail step.
    // Device drafter round: device rows cover exactly this forward's chunk, so
    // the token span is sliced to the chunk when the device path runs; the host
    // path keeps today's full span.
    const std::size_t target_rows = chunk_end - chunk_begin;
    const bool use_device_append =
        use_device_hidden && target_rows == verification_inputs.size();
    const std::span<const tokenization::TokenId> verification_input_span(
        verification_inputs.data(), verification_inputs.size());
    if (capture_target_hidden &&
        !(prepared.sampled && prepared.max_draft_tokens == 0 &&
          !supports_sampled) &&
        !draft_backend_->AppendTargetContext(
            {.prompt_tokens =
                 use_device_append
                     ? verification_input_span.subspan(chunk_begin, target_rows)
                     : verification_input_span,
             .prompt_hidden_states =
                 use_device_append
                     ? std::span<const float>{}
                     : std::span<const float>(verification.hidden_states),
             .hidden_size = verification.hidden_width,
             .first_token = prediction,
             .hidden_device =
                 use_device_append ? verification.hidden_device : nullptr},
            cur_pos + static_cast<std::uint32_t>(use_device_append ? chunk_begin
                                                                   : 0))) {
      throw std::runtime_error("draft failed to append committed target token");
    }
    auto next = prediction;
    // A banned raw argmax is never emitted: sampled requests select through
    // the sampler, and a greedy request's armed word ban takes the same
    // masked selection of this row that the single-step target-only path
    // applies to its raw argmax.
    if (prepared.sampled || working_sampler.IsBanned(prediction))
      next = select_row(0);
    std::vector<float> logits;
    if (options_.retain_frontier_logits) {
      const auto row = prepared.capture_logits
                           ? std::span<const float>(verification.logits)
                                 .first(verification.vocab_size)
                           : target_executor_->CopyVerificationLogits(0);
      logits.assign(row.begin(), row.end());
    }
    if (armed)
      capture_emitted(0, next);
    sampler.SetRngState(working_sampler.rng_state());
    ++stats_.total_verification_steps;
    ++stats_.total_emitted_tokens;
    auto target_only_result = StepResult{.emitted_tokens = {next},
                                         .next_token = next,
                                         .next_token_logits = std::move(logits),
                                         .hit_eos = IsStopToken(next, eos_id)};
    if (armed) {
      target_only_result.emitted_target_logprobs =
          std::move(prepared.row_logprobs);
    }
    return target_only_result;
  }
  auto& accepted_count = prepared.accepted_count;
  tokenization::TokenId correction_token = 0;
  // Set when the loop already holds the correction token's report: an
  // accepted stop draft is reported before it enters the sampler's history.
  bool correction_reported = false;
  for (; accepted_count < std::min(num_draft, chunk_end); ++accepted_count) {
    const auto local_row = accepted_count - chunk_begin;
    if (!prepared.sampled) {
      correction_token = verification.predictions[local_row];
      // A drafted token equal to a banned target argmax is rejected: the
      // correction is the masked argmax of this row. Downloads one row, and
      // only for a banned step.
      if (row_sampler.IsBanned(correction_token)) {
        const auto host_row =
            target_executor_->CopyVerificationLogits(local_row);
        if (host_row.empty())
          throw std::runtime_error(
              "target executor did not retain a banned verification row");
        correction_token = row_sampler.Sample(host_row);
      }
      if (correction_token != proposal.tokens[accepted_count] ||
          IsStopToken(correction_token, eos_id)) {
        break;
      }
      if (armed)
        capture_emitted(local_row, proposal.tokens[accepted_count]);
      // Only the private copy advances: without a word ban the caller's
      // sampler stays untouched, exactly as before.
      if (greedy_ban_sampler.has_value())
        greedy_ban_sampler->Accept(proposal.tokens[accepted_count]);
      continue;
    }
    if (!random_sampling) {
      // Penalties change the target argmax after each committed token. Draft
      // proposals remain useful: verify against that same evolving AR history,
      // without drawing random numbers or constructing a proposal distribution.
      const auto target_token = select_row(local_row);
      if (target_token != proposal.tokens[accepted_count] ||
          IsStopToken(target_token, eos_id)) {
        correction_token = target_token;
        break;
      }
      if (armed)
        capture_emitted(local_row, target_token);
      working_sampler.Accept(target_token);
      continue;
    }
    const double draft_probability = token_probabilities[accepted_count];
    const auto [candidate_ids, candidate_probabilities] =
        proposal_row(accepted_count);
    if (device_resident_sampling) {
      // The device accepts inside the call, so report the draft from the
      // pre-call state; a rejection leaves the state untouched and only the
      // entry's token and logprob are refreshed below.
      if (armed)
        capture_emitted(local_row, proposal.tokens[accepted_count]);
      const auto decision = target_executor_->VerifySampledToken(
          local_row, proposal.tokens[accepted_count], candidate_ids,
          candidate_probabilities, draft_probability, working_sampler);
      if (decision.accepted) {
        if (IsStopToken(proposal.tokens[accepted_count], eos_id)) {
          correction_token = proposal.tokens[accepted_count];
          // The pre-call entry is this token's report, taken before the
          // device accepted it. The assembly below must not report it again
          // from the state after the accept.
          correction_reported = armed;
          break;
        }
        continue;
      }
      correction_token = decision.token;
      if (armed) {
        // The pre-call entry reported the draft from this row. Drop it so
        // the common assembly below reports the correction token exactly
        // once, like every other rejection path.
        prepared.row_logprobs.pop_back();
      }
      break;
    }

    const auto target_row = std::span<const float>(
        verification.logits.data() + (local_row * verification.vocab_size),
        verification.vocab_size);
    const auto target_distribution = working_sampler.Distribution(target_row);
    const double target_probability =
        target_distribution.probability(proposal.tokens[accepted_count]);
    if (working_sampler.Uniform() * draft_probability < target_probability) {
      if (armed)
        capture_emitted(local_row, proposal.tokens[accepted_count]);
      working_sampler.Accept(proposal.tokens[accepted_count]);
      if (IsStopToken(proposal.tokens[accepted_count], eos_id)) {
        correction_token = proposal.tokens[accepted_count];
        // Reported above, before the Accept; the assembly below must not
        // report it a second time.
        correction_reported = armed;
        break;
      }
      continue;
    }
    correction_token = target_distribution.SampleResidual(
        candidate_ids, candidate_probabilities,
        working_sampler.mutable_rng_state());
    break;
  }
  const bool complete = accepted_count < chunk_end;
  const std::size_t committed_input_count =
      complete ? accepted_count + 1 : chunk_end;
  if (capture_target_hidden) {
    // Only committed input rows reach the draft, in their original order.
    // Pending features remain private until this proposal receives feedback.
    for (std::size_t row = chunk_begin; row < committed_input_count; ++row) {
      if (use_device_hidden) {
        draft_backend_->UpdateTargetHiddenDevice(
            verification.hidden_device +
                ((row - chunk_begin) * verification.hidden_width),
            verification.hidden_width);
      } else {
        draft_backend_->UpdateTargetHidden(std::span<const float>(
            verification.hidden_states.data() +
                ((row - chunk_begin) * verification.hidden_width),
            verification.hidden_width));
      }
    }
  }
  prepared.verified_rows = chunk_end;
  if (!complete)
    return std::nullopt;
  target_executor_->FinishVerification();
  const auto correction_row_index = accepted_count - chunk_begin;
  if (accepted_count == num_draft) {
    if (!prepared.sampled) {
      correction_token = verification.predictions[correction_row_index];
      // The bonus row keeps the draft rows' rule above and the sequential
      // path's: a banned raw argmax is never emitted; the masked selection
      // of this one row replaces it. The stateful greedy ban above has
      // already advanced across the accepted drafts.
      if (row_sampler.IsBanned(correction_token)) {
        const auto host_row = target_row_span(correction_row_index);
        if (host_row.empty())
          throw std::runtime_error(
              "target executor did not retain a banned verification row");
        correction_token = row_sampler.Sample(host_row);
      }
    } else {
      correction_token = select_row(correction_row_index);
    }
  }

  std::vector<float> frontier;
  if (options_.retain_frontier_logits) {
    const auto row =
        prepared.capture_logits
            ? std::span<const float>(verification.logits)
                  .subspan(correction_row_index * verification.vocab_size,
                           verification.vocab_size)
            : target_executor_->CopyVerificationLogits(correction_row_index);
    frontier.assign(row.begin(), row.end());
  }
  if (chunk_end > committed_input_count) {
    CostTimer cost_book(g_cost.book_ms);
    target_executor_->RestoreState();
    target_executor_->CommitVerificationChunk(
        std::span<const tokenization::TokenId>(verification_inputs.data(),
                                               committed_input_count),
        cur_pos);
  }

  StepResult result;
  result.draft_count = num_draft;
  result.accepted_count = accepted_count;
  result.emitted_tokens.insert(
      result.emitted_tokens.end(), proposal.tokens.begin(),
      proposal.tokens.begin() + static_cast<std::ptrdiff_t>(accepted_count));
  result.emitted_tokens.push_back(correction_token);
  if (armed) {
    // The correction row's report, with every accepted row already
    // committed, unless the loop reported the token itself.
    if (!correction_reported) {
      capture_emitted(correction_row_index, correction_token);
    }
    result.emitted_target_logprobs = std::move(prepared.row_logprobs);
  }
  result.next_token = correction_token;
  result.next_token_logits = std::move(frontier);
  result.hit_eos = std::any_of(
      result.emitted_tokens.begin(), result.emitted_tokens.end(),
      [&](tokenization::TokenId token) { return IsStopToken(token, eos_id); });

  stats_.total_draft_tokens += num_draft;
  stats_.total_accepted_tokens += accepted_count;
  ++stats_.total_verification_steps;
  stats_.total_emitted_tokens += result.emitted_tokens.size();
  if (!draft_backend_->ProposalBypassesAdaptiveLength())
    UpdateAdaptiveDraftLength(accepted_count, num_draft);
  if (prepared.sampled)
    sampler.SetRngState(working_sampler.rng_state());
  {
    CostTimer cost_book(g_cost.book_ms);
    draft_backend_->AcceptFeedback(std::span<const tokenization::TokenId>(
                                       proposal.tokens.data(), accepted_count),
                                   correction_token);
  }
  if (g_cost.on) {
    ++g_cost.spec_steps;
    g_cost.accepted += accepted_count;
    if ((g_cost.spec_steps % 16) == 0) {
      CostRow(draft_backend_->Name());
    }
  }
  // The single-request path suppresses requested=0 rows (a target-only
  // step is not a draft step); the deferred path routes those steps
  // through here, so the row policy stays the same for a parity diff.
  if (prepared.max_draft_tokens > 0) {
    TraceDraftStep(prepared.position, prepared.max_draft_tokens, num_draft,
                   accepted_count, prepared.proposer_child);
  }
  return result;
}

std::vector<SpeculativeVerifier::StepResult> SpeculativeVerifier::VerifyBatch(
    std::span<const StepRequest> requests) {
  if (requests.size() == 1) {
    const auto& request = requests.front();
    return {request.verifier.VerifyStep(
        request.sequence, request.position, request.current_token,
        request.eos_id, request.max_emitted_tokens, request.sampler)};
  }
  std::vector<StepResult> result(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    requests[index].sampler.config().Validate();
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (&requests[previous].verifier == &requests[index].verifier)
        throw std::invalid_argument("verification batch repeats a session");
    }
  }
  std::vector<PreparedStep> prepared;
  prepared.reserve(requests.size());
  std::vector<std::size_t> prepared_indices;
  prepared_indices.reserve(requests.size());
  std::vector<speculative::DraftProposalRequest> draft_requests;
  draft_requests.reserve(requests.size());
  std::vector<std::size_t> draft_indices;
  draft_indices.reserve(requests.size());
  std::vector<TargetVerificationItem> items;
  items.reserve(requests.size());
  std::vector<std::size_t> indices;
  indices.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    auto& verifier = request.verifier;
    if (verifier.options_.strict_greedy_lookup) {
      result[index] = verifier.VerifyStep(
          request.sequence, request.position, request.current_token,
          request.eos_id, request.max_emitted_tokens, request.sampler);
      continue;
    }
    if (!verifier.use_batched_verification_ &&
        request.sampler.config().can_use_unmodified_argmax() &&
        !request.sampler.ForcedToken().has_value()) {
      request.sampler.config().Validate();
      result[index] = verifier.VerifySequentialStep(
          request.sequence, request.position, request.current_token,
          request.eos_id, request.max_emitted_tokens, request.sampler,
          request.sampler.logprobs_top_n(), request.sampler.logprobs_enabled());
      continue;
    }
    auto& step =
        prepared.emplace_back(verifier.PrepareStep(request, true, true));
    prepared_indices.push_back(index);
    if (step.max_draft_tokens > 0) {
      auto& sampler = step.sampled ? *step.working_sampler : request.sampler;
      draft_indices.push_back(prepared.size() - 1);
      draft_requests.push_back(
          {verifier.draft_backend_.get(), request.sequence, request.position,
           step.max_draft_tokens,
           step.random_sampling ? request.sampler.config().temperature : 0.0F,
           step.random_sampling ? sampler.mutable_rng_state() : nullptr});
    }
  }
  if (!draft_requests.empty()) {
    auto proposals =
        draft_requests.front().backend->ProposeBatch(draft_requests);
    if (proposals.size() != draft_requests.size())
      throw std::runtime_error("draft returned an incomplete proposal batch");
    for (std::size_t index = 0; index < proposals.size(); ++index) {
      const auto prepared_index = draft_indices[index];
      auto& step = prepared[prepared_index];
      const auto& request = requests[prepared_indices[prepared_index]];
      step.proposal = std::move(proposals[index]);
      request.verifier.PrepareProposalVerification(step, request, true);
    }
  }
  for (std::size_t prepared_index = 0; prepared_index < prepared.size();
       ++prepared_index) {
    auto& step = prepared[prepared_index];
    const auto index = prepared_indices[prepared_index];
    if (step.immediate.has_value()) {
      result[index] = std::move(*step.immediate);
      continue;
    }
    indices.push_back(prepared_index);
    const auto& stats = requests[index].verifier.stats_;
    if (stats.total_draft_tokens > 0 && stats.AcceptanceRate() < 0.5F &&
        !requests[index].verifier.target_executor_
             ->PrefersWholeBlockVerification())
      step.chunk_limit = 2;
  }
  // Proposals and all their RNG draws are already fixed. Verification can stop
  // after a private rejection without changing the draft policy or sampling.
  // High-acceptance requests keep full blocks; shorter chunks avoid discarded
  // suffix work for requests whose own observed acceptance is lower.
  while (!indices.empty()) {
    items.clear();
    for (const auto prepared_index : indices) {
      auto& step = prepared[prepared_index];
      // Small surviving groups cannot amortize another target pass.
      if (indices.size() < 4)
        step.chunk_limit = std::numeric_limits<std::size_t>::max();
      const auto index = prepared_indices[prepared_index];
      const auto tokens = std::span<const tokenization::TokenId>(step.inputs)
                              .subspan(step.verified_rows);
      items.push_back(
          {requests[index].verifier.target_executor_,
           tokens.first(std::min(tokens.size(), step.chunk_limit)),
           step.position + static_cast<std::uint32_t>(step.verified_rows),
           step.capture_hidden, step.capture_logits});
    }
    auto verification = items.front().executor->ForwardVerificationBatch(items);
    if (verification.chunks.size() != items.size())
      throw std::runtime_error(
          "target returned an incomplete verification batch");
    std::size_t remaining = 0;
    for (std::size_t chunk = 0; chunk < indices.size(); ++chunk) {
      const auto prepared_index = indices[chunk];
      auto& step = prepared[prepared_index];
      const auto index = prepared_indices[prepared_index];
      step.physical_width =
          std::max(step.physical_width, verification.physical_width);
      auto finished = requests[index].verifier.ProcessVerificationChunk(
          step, std::move(verification.chunks[chunk]), requests[index].sampler);
      if (finished.has_value()) {
        result[index] = std::move(*finished);
        result[index].physical_width = step.physical_width;
      } else {
        indices[remaining++] = prepared_index;
      }
    }
    indices.resize(remaining);
  }
  return result;
}

SpeculativeVerifier::StepResult SpeculativeVerifier::VerifySequentialStep(
    std::span<const tokenization::TokenId> current_sequence,
    std::uint32_t cur_pos, tokenization::TokenId current_token,
    tokenization::TokenId eos_id, std::uint32_t max_emitted_tokens,
    sampling::SamplerState& sampler, std::uint32_t logprobs_top_n,
    bool logprobs) {
  if (max_emitted_tokens == 0) {
    throw std::invalid_argument(
        "speculative verification must emit at least one token");
  }
  // Sequential verification only runs for requests the sampler leaves
  // untouched (greedy, unpenalized, unconstrained), so a default sampler
  // reproduces the exact target distribution for the logprobs report.
  sampling::SamplerState capture_sampler;
  const bool armed = logprobs;
  std::vector<sampling::CapturedTokenLogprobs> row_logprobs;
  const auto capture_row = [&](tokenization::TokenId emitted) {
    sampling::CapturedTokenLogprobs logged;
    logged.token = emitted;
    logged.logprob = std::numeric_limits<double>::quiet_NaN();
    if (armed) {
      const auto row = target_executor_->CopyLastLogits();
      if (!row.empty()) {
        logged = capture_sampler.CaptureLogprobs(row, emitted, logprobs_top_n);
      }
    }
    row_logprobs.push_back(std::move(logged));
  };
  // The context gate holds here too (see PrepareStep).
  const bool past_context_gate = options_.draft_context_limit != 0 &&
                                 cur_pos >= options_.draft_context_limit;
  const std::uint32_t max_draft_tokens =
      max_emitted_tokens > 1 && !past_context_gate
          ? std::min(draft_backend_ != nullptr
                         ? std::max(current_draft_length_,
                                    draft_backend_->ExtraDraftCapacity())
                         : current_draft_length_,
                     max_emitted_tokens - 1)
          : 0;
  // draft_max_context: same bound as PrepareStep, for the sequential route.
  std::uint32_t effective_max_draft_tokens = max_draft_tokens;
  if (effective_max_draft_tokens > 0 && options_.draft_max_context > 0 &&
      cur_pos >= options_.draft_max_context) {
    effective_max_draft_tokens = 0;
  }
  if (draft_backend_ == nullptr || effective_max_draft_tokens == 0) {
    tokenization::TokenId next = 0;
    {
      // Sequential verification only runs for untouched greedy requests, so a
      // budget-1 tail keeps today's upkeep (same rule as the batch path).
      CostTimer cost_ar(g_cost.ar_ms);
      next = AdvanceCommittedToken(current_token, cur_pos);
      // A banned raw argmax is never emitted: divert to the sampler the way
      // the batched target-only step does for its raw argmax.
      if (sampler.IsBanned(next))
        next = target_executor_->SampleLastLogits(sampler);
    }
    if (g_cost.on) {
      ++g_cost.ar_steps;
    }
    std::vector<float> next_logits;
    if (options_.retain_frontier_logits) {
      const auto logits = target_executor_->CopyLastLogits();
      next_logits.assign(logits.begin(), logits.end());
    }
    ++stats_.total_verification_steps;
    ++stats_.total_emitted_tokens;
    const bool hit_eos = IsStopToken(next, eos_id);
    auto ar_only_result =
        StepResult{.emitted_tokens = {next},
                   .accepted_count = 0,
                   .draft_count = 0,
                   .next_token = next,
                   .next_token_logits = std::move(next_logits),
                   .hit_eos = hit_eos};
    if (armed) {
      capture_row(next);
      ar_only_result.emitted_target_logprobs = std::move(row_logprobs);
    }
    return ar_only_result;
  }

  // 1. Propose draft tokens
  std::optional<speculative::DraftProposal> proposal_holder;
  {
    CostTimer cost_draft(g_cost.draft_ms);
    proposal_holder = draft_backend_->Propose(current_sequence, cur_pos,
                                              effective_max_draft_tokens);
    if (g_cost.on && proposal_holder.has_value()) {
      g_cost.proposed += proposal_holder->tokens.size();
    }
  }
  const auto proposal = std::move(*proposal_holder);
  const std::uint32_t proposer_child = draft_backend_->LastProposerChild();
  if (proposal.tokens.empty()) {
    // A governor pause or cold start keeps the drafter warm for the next
    // round: this empty proposal still carries draft tokens in max_draft.
    const auto next = [&]() {
      const auto token = AdvanceCommittedToken(current_token, cur_pos,
                                               /*skip_draft_upkeep=*/false);
      // A banned raw argmax is never emitted: divert to the sampler the way
      // the budget-1 early return above does.
      if (sampler.IsBanned(token))
        return target_executor_->SampleLastLogits(sampler);
      return token;
    }();
    std::vector<float> next_logits;
    if (options_.retain_frontier_logits) {
      const auto logits = target_executor_->CopyLastLogits();
      next_logits.assign(logits.begin(), logits.end());
    }
    ++stats_.total_verification_steps;
    ++stats_.total_emitted_tokens;
    const bool hit_eos = IsStopToken(next, eos_id);
    auto no_draft_result =
        StepResult{.emitted_tokens = {next},
                   .accepted_count = 0,
                   .draft_count = 0,
                   .next_token = next,
                   .next_token_logits = std::move(next_logits),
                   .hit_eos = hit_eos};
    if (armed) {
      capture_row(next);
      no_draft_result.emitted_target_logprobs = std::move(row_logprobs);
    }
    TraceDraftStep(cur_pos, effective_max_draft_tokens, 0, 0, proposer_child);
    return no_draft_result;
  }

  const std::size_t num_draft = proposal.tokens.size();
  const bool capture_target_hidden =
      draft_backend_->RequiresTargetHiddenStates();
  std::size_t accepted_count = 0;
  tokenization::TokenId correction_token = 0;
  std::vector<float> correction_logits;

  // Reference route: sequential transactional verification.
  std::vector<float> tentative_target_hidden;
  std::vector<float> committed_target_hidden;
  std::size_t target_hidden_width = 0;
  const auto append_target_hidden = [&](std::vector<float>& destination) {
    if (!capture_target_hidden) {
      return;
    }
    const auto hidden = target_executor_->CopyLastHidden();
    if (hidden.empty()) {
      throw std::runtime_error(
          "target executor did not capture a committed hidden state");
    }
    if (target_hidden_width == 0) {
      target_hidden_width = hidden.size();
    } else if (target_hidden_width != hidden.size()) {
      throw std::runtime_error(
          "target hidden-state width changed during verification");
    }
    destination.insert(destination.end(), hidden.begin(), hidden.end());
  };

  {
    CostTimer cost_book(g_cost.book_ms);
    target_executor_->SaveState(cur_pos);
  }
  std::vector<tokenization::TokenId> target_predictions;
  target_predictions.reserve(num_draft);

  // A banned prediction stops the forward loop like a mismatch: it is never
  // pushed or reported, and the correction below reports this row instead.
  bool banned_break = false;
  tokenization::TokenId input_token = current_token;
  std::uint32_t eval_pos = cur_pos;
  {
    CostTimer cost_verify(g_cost.verify_ms);
    for (std::size_t index = 0; index < num_draft; ++index) {
      const auto target_prediction =
          target_executor_->ForwardToken(input_token, eval_pos);
      append_target_hidden(tentative_target_hidden);
      if (sampler.IsBanned(target_prediction)) {
        banned_break = true;
        break;
      }
      // The row just produced this prediction; capture before the next
      // forward replaces it.
      if (armed)
        capture_row(target_prediction);
      target_predictions.push_back(target_prediction);
      if (target_prediction != proposal.tokens[index] ||
          IsStopToken(target_prediction, eos_id)) {
        break;
      }
      input_token = proposal.tokens[index];
      ++eval_pos;
    }
  }

  while (accepted_count < target_predictions.size() &&
         !IsStopToken(proposal.tokens[accepted_count], eos_id) &&
         target_predictions[accepted_count] ==
             proposal.tokens[accepted_count] &&
         !sampler.IsBanned(target_predictions[accepted_count])) {
    ++accepted_count;
  }

  // A banned device argmax is corrected with the masked argmax of its row.
  // Only a banned step downloads the row; every other step keeps the device
  // token. The row is still staged by the forward that produced it.
  const auto unbanned_correction = [&](tokenization::TokenId correction_token) {
    if (sampler.IsBanned(correction_token)) {
      const auto host_row = target_executor_->CopyLastLogits();
      if (host_row.empty())
        throw std::runtime_error(
            "target executor did not retain a banned correction row");
      return sampler.Sample(host_row);
    }
    return correction_token;
  };

  if (accepted_count == num_draft) {
    CostTimer cost_verify_tail(g_cost.verify_ms);
    correction_token = target_executor_->ForwardToken(input_token, eval_pos);
    correction_token = unbanned_correction(correction_token);
    if (options_.retain_frontier_logits) {
      const auto logits = target_executor_->CopyLastLogits();
      correction_logits.assign(logits.begin(), logits.end());
    }
    if (armed)
      capture_row(correction_token);
    append_target_hidden(tentative_target_hidden);
    committed_target_hidden = std::move(tentative_target_hidden);
  } else {
    CostTimer cost_book(g_cost.book_ms);
    target_executor_->RestoreState();
    tokenization::TokenId replay_input = current_token;
    std::uint32_t replay_pos = cur_pos;
    for (std::size_t index = 0; index < accepted_count; ++index) {
      (void)target_executor_->ForwardToken(replay_input, replay_pos, false);
      append_target_hidden(committed_target_hidden);
      replay_input = proposal.tokens[index];
      ++replay_pos;
    }
    correction_token =
        target_executor_->ForwardToken(replay_input, replay_pos, true);
    correction_token = unbanned_correction(correction_token);
    if (options_.retain_frontier_logits) {
      const auto logits = target_executor_->CopyLastLogits();
      correction_logits.assign(logits.begin(), logits.end());
    }
    // No capture here: the breaking loop iteration already reported this
    // row's prediction, and the deterministic replay reproduces it exactly.
    // Only the all-accepted tail above advances to a new row. A banned break
    // reported nothing, so the masked correction reports this row instead.
    if (armed && banned_break)
      capture_row(correction_token);
    append_target_hidden(committed_target_hidden);
  }

  if (capture_target_hidden) {
    if (target_hidden_width == 0 ||
        committed_target_hidden.size() % target_hidden_width != 0) {
      throw std::runtime_error(
          "committed target hidden-state capture is incomplete");
    }
    for (std::size_t offset = 0; offset < committed_target_hidden.size();
         offset += target_hidden_width) {
      draft_backend_->UpdateTargetHidden(std::span<const float>(
          committed_target_hidden.data() + offset, target_hidden_width));
    }
  }

  StepResult result;
  result.draft_count = num_draft;
  result.accepted_count = accepted_count;

  // Build emitted tokens: accepted draft tokens + correction token
  for (std::size_t i = 0; i < accepted_count; ++i) {
    result.emitted_tokens.push_back(proposal.tokens[i]);
  }
  result.emitted_tokens.push_back(correction_token);
  if (armed) {
    // One report per examined row: the accepted prefix plus the breaking
    // prediction (which the replay reproduces as the correction), or the
    // all-accepted tail's new row.
    result.emitted_target_logprobs = std::move(row_logprobs);
  }
  result.next_token = correction_token;
  result.next_token_logits = std::move(correction_logits);

  // Check EOS in emitted tokens
  for (const auto tok : result.emitted_tokens) {
    if (IsStopToken(tok, eos_id)) {
      result.hit_eos = true;
      break;
    }
  }

  // 6. Update stats and notify backend
  stats_.total_draft_tokens += num_draft;
  stats_.total_accepted_tokens += accepted_count;
  stats_.total_verification_steps += 1;
  stats_.total_emitted_tokens += result.emitted_tokens.size();

  if (!draft_backend_->ProposalBypassesAdaptiveLength())
    UpdateAdaptiveDraftLength(accepted_count, num_draft);

  {
    CostTimer cost_book(g_cost.book_ms);
    draft_backend_->AcceptFeedback(std::span<const tokenization::TokenId>(
                                       proposal.tokens.data(), accepted_count),
                                   correction_token);
  }
  if (g_cost.on) {
    ++g_cost.spec_steps;
    g_cost.accepted += accepted_count;
    if ((g_cost.spec_steps % 16) == 0) {
      CostRow(draft_backend_->Name());
    }
  }

  TraceDraftStep(cur_pos, effective_max_draft_tokens, num_draft, accepted_count,
                 proposer_child);
  return result;
}

std::size_t SpeculativeVerifierSnapshot::PayloadBytes() const noexcept {
  return (draft_snapshot_ != nullptr ? draft_snapshot_->PayloadBytes() : 0) +
         rolling_acceptance_.size() * sizeof(float) + sizeof(stats_) +
         sizeof(current_draft_length_);
}

std::size_t SpeculativeVerifierSnapshot::PersistentPayloadBytes() const {
  if (draft_snapshot_ == nullptr) {
    throw std::logic_error(
        "speculative verifier snapshot has no draft payload");
  }
  if (rolling_acceptance_.size() >
      std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)) {
    throw std::overflow_error("speculative verifier persistent size overflows");
  }
  const std::size_t rolling_bytes =
      rolling_acceptance_.size() * sizeof(std::uint32_t);
  return CheckedPersistentAdd(
      CheckedPersistentAdd(kVerifierPersistentHeaderBytes, rolling_bytes),
      draft_snapshot_->PersistentPayloadBytes());
}

std::size_t SpeculativeVerifierSnapshot::SerializePersistent(
    std::span<std::uint8_t> destination) const {
  const std::size_t expected_bytes = PersistentPayloadBytes();
  if (destination.size() != expected_bytes) {
    throw std::invalid_argument(
        "speculative verifier persistent destination size is invalid");
  }
  const std::size_t draft_payload_bytes =
      draft_snapshot_->PersistentPayloadBytes();
  const std::size_t rolling_bytes =
      rolling_acceptance_.size() * sizeof(std::uint32_t);
  const std::size_t draft_offset =
      CheckedPersistentAdd(kVerifierPersistentHeaderBytes, rolling_bytes);

  std::fill(destination.begin(), destination.end(), std::uint8_t{0});
  std::copy(kVerifierPersistentMagic.begin(), kVerifierPersistentMagic.end(),
            destination.begin());
  PutLittleEndian<std::uint32_t>(destination, 8, kVerifierPersistentVersion);
  PutLittleEndian<std::uint32_t>(
      destination, 12,
      static_cast<std::uint32_t>(kVerifierPersistentHeaderBytes));
  PutLittleEndian<std::uint64_t>(
      destination, 16, static_cast<std::uint64_t>(draft_payload_bytes));
  PutLittleEndian<std::uint64_t>(
      destination, 24, static_cast<std::uint64_t>(rolling_acceptance_.size()));
  PutLittleEndian<std::uint64_t>(
      destination, 32, static_cast<std::uint64_t>(stats_.total_draft_tokens));
  PutLittleEndian<std::uint64_t>(
      destination, 40,
      static_cast<std::uint64_t>(stats_.total_accepted_tokens));
  PutLittleEndian<std::uint64_t>(
      destination, 48,
      static_cast<std::uint64_t>(stats_.total_verification_steps));
  PutLittleEndian<std::uint64_t>(
      destination, 56, static_cast<std::uint64_t>(stats_.total_emitted_tokens));
  PutLittleEndian<std::uint32_t>(destination, 64, current_draft_length_);
  PutLittleEndian<std::uint64_t>(destination, 72,
                                 static_cast<std::uint64_t>(expected_bytes));

  std::size_t rolling_offset = kVerifierPersistentHeaderBytes;
  for (const float rate : rolling_acceptance_) {
    PutLittleEndian<std::uint32_t>(destination, rolling_offset,
                                   std::bit_cast<std::uint32_t>(rate));
    rolling_offset += sizeof(std::uint32_t);
  }
  const std::size_t written = draft_snapshot_->SerializePersistent(
      destination.subspan(draft_offset, draft_payload_bytes));
  if (written != draft_payload_bytes) {
    throw std::runtime_error(
        "draft persistent serializer returned the wrong byte count");
  }
  return destination.size();
}

std::size_t SpeculativeVerifier::SnapshotPayloadBytes() const {
  if (draft_backend_ == nullptr) {
    throw std::logic_error("speculative verifier has no draft backend to size");
  }
  std::size_t bytes = draft_backend_->SnapshotPayloadBytes();
  const auto checked_add = [&bytes](std::size_t value) {
    if (value > std::numeric_limits<std::size_t>::max() - bytes) {
      throw std::overflow_error("speculative snapshot size overflows");
    }
    bytes += value;
  };
  if (rolling_acceptance_.size() >
      std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::overflow_error("speculative snapshot size overflows");
  }
  checked_add(rolling_acceptance_.size() * sizeof(float));
  checked_add(sizeof(stats_));
  checked_add(sizeof(current_draft_length_));
  return bytes;
}

std::unique_ptr<SpeculativeVerifierSnapshot> SpeculativeVerifier::Snapshot()
    const {
  if (draft_backend_ == nullptr) {
    throw std::logic_error(
        "speculative verifier has no draft backend to snapshot");
  }
  auto snapshot = std::unique_ptr<SpeculativeVerifierSnapshot>(
      new SpeculativeVerifierSnapshot());
  snapshot->draft_snapshot_ = draft_backend_->Snapshot();
  snapshot->stats_ = stats_;
  snapshot->current_draft_length_ = current_draft_length_;
  snapshot->rolling_acceptance_ = rolling_acceptance_;
  return snapshot;
}

void SpeculativeVerifier::RestoreSnapshot(
    const SpeculativeVerifierSnapshot& snapshot) {
  if (draft_backend_ == nullptr || snapshot.draft_snapshot_ == nullptr) {
    throw std::invalid_argument("speculative verifier snapshot is incomplete");
  }
  const bool capture_hidden = draft_backend_->RequiresTargetHiddenStates();
  // The draft restores first: a multi-drafter backend re-derives its
  // request choice from the restored children, and the capture set staged
  // below must match that choice.
  draft_backend_->RestoreSnapshot(*snapshot.draft_snapshot_);
  const auto target_layer_ids = capture_hidden
                                    ? draft_backend_->TargetHiddenLayerIds()
                                    : std::span<const std::uint32_t>{};
  target_executor_->SetPromptHiddenCapture(capture_hidden, target_layer_ids);
  stats_ = snapshot.stats_;
  current_draft_length_ = snapshot.current_draft_length_;
  rolling_acceptance_ = snapshot.rolling_acceptance_;
}

void SpeculativeVerifier::RestorePersistentSnapshot(
    std::span<const std::uint8_t> payload) {
  if (draft_backend_ == nullptr) {
    throw std::logic_error(
        "speculative verifier has no draft backend to restore");
  }
  if (payload.size() < kVerifierPersistentHeaderBytes ||
      !std::equal(kVerifierPersistentMagic.begin(),
                  kVerifierPersistentMagic.end(), payload.begin()) ||
      GetLittleEndian<std::uint32_t>(payload, 8) !=
          kVerifierPersistentVersion ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kVerifierPersistentHeaderBytes ||
      GetLittleEndian<std::uint32_t>(payload, 68) != 0 ||
      GetLittleEndian<std::uint64_t>(payload, 80) != 0 ||
      GetLittleEndian<std::uint64_t>(payload, 88) != 0) {
    throw std::invalid_argument(
        "speculative verifier persistent header is invalid");
  }

  const std::size_t draft_payload_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 16));
  const std::size_t rolling_count =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 24));
  const auto total_draft_tokens = GetLittleEndian<std::uint64_t>(payload, 32);
  const auto total_accepted_tokens =
      GetLittleEndian<std::uint64_t>(payload, 40);
  const auto total_verification_steps =
      GetLittleEndian<std::uint64_t>(payload, 48);
  const auto total_emitted_tokens = GetLittleEndian<std::uint64_t>(payload, 56);
  const std::uint32_t current_draft_length =
      GetLittleEndian<std::uint32_t>(payload, 64);
  const std::size_t total_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 72));

  if (rolling_count >
          std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t) ||
      rolling_count > options_.rolling_window ||
      total_accepted_tokens > total_draft_tokens ||
      total_draft_tokens > std::numeric_limits<std::size_t>::max() ||
      total_accepted_tokens > std::numeric_limits<std::size_t>::max() ||
      total_verification_steps > std::numeric_limits<std::size_t>::max() ||
      total_emitted_tokens > std::numeric_limits<std::size_t>::max() ||
      current_draft_length < options_.min_draft_tokens ||
      current_draft_length > options_.max_draft_tokens ||
      total_bytes != payload.size()) {
    throw std::invalid_argument(
        "speculative verifier persistent metadata is invalid");
  }

  const std::size_t rolling_bytes = rolling_count * sizeof(std::uint32_t);
  const std::size_t draft_offset =
      CheckedPersistentAdd(kVerifierPersistentHeaderBytes, rolling_bytes);
  if (CheckedPersistentAdd(draft_offset, draft_payload_bytes) !=
      payload.size()) {
    throw std::invalid_argument(
        "speculative verifier persistent payload size is invalid");
  }

  std::deque<float> rolling_acceptance;
  std::size_t rolling_offset = kVerifierPersistentHeaderBytes;
  for (std::size_t index = 0; index < rolling_count; ++index) {
    const float rate = std::bit_cast<float>(
        GetLittleEndian<std::uint32_t>(payload, rolling_offset));
    if (!std::isfinite(rate) || rate < 0.0F || rate > 1.0F) {
      throw std::invalid_argument(
          "speculative verifier rolling acceptance is invalid");
    }
    rolling_acceptance.push_back(rate);
    rolling_offset += sizeof(std::uint32_t);
  }

  const bool capture_hidden = draft_backend_->RequiresTargetHiddenStates();
  // The draft restores first (see RestoreSnapshot): the staged capture set
  // must match the restored multi-drafter choice.
  draft_backend_->RestorePersistentSnapshot(
      payload.subspan(draft_offset, draft_payload_bytes));
  const auto target_layer_ids = capture_hidden
                                    ? draft_backend_->TargetHiddenLayerIds()
                                    : std::span<const std::uint32_t>{};
  target_executor_->SetPromptHiddenCapture(capture_hidden, target_layer_ids);
  stats_ = {
      .total_draft_tokens = static_cast<std::size_t>(total_draft_tokens),
      .total_accepted_tokens = static_cast<std::size_t>(total_accepted_tokens),
      .total_verification_steps =
          static_cast<std::size_t>(total_verification_steps),
      .total_emitted_tokens = static_cast<std::size_t>(total_emitted_tokens),
  };
  current_draft_length_ = current_draft_length;
  rolling_acceptance_ = std::move(rolling_acceptance);
}

std::vector<tokenization::TokenId> SpeculativeVerifier::Generate(
    std::span<const tokenization::TokenId> prompt_tokens,
    const models::GenerationOptions& options,
    const std::function<bool(tokenization::TokenId, std::string_view)>&
        on_token) {
  std::vector<tokenization::TokenId> output_tokens;
  if (prompt_tokens.empty()) {
    return output_tokens;
  }
  options.sampling.Validate();

  tokenization::TokenId first_token = Prime(prompt_tokens);
  sampling::SamplerState sampler(options.sampling, prompt_tokens);
  // A fresh sampler never reports a guard-forced token (firing needs accepted
  // generated tokens); the live check keeps this path honest if that changes.
  // A banned first token diverts the same way; the executor's post-check
  // keeps the correction masked.
  if (!options.sampling.can_use_unmodified_argmax() ||
      sampler.ForcedToken().has_value() || sampler.IsBanned(first_token)) {
    first_token = target_executor_->SampleLastLogits(sampler);
  }
  const auto eos_id = target_executor_->GetEosTokenId();
  if (options.max_new_tokens == 0 || IsStopToken(first_token, eos_id)) {
    return output_tokens;
  }

  std::vector<tokenization::TokenId> current_sequence(prompt_tokens.begin(),
                                                      prompt_tokens.end());
  current_sequence.push_back(first_token);
  std::uint32_t cur_pos = static_cast<std::uint32_t>(prompt_tokens.size());
  tokenization::TokenId next_token = first_token;

  output_tokens.push_back(first_token);
  sampler.Accept(first_token);
  if (on_token) {
    const auto piece = target_executor_->DecodeToken(first_token);
    if (!on_token(first_token, piece)) {
      return output_tokens;
    }
  }

  // Speculative decode generation loop.
  while (output_tokens.size() < options.max_new_tokens) {
    const auto remaining = options.max_new_tokens - output_tokens.size();
    const auto verification_budget =
        static_cast<std::uint32_t>(std::min<std::size_t>(
            remaining, std::numeric_limits<std::uint32_t>::max()));
    StepResult step_res = VerifyStep(current_sequence, cur_pos, next_token,
                                     eos_id, verification_budget, sampler);

    bool should_stop = false;
    for (const auto tok : step_res.emitted_tokens) {
      if (IsStopToken(tok, eos_id)) {
        should_stop = true;
        break;
      }

      output_tokens.push_back(tok);
      sampler.Accept(tok);
      current_sequence.push_back(tok);
      ++cur_pos;

      if (on_token) {
        const auto piece = target_executor_->DecodeToken(tok);
        if (!on_token(tok, piece)) {
          should_stop = true;
          break;
        }
      }

      if (output_tokens.size() >= options.max_new_tokens) {
        should_stop = true;
        break;
      }
    }

    if (should_stop || step_res.hit_eos) {
      break;
    }

    next_token = step_res.next_token;
  }

  return output_tokens;
}

tokenization::TokenId SpeculativeVerifier::ExtendPrompt(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position,
    bool compute_logits, std::uint32_t total_prompt_tokens) {
  if (tokens.empty() || position == 0) {
    throw std::invalid_argument(
        "prompt extension needs a nonempty retained prefix");
  }
  // Sampled requests on a greedy-only drafter skip the drafter prompt append
  // and its hidden capture, exactly as Prime does; nothing enters the drafter.
  const bool capture = prefill_draft_upkeep_allowed_ &&
                       draft_backend_ != nullptr &&
                       draft_backend_->RequiresTargetHiddenStates();
  const auto target_layer_ids = capture ? draft_backend_->TargetHiddenLayerIds()
                                        : std::span<const std::uint32_t>{};
  const std::uint32_t prompt_skip =
      capture ? PromptSkipTokens(*draft_backend_, position,
                                 static_cast<std::uint32_t>(tokens.size()),
                                 total_prompt_tokens)
              : 0U;
  // A chunk whose every row falls below the drafter's window boundary needs
  // no features; skip the target's device-to-host hidden capture for it.
  const bool chunk_capture = capture && prompt_skip < tokens.size();
  // Rows below position + prompt_skip are never read: copy only the rest
  // (absolute position, as Prime passes it).
  target_executor_->SetPromptHiddenCapture(chunk_capture, target_layer_ids,
                                           position + prompt_skip);
  const auto next =
      target_executor_->ForwardPromptSuffix(tokens, position, compute_logits);
  if (compute_logits && target_logits_hook_) {
    target_logits_hook_(next);
  }
  if (capture) {
    const auto hidden = target_executor_->GetPromptHiddenStates();
    const bool whole_chunk_skipped = prompt_skip == tokens.size();
    if (!whole_chunk_skipped &&
        (hidden.empty() || hidden.size() % tokens.size() != 0)) {
      throw std::runtime_error(
          "target executor did not capture complete prompt hidden states");
    }
    if (!draft_backend_->AppendTargetContext(
            {.prompt_tokens = tokens,
             .prompt_hidden_states = whole_chunk_skipped
                                         ? std::span<const float>{}
                                         : std::span<const float>(hidden),
             .hidden_size =
                 whole_chunk_skipped ? 0 : hidden.size() / tokens.size(),
             .first_token = next,
             .skip_tokens = prompt_skip},
            position)) {
      throw std::runtime_error("draft failed to append target prompt features");
    }
  }
  return next;
}

std::optional<std::size_t> SpeculativeVerifier::SnapshotPayloadBytesAt(
    std::uint32_t boundary, bool fresh_prompt) const {
  if (draft_backend_ == nullptr) {
    return std::nullopt;
  }
  const auto draft = draft_backend_->SnapshotPayloadBytesAt(boundary);
  if (!draft.has_value()) {
    return std::nullopt;
  }
  return *draft +
         (fresh_prompt ? 0U : rolling_acceptance_.size()) * sizeof(float) +
         sizeof(stats_) + sizeof(current_draft_length_);
}

tokenization::TokenId SpeculativeVerifier::PromptThrough(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position,
    std::uint32_t boundary, std::uint32_t total_prompt_tokens,
    const std::function<tokenization::TokenId()>& save_target,
    std::unique_ptr<SpeculativeVerifierSnapshot>* snapshot) {
  if (tokens.empty() || boundary <= position ||
      boundary >= position + tokens.size()) {
    throw std::invalid_argument("prompt checkpoint is outside the pass");
  }
  if (position == 0) {
    Reset();
    target_executor_->Reset();
  }
  // Sampled requests on a greedy-only drafter feed no prompt features to the
  // drafter (Prime / ExtendPrompt rule), so the boundary snapshot holds a
  // cold drafter like the dspark snapshot already does.
  const bool capture = prefill_draft_upkeep_allowed_ &&
                       draft_backend_ != nullptr &&
                       draft_backend_->RequiresTargetHiddenStates();
  const auto target_layer_ids = capture ? draft_backend_->TargetHiddenLayerIds()
                                        : std::span<const std::uint32_t>{};
  const auto head = tokens.first(boundary - position);
  const auto tail = tokens.subspan(boundary - position);
  const std::uint32_t head_skip =
      capture ? PromptSkipTokens(*draft_backend_, position,
                                 static_cast<std::uint32_t>(head.size()),
                                 total_prompt_tokens)
              : 0U;
  const std::uint32_t tail_skip =
      capture ? PromptSkipTokens(*draft_backend_, boundary,
                                 static_cast<std::uint32_t>(tail.size()),
                                 total_prompt_tokens)
              : 0U;
  const bool chunk_capture =
      capture && (head_skip < head.size() || tail_skip < tail.size());
  // The first row either part feeds to the drafter (absolute position);
  // rows below it are never read and are not copied.
  const std::uint32_t first_row =
      head_skip < head.size() ? position + head_skip : boundary + tail_skip;
  target_executor_->SetPromptHiddenCapture(chunk_capture, target_layer_ids,
                                           first_row);
  const tokenization::TokenId next =
      target_executor_->ForwardPromptSuffix(tokens, position, true);
  if (target_logits_hook_) {
    target_logits_hook_(next);
  }
  const tokenization::TokenId boundary_frontier = save_target();
  std::span<const float> hidden;
  std::size_t width = 0;
  if (chunk_capture) {
    hidden = target_executor_->GetPromptHiddenStates();
    if (hidden.empty() || hidden.size() % tokens.size() != 0) {
      throw std::runtime_error(
          "target executor did not capture complete prompt hidden states");
    }
    width = hidden.size() / tokens.size();
  }
  const auto feed = [&](std::span<const tokenization::TokenId> part,
                        std::uint32_t at, std::uint32_t skip,
                        tokenization::TokenId first) {
    const bool skipped = skip == part.size();
    const DraftTargetContext context{
        .prompt_tokens = part,
        .prompt_hidden_states =
            skipped
                ? std::span<const float>{}
                : hidden.subspan((at - position) * width, part.size() * width),
        .hidden_size = skipped ? 0 : width,
        .first_token = first,
        .skip_tokens = skip,
    };
    const bool fed = at == 0 ? draft_backend_->PrimeTargetContext(context)
                             : draft_backend_->AppendTargetContext(context, at);
    if (!fed) {
      throw std::runtime_error("draft failed to take target prompt features");
    }
  };
  if (capture) {
    feed(head, position, head_skip, boundary_frontier);
  }
  if (snapshot != nullptr)
    *snapshot = Snapshot();
  if (capture) {
    feed(tail, boundary, tail_skip, next);
  }
  return next;
}

tokenization::TokenId SpeculativeVerifier::Prime(
    std::span<const tokenization::TokenId> prompt_tokens, bool compute_logits,
    std::uint32_t total_prompt_tokens) {
  if (prompt_tokens.empty()) {
    throw std::invalid_argument("speculative prompt must not be empty");
  }
  Reset();
  target_executor_->Reset();
  if (g_cost.on) {
    g_cost.spec_steps = 0;
    g_cost.ar_steps = 0;
    g_cost.proposed = 0;
    g_cost.accepted = 0;
    g_cost.prime_tokens = 0;
    g_cost.draft_ms = 0.0;
    g_cost.verify_ms = 0.0;
    g_cost.book_ms = 0.0;
    g_cost.ar_ms = 0.0;
    g_cost.prime_ms = 0.0;
  }

  // A request that can receive no draft tokens (sampled on a greedy-only
  // drafter) never feeds the drafter at prefill: skip both the append and
  // the target's device-to-host hidden capture for this pass.
  const bool capture_hidden = prefill_draft_upkeep_allowed_ &&
                              draft_backend_ != nullptr &&
                              draft_backend_->RequiresTargetHiddenStates();
  const auto target_layer_ids = capture_hidden
                                    ? draft_backend_->TargetHiddenLayerIds()
                                    : std::span<const std::uint32_t>{};
  const std::uint32_t prompt_skip =
      capture_hidden
          ? PromptSkipTokens(*draft_backend_, 0U,
                             static_cast<std::uint32_t>(prompt_tokens.size()),
                             total_prompt_tokens)
          : 0U;
  // A chunk whose every row falls below the drafter's window boundary needs
  // no features; skip the target's device-to-host hidden capture for it.
  const bool capture = capture_hidden && prompt_skip < prompt_tokens.size();
  // The prime only consumes rows at/after the drafter window boundary; pass
  // it down so the target copies just those rows to the host.
  target_executor_->SetPromptHiddenCapture(capture, target_layer_ids,
                                           prompt_skip);
  const tokenization::TokenId first_token =
      target_executor_->ForwardPromptSuffix(prompt_tokens, 0, compute_logits);
  if (compute_logits && target_logits_hook_) {
    target_logits_hook_(first_token);
  }
  if (capture_hidden) {
    const auto prompt_hidden = target_executor_->GetPromptHiddenStates();
    const bool whole_chunk_skipped = prompt_skip == prompt_tokens.size();
    if (!whole_chunk_skipped &&
        (prompt_hidden.empty() ||
         (prompt_hidden.size() % prompt_tokens.size()) != 0)) {
      throw std::runtime_error(
          "target executor did not capture complete prompt hidden states");
    }
    const DraftTargetContext context{
        .prompt_tokens = prompt_tokens,
        .prompt_hidden_states = whole_chunk_skipped
                                    ? std::span<const float>{}
                                    : std::span<const float>(prompt_hidden),
        .hidden_size = whole_chunk_skipped
                           ? 0
                           : prompt_hidden.size() / prompt_tokens.size(),
        .first_token = first_token,
        .skip_tokens = prompt_skip,
    };
    bool primed = false;
    {
      CostTimer cost_prime(g_cost.prime_ms);
      primed = draft_backend_->PrimeTargetContext(context);
    }
    if (g_cost.on) {
      g_cost.prime_tokens += prompt_tokens.size();
    }
    if (!primed) {
      throw std::runtime_error("draft backend failed to prime target context");
    }
  }
  return first_token;
}

}  // namespace superroc::speculative
#endif  // defined(ENGINE_ENABLE_HIP)
