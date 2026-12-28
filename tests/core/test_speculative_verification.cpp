#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/core/json_constraint.hpp"
#include "src/core/sampling.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/core/speculative/speculative_verifier.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace {

using superroc::tokenization::TokenId;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

class ScriptedTargetExecutor final
    : public superroc::speculative::ISpeculativeTargetExecutor {
public:
  ScriptedTargetExecutor(
      std::vector<TokenId> generated_tokens, TokenId eos_id,
      TokenId endoftext_id = superroc::tokenization::kInvalidTokenId)
      : generated_tokens_(std::move(generated_tokens)),
        eos_id_(eos_id),
        endoftext_id_(endoftext_id) {}

  void Reset() noexcept override {
    prompt_.clear();
    prompt_hidden_.clear();
    last_hidden_.clear();
    state_.clear();
    saved_state_.clear();
    restore_count_ = 0;
  }

  TokenId ForwardPromptBatch(std::span<const TokenId> prompt_tokens) override {
    prompt_.assign(prompt_tokens.begin(), prompt_tokens.end());
    state_ = prompt_;
    prompt_hidden_.clear();
    for (const auto token : prompt_) {
      prompt_hidden_.push_back(static_cast<float>(token));
      prompt_hidden_.push_back(-static_cast<float>(token));
    }
    if (!prompt_.empty()) {
      last_hidden_ = {static_cast<float>(prompt_.back()),
                      -static_cast<float>(prompt_.back())};
    }
    if (generated_tokens_.empty()) {
      return eos_id_;
    }
    return generated_tokens_.front();
  }

  TokenId ForwardToken(TokenId token_id, std::uint32_t pos,
                       bool compute_logits) override {
    (void)compute_logits;
    Expect(pos == state_.size(), "target position must match committed state");
    Expect(pos >= prompt_.size(), "target position must follow the prompt");
    const std::size_t generated_index = pos - prompt_.size();
    state_.push_back(token_id);
    last_hidden_ = {static_cast<float>(token_id), static_cast<float>(pos)};
    if (generated_index + 1 < generated_tokens_.size()) {
      return generated_tokens_[generated_index + 1];
    }
    return eos_id_;
  }

  void SaveState(std::uint32_t valid_context) override {
    Expect(valid_context == state_.size(),
           "snapshot length must match committed target state");
    saved_state_ = state_;
  }

  void RestoreState() override {
    Expect(!saved_state_.empty(), "target state must be saved before restore");
    state_ = saved_state_;
    ++restore_count_;
  }

  void SetPromptHiddenCapture(bool enabled,
                              std::span<const std::uint32_t> target_layer_ids,
                              std::uint32_t first_row) override {
    (void)target_layer_ids;
    (void)first_row;
    hidden_capture_enabled_ = enabled;
  }

  std::span<const float> GetPromptHiddenStates() const noexcept override {
    return prompt_hidden_;
  }

  std::span<const float> CopyLastHidden() override { return last_hidden_; }

  TokenId GetEosTokenId() const noexcept override { return eos_id_; }
  bool IsStopToken(TokenId token) const noexcept override {
    return token == eos_id_ || token == endoftext_id_;
  }

  std::string_view DecodeToken(TokenId token_id) const noexcept override {
    (void)token_id;
    return "token";
  }

  [[nodiscard]] const std::vector<TokenId>& State() const noexcept {
    return state_;
  }

  [[nodiscard]] std::size_t RestoreCount() const noexcept {
    return restore_count_;
  }

  [[nodiscard]] bool HiddenCaptureEnabled() const noexcept {
    return hidden_capture_enabled_;
  }

private:
  std::vector<TokenId> generated_tokens_;
  TokenId eos_id_;
  TokenId endoftext_id_;
  std::vector<TokenId> prompt_;
  std::vector<float> prompt_hidden_;
  std::vector<float> last_hidden_;
  std::vector<TokenId> state_;
  std::vector<TokenId> saved_state_;
  std::size_t restore_count_{0};
  bool hidden_capture_enabled_{false};
};

class HiddenAwareDraftBackend final
    : public superroc::speculative::IDraftBackend {
public:
  [[nodiscard]] std::string_view Name() const noexcept override {
    return "HiddenAwareDraftBackend";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] bool PrimeTargetContext(
      const superroc::speculative::DraftTargetContext& context) override {
    ++prime_calls_;
    primed_prompt_.assign(context.prompt_tokens.begin(),
                          context.prompt_tokens.end());
    primed_hidden_.assign(context.prompt_hidden_states.begin(),
                          context.prompt_hidden_states.end());
    hidden_size_ = context.hidden_size;
    first_token_ = context.first_token;
    return context.hidden_size == 2 &&
           context.prompt_hidden_states.size() ==
               context.prompt_tokens.size() * context.hidden_size;
  }

  [[nodiscard]] superroc::speculative::DraftProposal Propose(
      std::span<const TokenId> prompt_tokens, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    (void)prompt_tokens;
    ++propose_calls_;
    superroc::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    if (max_tokens > 0) {
      proposal.tokens.push_back(11);
    }
    return proposal;
  }

  void AcceptFeedback(std::span<const TokenId> accepted,
                      TokenId correction_token) override {
    accepted_.assign(accepted.begin(), accepted.end());
    correction_token_ = correction_token;
  }

  void UpdateTargetHidden(std::span<const float> hidden) override {
    updated_hidden_.assign(hidden.begin(), hidden.end());
  }

  [[nodiscard]] bool AppendTargetContext(
      const superroc::speculative::DraftTargetContext& context,
      std::uint32_t position) override {
    ++append_calls_;
    return superroc::speculative::IDraftBackend::AppendTargetContext(context,
                                                                     position);
  }

  [[nodiscard]] std::size_t PrimeCalls() const noexcept { return prime_calls_; }
  [[nodiscard]] std::size_t AppendCalls() const noexcept {
    return append_calls_;
  }
  [[nodiscard]] std::size_t ProposeCalls() const noexcept {
    return propose_calls_;
  }

  [[nodiscard]] const std::vector<TokenId>& PrimedPrompt() const noexcept {
    return primed_prompt_;
  }
  [[nodiscard]] const std::vector<float>& PrimedHidden() const noexcept {
    return primed_hidden_;
  }
  [[nodiscard]] std::size_t HiddenSize() const noexcept { return hidden_size_; }
  [[nodiscard]] TokenId FirstToken() const noexcept { return first_token_; }
  [[nodiscard]] const std::vector<TokenId>& Accepted() const noexcept {
    return accepted_;
  }
  [[nodiscard]] TokenId CorrectionToken() const noexcept {
    return correction_token_;
  }
  [[nodiscard]] const std::vector<float>& UpdatedHidden() const noexcept {
    return updated_hidden_;
  }

private:
  std::vector<TokenId> primed_prompt_;
  std::vector<float> primed_hidden_;
  std::size_t hidden_size_{0};
  TokenId first_token_{0};
  std::vector<TokenId> accepted_;
  TokenId correction_token_{0};
  std::vector<float> updated_hidden_;
  std::size_t prime_calls_{0};
  std::size_t append_calls_{0};
  std::size_t propose_calls_{0};
};

class SampledTargetExecutor
    : public superroc::speculative::ISpeculativeTargetExecutor {
public:
  explicit SampledTargetExecutor(std::vector<float> target_logits,
                                 bool repeat_logits = false)
      : target_logits_(std::move(target_logits)),
        repeat_logits_(repeat_logits) {}

  void Reset() noexcept override {
    state_.clear();
    saved_state_.clear();
    last_logits_ = {0.0F, -INFINITY, -INFINITY};
  }

  TokenId ForwardPromptBatch(std::span<const TokenId> prompt_tokens) override {
    state_.assign(prompt_tokens.begin(), prompt_tokens.end());
    last_logits_ = {0.0F, -INFINITY, -INFINITY};
    return 0;
  }

  TokenId ForwardToken(TokenId token_id, std::uint32_t pos,
                       bool compute_logits) override {
    (void)compute_logits;
    Expect(pos == state_.size(), "sampled target position");
    state_.push_back(token_id);
    last_logits_ = state_.size() == 2 || repeat_logits_
                       ? target_logits_
                       : std::vector<float>{0.0F, -INFINITY, -INFINITY};
    return superroc::sampling::SampleLogits(last_logits_, 0.0F, nullptr);
  }

  void SaveState(std::uint32_t valid_context) override {
    Expect(valid_context == state_.size(), "sampled target snapshot boundary");
    saved_state_ = state_;
  }

  void RestoreState() override { state_ = saved_state_; }

  std::span<const float> CopyLastLogits() override { return last_logits_; }

  TokenId SampleLastLogits(superroc::sampling::SamplerState& sampler) override {
    ++sample_calls_;
    return ISpeculativeTargetExecutor::SampleLastLogits(sampler);
  }
  std::size_t SampleCalls() const noexcept { return sample_calls_; }

  std::size_t VocabularySize() const noexcept override {
    return target_logits_.size();
  }
  std::size_t StateSize() const noexcept { return state_.size(); }

  superroc::speculative::VerificationChunkResult ForwardVerificationChunk(
      std::span<const TokenId> tokens, std::uint32_t position,
      bool capture_hidden, bool capture_logits) override {
    verification_rows_ += tokens.size();
    ++verification_calls_;
    return ISpeculativeTargetExecutor::ForwardVerificationChunk(
        tokens, position, capture_hidden, capture_logits);
  }
  std::size_t VerificationRows() const noexcept { return verification_rows_; }
  std::size_t VerificationCalls() const noexcept { return verification_calls_; }

  superroc::speculative::TargetVerificationBatch ForwardVerificationBatch(
      std::span<const superroc::speculative::TargetVerificationItem> items)
      override {
    last_batch_size_ = items.size();
    return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
  }
  std::size_t LastBatchSize() const noexcept { return last_batch_size_; }

  TokenId GetEosTokenId() const noexcept override { return 99; }

  std::string_view DecodeToken(TokenId) const noexcept override {
    return "token";
  }

private:
  std::vector<float> target_logits_;
  bool repeat_logits_{false};
  std::size_t sample_calls_{0};
  std::size_t last_batch_size_{0};
  std::size_t verification_rows_{0};
  std::size_t verification_calls_{0};
  std::vector<float> last_logits_;
  std::vector<TokenId> state_;
  std::vector<TokenId> saved_state_;
};

// A sampled target that also serves 2-wide hidden states, so a hidden-aware
// greedy-only drafter (DSpark-shaped: needs target hidden states, no sampled
// proposals) can prime on it and its decode upkeep is observable.
class SampledHiddenTargetExecutor final : public SampledTargetExecutor {
public:
  using SampledTargetExecutor::SampledTargetExecutor;

  void Reset() noexcept override {
    SampledTargetExecutor::Reset();
    prompt_hidden_.clear();
    last_hidden_.clear();
  }

  TokenId ForwardPromptBatch(std::span<const TokenId> prompt_tokens) override {
    const TokenId first =
        SampledTargetExecutor::ForwardPromptBatch(prompt_tokens);
    prompt_hidden_.clear();
    for (const auto token : prompt_tokens) {
      prompt_hidden_.push_back(static_cast<float>(token));
      prompt_hidden_.push_back(-static_cast<float>(token));
    }
    if (!prompt_tokens.empty()) {
      last_hidden_ = {static_cast<float>(prompt_tokens.back()),
                      -static_cast<float>(prompt_tokens.back())};
    }
    return first;
  }

  TokenId ForwardToken(TokenId token_id, std::uint32_t pos,
                       bool compute_logits) override {
    const TokenId next =
        SampledTargetExecutor::ForwardToken(token_id, pos, compute_logits);
    last_hidden_ = {static_cast<float>(token_id), static_cast<float>(pos)};
    return next;
  }

  std::span<const float> GetPromptHiddenStates() const noexcept override {
    return prompt_hidden_;
  }

  std::span<const float> CopyLastHidden() override { return last_hidden_; }

  // Every row predicts the same here (`repeat_logits`).
  std::span<const float> CopyVerificationLogits(std::size_t) override {
    return CopyLastLogits();
  }

private:
  std::vector<float> prompt_hidden_;
  std::vector<float> last_hidden_;
};

class BinarySampledDraftBackend final
    : public superroc::speculative::IDraftBackend {
public:
  BinarySampledDraftBackend(float first_probability, float second_probability)
      : probabilities_{first_probability, second_probability} {}

  std::string_view Name() const noexcept override {
    return "BinarySampledDraftBackend";
  }

  superroc::speculative::DraftProposal Propose(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    superroc::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    if (max_tokens > 0) {
      proposal.tokens.push_back(probabilities_[0] >= probabilities_[1] ? 1 : 2);
    }
    return proposal;
  }

  superroc::speculative::DraftProposal ProposeSampled(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens, float, std::uint64_t* rng_state) override {
    superroc::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    if (max_tokens == 0) {
      return proposal;
    }
    proposal.candidates_per_token = 2;
    proposal.candidate_ids = {1, 2};
    proposal.candidate_probabilities.assign(probabilities_.begin(),
                                            probabilities_.end());
    proposal.tokens.push_back(
        superroc::sampling::Uniform(rng_state) < probabilities_[0] ? 1 : 2);
    return proposal;
  }

  bool SupportsSampledProposals() const noexcept override { return true; }

private:
  std::array<float, 2> probabilities_;
};

// Device-resident sampled executor: verification rows are scripted per
// forward and served through CopyVerificationLogits, while each accept or
// reject decision runs through the base-class default on the recorded rows.
// This drives the pre-call capture path of device-resident sampling.
class DeviceSampledTargetExecutor final : public SampledTargetExecutor {
public:
  explicit DeviceSampledTargetExecutor(std::vector<std::vector<float>> rows)
      : SampledTargetExecutor(
            rows.empty() ? std::vector<float>{0.0F, 0.0F, 0.0F} : rows.front(),
            true),
        scripted_rows_(std::move(rows)) {}

  void Reset() noexcept override {
    SampledTargetExecutor::Reset();
    recorded_rows_.clear();
  }

  TokenId ForwardToken(TokenId token_id, std::uint32_t pos,
                       bool compute_logits) override {
    const auto next =
        SampledTargetExecutor::ForwardToken(token_id, pos, compute_logits);
    recorded_rows_.push_back(recorded_rows_.size() < scripted_rows_.size()
                                 ? scripted_rows_[recorded_rows_.size()]
                                 : scripted_rows_.back());
    return next;
  }

  std::span<const float> CopyVerificationLogits(std::size_t row) override {
    return {recorded_rows_.at(row).data(), recorded_rows_.at(row).size()};
  }

  bool SupportsDeviceResidentSampling() const noexcept override { return true; }

private:
  std::vector<std::vector<float>> scripted_rows_;
  std::vector<std::vector<float>> recorded_rows_;
};

// Verification rows whose target argmaxes accept the whole proposal and then
// name a banned token as the bonus argmax. CopyVerificationLogits serves the
// same rows host-side, the way a device-resident executor does, so a banned
// argmax can be replaced by the row's masked selection.
class BannedBonusTargetExecutor final : public SampledTargetExecutor {
public:
  static const std::vector<std::vector<float>>& Rows() {
    static const std::vector<std::vector<float>> rows{
        {0.0F, 5.0F, 0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 5.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F, 5.0F, 4.0F},
    };
    return rows;
  }

  BannedBonusTargetExecutor()
      : SampledTargetExecutor(std::vector<float>(Rows().front().size(), 0.0F),
                              true) {}

  void Reset() noexcept override {
    SampledTargetExecutor::Reset();
    next_row_ = 0;
  }

  TokenId ForwardToken(TokenId token_id, std::uint32_t pos,
                       bool compute_logits) override {
    (void)SampledTargetExecutor::ForwardToken(token_id, pos, compute_logits);
    const auto& row = Rows()[std::min(next_row_, Rows().size() - 1)];
    ++next_row_;
    return static_cast<TokenId>(std::max_element(row.begin(), row.end()) -
                                row.begin());
  }

  std::span<const float> CopyVerificationLogits(std::size_t row) override {
    const auto& logits = Rows()[std::min(row, Rows().size() - 1)];
    return {logits.data(), logits.size()};
  }

  bool SupportsDeviceResidentSampling() const noexcept override { return true; }

private:
  std::size_t next_row_{0};
};

class FixedSampledDraftBackend final
    : public superroc::speculative::IDraftBackend {
public:
  explicit FixedSampledDraftBackend(
      superroc::speculative::DraftProposal proposal)
      : proposal_(std::move(proposal)) {}
  std::string_view Name() const noexcept override {
    return "FixedSampledDraft";
  }
  superroc::speculative::DraftProposal Propose(std::span<const TokenId>,
                                               std::uint32_t,
                                               std::uint32_t) override {
    return proposal_;
  }
  superroc::speculative::DraftProposal ProposeSampled(std::span<const TokenId>,
                                                      std::uint32_t,
                                                      std::uint32_t, float,
                                                      std::uint64_t*) override {
    return proposal_;
  }
  bool SupportsSampledProposals() const noexcept override { return true; }

  std::vector<superroc::speculative::DraftProposal> ProposeBatch(
      std::span<const superroc::speculative::DraftProposalRequest> requests)
      override {
    last_batch_size_ = requests.size();
    return IDraftBackend::ProposeBatch(requests);
  }
  std::size_t LastBatchSize() const noexcept { return last_batch_size_; }

private:
  superroc::speculative::DraftProposal proposal_;
  std::size_t last_batch_size_{0};
};

class PersistentDraftSnapshot final
    : public superroc::speculative::IDraftBackendSnapshot {
public:
  explicit PersistentDraftSnapshot(std::uint32_t marker) : marker_(marker) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return sizeof(marker_);
  }

  [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
    return sizeof(marker_);
  }

  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const override {
    if (destination.size() != sizeof(marker_)) {
      throw std::invalid_argument(
          "persistent draft test destination size is invalid");
    }
    for (std::size_t byte = 0; byte < sizeof(marker_); ++byte) {
      destination[byte] = static_cast<std::uint8_t>(marker_ >> (byte * 8U));
    }
    return destination.size();
  }

  [[nodiscard]] std::uint32_t Marker() const noexcept { return marker_; }

private:
  std::uint32_t marker_;
};

class PersistentDraftBackend final
    : public superroc::speculative::IDraftBackend {
public:
  PersistentDraftBackend(std::vector<TokenId> target_tokens,
                         std::size_t prompt_size)
      : target_tokens_(std::move(target_tokens)), prompt_size_(prompt_size) {}

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "PersistentDraftBackend";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    static constexpr std::array<std::uint32_t, 1> target_layers = {7};
    return target_layers;
  }

  [[nodiscard]] superroc::speculative::DraftProposal Propose(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    Expect(current_pos >= prompt_size_, "persistent draft position");
    ++marker_;
    superroc::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    const std::size_t target_start =
        static_cast<std::size_t>(current_pos) - prompt_size_ + 1U;
    if (target_start >= target_tokens_.size()) {
      return proposal;
    }
    const std::size_t count =
        std::min<std::size_t>(max_tokens, target_tokens_.size() - target_start);
    proposal.tokens.insert(
        proposal.tokens.end(),
        target_tokens_.begin() + static_cast<std::ptrdiff_t>(target_start),
        target_tokens_.begin() +
            static_cast<std::ptrdiff_t>(target_start + count));
    return proposal;
  }

  void AcceptFeedback(std::span<const TokenId> accepted,
                      TokenId correction_token) override {
    marker_ += static_cast<std::uint32_t>(accepted.size());
    marker_ ^= correction_token;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override {
    return sizeof(marker_);
  }

  [[nodiscard]] std::unique_ptr<superroc::speculative::IDraftBackendSnapshot>
  Snapshot() const override {
    return std::make_unique<PersistentDraftSnapshot>(marker_);
  }

  void RestoreSnapshot(
      const superroc::speculative::IDraftBackendSnapshot& snapshot) override {
    const auto* persistent =
        dynamic_cast<const PersistentDraftSnapshot*>(&snapshot);
    if (persistent == nullptr) {
      throw std::invalid_argument("persistent draft test snapshot type");
    }
    marker_ = persistent->Marker();
  }

  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override {
    if (payload.size() != sizeof(marker_)) {
      throw std::invalid_argument("persistent draft test payload size");
    }
    std::uint32_t restored = 0;
    for (std::size_t byte = 0; byte < sizeof(restored); ++byte) {
      restored |= static_cast<std::uint32_t>(payload[byte]) << (byte * 8U);
    }
    marker_ = restored;
  }

  [[nodiscard]] std::uint32_t Marker() const noexcept { return marker_; }

private:
  std::vector<TokenId> target_tokens_;
  std::size_t prompt_size_;
  std::uint32_t marker_{0};
};

superroc::models::GenerationOptions GenerationOptions(std::size_t max_tokens) {
  superroc::models::GenerationOptions options;
  options.max_new_tokens = max_tokens;
  return options;
}

void TestSpeculativeDraftBackendInterface() {
  std::vector<TokenId> pool = {101, 102, 103, 104};
  superroc::speculative::MockDraftBackend backend(pool);

  Expect(backend.Name() == "MockDraftBackend", "mock backend name");

  const std::vector<TokenId> prefix = {1, 2, 3};
  const auto proposal = backend.Propose(prefix, 3, 3);
  Expect(proposal.tokens == std::vector<TokenId>({101, 102, 103}),
         "mock proposal tokens");
  Expect(proposal.start_pos == 3, "mock proposal position");

  const std::vector<TokenId> accepted = {101, 102};
  backend.AcceptFeedback(accepted, 999);
}

void TestSpeculativeStats() {
  superroc::speculative::SpeculativeStats stats;
  Expect(stats.AcceptanceRate() == 0.0F, "empty acceptance rate");

  stats.total_draft_tokens = 10;
  stats.total_accepted_tokens = 8;
  Expect(std::abs(stats.AcceptanceRate() - 0.80F) < 1e-5F,
         "non-empty acceptance rate");
}

void TestStopTokensFollowTargetVocabulary() {
  const std::vector<TokenId> generated{10, 151643, 248044, 248046, 11, 37, 12};
  for (const bool batched : {false, true}) {
    ScriptedTargetExecutor target(generated, 900, 37);
    auto draft = std::make_unique<superroc::speculative::MockDraftBackend>(
        std::vector<TokenId>{151643, 248044, 248046, 11, 37, 12});
    superroc::speculative::SpeculativeOptions policy;
    policy.use_batched_verification = batched;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::move(draft), policy);
    const auto output = verifier.Generate(std::array<TokenId, 3>{1, 2, 3},
                                          GenerationOptions(16));
    Expect(output == std::vector<TokenId>({10, 151643, 248044, 248046, 11}),
           "verification emits foreign EOS IDs and stops at the target's "
           "additional end-of-text token");
  }
}

void TestFullAcceptanceProducesTargetBonusToken() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11, 12, 13}, eos_id);
  auto backend = std::make_unique<superroc::speculative::MockDraftBackend>(
      std::vector<TokenId>{11, 12});
  superroc::speculative::SpeculativeVerifier verifier(target,
                                                      std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto output = verifier.Generate(prompt, GenerationOptions(4));

  Expect(output == std::vector<TokenId>({10, 11, 12, 13}),
         "full acceptance must emit the target bonus token");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10, 11, 12}),
         "full acceptance target state");
  Expect(target.RestoreCount() == 0, "full acceptance must not roll back");
  Expect(!target.HiddenCaptureEnabled(),
         "plain draft backend must not capture target hidden states");
  Expect(verifier.GetStats().total_accepted_tokens == 2,
         "full acceptance statistics");
}

void TestDraftMaxContextStopsDrafting() {
  constexpr TokenId eos_id = 900;
  const std::vector<TokenId> generated{10, 11, 12, 13};
  const std::vector<TokenId> prompt{1, 2, 3};
  const std::vector<TokenId> expected{10, 11, 12, 13};
  for (const bool batched : {false, true}) {
    // Unlimited drafting still proposes once the prompt is primed.
    ScriptedTargetExecutor unlimited_target(generated, eos_id);
    superroc::speculative::SpeculativeOptions unlimited;
    unlimited.use_batched_verification = batched;
    superroc::speculative::SpeculativeVerifier unlimited_verifier(
        unlimited_target,
        std::make_unique<superroc::speculative::MockDraftBackend>(
            std::vector<TokenId>{11, 12}),
        unlimited);
    Expect(
        unlimited_verifier.Generate(prompt, GenerationOptions(8)) == expected,
        "unlimited speculative generation");
    Expect(unlimited_verifier.GetStats().total_draft_tokens > 0,
           "unlimited generation consults the drafter");

    // A cap every decode position already passes stops all drafting but must
    // emit exactly the plain target stream.
    ScriptedTargetExecutor capped_target(generated, eos_id);
    ScriptedTargetExecutor plain_target(generated, eos_id);
    superroc::speculative::SpeculativeOptions capped;
    capped.use_batched_verification = batched;
    capped.draft_max_context = 1;
    superroc::speculative::SpeculativeVerifier capped_verifier(
        capped_target,
        std::make_unique<superroc::speculative::MockDraftBackend>(
            std::vector<TokenId>{11, 12}),
        capped);
    superroc::speculative::SpeculativeVerifier plain_verifier(plain_target,
                                                              nullptr);
    const auto capped_output =
        capped_verifier.Generate(prompt, GenerationOptions(8));
    Expect(capped_output == expected, "capped speculative generation");
    Expect(
        capped_output == plain_verifier.Generate(prompt, GenerationOptions(8)),
        "capped drafting stays byte-exact with the plain target stream");
    Expect(capped_verifier.GetStats().total_draft_tokens == 0,
           "past the cap no draft tokens are proposed");
    Expect(
        capped_verifier.GetStats().total_emitted_tokens == capped_output.size(),
        "capped generation still emits every committed token");
  }
}

void TestHiddenAwareBackendReceivesCommittedTargetState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11, 12}, eos_id);
  auto backend = std::make_unique<HiddenAwareDraftBackend>();
  auto* backend_view = backend.get();
  superroc::speculative::SpeculativeVerifier verifier(target,
                                                      std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto output = verifier.Generate(prompt, GenerationOptions(3));

  Expect(output == std::vector<TokenId>({10, 11, 12}),
         "hidden-aware output must match greedy target");
  Expect(target.HiddenCaptureEnabled(),
         "hidden-aware backend enables target capture");
  Expect(backend_view->PrimedPrompt() == prompt,
         "hidden-aware backend receives prompt tokens");
  Expect(backend_view->PrimedHidden() ==
             std::vector<float>({1.0F, -1.0F, 2.0F, -2.0F, 3.0F, -3.0F}),
         "hidden-aware backend receives all prompt hidden states");
  Expect(backend_view->HiddenSize() == 2,
         "hidden-aware backend receives hidden width");
  Expect(backend_view->FirstToken() == 10,
         "hidden-aware backend receives first target token");
  Expect(backend_view->Accepted() == std::vector<TokenId>({11}),
         "hidden-aware backend receives accepted draft");
  Expect(backend_view->CorrectionToken() == 12,
         "hidden-aware backend receives target correction");
  Expect(backend_view->UpdatedHidden() == std::vector<float>({11.0F, 4.0F}),
         "hidden-aware backend receives latest committed target hidden");
}

void TestRetainedPrefixAdvanceUpdatesTargetAndDraftState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11}, eos_id);
  auto backend = std::make_unique<HiddenAwareDraftBackend>();
  auto* backend_view = backend.get();
  superroc::speculative::SpeculativeVerifier verifier(target,
                                                      std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  Expect(verifier.Prime(prompt) == 10,
         "retained-prefix test primes the target frontier");
  const auto next = verifier.AdvanceCommittedToken(42, 3);

  Expect(next == 11, "retained-prefix advance returns the next target token");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 42}),
         "retained-prefix advance commits the supplied suffix token");
  Expect(backend_view->UpdatedHidden() == std::vector<float>({42.0F, 3.0F}),
         "retained-prefix advance updates DFlash target features");
}

void TestPartialRejectionRestoresAndReplaysState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11, 12}, eos_id);
  auto backend = std::make_unique<superroc::speculative::MockDraftBackend>(
      std::vector<TokenId>{11, 99});
  superroc::speculative::SpeculativeVerifier verifier(target,
                                                      std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto current = verifier.Prime(prompt);
  std::vector<TokenId> sequence{1, 2, 3, current};
  const auto step = verifier.VerifyStep(sequence, 3, current, eos_id, 3);

  Expect(step.emitted_tokens == std::vector<TokenId>({11, 12}) &&
             step.accepted_count == 1 && step.draft_count == 2,
         "partial rejection must match greedy output");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10, 11}),
         "partial rejection target state");
  Expect(target.RestoreCount() == 1, "partial rejection must restore once");
}

void TestImmediateRejectionRestoresGreedyState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11}, eos_id);
  auto backend = std::make_unique<superroc::speculative::MockDraftBackend>(
      std::vector<TokenId>{99, 98});
  superroc::speculative::SpeculativeVerifier verifier(target,
                                                      std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto current = verifier.Prime(prompt);
  std::vector<TokenId> sequence{1, 2, 3, current};
  const auto step = verifier.VerifyStep(sequence, 3, current, eos_id, 3);

  Expect(step.emitted_tokens == std::vector<TokenId>({11}) &&
             step.accepted_count == 0 && step.draft_count == 2,
         "immediate rejection must match greedy output");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10}),
         "immediate rejection target state");
  Expect(target.RestoreCount() == 1, "immediate rejection must restore once");
}

void TestFirstPrefillTokenHonorsBudgetAndCallback() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11}, eos_id);
  auto backend = std::make_unique<superroc::speculative::MockDraftBackend>(
      std::vector<TokenId>{11});
  superroc::speculative::SpeculativeVerifier verifier(target,
                                                      std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};
  std::vector<TokenId> callback_tokens;

  const auto output = verifier.Generate(
      prompt, GenerationOptions(1), [&](TokenId token, std::string_view piece) {
        callback_tokens.push_back(token);
        Expect(piece == "token", "callback decoded token");
        return true;
      });

  Expect(output == std::vector<TokenId>({10}), "one-token output budget");
  Expect(callback_tokens == output, "first token callback");
  Expect(target.State() == prompt,
         "first token remains uncommitted until the next decode step");
}

void TestFirstPrefillEosIsNotEmitted() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({eos_id}, eos_id);
  auto backend = std::make_unique<superroc::speculative::MockDraftBackend>(
      std::vector<TokenId>{1});
  superroc::speculative::SpeculativeVerifier verifier(target,
                                                      std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};
  std::size_t callback_count = 0;

  const auto output = verifier.Generate(prompt, GenerationOptions(4),
                                        [&](TokenId, std::string_view) {
                                          ++callback_count;
                                          return true;
                                        });

  Expect(output.empty(), "prefill EOS must not be emitted");
  Expect(callback_count == 0, "prefill EOS callback");
  Expect(target.State() == prompt, "prefill EOS target state");
}

void TestFirstTokenUsesTargetSampler() {
  SampledTargetExecutor target({0.0F, -INFINITY, -INFINITY});
  superroc::speculative::SpeculativeVerifier verifier(target, nullptr);
  auto options = GenerationOptions(1);
  options.sampling.temperature = 0.8F;
  options.sampling.seed = 73;
  const std::vector<TokenId> prompt{1};
  const auto output = verifier.Generate(prompt, options);
  Expect(output == std::vector<TokenId>{0} && target.SampleCalls() == 1,
         "speculative prefill delegates to the same sampler as target decode");
}

void TestSampledSpeculationMatchesTargetDistribution() {
  constexpr std::size_t trials = 4096;
  constexpr double expected_second_probability = 0.75;
  std::size_t second_token_count = 0;
  std::size_t drafted_count = 0;

  for (std::uint64_t seed = 1; seed <= trials; ++seed) {
    SampledTargetExecutor target({-INFINITY, std::log(0.25F), std::log(0.75F)});
    auto backend = std::make_unique<BinarySampledDraftBackend>(0.80F, 0.20F);
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 1;
    options.min_draft_tokens = 1;
    options.initial_draft_tokens = 1;
    options.enable_adaptive_draft_length = false;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::move(backend), options);
    const std::vector<TokenId> prompt = {0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence = {prompt.front(), current};
    std::uint64_t rng_state = seed;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 99, 2, 1.0F, &rng_state);
    Expect(!result.emitted_tokens.empty(),
           "sampled speculation emits a target-distributed token");
    second_token_count += result.emitted_tokens.front() == 2 ? 1 : 0;
    drafted_count += result.draft_count;
  }

  const double observed = static_cast<double>(second_token_count) / trials;
  Expect(std::abs(observed - expected_second_probability) < 0.035,
         "lossless rejection sampling preserves the target distribution");
  Expect(drafted_count == trials,
         "positive-temperature verification continues to use drafts");
}

void TestDeviceSampledReportsMatchEmittedTokens() {
  // The correction token's report is appended exactly once: a rejected
  // draft's pre-call entry goes away and the common assembly reports the
  // correction. Reports stay parallel to emitted tokens on immediate
  // rejection, partial acceptance, and full acceptance with the bonus token.
  superroc::sampling::SamplingConfig config;
  config.temperature = 1.0F;
  config.seed = 7;
  config.logprobs = true;
  config.logprobs_top_n = 1;
  const std::vector<float> favor_zero = {0.0F, -INFINITY, -INFINITY};
  const std::vector<float> favor_one = {-INFINITY, 0.0F, -INFINITY};
  const auto sampled_proposal = [](std::vector<TokenId> tokens) {
    superroc::speculative::DraftProposal proposal;
    proposal.tokens = std::move(tokens);
    proposal.candidates_per_token = 2;
    for (std::size_t i = 0; i < proposal.tokens.size(); ++i) {
      proposal.candidate_ids.push_back(1);
      proposal.candidate_ids.push_back(2);
      proposal.candidate_probabilities.push_back(1.0F);
      proposal.candidate_probabilities.push_back(0.0F);
    }
    proposal.start_pos = 1;
    return proposal;
  };
  const auto run = [&](std::vector<std::vector<float>> rows,
                       superroc::speculative::DraftProposal proposal,
                       std::uint32_t max_emitted) {
    DeviceSampledTargetExecutor target(std::move(rows));
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::make_unique<FixedSampledDraftBackend>(std::move(proposal)),
        options);
    const std::vector<TokenId> prompt = {0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence = {prompt.front(), current};
    superroc::sampling::SamplerState sampler(config, sequence);
    auto step =
        verifier.VerifyStep(sequence, 1, current, 99, max_emitted, sampler);
    Expect(step.emitted_target_logprobs.size() == step.emitted_tokens.size(),
           "one logprobs report per emitted token");
    for (std::size_t i = 0; i < step.emitted_tokens.size(); ++i) {
      Expect(step.emitted_target_logprobs[i].token == step.emitted_tokens[i],
             "each report names its emitted token in order");
    }
    return step;
  };
  const auto rejected = run({favor_zero, favor_zero}, sampled_proposal({1}), 2);
  Expect(rejected.emitted_tokens == std::vector<TokenId>({0}) &&
             rejected.accepted_count == 0,
         "immediate device rejection emits the correction token");
  const auto partial =
      run({favor_one, favor_zero, favor_zero}, sampled_proposal({1, 1}), 3);
  Expect(partial.emitted_tokens == std::vector<TokenId>({1, 0}) &&
             partial.accepted_count == 1,
         "partial device acceptance emits the accepted draft plus correction");
  const auto bonus = run({favor_one, favor_one}, sampled_proposal({1}), 2);
  Expect(bonus.emitted_tokens == std::vector<TokenId>({1, 1}) &&
             bonus.accepted_count == 1,
         "full device acceptance emits the draft plus the bonus token");
  // An accepted draft that is the stop token ends the step with one report
  // for it, taken before the token entered the sampler's history: with a
  // presence penalty the two states give different values. A draft
  // probability of one half makes the acceptance certain.
  auto penalized = config;
  penalized.presence_penalty = 1.0F;
  const std::vector<float> tie = {0.0F, 0.0F, -INFINITY};
  for (const bool host_rows : {false, true}) {
    auto proposal = sampled_proposal({1, 1});
    std::fill(proposal.candidate_probabilities.begin(),
              proposal.candidate_probabilities.end(), 0.5F);
    SampledTargetExecutor host(tie, true);
    DeviceSampledTargetExecutor device({tie, tie});
    SampledTargetExecutor& target = host_rows ? host : device;
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::make_unique<FixedSampledDraftBackend>(std::move(proposal)),
        options);
    const std::vector<TokenId> prompt = {0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence = {prompt.front(), current};
    superroc::sampling::SamplerState sampler(penalized, sequence);
    superroc::sampling::SamplerState reference(penalized, sequence);
    const auto before = reference.CaptureLogprobs(tie, 1, 1);
    reference.Accept(1);
    const auto after = reference.CaptureLogprobs(tie, 1, 1);
    const auto stopped =
        verifier.VerifyStep(sequence, 1, current, 1, 3, sampler);
    Expect(stopped.emitted_tokens == std::vector<TokenId>({1}) &&
               stopped.hit_eos && stopped.emitted_target_logprobs.size() == 1,
           "an accepted stop token ends the step with one report");
    Expect(before.logprob != after.logprob &&
               stopped.emitted_target_logprobs.size() == 1 &&
               stopped.emitted_target_logprobs[0].logprob == before.logprob,
           "the stop token's report predates its acceptance");
  }
}

void TestFilteredSampledSpeculationMatchesTargetDistribution(
    bool top_k_one_with_floor = false) {
  constexpr std::size_t trials = 4096;
  const std::vector<float> target_logits = {-INFINITY, std::log(0.40F),
                                            std::log(0.60F)};
  superroc::sampling::SamplingConfig config;
  config.temperature = 0.8F;
  config.top_k = 2;
  config.top_p = 0.95F;
  config.min_p = 0.05F;
  config.min_keep = 1;
  config.repeat_penalty = 1.2F;
  config.repeat_last_n = 2;
  config.frequency_penalty = 0.1F;
  config.presence_penalty = 0.05F;
  if (top_k_one_with_floor) {
    config = {.temperature = 0.8F, .top_k = 1, .min_keep = 2};
  }
  Expect(config.uses_random_sampling(),
         "minimum candidate floor must preserve random sampling");

  const std::vector<TokenId> initial_sequence = {1, 0};
  const double expected_second_probability =
      superroc::sampling::BuildDistribution(target_logits, config,
                                            initial_sequence)
          .probability(2);
  std::size_t second_token_count = 0;
  std::size_t drafted_count = 0;

  for (std::uint64_t seed = 1; seed <= trials; ++seed) {
    SampledTargetExecutor target(target_logits);
    auto backend = std::make_unique<BinarySampledDraftBackend>(0.80F, 0.20F);
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 1;
    options.min_draft_tokens = 1;
    options.initial_draft_tokens = 1;
    options.enable_adaptive_draft_length = false;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::move(backend), options);
    const std::vector<TokenId> prompt = {1};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence = {prompt.front(), current};
    config.seed = static_cast<std::int64_t>(seed);
    superroc::sampling::SamplerState sampler(config, sequence);
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 99, 2, sampler);
    Expect(!result.emitted_tokens.empty(),
           "filtered speculation emits a target-distributed token");
    second_token_count += result.emitted_tokens.front() == 2 ? 1 : 0;
    drafted_count += result.draft_count;
  }

  const double observed = static_cast<double>(second_token_count) / trials;
  Expect(std::abs(observed - expected_second_probability) < 0.035,
         "filtered rejection sampling preserves the target distribution");
  Expect(drafted_count == trials,
         "top-k/top-p/min-p/penalty requests continue to use drafts");
}

void TestGreedyPenaltiesRetainSpeculationAndHistory() {
  for (int scenario = 0; scenario < 5; ++scenario) {
    const std::vector<float> logits = {-INFINITY, 2.0F, 1.8F};
    SampledTargetExecutor target(logits, true);
    superroc::speculative::DraftProposal proposal{
        .tokens = scenario == 0   ? std::vector<TokenId>{2, 1}
                  : scenario == 1 ? std::vector<TokenId>{1, 1}
                                  : std::vector<TokenId>{1, 2},
        .candidate_ids = {},
        .candidate_probabilities = {},
        .start_pos = 1,
    };
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::make_unique<FixedSampledDraftBackend>(proposal), options);
    const std::vector<TokenId> prompt{0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    superroc::sampling::SamplingConfig config;
    config.seed = 73;
    config.frequency_penalty = 0.6F;
    config.repeat_last_n = 2;
    superroc::sampling::SamplerState sampler(config, sequence);
    auto reference = sampler;
    const auto initial_rng = sampler.rng_state();
    const TokenId eos = scenario == 3 ? 2 : 99;
    const std::uint32_t budget = scenario == 4 ? 1 : 3;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, eos, budget, sampler);
    const std::size_t accepted = scenario == 0 || scenario == 4   ? 0
                                 : scenario == 1 || scenario == 3 ? 1
                                                                  : 2;
    Expect(result.draft_count == (scenario == 4 ? 0 : 2),
           "greedy penalties retain drafting unless the output budget is one");
    Expect(result.accepted_count == accepted,
           "penalty-adjusted argmax determines the accepted prefix");
    Expect(result.emitted_tokens.size() == accepted + 1,
           "greedy penalties emit accepted tokens and one correction");
    for (const auto token : result.emitted_tokens) {
      Expect(token == reference.Sample(logits),
             "every penalized speculative token equals sequential AR");
      reference.Accept(token);
    }
    Expect(result.hit_eos == (scenario == 3),
           "penalized verification stops at EOS");
    Expect(target.StateSize() == 2 + accepted,
           "rejected tokens and EOS are not committed to target state");
    Expect(sampler.rng_state() == initial_rng,
           "greedy penalized verification consumes no random draws");
    Expect(std::ranges::equal(sampler.history(), sequence),
           "tentative history is committed only by the caller");
  }
}

void TestGreedyReasoningBudgetForcesEndThroughVerification() {
  // Token 2 stands for </think>. The target never predicts it and the draft
  // never proposes it, so only the sampler's forced end can emit it.
  for (const std::size_t reasoning_budget : {0U, 1U, 2U, 5U}) {
    const std::vector<float> logits = {-INFINITY, 2.0F, 1.8F};
    SampledTargetExecutor target(logits, true);
    superroc::speculative::DraftProposal proposal{
        .tokens = {1, 1},
        .candidate_ids = {},
        .candidate_probabilities = {},
        .start_pos = 1,
    };
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::make_unique<FixedSampledDraftBackend>(proposal), options);
    const std::vector<TokenId> prompt{0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    superroc::sampling::SamplingConfig config;
    auto budget = std::make_shared<superroc::sampling::ReasoningBudget>();
    budget->tokens = reasoning_budget;
    budget->forced = {2};
    budget->ends = {2};
    config.reasoning_budget = budget;
    superroc::sampling::SamplerState sampler(config);
    auto reference = sampler;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 99, 3, sampler);
    Expect(result.draft_count == 2, "a greedy reasoning budget keeps drafting");
    Expect(!result.emitted_tokens.empty(),
           "budgeted verification emits at least one token");
    for (const auto token : result.emitted_tokens) {
      Expect(token == reference.Sample(logits),
             "every budgeted speculative token equals sequential AR");
      reference.Accept(token);
    }
    const bool forced = reasoning_budget < 3;
    Expect(forced == (result.emitted_tokens.back() == 2),
           "the reasoning end is emitted exactly when the budget is reached");
  }
}

void TestMalformedProposalDoesNotAdvanceTarget() {
  for (int kind = 0; kind < 7; ++kind) {
    SampledTargetExecutor target({-INFINITY, std::log(0.25F), std::log(0.75F)});
    superroc::speculative::DraftProposal proposal{
        .tokens = {1, 2},
        .candidate_ids = {1, 2, 1, 2},
        .candidate_probabilities = {0.8F, 0.2F, 0.8F, 0.2F},
        .candidates_per_token = 2,
        .start_pos = 1,
    };
    // Corrupt the second row: validation must happen even when verification
    // could reject the first token and never consume this row.
    switch (kind) {
      case 0:
        proposal.candidate_ids[2] = 2;
        break;
      case 1:
        proposal.candidate_ids[2] = 3;
        break;
      case 2:
        proposal.candidate_probabilities[2] = NAN;
        break;
      case 3:
        proposal.candidate_probabilities[2] = 0.799F;
        break;
      case 4:
        proposal.candidate_probabilities[2] = 1.0F;
        proposal.candidate_probabilities[3] = 0.0F;
        break;
      case 5:
        proposal.start_pos = 2;
        break;
      case 6:
        proposal.candidate_ids.pop_back();
        break;
    }
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::make_unique<FixedSampledDraftBackend>(std::move(proposal)),
        options);
    const std::vector<TokenId> prompt{0};
    const auto current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    std::uint64_t rng = 42;
    bool rejected = false;
    try {
      (void)verifier.VerifyStep(sequence, 1, current, 99, 3, 1.0F, &rng);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Expect(rejected && target.StateSize() == prompt.size(),
           "malformed sparse proposal must fail before target execution");
  }
}

void TestStopAndBudgetKeepExactFrontier() {
  for (const bool batched : {false, true}) {
    ScriptedTargetExecutor target({10, 11, 900, 12}, 900);
    auto backend = std::make_unique<superroc::speculative::MockDraftBackend>(
        std::vector<TokenId>{11, 900, 12});
    superroc::speculative::SpeculativeOptions options;
    options.use_batched_verification = batched;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::move(backend), options);
    const std::vector<TokenId> prompt{1, 2, 3};
    const auto current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{1, 2, 3, current};
    const auto result = verifier.VerifyStep(sequence, 3, current, 900, 4);
    Expect(result.emitted_tokens == std::vector<TokenId>({11, 900}) &&
               result.next_token == 900 && result.hit_eos,
           "greedy speculation must end at the first stop token");
    Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10, 11}),
           "a stop token and its suffix must remain uncommitted");
  }
  {
    SampledTargetExecutor target({-INFINITY, -INFINITY, 0});
    superroc::speculative::DraftProposal proposal{
        .tokens = {2, 1},
        .candidate_ids = {2, 1, 1, 2},
        .candidate_probabilities = {1, 0, 1, 0},
        .candidates_per_token = 2,
        .start_pos = 1,
    };
    superroc::speculative::SpeculativeOptions options;
    options.max_draft_tokens = options.initial_draft_tokens = 2;
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::make_unique<FixedSampledDraftBackend>(proposal), options);
    const std::vector<TokenId> prompt{0};
    const auto current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    std::uint64_t rng = 42;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 2, 3, 1.0F, &rng);
    Expect(result.emitted_tokens == std::vector<TokenId>({2}) &&
               result.next_token == 2 && result.hit_eos &&
               target.StateSize() == 2,
           "sampled speculation must stop before committing EOS or its suffix");
  }
  {
    ScriptedTargetExecutor target({10, 11, 12, 13, 14}, 900);
    auto backend = std::make_unique<superroc::speculative::MockDraftBackend>(
        std::vector<TokenId>{11, 12, 13});
    superroc::speculative::SpeculativeVerifier verifier(target,
                                                        std::move(backend));
    const std::vector<TokenId> prompt{1, 2, 3};
    const auto output = verifier.Generate(prompt, GenerationOptions(2));
    Expect(output == std::vector<TokenId>({10, 11}) &&
               target.State() == std::vector<TokenId>({1, 2, 3, 10}),
           "greedy generation must not commit beyond its output budget");
  }
}

void TestConcurrentTargetOnlySteps() {
  using namespace superroc::speculative;
  struct Observation {
    std::vector<TokenId> emitted;
    TokenId next;
    std::vector<float> logits;
    bool eos;
    std::uint64_t rng;
    std::size_t target_size;
    std::array<std::size_t, 4> counters;
    bool operator==(const Observation&) const = default;
  };
  for (int scenario = 0; scenario < 4; ++scenario) {
    const auto run = [&](bool batched) {
      std::vector<std::unique_ptr<SampledTargetExecutor>> targets;
      std::vector<std::unique_ptr<SpeculativeVerifier>> verifiers;
      std::vector<superroc::sampling::SamplerState> samplers;
      samplers.reserve(3);
      std::vector<TokenId> sequence{0, 0};
      std::vector<SpeculativeVerifier::StepRequest> requests;
      const FixedSampledDraftBackend* proposal_coordinator = nullptr;
      SpeculativeOptions options;
      options.max_draft_tokens = 2;
      options.initial_draft_tokens = 2;
      options.enable_adaptive_draft_length = false;
      options.use_batched_verification = true;
      options.retain_frontier_logits = true;
      for (std::size_t index = 0; index < 3; ++index) {
        targets.push_back(std::make_unique<SampledTargetExecutor>(
            std::vector<float>{-INFINITY, 0.4F, 0.2F}, true));
        std::unique_ptr<IDraftBackend> draft;
        if (index == 1) {
          DraftProposal empty;
          empty.start_pos = 1;
          auto fixed =
              std::make_unique<FixedSampledDraftBackend>(std::move(empty));
          proposal_coordinator = fixed.get();
          draft = std::move(fixed);
        } else {
          draft = std::make_unique<BinarySampledDraftBackend>(0.8F, 0.2F);
        }
        verifiers.push_back(std::make_unique<SpeculativeVerifier>(
            *targets.back(), std::move(draft), options));
        Expect(verifiers.back()->Prime(std::span(sequence).first(1)) == 0,
               "concurrent target-only prime");
        superroc::sampling::SamplingConfig config;
        config.seed = static_cast<std::int64_t>(73 + index);
        if (scenario == 1 || scenario == 2) {
          config.frequency_penalty = 0.6F;
          config.repeat_penalty = 1.1F;
          config.repeat_last_n = 2;
        }
        if (scenario == 2) {
          config.temperature = 0.8F;
          config.top_k = 2;
          config.top_p = 0.95F;
          config.min_p = 0.1F;
        }
        samplers.emplace_back(config, sequence);
        requests.push_back({*verifiers.back(), sequence, 1, 0,
                            scenario == 3 ? 1U : 99U, index == 0 ? 1U : 3U,
                            samplers.back()});
      }
      std::vector<SpeculativeVerifier::StepResult> results;
      if (batched) {
        results = SpeculativeVerifier::VerifyBatch(requests);
        Expect(targets.front()->LastBatchSize() == 3,
               "budget tails and empty proposals join normal verification");
        Expect(proposal_coordinator->LastBatchSize() == 2,
               "empty and sampled proposals share one independent draft batch");
      } else {
        for (const auto& request : requests) {
          results.push_back(request.verifier.VerifyStep(
              sequence, request.position, request.current_token, request.eos_id,
              request.max_emitted_tokens, request.sampler));
        }
      }
      std::vector<Observation> observations;
      for (std::size_t index = 0; index < results.size(); ++index) {
        const auto& result = results[index];
        const auto& stats = verifiers[index]->GetStats();
        Expect(std::ranges::equal(samplers[index].history(), sequence),
               "batched verification leaves committed history to its caller");
        Expect(result.accepted_count == stats.total_accepted_tokens &&
                   result.draft_count == stats.total_draft_tokens,
               "batched target-only result counters");
        observations.push_back(
            {result.emitted_tokens,
             result.next_token,
             result.next_token_logits,
             result.hit_eos,
             samplers[index].rng_state(),
             targets[index]->StateSize(),
             {stats.total_draft_tokens, stats.total_accepted_tokens,
              stats.total_verification_steps, stats.total_emitted_tokens}});
      }
      return observations;
    };
    Expect(run(true) == run(false),
           "batched tails retain isolated tokens, frontier, RNG and counters");
  }

  // A text to read comes out word for word, several words in a pass, each with
  // the number the target gave it, and the reply behind it is the target's.
  {
    SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    options.use_batched_verification = true;
    SampledTargetExecutor target({-INFINITY, 0.4F, 0.2F}, true);
    SpeculativeVerifier verifier(
        target, std::make_unique<BinarySampledDraftBackend>(0.5F, 0.5F),
        options);
    std::vector<TokenId> sequence{0, 0};
    Expect(verifier.Prime(std::span(sequence).first(1)) == 0, "read prime");
    superroc::sampling::SamplingConfig config;
    config.logprobs = true;
    config.given = std::make_shared<const std::vector<TokenId>>(
        std::vector<TokenId>{2, 1, 1, 2, 2, 2, 1, 2});
    superroc::sampling::SamplerState sampler(config, sequence);
    std::vector<TokenId> emitted;
    std::size_t passes = 0;
    while (emitted.size() < config.given->size()) {
      const auto left =
          static_cast<std::uint32_t>(config.given->size() - emitted.size());
      std::vector<SpeculativeVerifier::StepRequest> one{
          {verifier, sequence, static_cast<std::uint32_t>(sequence.size() - 1),
           sequence.back(), 99, left, sampler, true, 0}};
      const auto step = SpeculativeVerifier::VerifyBatch(one).front();
      ++passes;
      Expect(
          !step.emitted_tokens.empty() &&
              step.emitted_target_logprobs.size() == step.emitted_tokens.size(),
          "every read word has a number");
      for (std::size_t i = 0; i < step.emitted_tokens.size(); ++i) {
        const auto token = step.emitted_tokens[i];
        const double want =
            (token == 1 ? 0.4 : 0.2) - std::log(std::exp(0.4) + std::exp(0.2));
        Expect(std::abs(step.emitted_target_logprobs[i].logprob - want) < 1e-5,
               "the number is the target's");
        emitted.push_back(token);
        sequence.push_back(token);
        sampler.Accept(token);
      }
    }
    Expect(emitted == *config.given, "the text comes out as it is");
    Expect(passes < config.given->size(), "known words share a pass");
  }

  // A logit bias moves the target's choice, never the drafter's: what comes
  // out follows it, also for the words that were drafted without it.
  for (const bool batched : {false, true}) {
    for (const float temperature : {0.0F, 1.0F}) {
      for (const auto& [bias, want] :
           {std::pair{std::pair{TokenId{2}, 100.0F}, TokenId{2}},
            std::pair{std::pair{TokenId{1}, -100.0F}, TokenId{2}},
            std::pair{std::pair{TokenId{2}, -100.0F}, TokenId{1}}}) {
        SpeculativeOptions options;
        options.max_draft_tokens = 2;
        options.initial_draft_tokens = 2;
        options.enable_adaptive_draft_length = false;
        options.use_batched_verification = true;
        SampledTargetExecutor target({-INFINITY, 0.4F, 0.2F}, true);
        SpeculativeVerifier verifier(
            target, std::make_unique<BinarySampledDraftBackend>(0.5F, 0.5F),
            options);
        std::vector<TokenId> sequence{0, 0};
        Expect(verifier.Prime(std::span(sequence).first(1)) == 0, "bias prime");
        superroc::sampling::SamplingConfig config;
        config.temperature = temperature;
        config.seed = 3;
        config.logit_bias = std::make_shared<superroc::sampling::LogitBias>(
            superroc::sampling::LogitBias{{bias}});
        superroc::sampling::SamplerState sampler(config, sequence);
        std::vector<TokenId> emitted;
        while (emitted.size() < 12) {
          const auto position = static_cast<std::uint32_t>(sequence.size() - 1);
          SpeculativeVerifier::StepResult step;
          if (batched) {
            std::vector<SpeculativeVerifier::StepRequest> one{
                {verifier, sequence, position, sequence.back(), 99, 3,
                 sampler}};
            step = SpeculativeVerifier::VerifyBatch(one).front();
          } else {
            step = verifier.VerifyStep(sequence, position, sequence.back(), 99,
                                       3, sampler);
          }
          Expect(!step.emitted_tokens.empty(), "a biased step goes on");
          for (const auto token : step.emitted_tokens) {
            emitted.push_back(token);
            sequence.push_back(token);
            sampler.Accept(token);
          }
        }
        Expect(std::ranges::all_of(emitted,
                                   [&](auto token) { return token == want; }),
               "every word of a drafted reply follows the bias");
      }
    }
  }

  ScriptedTargetExecutor tail_target({10, 11, 12, 13}, 900);
  ScriptedTargetExecutor draft_target({10, 11, 12, 13}, 900);
  auto tail_backend = std::make_unique<HiddenAwareDraftBackend>();
  auto draft_backend = std::make_unique<HiddenAwareDraftBackend>();
  const auto* tail_view = tail_backend.get();
  const auto* draft_view = draft_backend.get();
  SpeculativeOptions options;
  options.use_batched_verification = true;
  SpeculativeVerifier tail(tail_target, std::move(tail_backend), options);
  SpeculativeVerifier draft(draft_target, std::move(draft_backend), options);
  std::vector<TokenId> sequence{1, 2, 3, 10};
  Expect(tail.Prime(std::span(sequence).first(3)) == 10 &&
             draft.Prime(std::span(sequence).first(3)) == 10,
         "hidden-aware concurrent prime");
  superroc::sampling::SamplerState tail_sampler, draft_sampler;
  const std::array<SpeculativeVerifier::StepRequest, 2> requests{{
      {tail, sequence, 3, 10, 900, 1, tail_sampler},
      {draft, sequence, 3, 10, 900, 3, draft_sampler},
  }};
  const auto results = SpeculativeVerifier::VerifyBatch(requests);
  Expect(
      results[0].emitted_tokens == std::vector<TokenId>{11} &&
          tail_target.State() == sequence &&
          tail_view->UpdatedHidden() == std::vector<float>({10, 3}) &&
          tail_view->Accepted().empty() && tail_view->CorrectionToken() == 0,
      "a target-only tail appends its committed hidden state without feedback");
  Expect(
      results[1].emitted_tokens == std::vector<TokenId>({11, 12}) &&
          draft_target.State() == std::vector<TokenId>({1, 2, 3, 10, 11}) &&
          draft_view->UpdatedHidden() == std::vector<float>({11, 4}) &&
          draft_view->Accepted() == std::vector<TokenId>{11} &&
          draft_view->CorrectionToken() == 12,
      "a mixed cohort retains the normal proposal's hidden state and feedback");
}

void TestConstrainedGreedyVerification() {
  using namespace superroc::speculative;
  using namespace superroc::sampling;
  for (const bool tool : {false, true}) {
    const std::vector<std::string> pieces{
        tool ? "<tool_call>{\"name\":\"f\",\"arguments\":{" : "{", "\"v\":1",
        tool ? "}}</tool_call>" : "}"};
    auto constraint = std::make_shared<TokenConstraint>();
    constraint->grammar = JsonConstraint::Compile(
        superroc::json::parse(
            R"({"type":"object","properties":{"v":{"type":"integer","const":1}},
                           "required":["v"],"additionalProperties":false})"),
        false);
    if (tool)
      constraint->grammar = JsonConstraint::WithTools(
          nullptr, {{"f", constraint->grammar}}, true, false);
    constraint->vocabulary = std::make_shared<ConstraintVocabulary>(
        pieces.size(), [&](std::uint32_t i) {
          return ConstraintVocabulary::Piece{pieces[i], false};
        });
    for (const auto width : {1U, 4U}) {
      for (const auto budget : {1U, 2U}) {
        for (const bool closing : {false, true}) {
          std::vector<std::unique_ptr<SampledTargetExecutor>> targets;
          std::vector<std::unique_ptr<SpeculativeVerifier>> verifiers;
          std::vector<SamplerState> samplers;
          std::vector<SpeculativeVerifier::StepRequest> requests;
          samplers.reserve(width);
          const std::vector<TokenId> prompt{0};
          const std::vector<TokenId> sequence{0, closing ? 1U : 0U};
          for (unsigned row = 0; row < width; ++row) {
            targets.push_back(std::make_unique<SampledTargetExecutor>(
                std::vector<float>{-20, 5, 1}, true));
            SpeculativeOptions options;
            options.use_batched_verification = true;
            verifiers.push_back(std::make_unique<SpeculativeVerifier>(
                *targets.back(),
                std::make_unique<BinarySampledDraftBackend>(0.9F, 0.1F),
                options));
            (void)verifiers.back()->Prime(prompt);
            samplers.emplace_back(SamplingConfig{.constraint = constraint});
            samplers.back().Accept(0);
            if (closing)
              samplers.back().Accept(1);
            requests.push_back({*verifiers.back(), sequence, 1, sequence.back(),
                                99, budget, samplers.back()});
          }
          const auto results = SpeculativeVerifier::VerifyBatch(requests);
          for (unsigned row = 0; row < width; ++row) {
            const auto expected = closing       ? std::vector<TokenId>{2}
                                  : budget == 1 ? std::vector<TokenId>{1}
                                                : std::vector<TokenId>{1, 2};
            Expect(results[row].emitted_tokens == expected,
                   "constrained verification checks both draft and bonus rows");
            Expect(results[row].accepted_count ==
                       (!closing && budget == 2 ? 1U : 0U),
                   "forbidden raw argmax must reject the draft");
            if (width == 1 && budget == 1 && !closing)
              Expect(targets[row]->SampleCalls() == 0,
                     "a legal argmax needs no mask, for tools and for JSON");
          }
        }
      }
    }
  }
}

void TestGreedyBonusRowHonorsTheWordBan() {
  using namespace superroc::speculative;
  using namespace superroc::sampling;
  // A greedy request with an armed word ban: every draft row is accepted, so
  // the bonus token is the last verification row's raw device argmax, which
  // is banned here and must come out as the row's masked argmax instead.
  BannedBonusTargetExecutor target;
  auto backend = std::make_unique<MockDraftBackend>(std::vector<TokenId>{1, 2});
  SpeculativeOptions options;
  options.use_batched_verification = true;
  options.max_draft_tokens = options.initial_draft_tokens = 2;
  options.enable_adaptive_draft_length = false;
  SpeculativeVerifier verifier(target, std::move(backend), options);
  const std::vector<TokenId> prompt{0};
  const auto primed = verifier.Prime(prompt);
  Expect(primed == 0, "the primed target repeats the fixture's first token");

  auto ban = std::make_shared<ReasoningWordBan>();
  ban->banned = {false, false, false, true, false};
  ban->ends = {99};
  SamplingConfig config;
  config.reasoning_word_ban = std::move(ban);
  SamplerState sampler(config, prompt);

  const std::vector<TokenId> sequence{0, primed};
  const auto step = verifier.VerifyStep(sequence, 1, primed, 99, 3, sampler);

  Expect(step.accepted_count == 2, "the fixture accepts the whole proposal");
  Expect(step.emitted_tokens.size() == 3,
         "the accepted drafts and the bonus token are all emitted");
  for (const auto token : step.emitted_tokens) {
    Expect(!sampler.IsBanned(token), "no emitted token may be banned");
  }
  Expect(step.emitted_tokens == std::vector<TokenId>({1, 2, 4}),
         "a banned bonus argmax is replaced by the row's masked argmax");
}

void TestAcceptedDraftDisarmsTheWordBan() {
  using namespace superroc::speculative;
  using namespace superroc::sampling;
  // The same fixture, but the ban ends at draft token 2: accepting it must
  // disarm the ban before the bonus row is examined. Undrafted decoding does
  // exactly that, because the runner accepts every published token and
  // AdvanceBan runs per token; drafting must stay lossless against it.
  const auto make_step = [](bool drafted, SamplerState& sampler) {
    BannedBonusTargetExecutor target;
    auto backend =
        std::make_unique<MockDraftBackend>(std::vector<TokenId>{1, 2});
    SpeculativeOptions options;
    options.use_batched_verification = true;
    options.max_draft_tokens = options.initial_draft_tokens = drafted ? 2 : 0;
    options.enable_adaptive_draft_length = false;
    SpeculativeVerifier verifier(target, std::move(backend), options);
    const std::vector<TokenId> prompt{0};
    const auto primed = verifier.Prime(prompt);
    Expect(primed == 0, "the primed target repeats the fixture's first token");
    std::vector<TokenId> emitted;
    std::vector<TokenId> sequence{0, primed};
    auto position = static_cast<std::uint32_t>(1);
    auto current = primed;
    for (int round = 0; round < 3; ++round) {
      // Undrafted steps publish one token per step, exactly like the plain
      // decode path; the runner accepts each selection before the next step.
      const auto budget = drafted ? 3 : 1;
      const auto step =
          verifier.VerifyStep(sequence, position, current, 99, budget, sampler);
      Expect(!step.emitted_tokens.empty(), "every step emits a token");
      for (const auto token : step.emitted_tokens) {
        emitted.push_back(token);
        sampler.Accept(token);
        sequence.push_back(token);
        ++position;
        current = token;
        if (emitted.size() == 3)
          return emitted;
      }
    }
    return emitted;
  };

  const auto build_config = []() {
    auto ban = std::make_shared<ReasoningWordBan>();
    ban->banned = {false, false, false, true, false};
    ban->ends = {2};
    SamplingConfig config;
    config.reasoning_word_ban = std::move(ban);
    return config;
  };

  // Reference: undrafted one-token steps see the ban disarm after token 2.
  SamplerState undrafted(build_config(), std::vector<TokenId>{0});
  const auto expected = make_step(false, undrafted);
  Expect(expected == std::vector<TokenId>({1, 2, 3}),
         "undrafted decoding emits the answer token after the ban ends");

  // Drafted: both draft tokens are accepted inside one step, so the bonus
  // row is examined while token 2 has already ended reasoning.
  SamplerState drafted(build_config(), std::vector<TokenId>{0});
  const auto step = make_step(true, drafted);
  const auto tokens = [](const std::vector<TokenId>& list) {
    std::string text;
    for (const auto token : list) {
      text += (text.empty() ? "" : ",");
      text += std::to_string(token);
    }
    return text;
  };
  Expect(step == expected,
         "drafting must match undrafted decoding when a draft ends the ban: "
         "undrafted {" +
             tokens(expected) + "} drafted {" + tokens(step) + "}");
}

void TestBatchedTargetOnlyHonorsTheWordBan() {
  using namespace superroc::speculative;
  using namespace superroc::sampling;
  // A target row whose raw argmax is banned while its runner-up is legal.
  class BannedArgmaxTarget final : public ISpeculativeTargetExecutor {
  public:
    void Reset() noexcept override {
      state_.clear();
      saved_.clear();
    }
    TokenId ForwardPromptBatch(
        std::span<const TokenId> prompt_tokens) override {
      state_.assign(prompt_tokens.begin(), prompt_tokens.end());
      return 0;
    }
    TokenId ForwardToken(TokenId, std::uint32_t pos, bool) override {
      Expect(pos == state_.size(),
             "target position must match committed state");
      state_.push_back(0);
      return 3;
    }
    void SaveState(std::uint32_t valid_context) override {
      Expect(valid_context == state_.size(),
             "snapshot length must match committed target state");
      saved_ = state_;
    }
    void RestoreState() override { state_ = saved_; }
    TokenId GetEosTokenId() const noexcept override { return 99; }
    std::string_view DecodeToken(TokenId) const noexcept override {
      return "token";
    }
    std::span<const float> CopyLastLogits() override { return row_; }
    std::span<const float> CopyVerificationLogits(std::size_t) override {
      return row_;
    }
    bool SupportsDeviceResidentSampling() const noexcept override {
      return true;
    }

  private:
    std::vector<TokenId> state_;
    std::vector<TokenId> saved_;
    std::vector<float> row_{0.0F, 0.0F, 0.0F, 5.0F, 4.0F};
  };

  auto ban = std::make_shared<ReasoningWordBan>();
  ban->banned = {false, false, false, true, false};
  ban->ends = {99};
  SamplingConfig config;
  config.reasoning_word_ban = std::move(ban);

  // Two greedy requests with a one-token budget: no draft rows, so both run
  // as target-only steps inside one verification batch. The same request
  // alone leaves the batch and runs the single-step target-only path, which
  // masks a banned argmax; the batched step must publish the same token.
  const auto step_tokens = [&](std::size_t width) {
    std::vector<std::unique_ptr<BannedArgmaxTarget>> targets;
    std::vector<std::unique_ptr<SpeculativeVerifier>> verifiers;
    std::vector<SamplerState> samplers;
    std::vector<SpeculativeVerifier::StepRequest> requests;
    // The requests hold sampler references: reserve before filling.
    targets.reserve(width);
    verifiers.reserve(width);
    samplers.reserve(width);
    requests.reserve(width);
    const std::vector<TokenId> prompt{0};
    const std::vector<TokenId> sequence{0, 0};
    for (std::size_t index = 0; index < width; ++index) {
      targets.push_back(std::make_unique<BannedArgmaxTarget>());
      SpeculativeOptions options;
      options.use_batched_verification = true;
      verifiers.push_back(std::make_unique<SpeculativeVerifier>(
          *targets.back(),
          std::make_unique<MockDraftBackend>(std::vector<TokenId>{}), options));
      Expect(verifiers.back()->Prime(prompt) == 0, "the target-only prime");
      samplers.emplace_back(config, prompt);
      requests.push_back({*verifiers.back(), sequence, 1, sequence.back(), 99,
                          1, samplers.back()});
    }
    std::vector<TokenId> emitted;
    for (const auto& result : SpeculativeVerifier::VerifyBatch(requests)) {
      Expect(result.emitted_tokens.size() == 1,
             "a one-token step emits exactly one token");
      Expect(!samplers.front().IsBanned(result.emitted_tokens.front()),
             "no emitted token may be banned, got " +
                 std::to_string(result.emitted_tokens.front()));
      emitted.push_back(result.emitted_tokens.front());
    }
    return emitted;
  };

  const auto alone = step_tokens(1);
  Expect(alone == std::vector<TokenId>({4}),
         "the single request replaces its banned argmax");
  const auto batched = step_tokens(2);
  Expect(batched == std::vector<TokenId>(batched.size(), alone.front()),
         "every batched target-only step must match the single request: "
         "alone {" +
             std::to_string(alone.front()) + "} batched {" +
             std::to_string(batched.front()) + "}");

  // Sequential verification keeps a one-token budget in its no-draft early
  // return, and an empty proposal in a second one; both publish the raw
  // argmax and must mask a banned one the same way.
  const auto sequential_tokens = [&](std::uint32_t budget) {
    BannedArgmaxTarget target;
    SpeculativeOptions options;
    options.use_batched_verification = false;
    SpeculativeVerifier verifier(
        target, std::make_unique<MockDraftBackend>(std::vector<TokenId>{}),
        options);
    const std::vector<TokenId> prompt{0};
    const std::vector<TokenId> sequence{0, 0};
    Expect(verifier.Prime(prompt) == 0, "the sequential target-only prime");
    SamplerState sampler(config, prompt);
    const auto step =
        verifier.VerifyStep(sequence, 1, sequence.back(), 99, budget, sampler);
    Expect(!sampler.IsBanned(step.emitted_tokens.front()),
           "no sequential token may be banned, got " +
               std::to_string(step.emitted_tokens.front()));
    return step.emitted_tokens;
  };
  Expect(sequential_tokens(1) == std::vector<TokenId>({4}),
         "the sequential budget-1 tail masks its banned argmax");
  Expect(sequential_tokens(2) == std::vector<TokenId>({4}),
         "the sequential empty-proposal return masks its banned argmax");
}

void TestConcurrentVerificationChunks() {
  using namespace superroc::speculative;
  class Draft final : public IDraftBackend {
  public:
    explicit Draft(std::size_t accepted) : accepted_(accepted) {}
    std::string_view Name() const noexcept override { return "chunk fixture"; }
    DraftProposal Propose(std::span<const TokenId>, std::uint32_t position,
                          std::uint32_t count) override {
      const auto accepted = accepted_ == 7   ? count
                            : step_ == 0     ? 0
                            : step_ % 3 == 1 ? accepted_
                                             : count;
      ++step_;
      DraftProposal result;
      result.start_pos = position;
      for (std::size_t row = 0; row < count; ++row)
        result.tokens.push_back(row < accepted ? 1U : 2U);
      return result;
    }
    DraftProposal ProposeSampled(std::span<const TokenId> sequence,
                                 std::uint32_t position, std::uint32_t count,
                                 float, std::uint64_t* rng) override {
      auto result = Propose(sequence, position, count);
      result.candidates_per_token = 1;
      result.candidate_ids = result.tokens;
      result.candidate_probabilities.assign(result.tokens.size(), 1.0F);
      // Even discarded suffix proposals consume their original private draws.
      for (std::size_t row = 0; row < result.tokens.size(); ++row)
        (void)superroc::sampling::Uniform(rng);
      return result;
    }
    bool SupportsSampledProposals() const noexcept override { return true; }
    void AcceptFeedback(std::span<const TokenId> accepted,
                        TokenId correction) override {
      feedback.emplace_back(accepted.begin(), accepted.end());
      feedback.back().push_back(correction);
    }
    std::vector<std::vector<TokenId>> feedback;

  private:
    std::size_t accepted_;
    std::size_t step_{0};
  };
  struct Observation {
    std::vector<TokenId> tokens;
    TokenId frontier;
    std::vector<float> logits;
    bool eos;
    std::uint64_t rng;
    std::size_t state_size;
    std::array<std::size_t, 4> stats;
    std::vector<std::vector<TokenId>> feedback;
    bool operator==(const Observation&) const = default;
  };
  const auto check_width = []<std::size_t count>() {
    for (int scenario = 0; scenario < 3; ++scenario) {
      const auto run = [&](bool batched) {
        std::array<std::unique_ptr<SampledTargetExecutor>, count> targets;
        std::array<std::unique_ptr<SpeculativeVerifier>, count> verifiers;
        std::array<const Draft*, count> drafts{};
        std::array<std::vector<TokenId>, count> sequences;
        std::vector<superroc::sampling::SamplerState> samplers;
        samplers.reserve(count);
        SpeculativeOptions options;
        options.max_draft_tokens = options.initial_draft_tokens = 7;
        options.enable_adaptive_draft_length = false;
        options.use_batched_verification = true;
        options.retain_frontier_logits = true;
        for (std::size_t index = 0; index < count; ++index) {
          targets[index] = std::make_unique<SampledTargetExecutor>(
              std::vector<float>{-INFINITY, 0.0F, -INFINITY}, true);
          auto draft =
              std::make_unique<Draft>(index + 1 == count ? 7 : index + 1);
          drafts[index] = draft.get();
          verifiers[index] = std::make_unique<SpeculativeVerifier>(
              *targets[index], std::move(draft), options);
          sequences[index] = {0};
          sequences[index].push_back(verifiers[index]->Prime(sequences[index]));
          superroc::sampling::SamplingConfig config;
          config.seed = static_cast<std::int64_t>(83 + index);
          if (scenario != 0) {
            config.repeat_penalty = 1.1F;
            config.frequency_penalty = 0.6F;
            config.repeat_last_n = 3;
          }
          if (scenario == 2) {
            config.temperature = 0.8F;
            config.top_k = 2;
            config.top_p = 0.9F;
            config.min_p = 0.1F;
          }
          samplers.emplace_back(config, sequences[index]);
        }
        std::vector<Observation> observations;
        for (std::size_t round = 0; round < 4; ++round) {
          std::vector<SpeculativeVerifier::StepRequest> requests;
          std::array<std::vector<TokenId>, count> history;
          for (std::size_t index = 0; index < count; ++index) {
            const auto& sequence = sequences[index];
            history[index].assign(samplers[index].history().begin(),
                                  samplers[index].history().end());
            requests.push_back(
                {*verifiers[index], sequence,
                 static_cast<std::uint32_t>(sequence.size() - 1),
                 sequence.back(), round == 3 && index == 1 ? 1U : 99U,
                 round == 3 && index == 0 ? 1U : 8U, samplers[index]});
          }
          std::vector<SpeculativeVerifier::StepResult> results;
          if (batched) {
            results = SpeculativeVerifier::VerifyBatch(requests);
          } else {
            for (const auto& request : requests)
              results.push_back(request.verifier.VerifyStep(
                  request.sequence, request.position, request.current_token,
                  request.eos_id, request.max_emitted_tokens, request.sampler));
          }
          for (std::size_t index = 0; index < count; ++index) {
            const auto& result = results[index];
            const auto& stats = verifiers[index]->GetStats();
            Expect(
                std::ranges::equal(samplers[index].history(), history[index]),
                "chunked verification must keep caller-owned history");
            observations.push_back(
                {result.emitted_tokens,
                 result.next_token,
                 result.next_token_logits,
                 result.hit_eos,
                 samplers[index].rng_state(),
                 targets[index]->StateSize(),
                 {stats.total_draft_tokens, stats.total_accepted_tokens,
                  stats.total_verification_steps, stats.total_emitted_tokens},
                 drafts[index]->feedback});
            for (const auto token : result.emitted_tokens) {
              sequences[index].push_back(token);
              samplers[index].Accept(token);
            }
          }
        }
        std::size_t rows = 0;
        std::size_t calls = 0;
        for (const auto& target : targets) {
          rows += target->VerificationRows();
          calls += target->VerificationCalls();
        }
        return std::tuple{observations, rows, calls,
                          targets.back()->VerificationRows(),
                          targets.back()->VerificationCalls()};
      };
      const auto [isolated, full_rows, full_calls, high_rows, high_calls] =
          run(false);
      const auto [batched, chunk_rows, chunk_calls, high_chunk_rows,
                  high_chunk_calls] = run(true);
      Expect(batched == isolated,
             "verification chunks changed tokens, frontier, RNG, state or "
             "feedback");
      if constexpr (count >= 4) {
        Expect(chunk_rows < full_rows && chunk_calls > full_calls,
               "fixture must both stop rejected suffixes and continue accepted "
               "chunks");
      }
      Expect(high_chunk_rows == high_rows && high_chunk_calls == high_calls,
             "a rejecting peer must not split a fully accepted request");
    }
  };
  check_width.template operator()<2>();
  check_width.template operator()<4>();
  check_width.template operator()<6>();
  check_width.template operator()<8>();
}

void TestPersistentVerifierSnapshotRoundTrip() {
  constexpr TokenId eos_id = 900;
  const std::vector<TokenId> prompt = {1, 2, 3};
  const std::vector<TokenId> generated = {10, 11, 12, 13, 14, 15, 16};
  ScriptedTargetExecutor source_target(generated, eos_id);
  auto source_backend =
      std::make_unique<PersistentDraftBackend>(generated, prompt.size());
  auto* source_backend_view = source_backend.get();
  superroc::speculative::SpeculativeOptions options;
  options.max_draft_tokens = 4;
  options.min_draft_tokens = 1;
  options.initial_draft_tokens = 2;
  options.rolling_window = 4;
  superroc::speculative::SpeculativeVerifier source(
      source_target, std::move(source_backend), options);

  const auto generated_tokens = source.Generate(prompt, GenerationOptions(6));
  Expect(generated_tokens ==
             std::vector<TokenId>(generated.begin(), generated.begin() + 6),
         "persistent verifier source output");
  const auto source_stats = source.GetStats();
  const auto source_draft_length = source.GetCurrentDraftLength();
  const auto source_marker = source_backend_view->Marker();
  auto snapshot = source.Snapshot();
  std::vector<std::uint8_t> payload(snapshot->PersistentPayloadBytes());
  Expect(snapshot->SerializePersistent(payload) == payload.size(),
         "persistent verifier byte count");

  ScriptedTargetExecutor restored_target(generated, eos_id);
  auto restored_backend =
      std::make_unique<PersistentDraftBackend>(generated, prompt.size());
  auto* restored_backend_view = restored_backend.get();
  superroc::speculative::SpeculativeVerifier restored(
      restored_target, std::move(restored_backend), options);

  auto corrupt = payload;
  corrupt.front() ^= 0xFFU;
  bool rejected_corruption = false;
  try {
    restored.RestorePersistentSnapshot(corrupt);
  } catch (const std::invalid_argument&) {
    rejected_corruption = true;
  }
  Expect(rejected_corruption, "persistent verifier rejects a malformed header");
  Expect(restored_backend_view->Marker() == 0,
         "malformed verifier payload does not mutate draft state");

  restored.RestorePersistentSnapshot(payload);
  const auto restored_stats = restored.GetStats();
  Expect(restored_target.HiddenCaptureEnabled(),
         "persistent verifier restore re-enables target hidden capture");
  Expect(restored_stats.total_draft_tokens == source_stats.total_draft_tokens &&
             restored_stats.total_accepted_tokens ==
                 source_stats.total_accepted_tokens &&
             restored_stats.total_verification_steps ==
                 source_stats.total_verification_steps &&
             restored_stats.total_emitted_tokens ==
                 source_stats.total_emitted_tokens,
         "persistent verifier restores exact counters");
  Expect(restored.GetCurrentDraftLength() == source_draft_length,
         "persistent verifier restores adaptive draft length");
  Expect(restored_backend_view->Marker() == source_marker,
         "persistent verifier restores provider state");

  auto restored_snapshot = restored.Snapshot();
  std::vector<std::uint8_t> restored_payload(
      restored_snapshot->PersistentPayloadBytes());
  Expect(restored_snapshot->SerializePersistent(restored_payload) ==
             restored_payload.size(),
         "restored persistent verifier byte count");
  Expect(restored_payload == payload,
         "persistent verifier round trip is byte exact");
}

class SizedDraftBackend final : public superroc::speculative::IDraftBackend {
public:
  SizedDraftBackend(std::size_t bytes, std::optional<std::size_t> at_bytes,
                    std::uint32_t position = 0, bool starts_inside = true)
      : bytes_(bytes),
        at_bytes_(at_bytes),
        position_(position),
        starts_inside_(starts_inside) {}

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "SizedDraftBackend";
  }

  [[nodiscard]] superroc::speculative::DraftProposal Propose(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t) override {
    superroc::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    return proposal;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override {
    return bytes_;
  }

  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t) const override {
    return at_bytes_;
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }
  [[nodiscard]] bool CanStartInsidePrompt() const noexcept override {
    return starts_inside_;
  }

  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }

private:
  std::size_t bytes_;
  std::optional<std::size_t> at_bytes_;
  std::uint32_t position_;
  bool starts_inside_;
};

void TestSnapshotPayloadBytesAtNamesVerifierOverhead() {
  // SpeculativeVerifier::SnapshotPayloadBytesAt returns the
  // draft value plus the verifier's own bytes: rolling floats plus stats plus
  // draft length. A fresh verifier holds no rolling entries, so the overhead
  // is 32 bytes of stats and 4 bytes of draft length on this platform.
  {
    ScriptedTargetExecutor target({10, 11}, 900);
    auto backend = std::make_unique<SizedDraftBackend>(7, 64);
    superroc::speculative::SpeculativeVerifier verifier(target,
                                                        std::move(backend));
    const auto fresh = verifier.SnapshotPayloadBytesAt(3, true);
    const auto reused = verifier.SnapshotPayloadBytesAt(3, false);
    Expect(fresh.has_value() && *fresh == 100,
           "sized draft plus verifier overhead is 64 + 32 + 4");
    Expect(reused.has_value() && *reused == 100,
           "fresh verifier rolling state adds no bytes");
  }
  {
    ScriptedTargetExecutor target({10, 11}, 900);
    auto backend = std::make_unique<SizedDraftBackend>(5, std::nullopt);
    superroc::speculative::SpeculativeVerifier verifier(target,
                                                        std::move(backend));
    Expect(!verifier.SnapshotPayloadBytesAt(3, true).has_value(),
           "unsized draft gives no fresh payload size");
    Expect(!verifier.SnapshotPayloadBytesAt(3, false).has_value(),
           "unsized draft gives no reused payload size");
  }
  {
    ScriptedTargetExecutor target({10, 11}, 900);
    auto backend = std::make_unique<SizedDraftBackend>(48, 48, 7);
    const auto position = backend->Position();
    superroc::speculative::SpeculativeVerifier verifier(target,
                                                        std::move(backend));
    const auto at = verifier.SnapshotPayloadBytesAt(position, false);
    Expect(at.has_value() && *at == verifier.SnapshotPayloadBytes(),
           "matching backend sizes agree at its current position");
    Expect(*at == 84, "matching sizes are 48 + 32 + 4");
  }
  {
    // A sampled request feeds a greedy-only drafter nothing, so its state at
    // the boundary is the one it has now.
    ScriptedTargetExecutor target({10, 11}, 900);
    superroc::speculative::SpeculativeVerifier verifier(
        target, std::make_unique<SizedDraftBackend>(5, 64));
    superroc::sampling::SamplingConfig sampled;
    sampled.temperature = 1.0F;
    verifier.SetRequestSampling(sampled);
    const auto cold = verifier.SnapshotPayloadBytesAt(3, true);
    Expect(cold.has_value() && *cold == 41, "an idle drafter is 5 + 32 + 4");
    // One that cannot start in the middle of a prompt would refuse the next
    // greedy request from this point: nothing is saved with it.
    superroc::speculative::SpeculativeVerifier strict(
        target, std::make_unique<SizedDraftBackend>(5, 64, 0, false));
    Expect(strict.SnapshotPayloadBytesAt(3, true).has_value(),
           "a drafter that reads the prompt is saved");
    strict.SetRequestSampling(sampled);
    Expect(!strict.SnapshotPayloadBytesAt(3, true).has_value(),
           "a cold one that cannot start here is not");
  }
}

// A greedy-only drafter that refuses a gap in the target context, as the GPU
// drafters do: it stops the request when it missed a committed token.
class GaplessDraftBackend final : public superroc::speculative::IDraftBackend {
public:
  // The first `misses` proposals are wrong: a low acceptance rate makes a
  // batch verify in chunks of two rows.
  explicit GaplessDraftBackend(std::size_t misses = 0) : misses_(misses) {}
  [[nodiscard]] std::string_view Name() const noexcept override {
    return "GaplessDraftBackend";
  }
  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }
  [[nodiscard]] bool PrimeTargetContext(
      const superroc::speculative::DraftTargetContext& context) override {
    next_ = context.prompt_tokens.size();
    return true;
  }
  [[nodiscard]] bool AppendTargetContext(
      const superroc::speculative::DraftTargetContext& context,
      std::uint32_t position) override {
    if (position != next_)
      return false;
    next_ += context.prompt_tokens.size();
    return true;
  }
  [[nodiscard]] superroc::speculative::DraftProposal Propose(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    Expect(current_pos == next_, "a drafter proposes from a gapless context");
    ++propose_calls_;
    superroc::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    proposal.tokens.assign(std::min(max_tokens, 3U),
                           propose_calls_ <= misses_ ? 0 : 1);
    return proposal;
  }
  void AcceptFeedback(std::span<const TokenId> accepted, TokenId) override {
    next_ += accepted.size() + 1;
  }
  [[nodiscard]] std::size_t ProposeCalls() const noexcept {
    return propose_calls_;
  }

private:
  std::size_t misses_{0};
  std::size_t next_{0};
  std::size_t propose_calls_{0};
};

// Decodes `count` tokens with a greedy-only drafter, or without one.
std::vector<TokenId> DecodeAroundForcedEnd(
    const superroc::sampling::SamplingConfig& config, bool batched,
    std::size_t count, std::size_t* propose_calls) {
  using namespace superroc::speculative;
  SampledHiddenTargetExecutor target({-INFINITY, 2.0F, 1.8F, 1.0F}, true);
  const GaplessDraftBackend* view = nullptr;
  std::unique_ptr<IDraftBackend> draft;
  if (propose_calls != nullptr) {
    auto backend = std::make_unique<GaplessDraftBackend>();
    view = backend.get();
    draft = std::move(backend);
  }
  SpeculativeOptions options;
  options.use_batched_verification = batched;
  SpeculativeVerifier verifier(target, std::move(draft), options);
  verifier.SetRequestSampling(config);
  const std::vector<TokenId> prompt{0};
  TokenId current = verifier.Prime(prompt);
  std::vector<TokenId> sequence{prompt.front(), current};
  superroc::sampling::SamplerState sampler(config);
  std::vector<TokenId> tokens;
  while (tokens.size() < count) {
    const bool forced = sampler.ForcedToken().has_value();
    const auto before = view != nullptr ? view->ProposeCalls() : 0;
    const auto step = verifier.VerifyStep(
        sequence, static_cast<std::uint32_t>(sequence.size() - 1), current, 99,
        4, sampler);
    Expect(view == nullptr || (view->ProposeCalls() > before) == !forced,
           "a drafter pauses for the forced tokens only");
    for (const auto token : step.emitted_tokens) {
      sampler.Accept(token);
      sequence.push_back(token);
      tokens.push_back(token);
    }
    current = step.next_token;
  }
  tokens.resize(count);
  if (propose_calls != nullptr)
    *propose_calls = view->ProposeCalls();
  return tokens;
}

// The same request in five sessions that verify together, in chunks of two
// rows once their first proposals missed.
void TestReasoningStateAcrossVerificationChunks() {
  using namespace superroc::speculative;
  using namespace superroc::sampling;
  constexpr std::size_t kSessions = 5;
  constexpr std::size_t kTokens = 40;
  for (const std::size_t budget_tokens : {9U, 10U, 11U, 12U, 13U, 14U}) {
    SamplingConfig config;
    auto budget = std::make_shared<ReasoningBudget>();
    budget->tokens = budget_tokens;
    budget->forced = {2};
    budget->ends = {2};
    config.reasoning_budget = budget;
    const auto plain = DecodeAroundForcedEnd(config, true, kTokens, nullptr);

    std::vector<std::unique_ptr<SampledHiddenTargetExecutor>> targets;
    std::vector<std::unique_ptr<SpeculativeVerifier>> verifiers;
    std::vector<SamplerState> samplers;
    std::vector<std::vector<TokenId>> sequences;
    for (std::size_t index = 0; index < kSessions; ++index) {
      targets.push_back(std::make_unique<SampledHiddenTargetExecutor>(
          std::vector<float>{-INFINITY, 2.0F, 1.8F, 1.0F}, true));
      SpeculativeOptions options;
      options.use_batched_verification = true;
      options.max_draft_tokens = 3;
      options.min_draft_tokens = 3;
      options.initial_draft_tokens = 3;
      verifiers.push_back(std::make_unique<SpeculativeVerifier>(
          *targets.back(), std::make_unique<GaplessDraftBackend>(4), options));
      verifiers.back()->SetRequestSampling(config);
      const std::vector<TokenId> prompt{0};
      sequences.push_back({0, verifiers.back()->Prime(prompt)});
      samplers.emplace_back(config);
    }
    while (sequences.front().size() < kTokens + 2) {
      std::vector<SpeculativeVerifier::StepRequest> requests;
      for (std::size_t index = 0; index < kSessions; ++index) {
        const auto& sequence = sequences[index];
        requests.push_back({*verifiers[index], sequence,
                            static_cast<std::uint32_t>(sequence.size() - 1),
                            sequence.back(), 99, 4, samplers[index]});
      }
      const auto steps = SpeculativeVerifier::VerifyBatch(requests);
      for (std::size_t index = 0; index < kSessions; ++index) {
        for (const auto token : steps[index].emitted_tokens) {
          samplers[index].Accept(token);
          sequences[index].push_back(token);
        }
      }
    }
    for (const auto& sequence : sequences) {
      Expect(std::equal(plain.begin(), plain.end(), sequence.begin() + 2),
             "the reasoning state carries over the chunks of a step");
    }
  }
}

// One token per byte. A row depends on its token and position only, so rows
// verified together equal rows decoded one by one.
class ByteTargetExecutor final
    : public superroc::speculative::ISpeculativeTargetExecutor {
public:
  static constexpr TokenId kStop = 256;

  /// Prefers the bytes of `text` by `weight`, over noise.
  ByteTargetExecutor(std::string text, float weight)
      : text_(std::move(text)), weight_(weight) {}

  [[nodiscard]] std::vector<float> Row(TokenId token, std::size_t pos) const {
    std::vector<float> row(kStop + 1);
    for (std::size_t id = 0; id < row.size(); ++id)
      row[id] = static_cast<float>(
                    ((id * 7919U) ^ (pos * 104729U) ^ (token * 31U)) % 997U) /
                400.0F;
    row[pos < text_.size() ? static_cast<unsigned char>(text_[pos]) : kStop] +=
        weight_;
    return row;
  }

  void Reset() noexcept override { state_.clear(); }
  TokenId ForwardPromptBatch(std::span<const TokenId> prompt) override {
    Expect(prompt.size() == 1, "the test prompt is one token");
    state_.clear();
    return ForwardToken(prompt.front(), 0, true);
  }
  TokenId ForwardToken(TokenId token, std::uint32_t pos, bool) override {
    Expect(pos == state_.size(), "a gapless target position");
    state_.push_back(token);
    logits_ = Row(token, pos);
    hidden_ = {static_cast<float>(token), static_cast<float>(pos)};
    return static_cast<TokenId>(std::ranges::max_element(logits_) -
                                logits_.begin());
  }
  superroc::speculative::VerificationChunkResult ForwardVerificationChunk(
      std::span<const TokenId> tokens, std::uint32_t position,
      bool capture_hidden, bool capture_logits) override {
    Expect(tokens.size() <= MaxVerificationRows(),
           "a pass stays within the target's rows");
    return ISpeculativeTargetExecutor::ForwardVerificationChunk(
        tokens, position, capture_hidden, capture_logits);
  }
  void SaveState(std::uint32_t) override { saved_ = state_; }
  void RestoreState() override { state_ = saved_; }
  std::span<const float> GetPromptHiddenStates() const noexcept override {
    return hidden_;
  }
  std::span<const float> CopyLastHidden() override { return hidden_; }
  std::span<const float> CopyLastLogits() override { return logits_; }
  std::size_t VocabularySize() const noexcept override { return kStop + 1; }
  TokenId GetEosTokenId() const noexcept override { return kStop; }
  std::string_view DecodeToken(TokenId) const noexcept override { return "t"; }

private:
  std::string text_;
  float weight_;
  std::vector<float> logits_;
  std::vector<float> hidden_;
  std::vector<TokenId> state_;
  std::vector<TokenId> saved_;
};

// Proposes `depth` bytes of `text` (the last one wrong when `slips`) and
// insists on what a drafter with its own context relies on: the rows of its
// own accepted tokens with the feedback, every other row as appended context,
// each once and in order.
class ByteDraftBackend final : public superroc::speculative::IDraftBackend {
public:
  ByteDraftBackend(std::string text, std::size_t depth, bool slips)
      : text_(std::move(text)), depth_(depth), slips_(slips) {}
  std::string_view Name() const noexcept override { return "ByteDraft"; }
  bool RequiresTargetHiddenStates() const noexcept override { return true; }
  bool SupportsSampledProposals() const noexcept override { return true; }
  bool PrimeTargetContext(
      const superroc::speculative::DraftTargetContext&) override {
    next_ = 1;
    return true;
  }
  bool AppendTargetContext(
      const superroc::speculative::DraftTargetContext& context,
      std::uint32_t position) override {
    Expect(!active_ && position == next_, "context follows the feedback");
    for (std::size_t row = 0; row < context.prompt_tokens.size(); ++row)
      Expect(context.prompt_hidden_states[2 * row] ==
                     static_cast<float>(context.prompt_tokens[row]) &&
                 context.prompt_hidden_states[(2 * row) + 1] ==
                     static_cast<float>(position + row),
             "an appended row belongs to its token");
    next_ += context.prompt_tokens.size();
    return true;
  }
  superroc::speculative::DraftProposal Propose(std::span<const TokenId>,
                                               std::uint32_t position,
                                               std::uint32_t max) override {
    Expect(!active_ && position == next_, "proposals start at the frontier");
    superroc::speculative::DraftProposal proposal;
    proposal.start_pos = position;
    for (std::size_t at = position;
         proposal.tokens.size() < depth_ && proposal.tokens.size() < max &&
         at < text_.size();
         ++at)
      proposal.tokens.push_back(static_cast<unsigned char>(text_[at]));
    if (slips_ && !proposal.tokens.empty())
      proposal.tokens.back() = '#';
    proposed_ = proposal.tokens;
    active_ = !proposed_.empty();
    return proposal;
  }
  superroc::speculative::DraftProposal ProposeSampled(
      std::span<const TokenId> tokens, std::uint32_t position,
      std::uint32_t max, float, std::uint64_t*) override {
    auto proposal = Propose(tokens, position, max);
    proposal.candidates_per_token = 1;
    proposal.candidate_ids = proposal.tokens;
    proposal.candidate_probabilities.assign(proposal.tokens.size(), 1.0F);
    return proposal;
  }
  void UpdateTargetHidden(std::span<const float> hidden) override {
    Expect(active_, "rows arrive for a proposal");
    rows_.push_back(static_cast<TokenId>(hidden[0]));
  }
  void AcceptFeedback(std::span<const TokenId> accepted, TokenId) override {
    Expect(active_ && accepted.size() <= proposed_.size() &&
               std::equal(accepted.begin(), accepted.end(), proposed_.begin()),
           "the feedback covers the drafter's own tokens");
    Expect(rows_.size() == accepted.size() + 1 &&
               std::equal(accepted.begin(), accepted.end(), rows_.begin() + 1),
           "one row per accepted token and one for the input");
    next_ += rows_.size();
    rows_.clear();
    active_ = false;
  }

private:
  std::string text_;
  std::size_t depth_;
  bool slips_;
  bool active_{false};
  std::size_t next_{0};
  std::vector<TokenId> proposed_;
  std::vector<TokenId> rows_;
};

// The text a schema fixes joins the draft: after a drafter's own tokens, in
// place of those the schema refuses, and alone where nothing drafts. The
// reply stays the one plain decoding gives, greedy or sampled.
void TestGrammarTextJoinsTheDraft() {
  using namespace superroc::speculative;
  using namespace superroc::sampling;
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar = JsonConstraint::Compile(
      superroc::json::parse(R"({"type":"object","properties":{
        "colour":{"type":"string","enum":["dark_green","dark_red","blue"]},
        "position":{"type":"object","properties":{
          "horizontal":{"type":"integer"},"vertical":{"type":"integer"}},
          "required":["horizontal","vertical"],"additionalProperties":false},
        "confirmed":{"type":"boolean"}},
        "required":["colour","position","confirmed"],
        "additionalProperties":false})"),
      true);
  constraint->vocabulary = std::make_shared<ConstraintVocabulary>(
      ByteTargetExecutor::kStop + 1, [](std::uint32_t id) {
        return id == ByteTargetExecutor::kStop
                   ? ConstraintVocabulary::Piece{"", true}
                   : ConstraintVocabulary::Piece{
                         std::string(1, static_cast<char>(id)), false};
      });
  const std::string text =
      R"({"colour": "dark_red", "position": {"horizontal": 12, "vertical": 7}, )"
      R"("confirmed": true})";
  constexpr std::size_t kLimit = 160;
  struct Run {
    std::vector<TokenId> tokens;
    std::size_t passes{0};
    std::size_t grammar{0};
    std::size_t grammar_accepted{0};
  };
  const auto plain = [&](const SamplingConfig& config, float weight) {
    Run run;
    const ByteTargetExecutor target(text, weight);
    SamplerState sampler(config);
    TokenId token = 0;
    while (run.tokens.size() < kLimit && token != ByteTargetExecutor::kStop) {
      token = sampler.Sample(target.Row(token, run.tokens.size()));
      sampler.Accept(token);
      run.tokens.push_back(token);
    }
    return run;
  };
  const auto drafted = [&](const SamplingConfig& config, float weight,
                           std::unique_ptr<IDraftBackend> draft) {
    ByteTargetExecutor target(text, weight);
    SpeculativeOptions options;
    options.use_batched_verification = true;
    SpeculativeVerifier verifier(target, std::move(draft), options);
    verifier.SetRequestSampling(config);
    const std::vector<TokenId> prompt{0};
    (void)verifier.Prime(prompt);
    SamplerState sampler(config);
    Run run;
    TokenId current = sampler.Sample(target.Row(0, 0));
    sampler.Accept(current);
    run.tokens.push_back(current);
    std::vector<TokenId> sequence{0, current};
    while (run.tokens.size() < kLimit && current != ByteTargetExecutor::kStop) {
      const auto step = verifier.VerifyStep(
          sequence, static_cast<std::uint32_t>(sequence.size() - 1), current,
          ByteTargetExecutor::kStop,
          static_cast<std::uint32_t>(kLimit - run.tokens.size()), sampler);
      ++run.passes;
      run.grammar += step.grammar_count;
      run.grammar_accepted += step.grammar_accepted_count;
      for (const auto token : step.emitted_tokens) {
        sampler.Accept(token);
        sequence.push_back(token);
        run.tokens.push_back(token);
      }
      current = step.next_token;
    }
    return run;
  };

  SamplingConfig greedy;
  greedy.constraint = constraint;
  const auto expected = plain(greedy, 20.0F);
  Expect(
      std::string(expected.tokens.begin(), expected.tokens.end() - 1) == text,
      "the test model writes its text");
  const auto alone = drafted(greedy, 20.0F, nullptr);
  Expect(alone.tokens == expected.tokens && alone.grammar_accepted > 40 &&
             alone.passes < expected.tokens.size() / 2,
         "a request without a drafter gets the fixed text in fewer passes");
  for (const bool slips : {false, true}) {
    const auto run = drafted(
        greedy, 20.0F, std::make_unique<ByteDraftBackend>(text, 2, slips));
    Expect(run.tokens == expected.tokens && run.grammar_accepted > 20 &&
               run.passes < alone.passes + 4,
           "fixed text follows a drafter's own tokens");
  }
  // A drafter that never proposes still sees every token.
  const auto silent = drafted(
      greedy, 20.0F, std::make_unique<ByteDraftBackend>(text, 0, false));
  Expect(silent.tokens == alone.tokens && silent.passes == alone.passes,
         "a silent drafter keeps its context");

  std::size_t refused = 0;
  for (std::uint64_t seed = 1; seed <= 200; ++seed) {
    SamplingConfig sampled;
    sampled.temperature = 1.0F;
    sampled.seed = seed;
    sampled.constraint = constraint;
    // Every row is drawn as plain decoding draws it, so the same seed gives
    // the same reply, whether or not the proposed text was the one drawn.
    const auto run = drafted(sampled, 3.0F, nullptr);
    Expect(run.tokens == plain(sampled, 3.0F).tokens,
           "a sampled reply does not depend on the proposed text");
    refused += run.grammar - run.grammar_accepted;
    (void)drafted(sampled, 3.0F,
                  std::make_unique<ByteDraftBackend>(text, 2, seed % 2 == 0));
  }
  Expect(refused > 200, "the sampled replies also refuse proposed text");
}

void TestDraftingAroundTheReasoningBudget() {
  // A budget, a loop guard and a word ban replace tokens that a greedy-only
  // drafter proposes from the raw argmaxes. The step ends on such a token, so
  // the reply is the one of undrafted decoding, token for token.
  for (const bool batched : {false, true}) {
    // The model opens its reasoning itself with its own argmax, or the prompt
    // did.
    for (const bool opens : {false, true}) {
      for (const std::size_t budget_tokens : {0U, 1U, 2U, 3U, 7U, 100U}) {
        superroc::sampling::SamplingConfig config;
        auto budget = std::make_shared<superroc::sampling::ReasoningBudget>();
        budget->tokens = budget_tokens;
        budget->forced = {3, 2};
        budget->ends = {2};
        if (opens)
          budget->opening.tokens = {TokenId{1}};
        config.reasoning_budget = budget;
        std::size_t propose_calls = 0;
        const auto plain = DecodeAroundForcedEnd(config, batched, 24, nullptr);
        const auto drafted =
            DecodeAroundForcedEnd(config, batched, 24, &propose_calls);
        Expect(drafted == plain, "drafting around a budget changes no token");
        const std::size_t end = budget_tokens + (opens ? 1 : 0);
        Expect(
            end + 1 >= plain.size() || (plain[end] == 3 && plain[end + 1] == 2),
            "the budget forces the reasoning end where it is spent");
        Expect(propose_calls > 0, "the drafter works before or after it");
      }
    }
    // The loop guard fires on the third equal token, inside a drafted step;
    // alone, and with a budget that runs out first, later or not at all.
    superroc::sampling::SamplingConfig config;
    auto guard = std::make_shared<superroc::sampling::ReasoningLoopGuard>();
    guard->min_period = 1;
    guard->max_period = 4;
    guard->repeats = 3;
    guard->forced = {3, 2};
    guard->ends = {2};
    config.reasoning_loop_guard = guard;
    for (const std::size_t budget_tokens : {0U, 2U, 5U, 100U}) {
      if (budget_tokens != 0) {
        auto budget = std::make_shared<superroc::sampling::ReasoningBudget>();
        budget->tokens = budget_tokens;
        budget->forced = {3, 2};
        budget->ends = {2};
        config.reasoning_budget = budget;
      }
      std::size_t propose_calls = 0;
      const auto plain = DecodeAroundForcedEnd(config, batched, 24, nullptr);
      const auto drafted =
          DecodeAroundForcedEnd(config, batched, 24, &propose_calls);
      Expect(drafted == plain,
             "a guard that fires inside a step ends it there");
      const std::size_t end = budget_tokens == 2 ? 2 : 3;
      Expect(plain[end] == 3 && plain[end + 1] == 2 && propose_calls > 0,
             "and its end is forced whole");
      // The drafted token is banned until the reasoning ended.
      auto ban = std::make_shared<superroc::sampling::ReasoningWordBan>();
      ban->banned = {false, true, false, false};
      ban->ends = {2};
      auto banned = config;
      banned.reasoning_word_ban = ban;
      const auto plain_ban =
          DecodeAroundForcedEnd(banned, batched, 24, nullptr);
      Expect(DecodeAroundForcedEnd(banned, batched, 24, &propose_calls) ==
                     plain_ban &&
                 plain_ban.front() == 2 && plain_ban.back() == 1,
             "a word ban holds inside a step until the reasoning ended");
    }
  }
}

void TestSampledRequestSkipsGreedyOnlyDrafterUpkeep() {
  // A sampled request on a greedy-only hidden-aware drafter (DSpark-shaped:
  // needs target hidden states, no sampled proposals) must run the plain
  // decode step: zero drafter calls after prefill, and exactly the token the
  // backend-free verifier emits. Prefill still primes the drafter once, so
  // the next greedy request rebuilds from the normal prime path.
  using namespace superroc::speculative;
  using namespace superroc::sampling;
  const std::vector<float> logits{-INFINITY, std::log(0.25F), std::log(0.75F)};
  struct RunResult {
    std::vector<TokenId> tokens;
    std::size_t prime_calls = 0;
    std::size_t append_calls = 0;
    std::size_t propose_calls = 0;
  };
  for (const bool batched : {false, true}) {
    const auto run = [&](bool with_draft) {
      SampledHiddenTargetExecutor target(logits);
      const HiddenAwareDraftBackend* view = nullptr;
      std::unique_ptr<IDraftBackend> draft;
      if (with_draft) {
        auto backend = std::make_unique<HiddenAwareDraftBackend>();
        view = backend.get();
        draft = std::move(backend);
      }
      SpeculativeOptions options;
      options.use_batched_verification = batched;
      SpeculativeVerifier verifier(target, std::move(draft), options);
      const std::vector<TokenId> prompt = {0};
      const TokenId current = verifier.Prime(prompt);
      std::vector<TokenId> sequence{prompt.front(), current};
      SamplingConfig config;
      config.temperature = 1.0F;
      config.seed = 1234;
      SamplerState sampler(config, sequence);
      SpeculativeVerifier::StepResult step;
      if (batched) {
        const std::vector<SpeculativeVerifier::StepRequest> requests = {
            {verifier, sequence, 1, current, 99, 4, sampler}};
        const auto results = SpeculativeVerifier::VerifyBatch(requests);
        step = results.front();
      } else {
        step = verifier.VerifyStep(sequence, 1, current, 99, 4, sampler);
      }
      RunResult result{step.emitted_tokens};
      if (view != nullptr) {
        result.prime_calls = view->PrimeCalls();
        result.append_calls = view->AppendCalls();
        result.propose_calls = view->ProposeCalls();
      }
      return result;
    };
    const auto plain = run(false);
    const auto drafted = run(true);
    Expect(drafted.tokens == plain.tokens,
           "sampled request with a greedy-only drafter emits plain tokens");
    Expect(drafted.propose_calls == 0,
           "sampled request proposes no draft tokens");
    Expect(drafted.append_calls == 0,
           "sampled request skips drafter injection upkeep");
    Expect(drafted.prime_calls == 1,
           "sampled request prefill still primes the drafter");
  }
}

}  // namespace

int main() {
  TestSpeculativeDraftBackendInterface();
  TestSpeculativeStats();
  TestStopTokensFollowTargetVocabulary();
  TestFullAcceptanceProducesTargetBonusToken();
  TestDraftMaxContextStopsDrafting();
  TestPartialRejectionRestoresAndReplaysState();
  TestImmediateRejectionRestoresGreedyState();
  TestHiddenAwareBackendReceivesCommittedTargetState();
  TestRetainedPrefixAdvanceUpdatesTargetAndDraftState();
  TestFirstPrefillTokenHonorsBudgetAndCallback();
  TestFirstPrefillEosIsNotEmitted();
  TestFirstTokenUsesTargetSampler();
  TestSampledSpeculationMatchesTargetDistribution();
  TestDeviceSampledReportsMatchEmittedTokens();
  TestFilteredSampledSpeculationMatchesTargetDistribution();
  TestFilteredSampledSpeculationMatchesTargetDistribution(true);
  TestGreedyPenaltiesRetainSpeculationAndHistory();
  TestGreedyReasoningBudgetForcesEndThroughVerification();
  TestMalformedProposalDoesNotAdvanceTarget();
  TestStopAndBudgetKeepExactFrontier();
  TestConcurrentTargetOnlySteps();
  TestConstrainedGreedyVerification();
  TestGrammarTextJoinsTheDraft();
  TestGreedyBonusRowHonorsTheWordBan();
  TestAcceptedDraftDisarmsTheWordBan();
  TestBatchedTargetOnlyHonorsTheWordBan();
  TestConcurrentVerificationChunks();
  TestPersistentVerifierSnapshotRoundTrip();
  TestSnapshotPayloadBytesAtNamesVerifierOverhead();
  TestDraftingAroundTheReasoningBudget();
  TestReasoningStateAcrossVerificationChunks();
  TestSampledRequestSkipsGreedyOnlyDrafterUpkeep();
  std::cout << "All speculative verification tests passed.\n";
  return 0;
}

#else
int main() {
  std::cout << "HIP disabled, skipping speculative GPU tests.\n";
  return 0;
}
#endif
