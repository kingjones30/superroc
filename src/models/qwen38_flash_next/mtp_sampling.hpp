#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_MTP_SAMPLING_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_MTP_SAMPLING_HPP_

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>

#include "src/core/sampling.hpp"

namespace superroc::models::qwen38_flash_next {

enum class DraftDecision { kAccept, kReject, kStop };

inline constexpr std::size_t kMtpCandidates = 64;

struct MtpCandidateLogits {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> logits{};
  std::size_t size{0};
};

struct MtpProposal {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> probabilities{};
  std::size_t size{0};
  sampling::TokenId token{0};
  float probability{0.0F};
};

/// The proposal has bounded support; the target distribution stays complete.
/// Integer probability masses sum to 2^24, so the exported F32 q sums to
/// exactly one and is exactly the distribution used to draw the proposal.
inline MtpProposal SampleMtpProposal(const MtpCandidateLogits& candidates,
                                     const sampling::SamplerState& sampler,
                                     std::uint64_t* rng) {
  if (candidates.size == 0 || candidates.size > kMtpCandidates) {
    throw std::invalid_argument("invalid MTP candidate count");
  }
  const auto distribution =
      sampler.Distribution(std::span(candidates.logits).first(candidates.size),
                           std::span(candidates.ids).first(candidates.size));
  constexpr std::uint32_t units = 1U << 24;
  std::array<std::uint32_t, kMtpCandidates> mass{};
  MtpProposal proposal;
  proposal.size = distribution.entries().size();
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    const auto& entry = distribution.entries()[i];
    proposal.ids[i] = candidates.ids[entry.token];
    mass[i] = static_cast<std::uint32_t>(std::floor(entry.value * units));
    total += mass[i];
  }
  mass[0] += units - total;
  const auto draw = static_cast<std::uint32_t>(sampling::Uniform(rng) * units);
  std::uint32_t cumulative = 0;
  bool selected = false;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    proposal.probabilities[i] = static_cast<float>(mass[i]) / units;
    cumulative += mass[i];
    if (!selected && draw < cumulative) {
      proposal.token = proposal.ids[i];
      proposal.probability = proposal.probabilities[i];
      selected = true;
    }
  }
  return proposal;
}

struct MtpVerification {
  sampling::TokenId token;
  bool accepted;
};

/// Rejects a proposal whose masses do not describe its own draw.
inline void CheckMtpProposal(const MtpProposal& proposal, std::size_t vocab) {
  if (proposal.size == 0 || proposal.size > kMtpCandidates ||
      proposal.token >= vocab || !std::isfinite(proposal.probability) ||
      proposal.probability <= 0 || proposal.probability > 1)
    throw std::invalid_argument("invalid MTP proposal");
  double total = 0;
  double selected = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    if (proposal.ids[i] >= vocab || !std::isfinite(proposal.probabilities[i]) ||
        proposal.probabilities[i] < 0)
      throw std::invalid_argument("invalid MTP proposal mass");
    total += proposal.probabilities[i];
    if (proposal.ids[i] == proposal.token)
      selected += proposal.probabilities[i];
  }
  if (total != 1 || selected != proposal.probability)
    throw std::invalid_argument("MTP proposal masses do not match the draw");
}

/// Accepts a checked proposal, or draws the residual correction, against the
/// target distribution.
inline MtpVerification DecideMtpProposal(
    const sampling::SamplingDistribution& target, const MtpProposal& proposal,
    sampling::SamplerState& sampler, sampling::CapturedTokenLogprobs* capture) {
  const auto report = [&](sampling::TokenId emitted) {
    if (capture == nullptr)
      return;
    const auto top_n = sampler.logprobs_top_n();
    capture->token = emitted;
    const double probability = target.probability(emitted);
    capture->logprob = probability > 0.0
                           ? std::log(probability)
                           : -std::numeric_limits<double>::infinity();
    capture->top = sampling::TopLogprobEntries(target, top_n);
  };
  if (sampler.Uniform() * proposal.probability <
      target.probability(proposal.token)) {
    report(proposal.token);
    return {proposal.token, true};
  }
  const auto correction = target.SampleResidual(
      std::span(proposal.ids).first(proposal.size),
      std::span(proposal.probabilities).first(proposal.size),
      sampler.mutable_rng_state());
  report(correction);
  return {correction, false};
}

/// The same FP64 target distribution drives AR draws, support, acceptance
/// and residual correction. Only proposal q uses the compact F32 masses.
/// When `capture` is non-null, it receives the target model's report for the
/// emitted token (the accepted proposal or the residual correction).
inline MtpVerification VerifyMtpProposal(
    std::span<const float> logits, const MtpProposal& proposal,
    sampling::SamplerState& sampler,
    sampling::CapturedTokenLogprobs* capture = nullptr) {
  CheckMtpProposal(proposal, logits.size());
  return DecideMtpProposal(sampler.Distribution(logits), proposal, sampler,
                           capture);
}

/// The same decision from the upper part of the row, or nothing (and no draw)
/// when the row does not decide the target distribution.
inline std::optional<MtpVerification> VerifyMtpProposal(
    const sampling::PartialLogits& row, const MtpProposal& proposal,
    sampling::SamplerState& sampler) {
  CheckMtpProposal(proposal, row.vocab);
  const auto target = sampler.Distribution(row);
  if (!target)
    return std::nullopt;
  return DecideMtpProposal(*target, proposal, sampler, nullptr);
}

/// Judges a draft by the target's sample; `rng` is the state before it.
template<typename IsStop>
DraftDecision DecideDraft(sampling::TokenId token, std::int32_t draft,
                          std::uint64_t rng, sampling::SamplerState& sampler,
                          IsStop is_stop) {
  if (is_stop(static_cast<std::int32_t>(token))) {
    return DraftDecision::kStop;
  }
  if (token != static_cast<sampling::TokenId>(draft)) {
    sampler.SetRngState(rng);
    return DraftDecision::kReject;
  }
  sampler.Accept(token);
  return DraftDecision::kAccept;
}

/// The draft is deterministic, so an exact target sample decides acceptance.
/// A rejected draw is deferred to the next cycle: restore its RNG so that
/// stopping at this prefix consumes exactly the draws made by ordinary decode.
/// When `capture` is non-null, it receives the target model's report for the
/// sampled token, taken before any Accept changes the distribution.
template<typename IsStop>
DraftDecision VerifyDraft(std::span<const float> logits, std::int32_t draft,
                          sampling::SamplerState& sampler, IsStop is_stop,
                          sampling::CapturedTokenLogprobs* capture = nullptr) {
  const auto rng = sampler.rng_state();
  const auto token = sampler.Sample(logits);
  if (capture != nullptr) {
    *capture = sampler.CaptureLogprobs(logits, token, sampler.logprobs_top_n());
  }
  return DecideDraft(token, draft, rng, sampler, is_stop);
}

/// The same decision from the upper part of the row, or nothing (and no draw)
/// when the row does not decide the sample.
template<typename IsStop>
std::optional<DraftDecision> VerifyDraft(const sampling::PartialLogits& row,
                                         std::int32_t draft,
                                         sampling::SamplerState& sampler,
                                         IsStop is_stop) {
  const auto rng = sampler.rng_state();
  const auto token = sampler.Sample(row);
  if (!token)
    return std::nullopt;
  return DecideDraft(*token, draft, rng, sampler, is_stop);
}

/// Fork MTP (`sample_draft_top_k`, MTP_DRAFT_TOP_K = 10) reports
/// `cur_p->data[0].p` as the softmax over the top-k draft logits and skips
/// the draft when that value is below p_min. `candidates` is already sorted
/// by descending logit. With the gate off (unset on a profile whose default
/// has no gate, or a non-number) this is never called.
inline float ForkDraftTopProbability(const MtpCandidateLogits& candidates,
                                     std::size_t top_k = 10) {
  if (candidates.size == 0 || top_k == 0) {
    return 0.f;
  }
  const std::size_t k = std::min(top_k, candidates.size);
  const float max_l = candidates.logits[0];
  double sum = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    sum += static_cast<double>(expf(candidates.logits[i] - max_l));
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    return 0.f;
  }
  return static_cast<float>(1.0 / sum);
}

/// Settles the frontier row of the last step for a reader. `pending`: its copy
/// is still under way, `wait` ends it. `partial`: the step kept only the tokens
/// near the top, and `complete` computes the row when it is still `current`.
/// After a failure the flags stay, so that no later reader takes an older row
/// for this one.
template<typename Wait, typename Complete>
[[nodiscard]] bool SettleFrontier(bool& pending, bool& partial, bool current,
                                  const Wait& wait, const Complete& complete) {
  if (!pending && !partial)
    return true;
  if (!wait())
    return false;
  pending = false;
  if (partial && current && !complete())
    return false;
  partial = false;
  return true;
}

}  // namespace superroc::models::qwen38_flash_next

#endif
