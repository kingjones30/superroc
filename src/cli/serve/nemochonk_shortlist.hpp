#ifndef SUPERROC_CLI_SERVE_NEMOCHONK_SHORTLIST_HPP_
#define SUPERROC_CLI_SERVE_NEMOCHONK_SHORTLIST_HPP_

#include <algorithm>
#include <optional>
#include <span>

#include "src/core/sampling.hpp"

namespace superroc::server {

/// Only full-score greedy pairs may cross a watched thought. Never consume a
/// pending selection, prefix or forced closer speculatively.
inline bool CanCheckWatchedPair(const sampling::SamplerState& sampler) {
  const auto& cfg = sampler.config();
  return sampler.ReasoningBudgetActive() && cfg.temperature == 0.0F &&
         !sampler.LoopGuardCanForce() && !cfg.shapes_rows() &&
         !cfg.penalties_enabled() && !sampler.logprobs_enabled() &&
         !sampler.pending_sample() && !sampler.ForcedToken() &&
         !sampler.Reads();
}

/// A forced end after the first token rules out a second before GPU work.
/// Keep the same private sampler for the later target check.
inline std::optional<sampling::SamplerState> BeginWatchedPair(
    const sampling::SamplerState& owner, sampling::TokenId first) {
  std::optional<sampling::SamplerState> preview(owner);
  preview->Accept(first);
  if (preview->ForcedToken() || preview->ReasoningBudgetFired())
    return std::nullopt;
  return preview;
}

inline std::optional<sampling::TokenId> WatchedPairNext(
    sampling::SamplerState& preview, std::span<const float> row) {
  const auto next = preview.Sample(row);
  // Publication can stop after the first token. Never latch a budget event
  // for the second until the caller actually requests that token.
  preview.Accept(next);
  if (preview.ReasoningBudgetFired())
    return std::nullopt;
  return next;
}

/// Sampling that never takes a token far below the best one. A row of the
/// shortlist head (SUPERROC_NEMO_SHORT_HEAD) serves it: that head gives the
/// tokens near the best one their own scores and lowers the others.
inline bool SamplesNearTheBest(const sampling::SamplingConfig& cfg) {
  return cfg.uses_random_sampling() && cfg.min_p >= 0.005F &&
         cfg.temperature <= 1 && cfg.min_keep <= 1;
}

/// Whether the best token of `row` may not be written now. Then the choice is
/// among the others, and they can be far enough below it to be lowered.
inline bool BestIsBanned(std::span<const float> row,
                         const sampling::SamplerState& sampler) {
  if (row.empty() || !sampler.ReasoningBanActive())
    return false;
  return sampler.IsBanned(static_cast<sampling::TokenId>(
      std::max_element(row.begin(), row.end()) - row.begin()));
}

/// Whether the next token can be chosen from a row of the shortlist head.
inline bool ShortlistRowServes(std::span<const float> row,
                               const sampling::SamplerState& sampler) {
  const auto& cfg = sampler.config();
  return SamplesNearTheBest(cfg) && !cfg.shapes_rows() &&
         !cfg.penalties_enabled() && !sampler.logprobs_enabled() &&
         !BestIsBanned(row, sampler);
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_NEMOCHONK_SHORTLIST_HPP_
