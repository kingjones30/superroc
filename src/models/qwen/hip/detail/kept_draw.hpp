#pragma once
// Draws from the top of a target row that come out like LaunchGPUSampling's
// from the whole row: the same order of additions, the same random numbers.

#include <cstdint>
#include <optional>
#include <utility>

#include "src/core/sampling.hpp"

namespace superroc::hip::detail {

/// The odds of a kept row in the order in which the device adds them up: best
/// first where it has to sort the row, by token id where it does not. Nothing
/// when a token below the row's floor could change them.
inline std::optional<sampling::SamplingDistribution> KeptOdds(
    const sampling::PartialLogits& row, const sampling::SamplerState& sampler) {
  auto odds = sampler.Distribution(row);
  const auto& config = sampler.config();
  const bool sorted = config.top_k > 0 || config.top_p < 1.0F ||
                      (config.min_p > 0.0F && config.min_keep > 1);
  if (odds && !sorted)
    odds->OrderByToken();
  return odds;
}

/// `draw` with the state of the random numbers, which moves on by one number
/// even where one token is left and nothing needs drawing, as on the device.
template<class Draw>
sampling::TokenId DrawOnce(sampling::SamplerState& sampler, Draw&& draw) {
  const std::uint64_t before = sampler.rng_state();
  const auto token = std::forward<Draw>(draw)(sampler.mutable_rng_state());
  if (sampler.rng_state() == before)
    (void)sampler.Uniform();
  return token;
}

}  // namespace superroc::hip::detail
