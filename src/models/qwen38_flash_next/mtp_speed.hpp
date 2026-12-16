#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "src/models/qwen38_flash_next/mtp_policy.hpp"

namespace superroc::models::qwen38_flash_next {

// Session-local greedy heuristic. Attempted depth includes the last draft
// forward even if the confidence gate prevented it reaching verification.
// Each conditional success means the draft produced a committed token.
class MtpSpeedPolicy {
public:
  void Observe(std::size_t attempts, std::size_t accepted, float ms) noexcept {
    if (!attempts || attempts > kMaxMtpDraftTokens || accepted > attempts)
      return;
    ++cycles_;
    // Only the first failure is observed. Its unverified tail is censored.
    for (std::size_t i = 1; i <= attempts && i <= accepted + 1; ++i) {
      auto& p = depth_[i].p;
      p += .25F * ((i <= accepted ? 1.F : 0.F) - p);
    }
    // Discard first-use graph capture for each depth. Limit the influence
    // of transient stalls before blending adjacent costs.
    auto& d = depth_[attempts];
    if (!std::isfinite(ms) || ms <= 0.F || cycles_ == 1)
      return;
    if (d.samples == 0) {
      d.samples = 1;
    } else if (d.samples == 1) {
      d.ms = ms;
      ++d.samples;
    } else {
      d.ms += .25F * (std::clamp(ms, d.ms * .75F, d.ms * 1.25F) - d.ms);
      d.samples = std::min(8U, d.samples + 1);
    }
  }

  [[nodiscard]] bool Extend(std::size_t drafts, std::uint32_t context,
                            float chain_p, float expected) const noexcept {
    if (drafts == 0 || drafts >= kMaxMtpDraftTokens ||
        !(chain_p > 0.F && chain_p <= 1.F) || !(expected >= 1.F))
      return false;
    // Every eighth cycle lets the ordinary planner probe through stale
    // depths. Near-certain runs need not wait for the probe.
    if (cycles_ % 8 == 7 || chain_p >= .95F)
      return true;
    const auto costs = MtpCycleCosts(context, 1);
    const float prior = costs[drafts + 1] / costs[drafts] - 1.F;
    const auto& here = depth_[drafts];
    const auto& next = depth_[drafts + 1];
    float marginal = prior;
    if (here.samples >= 3 && next.samples >= 3) {
      const float measured = next.ms / here.ms - 1.F;
      marginal = .5F * (prior + std::clamp(measured, 0.F, 2.F * prior));
    }
    // E[extra committed tokens] > E[current tokens] * relative extra cost.
    return chain_p * next.p > expected * marginal;
  }

private:
  struct Depth {
    float p = .75F;
    float ms = 0.F;
    unsigned samples = 0;
  };
  std::array<Depth, kMaxMtpDraftTokens + 1> depth_{};
  std::uint64_t cycles_ = 0;
};

}  // namespace superroc::models::qwen38_flash_next
