#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

#include "src/models/qwen38_flash_next/mtp_policy.hpp"

namespace superroc::models::qwen38_flash_next {

/// Draft-head hidden-state norm. `env` is the text of LFN_MTP_HNORM_GROUPED or
/// nullptr. "1" = one RMS per hyper-connection stream, any other text = one RMS
/// over the whole row. Unset picks the profile's default: the 2048-wide
/// profile drafts better with the whole-row norm, the others per stream.
inline bool MtpHnormPerStream(const char* env, std::uint32_t hidden_size) {
  if (env != nullptr && env[0] != '\0') {
    return env[0] == '1' && env[1] == '\0';
  }
  return hidden_size != 2048;
}

/// Proposal gate. `env` is the text of LFN_MTP_P_MIN or nullptr. A draft whose
/// top probability is below the result is not proposed; a negative result
/// means no gate. A number is clamped to [0, 1]; text that is not a number
/// turns the gate off. Unset picks the profile's default.
inline float MtpProposalGate(const char* env, std::uint32_t hidden_size) {
  if (env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const float parsed = std::strtof(env, &end);
    if (end == env || !std::isfinite(parsed)) {
      return -1.F;
    }
    return std::min(1.F, std::max(0.F, parsed));
  }
  return hidden_size == 2048 ? 0.5F : -1.F;
}

// Proposal experiments require an explicit opt-in.
inline bool MtpFlagEnabled(const char* env) {
  return env && env[0] == '1' && env[1] == '\0';
}

inline bool MtpSingleGreedy(bool enabled, bool greedy,
                            std::uint32_t occupancy) {
  return enabled && greedy && occupancy == 1;
}

inline bool MtpAdaptiveEnabled(const char* value) {
  return value && std::string_view(value) == "adaptive";
}

// Single-user greedy only. Keep two independent estimates so occasional
// low-confidence first guesses never shorten a run of trusted proposals.
// Only the cost of an extra verifier row remains after a proposal
// has been computed. The bonus row is terminal. Never recurse from it.
// Widths measured on the 2560-wide 7-expert profile; no extrapolation.
inline bool MtpPaidBoundary(std::size_t previous, float survival,
                            float expected, float p, float minimum,
                            float chain_min, std::uint32_t context) noexcept {
  if (previous >= 7 || context > 4096 || !(p > 0.F && p < minimum) ||
      !(survival > 0.F && survival <= 1.F && survival >= chain_min) ||
      !(expected >= 1.F && expected <= 8.F))
    return false;
  // v22: complete cycle medians including the draft. Use the existing
  // single-user row discount only for the already-computed proposal.
  constexpr float ms[] = {27.64F, 32.61F, 37.63F, 43.78F,
                          48.38F, 51.92F, 56.94F, 63.34F};
  return survival * ms[previous] >
         expected * kMtpRowPriceAlone * (ms[previous + 1] - ms[previous]);
}

// Single-user Flash Next, short contexts only. Median paired incremental
// cycle times including one following catch-up, anchored at 25.20 ms.
// Compare expected milliseconds per committed token, including the anchor.
class MtpLocalPrice {
public:
  static unsigned Mode(const char* env) noexcept {
    if (!env || !env[0] || env[1])
      return 0;
    return env[0] == '1' ? 1U : env[0] == '2' ? 2U : 0U;
  }
  bool Pause() noexcept {
    if (recover_) {
      recover_ = false;
      return false;
    }
    // A low expected first hit also makes a second hit unlikely. Retry
    // at the next neural opportunity even if both estimates are still low.
    if (kOne >= kZero * (1.F + first_) &&
        kTwo >= kZero * (1.F + first_ * (1.F + second_))) {
      recover_ = true;
      return true;
    }
    return false;
  }
  bool VerifyPaid(float p, float minimum, float floor) const noexcept {
    return p > 0.F && p < minimum && p >= floor &&
           p * (kZero + kSpent) > kVerify;
  }
  bool Second(float p) const noexcept {
    return p > 0.F && p <= 1.F &&
           kOne * p * second_ > (1.F + p) * (kTwo - kOne);
  }
  void Observe(std::size_t accepted, std::size_t proposed) noexcept {
    if (accepted > proposed || proposed > kMaxMtpDraftTokens || !proposed)
      return;
    first_ += .35F * ((accepted > 0 ? 1.F : 0.F) - first_);
    // Only the first miss is judged. Do not punish a censored second token.
    if (proposed > 1 && accepted > 0)
      second_ += .2F * ((accepted > 1 ? 1.F : 0.F) - second_);
  }

private:
  static constexpr float kZero = 25.200F, kSpent = 1.320F, kVerify = 4.461F;
  static constexpr float kOne = kZero + 5.591F, kTwo = kOne + 5.044F;
  float first_ = .72F;
  float second_ = .63F;
  bool recover_ = false;
};

// A short prefix that was repeatedly accepted supplies no fresh evidence
// for the length planner's suppressed tail. Let the current confidence buy
// one more proposal at a time. Drafts six and seven require a prior, fully
// accepted long chain in addition to the confidence of the current prefix.
class Q4Chain66 {
public:
  static constexpr unsigned Mode(const char* env) noexcept {
    return env && env[0] >= '1' && env[0] <= '3' && env[1] == '\0'
               ? static_cast<unsigned>(env[0] - '0')
               : 0U;
  }

  // Only consecutive complete, uncopied neural rounds earn credit.
  void Observe(std::size_t drafted, std::size_t accepted) noexcept {
    if (!drafted || drafted != accepted || drafted > kMaxMtpDraftTokens) {
      *this = {};
      return;
    }
    streak_ = std::min(2U, streak_ + 1);
    long_hit_ = drafted >= 5;
  }

  [[nodiscard]] bool Extend(unsigned mode, std::size_t drafts,
                            std::size_t limit, float survival) const noexcept {
    if (!mode || mode > 3 || !drafts || drafts >= limit ||
        drafts >= kMaxMtpDraftTokens || !(survival > 0.F && survival <= 1.F))
      return false;
    if (drafts < 5)
      return (mode & 1U) && streak_ >= 2 && survival >= .75F;
    return (mode & 2U) && long_hit_ && survival >= .65F;
  }

private:
  unsigned streak_{0};
  bool long_hit_{false};
};

class MtpAdaptivePolicy {
public:
  [[nodiscard]] bool VerifyFirst(float p, float pmin, float pchain,
                                 std::uint32_t context) const noexcept {
    if (!(p > 0.F && p < pmin && p >= pchain))
      return false;
    const auto costs = MtpCycleCosts(context, 1);
    const float price = costs[1] / costs[0] - 1.F;
    // The first draft has already been computed. Start with its own
    // confidence, then discount it if marginal proposals usually fail.
    const float discount = Probe() ? 1.F : std::min(1.F, 2.F * weak_hit_);
    return p * discount > price;
  }

  [[nodiscard]] bool Extend(std::size_t drafts, float survival, float expected,
                            std::uint32_t context) const noexcept {
    if (!drafts || drafts >= kMaxMtpDraftTokens ||
        !(survival > 0.F && survival <= 1.F && expected >= 1.F))
      return false;
    // The existing length planner still sets the ceiling. Avoid repeatedly
    // truncating strong runs due to an old failure at a rarely seen depth.
    if (Probe() || hit_ >= .80F || survival >= .80F)
      return true;
    const auto costs = MtpCycleCosts(context, 1);
    const float marginal = costs[drafts + 1] / costs[drafts] - 1.F;
    return survival * hit_ > expected * marginal;
  }

  void Observe(std::size_t accepted, std::size_t proposed, bool rescued) {
    if (accepted > proposed || proposed > kMaxMtpDraftTokens)
      return;
    ++cycles_;
    if (rescued) {
      weak_hit_ += .25F * ((accepted ? 1.F : 0.F) - weak_hit_);
      return;
    }
    // A rejection censors the untested suffix. Decay once per judged
    // neural token so one successful run can restore full depth quickly.
    for (std::size_t i = 0; i < accepted; ++i)
      hit_ += .25F * (1.F - hit_);
    if (accepted < proposed)
      hit_ *= .75F;
  }

private:
  bool Probe() const noexcept { return cycles_ % 8 == 7; }

  float hit_ = .80F;
  float weak_hit_ = .50F;
  std::uint32_t cycles_ = 0;
};

// Credit only committed copies at the end of a fully accepted hybrid
// chain. A neural miss leaves some or all of the copy suffix untested.
inline bool MtpCopyTailCredit(bool enabled, bool greedy, bool deferred,
                              std::uint32_t occupancy, std::uint32_t neural,
                              std::uint32_t copied, std::uint32_t accepted) {
  return MtpSingleGreedy(enabled, greedy, occupancy) && !deferred &&
         neural > 0 && copied > 0 && copied == accepted;
}

// Optional floor on the cumulative top-ten probability of a deep chain.
// Malformed or disabled values leave the ordinary gates in sole control.
inline float MtpDeepMinimum(const char* env) {
  if (!env || !*env)
    return 0.F;
  char* end = nullptr;
  const float value = std::strtof(env, &end);
  return end != env && *end == '\0' && value > 0.F && value <= 1.F ? value
                                                                   : 0.F;
}

// chain_size counts the anchor plus already admitted neural drafts. Check
// both before paying for the next forward and before admitting its proposal.
// The prefix product cannot increase when another probability is multiplied.
inline bool MtpDeepCut(std::size_t chain_size, float chain_p, float minimum) {
  return minimum > 0.F && chain_size >= 6 &&
         !(chain_p >= minimum && chain_p <= 1.F);
}

// Only the first proposal can turn a plain one-token decode into a
// two-row verification without requiring another draft head forward.
inline bool MtpFirstVerify(bool enabled, std::size_t chain_size, float p,
                           float pmin, float pchain) {
  return enabled && chain_size == 1 && p > 0.F && p < pmin && p >= pchain;
}

enum class MtpGateAction { kExtend, kSkip, kVerifyLast };

inline MtpGateAction MtpGateDecision(float p, float chain_p, float pmin,
                                     float pchain, bool verify_boundary) {
  if (!(pmin >= 0.F && (p < pmin || chain_p < pchain))) {
    return MtpGateAction::kExtend;
  }
  // A zero top probability denotes a missing or invalid distribution.
  return verify_boundary && p > 0.F && std::isfinite(p)
             ? MtpGateAction::kVerifyLast
             : MtpGateAction::kSkip;
}

/// Cache in-pass grid. `env` is the text of SUPERROC_CACHE_INPASS_GRID or
/// nullptr. "1" takes the interior grid checkpoints as views of one pass, "0"
/// or any other text keeps every grid cut. Unset picks the profile's default:
/// the 2048-wide profile takes the views, the others keep the cuts.
inline bool CacheInPassGridOn(const char* env, std::uint32_t hidden_size) {
  if (env != nullptr && env[0] != '\0') {
    return env[0] == '1' && env[1] == '\0';
  }
  return hidden_size == 2048;
}

/// The text of SUPERROC_CACHE_INPASS_GRID, read once per process. Only the
/// text is remembered: the decision itself is CacheInPassGridOn on every
/// call, so it follows the caller's profile. One process may serve profiles
/// of different widths, and a remembered decision would fix the first one.
inline bool CacheInPassGridEnabled(std::uint32_t hidden_size) {
  static const std::optional<std::string> env = [] {
    const char* text = std::getenv("SUPERROC_CACHE_INPASS_GRID");
    return text != nullptr ? std::optional<std::string>(text) : std::nullopt;
  }();
  return CacheInPassGridOn(env ? env->c_str() : nullptr, hidden_size);
}

}  // namespace superroc::models::qwen38_flash_next
