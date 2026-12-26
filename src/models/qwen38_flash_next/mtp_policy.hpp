#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_MTP_POLICY_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_MTP_POLICY_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>

#include "src/core/speculative/round_cost.hpp"
#include "src/models/qwen38_flash_next/mtp_costs.hpp"

namespace superroc::models::qwen38_flash_next {

inline constexpr std::uint32_t kMaxMtpDraftTokens = 7;
/// What an extra draft row costs against its table price when a request decodes
/// alone. Measured on 16 prose prompts at 5 of 10 routed experts, tokens per
/// second: 1.0 54.0, 0.7 55.2, 0.5 56.1, 0.3 55.6. Greedy words do not depend
/// on the width, so this moves speed only.
inline constexpr float kMtpRowPriceAlone = 0.5F;
/// SUPERROC_FN_ROW_PRICE=<number in (0, 1]> replaces kMtpRowPriceAlone in the
/// length controller's width choice; unset or invalid keeps 0.5.
[[nodiscard]] inline float MtpRowPriceAlone() noexcept {
  static const float value = [] {
    const char* env = std::getenv("SUPERROC_FN_ROW_PRICE");
    if (env == nullptr || env[0] == '\0')
      return kMtpRowPriceAlone;
    char* end = nullptr;
    const float v = std::strtof(env, &end);
    return end != env && *end == '\0' && v > 0.F && v <= 1.F
               ? v
               : kMtpRowPriceAlone;
  }();
  return value;
}
/// Plain tokens a request in a shared batch decodes after its drafts stop
/// paying.
inline constexpr std::uint32_t kMtpSharedRetryTokens = 16;

/// What one verified cycle tells the length controller (accepted, drafted).
/// `mtp_drafts` neural drafts come first, then copied ones; `accepted` counts
/// every kept proposal. After a fully accepted neural part, accepted copies
/// count as accepted drafts: a copy that ended drafting early would otherwise
/// make a perfect chain look short. A cycle without a neural draft says
/// nothing about the draft head. A target stop ends the request; it does not
/// classify the remaining proposals as failed predictions.
struct MtpObservation {
  std::uint32_t accepted;
  std::uint32_t drafted;
};
[[nodiscard]] constexpr std::optional<MtpObservation> ObserveDraftCycle(
    std::uint32_t mtp_drafts, std::uint32_t accepted, bool stop) noexcept {
  if (mtp_drafts == 0)
    return std::nullopt;
  const std::uint32_t mtp_accepted = std::min(accepted, mtp_drafts);
  const bool mtp_all = mtp_accepted == mtp_drafts;
  const std::uint32_t observed = mtp_all ? accepted : mtp_accepted;
  return MtpObservation{observed, stop || mtp_all ? observed : mtp_drafts};
}

struct MtpLengthState {
  std::array<float, kMaxMtpDraftTokens> successes;
  std::array<float, kMaxMtpDraftTokens> failures;
  std::uint32_t retry_tokens{0};
  std::uint32_t probe_depth{0};
  std::uint32_t explored_depth{0};
  std::uint32_t probe_delay{0};
  std::uint32_t failed_depths{0};
};

// Length depends on committed acceptance history, never request timings.
// Only the first rejected draft is an observed failure; its unverified tail
// and a fully accepted, budget-limited chain are censored observations.
class MtpLengthController {
public:
  explicit MtpLengthController(std::uint32_t limit,
                               std::uint32_t concurrency = 1)
      : limit_(std::clamp(limit, 1U, kMaxMtpDraftTokens)),
        concurrency_(std::clamp(concurrency, 1U, 8U)) {
    Reset();
  }

  // `concurrency` prices this cycle at another occupancy than the configured
  // one; 0 keeps the configured value. Sampled requests keep it for seeded
  // replay. Greedy output does not depend on the width.
  [[nodiscard]] std::uint32_t Choose(
      std::uint32_t budget, std::uint32_t context = 0,
      std::uint32_t concurrency = 0) const noexcept {
    const auto cap = std::min(budget, limit_);
    if (cap == 0 || state_.retry_tokens != 0) {
      return 0;
    }
    // An unprofitable history still keeps one proposal to detect recovery.
    return std::min(cap, std::max({1U, BestLength(cap, context, concurrency),
                                   state_.probe_depth}));
  }

  [[nodiscard]] float ExpectedTokens(std::uint32_t drafts) const noexcept {
    float expected = 1.0F, survival = 1.0F;
    for (unsigned depth = 0; depth < std::min(drafts, limit_); ++depth) {
      survival *= Probability(depth);
      expected += survival;
    }
    return expected;
  }

  // Compare E[tokens]/cost for the current prefix and one extra draft
  // before running that draft head. The first two drafts follow the usual
  // gates. Their committed conditional acceptance estimates stay current
  // even while deep rows are skipped, so a weak tail can recover.
  [[nodiscard]] bool WorthExtending(std::size_t drafts, std::uint32_t context,
                                    float chain_p,
                                    float expected) const noexcept {
    if (drafts >= limit_)
      return false;
    if (drafts < 2)
      return true;
    const float next = 0.5F * (Probability(0) + Probability(1));
    const auto costs = MtpCycleCosts(context, 1);
    // Use the full measured marginal price here. This decision avoids
    // both recursive drafting and verification of the next row.
    const float extra = costs[drafts + 1] - costs[drafts];
    return chain_p * next * costs[drafts] > expected * extra;
  }

  void Observe(std::size_t accepted, std::size_t drafted,
               std::uint32_t context = 0,
               std::uint32_t concurrency = 0) noexcept {
    if (drafted == 0)
      return;
    drafted = std::min<std::size_t>(drafted, limit_);
    accepted = std::min(accepted, drafted);
    const auto observed = accepted + (accepted < drafted ? 1 : 0);
    for (std::size_t depth = 0; depth < observed; ++depth) {
      state_.successes[depth] =
          0.75F * state_.successes[depth] + (depth < accepted ? 1.0F : 0.0F);
      state_.failures[depth] =
          0.75F * state_.failures[depth] + (depth == accepted ? 1.0F : 0.0F);
    }
    // A fully accepted chain supplies no observations for its tail. Probe
    // farther rather than permanently treating those depths as the prior.
    state_.probe_depth = 0;
    if (accepted == drafted && drafted < limit_) {
      if (drafted >= state_.explored_depth || state_.probe_delay == 0) {
        state_.probe_depth = std::min<std::uint32_t>(2 * drafted, limit_);
        state_.probe_delay = 16;
      } else {
        --state_.probe_delay;
      }
    }
    state_.explored_depth =
        std::max<std::uint32_t>(state_.explored_depth, observed);
    if (accepted < drafted)
      state_.failed_depths |= 1U << accepted;
    // Alone, one proposal costs little and sees a recovery at once. In a shared
    // batch an unprofitable draft also costs the others: wait a plain interval.
    const auto sharing = concurrency != 0 ? concurrency : concurrency_;
    if (sharing > 1 && BestLength(limit_, context, concurrency) == 0)
      state_.retry_tokens = kMtpSharedRetryTokens;
  }

  void ObserveArToken() noexcept {
    if (state_.retry_tokens != 0)
      --state_.retry_tokens;
  }

  void Reset() noexcept {
    state_.successes.fill(1.5F);
    state_.failures.fill(0.5F);
    state_.retry_tokens = 0;
    state_.probe_depth = 0;
    state_.explored_depth = 0;
    state_.probe_delay = 0;
    state_.failed_depths = 0;
  }

  [[nodiscard]] MtpLengthState State() const noexcept { return state_; }

  [[nodiscard]] bool Restore(const MtpLengthState& state) noexcept {
    if (state.retry_tokens > 16 || state.probe_depth > limit_ ||
        state.explored_depth > limit_ || state.probe_delay > 16 ||
        state.failed_depths >= (1U << limit_))
      return false;
    for (std::size_t depth = 0; depth < kMaxMtpDraftTokens; ++depth) {
      const float success = state.successes[depth];
      const float failure = state.failures[depth];
      if (!std::isfinite(success) || !std::isfinite(failure) ||
          success < 0.0F || failure < 0.0F ||
          !std::isfinite(success + failure) || success + failure <= 0.0F)
        return false;
    }
    state_ = state;
    return true;
  }

private:
  [[nodiscard]] float Probability(unsigned depth) const noexcept {
    return depth < state_.explored_depth &&
                   (state_.failed_depths & (1U << depth)) == 0
               ? 1.0F
               : state_.successes[depth] /
                     (state_.successes[depth] + state_.failures[depth]);
  }
  [[nodiscard]] std::uint32_t BestLength(
      std::uint32_t cap, std::uint32_t context,
      std::uint32_t concurrency) const noexcept {
    const auto sharing = concurrency == 0 ? concurrency_ : concurrency;
    const auto costs = MtpCycleCosts(context, sharing);
    const float row_price = sharing <= 1 ? MtpRowPriceAlone() : 1.0F;
    float survival = 1.0F;
    float expected_tokens = 1.0F;  // The sampled target anchor.
    float best_score = 1.0F;       // Ordinary target decoding.
    std::uint32_t best = 0;
    for (std::uint32_t length = 1; length <= cap; ++length) {
      const auto depth = length - 1;
      // An explored depth with no actual rejection remains optimistic.
      // Otherwise the prior alone shortens perfect chains and prevents
      // their less frequently sampled tails from collecting evidence.
      const float probability = Probability(depth);
      survival *= probability;
      expected_tokens += survival;
      const float cost = 1.0F + row_price * (costs[length] / costs[0] - 1.0F);
      const float score = expected_tokens / cost;
      if (score > best_score) {
        best_score = score;
        best = length;
      }
    }
    return best;
  }

  std::uint32_t limit_;
  std::uint32_t concurrency_;
  MtpLengthState state_{};
};

// Runtime costs belong to a physical batch, not an individual sequence.
// Separate occupancy/context bins avoid applying shallow C1 timings to C8.
// Greedy output is independent of the chosen width; sampled requests keep
// the deterministic per-session policy to preserve seeded replay.
class MtpBatchController {
public:
  struct Row {
    const MtpLengthController* acceptance;
    std::uint32_t budget;
  };

  [[nodiscard]] std::uint32_t Choose(std::span<const Row> rows,
                                     std::uint32_t context,
                                     bool ragged = false) const noexcept {
    if (rows.empty() || rows.size() > 8)
      return 0;
    const auto& cell = CellFor(rows.size(), context);
    // A finishing request only pays for the rows that fit its own
    // remaining budget. PrepareDecode clamps each row independently.
    std::uint32_t cap = ragged ? 0U : kMaxMtpDraftTokens;
    for (const auto& row : rows) {
      cap = ragged ? std::max(cap, std::min(kMaxMtpDraftTokens, row.budget))
                   : std::min(cap, row.budget);
    }
    if (cap == 0)
      return 0;
    // Periodic headless cycles measure the actual AR alternative, including
    // predictor catch-up. The next cycle can then resume speculation.
    const bool stable = last_concurrency_ == rows.size() &&
                        last_context_bin_ == ContextBin(context) &&
                        stable_cycles_ >= 2;
    if (stable && (cell.cost[0].Rounds() == 0 || cell.cycles % 32 < 2))
      return 0;
    // Copies may leave all neural costs unmeasured. Qualify the cheapest
    // width before widening: transitions include the previous catch-up,
    // and the first usable sample can still contain lazy allocation work.
    if (stable && cell.cost[0].Rounds() != 0 && cell.cost[1].Rounds() < 2)
      return 1;
    auto costs = MtpCycleCosts(context, rows.size());
    const float scale =
        cell.cost[0].Rounds() != 0
            ? static_cast<float>(cell.cost[0].Price()) / costs[0]
            : 1.0F;
    for (unsigned width = 0; width <= cap; ++width) {
      const auto& own = cell.cost[width];
      const float expected = costs[width] * scale;
      if (own.Rounds() < 2) {
        costs[width] = expected;
        continue;
      }
      // A width that did not run for a while costs at most what the plain
      // step says, so a price that was wrong is measured again.
      costs[width] = static_cast<float>(own.Price());
      if (own.Age(cell.cycles) > speculative::RoundCost::kFresh)
        costs[width] = std::min(costs[width], expected);
    }
    float best_score = rows.size() / costs[0];
    unsigned best = 0;
    for (unsigned width = 1; width <= cap; ++width) {
      float expected = 0;
      for (const auto& row : rows)
        expected += row.acceptance->ExpectedTokens(std::min(width, row.budget));
      const float score = expected / costs[width];
      if (score > best_score * 1.01F) {
        best_score = score;
        best = width;
      }
    }
    // Bounded exploration learns wider costs and conditional acceptance;
    // it also lets an AR-only batch detect a change in the workload.
    if (cell.cycles % 16 == 2)
      return std::min(cap, std::max(1U, best + 1));
    // The transition's catch-up is excluded by Observe. Hold a new probe
    // for two usable samples so its measured cost can inform the next choice.
    const auto probe_phase = cell.cycles % 16;
    if (stable && (probe_phase == 3 || probe_phase == 4) &&
        cell.last_drafts != 0 && cell.cost[cell.last_drafts].Rounds() < 2)
      return std::min(cap, cell.last_drafts);
    return best;
  }

  /// Lookup can widen verification and shorten neural drafting. Neither
  /// that cycle nor its following catch-up measures a neural width's cost.
  void SkipCycle() noexcept {
    last_concurrency_ = 0;
    stable_cycles_ = 0;
  }

  void Observe(std::size_t concurrency, std::uint32_t context,
               std::uint32_t drafts, float ms) noexcept {
    if (concurrency == 0 || concurrency > 8 || drafts > kMaxMtpDraftTokens ||
        !std::isfinite(ms) || ms <= 0)
      return;
    const auto bin = ContextBin(context);
    const bool same_cohort =
        last_concurrency_ == concurrency && last_context_bin_ == bin;
    stable_cycles_ = same_cohort ? std::min(stable_cycles_ + 1, 1000000U) : 1;
    last_concurrency_ = concurrency;
    last_context_bin_ = bin;
    auto& cell = CellFor(concurrency, context);
    // Catch-up belongs to the preceding chain. A transition from seven
    // proposals to three still replays the longer chain, so it cannot
    // measure the steady cost of three proposals (or of plain decoding).
    if (!same_cohort || drafts != cell.last_drafts) {
      cell.last_drafts = drafts;
      ++cell.cycles;
      return;
    }
    cell.last_drafts = drafts;
    ++cell.cycles;
    // The middle of the last cycles, the lower one of two: first-use work or
    // a pause of the machine in one of them does not set the price.
    cell.cost[drafts].Add(ms, cell.cycles);
  }

private:
  struct Cell {
    std::array<speculative::RoundCost, 8> cost{};
    std::uint64_t cycles{0};
    std::uint32_t last_drafts{0};
  };
  static unsigned ContextBin(std::uint32_t context) noexcept {
    unsigned bin = 0;
    for (unsigned bound = 4096; context >= bound && bin < 7; bound *= 2)
      ++bin;
    return bin;
  }
  Cell& CellFor(std::size_t concurrency, std::uint32_t context) noexcept {
    return cells_[concurrency - 1][ContextBin(context)];
  }
  const Cell& CellFor(std::size_t concurrency,
                      std::uint32_t context) const noexcept {
    return cells_[concurrency - 1][ContextBin(context)];
  }
  std::array<std::array<Cell, 8>, 8> cells_{};
  std::size_t last_concurrency_{0};
  unsigned last_context_bin_{0};
  unsigned stable_cycles_{0};
};

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_MTP_POLICY_HPP_
