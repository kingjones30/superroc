#ifndef SUPERROC_CORE_SPECULATIVE_SPEC_CONTROLLER_HPP_
#define SUPERROC_CORE_SPECULATIVE_SPEC_CONTROLLER_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

namespace superroc::speculative {

inline constexpr std::size_t kSpecLinks = 7;
inline constexpr std::size_t kSpecRows = 8;
inline constexpr std::size_t kSpecBins = 14;
inline constexpr std::size_t kSpecCtxBins = 4;

inline constexpr std::array<double, kSpecBins> kSpecBinCenters{
    {0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.925, 0.965, 0.985,
     0.994, 0.999}};

/// Acceptance by confidence bin measured with every draft verified
/// (2026-12-17): the sequential MTP drafter (top-10 confidence) and the
/// DFlash2 block drafter. Both are overconfident in the middle bins.
inline constexpr std::array<double, kSpecBins> kSpecMtpPrior = {
    0.050, 0.055, 0.186, 0.196, 0.334, 0.373, 0.397,
    0.573, 0.650, 0.750, 0.812, 0.895, 0.906, 0.990};
inline constexpr std::array<double, kSpecBins> kSpecDFlash2Prior = {
    0.040, 0.329, 0.275, 0.355, 0.396, 0.454, 0.514,
    0.488, 0.534, 0.592, 0.652, 0.645, 0.832, 0.952};

inline std::size_t SpecBin(float p) noexcept {
  if (!std::isfinite(p) || p <= 0.f) {
    return 0;
  }
  if (p < 0.9f) {
    const double scaled = std::floor(static_cast<double>(p) * 10.0);
    if (scaled < 1.0) {
      return 0;
    }
    if (scaled > 8.0) {
      return 8;
    }
    return static_cast<std::size_t>(scaled);
  }
  std::size_t bin = 9;
  if (p >= 0.95f) {
    bin += 1;
  }
  if (p >= 0.98f) {
    bin += 1;
  }
  if (p >= 0.99f) {
    bin += 1;
  }
  if (p >= 0.998f) {
    bin += 1;
  }
  return bin;
}

inline std::size_t SpecCtxBin(std::uint32_t ctx) noexcept {
  if (ctx < 4096u) {
    return 0;
  }
  if (ctx < 16384u) {
    return 1;
  }
  if (ctx < 65536u) {
    return 2;
  }
  return 3;
}

/// SUPERROC_SPEC_ACCEPT="a0,...,a13" (14 numbers in [0, 1]) replaces a
/// family's acceptance prior; anything else keeps `fallback`.
inline std::array<double, kSpecBins> SpecAcceptPrior(
    const char* env, const std::array<double, kSpecBins>& fallback) noexcept {
  if (env == nullptr)
    return fallback;
  std::array<double, kSpecBins> out{};
  const char* s = env;
  for (std::size_t i = 0; i < kSpecBins; ++i) {
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || !(v >= 0.0 && v <= 1.0))
      return fallback;
    out[i] = v;
    s = end;
    if (i + 1 < kSpecBins) {
      if (*s != ',')
        return fallback;
      ++s;
    }
  }
  return *s == '\0' ? out : fallback;
}

inline std::size_t DinkelbachPrefix(std::span<const double> a,
                                    std::span<const double> V,
                                    double lam) noexcept {
  const std::size_t n = a.size();
  if (V.size() < n + 2) {
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double x = a[i];
    if (!std::isfinite(x) || x < 0.0 || x > 1.0) {
      return 0;
    }
  }
  double best = -lam * V[1];
  std::size_t best_k = 0;
  double survival = 1.0;
  double sum_s = 0.0;
  for (std::size_t k = 1; k <= n; ++k) {
    survival *= a[k - 1];
    sum_s += survival;
    const double score = sum_s - lam * V[k + 1];
    if (score > best) {
      best = score;
      best_k = k;
    }
  }
  return best_k;
}

inline double BlockValue(std::span<const double> a, std::span<const double> V,
                         double lam) noexcept {
  const std::size_t n = a.size();
  if (V.size() < n + 2) {
    return 0.0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const double x = a[i];
    if (!std::isfinite(x) || x < 0.0 || x > 1.0) {
      return 0.0;
    }
  }
  double best = 0.0;
  double survival = 1.0;
  double sum_s = 0.0;
  for (std::size_t k = 1; k <= n; ++k) {
    survival *= a[k - 1];
    sum_s += survival;
    const double score = sum_s - lam * (V[k + 1] - V[1]);
    if (score > best) {
      best = score;
    }
  }
  return best;
}

inline bool SeqVerify(double survival_before, double a, double dV,
                      double lam) noexcept {
  return survival_before * a >= lam * dV;
}

inline bool SeqDraftNext(double survival, std::span<const double> next_prob,
                         std::span<const double> next_rate, double dV_next,
                         double per_draft, double lam) noexcept {
  if (next_prob.size() != kSpecBins || next_rate.size() != kSpecBins) {
    return false;
  }
  double sum = 0.0;
  for (std::size_t b = 0; b < kSpecBins; ++b) {
    const double raw = survival * next_rate[b] - lam * dV_next;
    const double gain = raw > 0.0 ? raw : 0.0;
    sum += next_prob[b] * gain;
  }
  return sum >= lam * per_draft;
}

struct SpecCostPrior {
  float v1;
  float per_row;
  float c0;
  float per_draft;
  float block;
};

// Measured costs start at the prior and move 1/8 of the way to each accepted
// sample. A sample outside [0.5, 2] x the prior is a stall or a one-off (the
// round after a prompt, a cache capture) and is dropped, so one slow first
// round cannot price a width out of use. Unmeasured widths take the prior
// scaled by the measured/prior ratio of the measured widths of the same
// context bin.
class SpecCostModel {
public:
  SpecCostModel(SpecCostPrior prior, bool frozen) noexcept
      : prior_(prior), frozen_(frozen) {}

  void ObserveVerify(std::size_t rows, std::uint32_t ctx, float ms) noexcept {
    if (frozen_ || rows < 1u || rows > kSpecRows)
      return;
    Touch(verify_[SpecCtxBin(ctx)][rows - 1u], ms, PriorVerify(rows));
  }

  void ObserveDraftSeq(std::size_t drafted, float ms) noexcept {
    if (frozen_ || drafted < 1u || drafted > kSpecLinks)
      return;
    Touch(draft_[drafted - 1u], ms, PriorDraft(drafted));
  }

  void ObserveBlock(float ms) noexcept {
    if (frozen_)
      return;
    Touch(block_cell_, ms, prior_.block);
  }

  float Verify(std::size_t rows, std::uint32_t ctx) const noexcept {
    rows = rows < 1u ? 1u : rows > kSpecRows ? kSpecRows : rows;
    const std::size_t bin = SpecCtxBin(ctx);
    const Cell& self = verify_[bin][rows - 1u];
    if (self.count >= 3u)
      return self.estimate;
    double ratio = 0.0;
    int n = 0;
    for (std::size_t r = 1; r <= kSpecRows; ++r) {
      const Cell& cell = verify_[bin][r - 1u];
      if (cell.count >= 3u) {
        ratio += static_cast<double>(cell.estimate) / PriorVerify(r);
        ++n;
      }
    }
    const double scale = n ? std::clamp(ratio / n, 0.5, 2.0) : 1.0;
    return static_cast<float>(scale * PriorVerify(rows));
  }

  float DraftSeq(std::size_t drafted) const noexcept {
    if (drafted == 0u)
      return 0.f;
    if (drafted <= kSpecLinks && draft_[drafted - 1u].count >= 3u)
      return draft_[drafted - 1u].estimate;
    return static_cast<float>(PriorDraft(drafted));
  }

  float PerDraft() const noexcept {
    if (draft_[0].count >= 3u && draft_[1].count >= 3u)
      return std::max(0.f, DraftSeq(2) - DraftSeq(1));
    return prior_.per_draft;
  }

  float Block() const noexcept {
    return block_cell_.count >= 3u ? block_cell_.estimate : prior_.block;
  }

  std::array<double, kSpecRows + 1> VerifyTable(
      std::uint32_t ctx) const noexcept {
    std::array<double, kSpecRows + 1> table{};
    for (std::size_t r = 1; r <= kSpecRows; ++r)
      table[r] = static_cast<double>(Verify(r, ctx));
    return table;
  }

  double PriorVerify(std::size_t rows) const noexcept {
    return static_cast<double>(prior_.v1) +
           static_cast<double>(prior_.per_row) * static_cast<double>(rows - 1u);
  }

  double PriorDraft(std::size_t drafted) const noexcept {
    return static_cast<double>(prior_.c0) +
           static_cast<double>(prior_.per_draft) *
               static_cast<double>(drafted - 1u);
  }

private:
  struct Cell {
    float estimate = 0.f;
    std::uint32_t count = 0;
  };

  static void Touch(Cell& cell, float ms, double prior) noexcept {
    if (!std::isfinite(ms) || !(ms > 0.f))
      return;
    if (prior > 0.0) {
      if (ms > 2.0 * prior || ms < 0.5 * prior)
        return;
      if (cell.count == 0u)
        cell.estimate = static_cast<float>(prior);
      cell.estimate += 0.125f * (ms - cell.estimate);
    } else {
      // No prior (a cost this family does not have): first sample, then 1/8.
      if (cell.count >= 3u && ms > 2.f * cell.estimate)
        return;
      cell.estimate =
          cell.count == 0u ? ms : cell.estimate + 0.125f * (ms - cell.estimate);
    }
    if (cell.count < 1000000u)
      cell.count += 1u;
  }

  SpecCostPrior prior_;
  bool frozen_ = false;
  Cell verify_[kSpecCtxBins][kSpecRows]{};
  Cell draft_[kSpecLinks]{};
  Cell block_cell_{};
};

class SpecAcceptance {
public:
  explicit SpecAcceptance(const std::array<double, kSpecBins>& prior,
                          double prior_weight = 16.0) noexcept
      : prior_weight_(prior_weight) {
    for (std::size_t link = 0; link < kSpecLinks; ++link) {
      for (std::size_t bin = 0; bin < kSpecBins; ++bin) {
        judged_[link][bin] = prior_weight_;
        accepted_[link][bin] = prior_weight_ * prior[bin];
      }
    }
    for (std::size_t link = 0; link + 1 < kSpecLinks; ++link) {
      for (std::size_t from = 0; from < kSpecBins; ++from) {
        for (std::size_t to = 0; to < kSpecBins; ++to) {
          trans_[link][from][to] = 0.5;
        }
      }
    }
  }

  void Train(std::span<const float> kept, std::size_t accepted) noexcept {
    std::size_t n = kept.size();
    if (n > kSpecLinks) {
      n = kSpecLinks;
    }
    if (accepted < n) {
      n = accepted + 1;
    }
    for (std::size_t link = 0; link < n; ++link) {
      const std::size_t bin = SpecBin(kept[link]);
      judged_[link][bin] += 1.0;
      if (link < accepted) {
        accepted_[link][bin] += 1.0;
      }
      if (judged_[link][bin] > 1024.0 + prior_weight_) {
        judged_[link][bin] *= 0.5;
        accepted_[link][bin] *= 0.5;
      }
    }
  }

  double Rate(std::size_t link, std::size_t bin) const noexcept {
    link = ClampLink(link);
    bin = ClampBin(bin);
    const double judged = judged_[link][bin];
    if (!(judged > 0.0)) {
      return 0.0;
    }
    return accepted_[link][bin] / judged;
  }

  double Weight(std::size_t link, std::size_t bin) const noexcept {
    return judged_[ClampLink(link)][ClampBin(bin)];
  }

  void ObserveChain(std::span<const float> drafted) noexcept {
    const std::size_t n =
        drafted.size() < kSpecLinks ? drafted.size() : kSpecLinks;
    for (std::size_t i = 0; i + 1 < n; ++i) {
      const std::size_t from = SpecBin(drafted[i]);
      const std::size_t to = SpecBin(drafted[i + 1]);
      trans_[i][from][to] += 1.0;
    }
  }

  std::array<double, kSpecBins> Next(std::size_t link,
                                     std::size_t bin) const noexcept {
    if (link >= kSpecLinks - 1) {
      link = kSpecLinks - 2;
    }
    bin = ClampBin(bin);
    double total = 0.0;
    for (std::size_t to = 0; to < kSpecBins; ++to) {
      total += trans_[link][bin][to];
    }
    std::array<double, kSpecBins> out{};
    if (!(total > 0.0)) {
      const double uniform = 1.0 / static_cast<double>(kSpecBins);
      for (std::size_t to = 0; to < kSpecBins; ++to) {
        out[to] = uniform;
      }
      return out;
    }
    for (std::size_t to = 0; to < kSpecBins; ++to) {
      out[to] = trans_[link][bin][to] / total;
    }
    return out;
  }

private:
  static std::size_t ClampLink(std::size_t link) noexcept {
    return link < kSpecLinks ? link : kSpecLinks - 1;
  }

  static std::size_t ClampBin(std::size_t bin) noexcept {
    return bin < kSpecBins ? bin : kSpecBins - 1;
  }

  double prior_weight_ = 16.0;
  double judged_[kSpecLinks][kSpecBins]{};
  double accepted_[kSpecLinks][kSpecBins]{};
  double trans_[kSpecLinks - 1][kSpecBins][kSpecBins]{};
};

class SpecRate {
public:
  explicit SpecRate(double seed) noexcept : seed_(seed) {}

  void Observe(double tokens, double ms) noexcept {
    if (!std::isfinite(ms) || !(ms > 0.0)) {
      return;
    }
    if (count_ == kRing) {
      sum_tokens_ -= tokens_[next_];
      sum_ms_ -= ms_[next_];
    } else {
      count_ += 1u;
    }
    tokens_[next_] = tokens;
    ms_[next_] = ms;
    sum_tokens_ += tokens;
    sum_ms_ += ms;
    next_ = (next_ + 1u) % kRing;
  }

  double Lambda() const noexcept {
    if (count_ == 0u) {
      return seed_;
    }
    const double ratio = sum_tokens_ / sum_ms_;
    const double lo = 0.5 * seed_;
    const double hi = 2.0 * seed_;
    if (ratio < lo) {
      return lo;
    }
    if (ratio > hi) {
      return hi;
    }
    return ratio;
  }

private:
  static constexpr std::size_t kRing = 64;
  double seed_ = 0.0;
  double tokens_[kRing]{};
  double ms_[kRing]{};
  double sum_tokens_ = 0.0;
  double sum_ms_ = 0.0;
  std::size_t count_ = 0;
  std::size_t next_ = 0;
};

class SpecSkipTable {
public:
  static std::size_t Cell(int previous_outcome, int mean_p_tercile,
                          int anchor_tercile) noexcept {
    const int outcome = Clamp3(previous_outcome);
    const int mean_p = Clamp3(mean_p_tercile);
    const int anchor = Clamp3(anchor_tercile);
    return static_cast<std::size_t>((outcome * 3 + mean_p) * 3 + anchor);
  }

  void Observe(std::size_t cell, double value) noexcept {
    if (cell >= kCells) {
      return;
    }
    Slot& slot = slots_[cell];
    slot.count += 1u;
    const std::uint32_t denom = slot.count < 256u ? slot.count : 256u;
    slot.mean += (value - slot.mean) / static_cast<double>(denom);
  }

  bool ShouldCall(std::size_t cell, double lam, double block_ms) noexcept {
    if (cell >= kCells) {
      return true;
    }
    Slot& slot = slots_[cell];
    if (slot.count < 4u || slot.mean - lam * block_ms >= 0.0) {
      return true;
    }
    slot.skips += 1u;
    return slot.skips % 8u == 0u;
  }

private:
  static constexpr std::size_t kCells = 27;

  struct Slot {
    double mean = 0.0;
    std::uint32_t count = 0;
    std::uint32_t skips = 0;
  };

  static int Clamp3(int value) noexcept {
    if (value < 0) {
      return 0;
    }
    if (value > 2) {
      return 2;
    }
    return value;
  }

  Slot slots_[kCells]{};
};

struct SpecConfig {
  std::size_t limit;
  SpecCostPrior prior;
  double lam_seed;
  bool frozen;
  std::array<double, kSpecBins> accept_prior = kSpecBinCenters;
};

class SpecController {
public:
  explicit SpecController(const SpecConfig& config) noexcept
      : cost_(config.prior, config.frozen),
        acceptance_(config.accept_prior),
        rate_(config.lam_seed),
        limit_(config.limit),
        frozen_(config.frozen) {}

  /// One call per decode round. Every 16th round explores: the rate used for
  /// pricing is halved, so a slightly wider width is tried and measured
  /// (greedy only: frozen controllers never explore).
  void BeginRound() noexcept { ++round_; }
  bool Exploring() const noexcept {
    return !frozen_ && round_ != 0u && round_ % 16u == 0u;
  }
  double PricingRate() const noexcept {
    return Exploring() ? 0.5 * rate_.Lambda() : rate_.Lambda();
  }

  double RateFor(std::size_t link, float p) const noexcept {
    return acceptance_.Rate(link, SpecBin(p));
  }

  std::size_t ChoosePrefix(std::span<const float> p,
                           std::uint32_t ctx) const noexcept {
    std::array<double, kSpecLinks> a{};
    std::size_t n = 0;
    if (!FillRates(p, a, n)) {
      return 0;
    }
    const std::array<double, kSpecRows + 1> table = cost_.VerifyTable(ctx);
    return DinkelbachPrefix(std::span<const double>(a.data(), n), table,
                            PricingRate());
  }

  double PrefixValue(std::span<const float> p,
                     std::uint32_t ctx) const noexcept {
    std::array<double, kSpecLinks> a{};
    std::size_t n = 0;
    if (!FillRates(p, a, n)) {
      return 0.0;
    }
    const std::array<double, kSpecRows + 1> table = cost_.VerifyTable(ctx);
    return BlockValue(std::span<const double>(a.data(), n), table,
                      rate_.Lambda());
  }

  bool VerifyDraft(std::size_t link, double survival_before, float p,
                   std::uint32_t ctx) const noexcept {
    const double dV = static_cast<double>(cost_.Verify(link + 2, ctx)) -
                      static_cast<double>(cost_.Verify(link + 1, ctx));
    return SeqVerify(survival_before, RateFor(link, p), dV, PricingRate());
  }

  bool DraftNext(std::size_t link, double survival, float p,
                 std::uint32_t ctx) const noexcept {
    if (link >= limit_ || link + 1 >= limit_) {
      return false;
    }
    std::array<double, kSpecBins> rates{};
    for (std::size_t bin = 0; bin < kSpecBins; ++bin) {
      rates[bin] = acceptance_.Rate(link + 1, bin);
    }
    const std::array<double, kSpecBins> next =
        acceptance_.Next(link, SpecBin(p));
    const double dV = static_cast<double>(cost_.Verify(link + 3, ctx)) -
                      static_cast<double>(cost_.Verify(link + 2, ctx));
    return SeqDraftNext(survival, next, rates, dV,
                        static_cast<double>(cost_.PerDraft()), PricingRate());
  }

  bool CallDrafter(std::size_t cell) noexcept {
    return skip_.ShouldCall(cell, rate_.Lambda(),
                            static_cast<double>(cost_.Block()));
  }

  void ObserveRound(std::span<const float> verified_p, std::size_t accepted,
                    std::size_t tokens, std::size_t rows, std::size_t drafted,
                    double draft_ms, double verify_ms,
                    std::uint32_t ctx) noexcept {
    acceptance_.Train(verified_p, accepted);
    rate_.Observe(static_cast<double>(tokens), draft_ms + verify_ms);
    cost_.ObserveVerify(rows, ctx, static_cast<float>(verify_ms));
    if (drafted >= 1u && drafted <= kSpecLinks) {
      cost_.ObserveDraftSeq(drafted, static_cast<float>(draft_ms));
    }
  }

  void ObserveChain(std::span<const float> drafted) noexcept {
    acceptance_.ObserveChain(drafted);
  }

  void ObserveBlock(float ms) noexcept { cost_.ObserveBlock(ms); }

  void ObserveSkipValue(std::size_t cell, double value) noexcept {
    skip_.Observe(cell, value);
  }

  double Lambda() const noexcept { return rate_.Lambda(); }

  const SpecCostModel& Cost() const noexcept { return cost_; }

  const SpecAcceptance& Acceptance() const noexcept { return acceptance_; }

private:
  bool FillRates(std::span<const float> p, std::array<double, kSpecLinks>& out,
                 std::size_t& n) const noexcept {
    n = p.size();
    if (n > limit_) {
      n = limit_;
    }
    if (n > kSpecLinks) {
      return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = RateFor(i, p[i]);
    }
    return true;
  }

  SpecCostModel cost_;
  SpecAcceptance acceptance_;
  SpecRate rate_;
  SpecSkipTable skip_;
  std::size_t limit_ = 0;
  std::uint64_t round_ = 0;
  bool frozen_ = false;
};

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_SPEC_CONTROLLER_HPP_
