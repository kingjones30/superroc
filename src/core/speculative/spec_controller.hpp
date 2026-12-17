#ifndef SUPERROC_CORE_SPECULATIVE_SPEC_CONTROLLER_HPP_
#define SUPERROC_CORE_SPECULATIVE_SPEC_CONTROLLER_HPP_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace superroc::speculative {

inline constexpr std::size_t kSpecLinks = 7;
inline constexpr std::size_t kSpecRows = 8;
inline constexpr std::size_t kSpecBins = 14;
inline constexpr std::size_t kSpecCtxBins = 4;

inline constexpr std::array<double, kSpecBins> kSpecBinCenters{{
    0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85,
    0.925, 0.965, 0.985, 0.994, 0.999}};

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

inline std::size_t DinkelbachPrefix(std::span<const double> a, std::span<const double> V,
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

inline double BlockValue(std::span<const double> a, std::span<const double> V, double lam) noexcept {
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

inline bool SeqVerify(double survival_before, double a, double dV, double lam) noexcept {
  return survival_before * a >= lam * dV;
}

inline bool SeqDraftNext(double survival, std::span<const double> next_prob,
                         std::span<const double> next_rate, double dV_next, double per_draft,
                         double lam) noexcept {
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

class SpecCostModel {
 public:
  SpecCostModel(SpecCostPrior prior, bool frozen) noexcept : prior_(prior), frozen_(frozen) {}

  void ObserveVerify(std::size_t rows, std::uint32_t ctx, float ms) noexcept {
    if (frozen_ || rows < 1u || rows > kSpecRows) {
      return;
    }
    Touch(verify_[SpecCtxBin(ctx)][rows - 1u], ms);
  }

  void ObserveDraftSeq(std::size_t drafted, float ms) noexcept {
    if (frozen_ || drafted < 1u || drafted > kSpecLinks) {
      return;
    }
    Touch(draft_[drafted - 1u], ms);
  }

  void ObserveBlock(float ms) noexcept {
    if (frozen_) {
      return;
    }
    Touch(block_cell_, ms);
  }

  float Verify(std::size_t rows, std::uint32_t ctx) const noexcept {
    if (rows < 1u) {
      rows = 1u;
    }
    if (rows > kSpecRows) {
      rows = kSpecRows;
    }
    const std::size_t ctx_bin = SpecCtxBin(ctx);
    const Cell& self = verify_[ctx_bin][rows - 1u];
    if (self.count >= 3u) {
      return self.estimate;
    }
    int fit_n = 0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (std::size_t r = 1; r <= kSpecRows; ++r) {
      const Cell& cell = verify_[ctx_bin][r - 1u];
      if (cell.count >= 3u) {
        fit_n += 1;
        sum_x += static_cast<double>(r);
        sum_y += static_cast<double>(cell.estimate);
      }
    }
    if (fit_n >= 2) {
      const double mean_x = sum_x / static_cast<double>(fit_n);
      const double mean_y = sum_y / static_cast<double>(fit_n);
      double num = 0.0;
      double den = 0.0;
      for (std::size_t r = 1; r <= kSpecRows; ++r) {
        const Cell& cell = verify_[ctx_bin][r - 1u];
        if (cell.count >= 3u) {
          const double dx = static_cast<double>(r) - mean_x;
          num += dx * (static_cast<double>(cell.estimate) - mean_y);
          den += dx * dx;
        }
      }
      const double slope = den > 0.0 ? num / den : 0.0;
      const double intercept = mean_y - slope * mean_x;
      return static_cast<float>(intercept + slope * static_cast<double>(rows));
    }
    return prior_.v1 + prior_.per_row * static_cast<float>(rows - 1u);
  }

  float DraftSeq(std::size_t drafted) const noexcept {
    if (drafted == 0u) {
      return 0.f;
    }
    if (drafted <= kSpecLinks) {
      const Cell& cell = draft_[drafted - 1u];
      if (cell.count >= 3u) {
        return cell.estimate;
      }
    }
    return prior_.c0 + prior_.per_draft * static_cast<float>(drafted - 1u);
  }

  float PerDraft() const noexcept {
    if (draft_[0].count >= 3u && draft_[1].count >= 3u) {
      return DraftSeq(2) - DraftSeq(1);
    }
    return prior_.per_draft;
  }

  float Block() const noexcept {
    if (block_cell_.count >= 3u) {
      return block_cell_.estimate;
    }
    return prior_.block;
  }

  std::array<double, kSpecRows + 1> VerifyTable(std::uint32_t ctx) const noexcept {
    std::array<double, kSpecRows + 1> table{};
    table[0] = 0.0;
    for (std::size_t r = 1; r <= kSpecRows; ++r) {
      table[r] = static_cast<double>(Verify(r, ctx));
    }
    return table;
  }

 private:
  struct Cell {
    float estimate = 0.f;
    std::uint32_t count = 0;
  };

  static void Touch(Cell& cell, float ms) noexcept {
    if (!std::isfinite(ms) || !(ms > 0.f)) {
      return;
    }
    if (cell.count >= 3u && ms > 2.f * cell.estimate) {
      return;
    }
    if (cell.count == 0u) {
      cell.estimate = ms;
    } else {
      cell.estimate += 0.125f * (ms - cell.estimate);
    }
    if (cell.count < 1000000u) {
      cell.count += 1u;
    }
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
    const std::size_t n = drafted.size() < kSpecLinks ? drafted.size() : kSpecLinks;
    for (std::size_t i = 0; i + 1 < n; ++i) {
      const std::size_t from = SpecBin(drafted[i]);
      const std::size_t to = SpecBin(drafted[i + 1]);
      trans_[i][from][to] += 1.0;
    }
  }

  std::array<double, kSpecBins> Next(std::size_t link, std::size_t bin) const noexcept {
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
  static std::size_t Cell(int previous_outcome, int mean_p_tercile, int anchor_tercile) noexcept {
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
};

class SpecController {
 public:
  explicit SpecController(const SpecConfig& config) noexcept
      : cost_(config.prior, config.frozen),
        acceptance_(kSpecBinCenters),
        rate_(config.lam_seed),
        limit_(config.limit) {}

  double RateFor(std::size_t link, float p) const noexcept {
    return acceptance_.Rate(link, SpecBin(p));
  }

  std::size_t ChoosePrefix(std::span<const float> p, std::uint32_t ctx) const noexcept {
    std::array<double, kSpecLinks> a{};
    std::size_t n = 0;
    if (!FillRates(p, a, n)) {
      return 0;
    }
    const std::array<double, kSpecRows + 1> table = cost_.VerifyTable(ctx);
    return DinkelbachPrefix(std::span<const double>(a.data(), n), table, rate_.Lambda());
  }

  double PrefixValue(std::span<const float> p, std::uint32_t ctx) const noexcept {
    std::array<double, kSpecLinks> a{};
    std::size_t n = 0;
    if (!FillRates(p, a, n)) {
      return 0.0;
    }
    const std::array<double, kSpecRows + 1> table = cost_.VerifyTable(ctx);
    return BlockValue(std::span<const double>(a.data(), n), table, rate_.Lambda());
  }

  bool VerifyDraft(std::size_t link, double survival_before, float p,
                   std::uint32_t ctx) const noexcept {
    const double dV = static_cast<double>(cost_.Verify(link + 2, ctx)) -
                      static_cast<double>(cost_.Verify(link + 1, ctx));
    return SeqVerify(survival_before, RateFor(link, p), dV, rate_.Lambda());
  }

  bool DraftNext(std::size_t link, double survival, float p, std::uint32_t ctx) const noexcept {
    if (link >= limit_ || link + 1 >= limit_) {
      return false;
    }
    std::array<double, kSpecBins> rates{};
    for (std::size_t bin = 0; bin < kSpecBins; ++bin) {
      rates[bin] = acceptance_.Rate(link + 1, bin);
    }
    const std::array<double, kSpecBins> next = acceptance_.Next(link, SpecBin(p));
    const double dV = static_cast<double>(cost_.Verify(link + 3, ctx)) -
                      static_cast<double>(cost_.Verify(link + 2, ctx));
    return SeqDraftNext(survival, next, rates, dV, static_cast<double>(cost_.PerDraft()),
                        rate_.Lambda());
  }

  bool CallDrafter(std::size_t cell) noexcept {
    return skip_.ShouldCall(cell, rate_.Lambda(), static_cast<double>(cost_.Block()));
  }

  void ObserveRound(std::span<const float> verified_p, std::size_t accepted, std::size_t tokens,
                    std::size_t rows, std::size_t drafted, double draft_ms, double verify_ms,
                    std::uint32_t ctx) noexcept {
    acceptance_.Train(verified_p, accepted);
    rate_.Observe(static_cast<double>(tokens), draft_ms + verify_ms);
    cost_.ObserveVerify(rows, ctx, static_cast<float>(verify_ms));
    if (drafted >= 1u && drafted <= kSpecLinks) {
      cost_.ObserveDraftSeq(drafted, static_cast<float>(draft_ms));
    }
  }

  void ObserveChain(std::span<const float> drafted) noexcept { acceptance_.ObserveChain(drafted); }

  void ObserveBlock(float ms) noexcept { cost_.ObserveBlock(ms); }

  void ObserveSkipValue(std::size_t cell, double value) noexcept { skip_.Observe(cell, value); }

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
};

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_SPEC_CONTROLLER_HPP_
