#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace superroc::models::qwen38_flash_next {

// Request-local DFlash prefix pricing. The initial eight real cycles
// preserve both existing MTP fallback gates. No probe cycles or work across
// requests. Only timing of the complete successful cycle enters the estimate.
struct Q4Speed99 {
  unsigned mode{};
  unsigned observed{};
  mutable unsigned decisions{}, shorter{}, longer{};
  double correction[7]{}, samples[7]{};
  struct Slot {
    double mass{}, residual{};
  };
  Slot bands[7][4]{};
  static constexpr unsigned Band(float p) noexcept {
    return p < .50F ? 0 : p < .75F ? 1 : p < .92F ? 2 : 3;
  }
  // The cold prior includes draft, target, and a full-accept finish.
  // Based on a measured width trace, with the shorter 2/3 row path.
  // Keep estimates for every width so discontinuities need not be linear.
  static constexpr double Prior(unsigned index) noexcept {
    constexpr double ms[]{19.9, 21.4, 23.3, 25.2, 26.8, 28.4, 30.3};
    return ms[index];
  }
  static constexpr double Reject = 1.25;
  double Cost(unsigned index) const noexcept {
    return Prior(index) + correction[index] / (samples[index] + 6.);
  }
  void Observe(double elapsed, unsigned emitted, const float* confidence,
               unsigned retained) noexcept {
    if (!mode || !retained || retained > 7 || !emitted ||
        emitted > retained + 1 || !(elapsed > 0. && elapsed < 150.))
      return;
    const unsigned slot = retained - 1;
    // Subtract the average rejection surcharge to compare like finishes.
    // Keep the full observed ms/token in PRICE75. Limit the influence of
    // cold graph construction and interruptions on the width-specific fit.
    const double delta =
        elapsed - Prior(slot) - (emitted <= retained ? Reject : 0.);
    correction[slot] = .95 * correction[slot] + (delta < -3.  ? -3.
                                                 : delta > 3. ? 3.
                                                              : delta);
    samples[slot] = .95 * samples[slot] + 1.;
    ++observed;
    for (unsigned i = 0; i < retained && i < emitted; ++i) {
      const float p = confidence[i];
      auto& b = bands[i][Band(p)];
      const double y = (i + 1 < emitted) ? 1. : 0.;
      b.mass = .98 * b.mass + 1.;
      b.residual = .98 * b.residual + (y - p);
    }
  }
  std::size_t Choose(std::span<const float> confidence, unsigned previous,
                     double unit) const noexcept {
    if (!mode || mode > 3 || observed < 8 || confidence.size() != 7 ||
        !previous || previous > 7 || !(unit > 0. && unit < 150.))
      return previous;
    for (float p : confidence)
      if (!(p > 0.F && p <= 1.F))
        return previous;
    unsigned keep = 1;
    double score = -1.e9, alive = 1., expected = 1.;
    // Select the whole prefix, not the first locally unprofitable row.
    // For mode 1 preserve the original 1.6x marginal price. Mode 2 also
    // limits price increases on a streak of short rejected drafts. Mode 3
    // optimizes the predicted ratio for this cycle directly.
    const double value = mode == 2 ? .5 * (unit + 6.) : unit;
    for (unsigned i = 0; i < 7; ++i) {
      const float p = confidence[i];
      const auto& b = bands[i][Band(p)];
      const double adjusted = p + b.residual / (8. + b.mass);
      alive *= adjusted > 1. ? 1. : adjusted < 0. ? 0. : adjusted;
      expected += alive;
      const double cost = Cost(i) + (1. - alive) * Reject;
      const double candidate =
          mode == 3 ? expected / cost
                    : expected * value - cost * (mode == 1 ? 1.60 : 1.30);
      if (candidate > score) {
        score = candidate;
        keep = i + 1;
      }
    }
    ++decisions;
    shorter += keep < previous;
    longer += keep > previous;
    return keep;
  }
};

}  // namespace superroc::models::qwen38_flash_next
