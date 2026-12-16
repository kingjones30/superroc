#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "src/models/qwen38_flash_next/speed99.hpp"

namespace superroc::models::qwen38_flash_next {

// The parallel draft pass has already finished. Choose a prefix by
// predicted output per verification cost. Keep at least one proposal and
// always pass all retained rows through the unmodified target verifier.
// The marginal cost is expressed in permille of the fixed cycle cost.
inline std::size_t PricedPrefix(std::span<const float> p,
                                unsigned permille) noexcept {
  if (p.empty() || permille == 0)
    return p.size();
  double survival = 1.0, committed = 1.0;
  std::size_t keep = 0;
  for (const float confidence : p) {
    if (!(confidence >= 0.0F && confidence <= 1.0F))
      return p.size();
    survival *= confidence;
    if (keep && survival * (1000.0 + permille * keep) < committed * permille)
      break;
    ++keep;
    committed += survival;
  }
  return keep;
}

// Measure projected prefix survival using the selected path's top-16
// transition-corrected share. 95 permille approximates the additional cost
// of one verifier row compared to a fixed proposal and anchor pass.
// A damaged confidence anywhere in the block disables all pruning.
inline std::size_t Q4Dfa70Keep(std::span<const float> confidence) noexcept {
  for (float p : confidence)
    if (!(p > 0.F && p <= 1.F))
      return confidence.size();
  return PricedPrefix(confidence, 95);
}

inline bool Q4Dfa70Stop(unsigned mode, std::uint64_t rounds,
                        std::uint64_t emitted) noexcept {
  return (mode == 2 || mode == 3) && rounds == 4 && emitted < 12;
}

// A measured single-user MTP reference replaces paid MTP probe cycles.
// Observe real, completed DFlash rounds only. Reset each request. Keep
// MTP synchronized and stop DFlash once it is consistently less useful.
// Cost in ms per emitted token includes the anchor, draft and target.
// Fit a recency-weighted ratio only from completed request-local cycles.
// The first decision uses a neutral 7 ms/token prior, discounted thereafter.
struct Q4Price75 {
  Q4Speed99 speed99{};
  // Confidence before the first miss can be calibrated. Later proposals
  // in a rejected block have no observed labels and must not be counted.
  mutable float trial[7]{};
  mutable unsigned count{};
  double err[7]{}, mass[7]{};
  double ms{56.0}, tokens{8.0};
  unsigned steps{};
  void Observe(double elapsed, unsigned emitted) noexcept {
    if (!(elapsed > 0.0 && elapsed < 150.0) || !emitted || emitted > 8)
      return;
    ms = ms * 0.875 + elapsed;
    tokens = tokens * 0.875 + emitted;
    ++steps;
    if (speed99.mode)
      speed99.Observe(elapsed, emitted, trial, count);
    if (count && emitted <= count + 1) {
      for (unsigned i = 0; i < count && i < emitted; ++i) {
        const double y = i + 1 < emitted ? 1. : 0.;
        err[i] = err[i] * .96875 + (y - trial[i]);
        mass[i] = mass[i] * .96875 + trial[i] * (1. - trial[i]);
      }
    }
    count = 0;
  }
  double Unit() const noexcept {
    const double value = ms / tokens;
    return value < 4.0 ? 4.0 : value > 14.0 ? 14.0 : value;
  }
  std::size_t Select(std::span<const float> p, unsigned mode) const noexcept {
    count = 0;
    if (p.empty() || p.size() > 7 || !mode)
      return p.size();
    if (mode >= 4) {
      // Marginal row time from cold DFlash traces (excludes anchor).
      // Pay a rejection charge for a lost rollback-free finish.
      constexpr double cost[]{0., 1.8, .7, 2.25, 1.55, 1.5, 2.0};
      const double factor = mode == 4   ? 1.0
                            : mode == 5 ? 1.3
                            : mode == 6 ? 1.6
                                        : 1.9;
      double alive = 1., score = 0., best = -1.;
      unsigned keep = 1;
      for (unsigned i = 0; i < p.size(); ++i) {
        if (!(p[i] > 0.F && p[i] <= 1.F))
          return p.size();
        trial[i] = p[i];
        const double raw = p[i], adj = err[i] / (mass[i] + 4.);
        const double shift = adj < -.85 ? -.85 : adj > .85 ? .85 : adj;
        const double calibrated = raw + shift * raw * (1. - raw);
        const double next = alive * calibrated;
        score += next * Unit() - cost[i] * factor - .55 * (alive - next);
        if (score > best) {
          best = score;
          keep = i + 1;
        }
        alive = next;
      }
      if (speed99.mode && mode == 6)
        keep = static_cast<unsigned>(speed99.Choose(p, keep, Unit()));
      count = keep;
      return keep;
    }
    // Compare all prefixes. A second additional row can be inexpensive
    // even when the first addition crosses a wave boundary.
    constexpr double marginal[]{0., 1.95, 1.95, 2.55, 2.70, 3.0, 3.3};
    double survival = 1.0, score = 0., best = -1.;
    std::size_t keep = 1;
    const double slope = mode == 1 ? 0.85 : mode == 2 ? 1.10 : 1.4;
    for (std::size_t i = 0; i < p.size(); ++i) {
      if (!(p[i] > 0.F && p[i] <= 1.F))
        return p.size();
      survival *= p[i];
      score += survival * Unit() - marginal[i] * slope;
      if (score > best) {
        best = score;
        keep = i + 1;
      }
    }
    return keep;
  }
};

struct DraftWindow {
  std::uint64_t ns{};
  std::uint32_t emitted{};
  unsigned rounds{};

  bool Add(std::int64_t elapsed, std::uint32_t rows, unsigned reference) {
    if (elapsed <= 0 || rows == 0 || reference == 0)
      return false;
    ns += static_cast<std::uint64_t>(elapsed);
    emitted += rows;
    if (++rounds < 8)
      return false;
    const bool slow = emitted * 1.e9 < reference * .97 * ns;
    *this = {};
    return slow;
  }
};
}  // namespace superroc::models::qwen38_flash_next
