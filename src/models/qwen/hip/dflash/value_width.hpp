#ifndef SUPERROC_MODELS_QWEN_HIP_DFLASH_VALUE_WIDTH_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DFLASH_VALUE_WIDTH_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace superroc::hip {

/// Draft width by expected value for a drafter whose slots report a top-1
/// probability. Keeping w of the drafted slots costs one verify pass of w + 1
/// rows and is expected to emit 1 + sum_{j<=w} prod_{i<=j} a_i tokens, where
/// a_i is the accept rate learned for link i at its probability bin. The
/// chosen width maximizes tokens per verify millisecond; width 0 is a plain
/// step. The rates start at the bin's own probability (a Laplace prior) and
/// learn from every judged link: the accepted ones and the first rejection.
/// Flint's verify cost in ms of r = 1 .. 8 rows (index r; 0 unused) for the
/// depth buckets below 1K, 1K-8K, 8K-20K and above 20K, measured on one
/// Strix Halo box (Flint 1.0, one request): r = 1 is the plain one-token step
/// (15.1 / 15.3 / 16.1 / 19.6 ms); each further row adds 4.2 / 4.3 / 4.4 /
/// 4.8 ms (verify-row pass with shared weight reads, rows attention launched
/// row-fastest; speculative cost counters and served rounds of depth 2-5).
inline constexpr double kFlintVerifyMs[4][9] = {
    {0.0, 15.1, 19.3, 23.5, 27.7, 31.9, 36.1, 40.3, 44.5},
    {0.0, 15.3, 19.6, 23.9, 28.2, 32.5, 36.8, 41.1, 45.4},
    {0.0, 16.1, 20.5, 24.9, 29.3, 33.7, 38.1, 42.5, 46.9},
    {0.0, 19.6, 24.4, 29.2, 34.0, 38.8, 43.6, 48.4, 53.2}};

// Opt-in hypothesis for the Flint 1.1 1k-8k greedy path. Fit to six
// depth-five requests on a2. These are round costs (including drafting),
// estimated from request averages, not isolated kernel measurements.
inline constexpr double kFlint11RoundMs[9] = {0.0,   26.58, 28.33, 30.09, 31.85,
                                              33.60, 35.36, 37.12, 38.87};

class DFlashValueWidth {
public:
  static constexpr std::size_t kLinks = 7;
  static constexpr unsigned kBins = 12;
  static constexpr double kPrior = 8.0;

  [[nodiscard]] static unsigned Bin(float probability) noexcept {
    if (!(probability > 0.0F)) {
      return 0U;
    }
    const auto bin = static_cast<unsigned>(probability * kBins);
    return std::min(bin, kBins - 1U);
  }

  [[nodiscard]] double Rate(std::size_t link, unsigned bin) const noexcept {
    const double center = (static_cast<double>(bin) + 0.5) / kBins;
    return (accepted_[link][bin] + kPrior * center) /
           (judged_[link][bin] + kPrior);
  }

  /// `verify_ms[r]` is the verify cost of r rows, r = 1 .. probabilities + 1.
  [[nodiscard]] std::size_t Choose(std::span<const float> probabilities,
                                   const double* verify_ms) const noexcept {
    double best = 1.0 / verify_ms[1];
    std::size_t best_width = 0;
    double run = 1.0;
    double expected = 0.0;
    const std::size_t links = std::min(probabilities.size(), kLinks);
    for (std::size_t width = 1; width <= links; ++width) {
      run *= Rate(width - 1, Bin(probabilities[width - 1]));
      expected += run;
      const double value = (1.0 + expected) / verify_ms[width + 1];
      if (value > best) {
        best = value;
        best_width = width;
      }
    }
    return best_width;
  }

  /// One verified round: the kept slots' probabilities and how many of them
  /// the target accepted. Links past the first rejection were never judged.
  void Train(std::span<const float> kept, std::size_t accepted) noexcept {
    const std::size_t judged = std::min(kept.size(), accepted + 1U);
    for (std::size_t link = 0; link < judged && link < kLinks; ++link) {
      const unsigned bin = Bin(kept[link]);
      judged_[link][bin] += 1.0;
      accepted_[link][bin] += link < accepted ? 1.0 : 0.0;
    }
  }

private:
  double accepted_[kLinks][kBins]{};
  double judged_[kLinks][kBins]{};
};

// Calibrated draft width for the Inkling DFlash2 drafter:
// per-proposal drafter probability through an
// acceptance calibration per probability bin that keeps learning, then
// the width that maximises expected tokens per measured cycle cost.
// Bins are tenths below 0.9, then edges at 0.95/0.98/0.99/0.998. Each
// link's bins start from the DFlash2 drafter prior (greedy or coupled,
// measured with every draft verified) at weight 16 and halve past 1024
// observations, so one stale regime cannot hold the table. Choose takes
// the already-spent draft ms: width 0 (a plain step) wins when no width
// pays. Exactness is unaffected (width only).
class DFlashCalibratedWidth {
public:
  static constexpr std::size_t kLinks = 7;
  static constexpr std::size_t kBins = 14;
  static constexpr double kPriorWeight = 16.0;
  static constexpr double kWindow = 1024.0;

  static constexpr std::array<double, kBins> kGreedyPrior = {
      0.10, 0.25, 0.22, 0.28, 0.44, 0.50, 0.52,
      0.64, 0.74, 0.82, 0.89, 0.93, 0.98, 0.99};
  static constexpr std::array<double, kBins> kCoupledPrior = {
      0.18, 0.34, 0.43, 0.47, 0.53, 0.54, 0.57,
      0.66, 0.70, 0.75, 0.78, 0.87, 0.91, 0.98};

  explicit DFlashCalibratedWidth(bool coupled = false) {
    const auto& prior = coupled ? kCoupledPrior : kGreedyPrior;
    for (std::size_t link = 0; link < kLinks; ++link) {
      for (std::size_t bin = 0; bin < kBins; ++bin) {
        judged_[link][bin] = kPriorWeight;
        accepted_[link][bin] = kPriorWeight * prior[bin];
      }
    }
  }

  [[nodiscard]] static std::size_t Bin(float probability) noexcept {
    if (probability < 0.9F) {
      return static_cast<std::size_t>(
          std::clamp(probability * 10.0F, 0.0F, 8.0F));
    }
    constexpr std::array<float, 4> edge{0.95F, 0.98F, 0.99F, 0.998F};
    std::size_t bin = 9;
    for (const float e : edge)
      bin += probability >= e ? 1 : 0;
    return bin;
  }

  [[nodiscard]] double Rate(std::size_t link, std::size_t bin) const noexcept {
    return accepted_[link][bin] / judged_[link][bin];
  }

  [[nodiscard]] double Weight(std::size_t link,
                              std::size_t bin) const noexcept {
    return judged_[link][bin];
  }

  /// `verify_ms[r]` is the verify cost of r rows (r = 1 .. probs + 1);
  /// `draft_ms` is this round's already-spent draft cost.
  [[nodiscard]] std::size_t Choose(std::span<const float> probabilities,
                                   const double* verify_ms,
                                   double draft_ms = 0.0) const noexcept {
    double best = 1.0 / (draft_ms + verify_ms[1]);
    std::size_t best_width = 0;
    double run = 1.0;
    double expected = 0.0;
    const std::size_t links = std::min(probabilities.size(), kLinks);
    for (std::size_t width = 1; width <= links; ++width) {
      run *= Rate(width - 1, Bin(probabilities[width - 1]));
      expected += run;
      const double value = (1.0 + expected) / (draft_ms + verify_ms[width + 1]);
      if (value > best) {
        best = value;
        best_width = width;
      }
    }
    return best_width;
  }

  /// One verified round: the kept slots' probabilities and how many of them
  /// the target accepted. Links past the first rejection were never judged.
  void Train(std::span<const float> kept, std::size_t accepted) noexcept {
    const std::size_t judged = std::min(kept.size(), accepted + 1U);
    for (std::size_t link = 0; link < judged && link < kLinks; ++link) {
      const std::size_t bin = Bin(kept[link]);
      judged_[link][bin] += 1.0;
      accepted_[link][bin] += link < accepted ? 1.0 : 0.0;
      if (judged_[link][bin] > kWindow + kPriorWeight) {
        judged_[link][bin] *= 0.5;
        accepted_[link][bin] *= 0.5;
      }
    }
  }

private:
  double accepted_[kLinks][kBins]{};
  double judged_[kLinks][kBins]{};
};

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_QWEN_HIP_DFLASH_VALUE_WIDTH_HPP_
