#ifndef SUPERROC_MODELS_QWEN_HIP_DFLASH_VALUE_WIDTH_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DFLASH_VALUE_WIDTH_HPP_

#include <algorithm>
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

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_QWEN_HIP_DFLASH_VALUE_WIDTH_HPP_
