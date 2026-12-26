#ifndef SUPERROC_CORE_SPECULATIVE_ROUND_COST_HPP_
#define SUPERROC_CORE_SPECULATIVE_ROUND_COST_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace superroc::speculative {

// A draft policy that chooses the draft length by measured time compares
// prices: what a check pass of so many rows takes. One round can take twice its
// time (the first launch of a kernel, a page fault, another program on the
// machine). A running mean carries such a round on, and a price that is too
// high cannot correct itself: a width that looks too dear is not used, so
// nothing new is measured. One slow round at the start then cost the process
// up to 8 % of its decode speed until it ended.
//
// Three rules prevent that:
//   - a price is the middle one of the last rounds of that width, and the
//     first round of a width does not count;
//   - a width that has not run for a while costs at most what its neighbours
//     say, so it is tried again and measured again;
//   - when it runs again its old rounds are forgotten. They may all come from
//     a slow minute of the machine, and one new round among nine old ones
//     would not move the middle.

/// The last rounds of one width.
class RoundCost {
public:
  static constexpr std::uint32_t kWindow = 9;
  static constexpr std::uint32_t kKnown = 3;  ///< rounds a price needs
  /// A width that did not run for this many rounds may be tried again.
  static constexpr std::uint64_t kFresh = 64;

  /// False for a round that does not count: the first one, or no valid time.
  bool Observe(double ms, std::uint64_t round) noexcept {
    if (!warm_) {
      warm_ = std::isfinite(ms) && ms > 0.0;
      return false;
    }
    return Add(ms, round);
  }

  /// The same for a caller that leaves out first rounds by its own rule.
  bool Add(double ms, std::uint64_t round) noexcept {
    if (!std::isfinite(ms) || !(ms > 0.0))
      return false;
    if (Age(round) > kFresh) {
      next_ = 0;
      count_ = 0;
    }
    ms_[next_] = static_cast<float>(ms);
    next_ = (next_ + 1) % kWindow;
    count_ = std::min(count_ + 1, kWindow);
    last_ = round;
    std::array<float, kWindow> sorted = ms_;
    const auto middle = sorted.begin() + (count_ - 1) / 2;
    std::nth_element(sorted.begin(), middle, sorted.begin() + count_);
    price_ = *middle;
    return true;
  }

  [[nodiscard]] std::uint32_t Rounds() const noexcept { return count_; }
  [[nodiscard]] bool Known() const noexcept { return count_ >= kKnown; }
  /// Rounds since this width ran.
  [[nodiscard]] std::uint64_t Age(std::uint64_t round) const noexcept {
    return round > last_ ? round - last_ : 0;
  }

  /// The middle one of the rounds in the window (the lower one of two), 0
  /// before the first.
  [[nodiscard]] double Price() const noexcept { return price_; }

  /// The mean of the window, for a width whose rounds differ by nature. No
  /// round counts for more than twice the middle one.
  [[nodiscard]] double Mean() const noexcept {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < count_; ++i)
      sum += std::min<double>(ms_[i], 2.0 * price_);
    return count_ != 0 ? sum / count_ : 0.0;
  }

private:
  std::array<float, kWindow> ms_{};
  float price_{0.0F};
  std::uint32_t next_{0};
  std::uint32_t count_{0};
  std::uint64_t last_{0};
  bool warm_{false};
};

/// The prices of 1 to kRows rows. `prior[rows]` is the cost expected before
/// anything was measured; only its shape matters once one width is known.
/// `kMean`: a price is the mean of the window, for widths whose rounds differ
/// by nature.
template<std::size_t kRows, bool kMean = false>
class RoundCosts {
public:
  using Prior = std::span<const double, kRows + 1>;
  static constexpr std::uint64_t kFresh = RoundCost::kFresh;

  bool Observe(std::size_t rows, double ms, std::uint64_t round) noexcept {
    return rows >= 1 && rows <= kRows && cells_[rows].Observe(ms, round);
  }

  [[nodiscard]] bool Known(std::size_t rows) const noexcept {
    return rows >= 1 && rows <= kRows && cells_[rows].Known();
  }

  /// Measured, and not long ago.
  [[nodiscard]] bool Fresh(std::size_t rows,
                           std::uint64_t round) const noexcept {
    return Known(rows) && cells_[rows].Age(round) <= kFresh;
  }

  [[nodiscard]] bool AnyKnown() const noexcept {
    return std::any_of(cells_.begin(), cells_.end(),
                       [](const RoundCost& cell) { return cell.Known(); });
  }

  /// Milliseconds of a round of `rows`. `scale` is measured / prior from
  /// elsewhere (Scale of another table) for a table that knows nothing yet.
  [[nodiscard]] double Price(std::size_t rows, Prior prior, std::uint64_t round,
                             double scale = 1.0) const noexcept {
    rows = std::clamp<std::size_t>(rows, 1, kRows);
    const RoundCost& own = cells_[rows];
    if (own.Known() && own.Age(round) <= kFresh)
      return Cost(own);
    // The neighbours' measured / prior, drawn across to this width.
    std::size_t below = 0;
    std::size_t above = 0;
    for (std::size_t r = 1; r <= kRows; ++r) {
      if (r == rows || !cells_[r].Known() || cells_[r].Age(round) > kFresh)
        continue;
      if (r < rows) {
        below = r;
      } else if (above == 0) {
        above = r;
      }
    }
    if (below == 0 && above == 0)
      return own.Known() ? Cost(own) : scale * prior[rows];
    double ratio = 0.0;
    if (below != 0 && above != 0) {
      const double at = static_cast<double>(rows - below) /
                        static_cast<double>(above - below);
      ratio = (1.0 - at) * Ratio(below, prior) + at * Ratio(above, prior);
    } else {
      ratio = Ratio(below != 0 ? below : above, prior);
    }
    const double neighbours = ratio * prior[rows];
    return own.Known() ? std::min(Cost(own), neighbours) : neighbours;
  }

  /// Mean of measured / prior over the known widths; `otherwise` when none is.
  [[nodiscard]] double Scale(Prior prior, double otherwise) const noexcept {
    double sum = 0.0;
    int n = 0;
    for (std::size_t r = 1; r <= kRows; ++r) {
      if (cells_[r].Known()) {
        sum += Ratio(r, prior);
        ++n;
      }
    }
    return n != 0 ? sum / n : otherwise;
  }

private:
  [[nodiscard]] static double Cost(const RoundCost& cell) noexcept {
    return kMean ? cell.Mean() : cell.Price();
  }
  [[nodiscard]] double Ratio(std::size_t rows, Prior prior) const noexcept {
    return prior[rows] > 0.0 ? Cost(cells_[rows]) / prior[rows] : 1.0;
  }

  std::array<RoundCost, kRows + 1> cells_{};
};

/// The scale for `bucket` of a row of tables (context depths): its own, else
/// that of the nearest shallower one, else of the nearest deeper one, else 1.
template<std::size_t kRows, std::size_t kBuckets>
[[nodiscard]] double NearestScale(
    const std::array<RoundCosts<kRows>, kBuckets>& tables,
    const std::array<std::array<double, kRows + 1>, kBuckets>& prior,
    std::size_t bucket) noexcept {
  for (std::size_t b = bucket + 1; b-- > 0;) {
    const double s = tables[b].Scale(prior[b], 0.0);
    if (s > 0.0)
      return s;
  }
  for (std::size_t b = bucket + 1; b < kBuckets; ++b) {
    const double s = tables[b].Scale(prior[b], 0.0);
    if (s > 0.0)
      return s;
  }
  return 1.0;
}

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_ROUND_COST_HPP_
