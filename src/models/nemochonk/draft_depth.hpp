#ifndef SUPERROC_MODELS_NEMOCHONK_DRAFT_DEPTH_HPP_
#define SUPERROC_MODELS_NEMOCHONK_DRAFT_DEPTH_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "src/core/speculative/round_cost.hpp"

namespace superroc::models::nemochonk {

// How many tokens the prediction block drafts in the next round. 0 is a plain
// step, which wins when the text is hard to foresee: a round with two drafts
// costs about as much as two plain steps, so it has to bring more than two
// tokens.
//
// The choice is the most expected tokens per millisecond. The price of a round
// is measured per number of drafts (round_cost.hpp). How often the first, the
// second, ... draft is right is a running rate over about sixteen rounds, and
// a round with more drafts tells it for the shorter ones too. When every draft
// of a round was right, the old rate of the next deeper one counts less: a
// story that turns into code gets its longer drafts back within a few rounds.
class DraftDepth {
public:
  static constexpr unsigned kMost = 7;

  /// The number of drafts for the next round, `least` to `most`.
  [[nodiscard]] unsigned Choose(unsigned most, unsigned least = 0) noexcept {
    most = std::min(most, kMost);
    least = std::min(least, most);
    ++round_;
    unsigned best = least;
    double best_pace = 0.0;
    double tokens = 1.0;
    double survival = 1.0;
    for (unsigned depth = 0; depth <= most; ++depth) {
      if (depth != 0) {
        survival *= right_[depth - 1] / judged_[depth - 1];
        tokens += survival;
      }
      if (depth < least)
        continue;
      const double pace = tokens / Price(depth);
      if (pace > best_pace) {
        best = depth;
        best_pace = pace;
      }
    }
    best_ = best;
    // Every sixteenth round looks at one draft more, and so does the round
    // after a look that was right. At the top a round tells all rates, and
    // only the price of one draft less can be missing.
    const bool look = round_ % kLook == 0;
    if (best < most)
      return look || again_ ? best + 1 : best;
    return look && best > least && !cost_.Fresh(best, round_) ? best - 1 : best;
  }

  /// A round that was asked for `depth` drafts, kept `accepted` of them and
  /// took `ms`. A draft that a confidence screen left out counts as wrong: it
  /// brought no token.
  void Observe(unsigned depth, unsigned accepted, double ms) noexcept {
    depth = std::min(depth, kMost);
    cost_.Observe(depth + 1, ms, round_);
    for (unsigned i = 0; i < depth && i <= accepted; ++i) {
      right_[i] = right_[i] * kKeep + (i < accepted ? 1.0 : 0.0);
      judged_[i] = judged_[i] * kKeep + 1.0;
    }
    const bool all = depth != 0 && accepted >= depth;
    again_ = all && depth > best_;
    if (all && depth < kMost) {
      right_[depth] += (kStart * kWeight - right_[depth]) * kFade;
      judged_[depth] += (kWeight - judged_[depth]) * kFade;
    }
  }

  /// A new text: the rates start again, the prices stay.
  void Reset() noexcept {
    right_.fill(kStart * kWeight);
    judged_.fill(kWeight);
    again_ = false;
  }

  /// Milliseconds of a round with `depth` drafts.
  [[nodiscard]] double Price(unsigned depth) const noexcept {
    return cost_.Price(depth + 1, kPrior, round_);
  }

private:
  static constexpr std::uint64_t kLook = 16;
  static constexpr double kKeep = 0.9375;
  static constexpr double kFade = 0.3;   ///< of a rate behind right drafts
  static constexpr double kStart = 0.8;  ///< right drafts before any was seen
  static constexpr double kWeight = 4.0;
  /// gfx1151, 95B file without the family's exact switches, index = rows. Only
  /// the shape matters.
  static constexpr std::array<double, kMost + 2> kPrior = {
      0.0, 19.5, 29.9, 40.8, 52.7, 64.6, 76.5, 88.4, 100.3};

  template<std::size_t kCount>
  static constexpr std::array<double, kCount> Filled(double value) {
    std::array<double, kCount> out{};
    out.fill(value);
    return out;
  }

  std::array<double, kMost> right_ = Filled<kMost>(kStart * kWeight);
  std::array<double, kMost> judged_ = Filled<kMost>(kWeight);
  // Rounds of one depth differ by nature (the confidence screen), so their
  // price is a mean, not the middle one.
  speculative::RoundCosts<kMost + 1, true> cost_;
  std::uint64_t round_ = 0;
  unsigned best_ = 0;   ///< the choice without a look
  bool again_ = false;  ///< the last look was right
};

}  // namespace superroc::models::nemochonk

#endif  // SUPERROC_MODELS_NEMOCHONK_DRAFT_DEPTH_HPP_
