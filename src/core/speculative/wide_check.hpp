#ifndef SUPERROC_CORE_SPECULATIVE_WIDE_CHECK_HPP_
#define SUPERROC_CORE_SPECULATIVE_WIDE_CHECK_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace superroc::speculative {

/// What a check pass over many copied rows costs a target.
struct WideCheck {
  /// Its longest pass against one of eight rows, in time. 0: not known.
  double cost{0};
  /// A mixture reads other experts for every row, so a row costs time also in a
  /// short pass; a dense model reads its weights once for all of them.
  bool rows_cost{false};
  /// A shorter long check, if the target has one that costs clearly less: its
  /// copied tokens, and its time against one of eight rows.
  std::size_t middle{0};
  double middle_cost{0};
};

/// How well the copies of a reply have held so far.
class CopyRecord {
public:
  void Reset() noexcept { *this = CopyRecord{}; }

  /// A copy of `proposed` tokens stood for `accepted` of them.
  void Add(std::size_t proposed, std::size_t accepted) noexcept {
    stood_ += static_cast<double>(accepted);
    if (accepted < proposed) {
      broke_ += 1;
      run_ = 0;
    } else {
      run_ += static_cast<double>(accepted);
    }
  }
  /// The copy did not go on.
  void End() noexcept { run_ = 0; }

  /// The share of copied tokens the target agrees with, the one behind them
  /// included: over the whole reply, or since the copy at hand began when that
  /// is better, as in a file that follows a page of talk. A reply begins with
  /// nineteen tokens that stood and one that did not.
  [[nodiscard]] double Survival() const noexcept {
    return std::max((stood_ + 19) / (stood_ + broke_ + 20), run_ / (run_ + 1));
  }

  /// The tokens a check of `count` copied ones is worth: those that stand and
  /// the target's own behind them.
  [[nodiscard]] double Worth(std::size_t count) const noexcept {
    const double p = Survival();
    return 1 + p * (1 - std::pow(p, static_cast<double>(count))) / (1 - p);
  }

  /// Whether the tokens that a check of `count` brings beyond one of `few` are
  /// clearly worth the time it takes beyond that. How far a copy holds is a
  /// guess, a long check that fails loses its time, and one step later the
  /// guess is better.
  [[nodiscard]] bool Pays(const WideCheck& check, std::size_t count,
                          std::size_t few) const noexcept {
    constexpr double kClearly = 1.4;
    return check.cost <= 0 ||
           Worth(count) > (1 + kClearly * (check.cost - 1)) * Worth(few);
  }

  /// How many of `count` copied tokens to check, `few` being the shortest
  /// check: all of them when that pays and brings the most tokens for its time,
  /// else the middle length when that one pays.
  [[nodiscard]] std::size_t Width(const WideCheck& check, std::size_t count,
                                  std::size_t few) const noexcept {
    if (check.middle == 0 || count <= check.middle) {
      const WideCheck all{.cost = check.middle == 0 ? check.cost
                                                    : check.middle_cost};
      return Pays(all, count, few) ? count : few;
    }
    if (Pays(check, count, few) &&
        Worth(count) * check.middle_cost >= Worth(check.middle) * check.cost)
      return count;
    return Pays({.cost = check.middle_cost}, check.middle, few) ? check.middle
                                                                : few;
  }

private:
  double stood_{0};
  double broke_{0};
  double run_{0};
};

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_WIDE_CHECK_HPP_
