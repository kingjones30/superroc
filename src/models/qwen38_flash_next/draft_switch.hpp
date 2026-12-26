#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_DRAFT_SWITCH_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_DRAFT_SWITCH_HPP_

#include <array>
#include <cstddef>
#include <cstdint>

namespace superroc::models::qwen38_flash_next {

/// Which drafter proposes the next round.
enum class DraftArm : std::uint32_t { kChain = 0, kBlock = 1 };

/// Chooses between the chain drafter (MTP, one token after another) and the
/// block drafter (DFlash2, seven at once) round by round, by measured time per
/// emitted token (SUPERROC_FN_DFLASH_SWITCH=1).
///
/// A reply changes character: a coding answer opens with a sentence of prose,
/// where blocks fail, and then turns into code, where they win. A choice made
/// once from the first rounds is therefore wrong for most of the reply. Both
/// drafters stay synchronized with the target, so either can propose at any
/// round. The other one gets a short trial when the text gives a sign:
///   - the chain had four or more drafts accepted without a miss twice in a
///     row (predictable text);
///   - the blocks' yield over the last rounds is low;
///   - or nothing was compared for a long time.
/// The trial's own cost then decides. A lost trial doubles the wait for the
/// next one, so text that suits one drafter pays for few. Only the proposals
/// change; the target verifies every token either way.
///
/// Policy only: no engine, device or model-speed constants, so the CPU test
/// drives it directly.
class DraftSwitch {
public:
  static constexpr std::uint32_t kTrialRounds = 3;
  static constexpr std::uint32_t kSettleRounds = 4;    ///< between trials
  static constexpr std::uint32_t kLongestWait = 128;   ///< after lost trials
  static constexpr std::uint32_t kFullDrafts = 4;      ///< a full long chain
  static constexpr std::uint32_t kRecheckRounds = 48;  ///< without any sign
  static constexpr double kKeep = 0.8;     ///< weight kept per new round
  static constexpr double kMargin = 0.97;  ///< the other must be this cheap
  static constexpr double kLowYield = 3.0;

  void Reset() noexcept { *this = DraftSwitch{}; }

  [[nodiscard]] DraftArm Next() const noexcept {
    return trial_ != 0 ? Other(current_) : current_;
  }
  [[nodiscard]] DraftArm Current() const noexcept { return current_; }
  [[nodiscard]] std::uint32_t Switches() const noexcept { return switches_; }
  [[nodiscard]] std::uint32_t Trials() const noexcept { return trials_; }
  [[nodiscard]] std::uint32_t Rounds(DraftArm arm) const noexcept {
    return side(arm).rounds;
  }
  /// Recent milliseconds per emitted token; 0 before the first round.
  [[nodiscard]] double Cost(DraftArm arm) const noexcept {
    const Side& s = side(arm);
    return s.tokens > 0.0 ? s.ms / s.tokens : 0.0;
  }

  /// One finished round of `arm`: its wall time, the tokens it emitted (the
  /// guaranteed one included) and the drafts it had verified.
  void Observe(DraftArm arm, double ms, std::uint32_t emitted,
               std::uint32_t drafts) noexcept {
    if (!(ms > 0.0) || emitted == 0) {
      return;
    }
    Side& s = side(arm);
    s.ms = s.ms * kKeep + ms;
    s.tokens = s.tokens * kKeep + emitted;
    s.weight = s.weight * kKeep + 1.0;
    ++s.rounds;
    if (trial_ != 0) {
      if (arm != Other(current_)) {
        return;  // the engine could not run the arm on trial this round
      }
      if (--trial_ == 0) {
        since_ = 0;
        full_ = 0;
        const double mine = Cost(current_);
        if (mine <= 0.0 || Cost(arm) < mine * kMargin) {
          current_ = arm;
          ++switches_;
          wait_ = kSettleRounds;
        } else {
          wait_ = wait_ * 2 < kLongestWait ? wait_ * 2 : kLongestWait;
        }
      }
      return;
    }
    if (arm != current_) {
      return;
    }
    ++since_;
    const bool full = drafts >= kFullDrafts && emitted == drafts + 1;
    full_ = full ? full_ + 1 : 0;
    const bool sign = current_ == DraftArm::kChain
                          ? full_ >= 2
                          : s.tokens < kLowYield * s.weight;
    if (since_ >= wait_ && (sign || since_ >= kRecheckRounds)) {
      trial_ = kTrialRounds;
      ++trials_;
      // The other side's old rounds are from other text: let the trial speak.
      Side& other = side(Other(current_));
      other.ms *= kStale;
      other.tokens *= kStale;
      other.weight *= kStale;
    }
  }

private:
  static constexpr double kStale = 0.1;
  struct Side {
    double ms{0.0};
    double tokens{0.0};
    double weight{0.0};
    std::uint32_t rounds{0};
  };
  static constexpr DraftArm Other(DraftArm arm) noexcept {
    return arm == DraftArm::kChain ? DraftArm::kBlock : DraftArm::kChain;
  }
  [[nodiscard]] const Side& side(DraftArm arm) const noexcept {
    return sides_[static_cast<std::size_t>(arm)];
  }
  [[nodiscard]] Side& side(DraftArm arm) noexcept {
    return sides_[static_cast<std::size_t>(arm)];
  }

  std::array<Side, 2> sides_{};
  DraftArm current_{DraftArm::kBlock};
  std::uint32_t trial_{0};
  std::uint32_t since_{0};
  std::uint32_t wait_{kSettleRounds};
  std::uint32_t full_{0};
  std::uint32_t switches_{0};
  std::uint32_t trials_{0};
};

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_DRAFT_SWITCH_HPP_
