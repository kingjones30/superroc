#ifndef SUPERROC_SERVER_GEMMA4_DRAFT_AUTO_HPP_
#define SUPERROC_SERVER_GEMMA4_DRAFT_AUTO_HPP_

#include <cstdint>

namespace superroc::server {

/// The AUTO drafter switch (SUPERROC_G4_DRAFT_AUTO=1): with both gemma4
/// drafters loaded every request starts on DFlash2, and once the mean
/// accepted tokens per decode cycle over the last kWindow cycles drops below
/// kThreshold, the rest of that request drafts with MTP. The switch is
/// one-way and the state is per request (it lives in Gemma4RunnerState);
/// a fresh prefill for a new turn restarts it on DFlash2.
struct Gemma4DraftAutoSwitch {
  /// Cycles in the rolling mean.
  static constexpr std::uint32_t kWindow = 8;
  /// Switch below this mean of accepted (confirmed) proposals per cycle.
  static constexpr double kThreshold = 2.5;
  /// The MTP drafter's depth once the switch fires (the seat setting):
  /// the request starts with the DFlash block budget, which is the wrong
  /// depth for a chain drafter on weak-acceptance requests.
  static constexpr std::uint32_t kMtpDraftTokens = 3;

  std::uint32_t window[kWindow] = {};
  std::uint32_t recorded{0};
  std::uint64_t sum{0};
  bool switched{false};

  /// Records one decode cycle's accepted count (the confirmed proposals;
  /// an undrafted cycle records zero) and re-evaluates the switch. The
  /// switch fires only from a full window of kWindow cycles.
  void Record(std::uint32_t accepted) noexcept {
    if (recorded >= kWindow) {
      sum -= window[recorded % kWindow];
    }
    window[recorded % kWindow] = accepted;
    sum += accepted;
    ++recorded;
    if (!switched && recorded >= kWindow &&
        static_cast<double>(sum) / static_cast<double>(kWindow) <
            kThreshold) {
      switched = true;
    }
  }

  /// True once the request's remaining cycles draft with MTP.
  [[nodiscard]] bool DraftsWithMtp() const noexcept { return switched; }

  /// The mean over the recorded window (all of it once kWindow cycles are
  /// in), for the switch log line.
  [[nodiscard]] double Mean() const noexcept {
    const std::uint32_t n =
        recorded < kWindow ? recorded : kWindow;
    return n == 0
               ? 0.0
               : static_cast<double>(sum) / static_cast<double>(n);
  }
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GEMMA4_DRAFT_AUTO_HPP_
