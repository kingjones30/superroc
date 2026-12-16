#include "src/models/qwen38_flash_next/copy_width.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace qfn = superroc::models::qwen38_flash_next;

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

// Empty and boundary rooms collapse to min(room, 7) without scoring.
void CheckEmptyAndBoundary() {
  Require(qfn::CopyProposalLimit(0, 64, 100, 1000, 0) == 0,
          "room 0 must propose 0");
  Require(qfn::CopyProposalLimit(6, 64, 100, 1000, 0) == 6,
          "room 6 must propose 6");
  Require(qfn::CopyProposalLimit(7, 64, 100, 1000, 0) == 7,
          "room 7 must propose 7");
  Require(qfn::CopyProposalLimit(7, 0, 0, 0, 0) == 7, "room 7 stays guarded");
}

// A short match or streak is weak evidence: the 7-token probe at most.
void CheckGuards() {
  Require(qfn::CopyProposalLimit(200, 11, 100, 1000, 0) == 7,
          "matched 11 must stay at the 7-token probe");
  Require(qfn::CopyProposalLimit(200, 0, 100, 1000, 0) == 7,
          "matched 0 must stay at the 7-token probe");
  Require(qfn::CopyProposalLimit(200, 64, 2, 1000, 0) == 7,
          "streak 2 must stay at the 7-token probe");
  Require(qfn::CopyProposalLimit(200, 64, 0, 1000, 0) == 7,
          "streak 0 must stay at the 7-token probe");
  Require(qfn::CopyProposalLimit(200, 12, 3, 1000, 0) > 7,
          "matched 12 with streak 3 must earn a wider round");
}

// Cold start (no history) picks a moderate width from the smoothed prior.
void CheckColdStart() {
  Require(qfn::CopyProposalLimit(200, 16, 50, 0, 0) == 31,
          "cold start must pick width 31");
  Require(qfn::CopyProposalLimit(200, 64, 3, 3, 0) == 63,
          "a long match with a proven copy can widen sooner");
}

// Sustained copy success earns the widest round; failure stays conservative.
void CheckSuccessAndFailure() {
  const std::size_t wide = qfn::CopyProposalLimit(200, 64, 1000, 1000000, 0);
  Require(wide == 127, "sustained success must pick width 127");
  Require(qfn::CopyProposalLimit(200, 64, 1000, 0, 200) == 7,
          "sustained failure must stay at width 7");
  Require(wide > qfn::CopyProposalLimit(200, 64, 50, 0, 0),
          "success must propose more than cold start");
}

// Every knot is reachable exactly, and room-clipped irregular widths win when
// the survival estimate is near 1.
void CheckKnotsAndIrregular() {
  for (const std::size_t knot : {7, 15, 31, 63, 95, 127}) {
    Require(qfn::CopyProposalLimit(knot, 64, 500, 1000000, 0) == knot,
            "a knot room with strong history must propose the full knot");
  }
  Require(qfn::CopyProposalLimit(100, 64, 500, 1000000, 0) == 100,
          "room 100 with strong history must propose 100");
  Require(qfn::CopyProposalLimit(20, 64, 500, 1000000, 0) == 20,
          "room 20 with strong history must propose 20");
  Require(qfn::CopyProposalLimit(10, 64, 500, 1000000, 0) == 10,
          "room 10 with strong history must propose 10");
  const double clipped = qfn::CopyRoundCostMs(11);
  Require(std::fabs(clipped - 76.6775) < 1e-9,
          "cost between knots must interpolate linearly");
  Require(qfn::CopyRoundCostMs(7) == 56.053, "cost at knot 7 is exact");
  Require(qfn::CopyRoundCostMs(127) == 237.98, "cost at knot 127 is exact");
}

// Extreme integer inputs must stay bounded without overflow.
void CheckExtremes() {
  const std::size_t room = std::numeric_limits<std::size_t>::max();
  const std::size_t matched = std::numeric_limits<std::size_t>::max();
  const std::uint64_t streak = std::numeric_limits<std::uint64_t>::max();
  const std::uint32_t big = std::numeric_limits<std::uint32_t>::max();
  Require(qfn::CopyProposalLimit(room, matched, streak, big, 0) == 127,
          "max integers with success must cap at 127");
  Require(qfn::CopyProposalLimit(room, matched, streak, 0, big) == 7,
          "max misses must stay at width 7");
  Require(qfn::CopyProposalLimit(room, matched, streak, big, big) == 7,
          "balanced max history must stay at width 7");
  Require(qfn::CopyProposalLimit(room, matched, 0, big, 0) == 7,
          "max room with no streak must stay at 7");
}

// More hits (same misses) must never shrink the proposal.
void CheckMonotonicHits() {
  std::size_t previous = 0;
  for (std::uint32_t hits = 0; hits <= 400; ++hits) {
    const std::size_t got = qfn::CopyProposalLimit(200, 64, 50, hits, 10);
    Require(got >= previous, "proposal must not shrink as hits grow");
    Require(got <= 127 && got >= 7, "proposal must stay within [7, 127]");
    previous = got;
  }
  for (const std::uint32_t hits :
       {1000U, 100000U, std::numeric_limits<std::uint32_t>::max()}) {
    const std::size_t got = qfn::CopyProposalLimit(200, 64, 50, hits, 10);
    Require(got >= previous, "proposal must not shrink as hits grow");
    previous = got;
  }
  Require(previous == 127, "enough hits must reach the 127 cap");
}

int main() {
  try {
    CheckEmptyAndBoundary();
    CheckGuards();
    CheckColdStart();
    CheckSuccessAndFailure();
    CheckKnotsAndIrregular();
    CheckExtremes();
    CheckMonotonicHits();
  } catch (const std::exception& e) {
    std::cout << "copy_width_test FAILED: " << e.what() << "\n";
    return 1;
  }
  std::cout << "copy_width_test: all checks passed\n";
  return 0;
}
