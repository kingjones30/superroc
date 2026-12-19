// GEMMA 4 DRAFT-AUTO SWITCH RULE (SUPERROC_G4_DRAFT_AUTO=1): pure-CPU unit
// test of Gemma4DraftAutoSwitch. Every request starts on DFlash2; the switch
// to MTP fires when the mean accepted tokens per decode cycle over the last
// 8 cycles drops below 2.5, and it is one-way.

#include <cstdint>
#include <cstdio>

#include "src/cli/serve/gemma4_draft_auto.hpp"

using superroc::server::Gemma4DraftAutoSwitch;

namespace {

int failures = 0;

void Expect(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "FAIL gemma4_draft_auto_test: %s\n", message);
    ++failures;
  }
}

void ExpectNear(double got, double want, const char* message) {
  if (got < want - 1e-9 || got > want + 1e-9) {
    std::fprintf(stderr,
                 "FAIL gemma4_draft_auto_test: %s (got %.6f want %.6f)\n",
                 message, got, want);
    ++failures;
  }
}

// A fresh switch drafts with DFlash2 (MTP only after the rule fires).
void TestStartsOnDFlash() {
  Gemma4DraftAutoSwitch s;
  Expect(!s.DraftsWithMtp(), "a fresh switch drafts with DFlash2");
  ExpectNear(s.Mean(), 0.0, "empty mean is 0");
}

// Prose-shaped acceptance (mean 1.5 per cycle) crosses the threshold on the
// 8th cycle: mean over the last 8 = 12/8 = 1.5 < 2.5.
void TestProseSwitchesAtEightCycles() {
  Gemma4DraftAutoSwitch s;
  for (std::uint32_t i = 0; i < 7; ++i) {
    s.Record(1);
    Expect(!s.DraftsWithMtp(),
           "no switch before a full window of 8 cycles");
  }
  ExpectNear(s.Mean(), 1.0, "mean after 7x1 is 1");
  s.Record(5);  // last 8: 1x7 + 5 = 12 -> mean 1.5
  ExpectNear(s.Mean(), 1.5, "mean after 7x1+5 is 1.5");
  Expect(s.DraftsWithMtp(), "mean 1.5 < 2.5 switches to MTP");
}

// Code-shaped acceptance stays on DFlash2.
void TestCodeStaysOnDFlash() {
  Gemma4DraftAutoSwitch s;
  for (std::uint32_t i = 0; i < 16; ++i) {
    s.Record(6);
    Expect(!s.DraftsWithMtp(), "mean 6 stays on DFlash2");
  }
  ExpectNear(s.Mean(), 6.0, "mean of 16x6 is 6");
}

// Exactly at the threshold does not switch (drops BELOW 2.5).
void TestThresholdIsExclusive() {
  Gemma4DraftAutoSwitch s;
  // first 8: 3x6 + 5x2 = 28 -> mean 3.5.
  const std::uint32_t rounds[8] = {6, 6, 6, 2, 2, 2, 2, 2};
  for (std::uint32_t i = 0; i < 8; ++i) {
    s.Record(rounds[i]);
  }
  ExpectNear(s.Mean(), 3.5, "mean 3.5");
  Expect(!s.DraftsWithMtp(), "mean 3.5 stays on DFlash2");
  s.Record(2);  // window drops a 6: 24/8 = 3.0
  ExpectNear(s.Mean(), 3.0, "window slid to 3.0");
  Expect(!s.DraftsWithMtp(), "mean 3.0 stays on DFlash2");
  s.Record(2);  // 20/8 = 2.5 exactly
  ExpectNear(s.Mean(), 2.5, "mean exactly 2.5");
  Expect(!s.DraftsWithMtp(), "mean exactly 2.5 does not switch");
  s.Record(0);  // a 6 leaves the window: 14/8 < 2.5
  Expect(s.DraftsWithMtp(), "the next slide below 2.5 switches");
}

// The mean is over the LAST 8 cycles only; an early strong start does not
// hold the switch off once the window slides to weak cycles (64 - 8k < 20
// at k = 6 zeros: the 6th weak cycle fires).
void TestWindowSlides() {
  Gemma4DraftAutoSwitch s;
  for (std::uint32_t i = 0; i < 8; ++i) {
    s.Record(8);
  }
  Expect(!s.DraftsWithMtp(), "8x8 stays on DFlash2");
  for (std::uint32_t i = 0; i < 8; ++i) {
    s.Record(0);
    Expect(s.DraftsWithMtp() == (i >= 5),
           "the switch fires exactly at the 6th weak cycle");
  }
  ExpectNear(s.Mean(), 0.0, "mean 0 after 8 zeros");
}

// The switch is one-way: strong cycles after the switch do not revert.
void TestSwitchIsOneWay() {
  Gemma4DraftAutoSwitch s;
  for (std::uint32_t i = 0; i < 8; ++i) {
    s.Record(0);
  }
  Expect(s.DraftsWithMtp(), "switched after 8 zero cycles");
  for (std::uint32_t i = 0; i < 8; ++i) {
    s.Record(8);
  }
  Expect(s.DraftsWithMtp(), "strong cycles after the switch do not revert");
}

// Undrafted cycles record zero and can fire the switch by themselves.
void TestUndraftedCyclesCount() {
  Gemma4DraftAutoSwitch s;
  s.Record(20);
  for (std::uint32_t i = 0; i < 7; ++i) {
    s.Record(0);
  }
  // last 8: 20 + 7x0 = 20 -> mean 2.5 exactly: no switch.
  ExpectNear(s.Mean(), 2.5, "mean 20/8 is 2.5");
  Expect(!s.DraftsWithMtp(), "2.5 exactly does not switch");
  s.Record(0);  // 20 leaves the window: mean 0
  Expect(s.DraftsWithMtp(), "undrafted cycles fire the switch");
}

}  // namespace

int main() {
  TestStartsOnDFlash();
  TestProseSwitchesAtEightCycles();
  TestCodeStaysOnDFlash();
  TestThresholdIsExclusive();
  TestWindowSlides();
  TestSwitchIsOneWay();
  TestUndraftedCyclesCount();
  if (failures != 0) {
    std::fprintf(stderr, "gemma4 draft auto: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf(
      "gemma4 draft auto: 7 cases (start on dflash, prose switch at 8, "
      "code stays, exclusive threshold, sliding window, one-way, undrafted "
      "cycles) pass\n");
  return 0;
}
