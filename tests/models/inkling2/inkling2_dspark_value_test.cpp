// The draft width rule: probability bins, depth buckets and the width with the
// best expected value, against hand-computed cases.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "src/models/inkling2/dspark/dspark_value.hpp"

namespace {

int g_fail = 0;

void Check(const char* what, bool ok) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_fail;
  }
}

// The prices behind the width: the tables until something is measured, then
// the measured rounds, whatever one stalled round says.
void CheckPrices() {
  using superroc::hip::kValueInitVerify;
  using superroc::hip::ValuePrices;
  std::array<superroc::speculative::RoundCosts<8>, 4> costs{};
  const auto start = ValuePrices(costs, 1, 0);
  bool same = true;
  for (int rows = 1; rows <= 8; ++rows)
    same = same && std::fabs(start[rows] - kValueInitVerify[1][rows]) < 1e-9;
  Check("prices start at the tables", same);
  std::uint64_t round = 0;
  for (int i = 0; i < 40; ++i) {
    for (std::size_t rows = 1; rows <= 8; ++rows) {
      const double stall = rows == 5 && (i == 0 || i == 2) ? 9.0 : 1.0;
      costs[1].Observe(rows, 0.8 * kValueInitVerify[1][rows] * stall, ++round);
    }
  }
  const auto near = [](double a, double b) {
    return std::fabs(a - b) < 1e-4 * b;
  };
  const auto measured = ValuePrices(costs, 1, round);
  bool ok = true;
  for (int rows = 1; rows <= 8; ++rows)
    ok = ok && near(measured[rows], 0.8 * kValueInitVerify[1][rows]);
  Check("prices follow the rounds, not a stall", ok);
  // A deeper prompt starts from what this one learned.
  Check("next depth is scaled",
        near(ValuePrices(costs, 2, round)[4], 0.8 * kValueInitVerify[2][4]));
}

// Every width slow for a while, then fine. A width that was not used since then
// gets a new try, and that try must not make its old price count again.
void CheckSlowPhase() {
  using superroc::hip::kValueInitVerify;
  using superroc::hip::ValuePrices;
  std::array<superroc::speculative::RoundCosts<8>, 4> costs{};
  std::uint64_t round = 0;
  for (int i = 0; i < 12; ++i) {
    for (std::size_t rows = 1; rows <= 8; ++rows)
      costs[1].Observe(rows, 3.0 * kValueInitVerify[1][rows], ++round);
  }
  // Only widths 2 and 3 run for 80 rounds, then 6 rows get one try.
  for (int i = 0; i < 80; ++i) {
    const std::size_t rows = i % 2 == 0 ? 2 : 3;
    costs[1].Observe(rows, kValueInitVerify[1][rows], ++round);
  }
  costs[1].Observe(6, kValueInitVerify[1][6], ++round);
  const auto prices = ValuePrices(costs, 1, round);
  bool ok = true;
  for (int rows = 2; rows <= 8; ++rows) {
    ok = ok && std::fabs(prices[rows] - kValueInitVerify[1][rows]) <
                   0.02 * kValueInitVerify[1][rows];
  }
  Check("a slow minute is forgotten", ok);
}

}  // namespace

void CheckProbe() {
  using superroc::hip::kValueProbeMost;
  using superroc::hip::ValueProbe;
  // Drafts that never pay become rare; one that pays brings them back.
  ValueProbe probe;
  int drafts = 0;
  for (int step = 0; step < 100; ++step) {
    if (probe.Due(1)) {
      probe.Drafted(-0.1);
      ++drafts;
    }
    ++probe.since;
  }
  Check("few drafts while they lose", drafts >= 10 && drafts <= 16);
  Check("a long wait", !probe.Due(1) || probe.since >= kValueProbeMost);
  probe.Drafted(0.2);
  Check("not twice in one step", !probe.Due(1));
  ++probe.since;
  Check("a draft that paid ends the wait", probe.Due(1));
  Check("the caller's own wait holds", !probe.Due(2));
}

int main() {
  using superroc::hip::ValueBestWidth;
  using superroc::hip::ValueBin12;
  using superroc::hip::ValueBucketForDepth;
  Check("bin of 0", ValueBin12(0.0F) == 0U);
  Check("bin of NaN", ValueBin12(std::nanf("")) == 0U);
  Check("bin of 0.5", ValueBin12(0.5F) == 6U);
  Check("bin of 1", ValueBin12(1.0F) == 11U);
  Check("bucket edges", ValueBucketForDepth(999U) == 0U &&
                            ValueBucketForDepth(1000U) == 1U &&
                            ValueBucketForDepth(7999U) == 1U &&
                            ValueBucketForDepth(8000U) == 2U &&
                            ValueBucketForDepth(20000U) == 3U);

  // Plain step 20 ms; a verify pass costs 20 ms plus 8 ms per further row, so
  // a kept token must be accepted with probability above 0.4 to pay.
  const double plain = 20.0;
  const double lam = 1.0 / plain;
  double verify[9] = {0.0};
  for (int r = 1; r < 9; ++r) {
    verify[r] = 20.0 + 8.0 * (r - 1);
  }
  double prob[7][12] = {};
  for (int k = 0; k < 7; ++k) {
    prob[k][11] = 0.9;
    prob[k][0] = 0.1;
  }
  const float high[7] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
  // 0.9^k stays above 0.4 for all seven links: 0.478 at the last one.
  const auto all = ValueBestWidth(high, 7, lam, plain, verify, prob);
  Check("all links kept", all.w == 7U);
  double want = 1.0 - lam * verify[8];
  double run = 1.0;
  for (int k = 0; k < 7; ++k) {
    run *= 0.9;
    want += run;
  }
  Check("value of seven", std::fabs(all.value - want) < 1e-12);
  // Fewer links offered: never more than that.
  Check("count bounds the width",
        ValueBestWidth(high, 3, lam, plain, verify, prob).w == 3U);
  // A weak third link ends the draft before it.
  const float weak3[7] = {1.0F, 1.0F, 0.0F, 1.0F, 1.0F, 1.0F, 1.0F};
  Check("weak link ends the draft",
        ValueBestWidth(weak3, 7, lam, plain, verify, prob).w == 2U);
  // A weak first link: the plain step is better.
  const float weak1[7] = {0.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
  const auto none = ValueBestWidth(weak1, 7, lam, plain, verify, prob);
  Check("weak first link keeps nothing", none.w == 0U);
  Check("value of a plain step", std::fabs(none.value) < 1e-12);
  CheckPrices();
  CheckSlowPhase();
  CheckProbe();
  if (g_fail != 0) {
    return 1;
  }
  std::printf("DSPARK-VALUE-OK\n");
  return 0;
}
