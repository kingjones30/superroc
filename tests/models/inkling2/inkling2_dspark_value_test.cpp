// The draft width rule: probability bins, depth buckets and the width with the
// best expected value, against hand-computed cases.
#include <cmath>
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

}  // namespace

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
  if (g_fail != 0) {
    return 1;
  }
  std::printf("DSPARK-VALUE-OK\n");
  return 0;
}
