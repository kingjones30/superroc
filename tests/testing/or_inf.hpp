#pragma once

// One helper for tests that keep the largest error of many values.
//
// `worst = std::max(worst, error)` and `if (error > worst) worst = error` drop
// an error that is not a number: the comparison is false. A kernel that writes
// only NaN then has a largest error of zero and passes. OrInf makes such an
// error infinite, so that every limit refuses it.
// tools/ci/check-nan-blind.py asks for it wherever a largest error is kept.

#include <limits>

namespace superroc::test {

template<typename Number>
[[nodiscard]] constexpr Number OrInf(Number error) {
  static_assert(std::numeric_limits<Number>::is_specialized);
  return error == error ? error : std::numeric_limits<Number>::infinity();
}

}  // namespace superroc::test
