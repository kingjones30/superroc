#ifndef SUPERROC_TESTS_TESTING_ORDER_ROUNDING_HPP_
#define SUPERROC_TESTS_TESTING_ORDER_ROUNDING_HPP_

// What half-precision outputs of one launch may differ by from the launches it
// replaces when its sums run in another order. A gate far below zero leaves
// small values with the rounding of large sums, so a thousandth of the root
// mean square of all values comes on top of one step of a half.

#include <cmath>
#include <cstddef>
#include <vector>

namespace superroc::test {

/// The first value outside that rounding, or not finite; the size of `want`
/// when there is none. Both lists hold plain floats made from the halves.
inline std::size_t FirstOutsideOrderRounding(const std::vector<float>& want,
                                             const std::vector<float>& got) {
  if (want.size() != got.size())
    return 0;
  double square = 0.0;
  for (const float v : want)
    square += static_cast<double>(v) * v;
  const double cancel =
      1e-3 * std::sqrt(square / static_cast<double>(want.size()));
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double a = want[i];
    const double b = got[i];
    if (!std::isfinite(a) || !std::isfinite(b) ||
        std::fabs(a - b) > 0x1p-10 * std::fabs(a) + cancel)
      return i;
  }
  return want.size();
}

}  // namespace superroc::test

#endif  // SUPERROC_TESTS_TESTING_ORDER_ROUNDING_HPP_
