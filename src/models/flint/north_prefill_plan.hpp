#ifndef SUPERROC_MODELS_FLINT_NORTH_PREFILL_PLAN_HPP_
#define SUPERROC_MODELS_FLINT_NORTH_PREFILL_PLAN_HPP_

#include <algorithm>
#include <cstddef>

namespace superroc::models::flint {

/// SUPERROC_NORTH_PREFILL_ROWS selects the rows prompt route only for the
/// exact value "1"; every other value (unset included) selects the batched
/// prompt route.
[[nodiscard]] constexpr bool NorthPrefillRowsSelected(
    const char* value) noexcept {
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

/// Rows in the next sub-chunk of a rows pass over `remaining` rows: at most
/// eight, the verification-rows width the one-token arithmetic is proven at.
[[nodiscard]] constexpr std::size_t NorthRowsSubChunk(
    std::size_t remaining) noexcept {
  return std::min<std::size_t>(remaining, 8U);
}

/// First position a row at `pos` may attend to: 0 for full attention, else
/// the first position of the trailing `window` positions (the row itself
/// included in the window).
[[nodiscard]] constexpr std::size_t NorthVisibleBegin(
    std::size_t pos, std::size_t window) noexcept {
  if (window == 0 || pos + 1 <= window) {
    return 0;
  }
  return pos + 1 - window;
}

}  // namespace superroc::models::flint

#endif  // SUPERROC_MODELS_FLINT_NORTH_PREFILL_PLAN_HPP_
