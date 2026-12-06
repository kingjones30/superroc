#ifndef SUPERROC_MODELS_FLINT_FLINT_CAPTURE_HPP_
#define SUPERROC_MODELS_FLINT_FLINT_CAPTURE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace superroc::models::flint {

/// Rows of a prompt chunk [start_pos, start_pos + batch) whose drafter taps
/// are never read because they lie before `first_row` (absolute position of
/// the first row the drafter consumes). The prompt pass copies only rows
/// [skip, batch) of each tap to the host.
[[nodiscard]] constexpr std::size_t FlintTapSkipRows(
    std::uint32_t first_row, std::uint32_t start_pos,
    std::size_t batch) noexcept {
  return first_row > start_pos
             ? std::min<std::size_t>(batch, first_row - start_pos)
             : std::size_t{0};
}

}  // namespace superroc::models::flint

#endif  // SUPERROC_MODELS_FLINT_FLINT_CAPTURE_HPP_
