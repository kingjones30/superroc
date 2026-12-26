#pragma once

#include <algorithm>
#include <cstddef>

namespace superroc::models::qwen38_flash_next {

/// Widths, in columns, of the buffers that stage a projection's input.
struct StagingLimits {
  /// Widest input a prompt route reads as F16 rows. Several routes of the
  /// target model are chosen by it.
  std::size_t half_route{1};
  /// Columns the F16 buffer has room for.
  std::size_t half_buffer{1};
  /// Columns the 8-bit buffers have room for.
  std::size_t q8{32};
};

/// Plans the limits from the model's shape and the widest inputs met while
/// loading: `trunk_half` in the model file alone, `loaded_half` and
/// `loaded_q8` with the drafter's file as well. The route width leaves the
/// drafter out: a drafter with F16 mixers is `hc_dim` wide, and the target
/// would take other prompt routes, and give other replies, with it than
/// without it. The 8-bit width covers the hidden streams in both modes: the
/// draft block quantizes them, and a file may have no 8-bit tensor that wide.
[[nodiscard]] constexpr StagingLimits PlanStagingLimits(std::size_t hidden,
                                                        std::size_t hc_dim,
                                                        std::size_t trunk_half,
                                                        std::size_t loaded_half,
                                                        std::size_t loaded_q8) {
  StagingLimits limits;
  limits.half_route = std::max(trunk_half, hidden);
  limits.half_buffer = std::max(limits.half_route, loaded_half);
  limits.q8 = std::max(loaded_q8, hc_dim);
  return limits;
}

}  // namespace superroc::models::qwen38_flash_next
