#ifndef SUPERROC_MODELS_GEMMA4_COPY_CHECK_HPP_
#define SUPERROC_MODELS_GEMMA4_COPY_CHECK_HPP_

#include <cstdint>
#include <cstdlib>

#include "src/core/env.hpp"
#include "src/core/speculative/wide_check.hpp"

namespace superroc::models::gemma4 {

/// The rows of a check of copied text, the token in front of the copy
/// included. SUPERROC_G4_COPY_ROWS from 8 to 48 lowers it.
[[nodiscard]] inline std::uint32_t CopyRows() {
  constexpr std::uint32_t kRows = 48;
  static const std::uint32_t rows = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_G4_COPY_ROWS");
    const int asked = env != nullptr ? std::atoi(env) : 0;
    return asked >= 8 && asked <= static_cast<int>(kRows)
               ? static_cast<std::uint32_t>(asked)
               : kRows;
  }();
  return rows;
}

/// What such a check costs against one of eight rows. Measured on edits of a
/// file of 900 tokens on gfx1151, 8, 16 and 48 rows: the 26B mixture 35, 56 and
/// 67 ms, the 31B 112, 125 and 206 ms.
[[nodiscard]] constexpr speculative::WideCheck CopyCheckCost(
    bool routed, std::uint32_t rows) noexcept {
  const double middle = routed ? 1.6 : 1.1;
  if (rows <= 16)
    return {.cost = middle, .rows_cost = routed};
  return {.cost = routed ? 1.9 : 1.85,
          .rows_cost = routed,
          .middle = 15,
          .middle_cost = middle};
}

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_COPY_CHECK_HPP_
