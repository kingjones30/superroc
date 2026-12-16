#pragma once

#include <cstddef>

namespace superroc::models::qwen38_flash_next {

// Bits 1 = draft head, 2 = paired gate/up + SiLU, 4 = down projection.
constexpr unsigned Q4Draft77Mode(const char* p) noexcept {
  if (!p || !*p)
    return 0;
  return p[0] >= '0' && p[0] <= '7' && p[1] == '\0' ? unsigned(p[0] - '0') : 8;
}

constexpr bool Q4Draft77Shape(unsigned op, std::size_t rows, std::size_t m,
                              std::size_t k, bool q4, bool q6,
                              bool paired) noexcept {
  if (rows == 0 || rows > 8 || q4 == q6)
    return false;
  switch (op) {
    case 1:
      return rows <= 7 && !paired && q6 && k == 2048 && m >= 4096 &&
             m <= 248320 && m % 256 == 0;
    case 2:
      return paired && q4 && m == 6144 && k == 2048;
    case 4:
      return !paired && m == 2048 && k == 6144;
    default:
      return false;
  }
}

}  // namespace superroc::models::qwen38_flash_next
