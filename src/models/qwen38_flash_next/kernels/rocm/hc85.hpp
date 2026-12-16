#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace superroc::models::qwen38_flash_next::rocm::hc85 {
constexpr std::size_t kCodes = 4 * 8192;
constexpr std::size_t kBytes = kCodes / 32 * 34;
inline unsigned Mode(char branch) {
  const auto* v = std::getenv("SUPERROC_Q4_HC85");
  if (!v)
    return 0;
  if (*v == branch)
    ++v;
  return (*v == '1' || *v == '2') && !v[1] ? unsigned(*v - '0') : 0u;
}

// A lane consumes four adjacent channels of each output. Store these as
// one aligned 16-byte vector. Eight lanes share one packed scale tuple.
// The original Q8_0 scale bits and all signed code bytes survive unchanged.
inline bool Pack(void* dest, const void* src) {
  auto* out = static_cast<std::uint8_t*>(dest);
  const auto* raw = static_cast<const std::uint8_t*>(src);
  for (unsigned block = 0; block < 256; ++block) {
    for (unsigned o = 0; o < 4; ++o) {
      const auto* p = raw + (o * 256 + block) * 34;
      std::uint16_t scale;
      std::memcpy(&scale, p, 2);
      if ((scale & 0x7c00u) == 0x7c00u)
        return false;
      std::memcpy(out + kCodes + 8 * block + o * 2, p, 2);
      for (unsigned group = 0; group < 8; ++group)
        std::memcpy(out + (block * 8 + group) * 16 + o * 4, p + 2 + 4 * group,
                    4);
    }
  }
  return true;
}
}  // namespace superroc::models::qwen38_flash_next::rocm::hc85
