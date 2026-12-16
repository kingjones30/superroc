#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hc48 {
inline constexpr std::size_t kBlocks = 320 * 10240 / 32;
inline constexpr std::size_t kCodes = kBlocks * 32;
inline constexpr std::size_t kBytes = kBlocks * 34;
inline constexpr unsigned kLimit = 97;
static_assert(2 * kLimit * kBytes < 1024u * 1024u * 1024u);

inline int Mode() {
  static const int mode = [] {
    const char* v = std::getenv("SUPERROC_FN_HC48");
    return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
  }();
  return mode;
}

// Q8_0 blocks arrive as scale, codes. Keep the original order of all
// elements in each plane, including the exact bit pattern of each half.
inline void Pack(void* dst, const void* src) {
  auto* out = static_cast<std::uint8_t*>(dst);
  const auto* in = static_cast<const std::uint8_t*>(src);
  for (std::size_t j = 0; j < kBlocks; ++j) {
    std::memcpy(out + 32 * j, in + 34 * j + 2, 32);
    std::memcpy(out + kCodes + 2 * j, in + 34 * j, 2);
  }
}
}  // namespace hc48
