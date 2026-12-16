// SPDX-License-Identifier: MIT
#pragma once
#include "hc48.hpp"

namespace hc56 {
inline int Mode() {
  static const int mode = [] {
    const auto* v = std::getenv("SUPERROC_FN_FUSE56");
    return v && *v >= '1' && *v <= '5' && !v[1] ? *v - '0' : 0;
  }();
  return mode;
}
inline bool Use(int n) {
  const int mode = Mode();
  if (mode >= 4)
    return n >= 1 && n <= mode;
  return n >= 1 && n <= 8 && (mode & (n <= 3 ? 1 : 2));
}

// For each hidden feature, two aligned 640-byte planes. Each int4
// supplies the same lane's 8 code bytes for two streams. The scale
// table stores four raw binary16 bit patterns per K block.
inline void Pack(void* dst, const void* src) {
  auto* out = static_cast<std::uint8_t*>(dst);
  const auto* in = static_cast<const std::uint8_t*>(src);
  for (int h = 0; h < 2560; ++h) {
    for (int k = 0; k < 10; ++k) {
      for (int s = 0; s < 4; ++s) {
        const auto* w = in + ((s * 2560 + h) * 10 + k) * 34;
        auto* pair = out + h * 1280 + (s / 2) * 640 + k * 64;
        for (int t = 0; t < 4; ++t)
          std::memcpy(pair + 16 * t + 8 * (s % 2), w + 2 + 8 * t, 8);
        std::memcpy(out + hc48::kCodes + 8 * (h * 10 + k) + 2 * s, w, 2);
      }
    }
  }
}
static_assert(hc48::kCodes == 2560 * 1280);
static_assert(hc48::kBytes == hc48::kCodes + 2560 * 10 * 8);
}  // namespace hc56
