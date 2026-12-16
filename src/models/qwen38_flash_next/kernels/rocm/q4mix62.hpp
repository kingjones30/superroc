// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace q4mix62 {
inline constexpr std::size_t kCodes = 8192u * 256;
inline constexpr std::size_t kBytes = kCodes / 32 * 34;
inline int Mode() {
  static const int mode = [] {
    const auto* v = std::getenv("SUPERROC_Q4_MIX62");
    return v && *v >= '1' && *v <= '3' && !v[1] ? *v - '0' : 0;
  }();
  return mode;
}
inline bool Up(int n) {
  return n >= 1 && n <= 8 && (Mode() & 1);
}
inline bool Norm(int n) {
  return n >= 1 && n <= 8 && (Mode() & 2);
}

// For each hidden feature, two aligned 512-byte planes. Each int4
// supplies the same lane's 8 code bytes for two streams. The scale
// table stores four raw binary16 bit patterns per K block.
inline void Pack(void* dst, const void* src) {
  auto* out = static_cast<std::uint8_t*>(dst);
  const auto* in = static_cast<const std::uint8_t*>(src);
  for (int h = 0; h < 2048; ++h) {
    for (int k = 0; k < 8; ++k) {
      for (int s = 0; s < 4; ++s) {
        const auto* w = in + ((s * 2048 + h) * 8 + k) * 34;
        auto* pair = out + h * 1024 + (s / 2) * 512 + k * 64;
        for (int t = 0; t < 4; ++t)
          std::memcpy(pair + 16 * t + 8 * (s % 2), w + 2 + 8 * t, 8);
        std::memcpy(out + kCodes + 8 * (h * 8 + k) + 2 * s, w, 2);
      }
    }
  }
}
static_assert(kCodes == 2048 * 1024);
static_assert(kBytes == kCodes + 2048 * 8 * 8);
}  // namespace q4mix62
