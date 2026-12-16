#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace superroc::core::q4dense69 {
inline constexpr std::size_t kQkv = 8192 * 64;
inline constexpr std::size_t kGate = 4096 * 64;
inline constexpr std::size_t kBlocks = kQkv + kGate;
inline constexpr std::size_t kBytes = 18 * kBlocks;
inline constexpr std::size_t kOutBytes = 17 * 128 * 2048;

// Type 100 has independent low- and high-nibble scales. Preserve both bytes.
inline void Pack(void* dst, const void* qkv, const void* gate) {
  auto* bytes = static_cast<std::uint8_t*>(dst);
  auto* scales = bytes + kBlocks * 16;
  auto copy = [&](const void* data, std::size_t offset, std::size_t count) {
    const auto* src = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < count; ++i) {
      std::memcpy(bytes + (offset + i) * 16, src + i * 18, 16);
      std::memcpy(scales + (offset + i) * 2, src + i * 18 + 16, 2);
    }
  };
  copy(qkv, 0, kQkv);
  copy(gate, kQkv, kGate);
}
}  // namespace superroc::core::q4dense69
