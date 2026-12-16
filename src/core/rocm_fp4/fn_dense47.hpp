#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace superroc::core::dense47 {

inline constexpr std::size_t kQkv = 10240 * 80;
inline constexpr std::size_t kGate = 6144 * 80;
inline constexpr std::size_t kBlocks = kQkv + kGate;
inline constexpr std::size_t kBytes = kBlocks * 17;

// Exact copy of type-101 blocks. Each row's codes now start on a 256-byte
// boundary, while scales form a separate plane in the same block order.
inline void Pack(void* dst, const void* qkv, const void* gate) {
  auto* bytes = static_cast<std::uint8_t*>(dst);
  auto* scales = bytes + 16 * kBlocks;
  auto copy = [&](const void* data, std::size_t offset, std::size_t count) {
    const auto* src = static_cast<const std::uint8_t*>(data);
    for (std::size_t b = 0; b < count; ++b) {
      std::memcpy(bytes + (offset + b) * 16, src + b * 17, 16);
      scales[offset + b] = src[b * 17 + 16];
    }
  };
  copy(qkv, 0, kQkv);
  copy(gate, kQkv, kGate);
}

}  // namespace superroc::core::dense47

namespace superroc::core::attn48 {

// FAST is [16 code bytes, 1 scale byte], Q8_0 is [2 scale bytes, 32 codes].
// Exact permutation, no conversion or change to the original prefill tensor.
inline void Pack(void* dst, const void* src, std::size_t blocks, bool q8) {
  auto* out = static_cast<std::uint8_t*>(dst);
  const auto* in = static_cast<const std::uint8_t*>(src);
  if (q8) {
    for (std::size_t i = 0; i < blocks; ++i) {
      std::memcpy(out + 32 * i, in + 34 * i + 2, 32);
      std::memcpy(out + blocks * 32 + 2 * i, in + 34 * i, 2);
    }
  } else {
    for (std::size_t i = 0; i < blocks; ++i) {
      std::memcpy(out + 16 * i, in + 17 * i, 16);
      out[blocks * 16 + i] = in[17 * i + 16];
    }
  }
}

}  // namespace superroc::core::attn48
