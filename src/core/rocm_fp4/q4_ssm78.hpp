#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace superroc::core::ssm78 {
inline constexpr std::size_t kSize = 12288u * 64 * 18;
inline constexpr std::size_t kStage = 256u * (16 * 2 + 4);
static_assert(kSize == 48 * 32 * kStage);
inline unsigned Mode() {
  static const unsigned group = [] {
    auto const* reg = std::getenv("SUPERROC_Q4_SSM_REG43");
    auto const* small = std::getenv("SUPERROC_Q4_SSM_128");
    auto const* v = std::getenv("SUPERROC_Q4_SSM78");
    if (!reg || std::strcmp(reg, "1") || (small && !std::strcmp(small, "1")) ||
        !v || !*v || v[1])
      return 0u;
    return (*v == '1' || *v == '2' || *v == '4' || *v == '8')
               ? unsigned(*v - '0')
               : 0u;
  }();
  return group;
}

// Two consecutive 4 KiB planes of aligned data and one 1 KiB scale
// plane. Each lane reads two uint4 codes and one four-byte scale tuple.
inline void Pack(void* dst, const void* qkv, const void* gate) {
  for (unsigned tile = 0; tile < 48; ++tile) {
    const auto* src = static_cast<const std::uint8_t*>(tile < 32 ? qkv : gate);
    for (unsigned stage = 0; stage < 32; ++stage) {
      auto* out =
          static_cast<std::uint8_t*>(dst) + (tile * 32 + stage) * kStage;
      for (unsigned tid = 0; tid < 256; ++tid) {
        const unsigned kb = 2 * stage + ((tid & 1u) ^ ((tid >> 4) & 1u));
        for (unsigned p = 0; p < 2; ++p) {
          const unsigned row =
              (tile % 32) * 256 + (tid / 32) * 32 + 16 * p + (tid & 15u);
          const auto* block = src + (row * 64 + kb) * 18;
          std::memcpy(out + 16 * (p * 256 + tid), block, 16);
          std::memcpy(out + 8192 + 4 * tid + 2 * p, block + 16, 2);
        }
      }
    }
  }
}
}  // namespace superroc::core::ssm78
