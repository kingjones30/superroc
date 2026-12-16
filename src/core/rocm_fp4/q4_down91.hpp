#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"

namespace superroc::core::down91 {
// Modes 1/2/3 are FAST SSM, Q8_0 PACK63 HC, or both.
inline unsigned Mode() {
  static const unsigned mode = [] {
    const auto* v = std::getenv("SUPERROC_Q4_DOWN91");
    return v && *v >= '1' && *v <= '3' && !v[1] ? unsigned(*v - '0') : 0u;
  }();
  return mode;
}
inline unsigned Order(bool hc) {
  const auto* v =
      std::getenv(hc ? "SUPERROC_Q4_DOWN91_HC" : "SUPERROC_Q4_DOWN91_SSM");
  if (v && (*v == '1' || *v == '2' || *v == '4' || *v == '8') && !v[1])
    return unsigned(*v - '0');
  return hc ? 2u : 1u;
}
inline constexpr unsigned kStage = 256 * 36;
inline constexpr unsigned Bytes(bool hc) {
  return (hc ? 256u * 256u : 2048u * 128u) * 36u;
}

// One 9216-byte weight slab per workgroup and K iteration, in LDS order.
// 512 int8x16 fragments, then 256 float scales. No weight requantization.
inline void Pack(std::uint8_t* out, const void* weights, bool hc) {
  const unsigned rows = hc ? 256 : 2048, blocks = hc ? 256 : 128;
  const unsigned bm = hc ? 64 : 128, bk = 256 / bm;
  const auto* src = static_cast<const std::uint8_t*>(weights);
  for (unsigned r = 0; r < rows; ++r) {
    for (unsigned b = 0; b < blocks; ++b) {
      auto* stage = out + ((r / bm) * (blocks / bk) + b / bk) * kStage;
      const unsigned tile = (b % bk) * (bm / 16) + ((r % bm) / 16);
      const unsigned lane = r % 16;
      auto* lo = stage + 512 * tile + 16 * lane;
      auto* hi = lo + 256;
      const auto* p = src + (r * blocks + b) * (hc ? 34u : 17u);
      float scale;
      if (hc) {
        std::memcpy(lo, p + 2, 16);
        std::memcpy(hi, p + 18, 16);
        scale = superroc_fp4_fp16_to_fp32(superroc_fp4_ld16(p));
      } else {
        for (unsigned j = 0; j < 16; ++j) {
          lo[j] = static_cast<std::uint8_t>(superroc_fp4_rocmfp4_code(p[j]));
          hi[j] =
              static_cast<std::uint8_t>(superroc_fp4_rocmfp4_code(p[j] >> 4));
        }
        scale = superroc_fp4_ue4m3_half(p[16]);
      }
      std::memcpy(stage + 8192 + 4 * (tile * 16 + lane / 2 + 8 * (lane & 1)),
                  &scale, 4);
    }
  }
}
}  // namespace superroc::core::down91
