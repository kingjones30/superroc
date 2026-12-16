#pragma once
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/q4_ssm78.hpp"

namespace superroc::core::ssm86 {
inline constexpr std::size_t kStage = 8u * 256 * 16;
inline constexpr std::size_t kSize = 48u * 32 * kStage;
static_assert(kSize == 12288u * 2048 * 2);

// One allocation slot per layer. SSM78 has precedence if both are set.
inline unsigned Mode() {
  static const unsigned group = [] {
    auto* v = std::getenv("SUPERROC_Q4_SSM86");
    if (!v || !*v || v[1] || ssm78::Mode())
      return 0u;
    auto* reg = std::getenv("SUPERROC_Q4_SSM_REG43");
    auto* small = std::getenv("SUPERROC_Q4_SSM_128");
    if (!reg || std::strcmp(reg, "1") || (small && !std::strcmp(small, "1")))
      return 0u;
    return (*v == '1' || *v == '2' || *v == '4' || *v == '8')
               ? unsigned(*v - '0')
               : 0u;
  }();
  return group;
}

// Multiply a normal binary16 scale by a signed integer in [-10,10].
// UE4M3 times the codebook needs at most eight significand bits.
// Normalization shifts only zero bits. REG43 compiles to v_pk_mul_f16
// under fast math, so preserve the sign of the FP4 code even for zero
// scales and code 8. A standalone FMA decoder would canonicalize them.
inline std::uint16_t Product(std::uint8_t e, unsigned nib) {
  namespace fp = ::superroc::models::qwen38_flash_next::rocm::fp4_f16;
  const unsigned s = fp::Fp4ScaleByteToHalf(e);
  const int code = static_cast<int>(fp::Fp4CodeBiased(nib)) - 16;
  if (!s || !code)
    return (nib & 8u) ? 0x8000u : 0u;
  unsigned significand = (1024u + (s & 1023u)) * (code < 0 ? -code : code);
  unsigned exponent = s >> 10;
  while (significand >= 2048u) {
    significand >>= 1;
    ++exponent;
  }
  return static_cast<std::uint16_t>((code < 0 ? 0x8000u : 0u) |
                                    (exponent << 10) | (significand & 1023u));
}

inline void Pack(void* dst, const void* qkv, const void* gate) {
  std::uint16_t lut[256][16];
  for (unsigned e = 0; e < 256; ++e)
    for (unsigned c = 0; c < 16; ++c)
      lut[e][c] = Product(static_cast<std::uint8_t>(e), c);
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
          for (unsigned c = 0; c < 4; ++c) {
            std::uint16_t fragment[8];
            const auto* table = lut[block[16 + c / 2]];
            for (unsigned j = 0; j < 8; ++j)
              fragment[j] =
                  table[(block[(c & 1u) * 8 + j] >> (4 * (c / 2))) & 15u];
            std::memcpy(out + 16 * ((p * 4 + c) * 256 + tid), fragment, 16);
          }
        }
      }
    }
  }
}
}  // namespace superroc::core::ssm86
