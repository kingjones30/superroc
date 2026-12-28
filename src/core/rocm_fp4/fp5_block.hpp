#ifndef SUPERROC_CORE_ROCM_FP4_FP5_BLOCK_HPP_
#define SUPERROC_CORE_ROCM_FP4_FP5_BLOCK_HPP_

#include <cstdint>

/// ROCmFP5 (file type 141): 32 weights in 21 bytes, 5.25 bits a weight.
///
///   bytes 0 to 15   the low four bits u & 15: weight i in the low half of
///                   byte i, weight i + 16 in the high half (as ROCmFP4)
///   bytes 16 to 19  the fifth bits u >> 4, weight i in bit i of the
///                   little-endian word
///   byte 20         the scale
///
/// A weight is (2 u - 31) times the scale: 32 even steps from -31 to 31, no
/// zero. The scale byte is a small float with 4 exponent and 3 fraction bits;
/// byte 1 stands for 2^-14, bytes above 126 for zero. It does not depend on
/// the step set of the 4-bit tensors beside it.
namespace superroc::core {

inline constexpr int kFp5BlockBytes = 21;
inline constexpr std::uint32_t kFp5ScaleLast = 126;

#if defined(__HIP__) || defined(__HIPCC__)
#define SUPERROC_FP5_HD                                    \
  __attribute__((host)) __attribute__((device)) __inline__ \
      __attribute__((always_inline))
#else
#define SUPERROC_FP5_HD inline
#endif

/// The scale that byte `e` names, exact on the host and in a kernel.
SUPERROC_FP5_HD float Fp5ScaleOf(std::uint32_t e) noexcept {
  if (e > kFp5ScaleLast) {
    return 0.0F;
  }
  if (e < 8U) {
    return static_cast<float>(e) * 0x1p-14F;
  }
  // 13 + 7 bits up: exponent and fraction of a binary32.
  return __builtin_bit_cast(float, (e << 20U) + (115U << 23U));
}

/// Bit i of the low four bits of `bits` into bit 4 of byte i.
SUPERROC_FP5_HD std::uint32_t Fp5Spread(std::uint32_t bits) noexcept {
  return (((bits & 0xFU) * 0x00204081U) & 0x01010101U) << 4U;
}

/// Four levels u, one a byte: `nibbles` holds their low four bits in the low
/// half of each byte, `bits` their fifth bits in its low four bits.
SUPERROC_FP5_HD std::uint32_t Fp5Levels(std::uint32_t nibbles,
                                        std::uint32_t bits) noexcept {
  return (nibbles & 0x0F0F0F0FU) | Fp5Spread(bits);
}

/// Four signed bytes 2 u - 31 from four levels. No borrow crosses a byte:
/// 2 u + 128 is at least 128.
SUPERROC_FP5_HD std::uint32_t Fp5Codes(std::uint32_t levels) noexcept {
  return (((levels << 1U) | 0x80808080U) - 0x1F1F1F1FU) ^ 0x80808080U;
}

/// Weight `i` (0 to 31) of a block as a whole number, -31 to 31.
SUPERROC_FP5_HD int Fp5CodeAt(const std::uint8_t* block, int i) noexcept {
  const int low = i < 16 ? block[i] & 15 : block[i - 16] >> 4;
  const int high = (block[16 + (i >> 3)] >> (i & 7)) & 1;
  return 2 * (low | (high << 4)) - 31;
}

#undef SUPERROC_FP5_HD

}  // namespace superroc::core

#endif  // SUPERROC_CORE_ROCM_FP4_FP5_BLOCK_HPP_
