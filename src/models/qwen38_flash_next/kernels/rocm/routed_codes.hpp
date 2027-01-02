#pragma once

#include "kq_routed.hpp"

namespace routed_codes {

constexpr int kIQ4XS = 23;
// Types with the same alphabet share a kernel after packing.
constexpr int kPackedQ3 = kKqPacked16 | 11;
constexpr int kPackedIQ2 = kKqPacked16 | 16;
constexpr int kPackedIQ3XXS = kKqPacked16 | 18;
constexpr int kPackedIQ1 = kKqPacked16 | 19;
constexpr int kPackedIQ3S = kKqPacked16 | 21;
constexpr int kPackedIQ4 = kKqPacked16 | kIQ4XS;
constexpr int kPackedQ2 = kKqPacked16 | 42;

inline int PackedFamily(int type) {
  switch (type) {
    case kKqPacked16 | 17:
    case kKqPacked16 | 22:
      return kPackedIQ2;
    case kKqPacked16 | 29:
      return kPackedIQ1;
    default:
      return type;
  }
}

__host__ __device__ constexpr std::uint32_t SignedBytes(int a, int b, int c,
                                                        int d) {
  return (a & 255U) | ((b & 255U) << 8) | ((c & 255U) << 16) |
         ((d & 255U) << 24);
}

// Four signed table values, one per byte. Both permutations use the low
// three index bits, then the high bit selects the corresponding half.
template<int kQ>
__device__ inline std::uint32_t PackedFour(std::uint32_t codes) {
  std::uint32_t a = 0, b = 0, c = 0, d = 0;
  if constexpr (kQ == kPackedIQ1) {
    a = SignedBytes(1, 7, 9, -1);
    b = SignedBytes(-7, -9, 0, 0);
  } else if constexpr (kQ == kPackedIQ2) {
    a = SignedBytes(8, 25, 43, -8);
    b = SignedBytes(-25, -43, 0, 0);
  } else if constexpr (kQ == kPackedIQ3XXS) {
    a = SignedBytes(4, 12, 20, 28);
    b = SignedBytes(36, 44, 52, 62);
    c = SignedBytes(-4, -12, -20, -28);
    d = SignedBytes(-36, -44, -52, -62);
  } else if constexpr (kQ == kPackedIQ3S) {
    a = SignedBytes(1, 3, 5, 7);
    b = SignedBytes(9, 11, 13, 15);
    c = SignedBytes(-1, -3, -5, -7);
    d = SignedBytes(-9, -11, -13, -15);
  } else if constexpr (kQ == kPackedIQ4) {
    a = SignedBytes(-127, -104, -83, -65);
    b = SignedBytes(-49, -35, -22, -10);
    c = SignedBytes(1, 13, 25, 38);
    d = SignedBytes(53, 69, 89, 113);
  } else if constexpr (kQ == kPackedQ3) {
    a = SignedBytes(-4, -3, -2, -1);
    b = SignedBytes(0, 1, 2, 3);
  } else {
    a = SignedBytes(-1, 0, 1, 2);
  }
  const auto low = codes & 0x07070707U;
  const auto first = __builtin_amdgcn_perm(b, a, low);
  if constexpr (kQ == kPackedIQ3XXS || kQ == kPackedIQ3S || kQ == kPackedIQ4) {
    const auto second = __builtin_amdgcn_perm(d, c, low);
    const auto high = (codes >> 3) & 0x01010101U;
    const auto mask = (high << 8) - high;
    return (first & ~mask) | (second & mask);
  }
  return first;
}

inline bool VectorType(int type) {
  switch (PackedFamily(type)) {
    case kIQ4XS:
    case kPackedIQ1:
    case kPackedIQ2:
    case kPackedIQ3XXS:
    case kPackedIQ3S:
    case kPackedIQ4:
    case kPackedQ3:
    case kPackedQ2:
      return true;
    default:
      return false;
  }
}

}  // namespace routed_codes
