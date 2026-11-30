// Decode kernel-fast switch.
// SUPERROC_INK_DECODE_KFAST=1 selects the six reworked latency-bound decode
// kernels; unset (or any value other than "1") keeps
// today's kernels exactly. SUPERROC_INK_DECODE_KFAST_MASK is a bitmask over
// the same six kernels (bit n = the kernel in the list below, default all
// on when KFAST=1) so a failing gate can be bisected:
//   bit0 depthmix-rms   bit1 S2 window   bit2 ctrl-epi
//   bit3 depthmix-mix   bit4 conv-resid  bit5 router-topk
// Both variables are read once per process. Every fast kernel is a
// same-order rewrite of its original, so a set bit must not
// change any output bits; the caller still chooses per launch site.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_KFAST_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_KFAST_HPP_

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace superroc::hip {

/// All six fast kernels on.
constexpr std::uint32_t kInkDecodeKfastAll = 0x3Fu;

[[nodiscard]] inline std::uint32_t Inkling2DecodeKfastMask() {
  static const std::uint32_t kMask = [] {
    const char* on = std::getenv("SUPERROC_INK_DECODE_KFAST");
    if (on == nullptr || !(on[0] == '1' && on[1] == '\0')) {
      return std::uint32_t{0};
    }
    const char* mask = std::getenv("SUPERROC_INK_DECODE_KFAST_MASK");
    if (mask == nullptr || mask[0] == '\0') {
      return kInkDecodeKfastAll;
    }
    char* end = nullptr;
    const unsigned long v = std::strtoul(mask, &end, 0);
    if (end == mask) {
      return kInkDecodeKfastAll;
    }
    return static_cast<std::uint32_t>(v) & kInkDecodeKfastAll;
  }();
  return kMask;
}

/// True when KFAST=1 and `bit` is set in the mask. Read once.
[[nodiscard]] inline bool Inkling2DecodeKfast(std::uint32_t bit) {
  return ((Inkling2DecodeKfastMask() >> bit) & 1U) != 0U;
}

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_KFAST_HPP_
