#pragma once
#include <cstddef>
#include <cstdint>
namespace superroc::models::qwen38_flash_next::rocm::route74 {
constexpr unsigned kStage = 256 * 17;
constexpr unsigned kOne = 256 * 512 * 64 * 17;

// Every 256-thread workgroup consumes the same stage in thread order.
// tile is the combined expert, channel tile and K-stage index.
template<bool Pair>
#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
__host__ __device__
#endif
    inline unsigned Source(unsigned tile, unsigned tid) {
  constexpr unsigned stages = Pair ? 32 : 8;
  constexpr unsigned rows = Pair ? 64 : 128;
  const unsigned lane = tid & 31u;
  const unsigned row = tile / stages * rows + (tid >> 5) * (rows / 8) +
                       (lane & ((rows / 8) - 1));
  const unsigned kb = 2 * (tile % stages) + ((lane & 1) ^ (lane >> 4));
  return ((row & ~1u) * (2 * stages) + 2 * kb + (row & 1)) * 17;
}
}  // namespace superroc::models::qwen38_flash_next::rocm::route74
