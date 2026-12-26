#pragma once

namespace superroc::models::qwen38_flash_next::rocm {

// Use the same order for paired and separate projections, independent of
// tile geometry. Rotating whole groups keeps K-quant scale reloads and
// both 2- and 4-block stages aligned. A partial group stays in file order.
#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr int expert_block_offset(int count, int expert) {
  if (count <= 0 || count % 8 != 0)
    return 0;
  return (3 * expert) % (count / 8) * 8;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr int rotated_block(int block, int offset, int count) {
  // Qwen4 down has just two groups. Swapping them takes one XOR and
  // avoids a live wrap predicate in the pipelined kernel.
  if (count == 16)
    return block ^ offset;
  const int shifted = block + offset;
  return shifted >= count ? shifted - count : shifted;
}

}  // namespace superroc::models::qwen38_flash_next::rocm
