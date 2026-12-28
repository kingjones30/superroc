#ifndef SUPERROC_CORE_ROCM_FP4_GRID_TILE_HPP_
#define SUPERROC_CORE_ROCM_FP4_GRID_TILE_HPP_

#include <hip/hip_runtime.h>

namespace superroc::models::qwen38_flash_next::rocm {

/// Launch orders of the prompt-pass GEMMs (GridTile below). An order is a
/// count of token tiles per group, optionally with kTokGroupUpward:
///   0                        the grid order;
///   n                        groups of n token tiles, odd groups walking the
///                            row tiles backwards;
///   n | kTokGroupUpward      the same, every group walking them forwards;
///   | kRowTilePairs          two row tiles in one group of 512 threads, where
///                            the kernel has that form (Fp4RegWF16Gemm);
///   kTokGroupDefault         a launcher's own measured order.
/// Every order gives the same bits.
inline constexpr unsigned kTokGroupUpward = 0x100;
inline constexpr unsigned kRowTilePairs = 0x200;
inline constexpr unsigned kTokGroupDefault = 0xFFFFFFFFu;

#if defined(__HIPCC__) || defined(__HIP__)
/// The output tile of this block in a GEMM launched as
/// dim3(token tiles, row tiles). Blocks start in linear order, token tile
/// fastest.
///
/// Order 0: the grid order; each row tile walks every token tile, so once
/// the activation is larger than the device cache it is read from memory
/// once per row tile.
///
/// Order n: groups of n token tiles; each group walks every row tile before
/// the next group starts (its token tiles side by side, so they share each
/// weight tile), and the group's activation rows stay in cache however many
/// rows the pass has. Odd groups walk the row tiles backwards, so the weight
/// tiles read last are the first read again, unless kTokGroupUpward is set.
/// A partial last group has fewer token tiles.
///
/// Every block computes one whole tile with the same code either way, so
/// only the launch order changes, never a result.
__device__ __forceinline__ void GridTile(unsigned order, unsigned* row_tile,
                                         unsigned* tok_tile) {
  const unsigned tok_group = order & 0xFFu;
  if (tok_group == 0) {
    *row_tile = blockIdx.y;
    *tok_tile = blockIdx.x;
    return;
  }
  const bool upward = (order & kTokGroupUpward) != 0;
  const unsigned rows = gridDim.y;
  const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned group = linear / (tok_group * rows);
  const unsigned first = group * tok_group;
  const unsigned left = gridDim.x - first;
  const unsigned len = left < tok_group ? left : tok_group;
  const unsigned in = linear - group * tok_group * rows;
  const unsigned r = in / len;
  *row_tile = (group & 1u) != 0 && !upward ? rows - 1 - r : r;
  *tok_tile = first + in % len;
}
#endif

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // SUPERROC_CORE_ROCM_FP4_GRID_TILE_HPP_
