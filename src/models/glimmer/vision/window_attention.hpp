#ifndef SUPERROC_MODELS_GLIMMER_VISION_WINDOW_ATTENTION_HPP_
#define SUPERROC_MODELS_GLIMMER_VISION_WINDOW_ATTENTION_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <span>
#include <vector>

namespace superroc::models::glimmer::vision {

// One block column: at most 128 query rows and the keys those rows read.
// For a window tile the keys are the whole window. For a global tile the
// keys are all rows.
struct AttentionTile {
  int query;
  int queries;
  int key;
  int keys;
};

// Split each window into 128-row tiles. The keys of a tile are the window.
std::vector<AttentionTile> WindowTiles(std::span<const std::uint32_t> windows);

// Split all rows into 128-row tiles. The keys of a tile are all rows.
std::vector<AttentionTile> GlobalTiles(std::uint32_t count);

// Fused attention for head width 96. q, k and v hold [head][row][96] half
// values. output holds [row][head][96] floats. Each block handles one tile
// for one head. Rows outside the tile are never read and count as minus
// infinity.
void WindowAttention(const std::uint16_t* q, const std::uint16_t* k,
                     const std::uint16_t* v, float* output,
                     const AttentionTile* tiles, unsigned tile_count,
                     unsigned count, hipStream_t stream);

}  // namespace superroc::models::glimmer::vision

#endif
