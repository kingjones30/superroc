#ifndef SUPERROC_MODELS_GLIMMER_VISION_POSITION_HPP_
#define SUPERROC_MODELS_GLIMMER_VISION_POSITION_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace superroc::models::glimmer::vision {

/// Row-major ij resample of a square learned position table onto a patch
/// grid. Token t = i * grid_w + j sits at row i (0..grid_h-1) and column j
/// (0..grid_w-1). Each axis maps the patch index to a source coordinate
/// (index + 0.5) * side / size - 0.5; bilinear taps floor and floor+1 use
/// the linear hat kernel, and a tap outside [0, side) contributes weight 0.
/// The table is [side * side][hidden] with row-major index row * side + col.
inline std::vector<float> IjPositionEmbeddings(const float* table,
                                               std::uint32_t hidden,
                                               std::uint32_t side,
                                               std::uint32_t grid_w,
                                               std::uint32_t grid_h) {
  if (table == nullptr || hidden == 0 || side == 0 || grid_w == 0 ||
      grid_h == 0) {
    throw std::invalid_argument("ij position resample needs a non-empty grid");
  }
  std::vector<float> out(std::size_t{grid_w} * grid_h * hidden);
  if (grid_w == side && grid_h == side) {
    std::copy(table, table + out.size(), out.begin());
    return out;
  }

  const auto axis = [side](std::uint32_t index, std::uint32_t size, int taps[2],
                           float weights[2]) {
    const float src = (static_cast<float>(index) + 0.5F) *
                          static_cast<float>(side) / static_cast<float>(size) -
                      0.5F;
    const int floor_i = static_cast<int>(std::floor(src));
    for (int k = 0; k < 2; ++k) {
      const int raw = floor_i + k;
      taps[k] = std::clamp(raw, 0, static_cast<int>(side) - 1);
      float weight = 1.0F - std::fabs(src - static_cast<float>(raw));
      if (weight < 0.0F)
        weight = 0.0F;
      if (raw < 0 || raw >= static_cast<int>(side))
        weight = 0.0F;
      weights[k] = weight;
    }
  };

  for (std::uint32_t i = 0; i < grid_h; ++i) {
    int h_taps[2];
    float h_weights[2];
    axis(i, grid_h, h_taps, h_weights);
    for (std::uint32_t j = 0; j < grid_w; ++j) {
      int w_taps[2];
      float w_weights[2];
      axis(j, grid_w, w_taps, w_weights);
      float* row = out.data() + (std::size_t{i} * grid_w + j) * hidden;
      for (std::uint32_t d = 0; d < hidden; ++d)
        row[d] = 0.0F;
      for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
          const float weight = h_weights[a] * w_weights[b];
          if (weight == 0.0F)
            continue;
          const float* src =
              table + (static_cast<std::size_t>(h_taps[a]) * side +
                       static_cast<std::uint32_t>(w_taps[b])) *
                          hidden;
          for (std::uint32_t d = 0; d < hidden; ++d)
            row[d] += src[d] * weight;
        }
      }
    }
  }
  return out;
}

}  // namespace superroc::models::glimmer::vision

#endif  // SUPERROC_MODELS_GLIMMER_VISION_POSITION_HPP_
