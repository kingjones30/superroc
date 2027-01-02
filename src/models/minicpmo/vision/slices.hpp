#pragma once

#include <cstdint>
#include <vector>

#include "src/core/image.hpp"

namespace superroc::models::minicpmo::vision {

inline constexpr unsigned kPatch = 14;
inline constexpr unsigned kScale = 448;
inline constexpr unsigned kMaxSlices = 9;
inline constexpr unsigned kPatchValues = 3 * kPatch * kPatch;
inline constexpr unsigned kMaxPatches = 4900;

struct Tile {
  unsigned height = 0;
  unsigned width = 0;
  unsigned grid_h() const { return height / kPatch; }
  unsigned grid_w() const { return width / kPatch; }
  unsigned patches() const { return grid_h() * grid_w(); }
  unsigned rows() const { return patches() / 16; }
};

// Overview first, then identical tiles cut left to right, top to bottom.
struct Layout {
  Tile overview;
  unsigned columns = 0;
  unsigned lines = 0;
  Tile slice;
  unsigned slices() const { return columns * lines; }
  unsigned rows() const { return overview.rows() + slices() * slice.rows(); }
};

struct Prepared {
  Layout layout;
  // Row-major patches. Each row contains [channel][patch_y][patch_x].
  std::vector<float> patches;
};

[[nodiscard]] Layout Plan(core::ImageSize size);
[[nodiscard]] Prepared Prepare(const core::Image& image);

}  // namespace superroc::models::minicpmo::vision
