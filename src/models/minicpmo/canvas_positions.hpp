#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "src/models/minicpmo/vision/slices.hpp"

namespace superroc::models::minicpmo {

struct CanvasMarkers {
  std::int32_t image_start, image_end, slice_start, slice_end, newline;
};

enum class CanvasMode { kBatch, kStream };

struct Positions {
  std::array<std::vector<std::int64_t>, 3> axes;  // T, H, W
  std::int64_t next;
};

// One layout per <image>. The payload IDs are opaque. Slice rows are
// separated by newlines. Pass next back as start for the next streaming turn.
[[nodiscard]] Positions CanvasPositions(std::span<const std::int32_t> tokens,
                                        std::span<const vision::Layout> images,
                                        CanvasMarkers markers,
                                        CanvasMode mode = CanvasMode::kBatch,
                                        std::int64_t start = 0);

}  // namespace superroc::models::minicpmo
