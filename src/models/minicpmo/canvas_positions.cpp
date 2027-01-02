#include "src/models/minicpmo/canvas_positions.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace superroc::models::minicpmo {
namespace {

// Nearest even index on an inclusive linspace.
unsigned Spread(unsigned i, unsigned count, unsigned extent) {
  if (count == 1)
    return 0;
  const unsigned n = i * (extent - 1);
  const unsigned d = count - 1;
  const unsigned q = n / d;
  const unsigned r = (n % d) * 2;
  return q + (r > d || (r == d && q % 2));
}

void CheckGrid(vision::Tile tile) {
  if (!tile.width || !tile.height || tile.width % (4 * vision::kPatch) ||
      tile.height % (4 * vision::kPatch) ||
      std::uint64_t(tile.grid_h()) * tile.grid_w() > vision::kMaxPatches)
    throw std::runtime_error("Invalid MiniCPM-o canvas patch grid");
}

}  // namespace

Positions CanvasPositions(std::span<const std::int32_t> tokens,
                          std::span<const vision::Layout> images,
                          CanvasMarkers markers, CanvasMode mode,
                          std::int64_t start) {
  // Every image advances by at most its payload plus one. A batch
  // separator may use one extra position per gap.
  constexpr auto limit = std::numeric_limits<std::int64_t>::max();
  if (start < 0 || tokens.size() > std::uint64_t(limit - start) / 2)
    throw std::runtime_error("MiniCPM-o canvas position overflow");
  Positions out{{}, start};
  for (auto& axis : out.axes)
    axis.reserve(tokens.size());
  std::size_t pos = 0;
  std::size_t picture = 0;
  auto emit = [&](std::int64_t h, std::int64_t w) {
    if (pos >= tokens.size())
      throw std::runtime_error("Truncated MiniCPM-o canvas");
    out.axes[0].push_back(out.next);
    out.axes[1].push_back(h);
    out.axes[2].push_back(w);
    ++pos;
  };
  auto marker = [&](std::int32_t id, std::int64_t h, std::int64_t w) {
    if (pos >= tokens.size() || tokens[pos] != id)
      throw std::runtime_error("Unexpected MiniCPM-o image delimiter");
    emit(h, w);
  };
  std::size_t last_end = 0;
  bool newline_gap = false;
  while (pos < tokens.size()) {
    if (tokens[pos] != markers.image_start) {
      if (tokens[pos] == markers.slice_start ||
          tokens[pos] == markers.slice_end || tokens[pos] == markers.image_end)
        throw std::runtime_error("Unmatched MiniCPM-o image delimiter");
      newline_gap = newline_gap && tokens[pos] == markers.newline;
      emit(out.next, out.next);
      ++out.next;
      continue;
    }
    if (picture == images.size())
      throw std::runtime_error("Missing MiniCPM-o image layout");
    // Only the packed video path reserves a halo after a newline-only gap.
    if (mode == CanvasMode::kBatch && newline_gap && pos > last_end)
      ++out.next;
    const auto& image = images[picture++];
    CheckGrid(image.overview);
    if (image.columns > vision::kMaxSlices ||
        image.lines > vision::kMaxSlices ||
        image.slices() > vision::kMaxSlices || (!image.columns != !image.lines))
      throw std::runtime_error("Invalid MiniCPM-o slice count");
    if (image.slices())
      CheckGrid(image.slice);
    if (tokens.size() - pos < image.rows() + 2)
      throw std::runtime_error("Truncated MiniCPM-o image payload");
    const auto base = out.next;
    const auto halo = std::max<std::int64_t>(base - 1, 0);
    const unsigned th = image.overview.grid_h() / 4;
    const unsigned tw = image.overview.grid_w() / 4;
    const unsigned sh = image.slice.grid_h() / 4;
    const unsigned sw = image.slice.grid_w() / 4;
    const unsigned height = image.slices() ? image.lines * sh : th;
    const unsigned width = image.slices() ? image.columns * sw : tw;
    marker(markers.image_start, halo, halo);
    for (unsigned y = 0; y < th; ++y)
      for (unsigned x = 0; x < tw; ++x)
        emit(base + Spread(y, th, height), base + Spread(x, tw, width));
    marker(markers.image_end, base + height, base + width);
    for (unsigned row = 0; row < image.lines; ++row) {
      if (row) {
        do {
          marker(markers.newline, base + row * sh - 1, base + width);
        } while (pos < tokens.size() && tokens[pos] == markers.newline);
      }
      for (unsigned col = 0; col < image.columns; ++col) {
        const auto y0 = base + row * sh;
        const auto x0 = base + col * sw;
        marker(markers.slice_start, y0, x0);
        for (unsigned y = 0; y < sh; ++y)
          for (unsigned x = 0; x < sw; ++x)
            emit(y0 + y, x0 + x);
        marker(markers.slice_end, y0 + sh - 1, x0 + sw - 1);
      }
    }
    out.next += std::max(height, width) + 1;
    newline_gap = true;
    last_end = pos;
  }
  if (picture != images.size())
    throw std::runtime_error("Unused MiniCPM-o image layout");
  return out;
}

}  // namespace superroc::models::minicpmo
