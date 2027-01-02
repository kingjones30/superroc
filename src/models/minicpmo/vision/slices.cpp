#include "src/models/minicpmo/vision/slices.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace superroc::models::minicpmo::vision {
namespace {

// Python round, including half-way ties, independent of the host FP mode.
unsigned Divide(unsigned n, unsigned d) {
  const unsigned q = n / d;
  const unsigned r = (n % d) * 2;
  return std::max(1U, q + (r > d || (r == d && q % 2)));
}

Tile Fit(unsigned w, unsigned h) {
  const double aspect = static_cast<double>(w) / h;
  const unsigned height = static_cast<unsigned>(kScale / std::sqrt(aspect));
  const unsigned width = static_cast<unsigned>(height * aspect);
  constexpr unsigned unit = kPatch * 4;
  Tile tile{Divide(height, unit) * unit, Divide(width, unit) * unit};
  if (tile.patches() > kMaxPatches)
    throw std::runtime_error("MiniCPM-o tile exceeds the patch limit");
  return tile;
}

// The Glimmer reader's Pillow filter is translation-unit private. Use the
// same two RGB8 passes and signed 22-bit coefficients with arbitrary strides.
constexpr int kOne = 1 << 22;

double Cubic(double x) {
  x = std::abs(x);
  if (x < 1)
    return (1.5 * x - 2.5) * x * x + 1;
  return x < 2 ? -0.5 * (((x - 5) * x + 8) * x - 4) : 0;
}

std::vector<std::uint8_t> Pass(const std::vector<std::uint8_t>& input, int from,
                               int to, int lines, bool vertical) {
  const double scale = static_cast<double>(from) / to;
  const double support = std::max(1.0, scale);
  const double inv = 1 / support;
  std::vector<std::uint8_t> result(std::size_t(to) * lines * 3);
  std::vector<double> weights;
  std::vector<int> fixed;
  const int stride = vertical ? lines : 1;
  for (int dest = 0; dest < to; ++dest) {
    const double mid = (dest + 0.5) * scale;
    const int lo = std::max(0, static_cast<int>(mid - 2 * support + 0.5));
    const int hi = std::min(from, static_cast<int>(mid + 2 * support + 0.5));
    weights.resize(hi - lo);
    fixed.resize(hi - lo);
    double sum = 0;
    for (int x = lo; x < hi; ++x) {
      weights[x - lo] = Cubic((x - mid + 0.5) * inv);
      sum += weights[x - lo];
    }
    for (int x = lo; x < hi; ++x)
      fixed[x - lo] =
          static_cast<int>(std::round(weights[x - lo] / sum * kOne));
    for (int line = 0; line < lines; ++line) {
      const int src = vertical ? line : line * from;
      const int dst = vertical ? dest * lines + line : line * to + dest;
      for (int c = 0; c < 3; ++c) {
        int value = kOne / 2;
        for (int x = lo; x < hi; ++x)
          value += fixed[x - lo] * input[3 * (src + x * stride) + c];
        result[3 * dst + c] =
            static_cast<std::uint8_t>(std::clamp(value >> 22, 0, 255));
      }
    }
  }
  return result;
}

void Append(const core::Image& image, Tile tile, unsigned cols, unsigned rows,
            std::vector<float>& out) {
  const unsigned w = tile.width * cols;
  const unsigned h = tile.height * rows;
  if (std::size_t(w) * image.height > core::kMaxImagePixels)
    throw std::runtime_error("MiniCPM-o resize intermediate exceeds limit");
  std::vector<std::uint8_t> tmp;
  const auto* rgb = &image.pixels;
  if (image.width != w) {
    tmp = Pass(*rgb, image.width, w, image.height, false);
    rgb = &tmp;
  }
  if (image.height != h) {
    tmp = Pass(*rgb, image.height, h, w, true);
    rgb = &tmp;
  }
  for (unsigned i = 0; i < rows * cols; ++i) {
    const unsigned x0 = (i % cols) * tile.width;
    const unsigned y0 = (i / cols) * tile.height;
    for (unsigned p = 0; p < tile.patches(); ++p) {
      const unsigned x = x0 + p % tile.grid_w() * kPatch;
      const unsigned y = y0 + p / tile.grid_w() * kPatch;
      for (unsigned c = 0; c < 3; ++c) {
        for (unsigned dy = 0; dy < kPatch; ++dy) {
          for (unsigned dx = 0; dx < kPatch; ++dx) {
            const auto pixel = (*rgb)[3 * ((y + dy) * w + x + dx) + c];
            out.push_back((pixel / 255.0F - 0.5F) / 0.5F);
          }
        }
      }
    }
  }
}

}  // namespace

Layout Plan(core::ImageSize size) {
  const auto [w, h] = size;
  const std::size_t pixels = std::size_t(w) * h;
  if (!pixels || pixels > core::kMaxImagePixels)
    throw std::runtime_error("MiniCPM-o needs a nonempty image within limits");
  Layout layout;
  layout.overview = Fit(w, h);
  constexpr unsigned area = kScale * kScale;
  const unsigned n = std::min(kMaxSlices, 1 + (unsigned(pixels) - 1) / area);
  if (n == 1)
    return layout;
  double best = std::numeric_limits<double>::infinity();
  const double aspect = std::log(static_cast<double>(w) / h);
  for (unsigned count = std::max(2U, n - 1);
       count <= std::min(n + 1, kMaxSlices); ++count) {
    for (unsigned col = 1; col <= count; ++col) {
      if (count % col)
        continue;
      const unsigned row = count / col;
      const double error = std::abs(aspect - std::log(double(col) / row));
      if (error < best) {
        best = error;
        layout.columns = col;
        layout.lines = row;
      }
    }
  }
  layout.slice = Fit(Divide(w, layout.columns), Divide(h, layout.lines));
  return layout;
}

Prepared Prepare(const core::Image& image) {
  Prepared out;
  const auto& layout = out.layout = Plan({image.width, image.height});
  if (image.pixels.size() != std::size_t(image.width) * image.height * 3)
    throw std::runtime_error("MiniCPM-o needs packed RGB8 pixels");
  out.patches.reserve(std::size_t(layout.rows()) * 16 * kPatchValues);
  Append(image, layout.overview, 1, 1, out.patches);
  if (layout.slices())
    Append(image, layout.slice, layout.columns, layout.lines, out.patches);
  return out;
}

}  // namespace superroc::models::minicpmo::vision
