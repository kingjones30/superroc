#include "src/models/inkling2/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::models::inkling2::vision {
namespace {

int AlignUp(int value, int align) {
  return ((value + align - 1) / align) * align;
}

float Bilinear(const float* table, int grid, int hidden, int x, int y, int e) {
  return table[e + hidden * (x + grid * y)];
}

}  // namespace

Prepared Prepare(const std::uint8_t* rgb, int height, int width,
                 const Config& cfg, const float* pos_table) {
  if (rgb == nullptr || height <= 0 || width <= 0)
    throw std::invalid_argument("vision image is empty");
  const int align = cfg.patch * cfg.merge;
  const int pad_w = AlignUp(width, align);
  const int pad_h = AlignUp(height, align);
  if (cfg.max_pixels > 0 &&
      static_cast<std::int64_t>(pad_w) * pad_h > cfg.max_pixels) {
    throw std::invalid_argument("image exceeds the vision token cap (" +
                                std::to_string(pad_w) + "x" +
                                std::to_string(pad_h) + " aligned pixels)");
  }

  // Pad with -1 on the 0..255 scale, then (x - mean*255) / (std*255).
  // The pad is outside the source rectangle, so a real pixel of 0 (which
  // normalizes to exactly -1) is left alone.
  float pad_value[3];
  for (int c = 0; c < 3; ++c)
    pad_value[c] = (-1.F - cfg.mean[c] * 255.F) / (cfg.std[c] * 255.F);
  std::vector<float> hwc(static_cast<std::size_t>(pad_w) * pad_h * 3);
  for (std::size_t i = 0; i < hwc.size(); i += 3) {
    hwc[i] = pad_value[0];
    hwc[i + 1] = pad_value[1];
    hwc[i + 2] = pad_value[2];
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t src = (static_cast<std::size_t>(y) * width + x) * 3;
      const std::size_t dst = (static_cast<std::size_t>(y) * pad_w + x) * 3;
      for (int c = 0; c < 3; ++c) {
        const float mean = cfg.mean[c] * 255.F;
        const float stdv = cfg.std[c] * 255.F;
        hwc[dst + c] = (static_cast<float>(rgb[src + c]) - mean) / stdv;
      }
    }
  }

  const int grid_w = pad_w / cfg.patch;
  const int grid_h = pad_h / cfg.patch;
  const int n_patches = grid_w * grid_h;
  const int column = cfg.patch * cfg.patch * 3;
  Prepared out;
  out.pad_w = pad_w;
  out.pad_h = pad_h;
  out.grid_w = grid_w;
  out.grid_h = grid_h;
  out.n_patches = n_patches;
  out.n_tokens = (grid_w / cfg.merge) * (grid_h / cfg.merge);
  out.columns.resize(static_cast<std::size_t>(n_patches) * column);

  for (int oy = 0; oy < grid_h; ++oy) {
    for (int ox = 0; ox < grid_w; ++ox) {
      float* dst = out.columns.data() +
                   (static_cast<std::size_t>(oy) * grid_w + ox) * column;
      for (int ic = 0; ic < 3; ++ic) {
        for (int iy = 0; iy < cfg.patch; ++iy) {
          for (int ix = 0; ix < cfg.patch; ++ix) {
            const int x = ox * cfg.patch + ix;
            const int y = oy * cfg.patch + iy;
            const std::size_t pix =
                (static_cast<std::size_t>(y) * pad_w + x) * 3 + ic;
            const int k = ix + cfg.patch * (iy + cfg.patch * ic);
            dst[k] = hwc[pix];
          }
        }
      }
    }
  }
  // ggml conv writes the im2col matrix as f16 when the kernel is not bf16.
  for (float& value : out.columns) {
    value = quant::Fp16ToFloat(quant::FloatToFp16(value));
  }

  // align_corners is off: src = (dst + 0.5) * (in / out) - 0.5.
  const float sf_x = static_cast<float>(grid_w) / cfg.pos_grid;
  const float sf_y = static_cast<float>(grid_h) / cfg.pos_grid;
  out.position.resize(static_cast<std::size_t>(n_patches) * cfg.hidden);
  for (int y = 0; y < grid_h; ++y) {
    const float src_y = (static_cast<float>(y) + 0.5F) / sf_y - 0.5F;
    int y0 = static_cast<int>(std::floor(src_y));
    int y1 = y0 + 1;
    y0 = std::clamp(y0, 0, cfg.pos_grid - 1);
    y1 = std::clamp(y1, 0, cfg.pos_grid - 1);
    const float dy = std::clamp(src_y - std::floor(src_y), 0.F, 1.F);
    for (int x = 0; x < grid_w; ++x) {
      const float src_x = (static_cast<float>(x) + 0.5F) / sf_x - 0.5F;
      int x0 = static_cast<int>(std::floor(src_x));
      int x1 = x0 + 1;
      x0 = std::clamp(x0, 0, cfg.pos_grid - 1);
      x1 = std::clamp(x1, 0, cfg.pos_grid - 1);
      const float dx = std::clamp(src_x - std::floor(src_x), 0.F, 1.F);
      float* row = out.position.data() +
                   (static_cast<std::size_t>(y) * grid_w + x) * cfg.hidden;
      for (int e = 0; e < cfg.hidden; ++e) {
        const float a =
            Bilinear(pos_table, cfg.pos_grid, cfg.hidden, x0, y0, e);
        const float b =
            Bilinear(pos_table, cfg.pos_grid, cfg.hidden, x1, y0, e);
        const float c =
            Bilinear(pos_table, cfg.pos_grid, cfg.hidden, x0, y1, e);
        const float d =
            Bilinear(pos_table, cfg.pos_grid, cfg.hidden, x1, y1, e);
        row[e] = a * (1.F - dx) * (1.F - dy) + b * dx * (1.F - dy) +
                 c * (1.F - dx) * dy + d * dx * dy;
      }
    }
  }

  out.pos_w.reserve(static_cast<std::size_t>(n_patches) + 1);
  out.pos_h.reserve(static_cast<std::size_t>(n_patches) + 1);
  out.pos_w.push_back(0);
  out.pos_h.push_back(0);
  for (int y = 0; y < grid_h; ++y) {
    for (int x = 0; x < grid_w; ++x) {
      out.pos_w.push_back(x + 1);
      out.pos_h.push_back(y + 1);
    }
  }
  return out;
}

}  // namespace superroc::models::inkling2::vision
