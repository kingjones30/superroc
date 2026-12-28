#include "src/models/glimmer/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace superroc::models::glimmer::vision {
namespace {

constexpr std::uint32_t kPatch = 14;
constexpr std::uint32_t kMerge = 2;
constexpr std::uint32_t kCell = kPatch * kMerge;  // 28
constexpr std::uint32_t kMaxTokens = 4096;
constexpr std::uint32_t kPositionGrid = 32;  // sqrt(position_embeddings.ne[1])
constexpr float kMean = 0.5F;
constexpr float kStd = 0.5F;

struct Size {
  std::uint32_t width;
  std::uint32_t height;
};

// Replicates the reference's get_aspect_ratio_preserving_size.
Size GridSize(double img_w, double img_h) {
  double i_nph = img_h / kCell;
  double i_npw = img_w / kCell;
  const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
  if (i_nph * i_npw > static_cast<double>(kMaxTokens)) {
    i_nph = std::sqrt(static_cast<double>(kMaxTokens) / ratio);
    i_npw = i_nph * ratio;
  }
  const int hs[2] = {static_cast<int>(std::floor(i_nph)),
                     static_cast<int>(std::ceil(i_nph))};
  const int ws[2] = {static_cast<int>(std::floor(i_npw)),
                     static_cast<int>(std::ceil(i_npw))};
  const double target_ar = img_h / img_w;
  int best_nph = -1;
  int best_npw = -1;
  double best_d = 0.0;
  for (const int nph : hs) {
    for (const int npw : ws) {
      if (nph < 1 || npw < 1 || nph * npw > static_cast<int>(kMaxTokens))
        continue;
      const double d = std::fabs(
          static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
      const int tokens = nph * npw;
      const int best_tokens = best_nph * best_npw;
      if (best_nph < 0 || d < best_d || (d == best_d && tokens > best_tokens)) {
        best_nph = nph;
        best_npw = npw;
        best_d = d;
      }
    }
  }
  if (best_nph < 0) {  // no candidate fit under the cap: round and clamp
    best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
    best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
  }
  return {static_cast<std::uint32_t>(best_npw) * kCell,
          static_cast<std::uint32_t>(best_nph) * kCell};
}

double BicubicFilter(double x) {
  constexpr double a = -0.5;
  if (x < 0.0)
    x = -x;
  if (x < 1.0)
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0)
    return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

constexpr int kPrecisionBits = 32 - 8 - 2;

std::uint8_t Clip8(int value) {
  if (value < 0)
    return 0;
  if (value > 255)
    return 255;
  return static_cast<std::uint8_t>(value);
}

// Pillow's ImagingResample bicubic (a = -0.5), 22-bit fixed point, separable
// horizontal-then-vertical. The u8 image is interleaved RGB.
void PrecomputeWeights(int in_size, int out_size, std::vector<int>* bounds,
                       std::vector<std::int32_t>* weights, int* ksize) {
  constexpr double filter_support = 2.0;
  double filterscale = static_cast<double>(in_size) / out_size;
  const double scale = filterscale;
  if (filterscale < 1.0)
    filterscale = 1.0;
  const double support = filter_support * filterscale;
  *ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  std::vector<double> pre(static_cast<std::size_t>(out_size) * *ksize);
  bounds->assign(static_cast<std::size_t>(out_size) * 2, 0);
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    double ww = 0.0;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0)
      xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size)
      xmax = in_size;
    const int xcnt = xmax - xmin;
    for (int x = 0; x < xcnt; ++x) {
      const double w = BicubicFilter((x + xmin - center + 0.5) * ss);
      pre[static_cast<std::size_t>(xx) * *ksize + x] = w;
      ww += w;
    }
    for (int x = 0; x < xcnt; ++x) {
      if (ww != 0.0)
        pre[static_cast<std::size_t>(xx) * *ksize + x] /= ww;
    }
    for (int x = xcnt; x < *ksize; ++x)
      pre[static_cast<std::size_t>(xx) * *ksize + x] = 0.0;
    (*bounds)[static_cast<std::size_t>(xx) * 2 + 0] = xmin;
    (*bounds)[static_cast<std::size_t>(xx) * 2 + 1] = xcnt;
  }
  weights->resize(pre.size());
  for (std::size_t i = 0; i < pre.size(); ++i) {
    if (pre[i] < 0)
      (*weights)[i] = static_cast<std::int32_t>(
          -0.5 + pre[i] * static_cast<double>(1 << kPrecisionBits));
    else
      (*weights)[i] = static_cast<std::int32_t>(
          0.5 + pre[i] * static_cast<double>(1 << kPrecisionBits));
  }
}

void ResampleHorizontal(const std::vector<std::uint8_t>& in, int in_w, int in_h,
                        int out_w, int ksize, const std::vector<int>& bounds,
                        const std::vector<std::int32_t>& weights,
                        std::vector<std::uint8_t>* out) {
  out->assign(static_cast<std::size_t>(3) * out_w * in_h, 0);
  for (int yy = 0; yy < in_h; ++yy) {
    for (int xx = 0; xx < out_w; ++xx) {
      const int xmin = bounds[static_cast<std::size_t>(xx) * 2 + 0];
      const int xcnt = bounds[static_cast<std::size_t>(xx) * 2 + 1];
      std::int32_t ss0 = 1 << (kPrecisionBits - 1);
      std::int32_t ss1 = 1 << (kPrecisionBits - 1);
      std::int32_t ss2 = 1 << (kPrecisionBits - 1);
      for (int x = 0; x < xcnt; ++x) {
        const std::size_t src_idx =
            (static_cast<std::size_t>(yy) * in_w + (x + xmin)) * 3;
        const std::int32_t w =
            weights[static_cast<std::size_t>(xx) * ksize + x];
        ss0 += static_cast<std::uint8_t>(in[src_idx + 0]) * w;
        ss1 += static_cast<std::uint8_t>(in[src_idx + 1]) * w;
        ss2 += static_cast<std::uint8_t>(in[src_idx + 2]) * w;
      }
      const std::size_t dst_idx =
          (static_cast<std::size_t>(yy) * out_w + xx) * 3;
      (*out)[dst_idx + 0] = Clip8(ss0 >> kPrecisionBits);
      (*out)[dst_idx + 1] = Clip8(ss1 >> kPrecisionBits);
      (*out)[dst_idx + 2] = Clip8(ss2 >> kPrecisionBits);
    }
  }
}

void ResampleVertical(const std::vector<std::uint8_t>& in, int in_w, int out_h,
                      int ksize, const std::vector<int>& bounds,
                      const std::vector<std::int32_t>& weights,
                      std::vector<std::uint8_t>* out) {
  out->assign(static_cast<std::size_t>(3) * in_w * out_h, 0);
  for (int yy = 0; yy < out_h; ++yy) {
    const int ymin = bounds[static_cast<std::size_t>(yy) * 2 + 0];
    const int ycnt = bounds[static_cast<std::size_t>(yy) * 2 + 1];
    for (int xx = 0; xx < in_w; ++xx) {
      std::int32_t ss0 = 1 << (kPrecisionBits - 1);
      std::int32_t ss1 = 1 << (kPrecisionBits - 1);
      std::int32_t ss2 = 1 << (kPrecisionBits - 1);
      for (int y = 0; y < ycnt; ++y) {
        const std::size_t src_idx =
            (static_cast<std::size_t>(y + ymin) * in_w + xx) * 3;
        const std::int32_t w =
            weights[static_cast<std::size_t>(yy) * ksize + y];
        ss0 += static_cast<std::uint8_t>(in[src_idx + 0]) * w;
        ss1 += static_cast<std::uint8_t>(in[src_idx + 1]) * w;
        ss2 += static_cast<std::uint8_t>(in[src_idx + 2]) * w;
      }
      const std::size_t dst_idx =
          (static_cast<std::size_t>(yy) * in_w + xx) * 3;
      (*out)[dst_idx + 0] = Clip8(ss0 >> kPrecisionBits);
      (*out)[dst_idx + 1] = Clip8(ss1 >> kPrecisionBits);
      (*out)[dst_idx + 2] = Clip8(ss2 >> kPrecisionBits);
    }
  }
}

std::vector<std::uint8_t> ResizeBicubic(const core::Image& image,
                                        std::uint32_t target_w,
                                        std::uint32_t target_h) {
  const int src_w = static_cast<int>(image.width);
  const int src_h = static_cast<int>(image.height);
  const int out_w = static_cast<int>(target_w);
  const int out_h = static_cast<int>(target_h);
  const bool horizontal = out_w != src_w;
  const bool vertical = out_h != src_h;
  if (!horizontal && !vertical)
    return image.pixels;
  std::vector<int> bounds_h, bounds_v;
  std::vector<std::int32_t> weights_h, weights_v;
  int ksize_h = 0, ksize_v = 0;
  if (horizontal)
    PrecomputeWeights(src_w, out_w, &bounds_h, &weights_h, &ksize_h);
  if (vertical)
    PrecomputeWeights(src_h, out_h, &bounds_v, &weights_v, &ksize_v);
  std::vector<std::uint8_t> out;
  if (horizontal && vertical) {
    std::vector<std::uint8_t> temp;
    ResampleHorizontal(image.pixels, src_w, src_h, out_w, ksize_h, bounds_h,
                       weights_h, &temp);
    ResampleVertical(temp, out_w, out_h, ksize_v, bounds_v, weights_v, &out);
  } else if (horizontal) {
    ResampleHorizontal(image.pixels, src_w, src_h, out_w, ksize_h, bounds_h,
                       weights_h, &out);
  } else {
    ResampleVertical(image.pixels, src_w, out_h, ksize_v, bounds_v, weights_v,
                     &out);
  }
  return out;
}

}  // namespace

namespace {

// The size of the prepared image. The checks need no pixel, so they come
// before the resize.
Size TargetSize(core::ImageSize image) {
  if (image.width == 0 || image.height == 0)
    throw std::invalid_argument("image has no RGB8 pixels");
  const Size target = GridSize(image.width, image.height);
  // Patch grid: 14-pixel patches, two per 28-pixel aspect cell and merged 2x2
  // by the projector. The graph's sparse window is 32 patches on a side.
  const std::uint32_t grid_w = target.width / kPatch;
  const std::uint32_t grid_h = target.height / kPatch;
  if (grid_w == 0 || grid_h == 0 || grid_w % kMerge != 0 ||
      grid_h % kMerge != 0) {
    throw std::invalid_argument(
        "image aspect ratio produces a patch grid the 2x2 merge cannot "
        "consume");
  }
  if (std::uint64_t{grid_w / kMerge} * (grid_h / kMerge) > kMaxTokens)
    throw std::invalid_argument("image exceeds the projector token cap");
  return target;
}

}  // namespace

std::uint32_t OutputTokens(core::ImageSize size) {
  const Size target = TargetSize(size);
  return target.width / kCell * (target.height / kCell);
}

std::vector<float> WindowMask(const PreparedImage& image) {
  const std::size_t tokens = image.tokens();
  std::vector<float> mask(tokens * tokens,
                          -std::numeric_limits<float>::infinity());
  std::size_t offset = 0;
  for (const std::uint32_t length : image.windows) {
    for (std::size_t row = offset; row < offset + length; ++row)
      std::fill_n(mask.data() + row * tokens + offset, length, 0.0F);
    offset += length;
  }
  return mask;
}

PreparedImage PreprocessImage(const core::Image& image) {
  if (image.pixels.size() !=
      static_cast<std::size_t>(image.width) * image.height * 3) {
    throw std::invalid_argument("image has no RGB8 pixels");
  }
  const Size target = TargetSize({image.width, image.height});
  const std::vector<std::uint8_t> rgb =
      ResizeBicubic(image, target.width, target.height);

  PreparedImage out;
  out.width = target.width;
  out.height = target.height;
  out.grid_w = out.width / kPatch;
  out.grid_h = out.height / kPatch;
  const std::uint32_t tokens = out.tokens();
  const std::uint32_t plane =
      static_cast<std::uint32_t>(out.width) * out.height;

  // Planar channel-major RGB; interleaved u8 -> normalised float.
  out.pixels.resize(static_cast<std::size_t>(3) * plane);
  for (std::uint32_t y = 0; y < out.height; ++y) {
    for (std::uint32_t x = 0; x < out.width; ++x) {
      const std::size_t base =
          (static_cast<std::size_t>(y) * out.width + x) * 3;
      for (std::uint32_t channel = 0; channel < 3; ++channel) {
        out.pixels[static_cast<std::size_t>(channel) * plane +
                   static_cast<std::size_t>(y) * out.width + x] =
            (static_cast<float>(rgb[base + channel]) / 255.0F - kMean) / kStd;
      }
    }
  }

  // Sparse window grouping in pgrid x pgrid windows.
  const std::uint32_t win = kPositionGrid;
  const std::uint32_t nwin_h = (out.grid_h + win - 1) / win;
  const std::uint32_t nwin_w = (out.grid_w + win - 1) / win;
  out.sp_perm.reserve(tokens);
  for (std::uint32_t wy = 0; wy < nwin_h; ++wy) {
    for (std::uint32_t wx = 0; wx < nwin_w; ++wx) {
      std::uint32_t count = 0;
      for (std::uint32_t hh = 0; hh < win; ++hh) {
        for (std::uint32_t ww = 0; ww < win; ++ww) {
          const std::uint32_t gy = wy * win + hh;
          const std::uint32_t gx = wx * win + ww;
          if (gy < out.grid_h && gx < out.grid_w) {
            out.sp_perm.push_back(
                static_cast<std::int32_t>(gy * out.grid_w + gx));
            ++count;
          }
        }
      }
      if (count > 0)
        out.windows.push_back(count);
    }
  }
  out.inv_perm.resize(tokens);
  out.pos_w.resize(tokens);
  out.pos_h.resize(tokens);
  for (std::uint32_t i = 0; i < tokens; ++i) {
    const auto orig = static_cast<std::uint32_t>(out.sp_perm[i]);
    out.pos_w[i] = static_cast<std::int32_t>(orig % out.grid_w + 1);
    out.pos_h[i] = static_cast<std::int32_t>(orig / out.grid_w + 1);
    out.inv_perm[orig] = static_cast<std::int32_t>(i);
  }

  out.ds_perm.reserve(tokens);
  for (std::uint32_t oy = 0; oy < out.grid_h / kMerge; ++oy) {
    for (std::uint32_t ox = 0; ox < out.grid_w / kMerge; ++ox) {
      for (std::uint32_t ry = 0; ry < kMerge; ++ry) {
        for (std::uint32_t rx = 0; rx < kMerge; ++rx) {
          out.ds_perm.push_back(static_cast<std::int32_t>(
              (oy * kMerge + ry) * out.grid_w + (ox * kMerge + rx)));
        }
      }
    }
  }
  return out;
}

}  // namespace superroc::models::glimmer::vision
