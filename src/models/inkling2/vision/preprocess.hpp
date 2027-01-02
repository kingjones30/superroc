#ifndef SUPERROC_MODELS_INKLING2_VISION_PREPROCESS_HPP_
#define SUPERROC_MODELS_INKLING2_VISION_PREPROCESS_HPP_

#include <cstdint>
#include <vector>

namespace superroc::models::inkling2::vision {

/// Hparams the inkling2v graph reads. `max_pixels` is the mtmd token cap
/// (4096 merged patches) times one merged patch's pixel area.
struct Config {
  int patch = 20;
  int merge = 2;
  int hidden = 1024;
  int heads = 16;
  int layers = 23;
  int ffn = 4096;
  int projection = 2304;
  int pos_grid = 32;
  float eps = 1e-5F;
  float rope_base = 10000.F;
  int max_pixels = 4096 * 20 * 20 * 2 * 2;
  float mean[3] = {0.5F, 0.5F, 0.5F};
  float std[3] = {0.5F, 0.5F, 0.5F};
};

struct Prepared {
  int pad_w = 0;
  int pad_h = 0;
  int grid_w = 0;
  int grid_h = 0;
  int n_patches = 0;
  int n_tokens = 0;
  /// Conv columns, patch-major. One column is KW, KH, IC with KW fastest,
  /// then rounded to f16 and back the way ggml's im2col stores them.
  std::vector<float> columns;
  /// Bilinear position rows for the native patches, token-major.
  std::vector<float> position;
  /// RoPE ids, length n_patches + 1. Index 0 is the class token at (0, 0);
  /// patches are 1-indexed in raster order (x fastest).
  std::vector<std::int32_t> pos_w;
  std::vector<std::int32_t> pos_h;
};

struct Extent {
  int width = 0;
  int height = 0;
};

/// The size that an image is read in: its own, or, where that exceeds the token
/// cap, the largest of about the same shape that does not, a whole number of
/// merged patches each way.
[[nodiscard]] Extent ReadSize(int height, int width, const Config& cfg);

/// Every new pixel is the mean of the area that it covers in the image.
[[nodiscard]] std::vector<std::uint8_t> Shrink(const std::uint8_t* rgb,
                                               int height, int width,
                                               const Extent& to);

/// Pad and normalize like mtmd's inkling2v preprocessor, then build the conv
/// columns and the resized position rows. `pos_table` is the learned grid,
/// [hidden, pos_grid * pos_grid], hidden fastest. An image over the token cap
/// is shrunk to its ReadSize first.
[[nodiscard]] Prepared Prepare(const std::uint8_t* rgb, int height, int width,
                               const Config& cfg, const float* pos_table);

/// Merged token count of the image in its ReadSize, 0 for an empty one.
[[nodiscard]] int TokensFor(int height, int width, const Config& cfg);

}  // namespace superroc::models::inkling2::vision

#endif
