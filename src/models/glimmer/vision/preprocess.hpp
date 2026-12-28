#ifndef SUPERROC_MODELS_GLIMMER_VISION_PREPROCESS_HPP_
#define SUPERROC_MODELS_GLIMMER_VISION_PREPROCESS_HPP_

#include <cstdint>
#include <vector>

#include "src/core/image.hpp"

namespace superroc::models::glimmer::vision {

/// Host-side graph inputs of one Muse-Glimmer image, built exactly as the
/// reference preprocessor's set_input does for this projector: an
/// aspect-preserving patch grid (28-pixel aspect cells of 2x2 patches),
/// PIL-style bicubic resize, planar normalised RGB, and the sparse-window
/// permutation / position / mask arrays for that grid.
struct PreparedImage {
  std::uint32_t width{0};     ///< resized pixels, a multiple of 28
  std::uint32_t height{0};    ///< resized pixels, a multiple of 28
  std::uint32_t grid_w{0};    ///< width / 14: patches across
  std::uint32_t grid_h{0};    ///< height / 14: patches down
  std::vector<float> pixels;  ///< [3][height][width], planar, normalised
  std::vector<std::int32_t> sp_perm;
  std::vector<std::int32_t> inv_perm;
  std::vector<std::int32_t> ds_perm;
  std::vector<std::int32_t> pos_w;
  std::vector<std::int32_t> pos_h;
  /// Patches of each window, in the order of sp_perm.
  std::vector<std::uint32_t> windows;
  /// CPU decode + resize + normalise wall time in milliseconds. Zero unless
  /// SUPERROC_GLIMMER_VISION_TIMING=1 filled it while preparing the image.
  double preprocess_ms{0};

  /// Vision tokens before the 2x2 merge: grid_w * grid_h.
  [[nodiscard]] std::uint32_t tokens() const noexcept {
    return grid_w * grid_h;
  }
  /// Language tokens after the merge: (grid_w / 2) * (grid_h / 2).
  [[nodiscard]] std::uint32_t output_tokens() const noexcept {
    return (grid_w / 2) * (grid_h / 2);
  }
};

/// Throws std::invalid_argument when the image, its aspect-ratio grid, or the
/// projector's 4096-token cap cannot form the graph's 2x2 merge.
[[nodiscard]] PreparedImage PreprocessImage(const core::Image& image);

/// output_tokens() of the prepared image, from its size alone.
[[nodiscard]] std::uint32_t OutputTokens(core::ImageSize size);

/// Which patches see each other: [tokens][tokens], zero inside a window and
/// minus infinity elsewhere. Up to a gigabyte, so nobody keeps it: build it
/// for the run of the encoder.
[[nodiscard]] std::vector<float> WindowMask(const PreparedImage& image);

}  // namespace superroc::models::glimmer::vision

#endif  // SUPERROC_MODELS_GLIMMER_VISION_PREPROCESS_HPP_
