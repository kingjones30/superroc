#ifndef SUPERROC_MODELS_NEMOCHONK_VISION_PREPROCESS_HPP_
#define SUPERROC_MODELS_NEMOCHONK_VISION_PREPROCESS_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/core/image.hpp"

namespace superroc::models::nemochonk::vision {

inline constexpr std::uint32_t kPatchSize = 14;
inline constexpr std::uint32_t kMergeSize = 2;
/// Image pixels behind one prompt position, per axis.
inline constexpr std::uint32_t kCellSize = kPatchSize * kMergeSize;
/// The longest edge at full detail (the default) and at low detail.
inline constexpr std::uint32_t kFullEdge = 1540;
inline constexpr std::uint32_t kLowEdge = 560;
/// Channel mean and standard deviation of the tower's input.
inline constexpr float kImageMean[3] = {0.48145466F, 0.4578275F, 0.40821073F};
inline constexpr float kImageStd[3] = {0.26862954F, 0.26130258F, 0.27577711F};

/// Prompt cells of one picture: `width` cells per row, `height` rows.
struct Grid {
  std::uint32_t width{0};
  std::uint32_t height{0};
  /// Rows the tower returns.
  [[nodiscard]] std::uint32_t Rows() const noexcept { return width * height; }
  /// Prompt positions: every row of cells ends with a break or end token.
  [[nodiscard]] std::uint32_t PromptTokens() const noexcept {
    return (width + 1) * height;
  }
  bool operator==(const Grid&) const = default;
};

/// The published size rule: a picture whose longest edge is over
/// `longest_edge` is scaled down to it (edges round to nearest, ties to
/// even), and each edge then grows to a whole number of 28-pixel cells.
[[nodiscard]] Grid ImageGrid(std::uint32_t width, std::uint32_t height,
                             std::uint32_t longest_edge = kFullEdge);

/// One picture of a request, not decoded yet: what the prompt needs from it is
/// in its header. The file stays compressed until the tower takes it.
struct Picture {
  Grid grid;
  std::uint32_t longest_edge{kFullEdge};
  /// SHA-256 of the file, then the longest edge it is prepared for: the same
  /// key always means the same pixels.
  std::string key;
  std::shared_ptr<const std::vector<std::uint8_t>> file;
};

/// One decoded and resized picture.
struct PreparedImage {
  Grid grid;
  /// [28 * height][28 * width][3] RGB on the 0..255 scale. The cubic resize
  /// overshoots at edges and the reference keeps those values, so they are
  /// neither rounded nor clamped here.
  std::vector<float> pixels;
  std::string key;  ///< Picture::key
};

/// Cubic convolution (a = -0.75) over four pixels per axis, half-pixel
/// centres, edge pixels repeated, no smoothing when it shrinks. 32-bit
/// arithmetic, columns first and then rows, as the reference computes it.
[[nodiscard]] std::vector<float> ResizeCubic(const core::Image& image,
                                             std::uint32_t width,
                                             std::uint32_t height);

/// The grid of a PNG, JPEG or WebP file from its header. Nothing is decoded.
/// Throws std::invalid_argument for a file that is not a usable picture.
[[nodiscard]] Grid PictureGrid(const std::vector<std::uint8_t>& file,
                               std::uint32_t longest_edge);

/// PictureGrid and the key; keeps the file.
[[nodiscard]] Picture ReadPicture(
    std::shared_ptr<const std::vector<std::uint8_t>> file,
    std::uint32_t longest_edge);

/// Decodes the file (transparency over white), then resizes: up to 28.5 MB of
/// pixels. Throws std::invalid_argument for damaged data.
[[nodiscard]] PreparedImage PrepareImage(const Picture& picture);

}  // namespace superroc::models::nemochonk::vision

#endif  // SUPERROC_MODELS_NEMOCHONK_VISION_PREPROCESS_HPP_
