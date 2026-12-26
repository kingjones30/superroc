#include "src/models/nemochonk/vision/preprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>

#include "src/core/crypto/sha256.hpp"

namespace superroc::models::nemochonk::vision {
namespace {

std::string ImageKey(const std::vector<std::uint8_t>& encoded,
                     std::uint32_t longest_edge) {
  return crypto::Sha256Hex(encoded) + ":" + std::to_string(longest_edge);
}

/// The four source pixels and weights of every destination pixel.
struct Taps {
  std::array<std::uint32_t, 4> index{};
  std::array<float, 4> weight{};
};

std::vector<Taps> CubicTaps(std::uint32_t source, std::uint32_t destination) {
  const double scale =
      1.0 / (static_cast<double>(destination) / static_cast<double>(source));
  std::vector<Taps> taps(destination);
  for (std::uint32_t i = 0; i < destination; ++i) {
    // The position in 64 bits, only the fraction in 32: on wide pictures the
    // other order moves the weights by more than all the arithmetic after it.
    const double centre = (i + 0.5) * scale - 0.5;
    const double first = std::floor(centre);
    const auto x = static_cast<float>(centre - first);
    constexpr float a = -0.75F;
    auto& w = taps[i].weight;
    w[0] = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a;
    w[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
    w[2] = ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.0F - w[0] - w[1] - w[2];
    for (int tap = 0; tap < 4; ++tap) {
      const auto at = static_cast<std::int64_t>(first) + tap - 1;
      taps[i].index[tap] = static_cast<std::uint32_t>(
          std::clamp<std::int64_t>(at, 0, std::int64_t{source} - 1));
    }
  }
  return taps;
}

}  // namespace

Grid ImageGrid(std::uint32_t width, std::uint32_t height,
               std::uint32_t longest_edge) {
  if (width == 0 || height == 0 || longest_edge == 0)
    throw std::invalid_argument("image has no pixels");
  double w = width;
  double h = height;
  const double ratio = std::max(h / longest_edge, w / longest_edge);
  if (ratio > 1.0) {
    // nearbyint rounds ties to even, like the reference's round().
    w = std::max(std::nearbyint(w / ratio), 1.0);
    h = std::max(std::nearbyint(h / ratio), 1.0);
  }
  return {(static_cast<std::uint32_t>(w) - 1) / kCellSize + 1,
          (static_cast<std::uint32_t>(h) - 1) / kCellSize + 1};
}

std::vector<float> ResizeCubic(const core::Image& image, std::uint32_t width,
                               std::uint32_t height) {
  if (image.width == 0 || image.height == 0 || width == 0 || height == 0 ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3)
    throw std::invalid_argument("image has no pixels");
  const auto columns = CubicTaps(image.width, width);
  const auto rows = CubicTaps(image.height, height);
  const std::size_t row_values = std::size_t{width} * 3;
  std::vector<float> output(row_values * height);
  // The four source rows of a destination row are consecutive, so a ring of
  // four resized rows is all the scratch even a very tall picture needs.
  std::vector<float> ring(row_values * 4);
  std::array<std::int64_t, 4> held{-1, -1, -1, -1};
  const auto resized_row = [&](std::uint32_t row) {
    float* out = ring.data() + (row % 4) * row_values;
    if (held[row % 4] == row)
      return static_cast<const float*>(out);
    const std::uint8_t* in =
        image.pixels.data() + std::size_t{row} * image.width * 3;
    for (std::uint32_t x = 0; x < width; ++x) {
      const Taps& tap = columns[x];
      for (std::uint32_t c = 0; c < 3; ++c) {
        out[x * 3 + c] =
            static_cast<float>(in[tap.index[0] * 3 + c]) * tap.weight[0] +
            static_cast<float>(in[tap.index[1] * 3 + c]) * tap.weight[1] +
            static_cast<float>(in[tap.index[2] * 3 + c]) * tap.weight[2] +
            static_cast<float>(in[tap.index[3] * 3 + c]) * tap.weight[3];
      }
    }
    held[row % 4] = row;
    return static_cast<const float*>(out);
  };
  for (std::uint32_t y = 0; y < height; ++y) {
    const Taps& tap = rows[y];
    const float* r0 = resized_row(tap.index[0]);
    const float* r1 = resized_row(tap.index[1]);
    const float* r2 = resized_row(tap.index[2]);
    const float* r3 = resized_row(tap.index[3]);
    float* out = output.data() + y * row_values;
    for (std::size_t i = 0; i < row_values; ++i) {
      out[i] = r0[i] * tap.weight[0] + r1[i] * tap.weight[1] +
               r2[i] * tap.weight[2] + r3[i] * tap.weight[3];
    }
  }
  return output;
}

Grid PictureGrid(const std::vector<std::uint8_t>& file,
                 std::uint32_t longest_edge) {
  const core::ImageSize size = core::ReadImageSize(file);
  return ImageGrid(size.width, size.height, longest_edge);
}

Picture ReadPicture(std::shared_ptr<const std::vector<std::uint8_t>> file,
                    std::uint32_t longest_edge) {
  if (file == nullptr)
    throw std::invalid_argument("image input has no data");
  Picture picture;
  picture.grid = PictureGrid(*file, longest_edge);
  picture.longest_edge = longest_edge;
  picture.key = ImageKey(*file, longest_edge);
  picture.file = std::move(file);
  return picture;
}

PreparedImage PrepareImage(const Picture& picture) {
  const core::Image image =
      core::DecodeImage(*picture.file, core::AlphaMode::kWhite);
  const Grid grid = ImageGrid(image.width, image.height, picture.longest_edge);
  // The prompt already has the header's grid.
  if (grid != picture.grid)
    throw std::invalid_argument(
        "the image data has another size than its header");
  return {grid,
          ResizeCubic(image, grid.width * kCellSize, grid.height * kCellSize),
          picture.key};
}

}  // namespace superroc::models::nemochonk::vision
