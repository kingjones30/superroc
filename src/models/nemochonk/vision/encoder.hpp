#ifndef SUPERROC_MODELS_NEMOCHONK_VISION_ENCODER_HPP_
#define SUPERROC_MODELS_NEMOCHONK_VISION_ENCODER_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/models/nemochonk/vision/preprocess.hpp"

namespace superroc::models::nemochonk::vision {

/// The image tower: 30 pre-norm transformer blocks over 14-pixel patches
/// (width 2048, 16 heads, two-axis rotary positions, gated SiLU feed-forward),
/// a merge of every 2 x 2 patches and two linear layers to the language
/// model's width. Weights and results live on the GPU. All calls that touch
/// the GPU come from the one thread that also runs the language model.
class Encoder {
public:
  /// The rows of one picture on the GPU: grid.width values per row of cells,
  /// top to bottom, without break tokens.
  class Embedding {
  public:
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    [[nodiscard]] const float* data() const noexcept { return data_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  private:
    friend class Encoder;
    Embedding() = default;
    float* data_{nullptr};
    std::uint32_t rows_{0};
    std::uint32_t width_{0};
  };

  /// The tower at work on one picture.
  struct Run;

  /// Encoded pictures kept for reuse; a full-size one is 35.4 MiB.
  static constexpr std::size_t kStoreBytes = std::size_t{256} << 20;

  using Observer =
      std::function<void(std::string_view stage, std::span<const float>)>;
  using CancellationCheck = std::function<bool()>;

  /// Opens the projector GGUF and checks its metadata and every tensor.
  /// Throws std::invalid_argument when it is not this family's projector for
  /// a language model of width `output_width`.
  Encoder(const std::filesystem::path& path, std::uint32_t output_width,
          std::size_t store_bytes = kStoreBytes);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  /// SHA-256 of the projector file, 64 hex characters. Hashed once.
  [[nodiscard]] const std::string& identity() const;
  /// Copies the weights to the GPU. Repeated calls keep the first copy.
  void Upload();
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;

  /// The rows of `picture`, or null while they need more work. Each call works
  /// for about `slice` (one of the 30 blocks at least, 0.1 to 0.7 s for a page)
  /// and leaves the GPU idle, so other requests can run between two calls.
  /// `run` is the caller's claim on its picture: null at first, kept between
  /// the calls, dropped to give the picture up. While another picture is in
  /// the tower, a call moves that one on. Throws when this picture failed;
  /// a failure of another one is its own caller's.
  [[nodiscard]] std::shared_ptr<const Embedding> Advance(
      const Picture& picture, std::shared_ptr<Run>& run,
      std::chrono::milliseconds slice);
  /// The rows of a recent picture, or null.
  [[nodiscard]] std::shared_ptr<const Embedding> Find(const std::string& key);

  /// The rows of `image` in one go, from the store when they are still there.
  /// Throws on a GPU failure or when `is_cancelled` turns true. An observer
  /// always runs the tower and sees its stages.
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const PreparedImage& image, const CancellationCheck& is_cancelled = {},
      const Observer& observer = {});

  /// Pictures the tower has run on since it was opened.
  [[nodiscard]] std::uint64_t EncodedImages() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::nemochonk::vision

#endif  // SUPERROC_MODELS_NEMOCHONK_VISION_ENCODER_HPP_
