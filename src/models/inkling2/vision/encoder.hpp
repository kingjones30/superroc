#ifndef SUPERROC_MODELS_INKLING2_VISION_ENCODER_HPP_
#define SUPERROC_MODELS_INKLING2_VISION_ENCODER_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/core/image.hpp"

namespace superroc::models::inkling2::vision {

/// Inkling 2 vision tower (projector type inkling2v). One image in, one row
/// of language-model embeddings per merged patch. Weights stay on the GPU.
class Encoder {
public:
  struct Output {
    int n_tokens = 0;
    int width = 0;
    /// Token-major, `width` floats per merged patch, raster order.
    std::vector<float> data;
  };

  static std::unique_ptr<Encoder> Open(const std::filesystem::path& path,
                                       std::string* error);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  [[nodiscard]] int OutputWidth() const;
  /// Merged-patch count the tower emits for an RGB image of this size.
  [[nodiscard]] int TokensFor(int height, int width) const;
  [[nodiscard]] Output Encode(const core::Image& image, std::string* error);

private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::inkling2::vision

#endif
