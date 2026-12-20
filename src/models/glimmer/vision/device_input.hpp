#ifndef SUPERROC_MODELS_GLIMMER_VISION_DEVICE_INPUT_HPP_
#define SUPERROC_MODELS_GLIMMER_VISION_DEVICE_INPUT_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "src/models/glimmer/vision/encoder.hpp"
#include "src/models/glimmer/vision/prompt.hpp"

namespace superroc::models::glimmer::vision {

/// Per-session Glimmer image inputs. Encodes lazily on first use from the
/// prompt's host arrays and replaces the placeholder token embeddings in the
/// prefill chunk that contains them (plain linear positions, as the reference
/// server places this projector's tokens).
class DeviceInput {
public:
  DeviceInput() = default;
  ~DeviceInput() = default;
  DeviceInput(const DeviceInput&) = delete;
  DeviceInput& operator=(const DeviceInput&) = delete;
  void Configure(std::shared_ptr<const Prompt> prompt,
                 std::shared_ptr<Encoder> encoder);
  void SetCancellationCheck(Encoder::CancellationCheck check) {
    is_cancelled_ = std::move(check);
  }
  /// True when a placeholder of this chunk belongs to an image, i.e. the chunk
  /// must take the general prefill path rather than the single-token decode.
  [[nodiscard]] bool Overlaps(std::uint32_t position,
                              std::uint32_t count) const;
  void Inject(float* hidden, std::uint32_t position, std::uint32_t count,
              std::uint32_t width, std::uint32_t hc, hipStream_t stream);
  [[nodiscard]] std::size_t Bytes() const noexcept;
  [[nodiscard]] bool Empty() const noexcept {
    return prompt_ == nullptr || prompt_->images.empty();
  }

private:
  std::shared_ptr<const Prompt> prompt_;
  std::shared_ptr<Encoder> encoder_;
  std::vector<std::shared_ptr<const Encoder::Embedding>> embeddings_;
  Encoder::CancellationCheck is_cancelled_;
};

}  // namespace superroc::models::glimmer::vision

#endif  // SUPERROC_MODELS_GLIMMER_VISION_DEVICE_INPUT_HPP_
