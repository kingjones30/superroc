#ifndef SUPERROC_MODELS_NEMOCHONK_VISION_DEVICE_INPUT_HPP_
#define SUPERROC_MODELS_NEMOCHONK_VISION_DEVICE_INPUT_HPP_

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/nemochonk/vision/prompt.hpp"

namespace superroc::models::nemochonk::vision {

/// The pictures of one session's prompt. A picture is decoded and goes through
/// the tower when the prompt reaches it, so a prompt continued from the cache
/// never encodes the pictures it already holds, and one picture at a time has
/// its pixels in memory. The rows stay here until the prompt is past them:
/// what other prompts read does not push them out.
class DeviceInput {
public:
  /// A null or picture-free prompt clears the input.
  void Configure(std::shared_ptr<const Prompt> prompt,
                 std::shared_ptr<Encoder> encoder);
  void SetCancellationCheck(Encoder::CancellationCheck check) {
    is_cancelled_ = std::move(check);
  }
  /// Works for about `slice` on the next picture at or after `position`. True
  /// when it did: the caller comes back before it runs the prompt pass, and
  /// other requests can have their turn first.
  [[nodiscard]] bool Prepare(std::uint32_t position,
                             std::chrono::milliseconds slice);
  /// PassTokens of the prompt's pictures.
  [[nodiscard]] std::size_t PassTokens(std::size_t offset,
                                       std::size_t tokens) const {
    return prompt_ == nullptr ? tokens
                              : vision::PassTokens(*prompt_, offset, tokens);
  }
  /// Overwrites the embedding rows of the picture cells among the positions
  /// [position, position + count). `hidden` holds `copies` equal rows of
  /// `width` values per position. Break and end tokens keep their embedding.
  /// A picture that Prepare has not finished is encoded here in one go.
  void Inject(float* hidden, std::uint32_t position, std::uint32_t count,
              std::uint32_t width, std::uint32_t copies, hipStream_t stream);

private:
  /// Lets go of the rows of pictures that end at or before `position`.
  void Release(std::uint32_t position);

  std::shared_ptr<const Prompt> prompt_;
  std::shared_ptr<Encoder> encoder_;
  std::vector<std::shared_ptr<const Encoder::Embedding>> rows_;  ///< per image
  std::shared_ptr<Encoder::Run> run_;
  Encoder::CancellationCheck is_cancelled_;
};

}  // namespace superroc::models::nemochonk::vision

#endif  // SUPERROC_MODELS_NEMOCHONK_VISION_DEVICE_INPUT_HPP_
