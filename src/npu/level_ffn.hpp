// The part of a gated feed-forward block that the NPU computes with our 4-bit
// weights: the first `channels` hidden channels, from the block's input to
// their share of its output.
//
//   hidden = silu(gate x) * up x     run 1
//   result = down hidden             run 2, reads what run 1 wrote
//
// The GPU computes the other channels; the two shares add up to the output.
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/npu/level_stream.hpp"

namespace superroc::npu {

struct LevelFfn {
  std::size_t width = 0;     // Of the block's input and output.
  std::size_t channels = 0;  // A multiple of 512.

  // Whether the array takes blocks of this shape.
  [[nodiscard]] bool Valid() const;

  // Buffers for `rows` rows, a multiple of 512, and the weights of one layer.
  [[nodiscard]] std::size_t InputBytes(std::size_t rows) const;
  [[nodiscard]] std::size_t HiddenBytes(std::size_t rows) const;
  [[nodiscard]] std::size_t ResultBytes(std::size_t rows) const;
  [[nodiscard]] std::size_t WeightBytes() const;

  // The two runs for the first `used` of the channels, a multiple of 512.
  [[nodiscard]] LevelRun Gated(std::size_t rows, std::size_t used) const;
  [[nodiscard]] LevelRun Down(std::size_t rows, std::size_t used) const;
};

// The matrices as the model file has them. Rows of gate and up are hidden
// channels of `width` values; rows of down are outputs of `hidden` values, the
// block's whole number of hidden channels.
struct LevelFfnWeights {
  core::GgmlType type{};
  const void* up = nullptr;
  const void* gate = nullptr;
  const void* down = nullptr;
  std::size_t hidden = 0;
};

// Writes WeightBytes() bytes, on up to WeightPrepThreads() threads. False for a
// type or a shape that the array does not take.
bool PackLevelFfn(const LevelFfn& ffn, const LevelFfnWeights& weights,
                  std::uint8_t* out);

}  // namespace superroc::npu
