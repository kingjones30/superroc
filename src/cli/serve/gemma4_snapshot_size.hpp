#ifndef SUPERROC_SERVER_GEMMA4_SNAPSHOT_SIZE_HPP_
#define SUPERROC_SERVER_GEMMA4_SNAPSHOT_SIZE_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/gemma4/config.hpp"

namespace superroc::server {

/// The engine's snapshot size at position P (the engine keeps the same
/// formula beside its SaveSnapshot in gemma4_engine.cpp): header, then per
/// full block the V-hat rows 0..P-1, then per sliding block the K and V rows
/// of positions max(0, P - window + 1) floored to 16 .. P - 1, F16 as stored.
[[nodiscard]] inline std::size_t Gemma4SnapshotBytes(
    const models::gemma4::Config& c, std::uint32_t p) {
  // SnapshotHeader is six uint32 words (magic, layout version, position,
  // ring rows, window, block count), then one pattern byte and two uint32
  // words per block.
  const std::size_t header = sizeof(std::uint32_t) * 6 +
                             (1 + 2 * sizeof(std::uint32_t)) * c.block_count;
  const std::uint32_t raw =
      p + 1 > c.sliding_window ? p + 1 - c.sliding_window : 0;
  const std::uint32_t first = raw & ~std::uint32_t{15};
  std::size_t bytes = header;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    const std::size_t row = 2ULL * c.HeadCountKv(b) * c.HeadDim(b);
    bytes += c.IsFull(b) ? row * p : 2 * row * (p - first);
  }
  return bytes;
}

/// The V-hat planes of the full blocks inside a payload that holds the engine
/// snapshot at position P from byte `offset` on. They stand last, behind the
/// rings, one behind the other in block order, positions 0..P-1 each.
[[nodiscard]] inline std::vector<TextModelRunner::SnapshotRows>
Gemma4FullBlockRows(const models::gemma4::Config& c, std::uint32_t p,
                    std::size_t offset) {
  std::vector<TextModelRunner::SnapshotRows> planes;
  std::size_t bytes = 0;
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (!c.IsFull(b))
      continue;
    planes.push_back(
        {.offset = bytes, .bytes = 2ULL * c.HeadCountKv(b) * c.HeadDim(b) * p});
    bytes += planes.back().bytes;
  }
  for (auto& plane : planes)
    plane.offset += offset + Gemma4SnapshotBytes(c, p) - bytes;
  return planes;
}

/// Bytes of a saved conversation of `tokens` tokens: the state above and the
/// logits of its last row.
[[nodiscard]] inline std::size_t Gemma4SavedConversationBytes(
    const models::gemma4::Config& c, std::uint32_t tokens) {
  return Gemma4SnapshotBytes(c, tokens) +
         static_cast<std::size_t>(c.vocab_size) * sizeof(float);
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GEMMA4_SNAPSHOT_SIZE_HPP_
