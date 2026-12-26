#ifndef SUPERROC_MODELS_LING3_SNAPSHOT_SIZE_HPP_
#define SUPERROC_MODELS_LING3_SNAPSHOT_SIZE_HPP_

#include <cstddef>
#include <cstdint>

namespace superroc::models::ling3 {

/// What a saved session holds, without the numbers a loaded model needs.
struct SnapshotShape {
  std::size_t layers{0};        ///< Trunk layers; each has a fixed state slot.
  std::size_t mla_layers{0};    ///< Layers that add one latent row per token.
  std::size_t fixed_floats{0};  ///< Fixed state of one layer.
  std::size_t row_floats{0};    ///< Latent row of one layer and token.
};

/// Header of a saved device state. Every count is checked against the
/// restoring state, so one from another model, context or layout is refused.
struct SnapshotHeader {
  std::uint32_t magic;
  std::uint32_t version;
  std::int32_t pos;
  std::uint32_t max_ctx;
  std::uint64_t step_n;
  std::uint64_t conv_elems;
  std::uint64_t ssm_elems;
  std::uint64_t mla_layers;
  std::uint64_t kva;
};

/// Bytes of the device state of a session of `position` tokens.
[[nodiscard]] constexpr std::size_t StateSnapshotBytesAt(
    const SnapshotShape& s, std::uint32_t position) noexcept {
  return sizeof(SnapshotHeader) +
         (s.layers * s.fixed_floats +
          s.mla_layers * static_cast<std::size_t>(position) * s.row_floats) *
             sizeof(float);
}

/// Bytes of a saved session: the device state, the tokens, the logits of the
/// last row and a header.
[[nodiscard]] constexpr std::size_t SessionSnapshotBytesAt(
    std::size_t state_bytes, std::size_t vocab,
    std::uint32_t position) noexcept {
  return state_bytes +
         static_cast<std::size_t>(position) * sizeof(std::int32_t) +
         vocab * sizeof(float) + 64;
}

}  // namespace superroc::models::ling3

#endif  // SUPERROC_MODELS_LING3_SNAPSHOT_SIZE_HPP_
