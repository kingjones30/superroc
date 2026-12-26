#ifndef SUPERROC_MODELS_RAON1_SNAPSHOT_SIZE_HPP_
#define SUPERROC_MODELS_RAON1_SNAPSHOT_SIZE_HPP_

#include <cstddef>
#include <cstdint>

#include "src/models/raon1/config.hpp"

namespace superroc::models::raon1 {

inline constexpr std::size_t kRaonSnapshotHeaderBytes = 64;

/// Bytes of a saved session of `position` tokens: the header, the tokens, the
/// logits of the last row, then per block the latent rows (attention blocks)
/// or the fixed recurrent state.
[[nodiscard]] inline std::size_t SnapshotBytesAt(
    const Config& c, std::uint32_t position) noexcept {
  const std::size_t kv_a = c.kv_lora_rank + c.rotary_dim;
  const std::size_t inner = c.KdaInnerSize();
  const std::size_t conv_f = 3 * (c.ssm_conv_kernel - 1) * inner;
  const std::size_t ssm_f = c.num_heads * c.kda_head_dim * c.kda_head_dim;
  std::size_t bytes =
      kRaonSnapshotHeaderBytes +
      static_cast<std::size_t>(position) * sizeof(std::int32_t) +
      static_cast<std::size_t>(c.vocab_size) * sizeof(float);
  for (std::uint32_t il = 0; il < c.block_count; ++il) {
    bytes += c.IsMla(il)
                 ? static_cast<std::size_t>(position) * kv_a * sizeof(float)
                 : (conv_f + ssm_f) * sizeof(float);
  }
  return bytes;
}

}  // namespace superroc::models::raon1

#endif  // SUPERROC_MODELS_RAON1_SNAPSHOT_SIZE_HPP_
