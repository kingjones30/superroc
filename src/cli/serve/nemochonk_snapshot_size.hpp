#ifndef SUPERROC_SERVER_NEMOCHONK_SNAPSHOT_SIZE_HPP_
#define SUPERROC_SERVER_NEMOCHONK_SNAPSHOT_SIZE_HPP_

#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk/config.hpp"

namespace superroc::server {

/// Header of a saved NemoChonk conversation; the engine's session image has
/// one of the same size.
inline constexpr std::size_t kNemochonkPersistentSnapshotHeaderBytes = 64;

/// Bytes a saved conversation of `position` tokens takes: the two headers, the
/// frontier logits and the session image. Counts the rows of the trailing
/// prediction block, which a session fills only while it drafts.
[[nodiscard]] inline std::size_t NemochonkSnapshotEstimate(
    const models::nemochonk::NemoChonkConfig& c, std::uint64_t position,
    std::uint64_t vocab) {
  std::uint64_t bytes = 2 * kNemochonkPersistentSnapshotHeaderBytes;
  bytes += vocab * sizeof(float);
  bytes += static_cast<std::uint64_t>(c.hyper_connection_count) *
           c.hidden_size * sizeof(float);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsGdp(b)) {
      const std::uint64_t heads = c.ssm_group_count;
      const std::uint64_t key_dim = c.ssm_state_size;
      const std::uint64_t value_dim = heads == 0 ? 0 : c.ssm_inner_size / heads;
      const std::uint64_t q_width = heads * key_dim;
      const std::uint64_t channels = 4 * q_width + 3 * c.ssm_inner_size;
      bytes += (static_cast<std::uint64_t>(c.ssm_conv_kernel) - 1) * channels *
               sizeof(float);
      bytes += heads * value_dim * key_dim * sizeof(float);
    } else {
      bytes += position *
               (static_cast<std::uint64_t>(c.key_length) + c.value_length +
                c.indexer_key_length) *
               sizeof(std::uint16_t);
    }
  }
  return static_cast<std::size_t>(bytes);
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_NEMOCHONK_SNAPSHOT_SIZE_HPP_
