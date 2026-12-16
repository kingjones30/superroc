#pragma once

#include <array>
#include <cstdint>

namespace superroc::models::qwen38_flash_next::rocm {

// The mapped kernel uses tile bits [0:9] for the expert, [10:15] for
// the channel group and [16:30] for the 128- or 64-token tile index.
// Emit exactly the same block set, changing only traversal order.
// PRE: 256 experts, widths 64, 128 or 256, 8 or 16 channel groups.
inline unsigned Q4Map67(std::int32_t* output, const std::uint32_t* counts,
                        unsigned tile_rows, unsigned channels, bool balance) {
  unsigned written = 0;
  const auto emit = [&](unsigned expert, unsigned tiles) {
    // Keep the same weights together across up to four token tiles.
    // Bound each run to avoid losing reuse of the token activations
    // shared by adjacent channel groups for unusually hot experts.
    for (unsigned j = 0; j < tiles; j += 4) {
      const unsigned stop = tiles < j + 4 ? tiles : j + 4;
      for (unsigned r = 0; r < channels; ++r) {
        const unsigned code = expert | (r << 10);
        for (unsigned t = j; t < stop; ++t)
          output[written++] = static_cast<std::int32_t>(code | (t << 16));
      }
    }
  };
  if (!balance) {
    for (unsigned e = 0; e < 256; ++e)
      emit(e, (counts[e] + tile_rows - 1) / tile_rows);
    return written;
  }

  // Bucket by average live 16-token fragments per tile. The previous
  // full/partial classifier cannot tell a 16-row tail from a 112-row one.
  // Reverse insertion keeps expert IDs ascending inside each class.
  constexpr unsigned none = 256;
  std::array<unsigned, 17> first;  // up to 256 rows
  first.fill(none);
  std::array<unsigned, 256> next;
  unsigned tile_count = 0, fragment_count = 0;
  for (unsigned e = 256; e-- != 0;) {
    if (!counts[e])
      continue;
    const unsigned tiles = (counts[e] + tile_rows - 1) / tile_rows;
    const unsigned fragments = (counts[e] + 15) / 16;
    const unsigned bin = (fragments + tiles - 1) / tiles;
    next[e] = first[bin];
    first[bin] = e;
    tile_count += tiles;
    fragment_count += fragments;
  }

  // Hold back up to 128 workgroups of the shortest available
  // single-tile experts. Let long work overlap with this final cohort.
  // Do not split a repeated-weight group to meet a drain quota.
  unsigned lo = 1, hi = tile_rows / 16;
  std::array<unsigned, 16> drain{};
  unsigned reserved = 0;
  while (tile_count && reserved * channels < 128) {
    while (first[lo] == none)
      ++lo;
    const unsigned e = first[lo];
    if (counts[e] > tile_rows)
      break;
    first[lo] = next[e];
    drain[reserved++] = e;
    --tile_count;
    fragment_count -= (counts[e] + 15) / 16;
  }

  // Track mean work on the remaining grid using only integer arithmetic.
  unsigned left = tile_count;
  std::int64_t excess = 0;
  while (left != 0) {
    while (first[lo] == none)
      ++lo;
    while (first[hi] == none)
      --hi;
    const unsigned bin = excess > 0 ? lo : hi;
    const unsigned e = first[bin];
    first[bin] = next[e];
    const unsigned tiles = (counts[e] + tile_rows - 1) / tile_rows;
    const unsigned fragments = (counts[e] + 15) / 16;
    emit(e, tiles);
    left -= tiles;
    excess += std::int64_t{fragments} * tile_count -
              std::int64_t{tiles} * fragment_count;
  }
  while (reserved)
    emit(drain[--reserved], 1);
  return written;
}

// Keep the complete map representation, including eight or sixteen
// entries per expert tile. Only single-tile experts move to the suffix.
// Full runs retain the ROUTE67 ordering required by the PF97 decoder.
inline unsigned Q4Map98(std::int32_t* output, const std::uint32_t* counts,
                        bool pair, unsigned mode, unsigned& small) {
  const unsigned width = pair ? 128 : 64, channels = pair ? 8 : 16;
  const unsigned limit = pair && mode != 2 ? 64 : 32;
  std::uint32_t large[256];
  for (unsigned e = 0; e < 256; ++e)
    large[e] = counts[e] > limit ? counts[e] : 0u;
  const unsigned main = Q4Map67(output, large, width, channels, true);
  small = 0;
  for (unsigned e = 0; e < 256; ++e) {
    if (large[e] || !counts[e])
      continue;
    for (unsigned c = 0; c < channels; ++c)
      output[main + small++] = static_cast<std::int32_t>(e | (c << 10));
  }
  return main + small;
}

// First wide groups, then all tails small enough for one original tile.
// The high bits encode the local index in the width used by that launch.
// Mode 1 keeps small tails on the incumbent kernel. Mode 2 is a single
// uniform wide grid. Neither mode changes the number or order of live rows.
inline unsigned Q4Map81(std::int32_t* output, const std::uint32_t* counts,
                        bool pair, unsigned mode, bool balance,
                        unsigned& wide) {
  const unsigned small = pair ? 128u : 64u;
  const unsigned columns = pair ? 8u : 16u;
  const unsigned width = 2 * small;
  std::array<std::uint32_t, 256> large{}, tail{};
  for (unsigned e = 0; e < 256; ++e) {
    const auto left = counts[e] % width;
    tail[e] = mode == 1 && left <= small ? left : 0U;
    large[e] = counts[e] - tail[e];
  }
  wide = Q4Map67(output, large.data(), width, columns, balance);
  if (mode == 2)
    return wide;
  auto* last = output + wide;
  const unsigned n = Q4Map67(last, tail.data(), small, columns, balance);
  for (unsigned i = 0; i < n; ++i) {
    const unsigned expert = last[i] & 1023;
    last[i] |= static_cast<std::int32_t>((large[expert] / small) << 16);
  }
  return wide + n;
}

}  // namespace superroc::models::qwen38_flash_next::rocm
