// The instruction stream of one matrix product on the NPU with our 4-bit
// weights (level_blocks.hpp): result = input x weights, or both halves of a
// gated layer at once, silu(gate) x up.
//
// Adapted from host/seq_gen.hpp and npu_utils of AMD's open NPU kernels (MIT,
// Copyright (c) 2026 Advanced Micro Devices, Inc.; see THIRD_PARTY_NOTICES.md).
//
// The array works in rounds of 512 rows and 1,024 rows of the weight matrix.
// Buffers of a run: 0 the input, 1 the weights, 2 the result.
//   input    tiles of 8 rows x 8 columns, 72 bytes: per row one exponent and
//            eight 8-bit values; [rows / 8][columns / 8] of them, or the joined
//            result of another run
//   result   16-bit float, row by row; or joined, see JoinedTileOffset
//   weights  PackLevelBlocks; for a joined run 512 rows of up, the same 512
//            rows of gate, and so on
#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace superroc::npu {

struct LevelRun {
  std::size_t rows = 0;     // Tokens, a multiple of 512.
  std::size_t columns = 0;  // Input width, a multiple of 256.
  // Outputs, a multiple of 512 from 1,024 on; or, joined, the rows of up and
  // gate together, a multiple of 1,024.
  std::size_t weight_rows = 0;
  bool join = false;          // silu(gate) x up, half as many outputs.
  bool joined_input = false;  // The input is the result of a joined run.
  // The part of the input width this run takes, in steps of 256 columns; 0 =
  // all of it. At most 63 steps fit into one run; the results of two runs add
  // up.
  std::size_t first_step = 0;
  std::size_t steps = 0;
  // Values from row to row of the result, 0 = close together. Joined: the width
  // of the layout, a multiple of 512, when it is wider than this result.
  std::size_t result_pitch = 0;
  std::size_t weight_offset = 0;  // Bytes.

  friend auto operator<=>(const LevelRun&, const LevelRun&) = default;
};

/// The stream, or nothing for a run that the array cannot do.
[[nodiscard]] std::vector<std::uint32_t> LevelStream(const LevelRun& run);

/// A joined result: 128 KiB for every 128 rows x 256 channels.
inline constexpr std::size_t kJoinedRegionBytes = 128 * 1024;

/// Bytes of a joined result of `rows` x `channels` values.
[[nodiscard]] constexpr std::size_t JoinedBytes(std::size_t rows,
                                                std::size_t channels) {
  return rows / 128 * (channels / 256) * kJoinedRegionBytes;
}

/// Where the tile of rows 8 * row8 .. and channels 8 * column8 .. stands in it.
[[nodiscard]] constexpr std::size_t JoinedTileOffset(std::size_t row8,
                                                     std::size_t column8,
                                                     std::size_t channels) {
  const std::size_t region = row8 / 16 * (channels / 256) + column8 / 32;
  return region * kJoinedRegionBytes + column8 % 32 / 8 * 32768 +
         row8 % 16 * 2048 + column8 % 8 * 72;
}

}  // namespace superroc::npu
