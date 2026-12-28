// Our 4-bit weights in the order in which the NPU's cores read them.
//
// A core takes a weight matrix in blocks of 32 rows x 256 columns, 4,736 bytes
// each, and turns the codes into numbers itself. The matrix stays at 4.6 bits
// per weight, in memory and on the way to the NPU.
//
//   scales   16-bit float [column group 8][row 32]          512 bytes
//   codes    4 bit [column tile 32][row tile 4][row 8][column 8]  4,096 bytes,
//            two per byte, the first in the lower half
//   unused   128 bytes
//
// What a code stands for depends on the step set in use: the sets' levels
// and code orders are listed in tools/npu/array4/README.md. Two blocks one
// below the other stand together: [row pair][column block][2].
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

namespace superroc::npu {

inline constexpr std::size_t kLevelBlockRows = 32;
inline constexpr std::size_t kLevelBlockColumns = 256;
inline constexpr std::size_t kLevelBlockBytes = 4736;

/// Whether weights of this type can go to the NPU as levels.
[[nodiscard]] bool HasLevelBlocks(core::GgmlType type) noexcept;

/// Bytes of a matrix of `rows` x `columns` weights; 0 unless rows are a
/// multiple of 64 and columns of 256.
[[nodiscard]] std::size_t LevelBlocksBytes(std::size_t rows,
                                           std::size_t columns) noexcept;

/// Writes the matrix whose row r begins at weights + r * row_bytes. False, with
/// nothing written, for a type or a shape that does not fit.
[[nodiscard]] bool PackLevelBlocks(core::GgmlType type,
                                   const std::uint8_t* weights,
                                   std::size_t row_bytes, std::size_t rows,
                                   std::size_t columns, std::uint8_t* out);

}  // namespace superroc::npu
