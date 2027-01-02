#ifndef SUPERROC_CORE_QUANT_PACKED16_HPP_
#define SUPERROC_CORE_QUANT_PACKED16_HPP_

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

namespace superroc::quant {

[[nodiscard]] bool Packed16Takes(core::GgmlType type) noexcept;

// Rows contain complete source blocks. Q2_0 permits multiples of 64,
// all other accepted types require multiples of 256. The last tile is
// zero padded. Keep the original type with the packed tensor.
[[nodiscard]] std::size_t Packed16RowBytes(std::size_t n) noexcept;

// Use separate buffers. Unsupported types and incomplete blocks leave
// the destination untouched.
void Packed16FromRow(core::GgmlType type, const void* src, std::uint8_t* dst,
                     std::size_t n);
void Packed16ToFloat(core::GgmlType type, const std::uint8_t* src, float* dst,
                     std::size_t n);

}  // namespace superroc::quant

#endif  // SUPERROC_CORE_QUANT_PACKED16_HPP_
