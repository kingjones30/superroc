#ifndef SUPERROC_NPU_WEIGHT_ROWS_HPP_
#define SUPERROC_NPU_WEIGHT_ROWS_HPP_

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

namespace superroc::npu {

// The types that DequantizeWeightRow reads.
bool IsStageableWeightType(::superroc::core::GgmlType type) noexcept;

// Bytes of `k` values of the type `type_id` (the number in the file). 0 when
// the type cannot be read or `k` is not a whole number of its blocks.
std::size_t WeightRowBytes(int type_id, std::size_t k);

// `k` values as floats. False, and nothing written, for a type that cannot be
// read.
bool DequantizeWeightRow(int type_id, const void* src, float* dst,
                         std::size_t k);

float HalfBitsToFloat(std::uint16_t bits) noexcept;

}  // namespace superroc::npu

#endif  // SUPERROC_NPU_WEIGHT_ROWS_HPP_
