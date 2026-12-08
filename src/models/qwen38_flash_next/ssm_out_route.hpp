#pragma once

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::qwen38_flash_next {

/// Whether the prompt pass feeds the linear-attention output projection from
/// tiled 8-bit activations. Q8_0 weights always do. 4-bit weights do only
/// in the single-scale type, on the half-precision prefill route, with a
/// column count that is a whole number of 32-column blocks and fits the
/// tile buffer: that is what the int8 kernel accepts. Everything else reads
/// the float output of the state epilogue, which is then written.
[[nodiscard]] inline bool SsmOutTakesTiledQ8(core::GgmlType type,
                                             std::size_t cols,
                                             std::size_t max_q8_cols,
                                             bool fp4_half_prefill) noexcept {
  if (type == core::GgmlType::kQ8_0) {
    return true;
  }
  return type == core::GgmlType::kQ4_0_ROCMFP4_FAST && fp4_half_prefill &&
         cols != 0 && cols % 32 == 0 && cols <= max_q8_cols;
}

}  // namespace superroc::models::qwen38_flash_next
