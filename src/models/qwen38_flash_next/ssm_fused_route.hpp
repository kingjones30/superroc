#pragma once

#include <cstddef>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::qwen38_flash_next {

/// Whether a wide prompt chunk runs the fused linear-attention projection:
/// qkv and gate in one activation pass with the convolution in the epilogue.
/// It takes the 2560-wide geometry (qkv 10240 rows of either 4-bit type,
/// the FAST one only while `fast_qkv_fused`, gate 6144 rows of the FAST
/// type) and, under `fused_2048`, the 2048-wide one (8192 and 4096 rows,
/// both of the two-scale type). Both need hidden at most `max_half_cols`:
/// the caller stages the input in the half buffer before the launch.
///
/// The fused kernel stores the raw qkv rows that the convolution, the rolling
/// history and the chunk's prompt-cache checkpoints read: the first and last
/// three rows of each 32-row tile, the chunk's last three rows and the three
/// rows before each checkpoint boundary (Fp4SsmF16Gemm's checkpoint
/// arguments), so a capturing chunk takes it too.
[[nodiscard]] inline bool SsmFusedProjectionApplies(
    core::GgmlType qkv_type, core::GgmlType gate_type, std::size_t qkv_rows,
    std::size_t gate_rows, std::size_t hidden, std::size_t max_half_cols,
    bool fast_qkv_fused, bool fused_2048) noexcept {
  using T = core::GgmlType;
  const bool wide_2560 =
      (qkv_type == T::kQ4_0_ROCMFP4 ||
       (qkv_type == T::kQ4_0_ROCMFP4_FAST && fast_qkv_fused)) &&
      gate_type == T::kQ4_0_ROCMFP4_FAST && qkv_rows == 10240 &&
      gate_rows == 6144 && hidden <= max_half_cols;
  const bool wide_2048 =
      fused_2048 && hidden <= max_half_cols && qkv_type == T::kQ4_0_ROCMFP4 &&
      gate_type == T::kQ4_0_ROCMFP4 && qkv_rows == 8192 && gate_rows == 4096;
  return wide_2560 || wide_2048;
}

}  // namespace superroc::models::qwen38_flash_next
