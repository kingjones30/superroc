#pragma once
// Sparse prompt attention that keeps each row in one wave
// (attention_rows.hip.cpp).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::qwen38_flash_next::rocm {

/// Whether the kernel has the head layout and four rows that each select at
/// most `row_blocks` blocks fit its list (0 = unknown, does not fit).
[[nodiscard]] bool SparseRowsAttentionFits(std::uint32_t heads,
                                           std::uint32_t kv_heads,
                                           std::uint32_t row_blocks);

/// WmmaCausalAttention with a mask: same arguments, same bits. `first_group`
/// counts groups of four queries to leave out. The caller has checked the fit.
void LaunchSparseRowsAttention(const float* q, const float* gate,
                               const __half* k_cache, const __half* v_cache,
                               const std::uint32_t* mask,
                               std::uint32_t mask_words, float* out,
                               std::uint32_t n_tokens, std::uint32_t start_pos,
                               std::uint32_t first_group, hipStream_t stream);

}  // namespace superroc::models::qwen38_flash_next::rocm
