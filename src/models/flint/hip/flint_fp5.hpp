#ifndef SUPERROC_MODELS_FLINT_HIP_FLINT_FP5_HPP_
#define SUPERROC_MODELS_FLINT_HIP_FLINT_FP5_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/qwen/state.hpp"

namespace superroc::hip {

/// Flint: whether a matrix is in ROCmFP5 blocks (file type 141).
[[nodiscard]] constexpr bool IsFlintFp5(core::GgmlType type) noexcept {
  return type == core::GgmlType::kQ5_0_ROCMFP5;
}

/// Flint: whether any layer holds a ROCmFP5 attention matrix.
[[nodiscard]] bool FlintHasFp5(const models::QwenModelWeights& weights);

/// Flint: the most rows one launch of the ROCmFP5 reply kernels takes and one
/// piece of FlintFp5Rows codes.
inline constexpr std::size_t kFlintFp5Rows = 8;

/// LaunchFlintQkvHeads with q, k and v in ROCmFP5 blocks, for `rows` (1..8)
/// consecutive normed rows. Same outputs, head split, norm and order. Refused
/// (nothing queued) under the same limits.
[[nodiscard]] FlintLaunchStatus LaunchFlintQkvHeadsFp5(
    const void* const w[3], const float* x, std::size_t hidden, float* q,
    float* k, float* v, const float* q_norm, const float* k_norm,
    float* k_cache, float* v_cache, void* kv_f16, std::uint32_t layer,
    const std::uint32_t* d_pos, std::uint32_t rows, bool use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    hipStream_t stream, const std::uint32_t* d_slot = nullptr,
    std::uint32_t ring_rows = 0U);

/// TryLaunchQ8RowsAddNormQ8 with `w` in ROCmFP5 blocks, for `rows` (1..8)
/// rows: y = x * W^T, then hidden += y, the RMSNorm of hidden and its Q8_1
/// copy. False (nothing queued) outside its limits.
[[nodiscard]] bool TryLaunchFlintFp5RowsAddNormQ8(
    const void* w, const float* x, float* y, std::size_t rows, std::size_t m,
    std::size_t k, float* hidden, const float* norm_weight, float* normed,
    float eps, std::int8_t* qs, float* ds, hipStream_t stream);

/// Flint: replies on their own. output[t * m + r] = row r of `weight` times
/// input row t. The input is coded to 8 bits in pieces of at most
/// kFlintFp5Rows rows. Throws a std::runtime_error naming `role` when a
/// launch is refused.
void FlintFp5Rows(const void* weight, const float* input, float* output,
                  std::size_t rows, std::size_t m, std::size_t k,
                  hipStream_t stream, const char* role);

/// Flint: prompts. The same product with input rows of halves, k values
/// apart. Throws a std::runtime_error naming `role` when refused.
void FlintFp5Prompt(const void* weight, const __half* half_input, float* output,
                    std::size_t rows, std::size_t m, std::size_t k,
                    hipStream_t stream, const char* role);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_FLINT_HIP_FLINT_FP5_HPP_
