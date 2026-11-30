#ifndef SUPERROC_MODELS_QWEN_HIP_OPS_NORM_RESIDUAL_HPP_
#define SUPERROC_MODELS_QWEN_HIP_OPS_NORM_RESIDUAL_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// Computes RMSNorm on GPU: out = (x / sqrt(mean(x^2) + eps)) * weight
void LaunchRMSNorm(const float* x, const float* weight, float* out,
                   std::size_t dim, float eps = 1e-6F,
                   hipStream_t stream = nullptr);

/// RMSNorm with the generic (not 5120-wide) sum, then Q8_1 of `out` written
/// into qs/ds. Same float loop as LaunchRMSNorm for dim != 5120. qs/ds hold
/// one int8 and one scale per 32 values. dim % 32 == 0, dim != 5120.
void LaunchRMSNormQ8(const float* x, const float* weight, float* out,
                     std::int8_t* qs, float* ds, std::size_t dim, float eps,
                     hipStream_t stream);

/// R-row (1..8) drop-in for LaunchRMSNormQ8 over R rows of one sequence:
/// grid (1, rows), block (0, r) runs the single-row body on row r (shared
/// weight) then that row's Q8_1, same operations in the same order. `x`/`out`
/// carry per-row float strides, `qs` per-row int8 strides, `ds` per-row
/// float strides. Throws when rows is outside 1..8.
void LaunchRMSNormQ8Rows(const float* x, std::size_t x_stride,
                         const float* weight, float* out,
                         std::size_t out_stride, std::int8_t* qs,
                         std::size_t qs_stride, float* ds,
                         std::size_t ds_stride, std::size_t dim,
                         std::uint32_t rows, float eps, hipStream_t stream);

/// Computes per-head RMSNorm across num_heads
void LaunchPerHeadRMSNorm(const float* x, const float* weight, float* out,
                          std::uint32_t num_heads, std::uint32_t head_dim,
                          float eps = 1e-6F, hipStream_t stream = nullptr);

/// Computes residual add: out = a + b
void LaunchResidualAdd(const float* a, const float* b, float* out,
                       std::size_t dim, hipStream_t stream = nullptr);

/// Batched RMSNorm across B tokens (optional BF16 output in single pass)
void LaunchBatchedRMSNorm(const float* x, const float* weight, float* out,
                          void* out_bf16, std::size_t batch_size,
                          std::size_t dim, float eps = 1e-6F,
                          hipStream_t stream = nullptr);

/// Batched Per-Head RMSNorm across B tokens
void LaunchBatchedPerHeadRMSNorm(const float* x, const float* weight,
                                 float* out, std::size_t batch_size,
                                 std::uint32_t num_heads,
                                 std::uint32_t head_dim, float eps = 1e-6F,
                                 hipStream_t stream = nullptr);

/// Warp-per-(token,head) variant for head_dim == 128 (falls back to the
/// block kernel otherwise). Same norm math; the sum-of-squares reduction
/// order differs from LaunchBatchedPerHeadRMSNorm, so results differ in
/// last bits. In-place (x == out) is supported.
void LaunchBatchedPerHeadRMSNormWarp(const float* x, const float* weight,
                                     float* out, std::size_t batch_size,
                                     std::uint32_t num_heads,
                                     std::uint32_t head_dim, float eps = 1e-6F,
                                     hipStream_t stream = nullptr);

/// Batched Residual Add across B tokens
void LaunchBatchedResidualAdd(const float* a, const float* b, float* out,
                              std::size_t batch_size, std::size_t dim,
                              hipStream_t stream = nullptr);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_OPS_NORM_RESIDUAL_HPP_
