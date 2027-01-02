#ifndef SUPERROC_CORE_ROCM_FP4_FP5_DENSE_HPP_
#define SUPERROC_CORE_ROCM_FP4_FP5_DENSE_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

/// Dense matrices in ROCmFP5 blocks (file type 141, fp5_block.hpp). `w` holds
/// the rows one after the other, k / 32 blocks of 21 bytes a row.
namespace superroc::core {

/// The most input rows one call of Fp5DenseRows takes.
inline constexpr int kFp5DenseRows = 32;

/// Replies: y[t * n + r] = row r of `w` times input row t. `xq` ([m][k]) and
/// `xd` ([m][k / 32]) are the input in blocks of 32 signed bytes with one
/// float scale each. k is a multiple of 32, 1 <= m <= kFp5DenseRows. Returns
/// false and starts nothing for other sizes. Does not wait.
bool Fp5DenseRows(const void* w, const std::int8_t* xq, const float* xd,
                  float* y, int k, int n, int m, hipStream_t stream);

/// The matrix-unit rows behind Fp5DenseRows, for any 1 to 32 rows.
bool Fp5DenseRowsMatrix(const void* w, const std::int8_t* xq, const float* xd,
                        float* y, int k, int n, int m, hipStream_t stream);

/// Prompts: the product with `batch` input rows of halves, x_stride values
/// apart (0 = k, else a multiple of 8, at least k). With `gate` null,
/// out[t * m + r] holds row r. Otherwise m is a multiple of 512 and each
/// group of 512 rows goes half to `out`, half to `gate`, both [batch][m / 2].
/// `order` is a launch order of grid_tile.hpp. Returns false and starts
/// nothing for sizes it does not take. Does not wait.
bool Fp5DenseGemm(const void* w, const __half* x, float* out, float* gate,
                  std::size_t batch, std::size_t m, std::size_t k,
                  std::size_t x_stride, std::uint32_t order,
                  hipStream_t stream);

/// lane = true runs the register-weight lane kernel, false the staged-weight
/// kernel. Fp5DenseGemm runs the lane kernel when it takes the shape.
bool Fp5DenseGemmWith(bool lane, const void* w, const __half* x, float* out,
                      float* gate, std::size_t batch, std::size_t m,
                      std::size_t k, std::size_t x_stride, std::uint32_t order,
                      hipStream_t stream);

}  // namespace superroc::core

#endif  // SUPERROC_CORE_ROCM_FP4_FP5_DENSE_HPP_
