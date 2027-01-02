#ifndef SUPERROC_MODELS_QWEN_HIP_DENSE_FP5_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DENSE_FP5_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <initializer_list>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/state.hpp"

namespace superroc::hip {

// Whether a matrix is in ROCmFP5 blocks (file type 141).
[[nodiscard]] constexpr bool IsDenseFp5(core::GgmlType type) noexcept {
  return type == core::GgmlType::kQ5_0_ROCMFP5;
}

// Whether any layer holds a ROCmFP5 matrix in one of the dense
// feed-forward or attention projections.
[[nodiscard]] bool DenseHasFp5(const models::QwenModelWeights& weights);

// Whether one layer holds such a matrix.
[[nodiscard]] bool DenseLayerHasFp5(const models::QwenLayerWeights& layer);

// The most rows one piece of DenseFp5Rows codes.
inline constexpr std::size_t kDenseFp5Piece = 32;

// Replies. output[t * m + r] = row r of `weight` times input row t.
// The input is coded to 8 bits in pieces of at most kDenseFp5Piece rows.
// Throws a std::runtime_error naming `role` when a launch is refused.
void DenseFp5Rows(const void* weight, const float* input, float* output,
                  std::size_t rows, std::size_t m, std::size_t k,
                  hipStream_t stream, const char* role);

// DenseFp5Rows of two matrices of one shape on one input, which
// is coded once a piece.
void DenseFp5Pair(const void* first, float* first_output,
                  const char* first_role, const void* second,
                  float* second_output, const char* second_role,
                  const float* input, std::size_t rows, std::size_t m,
                  std::size_t k, hipStream_t stream);

// One member of a DenseFp5Group: its own matrix, output and output width;
// the shared input has `rows` rows of width `k` for every member.
struct DenseFp5Member {
  const void* weight;
  float* output;
  std::size_t rows_out;
  const char* role;
};

// DenseFp5Rows of every member on one input, which is coded once a piece:
// one superroc_fp4_quant_m, then one Rows launch a member. Members may have
// different output widths; a group of one is DenseFp5Rows.
void DenseFp5Group(std::initializer_list<DenseFp5Member> members,
                   const float* input, std::size_t rows, std::size_t k,
                   hipStream_t stream);

// Prompts. The same product with input rows of halves, k values
// apart. Throws a std::runtime_error naming `role` when refused.
void DenseFp5Prompt(const void* weight, const __half* half_input, float* output,
                    std::size_t rows, std::size_t m, std::size_t k,
                    hipStream_t stream, const char* role);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_QWEN_HIP_DENSE_FP5_HPP_
