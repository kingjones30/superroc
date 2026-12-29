#ifndef SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_FP5_HPP_
#define SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_FP5_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/state.hpp"

namespace superroc::hip {

/// GLIMMER: whether a matrix is in ROCmFP5 blocks (file type 141).
[[nodiscard]] constexpr bool IsGlimmerFp5(core::GgmlType type) noexcept {
  return IsDenseFp5(type);
}

/// GLIMMER: whether any layer holds a ROCmFP5 matrix.
[[nodiscard]] inline bool GlimmerHasFp5(
    const models::QwenModelWeights& weights) {
  return DenseHasFp5(weights);
}

/// GLIMMER: the most rows one piece of GlimmerFp5Rows codes.
inline constexpr std::size_t kGlimmerFp5Piece = kDenseFp5Piece;

/// GLIMMER: replies. output[t * m + r] = row r of `weight` times input row t.
/// The input is coded to 8 bits in pieces of at most kGlimmerFp5Piece rows.
/// Throws a std::runtime_error naming `role` when a launch is refused.
inline void GlimmerFp5Rows(const void* weight, const float* input,
                           float* output, std::size_t rows, std::size_t m,
                           std::size_t k, hipStream_t stream,
                           const char* role) {
  DenseFp5Rows(weight, input, output, rows, m, k, stream, role);
}

/// GLIMMER: GlimmerFp5Rows of two matrices of one shape on one input, which
/// is coded once a piece.
inline void GlimmerFp5Pair(const void* first, float* first_output,
                            const char* first_role, const void* second,
                            float* second_output, const char* second_role,
                            const float* input, std::size_t rows,
                            std::size_t m, std::size_t k,
                            hipStream_t stream) {
  DenseFp5Pair(first, first_output, first_role, second, second_output,
               second_role, input, rows, m, k, stream);
}

/// GLIMMER: prompts. The same product with input rows of halves, k values
/// apart. Throws a std::runtime_error naming `role` when refused.
inline void GlimmerFp5Prompt(const void* weight, const __half* half_input,
                             float* output, std::size_t rows, std::size_t m,
                             std::size_t k, hipStream_t stream,
                             const char* role) {
  DenseFp5Prompt(weight, half_input, output, rows, m, k, stream, role);
}

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_FP5_HPP_
