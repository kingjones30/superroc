#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/dense_fp5.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"

namespace superroc::hip {
namespace {

[[noreturn]] void Refuse(const char* role) {
  throw std::runtime_error(std::string("dense ROCmFP5 projection refused: ") +
                           (role != nullptr ? role : "matrix"));
}

// The width must be one the load warmed, as on the 4-bit path.
void CheckShape(std::size_t rows, std::size_t m, std::size_t k,
                const char* role) {
  if (rows == 0 || !RocmFp4ShapeOk(m, k)) {
    Refuse(role);
  }
}

void Rows(const void* weight, const std::int8_t* codes, const float* scales,
          float* output, std::size_t rows, std::size_t m, std::size_t k,
          hipStream_t stream, const char* role) {
  if (!core::Fp5DenseRows(weight, codes, scales, output, static_cast<int>(k),
                          static_cast<int>(m), static_cast<int>(rows),
                          stream)) {
    Refuse(role);
  }
}

}  // namespace

bool DenseLayerHasFp5(const models::QwenLayerWeights& layer) {
  return IsDenseFp5(layer.ffn_gate.type) || IsDenseFp5(layer.ffn_up.type) ||
         IsDenseFp5(layer.ffn_down.type) || IsDenseFp5(layer.ssm_out.type) ||
         IsDenseFp5(layer.attn_output.type) ||
         IsDenseFp5(layer.attn_gate.type) || IsDenseFp5(layer.attn_qkv.type) ||
         IsDenseFp5(layer.attn_q.type);
}

bool DenseHasFp5(const models::QwenModelWeights& weights) {
  return std::ranges::any_of(weights.layers,
                             [](const auto& layer) {
                               return DenseLayerHasFp5(layer);
                             });
}

void DenseFp5Rows(const void* weight, const float* input, float* output,
                  std::size_t rows, std::size_t m, std::size_t k,
                  hipStream_t stream, const char* role) {
  CheckShape(rows, m, k, role);
  for (std::size_t first = 0; first < rows; first += kDenseFp5Piece) {
    const std::size_t piece = std::min(kDenseFp5Piece, rows - first);
    const std::int8_t* codes = nullptr;
    const float* scales = nullptr;
    if (superroc_fp4_quant_m(input + first * k, static_cast<int>(piece),
                             static_cast<int>(k), stream, &codes,
                             &scales) != SUPERROC_FP4_OK) {
      Refuse(role);
    }
    Rows(weight, codes, scales, output + first * m, piece, m, k, stream,
         role);
  }
}

void DenseFp5Pair(const void* first, float* first_output,
                  const char* first_role, const void* second,
                  float* second_output, const char* second_role,
                  const float* input, std::size_t rows, std::size_t m,
                  std::size_t k, hipStream_t stream) {
  CheckShape(rows, m, k, first_role);
  for (std::size_t at = 0; at < rows; at += kDenseFp5Piece) {
    const std::size_t piece = std::min(kDenseFp5Piece, rows - at);
    const std::int8_t* codes = nullptr;
    const float* scales = nullptr;
    if (superroc_fp4_quant_m(input + at * k, static_cast<int>(piece),
                             static_cast<int>(k), stream, &codes,
                             &scales) != SUPERROC_FP4_OK) {
      Refuse(first_role);
    }
    Rows(first, codes, scales, first_output + at * m, piece, m, k, stream,
         first_role);
    Rows(second, codes, scales, second_output + at * m, piece, m, k, stream,
         second_role);
  }
}

void DenseFp5Group(std::initializer_list<DenseFp5Member> members,
                   const float* input, std::size_t rows, std::size_t k,
                   hipStream_t stream) {
  if (members.size() == 0) {
    return;
  }
  for (const auto& member : members) {
    CheckShape(rows, member.rows_out, k, member.role);
  }
  for (std::size_t at = 0; at < rows; at += kDenseFp5Piece) {
    const std::size_t piece = std::min(kDenseFp5Piece, rows - at);
    const std::int8_t* codes = nullptr;
    const float* scales = nullptr;
    if (superroc_fp4_quant_m(input + at * k, static_cast<int>(piece),
                             static_cast<int>(k), stream, &codes,
                             &scales) != SUPERROC_FP4_OK) {
      Refuse(members.begin()->role);
    }
    for (const auto& member : members) {
      Rows(member.weight, codes, scales, member.output + at * member.rows_out,
           piece, member.rows_out, k, stream, member.role);
    }
  }
}

void DenseFp5Prompt(const void* weight, const __half* half_input,
                    float* output, std::size_t rows, std::size_t m,
                    std::size_t k, hipStream_t stream, const char* role) {
  if (!core::Fp5DenseGemm(weight, half_input, output, nullptr, rows, m, k, 0,
                          1U, stream)) {
    Refuse(role);
  }
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
