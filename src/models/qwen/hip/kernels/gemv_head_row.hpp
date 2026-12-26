#ifndef SUPERROC_MODELS_QWEN_HIP_KERNELS_GEMV_HEAD_ROW_HPP_
#define SUPERROC_MODELS_QWEN_HIP_KERNELS_GEMV_HEAD_ROW_HPP_
// One output-head row of LaunchGEMV's block formats, for the two-stage head
// (src/core/hip/split_head_rows.hpp).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/split_head_rows.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"

namespace superroc::hip {

/// The row arithmetic of LaunchGEMV for float inputs [n][width]: the Q8_0 body
/// of Q8KBlockGEMVKernel_2Rows, or QuantWarpBlockDot. `Bend` is PlainRow or a
/// family's cap. The formats LaunchGEMV serves with other kernels are not
/// here; Head::Create compares every value and keeps the full head for them.
template<core::GgmlType kType, class BendT>
struct GemvHeadRow : BendT {
  const void* weights;
  const float* x;
  std::size_t width;

  template<int n>
  __device__ __forceinline__ void Values(int row, float (&sum)[n]) const {
    const std::size_t lane = threadIdx.x & 31U;
    if constexpr (kType == core::GgmlType::kQ8_0) {
      const std::size_t blocks = width / kQ8_0BlockSize;
      const auto* w = static_cast<const Q8_0Block*>(weights) +
                      static_cast<std::size_t>(row) * blocks;
#pragma unroll
      for (int t = 0; t < n; ++t)
        sum[t] = 0.0F;
      for (std::size_t b = lane; b < blocks; b += 32) {
        const float d = __half2float(w[b].d);
        float dot[n];
#pragma unroll
        for (int t = 0; t < n; ++t)
          dot[t] = 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          const float q = static_cast<float>(w[b].qs[i]);
#pragma unroll
          for (int t = 0; t < n; ++t)
            dot[t] += q * x[t * width + b * kQ8_0BlockSize + i];
        }
#pragma unroll
        for (int t = 0; t < n; ++t)
          sum[t] += d * dot[t];
      }
#pragma unroll
      for (int t = 0; t < n; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          sum[t] += __shfl_xor(sum[t], off);
      }
    } else {
      for (int t = 0; t < n; ++t)
        sum[t] =
            QuantWarpBlockDot(kType, weights, static_cast<std::size_t>(row),
                              x + t * width, width, lane, 0, 1);
    }
  }
};

/// The two-stage head's rows for a head of `type` that LaunchGEMV computes:
/// `full(x, logits, n, stream)` is the family's full head. Null for a format
/// without row code.
template<class BendT, class FullHead>
std::unique_ptr<split_head::Rows> GemvHeadRows(const void* weights,
                                               core::GgmlType type,
                                               std::size_t width, BendT bend,
                                               FullHead full) {
  const auto rows = [&](auto tag) -> std::unique_ptr<split_head::Rows> {
    constexpr core::GgmlType kType = decltype(tag)::value;
    return split_head::MakeFloatRows(
        static_cast<int>(width),
        [=](const float* x) {
          return GemvHeadRow<kType, BendT>{bend, weights, x, width};
        },
        full);
  };
  switch (type) {
    case core::GgmlType::kQ8_0:
      return rows(
          std::integral_constant<core::GgmlType, core::GgmlType::kQ8_0>{});
    case core::GgmlType::kQ6_K:
      return rows(
          std::integral_constant<core::GgmlType, core::GgmlType::kQ6_K>{});
    case core::GgmlType::kQ5_K:
      return rows(
          std::integral_constant<core::GgmlType, core::GgmlType::kQ5_K>{});
    case core::GgmlType::kQ4_K:
      return rows(
          std::integral_constant<core::GgmlType, core::GgmlType::kQ4_K>{});
    default:
      return nullptr;
  }
}

}  // namespace superroc::hip
#endif  // SUPERROC_MODELS_QWEN_HIP_KERNELS_GEMV_HEAD_ROW_HPP_
