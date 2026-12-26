#if defined(ENGINE_ENABLE_HIP)
// Glimmer rows for the two-stage output head: LaunchGEMV values under the
// Glimmer scale and cap.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <memory>

#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "src/models/qwen/hip/kernels/gemv_head_row.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace superroc::hip {
namespace {

struct GlimmerCap : split_head::CappedRow {
  __device__ float Bend(float logit) const {
    float value = logit * scale;
    if (cap == 0.0F) {
      return value;
    }
    return cap * tanhf(value / cap);
  }
};

}  // namespace

std::unique_ptr<split_head::Rows> GlimmerSplitHeadRows(
    const void* weights, core::GgmlType type, std::size_t rows,
    std::size_t width, float scale, float cap) {
  if (weights == nullptr || scale == 0.0F || !(cap >= 0.0F)) {
    return nullptr;
  }
  // The bend rises with the logit, so the bound of the first stage holds on
  // bent scores.
  return GemvHeadRows(
      weights, type, width, GlimmerCap{{cap, scale}},
      [=](const float* x, float* logits, int n, hipStream_t stream) {
        if (n == 1) {
          LaunchGEMV(weights, type, x, logits, rows, width, stream);
        } else {
          LaunchBatchedQuantGEMMFp32(type, weights, x, logits,
                                     static_cast<std::size_t>(n), rows, width,
                                     stream);
        }
        const auto capped = LaunchGlimmerScaleSoftcap(
            logits, static_cast<std::size_t>(n) * rows, scale, cap, stream);
        return hipGetLastError() == hipSuccess && capped.ok;
      });
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
