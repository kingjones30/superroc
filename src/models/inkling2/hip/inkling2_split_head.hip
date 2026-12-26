// Inkling's rows for the two-stage output head: LaunchGEMV's values under the
// cap of Inkling2SoftcapKernel.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <memory>

#include "src/models/inkling2/hip/inkling2_decode.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/qwen/hip/kernels/gemv_head_row.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace superroc::hip {
namespace {

struct InklingCap : split_head::CappedRow {
  __device__ float Bend(float logit) const {
    return cap == 0.0F ? logit : cap * tanhf(logit / cap);
  }
};

}  // namespace

std::unique_ptr<split_head::Rows> Inkling2SplitHeadRows(const void* weights,
                                                        core::GgmlType type,
                                                        std::size_t rows,
                                                        std::size_t width,
                                                        float cap) {
  if (weights == nullptr || !(cap >= 0.0F)) {
    return nullptr;
  }
  return GemvHeadRows(
      weights, type, width, InklingCap{{cap}},
      [=](const float* x, float* logits, int n, hipStream_t stream) {
        if (n == 1) {
          LaunchGEMV(weights, type, x, logits, rows, width, stream);
        } else {
          LaunchBatchedQuantGEMMFp32(type, weights, x, logits,
                                     static_cast<std::size_t>(n), rows, width,
                                     stream);
        }
        LaunchInkling2Softcap(
            logits,
            static_cast<std::uint32_t>(static_cast<std::size_t>(n) * rows), cap,
            stream);
        return hipGetLastError() == hipSuccess;
      });
}

}  // namespace superroc::hip
