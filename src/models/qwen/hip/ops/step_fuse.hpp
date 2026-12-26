#ifndef SUPERROC_MODELS_QWEN_HIP_OPS_STEP_FUSE_HPP_
#define SUPERROC_MODELS_QWEN_HIP_OPS_STEP_FUSE_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/core/gguf_reader.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// Launches of the reply step that do the work of several. Each one gives the
/// same bytes as the launches it stands for and returns false, with nothing
/// that a caller could read queued, where it cannot: the caller then runs the
/// single launches. SUPERROC_STEP_FUSE=0 makes all of them return false.
[[nodiscard]] bool StepFuseEnabled();

/// One matrix of `rows` rows and the vector it writes.
struct GemvPart {
  const void* weights;
  core::GgmlType type;
  float* y;
  std::size_t rows;
};

/// Several ROCmFP4 matrices times one vector: x is quantised once into `slot`
/// (not at all when `prepared`), and one launch covers all of them.
[[nodiscard]] bool LaunchGemvParts(std::span<const GemvPart> parts,
                                   const float* x, std::size_t cols, int slot,
                                   hipStream_t stream, bool prepared = false);

/// down * (silu(gate * x) * (up * x)) in three launches after the quantiser of
/// x; gate.y and up.y are not used. The activation is quantised where it is
/// computed and not stored as floats.
[[nodiscard]] bool LaunchSwiGluFfn(const GemvPart& gate, const GemvPart& up,
                                   const GemvPart& down, const float* x,
                                   std::size_t cols, hipStream_t stream,
                                   bool prepared = false);

/// sum = hidden + add, or hidden + RMSNorm(add, add_weight) when add_weight is
/// set; then out = RMSNorm(sum, weight), quantised into `slot` when that is not
/// negative (a single row) or into `codes` and `scales` when they are set (any
/// number of rows of a width of HasNextRows). `sum` may be `hidden`. `rows`
/// rows lie one behind the other in all vectors.
struct ResidualNorm {
  const float* hidden;
  float* sum;
  const float* add;
  const float* add_weight;
  const float* weight;
  float* out;
  std::size_t dim;
  float add_eps;
  float eps;
  int slot;
  std::size_t rows = 1;
  std::int8_t* codes = nullptr;
  float* scales = nullptr;
};
[[nodiscard]] bool LaunchResidualNorm(const ResidualNorm& step,
                                      hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)
#endif  // SUPERROC_MODELS_QWEN_HIP_OPS_STEP_FUSE_HPP_
