#pragma once

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace superroc::hip {

/// What lies between two groups of matrices of a layer, for a few token rows:
/// total = hidden + y, normed = rmsnorm(total) * weight, and the 8-bit copy of
/// normed that 4-bit matrices read. As launches of their own these are three or
/// four steps of a microsecond or two that each wait for the one before; here
/// they are one, with the same bits.
struct NextRows {
  /// `rows` rows of `dim` values. With `parts` set, y is instead the weighted
  /// sum of a mixture layer's experts: for row r, slot s of `used` is
  /// parts[r * used + s] with weights[r * used + s], in slot order, and the
  /// shared expert, parts[rows * used + r] with shared[r], comes last.
  const float* y{nullptr};
  /// With y: rmsnorm(y) * y_weight takes the place of y.
  const float* y_weight{nullptr};
  float y_eps{0.0F};
  const float* parts{nullptr};
  const float* weights{nullptr};
  const float* shared{nullptr};
  int used{0};
  const float* hidden{nullptr};
  float* total{nullptr};  // may be hidden
  const float* weight{nullptr};
  float* normed{nullptr};
  /// The rows of superroc_fp4_verify_xq_map, or null.
  std::int8_t* codes{nullptr};
  float* scales{nullptr};
  std::size_t rows{0};
  std::size_t dim{0};
  float eps{1e-6F};
};

/// Whether rows of this width have a kernel. SUPERROC_NEXT_ROWS=0: none has.
[[nodiscard]] bool HasNextRows(std::size_t rows, std::size_t dim);

/// Whether `parts` may be set for `used` experts a row of this width.
[[nodiscard]] bool HasNextExperts(std::size_t dim, int used);

/// Requires HasNextRows, and HasNextExperts with `parts`.
void LaunchNextRows(const NextRows& next, hipStream_t stream);

/// LaunchBatchedSwiGLUActivation that also writes the 8-bit copy of its
/// output. `count` is a multiple of 32.
void LaunchSwiGLUWithCodes(const float* gate, const float* up, float* out,
                           std::int8_t* codes, float* scales, std::size_t count,
                           hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)
