#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "src/core/env.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/models/qwen/hip/kernels/held_row_norm.hpp"
#include "src/core/hip/q8_group.hpp"
#include "src/models/qwen/hip/ops/next_rows.hpp"

namespace superroc::hip {
namespace {

// y at the values a thread holds: the weighted sum of a mixture layer's
// experts, rounded as superroc_fp4_k_moe_ordered_sum rounds it. All reads go
// out before the first is used.
template<int Items, int Used>
__device__ __forceinline__ void ExpertSums(const NextRows& next, int row,
                                           int tid, float (&y)[Items]) {
  const float* first =
      next.parts + static_cast<std::size_t>(row * Used) * next.dim + tid;
  const float* last = next.parts + (next.rows * Used + row) * next.dim + tid;
  float part[Items][Used];
  float shared[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
#pragma unroll
    for (int s = 0; s < Used; ++s)
      part[i][s] = first[s * next.dim + 256 * i];
    shared[i] = last[256 * i];
  }
  float weight[Used];
#pragma unroll
  for (int s = 0; s < Used; ++s)
    weight[s] = next.weights[row * Used + s];
  const float shared_weight = next.shared[row];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    float sum = 0.0F;
#pragma unroll
    for (int s = 0; s < Used; ++s)
      sum = __fmaf_rn(weight[s], part[i][s], sum);
    y[i] = sum + __fmaf_rn(shared_weight, shared[i], 0.0F);
  }
}

// One row per group of 256 threads; thread t holds values t, t + 256, ... from
// the sum to the codes.
// `Used`: the experts per row, 0 for plain rows of y, kNormed for rows that get
// a norm of their own first.
constexpr int kNormed = -1;
template<int Items, int Used>
__global__ void __launch_bounds__(256, 1) NextRowsKernel(const NextRows next) {
  __shared__ float sums[256];
  const auto tid = static_cast<int>(threadIdx.x);
  const auto row = static_cast<int>(blockIdx.x);
  const std::size_t base = blockIdx.x * next.dim;
  float value[Items];
  float scale[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i)
    value[i] = next.hidden[base + tid + 256 * i];
#pragma unroll
  for (int i = 0; i < Items; ++i)
    scale[i] = next.weight[tid + 256 * i];
  float y[Items];
  if constexpr (Used > 0) {
    ExpertSums<Items, Used>(next, row, tid, y);
  } else {
#pragma unroll
    for (int i = 0; i < Items; ++i)
      y[i] = next.y[base + tid + 256 * i];
  }
  if constexpr (Used == kNormed) {
    float y_scale[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i)
      y_scale[i] = next.y_weight[tid + 256 * i];
    const float inv_rms = HeldInverseRms(y, sums, tid, next.dim, next.y_eps);
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      // Rounded here: the sum below must not take the product in one step.
      y[i] = __fmaf_rn(y[i] * inv_rms, y_scale[i], 0.0F);
    }
    NormMeet();  // before the group's memory is used again
  }
#pragma unroll
  for (int i = 0; i < Items; ++i)
    value[i] = value[i] + y[i];
#pragma unroll
  for (int i = 0; i < Items; ++i)
    next.total[base + tid + 256 * i] = value[i];
  const float inv_rms = HeldInverseRms(value, sums, tid, next.dim, next.eps);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    value[i] = value[i] * inv_rms;
    value[i] = value[i] * scale[i];
  }
#pragma unroll
  for (int i = 0; i < Items; ++i)
    next.normed[base + tid + 256 * i] = value[i];
  if (next.codes == nullptr) {
    return;
  }
  std::int8_t code[Items];
  float code_scale[Items];
  Q8Groups(value, code, code_scale);
#pragma unroll
  for (int i = 0; i < Items; ++i)
    next.codes[base + tid + 256 * i] = code[i];
  if ((tid & 31) == 0) {
    float* const scales = next.scales + base / 32 + (tid >> 5);
#pragma unroll
    for (int i = 0; i < Items; ++i)
      scales[8 * i] = code_scale[i];
  }
}

__global__ void __launch_bounds__(256, 1)
    SwiGLUWithCodesKernel(const float* __restrict__ gate,
                          const float* __restrict__ up, float* __restrict__ out,
                          std::int8_t* __restrict__ codes,
                          float* __restrict__ scales, std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;  // Whole waves: count is a multiple of 32.
  }
  const float g = gate[idx];
  const float u = up[idx];
  const float sig_g = 1.0F / (1.0F + expf(-g));
  const float value = (g * sig_g) * u;
  out[idx] = value;
  std::int8_t code[1];
  float scale[1];
  Q8Groups({value}, code, scale);
  codes[idx] = code[0];
  if (idx % 32 == 0)
    scales[idx / 32] = scale[0];
}

template<int... Items>
bool LaunchOfWidth(const NextRows& next, bool launch, hipStream_t stream) {
  const auto go = [&]<int N>() {
    if (next.dim != static_cast<std::size_t>(N) * 256)
      return false;
    if (!launch)
      return true;
    const auto rows = static_cast<unsigned>(next.rows);
    if (next.y_weight != nullptr) {
      NextRowsKernel<N, kNormed><<<rows, 256, 0, stream>>>(next);
    } else if (next.parts == nullptr) {
      NextRowsKernel<N, 0><<<rows, 256, 0, stream>>>(next);
    } else if constexpr (N == 8) {
      // Only layers of this width keep their experts' outputs apart.
      switch (next.used) {
        case 8:
          NextRowsKernel<N, 8><<<rows, 256, 0, stream>>>(next);
          break;
        case 7:
          NextRowsKernel<N, 7><<<rows, 256, 0, stream>>>(next);
          break;
        case 6:
          NextRowsKernel<N, 6><<<rows, 256, 0, stream>>>(next);
          break;
        case 5:
          NextRowsKernel<N, 5><<<rows, 256, 0, stream>>>(next);
          break;
        case 4:
          NextRowsKernel<N, 4><<<rows, 256, 0, stream>>>(next);
          break;
        default:
          return false;
      }
    } else {
      return false;
    }
    SUPERROC_CHECK_LAUNCH("NextRowsKernel");
    return true;
  };
  return (go.template operator()<Items>() || ...);
}

bool OfKnownWidth(const NextRows& next, bool launch, hipStream_t stream) {
  return LaunchOfWidth<4, 6, 8, 9, 10, 11, 12, 16, 20, 21, 24, 26>(next, launch,
                                                                   stream);
}

}  // namespace

bool HasNextExperts(std::size_t dim, int used) {
  return dim == 2048 && used >= 4 && used <= 8;
}

bool HasNextRows(std::size_t rows, std::size_t dim) {
  static const bool on = [] {
    const char* e = ::superroc::core::GetEnv("SUPERROC_NEXT_ROWS");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  NextRows next;
  next.dim = dim;
  return on && rows > 0 && rows <= 64 && OfKnownWidth(next, false, nullptr);
}

void LaunchNextRows(const NextRows& next, hipStream_t stream) {
  if ((next.y == nullptr) == (next.parts == nullptr) ||
      (next.y_weight != nullptr && next.y == nullptr) ||
      next.total == nullptr || next.hidden == nullptr ||
      next.weight == nullptr || next.normed == nullptr || next.rows == 0 ||
      (next.codes == nullptr) != (next.scales == nullptr) ||
      (next.parts != nullptr &&
       (next.weights == nullptr || next.shared == nullptr || next.used <= 0)) ||
      !OfKnownWidth(next, true, stream)) {
    throw std::invalid_argument("next rows: missing input or unknown width");
  }
}

void LaunchSwiGLUWithCodes(const float* gate, const float* up, float* out,
                           std::int8_t* codes, float* scales, std::size_t count,
                           hipStream_t stream) {
  if (count == 0 || count % 32 != 0) {
    throw std::invalid_argument("SwiGLU with codes: not whole groups");
  }
  SwiGLUWithCodesKernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                          stream>>>(gate, up, out, codes, scales, count);
  SUPERROC_CHECK_LAUNCH("SwiGLUWithCodesKernel");
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
