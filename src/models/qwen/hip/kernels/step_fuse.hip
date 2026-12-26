#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>

#include "src/core/env.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_q8_row.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/kernels/norm_loops.hpp"
#include "src/models/qwen/hip/ops/next_rows.hpp"
#include "src/models/qwen/hip/ops/step_fuse.hpp"

namespace superroc::hip {
namespace {

/// Widest row LaunchResidualNorm keeps in shared memory.
constexpr std::size_t kNormRowMax = 8192;
constexpr unsigned kBlock = 256;

/// A row stays in shared memory between the passes over it, so that every pass
/// reads from memory only what it has not seen yet.
template<bool NormAdd>
__global__ void ResidualNormKernel(
    const float* hidden, float* total, const float* __restrict__ add,
    const float* __restrict__ add_weight, const float* __restrict__ weight,
    float* __restrict__ out, std::int8_t* __restrict__ codes,
    float* __restrict__ scales, std::size_t dim, float add_eps, float eps) {
  // The separate launches round the norm before they add it.
#pragma clang fp contract(off)
  __shared__ float slots[kBlock];
  __shared__ float row[kNormRowMax];
  const std::size_t tid = threadIdx.x;
  const std::size_t first = std::size_t{blockIdx.x} * dim;
  hidden += first;
  total += first;
  add += first;
  out += first;
  float sum = 0.0F;
  if constexpr (NormAdd) {
    ForNormValues(
        tid, blockDim.x, dim, [&](std::size_t i) { return add[i]; },
        [&](std::size_t i, float v) {
          row[i] = v;
          sum = __fmaf_rn(v, v, sum);
        });
    const float mean = NormBlockSum(sum, slots) / static_cast<float>(dim);
    const float scale = rsqrtf(mean + add_eps);
    sum = 0.0F;
    ForNormValues(
        tid, blockDim.x, dim,
        [&](std::size_t i) { return NormPair{hidden[i], add_weight[i]}; },
        [&](std::size_t i, NormPair p) {
          const float normed = (row[i] * scale) * p.weight;
          const float v = p.value + normed;
          total[i] = v;
          row[i] = v;
          sum = __fmaf_rn(v, v, sum);
        });
  } else {
    ForNormValues(
        tid, blockDim.x, dim,
        [&](std::size_t i) { return NormPair{hidden[i], add[i]}; },
        [&](std::size_t i, NormPair p) {
          const float v = p.value + p.weight;
          total[i] = v;
          row[i] = v;
          sum = __fmaf_rn(v, v, sum);
        });
  }
  const float mean = NormBlockSum(sum, slots) / static_cast<float>(dim);
  const float scale = rsqrtf(mean + eps);
  ForNormValues(
      tid, blockDim.x, dim, [&](std::size_t i) { return weight[i]; },
      [&](std::size_t i, float w) {
        const float v = (row[i] * scale) * w;
        out[i] = v;
        row[i] = v;
      });
  if (codes != nullptr) {
    NormMeet();
    const int blocks = static_cast<int>(dim / 32);
    for (int b = static_cast<int>(tid); b < blocks;
         b += static_cast<int>(blockDim.x)) {
      superroc_fp4_q8_1_quant_block(row, codes, scales, b);
    }
  }
}

/// silu(gate) * up, 32 values to a thread, quantised in registers.
__global__ void SwiGluQ8Kernel(const float* __restrict__ gate,
                               const float* __restrict__ up,
                               std::int8_t* __restrict__ codes,
                               float* __restrict__ scales, unsigned blocks) {
  const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const std::size_t first = std::size_t{b} * 32;
  float v[32];
#pragma unroll
  for (unsigned j = 0; j < 32; ++j) {
    const float g = gate[first + j];
    const float sig = 1.0F / (1.0F + expf(-g));
    v[j] = (g * sig) * up[first + j];
  }
  superroc_fp4_q8_1_quant_block(v, codes + first, scales + b, 0);
}

/// Where the quantiser of `slot` writes; false when the stream has no slots.
bool SlotOf(int slot, std::size_t cols, hipStream_t stream, std::int8_t** codes,
            float** scales) {
  return cols != 0 && cols % 32 == 0 && cols <= RocmFp4WarmedK() &&
         superroc_fp4_slot_map(slot, static_cast<int>(cols), stream, codes,
                               scales) == SUPERROC_FP4_OK;
}

bool IsFp4Part(const GemvPart& part, std::size_t cols) {
  return part.weights != nullptr && IsRocmFp4(part.type) &&
         RocmFp4ShapeOk(part.rows, cols) && part.rows <= INT_MAX;
}

}  // namespace

bool StepFuseEnabled() {
  static const bool on = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_STEP_FUSE");
    return env == nullptr || env[0] != '0' || env[1] != '\0';
  }();
  return on && !SuperROCFp4ForceRefuse();
}

bool LaunchGemvParts(std::span<const GemvPart> parts, const float* x,
                     std::size_t cols, int slot, hipStream_t stream,
                     bool prepared) {
  superroc_fp4_gemv_list_item items[6];
  if (!StepFuseEnabled() || parts.size() < 2 ||
      parts.size() > std::size(items) ||
      !std::all_of(parts.begin(), parts.end(), [&](const GemvPart& part) {
        return IsFp4Part(part, cols) && part.y != nullptr;
      })) {
    return false;
  }
  for (std::size_t i = 0; i < parts.size(); ++i) {
    items[i].qtype = RocmFp4Qtype(parts[i].type);
    items[i].w = parts[i].weights;
    items[i].slot = slot;
    items[i].y = parts[i].y;
    items[i].n = static_cast<int>(parts[i].rows);
  }
  return (prepared || PrepareRocmFp4Act(x, cols, slot, stream)) &&
         superroc_fp4_gemv_fp4_q8_list(static_cast<int>(parts.size()), items,
                                       static_cast<int>(cols),
                                       stream) == SUPERROC_FP4_OK;
}

bool LaunchSwiGluFfn(const GemvPart& gate, const GemvPart& up,
                     const GemvPart& down, const float* x, std::size_t cols,
                     hipStream_t stream, bool prepared) {
  const std::size_t inner = gate.rows;
  if (!StepFuseEnabled() || up.rows != inner || down.y == nullptr ||
      !IsFp4Part(down, inner) || !RocmFp4SwigluScratchReady(inner, stream)) {
    return false;
  }
  float* gate_y = nullptr;
  float* up_y = nullptr;
  std::int8_t* codes = nullptr;
  float* scales = nullptr;
  if (!RocmFp4SwigluScratch(inner, gate_y, up_y, stream) ||
      !SlotOf(SUPERROC_FP4_Q8_SLOT_GENERIC, inner, stream, &codes, &scales)) {
    return false;
  }
  const GemvPart pair[2] = {{gate.weights, gate.type, gate_y, inner},
                            {up.weights, up.type, up_y, inner}};
  if (!LaunchGemvParts(pair, x, cols, SUPERROC_FP4_Q8_SLOT_FFN_X, stream,
                       prepared)) {
    return false;
  }
  const unsigned blocks = static_cast<unsigned>(inner / 32);
  SwiGluQ8Kernel<<<(blocks + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      gate_y, up_y, codes, scales, blocks);
  SUPERROC_CHECK_LAUNCH("SwiGluQ8Kernel");
  return TryLaunchRocmFp4GemvSlot(down.type, down.weights,
                                  SUPERROC_FP4_Q8_SLOT_GENERIC, down.y,
                                  down.rows, inner, stream);
}

bool LaunchResidualNorm(const ResidualNorm& step, hipStream_t stream) {
  if (!StepFuseEnabled() || step.hidden == nullptr || step.sum == nullptr ||
      step.add == nullptr || step.weight == nullptr || step.out == nullptr ||
      step.dim == 0 || step.dim > kNormRowMax || step.rows == 0 ||
      (step.rows > 1 && step.slot >= 0)) {
    return false;
  }
  std::int8_t* codes = step.codes;
  float* scales = step.scales;
  if (step.slot >= 0 && !SlotOf(step.slot, step.dim, stream, &codes, &scales)) {
    return false;
  }
  if (HasNextRows(step.rows, step.dim)) {
    LaunchNextRows({.y = step.add,
                    .y_weight = step.add_weight,
                    .y_eps = step.add_eps,
                    .hidden = step.hidden,
                    .total = step.sum,
                    .weight = step.weight,
                    .normed = step.out,
                    .codes = codes,
                    .scales = scales,
                    .rows = step.rows,
                    .dim = step.dim,
                    .eps = step.eps},
                   stream);
    return true;
  }
  if (step.rows > 1 && codes != nullptr) {
    return false;
  }
  if (step.add_weight != nullptr) {
    ResidualNormKernel<true><<<step.rows, kBlock, 0, stream>>>(
        step.hidden, step.sum, step.add, step.add_weight, step.weight, step.out,
        codes, scales, step.dim, step.add_eps, step.eps);
    SUPERROC_CHECK_LAUNCH("ResidualNormKernel<true>");
  } else {
    ResidualNormKernel<false><<<step.rows, kBlock, 0, stream>>>(
        step.hidden, step.sum, step.add, step.add_weight, step.weight, step.out,
        codes, scales, step.dim, step.add_eps, step.eps);
    SUPERROC_CHECK_LAUNCH("ResidualNormKernel<false>");
  }
  return true;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
