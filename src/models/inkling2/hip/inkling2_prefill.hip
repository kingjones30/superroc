// Inkling 2 Loop batched prompt pass (prefill): n <= one prompt chunk (2048,
// or 4096 via SUPERROC_INK_PREFILL_CHUNK) through the same slot walk as the
// decode step, every op batched over n.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include "src/models/inkling2/hip/inkling2_prefill.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <deque>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/inkling2/hip/inkling2_decode.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace superroc::hip {

// Defined below (exported via the hpp accessors).
InkpfControlSummary& InkControlSummaryState();

// public launchers, defined past the anonymous namespace (they call its
// kernels; the unit test links them through inkling2_prefill.hpp).
void LaunchPrefillControlNorm(const float* cur, const float* msg,
                              float* gate_pair, std::uint32_t hidden,
                              std::uint32_t n, hipStream_t stream);
void LaunchPrefillControlDownOld(const float* gate_pair, const float* down_w,
                                 float* gate_ranked, std::uint32_t n,
                                 std::uint32_t k2h, hipStream_t stream);
void LaunchPrefillControlDownMma(const float* cur, const float* msg,
                                 const void* down_f16, float* gate_ranked,
                                 std::uint32_t n, std::uint32_t hidden,
                                 hipStream_t stream);
const void* Inkling2CtrlWeightF16(const void* f32_dev, std::size_t n,
                                  hipStream_t stream);
void LaunchPrefillControlGainForgetMma(const float* gate_ranked,
                                       const void* gain_f16,
                                       const void* forget_f16, float* cur,
                                       const float* msg, std::uint32_t n,
                                       std::uint32_t hidden,
                                       hipStream_t stream);

namespace {

// One batched prompt pass holds at most one chunk (SUPERROC_INK_PREFILL_CHUNK,
// read once: 2048 default, 4096 opt-in). The local rings are sized from the
// same value via KvLocalPlaneRows. Read at first use, never during static
// initialisation: a namespace-scope copy was taken before main, ahead of the
// recipe's environment, and pinned every served pass to 2048 rows.
constexpr float kControlRmsEps = 1e-6F;
constexpr float kExpertNormEps = 1e-20F;

float Inkling2Tau(std::uint32_t pos, float alpha, float floor_value) {
  const float scaled = static_cast<float>(pos + 1U) / floor_value;
  return 1.0F + alpha * std::log(std::max(scaled, 1.0F));
}

int PrefillMoeQtype(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kQ8_0:
      return SUPERROC_FP4_Q8_0;
    case core::GgmlType::kQ4_0_ROCMFP4:
      return SUPERROC_FP4_Q4_0_ROCMFP4;
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    case core::GgmlType::kQ4_0_ROCMFP4_FINE:
      return SUPERROC_FP4_Q4_0_ROCMFP4_FINE;
    case core::GgmlType::kQ5_0_ROCMFP5:
      return SUPERROC_FP4_Q5_0_ROCMFP5;
    default:
      return -1;
  }
}

__device__ float PrefillBlockSum(float* shared, std::uint32_t tid,
                                 std::uint32_t threads) {
  for (std::uint32_t stride = threads / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
      shared[tid] += shared[tid + stride];
    }
  }
  __syncthreads();
  return shared[0];
}

// Batched RMSNorm without gamma (the value norm, control gate inputs):
// one block per token row.
__global__ void PrefillRmsNormNoGammaKernel(const float* x, float* out,
                                            std::uint32_t dim, float eps) {
  __shared__ float s_red[256];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * dim;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += 256) {
    acc += xr[i] * xr[i];
  }
  s_red[tid] = acc;
  const float total = PrefillBlockSum(s_red, tid, 256);
  const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  float* dst = out + static_cast<std::size_t>(row) * dim;
  for (std::uint32_t i = tid; i < dim; i += 256) {
    dst[i] = xr[i] * inv;
  }
}

void LaunchPrefillRmsNormNoGamma(const float* x, float* out,
                                  std::uint32_t batch, std::uint32_t dim,
                                  float eps, hipStream_t stream) {
  if (batch == 0 || dim == 0) {
    return;
  }
  PrefillRmsNormNoGammaKernel<<<batch, 256, 0, stream>>>(x, out, dim, eps);
  HIP_CHECK(hipGetLastError());
}

// Batched depth mix: one block per (token, column). Each state base holds
// n rows of dim; token t reads state[k][t * dim + i].
// Count is a template parameter (1..6); the k loops are unrolled
// so loads issue ahead, WITHOUT reordering the additions (k ascending
// everywhere, same as the sequential version). The 2*count reductions run in
// ONE shared-memory pass: s_red holds all 2*count values and each is reduced
// with EXACTLY PrefillBlockSum's tree (same stride pairings, same order,
// same barriers), so every sum is bit-identical.
template <unsigned COUNT>
__global__ void PrefillDepthMixKernelT(const float** states,
                                       const float* query, float* out,
                                       std::uint32_t dim, std::uint32_t n_cols,
                                       std::uint32_t n, float eps) {
  __shared__ float s_red[2 * COUNT][256];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t job = blockIdx.x;
  const std::uint32_t t = job / n_cols;
  const std::uint32_t col = job % n_cols;
  if (t >= n) {
    return;
  }
  const float* q = query + static_cast<std::size_t>(col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += 256) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = states[k][static_cast<std::size_t>(t) * dim + i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = 128; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[2 * k][0] / static_cast<float>(dim) + eps);
      s_prob[k] = s_red[2 * k + 1][0] * s_norm[k] * inv_sqrt_dim;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      mx = fmaxf(mx, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - mx);
      s_prob[k] = e;
      sum += e;
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_prob[k] *= inv;
    }
  }
  __syncthreads();
  float* dst = out + (static_cast<std::size_t>(t) * n_cols + col) * dim;
  for (std::uint32_t i = tid; i < dim; i += 256) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] *
             states[k][static_cast<std::size_t>(t) * dim + i];
    }
    dst[i] = acc;
  }
}

void LaunchPrefillDepthMix(const float** d_states, std::uint32_t count,
                             const float* query, float* out,
                             std::uint32_t dim, std::uint32_t n_cols,
                             std::uint32_t n, float eps, hipStream_t stream) {
  if (n == 0 || n_cols == 0 || count == 0) {
    return;
  }
  if (count > 6) {
    throw std::runtime_error("inkling2 prefill: depth mix takes at most 6 states");
  }
  switch (count) {
    case 1:
      PrefillDepthMixKernelT<1><<<n * n_cols, 256, 0, stream>>>(
          d_states, query, out, dim, n_cols, n, eps);
      break;
    case 2:
      PrefillDepthMixKernelT<2><<<n * n_cols, 256, 0, stream>>>(
          d_states, query, out, dim, n_cols, n, eps);
      break;
    case 3:
      PrefillDepthMixKernelT<3><<<n * n_cols, 256, 0, stream>>>(
          d_states, query, out, dim, n_cols, n, eps);
      break;
    case 4:
      PrefillDepthMixKernelT<4><<<n * n_cols, 256, 0, stream>>>(
          d_states, query, out, dim, n_cols, n, eps);
      break;
    case 5:
      PrefillDepthMixKernelT<5><<<n * n_cols, 256, 0, stream>>>(
          d_states, query, out, dim, n_cols, n, eps);
      break;
    default:
      PrefillDepthMixKernelT<6><<<n * n_cols, 256, 0, stream>>>(
          d_states, query, out, dim, n_cols, n, eps);
      break;
  }
  HIP_CHECK(hipGetLastError());
}

// mix + norm (SUPERROC_INK_LOOP_FUSE=1): depth mix + RMSNorm in ONE kernel for the
// visits where nothing sits between the two (the non-loop attention and FFN
// mixes). The mix part is PrefillDepthMixKernelT verbatim: same per-thread
// partials (i = tid + 256 m, k ascending), same one-pass tree over the 2*COUNT
// arrays, same softmax. The norm part is BatchedRMSNormF16StoreKernel /
// BatchedRMSNormKernel<> verbatim, with one change of source: the norm's input
// element in_row[i] is the mix's own `acc` for the same i (the F32 store it
// replaces is exact), kept in registers accv[PER_THREAD]. So sum_sq collects
// the same squares in the same order (fused like the norm kernels), the same
// stride-128..1 256-lane tree with a barrier after every add, rsqrtf(s_sum[0] /
// dim + eps), (val * inv_rms) * w, __float2half_rn. out / out_f16 are optional
// (null = not written; the F32 norm output is dead where every reader takes
// the F16 copy). PER_THREAD = ceil(dim / 256).
template <unsigned COUNT, unsigned PER_THREAD>
__global__ void PrefillDepthMixNormKernelT(const float** states,
                                           const float* query,
                                           const float* weight, float* out,
                                           __half* out_f16,
                                           std::uint32_t dim,
                                           std::uint32_t n_cols,
                                           std::uint32_t n, float eps) {
  static_assert(PER_THREAD >= 1 && PER_THREAD <= 16);
  __shared__ float s_red[2 * COUNT][256];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t job = blockIdx.x;
  const std::uint32_t t = job / n_cols;
  const std::uint32_t col = job % n_cols;
  if (t >= n) {
    return;
  }
  const float* q = query + static_cast<std::size_t>(col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += 256) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = states[k][static_cast<std::size_t>(t) * dim + i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = 128; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < 2 * COUNT; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[2 * k][0] / static_cast<float>(dim) + eps);
      s_prob[k] = s_red[2 * k + 1][0] * s_norm[k] * inv_sqrt_dim;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      mx = fmaxf(mx, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - mx);
      s_prob[k] = e;
      sum += e;
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_prob[k] *= inv;
    }
  }
  __syncthreads();
  // the mix's blend loop: the same acc per element (k ascending). Its F32
  // store is dead in every fused caller (nothing reads the blend before the
  // norm, which overwrites it in place or skips it), so acc stays in registers
  // for the norm instead.
  const std::size_t out_base =
      (static_cast<std::size_t>(t) * n_cols + col) * dim;
  const std::size_t state_row = static_cast<std::size_t>(t) * dim;
  float accv[PER_THREAD];
#pragma unroll
  for (unsigned m = 0; m < PER_THREAD; ++m) {
    const std::uint32_t i = tid + m * 256u;
    if (i < dim) {
      float acc = 0.0F;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        acc += s_prob[k] * s_norm[k] * states[k][state_row + i];
      }
      accv[m] = acc;
    }
  }
  // the norm: sum of squares of those same elements, i ascending
  float sum_sq = 0.0F;
#pragma unroll
  for (unsigned m = 0; m < PER_THREAD; ++m) {
    if (tid + m * 256u < dim) {
      sum_sq += accv[m] * accv[m];
    }
  }
  __shared__ float s_sum[256];
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::uint32_t stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
#pragma unroll
  for (unsigned m = 0; m < PER_THREAD; ++m) {
    const std::uint32_t i = tid + m * 256u;
    if (i < dim) {
      const float w = (weight != nullptr) ? weight[i] : 1.0F;
      const float normed = (accv[m] * inv_rms) * w;
      if (out != nullptr) {
        out[out_base + i] = normed;
      }
      if (out_f16 != nullptr) {
        out_f16[out_base + i] = __float2half_rn(normed);
      }
    }
  }
}

constexpr std::uint32_t kMixNormMaxPerThread = 16;

// mix + norm applicability: 2..6 states (blocks + cur) and dim <= 4096; the caller
// runs the separate mix + norm otherwise (exactly as today).
constexpr bool PrefillDepthMixNormFits(std::uint32_t count,
                                       std::size_t dim) {
  return count >= 2 && count <= 6 && dim >= 1 &&
         (dim + 255) / 256 <= kMixNormMaxPerThread;
}

template <unsigned COUNT>
void LaunchPrefillDepthMixNormPer(const float** d_states,
                                  const float* query, const float* weight,
                                  float* out, __half* out_f16,
                                  std::uint32_t dim, std::uint32_t n_cols,
                                  std::uint32_t n, float eps,
                                  hipStream_t stream,
                                  std::uint32_t per_thread) {
  const dim3 grid(n * n_cols);
  switch (per_thread) {
    case 1:
      PrefillDepthMixNormKernelT<COUNT, 1><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 2:
      PrefillDepthMixNormKernelT<COUNT, 2><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 3:
      PrefillDepthMixNormKernelT<COUNT, 3><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 4:
      PrefillDepthMixNormKernelT<COUNT, 4><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 5:
      PrefillDepthMixNormKernelT<COUNT, 5><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 6:
      PrefillDepthMixNormKernelT<COUNT, 6><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 7:
      PrefillDepthMixNormKernelT<COUNT, 7><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 8:
      PrefillDepthMixNormKernelT<COUNT, 8><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 9:
      PrefillDepthMixNormKernelT<COUNT, 9><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 10:
      PrefillDepthMixNormKernelT<COUNT, 10><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 11:
      PrefillDepthMixNormKernelT<COUNT, 11><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 12:
      PrefillDepthMixNormKernelT<COUNT, 12><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 13:
      PrefillDepthMixNormKernelT<COUNT, 13><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 14:
      PrefillDepthMixNormKernelT<COUNT, 14><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    case 15:
      PrefillDepthMixNormKernelT<COUNT, 15><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
    default:
      PrefillDepthMixNormKernelT<COUNT, 16><<<grid, 256, 0, stream>>>(
          d_states, query, weight, out, out_f16, dim, n_cols, n, eps);
      break;
  }
  HIP_CHECK(hipGetLastError());
}

// mix + norm launcher (call only when PrefillDepthMixNormFits; anything else throws
// like the other launchers).
void LaunchPrefillDepthMixNorm(const float** d_states, std::uint32_t count,
                               const float* query, const float* weight,
                               float* out, void* out_f16,
                               std::uint32_t dim, std::uint32_t n_cols,
                               std::uint32_t n, float eps,
                               hipStream_t stream) {
  if (n == 0 || n_cols == 0 || dim == 0) {
    return;
  }
  const std::uint32_t per_thread = (dim + 255u) / 256u;
  if (per_thread > kMixNormMaxPerThread) {
    throw std::runtime_error("inkling2 prefill: mix+norm needs dim <= 4096");
  }
  if (count < 2 || count > 6) {
    throw std::runtime_error(
        "inkling2 prefill: mix+norm takes 2..6 states");
  }
  __half* out_f16h = static_cast<__half*>(out_f16);
  switch (count) {
    case 2:
      LaunchPrefillDepthMixNormPer<2>(d_states, query, weight, out, out_f16h,
                                      dim, n_cols, n, eps, stream, per_thread);
      break;
    case 3:
      LaunchPrefillDepthMixNormPer<3>(d_states, query, weight, out, out_f16h,
                                      dim, n_cols, n, eps, stream, per_thread);
      break;
    case 4:
      LaunchPrefillDepthMixNormPer<4>(d_states, query, weight, out, out_f16h,
                                      dim, n_cols, n, eps, stream, per_thread);
      break;
    case 5:
      LaunchPrefillDepthMixNormPer<5>(d_states, query, weight, out, out_f16h,
                                      dim, n_cols, n, eps, stream, per_thread);
      break;
    default:
      LaunchPrefillDepthMixNormPer<6>(d_states, query, weight, out, out_f16h,
                                      dim, n_cols, n, eps, stream, per_thread);
      break;
  }
}

// multi-query mix (SUPERROC_INK_LOOP_FUSE2=1): Q depth mixes over the same COUNT states
// in ONE kernel (the 4 message queries of a loop visit, COUNT 2; the 3 attn-res
// queries of a full-attention visit). Per thread the single-query kernel's
// partials with the state squares shared: sq[COUNT] once, dt[j][COUNT] per
// query, i = tid + 256 m and k ascending exactly as PrefillDepthMixKernelT.
// The COUNT * (1 + Q) arrays go through the identical stride-128..1 tree (each
// array on its own: same pairings, same barriers), every query's softmax is
// today's expression on its own dt sum, and every blend is that query's
// k-ascending chain writing its own row. So each output is bit-identical to
// the separate launch; the states are read once instead of Q times.
// query j is query + j * dim; outs.out[j] its blend row. Every multi-query mix call site
// has n_cols == 1: the grid is exactly n blocks, one per token row (blockIdx.x
// is the row, so there is no row guard).
struct PrefillDepthMixQOut {
  const float* weight[4];
  float* out[4];
  __half* out16[4];
};

template <unsigned COUNT, unsigned Q>
__global__ void PrefillDepthMixQKernelT(const float** states,
                                        const float* query,
                                        PrefillDepthMixQOut outs,
                                        std::uint32_t dim, float eps) {
  static_assert(COUNT >= 1 && COUNT <= 6);
  static_assert(Q >= 1 && Q <= 4);
  constexpr unsigned ARRAYS = COUNT * (1 + Q);
  __shared__ float s_red[ARRAYS][256];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[Q][COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t t = blockIdx.x;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[Q][COUNT] = {};
  for (std::uint32_t i = tid; i < dim; i += 256) {
    float qi[Q];
#pragma unroll
    for (unsigned j = 0; j < Q; ++j) {
      qi[j] = query[static_cast<std::size_t>(j) * dim + i];
    }
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = states[k][static_cast<std::size_t>(t) * dim + i];
      sq[k] += v * v;
#pragma unroll
      for (unsigned j = 0; j < Q; ++j) {
        dt[j][k] += v * qi[j];
      }
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[k][tid] = sq[k];
  }
#pragma unroll
  for (unsigned j = 0; j < Q; ++j) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_red[COUNT + j * COUNT + k][tid] = dt[j][k];
    }
  }
  for (std::uint32_t stride = 128; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < ARRAYS; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[k][0] / static_cast<float>(dim) + eps);
    }
#pragma unroll
    for (unsigned j = 0; j < Q; ++j) {
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        s_prob[j][k] =
            s_red[COUNT + j * COUNT + k][0] * s_norm[k] * inv_sqrt_dim;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned j = 0; j < Q; ++j) {
      float mx = -3.402823466e+38F;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        mx = fmaxf(mx, s_prob[j][k]);
      }
      float sum = 0.0F;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        const float e = expf(s_prob[j][k] - mx);
        s_prob[j][k] = e;
        sum += e;
      }
      const float inv = 1.0F / sum;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        s_prob[j][k] *= inv;
      }
    }
  }
  __syncthreads();
  const std::size_t row = static_cast<std::size_t>(t) * dim;
  for (std::uint32_t i = tid; i < dim; i += 256) {
    float v[COUNT];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      v[k] = states[k][row + i];
    }
#pragma unroll
    for (unsigned j = 0; j < Q; ++j) {
      float acc = 0.0F;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        acc += s_prob[j][k] * s_norm[k] * v[k];
      }
      outs.out[j][row + i] = acc;
    }
  }
}

// multi-query mix with the mix + norm norm (a non-loop full-attention visit): the kernel above
// verbatim up to the blends, then per query exactly what
// PrefillDepthMixNormKernelT does with one query: the blend stays in registers
// accv[j][PER_THREAD] (its F32 store is dead in the fused caller), sum_sq
// collects those squares in m order, the norm kernels' stride-128..1 256-lane
// tree with a barrier after every add, rsqrtf(s_sum / dim + eps), (val *
// inv_rms) * w, __float2half_rn. Per query: weight, F32 out (null = dead),
// F16 out (null = none). Compiled for Q = 3, the full-attention visits.
template <unsigned COUNT, unsigned Q, unsigned PER_THREAD>
__global__ void PrefillDepthMixQNormKernelT(const float** states,
                                            const float* query,
                                            PrefillDepthMixQOut outs,
                                            std::uint32_t dim, float eps) {
  static_assert(COUNT >= 1 && COUNT <= 6);
  static_assert(Q >= 1 && Q <= 4);
  static_assert(PER_THREAD >= 1 && PER_THREAD <= 16);
  constexpr unsigned ARRAYS = COUNT * (1 + Q);
  __shared__ float s_red[ARRAYS][256];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[Q][COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t t = blockIdx.x;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));
  float sq[COUNT] = {0.0F};
  float dt[Q][COUNT] = {};
  for (std::uint32_t i = tid; i < dim; i += 256) {
    float qi[Q];
#pragma unroll
    for (unsigned j = 0; j < Q; ++j) {
      qi[j] = query[static_cast<std::size_t>(j) * dim + i];
    }
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = states[k][static_cast<std::size_t>(t) * dim + i];
      sq[k] += v * v;
#pragma unroll
      for (unsigned j = 0; j < Q; ++j) {
        dt[j][k] += v * qi[j];
      }
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[k][tid] = sq[k];
  }
#pragma unroll
  for (unsigned j = 0; j < Q; ++j) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_red[COUNT + j * COUNT + k][tid] = dt[j][k];
    }
  }
  for (std::uint32_t stride = 128; stride > 0; stride >>= 1) {
    __syncthreads();
    if (tid < stride) {
#pragma unroll
      for (unsigned v = 0; v < ARRAYS; ++v) {
        s_red[v][tid] += s_red[v][tid + stride];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      s_norm[k] = rsqrtf(s_red[k][0] / static_cast<float>(dim) + eps);
    }
#pragma unroll
    for (unsigned j = 0; j < Q; ++j) {
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        s_prob[j][k] =
            s_red[COUNT + j * COUNT + k][0] * s_norm[k] * inv_sqrt_dim;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (unsigned j = 0; j < Q; ++j) {
      float mx = -3.402823466e+38F;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        mx = fmaxf(mx, s_prob[j][k]);
      }
      float sum = 0.0F;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        const float e = expf(s_prob[j][k] - mx);
        s_prob[j][k] = e;
        sum += e;
      }
      const float inv = 1.0F / sum;
#pragma unroll
      for (unsigned k = 0; k < COUNT; ++k) {
        s_prob[j][k] *= inv;
      }
    }
  }
  __syncthreads();
  const std::size_t row = static_cast<std::size_t>(t) * dim;
  // the blends, kept in registers for the norms
  float accv[Q][PER_THREAD];
#pragma unroll
  for (unsigned m = 0; m < PER_THREAD; ++m) {
    const std::uint32_t i = tid + m * 256u;
    if (i < dim) {
#pragma unroll
      for (unsigned j = 0; j < Q; ++j) {
        float acc = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < COUNT; ++k) {
          acc += s_prob[j][k] * s_norm[k] * states[k][row + i];
        }
        accv[j][m] = acc;
      }
    }
  }
  // the norms: sum of squares of those same elements, i ascending
  float sum_sq[Q] = {};
#pragma unroll
  for (unsigned m = 0; m < PER_THREAD; ++m) {
    if (tid + m * 256u < dim) {
#pragma unroll
      for (unsigned j = 0; j < Q; ++j) {
        sum_sq[j] += accv[j][m] * accv[j][m];
      }
    }
  }
  __shared__ float s_sum[Q][256];
#pragma unroll
  for (unsigned j = 0; j < Q; ++j) {
    s_sum[j][tid] = sum_sq[j];
  }
  __syncthreads();
  for (std::uint32_t stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
#pragma unroll
      for (unsigned j = 0; j < Q; ++j) {
        s_sum[j][tid] += s_sum[j][tid + stride];
      }
    }
    __syncthreads();
  }
  float inv_rms[Q];
#pragma unroll
  for (unsigned j = 0; j < Q; ++j) {
    const float mean_sq = s_sum[j][0] / static_cast<float>(dim);
    inv_rms[j] = rsqrtf(mean_sq + eps);
  }
#pragma unroll
  for (unsigned m = 0; m < PER_THREAD; ++m) {
    const std::uint32_t i = tid + m * 256u;
    if (i < dim) {
#pragma unroll
      for (unsigned j = 0; j < Q; ++j) {
        const float w = (outs.weight[j] != nullptr) ? outs.weight[j][i] : 1.0F;
        const float normed = (accv[j][m] * inv_rms[j]) * w;
        if (outs.out[j] != nullptr) {
          outs.out[j][row + i] = normed;
        }
        if (outs.out16[j] != nullptr) {
          outs.out16[j][row + i] = __float2half_rn(normed);
        }
      }
    }
  }
}

constexpr std::uint32_t kMixQMaxPerThread = 16;

// multi-query mix applicability: 2..6 states, 3..4 queries; with the norm also Q == 3 and
// dim <= 4096 (the blends stay in registers). The caller keeps the separate
// launches otherwise (exactly the plain loop-fusion walk).
constexpr bool PrefillDepthMixQFits(std::uint32_t count,
                                    std::uint32_t q_count, std::size_t dim,
                                    bool norm) {
  return count >= 2 && count <= 6 && q_count >= 3 && q_count <= 4 && dim >= 1 &&
         (!norm ||
          (q_count == 3 && (dim + 255) / 256 <= kMixQMaxPerThread));
}

template <unsigned COUNT, unsigned Q, unsigned PER_THREAD>
void LaunchPrefillDepthMixQNormPer(const float** d_states,
                                   const float* query,
                                   const PrefillDepthMixQOut& outs,
                                   std::uint32_t dim, std::uint32_t n,
                                   float eps, hipStream_t stream) {
  PrefillDepthMixQNormKernelT<COUNT, Q, PER_THREAD><<<dim3(n), 256, 0, stream>>>(
      d_states, query, outs, dim, eps);
  HIP_CHECK(hipGetLastError());
}

template <unsigned COUNT, unsigned Q>
void LaunchPrefillDepthMixQNorm(const float** d_states, const float* query,
                                const PrefillDepthMixQOut& outs,
                                std::uint32_t dim, std::uint32_t n, float eps,
                                hipStream_t stream,
                                std::uint32_t per_thread) {
  switch (per_thread) {
    case 1:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 1>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 2:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 2>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 3:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 3>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 4:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 4>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 5:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 5>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 6:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 6>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 7:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 7>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 8:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 8>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 9:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 9>(d_states, query, outs, dim, n,
                                                  eps, stream);
      break;
    case 10:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 10>(d_states, query, outs, dim,
                                                   n, eps, stream);
      break;
    case 11:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 11>(d_states, query, outs, dim,
                                                   n, eps, stream);
      break;
    case 12:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 12>(d_states, query, outs, dim,
                                                   n, eps, stream);
      break;
    case 13:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 13>(d_states, query, outs, dim,
                                                   n, eps, stream);
      break;
    case 14:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 14>(d_states, query, outs, dim,
                                                   n, eps, stream);
      break;
    case 15:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 15>(d_states, query, outs, dim,
                                                   n, eps, stream);
      break;
    default:
      LaunchPrefillDepthMixQNormPer<COUNT, Q, 16>(d_states, query, outs, dim,
                                                   n, eps, stream);
      break;
  }
}

template <unsigned COUNT, unsigned Q>
void LaunchPrefillDepthMixQCount(const float** d_states, const float* query,
                                 const PrefillDepthMixQOut& outs,
                                 std::uint32_t dim, std::uint32_t n, float eps,
                                 bool norm, hipStream_t stream) {
  if (!norm) {
    PrefillDepthMixQKernelT<COUNT, Q><<<dim3(n), 256, 0, stream>>>(
        d_states, query, outs, dim, eps);
    HIP_CHECK(hipGetLastError());
    return;
  }
  if constexpr (Q == 3) {
    LaunchPrefillDepthMixQNorm<COUNT, Q>(d_states, query, outs, dim, n, eps,
                                         stream, (dim + 255u) / 256u);
  } else {
    throw std::runtime_error(
        "inkling2 prefill: multi-query mix+norm takes 3 queries");
  }
}

// multi-query mix launcher (call only when PrefillDepthMixQFits; throws otherwise like the
// other launchers). One block per token row.
void LaunchPrefillDepthMixQ(const float** d_states, std::uint32_t count,
                            std::uint32_t q_count, const float* query,
                            const PrefillDepthMixQOut& outs,
                            std::uint32_t dim, std::uint32_t n, float eps,
                            bool norm, hipStream_t stream) {
  if (n == 0 || dim == 0) {
    return;
  }
  if (!PrefillDepthMixQFits(count, q_count, dim, norm)) {
    throw std::runtime_error(
        "inkling2 prefill: multi-query mix takes 2..6 states and 3..4 queries "
        "(3 queries, dim <= 4096 with the norm)");
  }
  if (q_count == 4) {
    switch (count) {
      case 2:
        LaunchPrefillDepthMixQCount<2, 4>(d_states, query, outs, dim, n, eps,
                                          norm, stream);
        break;
      case 3:
        LaunchPrefillDepthMixQCount<3, 4>(d_states, query, outs, dim, n, eps,
                                          norm, stream);
        break;
      case 4:
        LaunchPrefillDepthMixQCount<4, 4>(d_states, query, outs, dim, n, eps,
                                          norm, stream);
        break;
      case 5:
        LaunchPrefillDepthMixQCount<5, 4>(d_states, query, outs, dim, n, eps,
                                          norm, stream);
        break;
      default:
        LaunchPrefillDepthMixQCount<6, 4>(d_states, query, outs, dim, n, eps,
                                          norm, stream);
        break;
    }
    return;
  }
  switch (count) {
    case 2:
      LaunchPrefillDepthMixQCount<2, 3>(d_states, query, outs, dim, n, eps,
                                        norm, stream);
      break;
    case 3:
      LaunchPrefillDepthMixQCount<3, 3>(d_states, query, outs, dim, n, eps,
                                        norm, stream);
      break;
    case 4:
      LaunchPrefillDepthMixQCount<4, 3>(d_states, query, outs, dim, n, eps,
                                        norm, stream);
      break;
    case 5:
      LaunchPrefillDepthMixQCount<5, 3>(d_states, query, outs, dim, n, eps,
                                        norm, stream);
      break;
    default:
      LaunchPrefillDepthMixQCount<6, 3>(d_states, query, outs, dim, n, eps,
                                        norm, stream);
      break;
  }
}

// Batched per-head L2 clip: one block per (token, head). Scale (when present)
// is shared across tokens: [heads][head_dim], indexed by head only.
__global__ void PrefillL2ClipKernel(const float* x, const float* scale,
                                    float* out, std::uint32_t head_dim,
                                    std::uint32_t heads, std::uint32_t n,
                                    float threshold) {
  __shared__ float s_red[256];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t job = blockIdx.x;
  const std::uint32_t t = job / heads;
  const std::uint32_t h = job % heads;
  if (t >= n) {
    return;
  }
  const std::size_t base =
      (static_cast<std::size_t>(t) * heads + h) * head_dim;
  const std::size_t sbase = static_cast<std::size_t>(h) * head_dim;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < head_dim; i += 256) {
    const float v = x[base + i] * (scale != nullptr ? scale[sbase + i] : 1.0F);
    acc += v * v;
  }
  s_red[tid] = acc;
  const float total = PrefillBlockSum(s_red, tid, 256);
  const float norm = sqrtf(total) + 1e-6F;
  const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
  for (std::uint32_t i = tid; i < head_dim; i += 256) {
    const float v = x[base + i] * (scale != nullptr ? scale[sbase + i] : 1.0F);
    out[base + i] = v * factor;
  }
}

// Batched per-head RMSNorm: one block per (token, head).
__global__ void PrefillPerHeadRmsNormKernel(const float* x, float* out,
                                            std::uint32_t head_dim,
                                            std::uint32_t heads,
                                            std::uint32_t n, float eps) {
  __shared__ float s_red[256];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t job = blockIdx.x;
  const std::uint32_t t = job / heads;
  const std::uint32_t h = job % heads;
  if (t >= n) {
    return;
  }
  const std::size_t base =
      (static_cast<std::size_t>(t) * heads + h) * head_dim;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < head_dim; i += 256) {
    acc += x[base + i] * x[base + i];
  }
  s_red[tid] = acc;
  const float total = PrefillBlockSum(s_red, tid, 256);
  const float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);
  for (std::uint32_t i = tid; i < head_dim; i += 256) {
    out[base + i] = x[base + i] * inv;
  }
}

// Per-token scale (tau differs per position): one block per token row chunk.
__global__ void PrefillScaleByTauKernel(float* x, const float* taus,
                                        std::uint32_t dim, std::uint32_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n) * dim;
  if (idx >= total) {
    return;
  }
  const std::uint32_t t = static_cast<std::uint32_t>(idx / dim);
  x[idx] *= taus[t];
}

// Elementwise sigmoid-mul over n rows. Optional dual F16 store — the F32
// update is today's expression verbatim, plus __float2half_rn of the new
// value into out_f16 (null = today's behavior exactly).
__global__ void PrefillSigmoidMulKernel(float* x, const float* g,
                                        std::size_t total,
                                        __half* out_f16_or_null,
                                        bool store_f32) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float gate = g[idx];
  const float v = x[idx] * (1.0F / (1.0F + expf(-gate)));
  if (store_f32) {
    x[idx] = v;
  }
  if (out_f16_or_null != nullptr) {
    out_f16_or_null[idx] = __float2half_rn(v);
  }
}

// store_f32 = false leaves x as it was: only the F16 copy is written (the
// caller knows no reader takes the F32 product).
void LaunchPrefillSigmoidMul(float* x, const float* g, std::size_t total,
                             hipStream_t stream,
                             __half* out_f16_or_null = nullptr,
                             bool store_f32 = true) {
  if (total == 0) {
    return;
  }
  const std::uint32_t threads = 256;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + threads - 1) / threads);
  PrefillSigmoidMulKernel<<<blocks, threads, 0, stream>>>(
      x, g, total, out_f16_or_null, store_f32 || out_f16_or_null == nullptr);
  HIP_CHECK(hipGetLastError());
}

// dual-store RMSNorm. F32 outputs are bit-identical to the generic path of
// LaunchBatchedRMSNorm (same loads, same accumulation, same tree, same scale;
// dim here is hidden = 2304, never the 5120 cached path), plus
// __float2half_rn of each output into out_f16 (null = F32 only). Supports
// x == out in place: inputs are read before the reduction, outputs written
// after, exactly like the generic kernel.
__global__ void BatchedRMSNormF16StoreKernel(const float* __restrict__ x,
                                            const float* __restrict__ weight,
                                            float* __restrict__ out,
                                            __half* __restrict__ out_f16,
                                            std::size_t batch_size,
                                            std::size_t dim, float eps) {
  const std::size_t b = blockIdx.x;
  if (b >= batch_size) {
    return;
  }
  const std::size_t tid = threadIdx.x;
  const std::size_t block_size = blockDim.x;
  const float* in_row = x + (b * dim);
  float* out_row = (out != nullptr) ? out + (b * dim) : nullptr;
  __half* f16_row = (out_f16 != nullptr) ? out_f16 + (b * dim) : nullptr;
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < dim; i += block_size) {
    const float val = in_row[i];
    sum_sq += val * val;
  }
  __shared__ float s_sum[256];
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::size_t stride = block_size / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (std::size_t i = tid; i < dim; i += block_size) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    const float normed = (in_row[i] * inv_rms) * w;
    if (out_row != nullptr) {
      out_row[i] = normed;
    }
    if (f16_row != nullptr) {
      f16_row[i] = __float2half_rn(normed);
    }
  }
}

void LaunchBatchedRMSNormF16Store(const float* x, const float* weight,
                                  float* out, void* out_f16,
                                  std::size_t batch_size, std::size_t dim,
                                  float eps, hipStream_t stream) {
  BatchedRMSNormF16StoreKernel<<<batch_size, 256, 0, stream>>>(
      x, weight, out, static_cast<__half*>(out_f16), batch_size, dim, eps);
  HIP_CHECK(hipGetLastError());
}

// Batched control combine: out = (src - tanh(forget) * src) + tanh(gain) * msg.
// separate source and output (src == out keeps today's in-place update).
__global__ void PrefillControlCombineKernel(const float* cur_src,
                                            const float* msg,
                                            const float* gain,
                                            const float* forget, float* cur_out,
                                            std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float f = tanhf(forget[idx]);
  const float g = tanhf(gain[idx]);
  cur_out[idx] = (cur_src[idx] - f * cur_src[idx]) + g * msg[idx];
}

void LaunchPrefillControlCombine(const float* cur_src, const float* msg,
                                 const float* gain, const float* forget,
                                 float* cur_out, std::size_t total,
                                 hipStream_t stream) {
  if (total == 0) {
    return;
  }
  const std::uint32_t threads = 256;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + threads - 1) / threads);
  PrefillControlCombineKernel<<<blocks, threads, 0, stream>>>(
      cur_src, msg, gain, forget, cur_out, total);
  HIP_CHECK(hipGetLastError());
}

// Batched MoE router: one block (256 threads) per token. Replicates the
// decode selection (sigmoid, bias-augmented top-8, ties to lower id,
// unbiased weights normalized by sum + eps and scaled).
__global__ void PrefillMoeRouteKernel(const float* x, const float* gate_inp,
                                      const float* bias, int* ids,
                                      float* weights, std::uint32_t k,
                                      std::uint32_t n_expert,
                                      std::uint32_t n_used, float w_scale,
                                      float norm_eps, std::uint32_t n) {
  __shared__ float s_prob[256];
  __shared__ float s_sel[256];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (t >= n) {
    return;
  }
  const float* xt = x + static_cast<std::size_t>(t) * k;
  if (tid < n_expert) {
    const float* row = gate_inp + static_cast<std::size_t>(tid) * k;
    float acc = 0.0F;
    for (std::uint32_t i = 0; i < k; ++i) {
      acc += row[i] * xt[i];
    }
    const float p = 1.0F / (1.0F + expf(-acc));
    s_prob[tid] = p;
    s_sel[tid] = p + (bias != nullptr ? bias[tid] : 0.0F);
  }
  __syncthreads();
  if (tid != 0) {
    return;
  }
  int* out_ids = ids + static_cast<std::size_t>(t) * n_used;
  float* out_w = weights + static_cast<std::size_t>(t) * n_used;
  float sum = 0.0F;
  for (std::uint32_t u = 0; u < n_used; ++u) {
    int best = -1;
    float best_sel = -3.402823466e+38F;
    for (std::uint32_t e = 0; e < n_expert; ++e) {
      bool taken = false;
      for (std::uint32_t v = 0; v < u; ++v) {
        if (out_ids[v] == static_cast<int>(e)) {
          taken = true;
          break;
        }
      }
      if (!taken && (best == -1 || s_sel[e] > best_sel)) {
        best_sel = s_sel[e];
        best = static_cast<int>(e);
      }
    }
    out_ids[u] = best;
    out_w[u] = s_prob[best];
    sum += s_prob[best];
  }
  const float scale = w_scale / (sum + norm_eps);
  for (std::uint32_t u = 0; u < n_used; ++u) {
    out_w[u] *= scale;
  }
}

void LaunchPrefillMoeRoute(const float* x, const float* gate_inp,
                           const float* bias, int* ids, float* weights,
                           std::uint32_t k, std::uint32_t n_expert,
                           std::uint32_t n_used, float w_scale, float norm_eps,
                           std::uint32_t n, hipStream_t stream) {
  if (n == 0) {
    return;
  }
  PrefillMoeRouteKernel<<<n, 256, 0, stream>>>(x, gate_inp, bias, ids, weights,
                                               k, n_expert, n_used, w_scale,
                                               norm_eps, n);
  HIP_CHECK(hipGetLastError());
}

// Q7 batched prompt router: the scores GEMM runs once per slot over all n
// rows (LaunchBatchedGEMM, F32 accumulate), then one sigmoid+bias kernel and
// ONE top-k launch (one block per row). The top-k selection is verbatim the
// decode rule (greedy top-n_used on sel with strict >, lower id wins ties,
// unbiased weights normalized by sum + eps and scaled).

// Flat sigmoid + bias over n * n_expert scores: prob written in place over
// scores, sel into a second buffer.
__global__ void PrefillSigmoidBiasKernel(const float* scores, const float* bias,
                                         float* prob, float* sel,
                                         std::size_t total,
                                         std::uint32_t n_expert) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float p = 1.0F / (1.0F + expf(-scores[idx]));
  prob[idx] = p;
  sel[idx] = p + (bias != nullptr
                      ? bias[idx % static_cast<std::size_t>(n_expert)]
                      : 0.0F);
}

void LaunchPrefillSigmoidBias(const float* scores, const float* bias,
                               float* prob, float* sel, std::size_t total,
                               std::uint32_t n_expert, hipStream_t stream) {
  if (total == 0) {
    return;
  }
  const std::uint32_t threads = 256;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + threads - 1) / threads);
  PrefillSigmoidBiasKernel<<<blocks, threads, 0, stream>>>(scores, bias, prob,
                                                           sel, total,
                                                           n_expert);
  HIP_CHECK(hipGetLastError());
}

// Top-k over precomputed prob/sel rows: one block (256 threads) per row.
// Every thread offers its expert each round; a block reduction picks the
// max s_sel with ties to the LOWEST index. For finite inputs (sigmoid +
// bias) that equals the old sequential strictly-greater scan with its
// "initial best = first not-taken" rule, so picks are identical. Thread 0
// then does the weight sum and scale exactly as before, in u order.
__global__ void PrefillMoeTopKKernel(const float* prob, const float* sel,
                                     int* ids, float* weights,
                                     std::uint32_t n_expert,
                                     std::uint32_t n_used, float w_scale,
                                     float norm_eps, std::uint32_t n) {
  __shared__ float s_prob[256];
  __shared__ float s_sel[256];
  __shared__ int taken[256];
  __shared__ float red_val[256];
  __shared__ int red_idx[256];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (t >= n) {
    return;
  }
  const float* prob_row =
      prob + static_cast<std::size_t>(t) * n_expert;
  const float* sel_row = sel + static_cast<std::size_t>(t) * n_expert;
  if (tid < n_expert) {
    s_prob[tid] = prob_row[tid];
    s_sel[tid] = sel_row[tid];
    taken[tid] = 0;
  } else {
    taken[tid] = 1;
  }
  __syncthreads();
  int* out_ids = ids + static_cast<std::size_t>(t) * n_used;
  float* out_w = weights + static_cast<std::size_t>(t) * n_used;
  float sum = 0.0F;
  for (std::uint32_t u = 0; u < n_used; ++u) {
    const bool active = tid < n_expert && taken[tid] == 0;
    red_val[tid] = active ? s_sel[tid] : -3.402823466e+38F;
    red_idx[tid] = active ? static_cast<int>(tid) : (1 << 30);
    __syncthreads();
    for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const float a_val = red_val[tid];
        const float b_val = red_val[tid + stride];
        if (b_val > a_val ||
            (b_val == a_val && red_idx[tid + stride] < red_idx[tid])) {
          red_val[tid] = b_val;
          red_idx[tid] = red_idx[tid + stride];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int best = red_idx[0];
      out_ids[u] = best;
      out_w[u] = s_prob[best];
      sum += s_prob[best];
      taken[best] = 1;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const float scale = w_scale / (sum + norm_eps);
    for (std::uint32_t u = 0; u < n_used; ++u) {
      out_w[u] *= scale;
    }
  }
}

bool InkEnvIs1(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && e[0] == '1' && e[1] == '\0';
}

// SUPERROC_INK_CONV_V3=1, read once. Unset keeps today's kernels.
bool InkConvV3On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_CONV_V3");
    const bool v = e != nullptr && e[0] == '1' && e[1] == '\0';
    if (v) {
      std::fprintf(stderr, "[ink] conv v3\n");
    }
    return v;
  }();
  return on;
}

// SUPERROC_INK_CONV_V4=1, read once. Unset keeps today's kernels. Set
// selects the V3-shaped launches below (V3 remains the fallback when the
// V4 shape does not fit).
bool InkConvV4On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_CONV_V4");
    const bool v = e != nullptr && e[0] == '1' && e[1] == '\0';
    if (v) {
      std::fprintf(stderr, "[ink] conv v4\n");
    }
    return v;
  }();
  return on;
}

// One wave per row, eight rows per block. Selection uses the same strict >
// and lower-index tie break; lane 0 sums weights in u order and scales.
__global__ void PrefillMoeTopKV2Kernel(const float* prob, const float* sel,
                                       int* ids, float* weights,
                                       std::uint32_t n_expert,
                                       std::uint32_t n_used, float w_scale,
                                       float norm_eps, std::uint32_t n) {
  const std::uint32_t wave = threadIdx.x >> 5u;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t row = blockIdx.x * 8u + wave;
  if (row >= n) {
    return;
  }
  constexpr int kMaxLocal = 8;
  float prob_l[kMaxLocal];
  float sel_l[kMaxLocal];
  int idx_l[kMaxLocal];
  int taken_l[kMaxLocal];
  int nloc = 0;
  for (std::uint32_t e = lane; e < n_expert && nloc < kMaxLocal; e += 32u) {
    const std::size_t i =
        static_cast<std::size_t>(row) * n_expert + e;
    prob_l[nloc] = prob[i];
    sel_l[nloc] = sel[i];
    idx_l[nloc] = static_cast<int>(e);
    taken_l[nloc] = 0;
    ++nloc;
  }
  int* out_ids = ids + static_cast<std::size_t>(row) * n_used;
  float* out_w = weights + static_cast<std::size_t>(row) * n_used;
  float sum = 0.0F;
  for (std::uint32_t u = 0; u < n_used; ++u) {
    float best_v = -3.402823466e+38F;
    int best_i = 1 << 30;
    for (int j = 0; j < nloc; ++j) {
      if (taken_l[j] == 0) {
        const float b_val = sel_l[j];
        const int b_idx = idx_l[j];
        if (b_val > best_v || (b_val == best_v && b_idx < best_i)) {
          best_v = b_val;
          best_i = b_idx;
        }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float o_val = __shfl_xor(best_v, off);
      const int o_idx = __shfl_xor(best_i, off);
      if (o_val > best_v || (o_val == best_v && o_idx < best_i)) {
        best_v = o_val;
        best_i = o_idx;
      }
    }
    float contrib = 0.0F;
    for (int j = 0; j < nloc; ++j) {
      if (idx_l[j] == best_i) {
        contrib = prob_l[j];
        taken_l[j] = 1;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      contrib += __shfl_xor(contrib, off);
    }
    if (lane == 0) {
      out_ids[u] = best_i;
      out_w[u] = contrib;
      sum += contrib;
    }
  }
  if (lane == 0) {
    const float scale = w_scale / (sum + norm_eps);
    for (std::uint32_t u = 0; u < n_used; ++u) {
      out_w[u] *= scale;
    }
  }
}

void LaunchPrefillMoeTopK(const float* prob, const float* sel, int* ids,
                          float* weights, std::uint32_t n_expert,
                          std::uint32_t n_used, float w_scale, float norm_eps,
                          std::uint32_t n, hipStream_t stream) {
  if (n == 0) {
    return;
  }
  if (n_expert == 0 || n_expert > 256) {
    throw std::runtime_error(
        "inkling2 prefill: batched router needs 1..256 experts");
  }
  const bool v2 = InkEnvIs1("SUPERROC_INK_TOPK_V2");
  if (v2) {
    const unsigned blocks = (n + 7u) / 8u;
    PrefillMoeTopKV2Kernel<<<blocks, 256, 0, stream>>>(
        prob, sel, ids, weights, n_expert, n_used, w_scale, norm_eps, n);
    HIP_CHECK(hipGetLastError());
    return;
  }
  PrefillMoeTopKKernel<<<n, 256, 0, stream>>>(prob, sel, ids, weights,
                                              n_expert, n_used, w_scale,
                                              norm_eps, n);
  HIP_CHECK(hipGetLastError());
}

// Batched MoE weighted sum: y[t] = sum_s w[t,s] * down[t,s,:].
__global__ void PrefillMoeSumKernel(const float* down, const float* weights,
                                    float* y, std::uint32_t n_used,
                                    std::uint32_t dim, std::uint32_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n) * dim;
  if (idx >= total) {
    return;
  }
  const std::uint32_t t = static_cast<std::uint32_t>(idx / dim);
  const std::uint32_t i = static_cast<std::uint32_t>(idx % dim);
  float acc = 0.0F;
  for (std::uint32_t s = 0; s < n_used; ++s) {
    acc += weights[static_cast<std::size_t>(t) * n_used + s] *
           down[(static_cast<std::size_t>(t) * n_used + s) * dim + i];
  }
  y[idx] = acc;
}

void LaunchPrefillMoeSum(const float* down, const float* weights, float* y,
                         std::uint32_t n_used, std::uint32_t dim,
                         std::uint32_t n, hipStream_t stream) {
  if (n == 0 || dim == 0) {
    return;
  }
  const std::size_t total = static_cast<std::size_t>(n) * dim;
  const std::uint32_t threads = 256;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + threads - 1) / threads);
  PrefillMoeSumKernel<<<blocks, threads, 0, stream>>>(down, weights, y, n_used,
                                                      dim, n);
  HIP_CHECK(hipGetLastError());
}

// Chunk short convolution, one thread per (row t, channel c): hist holds
// previous INPUTS (x), never outputs, so row t depends only on
// x[t-(width-1) .. t], the taps of row t and (for t < width-1) the incoming
// state. Each thread rebuilds its row history from x/state, then runs the
// SAME operations in the SAME order as the old per-channel loop
// (acc = w[width-1]*current; acc += w[lag]*hist[lag] ascending; taps loop
// ascending with window = lag==0 ? current : hist[width-1-lag];
// out = (current+acc)*inv). row_state_out[t] gets row t's history exactly as
// the old loop left it after row t. The kernel writes outputs to `y`, which
// must NOT alias x: every call site runs it in place (x == out), so the
// launch below computes into the per-pass `snap` scratch and copies back.
// A same-kernel state write would race (rows t < width-1 read the per-
// channel state slots that rows t >= n-(width-1) write, with no grid
// barrier), so the persistent-state update is PrefillConvStateKernel on the
// same stream right after (same bytes: last width-1 inputs, or the old-state
// shift when n < width-1).
__global__ void PrefillConvChunkKernel(const float* x, float* state,
                                       std::uint32_t seg_offset,
                                       const float* conv_w, const float* tap,
                                       std::uint32_t head_channels, float* y,
                                       std::uint32_t channels,
                                       std::uint32_t width, float inv,
                                       std::uint32_t n, float* row_state_out,
                                       std::size_t row_state_stride,
                                       const float* resid_or_null) {
  const std::size_t total = static_cast<std::size_t>(n) * channels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::uint32_t t = static_cast<std::uint32_t>(idx / channels);
  const std::uint32_t c = static_cast<std::uint32_t>(idx % channels);
  float hist[7];
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    const std::int64_t r = static_cast<std::int64_t>(t) -
                           static_cast<std::int64_t>(width - 1) +
                           static_cast<std::int64_t>(j);
    hist[j] =
        r >= 0
            ? x[static_cast<std::size_t>(r) * channels + c]
            : state[(static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    static_cast<std::size_t>(r + width - 1)];
  }
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  const float current =
      x[static_cast<std::size_t>(t) * channels + c];
  float acc = w[width - 1] * current;
  for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
    acc += w[lag] * hist[lag];
  }
  if (tap != nullptr) {
    const float* taps =
        tap + (static_cast<std::size_t>(t) * (channels / head_channels) +
               c / head_channels) *
                  width;
    for (std::uint32_t lag = 0; lag < width; ++lag) {
      const float window = lag == 0 ? current : hist[width - 1 - lag];
      acc += taps[lag] * window;
    }
  }
  // conv + residual (SUPERROC_INK_LOOP_FUSE=1, resid_or_null set): the epilogue also
  // folds BatchedResidualAddKernel (out = a + b, a plain add) into the store,
  // so y is the residual stream itself: y[idx] = resid[idx] + (current + acc)
  // * inv, each rounding exactly as the conv store followed by the residual
  // kernel. The block reads and writes only its own y element (the conv input
  // is x), so nothing races. fp contract(off) inside the block keeps that add
  // a separate rounding (no fma with the * inv); the acc chain above keeps
  // today's contraction. resid_or_null == null is today's store verbatim.
  const float yv = (current + acc) * inv;
  {
#pragma clang fp contract(off)
    if (resid_or_null != nullptr) {
      y[idx] = resid_or_null[idx] + yv;
    } else {
      y[idx] = yv;
    }
  }
  float nhist[7];
  for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
    nhist[j] = hist[j + 1];
  }
  if (width >= 2) {
    nhist[width - 2] = current;
  }
  if (row_state_out != nullptr) {
    for (std::uint32_t j = 0; j + 1 < width; ++j) {
      row_state_out[static_cast<std::size_t>(t) * row_state_stride +
                    (static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    j] = nhist[j];
    }
  }
}

// Persistent-state epilogue for PrefillConvChunkKernel (same stream, runs
// before the snap copy-back while x still holds the chunk inputs). Row
// n-1's history is the new state: the last width-1 inputs when
// n >= width-1, else the old state shifted plus all n inputs.
__global__ void PrefillConvStateKernel(const float* x, float* state,
                                       std::uint32_t seg_offset,
                                       std::uint32_t channels,
                                       std::uint32_t width, std::uint32_t n) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
  if (n >= width - 1) {
    const std::size_t base = static_cast<std::size_t>(n) - (width - 1);
    for (std::uint32_t j = 0; j + 1 < width; ++j) {
      st[j] = x[(base + j) * channels + c];
    }
  } else {
    float old_hist[7];
    for (std::uint32_t j = 0; j + 1 < width; ++j) {
      old_hist[j] = st[j];
    }
    const std::uint32_t keep = (width - 1) - n;
    for (std::uint32_t j = 0; j + 1 < width; ++j) {
      st[j] = j < keep ? old_hist[j + n]
                       : x[static_cast<std::size_t>(j - keep) * channels + c];
    }
  }
}

// The history as it stands after the first `rows` tokens of the chunk, for a
// prompt pass that keeps the state of one row on its way. It reads the inputs of
// the chunk and the old state: launched between the convolution and
// PrefillConvStateKernel, whose rule it follows.
__global__ void PrefillConvKeepKernel(const float* x, const float* state,
                                      float* kept, std::uint32_t seg_offset,
                                      std::uint32_t channels,
                                      std::uint32_t width, std::uint32_t rows) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t depth = width - 1;
  const std::size_t at = (static_cast<std::size_t>(seg_offset) + c) * depth;
  for (std::uint32_t j = 0; j < depth; ++j) {
    const std::uint32_t from = rows + j;
    kept[at + j] =
        from < depth
            ? state[at + from]
            : x[static_cast<std::size_t>(from - depth) * channels + c];
  }
}

// The row whose state the running prompt pass keeps. The launchers of the
// convolutions know where their slot lies in the state; its copy lies at the
// same place of `kept`.
struct InkKeptRow {
  const float* state = nullptr;
  float* kept = nullptr;
  std::uint32_t rows = 0;
};
thread_local InkKeptRow ink_kept_row;

struct InkKeptRowGuard {
  explicit InkKeptRowGuard(const InkKeptRow& row) { ink_kept_row = row; }
  ~InkKeptRowGuard() { ink_kept_row = {}; }
  InkKeptRowGuard(const InkKeptRowGuard&) = delete;
  InkKeptRowGuard& operator=(const InkKeptRowGuard&) = delete;
};

void KeepConvRow(const float* x, const float* state, std::uint32_t seg_offset,
                 std::uint32_t channels, std::uint32_t width,
                 hipStream_t stream) {
  if (ink_kept_row.rows == 0) {
    return;
  }
  PrefillConvKeepKernel<<<(channels + 255u) / 256u, 256, 0, stream>>>(
      x, state, ink_kept_row.kept + (state - ink_kept_row.state), seg_offset,
      channels, width, ink_kept_row.rows);
  HIP_CHECK(hipGetLastError());
}

// One token per block row and 256 channels per block column. The element
// body matches PrefillConvChunkKernel, without the 64-bit index division.
// (The other tree's 16-bit y stores belong to a switch that is not ported;
// the store here is that kernel's float store verbatim.)
__global__ void PrefillConvChunkV3Kernel(const float* x, float* state,
                                         std::uint32_t seg_offset,
                                         const float* conv_w, const float* tap,
                                         std::uint32_t head_channels, float* y,
                                         std::uint32_t channels,
                                         std::uint32_t width, float inv,
                                         std::uint32_t n, float* row_state_out,
                                         std::size_t row_state_stride,
                                         const float* resid_or_null) {
  const std::uint32_t c = blockIdx.x * 256u + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (c >= channels || t >= n) {
    return;
  }
  const std::size_t idx = static_cast<std::size_t>(t) * channels + c;
  float hist[7];
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    const std::int64_t r = static_cast<std::int64_t>(t) -
                           static_cast<std::int64_t>(width - 1) +
                           static_cast<std::int64_t>(j);
    hist[j] =
        r >= 0
            ? x[static_cast<std::size_t>(r) * channels + c]
            : state[(static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    static_cast<std::size_t>(r + width - 1)];
  }
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  const float current =
      x[static_cast<std::size_t>(t) * channels + c];
  float acc = w[width - 1] * current;
  for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
    acc += w[lag] * hist[lag];
  }
  if (tap != nullptr) {
    const float* taps =
        tap + (static_cast<std::size_t>(t) * (channels / head_channels) +
               c / head_channels) *
                  width;
    for (std::uint32_t lag = 0; lag < width; ++lag) {
      const float window = lag == 0 ? current : hist[width - 1 - lag];
      acc += taps[lag] * window;
    }
  }
  // conv + residual (SUPERROC_INK_LOOP_FUSE=1, resid_or_null set): the epilogue also
  // folds BatchedResidualAddKernel (out = a + b, a plain add) into the store,
  // so y is the residual stream itself: y[idx] = resid[idx] + (current + acc)
  // * inv, each rounding exactly as the conv store followed by the residual
  // kernel. The block reads and writes only its own y element (the conv input
  // is x), so nothing races. fp contract(off) inside the block keeps that add
  // a separate rounding (no fma with the * inv); the acc chain above keeps
  // today's contraction. resid_or_null == null is today's store verbatim.
  const float yv = (current + acc) * inv;
  {
#pragma clang fp contract(off)
    if (resid_or_null != nullptr) {
      y[idx] = resid_or_null[idx] + yv;
    } else {
      y[idx] = yv;
    }
  }
  float nhist[7];
  for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
    nhist[j] = hist[j + 1];
  }
  if (width >= 2) {
    nhist[width - 2] = current;
  }
  if (row_state_out != nullptr) {
    for (std::uint32_t j = 0; j + 1 < width; ++j) {
      row_state_out[static_cast<std::size_t>(t) * row_state_stride +
                    (static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    j] = nhist[j];
    }
  }

}

__device__ __forceinline__ float4 InkLd4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}

// Four contiguous channels. In-range rows come from x (one float4). A row
// before the chunk comes from state, which is channel-major with inner
// length 3, so those four values are scalar loads.
__device__ __forceinline__ float4 InkHist4(const float* x, const float* state,
                                           std::uint32_t channels,
                                           std::uint32_t seg, std::uint32_t c0,
                                           std::int64_t r) {
  if (r >= 0) {
    return InkLd4(x + static_cast<std::size_t>(r) * channels + c0);
  }
  float4 v;
  constexpr std::uint32_t H = 3u;
  const std::uint32_t slot = static_cast<std::uint32_t>(r + 3);
  v.x = state[(static_cast<std::size_t>(seg) + c0) * H + slot];
  v.y = state[(static_cast<std::size_t>(seg) + c0 + 1u) * H + slot];
  v.z = state[(static_cast<std::size_t>(seg) + c0 + 2u) * H + slot];
  v.w = state[(static_cast<std::size_t>(seg) + c0 + 3u) * H + slot];
  return v;
}

// Width 4. The plain statements contract into a different product order
// than the one-channel kernel (that kernel's first op is a standalone
// multiply of current by w[3], then fused adds). Pin that sequence:
// mul(current, w[3]); fma(hist[lag], w[lag]) for lag 0,1,2; then the tap
// loop with lag 0 window = current and lag k window = hist[3-k]; then
// yv = inv * (current + acc) as a standalone add and a standalone mul.
// Weights and taps stay scalar loads, one channel at a time.
__device__ __forceinline__ float InkConv4(float cur, float h0, float h1,
                                         float h2, const float* w,
                                         const float* taps, float inv) {
  float acc = __fmul_rn(cur, w[3]);
  acc = __fmaf_rn(h0, w[0], acc);
  acc = __fmaf_rn(h1, w[1], acc);
  acc = __fmaf_rn(h2, w[2], acc);
  if (taps != nullptr) {
    acc = __fmaf_rn(cur, taps[0], acc);
    acc = __fmaf_rn(h2, taps[1], acc);
    acc = __fmaf_rn(h1, taps[2], acc);
    acc = __fmaf_rn(h0, taps[3], acc);
  }
  const float summed = __fadd_rn(cur, acc);
  return __fmul_rn(inv, summed);
}

__device__ __forceinline__ void InkRow3(float* row, std::size_t stride,
                                       std::uint32_t t, std::uint32_t seg,
                                       std::uint32_t c, float h1, float h2,
                                       float cur) {
  if (row == nullptr) {
    return;
  }
  const std::size_t base = static_cast<std::size_t>(t) * stride +
                           (static_cast<std::size_t>(seg) + c) * 3u;
  row[base] = h1;
  row[base + 1u] = h2;
  row[base + 2u] = cur;
}

__device__ __forceinline__ const float* InkTapsAt(
    const float* tap, std::uint32_t t, std::uint32_t channels,
    std::uint32_t head_channels, std::uint32_t c, std::uint32_t width) {
  if (tap == nullptr) {
    return nullptr;
  }
  return tap + (static_cast<std::size_t>(t) * (channels / head_channels) +
                c / head_channels) *
                   width;
}

// Width 4. Returns the four conv outputs and writes each channel's new
// history: nhist = hist[1], hist[2], current.
__device__ __forceinline__ float4 InkConvChannels4(
    const float* x, const float* state, const float* conv_w, const float* tap,
    std::uint32_t channels, std::uint32_t seg, std::uint32_t head_channels,
    std::uint32_t c0, std::uint32_t t, std::uint32_t width, float inv,
    float* row, std::size_t stride) {
  const float4 h0 =
      InkHist4(x, state, channels, seg, c0, static_cast<std::int64_t>(t) - 3);
  const float4 h1 =
      InkHist4(x, state, channels, seg, c0, static_cast<std::int64_t>(t) - 2);
  const float4 h2 =
      InkHist4(x, state, channels, seg, c0, static_cast<std::int64_t>(t) - 1);
  const float4 cur = InkLd4(x + static_cast<std::size_t>(t) * channels + c0);
  float4 yv;
  yv.x = InkConv4(cur.x, h0.x, h1.x, h2.x,
                  conv_w + static_cast<std::size_t>(c0) * width,
                  InkTapsAt(tap, t, channels, head_channels, c0, width), inv);
  yv.y = InkConv4(
      cur.y, h0.y, h1.y, h2.y,
      conv_w + static_cast<std::size_t>(c0 + 1u) * width,
      InkTapsAt(tap, t, channels, head_channels, c0 + 1u, width), inv);
  yv.z = InkConv4(
      cur.z, h0.z, h1.z, h2.z,
      conv_w + static_cast<std::size_t>(c0 + 2u) * width,
      InkTapsAt(tap, t, channels, head_channels, c0 + 2u, width), inv);
  yv.w = InkConv4(
      cur.w, h0.w, h1.w, h2.w,
      conv_w + static_cast<std::size_t>(c0 + 3u) * width,
      InkTapsAt(tap, t, channels, head_channels, c0 + 3u, width), inv);
  InkRow3(row, stride, t, seg, c0, h1.x, h2.x, cur.x);
  InkRow3(row, stride, t, seg, c0 + 1u, h1.y, h2.y, cur.y);
  InkRow3(row, stride, t, seg, c0 + 2u, h1.z, h2.z, cur.z);
  InkRow3(row, stride, t, seg, c0 + 3u, h1.w, h2.w, cur.w);
  return yv;
}

__device__ __forceinline__ void InkStoreY1(float* y, std::size_t idx, float yv,
                                          const float* resid) {
  if (y == nullptr) {
    return;
  }
  {
#pragma clang fp contract(off)
    if (resid != nullptr) {
      y[idx] = resid[idx] + yv;
    } else {
      y[idx] = yv;
    }
  }
}

// Four contiguous channels per thread. No cross-channel reduction: each
// channel's conv matches PrefillConvChunkV3Kernel and never reads another
// channel. Width is 4.
__global__ void PrefillConvChunkV4Kernel(const float* x, float* state,
                                         std::uint32_t seg_offset,
                                         const float* conv_w, const float* tap,
                                         std::uint32_t head_channels, float* y,
                                         std::uint32_t channels,
                                         std::uint32_t width, float inv,
                                         std::uint32_t n, float* row_state_out,
                                         std::size_t row_state_stride,
                                         const float* resid_or_null) {
  if (width != 4u) {
    return;
  }
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t c0 =
      (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
  if (c0 >= channels || t >= n) {
    return;
  }
  const float4 yv = InkConvChannels4(
      x, state, conv_w, tap, channels, seg_offset, head_channels, c0, t, width,
      inv, row_state_out, row_state_stride);
  const std::size_t idx = static_cast<std::size_t>(t) * channels + c0;
  InkStoreY1(y, idx, yv.x, resid_or_null);
  InkStoreY1(y, idx + 1u, yv.y, resid_or_null);
  InkStoreY1(y, idx + 2u, yv.z, resid_or_null);
  InkStoreY1(y, idx + 3u, yv.w, resid_or_null);
}

void InkLaunchAttnV4(const float* x, float* state,
                     std::uint32_t seg, const float* conv_w, const float* tap,
                     std::uint32_t head_channels, float* y,
                     std::uint32_t channels, std::uint32_t width, float inv,
                     std::uint32_t n, hipStream_t stream, float* row,
                     std::size_t stride, const float* resid) {
  const std::uint32_t n4 = channels / 4u;
  const dim3 grid((n4 + 255u) / 256u, n);
  PrefillConvChunkV4Kernel<<<grid, 256, 0, stream>>>(
      x, state, seg, conv_w, tap, head_channels, y, channels, width, inv, n,
      row, stride, resid);
  HIP_CHECK(hipGetLastError());
}

void LaunchPrefillConvChunk(const float* x, float* state,
                            std::uint32_t seg_offset, const float* conv_w,
                            const float* tap, std::uint32_t head_channels,
                            float* out, std::uint32_t channels,
                            std::uint32_t width, float inv, std::uint32_t n,
                            hipStream_t stream, float* row_state_out,
                            std::size_t row_state_stride, float* snap) {
  if (n == 0 || channels == 0) {
    return;
  }
  if (width < 2 || width > 8) {
    throw std::runtime_error("inkling2 prefill: conv width out of range");
  }
  if (snap == nullptr) {
    throw std::runtime_error("inkling2 prefill: conv needs snap scratch");
  }
  const std::uint32_t threads = 256;
  if (InkConvV4On() && width == 4u && channels % 4u == 0u) {
    InkLaunchAttnV4(x, state, seg_offset, conv_w, tap, head_channels, snap,
                    channels, width, inv, n, stream, row_state_out,
                    row_state_stride, nullptr);
  } else if (InkConvV3On() || InkConvV4On()) {
    const dim3 grid((channels + 255u) / 256u, n);
    PrefillConvChunkV3Kernel<<<grid, 256, 0, stream>>>(
        x, state, seg_offset, conv_w, tap, head_channels, snap, channels, width,
        inv, n, row_state_out, row_state_stride, nullptr);
    HIP_CHECK(hipGetLastError());
  } else {
    const std::uint32_t blocks = static_cast<std::uint32_t>(
        (static_cast<std::size_t>(n) * channels + threads - 1) / threads);
    PrefillConvChunkKernel<<<blocks, threads, 0, stream>>>(
        x, state, seg_offset, conv_w, tap, head_channels, snap, channels, width,
        inv, n, row_state_out, row_state_stride, nullptr);
    HIP_CHECK(hipGetLastError());
  }
  KeepConvRow(x, state, seg_offset, channels, width, stream);
  const std::uint32_t sblocks = (channels + threads - 1) / threads;
  PrefillConvStateKernel<<<sblocks, threads, 0, stream>>>(
      x, state, seg_offset, channels, width, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemcpyAsync(out, snap,
                           static_cast<std::size_t>(n) * channels *
                               sizeof(float),
                           hipMemcpyDeviceToDevice, stream));
}

// conv + residual (SUPERROC_INK_LOOP_FUSE=1): the same chunk conv with its residual add
// folded into the store. out is the residual stream (d_hidden): with resid set
// (== out) every element becomes out + y, with resid null (a block start) it
// becomes y, exactly what the snap copy-back followed by
// LaunchBatchedResidualAdd / the block-start copy produced. No snap, no
// copy-back; x keeps holding the conv input (the callers use it only when the
// op dump is not armed).
void LaunchPrefillConvChunkResidual(const float* x, float* state,
                                    std::uint32_t seg_offset,
                                    const float* conv_w, const float* tap,
                                    std::uint32_t head_channels, float* out,
                                    const float* resid_or_null,
                                    std::uint32_t channels,
                                    std::uint32_t width, float inv,
                                    std::uint32_t n, hipStream_t stream,
                                    float* row_state_out,
                                    std::size_t row_state_stride) {
  if (n == 0 || channels == 0) {
    return;
  }
  if (width < 2 || width > 8) {
    throw std::runtime_error("inkling2 prefill: conv width out of range");
  }
  const std::uint32_t threads = 256;
  if (InkConvV4On() && width == 4u && channels % 4u == 0u) {
    InkLaunchAttnV4(x, state, seg_offset, conv_w, tap, head_channels, out,
                    channels, width, inv, n, stream, row_state_out,
                    row_state_stride, resid_or_null);
  } else if (InkConvV3On() || InkConvV4On()) {
    const dim3 grid((channels + 255u) / 256u, n);
    PrefillConvChunkV3Kernel<<<grid, 256, 0, stream>>>(
        x, state, seg_offset, conv_w, tap, head_channels, out, channels,
        width, inv, n, row_state_out, row_state_stride, resid_or_null);
    HIP_CHECK(hipGetLastError());
  } else {
    const std::uint32_t blocks = static_cast<std::uint32_t>(
        (static_cast<std::size_t>(n) * channels + threads - 1) / threads);
    PrefillConvChunkKernel<<<blocks, threads, 0, stream>>>(
        x, state, seg_offset, conv_w, tap, head_channels, out, channels, width,
        inv, n, row_state_out, row_state_stride, resid_or_null);
    HIP_CHECK(hipGetLastError());
  }
  KeepConvRow(x, state, seg_offset, channels, width, stream);
  const std::uint32_t sblocks = (channels + threads - 1) / threads;
  PrefillConvStateKernel<<<sblocks, threads, 0, stream>>>(
      x, state, seg_offset, channels, width, n);
  HIP_CHECK(hipGetLastError());
}

// The K/V conv, 8 waves of one head each (128 channels: lane l owns
// l, l+32, l+64, l+96 of the head). The square sum follows today's head
// tree (s_red): (l, l+64) first, then (l, l+32) pairs, then the 32-lane
// shuffle tree, then the two pair sums — the same additions in the same
// order as PrefillConvChunkKvKernel's shared-memory tree. The conv body is
// PrefillConvChunkKvKernel's verbatim. Gate: head_dim == 128 and channels
// % 1024 == 0 (SUPERROC_INK_CONV_V3).
__global__ void PrefillConvChunkKvV3Kernel(
    const float* x, float* state, std::uint32_t seg_offset, const float* conv_w,
    const float* tap, std::uint32_t head_channels, float* y_or_null,
    std::uint32_t channels, std::uint32_t width, float inv,
    float* row_state_out, std::size_t row_state_stride, std::uint32_t head_dim,
    __half* kv_base, std::uint32_t plane_rows, std::uint32_t pos0, bool is_k,
    float threshold, float eps) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t wave = threadIdx.x / 32u;
  const std::uint32_t lane = threadIdx.x % 32u;
  const std::uint32_t head = blockIdx.x * 8u + wave;
  float yv_saved[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t slot = 0; slot < 4u; ++slot) {
    const std::uint32_t c = head * 128u + lane + 32u * slot;
    const std::size_t idx = static_cast<std::size_t>(t) * channels + c;
  float hist[7];
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    const std::int64_t r = static_cast<std::int64_t>(t) -
                           static_cast<std::int64_t>(width - 1) +
                           static_cast<std::int64_t>(j);
    hist[j] =
        r >= 0
            ? x[static_cast<std::size_t>(r) * channels + c]
            : state[(static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    static_cast<std::size_t>(r + width - 1)];
  }
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  const float current =
      x[static_cast<std::size_t>(t) * channels + c];
  float acc = w[width - 1] * current;
  for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
    acc += w[lag] * hist[lag];
  }
  if (tap != nullptr) {
    const float* taps =
        tap + (static_cast<std::size_t>(t) * (channels / head_channels) +
               c / head_channels) *
                  width;
    for (std::uint32_t lag = 0; lag < width; ++lag) {
      const float window = lag == 0 ? current : hist[width - 1 - lag];
      acc += taps[lag] * window;
    }
  }
  const float yv = (current + acc) * inv;
  if (y_or_null != nullptr) {
    y_or_null[idx] = yv;
  }
  float nhist[7];
  for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
    nhist[j] = hist[j + 1];
  }
  if (width >= 2) {
    nhist[width - 2] = current;
  }
  if (row_state_out != nullptr) {
    for (std::uint32_t j = 0; j + 1 < width; ++j) {
      row_state_out[static_cast<std::size_t>(t) * row_state_stride +
                    (static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    j] = nhist[j];
    }
  }
    yv_saved[slot] = yv;
  }
  const float vv_0 = yv_saved[0];
  const float vv_1 = yv_saved[1];
  const float vv_2 = yv_saved[2];
  const float vv_3 = yv_saved[3];
  float sq_0 = 0.0F;
  sq_0 += vv_0 * vv_0;
  float sq_1 = 0.0F;
  sq_1 += vv_1 * vv_1;
  float sq_2 = 0.0F;
  sq_2 += vv_2 * vv_2;
  float sq_3 = 0.0F;
  sq_3 += vv_3 * vv_3;
  // Today's square is stored before the tree add, so the product rounds
  // before it joins the sum. Keep that rounding here.
#if defined(__clang__)
  asm volatile("" : "+v"(sq_0), "+v"(sq_1), "+v"(sq_2), "+v"(sq_3));
#endif
  const float a0 = sq_0 + sq_2;
  const float a1 = sq_1 + sq_3;
  float s = a0 + a1;
  s += __shfl_down(s, 16u, 32);
  s += __shfl_down(s, 8u, 32);
  s += __shfl_down(s, 4u, 32);
  s += __shfl_down(s, 2u, 32);
  s += __shfl_down(s, 1u, 32);
  const float total_sq = __shfl(s, 0, 32);
  for (std::uint32_t slot = 0; slot < 4u; ++slot) {
    const float vv = yv_saved[slot];
    const std::uint32_t c = head * 128u + lane + 32u * slot;
  float o;
  if (is_k) {
    const float norm = sqrtf(total_sq) + 1e-6F;
    const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
    o = vv * factor;
  } else {
    const float inv_rms =
        rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    o = vv * inv_rms;
  }
  // Barrier (InkSituSlotF16Kernel's idiom): today's chain rounds the product
  // twice, the prologue's F32 store then PrefillKvWriteF16Kernel's
  // v_cvt_f16_f32. The backend rewrites half(vv * factor) into one
  // v_fma_mixlo_f16 (single rounding; a contract pragma does not stop it), so
  // the empty asm forces the F32 product to materialize first and the
  // conversion below stays a plain v_cvt_f16_f32.
#if defined(__clang__)
  asm volatile("" : "+v"(o));
#endif
  const std::uint32_t h = c / head_dim;
  const std::uint32_t d = c % head_dim;
  const std::uint32_t row = (pos0 + t) % plane_rows;
  const std::size_t off =
      (static_cast<std::size_t>(h) * plane_rows + row) * head_dim + d;
  kv_base[off] = __float2half(o);
  }
}

// K/V conv fusion (SUPERROC_INK_LOOP_FUSE2=1): K / V chunk conv + the attention
// prologue's k clip / v RMS + the F16 plane write, ONE kernel. The conv part
// is PrefillConvChunkKernel verbatim (one thread per (row t, channel c), same
// history, same acc chain, yv = (current + acc) * inv). The epilogue is the
// prologue's k-clip / v-rms segment on the F32 value the conv would have
// stored: the launcher requires channels % 256 == 0 and 256 % head_dim == 0, so
// a 256-thread block is exactly 256 / head_dim whole heads of ONE token and
// thread tid is (g = tid / head_dim, lane = tid % head_dim) of the block's
// head g, the prologue's own layout (W = head_dim); the W-lane tree (strides
// head_dim / 2 .. 1, barrier before every step) gives the same float.
// k: acc += vv * vv (the prologue multiplies by its null scale's 1.0F
// stand-in, the identity), norm = sqrtf(total) + 1e-6F, factor =
// fminf(fmaxf(threshold / norm, 0), 1), o = vv * factor (no tau: taus scale q
// and rel only). v: inv = rsqrtf(total / head_dim + eps), o = vv * inv. Then
// PrefillKvWriteF16Kernel's __float2half and plane store: row (pos0 + t) %
// plane_rows, offset (h * plane_rows + row) * head_dim + d. y_or_null is the
// F32 k / v buffer (null = not written: it is dead in this form). Every block
// is full, so no thread returns early and the epilogue's barriers see the
// whole block.
__global__ void PrefillConvChunkKvKernel(const float* x, float* state,
                                         std::uint32_t seg_offset,
                                         const float* conv_w, const float* tap,
                                         std::uint32_t head_channels,
                                         float* y_or_null,
                                         std::uint32_t channels,
                                         std::uint32_t width, float inv,
                                         float* row_state_out,
                                         std::size_t row_state_stride,
                                         std::uint32_t head_dim,
                                         __half* kv_base,
                                         std::uint32_t plane_rows,
                                         std::uint32_t pos0, bool is_k,
                                         float threshold, float eps) {
  __shared__ float s_red[256];
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint32_t t = static_cast<std::uint32_t>(idx / channels);
  const std::uint32_t c = static_cast<std::uint32_t>(idx % channels);
  float hist[7];
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    const std::int64_t r = static_cast<std::int64_t>(t) -
                           static_cast<std::int64_t>(width - 1) +
                           static_cast<std::int64_t>(j);
    hist[j] =
        r >= 0
            ? x[static_cast<std::size_t>(r) * channels + c]
            : state[(static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    static_cast<std::size_t>(r + width - 1)];
  }
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  const float current =
      x[static_cast<std::size_t>(t) * channels + c];
  float acc = w[width - 1] * current;
  for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
    acc += w[lag] * hist[lag];
  }
  if (tap != nullptr) {
    const float* taps =
        tap + (static_cast<std::size_t>(t) * (channels / head_channels) +
               c / head_channels) *
                  width;
    for (std::uint32_t lag = 0; lag < width; ++lag) {
      const float window = lag == 0 ? current : hist[width - 1 - lag];
      acc += taps[lag] * window;
    }
  }
  const float yv = (current + acc) * inv;
  if (y_or_null != nullptr) {
    y_or_null[idx] = yv;
  }
  float nhist[7];
  for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
    nhist[j] = hist[j + 1];
  }
  if (width >= 2) {
    nhist[width - 2] = current;
  }
  if (row_state_out != nullptr) {
    for (std::uint32_t j = 0; j + 1 < width; ++j) {
      row_state_out[static_cast<std::size_t>(t) * row_state_stride +
                    (static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                    j] = nhist[j];
    }
  }
  // the prologue's k-clip / v-rms segment on yv, then the plane store
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t g = tid / head_dim;
  const std::uint32_t lane = tid % head_dim;
  const std::uint32_t goff = g * head_dim;
  const float vv = yv;
  float sq = 0.0F;
  sq += vv * vv;
  s_red[tid] = sq;
  for (std::uint32_t stride = head_dim / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (lane < stride) {
      s_red[goff + lane] += s_red[goff + lane + stride];
    }
  }
  __syncthreads();
  const float total_sq = s_red[goff];
  float o;
  if (is_k) {
    const float norm = sqrtf(total_sq) + 1e-6F;
    const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
    o = vv * factor;
  } else {
    const float inv_rms =
        rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    o = vv * inv_rms;
  }
  // Barrier (InkSituSlotF16Kernel's idiom): today's chain rounds the product
  // twice, the prologue's F32 store then PrefillKvWriteF16Kernel's
  // v_cvt_f16_f32. The backend rewrites half(vv * factor) into one
  // v_fma_mixlo_f16 (single rounding; a contract pragma does not stop it), so
  // the empty asm forces the F32 product to materialize first and the
  // conversion below stays a plain v_cvt_f16_f32.
#if defined(__clang__)
  asm volatile("" : "+v"(o));
#endif
  const std::uint32_t h = c / head_dim;
  const std::uint32_t d = c % head_dim;
  const std::uint32_t row = (pos0 + t) % plane_rows;
  const std::size_t off =
      (static_cast<std::size_t>(h) * plane_rows + row) * head_dim + d;
  kv_base[off] = __float2half(o);
}

// K/V conv fusion (SUPERROC_INK_LOOP_FUSE2=1): the K or V chunk conv with its k clip /
// v RMS and F16 plane write in the epilogue (PrefillConvChunkKvKernel). No
// snap, no copy-back, no F32 k / v output (y_or_null; dead in this form); the
// same ConvState follow-up as the other conv launchers. The shape gate is the
// kernel's block = whole heads of one token.
void LaunchPrefillConvChunkKv(
    const float* x, float* state, std::uint32_t seg_offset,
    const float* conv_w, const float* tap, std::uint32_t head_channels,
    float* y_or_null, std::uint32_t channels, std::uint32_t width, float inv,
    std::uint32_t n, hipStream_t stream, float* row_state_out,
    std::size_t row_state_stride, std::uint32_t head_dim, __half* kv_base,
    std::uint32_t plane_rows, std::uint32_t pos0, bool is_k, float threshold,
    float eps) {
  if (n == 0 || channels == 0) {
    return;
  }
  if (width < 2 || width > 8) {
    throw std::runtime_error("inkling2 prefill: conv width out of range");
  }
  if (head_dim == 0 || head_dim > 256 || 256u % head_dim != 0 ||
      channels % 256u != 0) {
    throw std::runtime_error(
        "inkling2 prefill: conv + kv needs 256 % head_dim == 0 and channels % "
        "256 == 0");
  }
  const std::uint32_t threads = 256;
  const std::uint32_t blocks = static_cast<std::uint32_t>(
      static_cast<std::size_t>(n) * channels / threads);
  if (InkConvV3On() && head_dim == 128u && channels % 1024u == 0u) {
    const dim3 grid(channels / 1024u, n);
    PrefillConvChunkKvV3Kernel<<<grid, 256, 0, stream>>>(
        x, state, seg_offset, conv_w, tap, head_channels, y_or_null, channels,
        width, inv, row_state_out, row_state_stride, head_dim, kv_base,
        plane_rows, pos0, is_k, threshold, eps);
    HIP_CHECK(hipGetLastError());
  } else {
    PrefillConvChunkKvKernel<<<blocks, threads, 0, stream>>>(
        x, state, seg_offset, conv_w, tap, head_channels, y_or_null, channels,
        width, inv, row_state_out, row_state_stride, head_dim, kv_base,
        plane_rows, pos0, is_k, threshold, eps);
    HIP_CHECK(hipGetLastError());
  }
  KeepConvRow(x, state, seg_offset, channels, width, stream);
  const std::uint32_t sblocks = (channels + threads - 1) / threads;
  PrefillConvStateKernel<<<sblocks, threads, 0, stream>>>(
      x, state, seg_offset, channels, width, n);
  HIP_CHECK(hipGetLastError());
}

// Batched F16 K/V write: converts n F32 rows into the slot's head-major F16
// planes at rows (pos0 + t) % plane_rows.
__global__ void PrefillKvWriteF16Kernel(const float* k, const float* v,
                                        __half* k_base, __half* v_base,
                                        std::uint32_t kv_heads,
                                        std::uint32_t head_dim,
                                        std::uint32_t plane_rows,
                                        std::uint32_t pos0, std::uint32_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n) * kv_heads * head_dim;
  if (idx >= total) {
    return;
  }
  const std::uint32_t d = static_cast<std::uint32_t>(idx % head_dim);
  const std::uint32_t h =
      static_cast<std::uint32_t>((idx / head_dim) % kv_heads);
  const std::uint32_t t = static_cast<std::uint32_t>(
      idx / (static_cast<std::size_t>(kv_heads) * head_dim));
  const std::uint32_t row = (pos0 + t) % plane_rows;
  const std::size_t off =
      (static_cast<std::size_t>(h) * plane_rows + row) * head_dim + d;
  k_base[off] = __float2half(k[idx]);
  v_base[off] = __float2half(v[idx]);
}

__global__ void PrefillSoftcapKernel(float* x, std::size_t total, float cap) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  x[idx] = cap * tanhf(x[idx] / cap);
}

void LaunchPrefillSoftcap(float* x, std::size_t total, float cap,
                          hipStream_t stream) {
  if (total == 0 || cap == 0.0F) {
    return;
  }
  const std::uint32_t threads = 256;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + threads - 1) / threads);
  PrefillSoftcapKernel<<<blocks, threads, 0, stream>>>(x, total, cap);
  HIP_CHECK(hipGetLastError());
}

void LaunchPrefillKvWriteF16(const float* k, const float* v, __half* k_base,
                             __half* v_base, std::uint32_t kv_heads,
                             std::uint32_t head_dim, std::uint32_t plane_rows,
                             std::uint32_t pos0, std::uint32_t n,
                             hipStream_t stream) {
  if (n == 0) {
    return;
  }
  const std::size_t total =
      static_cast<std::size_t>(n) * kv_heads * head_dim;
  const std::uint32_t threads = 256;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + threads - 1) / threads);
  PrefillKvWriteF16Kernel<<<blocks, threads, 0, stream>>>(
      k, v, k_base, v_base, kv_heads, head_dim, plane_rows, pos0, n);
  HIP_CHECK(hipGetLastError());
}

// Dense projection over n rows: Q8_0 via the exact-FP32 batched path (decode
// GEMV arithmetic), F32 via batched GEMM, F16/BF16 via their batched paths.
// Q5(1): with SUPERROC_INK_PF_PROJ=fp16 the caller converts each activation
// once to F16 and passes it as f16_x; Q8_0 weights then run through the
// chassis fp16 batched path (needs K divisible by 256, else falls back).
// F32 control GEMMs always pass null and keep the current path.
// ROCmFP4 weights (types 100/101) with a non-null f16_x run through
// Fp4DenseF16Gemm (default; SUPERROC_INK_PF_FP4PROJ=0 keeps the old path).
void InkFp4ProjDeclinedOnce(std::uint32_t m, std::uint32_t k) {
  static std::mutex mu;
  static std::set<std::uint64_t> seen;
  const std::uint64_t key =
      (static_cast<std::uint64_t>(m) << 32) | static_cast<std::uint64_t>(k);
  const std::lock_guard<std::mutex> lock(mu);
  if (seen.insert(key).second) {
    std::fprintf(stderr, "INKPF fp4proj declined m=%u k=%u\n", m, k);
  }
}
// SUPERROC_INK_DEAD_F32=1 (read once): the prompt pass's norms and the
// attention-gate product write only their F16 copies where every reader of
// the F32 buffer takes the F16 copy. Stores only: every value is computed as
// before.
bool InkDeadF32On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_DEAD_F32");
    const bool v = e != nullptr && std::strcmp(e, "1") == 0;
    if (v) {
      std::fprintf(stderr, "[ink] F16-only stores for dead F32 outputs\n");
    }
    return v;
  }();
  return on;
}

// SUPERROC_INK_ATTN_GATE_F16=1 (read once). Unset keeps today's attention
// store and the separate sigmoid-mul.
bool InkAttnGateF16On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_ATTN_GATE_F16");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

// SUPERROC_INK_FFN_NORM_F16=1 (read once). Unset keeps the separate narrow.
bool InkFfnNormF16On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_FFN_NORM_F16");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

bool InkRouterF16On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_ROUTER_F16");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

/// The gate weights of `layer` in half precision, or null when a layer holds
/// them in another type. All layers are converted by the first call.
const __half* InkRouterHalf(QwenGpuArena& arena,
                            const models::QwenModelWeights& weights,
                            const models::QwenLayerWeights* layer,
                            hipStream_t stream) {
  const std::size_t elems =
      static_cast<std::size_t>(weights.config.expert_count) *
      weights.config.hidden_size;
  if (arena.d_flint_router_f16 == nullptr) {
    for (const auto& one : weights.layers) {
      if (one.ffn_gate_inp.data == nullptr ||
          one.ffn_gate_inp.type != core::GgmlType::kF32)
        return nullptr;
    }
    HIP_CHECK(hipMalloc(&arena.d_flint_router_f16,
                        weights.layers.size() * elems * sizeof(__half)));
    for (std::size_t l = 0; l < weights.layers.size(); ++l)
      LaunchFloatToFp16(
          static_cast<const float*>(weights.layers[l].ffn_gate_inp.data),
          static_cast<__half*>(arena.d_flint_router_f16) + l * elems, elems,
          stream);
  }
  return static_cast<const __half*>(arena.d_flint_router_f16) +
         static_cast<std::size_t>(layer - weights.layers.data()) * elems;
}

__half* InkKeptHalf(std::size_t n) {
  static __half* buf = nullptr;
  static std::size_t cap = 0;
  if (n <= cap) {
    return buf;
  }
  if (buf != nullptr) {
    (void)hipFree(buf);
    buf = nullptr;
    cap = 0;
  }
  if (hipMalloc(&buf, n * sizeof(__half)) != hipSuccess) {
    buf = nullptr;
    cap = 0;
    return nullptr;
  }
  cap = n;
  return buf;
}

void PrefillDenseGemm(const models::QwenTensorRef& w, const float* x,
                      float* y, std::uint32_t n, std::uint32_t m,
                      std::uint32_t k, hipStream_t stream,
                      const void* f16_x_or_null) {
  if (n == 0 || m == 0 || k == 0) {
    return;
  }
  if (f16_x_or_null != nullptr &&
      (w.type == core::GgmlType::kQ4_0_ROCMFP4 ||
       w.type == core::GgmlType::kQ4_0_ROCMFP4_FAST)) {
    const char* fp4e = std::getenv("SUPERROC_INK_PF_FP4PROJ");
    if (fp4e == nullptr || std::strcmp(fp4e, "0") != 0) {
      const bool fast = w.type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
      if (::superroc::models::qwen38_flash_next::rocm::Fp4DenseF16Gemm(
              w.data, static_cast<const __half*>(f16_x_or_null), y, n, m, k,
              fast, stream)) {
        return;
      }
      InkFp4ProjDeclinedOnce(m, k);
    }
  }
  if (f16_x_or_null != nullptr && w.type == core::GgmlType::kQ8_0 &&
      (k % 256 == 0)) {
    LaunchBatchedQuantGEMMFp16(w.type, w.data, f16_x_or_null, y, n, m, k,
                               stream);
    return;
  }
  if (w.type == core::GgmlType::kQ8_0) {
    LaunchBatchedQuantGEMMFp32(w.type, w.data, x, y, n, m, k, stream);
    return;
  }
  if (w.type == core::GgmlType::kF32) {
    LaunchBatchedGEMM(w.data, false, x, y, n, m, k, stream);
    return;
  }
  if (w.type == core::GgmlType::kF16 || w.type == core::GgmlType::kBF16) {
    LaunchBatchedGEMM(w.data, true, x, y, n, m, k, stream);
    return;
  }
  LaunchBatchedQuantGEMMFp32(w.type, w.data, x, y, n, m, k, stream);
}

__global__ void PrefillControlNormKernel(const float* cur, const float* msg,
                                           float* gate_pair,
                                           std::uint32_t dim, std::uint32_t n,
                                           float eps) {
  __shared__ float s_red[256];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (t >= n) {
    return;
  }
  const float* cr = cur + static_cast<std::size_t>(t) * dim;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += 256) {
    acc += cr[i] * cr[i];
  }
  s_red[tid] = acc;
  const float tot_c = PrefillBlockSum(s_red, tid, 256);
  // Thread 0 stores its next partial into slot 0 below; every wave must have
  // read this total first.
  __syncthreads();
  const float inv_c = rsqrtf(tot_c / static_cast<float>(dim) + eps);
  const float* mr = msg + static_cast<std::size_t>(t) * dim;
  float acc2 = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += 256) {
    acc2 += mr[i] * mr[i];
  }
  s_red[tid] = acc2;
  const float tot_m = PrefillBlockSum(s_red, tid, 256);
  const float inv_m = rsqrtf(tot_m / static_cast<float>(dim) + eps);
  float* dst = gate_pair + static_cast<std::size_t>(t) * (2 * dim);
  for (std::uint32_t i = tid; i < dim; i += 256) {
    dst[i] = cr[i] * inv_c;
  }
  for (std::uint32_t i = tid; i < dim; i += 256) {
    dst[dim + i] = mr[i] * inv_m;
  }
}

// Fused small-GEMM control path (default; SUPERROC_INK_PF_CONTROL=gemm
// keeps the old three-GEMM path). gate_ranked[t][r] = sum_k gate_pair[t][k] *
// down[r][k] (r < 64, k < 2*hidden); gain/forget[t][c] = sum_r gate_ranked[t][r]
// * w[c][r]. F32 accumulate in fixed k/r order; weights F32 as stored.
// The gain/forget kernel is weight-stationary (one block per 32-channel
// tile x all rows; weights read once per call).
__global__ void PrefillControlDownKernel(const float* gate_pair,
                                        const float* down_w,
                                        float* gate_ranked, std::uint32_t n,
                                        std::uint32_t k2h) {
  // 256 threads = 64 outputs r x 4 rows; one block per 4 rows t.
  const std::uint32_t tid = threadIdx.x;  // 0..255
  const std::uint32_t r = tid & 63u;
  const std::uint32_t sub = tid >> 6;  // 0..3 row within the block
  const std::uint32_t t = blockIdx.x * 4u + sub;
  if (t >= n) {
    return;
  }
  const float4* xp = reinterpret_cast<const float4*>(
      gate_pair + static_cast<std::size_t>(t) * k2h);
  const float4* wp = reinterpret_cast<const float4*>(
      down_w + static_cast<std::size_t>(r) * k2h);
  const std::uint32_t k4 = k2h / 4u;
  float acc = 0.0F;
  for (std::uint32_t i = 0; i < k4; ++i) {
    const float4 a = xp[i];
    const float4 b = wp[i];
    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  gate_ranked[static_cast<std::size_t>(t) * 64u + r] = acc;
}

void LaunchPrefillControlDown(const float* gate_pair, const float* down_w,
                             float* gate_ranked, std::uint32_t n,
                             std::uint32_t k2h, hipStream_t stream) {
  if (n == 0) {
    return;
  }
  const std::uint32_t blocks = (n + 3u) / 4u;
  PrefillControlDownKernel<<<blocks, 256, 0, stream>>>(gate_pair, down_w,
                                                      gate_ranked, n, k2h);
  HIP_CHECK(hipGetLastError());
}

// INKPF Q9b (weight-stationary; replaces the Q9 per-row kernel): one block
// per 32-channel tile x ALL rows. Each block loads its gain[c][0..63] and
// forget[c][0..63] (2 x 32 x 64 floats = 16 KB) into shared memory ONCE, then
// loops rows in steps of 8 (warp w takes row w, w+8, ...; lane = channel).
// The gate_ranked row (64) is staged in shared per warp; r walks 0..63 in
// FIXED ascending order, F32 accumulate, same element order as the Q9 kernel.
// Template kCombine fuses the control combine: with kCombine the kernel
// takes cur/msg and stores cur[idx] = (cur[idx] - tanh(af)*cur[idx]) +
// tanh(ag)*msg[idx] (the exact Combine expression, same order) instead of
// writing gain/forget (dead after this kernel).
template <bool kCombine>
__global__ void PrefillControlGainForgetKernel(const float* gate_ranked,
                                              const float* gain_w,
                                              const float* forget_w,
                                              float* gain, float* forget,
                                              std::uint32_t n,
                                              std::uint32_t hidden,
                                              float* cur_out,
                                              const float* cur_src,
                                              const float* msg) {
  const std::uint32_t c0 = blockIdx.x * 32u;
  if (c0 >= hidden) {
    return;
  }
  const std::uint32_t tid = threadIdx.x;  // 0..255
  const std::uint32_t warp = tid >> 5;    // 0..7: row-step owner
  const std::uint32_t lane = tid & 31u;   // 0..31: channel within the tile
  __shared__ float s_gain[64][32];
  __shared__ float s_forget[64][32];
  __shared__ float s_rank[8][64];
  // Cooperative weight load: 2 x 32 x 64 = 4096 floats, 16 per thread.
  // s_w[r][c] layout keeps the 32 lanes on contiguous banks for fixed r.
  for (std::uint32_t i = 0; i < 16u; ++i) {
    const std::uint32_t e = tid + i * 256u;
    const std::uint32_t half = e >> 11;  // 0 = gain, 1 = forget
    const std::uint32_t g = e & 2047u;
    const std::uint32_t r = g >> 5;
    const std::uint32_t c = g & 31u;
    const float v =
        (c0 + c < hidden)
            ? (half == 0 ? gain_w[(static_cast<std::size_t>(c0) + c) * 64u + r]
                         : forget_w[(static_cast<std::size_t>(c0) + c) * 64u + r])
            : 0.0F;
    if (half == 0) {
      s_gain[r][c] = v;
    } else {
      s_forget[r][c] = v;
    }
  }
  __syncthreads();
  // Uniform trip count every warp (predicated work) so the block syncs meet.
  const std::uint32_t iters = (n + 7u) / 8u;
  for (std::uint32_t it = 0; it < iters; ++it) {
    const std::uint32_t t = it * 8u + warp;
    const float* row =
        (t < n) ? gate_ranked + static_cast<std::size_t>(t) * 64u : nullptr;
    s_rank[warp][lane * 2u] = (row != nullptr) ? row[lane * 2u] : 0.0F;
    s_rank[warp][lane * 2u + 1u] =
        (row != nullptr) ? row[lane * 2u + 1u] : 0.0F;
    __syncthreads();
    if (t < n && c0 + lane < hidden) {
      float ag = 0.0F;
      float af = 0.0F;
      for (std::uint32_t r = 0; r < 64u; ++r) {
        const float v = s_rank[warp][r];
        ag += v * s_gain[r][lane];
        af += v * s_forget[r][lane];
      }
      const std::size_t idx =
          static_cast<std::size_t>(t) * hidden + c0 + lane;
      if (kCombine) {
        const float f = tanhf(af);
        const float g = tanhf(ag);
        cur_out[idx] = (cur_src[idx] - f * cur_src[idx]) + g * msg[idx];
      } else {
        gain[idx] = ag;
        forget[idx] = af;
      }
    }
    __syncthreads();
  }
}

void LaunchPrefillControlGainForget(const float* gate_ranked,
                                   const float* gain_w, const float* forget_w,
                                   float* gain, float* forget, std::uint32_t n,
                                   std::uint32_t hidden, hipStream_t stream) {
  if (n == 0 || hidden == 0) {
    return;
  }
  const std::uint32_t blocks = (hidden + 31u) / 32u;
  PrefillControlGainForgetKernel<false><<<blocks, 256, 0, stream>>>(
      gate_ranked, gain_w, forget_w, gain, forget, n, hidden, nullptr, nullptr,
      nullptr);
  HIP_CHECK(hipGetLastError());
}

// Fused gain/forget + combine (kCombine = true): cur_out updated from
// cur_src (src == out keeps today's in-place update), gain/forget never
// stored (dead). Same grid as the unfused kernel.
void LaunchPrefillControlGainForgetCombine(
    const float* gate_ranked, const float* gain_w, const float* forget_w,
    float* gain, float* forget, std::uint32_t n, std::uint32_t hidden,
    const float* cur_src, float* cur_out, const float* msg,
    hipStream_t stream) {
  if (n == 0 || hidden == 0) {
    return;
  }
  const std::uint32_t blocks = (hidden + 31u) / 32u;
  PrefillControlGainForgetKernel<true><<<blocks, 256, 0, stream>>>(
      gate_ranked, gain_w, forget_w, gain, forget, n, hidden, cur_out, cur_src,
      msg);
  HIP_CHECK(hipGetLastError());
}

// control-down on the matrix units with the norm folded in. Reuses the
// prefill-attention WMMA fragment contract (copied here; that TU is not a
// header): A holds row L%16 and 16 contiguous k, B is fed a transposed tile,
// C element i is row 2i + L/16, column L%16.
using inkling2_ctrl_wmma_v16h =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using inkling2_ctrl_wmma_v8f =
    __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ inkling2_ctrl_wmma_v8f Inkling2CtrlWmma(
    inkling2_ctrl_wmma_v16h a, inkling2_ctrl_wmma_v16h b,
    inkling2_ctrl_wmma_v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ inkling2_ctrl_wmma_v16h Inkling2CtrlLoadFrag(
    const __half* p) {
  union {
    inkling2_ctrl_wmma_v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// F16 weight copies: one cached device-side F16 copy per F32 device
// buffer (process-wide, keyed by device pointer, like Inkling2Bf16Shadow;
// __float2half_rn element-wise, same linear order). Production weights are
// never freed, so entries live for the process.
std::mutex& InkCtrlF16Mutex() {
  static std::mutex mutex;
  return mutex;
}

struct InkCtrlF16Entry {
  const __half* ptr = nullptr;
  std::size_t n = 0;
};

std::unordered_map<const void*, InkCtrlF16Entry>& InkCtrlF16Cache() {
  static std::unordered_map<const void*, InkCtrlF16Entry> cache;
  return cache;
}

__global__ void InkCtrlF16ConvertKernel(const float* in, __half* out,
                                       std::size_t n) {
  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = tid; i < n; i += stride) {
    out[i] = __float2half_rn(in[i]);
  }
}

const __half* InkCtrlF16For(const void* f32_dev, std::size_t n,
                            hipStream_t stream) {
  if (f32_dev == nullptr || n == 0) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(InkCtrlF16Mutex());
  auto& cache = InkCtrlF16Cache();
  const auto it = cache.find(f32_dev);
  if (it != cache.end()) {
    if (it->second.n == n && it->second.ptr != nullptr) {
      return it->second.ptr;
    }
    // Same address, different size: the old input was freed and its address
    // reused. The stale buffer is always wrong, so drop it and rebuild.
    if (it->second.ptr != nullptr) {
      HIP_CHECK(hipFree(const_cast<__half*>(it->second.ptr)));
    }
    cache.erase(it);
  }
  __half* out = nullptr;
  HIP_CHECK(hipMalloc(&out, n * sizeof(__half)));
  constexpr std::uint32_t kThreads = 256;
  std::uint32_t blocks = static_cast<std::uint32_t>((n + kThreads - 1) / kThreads);
  if (blocks == 0) {
    blocks = 1;
  }
  InkCtrlF16ConvertKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const float*>(f32_dev), out, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(stream));
  cache[f32_dev] = {out, n};
  return out;
}

// opt-in: SUPERROC_INK_CTRL_MMA=1 (read once) routes PrefillControl's
// norm+down through the matrix-unit kernel; unset (or anything else) keeps
// today's path exactly.
bool InkControlMmaOn() {
  static bool init = false;
  static bool on = false;
  if (!init) {
    const char* e = std::getenv("SUPERROC_INK_CTRL_MMA");
    on = (e != nullptr && std::strcmp(e, "1") == 0);
    init = true;
  }
  return on;
}

// opt-in: SUPERROC_INK_LOOP_FUSE=1 (read once) turns on the exact loop-walk
// fusions the exact loop fusions (conv + residual into d_hidden, the dead d_in copies
// dropped, depth mix + RMSNorm in one kernel); unset (or anything else) keeps
// today's walk exactly.
bool InkLoopFuseOn() {
  static bool init = false;
  static bool on = false;
  if (!init) {
    const char* e = std::getenv("SUPERROC_INK_LOOP_FUSE");
    on = (e != nullptr && std::strcmp(e, "1") == 0);
    init = true;
  }
  return on;
}

// opt-in: SUPERROC_INK_LOOP_FUSE2=1 (read once) turns on the exact loop-walk
// fusions the multi-query mix and K/V conv fusions (the multi-query depth mix: the 4 message queries of a loop
// visit and the 3 attn-res queries of a full-attention visit in one kernel
// each; K/V conv + k clip / v RMS + F16 cache write in the conv epilogue);
// unset (or anything else) keeps the walk without them.
bool InkLoopFuse2On() {
  static bool init = false;
  static bool on = false;
  if (!init) {
    const char* e = std::getenv("SUPERROC_INK_LOOP_FUSE2");
    on = (e != nullptr && std::strcmp(e, "1") == 0);
    init = true;
  }
  return on;
}

// one block of 128 threads (4 waves) per 16 rows t (grid = ceil(n/16))
// at the real shapes (hidden 2304, rank 64).
// (i) Row norms with the SAME formula as PrefillControlNormKernel (F32 sums
// of squares, then rsqrtf(sum / 2304 + 1e-6F)); any reduction order is fine.
// (ii) K loop over 4608 in chunks of 64: the block stages the A chunk
// (16 rows x 64 k; k < 2304 from cur, k >= 2304 from msg at k - 2304) into
// LDS as f16 (plain cast, no scaling); wave w owns output columns
// r = 16w..16w+15 and does 4 WMMAs per chunk with B = down_f16[r][k..k+15].
// Two accumulators per wave: acc_c over k < 2304, acc_m over k >= 2304.
// (iii) gate_ranked[t][r] = inv_c[t] * acc_c + inv_m[t] * acc_m (F32).
// gate_pair is not written on this path. Rows t >= n load zeros, no store.
__global__ void PrefillControlDownMmaKernel(const float* cur, const float* msg,
                                           const __half* down_f16,
                                           float* gate_ranked,
                                           std::uint32_t n) {
  constexpr std::uint32_t kHidden = 2304u;
  constexpr std::uint32_t kRank = 64u;
  constexpr std::uint32_t kK2 = 2u * kHidden;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t t0 = blockIdx.x * 16u;

  __shared__ float s_part[16][8];
  __shared__ float s_inv_c[16];
  __shared__ float s_inv_m[16];
  __shared__ __half s_a[16][64];

  {
    const std::uint32_t r = tid >> 3u;
    const std::uint32_t s = tid & 7u;
    const std::uint32_t t = t0 + r;
    float acc_c = 0.0F;
    float acc_m = 0.0F;
    if (t < n) {
      const float* cr = cur + static_cast<std::size_t>(t) * kHidden;
      const float* mr = msg + static_cast<std::size_t>(t) * kHidden;
      for (std::uint32_t k = s; k < kHidden; k += 8u) {
        acc_c = fmaf(cr[k], cr[k], acc_c);
        acc_m = fmaf(mr[k], mr[k], acc_m);
      }
    }
    s_part[r][s] = acc_c;
    __syncthreads();
    if (s == 0) {
      float tot = 0.0F;
      for (std::uint32_t q = 0; q < 8u; ++q) {
        tot += s_part[r][q];
      }
      s_inv_c[r] = rsqrtf(tot / static_cast<float>(kHidden) + kControlRmsEps);
    }
    __syncthreads();
    s_part[r][s] = acc_m;
    __syncthreads();
    if (s == 0) {
      float tot = 0.0F;
      for (std::uint32_t q = 0; q < 8u; ++q) {
        tot += s_part[r][q];
      }
      s_inv_m[r] = rsqrtf(tot / static_cast<float>(kHidden) + kControlRmsEps);
    }
    __syncthreads();
  }

  inkling2_ctrl_wmma_v8f acc_c = {};
  inkling2_ctrl_wmma_v8f acc_m = {};
  const std::uint32_t wave_r = wave * 16u;
  for (std::uint32_t ck = 0; ck < kK2; ck += 64u) {
    for (std::uint32_t u = 0; u < 8u; ++u) {
      const std::uint32_t e = tid * 8u + u;
      const std::uint32_t rr = e >> 6u;
      const std::uint32_t cc = e & 63u;
      const std::uint32_t t = t0 + rr;
      const std::uint32_t k = ck + cc;
      float v = 0.0F;
      if (t < n) {
        v = (k < kHidden)
                ? cur[static_cast<std::size_t>(t) * kHidden + k]
                : msg[static_cast<std::size_t>(t) * kHidden + (k - kHidden)];
      }
      s_a[rr][cc] = static_cast<__half>(v);
    }
    __syncthreads();
    const bool lower = ck < kHidden;
    for (std::uint32_t st = 0; st < 4u; ++st) {
      const inkling2_ctrl_wmma_v16h a =
          Inkling2CtrlLoadFrag(&s_a[sub][st * 16u]);
      const inkling2_ctrl_wmma_v16h b = Inkling2CtrlLoadFrag(
          down_f16 + static_cast<std::size_t>(wave_r + sub) * kK2 + ck +
          st * 16u);
      if (lower) {
        acc_c = Inkling2CtrlWmma(a, b, acc_c);
      } else {
        acc_m = Inkling2CtrlWmma(a, b, acc_m);
      }
    }
    __syncthreads();
  }

  for (std::uint32_t i = 0; i < 8u; ++i) {
    const std::uint32_t rr = 2u * i + half_id;
    const std::uint32_t t = t0 + rr;
    if (t < n) {
      gate_ranked[static_cast<std::size_t>(t) * kRank + wave_r + sub] =
          s_inv_c[rr] * acc_c[i] + s_inv_m[rr] * acc_m[i];
    }
  }
}

// PrefillControlDownMmaKernel with one read of cur / msg instead of two
// (SUPERROC_INK_CTRL_ONEREAD=1, exact). Same grid, block, LDS tile, WMMA
// chunks and epilogue. Thread (r = tid / 8, s = tid % 8) stages columns
// s, s + 8, .., s + 56 of each 64-column chunk instead of 8s .. 8s + 7, so
// over the 36 chunks of cur (then of msg) it holds k = s, s + 8, s + 16, ..
// in ascending order: the sequence the old kernel's norm loop summed. The
// sums of squares are taken from the staged F32 values (same expression,
// same order, same live-row guard) and reduced after the K loop exactly as
// before, so gate_ranked is bit-identical. Every s_a element gets the same
// F16 value as before; only which thread writes it changes. The next
// chunk's loads are issued before the current chunk's matrix work.
__global__ void PrefillControlDownMma1Kernel(const float* cur,
                                            const float* msg,
                                            const __half* down_f16,
                                            float* gate_ranked,
                                            std::uint32_t n) {
  constexpr std::uint32_t kHidden = 2304u;
  constexpr std::uint32_t kRank = 64u;
  constexpr std::uint32_t kK2 = 2u * kHidden;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t t0 = blockIdx.x * 16u;
  const std::uint32_t r = tid >> 3u;
  const std::uint32_t s = tid & 7u;
  const std::uint32_t t = t0 + r;
  const bool live = t < n;

  __shared__ float s_part[16][8];
  __shared__ float s_inv_c[16];
  __shared__ float s_inv_m[16];
  __shared__ __half s_a[16][64];

  const float* cr = cur + static_cast<std::size_t>(live ? t : 0u) * kHidden;
  const float* mr = msg + static_cast<std::size_t>(live ? t : 0u) * kHidden;
  float sq_c = 0.0F;
  float sq_m = 0.0F;
  float v[8];
  float nv[8];
#pragma unroll
  for (std::uint32_t u = 0; u < 8u; ++u) {
    v[u] = live ? cr[s + 8u * u] : 0.0F;
  }
  inkling2_ctrl_wmma_v8f acc_c = {};
  inkling2_ctrl_wmma_v8f acc_m = {};
  const std::uint32_t wave_r = wave * 16u;
  for (std::uint32_t ck = 0; ck < kK2; ck += 64u) {
    const bool lower = ck < kHidden;
    const std::uint32_t nk = ck + 64u;
    if (nk < kK2) {
      const float* src = nk < kHidden ? cr + nk : mr + (nk - kHidden);
#pragma unroll
      for (std::uint32_t u = 0; u < 8u; ++u) {
        nv[u] = live ? src[s + 8u * u] : 0.0F;
      }
    }
    // The old norm loop's sum compiles to one fused multiply-add per term
    // (acc + x * x, a single rounding); fmaf states that here, where the
    // shared products would otherwise be rounded before the add.
    if (live) {
      if (lower) {
#pragma unroll
        for (std::uint32_t u = 0; u < 8u; ++u) {
          sq_c = fmaf(v[u], v[u], sq_c);
        }
      } else {
#pragma unroll
        for (std::uint32_t u = 0; u < 8u; ++u) {
          sq_m = fmaf(v[u], v[u], sq_m);
        }
      }
    }
#pragma unroll
    for (std::uint32_t u = 0; u < 8u; ++u) {
      s_a[r][s + 8u * u] = static_cast<__half>(v[u]);
    }
    __syncthreads();
    for (std::uint32_t st = 0; st < 4u; ++st) {
      const inkling2_ctrl_wmma_v16h a =
          Inkling2CtrlLoadFrag(&s_a[sub][st * 16u]);
      const inkling2_ctrl_wmma_v16h b = Inkling2CtrlLoadFrag(
          down_f16 + static_cast<std::size_t>(wave_r + sub) * kK2 + ck +
          st * 16u);
      if (lower) {
        acc_c = Inkling2CtrlWmma(a, b, acc_c);
      } else {
        acc_m = Inkling2CtrlWmma(a, b, acc_m);
      }
    }
    __syncthreads();
    if (nk < kK2) {
#pragma unroll
      for (std::uint32_t u = 0; u < 8u; ++u) {
        v[u] = nv[u];
      }
    }
  }

  s_part[r][s] = sq_c;
  __syncthreads();
  if (s == 0) {
    float tot = 0.0F;
    for (std::uint32_t q = 0; q < 8u; ++q) {
      tot += s_part[r][q];
    }
    s_inv_c[r] = rsqrtf(tot / static_cast<float>(kHidden) + kControlRmsEps);
  }
  __syncthreads();
  s_part[r][s] = sq_m;
  __syncthreads();
  if (s == 0) {
    float tot = 0.0F;
    for (std::uint32_t q = 0; q < 8u; ++q) {
      tot += s_part[r][q];
    }
    s_inv_m[r] = rsqrtf(tot / static_cast<float>(kHidden) + kControlRmsEps);
  }
  __syncthreads();

  for (std::uint32_t i = 0; i < 8u; ++i) {
    const std::uint32_t rr = 2u * i + half_id;
    const std::uint32_t tt = t0 + rr;
    if (tt < n) {
      gate_ranked[static_cast<std::size_t>(tt) * kRank + wave_r + sub] =
          s_inv_c[rr] * acc_c[i] + s_inv_m[rr] * acc_m[i];
    }
  }
}

bool InkControlOneReadOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_CTRL_ONEREAD");
    const bool v = e != nullptr && std::strcmp(e, "1") == 0;
    if (v) {
      std::fprintf(stderr, "[ink] one-read control down in use\n");
    }
    return v;
  }();
  return on;
}

// Default = fused kernels; SUPERROC_INK_PF_CONTROL=gemm keeps the old path.
// Non-F32 weights, gate_rank != 64, or odd K fall back to the old path.
inline bool InkControlUseFused(const models::QwenTensorRef& down,
                              const models::QwenTensorRef& gain_ref,
                              const models::QwenTensorRef& forget_ref,
                              std::uint32_t gate_rank, std::size_t hidden) {
  if (gate_rank != 64u || ((2u * hidden) % 4u) != 0u) {
    return false;
  }
  if (down.data == nullptr || gain_ref.data == nullptr ||
      forget_ref.data == nullptr) {
    return false;
  }
  if (down.type != core::GgmlType::kF32 ||
      gain_ref.type != core::GgmlType::kF32 ||
      forget_ref.type != core::GgmlType::kF32) {
    return false;
  }
  const char* e = std::getenv("SUPERROC_INK_PF_CONTROL");
  return e == nullptr || std::strcmp(e, "gemm") != 0;
}

// INKPF Q8 measurement: per-op hipEvent timing for PrefillControl (fused
// norm, 3 F32 batched GEMMs, flat combine). Gated by
// SUPERROC_INK_CONTROL_PROFILE=1; unset (or anything else) = zero behavior
// change: no events, no prints, no extra syncs, and the summary stays zero.
bool InkControlProfileOn() {
  // Read fresh every call (not static): the Q8 test enables the hooks
  // mid-process via setenv after clean profile passes. Host cost only.
  const char* e = std::getenv("SUPERROC_INK_CONTROL_PROFILE");
  return e != nullptr && std::strcmp(e, "1") == 0;
}

enum InkControlEventSlot {
  kXcNorm0 = 0,
  kXcNorm1,
  kXcDown0,
  kXcDown1,
  kXcGain0,
  kXcGain1,
  kXcForget0,
  kXcForget1,
  kXcComb0,
  kXcComb1,
  kXcCount
};

hipEvent_t* InkControlEvents() {
  static hipEvent_t ev[kXcCount] = {nullptr};
  static bool init = false;
  if (!init) {
    for (int i = 0; i < kXcCount; ++i) {
      if (hipEventCreate(&ev[i]) != hipSuccess) {
        ev[i] = nullptr;
      }
    }
    init = true;
  }
  return ev;
}

inline void InkControlRec(int slot, hipStream_t stream) {
  if (InkControlProfileOn()) {
    (void)hipEventRecord(InkControlEvents()[slot], stream);
  }
}

// SUPERROC_INK_CTRL_GFC=0 restores the old GainForget + Combine kernels;
// default (unset/non-"0") fuses gain/forget+combine. Read once.
inline bool InkCtrlGfcOn() {
  static bool init = false;
  static bool on = true;
  if (!init) {
    const char* e = std::getenv("SUPERROC_INK_CTRL_GFC");
    on = (e == nullptr || std::strcmp(e, "0") != 0);
    init = true;
  }
  return on;
}

// separate source and output for cur (src == out keeps today's in-place
// update). Callers pass src = d_hidden on fused no-mix visits whose copies
// went away, else src = out.
void PrefillControl(const models::QwenTensorRef& down,
                    const models::QwenTensorRef& gain_ref,
                    const models::QwenTensorRef& forget_ref,
                    const float* cur_src, float* cur_out,
                    const float* message, std::uint32_t gate_rank,
                    std::size_t hidden, std::uint32_t n, float* gate_pair,
                    float* gate_ranked, float* gain, float* forget,
                    hipStream_t stream) {
  if (n == 0) {
    return;
  }
  // Fused small-GEMM kernels by default; =gemm keeps the old path.
  // The gain+forget fused launch is timed on the gain span; the forget span
  // records back-to-back (zero) so the summary keeps one kernel's cost once.
  const bool fused = InkControlUseFused(down, gain_ref, forget_ref, gate_rank,
                                       hidden);
  if (fused) {
    // opt-in (SUPERROC_INK_CTRL_MMA=1, read once): skip (a) and (b) and
    // run the matrix-unit kernel, which folds the norm in; (c) below is
    // unchanged. Anything unexpected (wrong shapes, no F16 copy) falls back
    // to today's path exactly.
    const bool mma_shapes =
        InkControlMmaOn() && hidden == 2304u && gate_rank == 64u &&
        down.data != nullptr && down.type == core::GgmlType::kF32;
    // the gain/forget MMA path needs F32 gain/forget too; otherwise only
    // the down kernel runs and (c) below stays on the old kernels.
    const bool mma_gf_shapes =
        mma_shapes && gain_ref.data != nullptr &&
        gain_ref.type == core::GgmlType::kF32 &&
        forget_ref.data != nullptr &&
        forget_ref.type == core::GgmlType::kF32;
    const __half* down16 =
        mma_shapes ? InkCtrlF16For(down.data, 64u * (2u * hidden), stream)
                   : nullptr;
    bool mma_gf_done = false;
    if (down16 != nullptr) {
      InkControlRec(kXcNorm0, stream);
      InkControlRec(kXcNorm1, stream);
      InkControlRec(kXcDown0, stream);
      LaunchPrefillControlDownMma(cur_src, message, down16, gate_ranked, n,
                                  static_cast<std::uint32_t>(hidden), stream);
      InkControlRec(kXcDown1, stream);
      if (mma_gf_shapes) {
        const __half* gain16 = InkCtrlF16For(
            gain_ref.data, hidden * 64u, stream);
        const __half* forget16 = InkCtrlF16For(
            forget_ref.data, hidden * 64u, stream);
        if (gain16 != nullptr && forget16 != nullptr) {
          InkControlRec(kXcGain0, stream);
          LaunchPrefillControlGainForgetMma(
              gate_ranked, gain16, forget16, cur_src, cur_out, message, n,
              static_cast<std::uint32_t>(hidden), stream);
          InkControlRec(kXcGain1, stream);
          InkControlRec(kXcForget0, stream);
          InkControlRec(kXcForget1, stream);
          InkControlRec(kXcComb0, stream);
          InkControlRec(kXcComb1, stream);
          mma_gf_done = true;
        }
      }
    } else {
      InkControlRec(kXcNorm0, stream);
      PrefillControlNormKernel<<<n, 256, 0, stream>>>(
          cur_src, message, gate_pair, static_cast<std::uint32_t>(hidden), n,
          kControlRmsEps);
      HIP_CHECK(hipGetLastError());
      InkControlRec(kXcNorm1, stream);
      InkControlRec(kXcDown0, stream);
      LaunchPrefillControlDown(
          gate_pair, static_cast<const float*>(down.data), gate_ranked, n,
          static_cast<std::uint32_t>(2 * hidden), stream);
      InkControlRec(kXcDown1, stream);
    }
    if (!mma_gf_done) {
      InkControlRec(kXcGain0, stream);
      if (InkCtrlGfcOn()) {
        LaunchPrefillControlGainForgetCombine(
            gate_ranked, static_cast<const float*>(gain_ref.data),
            static_cast<const float*>(forget_ref.data), gain, forget, n,
            static_cast<std::uint32_t>(hidden), cur_src, cur_out, message,
            stream);
      } else {
        LaunchPrefillControlGainForget(
            gate_ranked, static_cast<const float*>(gain_ref.data),
            static_cast<const float*>(forget_ref.data), gain, forget, n,
            static_cast<std::uint32_t>(hidden), stream);
      }
      InkControlRec(kXcGain1, stream);
      InkControlRec(kXcForget0, stream);
      InkControlRec(kXcForget1, stream);
      InkControlRec(kXcComb0, stream);
      if (!InkCtrlGfcOn()) {
        LaunchPrefillControlCombine(cur_src, message, gain, forget, cur_out,
                                    static_cast<std::size_t>(n) * hidden,
                                    stream);
      }
      InkControlRec(kXcComb1, stream);
    }
  } else {
    InkControlRec(kXcNorm0, stream);
    PrefillControlNormKernel<<<n, 256, 0, stream>>>(
        cur_src, message, gate_pair, static_cast<std::uint32_t>(hidden), n,
        kControlRmsEps);
    HIP_CHECK(hipGetLastError());
    InkControlRec(kXcNorm1, stream);
    InkControlRec(kXcDown0, stream);
    if (fused) {
      LaunchPrefillControlDown(
          gate_pair, static_cast<const float*>(down.data), gate_ranked, n,
          static_cast<std::uint32_t>(2 * hidden), stream);
    } else {
      PrefillDenseGemm(down, gate_pair, gate_ranked, n, gate_rank,
                       static_cast<std::uint32_t>(2 * hidden), stream,
                       nullptr);
    }
    InkControlRec(kXcDown1, stream);
    InkControlRec(kXcGain0, stream);
    if (fused) {
      LaunchPrefillControlGainForget(
          gate_ranked, static_cast<const float*>(gain_ref.data),
          static_cast<const float*>(forget_ref.data), gain, forget, n,
          static_cast<std::uint32_t>(hidden), stream);
    } else {
      PrefillDenseGemm(gain_ref, gate_ranked, gain, n,
                       static_cast<std::uint32_t>(hidden), gate_rank, stream,
                       nullptr);
    }
    InkControlRec(kXcGain1, stream);
    InkControlRec(kXcForget0, stream);
    if (!fused) {
      PrefillDenseGemm(forget_ref, gate_ranked, forget, n,
                       static_cast<std::uint32_t>(hidden), gate_rank, stream,
                       nullptr);
    }
    InkControlRec(kXcForget1, stream);
    InkControlRec(kXcComb0, stream);
    LaunchPrefillControlCombine(cur_src, message, gain, forget, cur_out,
                                static_cast<std::size_t>(n) * hidden, stream);
    InkControlRec(kXcComb1, stream);
  }
  if (InkControlProfileOn()) {
    if (hipStreamSynchronize(stream) != hipSuccess) {
      throw std::runtime_error("inkling2 control profile sync failed");
    }
    float norm_ms = 0.0F, down_ms = 0.0F, gain_ms = 0.0F, forget_ms = 0.0F,
          comb_ms = 0.0F;
    hipEvent_t* ev = InkControlEvents();
    (void)hipEventElapsedTime(&norm_ms, ev[kXcNorm0], ev[kXcNorm1]);
    (void)hipEventElapsedTime(&down_ms, ev[kXcDown0], ev[kXcDown1]);
    (void)hipEventElapsedTime(&gain_ms, ev[kXcGain0], ev[kXcGain1]);
    (void)hipEventElapsedTime(&forget_ms, ev[kXcForget0], ev[kXcForget1]);
    (void)hipEventElapsedTime(&comb_ms, ev[kXcComb0], ev[kXcComb1]);
    InkpfControlSummary& sum = InkControlSummaryState();
    ++sum.calls;
    sum.norm_ms += norm_ms;
    sum.down_ms += down_ms;
    sum.gain_ms += gain_ms;
    sum.forget_ms += forget_ms;
    sum.combine_ms += comb_ms;
    std::printf(
        "INKPF_CONTROL call=%lld n=%u norm_ms=%.4f down_ms=%.4f "
        "gain_ms=%.4f forget_ms=%.4f combine_ms=%.4f\n",
        sum.calls, n, static_cast<double>(norm_ms),
        static_cast<double>(down_ms), static_cast<double>(gain_ms),
        static_cast<double>(forget_ms), static_cast<double>(comb_ms));
    std::fflush(stdout);
  }
}

}  // namespace

// test hooks (declared in inkling2_prefill.hpp): the (a) row norms, the
// old (b) down kernel, the new fused norm+down launcher, and the F16 weight
// builder the MMA path uses. Same TU as the kernels, so these call them
// directly.
void LaunchPrefillControlNorm(const float* cur, const float* msg,
                              float* gate_pair, std::uint32_t hidden,
                              std::uint32_t n, hipStream_t stream) {
  if (n == 0 || hidden == 0) {
    return;
  }
  PrefillControlNormKernel<<<n, 256, 0, stream>>>(cur, msg, gate_pair, hidden,
                                                  n, kControlRmsEps);
  HIP_CHECK(hipGetLastError());
}

void LaunchPrefillControlDownOld(const float* gate_pair, const float* down_w,
                                 float* gate_ranked, std::uint32_t n,
                                 std::uint32_t k2h, hipStream_t stream) {
  LaunchPrefillControlDown(gate_pair, down_w, gate_ranked, n, k2h, stream);
}

void LaunchPrefillControlDownMma(const float* cur, const float* msg,
                                 const void* down_f16, float* gate_ranked,
                                 std::uint32_t n, std::uint32_t hidden,
                                 hipStream_t stream) {
  if (n == 0) {
    return;
  }
  if (hidden != 2304u) {
    throw std::runtime_error("inkling2 control MMA: hidden must be 2304");
  }
  if (down_f16 == nullptr) {
    throw std::runtime_error("inkling2 control MMA: null down_f16");
  }
  const std::uint32_t blocks = (n + 15u) / 16u;
  if (InkControlOneReadOn()) {
    PrefillControlDownMma1Kernel<<<blocks, 128, 0, stream>>>(
        cur, msg, static_cast<const __half*>(down_f16), gate_ranked, n);
  } else {
    PrefillControlDownMmaKernel<<<blocks, 128, 0, stream>>>(
        cur, msg, static_cast<const __half*>(down_f16), gate_ranked, n);
  }
  HIP_CHECK(hipGetLastError());
}

void LaunchPrefillControlDownMmaForm(const float* cur, const float* msg,
                                     const void* down_f16, float* gate_ranked,
                                     std::uint32_t n, bool one_read,
                                     hipStream_t stream) {
  if (n == 0) {
    return;
  }
  if (down_f16 == nullptr) {
    throw std::runtime_error("inkling2 control MMA: null down_f16");
  }
  const std::uint32_t blocks = (n + 15u) / 16u;
  if (one_read) {
    PrefillControlDownMma1Kernel<<<blocks, 128, 0, stream>>>(
        cur, msg, static_cast<const __half*>(down_f16), gate_ranked, n);
  } else {
    PrefillControlDownMmaKernel<<<blocks, 128, 0, stream>>>(
        cur, msg, static_cast<const __half*>(down_f16), gate_ranked, n);
  }
  HIP_CHECK(hipGetLastError());
}

const void* Inkling2CtrlWeightF16(const void* f32_dev, std::size_t n,
                                  hipStream_t stream) {
  return InkCtrlF16For(f32_dev, n, stream);
}

// test hook: the fused old kernel (gain/forget<true> + combine), reached
// through a distinct name (the launcher above has internal linkage).
void LaunchPrefillControlGainForgetCombineRef(
    const float* gate_ranked, const float* gain_w, const float* forget_w,
    float* gain, float* forget, std::uint32_t n, std::uint32_t hidden,
    const float* cur_src, float* cur_out, const float* msg,
    hipStream_t stream) {
  LaunchPrefillControlGainForgetCombine(gate_ranked, gain_w, forget_w, gain,
                                       forget, n, hidden, cur_src, cur_out,
                                       msg, stream);
}

// gain/forget + combine on the matrix units (same SUPERROC_INK_CTRL_MMA=1
// switch). One block of 128 threads (4 waves) per (16 rows t, 64 channels c);
// grid = (ceil(2304/64), ceil(n/16)). The block stages gate_ranked rows
// (16 x 64 F32 -> f16) in LDS once; wave w owns c = c0 + 16w .. +15 and does
// 4 WMMAs for gain (K = 64) and 4 for forget, B rows from gain_f16 /
// forget_f16 row c. Epilogue in the accumulator layout: for each (t, c) the
// wave holds, cur[t][c] = (cur - tanhf(af) * cur) + tanhf(ag) * msg (the
// exact combine expression of (c)). No gain/forget buffers are written.
// Rows t >= n load zeros, no store.
__global__ void PrefillControlGainForgetMmaKernel(const float* gate_ranked,
                                                 const __half* gain_f16,
                                                 const __half* forget_f16,
                                                 float* cur_out,
                                                 const float* cur_src,
                                                 const float* msg,
                                                 std::uint32_t n) {
  constexpr std::uint32_t kHidden = 2304u;
  constexpr std::uint32_t kRank = 64u;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t c0 = blockIdx.x * 64u;
  const std::uint32_t t0 = blockIdx.y * 16u;

  __shared__ __half s_gr[16][64];

  for (std::uint32_t u = 0; u < 8u; ++u) {
    const std::uint32_t e = tid * 8u + u;
    const std::uint32_t rr = e >> 6u;
    const std::uint32_t cc = e & 63u;
    const std::uint32_t t = t0 + rr;
    float v = 0.0F;
    if (t < n) {
      v = gate_ranked[static_cast<std::size_t>(t) * kRank + cc];
    }
    s_gr[rr][cc] = static_cast<__half>(v);
  }
  __syncthreads();

  inkling2_ctrl_wmma_v8f acc_g = {};
  inkling2_ctrl_wmma_v8f acc_f = {};
  const std::uint32_t c_wave = c0 + wave * 16u;
  for (std::uint32_t st = 0; st < 4u; ++st) {
    const inkling2_ctrl_wmma_v16h a =
        Inkling2CtrlLoadFrag(&s_gr[sub][st * 16u]);
    const inkling2_ctrl_wmma_v16h bg = Inkling2CtrlLoadFrag(
        gain_f16 + static_cast<std::size_t>(c_wave + sub) * kRank + st * 16u);
    const inkling2_ctrl_wmma_v16h bf = Inkling2CtrlLoadFrag(
        forget_f16 + static_cast<std::size_t>(c_wave + sub) * kRank + st * 16u);
    acc_g = Inkling2CtrlWmma(a, bg, acc_g);
    acc_f = Inkling2CtrlWmma(a, bf, acc_f);
  }

  for (std::uint32_t i = 0; i < 8u; ++i) {
    const std::uint32_t rr = 2u * i + half_id;
    const std::uint32_t t = t0 + rr;
    const std::uint32_t c = c_wave + sub;
    if (t < n && c < kHidden) {
      const std::size_t idx = static_cast<std::size_t>(t) * kHidden + c;
      const float f = tanhf(acc_f[i]);
      const float g = tanhf(acc_g[i]);
      cur_out[idx] = (cur_src[idx] - f * cur_src[idx]) + g * msg[idx];
    }
  }
}

void LaunchPrefillControlGainForgetMma(const float* gate_ranked,
                                      const void* gain_f16,
                                      const void* forget_f16,
                                      const float* cur_src, float* cur_out,
                                      const float* msg, std::uint32_t n,
                                      std::uint32_t hidden,
                                      hipStream_t stream) {
  if (n == 0) {
    return;
  }
  if (hidden != 2304u) {
    throw std::runtime_error("inkling2 control MMA: hidden must be 2304");
  }
  if (gate_ranked == nullptr || gain_f16 == nullptr || forget_f16 == nullptr ||
      cur_src == nullptr || cur_out == nullptr || msg == nullptr) {
    throw std::runtime_error("inkling2 control MMA: null gain/forget pointer");
  }
  const dim3 blocks((2304u + 63u) / 64u, (n + 15u) / 16u);
  PrefillControlGainForgetMmaKernel<<<blocks, 128, 0, stream>>>(
      gate_ranked, static_cast<const __half*>(gain_f16),
      static_cast<const __half*>(forget_f16), cur_out, cur_src, msg, n);
  HIP_CHECK(hipGetLastError());
}

// The three attention-prologue launchers, exposed for the exact test
// (declared in inkling2_prefill.hpp). Bodies are verbatim moves.
void LaunchPrefillL2Clip(const float* x, const float* scale, float* out,
                         std::uint32_t heads, std::uint32_t head_dim,
                         std::uint32_t n, float threshold,
                         hipStream_t stream) {
  if (n == 0 || heads == 0) {
    return;
  }
  PrefillL2ClipKernel<<<n * heads, 256, 0, stream>>>(x, scale, out, head_dim,
                                                     heads, n, threshold);
  HIP_CHECK(hipGetLastError());
}

void LaunchPrefillPerHeadRmsNorm(const float* x, float* out,
                                  std::uint32_t heads, std::uint32_t head_dim,
                                  std::uint32_t n, float eps,
                                  hipStream_t stream) {
  if (n == 0 || heads == 0) {
    return;
  }
  PrefillPerHeadRmsNormKernel<<<n * heads, 256, 0, stream>>>(
      x, out, head_dim, heads, n, eps);
  HIP_CHECK(hipGetLastError());
}

void LaunchPrefillScaleByTau(float* x, const float* taus, std::uint32_t dim,
                             std::uint32_t n, hipStream_t stream) {
  if (n == 0 || dim == 0) {
    return;
  }
  const std::size_t total = static_cast<std::size_t>(n) * dim;
  const std::uint32_t threads = 256;
  const std::uint32_t blocks =
      static_cast<std::uint32_t>((total + threads - 1) / threads);
  PrefillScaleByTauKernel<<<blocks, threads, 0, stream>>>(x, taus, dim, n);
  HIP_CHECK(hipGetLastError());
}

// One fused attention prologue (q clip, k clip, v per-head RMS, rel
// clip, tau scale on q and rel), bit-identical to the six launches above.
// Each block serves G = 256 / W jobs of ONE segment (segments in block
// order: q-clip [n*heads jobs, W = head_dim], k-clip [n*kv_heads, W =
// head_dim], v-rms [n*kv_heads, W = head_dim], rel-clip [n*heads, W =
// rel_dims]); thread i: g = i / W, lane = i % W, job = block_job0 + g.
// Per job EXACTLY the original arithmetic: the clip's v * factor (+ tau as a
// second multiply, like ScaleByTau) and the RMS norm's x * inv. The W-lane
// tree (strides W/2 .. 1) gives the same float as the original 256-lane
// tree: the wider strides only add exact +0.0F to nonnegative partial sums.
// Jobs past the segment end write s = 0 and store nothing, but still run
// every __syncthreads. In place like the originals.
__global__ void PrefillAttnPrologueKernel(
    float* q, const float* q_scale, float* k, float* v, float* rel,
    const float* rel_scale, const float* taus, std::uint32_t n,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_dims, float qk_clip, float rel_clip, float eps,
    std::uint32_t blocks_q, std::uint32_t blocks_qk,
    std::uint32_t blocks_qkv) {
  __shared__ float s_red[256];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t b = blockIdx.x;
  std::uint32_t seg = 3;
  std::uint32_t W = rel_dims;
  std::uint32_t job0 = (b - blocks_qkv) * (256u / rel_dims);
  std::uint32_t jobs = n * heads;
  if (b < blocks_q) {
    seg = 0;
    W = head_dim;
    job0 = b * (256u / head_dim);
  } else if (b < blocks_qk) {
    seg = 1;
    W = head_dim;
    job0 = (b - blocks_q) * (256u / head_dim);
    jobs = n * kv_heads;
  } else if (b < blocks_qkv) {
    seg = 2;
    W = head_dim;
    job0 = (b - blocks_qk) * (256u / head_dim);
    jobs = n * kv_heads;
  }
  const std::uint32_t g = tid / W;
  const std::uint32_t lane = tid % W;
  const std::uint32_t job = job0 + g;
  const bool valid = job < jobs;
  std::uint32_t head_count = heads;
  std::uint32_t width = (seg == 3) ? rel_dims : head_dim;
  float* x = rel;
  const float* scale = rel_scale;
  float threshold = rel_clip;
  if (seg == 0) {
    x = q;
    scale = q_scale;
    threshold = qk_clip;
  } else if (seg == 1) {
    x = k;
    scale = nullptr;
    threshold = qk_clip;
    head_count = kv_heads;
  } else if (seg == 2) {
    x = v;
    head_count = kv_heads;
  }
  const std::uint32_t h = job % head_count;
  const std::uint32_t t = job / head_count;
  const std::size_t base =
      (static_cast<std::size_t>(t) * head_count + h) * width;
  const std::size_t sbase = static_cast<std::size_t>(h) * width;
  float vv = 0.0F;
  float acc = 0.0F;
  if (valid) {
    vv = x[base + lane];
    if (seg == 2) {
      acc += vv * vv;
    } else {
      vv = vv * (scale != nullptr ? scale[sbase + lane] : 1.0F);
      acc += vv * vv;
    }
  }
  s_red[tid] = acc;
  const std::uint32_t goff = g * W;
  for (std::uint32_t stride = W / 2; stride > 0; stride >>= 1) {
    __syncthreads();
    if (lane < stride) {
      s_red[goff + lane] += s_red[goff + lane + stride];
    }
  }
  __syncthreads();
  const float total = s_red[goff];
  if (valid) {
    if (seg == 2) {
      const float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);
      x[base + lane] = vv * inv;
    } else {
      const float norm = sqrtf(total) + 1e-6F;
      const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
      float o = vv * factor;
      if (taus != nullptr && (seg == 0 || seg == 3)) {
        o *= taus[t];
      }
      x[base + lane] = o;
    }
  }
}

// Wave form of PrefillAttnPrologueKernel for head_dim 128 and rel_dims 16
// (SUPERROC_INK_PF_PROLOGUE_WAVE=1). One 32-lane wave per 128-wide job,
// two jobs per wave for the 16-wide rel segment; no LDS, no barriers.
// Lane i of a 128-wide job holds the squares a_j of elements i + 32 j. The
// block tree's strides 64 and 32 become (a0 + a2) + (a1 + a3), and strides
// 16 .. 1 are the same adds through __shfl_down: every partial sum is the
// one the block tree forms, in the same order, so the total and every
// stored value are bit-identical to the block kernel's. Contraction is off
// for the squares and sums, so no multiply fuses into an add here (the
// block kernel's LDS round trips keep them apart there).
constexpr std::uint32_t kPrologueWaveDim = 128;
constexpr std::uint32_t kPrologueWaveRel = 16;

__device__ __forceinline__ void PrologueWaveStore(
    float* x, std::size_t base, std::uint32_t idx, float vv, float total,
    bool rms, std::uint32_t head_dim, float eps, float threshold,
    const float* taus, std::uint32_t t, bool use_tau) {
  if (rms) {
    // head_dim arrives at run time, as in the block kernel: a constant
    // divisor would compile to another division sequence.
    const float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);
    x[base + idx] = vv * inv;
  } else {
    const float norm = sqrtf(total) + 1e-6F;
    const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
    float o = vv * factor;
    if (use_tau) {
      o *= taus[t];
    }
    x[base + idx] = o;
  }
}

__global__ void PrefillAttnPrologueWaveKernel(
    float* q, const float* q_scale, float* k, float* v, float* rel,
    const float* rel_scale, const float* taus, std::uint32_t n,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    float qk_clip, float rel_clip, float eps, std::uint32_t blocks_q,
    std::uint32_t blocks_qk, std::uint32_t blocks_qkv) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  const std::uint32_t b = blockIdx.x;
  if (b >= blocks_qkv) {
    // rel: two 16-wide jobs per wave, 16 per block.
    const std::uint32_t half = lane >> 4u;
    const std::uint32_t sub = lane & 15u;
    const std::uint32_t job = (b - blocks_qkv) * 16u + wave * 2u + half;
    const bool valid = job < n * heads;
    const std::uint32_t h = job % heads;
    const std::uint32_t t = job / heads;
    const std::size_t base =
        (static_cast<std::size_t>(t) * heads + h) * kPrologueWaveRel;
    float vv = 0.0F;
    float acc = 0.0F;
    {
#pragma clang fp contract(off)
      if (valid) {
        vv = rel[base + sub];
        vv = vv *
             rel_scale[static_cast<std::size_t>(h) * kPrologueWaveRel + sub];
        acc = vv * vv;
      }
#pragma unroll
      for (std::uint32_t stride = 8; stride > 0; stride >>= 1) {
        acc = acc + __shfl_down(acc, static_cast<int>(stride), 32);
      }
    }
    const float total = __shfl(acc, static_cast<int>(half * 16u), 32);
    if (valid) {
      PrologueWaveStore(rel, base, sub, vv, total, false, head_dim, eps,
                        rel_clip, taus, t, taus != nullptr);
    }
    return;
  }
  // q / k / v: one 128-wide job per wave, 8 per block.
  std::uint32_t seg = 0;
  std::uint32_t job0 = b * 8u;
  std::uint32_t jobs = n * heads;
  std::uint32_t head_count = heads;
  float* x = q;
  const float* scale = q_scale;
  if (b >= blocks_qk) {
    seg = 2;
    job0 = (b - blocks_qk) * 8u;
    jobs = n * kv_heads;
    head_count = kv_heads;
    x = v;
    scale = nullptr;
  } else if (b >= blocks_q) {
    seg = 1;
    job0 = (b - blocks_q) * 8u;
    jobs = n * kv_heads;
    head_count = kv_heads;
    x = k;
    scale = nullptr;
  }
  const std::uint32_t job = job0 + wave;
  if (job >= jobs) {
    return;
  }
  const std::uint32_t h = job % head_count;
  const std::uint32_t t = job / head_count;
  const std::size_t base =
      (static_cast<std::size_t>(t) * head_count + h) * kPrologueWaveDim;
  const std::size_t sbase = static_cast<std::size_t>(h) * kPrologueWaveDim;
  float vv[4];
  float s = 0.0F;
  {
#pragma clang fp contract(off)
    float a[4];
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const std::uint32_t idx = lane + 32u * j;
      float x0 = x[base + idx];
      if (seg != 2) {
        x0 = x0 * (scale != nullptr ? scale[sbase + idx] : 1.0F);
      }
      vv[j] = x0;
      a[j] = x0 * x0;
    }
    // strides 64 and 32 of the block tree, then 16 .. 1.
    s = (a[0] + a[2]) + (a[1] + a[3]);
#pragma unroll
    for (std::uint32_t stride = 16; stride > 0; stride >>= 1) {
      s = s + __shfl_down(s, static_cast<int>(stride), 32);
    }
  }
  const float total = __shfl(s, 0, 32);
  const float threshold = qk_clip;
#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    PrologueWaveStore(x, base, lane + 32u * j, vv[j], total, seg == 2,
                      head_dim, eps, threshold, taus, t,
                      taus != nullptr && seg == 0);
  }
}

bool InkPfPrologueWaveOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_PF_PROLOGUE_WAVE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

bool LaunchPrefillAttnPrologueWave(float* q, const float* q_scale, float* k,
                                   float* v, float* rel,
                                   const float* rel_scale,
                                   const float* taus_or_null, std::uint32_t n,
                                   std::uint32_t heads, std::uint32_t kv_heads,
                                   std::uint32_t head_dim,
                                   std::uint32_t rel_dims, float qk_clip,
                                   float rel_clip, float eps,
                                   hipStream_t stream, bool kv_in_conv) {
  if (n == 0 || heads == 0 || kv_heads == 0 ||
      head_dim != kPrologueWaveDim || rel_dims != kPrologueWaveRel) {
    return false;
  }
  const std::uint32_t wq = (n * heads + 7u) / 8u;
  const std::uint32_t wkv = kv_in_conv ? 0u : (n * kv_heads + 7u) / 8u;
  const std::uint32_t wr = (n * heads + 15u) / 16u;
  PrefillAttnPrologueWaveKernel<<<wq + wkv + wkv + wr, 256, 0, stream>>>(
      q, q_scale, k, v, rel, rel_scale, taus_or_null, n, heads, kv_heads,
      head_dim, qk_clip, rel_clip, eps, wq, wq + wkv, wq + wkv + wkv);
  HIP_CHECK(hipGetLastError());
  return true;
}

void LaunchPrefillAttnPrologue(float* q, const float* q_scale, float* k,
                               float* v, float* rel, const float* rel_scale,
                               const float* taus_or_null, std::uint32_t n,
                               std::uint32_t heads, std::uint32_t kv_heads,
                               std::uint32_t head_dim, std::uint32_t rel_dims,
                               float qk_clip, float rel_clip, float eps,
                               hipStream_t stream, bool kv_in_conv) {
  if (n == 0 || heads == 0 || kv_heads == 0) {
    return;
  }
  if (head_dim == 0 || head_dim > 256 || rel_dims == 0 || rel_dims > 256 ||
      256 % head_dim != 0 || 256 % rel_dims != 0) {
    // Degenerate widths: keep today's six launches bit-identical (the k / v
    // two only when the conv epilogue did not already run them).
    LaunchPrefillL2Clip(q, q_scale, q, heads, head_dim, n, qk_clip, stream);
    if (!kv_in_conv) {
      LaunchPrefillL2Clip(k, nullptr, k, kv_heads, head_dim, n, qk_clip,
                          stream);
      LaunchPrefillPerHeadRmsNorm(v, v, kv_heads, head_dim, n, eps, stream);
    }
    LaunchPrefillL2Clip(rel, rel_scale, rel, heads, rel_dims, n, rel_clip,
                        stream);
    if (taus_or_null != nullptr) {
      LaunchPrefillScaleByTau(q, taus_or_null, heads * head_dim, n, stream);
      LaunchPrefillScaleByTau(rel, taus_or_null, heads * rel_dims, n,
                              stream);
    }
    return;
  }
  if (InkPfPrologueWaveOn() &&
      LaunchPrefillAttnPrologueWave(q, q_scale, k, v, rel, rel_scale,
                                    taus_or_null, n, heads, kv_heads,
                                    head_dim, rel_dims, qk_clip, rel_clip,
                                    eps, stream, kv_in_conv)) {
    return;
  }
  const std::uint32_t g_qkv = 256u / head_dim;
  const std::uint32_t g_rel = 256u / rel_dims;
  const std::uint32_t jobs_q = n * heads;
  const std::uint32_t jobs_kv = n * kv_heads;
  const std::uint32_t blocks_q = (jobs_q + g_qkv - 1) / g_qkv;
  // K/V conv fusion: with the k clip / v RMS in the K/V conv epilogue the k / v segments
  // are empty (the kernel's seg 1 / 2 block ranges) and only q / rel run.
  const std::uint32_t blocks_k =
      kv_in_conv ? 0u : (jobs_kv + g_qkv - 1) / g_qkv;
  const std::uint32_t blocks_v = blocks_k;
  const std::uint32_t blocks_r = (jobs_q + g_rel - 1) / g_rel;
  PrefillAttnPrologueKernel<<<blocks_q + blocks_k + blocks_v + blocks_r, 256,
                              0, stream>>>(
      q, q_scale, k, v, rel, rel_scale, taus_or_null, n, heads, kv_heads,
      head_dim, rel_dims, qk_clip, rel_clip, eps, blocks_q, blocks_q + blocks_k,
      blocks_q + blocks_k + blocks_v);
  HIP_CHECK(hipGetLastError());
}

bool InkPfPrologueOn() {
  static const bool on = [] {
    // The fused attention prologue is the default;
    // SUPERROC_INK_PF_PROLOGUE=0 keeps the six launches.
    const char* e = std::getenv("SUPERROC_INK_PF_PROLOGUE");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

// One non-blocking side stream plus reusable no-timing events, created
// once per process. The q/rel/sink/gate projections (none use global scratch
// or stream-keyed buffers) run there; the main stream keeps k/v, the K/V convs, and
// everything else. Event chain per visit: E0 (main, after the F16 copies) ->
// side q/rel/sink -> E1 (side) -> main waits E1 before the prologue; side
// gate -> E2 (side) -> main waits E2 before SigmoidMul. The chain is total
// across visits (each E0 is recorded after the previous E2 wait), so the
// reused events never alias live work.
struct InkPfSideState {
  hipStream_t stream = nullptr;
  hipEvent_t e0 = nullptr;
  hipEvent_t e1 = nullptr;
  hipEvent_t e2 = nullptr;
};

InkPfSideState& InkPfSideStateGet() {
  static InkPfSideState state;
  return state;
}

bool InkPfSideEnsure() {
  static std::once_flag flag;
  static bool ok = false;
  std::call_once(flag, [] {
    InkPfSideState& st = InkPfSideStateGet();
    ok = (hipStreamCreateWithFlags(&st.stream, hipStreamNonBlocking) ==
          hipSuccess) &&
         (hipEventCreateWithFlags(&st.e0, hipEventDisableTiming) ==
          hipSuccess) &&
         (hipEventCreateWithFlags(&st.e1, hipEventDisableTiming) ==
          hipSuccess) &&
         (hipEventCreateWithFlags(&st.e2, hipEventDisableTiming) ==
          hipSuccess);
  });
  return ok;
}

bool InkPfSideOn() {
  static const bool on = [] {
    // The P-side projections on the side stream are the default;
    // SUPERROC_INK_PF_SIDE=0 keeps everything on the main stream.
    const char* e = std::getenv("SUPERROC_INK_PF_SIDE");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

// LDS-tiled F32 router GEMM for hidden = 2304, experts = 128:
// Y[b][m] = sum_k X[b][k] * W[m][k]. Block (bx, by) computes tokens
// [by*TB, +TB) x experts [bx*TE, +TE). Each of the 18 K steps stages the
// TB X float4s and TE W float4s for this lane set in LDS (double-buffered,
// one __syncthreads per step); each thread then accumulates its owned
// outputs from LDS with the same a-times-x expression, operand order and
// ascending i order as BatchedGEMMKernel<4u>, then the same 16/8/4/2/1
// shuffle tree; lane 0 stores. Bit-identical to LaunchBatchedGEMM(F32).
template <int TB, int TE>
__global__ void InkRouterTiledF32Kernel(const float* w, const float* x,
                                       float* y, std::uint32_t n) {
  constexpr std::uint32_t kIters = 18;  // 2304 / 4 / 32
  constexpr std::uint32_t kM = 128;
  constexpr int kTokensPerWave = TB / 4;
  constexpr int kExpertsPerWave = TE / 2;
  static_assert(TB % 4 == 0, "TB must split into 4 token quarters");
  static_assert(TE % 2 == 0, "TE must split into 2 expert halves");
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;  // 0..7
  const std::uint32_t tq = wave & 3u;            // token quarter 0..3
  const std::uint32_t eh = wave >> 2u;           // expert half 0..1
  const std::uint32_t tok_base =
      blockIdx.y * static_cast<std::uint32_t>(TB) + tq * kTokensPerWave;
  const std::uint32_t exp_base =
      blockIdx.x * static_cast<std::uint32_t>(TE) + eh * kExpertsPerWave;
  __shared__ float4 xs[2][TB][32];
  __shared__ float4 ws[2][TE][32];
  const float4 kZero = {0.0F, 0.0F, 0.0F, 0.0F};
  float acc[kTokensPerWave][kExpertsPerWave] = {};
  // Cooperative staging: slot (row, ln) is written by thread j = row*32+ln
  // (mod 256), whose lane is ln, so the loader reads its own float4 index.
  // Tokens past n load zeros and their outputs are never stored.
  for (int j = static_cast<int>(threadIdx.x); j < TB * 32; j += 256) {
    const std::uint32_t t = static_cast<std::uint32_t>(j) >> 5u;
    const std::uint32_t ln = static_cast<std::uint32_t>(j) & 31u;
    const std::uint32_t b = blockIdx.y * static_cast<std::uint32_t>(TB) + t;
    xs[0][t][ln] = (b < n) ? reinterpret_cast<const float4*>(
                                  x + static_cast<std::size_t>(b) * 2304u)[ln]
                            : kZero;
  }
  for (int j = static_cast<int>(threadIdx.x); j < TE * 32; j += 256) {
    const std::uint32_t e = static_cast<std::uint32_t>(j) >> 5u;
    const std::uint32_t ln = static_cast<std::uint32_t>(j) & 31u;
    const std::uint32_t m = blockIdx.x * static_cast<std::uint32_t>(TE) + e;
    ws[0][e][ln] = reinterpret_cast<const float4*>(
        w + static_cast<std::size_t>(m) * 2304u)[ln];
  }
#pragma unroll 1
  for (std::uint32_t s = 0; s < kIters; ++s) {
    // Publishes step s (preloaded for s = 0, staged below for s > 0) and
    // completes the previous step's reads before its buffer is reused.
    __syncthreads();
    const int buf = static_cast<int>(s & 1u);
    if (s + 1u < kIters) {
      const int nxt = static_cast<int>((s + 1u) & 1u);
      const std::uint32_t vi = lane + 32u * (s + 1u);
      for (int j = static_cast<int>(threadIdx.x); j < TB * 32; j += 256) {
        const std::uint32_t t = static_cast<std::uint32_t>(j) >> 5u;
        const std::uint32_t ln = static_cast<std::uint32_t>(j) & 31u;
        const std::uint32_t b = blockIdx.y * static_cast<std::uint32_t>(TB) + t;
        xs[nxt][t][ln] =
            (b < n) ? reinterpret_cast<const float4*>(
                          x + static_cast<std::size_t>(b) * 2304u)[vi]
                    : kZero;
      }
      for (int j = static_cast<int>(threadIdx.x); j < TE * 32; j += 256) {
        const std::uint32_t e = static_cast<std::uint32_t>(j) >> 5u;
        const std::uint32_t ln = static_cast<std::uint32_t>(j) & 31u;
        const std::uint32_t m = blockIdx.x * static_cast<std::uint32_t>(TE) + e;
        ws[nxt][e][ln] = reinterpret_cast<const float4*>(
            w + static_cast<std::size_t>(m) * 2304u)[vi];
      }
    }
    for (int t = 0; t < kTokensPerWave; ++t) {
      for (int e = 0; e < kExpertsPerWave; ++e) {
        const float4 a = ws[buf][eh * kExpertsPerWave + e][lane];
        const float4 xv = xs[buf][tq * kTokensPerWave + t][lane];
        acc[t][e] +=
            (a.x * xv.x) + (a.y * xv.y) + (a.z * xv.z) + (a.w * xv.w);
      }
    }
  }
  for (int t = 0; t < kTokensPerWave; ++t) {
    for (int e = 0; e < kExpertsPerWave; ++e) {
      float dot = acc[t][e];
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor(dot, off);
      }
      if (lane == 0) {
        const std::uint32_t b = tok_base + static_cast<std::uint32_t>(t);
        if (b < n) {
          y[static_cast<std::size_t>(b) * kM + exp_base +
            static_cast<std::uint32_t>(e)] = dot;
        }
      }
    }
  }
}

// Defaults from the tile sweep (16x16 measured fastest):
// kInkRouterTileTB/TE = the winning tile; kInkRouterDefaultOn = false would keep
// the old BatchedGEMM call.
constexpr int kInkRouterTileTB = 16;
constexpr int kInkRouterTileTE = 16;
constexpr bool kInkRouterDefaultOn = true;

void LaunchInkRouterTiledF32(const float* w, const float* x, float* y,
                             std::uint32_t n, hipStream_t stream) {
  if (n == 0) {
    return;
  }
  // SUPERROC_INK_ROUTER_TILE picks <TB>x<TE>; unset = the compiled default
  // below. Read fresh every call so one process can sweep without rebuilding.
  int TB = kInkRouterTileTB;
  int TE = kInkRouterTileTE;
  if (const char* env = std::getenv("SUPERROC_INK_ROUTER_TILE")) {
    if (std::strcmp(env, "16x16") == 0) {
      TB = 16;
      TE = 16;
    } else if (std::strcmp(env, "16x32") == 0) {
      TB = 16;
      TE = 32;
    } else if (std::strcmp(env, "32x16") == 0) {
      TB = 32;
      TE = 16;
    }
  }
  const unsigned int gx =
      static_cast<unsigned int>((128u + static_cast<unsigned int>(TE) - 1u) /
                                static_cast<unsigned int>(TE));
  const unsigned int gy = static_cast<unsigned int>(
      (n + static_cast<unsigned int>(TB) - 1u) /
      static_cast<unsigned int>(TB));
  if (TB == 16 && TE == 16) {
    InkRouterTiledF32Kernel<16, 16>
        <<<dim3(gx, gy), 256, 0, stream>>>(w, x, y, n);
  } else if (TB == 16 && TE == 32) {
    InkRouterTiledF32Kernel<16, 32>
        <<<dim3(gx, gy), 256, 0, stream>>>(w, x, y, n);
  } else {
    InkRouterTiledF32Kernel<32, 16>
        <<<dim3(gx, gy), 256, 0, stream>>>(w, x, y, n);
  }
  HIP_CHECK(hipGetLastError());
}

namespace {
// Q4 per-op dump: one snapshot stage (last row) of the armed slot. No-op
// unless the walk reached the armed slot.
inline void SnapOpStage(const Inkling2OpDumpSink& sink, bool armed, int stage,
                        const float* src, std::uint32_t pitch,
                        std::uint32_t count, hipStream_t stream) {
  if (!armed) {
    return;
  }
  LaunchInkling2OpSnap(
      src, pitch, sink.row,
      sink.base + static_cast<std::size_t>(stage) * sink.stage_dim, count,
      stream);
}

inline void SnapOpIdsStage(const Inkling2OpDumpSink& sink, bool armed,
                           int stage, const int* src, std::uint32_t pitch,
                           std::uint32_t count, hipStream_t stream) {
  if (!armed) {
    return;
  }
  LaunchInkling2OpSnapIds(
      src, pitch, sink.row,
      sink.base + static_cast<std::size_t>(stage) * sink.stage_dim, count,
      stream);
}
}  // namespace

InkpfControlSummary& InkControlSummaryState() {
  static InkpfControlSummary state;
  return state;
}

void InkpfControlSummaryReset() {
  InkControlSummaryState() = InkpfControlSummary();
}

InkpfControlSummary InkpfControlSummaryGet() {
  return InkControlSummaryState();
}

// F16 routed gate/up for the Inkling MoE (the superroc_fp4_moe_prefill_situ_ex
// hook). ExpertCounts -> host tile map (the executor.cpp BuildRoutedMap loop:
// for e: for j < ceil(counts[e] / tile_rows): tiles.push(e | (j << 16))) ->
// RoutedCompact -> InkRowsToPosKernel (compacted row -> group POSITION via
// token_slots; RoutedF16Gemm skips rows whose rows_out < 0) ->
// NarrowActivations (x -> F16 once) -> RoutedF16Gemm over the merged gate_up
// stack (m2 = 2*n_ff, row_group 1, F32 out). Every stage runs on the null
// stream; the two small host round-trips are synchronous hipMemcpy calls.
namespace {

bool InkMoeF16On() {
  static const bool on = [] {
    // F16 routed gate/up is the default (PPL gate passed: on/off =
    // 0.9990); SUPERROC_INK_MOE_F16=0 restores the W8A8 path.
    const char* e = std::getenv("SUPERROC_INK_MOE_F16");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

std::uint32_t InkMoeF16TileRows() {
  static const std::uint32_t tr = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_F16_TR");
    if (e != nullptr) {
      if (std::strcmp(e, "16") == 0) return 16u;
      if (std::strcmp(e, "48") == 0) return 48u;
      // 128 feeds each decoded expert weight to twice the tokens per tile
      // (the paired gate/up and the down GEMM both accept it).
      if (std::strcmp(e, "128") == 0) return 128u;
    }
    return 64u;
  }();
  return tr;
}

int InkMoeF16BM() {
  static const int bm = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_F16_BM");
    if (e != nullptr && std::strcmp(e, "256") == 0) return 256;
    return 128;
  }();
  return bm;
}

// 0 = off, 1 = gate/up and down, 2 = down only.
int InkMoeF16RegW() {
  static const int v = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_F16_REGW");
    if (e == nullptr) return 0;
    if (std::strcmp(e, "1") == 0) return 1;
    if (std::strcmp(e, "down") == 0) return 2;
    return 0;
  }();
  return v;
}

__global__ void InkRowsToPosKernel(const int* __restrict__ rows_slot,
                                   const int* __restrict__ token_slots,
                                   int* __restrict__ rows_pos, int n,
                                   int slots) {
  const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r < n) {
    // Rows at or beyond the running total (pad_bounds[n_expert]) were never
    // written by RoutedCompact (realloc garbage or stale rows): force them to
    // -1 along with the padding so no token_slots read or GEMM scatter can
    // go out of range. Live rows always have 0 <= slot < slots.
    const int s = rows_slot[r];
    rows_pos[r] = (s < 0 || s >= slots) ? -1 : token_slots[s];
  }
}

// Elementwise merged-output SITU over slot-major rows:
// i in [0, slots * n_ff), t = i / n_ff, j = i % n_ff,
// g = gu[t * 2*n_ff + j], u = gu[t * 2*n_ff + n_ff + j], then the SAME four
// lines as SituMergedKernel (same expressions, same order); the F32 result
// is narrowed to F16 on the spot (this equals NarrowActivations of it).
__global__ void InkSituSlotF16Kernel(const float* __restrict__ gu,
                                    __half* __restrict__ h, int n_ff,
                                    float beta, float lb, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    const int t = i / n_ff;
    const int j = i - t * n_ff;
    const std::size_t row = static_cast<std::size_t>(t) * (2 * static_cast<std::size_t>(n_ff));
    const float g = gu[row + static_cast<std::size_t>(j)];
    const float u = gu[row + static_cast<std::size_t>(n_ff) + static_cast<std::size_t>(j)];
    const float s = 1.0f / (1.0f + expf(-g));
    const float a = beta * tanhf(g / beta);
    const float v = (lb > 0.0f) ? lb * tanhf(u / lb) : u;
    float h32 = a * s * v;
    // Barrier: keep the F32 product from fusing with the half conversion
    // below. The backend rewrites half(a*s*v) into a mixed-precision FMA
    // (v_fma_mixlo_f16) whose intermediate rounding differs from
    // SituMergedKernel's F32 store + NarrowActivations (1140 1-ulp diffs at
    // n=2048); a contract pragma does not cover that combine, so the empty
    // asm forces the F32 value to materialize first. Zero code, one scheduling
    // edge; the store stays a plain v_cvt_f16_f32 like NarrowKernel's.
#if defined(__clang__)
    asm volatile("" : "+v"(h32));
#endif
    h[i] = static_cast<__half>(h32);
  }
}

// y[t * k + c] = sum over s = 0..n_used-1 ascending of
// weights[t * n_used + s] * down_slot[(t * n_used + s) * k + c]
// (the same expression as superroc_fp4_k_slot_gather_wsum).
__global__ void InkSlotWsumKernel(const float* __restrict__ partials,
                                 const float* __restrict__ slot_w,
                                 float* __restrict__ y, int n_used, int k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const std::size_t t = blockIdx.x;
  for (int r = static_cast<int>(threadIdx.x); r < k;
       r += static_cast<int>(blockDim.x)) {
    float a = 0.0f;
    for (int s = 0; s < n_used; ++s) {
      const std::size_t p = t * static_cast<std::size_t>(n_used) +
                            static_cast<std::size_t>(s);
      a += slot_w[p] * partials[p * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(r)];
    }
    y[t * static_cast<std::size_t>(k) + static_cast<std::size_t>(r)] = a;
  }
}

// The same sum with the down partials stored as F16 (SUPERROC_INK_MOE_DOWN16):
// each partial is widened back to F32 and the terms are added in the same
// order; the only change is the F16 rounding of each partial.
__global__ void InkSlotWsumH16Kernel(const __half* __restrict__ partials,
                                     const float* __restrict__ slot_w,
                                     float* __restrict__ y, int n_used, int k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const std::size_t t = blockIdx.x;
  for (int r = 2 * static_cast<int>(threadIdx.x); r < k;
       r += 2 * static_cast<int>(blockDim.x)) {
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (int s = 0; s < n_used; ++s) {
      const std::size_t p = t * static_cast<std::size_t>(n_used) +
                            static_cast<std::size_t>(s);
      const float w = slot_w[p];
      const std::size_t o = p * static_cast<std::size_t>(k) +
                            static_cast<std::size_t>(r);
      if (r + 1 < k) {
        const float2 v =
            __half22float2(*reinterpret_cast<const __half2*>(partials + o));
        a0 += w * v.x;
        a1 += w * v.y;
      } else {
        a0 += w * __half2float(partials[o]);
      }
    }
    const std::size_t o = t * static_cast<std::size_t>(k) +
                          static_cast<std::size_t>(r);
    y[o] = a0;
    if (r + 1 < k) {
      y[o + 1] = a1;
    }
  }
}

// Mini routes eight slots. One thread owns eight consecutive outputs
// instead of stepping through the 2304-wide row in pairs. Each slot
// contributes one aligned 16-byte read. Only independent columns run in
// parallel. Each column still sees slots 0..7 and separate F32 mul/add.
constexpr int kInkSlot8Hidden = 2304;
constexpr int kInkSlot8Threads = kInkSlot8Hidden / 8;
__global__ void InkSlot8Kernel(const __half* __restrict__ partials,
                               const float* __restrict__ slot_w,
                               float* __restrict__ y) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  using Half8 = __attribute__((__vector_size__(16))) _Float16;
  static_assert(sizeof(Half8) == 8 * sizeof(__half));
  const std::size_t t = blockIdx.x;
  const unsigned col = threadIdx.x * 8;
  float acc[8] = {};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const std::size_t p = t * 8 + s;
    Half8 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(
        partials + p * kInkSlot8Hidden + col, 16), sizeof(v));
    const float w = slot_w[p];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] += w * static_cast<float>(v[j]);
    }
  }
  __builtin_memcpy(__builtin_assume_aligned(y + t * kInkSlot8Hidden + col,
                                            16), acc, sizeof(acc));
}

// In verify mode, compare the entire output, including the sign of zero.
// The flag occupies one spare word after the reference in gu_slot.
__global__ void InkSlot8Check(const float* ref, const float* y,
                              unsigned* mismatch) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kInkSlot8Hidden +
                        threadIdx.x * 8;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (__float_as_uint(ref[i + j]) != __float_as_uint(y[i + j])) {
      atomicExch(mismatch, 1u);
    }
  }
}

int InkSlot8Mode() {
  static const int mode = [] {
    const char* e = std::getenv("SUPERROC_INK_SLOT8");
    if (e && std::strcmp(e, "verify") == 0) return 2;
    return e && std::strcmp(e, "1") == 0 ? 1 : 0;
  }();
  return mode;
}

// Fused slot sum + FFN-out conv (SUPERROC_INK_FUSE_SLOTCONV): the conv reads
// the down GEMM's per-slot F16 partials directly (each history value is the
// eight-slot sum in slot order, the same mul/add as InkSlot8Kernel) instead
// of the summed d_ffn_out. Requires the slot8 tail (InkPipeTail) so the
// partials survive the pipeline call.

// One block owns 256 channels and 32 token rows, plus the width-1 history
// the convolution needs. Each history value is the eight-slot sum in slot
// order (the same mul/add as InkSlot8Kernel). The convolution then uses that
// f32 value without reloading it. width is 2..8; the history depth is width-1.
constexpr int kSlotConvRows = 32;

__device__ __forceinline__ float InkSlot8At(const __half* __restrict__ partials,
                                            const float* __restrict__ slot_w,
                                            int t, int c) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float a = 0.0f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const std::size_t p = static_cast<std::size_t>(t) * 8u +
                          static_cast<std::size_t>(s);
    _Float16 bits;
    const __half h = partials[p * kInkSlot8Hidden + static_cast<std::size_t>(c)];
    __builtin_memcpy(&bits, &h, sizeof(bits));
    a += slot_w[p] * static_cast<float>(bits);
  }
  return a;
}

__global__ void InkSlotConvKernel(const __half* __restrict__ partials,
                                  const float* __restrict__ slot_w,
                                  float* __restrict__ sum_or_null,
                                  float* __restrict__ state,
                                  std::uint32_t seg_offset,
                                  const float* __restrict__ conv_w,
                                  float* __restrict__ y,
                                  const float* __restrict__ resid_or_null,
                                  std::uint32_t channels, std::uint32_t width,
                                  float inv, std::uint32_t n,
                                  float* __restrict__ row_state_out,
                                  std::size_t row_state_stride,
                                  float* __restrict__ scratch) {
  __shared__ float tile[kSlotConvRows + 7][256];
  if (width < 2 || width > 8) {
    return;
  }
  const std::uint32_t tx = threadIdx.x;
  const std::uint32_t c = blockIdx.x * 256u + tx;
  const std::uint32_t t0 = blockIdx.y * kSlotConvRows;
  const std::uint32_t H = width - 1u;
  const int nload = static_cast<int>(kSlotConvRows + H);
  for (int i = 0; i < nload; ++i) {
    const int r = static_cast<int>(t0) - static_cast<int>(H) + i;
    float v = 0.0f;
    if (c < channels && r < static_cast<int>(n)) {
      if (r >= 0) {
        v = InkSlot8At(partials, slot_w, r, static_cast<int>(c));
        if (sum_or_null != nullptr) {
          sum_or_null[static_cast<std::size_t>(r) * channels + c] = v;
        }
      } else {
        v = state[(static_cast<std::size_t>(seg_offset) + c) * H +
                  static_cast<std::size_t>(r + static_cast<int>(H))];
      }
    }
    tile[i][tx] = v;
  }
  __syncthreads();
  if (c < channels) {
    for (std::uint32_t i = 0; i < kSlotConvRows; ++i) {
      const std::uint32_t t = t0 + i;
      if (t >= n) {
        break;
      }
      float hist[7];
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        hist[j] = tile[i + j][tx];
      }
      const float current = tile[i + H][tx];
      const float* w = conv_w + static_cast<std::size_t>(c) * width;
      float acc = w[width - 1] * current;
      for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
        acc += w[lag] * hist[lag];
      }
      const float yv = (current + acc) * inv;
      const std::size_t idx = static_cast<std::size_t>(t) * channels + c;
      {
#pragma clang fp contract(off)
        if (resid_or_null != nullptr) {
          y[idx] = resid_or_null[idx] + yv;
        } else {
          y[idx] = yv;
        }
      }
      float nhist[7];
      for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
        nhist[j] = hist[j + 1];
      }
      if (width >= 2) {
        nhist[width - 2] = current;
      }
      if (row_state_out != nullptr) {
        for (std::uint32_t j = 0; j + 1 < width; ++j) {
          row_state_out[static_cast<std::size_t>(t) * row_state_stride +
                        (static_cast<std::size_t>(seg_offset) + c) * (width - 1) +
                        j] = nhist[j];
        }
      }
    }
    // The first row tile still reads the persistent history. The last
    // sums go to scratch; a later kernel commits them once this grid is done.
    const bool last = t0 + kSlotConvRows >= n;
    if (last && scratch != nullptr) {
      if (n >= H) {
        for (std::uint32_t j = 0; j < H; ++j) {
          const int r = static_cast<int>(n - H + j);
          const int li = r - static_cast<int>(t0) + static_cast<int>(H);
          scratch[static_cast<std::size_t>(j) * channels + c] = tile[li][tx];
        }
      } else {
        for (std::uint32_t j = 0; j < n; ++j) {
          const int li = static_cast<int>(j + H);
          scratch[static_cast<std::size_t>(j) * channels + c] = tile[li][tx];
        }
      }
    }
  }
}

__global__ void InkSlotConvCommitKernel(float* __restrict__ state,
                                        std::uint32_t seg_offset,
                                        const float* __restrict__ scratch,
                                        std::uint32_t channels,
                                        std::uint32_t H, std::uint32_t n) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels || H == 0 || H > 7) {
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg_offset) + c) * H;
  if (n >= H) {
    for (std::uint32_t j = 0; j < H; ++j) {
      st[j] = scratch[static_cast<std::size_t>(j) * channels + c];
    }
  } else {
    float old_hist[7];
    for (std::uint32_t j = 0; j < H; ++j) {
      old_hist[j] = st[j];
    }
    const std::uint32_t keep = H - n;
    for (std::uint32_t j = 0; j < H; ++j) {
      st[j] = j < keep ? old_hist[j + n]
                       : scratch[static_cast<std::size_t>(j - keep) * channels +
                                 c];
    }
  }
}

// PrefillConvKeepKernel where the inputs are the per-slot partials.
__global__ void InkSlotConvKeepKernel(const __half* __restrict__ partials,
                                      const float* __restrict__ slot_w,
                                      const float* __restrict__ state,
                                      float* __restrict__ kept,
                                      std::uint32_t seg_offset,
                                      std::uint32_t channels,
                                      std::uint32_t depth, std::uint32_t rows) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::size_t at = (static_cast<std::size_t>(seg_offset) + c) * depth;
  for (std::uint32_t j = 0; j < depth; ++j) {
    const std::uint32_t from = rows + j;
    kept[at + j] = from < depth
                       ? state[at + from]
                       : InkSlot8At(partials, slot_w,
                                    static_cast<int>(from - depth),
                                    static_cast<int>(c));
  }
}

void LaunchInkSlotConv(const __half* partials, const float* slot_w,
                       float* sum_or_null, float* state,
                       std::uint32_t seg_offset, const float* conv_w,
                       float* out, const float* resid_or_null,
                       std::uint32_t channels, std::uint32_t width, float inv,
                       std::uint32_t n, hipStream_t stream,
                       float* row_state_out, std::size_t row_state_stride) {
  if (n == 0 || channels == 0) {
    return;
  }
  const std::uint32_t H = width - 1u;
  static float* scratch = nullptr;
  static std::size_t scratch_cap = 0;
  const std::size_t need = static_cast<std::size_t>(H) * channels;
  if (need > scratch_cap) {
    if (scratch != nullptr) {
      HIP_CHECK(hipFree(scratch));
      scratch = nullptr;
      scratch_cap = 0;
    }
    HIP_CHECK(hipMalloc(&scratch, need * sizeof(float)));
    scratch_cap = need;
  }
  const dim3 grid((channels + 255u) / 256u,
                  (n + kSlotConvRows - 1u) / kSlotConvRows);
  InkSlotConvKernel<<<grid, 256, 0, stream>>>(
      partials, slot_w, sum_or_null, state, seg_offset, conv_w, out,
      resid_or_null, channels, width, inv, n, row_state_out, row_state_stride,
      scratch);
  HIP_CHECK(hipGetLastError());
  if (ink_kept_row.rows != 0) {
    InkSlotConvKeepKernel<<<(channels + 255u) / 256u, 256, 0, stream>>>(
        partials, slot_w, state,
        ink_kept_row.kept + (state - ink_kept_row.state), seg_offset, channels,
        H, ink_kept_row.rows);
    HIP_CHECK(hipGetLastError());
  }
  InkSlotConvCommitKernel<<<(channels + 255u) / 256u, 256, 0, stream>>>(
      state, seg_offset, scratch, channels, H, n);
  HIP_CHECK(hipGetLastError());
}

// SUPERROC_INK_MOE_DOWN16=1 (read once, tuned tier): the routed down GEMM of
// the prompt pass writes its per-slot partials as F16 and the slot sum widens
// them (InkSlotWsumH16Kernel). Unset keeps F32 partials.
bool InkMoeDown16On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_DOWN16");
    const bool v = e != nullptr && std::strcmp(e, "1") == 0;
    if (v) {
      std::fprintf(stderr, "[ink] F16 routed down partials in use\n");
    }
    return v;
  }();
  return on;
}

struct InkMoeF16Scratch {
  std::uint32_t* counts = nullptr;  // [n_expert]
  int* pad_bounds = nullptr;        // [n_expert + 1]
  int* cursors = nullptr;           // [n_expert]
  int* rows_token = nullptr;        // [compact rows]
  int* rows_slot = nullptr;         // [compact rows]
  int* rows_pos = nullptr;          // [compact rows]
  __half* x16 = nullptr;            // [n * k]
  __half* h16 = nullptr;            // [slots * n_ff], the down hook's input
                                    // (also the grouper-free pipeline's slot-major SITU
                                    // output: same shape, reused)
  float* gu_slot = nullptr;         // [slots][2 * n_ff] slot-major gate/up
  float* down_slot = nullptr;       // [slots][k] slot-major down partials
  int* tiles = nullptr;             // [tiles cap]
  // This MoE call's compaction, written by the gate/up hook and read by the
  // down hook (RoutedCall always runs the gate/up hook first).
  std::uint32_t saved_n_tiles = 0;
  std::uint32_t saved_tile_rows = 0;
  // Whether the gate/up hook took the fused SITU path (s.h16 already holds
  // the SITU output, so the down hook skips NarrowActivations).
  bool saved_situ_fused = false;
  std::size_t cap_counts = 0;
  std::size_t cap_pad = 0;
  std::size_t cap_cursors = 0;
  std::size_t cap_rt = 0;
  std::size_t cap_rs = 0;
  std::size_t cap_rp = 0;
  std::size_t cap_rows = 0;
  std::size_t cap_x16 = 0;
  std::size_t cap_h16 = 0;
  std::size_t cap_gu_slot = 0;
  std::size_t cap_down_slot = 0;
  std::size_t cap_tiles = 0;
  std::vector<std::uint32_t> counts_h;
  std::vector<int> tiles_h;

  static int Need(void** p, std::size_t& cap, std::size_t need,
                  std::size_t elem) {
    if (need <= cap) return 0;
    if (*p != nullptr) {
      (void)hipFree(*p);
      *p = nullptr;
      cap = 0;
    }
    if (need == 0) return 0;
    if (hipMalloc(p, need * elem) != hipSuccess) {
      *p = nullptr;
      return -1;
    }
    cap = need;
    return 0;
  }

  // Grow-only: tiles sized for TR=16 (the densest map) so one sizing covers
  // every tile_rows the hook can be given.
  int Ensure(std::size_t n_expert, std::size_t compact_rows,
             std::size_t x16_n, std::size_t h16_n) {
    const std::size_t tiles_cap =
        compact_rows / 16 + n_expert + 1;
    // One cap per buffer: the three expert-sized buffers have different
    // needs (n_expert vs n_expert + 1) and must not share.
    if (Need(reinterpret_cast<void**>(&counts), cap_counts, n_expert,
             sizeof(*counts)) != 0 ||
        Need(reinterpret_cast<void**>(&pad_bounds), cap_pad, n_expert + 1,
             sizeof(*pad_bounds)) != 0 ||
        Need(reinterpret_cast<void**>(&cursors), cap_cursors, n_expert,
             sizeof(*cursors)) != 0 ||
        Need(reinterpret_cast<void**>(&rows_token), cap_rt, compact_rows,
             sizeof(*rows_token)) != 0 ||
        Need(reinterpret_cast<void**>(&rows_slot), cap_rs, compact_rows,
             sizeof(*rows_slot)) != 0 ||
        Need(reinterpret_cast<void**>(&rows_pos), cap_rp, compact_rows,
             sizeof(*rows_pos)) != 0 ||
        Need(reinterpret_cast<void**>(&x16), cap_x16, x16_n,
             sizeof(*x16)) != 0 ||
        Need(reinterpret_cast<void**>(&h16), cap_h16, h16_n,
             sizeof(*h16)) != 0 ||
        Need(reinterpret_cast<void**>(&tiles), cap_tiles, tiles_cap,
             sizeof(*tiles)) != 0) {
      return -1;
    }
    if (counts_h.size() < n_expert) counts_h.resize(n_expert);
    if (tiles_h.capacity() < tiles_cap) tiles_h.reserve(tiles_cap);
    return 0;
  }

  // Grouper-free pipeline tail: grow-only slot-major gate/up and down buffers.
  int EnsurePipe(std::size_t gu_slot_n, std::size_t down_slot_n) {
    if (Need(reinterpret_cast<void**>(&gu_slot), cap_gu_slot, gu_slot_n,
             sizeof(*gu_slot)) != 0 ||
        Need(reinterpret_cast<void**>(&down_slot), cap_down_slot, down_slot_n,
             sizeof(*down_slot)) != 0) {
      return -1;
    }
    return 0;
  }
};

InkMoeF16Scratch& InkMoeF16() {
  static InkMoeF16Scratch s;
  return s;
}

// Packed copies of one layer's expert stacks for the
// SUPERROC_ROUTED_F16_V2=1 path, built once per (weights, geometry) and
// kept for the process: the packed bytes are 20/18 of the source stacks
// (20/17 for the single-scale type). A failed repack is remembered so the
// pipeline stays on the row-major path instead of retrying every chunk.
struct InkPackedExperts {
  const void* gate_up = nullptr;
  const void* down = nullptr;
  ::superroc::models::qwen38_flash_next::rocm::WeightType type{};
  int n_expert = 0;
  int k = 0;
  int n_ff = 0;
  void* packed_gate = nullptr;
  void* packed_up = nullptr;
  void* packed_down = nullptr;
  bool failed = false;
};

// A deque keeps every returned entry address valid when later layers append.
std::deque<InkPackedExperts>& InkPackedCache() {
  static std::deque<InkPackedExperts> cache;
  return cache;
}

// The layer's packed set, building it on first use; nullptr when the
// repack is unavailable (the caller then runs the row-major path).
const InkPackedExperts* InkGetPackedExperts(
    const void* gate_up, const void* down,
    ::superroc::models::qwen38_flash_next::rocm::WeightType type, int n_expert,
    int k, int n_ff, hipStream_t stream) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  for (const InkPackedExperts& e : InkPackedCache()) {
    if (e.gate_up == gate_up && e.down == down && e.type == type &&
        e.n_expert == n_expert && e.k == k && e.n_ff == n_ff) {
      return e.failed ? nullptr : &e;
    }
  }
  InkPackedExperts entry;
  entry.gate_up = gate_up;
  entry.down = down;
  entry.type = type;
  entry.n_expert = n_expert;
  entry.k = k;
  entry.n_ff = n_ff;
  const std::size_t stack_rows = 2 * static_cast<std::size_t>(n_ff);
  entry.packed_gate = f16::RoutedF16PackFp4(
      gate_up, type, static_cast<std::uint32_t>(n_expert), stack_rows, 0,
      static_cast<std::size_t>(n_ff), static_cast<std::size_t>(k), 1, stream);
  entry.packed_up = f16::RoutedF16PackFp4(
      gate_up, type, static_cast<std::uint32_t>(n_expert), stack_rows,
      static_cast<std::size_t>(n_ff), static_cast<std::size_t>(n_ff),
      static_cast<std::size_t>(k), 1, stream);
  entry.packed_down = f16::RoutedF16PackFp4(
      down, type, static_cast<std::uint32_t>(n_expert),
      static_cast<std::size_t>(k), 0, static_cast<std::size_t>(k),
      static_cast<std::size_t>(n_ff), 1, stream);
  if (entry.packed_gate == nullptr || entry.packed_up == nullptr ||
      entry.packed_down == nullptr) {
    if (entry.packed_gate != nullptr) (void)hipFree(entry.packed_gate);
    if (entry.packed_up != nullptr) (void)hipFree(entry.packed_up);
    if (entry.packed_down != nullptr) (void)hipFree(entry.packed_down);
    entry.packed_gate = entry.packed_up = entry.packed_down = nullptr;
    entry.failed = true;
    InkPackedCache().push_back(entry);
    return nullptr;
  }
  InkPackedCache().push_back(entry);
  return &InkPackedCache().back();
}

}  // namespace

// SUPERROC_INK_Q8_FUSED=0 restores the old Q8_0 expert routes (the unfused
// F16 GEMM on prompts, the non-wide decode path on replies). Default on.
bool InkQ8FusedOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_Q8_FUSED");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

// SUPERROC_INK_MOE_SITU_FUSED=2 selects the exact gate/up remap (the
// non-paired kernel with the gate/up row remap); =1 keeps the paired
// kernel. Default off (unset or "0").
int InkMoeSituFusedMode() {
  static const int mode = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_SITU_FUSED");
    if (e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0) return 0;
    if (std::strcmp(e, "2") == 0) return 2;
    return 1;
  }();
  return mode;
}

bool InkMoeSituFusedOn() {
  return InkMoeSituFusedMode() != 0;
}

namespace {
// The fused path runs the kPair InkSitu kernel at the call's tile width, so
// it needs FP4 weights, a supported tile width, the default 128-row output
// tile and a positive beta; anything else falls back to the old path.
bool InkMoeSituFusedReady(const InkMoeF16Ctx* c) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (c == nullptr || InkMoeSituFusedMode() != 1) return false;
  if (c->type != f16::WeightType::kQ4_0_ROCMFP4 &&
      c->type != f16::WeightType::kQ4_0_ROCMFP4_FAST) {
    return false;
  }
  if (c->tile_rows != 16 && c->tile_rows != 48 && c->tile_rows != 64 &&
      c->tile_rows != 128) {
    return false;
  }
  return InkMoeF16BM() == 128 && c->situ_beta > 0.0f;
}

// The remap path runs the exact non-paired SITU remap kernel at the
// call's tile width; same readiness shape as the paired path. Q8_0 rides
// the same kernel (a row is k/32 34-byte blocks); SUPERROC_INK_Q8_FUSED=0
// keeps Q8_0 on the unfused route.
bool InkMoeSituRemapReady(const InkMoeF16Ctx* c) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (c == nullptr || InkMoeSituFusedMode() != 2) return false;
  if (c->type == f16::WeightType::kQ8_0) return InkQ8FusedOn();
  if (c->type != f16::WeightType::kQ4_0_ROCMFP4 &&
      c->type != f16::WeightType::kQ4_0_ROCMFP4_FAST) {
    return false;
  }
  if (c->tile_rows != 16 && c->tile_rows != 48 && c->tile_rows != 64 &&
      c->tile_rows != 128) {
    return false;
  }
  return InkMoeF16BM() == 128 && c->situ_beta > 0.0f;
}
}  // namespace

int InkMoeGateUpSituFused(const InkMoeF16Ctx* c, const __half* x16,
                          const int* tiles, std::uint32_t n_tiles,
                          const int* pad_bounds, const int* rows_token,
                          const int* rows_pos, __half* h16, int k, int n_ff,
                          hipStream_t stream) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (c == nullptr || c->w == nullptr || x16 == nullptr || tiles == nullptr ||
      pad_bounds == nullptr || rows_token == nullptr || rows_pos == nullptr ||
      h16 == nullptr || k <= 0 || n_ff <= 0 || n_tiles == 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (c->type != f16::WeightType::kQ4_0_ROCMFP4 &&
      c->type != f16::WeightType::kQ4_0_ROCMFP4_FAST) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int qtype = (c->type == f16::WeightType::kQ4_0_ROCMFP4_FAST)
                        ? SUPERROC_FP4_Q4_0_ROCMFP4_FAST
                        : SUPERROC_FP4_Q4_0_ROCMFP4;
  const std::size_t rb = superroc_fp4_row_bytes(qtype, k);
  if (rb == 0) return SUPERROC_FP4_ERR_ARG;
  // The merged stack packs gate rows 0..n_ff-1 then up rows n_ff..2*n_ff-1
  // per expert, with 2*n_ff rows per expert.
  const auto* w_up = static_cast<const std::uint8_t*>(c->w) +
                     static_cast<std::size_t>(n_ff) * rb;
  if (!f16::RoutedGatedF16Gemm(c->w, w_up, c->type, x16, tiles, n_tiles,
                               pad_bounds, rows_token, rows_pos, h16,
                               static_cast<std::size_t>(n_ff),
                               static_cast<std::size_t>(k), stream, 1,
                               static_cast<int>(c->tile_rows), true,
                               c->situ_beta, c->situ_linear_beta,
                               static_cast<std::size_t>(2 * n_ff))) {
    return SUPERROC_FP4_ERR_ARG;
  }
  return SUPERROC_FP4_OK;
}

int InkMoeGateUpSituRemap(const InkMoeF16Ctx* c, const __half* x16,
                          const int* tiles, std::uint32_t n_tiles,
                          const int* pad_bounds, const int* rows_token,
                          const int* rows_pos, __half* h16, int k, int n_ff,
                          hipStream_t stream) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (c == nullptr || c->w == nullptr || x16 == nullptr || tiles == nullptr ||
      pad_bounds == nullptr || rows_token == nullptr || rows_pos == nullptr ||
      h16 == nullptr || k <= 0 || n_ff <= 0 || n_tiles == 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (c->type == f16::WeightType::kQ8_0) {
    if (!InkQ8FusedOn()) return SUPERROC_FP4_ERR_ARG;
  } else if (c->type != f16::WeightType::kQ4_0_ROCMFP4 &&
             c->type != f16::WeightType::kQ4_0_ROCMFP4_FAST) {
    return SUPERROC_FP4_ERR_ARG;
  }
  // The merged stack packs gate rows 0..n_ff-1 then up rows n_ff..2*n_ff-1
  // per expert; the remap kernel reads w directly with m = n_ff and
  // w_expert_rows = 2 * n_ff.
  if (!f16::RoutedF16SituRemapGemm(
          c->w, c->type, x16, tiles, n_tiles, c->tile_rows, pad_bounds,
          rows_token, rows_pos, h16, static_cast<std::size_t>(n_ff),
          static_cast<std::size_t>(k), stream, 1, c->situ_beta,
          c->situ_linear_beta, static_cast<std::size_t>(2 * n_ff))) {
    return SUPERROC_FP4_ERR_ARG;
  }
  return SUPERROC_FP4_OK;
}

int InkMoeGateUpF16(void* ctx, const float* x, const int* ids,
                     const int* token_slots, int n_tokens, int n_used,
                     int n_expert, int k, int m2, float* gu_pos) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (ctx == nullptr || x == nullptr || ids == nullptr ||
      token_slots == nullptr || gu_pos == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const InkMoeF16Ctx* c = static_cast<const InkMoeF16Ctx*>(ctx);
  if (c->w == nullptr || n_tokens <= 0 || n_used <= 0 || n_expert <= 0 ||
      k <= 0 || m2 <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const std::uint32_t tr = c->tile_rows;
  if (tr != 16 && tr != 48 && tr != 64) return SUPERROC_FP4_ERR_ARG;
  const std::uint32_t n = static_cast<std::uint32_t>(n_tokens);
  const std::uint32_t nu = static_cast<std::uint32_t>(n_used);
  const std::uint32_t ne = static_cast<std::uint32_t>(n_expert);
  const std::uint32_t kk = static_cast<std::uint32_t>(k);
  const std::size_t slots = static_cast<std::size_t>(n) * nu;
  const std::size_t compact_rows = f16::RoutedCompactRows(slots, ne);
  InkMoeF16Scratch& s = InkMoeF16();
  if (s.Ensure(ne, compact_rows, static_cast<std::size_t>(n) * kk,
               slots * (static_cast<std::size_t>(m2) / 2)) != 0) {
    return SUPERROC_FP4_ERR_HIP;
  }
  f16::ExpertCounts(ids, s.counts, n, ne, nu, nullptr);
  if (hipMemcpy(s.counts_h.data(), s.counts, ne * sizeof(std::uint32_t),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  s.tiles_h.clear();
  for (std::uint32_t e = 0; e < ne; ++e) {
    const std::uint32_t cnt = s.counts_h[e];
    for (std::uint32_t j = 0; j < (cnt + tr - 1) / tr; ++j) {
      s.tiles_h.push_back(static_cast<int>(e) | (static_cast<int>(j) << 16));
    }
  }
  const std::uint32_t n_tiles = static_cast<std::uint32_t>(s.tiles_h.size());
  if (n_tiles == 0) return SUPERROC_FP4_ERR_ARG;
  if (hipMemcpy(s.tiles, s.tiles_h.data(),
                static_cast<std::size_t>(n_tiles) * sizeof(int),
                hipMemcpyHostToDevice) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  f16::RoutedCompact(ids, s.counts, s.pad_bounds, s.cursors, s.rows_token,
                     s.rows_slot, n, nu, ne, nullptr);
  const int nrows = static_cast<int>(compact_rows);
  const int blocks = (nrows + 255) / 256;
  InkRowsToPosKernel<<<static_cast<unsigned>(blocks), 256, 0, nullptr>>>(
      s.rows_slot, token_slots, s.rows_pos, nrows,
      static_cast<int>(slots));
  f16::NarrowActivations(x, s.x16, false, static_cast<std::size_t>(n) * kk,
                         nullptr);
  if (InkMoeSituRemapReady(c)) {
    // The remap kernel writes the position-major SITU output straight
    // into s.h16 (the down GEMM's input); no F32 gu_pos store, no SituMerged,
    // no NarrowActivations(hs). gu_pos is untouched on this path.
    if (InkMoeGateUpSituRemap(c, s.x16, s.tiles, n_tiles, s.pad_bounds,
                              s.rows_token, s.rows_pos, s.h16, kk,
                              m2 / 2, nullptr) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_ARG;
    }
    s.saved_situ_fused = true;
  } else if (InkMoeSituFusedReady(c)) {
    // The kPair InkSitu kernel writes the position-major SITU output straight
    // into s.h16 (the down GEMM's input); no F32 gu_pos store. gu_pos is
    // untouched on this path.
    if (InkMoeGateUpSituFused(c, s.x16, s.tiles, n_tiles, s.pad_bounds,
                              s.rows_token, s.rows_pos, s.h16, kk,
                              m2 / 2, nullptr) != SUPERROC_FP4_OK) {
      return SUPERROC_FP4_ERR_ARG;
    }
    s.saved_situ_fused = true;
  } else if (!f16::RoutedF16Gemm(c->w, c->type, s.x16, s.tiles, n_tiles, tr,
                                 s.pad_bounds, s.rows_token, s.rows_pos,
                                 nullptr, gu_pos, nullptr,
                                 static_cast<std::size_t>(m2),
                                 static_cast<std::size_t>(kk), nullptr, 1,
                                 InkMoeF16BM(), InkMoeF16RegW() == 1)) {
    return SUPERROC_FP4_ERR_ARG;
  } else {
    s.saved_situ_fused = false;
  }
  s.saved_n_tiles = n_tiles;
  s.saved_tile_rows = tr;
  return SUPERROC_FP4_OK;
}

bool InkMoeF16DownOn() {
  static const bool on = [] {
    // The F16 routed down is the default (prompt-pass perplexity 7.73146 -> 7.72886);
    // SUPERROC_INK_MOE_F16_DOWN=0 restores the W8A8 path.
    const char* e = std::getenv("SUPERROC_INK_MOE_F16_DOWN");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

// F16 routed down for the Inkling MoE (the superroc_fp4_moe_prefill_situ_ex
// down hook). Reuses this MoE call's gate/up compaction (tiles, pad_bounds,
// rows_pos): the down input hs is already position-ordered, so the same tile
// map reads h16[position] and writes down_pos[position]. Then the weighted
// slot gather folds the slots into y.
int InkMoeDownF16(void* ctx, const float* hs, const float* slot_w,
                   const int* token_slots, int n_tokens, int n_used,
                   int n_expert, int n_ff, int k, float* down_pos, float* y) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (ctx == nullptr || hs == nullptr || slot_w == nullptr ||
      token_slots == nullptr || down_pos == nullptr || y == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const InkMoeF16Ctx* c = static_cast<const InkMoeF16Ctx*>(ctx);
  if (c->w_down == nullptr || n_tokens <= 0 || n_used <= 0 || n_expert <= 0 ||
      n_ff <= 0 || k <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  InkMoeF16Scratch& s = InkMoeF16();
  const std::uint32_t n_tiles = s.saved_n_tiles;
  const std::uint32_t tr = s.saved_tile_rows;
  if (n_tiles == 0 || (tr != 16 && tr != 48 && tr != 64 && tr != 128) ||
      s.tiles == nullptr || s.pad_bounds == nullptr ||
      s.rows_pos == nullptr || s.h16 == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const std::size_t slots =
      static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(n_used);
  if (s.saved_situ_fused) {
    // The fused gate/up hook already wrote the position-major SITU output
    // into s.h16; NarrowActivations(hs) is skipped (hs holds situ_ex's stale
    // SituMerged output on this path).
  } else {
    f16::NarrowActivations(hs, s.h16, false,
                           slots * static_cast<std::size_t>(n_ff), nullptr);
  }
  if (!f16::RoutedF16Gemm(c->w_down, c->type, s.h16, s.tiles, n_tiles, tr,
                           s.pad_bounds, s.rows_pos, s.rows_pos, nullptr,
                           down_pos, nullptr, static_cast<std::size_t>(k),
                           static_cast<std::size_t>(n_ff), nullptr, 1,
                           InkMoeF16BM(), InkMoeF16RegW() != 0)) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (superroc_fp4_slot_gather_wsum(down_pos, slot_w, token_slots, y, n_used,
                                    k, n_tokens) != SUPERROC_FP4_OK) {
    return SUPERROC_FP4_ERR_HIP;
  }
  return SUPERROC_FP4_OK;
}

// SUPERROC_INK_MOE_DOWN_REG=1 (read once): the F16 pipeline's row-major
// down GEMM runs as the packed path does, register-resident weights and
// 256-row blocks, at 128-row tiles of FP4 weights. Tiling only: the K order
// of every output is unchanged.
bool InkMoeDownRegOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_DOWN_REG");
    const bool v = e != nullptr && std::strcmp(e, "1") == 0;
    if (v) {
      std::fprintf(stderr, "[ink] register-weight down GEMM in use\n");
    }
    return v;
  }();
  return on;
}

// SUPERROC_INK_MOE_GATE256=1 (read once): the F16 pipeline's row-major
// gate/up + SITU GEMM at 256-row blocks over 128-row tiles of FP4 weights.
// Tiling only: the K order of every output is unchanged.
bool InkMoeGate256On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_GATE256");
    const bool v = e != nullptr && std::strcmp(e, "1") == 0;
    if (v) {
      std::fprintf(stderr, "[ink] 256-row gate/up GEMM in use\n");
    }
    return v;
  }();
  return on;
}

bool InkMoeF16PipeOn() {
  static const bool on = [] {
    // The grouper-free F16 pipeline is the default;
    // SUPERROC_INK_MOE_F16_PIPE=0 restores the _ex hook path.
    const char* e = std::getenv("SUPERROC_INK_MOE_F16_PIPE");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

// The F16 MoE pipeline without the int8 grouper. The compaction is the
// same as InkMoeGateUpF16's (ExpertCounts -> host tile map with the same
// tile_rows -> RoutedCompact), but every stage runs on `stream` and the GEMM
// outputs land in slot-major rows: gate/up writes gu_slot[slot][2*n_ff],
// InkSituSlotF16 folds the SITU epilogue into h16[slot][n_ff], down writes
// down_slot[slot][k], and InkSlotWsum folds the router weights in directly.
// Bit-identical to _ex with both F16 hooks: every compact row computes from
// the same input row and lands the same value, only the output row order
// differs (slot-major vs position-major), and both the SITU and the weighted
// gather accumulate in the same order.

// Set for one pipeline call. The slot sum is left in the partials buffer.
thread_local bool ink_skip_slot_sum = false;

struct InkPipeTail {
  const __half* partials = nullptr;
  const float* weights = nullptr;
  int n = 0;
  int k = 0;
  bool half = false;
  bool slot8 = false;
};

InkPipeTail& InkPipeTailGet() {
  static InkPipeTail tail;
  return tail;
}

int InkMoeF16Pipeline(
    const void* gate_up, const void* down,
    ::superroc::models::qwen38_flash_next::rocm::WeightType type,
    const float* x, const int* ids, const float* weights, int n, int n_used,
    int n_expert, int k, int n_ff, float beta, float lb, float* y,
    hipStream_t stream, const __half* x16_ready) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (gate_up == nullptr || down == nullptr || x == nullptr ||
      ids == nullptr || weights == nullptr || y == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (n <= 0 || n_used <= 0 || n_expert <= 0 || k <= 0 || n_ff <= 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  // SUPERROC_ROUTED_F16_V2=1 runs the fused-SITU branch over packed
  // expert planes at 128-row tiles (bit-identical; see
  // RoutedF16PackFp4). The tile-row and register-weight tuning switches
  // do not apply on that path, and a failed repack falls back to the
  // row-major launches below.
  const InkPackedExperts* packed = nullptr;
  if (f16::RoutedF16V2On() && InkMoeSituFusedMode() == 1 &&
      (type == f16::WeightType::kQ4_0_ROCMFP4 ||
       type == f16::WeightType::kQ4_0_ROCMFP4_FAST) &&
      InkMoeF16BM() == 128 && beta > 0) {
    packed = InkGetPackedExperts(gate_up, down, type, n_expert, k, n_ff,
                                 stream);
  }
  // The 8-bit routed kernels stop at 64-row tiles (more weight bytes a tile).
  const bool q8 = type == f16::WeightType::kQ8_0;
  const std::uint32_t tr =
      packed != nullptr ? 128u
      : q8              ? std::min<std::uint32_t>(InkMoeF16TileRows(), 64u)
                        : InkMoeF16TileRows();
  if (tr != 16 && tr != 48 && tr != 64 && tr != 128)
    return SUPERROC_FP4_ERR_ARG;
  const std::uint32_t nn = static_cast<std::uint32_t>(n);
  const std::uint32_t nu = static_cast<std::uint32_t>(n_used);
  const std::uint32_t ne = static_cast<std::uint32_t>(n_expert);
  const std::uint32_t kk = static_cast<std::uint32_t>(k);
  const std::size_t slots = static_cast<std::size_t>(n) * nu;
  const std::size_t compact_rows = f16::RoutedCompactRows(slots, ne);
  InkMoeF16Scratch& s = InkMoeF16();
  if (s.Ensure(ne, compact_rows, static_cast<std::size_t>(n) * kk,
               slots * static_cast<std::size_t>(n_ff)) != 0 ||
      s.EnsurePipe(slots * (2 * static_cast<std::size_t>(n_ff)),
                   slots * static_cast<std::size_t>(k)) != 0) {
    return SUPERROC_FP4_ERR_HIP;
  }
  f16::ExpertCounts(ids, s.counts, nn, ne, nu, stream);
  if (hipMemcpyAsync(s.counts_h.data(), s.counts,
                     ne * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                     stream) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  s.tiles_h.clear();
  for (std::uint32_t e = 0; e < ne; ++e) {
    const std::uint32_t cnt = s.counts_h[e];
    for (std::uint32_t j = 0; j < (cnt + tr - 1) / tr; ++j) {
      s.tiles_h.push_back(static_cast<int>(e) | (static_cast<int>(j) << 16));
    }
  }
  const std::uint32_t n_tiles = static_cast<std::uint32_t>(s.tiles_h.size());
  if (n_tiles == 0) return SUPERROC_FP4_ERR_ARG;
  if (hipMemcpyAsync(s.tiles, s.tiles_h.data(),
                     static_cast<std::size_t>(n_tiles) * sizeof(int),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  f16::RoutedCompact(ids, s.counts, s.pad_bounds, s.cursors, s.rows_token,
                     s.rows_slot, nn, nu, ne, stream);
  const __half* x16 = s.x16;
  if (x16_ready != nullptr) {
    // The f16 activations came from the FFN norm's F16 store
    // (SUPERROC_INK_FFN_NORM_F16): skip the separate narrow pass.
    x16 = x16_ready;
  } else {
    f16::NarrowActivations(x, s.x16, false, static_cast<std::size_t>(n) * kk,
                           stream);
  }
  const bool situ_fused_pipe =
      InkMoeSituFusedMode() == 1 &&
      (type == f16::WeightType::kQ4_0_ROCMFP4 ||
       type == f16::WeightType::kQ4_0_ROCMFP4_FAST ||
       type == f16::WeightType::kQ4_0_ROCMFP4_FINE ||
       type == f16::WeightType::kQ5_0_ROCMFP5) &&
      (tr == 16 || tr == 48 || tr == 64 || tr == 128) &&
      InkMoeF16BM() == 128 && beta > 0;
  if (packed != nullptr) {
    if (!f16::RoutedGatedF16GemmPacked(
            packed->packed_gate, packed->packed_up, type, x16, s.tiles,
            n_tiles, s.pad_bounds, s.rows_token, s.rows_slot, s.h16,
            static_cast<std::size_t>(n_ff), static_cast<std::size_t>(k),
            stream, 128, true, beta, lb)) {
      return SUPERROC_FP4_ERR_ARG;
    }
  } else if (situ_fused_pipe) {
    // The row bytes of the type: the fine type keeps the 18-byte block of the
    // plain FP4, ROCmFP5 its own 21-byte block.
    const int qtype =
        (type == f16::WeightType::kQ4_0_ROCMFP4_FAST)
            ? SUPERROC_FP4_Q4_0_ROCMFP4_FAST
            : (type == f16::WeightType::kQ5_0_ROCMFP5)
                ? SUPERROC_FP4_Q5_0_ROCMFP5
                : SUPERROC_FP4_Q4_0_ROCMFP4;
    const std::size_t rb =
        superroc_fp4_row_bytes(qtype, static_cast<int>(k));
    if (rb == 0) {
      return SUPERROC_FP4_ERR_ARG;
    }
    const void* w_up = static_cast<const std::uint8_t*>(gate_up) +
                       static_cast<std::size_t>(n_ff) * rb;
    if (!f16::RoutedGatedF16Gemm(
            gate_up, w_up, type, x16, s.tiles, n_tiles, s.pad_bounds,
            s.rows_token, s.rows_slot, s.h16,
            static_cast<std::size_t>(n_ff), static_cast<std::size_t>(k),
            stream, 1, static_cast<int>(tr), true, beta, lb,
            2 * static_cast<std::size_t>(n_ff),
            InkMoeGate256On() && tr == 128 ? 256 : 128)) {
      return SUPERROC_FP4_ERR_ARG;
    }
  } else if (q8 && InkMoeSituFusedMode() == 1 && InkMoeF16BM() == 128 &&
             beta > 0) {
    // Gate, up and SITU in one launch over the merged stack; the rows land
    // in slot order, as the paired kernel writes them.
    if (!f16::RoutedF16SituRemapGemm(
            gate_up, type, x16, s.tiles, n_tiles, tr, s.pad_bounds,
            s.rows_token, s.rows_slot, s.h16, static_cast<std::size_t>(n_ff),
            static_cast<std::size_t>(k), stream, 1, beta, lb,
            2 * static_cast<std::size_t>(n_ff))) {
      return SUPERROC_FP4_ERR_ARG;
    }
  } else {
    if (!f16::RoutedF16Gemm(gate_up, type, x16, s.tiles, n_tiles, tr,
                             s.pad_bounds, s.rows_token, s.rows_slot, nullptr,
                             s.gu_slot, nullptr,
                             2 * static_cast<std::size_t>(n_ff),
                             static_cast<std::size_t>(k), stream, 1,
                             InkMoeF16BM(), InkMoeF16RegW() == 1)) {
      return SUPERROC_FP4_ERR_ARG;
    }
    const long long situ_n =
        static_cast<long long>(slots) * static_cast<long long>(n_ff);
    if (situ_n > 0x7fffffffLL) {
      return SUPERROC_FP4_ERR_ARG;
    }
    const int situ_blocks =
        (static_cast<int>(situ_n) + 255) / 256;
    InkSituSlotF16Kernel<<<static_cast<unsigned>(situ_blocks), 256, 0, stream>>>(
        s.gu_slot, s.h16, n_ff, beta, lb, static_cast<int>(situ_n));
    if (hipGetLastError() != hipSuccess) {
      return SUPERROC_FP4_ERR_HIP;
    }
  }
  // F16 partials reuse the F32 partial buffer (half its bytes).
  const bool down16 = InkMoeDown16On() && k % 2 == 0;
  float* down_f32 = down16 ? nullptr : s.down_slot;
  const bool down_reg =
      InkMoeDownRegOn() && tr == 128 &&
      (type == f16::WeightType::kQ4_0_ROCMFP4 ||
       type == f16::WeightType::kQ4_0_ROCMFP4_FAST ||
       type == f16::WeightType::kQ4_0_ROCMFP4_FINE ||
       type == f16::WeightType::kQ5_0_ROCMFP5);
  __half* down_h16 = down16 ? reinterpret_cast<__half*>(s.down_slot) : nullptr;
  const bool down_ok =
      packed != nullptr
          ? f16::RoutedF16GemmPacked(
                packed->packed_down, type, s.h16, s.tiles, n_tiles, 128,
                s.pad_bounds, s.rows_slot, s.rows_slot, nullptr, down_f32,
                down_h16, static_cast<std::size_t>(k),
                static_cast<std::size_t>(n_ff), stream, 256)
          : down_reg
                ? f16::RoutedF16Gemm(down, type, s.h16, s.tiles, n_tiles, tr,
                                     s.pad_bounds, s.rows_slot, s.rows_slot,
                                     nullptr, down_f32, down_h16,
                                     static_cast<std::size_t>(k),
                                     static_cast<std::size_t>(n_ff), stream,
                                     1, 256, true)
                : f16::RoutedF16Gemm(down, type, s.h16, s.tiles, n_tiles, tr,
                                     s.pad_bounds, s.rows_slot, s.rows_slot,
                                     nullptr, down_f32, down_h16,
                                     static_cast<std::size_t>(k),
                                     static_cast<std::size_t>(n_ff), stream,
                                     1);
  if (!down_ok) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int slot8 = InkSlot8Mode();
  {
    InkPipeTail& tail = InkPipeTailGet();
    tail.partials = down_h16;
    tail.weights = weights;
    tail.n = n;
    tail.k = k;
    tail.half = down_h16 != nullptr;
    tail.slot8 = slot8 == 1 && down16 && n_used == 8 &&
                 k == kInkSlot8Hidden && down_h16 != nullptr &&
                 (reinterpret_cast<std::uintptr_t>(down_h16) & 15u) == 0;
    const bool skip_sum = ink_skip_slot_sum && tail.slot8;
    ink_skip_slot_sum = false;
    if (skip_sum) {
      return SUPERROC_FP4_OK;
    }
  }
  if (slot8 && down16 && n_used == 8 && k == kInkSlot8Hidden &&
      (reinterpret_cast<std::uintptr_t>(down_h16) & 15u) == 0 &&
      (reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) {
    static const bool announced = [slot8] {
      std::fprintf(stderr, "[ink] slot8 reduction active mode=%d\n", slot8);
      return true;
    }();
    (void)announced;
    InkSlot8Kernel<<<nn, kInkSlot8Threads, 0, stream>>>(down_h16, weights, y);
    if (hipGetLastError() != hipSuccess) return SUPERROC_FP4_ERR_HIP;
    if (slot8 == 2) {
      // Gate/up storage is dead after SITU. Reuse it only for inspection.
      const std::size_t count = static_cast<std::size_t>(nn) * kInkSlot8Hidden;
      if (s.cap_gu_slot <= count) return SUPERROC_FP4_ERR_ARG;
      auto* flag = reinterpret_cast<unsigned*>(s.gu_slot + count);
      unsigned bad = 0;
      if (hipMemsetAsync(flag, 0, sizeof(bad), stream) != hipSuccess)
        return SUPERROC_FP4_ERR_HIP;
      InkSlotWsumH16Kernel<<<nn, 256, 0, stream>>>(
          down_h16, weights, s.gu_slot, n_used, k);
      if (hipGetLastError() != hipSuccess) return SUPERROC_FP4_ERR_HIP;
      InkSlot8Check<<<nn, kInkSlot8Threads, 0, stream>>>(s.gu_slot, y, flag);
      if (hipGetLastError() != hipSuccess ||
          hipMemcpyAsync(&bad, flag, sizeof(bad), hipMemcpyDeviceToHost,
                         stream) != hipSuccess ||
          hipStreamSynchronize(stream) != hipSuccess)
        return SUPERROC_FP4_ERR_HIP;
      std::fprintf(stderr, "[ink] slot8 verify elements=%zu mismatch=%u\n",
                   count, bad);
      if (bad) return SUPERROC_FP4_ERR_HIP;
    }
  } else if (down16) {
    InkSlotWsumH16Kernel<<<static_cast<unsigned>(n), 256, 0, stream>>>(
        down_h16, weights, y, n_used, k);
  } else {
    InkSlotWsumKernel<<<static_cast<unsigned>(n), 256, 0, stream>>>(
        s.down_slot, weights, y, n_used, k);
  }
  if (hipGetLastError() != hipSuccess) {
    return SUPERROC_FP4_ERR_HIP;
  }
  return SUPERROC_FP4_OK;
}

// First-pass sizes for the F16 expert scratch. Matches InkMoeF16Pipeline:
// slots = rows * n_used, compact rows from the same pad, x16 = rows * k,
// h16 = slots * n_ff, and the two slot-major pipe buffers.
void InkReservePromptScratch(std::uint32_t rows, std::uint32_t n_expert,
                             std::uint32_t n_used, std::size_t k,
                             std::size_t n_ff) {
  namespace f16 = ::superroc::models::qwen38_flash_next::rocm;
  if (rows == 0 || n_expert == 0 || n_used == 0 || k == 0 || n_ff == 0) {
    return;
  }
  const std::size_t slots =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_used);
  const std::size_t compact = f16::RoutedCompactRows(slots, n_expert);
  InkMoeF16Scratch& s = InkMoeF16();
  if (s.Ensure(n_expert, compact, static_cast<std::size_t>(rows) * k,
               slots * n_ff) != 0 ||
      s.EnsurePipe(slots * (2 * n_ff), slots * k) != 0) {
    throw std::runtime_error(
        "inkling2 prefill: expert scratch reserve failed");
  }
}

namespace {

// Test tool for quality gates (never in a recipe):
// SUPERROC_INK_DEBUG_NOISE=EPS multiplies every prompt-pass attention output
// by (1 + EPS * u), u uniform in [-1, 1) hashed from
// SUPERROC_INK_DEBUG_NOISE_SEED, the attention visit, the pass start and the
// element. EPS 1.2e-7 is a +-1 ulp float32 noise: the exact path with it on
// is a gate's noise control. Unset or 0 leaves the pass unchanged.
struct InkDebugNoise {
  float eps = 0.0F;
  std::uint32_t seed = 0;
};

const InkDebugNoise& InkDebugNoiseOnce() {
  static const InkDebugNoise noise = [] {
    InkDebugNoise n;
    if (const char* e = std::getenv("SUPERROC_INK_DEBUG_NOISE")) {
      n.eps = std::strtof(e, nullptr);
    }
    if (const char* e = std::getenv("SUPERROC_INK_DEBUG_NOISE_SEED")) {
      n.seed = static_cast<std::uint32_t>(std::strtoul(e, nullptr, 10));
    }
    if (n.eps != 0.0F) {
      std::fprintf(stderr,
                   "[ink] debug noise on prompt attention: eps %g seed %u\n",
                   static_cast<double>(n.eps), n.seed);
    }
    return n;
  }();
  return noise;
}

__global__ void InkDebugNoiseKernel(float* __restrict__ x, std::size_t n,
                                    float eps, std::uint32_t seed) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  std::uint32_t h = seed ^ (static_cast<std::uint32_t>(i) * 0x9E3779B1U);
  h ^= h >> 16;
  h *= 0x85EBCA6BU;
  h ^= h >> 13;
  h *= 0xC2B2AE35U;
  h ^= h >> 16;
  const float u = static_cast<float>(h >> 8) * (2.0F / 16777216.0F) - 1.0F;
  x[i] *= 1.0F + eps * u;
}

void InkDebugNoiseApply(float* x, std::size_t n, std::uint32_t visit,
                        std::uint32_t pos0, hipStream_t stream) {
  const InkDebugNoise& noise = InkDebugNoiseOnce();
  if (noise.eps == 0.0F || n == 0) {
    return;
  }
  const std::uint32_t seed =
      noise.seed ^ (visit * 0x27D4EB2FU) ^ (pos0 * 0x165667B1U);
  InkDebugNoiseKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                        stream>>>(x, n, noise.eps, seed);
  HIP_CHECK(hipGetLastError());
}

// One line per prompt chunk when SUPERROC_INK_PF_TIMES=1. Unset (or any
// other value) records nothing and does not synchronize. Spans sit on the
// main stream, so a side-stream projection is inside the span that waits
// for it. This family has no shared-expert tensors; that stage stays 0.
struct InkPfTimes {
  enum Bucket : int {
    kOther = 0,
    kEmbed,
    kCtrl,
    kNorm,
    kGemm,
    kAConv,
    kKern,
    kRouter,
    kRouted,
    kFConv,
    kHead,
    kCount
  };
  static constexpr int kPool = 2048;

  bool on = false;
  bool truncated = false;
  int n = 0;
  int cur = kOther;
  hipStream_t stream = nullptr;
  hipEvent_t* ev = nullptr;
  int closed[kPool]{};

  static bool Wanted() {
    static const bool on = [] {
      const char* e = std::getenv("SUPERROC_INK_PF_TIMES");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
  }

  static hipEvent_t* Pool() {
    static hipEvent_t pool[kPool]{};
    static int ready = 0;
    if (ready == 0) {
      ready = 1;
      for (int i = 0; i < kPool; ++i) {
        if (hipEventCreate(&pool[i]) != hipSuccess) {
          pool[i] = nullptr;
        }
      }
    }
    return pool;
  }

  void Begin(hipStream_t s, int bucket) {
    if (!Wanted()) {
      return;
    }
    stream = s;
    ev = Pool();
    if (ev == nullptr || ev[0] == nullptr) {
      truncated = true;
      return;
    }
    on = true;
    n = 0;
    cur = bucket;
    truncated = false;
    if (hipEventRecord(ev[0], stream) != hipSuccess) {
      on = false;
      truncated = true;
      return;
    }
    n = 1;
  }

  void Set(int bucket) {
    if (!on || bucket == cur) {
      return;
    }
    if (n >= kPool || ev[n] == nullptr ||
        hipEventRecord(ev[n], stream) != hipSuccess) {
      truncated = true;
      on = false;
      return;
    }
    closed[n] = cur;
    ++n;
    cur = bucket;
  }

  void End(std::uint32_t ntok, std::uint32_t pos0) {
    if (!Wanted() || stream == nullptr) {
      return;
    }
    if (on) {
      if (n >= kPool || ev[n] == nullptr ||
          hipEventRecord(ev[n], stream) != hipSuccess) {
        truncated = true;
      } else {
        closed[n] = cur;
        ++n;
      }
      on = false;
    }
    if (n < 2) {
      std::fprintf(stderr, "INK_PF_TIMES event_fail=1 n=%u pos0=%u\n", ntok,
                   pos0);
      std::fflush(stderr);
      return;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
      std::fprintf(stderr, "INK_PF_TIMES sync_fail=1 n=%u pos0=%u\n", ntok,
                   pos0);
      std::fflush(stderr);
      return;
    }
    double ms[kCount] = {};
    for (int i = 1; i < n; ++i) {
      float dt = 0.0F;
      if (ev[i - 1] == nullptr || ev[i] == nullptr ||
          hipEventElapsedTime(&dt, ev[i - 1], ev[i]) != hipSuccess) {
        continue;
      }
      const int b = closed[i];
      if (b >= 0 && b < kCount) {
        ms[b] += static_cast<double>(dt);
      }
    }
    const double gemm = ms[kGemm];
    const double kern = ms[kKern];
    const double aconv = ms[kAConv];
    const double attn = gemm + kern + aconv;
    const double routed = ms[kRouted];
    const double ctrl = ms[kCtrl];
    const double embed = ms[kEmbed];
    const double norm = ms[kNorm];
    const double router = ms[kRouter];
    const double fconv = ms[kFConv];
    const double head = ms[kHead];
    const double gap = ms[kOther];
    const double other = embed + norm + router + fconv + head + gap;
    const double wall = attn + routed + ctrl + other;
    std::fprintf(
        stderr,
        "INK_PF_TIMES n=%u pos0=%u attn_ms=%.3f routed_ms=%.3f shared_ms=%.3f "
        "ctrl_ms=%.3f other_ms=%.3f wall_ms=%.3f gemm_ms=%.3f kern_ms=%.3f "
        "aconv_ms=%.3f norm_ms=%.3f router_ms=%.3f fconv_ms=%.3f head_ms=%.3f "
        "embed_ms=%.3f gap_ms=%.3f truncated=%d\n",
        ntok, pos0, attn, routed, 0.0, ctrl, other, wall, gemm, kern, aconv,
        norm, router, fconv, head, embed, gap, truncated ? 1 : 0);
    std::fflush(stderr);
  }
};

}  // namespace

void Inkling2PromptPass(QwenGpuArena& arena,
                        const models::QwenModelWeights& weights,
                        const tokenization::TokenId* tokens, std::uint32_t n,
                        std::uint32_t pos0, bool want_all_logits,
                        float* logits_all_out_or_null,
                        const float* image_rows, const std::uint32_t* image_slots,
                        std::uint32_t n_img,
                        float* row_conv_out,
                        float* tap_host_out, std::uint32_t tap_first_row,
                        const InkPromptKeep* keep) {
  if (n == 0 || n > models::inkling2::Inkling2PrefillChunk()) {
    throw std::runtime_error("inkling2 prefill: token count out of range");
  }
  if (keep != nullptr && (keep->rows == 0 || keep->rows >= n ||
                          keep->conv == nullptr || want_all_logits)) {
    throw std::runtime_error("inkling2 prefill: no such row to keep");
  }
  if (n_img > n ||
      (n_img > 0 && (image_rows == nullptr || image_slots == nullptr))) {
    throw std::runtime_error("inkling2 prefill: image rows do not match the chunk");
  }
  for (std::uint32_t i = 0; i < n_img; ++i) {
    if (image_slots[i] >= n ||
        (i > 0 && image_slots[i] <= image_slots[i - 1])) {
      throw std::runtime_error(
          "inkling2 prefill: image slots must be ascending and inside the chunk");
    }
  }
  const auto& config = weights.config;
  if (!config.inkling2) {
    throw std::runtime_error("inkling2 prefill called for non-inkling2 config");
  }
  if (arena.d_inkling_kv == nullptr || arena.d_inkling_conv == nullptr ||
      arena.d_inkling_scratch == nullptr) {
    throw std::runtime_error("inkling2 requires the loop caches");
  }
  if (static_cast<std::size_t>(pos0) + n > arena.GetMaxContext()) {
    throw std::runtime_error("inkling2 token position exceeds the GPU context");
  }
  if (want_all_logits && logits_all_out_or_null == nullptr) {
    throw std::runtime_error("inkling2 prefill: want_all_logits needs a buffer");
  }
  // target taps: tap_count rows ride next to each token row in
  // tap_host_out. A tap request with no arena tap ids is a caller bug, not
  // an empty capture.
  const std::size_t tap_count = arena.GetTargetLayerCapture().size();
  if (tap_host_out != nullptr && tap_count == 0) {
    throw std::runtime_error(
        "inkling2 prefill: tap output needs arena target layer capture");
  }
  const std::size_t hidden = config.hidden_size;
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::size_t attn = static_cast<std::size_t>(heads) * head_dim;
  const std::size_t kv = static_cast<std::size_t>(kv_heads) * head_dim;
  const std::size_t rel_dim =
      static_cast<std::size_t>(config.relative_dims) * heads;
  const std::uint32_t n_expert = config.expert_count;
  const std::uint32_t n_used = config.expert_used_count;
  const std::size_t expert_ff = config.expert_feed_forward_length;
  const std::uint32_t width = config.conv_width;
  const std::uint32_t extent = config.relative_extent;
  const std::uint32_t window = arena.GetInkling2Window();
  const std::uint32_t local_rows =
      models::inkling2::KvLocalPlaneRows(window);
  const std::uint32_t max_context = arena.GetMaxContext();
  const float eps = config.norm_eps_pre;
  const float inv_static = 1.0F / std::sqrt(static_cast<float>(width) + 1.0F);
  const float inv_dynamic =
      1.0F / std::sqrt(static_cast<float>(2 * width) + 1.0F);
  const auto& geometry = arena.GetInkling2KvGeometry();
  __half* k_full = static_cast<__half*>(static_cast<void*>(arena.d_inkling_kv));
  __half* v_full = k_full + geometry.full_plane_elements;
  __half* k_local = v_full + geometry.full_plane_elements;
  __half* v_local = k_local + geometry.local_plane_elements;
  const std::size_t full_slot_plane =
      static_cast<std::size_t>(kv_heads) * max_context * head_dim;
  const std::size_t local_slot_plane =
      static_cast<std::size_t>(kv_heads) * local_rows * head_dim;
  auto s = arena.GetInkling2Scratch();
  float* conv_state_base = arena.d_inkling_conv;
  const InkKeptRowGuard kept_row(
      keep != nullptr ? InkKeptRow{conv_state_base, keep->conv, keep->rows}
                      : InkKeptRow{});
  const std::size_t conv_slot_floats = models::inkling2::ConvStateFloats(config);
  // Verification rows: per-row history stride over all slots; the
  // per-slot base is added at each slot below.
  const std::size_t row_conv_stride =
      static_cast<std::size_t>(config.LoopSlotCount()) * conv_slot_floats;
  hipStream_t stream = arena.stream;
  InkPfTimes pf_times;
  // Copy the requested tap rows, skipping leading rows the consumer will not
  // read (the drafter prime only injects its window tail). Row r keeps its
  // absolute host offset r * tap_count * hidden.
  const auto copy_target_taps = [&](const float* source,
                                    std::uint32_t tap_index) {
    if (tap_host_out == nullptr || tap_first_row >= n) {
      return;
    }
    float* destination =
        tap_host_out +
        (static_cast<std::size_t>(tap_first_row) * tap_count + tap_index) *
            hidden;
    HIP_CHECK(hipMemcpy2DAsync(
        destination, tap_count * hidden * sizeof(float),
        source + static_cast<std::size_t>(tap_first_row) * hidden,
        hidden * sizeof(float), hidden * sizeof(float), n - tap_first_row,
        hipMemcpyDeviceToHost, stream));
  };
  const bool dump = [] {
    const char* env = std::getenv("SUPERROC_INK_DUMP");
    return env != nullptr && std::strcmp(env, "0") != 0;
  }();
  // fp16 projection path is the default (unset = fp16). Set
  // SUPERROC_INK_PF_PROJ=f32 for the old F32 path. Read fresh every pass so
  // one process can compare off vs on via setenv.
  const bool use_fp16_proj = [] {
    const char* env = std::getenv("SUPERROC_INK_PF_PROJ");
    return env == nullptr || std::strcmp(env, "f32") != 0;
  }();
  // exact cast/copy fusion is the default (unset = fused). Set
  // SUPERROC_INK_PF_FUSECAST=0 for today's path (separate norms, the two
  // swa&&!loop D2D copies, separate F16 casts). Read fresh every pass so
  // one process can compare off vs on via setenv.
  const bool use_pf_fusecast = [] {
    const char* env = std::getenv("SUPERROC_INK_PF_FUSECAST");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  // Batched prompt router (one scores GEMM + one sigmoid/bias kernel +
  // one top-k launch per slot), the default since its gate (router test
  // top-1 3/3, PPL rel 0.00113; FAST prompt 441/461/426 -> 510/597/498 tok/s
  // at 512/4K/32K). SUPERROC_INK_PF_ROUTER=perrow keeps the per-row kernel.
  // Read fresh every pass so one process can compare off vs on via setenv.
  const bool use_batched_router = [] {
    const char* env = std::getenv("SUPERROC_INK_PF_ROUTER");
    return env == nullptr || std::strcmp(env, "perrow") != 0;
  }();
  // the exact loop fusions (SUPERROC_INK_LOOP_FUSE=1, read once): the exact loop-walk
  // fusions; off = today's walk. The op-dump hooks (armed visits, and the
  // SUPERROC_INK_DUMP sums for conv + residual) read the pre-fusion buffers, so those
  // visits keep today's form.
  const bool loop_fuse = InkLoopFuseOn();
  // the multi-query mix and K/V conv fusions (SUPERROC_INK_LOOP_FUSE2=1, read once): the multi-query depth
  // mix (the 4 message queries of a loop visit and the 3 attn-res queries of
  // a full-attention visit, one kernel each) and the K/V conv with the k clip
  // / v RMS / F16 plane write in its epilogue (the prologue keeps q / rel, the
  // KV write and the conv copy-backs go away). Armed op-dump visits and the
  // SUPERROC_INK_DUMP sums read d_k / d_v after the conv, so those keep today's
  // form for K/V conv fusion. Off = the plain loop-fusion walk.
  const bool loop_fuse2 = InkLoopFuse2On();
  // the mix + norm fusion's "F32 norm output is dead": every PrefillDenseGemm reader of that
  // activation takes its F16 copy instead (FP4 weights with the fp4 projection
  // path on, Q8_0 weights with K % 256 == 0; anything else reads the F32
  // input). Same conditions as PrefillDenseGemm below.
  const bool fp4proj_on = [] {
    const char* env = std::getenv("SUPERROC_INK_PF_FP4PROJ");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  auto proj_takes_f16 = [&](const models::QwenTensorRef& w) {
    if (w.type == core::GgmlType::kQ4_0_ROCMFP4 ||
        w.type == core::GgmlType::kQ4_0_ROCMFP4_FAST) {
      return fp4proj_on && hidden % 32 == 0;
    }
    if (w.type == core::GgmlType::kQ8_0) {
      return hidden % 256 == 0;
    }
    return false;
  };

  // Workspace: one [n * dim] buffer per transient. Freed at the end.
  float *d_hidden = nullptr, *d_blocks = nullptr, *d_prelude = nullptr;
  float *d_bank = nullptr, *d_bank_out = nullptr, *d_mix = nullptr;
  float *d_msg = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  float *d_rel = nullptr, *d_attn = nullptr, *d_proj = nullptr;
  float *d_conv_tap = nullptr, *d_conv_snap = nullptr;
  float *d_gate = nullptr, *d_gate_pair = nullptr;
  float *d_gate_ranked = nullptr, *d_gain = nullptr, *d_forget = nullptr;
  float *d_ffn_in = nullptr, *d_ffn_out = nullptr, *d_sinks = nullptr;
  float *d_router_scores = nullptr, *d_router_sel = nullptr;
  float *d_taus = nullptr, *d_weights = nullptr, *d_logits_all = nullptr;
  void *d_f16_in0 = nullptr, *d_f16_in1 = nullptr, *d_f16_in2 = nullptr;
  void* d_f16_wide = nullptr;
  int* d_ids = nullptr;
  std::uint32_t* d_tok = nullptr;
  // The mix kernels read lists of device pointers, not snapshots of the
  // activations. A chunk reuses the same six prefixes and the bank pair
  // across all visits. Upload these once in stream order. Reserve one
  // independent scratch list for any future non-prefix block ordering.
  static const bool cache_mix = [] {
    const char* value = std::getenv("SUPERROC_INK_MIX_TABLE");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  constexpr std::size_t kList = 6;
  constexpr std::size_t kBank = kList * kList;
  constexpr std::size_t kTable = kBank + 2;
  const float* mix_host[kTable]{};
  const float** mix_base = nullptr;
  const float** d_mix_ptrs = nullptr;
  // Keep the sizes and ordering in one place. The optional sizing pass
  // sees the same conditional buffers as the binding pass. Every slice is
  // private to this prompt pass and starts on a 256-byte boundary.
  const auto layout = [&](std::uint32_t rows, auto alloc) {
    alloc(static_cast<std::size_t>(rows) * hidden, &d_hidden,
          sizeof(float));
    alloc(5 * static_cast<std::size_t>(rows) * hidden, &d_blocks,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_prelude,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_bank,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_bank_out,
          sizeof(float));
    alloc(3 * static_cast<std::size_t>(rows) * hidden, &d_mix,
          sizeof(float));
    alloc(4 * static_cast<std::size_t>(rows) * hidden, &d_msg,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * attn, &d_q, sizeof(float));
    alloc(static_cast<std::size_t>(rows) * kv, &d_k, sizeof(float));
    alloc(static_cast<std::size_t>(rows) * kv, &d_v, sizeof(float));
    alloc(static_cast<std::size_t>(rows) * rel_dim, &d_rel,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * attn, &d_attn, sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_proj,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * width * kv_heads,
          &d_conv_tap, sizeof(float));
    // Conv snapshot: the parallel chunk kernel must not overwrite its inputs
    // (all call sites run it in place), so it computes into this scratch and
    // the launch copies back. Largest channel count of the six call sites.
    alloc(static_cast<std::size_t>(rows) * std::max(hidden, kv),
          &d_conv_snap, sizeof(float));
    alloc(static_cast<std::size_t>(rows) * attn, &d_gate, sizeof(float));
    alloc(2 * static_cast<std::size_t>(rows) * hidden, &d_gate_pair,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * config.loop_gate_rank,
          &d_gate_ranked, sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_gain,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_forget,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_ffn_in,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * hidden, &d_ffn_out,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * heads, &d_sinks,
          sizeof(float));
    alloc(rows, &d_taus, sizeof(float));
    if (use_fp16_proj) {
      // One F16 copy per live activation: in0/in1/in2 are rows*hidden, wide
      // covers d_attn / d_ffn_in at rows*max(hidden, attn).
      alloc(static_cast<std::size_t>(rows) * hidden, &d_f16_in0,
            sizeof(__half));
      alloc(static_cast<std::size_t>(rows) * hidden, &d_f16_in1,
            sizeof(__half));
      alloc(static_cast<std::size_t>(rows) * hidden, &d_f16_in2,
            sizeof(__half));
      alloc(static_cast<std::size_t>(rows) *
                std::max(hidden, attn),
            &d_f16_wide, sizeof(__half));
    }
    if (use_batched_router) {
      // Scores GEMM output doubles as the prob buffer (sigmoid in place);
      // sel needs its own buffer. n_expert is known here (128 on this
      // model); both are rows * n_expert floats.
      alloc(static_cast<std::size_t>(rows) * n_expert,
            &d_router_scores, sizeof(float));
      alloc(static_cast<std::size_t>(rows) * n_expert, &d_router_sel,
            sizeof(float));
    }
    alloc(static_cast<std::size_t>(rows) * n_used, &d_weights,
          sizeof(float));
    alloc(static_cast<std::size_t>(rows) * n_used, &d_ids, sizeof(int));
    alloc(rows, &d_tok, sizeof(std::uint32_t));
    alloc(kList + (cache_mix ? kTable : 0), &mix_base,
          sizeof(const float*));
  };
  if (want_all_logits) d_logits_all = logits_all_out_or_null;

  static const bool use_slab = [] {
    const char* value = std::getenv("SUPERROC_INK_PF_SLAB");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  // SUPERROC_INK_PF_KEEP=1 (read once). Unset keeps today's allocate-and-free
  // path. Set keeps one grow-only slab for the process: one prompt pass runs
  // at a time, and ForwardPromptBatch waits for the last one before another
  // session's pass starts. SUPERROC_INK_PF_RESERVE sizes that slab for
  // max(n, rows) on the first pass. A later pass that needs more synchronizes,
  // frees the slab, and allocates the larger size. The slab is not freed at
  // the end of a pass.
  static const bool use_keep = [] {
    const char* value = std::getenv("SUPERROC_INK_PF_KEEP");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  static const std::uint32_t reserve_rows = [] {
    const char* value = std::getenv("SUPERROC_INK_PF_RESERVE");
    if (value == nullptr || value[0] == '\0') return 0u;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed > 100000000ul) return 0u;
    return static_cast<std::uint32_t>(parsed);
  }();
  // Both per-pass ownership modes release device memory on every exit,
  // including a failed allocation or a failed upload before the layer walk
  // begins. The kept slab is not one of them.
  auto release = [](void* ptr) { (void)hipFree(ptr); };
  using Allocation = std::unique_ptr<void, decltype(release)>;
  Allocation slab(nullptr, release);
  std::vector<Allocation> separate;
  constexpr std::size_t alignment = 256;
  auto bytes_for = [](std::size_t count, std::size_t element) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (count > (limit - (alignment - 1)) / element)
      throw std::overflow_error("inkling2 prefill buffer size overflow");
    return count * element;
  };
  auto padded = [](std::size_t bytes) {
    return (bytes + alignment - 1) & ~(alignment - 1);
  };
  auto total_for = [&](std::uint32_t rows) {
    std::size_t total = 0;
    layout(rows, [&](std::size_t count, auto**, std::size_t element) {
      const auto bytes = padded(bytes_for(count, element));
      if (bytes > std::numeric_limits<std::size_t>::max() - total)
        throw std::overflow_error("inkling2 prefill workspace size overflow");
      total += bytes;
    });
    return total;
  };
  if (use_keep) {
    struct Kept {
      void* base = nullptr;
      std::size_t bytes = 0;
    };
    static Kept kept;
    const std::uint32_t fit =
        (kept.base == nullptr && reserve_rows > n) ? reserve_rows : n;
    const std::size_t need = total_for(fit);
    if (need > kept.bytes) {
      if (kept.base != nullptr) {
        HIP_CHECK(hipStreamSynchronize(stream));
        (void)hipFree(kept.base);
        kept.base = nullptr;
        kept.bytes = 0;
      }
      if (need > 0) {
        void* base = nullptr;
        HIP_CHECK(hipMalloc(&base, need));
        kept.base = base;
        kept.bytes = need;
        static const bool logged = [need] {
          std::fprintf(stderr, "SUPERROC_INK_PF_KEEP 1 (%zu bytes)\n", need);
          return true;
        }();
        (void)logged;
      }
    }
    std::size_t offset = 0;
    layout(n, [&](std::size_t count, auto** ptr, std::size_t element) {
      const auto bytes = bytes_for(count, element);
      void* data = nullptr;
      if (bytes) {
        data = static_cast<std::byte*>(kept.base) + offset;
        offset += padded(bytes);
      }
      *ptr = static_cast<std::remove_pointer_t<decltype(ptr)>>(data);
    });
  } else {
    if (use_slab) {
      const std::size_t total = total_for(n);
      void* base = nullptr;
      const auto status = hipMalloc(&base, total);
      if (status == hipErrorOutOfMemory) {
        // Fragmentation may still allow the original separate allocations.
        (void)hipGetLastError();
      } else {
        HIP_CHECK(status);
        slab.reset(base);
        static const bool logged = [total] {
          std::fprintf(stderr,
                       "SUPERROC_INK_PF_SLAB 1 (first pass %zu bytes)\n",
                       total);
          return true;
        }();
        (void)logged;
      }
    }
    std::size_t offset = 0;
    layout(n, [&](std::size_t count, auto** ptr, std::size_t element) {
      const auto bytes = bytes_for(count, element);
      void* data = nullptr;
      if (bytes && slab) {
        data = static_cast<std::byte*>(slab.get()) + offset;
        offset += padded(bytes);
      } else if (bytes) {
        HIP_CHECK(hipMalloc(&data, bytes));
        separate.push_back(Allocation(data, release));
      }
      *ptr = static_cast<std::remove_pointer_t<decltype(ptr)>>(data);
    });
  }

  // SUPERROC_INK_PF_RESERVE: on the first prompt pass, grow the expert
  // scratch to the size a pass of that many rows needs. Later passes then
  // do not grow it. The served path is the F16 pipeline (Ensure + EnsurePipe).
  if (reserve_rows > 0) {
    static bool reserved = false;
    if (!reserved) {
      const std::uint32_t rows = std::max(n, reserve_rows);
      InkReservePromptScratch(rows, n_expert, n_used, hidden, expert_ff);
      reserved = true;
    }
  }

  // Copy token ids to device and run the batched embedding + token norm.
  {
    std::vector<std::uint32_t> h_tok(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      h_tok[i] = static_cast<std::uint32_t>(tokens[i]);
    }
    HIP_CHECK(hipMemcpyAsync(d_tok, h_tok.data(), n * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, stream));
  }
  pf_times.Begin(stream, InkPfTimes::kEmbed);
  const int prof_prelude = Inkling2ProfileBegin(stream);
  LaunchBatchedEmbeddingLookup(weights.token_embd.data,
                               weights.token_embd.type, d_tok, d_hidden, n,
                               hidden, stream);
  LaunchBatchedRMSNorm(d_hidden,
                       static_cast<const float*>(weights.token_embd_norm.data),
                       d_hidden, nullptr, n, hidden, eps, stream);
  // Raw image rows. llama.cpp normalizes token rows only, so each image row
  // overwrites the placeholder lookup after the norm. One copy per contiguous
  // run of slots. n_img == 0 leaves the token rows as they are.
  if (n_img > 0) {
    std::uint32_t run = 0;
    while (run < n_img) {
      std::uint32_t end = run + 1;
      while (end < n_img &&
             image_slots[end] == image_slots[run] + (end - run)) {
        ++end;
      }
      const std::uint32_t len = end - run;
      HIP_CHECK(hipMemcpyAsync(
          d_hidden + static_cast<std::size_t>(image_slots[run]) * hidden,
          image_rows + static_cast<std::size_t>(run) * hidden,
          static_cast<std::size_t>(len) * hidden * sizeof(float),
          hipMemcpyDeviceToDevice, stream));
      run = end;
    }
  }
  Inkling2ProfileEnd(prof_prelude, kInkling2ProfileNormsMix, stream);
  pf_times.Set(InkPfTimes::kOther);

  const models::inkling2::Walk walk = models::inkling2::WalkOrder(config);
  std::vector<std::size_t> blocks;
  std::vector<std::size_t> prelude_blocks;
  bool bank_out_ready = false;
  bool prelude_saved = false;
  std::size_t blocks_count = 0;

  // Per-token taus for the full-attention scale.
  {
    std::vector<float> h_taus(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      h_taus[i] =
          Inkling2Tau(pos0 + i, config.log_scale_alpha, config.log_scale_floor);
    }
    HIP_CHECK(hipMemcpyAsync(d_taus, h_taus.data(), n * sizeof(float),
                             hipMemcpyHostToDevice, stream));
  }
  {
    if (cache_mix) {
      for (std::size_t b = 0; b < kList; ++b) {
        auto* dst = mix_host + b * kList;
        for (std::size_t i = 0; i < b; ++i)
          dst[i] = d_blocks + i * static_cast<std::size_t>(n) * hidden;
        dst[b] = d_hidden;
      }
      mix_host[kBank] = d_bank;
      mix_host[kBank + 1] = d_bank_out;
      HIP_CHECK(hipMemcpyAsync(mix_base, mix_host, sizeof(mix_host),
                               hipMemcpyHostToDevice, stream));
    }
    const auto select_mix = [&](const float* const* states, std::size_t count,
                                bool banks = false) -> const float** {
      if (count == 0 || count > kList)
        throw std::runtime_error("inkling2: invalid depth mix count");
      if (cache_mix) {
        const auto offset = banks ? kBank : (count - 1) * kList;
        if ((!banks || count == 2) &&
            std::equal(states, states + count, mix_host + offset))
          return mix_base + offset;
      }
      auto** scratch = mix_base + (cache_mix ? kTable : 0);
      HIP_CHECK(hipMemcpyAsync(scratch, states, count * sizeof(const float*),
                               hipMemcpyHostToDevice, stream));
      return scratch;
    };
    std::uint32_t visit = 0;
    for (const auto& entry : walk) {
      const auto& layer = weights.layers[entry.physical];
      const bool swa = config.LayerIsInklingSwa(entry.physical);
      const bool loop = entry.pass >= 1;
      // Q4 per-op dump: armed only at the target slot (last row).
      const Inkling2OpDumpSink op_sink = GetInkling2OpDumpSink();
      const bool op_armed =
          op_sink.base != nullptr && entry.slot == op_sink.slot;
      const std::uint32_t hidden32 = static_cast<std::uint32_t>(hidden);
      const std::uint32_t attn32 = static_cast<std::uint32_t>(attn);
      const std::uint32_t kv32 = static_cast<std::uint32_t>(kv);
      const std::uint32_t rel32 = static_cast<std::uint32_t>(rel_dim);
      if (loop && entry.ip == config.loop_start) {
        if (blocks.size() < prelude_blocks.size() + 2 || !bank_out_ready) {
          throw std::runtime_error("inkling2 prefill: re-entered pass no bank");
        }
        HIP_CHECK(hipMemcpyAsync(d_bank,
                                 d_blocks + blocks.back() * n * hidden,
                                 static_cast<std::size_t>(n) * hidden *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_hidden, d_prelude,
                                 static_cast<std::size_t>(n) * hidden *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, stream));
        blocks = prelude_blocks;
        blocks_count = blocks.size();
      }
      int prof_msg = -1;
      if (loop) {
        pf_times.Set(InkPfTimes::kCtrl);
        prof_msg = Inkling2ProfileBegin(stream);
        if (layer.loop_msg_query.empty()) {
          throw std::runtime_error("inkling2: loop layer has no message query");
        }
        const float* st[2] = {d_bank, d_bank_out};
        d_mix_ptrs = select_mix(st, 2, true);
        const float* mq =
            static_cast<const float*>(layer.loop_msg_query.data);
        // multi-query mix (LOOP_FUSE2=1): the 4 message queries in ONE kernel (one pass
        // over the two bank states; same partials, tree, softmaxes, blends).
        if (loop_fuse2) {
          PrefillDepthMixQOut o{};
          for (std::uint32_t j = 0; j < 4; ++j) {
            o.out[j] = d_msg + j * static_cast<std::size_t>(n) * hidden;
          }
          LaunchPrefillDepthMixQ(d_mix_ptrs, 2, 4, mq, o,
                                 static_cast<std::uint32_t>(hidden), n, eps,
                                 false, stream);
        } else {
          for (std::uint32_t j = 0; j < 4; ++j) {
            LaunchPrefillDepthMix(d_mix_ptrs, 2, mq + j * hidden,
                                  d_msg +
                                      j * static_cast<std::size_t>(n) * hidden,
                                  static_cast<std::uint32_t>(hidden), 1, n,
                                  eps, stream);
          }
        }
      }
      Inkling2ProfileEnd(prof_msg, kInkling2ProfileControl, stream);
      pf_times.Set(InkPfTimes::kOther);
      // tap: the residual entering this visit (d_hidden after the
      // re-entered-pass reset above; the message mix writes d_msg only).
      // This is the capture point, batched over every row.
      if (tap_host_out != nullptr) {
        if (const auto tap_index = arena.GetTargetLayerCaptureIndex(visit);
            tap_index.has_value()) {
          copy_target_taps(d_hidden, *tap_index);
        }
      }
      ++visit;
      const bool block_start = entry.ip % config.mix_block_size == 0;
      std::size_t slot_block_idx = 0;
      bool have_slot_block = false;
      // Save the pre-norm stream (decode saves slot_block before the mixes
      // but pushes it after the attention residual).
      if (block_start) {
        if (blocks.size() >= 5 || blocks_count >= 5) {
          throw std::runtime_error("inkling2: too many block starts");
        }
        slot_block_idx = blocks_count++;
        have_slot_block = true;
        HIP_CHECK(hipMemcpyAsync(
            d_blocks + slot_block_idx * static_cast<std::size_t>(n) * hidden,
            d_hidden, static_cast<std::size_t>(n) * hidden * sizeof(float),
            hipMemcpyDeviceToDevice, stream));
      }
      float* d_in0 = d_mix;
      float* d_in1 = d_mix + static_cast<std::size_t>(n) * hidden;
      float* d_in2 = d_mix + 2 * static_cast<std::size_t>(n) * hidden;
      // fused no-mix visits skip the d_hidden input copies (the loop
      // controller reads d_hidden as its source, the non-loop norms run
      // out of place from d_hidden). Armed op-dump visits keep today's
      // copies so stages 0/1/2 capture the same bytes. FUSECAST=0 keeps
      // today's copies.
      const bool d4_no_input_copy = use_pf_fusecast &&
                                    layer.attn_res_query.empty() && !op_armed;
      // dual-store norms write the F16 copy inline (no separate casts below)
      const bool dual_norm = use_fp16_proj && use_pf_fusecast;
      // copy skip / mix + norm (LOOP_FUSE=1; armed op-dump visits keep today's form):
      //  copy skip: the two blend copies d_in1 / d_in2 <- d_in0 of a swa visit are
      //      dead in a non-loop visit (k / v read d_in0 through the FUSECAST
      //      aliases) and redundant in a loop visit (the three controllers
      //      start from the same blend: below j = 1, 2 read d_in0 and j = 0
      //      runs last, in place), so they are not launched.
      //  mix + norm: a non-loop visit has nothing between its attention mix(es) and
      //      the norm(s), so each mix runs its norm in the same kernel
      //      (f4_attn_done); the F32 norm output is written only where some
      //      reader takes it.
      const bool f3_no_blend_copies =
          loop_fuse && !op_armed && (loop || use_pf_fusecast);
      const bool f4_attn = loop_fuse && !loop && !op_armed;
      bool f4_attn_done = false;
      pf_times.Set(InkPfTimes::kNorm);
      const int prof_mix = Inkling2ProfileBegin(stream);
      if (!layer.attn_res_query.empty()) {
        std::vector<const float*> h_states;
        h_states.reserve(blocks.size() + 1);
        for (std::size_t b : blocks) {
          h_states.push_back(d_blocks + b * static_cast<std::size_t>(n) * hidden);
        }
        h_states.push_back(d_hidden);
        d_mix_ptrs = select_mix(h_states.data(), h_states.size());
        const float* rq = static_cast<const float*>(layer.attn_res_query.data);
        const std::uint32_t mix_count =
            static_cast<std::uint32_t>(h_states.size());
        // the fused kernel covers 2..6 states; other shapes keep the two launches
        const bool f4_mix =
            f4_attn && PrefillDepthMixNormFits(mix_count, hidden);
        if (swa) {
          if (f4_mix) {
            // d_in0's F32 norm output is dead when every reader (q / k / v /
            // rel / sink / gate; k and v through the d_in0 alias) takes F16
            const bool in0_f32_dead =
                dual_norm && proj_takes_f16(layer.attn_q) &&
                proj_takes_f16(layer.attn_k) && proj_takes_f16(layer.attn_v) &&
                proj_takes_f16(layer.attn_rel) &&
                proj_takes_f16(layer.attn_sink_proj) &&
                proj_takes_f16(layer.attn_gate);
            LaunchPrefillDepthMixNorm(
                d_mix_ptrs, mix_count, rq,
                static_cast<const float*>(layer.attn_norm.data),
                in0_f32_dead ? nullptr : d_in0,
                dual_norm ? d_f16_in0 : nullptr,
                static_cast<std::uint32_t>(hidden), 1, n, eps, stream);
            f4_attn_done = true;
          } else {
            LaunchPrefillDepthMix(d_mix_ptrs, mix_count, rq, d_in0,
                                  static_cast<std::uint32_t>(hidden), 1, n, eps,
                                  stream);
          }
          if (!f3_no_blend_copies) {
            HIP_CHECK(hipMemcpyAsync(d_in1, d_in0,
                                     static_cast<std::size_t>(n) * hidden *
                                         sizeof(float),
                                     hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_in2, d_in0,
                                     static_cast<std::size_t>(n) * hidden *
                                         sizeof(float),
                                     hipMemcpyDeviceToDevice, stream));
          }
        } else {
          // per query j (q / k / v): its norm weight, its F16 copy, and
          // whether the F32 norm output is dead (both readers of that buffer,
          // its GEMM and, for k / v, the conv-tap projection, take F16)
          const auto norm_w = [&](std::uint32_t j) -> const float* {
            return j == 0
                       ? static_cast<const float*>(layer.attn_q_inp_norm.data)
                       : (j == 1
                              ? static_cast<const float*>(
                                    layer.attn_k_inp_norm.data)
                              : static_cast<const float*>(
                                    layer.attn_v_inp_norm.data));
          };
          const auto f16_out = [&](std::uint32_t j) -> void* {
            return j == 0 ? d_f16_in0 : (j == 1 ? d_f16_in1 : d_f16_in2);
          };
          const auto f32_dead = [&](std::uint32_t j) {
            return dual_norm &&
                   (j == 0 ? (proj_takes_f16(layer.attn_q) &&
                              proj_takes_f16(layer.attn_rel) &&
                              proj_takes_f16(layer.attn_sink_proj) &&
                              proj_takes_f16(layer.attn_gate))
                           : (j == 1 ? (proj_takes_f16(layer.attn_k) &&
                                        proj_takes_f16(layer.attn_k_conv_proj))
                                     : (proj_takes_f16(layer.attn_v) &&
                                        proj_takes_f16(layer.attn_v_conv_proj))));
          };
          // multi-query mix (LOOP_FUSE2=1): the 3 attn-res queries in ONE kernel over
          // the block states (one pass instead of three), each blend followed
          // by its own norm when f4_mix (the mix + norm form per query).
          const bool f5_mix =
              loop_fuse2 && PrefillDepthMixQFits(mix_count, 3, hidden, f4_mix);
          if (f5_mix) {
            PrefillDepthMixQOut o{};
            for (std::uint32_t j = 0; j < 3; ++j) {
              o.out[j] = d_mix + j * static_cast<std::size_t>(n) * hidden;
              if (f4_mix) {
                o.weight[j] = norm_w(j);
                if (f32_dead(j)) {
                  o.out[j] = nullptr;
                }
                o.out16[j] = dual_norm ? static_cast<__half*>(f16_out(j))
                                       : nullptr;
              }
            }
            LaunchPrefillDepthMixQ(d_mix_ptrs, mix_count, 3, rq, o,
                                   static_cast<std::uint32_t>(hidden), n, eps,
                                   f4_mix, stream);
            f4_attn_done = f4_mix;
          } else {
            for (std::uint32_t j = 0; j < 3; ++j) {
              float* mix_out = j == 0 ? d_in0 : (j == 1 ? d_in1 : d_in2);
              if (f4_mix) {
                LaunchPrefillDepthMixNorm(
                    d_mix_ptrs, mix_count, rq + j * hidden, norm_w(j),
                    f32_dead(j) ? nullptr : mix_out,
                    dual_norm ? f16_out(j) : nullptr,
                    static_cast<std::uint32_t>(hidden), 1, n, eps, stream);
              } else {
                LaunchPrefillDepthMix(
                    d_mix_ptrs, mix_count, rq + j * hidden, mix_out,
                    static_cast<std::uint32_t>(hidden), 1, n, eps, stream);
              }
            }
            f4_attn_done = f4_mix;
          }
        }
      } else {
        if (!d4_no_input_copy) {
          HIP_CHECK(hipMemcpyAsync(d_in0, d_hidden,
                                   static_cast<std::size_t>(n) * hidden *
                                       sizeof(float),
                                   hipMemcpyDeviceToDevice, stream));
          HIP_CHECK(hipMemcpyAsync(d_in1, d_hidden,
                                   static_cast<std::size_t>(n) * hidden *
                                       sizeof(float),
                                   hipMemcpyDeviceToDevice, stream));
          HIP_CHECK(hipMemcpyAsync(d_in2, d_hidden,
                                   static_cast<std::size_t>(n) * hidden *
                                       sizeof(float),
                                   hipMemcpyDeviceToDevice, stream));
        }
      }
      Inkling2ProfileEnd(prof_mix, kInkling2ProfileNormsMix, stream);
      SnapOpStage(op_sink, op_armed, 0, d_in0, hidden32, hidden32, stream);
      SnapOpStage(op_sink, op_armed, 1, d_in1, hidden32, hidden32, stream);
      SnapOpStage(op_sink, op_armed, 2, d_in2, hidden32, hidden32, stream);
      int prof_actrl = -1;
      if (loop) {
        pf_times.Set(InkPfTimes::kCtrl);
        prof_actrl = Inkling2ProfileBegin(stream);
        // copy skip (LOOP_FUSE=1): a swa loop visit's three controllers start
        // from the same blend, which sits in d_in0 (the two copies above are
        // gone): j = 1 and j = 2 read cur_src = d_in0 and write d_in_j, and
        // j = 0 runs LAST, in place on d_in0 (today's form). Same arithmetic
        // per row (the copies held the same bytes); only the launch order
        // changes. Armed op-dump visits and full-attention visits (three
        // separate mixes) keep today's order and sources.
        const bool f3_ctrl = f3_no_blend_copies && swa &&
                             !layer.attn_res_query.empty();
        const std::uint32_t ctrl_j[3] = {f3_ctrl ? 1u : 0u,
                                         f3_ctrl ? 2u : 1u,
                                         f3_ctrl ? 0u : 2u};
        for (std::uint32_t i = 0; i < 3; ++i) {
          const std::uint32_t j = ctrl_j[i];
          float* cur_in = j == 0 ? d_in0 : (j == 1 ? d_in1 : d_in2);
          // no-copy visits read the residual from d_hidden and write
          // the combined result to d_in_j; mixed visits keep today's
          // in-place update of the mix output.
          const float* cur_src =
              f3_ctrl ? d_in0 : (d4_no_input_copy ? d_hidden : cur_in);
          PrefillControl(layer.loop_ctrl_down[j], layer.loop_ctrl_gain[j],
                         layer.loop_ctrl_forget[j], cur_src, cur_in,
                         d_msg + j * static_cast<std::size_t>(n) * hidden,
                         config.loop_gate_rank, hidden, n, d_gate_pair,
                         d_gate_ranked, d_gain, d_forget, stream);
        }
        SnapOpStage(op_sink, op_armed, 28, d_in0, hidden32, hidden32, stream);
      }
      Inkling2ProfileEnd(prof_actrl, kInkling2ProfileControl, stream);
      pf_times.Set(InkPfTimes::kNorm);
      const int prof_norm = Inkling2ProfileBegin(stream);
      // dual-store norms write the F16 copy inline (no separate casts
      // below); in swa && !loop the two D2D copies are dropped and k / v
      // read d_in0 directly. FUSECAST=0 keeps today's launches exactly.
      // no-copy non-loop visits run the norms OUT OF PLACE (input
      // d_hidden, output d_in_j). Same kernel, same arithmetic.
      // mix + norm: a fused visit's norm already ran inside its mix kernel above.
      const float* d4_norm_in = (d4_no_input_copy && !loop) ? d_hidden : nullptr;
      // dead F32 norm outputs (SUPERROC_INK_DEAD_F32=1): d_in0 feeds q / rel /
      // sink / gate, d_in1 k (+ its conv-tap projection outside swa), d_in2
      // v (+ its conv-tap projection); in a fused swa && !loop visit k and v
      // read d_in0 too. When every reader takes F16 the F32 store is skipped.
      const bool dead_ok = InkDeadF32On() && dual_norm && !op_armed && !dump;
      const bool q_f16 = proj_takes_f16(layer.attn_q) &&
                         proj_takes_f16(layer.attn_rel) &&
                         proj_takes_f16(layer.attn_sink_proj) &&
                         proj_takes_f16(layer.attn_gate);
      const bool k_f16 =
          proj_takes_f16(layer.attn_k) &&
          (swa || proj_takes_f16(layer.attn_k_conv_proj));
      const bool v_f16 =
          proj_takes_f16(layer.attn_v) &&
          (swa || proj_takes_f16(layer.attn_v_conv_proj));
      const bool dead0 = dead_ok && q_f16;
      const bool dead1 = dead_ok && k_f16;
      const bool dead2 = dead_ok && v_f16;
      if (f4_attn_done) {
        // nothing to launch (the F16 copies were stored by the fused mix)
      } else if (swa && !loop) {
        const float* norm_in = (d4_norm_in != nullptr) ? d4_norm_in : d_in0;
        if (dual_norm) {
          const bool dead_all =
              dead0 && (use_pf_fusecast ? (k_f16 && v_f16) : true);
          LaunchBatchedRMSNormF16Store(
              norm_in, static_cast<const float*>(layer.attn_norm.data),
              dead_all ? nullptr : d_in0, d_f16_in0, n, hidden, eps, stream);
        } else {
          LaunchBatchedRMSNorm(norm_in,
                               static_cast<const float*>(layer.attn_norm.data),
                               d_in0, nullptr, n, hidden, eps, stream);
        }
        if (!use_pf_fusecast) {
          HIP_CHECK(hipMemcpyAsync(d_in1, d_in0,
                                   static_cast<std::size_t>(n) * hidden *
                                       sizeof(float),
                                   hipMemcpyDeviceToDevice, stream));
          HIP_CHECK(hipMemcpyAsync(d_in2, d_in0,
                                   static_cast<std::size_t>(n) * hidden *
                                       sizeof(float),
                                   hipMemcpyDeviceToDevice, stream));
        }
      } else if (swa) {
        for (std::uint32_t j = 0; j < 3; ++j) {
          float* cur_in = j == 0 ? d_in0 : (j == 1 ? d_in1 : d_in2);
          void* cur_f16 =
              j == 0 ? d_f16_in0 : (j == 1 ? d_f16_in1 : d_f16_in2);
          if (dual_norm) {
            const bool dead_j = j == 0 ? dead0 : (j == 1 ? dead1 : dead2);
            LaunchBatchedRMSNormF16Store(
                cur_in, static_cast<const float*>(layer.attn_norm.data),
                dead_j ? nullptr : cur_in, cur_f16, n, hidden, eps, stream);
          } else {
            LaunchBatchedRMSNorm(cur_in,
                                 static_cast<const float*>(layer.attn_norm.data),
                                 cur_in, nullptr, n, hidden, eps, stream);
          }
        }
      } else {
        // no-copy non-loop visits read d_hidden out of place; loop and
        // mixed visits keep today's in-place inputs.
        const float* nin0 =
            (d4_norm_in != nullptr) ? d4_norm_in : d_in0;
        const float* nin1 =
            (d4_norm_in != nullptr) ? d4_norm_in : d_in1;
        const float* nin2 =
            (d4_norm_in != nullptr) ? d4_norm_in : d_in2;
        if (dual_norm) {
          LaunchBatchedRMSNormF16Store(
              nin0, static_cast<const float*>(layer.attn_q_inp_norm.data),
              dead0 ? nullptr : d_in0, d_f16_in0, n, hidden, eps, stream);
          LaunchBatchedRMSNormF16Store(
              nin1, static_cast<const float*>(layer.attn_k_inp_norm.data),
              dead1 ? nullptr : d_in1, d_f16_in1, n, hidden, eps, stream);
          LaunchBatchedRMSNormF16Store(
              nin2, static_cast<const float*>(layer.attn_v_inp_norm.data),
              dead2 ? nullptr : d_in2, d_f16_in2, n, hidden, eps, stream);
        } else {
          LaunchBatchedRMSNorm(nin0,
                               static_cast<const float*>(layer.attn_q_inp_norm.data),
                               d_in0, nullptr, n, hidden, eps, stream);
          LaunchBatchedRMSNorm(nin1,
                               static_cast<const float*>(layer.attn_k_inp_norm.data),
                               d_in1, nullptr, n, hidden, eps, stream);
          LaunchBatchedRMSNorm(nin2,
                               static_cast<const float*>(layer.attn_v_inp_norm.data),
                               d_in2, nullptr, n, hidden, eps, stream);
        }
      }
      Inkling2ProfileEnd(prof_norm, kInkling2ProfileNormsMix, stream);
      // in swa && !loop with fusion, d_in1 / d_in2 were not refreshed
      // after the norm (copies dropped), so every post-norm reader uses the
      // aliases below (d_in0 / d_f16_in0 there, d_in1 / d_in2 elsewhere).
      const float* d_in_k = (use_pf_fusecast && swa && !loop) ? d_in0 : d_in1;
      const float* d_in_v = (use_pf_fusecast && swa && !loop) ? d_in0 : d_in2;
      SnapOpStage(op_sink, op_armed, 3, d_in0, hidden32, hidden32, stream);
      SnapOpStage(op_sink, op_armed, 4, d_in_k, hidden32, hidden32, stream);
      SnapOpStage(op_sink, op_armed, 5, d_in_v, hidden32, hidden32, stream);
      // Q5(1): one F16 conversion of each normed activation, shared by
      // q / k / v / rel (+ sink / gate below). Same stream, so the GEMMs
      // below consume each staging buffer before it is reused.
      // the dual-store norms above already wrote the F16 copies, so the
      // three casts go away when fused; FUSECAST=0 keeps them exactly.
      const void* f16_in0 = nullptr;
      const void* f16_in1 = nullptr;
      const void* f16_in2 = nullptr;
      if (use_fp16_proj) {
        if (!use_pf_fusecast) {
          const std::size_t in_elems = static_cast<std::size_t>(n) * hidden;
          LaunchFloatToFp16(d_in0, d_f16_in0, in_elems, stream);
          LaunchFloatToFp16(d_in1, d_f16_in1, in_elems, stream);
          LaunchFloatToFp16(d_in2, d_f16_in2, in_elems, stream);
        }
        f16_in0 = d_f16_in0;
        if (use_pf_fusecast && swa && !loop) {
          f16_in1 = d_f16_in0;
          f16_in2 = d_f16_in0;
        } else {
          f16_in1 = d_f16_in1;
          f16_in2 = d_f16_in2;
        }
      }
      // q/rel/sink run on the side stream (no global scratch or stream-keyed buffers);
      // k/v stay on main with their convs (shared d_conv_tap/d_conv_snap).
      // Disabled (everything on main, today's order) when the op dump /
      // slot trace / dump hooks are armed, or SUPERROC_INK_PF_SIDE=0.
      const bool use_side =
          InkPfSideOn() && !dump && !op_armed &&
          GetInkling2SlotTrace() == nullptr && InkPfSideEnsure();
      InkPfSideState& pf_side = InkPfSideStateGet();
      hipStream_t qrs_stream = use_side ? pf_side.stream : stream;
      if (use_side) {
        HIP_CHECK(hipEventRecord(pf_side.e0, stream));
        HIP_CHECK(hipStreamWaitEvent(qrs_stream, pf_side.e0, 0));
      }
      pf_times.Set(InkPfTimes::kGemm);
      const int prof_qkv = Inkling2ProfileBegin(stream);
      PrefillDenseGemm(layer.attn_q, d_in0, d_q, n,
                       static_cast<std::uint32_t>(attn),
                       static_cast<std::uint32_t>(hidden), qrs_stream, f16_in0);
      // d_in_k / d_in_v are d_in0 in fused swa && !loop visits.
      PrefillDenseGemm(layer.attn_k, d_in_k, d_k, n,
                       static_cast<std::uint32_t>(kv),
                       static_cast<std::uint32_t>(hidden), stream, f16_in1);
      PrefillDenseGemm(layer.attn_v, d_in_v, d_v, n,
                       static_cast<std::uint32_t>(kv),
                       static_cast<std::uint32_t>(hidden), stream, f16_in2);
      PrefillDenseGemm(layer.attn_rel, d_in0, d_rel, n,
                       static_cast<std::uint32_t>(rel_dim),
                       static_cast<std::uint32_t>(hidden), qrs_stream, f16_in0);
      if (use_side) {
        // The sink projection only needs d_in0/f16_in0 (ready at E0), so it
        // runs early on the side stream; the main stream keeps today's
        // position (below) when the side stream is disabled.
        PrefillDenseGemm(layer.attn_sink_proj, d_in0, d_sinks, n, heads,
                         static_cast<std::uint32_t>(hidden), qrs_stream,
                         f16_in0);
        HIP_CHECK(hipEventRecord(pf_side.e1, qrs_stream));
      }
      Inkling2ProfileEnd(prof_qkv, kInkling2ProfileProj, stream);
      SnapOpStage(op_sink, op_armed, 6, d_q, attn32, attn32, stream);
      SnapOpStage(op_sink, op_armed, 7, d_k, kv32, kv32, stream);
      SnapOpStage(op_sink, op_armed, 8, d_v, kv32, kv32, stream);
      SnapOpStage(op_sink, op_armed, 9, d_rel, rel32, rel32, stream);
      float* slot_conv = conv_state_base + entry.slot * conv_slot_floats;
      float* row_slot_out =
          row_conv_out == nullptr
              ? nullptr
              : row_conv_out +
                    static_cast<std::size_t>(entry.slot) * conv_slot_floats;
      const bool is_local =
          geometry.local_ordinal[entry.slot] != 0xff;
      const std::uint32_t ordinal = is_local
                                        ? geometry.local_ordinal[entry.slot]
                                        : geometry.full_ordinal[entry.slot];
      if (ordinal == 0xff) {
        throw std::runtime_error("inkling2: cache slot has no plane ordinal");
      }
      const std::uint32_t plane_rows = is_local ? local_rows : max_context;
      const std::size_t slot_plane =
          is_local ? local_slot_plane : full_slot_plane;
      __half* k_base = (is_local ? k_local : k_full) +
                       static_cast<std::size_t>(ordinal) * slot_plane;
      __half* v_base = (is_local ? v_local : v_full) +
                       static_cast<std::size_t>(ordinal) * slot_plane;
      // K/V conv fusion (LOOP_FUSE2=1): the K/V convs take the prologue's k clip / v
      // RMS and the F16 plane write into their epilogue (no snap, no
      // copy-back, no F32 k / v); the prologue keeps q / rel and the KV write
      // goes away. The epilogue needs a 256-thread conv block = whole heads of
      // one token. Armed op-dump visits and the dump sums read d_k / d_v
      // after the conv (stages 10/11/13/14), so they keep today's form.
      const bool f2 = loop_fuse2 && !op_armed && !dump &&
                      256u % head_dim == 0 && kv32 % 256u == 0;
      if (swa) {
        pf_times.Set(InkPfTimes::kAConv);
        const int prof_kvconv = Inkling2ProfileBegin(stream);
        if (f2) {
          LaunchPrefillConvChunkKv(
              d_k, slot_conv, models::inkling2::ConvSegK(),
              static_cast<const float*>(layer.attn_k_conv.data), nullptr,
              head_dim, nullptr, static_cast<std::uint32_t>(kv), width,
              inv_static, n, stream, row_slot_out, row_conv_stride, head_dim,
              k_base, plane_rows, pos0, true, config.qk_clip, eps);
          LaunchPrefillConvChunkKv(
              d_v, slot_conv, models::inkling2::ConvSegV(config),
              static_cast<const float*>(layer.attn_v_conv.data), nullptr,
              head_dim, nullptr, static_cast<std::uint32_t>(kv), width,
              inv_static, n, stream, row_slot_out, row_conv_stride, head_dim,
              v_base, plane_rows, pos0, false, config.qk_clip, eps);
        } else {
          LaunchPrefillConvChunk(
              d_k, slot_conv, models::inkling2::ConvSegK(),
              static_cast<const float*>(layer.attn_k_conv.data), nullptr,
              head_dim, d_k, static_cast<std::uint32_t>(kv), width, inv_static,
              n, stream, row_slot_out, row_conv_stride, d_conv_snap);
          LaunchPrefillConvChunk(
              d_v, slot_conv, models::inkling2::ConvSegV(config),
              static_cast<const float*>(layer.attn_v_conv.data), nullptr,
              head_dim, d_v, static_cast<std::uint32_t>(kv), width, inv_static,
              n, stream, row_slot_out, row_conv_stride, d_conv_snap);
        }
        Inkling2ProfileEnd(prof_kvconv, kInkling2ProfileConv, stream);
      } else {
        pf_times.Set(InkPfTimes::kGemm);
        const int prof_ck = Inkling2ProfileBegin(stream);
        PrefillDenseGemm(layer.attn_k_conv_proj, d_in1, d_conv_tap, n,
                         width * kv_heads, static_cast<std::uint32_t>(hidden),
                         stream, f16_in1);
        Inkling2ProfileEnd(prof_ck, kInkling2ProfileProj, stream);
        pf_times.Set(InkPfTimes::kAConv);
        const int prof_ckv = Inkling2ProfileBegin(stream);
        if (f2) {
          LaunchPrefillConvChunkKv(
              d_k, slot_conv, models::inkling2::ConvSegK(),
              static_cast<const float*>(layer.attn_k_conv.data), d_conv_tap,
              head_dim, nullptr, static_cast<std::uint32_t>(kv), width,
              inv_dynamic, n, stream, row_slot_out, row_conv_stride, head_dim,
              k_base, plane_rows, pos0, true, config.qk_clip, eps);
        } else {
          LaunchPrefillConvChunk(
              d_k, slot_conv, models::inkling2::ConvSegK(),
              static_cast<const float*>(layer.attn_k_conv.data), d_conv_tap,
              head_dim, d_k, static_cast<std::uint32_t>(kv), width, inv_dynamic,
              n, stream, row_slot_out, row_conv_stride, d_conv_snap);
        }
        Inkling2ProfileEnd(prof_ckv, kInkling2ProfileConv, stream);
        pf_times.Set(InkPfTimes::kGemm);
        const int prof_cv = Inkling2ProfileBegin(stream);
        PrefillDenseGemm(layer.attn_v_conv_proj, d_in2, d_conv_tap, n,
                         width * kv_heads, static_cast<std::uint32_t>(hidden),
                         stream, f16_in2);
        Inkling2ProfileEnd(prof_cv, kInkling2ProfileProj, stream);
        pf_times.Set(InkPfTimes::kAConv);
        const int prof_cvv = Inkling2ProfileBegin(stream);
        if (f2) {
          LaunchPrefillConvChunkKv(
              d_v, slot_conv, models::inkling2::ConvSegV(config),
              static_cast<const float*>(layer.attn_v_conv.data), d_conv_tap,
              head_dim, nullptr, static_cast<std::uint32_t>(kv), width,
              inv_dynamic, n, stream, row_slot_out, row_conv_stride, head_dim,
              v_base, plane_rows, pos0, false, config.qk_clip, eps);
        } else {
          LaunchPrefillConvChunk(
              d_v, slot_conv, models::inkling2::ConvSegV(config),
              static_cast<const float*>(layer.attn_v_conv.data), d_conv_tap,
              head_dim, d_v, static_cast<std::uint32_t>(kv), width, inv_dynamic,
              n, stream, row_slot_out, row_conv_stride, d_conv_snap);
        }
        Inkling2ProfileEnd(prof_cvv, kInkling2ProfileConv, stream);
      }
      SnapOpStage(op_sink, op_armed, 10, d_k, kv32, kv32, stream);
      SnapOpStage(op_sink, op_armed, 11, d_v, kv32, kv32, stream);
      if (use_side) {
        // q/rel/sink are done (E1); the prologue rewrites d_q/d_rel on main.
        HIP_CHECK(hipStreamWaitEvent(stream, pf_side.e1, 0));
      }
      pf_times.Set(InkPfTimes::kKern);
      const int prof_clip = Inkling2ProfileBegin(stream);
      if (InkPfPrologueOn()) {
        LaunchPrefillAttnPrologue(
            d_q, static_cast<const float*>(layer.attn_q_clip.data), d_k, d_v,
            d_rel, static_cast<const float*>(layer.attn_rel_clip.data),
            swa ? nullptr : d_taus, n, heads, kv_heads, head_dim,
            config.relative_dims, config.qk_clip, config.relative_clip, eps,
            stream, f2);
      } else {
        LaunchPrefillL2Clip(d_q,
                            static_cast<const float*>(layer.attn_q_clip.data),
                            d_q, heads, head_dim, n, config.qk_clip, stream);
        if (!f2) {
          LaunchPrefillL2Clip(d_k, nullptr, d_k, kv_heads, head_dim, n,
                              config.qk_clip, stream);
          LaunchPrefillPerHeadRmsNorm(d_v, d_v, kv_heads, head_dim, n, eps,
                                      stream);
        }
        LaunchPrefillL2Clip(d_rel,
                            static_cast<const float*>(layer.attn_rel_clip.data),
                            d_rel, heads, config.relative_dims, n,
                            config.relative_clip, stream);
        if (!swa) {
          LaunchPrefillScaleByTau(d_q, d_taus,
                                  static_cast<std::uint32_t>(attn), n, stream);
          LaunchPrefillScaleByTau(d_rel, d_taus,
                                  static_cast<std::uint32_t>(rel_dim), n,
                                  stream);
        }
      }
      Inkling2ProfileEnd(prof_clip, kInkling2ProfileNormsMix, stream);
      SnapOpStage(op_sink, op_armed, 12, d_q, attn32, attn32, stream);
      SnapOpStage(op_sink, op_armed, 13, d_k, kv32, kv32, stream);
      SnapOpStage(op_sink, op_armed, 14, d_v, kv32, kv32, stream);
      SnapOpStage(op_sink, op_armed, 15, d_rel, rel32, rel32, stream);
      pf_times.Set(InkPfTimes::kGemm);
      const int prof_sink = Inkling2ProfileBegin(stream);
      if (!use_side) {
        // Today's position; with the side stream the sink ran early above.
        PrefillDenseGemm(layer.attn_sink_proj, d_in0, d_sinks, n, heads,
                         static_cast<std::uint32_t>(hidden), stream, f16_in0);
      }
      Inkling2ProfileEnd(prof_sink, kInkling2ProfileProj, stream);
      pf_times.Set(InkPfTimes::kKern);
      const int prof_attn = Inkling2ProfileBegin(stream);
      const bool attn_k_ok =
          layer.attn_output.type == core::GgmlType::kQ8_0 ? attn % 256 == 0
                                                          : attn % 32 == 0;
      const bool attn_f32_dead = InkDeadF32On() && !op_armed && !dump &&
                                 proj_takes_f16(layer.attn_output) &&
                                 attn_k_ok;
      const std::size_t attn_elems = static_cast<std::size_t>(n) * attn;
      const bool noise_off =
          InkDebugNoiseOnce().eps == 0.0F || attn_elems == 0;
      // Fused gate epilogue (SUPERROC_INK_ATTN_GATE_F16=1): the transposed
      // attention kernel applies the sigmoid gate in its store and lands the
      // gated product in the F16 wide buffer; the gate product runs ahead of
      // attention on the main stream. Unset keeps today's attention store and
      // the separate sigmoid-mul.
      const bool attn_gate_f16 =
          InkAttnGateF16On() && !op_armed && !dump && use_fp16_proj &&
          use_pf_fusecast && attn_f32_dead && noise_off &&
          Inkling2PrefillAttnBf16(heads, kv_heads, head_dim,
                                  config.relative_dims, extent,
                                  is_local ? window : 0U);
      if (attn_gate_f16) {
        static const bool said = [] {
          std::fprintf(stderr, "[ink] attention epilogue stores gated f16\n");
          std::fflush(stderr);
          return true;
        }();
        (void)said;
        PrefillDenseGemm(layer.attn_gate, d_in0, d_gate, n,
                         static_cast<std::uint32_t>(attn),
                         static_cast<std::uint32_t>(hidden), stream, f16_in0);
      }
      if (!f2) {
        LaunchPrefillKvWriteF16(d_k, d_v, k_base, v_base, kv_heads, head_dim,
                                plane_rows, pos0, n, stream);
      }
      Inkling2WmmaPrefillAttention(
          d_q, k_base, v_base, d_rel,
          static_cast<const float*>(layer.attn_rel_bias.data), d_sinks, d_attn,
          heads, kv_heads, head_dim, config.relative_dims, extent, n, pos0,
          plane_rows, is_local ? 1U : 0U, is_local ? window : 0U, stream,
          attn_gate_f16 ? d_gate : nullptr,
          attn_gate_f16 ? static_cast<__half*>(d_f16_wide) : nullptr);
      InkDebugNoiseApply(d_attn, static_cast<std::size_t>(n) * attn, visit,
                         pos0, stream);
      Inkling2ProfileEnd(prof_attn, kInkling2ProfileAttn, stream);
      SnapOpStage(op_sink, op_armed, 16, d_attn, attn32, attn32, stream);
      pf_times.Set(InkPfTimes::kGemm);
      const int prof_gate = Inkling2ProfileBegin(stream);
      // The gated f16 path already ran this product on the main stream,
      // ahead of attention; the separate product keeps the side stream.
      if (!attn_gate_f16) {
        PrefillDenseGemm(layer.attn_gate, d_in0, d_gate, n,
                         static_cast<std::uint32_t>(attn),
                         static_cast<std::uint32_t>(hidden), qrs_stream, f16_in0);
        if (use_side) {
          HIP_CHECK(hipEventRecord(pf_side.e2, qrs_stream));
        }
      }
      Inkling2ProfileEnd(prof_gate, kInkling2ProfileProj, stream);
      SnapOpStage(op_sink, op_armed, 17, d_gate, attn32, attn32, stream);
      if (dump) {
        const std::uint32_t per7 = models::inkling2::kInkling2DumpPerSlot;
        LaunchInkling2AccumulateSum(d_attn, s.dump, per7 * entry.slot + 7,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * attn),
                                    stream);
      }
      if (use_side && !attn_gate_f16) {
        // The gate projection is done (E2) before SigmoidMul reads d_gate.
        HIP_CHECK(hipStreamWaitEvent(stream, pf_side.e2, 0));
      }
      pf_times.Set(InkPfTimes::kKern);
      const int prof_sig = Inkling2ProfileBegin(stream);
      // the F16 copy of d_attn is stored inline; the separate cast goes
      // away when fused. FUSECAST=0 keeps today's two launches exactly.
      const void* f16_attn = nullptr;
      if (attn_gate_f16) {
        f16_attn = d_f16_wide;
      } else if (use_fp16_proj && use_pf_fusecast) {
        LaunchPrefillSigmoidMul(d_attn, d_gate,
                                static_cast<std::size_t>(n) * attn, stream,
                                static_cast<__half*>(d_f16_wide),
                                !attn_f32_dead);
        f16_attn = d_f16_wide;
      } else {
        LaunchPrefillSigmoidMul(d_attn, d_gate,
                                static_cast<std::size_t>(n) * attn, stream);
      }
      Inkling2ProfileEnd(prof_sig, kInkling2ProfileProj, stream);
      SnapOpStage(op_sink, op_armed, 18, d_attn, attn32, attn32, stream);
      if (use_fp16_proj && !use_pf_fusecast) {
        LaunchFloatToFp16(d_attn, d_f16_wide,
                          static_cast<std::size_t>(n) * attn, stream);
        f16_attn = d_f16_wide;
      }
      pf_times.Set(InkPfTimes::kGemm);
      const int prof_out = Inkling2ProfileBegin(stream);
      PrefillDenseGemm(layer.attn_output, d_attn, d_proj, n,
                       static_cast<std::uint32_t>(hidden),
                       static_cast<std::uint32_t>(attn), stream, f16_attn);
      Inkling2ProfileEnd(prof_out, kInkling2ProfileProj, stream);
      SnapOpStage(op_sink, op_armed, 19, d_proj, hidden32, hidden32, stream);
      pf_times.Set(InkPfTimes::kAConv);
      const int prof_aconv = Inkling2ProfileBegin(stream);
      // conv + residual (LOOP_FUSE=1): the attn-out conv stores straight into the
      // residual stream, d_hidden = d_hidden + y (a block start: d_hidden =
      // y, which is what the copy below produced), so the snap copy-back and
      // the residual add go away; the two roundings are the same. Armed
      // op-dump visits and the dump sums read d_proj after the conv, so they
      // keep today's form.
      const bool f1 = loop_fuse && !op_armed && !dump;
      if (f1) {
        LaunchPrefillConvChunkResidual(
            d_proj, slot_conv, models::inkling2::ConvSegAttnOut(config),
            static_cast<const float*>(layer.attn_post_conv.data), nullptr,
            head_dim, d_hidden, block_start ? nullptr : d_hidden,
            static_cast<std::uint32_t>(hidden), width, inv_static, n, stream,
            row_slot_out, row_conv_stride);
      } else {
        LaunchPrefillConvChunk(
            d_proj, slot_conv, models::inkling2::ConvSegAttnOut(config),
            static_cast<const float*>(layer.attn_post_conv.data), nullptr,
            head_dim, d_proj, static_cast<std::uint32_t>(hidden), width,
            inv_static, n, stream, row_slot_out, row_conv_stride, d_conv_snap);
      }
      Inkling2ProfileEnd(prof_aconv, kInkling2ProfileConv, stream);
      SnapOpStage(op_sink, op_armed, 20, d_proj, hidden32, hidden32, stream);
      if (block_start) {
        // New residual stream: cur = proj; the saved pre-norm stream joins
        // the block list for future mixes.
        if (!f1) {
          HIP_CHECK(hipMemcpyAsync(d_hidden, d_proj,
                                   static_cast<std::size_t>(n) * hidden *
                                       sizeof(float),
                                   hipMemcpyDeviceToDevice, stream));
        }
        if (!have_slot_block) {
          throw std::runtime_error("inkling2 prefill: missing slot block");
        }
        blocks.push_back(slot_block_idx);
      } else if (!f1) {
        // cur = inp_sa + proj; d_hidden still holds inp_sa (mixes wrote to
        // d_mix, never overwrote the stream).
        LaunchBatchedResidualAdd(d_hidden, d_proj, d_hidden, n, hidden,
                                 stream);
      }
      // FFN input depth mix over blocks + cur.
      pf_times.Set(InkPfTimes::kNorm);
      const int prof_ffnmix = Inkling2ProfileBegin(stream);
      // mix + norm (LOOP_FUSE=1): a non-loop visit has nothing between the FFN
      // mix and the FFN norm, so the mix runs the norm in the same kernel
      // (in place; the F32 output stays: the router and Narrow read it).
      bool f4_ffn_done = false;
      {
        std::vector<const float*> h_states;
        h_states.reserve(blocks.size() + 1);
        for (std::size_t b : blocks) {
          h_states.push_back(d_blocks + b * static_cast<std::size_t>(n) * hidden);
        }
        h_states.push_back(d_hidden);
        d_mix_ptrs = select_mix(h_states.data(), h_states.size());
        const std::uint32_t ffn_count =
            static_cast<std::uint32_t>(h_states.size());
        f4_ffn_done = loop_fuse && !loop && !op_armed &&
                      PrefillDepthMixNormFits(ffn_count, hidden);
        if (f4_ffn_done) {
          LaunchPrefillDepthMixNorm(
              d_mix_ptrs, ffn_count,
              static_cast<const float*>(layer.ffn_res_query.data),
              static_cast<const float*>(layer.ffn_norm.data), d_ffn_in,
              nullptr, static_cast<std::uint32_t>(hidden), 1, n, eps, stream);
        } else {
          LaunchPrefillDepthMix(d_mix_ptrs, ffn_count,
                                static_cast<const float*>(layer.ffn_res_query.data),
                                d_ffn_in, static_cast<std::uint32_t>(hidden), 1,
                                n, eps, stream);
        }
      }
      Inkling2ProfileEnd(prof_ffnmix, kInkling2ProfileNormsMix, stream);
      SnapOpStage(op_sink, op_armed, 21, d_ffn_in, hidden32, hidden32, stream);
      int prof_fctrl = -1;
      if (loop) {
        pf_times.Set(InkPfTimes::kCtrl);
        prof_fctrl = Inkling2ProfileBegin(stream);
        // the FFN mix always writes d_ffn_in (no copies exist here), so
        // the controller keeps today's in-place update (src == out).
        PrefillControl(layer.loop_ctrl_down[3], layer.loop_ctrl_gain[3],
                       layer.loop_ctrl_forget[3], d_ffn_in, d_ffn_in,
                       d_msg + 3 * static_cast<std::size_t>(n) * hidden,
                       config.loop_gate_rank, hidden, n, d_gate_pair,
                       d_gate_ranked, d_gain, d_forget, stream);
        SnapOpStage(op_sink, op_armed, 29, d_ffn_in, hidden32, hidden32, stream);
      }
      Inkling2ProfileEnd(prof_fctrl, kInkling2ProfileControl, stream);
      pf_times.Set(InkPfTimes::kNorm);
      const int prof_ffnnorm = Inkling2ProfileBegin(stream);
      // F16 store for the routed pipeline (SUPERROC_INK_FFN_NORM_F16=1): the
      // norm also lands an F16 copy of its output, which the MoE F16 pipeline
      // takes instead of running NarrowActivations. The other tree's 16-bit
      // activation formats (pf_fmt) are not ported; this tree's norm output
      // is always F32, which is the form that switch's gate required anyway.
      __half* ffn_x16 = nullptr;
      const bool ffn_pipe =
          InkFfnNormF16On() && (!f4_ffn_done || InkRouterF16On()) &&
          InkMoeF16On() && InkMoeF16DownOn() && InkMoeF16PipeOn() &&
          (layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4 ||
           layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
           layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
           layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5);
      if (ffn_pipe) {
        const std::size_t halves = static_cast<std::size_t>(n) * hidden;
        if (d_f16_wide != nullptr) {
          ffn_x16 = static_cast<__half*>(d_f16_wide);
        } else {
          ffn_x16 = InkKeptHalf(halves);
        }
        if (ffn_x16 != nullptr) {
          static const bool said = [] {
            std::fprintf(stderr,
                         "[ink] ffn norm stores f16 for the routed pipeline\n");
            std::fflush(stderr);
            return true;
          }();
          (void)said;
        }
      }
      if (!f4_ffn_done) {
        if (ffn_x16 != nullptr) {
          LaunchBatchedRMSNormF16Store(
              d_ffn_in, static_cast<const float*>(layer.ffn_norm.data),
              d_ffn_in, ffn_x16, n, hidden, eps, stream);
        } else {
          LaunchBatchedRMSNorm(d_ffn_in,
                               static_cast<const float*>(layer.ffn_norm.data),
                               d_ffn_in, nullptr, n, hidden, eps, stream);
        }
      } else if (ffn_x16 != nullptr) {
        // The fused mix wrote F32 rows only: narrow them here, for the router
        // and the experts together.
        ::superroc::models::qwen38_flash_next::rocm::NarrowActivations(
            d_ffn_in, ffn_x16, false, static_cast<std::size_t>(n) * hidden,
            stream);
      }
      Inkling2ProfileEnd(prof_ffnnorm, kInkling2ProfileNormsMix, stream);
      SnapOpStage(op_sink, op_armed, 22, d_ffn_in, hidden32, hidden32, stream);
      pf_times.Set(InkPfTimes::kRouter);
      const int prof_route = Inkling2ProfileBegin(stream);
      const float* router_bias =
          layer.exp_probs_b.empty()
              ? nullptr
              : static_cast<const float*>(layer.exp_probs_b.data);
      if (use_batched_router) {
        // One GEMM for all n rows (F32 router weight, F32 accumulate),
        // one sigmoid+bias kernel, one top-k launch. Scores land in
        // d_router_scores, sigmoid runs in place (prob), sel is separate.
        if (layer.ffn_gate_inp.type != core::GgmlType::kF32) {
          throw std::runtime_error(
              "inkling2 prefill: batched router needs an F32 gate weight");
        }
        // LDS-tiled router GEMM for the tuned shape (hidden 2304,
        // 128 experts); SUPERROC_INK_ROUTER_TILE=0 keeps the old call.
        // Bit-identical outputs either way. Unset env = the measured
        // default (kInkRouterDefaultOn).
        const bool use_ink_router = hidden == 2304 && n_expert == 128 && [] {
          const char* env = std::getenv("SUPERROC_INK_ROUTER_TILE");
          if (env != nullptr) {
            return std::strcmp(env, "0") != 0;
          }
          return kInkRouterDefaultOn;
        }();
        // The routed experts read an F16 copy of the normed rows already; with
        // an F16 copy of the gate weights the matrix units take the scores
        // (SUPERROC_INK_ROUTER_F16=1; sums stay F32, other last bits).
        const __half* gate16 =
            ffn_x16 != nullptr && InkRouterF16On()
                ? InkRouterHalf(arena, weights, &layer, stream)
                : nullptr;
        if (gate16 != nullptr &&
            ::superroc::models::qwen38_flash_next::rocm::UnquantizedF16Gemm(
                gate16, ffn_x16, d_router_scores, n, n_expert, hidden,
                stream)) {
          HIP_CHECK(hipGetLastError());
        } else if (use_ink_router) {
          LaunchInkRouterTiledF32(
              static_cast<const float*>(layer.ffn_gate_inp.data), d_ffn_in,
              d_router_scores, n, stream);
        } else {
          LaunchBatchedGEMM(layer.ffn_gate_inp.data, false, d_ffn_in,
                            d_router_scores, n, n_expert,
                            static_cast<std::uint32_t>(hidden), stream);
        }
        LaunchPrefillSigmoidBias(d_router_scores, router_bias,
                                 d_router_scores, d_router_sel,
                                 static_cast<std::size_t>(n) * n_expert,
                                 n_expert, stream);
        LaunchPrefillMoeTopK(d_router_scores, d_router_sel, d_ids, d_weights,
                             n_expert, n_used,
                             config.expert_weights_scale, kExpertNormEps, n,
                             stream);
      } else {
        LaunchPrefillMoeRoute(
            d_ffn_in, static_cast<const float*>(layer.ffn_gate_inp.data),
            router_bias, d_ids, d_weights,
            static_cast<std::uint32_t>(hidden), n_expert, n_used,
            config.expert_weights_scale, kExpertNormEps, n, stream);
      }
      Inkling2ProfileEnd(prof_route, kInkling2ProfileRouter, stream);
      SnapOpIdsStage(op_sink, op_armed, 23, d_ids, n_used, n_used, stream);
      SnapOpStage(op_sink, op_armed, 24, d_weights, n_used, n_used, stream);
      // Only the F16 pipeline below leaves per-slot partials for the FFN-out
      // convolution. Clear them for every layer: a layer of another type
      // would convolve those of the layer before.
      InkPipeTailGet() = InkPipeTail{};
      // The packed paths run Q8_0 and the four ROCm types, one type for
      // both stacks; a stock NVFP4 / Q5_K / Q8_0 mix runs through the stock
      // helper instead.
      const auto packed = [](core::GgmlType type) {
        return type == core::GgmlType::kQ8_0 ||
               type == core::GgmlType::kQ4_0_ROCMFP4 ||
               type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
               type == core::GgmlType::kQ4_0_ROCMFP4_FINE ||
               type == core::GgmlType::kQ5_0_ROCMFP5;
      };
      const bool scaled = !layer.ffn_gate_up_exps_scale.empty() ||
                          !layer.ffn_down_exps_scale.empty();
      const bool pre_keep =
          !scaled && packed(layer.ffn_gate_up_exps.type) &&
          layer.ffn_down_exps.type == layer.ffn_gate_up_exps.type;
      const bool pre_up_ok = quant::StockExpertsTypeServed(
          layer.ffn_gate_up_exps.type, 2 * expert_ff, hidden);
      const bool pre_down_ok = quant::StockExpertsTypeServed(
          layer.ffn_down_exps.type, hidden, expert_ff);
      const bool pre_stock = !pre_keep && pre_up_ok && pre_down_ok;
      if (!pre_keep && !pre_stock) {
        throw std::runtime_error(
            std::string("inkling2 prefill: ") +
            (pre_up_ok ? "ffn_down_exps" : "ffn_gate_up_exps") + " stores " +
            std::string(core::ToString(
                pre_up_ok ? layer.ffn_down_exps.type
                          : layer.ffn_gate_up_exps.type)) +
            "; routed experts run as Q8_0, ROCmFP4, NVFP4 or Q5_K");
      }
      pf_times.Set(InkPfTimes::kRouted);
      const int prof_exp = Inkling2ProfileBegin(stream);
      if (pre_stock) {
        if (!arena.stock_experts_ready) {
          std::string stock_error;
          if (!quant::StockExpertsInit(
                  &arena.stock_experts, 4096, n_used, n_expert,
                  static_cast<std::uint32_t>(hidden),
                  static_cast<std::uint32_t>(2 * expert_ff),
                  static_cast<std::uint32_t>(hidden),
                  static_cast<std::uint32_t>(expert_ff), true, stream,
                  &stock_error)) {
            throw std::runtime_error(
                "inkling2 prefill: stock expert scratch failed: " +
                stock_error);
          }
          arena.stock_experts_ready = true;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
          throw std::runtime_error(
              "inkling2 prefill: stock expert ids failed");
        }
        const std::size_t pre_slots = static_cast<std::size_t>(n) * n_used;
        std::vector<std::int32_t> pre_ids(pre_slots);
        std::vector<float> pre_weights(pre_slots);
        if (hipMemcpy(pre_ids.data(), d_ids,
                      pre_slots * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(pre_weights.data(), d_weights,
                      pre_slots * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
          throw std::runtime_error(
              "inkling2 prefill: stock expert ids failed");
        }
        quant::StockExpertsRunArgs pre_args;
        pre_args.up.data = layer.ffn_gate_up_exps.data;
        pre_args.up.type = layer.ffn_gate_up_exps.type;
        pre_args.up.rows = 2 * expert_ff;
        pre_args.up.cols = hidden;
        pre_args.down.data = layer.ffn_down_exps.data;
        pre_args.down.type = layer.ffn_down_exps.type;
        pre_args.down.rows = hidden;
        pre_args.down.cols = expert_ff;
        pre_args.ids_host = pre_ids.data();
        pre_args.weights_host = pre_weights.data();
        pre_args.rows_device = d_ffn_in;
        pre_args.rows = n;
        pre_args.slots = n_used;
        pre_args.n_experts = n_expert;
        pre_args.up_scales_device = static_cast<const float*>(
            layer.ffn_gate_up_exps_scale.data);
        pre_args.down_scales_device = static_cast<const float*>(
            layer.ffn_down_exps_scale.data);
        pre_args.out_device = d_ffn_out;
        pre_args.activation = quant::StockActivation::kMergedSitu;
        pre_args.situ.beta = config.situ_beta;
        pre_args.situ.linear_beta = config.situ_linear_beta;
        pre_args.stream = stream;
        std::string stock_error;
        if (!quant::StockExpertsRun(&arena.stock_experts, pre_args,
                                    &stock_error)) {
          throw std::runtime_error(
              "inkling2 prefill: stock experts failed: " + stock_error);
        }
      } else {
      {
        const int qtype = PrefillMoeQtype(layer.ffn_gate_up_exps.type);
        if (qtype < 0) {
          throw std::runtime_error("inkling2 prefill: bad expert qtype");
        }
        // the F16 routed path (plain RoutedF16Gemm over the merged
        // stack) is the default for ROCmFP4 experts (=0 restores W8A8);
        // Q8_0 experts ride it too (SUPERROC_INK_Q8_FUSED=0 keeps the old
        // route); everything else keeps today's call.
        const bool is_q8 =
            layer.ffn_gate_up_exps.type == core::GgmlType::kQ8_0;
        const bool use_moe_f16 =
            InkMoeF16On() &&
            ((layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4 ||
              layer.ffn_gate_up_exps.type ==
                  core::GgmlType::kQ4_0_ROCMFP4_FAST ||
              layer.ffn_gate_up_exps.type ==
                  core::GgmlType::kQ4_0_ROCMFP4_FINE ||
              layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5) ||
             (is_q8 && InkQ8FusedOn()));
        int rc = 0;
        if (use_moe_f16) {
          InkMoeF16Ctx f16ctx;
          f16ctx.w = layer.ffn_gate_up_exps.data;
          f16ctx.type =
              is_q8 ? ::superroc::models::qwen38_flash_next::rocm::WeightType::
                          kQ8_0
              : layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FAST
                  ? ::superroc::models::qwen38_flash_next::rocm::WeightType::
                        kQ4_0_ROCMFP4_FAST
              : layer.ffn_gate_up_exps.type == core::GgmlType::kQ4_0_ROCMFP4_FINE
                  ? ::superroc::models::qwen38_flash_next::rocm::WeightType::
                        kQ4_0_ROCMFP4_FINE
              : layer.ffn_gate_up_exps.type == core::GgmlType::kQ5_0_ROCMFP5
                  ? ::superroc::models::qwen38_flash_next::rocm::WeightType::
                        kQ5_0_ROCMFP5
                  : ::superroc::models::qwen38_flash_next::rocm::WeightType::
                        kQ4_0_ROCMFP4;
          f16ctx.tile_rows = InkMoeF16TileRows();
          f16ctx.w_down = layer.ffn_down_exps.data;
          f16ctx.situ_beta = config.situ_beta;
          f16ctx.situ_linear_beta = config.situ_linear_beta;
          SuperrocFp4DownFn down_fn = nullptr;
          void* down_ctx = nullptr;
          if (InkMoeF16DownOn()) {
            down_fn = InkMoeDownF16;
            down_ctx = &f16ctx;
          }
          rc = (down_fn != nullptr && InkMoeF16PipeOn())
                   ? ([&]() {
                       // Slot-sum fusion (SUPERROC_INK_FUSE_SLOTCONV): leave
                       // the per-slot partials unsummed; the FFN-out conv
                       // reads them. Same conditions as the conv site's
                       // slot_ok.
                       if (f1 && width >= 2 && width <= 8 &&
                           InkSlot8Mode() == 1 && InkMoeDown16On() &&
                           n_used == 8 && hidden == 2304 &&
                           InkEnvIs1("SUPERROC_INK_FUSE_SLOTCONV")) {
                         ink_skip_slot_sum = true;
                       }
                       return InkMoeF16Pipeline(
                           layer.ffn_gate_up_exps.data,
                           layer.ffn_down_exps.data, f16ctx.type, d_ffn_in,
                           d_ids, d_weights, static_cast<int>(n),
                           static_cast<int>(n_used), static_cast<int>(n_expert),
                           static_cast<int>(hidden),
                           static_cast<int>(expert_ff), config.situ_beta,
                           config.situ_linear_beta, d_ffn_out, stream, ffn_x16);
                     })()
                   : superroc_fp4_moe_prefill_situ_ex(
                         qtype, layer.ffn_gate_up_exps.data,
                         layer.ffn_down_exps.data, d_ffn_in, d_ids, d_weights,
                         static_cast<int>(n), static_cast<int>(n_used),
                         static_cast<int>(n_expert),
                         static_cast<int>(hidden), static_cast<int>(expert_ff),
                         config.situ_beta, config.situ_linear_beta, d_ffn_out,
                         stream, InkMoeGateUpF16, &f16ctx, down_fn, down_ctx);
        } else {
          // This route takes at most kFp4MoePrefillMaxTokens rows a call; a
          // wide pass goes through it in parts.
          constexpr auto most =
              static_cast<std::uint32_t>(kFp4MoePrefillMaxTokens);
          for (std::uint32_t at = 0; at < n && rc == 0; at += most) {
            const std::uint32_t rows = std::min<std::uint32_t>(n - at, most);
            const std::size_t slot = static_cast<std::size_t>(at) * n_used;
            const std::size_t cell = static_cast<std::size_t>(at) * hidden;
            rc = superroc_fp4_moe_prefill_situ(
                qtype, layer.ffn_gate_up_exps.data, layer.ffn_down_exps.data,
                d_ffn_in + cell, d_ids + slot, d_weights + slot,
                static_cast<int>(rows), static_cast<int>(n_used),
                static_cast<int>(n_expert), static_cast<int>(hidden),
                static_cast<int>(expert_ff), config.situ_beta,
                config.situ_linear_beta, d_ffn_out + cell, stream);
          }
        }
        if (rc != 0) {
          throw std::runtime_error(
              "inkling2 prefill: superroc_fp4_moe_prefill_situ failed");
        }
        }
      }
      Inkling2ProfileEnd(prof_exp, kInkling2ProfileExperts, stream);
      SnapOpStage(op_sink, op_armed, 25, d_ffn_out, hidden32, hidden32, stream);
      if (dump) {
        const std::uint32_t per9 = models::inkling2::kInkling2DumpPerSlot;
        LaunchInkling2AccumulateSum(d_ffn_out, s.dump, per9 * entry.slot + 9,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * hidden),
                                    stream);
      }
      pf_times.Set(InkPfTimes::kFConv);
      const int prof_fconv = Inkling2ProfileBegin(stream);
      // conv + residual: the FFN-out conv stores d_hidden = d_hidden + y directly
      // (same two roundings as the snap copy-back + residual add).
      const InkPipeTail& ptail = InkPipeTailGet();
      const bool fuse_slot = InkEnvIs1("SUPERROC_INK_FUSE_SLOTCONV");
      const std::uint32_t ffn_seg = models::inkling2::ConvSegFfnOut(config);
      const bool slot_ok =
          f1 && ptail.slot8 && ptail.half && ptail.partials != nullptr &&
          ptail.weights != nullptr && ptail.n == static_cast<int>(n) &&
          ptail.k == static_cast<int>(hidden) && width >= 2 && width <= 8;
      if (slot_ok && fuse_slot) {
        // The conv reads the per-slot F16 partials and sums each history
        // value itself (LaunchInkSlotConv); the separate slot sum was
        // skipped in the pipeline (ink_skip_slot_sum) and d_ffn_out is dead.
        LaunchInkSlotConv(
            ptail.partials, ptail.weights, nullptr, slot_conv, ffn_seg,
            static_cast<const float*>(layer.ffn_post_conv.data), d_hidden,
            d_hidden, static_cast<std::uint32_t>(hidden), width, inv_static, n,
            stream, row_slot_out, row_conv_stride);
      } else if (f1) {
        LaunchPrefillConvChunkResidual(
            d_ffn_out, slot_conv, ffn_seg,
            static_cast<const float*>(layer.ffn_post_conv.data), nullptr,
            head_dim, d_hidden, d_hidden, static_cast<std::uint32_t>(hidden),
            width, inv_static, n, stream, row_slot_out, row_conv_stride);
      } else {
        LaunchPrefillConvChunk(
            d_ffn_out, slot_conv, ffn_seg,
            static_cast<const float*>(layer.ffn_post_conv.data), nullptr,
            head_dim, d_ffn_out, static_cast<std::uint32_t>(hidden), width,
            inv_static, n, stream, row_slot_out, row_conv_stride, d_conv_snap);
      }
      Inkling2ProfileEnd(prof_fconv, kInkling2ProfileConv, stream);
      SnapOpStage(op_sink, op_armed, 26, d_ffn_out, hidden32, hidden32, stream);
      if (!f1) {
        LaunchBatchedResidualAdd(d_hidden, d_ffn_out, d_hidden, n, hidden,
                                 stream);
      }
      pf_times.Set(InkPfTimes::kOther);
      SnapOpStage(op_sink, op_armed, 27, d_hidden, hidden32, hidden32, stream);
      // Q3 slot profile: last row's layer-out after the FFN residual.
      if (float* trace = GetInkling2SlotTrace()) {
        HIP_CHECK(hipMemcpyAsync(
            trace + static_cast<std::size_t>(entry.slot) * hidden,
            d_hidden + static_cast<std::size_t>(n - 1) * hidden,
            hidden * sizeof(float), hipMemcpyDeviceToDevice, stream));
      }
      if (!prelude_saved && entry.ip + 1 == config.loop_start) {
        HIP_CHECK(hipMemcpyAsync(d_prelude, d_hidden,
                                 static_cast<std::size_t>(n) * hidden *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, stream));
        prelude_blocks = blocks;
        prelude_saved = true;
      }
      if (entry.ip + 1 == config.loop_end) {
        HIP_CHECK(hipMemcpyAsync(d_bank_out, d_hidden,
                                 static_cast<std::size_t>(n) * hidden *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, stream));
        bank_out_ready = true;
      }
      if (dump) {
        const std::uint32_t slot = entry.slot;
        const std::uint32_t per = models::inkling2::kInkling2DumpPerSlot;
        LaunchInkling2AccumulateSum(d_proj, s.dump, per * slot + 0,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * hidden),
                                    stream);
        LaunchInkling2AccumulateSum(d_ffn_out, s.dump, per * slot + 1,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * hidden),
                                    stream);
        // l_out (cur) after the FFN residual.
        LaunchInkling2AccumulateSum(d_hidden, s.dump, per * slot + 2,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * hidden),
                                    stream);
        LaunchInkling2AccumulateSum(d_q, s.dump, per * slot + 3,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * attn),
                                    stream);
        LaunchInkling2AccumulateSum(d_k, s.dump, per * slot + 4,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * kv),
                                    stream);
        LaunchInkling2AccumulateSum(d_v, s.dump, per * slot + 5,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * kv),
                                    stream);
        LaunchInkling2AccumulateSum(d_rel, s.dump, per * slot + 6,
                                    static_cast<std::uint32_t>(
                                        static_cast<std::size_t>(n) * rel_dim),
                                    stream);
      }
    }  // walk
    // Output head: block mix over the final stream.
    pf_times.Set(InkPfTimes::kHead);
    const int prof_head = Inkling2ProfileBegin(stream);
    {
      std::vector<const float*> h_states;
      h_states.reserve(blocks.size() + 1);
      for (std::size_t b : blocks) {
        h_states.push_back(d_blocks + b * static_cast<std::size_t>(n) * hidden);
      }
      h_states.push_back(d_hidden);
      d_mix_ptrs = select_mix(h_states.data(), h_states.size());
      LaunchPrefillDepthMix(d_mix_ptrs,
                            static_cast<std::uint32_t>(h_states.size()),
                            static_cast<const float*>(
                                weights.output_res_query.data),
                            d_ffn_in, static_cast<std::uint32_t>(hidden), 1, n,
                            eps, stream);
    }
    LaunchBatchedRMSNorm(d_ffn_in,
                         static_cast<const float*>(weights.output_norm.data),
                         d_ffn_in, nullptr, n, hidden, eps, stream);
    // tap LoopSlotCount(): the final-norm row of every token (the
    // tap 48 quantity), read from d_ffn_in before the head consumes it.
    if (tap_host_out != nullptr) {
      if (const auto tap_index =
              arena.GetTargetLayerCaptureIndex(config.LoopSlotCount());
          tap_index.has_value()) {
        copy_target_taps(d_ffn_in, *tap_index);
      }
    }
    const std::uint32_t vocab =
        config.vocab_size_unpadded != 0
            ? config.vocab_size_unpadded
            : static_cast<std::uint32_t>(config.vocab_size);
    if (want_all_logits) {
      const void* f16_head = nullptr;
      if (use_fp16_proj) {
        LaunchFloatToFp16(d_ffn_in, d_f16_wide,
                          static_cast<std::size_t>(n) * hidden, stream);
        f16_head = d_f16_wide;
      }
      PrefillDenseGemm(weights.output, d_ffn_in, d_logits_all, n, vocab,
                       static_cast<std::uint32_t>(hidden), stream, f16_head);
      LaunchPrefillSoftcap(d_logits_all,
                           static_cast<std::size_t>(n) * vocab,
                           config.final_softcap, stream);
      HIP_CHECK(hipMemcpyAsync(s.logits,
                               d_logits_all +
                                   (static_cast<std::size_t>(n) - 1) * vocab,
                               static_cast<std::size_t>(vocab) * sizeof(float),
                               hipMemcpyDeviceToDevice, stream));
      LaunchGPUArgmax(s.logits, s.sampled, vocab, stream);
    } else {
      const auto score = [&](std::uint32_t row) {
        HIP_CHECK(hipMemcpyAsync(
            s.normed, d_ffn_in + static_cast<std::size_t>(row) * hidden,
            hidden * sizeof(float), hipMemcpyDeviceToDevice, stream));
        const void* f16_row = nullptr;
        if (use_fp16_proj) {
          LaunchFloatToFp16(s.normed, d_f16_wide, hidden, stream);
          f16_row = d_f16_wide;
        }
        PrefillDenseGemm(weights.output, s.normed, s.logits, 1, vocab,
                         static_cast<std::uint32_t>(hidden), stream, f16_row);
        LaunchInkling2Softcap(s.logits, vocab, config.final_softcap, stream);
        LaunchGPUArgmax(s.logits, s.sampled, vocab, stream);
      };
      if (keep != nullptr) {
        score(keep->rows - 1);
        keep->scored();
      }
      score(n - 1);
    }
    Inkling2ProfileEnd(prof_head, kInkling2ProfileHead, stream);
    pf_times.End(n, pos0);
    if (dump) {
      const std::uint32_t per = models::inkling2::kInkling2DumpPerSlot;
      const std::uint32_t slots = config.LoopSlotCount();
      LaunchInkling2AccumulateSum(d_ffn_in, s.dump, per * slots,
                                  static_cast<std::uint32_t>(
                                      static_cast<std::size_t>(n) * hidden),
                                  stream);
    }
    if (tap_host_out != nullptr) {
      // The tap copies read d_hidden / d_ffn_in from the workspace;
      // they must land in host memory before the pass returns too.
      HIP_CHECK(hipStreamSynchronize(stream));
    }
  }
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
