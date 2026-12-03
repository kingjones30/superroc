// Inkling 2 Loop GPU kernels. Every launch fails loudly: a kernel that cannot
// run must stop the step, not silently produce a wrong token.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling2/hip/inkling2_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/inkling2_kfast.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kInkling2Threads = 256;

void CheckLaunch(const char* name) {
  HIP_CHECK(hipGetLastError());
  (void)name;
}

__device__ float Inkling2BlockSum(float* shared, std::uint32_t tid,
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

// SUPERROC_INK_DECODE_KFAST bit 3: the last five levels of the block-sum tree
// (strides 16..1) run as warp-0 __shfl_down_sync at the same offsets, so
// lane t adds lane t+off exactly as the shared-memory tree did. Same
// pairings, same order -> bit-identical.
template <unsigned ROWS>
__device__ __forceinline__ void Inkling2BlockSumTail2C(
    float (&s_red)[ROWS][kInkling2Threads], std::uint32_t tid) {
  if (tid < 32) {
    float r[ROWS];
#pragma unroll
    for (unsigned v = 0; v < ROWS; ++v) {
      r[v] = s_red[v][tid];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (unsigned v = 0; v < ROWS; ++v) {
        r[v] += __shfl_down_sync(0xffffffffffffffffULL, r[v], off);
      }
    }
    if (tid == 0) {
#pragma unroll
      for (unsigned v = 0; v < ROWS; ++v) {
        s_red[v][0] = r[v];
      }
    }
  }
}

__global__ void Inkling2RmsNormKernel(const float* x, float* out,
                                      std::uint32_t n, float eps) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t tid = threadIdx.x;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < n; i += kInkling2Threads) {
    acc += x[i] * x[i];
  }
  s_red[tid] = acc;
  const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
  const float inv = rsqrtf(total / static_cast<float>(n) + eps);
  for (std::uint32_t i = tid; i < n; i += kInkling2Threads) {
    out[i] = x[i] * inv;
  }
}

__global__ void Inkling2PerHeadRmsNormKernel(const float* x, float* out,
                                             std::uint32_t head_dim,
                                             float eps) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* row = x + static_cast<std::size_t>(head) * head_dim;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
    acc += row[i] * row[i];
  }
  s_red[tid] = acc;
  const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
  const float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);
  float* dst = out + static_cast<std::size_t>(head) * head_dim;
  for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
    dst[i] = row[i] * inv;
  }
}

__global__ void Inkling2L2ClipKernel(const float* x, const float* scale,
                                     float* out, std::uint32_t head_dim,
                                     float threshold) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::size_t base = static_cast<std::size_t>(head) * head_dim;
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
    const float v = x[base + i] * (scale != nullptr ? scale[base + i] : 1.0F);
    acc += v * v;
  }
  s_red[tid] = acc;
  const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
  const float norm = sqrtf(total) + 1e-6F;
  const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
  for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
    const float v = x[base + i] * (scale != nullptr ? scale[base + i] : 1.0F);
    out[base + i] = v * factor;
  }
}

}  // namespace

void LaunchInkling2RmsNorm(const float* x, float* out, std::uint32_t n,
                           float eps, hipStream_t stream) {
  Inkling2RmsNormKernel<<<1, kInkling2Threads, 0, stream>>>(x, out, n, eps);
  CheckLaunch("Inkling2RmsNormKernel");
}

void LaunchInkling2PerHeadRmsNorm(const float* x, float* out,
                                  std::uint32_t heads, std::uint32_t head_dim,
                                  float eps, hipStream_t stream) {
  Inkling2PerHeadRmsNormKernel<<<heads, kInkling2Threads, 0, stream>>>(
      x, out, head_dim, eps);
  CheckLaunch("Inkling2PerHeadRmsNormKernel");
}

void LaunchInkling2L2Clip(const float* x, const float* scale, float* out,
                          std::uint32_t heads, std::uint32_t head_dim,
                          float threshold, hipStream_t stream) {
  Inkling2L2ClipKernel<<<heads, kInkling2Threads, 0, stream>>>(
      x, scale, out, head_dim, threshold);
  CheckLaunch("Inkling2L2ClipKernel");
}

namespace {

// COUNT is a template parameter (1..6); the k loops are unrolled WITHOUT
// reordering the additions (k ascending everywhere, same as the sequential
// version). The 2*count reductions run in ONE shared-memory pass: s_red holds
// all 2*count values and each is reduced with EXACTLY Inkling2BlockSum's tree
// (same stride pairings, same order, same barriers), so every value's sum is
// bit-identical.
template <unsigned COUNT, int kFast = 0>
__global__ void Inkling2DepthMixKernelT(Inkling2MixArgs args,
                                        const float* query, float* out,
                                        std::uint32_t dim, float eps) {
  __shared__ float s_red[2 * COUNT][kInkling2Threads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t col = blockIdx.x;
  const float* q = query + static_cast<std::size_t>(col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));

  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
#pragma unroll 8
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  if constexpr (kFast == 1) {
    for (std::uint32_t stride = kInkling2Threads / 2; stride >= 32U;
         stride >>= 1) {
      __syncthreads();
      if (tid < stride) {
#pragma unroll
        for (unsigned v = 0; v < 2 * COUNT; ++v) {
          s_red[v][tid] += s_red[v][tid + stride];
        }
      }
    }
    Inkling2BlockSumTail2C<2 * COUNT>(s_red, tid);
  } else {
    for (std::uint32_t stride = kInkling2Threads / 2; stride > 0;
         stride >>= 1) {
      __syncthreads();
      if (tid < stride) {
#pragma unroll
        for (unsigned v = 0; v < 2 * COUNT; ++v) {
          s_red[v][tid] += s_red[v][tid + stride];
        }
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
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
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
  float* dst = out + static_cast<std::size_t>(col) * dim;
#pragma unroll 8
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    dst[i] = acc;
  }
}

__global__ void Inkling2ConvKernel(const float* x, float* state,
                                   std::uint32_t seg_offset,
                                   const float* conv_w, const float* tap,
                                   std::uint32_t head_channels, float* out,
                                   std::uint32_t channels,
                                   std::uint32_t width, float inv) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  const float current = x[c];
  float acc = w[width - 1] * current;
  for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
    acc += w[lag] * st[lag];
  }
  if (tap != nullptr) {
    // tap[lag] scales the sample `lag` steps back of the current one, so
    // lag 0 is the current value and the history runs oldest first.
    const float* taps = tap + (c / head_channels) * width;
    for (std::uint32_t lag = 0; lag < width; ++lag) {
      const float window = lag == 0 ? current : st[width - 1 - lag];
      acc += taps[lag] * window;
    }
  }
  out[c] = (current + acc) * inv;
  for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
    st[j] = st[j + 1];
  }
  st[width - 2] = current;
}

// The K and V short convolutions of one slot in a single launch. K and V
// touch disjoint state segments and disjoint outputs, so the two halves run
// the same per-channel operations in the same order as the two separate
// Inkling2ConvKernel launches. Each half reads its own tap (tap_k for the K
// half, tap_v for the V half): the two conv projections write different taps
// into the two halves of the doubled s.conv_tap buffer, so the fused launch
// sees the same tap values the sequential launches saw. Both halves share
// one inv.
__global__ void Inkling2ConvKVKernel(
    const float* xk, const float* xv, float* state, std::uint32_t seg_k,
    std::uint32_t seg_v, const float* conv_wk, const float* conv_wv,
    const float* tap_k, const float* tap_v, std::uint32_t head_channels,
    float* outk, float* outv, std::uint32_t kv_channels, std::uint32_t width,
    float inv) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= 2 * kv_channels) {
    return;
  }
  const bool is_v = c >= kv_channels;
  const std::uint32_t cc = is_v ? c - kv_channels : c;
  const float* x = is_v ? xv : xk;
  const float* conv_w = is_v ? conv_wv : conv_wk;
  float* out = is_v ? outv : outk;
  const std::uint32_t seg = is_v ? seg_v : seg_k;
  const float* tap = is_v ? tap_v : tap_k;
  float* st = state + (static_cast<std::size_t>(seg) + cc) * (width - 1);
  const float* w = conv_w + static_cast<std::size_t>(cc) * width;
  const float current = x[cc];
  float acc = w[width - 1] * current;
  for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
    acc += w[lag] * st[lag];
  }
  if (tap != nullptr) {
    const float* taps = tap + (cc / head_channels) * width;
    for (std::uint32_t lag = 0; lag < width; ++lag) {
      const float window = lag == 0 ? current : st[width - 1 - lag];
      acc += taps[lag] * window;
    }
  }
  const float result = (current + acc) * inv;
  out[cc] = result;
  for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
    st[j] = st[j + 1];
  }
  st[width - 2] = current;
}

// A post conv (attn-out or ffn-out, both tap-free) folded into the step
// that consumes it. Runs the same convolution operations in the same order
// as Inkling2ConvKernel, writes the post-conv row to conv_out (so the dump
// sums read the same values), then out[c] = add[c] + result (the residual
// add) or out[c] = result (the block-start copy). add may alias out.
__global__ void Inkling2ConvResidKernel(
    const float* x, float* state, std::uint32_t seg_offset,
    const float* conv_w, float* conv_out, std::uint32_t channels,
    std::uint32_t width, float inv, const float* add, float* out,
    bool do_add) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  const float current = x[c];
  float acc = w[width - 1] * current;
  for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
    acc += w[lag] * st[lag];
  }
  const float result = (current + acc) * inv;
  conv_out[c] = result;
  out[c] = do_add ? add[c] + result : result;
  for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
    st[j] = st[j + 1];
  }
  st[width - 2] = current;
}

// SUPERROC_INK_DECODE_KFAST bit 4: the same one-thread-per-channel conv + residual
// add, launched 32 wide (72 blocks spread all 2,304 channels over the 40 CUs
// instead of 9) with the width-4 conv row read as one float4. One thread per
// channel is unchanged, and each channel keeps its exact multiply-add order
// (acc = w[3]*cur; acc += w[0]*st[0]; acc += w[1]*st[1]; acc += w[2]*st[2]) and
// its three-slot state shift, so every output float is bit-identical.
__global__ void Inkling2ConvResidKernelKF(
    const float* x, float* state, std::uint32_t seg_offset,
    const float* conv_w, float* conv_out, std::uint32_t channels,
    std::uint32_t width, float inv, const float* add, float* out,
    bool do_add) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
  const float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
  const float current = x[c];
  // Pin the exact per-channel order the 256-wide kernel compiles to:
  // round(w[3]*current) as a standalone multiply, then three ascending
  // fused multiply-adds (w[0]*st0, w[1]*st1, w[2]*st2). Plain `acc = a*b;
  // acc += c*d` lets fp-contract pick either product for the first FMA and
  // reorders them (a different rounding), so use the rn intrinsics.
  float acc = __fmul_rn(w4.w, current);
  acc = __fmaf_rn(w4.x, st[0], acc);
  acc = __fmaf_rn(w4.y, st[1], acc);
  acc = __fmaf_rn(w4.z, st[2], acc);
  const float result = (current + acc) * inv;
  conv_out[c] = result;
  out[c] = do_add ? add[c] + result : result;
  st[0] = st[1];
  st[1] = st[2];
  st[2] = current;
}

// R-row (1..8) short causal convolutions for the verify step. Each
// thread owns one channel and runs the rows in order against a LOCAL copy
// of the history floats, so the shared `state` is never shifted during the
// compute: row r's history for lag l is the input of row r - (3 - l) when
// that row exists in the step, else the stored state's slot. The row loop
// body is the single-row kernel's body verbatim (same expressions, same
// order), so every output float is bit-identical by construction. The
// inputs of all rows are loaded up front, which keeps the production
// aliasing (conv_out == x, and out == x) exact: the single-row kernel reads
// x[c] before any write, and so does each row here. After the loop the
// thread writes the final state (what the sequential run leaves) and, when
// row_state_out != nullptr, the state as of row r into row_state_out +
// r * row_state_stride (same layout as `state`).
__global__ void Inkling2ConvKernelRows(
    const float* x, std::uint32_t x_stride, float* state,
    std::uint32_t seg_offset, const float* conv_w, const float* tap,
    std::uint32_t tap_stride, std::uint32_t head_channels, float* out,
    std::uint32_t out_stride, std::uint32_t channels, std::uint32_t rows,
    std::uint32_t width, float inv, float* row_state_out,
    std::uint32_t row_state_stride, float* const* state_rows) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  float cur[8];
  for (std::uint32_t r = 0; r < rows; ++r) {
    cur[r] = x[static_cast<std::size_t>(r) * x_stride + c];
  }
  if (state_rows != nullptr) {
    // Cross-session rows: row r is an independent session at its own position,
    // so it starts from its own state row and never chains into row r+1.
    for (std::uint32_t r = 0; r < rows; ++r) {
      float* st_r =
          state_rows[r] + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
      float h[7];
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        h[j] = st_r[j];
      }
      const float current = cur[r];
      float acc = w[width - 1] * current;
      for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
        acc += w[lag] * h[lag];
      }
      if (tap != nullptr) {
        const float* taps = tap + static_cast<std::size_t>(r) * tap_stride +
            (c / head_channels) * width;
        for (std::uint32_t lag = 0; lag < width; ++lag) {
          const float window = lag == 0 ? current : h[width - 1 - lag];
          acc += taps[lag] * window;
        }
      }
      out[static_cast<std::size_t>(r) * out_stride + c] = (current + acc) * inv;
      for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
        h[j] = h[j + 1];
      }
      h[width - 2] = current;
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        st_r[j] = h[j];
      }
    }
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
  float h[7];
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    h[j] = st[j];
  }
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float current = cur[r];
    float acc = w[width - 1] * current;
    for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
      acc += w[lag] * h[lag];
    }
    if (tap != nullptr) {
      // tap[lag] scales the sample `lag` steps back of the current one, so
      // lag 0 is the current value and the history runs oldest first.
      const float* taps = tap + static_cast<std::size_t>(r) * tap_stride +
          (c / head_channels) * width;
      for (std::uint32_t lag = 0; lag < width; ++lag) {
        const float window = lag == 0 ? current : h[width - 1 - lag];
        acc += taps[lag] * window;
      }
    }
    out[static_cast<std::size_t>(r) * out_stride + c] = (current + acc) * inv;
    for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
      h[j] = h[j + 1];
    }
    h[width - 2] = current;
    if (row_state_out != nullptr) {
      float* dst = row_state_out +
          static_cast<std::size_t>(r) * row_state_stride +
          (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        dst[j] = h[j];
      }
    }
  }
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    st[j] = h[j];
  }
}

__global__ void Inkling2ConvKVKernelRows(
    const float* xk, std::uint32_t xk_stride, const float* xv,
    std::uint32_t xv_stride, float* state, std::uint32_t seg_k,
    std::uint32_t seg_v, const float* conv_wk, const float* conv_wv,
    const float* tap_k, std::uint32_t tap_k_stride, const float* tap_v,
    std::uint32_t tap_v_stride, std::uint32_t head_channels, float* outk,
    std::uint32_t outk_stride, float* outv, std::uint32_t outv_stride,
    std::uint32_t kv_channels, std::uint32_t rows, std::uint32_t width,
    float inv, float* row_state_out, std::uint32_t row_state_stride,
    float* const* state_rows) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= 2 * kv_channels) {
    return;
  }
  const bool is_v = c >= kv_channels;
  const std::uint32_t cc = is_v ? c - kv_channels : c;
  const float* x = is_v ? xv : xk;
  const std::uint32_t x_stride = is_v ? xv_stride : xk_stride;
  const float* conv_w = is_v ? conv_wv : conv_wk;
  float* out = is_v ? outv : outk;
  const std::uint32_t out_stride = is_v ? outv_stride : outk_stride;
  const std::uint32_t seg = is_v ? seg_v : seg_k;
  const float* tap = is_v ? tap_v : tap_k;
  const std::uint32_t tap_stride = is_v ? tap_v_stride : tap_k_stride;
  const float* w = conv_w + static_cast<std::size_t>(cc) * width;
  float cur[8];
  for (std::uint32_t r = 0; r < rows; ++r) {
    cur[r] = x[static_cast<std::size_t>(r) * x_stride + cc];
  }
  if (state_rows != nullptr) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      float* st_r =
          state_rows[r] + (static_cast<std::size_t>(seg) + cc) * (width - 1);
      float h[7];
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        h[j] = st_r[j];
      }
      const float current = cur[r];
      float acc = w[width - 1] * current;
      for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
        acc += w[lag] * h[lag];
      }
      if (tap != nullptr) {
        const float* taps = tap + static_cast<std::size_t>(r) * tap_stride +
            (cc / head_channels) * width;
        for (std::uint32_t lag = 0; lag < width; ++lag) {
          const float window = lag == 0 ? current : h[width - 1 - lag];
          acc += taps[lag] * window;
        }
      }
      const float result = (current + acc) * inv;
      out[static_cast<std::size_t>(r) * out_stride + cc] = result;
      for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
        h[j] = h[j + 1];
      }
      h[width - 2] = current;
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        st_r[j] = h[j];
      }
    }
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg) + cc) * (width - 1);
  float h[7];
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    h[j] = st[j];
  }
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float current = cur[r];
    float acc = w[width - 1] * current;
    for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
      acc += w[lag] * h[lag];
    }
    if (tap != nullptr) {
      const float* taps = tap + static_cast<std::size_t>(r) * tap_stride +
          (cc / head_channels) * width;
      for (std::uint32_t lag = 0; lag < width; ++lag) {
        const float window = lag == 0 ? current : h[width - 1 - lag];
        acc += taps[lag] * window;
      }
    }
    const float result = (current + acc) * inv;
    out[static_cast<std::size_t>(r) * out_stride + cc] = result;
    for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
      h[j] = h[j + 1];
    }
    h[width - 2] = current;
    if (row_state_out != nullptr) {
      float* dst = row_state_out +
          static_cast<std::size_t>(r) * row_state_stride +
          (static_cast<std::size_t>(seg) + cc) * (width - 1);
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        dst[j] = h[j];
      }
    }
  }
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    st[j] = h[j];
  }
}

__global__ void Inkling2ConvResidKernelRows(
    const float* x, std::uint32_t x_stride, float* state,
    std::uint32_t seg_offset, const float* conv_w, float* conv_out,
    std::uint32_t conv_out_stride, std::uint32_t channels, std::uint32_t rows,
    std::uint32_t width, float inv, const float* add,
    std::uint32_t add_stride, float* out, std::uint32_t out_stride,
    bool do_add, float* row_state_out, std::uint32_t row_state_stride,
    float* const* state_rows) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const float* w = conv_w + static_cast<std::size_t>(c) * width;
  float cur[8];
  for (std::uint32_t r = 0; r < rows; ++r) {
    cur[r] = x[static_cast<std::size_t>(r) * x_stride + c];
  }
  if (state_rows != nullptr) {
    for (std::uint32_t r = 0; r < rows; ++r) {
      float* st_r =
          state_rows[r] + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
      float h[7];
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        h[j] = st_r[j];
      }
      const float current = cur[r];
      float acc = w[width - 1] * current;
      for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
        acc += w[lag] * h[lag];
      }
      const float result = (current + acc) * inv;
      conv_out[static_cast<std::size_t>(r) * conv_out_stride + c] = result;
      out[static_cast<std::size_t>(r) * out_stride + c] =
          do_add ? add[static_cast<std::size_t>(r) * add_stride + c] + result
                 : result;
      for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
        h[j] = h[j + 1];
      }
      h[width - 2] = current;
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        st_r[j] = h[j];
      }
    }
    return;
  }
  float* st = state + (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
  float h[7];
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    h[j] = st[j];
  }
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float current = cur[r];
    float acc = w[width - 1] * current;
    for (std::uint32_t lag = 0; lag + 1 < width; ++lag) {
      acc += w[lag] * h[lag];
    }
    const float result = (current + acc) * inv;
    conv_out[static_cast<std::size_t>(r) * conv_out_stride + c] = result;
    out[static_cast<std::size_t>(r) * out_stride + c] =
        do_add ? add[static_cast<std::size_t>(r) * add_stride + c] + result
               : result;
    for (std::uint32_t j = 0; j + 1 < width - 1; ++j) {
      h[j] = h[j + 1];
    }
    h[width - 2] = current;
    if (row_state_out != nullptr) {
      float* dst = row_state_out +
          static_cast<std::size_t>(r) * row_state_stride +
          (static_cast<std::size_t>(seg_offset) + c) * (width - 1);
      for (std::uint32_t j = 0; j + 1 < width; ++j) {
        dst[j] = h[j];
      }
    }
  }
  for (std::uint32_t j = 0; j + 1 < width; ++j) {
    st[j] = h[j];
  }
}

__global__ void Inkling2KvWriteKernel(const float* k, const float* v,
                                      float* k_base, float* v_base,
                                      std::uint32_t head_dim,
                                      std::uint32_t rows, std::uint32_t row) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) {
    return;
  }
  const std::size_t offset =
      (static_cast<std::size_t>(head) * rows + row) * head_dim + d;
  k_base[offset] = k[head * head_dim + d];
  v_base[offset] = v[head * head_dim + d];
}

__global__ void Inkling2RelTableKernel(const float* bias, const float* r,
                                       const float* sinks, float* table,
                                       std::uint32_t rel_dims,
                                       std::uint32_t extent,
                                       std::uint32_t heads) {
  const std::uint32_t total = (extent + 1) * heads;
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::uint32_t bucket = idx / heads;
  const std::uint32_t head = idx % heads;
  float acc = 0.0F;
  if (bucket < extent) {
    const float* br = bias + static_cast<std::size_t>(bucket) * rel_dims;
    const float* rh = r + static_cast<std::size_t>(head) * rel_dims;
    for (std::uint32_t i = 0; i < rel_dims; ++i) {
      acc += br[i] * rh[i];
    }
  }
  table[idx] = acc - sinks[head];
}

__global__ void Inkling2DecodeAttentionKernel(
    const float* q, const float* k_base, const float* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t n_cells, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos, std::uint32_t extent, float inv_scale) {
  __shared__ float s_max[kInkling2Threads];
  __shared__ float s_sum[kInkling2Threads];
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t group = heads / kv_heads;
  const std::uint32_t kv_head = head / group;
  const float* qh = q + static_cast<std::size_t>(head) * head_dim;
  float* score_row = scores + static_cast<std::size_t>(head) * scores_stride;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };
  auto bucket = [&](std::uint32_t cell) -> std::uint32_t {
    return cell < extent ? cell : extent;
  };

  float thread_max = -3.402823466e+38F;
  for (std::uint32_t cell = tid; cell < n_cells; cell += kInkling2Threads) {
    const float* kr = k_base + (kv_head_base + cache_row(cell)) * head_dim;
    float acc = 0.0F;
    for (std::uint32_t d = 0; d < head_dim; ++d) {
      acc += qh[d] * kr[d];
    }
    // The relative-position bias enters after the 1/sqrt(head_dim) scale:
    // with it inside the scale the outputs come out 2.3x off the reference.
    const float score = acc * inv_scale + table[bucket(cell) * heads + head];
    score_row[cell] = score;
    thread_max = fmaxf(thread_max, score);
  }
  s_max[tid] = thread_max;
  s_sum[tid] = 0.0F;
  __syncthreads();
  for (std::uint32_t stride = kInkling2Threads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
    }
    __syncthreads();
  }
  const float max_score = s_max[0];
  float thread_sum = 0.0F;
  for (std::uint32_t cell = tid; cell < n_cells; cell += kInkling2Threads) {
    thread_sum += expf(score_row[cell] - max_score);
  }
  // The sink is the zero logit: it only adds exp(-max) to the denominator.
  if (tid == 0) {
    thread_sum += expf(-max_score);
  }
  s_sum[tid] = thread_sum;
  __syncthreads();
  for (std::uint32_t stride = kInkling2Threads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float denom = s_sum[0];

  float* dst = out + static_cast<std::size_t>(head) * head_dim;
  if (tid >= head_dim) {
    return;
  }
  const std::uint32_t d = tid;
  const float* vr = v_base + kv_head_base * head_dim + d;
  float acc = 0.0F;
  for (std::uint32_t cell = 0; cell < n_cells; ++cell) {
    const float weight = expf(score_row[cell] - max_score) / denom;
    acc += weight * vr[cache_row(cell) * head_dim];
  }
  dst[d] = acc;
}

__global__ void Inkling2SigmoidMulKernel(float* x, const float* g,
                                         std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  x[i] *= 1.0F / (1.0F + expf(-g[i]));
}

__global__ void Inkling2ControlCombineKernel(const float* cur,
                                             const float* msg,
                                             const float* gain,
                                             const float* forget, float* out,
                                             std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  // Both gates are tanh of their projections (not sigmoid).
  out[i] = cur[i] - tanhf(forget[i]) * cur[i] + tanhf(gain[i]) * msg[i];
}

__global__ void Inkling2MoeRouteKernel(const float* x, const float* gate_inp,
                                       const float* bias, int* ids,
                                       float* weights, std::uint32_t k,
                                       std::uint32_t n_expert,
                                       std::uint32_t n_used, float w_scale,
                                       float norm_eps) {
  __shared__ float s_prob[256];
  __shared__ float s_sel[256];
  const std::uint32_t tid = threadIdx.x;
  if (tid < n_expert) {
    const float* row =
        gate_inp + static_cast<std::size_t>(tid) * k;
    float acc = 0.0F;
    for (std::uint32_t i = 0; i < k; ++i) {
      acc += row[i] * x[i];
    }
    const float p = 1.0F / (1.0F + expf(-acc));
    s_prob[tid] = p;
    s_sel[tid] = p + (bias != nullptr ? bias[tid] : 0.0F);
  }
  __syncthreads();
  if (tid != 0) {
    return;
  }
  float sum = 0.0F;
  for (std::uint32_t u = 0; u < n_used; ++u) {
    int best = -1;
    float best_sel = -3.402823466e+38F;
    for (std::uint32_t e = 0; e < n_expert; ++e) {
      bool taken = false;
      for (std::uint32_t v = 0; v < u; ++v) {
        if (ids[v] == static_cast<int>(e)) {
          taken = true;
          break;
        }
      }
      if (!taken && (best == -1 || s_sel[e] > best_sel)) {
        best_sel = s_sel[e];
        best = static_cast<int>(e);
      }
    }
    ids[u] = best;
    weights[u] = s_prob[best];
    sum += s_prob[best];
  }
  const float scale = w_scale / (sum + norm_eps);
  for (std::uint32_t u = 0; u < n_used; ++u) {
    weights[u] *= scale;
  }
}

__global__ void Inkling2SituKernel(const float* gate_up, float* mid,
                                   std::uint32_t n_used, std::uint32_t n_ff,
                                   float beta, float lb) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total = n_used * n_ff;
  if (idx >= total) {
    return;
  }
  const std::uint32_t slot = idx / n_ff;
  const std::uint32_t r = idx % n_ff;
  const std::size_t base = static_cast<std::size_t>(slot) * (2 * n_ff);
  const float g = gate_up[base + r];
  const float u = gate_up[base + n_ff + r];
  const float act = beta * tanhf(g / beta) / (1.0F + expf(-g));
  const float lin = lb > 0.0F ? lb * tanhf(u / lb) : u;
  mid[idx] = act * lin;
}

/// One Q8_0 block: an f16 scale and 32 int8 values (34 bytes).
struct Inkling2Q8Block {
  std::uint16_t d;
  std::int8_t qs[32];
};

__device__ __forceinline__ float Inkling2Fp16ToFloat(std::uint16_t bits) {
  __half value;
  memcpy(&value, &bits, sizeof(value));
  return __half2float(value);
}

__global__ void Inkling2ExpertQ8Kernel(const void* weights, const float* x,
                                       const int* ids, float* out,
                                       std::uint32_t n_rows,
                                       std::uint32_t m_rows,
                                       std::uint32_t k_cols,
                                       std::size_t x_stride) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
  const std::uint32_t total = n_rows * m_rows;
  if (warp >= total) {
    return;
  }
  const std::uint32_t row = warp / m_rows;
  const std::uint32_t m = warp % m_rows;
  const std::uint32_t expert = static_cast<std::uint32_t>(ids[row]);
  const std::uint32_t blocks_per_row = k_cols / 32U;
  const Inkling2Q8Block* w =
      static_cast<const Inkling2Q8Block*>(weights) +
      (static_cast<std::size_t>(expert) * m_rows + m) * blocks_per_row;
  const float* xr = x + static_cast<std::size_t>(row) * x_stride;
  float acc = 0.0F;
  for (std::uint32_t b = lane; b < blocks_per_row; b += 32U) {
    const Inkling2Q8Block block = w[b];
    const float scale = Inkling2Fp16ToFloat(block.d);
    float sum = 0.0F;
    const float* xb = xr + static_cast<std::size_t>(b) * 32U;
    for (std::uint32_t j = 0; j < 32U; ++j) {
      sum += static_cast<float>(block.qs[j]) * xb[j];
    }
    acc += scale * sum;
  }
  for (std::uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
    acc += __shfl_down(acc, offset, 32U);
  }
  if (lane == 0) {
    out[static_cast<std::size_t>(row) * m_rows + m] = acc;
  }
}

__global__ void Inkling2MoeSumKernel(const float* down, const float* weights,
                                     float* y, std::uint32_t n_used,
                                     std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  float acc = 0.0F;
  for (std::uint32_t s = 0; s < n_used; ++s) {
    acc += weights[s] * down[static_cast<std::size_t>(s) * n + i];
  }
  y[i] = acc;
}

__global__ void Inkling2SoftcapKernel(float* logits, std::uint32_t n,
                                      float cap) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  logits[i] = cap * tanhf(logits[i] / cap);
}

__global__ void Inkling2ScaleByKernel(float* x, std::uint32_t n, float scale) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  x[i] *= scale;
}

__global__ void Inkling2AccumulateSumKernel(const float* x, float* acc,
                                            std::uint32_t index,
                                            std::uint32_t n) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t tid = threadIdx.x;
  float acc_local = 0.0F;
  for (std::uint32_t i = tid; i < n; i += kInkling2Threads) {
    acc_local += x[i];
  }
  s_red[tid] = acc_local;
  const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
  if (tid == 0) {
    atomicAdd(acc + index, total);
  }
}

__global__ void Inkling2AccumulateIdSumKernel(const int* ids, float* acc,
                                              std::uint32_t index,
                                              std::uint32_t n) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t tid = threadIdx.x;
  float acc_local = 0.0F;
  for (std::uint32_t i = tid; i < n; i += kInkling2Threads) {
    acc_local += static_cast<float>(ids[i]);
  }
  s_red[tid] = acc_local;
  const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
  if (tid == 0) {
    atomicAdd(acc + index, total);
  }
}

// Q4 per-op dump: one row of a pitched buffer into one snapshot stage.
__global__ void Inkling2OpSnapKernel(const float* src, std::uint32_t pitch,
                                     std::uint32_t row, float* dst,
                                     std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  dst[i] = src[static_cast<std::size_t>(row) * pitch + i];
}

__global__ void Inkling2OpSnapIdsKernel(const int* src, std::uint32_t pitch,
                                        std::uint32_t row, float* dst,
                                        std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  dst[i] = static_cast<float>(src[static_cast<std::size_t>(row) * pitch + i]);
}

}  // namespace

void LaunchInkling2DepthMix(const Inkling2MixArgs& args, const float* query,
                            float* out, std::uint32_t dim,
                            std::uint32_t n_cols, float eps,
                            hipStream_t stream) {
  if (args.count < 1 || args.count > 6) {
    throw std::runtime_error(
        "inkling2 depth mix: count outside 1..6 in LaunchInkling2DepthMix");
  }
  const bool kfast = Inkling2DecodeKfast(3);
  switch (args.count) {
    case 1:
      if (kfast) {
        Inkling2DepthMixKernelT<1, 1><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      } else {
        Inkling2DepthMixKernelT<1><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      }
      break;
    case 2:
      if (kfast) {
        Inkling2DepthMixKernelT<2, 1><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      } else {
        Inkling2DepthMixKernelT<2><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      }
      break;
    case 3:
      if (kfast) {
        Inkling2DepthMixKernelT<3, 1><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      } else {
        Inkling2DepthMixKernelT<3><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      }
      break;
    case 4:
      if (kfast) {
        Inkling2DepthMixKernelT<4, 1><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      } else {
        Inkling2DepthMixKernelT<4><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      }
      break;
    case 5:
      if (kfast) {
        Inkling2DepthMixKernelT<5, 1><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      } else {
        Inkling2DepthMixKernelT<5><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      }
      break;
    default:
      if (kfast) {
        Inkling2DepthMixKernelT<6, 1><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      } else {
        Inkling2DepthMixKernelT<6><<<n_cols, kInkling2Threads, 0, stream>>>(
            args, query, out, dim, eps);
      }
      break;
  }
  CheckLaunch("Inkling2DepthMixKernel");
}

// Rows depth mix: the single-column kernel with blockIdx.y = row. Grid
// (n_cols, rows); block (col, r) mixes row r's states (args_rows[r]) against
// row r's query column with the same per-thread products, the same single
// shared-memory reduction pass and the same write order. Query/out row
// blocks are contiguous: row r owns n_cols * dim floats at
// query_rows/out_rows + r * n_cols * dim. args_rows is a device array of
// `rows` Inkling2MixArgs.
template <unsigned COUNT>
__global__ void Inkling2DepthMixKernelTRows(const Inkling2MixArgs* args_rows,
                                           const float* query_rows,
                                           float* out_rows,
                                           std::uint32_t dim,
                                           std::uint32_t n_cols, float eps) {
  __shared__ float s_red[2 * COUNT][kInkling2Threads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t col = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const Inkling2MixArgs args = args_rows[r];
  const float* q = query_rows +
      (static_cast<std::size_t>(r) * n_cols + col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));

  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = kInkling2Threads / 2; stride > 0;
       stride >>= 1) {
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
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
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
  float* dst = out_rows +
      (static_cast<std::size_t>(r) * n_cols + col) * dim;
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    dst[i] = acc;
  }
}

// Broadcast-query rows depth mix. The query is one [n_cols][dim] block shared
// by all rows, so block (col, r) reads q = query_single + col * dim, and the
// rows' mix arguments ride in the kernel arguments. Same arithmetic as
// Inkling2DepthMixKernelTRows, no staging launch and no upload.
template <unsigned COUNT>
__global__ void Inkling2DepthMixKernelTRowsBC(Inkling2MixArgs8 args8,
                                               const float* query_single,
                                               float* out_rows,
                                               std::uint32_t dim,
                                               std::uint32_t n_cols,
                                               float eps) {
  __shared__ float s_red[2 * COUNT][kInkling2Threads];
  __shared__ float s_norm[COUNT];
  __shared__ float s_prob[COUNT];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t col = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const Inkling2MixArgs args = args8.a[r];
  const float* q = query_single + static_cast<std::size_t>(col) * dim;
  const float inv_sqrt_dim = rsqrtf(static_cast<float>(dim));

  float sq[COUNT] = {0.0F};
  float dt[COUNT] = {0.0F};
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    const float qi = q[i];
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float v = args.state[k][i];
      sq[k] += v * v;
      dt[k] += v * qi;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < COUNT; ++k) {
    s_red[2 * k][tid] = sq[k];
    s_red[2 * k + 1][tid] = dt[k];
  }
  for (std::uint32_t stride = kInkling2Threads / 2; stride > 0;
       stride >>= 1) {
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
    float max_score = -3.402823466e+38F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      max_score = fmaxf(max_score, s_prob[k]);
    }
    float sum = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      const float e = expf(s_prob[k] - max_score);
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
  float* dst = out_rows +
      (static_cast<std::size_t>(r) * n_cols + col) * dim;
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    float acc = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < COUNT; ++k) {
      acc += s_prob[k] * s_norm[k] * args.state[k][i];
    }
    dst[i] = acc;
  }
}

void LaunchInkling2DepthMixVerifyRowsBC(std::uint32_t count,
                                           Inkling2MixArgs8 args,
                                           const float* query_single,
                                           float* out_rows, std::uint32_t dim,
                                           std::uint32_t n_cols,
                                           std::uint32_t rows, float eps,
                                           hipStream_t stream) {
  if (rows < 1 || rows > 8 || n_cols < 1 || query_single == nullptr ||
      out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 depth mix verify rows BC: rows outside 1..8 or bad pointer");
  }
  if (count < 1 || count > 6) {
    throw std::runtime_error(
        "inkling2 depth mix verify rows BC: count outside 1..6");
  }
  const dim3 grid(n_cols, rows, 1);
  switch (count) {
    case 1:
      Inkling2DepthMixKernelTRowsBC<1>
          <<<grid, kInkling2Threads, 0, stream>>>(
              args, query_single, out_rows, dim, n_cols, eps);
      break;
    case 2:
      Inkling2DepthMixKernelTRowsBC<2>
          <<<grid, kInkling2Threads, 0, stream>>>(
              args, query_single, out_rows, dim, n_cols, eps);
      break;
    case 3:
      Inkling2DepthMixKernelTRowsBC<3>
          <<<grid, kInkling2Threads, 0, stream>>>(
              args, query_single, out_rows, dim, n_cols, eps);
      break;
    case 4:
      Inkling2DepthMixKernelTRowsBC<4>
          <<<grid, kInkling2Threads, 0, stream>>>(
              args, query_single, out_rows, dim, n_cols, eps);
      break;
    case 5:
      Inkling2DepthMixKernelTRowsBC<5>
          <<<grid, kInkling2Threads, 0, stream>>>(
              args, query_single, out_rows, dim, n_cols, eps);
      break;
    default:
      Inkling2DepthMixKernelTRowsBC<6>
          <<<grid, kInkling2Threads, 0, stream>>>(
              args, query_single, out_rows, dim, n_cols, eps);
      break;
  }
  CheckLaunch("Inkling2DepthMixKernelRowsBC");
}

void LaunchInkling2DepthMixVerifyRows(std::uint32_t count,
                                      const Inkling2MixArgs* args_rows,
                                      const float* query_rows, float* out_rows,
                                      std::uint32_t dim, std::uint32_t n_cols,
                                      std::uint32_t rows, float eps,
                                      hipStream_t stream) {
  if (rows < 1 || rows > 8 || n_cols < 1 || args_rows == nullptr ||
      query_rows == nullptr || out_rows == nullptr) {
    throw std::runtime_error(
        "inkling2 depth mix verify rows: rows outside 1..8 or bad pointer");
  }
  // COUNT is templated: dispatch exactly like the single-row launcher.
  // Every row carries the same count.
  if (count < 1 || count > 6) {
    throw std::runtime_error(
        "inkling2 depth mix verify rows: count outside 1..6");
  }
  const dim3 grid(n_cols, rows, 1);
  switch (count) {
    case 1:
      Inkling2DepthMixKernelTRows<1><<<grid, kInkling2Threads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, n_cols, eps);
      break;
    case 2:
      Inkling2DepthMixKernelTRows<2><<<grid, kInkling2Threads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, n_cols, eps);
      break;
    case 3:
      Inkling2DepthMixKernelTRows<3><<<grid, kInkling2Threads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, n_cols, eps);
      break;
    case 4:
      Inkling2DepthMixKernelTRows<4><<<grid, kInkling2Threads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, n_cols, eps);
      break;
    case 5:
      Inkling2DepthMixKernelTRows<5><<<grid, kInkling2Threads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, n_cols, eps);
      break;
    default:
      Inkling2DepthMixKernelTRows<6><<<grid, kInkling2Threads, 0, stream>>>(
          args_rows, query_rows, out_rows, dim, n_cols, eps);
      break;
  }
  CheckLaunch("Inkling2DepthMixKernelRows");
}

void LaunchInkling2Conv(const float* x, float* state,
                        std::uint32_t seg_offset, const float* conv_w,
                        const float* tap, std::uint32_t head_channels,
                        float* out, std::uint32_t channels,
                        std::uint32_t width, float inv, hipStream_t stream) {
  const std::uint32_t blocks = (channels + kInkling2Threads - 1) /
                               kInkling2Threads;
  Inkling2ConvKernel<<<blocks, kInkling2Threads, 0, stream>>>(
      x, state, seg_offset, conv_w, tap, head_channels, out, channels, width,
      inv);
  CheckLaunch("Inkling2ConvKernel");
}

void LaunchInkling2ConvKV(const float* xk, const float* xv, float* state,
                          std::uint32_t seg_k, std::uint32_t seg_v,
                          const float* conv_wk, const float* conv_wv,
                          const float* tap_k, const float* tap_v,
                          std::uint32_t head_channels, float* outk,
                          float* outv, std::uint32_t kv_channels,
                          std::uint32_t width, float inv, hipStream_t stream) {
  const std::uint32_t blocks =
      (2 * kv_channels + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2ConvKVKernel<<<blocks, kInkling2Threads, 0, stream>>>(
      xk, xv, state, seg_k, seg_v, conv_wk, conv_wv, tap_k, tap_v,
      head_channels, outk, outv, kv_channels, width, inv);
  CheckLaunch("Inkling2ConvKVKernel");
}

void LaunchInkling2ConvResid(const float* x, float* state,
                             std::uint32_t seg_offset, const float* conv_w,
                             float* conv_out, std::uint32_t channels,
                             std::uint32_t width, float inv, const float* add,
                             float* out, bool do_add, hipStream_t stream) {
  if (Inkling2DecodeKfast(4) && width == 4 &&
      (reinterpret_cast<std::uintptr_t>(conv_w) & 15U) == 0U) {
    const std::uint32_t blocks = (channels + 31U) / 32U;
    Inkling2ConvResidKernelKF<<<blocks, 32, 0, stream>>>(
        x, state, seg_offset, conv_w, conv_out, channels, width, inv, add, out,
        do_add);
    CheckLaunch("Inkling2ConvResidKernelKF");
    return;
  }
  const std::uint32_t blocks = (channels + kInkling2Threads - 1) /
                               kInkling2Threads;
  Inkling2ConvResidKernel<<<blocks, kInkling2Threads, 0, stream>>>(
      x, state, seg_offset, conv_w, conv_out, channels, width, inv, add, out,
      do_add);
  CheckLaunch("Inkling2ConvResidKernel");
}

void LaunchInkling2ConvRows(const float* x, std::uint32_t x_stride,
                            float* state, std::uint32_t seg_offset,
                            const float* conv_w, const float* tap,
                            std::uint32_t tap_stride,
                            std::uint32_t head_channels, float* out,
                            std::uint32_t out_stride, std::uint32_t channels,
                            std::uint32_t rows, std::uint32_t width, float inv,
                            float* row_state_out,
                            std::uint32_t row_state_stride,
                            hipStream_t stream, float* const* state_rows) {
  if (rows < 1 || rows > 8 || x == nullptr ||
      (state == nullptr && state_rows == nullptr) || conv_w == nullptr ||
      out == nullptr || width < 2 || width > 8) {
    throw std::runtime_error(
        "inkling2 conv rows: rows outside 1..8 or bad argument");
  }
  const std::uint32_t blocks = (channels + kInkling2Threads - 1) /
                               kInkling2Threads;
  Inkling2ConvKernelRows<<<blocks, kInkling2Threads, 0, stream>>>(
      x, x_stride, state, seg_offset, conv_w, tap, tap_stride, head_channels,
      out, out_stride, channels, rows, width, inv, row_state_out,
      row_state_stride, state_rows);
  CheckLaunch("Inkling2ConvKernelRows");
}

void LaunchInkling2ConvKVRows(const float* xk, std::uint32_t xk_stride,
                              const float* xv, std::uint32_t xv_stride,
                              float* state, std::uint32_t seg_k,
                              std::uint32_t seg_v, const float* conv_wk,
                              const float* conv_wv, const float* tap_k,
                              std::uint32_t tap_k_stride, const float* tap_v,
                              std::uint32_t tap_v_stride,
                              std::uint32_t head_channels, float* outk,
                              std::uint32_t outk_stride, float* outv,
                              std::uint32_t outv_stride,
                              std::uint32_t kv_channels, std::uint32_t rows,
                              std::uint32_t width, float inv,
                              float* row_state_out,
                              std::uint32_t row_state_stride,
                              hipStream_t stream, float* const* state_rows) {
  if (rows < 1 || rows > 8 || xk == nullptr || xv == nullptr ||
      (state == nullptr && state_rows == nullptr) || conv_wk == nullptr ||
      conv_wv == nullptr || outk == nullptr || outv == nullptr || width < 2 ||
      width > 8) {
    throw std::runtime_error(
        "inkling2 conv-kv rows: rows outside 1..8 or bad argument");
  }
  const std::uint32_t blocks =
      (2 * kv_channels + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2ConvKVKernelRows<<<blocks, kInkling2Threads, 0, stream>>>(
      xk, xk_stride, xv, xv_stride, state, seg_k, seg_v, conv_wk, conv_wv,
      tap_k, tap_k_stride, tap_v, tap_v_stride, head_channels, outk,
      outk_stride, outv, outv_stride, kv_channels, rows, width, inv,
      row_state_out, row_state_stride, state_rows);
  CheckLaunch("Inkling2ConvKVKernelRows");
}

void LaunchInkling2ConvResidRows(const float* x, std::uint32_t x_stride,
                                 float* state, std::uint32_t seg_offset,
                                 const float* conv_w, float* conv_out,
                                 std::uint32_t conv_out_stride,
                                 std::uint32_t channels, std::uint32_t rows,
                                 std::uint32_t width, float inv,
                                 const float* add, std::uint32_t add_stride,
                                 float* out, std::uint32_t out_stride,
                                 bool do_add, float* row_state_out,
                                 std::uint32_t row_state_stride,
                                 hipStream_t stream, float* const* state_rows) {
  if (rows < 1 || rows > 8 || x == nullptr ||
      (state == nullptr && state_rows == nullptr) || conv_w == nullptr ||
      conv_out == nullptr || out == nullptr || (do_add && add == nullptr) ||
      width < 2 || width > 8) {
    throw std::runtime_error(
        "inkling2 conv-resid rows: rows outside 1..8 or bad argument");
  }
  const std::uint32_t blocks = (channels + kInkling2Threads - 1) /
                               kInkling2Threads;
  Inkling2ConvResidKernelRows<<<blocks, kInkling2Threads, 0, stream>>>(
      x, x_stride, state, seg_offset, conv_w, conv_out, conv_out_stride,
      channels, rows, width, inv, add, add_stride, out, out_stride, do_add,
      row_state_out, row_state_stride, state_rows);
  CheckLaunch("Inkling2ConvResidKernelRows");
}

void LaunchInkling2KvWrite(const float* k, const float* v, float* k_base,
                           float* v_base, std::uint32_t kv_heads,
                           std::uint32_t head_dim, std::uint32_t rows,
                           std::uint32_t row, hipStream_t stream) {
  Inkling2KvWriteKernel<<<kv_heads, head_dim, 0, stream>>>(
      k, v, k_base, v_base, head_dim, rows, row);
  CheckLaunch("Inkling2KvWriteKernel");
}

void LaunchInkling2RelTable(const float* bias, const float* r,
                            const float* sinks, float* table,
                            std::uint32_t rel_dims, std::uint32_t extent,
                            std::uint32_t heads, hipStream_t stream) {
  const std::uint32_t total = (extent + 1) * heads;
  const std::uint32_t blocks = (total + kInkling2Threads - 1) /
                               kInkling2Threads;
  Inkling2RelTableKernel<<<blocks, kInkling2Threads, 0, stream>>>(
      bias, r, sinks, table, rel_dims, extent, heads);
  CheckLaunch("Inkling2RelTableKernel");
}

void LaunchInkling2DecodeAttention(
    const float* q, const float* k_base, const float* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t n_cells, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos, std::uint32_t extent, hipStream_t stream) {
  const float inv_scale =
      1.0F / std::sqrt(static_cast<float>(head_dim));
  Inkling2DecodeAttentionKernel<<<heads, kInkling2Threads, 0, stream>>>(
      q, k_base, v_base, table, scores, scores_stride, out, heads, kv_heads,
      head_dim, n_cells, plane_rows, ring, pos, extent, inv_scale);
  CheckLaunch("Inkling2DecodeAttentionKernel");
}

void LaunchInkling2SigmoidMul(float* x, const float* g, std::uint32_t n,
                              hipStream_t stream) {
  const std::uint32_t blocks = (n + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2SigmoidMulKernel<<<blocks, kInkling2Threads, 0, stream>>>(x, g, n);
  CheckLaunch("Inkling2SigmoidMulKernel");
}

void LaunchInkling2ControlCombine(const float* cur, const float* msg,
                                  const float* gain, const float* forget,
                                  float* out, std::uint32_t n,
                                  hipStream_t stream) {
  const std::uint32_t blocks = (n + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2ControlCombineKernel<<<blocks, kInkling2Threads, 0, stream>>>(
      cur, msg, gain, forget, out, n);
  CheckLaunch("Inkling2ControlCombineKernel");
}

void LaunchInkling2MoeRoute(const float* x, const float* gate_inp,
                            const float* bias, int* ids, float* weights,
                            std::uint32_t k, std::uint32_t n_expert,
                            std::uint32_t n_used, float w_scale,
                            float norm_eps, hipStream_t stream) {
  // s_prob/s_sel are 256 wide. Fail before the kernel indexes them.
  Inkling2RouterCheckShape(n_expert, n_used);
  Inkling2MoeRouteKernel<<<1, 256, 0, stream>>>(x, gate_inp, bias, ids,
                                                weights, k, n_expert, n_used,
                                                w_scale, norm_eps);
  CheckLaunch("Inkling2MoeRouteKernel");
}

void LaunchInkling2Situ(const float* gate_up, float* mid,
                        std::uint32_t n_used, std::uint32_t n_ff, float beta,
                        float lb, hipStream_t stream) {
  const std::uint32_t total = n_used * n_ff;
  const std::uint32_t blocks = (total + kInkling2Threads - 1) /
                               kInkling2Threads;
  Inkling2SituKernel<<<blocks, kInkling2Threads, 0, stream>>>(
      gate_up, mid, n_used, n_ff, beta, lb);
  CheckLaunch("Inkling2SituKernel");
}

void LaunchInkling2MoeSum(const float* down, const float* weights, float* y,
                          std::uint32_t n_used, std::uint32_t n,
                          hipStream_t stream) {
  const std::uint32_t blocks = (n + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2MoeSumKernel<<<blocks, kInkling2Threads, 0, stream>>>(down, weights,
                                                               y, n_used, n);
  CheckLaunch("Inkling2MoeSumKernel");
}

void LaunchInkling2ExpertQ8(const void* weights, const float* x,
                            const int* ids, float* out, std::uint32_t n_rows,
                            std::uint32_t m_rows, std::uint32_t k_cols,
                            std::size_t x_stride, hipStream_t stream) {
  if (k_cols % 32 != 0) {
    throw std::runtime_error("inkling2: Q8_0 expert K is not a whole block");
  }
  const std::uint32_t total = n_rows * m_rows;
  constexpr std::uint32_t kWarpsPerBlock = 8;
  const std::uint32_t blocks = (total + kWarpsPerBlock - 1) / kWarpsPerBlock;
  Inkling2ExpertQ8Kernel<<<blocks, kWarpsPerBlock * 32U, 0, stream>>>(
      weights, x, ids, out, n_rows, m_rows, k_cols, x_stride);
  CheckLaunch("Inkling2ExpertQ8Kernel");
}

void LaunchInkling2Softcap(float* logits, std::uint32_t n, float cap,
                           hipStream_t stream) {
  if (cap == 0.0F) {
    return;
  }
  const std::uint32_t blocks = (n + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2SoftcapKernel<<<blocks, kInkling2Threads, 0, stream>>>(logits, n,
                                                                 cap);
  CheckLaunch("Inkling2SoftcapKernel");
}

void LaunchInkling2ScaleBy(float* x, std::uint32_t n, float scale,
                           hipStream_t stream) {
  const std::uint32_t blocks = (n + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2ScaleByKernel<<<blocks, kInkling2Threads, 0, stream>>>(x, n, scale);
  CheckLaunch("Inkling2ScaleByKernel");
}

namespace {

// The three attention-input L2 clips (q with its scale, k without,
// rel with its scale) plus the full-slot tau post-scale in one launch. Each
// block owns one head row and runs the Inkling2L2ClipKernel body verbatim,
// then (q/rel rows of a full slot) the Inkling2ScaleByKernel multiply: the
// stored value is the same two roundings in the same order as the two
// separate kernels, so the bits are identical.
__global__ void Inkling2AttnPrologueKernel(
    float* q, const float* q_scale, float* k, float* rel,
    const float* rel_scale, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t rel_dims, float qk_clip,
    float rel_clip, float tau, std::uint32_t apply_tau) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t block = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* scale = nullptr;
  const float* row_in = nullptr;
  float* row_out = nullptr;
  std::uint32_t dim = 0;
  float threshold = 0.0F;
  std::uint32_t tau_zone = 0;
  if (block < heads) {
    row_in = q + static_cast<std::size_t>(block) * head_dim;
    scale = q_scale + static_cast<std::size_t>(block) * head_dim;
    row_out = q + static_cast<std::size_t>(block) * head_dim;
    dim = head_dim;
    threshold = qk_clip;
    tau_zone = 1;
  } else if (block < heads + kv_heads) {
    const std::uint32_t h = block - heads;
    row_in = k + static_cast<std::size_t>(h) * head_dim;
    row_out = k + static_cast<std::size_t>(h) * head_dim;
    dim = head_dim;
    threshold = qk_clip;
  } else {
    const std::uint32_t h = block - heads - kv_heads;
    row_in = rel + static_cast<std::size_t>(h) * rel_dims;
    scale = rel_scale + static_cast<std::size_t>(h) * rel_dims;
    row_out = rel + static_cast<std::size_t>(h) * rel_dims;
    dim = rel_dims;
    threshold = rel_clip;
    tau_zone = 1;
  }
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    const float v = row_in[i] * (scale != nullptr ? scale[i] : 1.0F);
    acc += v * v;
  }
  s_red[tid] = acc;
  const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
  const float norm = sqrtf(total) + 1e-6F;
  const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    const float v = row_in[i] * (scale != nullptr ? scale[i] : 1.0F);
    row_out[i] = v * factor;
  }
  if (apply_tau != 0 && tau_zone != 0) {
    for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
      row_out[i] *= tau;
    }
  }
}

// R-row (1..8) attention prologue. Grid (2 * heads + kv_heads, rows);
// block (block, r) is the single-row kernel's body on row r's q/k/rel rows
// (per-pointer row strides, shared clip scales) with row r's tau from
// tau_rows, so every output is bit-identical by construction.
__global__ void Inkling2AttnPrologueKernelRows(
    float* q, std::uint32_t q_stride, const float* q_scale, float* k,
    std::uint32_t k_stride, float* rel, std::uint32_t rel_stride,
    const float* rel_scale, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t rel_dims, float qk_clip,
    float rel_clip, const float* tau_rows, std::uint32_t apply_tau) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t block = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const float tau = tau_rows[r];
  const float* scale = nullptr;
  const float* row_in = nullptr;
  float* row_out = nullptr;
  std::uint32_t dim = 0;
  float threshold = 0.0F;
  std::uint32_t tau_zone = 0;
  if (block < heads) {
    row_in = q + static_cast<std::size_t>(r) * q_stride +
        static_cast<std::size_t>(block) * head_dim;
    scale = q_scale + static_cast<std::size_t>(block) * head_dim;
    row_out = q + static_cast<std::size_t>(r) * q_stride +
        static_cast<std::size_t>(block) * head_dim;
    dim = head_dim;
    threshold = qk_clip;
    tau_zone = 1;
  } else if (block < heads + kv_heads) {
    const std::uint32_t h = block - heads;
    row_in = k + static_cast<std::size_t>(r) * k_stride +
        static_cast<std::size_t>(h) * head_dim;
    row_out = k + static_cast<std::size_t>(r) * k_stride +
        static_cast<std::size_t>(h) * head_dim;
    dim = head_dim;
    threshold = qk_clip;
  } else {
    const std::uint32_t h = block - heads - kv_heads;
    row_in = rel + static_cast<std::size_t>(r) * rel_stride +
        static_cast<std::size_t>(h) * rel_dims;
    scale = rel_scale + static_cast<std::size_t>(h) * rel_dims;
    row_out = rel + static_cast<std::size_t>(r) * rel_stride +
        static_cast<std::size_t>(h) * rel_dims;
    dim = rel_dims;
    threshold = rel_clip;
    tau_zone = 1;
  }
  float acc = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    const float v = row_in[i] * (scale != nullptr ? scale[i] : 1.0F);
    acc += v * v;
  }
  s_red[tid] = acc;
  const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
  const float norm = sqrtf(total) + 1e-6F;
  const float factor = fminf(fmaxf(threshold / norm, 0.0F), 1.0F);
  for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
    const float v = row_in[i] * (scale != nullptr ? scale[i] : 1.0F);
    row_out[i] = v * factor;
  }
  if (apply_tau != 0 && tau_zone != 0) {
    for (std::uint32_t i = tid; i < dim; i += kInkling2Threads) {
      row_out[i] *= tau;
    }
  }
}

// R-row (1..8) logit softcap. Grid (blocks, rows); block (b, r) is the
// single-row kernel's body on row r, so every output is bit-identical.
__global__ void Inkling2SoftcapKernelRows(float* logits,
                                          std::uint32_t stride,
                                          std::uint32_t n, float cap) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  float* row = logits + static_cast<std::size_t>(r) * stride;
  row[i] = cap * tanhf(row[i] / cap);
}

// The value norm + F16 KV write + relative table in one launch.
// Blocks [0, kv_heads) own one kv head each: the
// Inkling2PerHeadRmsNormKernel body verbatim on v (in place), a block sync,
// then the Inkling2KvWriteF16Kernel body verbatim reading the just-written v
// row and the clipped k row. The f32 norm value is stored and reloaded
// exactly as the two separate kernels do, so the half rounding is identical.
// Blocks [kv_heads, kv_heads + rel_blocks) run the
// Inkling2RelTableKernel body verbatim (independent outputs, no cross-block
// dependency).
__global__ void Inkling2RelNormKvKernel(
    float* v, const float* k, __half* k_base, __half* v_base,
    const float* bias, const float* rel, const float* sinks, float* table,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t rel_dims,
    std::uint32_t extent, std::uint32_t heads, std::uint32_t rows,
    std::uint32_t row, float eps) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t block = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (block < kv_heads) {
    const float* vrow = v + static_cast<std::size_t>(block) * head_dim;
    float acc = 0.0F;
    for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
      acc += vrow[i] * vrow[i];
    }
    s_red[tid] = acc;
    const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
    const float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);
    float* dst = v + static_cast<std::size_t>(block) * head_dim;
    for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
      dst[i] = vrow[i] * inv;
    }
    __syncthreads();
    if (tid < head_dim) {
      const std::size_t offset =
          (static_cast<std::size_t>(block) * rows + row) * head_dim + tid;
      k_base[offset] =
          __float2half(k[static_cast<std::size_t>(block) * head_dim + tid]);
      v_base[offset] = __float2half(dst[tid]);
    }
    return;
  }
  const std::uint32_t total = (extent + 1) * heads;
  const std::uint32_t idx = (block - kv_heads) * kInkling2Threads + tid;
  if (idx >= total) {
    return;
  }
  const std::uint32_t bucket = idx / heads;
  const std::uint32_t head = idx % heads;
  float rt = 0.0F;
  if (bucket < extent) {
    const float* br = bias + static_cast<std::size_t>(bucket) * rel_dims;
    const float* rh = rel + static_cast<std::size_t>(head) * rel_dims;
    for (std::uint32_t i = 0; i < rel_dims; ++i) {
      rt += br[i] * rh[i];
    }
  }
  table[idx] = rt - sinks[head];
}

}  // namespace

void LaunchInkling2AttnPrologue(float* q, const float* q_scale, float* k,
                                float* rel, const float* rel_scale,
                                std::uint32_t heads, std::uint32_t kv_heads,
                                std::uint32_t head_dim, std::uint32_t rel_dims,
                                float qk_clip, float rel_clip, float tau,
                                bool apply_tau, hipStream_t stream) {
  const std::uint32_t blocks = 2 * heads + kv_heads;
  Inkling2AttnPrologueKernel<<<blocks, kInkling2Threads, 0, stream>>>(
      q, q_scale, k, rel, rel_scale, heads, kv_heads, head_dim, rel_dims,
      qk_clip, rel_clip, tau, apply_tau ? 1U : 0U);
  CheckLaunch("Inkling2AttnPrologueKernel");
}

void LaunchInkling2AttnPrologueRows(
    float* q, std::uint32_t q_stride, const float* q_scale, float* k,
    std::uint32_t k_stride, float* rel, std::uint32_t rel_stride,
    const float* rel_scale, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t rel_dims, float qk_clip,
    float rel_clip, const float* tau_rows, bool apply_tau, std::uint32_t rows,
    hipStream_t stream) {
  if (rows < 1 || rows > 8 || q == nullptr || q_scale == nullptr ||
      k == nullptr || rel == nullptr || rel_scale == nullptr ||
      tau_rows == nullptr || heads == 0 || kv_heads == 0 || head_dim == 0 ||
      rel_dims == 0) {
    throw std::runtime_error(
        "inkling2 attn prologue rows: rows outside 1..8 or bad argument");
  }
  const dim3 grid(2 * heads + kv_heads, rows, 1);
  Inkling2AttnPrologueKernelRows<<<grid, kInkling2Threads, 0, stream>>>(
      q, q_stride, q_scale, k, k_stride, rel, rel_stride, rel_scale, heads,
      kv_heads, head_dim, rel_dims, qk_clip, rel_clip, tau_rows,
      apply_tau ? 1U : 0U);
  CheckLaunch("Inkling2AttnPrologueKernelRows");
}

void LaunchInkling2SoftcapRows(float* logits, std::uint32_t stride,
                               std::uint32_t n, float cap, std::uint32_t rows,
                               hipStream_t stream) {
  if (cap == 0.0F) {
    return;
  }
  if (rows < 1 || rows > 8 || logits == nullptr || n == 0) {
    throw std::runtime_error(
        "inkling2 softcap rows: rows outside 1..8 or bad argument");
  }
  const std::uint32_t blocks = (n + kInkling2Threads - 1) / kInkling2Threads;
  const dim3 grid(blocks, rows, 1);
  Inkling2SoftcapKernelRows<<<grid, kInkling2Threads, 0, stream>>>(
      logits, stride, n, cap);
  CheckLaunch("Inkling2SoftcapKernelRows");
}

void LaunchInkling2RelNormKv(float* v, const float* k, __half* k_base,
                             __half* v_base, const float* bias,
                             const float* rel, const float* sinks,
                             float* table, std::uint32_t kv_heads,
                             std::uint32_t head_dim, std::uint32_t rel_dims,
                             std::uint32_t extent, std::uint32_t heads,
                             std::uint32_t rows, std::uint32_t row, float eps,
                             hipStream_t stream) {
  const std::uint32_t total = (extent + 1) * heads;
  const std::uint32_t rel_blocks =
      (total + kInkling2Threads - 1) / kInkling2Threads;
  Inkling2RelNormKvKernel<<<kv_heads + rel_blocks, kInkling2Threads, 0,
                            stream>>>(
      v, k, k_base, v_base, bias, rel, sinks, table, kv_heads, head_dim,
      rel_dims, extent, heads, rows, row, eps);
  CheckLaunch("Inkling2RelNormKvKernel");
}

// Rows: the RelNormKv body with blockIdx.y = row. Block (block, r) does
// row r's exact single-row work on row r's buffers and plane row.
__global__ void Inkling2RelNormKvKernelRows(
    float* v, const float* k, __half* k_base, __half* v_base,
    const float* bias, const float* rel, const float* sinks, float* table,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t rel_dims,
    std::uint32_t extent, std::uint32_t heads, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos0, std::uint32_t v_stride,
    std::uint32_t k_stride, std::uint32_t rel_stride,
    std::uint32_t sinks_stride, std::uint32_t table_stride, float eps,
    __half* const* k_rows, __half* const* v_rows,
    const std::uint32_t* pos_rows) {
  __shared__ float s_red[kInkling2Threads];
  const std::uint32_t block = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const float* krow = k + static_cast<std::size_t>(r) * k_stride;
  float* vrow_base = v + static_cast<std::size_t>(r) * v_stride;
  const float* relrow = rel + static_cast<std::size_t>(r) * rel_stride;
  const float* sinksrow = sinks + static_cast<std::size_t>(r) * sinks_stride;
  float* tablerow = table + static_cast<std::size_t>(r) * table_stride;
  __half* k_base_r = k_rows != nullptr ? k_rows[r] : k_base;
  __half* v_base_r = v_rows != nullptr ? v_rows[r] : v_base;
  const std::uint32_t pos_r = pos_rows != nullptr ? pos_rows[r] : pos0 + r;
  const std::uint32_t plane_row_r =
      ring != 0 ? pos_r % plane_rows : pos_r;
  if (block < kv_heads) {
    const float* vrow =
        vrow_base + static_cast<std::size_t>(block) * head_dim;
    float acc = 0.0F;
    for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
      acc += vrow[i] * vrow[i];
    }
    s_red[tid] = acc;
    const float total = Inkling2BlockSum(s_red, tid, kInkling2Threads);
    const float inv = rsqrtf(total / static_cast<float>(head_dim) + eps);
    float* dst = vrow_base + static_cast<std::size_t>(block) * head_dim;
    for (std::uint32_t i = tid; i < head_dim; i += kInkling2Threads) {
      dst[i] = vrow[i] * inv;
    }
    __syncthreads();
    if (tid < head_dim) {
      const std::size_t offset =
          (static_cast<std::size_t>(block) * plane_rows + plane_row_r) *
              head_dim +
          tid;
      k_base_r[offset] =
          __float2half(krow[static_cast<std::size_t>(block) * head_dim + tid]);
      v_base_r[offset] = __float2half(dst[tid]);
    }
    return;
  }
  const std::uint32_t total = (extent + 1) * heads;
  const std::uint32_t idx = (block - kv_heads) * kInkling2Threads + tid;
  if (idx >= total) {
    return;
  }
  const std::uint32_t bucket = idx / heads;
  const std::uint32_t head = idx % heads;
  float rt = 0.0F;
  if (bucket < extent) {
    const float* br = bias + static_cast<std::size_t>(bucket) * rel_dims;
    const float* rh = relrow + static_cast<std::size_t>(head) * rel_dims;
    for (std::uint32_t i = 0; i < rel_dims; ++i) {
      rt += br[i] * rh[i];
    }
  }
  tablerow[idx] = rt - sinksrow[head];
}

void LaunchInkling2RelNormKvRows(
    float* v, std::uint32_t v_stride, const float* k, std::uint32_t k_stride,
    __half* k_base, __half* v_base, const float* bias, const float* rel,
    std::uint32_t rel_stride, const float* sinks, std::uint32_t sinks_stride,
    float* table, std::uint32_t table_stride, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t rel_dims, std::uint32_t heads,
    std::uint32_t extent, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos0, std::uint32_t rows, float eps, hipStream_t stream,
    __half* const* k_rows, __half* const* v_rows,
    const std::uint32_t* pos_rows) {
  if (rows == 0 || rows > 8) {
    throw std::runtime_error("inkling2 relnormkv rows: rows outside 1..8");
  }
  if (v == nullptr || k == nullptr ||
      (k_base == nullptr && k_rows == nullptr) ||
      (v_base == nullptr && v_rows == nullptr) || bias == nullptr ||
      rel == nullptr || sinks == nullptr || table == nullptr) {
    throw std::runtime_error("inkling2 relnormkv rows: null pointer");
  }
  const std::uint32_t total = (extent + 1) * heads;
  const std::uint32_t rel_blocks =
      (total + kInkling2Threads - 1) / kInkling2Threads;
  const dim3 grid(kv_heads + rel_blocks, rows);
  Inkling2RelNormKvKernelRows<<<grid, kInkling2Threads, 0, stream>>>(
      v, k, k_base, v_base, bias, rel, sinks, table, kv_heads, head_dim,
      rel_dims, extent, heads, plane_rows, ring, pos0, v_stride, k_stride,
      rel_stride, sinks_stride, table_stride, eps, k_rows, v_rows, pos_rows);
  CheckLaunch("Inkling2RelNormKvKernelRows");
}

void LaunchInkling2AccumulateSum(const float* x, float* acc,
                                 std::uint32_t index, std::uint32_t n,
                                 hipStream_t stream) {
  Inkling2AccumulateSumKernel<<<1, kInkling2Threads, 0, stream>>>(x, acc, index,
                                                                  n);
  CheckLaunch("Inkling2AccumulateSumKernel");
}

void LaunchInkling2AccumulateIdSum(const int* ids, float* acc,
                                   std::uint32_t index, std::uint32_t n,
                                   hipStream_t stream) {
  Inkling2AccumulateIdSumKernel<<<1, kInkling2Threads, 0, stream>>>(
      ids, acc, index, n);
  CheckLaunch("Inkling2AccumulateIdSumKernel");
}

void LaunchInkling2OpSnap(const float* src, std::uint32_t pitch,
                          std::uint32_t row, float* dst_stage,
                          std::uint32_t count, hipStream_t stream) {
  if (count == 0 || src == nullptr || dst_stage == nullptr) {
    return;
  }
  const std::uint32_t blocks = (count + 255U) / 256U;
  Inkling2OpSnapKernel<<<blocks, 256, 0, stream>>>(src, pitch, row, dst_stage,
                                                  count);
  CheckLaunch("Inkling2OpSnapKernel");
}

void LaunchInkling2OpSnapIds(const int* src, std::uint32_t pitch,
                             std::uint32_t row, float* dst_stage,
                             std::uint32_t count, hipStream_t stream) {
  if (count == 0 || src == nullptr || dst_stage == nullptr) {
    return;
  }
  const std::uint32_t blocks = (count + 255U) / 256U;
  Inkling2OpSnapIdsKernel<<<blocks, 256, 0, stream>>>(src, pitch, row,
                                                     dst_stage, count);
  CheckLaunch("Inkling2OpSnapIdsKernel");
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
