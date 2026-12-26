// LFM2 short-conv (decode/prefill) + MoE-router GPU kernels. fp32 throughout.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/lfm2/hip/lfm2_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace superroc::hip {
namespace {

constexpr std::uint32_t kBlock = 256U;
constexpr double kMoeWeightFloor = 6.103515625e-5;

Lfm2LaunchStatus Ok() noexcept { return {true, nullptr}; }

Lfm2LaunchStatus Bad(const char* error) noexcept { return {false, error}; }

// Report an async launch failure under a static string.
Lfm2LaunchStatus CheckLaunch(const char* what) noexcept {
  if (hipGetLastError() != hipSuccess) {
    return Bad(what);
  }
  return Ok();
}

Lfm2LaunchStatus CheckShortConv(const float* bcx, const float* conv_w,
                                const float* state, const float* y,
                                std::uint32_t hidden,
                                std::uint32_t l_cache) noexcept {
  if (bcx == nullptr || conv_w == nullptr || state == nullptr || y == nullptr) {
    return Bad("lfm2 shortconv refused: null pointer");
  }
  if (hidden == 0 || hidden % 32U != 0) {
    return Bad("lfm2 shortconv refused: hidden");
  }
  if (l_cache < 2U || l_cache > 8U) {
    return Bad("lfm2 shortconv refused: l_cache");
  }
  return Ok();
}

Lfm2LaunchStatus CheckRoute(const float* x, const float* gate_inp,
                            const float* bias, const float* logits,
                            const int* ids, const float* weights,
                            std::uint32_t k, std::uint32_t n_expert,
                            std::uint32_t n_used) noexcept {
  // A null bias is unbiased routing (a stock flint file may omit the router
  // bias); every other pointer is still required.
  if (x == nullptr || gate_inp == nullptr || logits == nullptr ||
      ids == nullptr || weights == nullptr) {
    return Bad("lfm2 moe route refused: null pointer");
  }
  if (k == 0 || k > 8192U) {
    return Bad("lfm2 moe route refused: k");
  }
  if (n_expert == 0 || n_expert > 256U) {
    return Bad("lfm2 moe route refused: n_expert");
  }
  if (n_used == 0 || n_used > 16U || n_used > n_expert) {
    return Bad("lfm2 moe route refused: n_used");
  }
  return Ok();
}

Lfm2LaunchStatus CheckTokens(std::uint32_t n_tokens) noexcept {
  if (n_tokens == 0 || n_tokens > 32768U) {
    return Bad("lfm2 refused: n_tokens");
  }
  return Ok();
}

__global__ void Lfm2ShortConvDecodeKernel(const float* __restrict__ bcx,
                                          const float* __restrict__ conv_w,
                                          float* __restrict__ state,
                                          float* __restrict__ y,
                                          std::uint32_t hidden,
                                          std::uint32_t l_cache) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden) {
    return;
  }
  const float b = bcx[c];
  const float cc = bcx[static_cast<std::size_t>(hidden) + c];
  const float xx = bcx[static_cast<std::size_t>(2U) * hidden + c];
  const float bx = b * xx;
  const float* w =
      conv_w + static_cast<std::size_t>(c) * l_cache;
  float acc = w[l_cache - 1U] * bx;
  for (std::uint32_t j = 0; j + 1U < l_cache; ++j) {
    acc += w[j] * state[static_cast<std::size_t>(j) * hidden + c];
  }
  y[c] = cc * acc;
  for (std::uint32_t j = 0; j + 2U < l_cache; ++j) {
    state[static_cast<std::size_t>(j) * hidden + c] =
        state[static_cast<std::size_t>(j + 1U) * hidden + c];
  }
  state[static_cast<std::size_t>(l_cache - 2U) * hidden + c] = bx;
}

// Parallel short-conv prefill. Thread (t, c) forms y[t][c] exactly as the
// former one-thread-per-channel loop did: acc = w[l-1] * bx_t, then
// acc += w[j] * v_j for j = 0..l-2, where v_j is bx of token t-(l-1)+j, or
// the incoming state row t+j when that token is before the chunk. The state
// rows are rewritten afterwards by Lfm2ShortConvStateKernel (same stream).
__global__ void Lfm2ShortConvPrefillKernel(const float* __restrict__ bcx,
                                          const float* __restrict__ conv_w,
                                          const float* __restrict__ state,
                                          float* __restrict__ y,
                                          std::uint32_t hidden,
                                          std::uint32_t l_cache,
                                          std::uint32_t n_tokens) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (c >= hidden || t >= n_tokens) {
    return;
  }
  const std::uint32_t nm1 = l_cache - 1U;
  const float* w = conv_w + static_cast<std::size_t>(c) * l_cache;
  const float* brow = bcx + static_cast<std::size_t>(t) * 3U * hidden;
  const float bx = brow[c] * brow[static_cast<std::size_t>(2U) * hidden + c];
  float acc = w[nm1] * bx;
  for (std::uint32_t j = 0; j < nm1; ++j) {
    const std::int64_t src = static_cast<std::int64_t>(t) -
                             static_cast<std::int64_t>(nm1) +
                             static_cast<std::int64_t>(j);
    float v = 0.0F;
    if (src >= 0) {
      const float* srow = bcx + static_cast<std::size_t>(src) * 3U * hidden;
      v = srow[c] * srow[static_cast<std::size_t>(2U) * hidden + c];
    } else {
      v = state[static_cast<std::size_t>(t + j) * hidden + c];
    }
    acc += w[j] * v;
  }
  y[static_cast<std::size_t>(t) * hidden + c] =
      brow[static_cast<std::size_t>(hidden) + c] * acc;
}

// In-pass prompt checkpoint: the state as of an inner row. Same rows the
// state kernel above writes for a chunk of n_tokens rows, from the same
// incoming state and the same chunk rows, into a separate slot — so a pass
// can leave the boundary row's state intact while running to its last row.
__global__ void Lfm2ShortConvCheckpointKernel(const float* __restrict__ bcx,
                                             const float* __restrict__ state_in,
                                             float* __restrict__ state_out,
                                             std::uint32_t hidden,
                                             std::uint32_t l_cache,
                                             std::uint32_t n_tokens) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden) {
    return;
  }
  const std::uint32_t nm1 = l_cache - 1U;
  float next[7];
  for (std::uint32_t j = 0; j < nm1; ++j) {
    const std::int64_t src = static_cast<std::int64_t>(n_tokens) -
                             static_cast<std::int64_t>(nm1) +
                             static_cast<std::int64_t>(j);
    if (src >= 0) {
      const float* srow = bcx + static_cast<std::size_t>(src) * 3U * hidden;
      next[j] = srow[c] * srow[static_cast<std::size_t>(2U) * hidden + c];
    } else {
      next[j] = state_in[static_cast<std::size_t>(n_tokens + j) * hidden + c];
    }
  }
  for (std::uint32_t j = 0; j < nm1; ++j) {
    state_out[static_cast<std::size_t>(j) * hidden + c] = next[j];
  }
}

// After the chunk, state row j holds bx of token n-(l-1)+j, or the old
// state row n+j when the chunk is shorter than the state.
__global__ void Lfm2ShortConvStateKernel(const float* __restrict__ bcx,
                                        float* __restrict__ state,
                                        std::uint32_t hidden,
                                        std::uint32_t l_cache,
                                        std::uint32_t n_tokens) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden) {
    return;
  }
  const std::uint32_t nm1 = l_cache - 1U;
  float next[7];
  for (std::uint32_t j = 0; j < nm1; ++j) {
    const std::int64_t src = static_cast<std::int64_t>(n_tokens) -
                             static_cast<std::int64_t>(nm1) +
                             static_cast<std::int64_t>(j);
    if (src >= 0) {
      const float* srow = bcx + static_cast<std::size_t>(src) * 3U * hidden;
      next[j] = srow[c] * srow[static_cast<std::size_t>(2U) * hidden + c];
    } else {
      next[j] = state[static_cast<std::size_t>(n_tokens + j) * hidden + c];
    }
  }
  for (std::uint32_t j = 0; j < nm1; ++j) {
    state[static_cast<std::size_t>(j) * hidden + c] = next[j];
  }
}

// One block per (expert, token): block (e, t) dots gate row e with x row t.
// Thread i sums columns i, i+256, ...; then a fixed halving tree reduction.
__global__ void Lfm2MoeDotKernel(const float* __restrict__ x,
                                 const float* __restrict__ gate_inp,
                                 std::uint32_t k, std::uint32_t n_expert,
                                 std::uint32_t n_tokens,
                                 float* __restrict__ logits) {
  const std::uint32_t e = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (e >= n_expert || t >= n_tokens) {
    return;
  }
  const float* xr = x + static_cast<std::size_t>(t) * k;
  const float* gr = gate_inp + static_cast<std::size_t>(e) * k;
  float partial = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < k; i += blockDim.x) {
    partial += xr[i] * gr[i];
  }
  __shared__ float red[256];
  red[threadIdx.x] = partial;
  __syncthreads();
  for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
    if (threadIdx.x < s) {
      red[threadIdx.x] += red[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    logits[static_cast<std::size_t>(t) * n_expert + e] = red[0];
  }
}

// One block per expert, like Lfm2MoeDotKernel, but the gate row is F16 and
// each thread owns a contiguous 8-element group per pass: the gate loads are
// 16-byte vectors and x is read as float4 pairs. k % 8 == 0 is required by
// the launcher; k need not be a multiple of the block span, groups past k
// contribute 0. The block reduction is the same halving tree as the F32 dot.
__global__ void Lfm2MoeDotF16Kernel(const float* __restrict__ x,
                                    const __half* __restrict__ gate_inp,
                                    std::uint32_t k, std::uint32_t n_expert,
                                    float* __restrict__ logits) {
  const std::uint32_t e = blockIdx.x;
  if (e >= n_expert) {
    return;
  }
  const auto* gvec = reinterpret_cast<const uint4*>(
      gate_inp + static_cast<std::size_t>(e) * k);
  float partial = 0.0F;
  for (std::uint32_t c = threadIdx.x; c * 8U < k; c += blockDim.x) {
    const std::uint32_t base = c * 8U;
    const uint4 gv = gvec[c];
    const auto* hp = reinterpret_cast<const __half2*>(&gv);
    const float2 g0 = __half22float2(hp[0]);
    const float2 g1 = __half22float2(hp[1]);
    const float2 g2 = __half22float2(hp[2]);
    const float2 g3 = __half22float2(hp[3]);
    const float4 x0 = *reinterpret_cast<const float4*>(x + base);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + 4U);
    partial += (g0.x * x0.x) + (g0.y * x0.y) + (g1.x * x0.z) + (g1.y * x0.w) +
               (g2.x * x1.x) + (g2.y * x1.y) + (g3.x * x1.z) + (g3.y * x1.w);
  }
  __shared__ float red[256];
  red[threadIdx.x] = partial;
  __syncthreads();
  for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
    if (threadIdx.x < s) {
      red[threadIdx.x] += red[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    logits[e] = red[0];
  }
}

__global__ void F32ToF16CopyKernel(const float* __restrict__ src,
                                   __half* __restrict__ dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = __float2half(src[i]);
  }
}

// Router logits for a batch, one block per token computing every
// expert. Each logit is formed exactly as Lfm2MoeDotKernel forms it (thread i
// sums columns i, i+256, ... in order, then the same halving tree), so batch
// rows stay bit-identical to the single-token launcher; the token's row is
// read once into shared memory and the experts go in passes of kDotPass.
constexpr std::uint32_t kDotPass = 8U;
__global__ void Lfm2MoeDotRowsKernel(const float* __restrict__ x,
                                     const float* __restrict__ gate_inp,
                                     std::uint32_t k, std::uint32_t n_expert,
                                     std::uint32_t n_tokens,
                                     float* __restrict__ logits) {
  const std::uint32_t t = blockIdx.x;
  if (t >= n_tokens) {
    return;
  }
  extern __shared__ float xs[];
  __shared__ float red[kDotPass][kBlock];
  const std::uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<std::size_t>(t) * k;
  for (std::uint32_t i = tid; i < k; i += blockDim.x) {
    xs[i] = xr[i];
  }
  __syncthreads();
  for (std::uint32_t e0 = 0; e0 < n_expert; e0 += kDotPass) {
    for (std::uint32_t q = 0; q < kDotPass; ++q) {
      const std::uint32_t e = e0 + q;
      float partial = 0.0F;
      if (e < n_expert) {
        const float* gr = gate_inp + static_cast<std::size_t>(e) * k;
        for (std::uint32_t i = tid; i < k; i += blockDim.x) {
          partial += xs[i] * gr[i];
        }
      }
      red[q][tid] = partial;
    }
    __syncthreads();
    for (std::uint32_t st = blockDim.x / 2U; st > 0U; st >>= 1U) {
      if (tid < st) {
        for (std::uint32_t q = 0; q < kDotPass; ++q) {
          red[q][tid] += red[q][tid + st];
        }
      }
      __syncthreads();
    }
    if (tid < kDotPass && e0 + tid < n_expert) {
      logits[static_cast<std::size_t>(t) * n_expert + e0 + tid] = red[tid][0];
    }
    __syncthreads();
  }
}

// One block per token (blockDim = kBlock, a power of two >= n_expert): thread
// e < n_expert forms p/sel. Then n_used rounds of a block argmax over the
// experts not yet taken: larger sel wins, equal sel -> lower id, which is the
// order the former serial scan used (strict >, ascending). NaN sel never
// wins. Thread 0 normalizes in pick order. (Super Roc: the serial scan of
// one thread over a 256-entry local array cost 21.5 us per layer.)
// kMaxPick sizes the pick array: 8 for every eight-expert model (the code is
// the same as the untemplated kernel), 16 for top-16 routing (MiniCPM5).
template <std::uint32_t kMaxPick>
__global__ void Lfm2MoePickKernel(const float* __restrict__ logits,
                                  const float* __restrict__ bias,
                                  std::uint32_t n_expert,
                                  std::uint32_t n_tokens, std::uint32_t n_used,
                                  int* __restrict__ ids,
                                  float* __restrict__ weights) {
  const std::uint32_t t = blockIdx.x;
  if (t >= n_tokens) {
    return;
  }
  const std::uint32_t e = threadIdx.x;
  __shared__ float p_sh[kBlock];
  __shared__ float red_v[kBlock];
  __shared__ int red_i[kBlock];
  __shared__ int esel[kMaxPick];
  constexpr int kNoExpert = std::numeric_limits<int>::max();
  float sel = -INFINITY;
  if (e < n_expert) {
    const float logit =
        logits[static_cast<std::size_t>(t) * n_expert + e];
    const float p = 1.0F / (1.0F + expf(-logit));
    p_sh[e] = p;
    sel = p + (bias != nullptr ? bias[e] : 0.0F);
    if (!(sel == sel)) {
      sel = -INFINITY;
    }
  }
  bool taken = e >= n_expert;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    red_v[e] = taken ? -INFINITY : sel;
    red_i[e] = taken ? kNoExpert : static_cast<int>(e);
    __syncthreads();
    for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
      if (e < s) {
        const float ov = red_v[e + s];
        const int oi = red_i[e + s];
        if (ov > red_v[e] || (ov == red_v[e] && oi < red_i[e])) {
          red_v[e] = ov;
          red_i[e] = oi;
        }
      }
      __syncthreads();
    }
    const int best = red_i[0];
    __syncthreads();
    if (static_cast<int>(e) == best) {
      taken = true;
    }
    if (e == 0) {
      esel[i] = best;
    }
  }
  if (e != 0) {
    return;
  }
  double sum = 0.0;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    sum += static_cast<double>(p_sh[esel[i]]);
  }
  const float denom =
      static_cast<float>(sum > kMoeWeightFloor ? sum : kMoeWeightFloor);
  int* irow = ids + static_cast<std::size_t>(t) * n_used;
  float* wrow = weights + static_cast<std::size_t>(t) * n_used;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    irow[i] = esel[i];
    wrow[i] = p_sh[esel[i]] / denom;
  }
}

// One pick launch: the 8-slot kernel for n_used <= 8, the 16-slot one above.
void LaunchPick(std::uint32_t grid, const float* logits, const float* bias,
                std::uint32_t n_expert, std::uint32_t n_tokens,
                std::uint32_t n_used, int* ids, float* weights,
                hipStream_t stream) {
  if (n_used > 8U) {
    Lfm2MoePickKernel<16U><<<grid, kBlock, 0, stream>>>(
        logits, bias, n_expert, n_tokens, n_used, ids, weights);
  } else {
    Lfm2MoePickKernel<8U><<<grid, kBlock, 0, stream>>>(
        logits, bias, n_expert, n_tokens, n_used, ids, weights);
  }
}

}  // namespace

Lfm2LaunchStatus LaunchLfm2ShortConvDecode(const float* bcx, const float* conv_w,
                                           float* state, float* y,
                                           std::uint32_t hidden,
                                           std::uint32_t l_cache,
                                           hipStream_t stream) {
  const Lfm2LaunchStatus checked =
      CheckShortConv(bcx, conv_w, state, y, hidden, l_cache);
  if (!checked.ok) {
    return checked;
  }
  const std::uint32_t grid = (hidden + kBlock - 1U) / kBlock;
  Lfm2ShortConvDecodeKernel<<<grid, kBlock, 0, stream>>>(bcx, conv_w, state, y,
                                                         hidden, l_cache);
  return CheckLaunch("lfm2 shortconv decode launch failed");
}

Lfm2LaunchStatus LaunchLfm2ShortConvPrefill(const float* bcx, const float* conv_w,
                                           float* state, float* y,
                                           std::uint32_t hidden,
                                           std::uint32_t l_cache,
                                           std::uint32_t n_tokens,
                                           hipStream_t stream) {
  const Lfm2LaunchStatus checked =
      CheckShortConv(bcx, conv_w, state, y, hidden, l_cache);
  if (!checked.ok) {
    return checked;
  }
  const Lfm2LaunchStatus tok = CheckTokens(n_tokens);
  if (!tok.ok) {
    return tok;
  }
  const std::uint32_t grid = (hidden + kBlock - 1U) / kBlock;
  Lfm2ShortConvPrefillKernel<<<dim3(grid, n_tokens), kBlock, 0, stream>>>(
      bcx, conv_w, state, y, hidden, l_cache, n_tokens);
  const Lfm2LaunchStatus conv = CheckLaunch("lfm2 shortconv prefill launch failed");
  if (!conv.ok) {
    return conv;
  }
  Lfm2ShortConvStateKernel<<<grid, kBlock, 0, stream>>>(bcx, state, hidden,
                                                        l_cache, n_tokens);
  return CheckLaunch("lfm2 shortconv state launch failed");
}

Lfm2LaunchStatus LaunchLfm2ShortConvCheckpoint(
    const float* bcx, const float* state_in, float* state_out,
    std::uint32_t hidden, std::uint32_t l_cache, std::uint32_t n_tokens,
    hipStream_t stream) {
  if (bcx == nullptr || state_in == nullptr || state_out == nullptr) {
    return Bad("lfm2 shortconv checkpoint refused: null pointer");
  }
  if (hidden == 0 || hidden % 32U != 0) {
    return Bad("lfm2 shortconv checkpoint refused: hidden");
  }
  if (l_cache < 2U || l_cache > 8U) {
    return Bad("lfm2 shortconv checkpoint refused: l_cache");
  }
  const Lfm2LaunchStatus tok = CheckTokens(n_tokens);
  if (!tok.ok) {
    return tok;
  }
  const std::uint32_t grid = (hidden + kBlock - 1U) / kBlock;
  Lfm2ShortConvCheckpointKernel<<<grid, kBlock, 0, stream>>>(
      bcx, state_in, state_out, hidden, l_cache, n_tokens);
  return CheckLaunch("lfm2 shortconv checkpoint launch failed");
}

Lfm2LaunchStatus LaunchLfm2MoeRoute(const float* x, const float* gate_inp,
                                    const float* bias, std::uint32_t k,
                                    std::uint32_t n_expert, std::uint32_t n_used,
                                    float* logits, int* ids, float* weights,
                                    hipStream_t stream) {
  const Lfm2LaunchStatus checked =
      CheckRoute(x, gate_inp, bias, logits, ids, weights, k, n_expert, n_used);
  if (!checked.ok) {
    return checked;
  }
  const dim3 dot_grid(n_expert, 1U);
  Lfm2MoeDotKernel<<<dot_grid, kBlock, 0, stream>>>(x, gate_inp, k, n_expert, 1U,
                                                   logits);
  const Lfm2LaunchStatus dot = CheckLaunch("lfm2 moe route logits launch failed");
  if (!dot.ok) {
    return dot;
  }
  LaunchPick(1U, logits, bias, n_expert, 1U, n_used, ids, weights, stream);
  return CheckLaunch("lfm2 moe route pick launch failed");
}

Lfm2LaunchStatus LaunchLfm2MoeRouteF16(const float* x, const void* gate_inp_f16,
                                       const float* bias, std::uint32_t k,
                                       std::uint32_t n_expert,
                                       std::uint32_t n_used, float* logits,
                                       int* ids, float* weights,
                                       hipStream_t stream) {
  const Lfm2LaunchStatus checked = CheckRoute(
      x, static_cast<const float*>(gate_inp_f16), bias, logits, ids, weights, k,
      n_expert, n_used);
  if (!checked.ok) {
    return checked;
  }
  if (k % 8U != 0U) {
    return Bad("lfm2 moe route f16 refused: k % 8");
  }
  Lfm2MoeDotF16Kernel<<<n_expert, kBlock, 0, stream>>>(
      x, static_cast<const __half*>(gate_inp_f16), k, n_expert, logits);
  const Lfm2LaunchStatus dot =
      CheckLaunch("lfm2 moe route f16 logits launch failed");
  if (!dot.ok) {
    return dot;
  }
  LaunchPick(1U, logits, bias, n_expert, 1U, n_used, ids, weights, stream);
  return CheckLaunch("lfm2 moe route f16 pick launch failed");
}

Lfm2LaunchStatus LaunchF32ToF16Copy(const float* src, void* dst_f16,
                                    std::size_t n, hipStream_t stream) {
  if (src == nullptr || dst_f16 == nullptr || n == 0) {
    return Bad("f32->f16 copy refused: null pointer or empty");
  }
  const std::size_t blocks = (n + kBlock - 1U) / kBlock;
  if (blocks > 0x7FFFFFFFU) {
    return Bad("f32->f16 copy refused: too large");
  }
  F32ToF16CopyKernel<<<static_cast<std::uint32_t>(blocks), kBlock, 0, stream>>>(
      src, static_cast<__half*>(dst_f16), n);
  return CheckLaunch("f32->f16 copy launch failed");
}

Lfm2LaunchStatus LaunchLfm2MoeRouteBatch(
    const float* x, const float* gate_inp, const float* bias, std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_tokens, std::uint32_t n_used,
    float* logits, int* ids, float* weights, hipStream_t stream) {
  const Lfm2LaunchStatus checked =
      CheckRoute(x, gate_inp, bias, logits, ids, weights, k, n_expert, n_used);
  if (!checked.ok) {
    return checked;
  }
  const Lfm2LaunchStatus tok = CheckTokens(n_tokens);
  if (!tok.ok) {
    return tok;
  }
  Lfm2MoeDotRowsKernel<<<n_tokens, kBlock, k * sizeof(float), stream>>>(
      x, gate_inp, k, n_expert, n_tokens, logits);
  const Lfm2LaunchStatus dot = CheckLaunch("lfm2 moe route logits launch failed");
  if (!dot.ok) {
    return dot;
  }
  LaunchPick(n_tokens, logits, bias, n_expert, n_tokens, n_used, ids, weights,
             stream);
  return CheckLaunch("lfm2 moe route pick launch failed");
}

Lfm2LaunchStatus LaunchLfm2MoePickBatch(const float* logits, const float* bias,
                                        std::uint32_t n_expert,
                                        std::uint32_t n_tokens,
                                        std::uint32_t n_used, int* ids,
                                        float* weights, hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || weights == nullptr) {
    return Bad("lfm2 moe pick refused: null pointer");
  }
  if (n_expert == 0 || n_expert > 256U) {
    return Bad("lfm2 moe pick refused: n_expert");
  }
  if (n_used == 0 || n_used > 16U || n_used > n_expert) {
    return Bad("lfm2 moe pick refused: n_used");
  }
  const Lfm2LaunchStatus tok = CheckTokens(n_tokens);
  if (!tok.ok) {
    return tok;
  }
  LaunchPick(n_tokens, logits, bias, n_expert, n_tokens, n_used, ids, weights,
             stream);
  return CheckLaunch("lfm2 moe pick launch failed");
}

namespace {

// ResidualAddKernel (out = a + b) then RMSNormKernel<> (one 256-thread
// block, strided sum of squares, tree reduction, (x * inv_rms) * w), fused.
// Every value is formed by the same expression in the same order.
__device__ __forceinline__ void Lfm2AddRMSNormBody(float* __restrict__ hidden,
                                     const float* __restrict__ add,
                                     const float* __restrict__ weight,
                                     float* __restrict__ out,
                                     std::uint32_t dim, float eps) {
  __shared__ float s_sum[kBlock];
  const std::uint32_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float val = hidden[i] + add[i];
    hidden[i] = val;
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float w = weight != nullptr ? weight[i] : 1.0F;
    out[i] = (hidden[i] * inv_rms) * w;
  }
}

__global__ void Lfm2AddRMSNormKernel(float* __restrict__ hidden,
                                     const float* __restrict__ add,
                                     const float* __restrict__ weight,
                                     float* __restrict__ out,
                                     std::uint32_t dim, float eps) {
  Lfm2AddRMSNormBody(hidden, add, weight, out, dim, eps);
}

// Rows form: block r runs the one-row body on row r of hidden, add and out.
__global__ void Lfm2AddRMSNormRowsKernel(float* __restrict__ hidden,
                                     const float* __restrict__ add,
                                     const float* __restrict__ weight,
                                     float* __restrict__ out,
                                     std::uint32_t dim, float eps) {
  const std::size_t r = blockIdx.x;
  Lfm2AddRMSNormBody(hidden + r * dim, add + r * dim, weight, out + r * dim,
                     dim, eps);
}

}  // namespace

Lfm2LaunchStatus LaunchLfm2AddRMSNormRows(float* hidden, const float* add,
                                          const float* weight, float* out,
                                          std::uint32_t rows,
                                          std::uint32_t dim, float eps,
                                          hipStream_t stream) {
  if (hidden == nullptr || add == nullptr || out == nullptr) {
    return Bad("lfm2 add rmsnorm rows refused: null pointer");
  }
  if (dim == 0 || rows == 0) {
    return Bad("lfm2 add rmsnorm rows refused: shape");
  }
  Lfm2AddRMSNormRowsKernel<<<rows, kBlock, 0, stream>>>(hidden, add, weight,
                                                         out, dim, eps);
  return CheckLaunch("lfm2 add rmsnorm rows launch failed");
}

Lfm2LaunchStatus LaunchLfm2AddRMSNorm(float* hidden, const float* add,
                                      const float* weight, float* out,
                                      std::uint32_t dim, float eps,
                                      hipStream_t stream) {
  if (hidden == nullptr || add == nullptr || out == nullptr) {
    return Bad("lfm2 add rmsnorm refused: null pointer");
  }
  if (dim == 0) {
    return Bad("lfm2 add rmsnorm refused: dim");
  }
  Lfm2AddRMSNormKernel<<<1, kBlock, 0, stream>>>(hidden, add, weight, out, dim,
                                                 eps);
  return CheckLaunch("lfm2 add rmsnorm launch failed");
}

// SUPERROC_FLINT_FUSE_QUANT: the Lfm2AddRMSNormKernel body plus a Q8_1 of the
// result. The Q8_1 half is a verbatim copy of superroc_fp4_k_q8_1_quant's loop
// (superroc_fp4_gemv_q8.hip): one thread per 32-value block, serial over the 32
// values, signed-magnitude maximum (first strict greatest wins), d = max/127,
// id = d != 0 ? 1/d : 0, code = (int8_t) roundf(x * id). Reading `out` back after
// __syncthreads gives the same floats the standalone quant kernel would read, so
// the bytes match exactly.
__global__ void Lfm2AddRMSNormQ8Kernel(float* __restrict__ hidden,
                                      const float* __restrict__ add,
                                      const float* __restrict__ weight,
                                      float* __restrict__ out,
                                      std::int8_t* __restrict__ qs,
                                      float* __restrict__ ds,
                                      std::uint32_t dim, float eps) {
  __shared__ float s_sum[kBlock];
  const std::uint32_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float val = hidden[i] + add[i];
    hidden[i] = val;
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float w = weight != nullptr ? weight[i] : 1.0F;
    out[i] = (hidden[i] * inv_rms) * w;
  }
  __syncthreads();
  const std::uint32_t nb = dim / 32U;
  for (std::uint32_t b = tid; b < nb; b += blockDim.x) {
    const float* xb = out + static_cast<std::size_t>(b) * 32U;
    float amax = 0.0F;
    float max = 0.0F;
    for (std::uint32_t j = 0; j < 32U; ++j) {
      const float v = xb[j];
      const float a = fabsf(v);
      if (a > amax) {
        amax = a;
        max = v;
      }
    }
    const float d = max / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    ds[b] = d;
    std::int8_t* qb = qs + static_cast<std::size_t>(b) * 32U;
    for (std::uint32_t j = 0; j < 32U; ++j) {
      qb[j] = static_cast<std::int8_t>(roundf(xb[j] * id));
    }
  }
}

Lfm2LaunchStatus LaunchLfm2AddRMSNormQ8(float* hidden, const float* add,
                                        const float* weight, float* out,
                                        std::int8_t* qs, float* ds,
                                        std::uint32_t dim, float eps,
                                        hipStream_t stream) {
  if (hidden == nullptr || add == nullptr || out == nullptr || qs == nullptr ||
      ds == nullptr) {
    return Bad("lfm2 add rmsnorm q8 refused: null pointer");
  }
  if (dim == 0 || (dim % 32U) != 0) {
    return Bad("lfm2 add rmsnorm q8 refused: dim");
  }
  Lfm2AddRMSNormQ8Kernel<<<1, kBlock, 0, stream>>>(hidden, add, weight, out, qs,
                                                   ds, dim, eps);
  return CheckLaunch("lfm2 add rmsnorm q8 launch failed");
}

// SUPERROC_FLINT_FUSE_RESADD: the residual add of two expert outputs folded into
// the following residual add + RMSNorm. val = hidden + (add_a + add_b), exactly
// LaunchResidualAdd(add_a, add_b) then LaunchLfm2AddRMSNorm; the inner sum is
// rounded to float32 in a register before the outer add, same as the stored
// float the two-kernel path would reload.
__global__ void Lfm2Add2RMSNormKernel(float* __restrict__ hidden,
                                      const float* __restrict__ add_a,
                                      const float* __restrict__ add_b,
                                      const float* __restrict__ weight,
                                      float* __restrict__ out,
                                      std::uint32_t dim, float eps) {
  __shared__ float s_sum[kBlock];
  const std::uint32_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float val = hidden[i] + (add_a[i] + add_b[i]);
    hidden[i] = val;
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float w = weight != nullptr ? weight[i] : 1.0F;
    out[i] = (hidden[i] * inv_rms) * w;
  }
}

Lfm2LaunchStatus LaunchLfm2Add2RMSNorm(float* hidden, const float* add_a,
                                       const float* add_b, const float* weight,
                                       float* out, std::uint32_t dim, float eps,
                                       hipStream_t stream) {
  if (hidden == nullptr || add_a == nullptr || add_b == nullptr ||
      out == nullptr) {
    return Bad("lfm2 add2 rmsnorm refused: null pointer");
  }
  if (dim == 0) {
    return Bad("lfm2 add2 rmsnorm refused: dim");
  }
  Lfm2Add2RMSNormKernel<<<1, kBlock, 0, stream>>>(hidden, add_a, add_b, weight,
                                                  out, dim, eps);
  return CheckLaunch("lfm2 add2 rmsnorm launch failed");
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
