// raon1_kernels.hip — see raon1_kernels.hpp. Only the operators no shared
// module already owns; the KDA / MLA / GEMV / router / SiTU kernels are called
// from their own packages.

#include "src/models/raon1/raon1_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/core/hip_launch_check.hpp"
#include "src/models/qwen/hip/kernels/small_batch_gemm.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"

namespace superroc::models::raon1::gpu {
namespace {

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0F / (1.0F + expf(-x));
}

__device__ __forceinline__ float SoftplusF(float x) {
  return (x > 20.0F) ? x : log1pf(expf(x));
}

/// One block per token. The reference accumulates the stream sum of squares
/// in a double after rounding each product to float, so the partials are
/// doubles and each product is computed in float first.
__global__ void hc_pre_kernel(const float* __restrict__ flat,
                              const float* __restrict__ mixes_in,
                              const float* __restrict__ base,
                              const float* __restrict__ scale,
                              const float* __restrict__ helmert, int hc, int mix,
                              int n, float hc_eps, float hc_magnitude,
                              float* __restrict__ mixes,
                              float* __restrict__ pre, float* __restrict__ post,
                              float* __restrict__ comb) {
  __shared__ double s_sum[256];
  const int tid = threadIdx.x;
  const int token = blockIdx.x;
  // The graph has 4 streams (Config.hc_count); the fixed local tiles below
  // are sized for up to 16 and the engine validates the count at load.
  if (hc > 16) {
    return;
  }

  flat += static_cast<std::size_t>(token) * n;
  mixes_in += static_cast<std::size_t>(token) * mix;
  mixes += static_cast<std::size_t>(token) * mix;
  pre += static_cast<std::size_t>(token) * hc;
  post += static_cast<std::size_t>(token) * hc;
  comb += static_cast<std::size_t>(token) * hc * hc;

  double part = 0.0;
  for (int i = tid; i < n; i += (int)blockDim.x) {
    const float v = flat[i];
    part += static_cast<double>(v * v);
  }
  s_sum[tid] = part;
  __syncthreads();
  for (int off = (int)blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) {
      s_sum[tid] += s_sum[tid + off];
    }
    __syncthreads();
  }

  if (tid != 0) {
    return;
  }

  const float mean = static_cast<float>(s_sum[0] / static_cast<double>(n));
  const float rms = sqrtf(mean + hc_eps);

  const float s_pre = scale[0];
  const float s_post = scale[1];
  const float s_z = scale[2];
  const float s_eta = scale[3];
  const int nm = hc - 1;

  for (int r = 0; r < mix; ++r) {
    mixes[r] = mixes_in[r] / rms;
  }
  for (int i = 0; i < hc; ++i) {
    pre[i] = SigmoidF(mixes[i] * s_pre + base[i]);
    post[i] = hc_magnitude * SigmoidF(mixes[hc + i] * s_post + base[hc + i]);
  }

  // e = H z H^T, both products in the reference's order: float product,
  // double accumulation, float result.
  float z[16 * 16];
  float e1[16 * 16];
  float e[16 * 16];
  for (int j = 0; j < nm; ++j) {
    for (int k = 0; k < nm; ++k) {
      const int idx = 2 * hc + j * nm + k;
      z[j * nm + k] = mixes[idx] * s_z + base[idx];
    }
  }
  for (int a = 0; a < hc; ++a) {
    for (int k = 0; k < nm; ++k) {
      double s = 0.0;
      for (int j = 0; j < nm; ++j) {
        s += static_cast<double>(helmert[a * nm + j] * z[j * nm + k]);
      }
      e1[a * nm + k] = static_cast<float>(s);
    }
  }
  for (int a = 0; a < hc; ++a) {
    for (int b = 0; b < hc; ++b) {
      double s = 0.0;
      for (int k = 0; k < nm; ++k) {
        s += static_cast<double>(e1[a * nm + k] * helmert[b * nm + k]);
      }
      e[a * hc + b] = static_cast<float>(s);
    }
  }

  const float f_hc = static_cast<float>(hc);
  float ratio_max = -INFINITY;
  for (int a = 0; a < hc; ++a) {
    for (int b = 0; b < hc; ++b) {
      const float chart = ((a == b) ? 0.5F : 0.0F) + 0.5F / f_hc;
      ratio_max = fmaxf(ratio_max, -(e[a * hc + b] / chart));
    }
  }
  const float rho = fmaxf(ratio_max, 0.0F) + 1.0F;
  const float gamma = SigmoidF(s_eta);
  for (int a = 0; a < hc; ++a) {
    for (int b = 0; b < hc; ++b) {
      const float identity = (a == b) ? 1.0F : 0.0F;
      const float chart = ((a == b) ? 0.5F : 0.0F) + 0.5F / f_hc;
      const float phi = e[a * hc + b] / rho + chart;
      comb[a * hc + b] = (phi - identity) * gamma + identity;
    }
  }
}

/// blockIdx.y is the token.
__global__ void mix_streams_kernel(const float* __restrict__ streams,
                                   const float* __restrict__ pre,
                                   float* __restrict__ cur, int hc, int H) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) {
    return;
  }
  streams += static_cast<std::size_t>(blockIdx.y) * hc * H;
  pre += static_cast<std::size_t>(blockIdx.y) * hc;
  cur += static_cast<std::size_t>(blockIdx.y) * H;
  float sum = streams[d] * pre[0];
  for (int s = 1; s < hc; ++s) {
    sum = sum + streams[s * H + d] * pre[s];
  }
  cur[d] = sum;
}

/// One block row per token; the block covers the whole stream plane.
__global__ void hc_post_kernel(const float* __restrict__ streams,
                               const float* __restrict__ comb,
                               const float* __restrict__ post,
                               const float* __restrict__ branch,
                               float* __restrict__ out, int hc, int H) {
  const int total = hc * H;
  streams += static_cast<std::size_t>(blockIdx.y) * total;
  comb += static_cast<std::size_t>(blockIdx.y) * hc * hc;
  post += static_cast<std::size_t>(blockIdx.y) * hc;
  branch += static_cast<std::size_t>(blockIdx.y) * H;
  out += static_cast<std::size_t>(blockIdx.y) * total;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += blockDim.x * gridDim.x) {
    const int dst = idx / H;
    const int d = idx - dst * H;
    const float* row = comb + dst * hc;
    float sum = streams[d] * row[0];
    for (int src = 1; src < hc; ++src) {
      sum = sum + streams[src * H + d] * row[src];
    }
    out[idx] = sum + branch[d] * post[dst];
  }
}

/// blockIdx.y is the token (one for the decode step).
__global__ void stream_mean_kernel(const float* __restrict__ streams,
                                   float* __restrict__ out, int hc, int H) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) {
    return;
  }
  streams += static_cast<std::size_t>(blockIdx.y) * hc * H;
  out += static_cast<std::size_t>(blockIdx.y) * H;
  float sum = streams[d];
  for (int s = 1; s < hc; ++s) {
    sum = sum + streams[s * H + d];
  }
  out[d] = sum * (1.0F / static_cast<float>(hc));
}

/// One block row per token.
__global__ void repeat_streams_kernel(const float* __restrict__ emb,
                                      float* __restrict__ streams, int hc,
                                      int H) {
  const int total = hc * H;
  emb += static_cast<std::size_t>(blockIdx.y) * H;
  streams += static_cast<std::size_t>(blockIdx.y) * total;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += blockDim.x * gridDim.x) {
    streams[idx] = emb[idx % H];
  }
}

/// One block per token: the per-head factors first (a barrier), then the
/// channel scale.
__global__ void d5_kernel(float* __restrict__ v, const float* __restrict__ beta,
                          const float* __restrict__ delta, int heads, int hd,
                          int inner) {
  __shared__ float vfac[64];
  const int tid = threadIdx.x;
  const int token = blockIdx.x;
  if (heads > 64) {
    return;
  }
  v += static_cast<std::size_t>(token) * inner;
  beta += static_cast<std::size_t>(token) * heads;
  delta += static_cast<std::size_t>(token) * heads;
  for (int h = tid; h < heads; h += (int)blockDim.x) {
    const float b = beta[h];
    const float erase = SoftplusF(-b);
    const float write = SoftplusF(-(b + delta[h]));
    vfac[h] = expf(erase - write);
  }
  __syncthreads();
  for (int c = tid; c < inner; c += (int)blockDim.x) {
    v[c] *= vfac[c / hd];
  }
}

/// block_q8_0 on the device: a half scale and 32 int8 values.
struct Q8Block {
  std::uint16_t d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34, "block_q8_0 must be 34 bytes");

__device__ __forceinline__ float HalfToFloat(std::uint16_t bits) {
  __half value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return __half2float(value);
}

/// One warp per output row, gate and up together: the two dots share the
/// activation row, which is why they are one launch. The expert's rows sit
/// in one [expert][2 * n_ff][K] stack.
__global__ void gateup_kernel(const Q8Block* __restrict__ gate_up_w,
                              const float* __restrict__ x,
                              const int* __restrict__ ids,
                              float* __restrict__ out, int n_slots, int n_ff,
                              int K) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
  const std::uint32_t total = static_cast<std::uint32_t>(n_slots * n_ff);
  if (warp >= total) {
    return;
  }
  const std::uint32_t s = warp / static_cast<std::uint32_t>(n_ff);
  const std::uint32_t m = warp % static_cast<std::uint32_t>(n_ff);
  const std::uint32_t expert = static_cast<std::uint32_t>(ids[s]);
  const std::uint32_t blocks = static_cast<std::uint32_t>(K) / 32U;
  const std::size_t gate_row =
      static_cast<std::size_t>(expert) * (2 * n_ff) + m;
  const std::size_t up_row = gate_row + n_ff;
  const Q8Block* wg = gate_up_w + gate_row * blocks;
  const Q8Block* wu = gate_up_w + up_row * blocks;

  float ag = 0.0F;
  float au = 0.0F;
  for (std::uint32_t b = lane; b < blocks; b += 32U) {
    const float* xb = x + static_cast<std::size_t>(b) * 32U;
    const Q8Block bg = wg[b];
    const Q8Block bu = wu[b];
    float sg = 0.0F;
    float su = 0.0F;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float xv = xb[j];
      sg += static_cast<float>(bg.qs[j]) * xv;
      su += static_cast<float>(bu.qs[j]) * xv;
    }
    ag += HalfToFloat(bg.d) * sg;
    au += HalfToFloat(bu.d) * su;
  }
  for (int off = 16; off > 0; off >>= 1) {
    ag += __shfl_xor(ag, off);
    au += __shfl_xor(au, off);
  }
  if (lane == 0) {
    const std::size_t base = static_cast<std::size_t>(s) * (2 * n_ff);
    out[base + m] = ag;
    out[base + n_ff + m] = au;
  }
}

// ---------------------------------------------------------------------------
// The Q4_K_M artifact. The K-quant decoders are the qwen package's; only
// the Q5_0 block decode is written here.
// ---------------------------------------------------------------------------
namespace qh = ::superroc::hip;

/// One block per token; a thread decodes one 16-value sub-block of the row.
__global__ void embedding_row_q4k_kernel(const std::uint8_t* __restrict__ table,
                                         int n_embd,
                                         const int* __restrict__ ids,
                                         float* __restrict__ out,
                                         int n_tokens) {
  const int t = blockIdx.x;
  if (t >= n_tokens) {
    return;
  }
  constexpr core::GgmlType kType = core::GgmlType::kQ4_K;
  const std::uint8_t* row =
      table + static_cast<std::size_t>(ids[t]) * qh::QuantRowBytes(kType, n_embd);
  float* orow = out + static_cast<std::size_t>(t) * n_embd;
  const int subs = n_embd / 16;
  for (int sb = threadIdx.x; sb < subs; sb += blockDim.x) {
    qh::QuantSub16 sub;
    qh::DecodeQuantSub16(kType, row, sb, sub);
    for (int j = 0; j < 16; ++j) {
      orow[sb * 16 + j] =
          (sub.scale * static_cast<float>(sub.q[j])) - sub.offset;
    }
  }
}

/// One warp per (slot, row): the expert's row dot through the qwen decoder,
/// on the [expert][2 * n_ff][K] stack.
template <core::GgmlType kType>
__global__ void gateup_experts_qk_kernel(const void* __restrict__ gate_up_w,
                                         const float* __restrict__ x,
                                         const int* __restrict__ ids,
                                         float* __restrict__ out, int n_slots,
                                         int n_ff, int K) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
  const std::uint32_t total = static_cast<std::uint32_t>(n_slots * n_ff);
  if (warp >= total) {
    return;
  }
  const std::uint32_t s = warp / static_cast<std::uint32_t>(n_ff);
  const std::uint32_t m = warp % static_cast<std::uint32_t>(n_ff);
  const std::size_t gate_row =
      static_cast<std::size_t>(ids[s]) * static_cast<std::size_t>(2 * n_ff) + m;
  // Lane 0 of the warp holds the whole row dot.
  const float ag = qh::QuantWarpBlockDot<float>(kType, gate_up_w, gate_row, x,
                                                static_cast<std::size_t>(K), lane, 0, 1);
  const float au = qh::QuantWarpBlockDot<float>(kType, gate_up_w,
                                                gate_row + n_ff, x,
                                                static_cast<std::size_t>(K), lane, 0, 1);
  if (lane == 0) {
    const std::size_t base = static_cast<std::size_t>(s) * (2 * n_ff);
    out[base + m] = ag;
    out[base + n_ff + m] = au;
  }
}

/// block_q5_0 on the device: a half scale, the 32 high bits, 16 low nibbles.
struct Q5_0Block {
  std::uint8_t d[2];
  std::uint8_t qh[4];
  std::uint8_t qs[16];
};
static_assert(sizeof(Q5_0Block) == 22, "block_q5_0 must be 22 bytes");

/// One block_q5_0 decoded in the kernels' element order: qv[j] = (lo | hi) - 16
/// of element j (low nibble j paired with high nibble j), the block scale d
/// returned; the value is d * qv[j].
__device__ __forceinline__ float DecodeQ5_0(const Q5_0Block& blk, float* qv) {
  const std::uint16_t h =
      static_cast<std::uint16_t>(blk.d[0]) | (static_cast<std::uint16_t>(blk.d[1]) << 8);
  const float d = HalfToFloat(h);
  std::uint32_t qh_bits = 0;
  __builtin_memcpy(&qh_bits, blk.qh, 4);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int hi0 = static_cast<int>((qh_bits >> j) & 1U) << 4;
    const int hi1 = static_cast<int>((qh_bits >> (j + 16)) & 1U) << 4;
    const int lo0 = blk.qs[j] & 0x0FU;
    const int lo1 = blk.qs[j] >> 4;
    qv[j] = static_cast<float>((lo0 | hi0) - 16);
    qv[16 + j] = static_cast<float>((lo1 | hi1) - 16);
  }
  return d;
}

/// One warp per output row, one 32-block per lane, as gateup_kernel.
__global__ void down_experts_q5_0_kernel(const std::uint8_t* __restrict__ down_w,
                                         const float* __restrict__ x,
                                         const int* __restrict__ ids,
                                         float* __restrict__ out, int n_slots,
                                         int n_out, int K) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
  const std::uint32_t total = static_cast<std::uint32_t>(n_slots * n_out);
  if (warp >= total) {
    return;
  }
  const std::uint32_t s = warp / static_cast<std::uint32_t>(n_out);
  const std::uint32_t m = warp % static_cast<std::uint32_t>(n_out);
  const std::uint32_t blocks = static_cast<std::uint32_t>(K) / 32U;
  const std::size_t row =
      static_cast<std::size_t>(ids[s]) * static_cast<std::size_t>(n_out) + m;
  const Q5_0Block* w = reinterpret_cast<const Q5_0Block*>(down_w) + row * blocks;
  const float* xr = x + static_cast<std::size_t>(s) * K;

  float acc = 0.0F;
  for (std::uint32_t b = lane; b < blocks; b += 32U) {
    const Q5_0Block blk = w[b];
    float qv[32];
    const float d = DecodeQ5_0(blk, qv);
    const float* xb = xr + static_cast<std::size_t>(b) * 32U;
    float dot = 0.0F;
    // Element j then its high-nibble partner: the written add order.
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      dot += qv[j] * xb[j];
      dot += qv[16 + j] * xb[16 + j];
    }
    acc += d * dot;
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off);
  }
  if (lane == 0) {
    out[static_cast<std::size_t>(s) * n_out + m] = acc;
  }
}

// ---------------------------------------------------------------------------
// The prompt pass.
// ---------------------------------------------------------------------------

/// 64 tokens x 32 rows per block, a 32-wide K stage. Thread (ty, tx): row tx,
/// tokens ty, ty + 8, ..., ty + 56; each output accumulates in k order.
constexpr int kF32TileTokens = 64;
constexpr int kF32TileRows = 32;
constexpr int kF32TileK = 32;
/// The pipelined mix kernel's K-stage width (four of the stages above) and
/// its token tile (16 fits x and w in 24 KB of LDS; 32 is exactly 32 KB).
constexpr int kF32StageK = 128;
constexpr int kF32S128Tile = 32;

__global__ void f32_gemm_kernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                float* __restrict__ y, int batch, int M, int K) {
  __shared__ float sx[kF32TileK][kF32TileTokens];
  __shared__ float sw[kF32TileRows][kF32TileK];
  constexpr int kPerThread = kF32TileTokens * kF32TileK / 256;  // 8
  constexpr int kWPerThread = kF32TileRows * kF32TileK / 256;   // 4
  const int t0 = blockIdx.x * kF32TileTokens;
  const int r0 = blockIdx.y * kF32TileRows;
  const int tid = threadIdx.x;
  const int tx = tid & 31;
  const int ty = tid >> 5;
  float acc[kF32TileTokens / 8];
#pragma unroll
  for (int j = 0; j < kF32TileTokens / 8; ++j) {
    acc[j] = 0.0F;
  }
  for (int k0 = 0; k0 < K; k0 += kF32TileK) {
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int idx = tid + i * 256;
      const int kk = idx / kF32TileTokens;
      const int t = idx - kk * kF32TileTokens;
      const int tok = t0 + t;
      sx[kk][t] = (tok < batch) ? x[static_cast<std::size_t>(tok) * K + k0 + kk]
                                : 0.0F;
    }
#pragma unroll
    for (int i = 0; i < kWPerThread; ++i) {
      const int idx = tid + i * 256;
      const int r = idx / kF32TileK;
      const int kk = idx - r * kF32TileK;
      const int row = r0 + r;
      sw[r][kk] = (row < M) ? w[static_cast<std::size_t>(row) * K + k0 + kk] : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kF32TileK; ++kk) {
      const float wv = sw[tx][kk];
#pragma unroll
      for (int j = 0; j < kF32TileTokens / 8; ++j) {
        acc[j] += sx[kk][ty * (kF32TileTokens / 8) + j] * wv;
      }
    }
    __syncthreads();
  }
  const int row = r0 + tx;
  if (row >= M) {
    return;
  }
#pragma unroll
  for (int j = 0; j < kF32TileTokens / 8; ++j) {
    const int tok = t0 + ty * (kF32TileTokens / 8) + j;
    if (tok < batch) {
      y[static_cast<std::size_t>(tok) * M + row] = acc[j];
    }
  }
}

/// One block. The counts in shared memory, a single-thread prefix, then a
/// single-thread placement in original slot order (deterministic).
__global__ void moe_group_kernel(const int* __restrict__ ids, int n_tokens,
                                 int n_used, int n_expert, int* __restrict__ offsets,
                                 int* __restrict__ slot_pos,
                                 int* __restrict__ slot_tok) {
  __shared__ int s_counts[256];
  __shared__ int s_cursor[256];
  const int tid = threadIdx.x;
  const int total = n_tokens * n_used;
  if (n_expert > 256) {
    return;
  }
  for (int e = tid; e < n_expert; e += (int)blockDim.x) {
    s_counts[e] = 0;
  }
  __syncthreads();
  for (int s = tid; s < total; s += (int)blockDim.x) {
    atomicAdd(&s_counts[ids[s]], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
    for (int e = 0; e < n_expert; ++e) {
      offsets[e] = sum;
      s_cursor[e] = sum;
      sum += s_counts[e];
    }
    offsets[n_expert] = sum;
    for (int s = 0; s < total; ++s) {
      const int e = ids[s];
      const int p = s_cursor[e]++;
      slot_pos[s] = p;
      slot_tok[p] = s / n_used;
    }
  }
}

__global__ void gather_rows_kernel(const float* __restrict__ src, int row,
                                   const int* __restrict__ slot_tok, int n_rows,
                                   float* __restrict__ dst) {
  const int total = n_rows * row;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += blockDim.x * gridDim.x) {
    const int j = idx / row;
    const int i = idx - j * row;
    dst[idx] = src[static_cast<std::size_t>(slot_tok[j]) * row + i];
  }
}

/// Slots per weight read in the grouped Q5_0 kernel.
constexpr int kQ5GroupSlots = 16;

/// One warp per (output row, slot tile): every lane decodes its blocks of the
/// weight row once, then runs the decode kernel's block dot for each slot of
/// the tile with the same accumulation order.
__global__ void down_experts_q5_0_grouped_kernel(
    const std::uint8_t* __restrict__ down_w, const float* __restrict__ x,
    int n_slots, int n_out, int K, float* __restrict__ out) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
  const int tiles = (n_slots + kQ5GroupSlots - 1) / kQ5GroupSlots;
  const int total = n_out * tiles;
  if (static_cast<int>(warp) >= total) {
    return;
  }
  const int m = static_cast<int>(warp) / tiles;
  const int t0 = (static_cast<int>(warp) - m * tiles) * kQ5GroupSlots;
  const int nt = n_slots - t0 < kQ5GroupSlots ? n_slots - t0 : kQ5GroupSlots;
  const std::uint32_t blocks = static_cast<std::uint32_t>(K) / 32U;
  const Q5_0Block* w =
      reinterpret_cast<const Q5_0Block*>(down_w) + static_cast<std::size_t>(m) * blocks;

  float acc[kQ5GroupSlots];
#pragma unroll
  for (int t = 0; t < kQ5GroupSlots; ++t) {
    acc[t] = 0.0F;
  }
  for (std::uint32_t b = lane; b < blocks; b += 32U) {
    const Q5_0Block blk = w[b];
    float qv[32];
    const float d = DecodeQ5_0(blk, qv);
#pragma unroll
    for (int t = 0; t < kQ5GroupSlots; ++t) {
      if (t < nt) {
        const float* xb = x + static_cast<std::size_t>(t0 + t) * K +
                          static_cast<std::size_t>(b) * 32U;
        float dot = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          dot += qv[j] * xb[j];
          dot += qv[16 + j] * xb[16 + j];
        }
        acc[t] += d * dot;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kQ5GroupSlots; ++t) {
    for (int off = 16; off > 0; off >>= 1) {
      acc[t] += __shfl_xor(acc[t], off);
    }
    if (lane == 0 && t < nt) {
      out[static_cast<std::size_t>(t0 + t) * n_out + m] = acc[t];
    }
  }
}

__global__ void moe_sum_batch_kernel(const float* __restrict__ down,
                                     const int* __restrict__ slot_pos,
                                     const float* __restrict__ weights,
                                     float* __restrict__ y, int n_used, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const int t = blockIdx.y;
  const float* w = weights + static_cast<std::size_t>(t) * n_used;
  const int* sp = slot_pos + static_cast<std::size_t>(t) * n_used;
  float acc = 0.0F;
  for (int s = 0; s < n_used; ++s) {
    acc += w[s] * down[static_cast<std::size_t>(sp[s]) * n + i];
  }
  y[static_cast<std::size_t>(t) * n + i] = acc;
}

}  // namespace

void hc_pre(const float* flat, const float* mixes_in, const float* base,
            const float* scale, const float* helmert, int hc, int mix, int n,
            float hc_eps, float hc_magnitude, float* mixes, float* pre,
            float* post, float* comb, int n_tokens, hipStream_t stream) {
  hc_pre_kernel<<<n_tokens > 0 ? n_tokens : 1, 256, 0, stream>>>(
      flat, mixes_in, base, scale, helmert, hc, mix, n, hc_eps, hc_magnitude,
      mixes, pre, post, comb);
  SUPERROC_CHECK_LAUNCH("raon1 hc_pre_kernel");
}

void mix_streams(const float* streams, const float* pre, float* cur, int hc,
                 int H, int n_tokens, hipStream_t stream) {
  const dim3 grid((H + 255) / 256, n_tokens > 0 ? n_tokens : 1, 1);
  mix_streams_kernel<<<grid, 256, 0, stream>>>(streams, pre, cur, hc, H);
  SUPERROC_CHECK_LAUNCH("raon1 mix_streams_kernel");
}

void hc_post(const float* streams, const float* comb, const float* post,
             const float* branch, float* out, int hc, int H, int n_tokens,
             hipStream_t stream) {
  const int total = hc * H;
  const dim3 grid((total + 255) / 256, n_tokens > 0 ? n_tokens : 1, 1);
  hc_post_kernel<<<grid, 256, 0, stream>>>(streams, comb, post, branch, out, hc,
                                           H);
  SUPERROC_CHECK_LAUNCH("raon1 hc_post_kernel");
}

void stream_mean(const float* streams, float* out, int hc, int H,
                 int n_tokens, hipStream_t stream) {
  const dim3 grid((H + 255) / 256, n_tokens > 0 ? n_tokens : 1, 1);
  stream_mean_kernel<<<grid, 256, 0, stream>>>(streams, out, hc, H);
  SUPERROC_CHECK_LAUNCH("raon1 stream_mean_kernel");
}

void repeat_streams(const float* emb, float* streams, int hc, int H,
                    int n_tokens, hipStream_t stream) {
  const int total = hc * H;
  const dim3 grid((total + 255) / 256, n_tokens > 0 ? n_tokens : 1, 1);
  repeat_streams_kernel<<<grid, 256, 0, stream>>>(emb, streams, hc, H);
  SUPERROC_CHECK_LAUNCH("raon1 repeat_streams_kernel");
}

void d5_vfac_apply(float* v, const float* beta, const float* delta, int heads,
                   int hd, int inner, int n_tokens, hipStream_t stream) {
  d5_kernel<<<n_tokens > 0 ? n_tokens : 1, 256, 0, stream>>>(v, beta, delta,
                                                             heads, hd, inner);
  SUPERROC_CHECK_LAUNCH("raon1 d5_kernel");
}

void gateup_experts_q8(const void* gate_up_w, const float* x, const int* ids,
                       float* out, int n_slots, int n_ff, int K,
                       hipStream_t stream) {
  constexpr std::uint32_t kWarpsPerBlock = 8;
  const std::uint32_t total = static_cast<std::uint32_t>(n_slots * n_ff);
  const std::uint32_t blocks = (total + kWarpsPerBlock - 1) / kWarpsPerBlock;
  gateup_kernel<<<blocks, kWarpsPerBlock * 32U, 0, stream>>>(
      static_cast<const Q8Block*>(gate_up_w), x, ids, out, n_slots, n_ff, K);
  SUPERROC_CHECK_LAUNCH("raon1 gateup_kernel");
}

void embedding_row_q4k(const void* table, int n_embd, const int* ids,
                       int n_tokens, float* out, hipStream_t stream) {
  embedding_row_q4k_kernel<<<n_tokens > 0 ? n_tokens : 1, 256, 0, stream>>>(
      static_cast<const std::uint8_t*>(table), n_embd, ids, out, n_tokens);
  SUPERROC_CHECK_LAUNCH("raon1 embedding_row_q4k_kernel");
}

void gateup_experts_q4k(const void* gate_up_w, const float* x, const int* ids,
                        float* out, int n_slots, int n_ff, int K,
                        hipStream_t stream) {
  constexpr std::uint32_t kWarpsPerBlock = 8;
  const std::uint32_t total = static_cast<std::uint32_t>(n_slots * n_ff);
  const std::uint32_t blocks = (total + kWarpsPerBlock - 1) / kWarpsPerBlock;
  gateup_experts_qk_kernel<core::GgmlType::kQ4_K>
      <<<blocks, kWarpsPerBlock * 32U, 0, stream>>>(gate_up_w, x, ids, out,
                                                    n_slots, n_ff, K);
  SUPERROC_CHECK_LAUNCH("raon1 gateup_experts_qk_kernel");
}

void down_experts_q5_0(const void* down_w, const float* x, const int* ids,
                       float* out, int n_slots, int n_out, int K,
                       hipStream_t stream) {
  constexpr std::uint32_t kWarpsPerBlock = 8;
  const std::uint32_t total = static_cast<std::uint32_t>(n_slots * n_out);
  const std::uint32_t blocks = (total + kWarpsPerBlock - 1) / kWarpsPerBlock;
  down_experts_q5_0_kernel<<<blocks, kWarpsPerBlock * 32U, 0, stream>>>(
      static_cast<const std::uint8_t*>(down_w), x, ids, out, n_slots, n_out, K);
  SUPERROC_CHECK_LAUNCH("raon1 down_experts_q5_0_kernel");
}

void f32_gemm(const float* x, const float* w, float* y, int batch, int M, int K,
              hipStream_t stream) {
  if (batch <= 0 || M <= 0 || K <= 0) {
    return;
  }
  // Narrow mixes (one row block) take the pipelined 128-wide stage kernel,
  // byte-identical to the wide tile below; wider shapes keep it.
  if (M <= kF32TileRows && (K % kF32StageK) == 0) {
    f32_gemm_s128(x, w, y, batch, M, K, kF32S128Tile, stream);
    return;
  }
  if (M <= kF32TileRows) {
    f32_gemm_tile(x, w, y, batch, M, K, 32, stream);
    return;
  }
  const dim3 grid((batch + kF32TileTokens - 1) / kF32TileTokens,
                  (M + kF32TileRows - 1) / kF32TileRows, 1);
  f32_gemm_kernel<<<grid, 256, 0, stream>>>(x, w, y, batch, M, K);
  SUPERROC_CHECK_LAUNCH("raon1 f32_gemm_kernel");
}

template <int kTileTokens>
__global__ void f32_gemm_tiled_kernel(const float* __restrict__ x,
                                      const float* __restrict__ w,
                                      float* __restrict__ y, int batch, int M,
                                      int K) {
  __shared__ float sx[kF32TileK][kTileTokens];
  __shared__ float sw[kF32TileRows][kF32TileK];
  constexpr int kPerThread = kTileTokens * kF32TileK / 256;
  constexpr int kWPerThread = kF32TileRows * kF32TileK / 256;
  constexpr int kOutPerThread = kTileTokens / 8;
  const int t0 = blockIdx.x * kTileTokens;
  const int r0 = blockIdx.y * kF32TileRows;
  const int tid = threadIdx.x;
  const int tx = tid & 31;
  const int ty = tid >> 5;
  float acc[kOutPerThread];
#pragma unroll
  for (int j = 0; j < kOutPerThread; ++j) {
    acc[j] = 0.0F;
  }
  for (int k0 = 0; k0 < K; k0 += kF32TileK) {
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int idx = tid + i * 256;
      const int kk = idx / kTileTokens;
      const int t = idx - kk * kTileTokens;
      const int tok = t0 + t;
      sx[kk][t] = (tok < batch) ? x[static_cast<std::size_t>(tok) * K + k0 + kk]
                                : 0.0F;
    }
#pragma unroll
    for (int i = 0; i < kWPerThread; ++i) {
      const int idx = tid + i * 256;
      const int r = idx / kF32TileK;
      const int kk = idx - r * kF32TileK;
      const int row = r0 + r;
      sw[r][kk] = (row < M) ? w[static_cast<std::size_t>(row) * K + k0 + kk] : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kF32TileK; ++kk) {
      const float wv = sw[tx][kk];
#pragma unroll
      for (int j = 0; j < kOutPerThread; ++j) {
        acc[j] += sx[kk][ty * kOutPerThread + j] * wv;
      }
    }
    __syncthreads();
  }
  const int row = r0 + tx;
  if (row >= M) {
    return;
  }
#pragma unroll
  for (int j = 0; j < kOutPerThread; ++j) {
    const int tok = t0 + ty * kOutPerThread + j;
    if (tok < batch) {
      y[static_cast<std::size_t>(tok) * M + row] = acc[j];
    }
  }
}

bool f32_gemm_tile(const float* x, const float* w, float* y, int batch, int M,
                   int K, int tile_tokens, hipStream_t stream) {
  if (batch <= 0 || M <= 0 || K <= 0) {
    return false;
  }
  if (tile_tokens == 64) {
    f32_gemm(x, w, y, batch, M, K, stream);
    return true;
  }
  dim3 grid(0, 0, 1);
  const unsigned int row_blocks =
      (static_cast<unsigned int>(M) + kF32TileRows - 1) / kF32TileRows;
  if (tile_tokens == 32) {
    grid = dim3((static_cast<unsigned int>(batch) + 31u) / 32u, row_blocks, 1);
    f32_gemm_tiled_kernel<32>
        <<<grid, 256, 0, stream>>>(x, w, y, batch, M, K);
  } else if (tile_tokens == 16) {
    grid = dim3((static_cast<unsigned int>(batch) + 15u) / 16u, row_blocks, 1);
    f32_gemm_tiled_kernel<16>
        <<<grid, 256, 0, stream>>>(x, w, y, batch, M, K);
  } else if (tile_tokens == 8) {
    grid = dim3((static_cast<unsigned int>(batch) + 7u) / 8u, row_blocks, 1);
    f32_gemm_tiled_kernel<8>
        <<<grid, 256, 0, stream>>>(x, w, y, batch, M, K);
  } else {
    return false;
  }
  SUPERROC_CHECK_LAUNCH("raon1 f32_gemm_tiled_kernel");
  return true;
}

/// The pipelined mix kernel: 128 columns per K stage with a tile of 16 or 32
/// tokens, the next stage's global loads issued into registers before the
/// dots of the current one. The per-output accumulation order is the wide
/// tile's (k ascending), so the bytes are identical to it.
template <int kTileTokens>
__global__ void f32_gemm_s128_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     float* __restrict__ y, int batch, int M,
                                     int K) {
  __shared__ float sx[kF32StageK][kTileTokens];
  __shared__ float sw[kF32TileRows][kF32StageK];
  constexpr int kOutPerThread = kTileTokens / 8;
  constexpr int kXPerThread = kF32StageK * kTileTokens / 256;
  constexpr int kWPerThread = kF32TileRows * kF32StageK / 256;
  const int t0 = blockIdx.x * kTileTokens;
  const int r0 = blockIdx.y * kF32TileRows;
  const int tid = threadIdx.x;
  const int tx = tid & 31;
  const int ty = tid >> 5;
  float acc[kOutPerThread];
#pragma unroll
  for (int j = 0; j < kOutPerThread; ++j) {
    acc[j] = 0.0F;
  }
  float rx[kXPerThread];
  float rw[kWPerThread];
  // Prologue: the first K stage into registers.
#pragma unroll
  for (int i = 0; i < kXPerThread; ++i) {
    const int idx = tid + i * 256;
    const int kk = idx / kTileTokens;
    const int t = idx - kk * kTileTokens;
    const int tok = t0 + t;
    rx[i] = (tok < batch) ? x[static_cast<std::size_t>(tok) * K + kk] : 0.0F;
  }
#pragma unroll
  for (int i = 0; i < kWPerThread; ++i) {
    const int idx = tid + i * 256;
    const int r = idx / kF32StageK;
    const int kk = idx - r * kF32StageK;
    const int row = r0 + r;
    rw[i] = (row < M) ? w[static_cast<std::size_t>(row) * K + kk] : 0.0F;
  }
  for (int k0 = 0; k0 < K; k0 += kF32StageK) {
    // Publish the staged loads.
#pragma unroll
    for (int i = 0; i < kXPerThread; ++i) {
      const int idx = tid + i * 256;
      sx[idx / kTileTokens][idx - (idx / kTileTokens) * kTileTokens] = rx[i];
    }
#pragma unroll
    for (int i = 0; i < kWPerThread; ++i) {
      const int idx = tid + i * 256;
      sw[idx / kF32StageK][idx - (idx / kF32StageK) * kF32StageK] = rw[i];
    }
    __syncthreads();
    // The next stage's loads into registers before the current dots.
    const int nk0 = k0 + kF32StageK;
    if (nk0 < K) {
#pragma unroll
      for (int i = 0; i < kXPerThread; ++i) {
        const int idx = tid + i * 256;
        const int kk = idx / kTileTokens;
        const int t = idx - kk * kTileTokens;
        const int tok = t0 + t;
        rx[i] = (tok < batch)
                    ? x[static_cast<std::size_t>(tok) * K + nk0 + kk]
                    : 0.0F;
      }
#pragma unroll
      for (int i = 0; i < kWPerThread; ++i) {
        const int idx = tid + i * 256;
        const int r = idx / kF32StageK;
        const int kk = idx - r * kF32StageK;
        const int row = r0 + r;
        rw[i] = (row < M)
                    ? w[static_cast<std::size_t>(row) * K + nk0 + kk]
                    : 0.0F;
      }
    }
#pragma unroll
    for (int kk = 0; kk < kF32StageK; ++kk) {
      const float wv = sw[tx][kk];
#pragma unroll
      for (int j = 0; j < kOutPerThread; ++j) {
        acc[j] += sx[kk][ty * kOutPerThread + j] * wv;
      }
    }
    __syncthreads();
  }
  const int row = r0 + tx;
  if (row >= M) {
    return;
  }
#pragma unroll
  for (int j = 0; j < kOutPerThread; ++j) {
    const int tok = t0 + ty * kOutPerThread + j;
    if (tok < batch) {
      y[static_cast<std::size_t>(tok) * M + row] = acc[j];
    }
  }
}

bool f32_gemm_s128(const float* x, const float* w, float* y, int batch, int M,
                   int K, int tile_tokens, hipStream_t stream) {
  if (batch <= 0 || M <= 0 || K <= 0 || (K % kF32StageK) != 0) {
    return false;
  }
  dim3 grid(0, 0, 1);
  const unsigned int row_blocks =
      (static_cast<unsigned int>(M) + kF32TileRows - 1) / kF32TileRows;
  if (tile_tokens == 16) {
    grid = dim3((static_cast<unsigned int>(batch) + 15u) / 16u, row_blocks, 1);
    f32_gemm_s128_kernel<16>
        <<<grid, 256, 0, stream>>>(x, w, y, batch, M, K);
  } else if (tile_tokens == 32) {
    grid = dim3((static_cast<unsigned int>(batch) + 31u) / 32u, row_blocks, 1);
    f32_gemm_s128_kernel<32>
        <<<grid, 256, 0, stream>>>(x, w, y, batch, M, K);
  } else {
    return false;
  }
  SUPERROC_CHECK_LAUNCH("raon1 f32_gemm_s128_kernel");
  return true;
}

/// The 64-token kernel on its own, for the pipelined kernel's byte-equality
/// test: today's `f32_gemm` for every shape it serves.
void f32_gemm_wide(const float* x, const float* w, float* y, int batch, int M,
                   int K, hipStream_t stream) {
  if (batch <= 0 || M <= 0 || K <= 0) {
    return;
  }
  const dim3 grid((batch + kF32TileTokens - 1) / kF32TileTokens,
                  (M + kF32TileRows - 1) / kF32TileRows, 1);
  f32_gemm_kernel<<<grid, 256, 0, stream>>>(x, w, y, batch, M, K);
  SUPERROC_CHECK_LAUNCH("raon1 f32_gemm_kernel");
}

void moe_group(const int* ids, int n_tokens, int n_used, int n_expert,
               int* offsets, int* slot_pos, int* slot_tok,
               hipStream_t stream) {
  moe_group_kernel<<<1, 256, 0, stream>>>(ids, n_tokens, n_used, n_expert,
                                          offsets, slot_pos, slot_tok);
  SUPERROC_CHECK_LAUNCH("raon1 moe_group_kernel");
}

void gather_rows(const float* src, int row, const int* slot_tok, int n_rows,
                 float* dst, hipStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(n_rows) * row;
  if (total == 0) {
    return;
  }
  constexpr std::size_t kChunk = std::size_t{256} * 8;  // one pass per thread
  const unsigned int blocks =
      static_cast<unsigned int>((total + kChunk - 1) / kChunk);
  gather_rows_kernel<<<blocks, 256, 0, stream>>>(src, row, slot_tok, n_rows, dst);
  SUPERROC_CHECK_LAUNCH("raon1 gather_rows_kernel");
}

void expert_q8_rows16(const void* w, const float* x, float* y, int n_rows,
                      int n_out, int K, hipStream_t stream) {
  if (n_rows <= 0 || n_out <= 0 || K <= 0) {
    return;
  }
  // The qwen prompt GEMM's proven sixteen-row instantiation (the one its
  // q8_projection route launches): sixteen waves of three output rows on 512
  // threads, 64 KiB of LDS and the 32-bit exact reduction. Per-row
  // accumulation order does not depend on the batch width, so each output
  // matches a width-8 launch's. The final group passes its valid row count
  // and the kernel's ragged mask drops the padding rows.
  const unsigned int grid = (static_cast<unsigned int>(n_out) + 47) / 48;
  int off = 0;
  for (; off + 16 <= n_rows; off += 16) {
    ::superroc::hip::SmallBatchQ8_0ExactFp32VecGEMMKernel<16, 16, 3, true,
                                                          true>
        <<<grid, 512, 0, stream>>>(w, x + static_cast<std::size_t>(off) * K,
                                   y + static_cast<std::size_t>(off) * n_out,
                                   static_cast<std::size_t>(n_out),
                                   static_cast<std::size_t>(K));
    SUPERROC_CHECK_LAUNCH("raon1 expert_q8_rows16");
  }
  if (off < n_rows) {
    ::superroc::hip::SmallBatchQ8_0ExactFp32VecGEMMKernel<
        16, 16, 3, true, true, 32, 1, 16, false, true>
        <<<grid, 512, 0, stream>>>(
            w, x + static_cast<std::size_t>(off) * K,
            y + static_cast<std::size_t>(off) * n_out,
            static_cast<std::size_t>(n_out), static_cast<std::size_t>(K),
            static_cast<std::size_t>(n_rows - off));
    SUPERROC_CHECK_LAUNCH("raon1 expert_q8_rows16 ragged");
  }
}

void down_experts_q5_0_grouped(const void* down_w, const float* x, int n_slots,
                               int n_out, int K, float* out,
                               hipStream_t stream) {
  if (n_slots <= 0 || n_out <= 0) {
    return;
  }
  constexpr std::uint32_t kWarpsPerBlock = 8;
  const int tiles = (n_slots + kQ5GroupSlots - 1) / kQ5GroupSlots;
  const std::uint32_t total = static_cast<std::uint32_t>(n_out * tiles);
  const std::uint32_t blocks = (total + kWarpsPerBlock - 1) / kWarpsPerBlock;
  down_experts_q5_0_grouped_kernel<<<blocks, kWarpsPerBlock * 32U, 0, stream>>>(
      static_cast<const std::uint8_t*>(down_w), x, n_slots, n_out, K, out);
  SUPERROC_CHECK_LAUNCH("raon1 down_experts_q5_0_grouped_kernel");
}

void moe_sum_batch(const float* down, const int* slot_pos, const float* weights,
                   float* y, int n_used, int n, int n_tokens,
                   hipStream_t stream) {
  if (n_tokens <= 0 || n <= 0) {
    return;
  }
  const dim3 grid((n + 255) / 256, n_tokens, 1);
  moe_sum_batch_kernel<<<grid, 256, 0, stream>>>(down, slot_pos, weights, y,
                                                 n_used, n);
  SUPERROC_CHECK_LAUNCH("raon1 moe_sum_batch_kernel");
}

// ---------------------------------------------------------------------------
// The MLA absorb matvecs. Both weight copies are row-transposed at load so
// consecutive output lanes read consecutive weights (one coalesced row of
// the transposed matrix per step); the accumulator of every output keeps
// the ascending dot order of the split-K prep / reduce kernels, and the m
// rows of a verify chunk share each weight load.
// ---------------------------------------------------------------------------

/// One element of a weight copy: bf16 lifted to f32 (the low 16 bits of the
/// float are zero, so the lift is the exact value) or the f32 word itself.
template <bool kBf16>
__device__ __forceinline__ float AbsorbWeight(const void* w, std::size_t i) {
  if constexpr (kBf16) {
    const std::uint32_t bits =
        static_cast<std::uint32_t>(static_cast<const std::uint16_t*>(w)[i])
        << 16;
    float f = 0.0F;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
  } else {
    return static_cast<const float*>(w)[i];
  }
}

template <int M, bool kBf16>
__global__ __launch_bounds__(256) void mla_absorb_q_kernel(
    const void* __restrict__ wT, const float* __restrict__ q,
    float* __restrict__ q_abs, int n_head, int nope, int kv, int head_k,
    int q_tok) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_head * kv) {
    return;
  }
  const int h = idx / kv;
  const int r = idx - h * kv;
  float acc[M];
#pragma unroll
  for (int row = 0; row < M; ++row) {
    acc[row] = 0.0F;
  }
  const std::size_t base =
      static_cast<std::size_t>(h) * nope * kv + static_cast<std::size_t>(r);
  const std::size_t qbase = static_cast<std::size_t>(h) * head_k;
  for (int i = 0; i < nope; ++i) {
    const float w =
        AbsorbWeight<kBf16>(wT, base + static_cast<std::size_t>(i) * kv);
#pragma unroll
    for (int row = 0; row < M; ++row) {
      acc[row] +=
          w * q[static_cast<std::size_t>(row) * q_tok + qbase + i];
    }
  }
#pragma unroll
  for (int row = 0; row < M; ++row) {
    q_abs[static_cast<std::size_t>(row) * n_head * kv +
          static_cast<std::size_t>(h) * kv + r] = acc[row];
  }
}

// kUnroll: the kv loop issues kUnroll weight loads (and the matching latent
// loads) before the kUnroll accumulate steps, so each thread keeps kUnroll
// independent loads in flight instead of one. The accumulation of every
// output stays one ascending-kv chain of the same expression, so the result
// is bit-identical for every kUnroll.
template <int M, bool kBf16, int kUnroll>
__global__ __launch_bounds__(256) void mla_absorb_out_kernel(
    const void* __restrict__ wT, const float* __restrict__ lat,
    const float* __restrict__ inv, const float* __restrict__ gate,
    float* __restrict__ out, int n_head, int head_v, int kv, std::int64_t g_tok,
    std::int64_t o_tok) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_head * head_v) {
    return;
  }
  const int h = idx / head_v;
  const int r = idx - h * head_v;
  float acc[M];
#pragma unroll
  for (int row = 0; row < M; ++row) {
    acc[row] = 0.0F;
  }
  const std::size_t base =
      static_cast<std::size_t>(h) * kv * head_v + static_cast<std::size_t>(r);
  const std::size_t latbase = static_cast<std::size_t>(h) * kv;
  const std::size_t row_lat =
      static_cast<std::size_t>(n_head) * static_cast<std::size_t>(kv);
  int j = 0;
  for (; j + kUnroll <= kv; j += kUnroll) {
    float w[kUnroll];
    float lv[M][kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      w[u] = AbsorbWeight<kBf16>(
          wT, base + static_cast<std::size_t>(j + u) * head_v);
#pragma unroll
      for (int row = 0; row < M; ++row) {
        lv[row][u] =
            lat[static_cast<std::size_t>(row) * row_lat + latbase + j + u];
      }
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
      for (int row = 0; row < M; ++row) {
        acc[row] += w[u] * lv[row][u];
      }
    }
  }
  for (; j < kv; ++j) {
    const float w =
        AbsorbWeight<kBf16>(wT, base + static_cast<std::size_t>(j) * head_v);
#pragma unroll
    for (int row = 0; row < M; ++row) {
      acc[row] += w * lat[static_cast<std::size_t>(row) * row_lat + latbase + j];
    }
  }
#pragma unroll
  for (int row = 0; row < M; ++row) {
    const float g =
        SigmoidF(gate[static_cast<std::size_t>(row) * g_tok + h]);
    const float scale = inv[static_cast<std::size_t>(row) * n_head + h];
    out[static_cast<std::size_t>(row) * o_tok +
        static_cast<std::size_t>(h) * head_v + r] = g * (acc[row] * scale);
  }
}

template <int M>
void LaunchMlaAbsorbQ(const void* wT, int w_bf16, const float* q, float* q_abs,
                      int n_head, int nope, int kv, int head_k, int q_tok,
                      hipStream_t stream) {
  const int total = n_head * kv;
  const unsigned grid = static_cast<unsigned>((total + 255) / 256);
  if (w_bf16 != 0) {
    mla_absorb_q_kernel<M, true><<<grid, 256, 0, stream>>>(
        wT, q, q_abs, n_head, nope, kv, head_k, q_tok);
  } else {
    mla_absorb_q_kernel<M, false><<<grid, 256, 0, stream>>>(
        wT, q, q_abs, n_head, nope, kv, head_k, q_tok);
  }
  SUPERROC_CHECK_LAUNCH("raon1 mla_absorb_q_kernel");
}

template <int M, int kUnroll>
void LaunchMlaAbsorbOutUnroll(const void* wT, int w_bf16, const float* lat,
                              const float* inv, const float* gate, float* out,
                              int n_head, int head_v, int kv,
                              std::int64_t g_tok, std::int64_t o_tok,
                              hipStream_t stream) {
  const int total = n_head * head_v;
  const unsigned grid = static_cast<unsigned>((total + 127) / 128);
  if (w_bf16 != 0) {
    mla_absorb_out_kernel<M, true, kUnroll><<<grid, 128, 0, stream>>>(
        wT, lat, inv, gate, out, n_head, head_v, kv, g_tok, o_tok);
  } else {
    mla_absorb_out_kernel<M, false, kUnroll><<<grid, 128, 0, stream>>>(
        wT, lat, inv, gate, out, n_head, head_v, kv, g_tok, o_tok);
  }
  SUPERROC_CHECK_LAUNCH("raon1 mla_absorb_out_kernel");
}

template <int M>
void LaunchMlaAbsorbOut(const void* wT, int w_bf16, const float* lat,
                        const float* inv, const float* gate, float* out,
                        int n_head, int head_v, int kv, std::int64_t g_tok,
                        std::int64_t o_tok, hipStream_t stream, int unroll) {
  switch (unroll) {
    case 1:
      LaunchMlaAbsorbOutUnroll<M, 1>(wT, w_bf16, lat, inv, gate, out, n_head,
                                     head_v, kv, g_tok, o_tok, stream);
      break;
    case 4:
      LaunchMlaAbsorbOutUnroll<M, 4>(wT, w_bf16, lat, inv, gate, out, n_head,
                                     head_v, kv, g_tok, o_tok, stream);
      break;
    case 16:
      LaunchMlaAbsorbOutUnroll<M, 16>(wT, w_bf16, lat, inv, gate, out, n_head,
                                      head_v, kv, g_tok, o_tok, stream);
      break;
    default:
      LaunchMlaAbsorbOutUnroll<M, 8>(wT, w_bf16, lat, inv, gate, out, n_head,
                                     head_v, kv, g_tok, o_tok, stream);
      break;
  }
}

void mla_absorb_q(const void* wT, int w_bf16, const float* q, float* q_abs,
                  int n_head, int nope, int kv, int head_k, int q_tok, int m,
                  hipStream_t stream) {
  if (m < 1 || m > 4) {
    std::fprintf(stderr, "raon1: mla_absorb_q got m=%d (1..4)\n", m);
    std::abort();
  }
  switch (m) {
    case 1:
      LaunchMlaAbsorbQ<1>(wT, w_bf16, q, q_abs, n_head, nope, kv, head_k,
                          q_tok, stream);
      break;
    case 2:
      LaunchMlaAbsorbQ<2>(wT, w_bf16, q, q_abs, n_head, nope, kv, head_k,
                          q_tok, stream);
      break;
    case 3:
      LaunchMlaAbsorbQ<3>(wT, w_bf16, q, q_abs, n_head, nope, kv, head_k,
                          q_tok, stream);
      break;
    default:
      LaunchMlaAbsorbQ<4>(wT, w_bf16, q, q_abs, n_head, nope, kv, head_k,
                          q_tok, stream);
      break;
  }
}

void mla_absorb_out(const void* wT, int w_bf16, const float* lat,
                    const float* inv, const float* gate, float* out,
                    int n_head, int head_v, int kv, int m, std::int64_t g_tok,
                    std::int64_t o_tok, hipStream_t stream, int unroll) {
  if (m < 1 || m > 4) {
    std::fprintf(stderr, "raon1: mla_absorb_out got m=%d (1..4)\n", m);
    std::abort();
  }
  switch (m) {
    case 1:
      LaunchMlaAbsorbOut<1>(wT, w_bf16, lat, inv, gate, out, n_head, head_v,
                            kv, g_tok, o_tok, stream, unroll);
      break;
    case 2:
      LaunchMlaAbsorbOut<2>(wT, w_bf16, lat, inv, gate, out, n_head, head_v,
                            kv, g_tok, o_tok, stream, unroll);
      break;
    case 3:
      LaunchMlaAbsorbOut<3>(wT, w_bf16, lat, inv, gate, out, n_head, head_v,
                            kv, g_tok, o_tok, stream, unroll);
      break;
    default:
      LaunchMlaAbsorbOut<4>(wT, w_bf16, lat, inv, gate, out, n_head, head_v,
                            kv, g_tok, o_tok, stream, unroll);
      break;
  }
}

}  // namespace superroc::models::raon1::gpu
