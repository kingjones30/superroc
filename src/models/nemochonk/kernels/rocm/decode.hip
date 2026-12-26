// Single-token (decode) fused delta-rule launches. The front end folds the
// conv + SiLU, the conv state carry, the q/k L2 norms and the beta/g scalars
// into one launch; the recurrence folds the gated RMSNorm epilogue into the
// per-head block that produced its output. Both keep the exact arithmetic
// (and reduction order) of the separate kernels they replace.

#include "src/models/nemochonk/kernels/rocm/decode.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk/kernels/rocm/gdp.hpp"
#include "src/models/nemochonk/kernels/rocm/moe.hpp"

namespace superroc::models::nemochonk::rocm {
namespace {

constexpr unsigned kWarpSize = 32;

__device__ __forceinline__ float SiluF(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float WaveSum(float x) {
#pragma unroll
  for (unsigned offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    x += __shfl_xor(x, offset);
  }
  return x;
}

// 96 normalised rows (q: 24, k: 72) plus 36 rows covering the 4608 v
// channels; one warp owns a 128-channel row, each lane four channels.
constexpr int kFrontNormRows = kGdpHeads * (1 + kGdpSubSteps);
constexpr int kFrontVRows = kGdpVWidth / kGdpKeyDim;
constexpr int kFrontRows = kFrontNormRows + kFrontVRows;
constexpr int kFrontPerLane = kGdpKeyDim / kWarpSize;

__global__ void GdpFrontFusedKernel(const float* __restrict__ x,
                                    const float* __restrict__ weight,
                                    float* state, float* __restrict__ out,
                                    const float* beta_in,
                                    const float* __restrict__ alpha_in,
                                    const float* __restrict__ dt_b,
                                    const float* __restrict__ ssm_a,
                                    float* beta_out, float* g_out) {
  const unsigned warp = blockIdx.x * (blockDim.x / kWarpSize) +
                        threadIdx.x / kWarpSize;
  const unsigned lane = threadIdx.x % kWarpSize;
  if (warp < static_cast<unsigned>(kFrontRows)) {
    int offset;
    if (warp < static_cast<unsigned>(kFrontNormRows)) {
      const int h = static_cast<int>(warp) / (1 + kGdpSubSteps);
      const int part = static_cast<int>(warp) % (1 + kGdpSubSteps);
      offset = part == 0
                   ? h * kGdpKeyDim
                   : kGdpKOffset + (part - 1) * kGdpQWidth +
                         h * kGdpKeyDim;
    } else {
      const int row = static_cast<int>(warp) - kFrontNormRows;
      offset = kGdpVOffset + row * kGdpKeyDim;
    }
    float v[kFrontPerLane];
#pragma unroll
    for (int r = 0; r < kFrontPerLane; ++r) {
      const unsigned c =
          static_cast<unsigned>(offset) + r * kWarpSize + lane;
      const float s0 = state[c];
      const float s1 = state[kGdpChannels + c];
      const float s2 = state[2 * kGdpChannels + c];
      const float xv = x[c];
      const float* wc =
          weight + static_cast<std::size_t>(c) * kGdpConvTaps;
      float acc = 0.0f;
      acc += wc[0] * s0;
      acc += wc[1] * s1;
      acc += wc[2] * s2;
      acc += wc[3] * xv;
      v[r] = SiluF(acc);
      out[c] = v[r];
      state[c] = s1;
      state[kGdpChannels + c] = s2;
      state[2 * kGdpChannels + c] = xv;
    }
    if (warp < static_cast<unsigned>(kFrontNormRows)) {
      float sum = 0.0f;
#pragma unroll
      for (int r = 0; r < kFrontPerLane; ++r) {
        sum += v[r] * v[r];
      }
      const float scale = rsqrtf(WaveSum(sum) + 1e-6f);
#pragma unroll
      for (int r = 0; r < kFrontPerLane; ++r) {
        const unsigned c =
            static_cast<unsigned>(offset) + r * kWarpSize + lane;
        out[c] = v[r] * scale;
      }
    }
  }
  // One token: the beta/g scalars for all heads, on the first block after
  // its row work (the buffers are independent of the rows above).
  if (blockIdx.x == 0 &&
      threadIdx.x < static_cast<unsigned>(kGdpHeads)) {
    const std::uint32_t h = threadIdx.x;
    g_out[h] = SoftplusF(alpha_in[h] + dt_b[h]) * ssm_a[h];
#pragma unroll
    for (int s = 0; s < kGdpSubSteps; ++s) {
      const std::size_t at = s * kGdpHeads + h;
      beta_out[at] = SigmoidF(beta_in[at]);
    }
  }
}

// One block per head; warp w owns state rows w, w + warps, ...; after the
// block's rows are written, warp 0 runs the epilogue for the same head.
__global__ void GdpRecurrentEpilogueKernel(const float* __restrict__ mixed,
                                           const float* __restrict__ beta,
                                           const float* __restrict__ g,
                                           float* state,
                                           const float* __restrict__ gate,
                                           const float* __restrict__ norm_w,
                                           float* __restrict__ out) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t warp = threadIdx.x / kWarpSize;
  const std::uint32_t lane = threadIdx.x % kWarpSize;
  const std::uint32_t warps = blockDim.x / kWarpSize;
  constexpr int kPerLane = kGdpKeyDim / kWarpSize;
  constexpr int kEpiPerLane = kGdpValueDim / kWarpSize;
  __shared__ float o_shared[kGdpValueDim];
  float* S = state + static_cast<std::size_t>(h) * kGdpValueDim * kGdpKeyDim;
  const float out_scale = rsqrtf(static_cast<float>(kGdpKeyDim));
  float q[kPerLane];
  float k[kGdpSubSteps][kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    q[r] = mixed[h * kGdpKeyDim + r * kWarpSize + lane];
  }
#pragma unroll
  for (int s = 0; s < kGdpSubSteps; ++s) {
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      k[s][r] = mixed[kGdpKOffset + s * kGdpQWidth + h * kGdpKeyDim +
                      r * kWarpSize + lane];
    }
  }
  float b[kGdpSubSteps];
#pragma unroll
  for (int s = 0; s < kGdpSubSteps; ++s) {
    b[s] = beta[s * kGdpHeads + h];
  }
  const float decay = __expf(g[h]);
  for (std::uint32_t j = warp; j < static_cast<std::uint32_t>(kGdpValueDim);
       j += warps) {
    float* srow = S + static_cast<std::size_t>(j) * kGdpKeyDim;
    float state_row[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      state_row[r] = srow[r * kWarpSize + lane];
    }
#pragma unroll
    for (int s = 0; s < kGdpSubSteps; ++s) {
      float u = 0.0f;
#pragma unroll
      for (int r = 0; r < kPerLane; ++r) {
        if (s == 0) {
          state_row[r] *= decay;
        }
        u += state_row[r] * k[s][r];
      }
      const float v = mixed[kGdpVOffset + s * kGdpHeads * kGdpValueDim +
                            h * kGdpValueDim + j];
      const float delta = (v - WaveSum(u)) * b[s];
#pragma unroll
      for (int r = 0; r < kPerLane; ++r) {
        state_row[r] = fmaf(k[s][r], delta, state_row[r]);
      }
    }
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      acc += state_row[r] * q[r];
    }
    acc = WaveSum(acc);
    if (lane == 0) {
      o_shared[j] = acc * out_scale;
    }
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      srow[r * kWarpSize + lane] = state_row[r];
    }
  }
  __syncthreads();
  if (warp == 0) {
    const float* gate_row = gate + h * kGdpValueDim;
    float value[kEpiPerLane];
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kEpiPerLane; ++r) {
      const int j = r * kWarpSize + lane;
      value[r] = o_shared[j] * SiluF(gate_row[j]);
      sum += value[r] * value[r];
    }
    const float scale = rsqrtf(WaveSum(sum) / kGdpValueDim + 1e-5f);
    float* dst = out + h * kGdpValueDim;
#pragma unroll
    for (int r = 0; r < kEpiPerLane; ++r) {
      const int j = r * kWarpSize + lane;
      dst[j] = value[r] * scale * norm_w[h * kGdpValueDim + j];
    }
  }
}

// Router scratch for one token: probabilities then biased scores.
constexpr std::uint32_t kRouterThreads = 256;
constexpr std::uint32_t kRouterWarps = kRouterThreads / kWarpSize;
__device__ float g_router_scratch[2 * kMoeExperts];

__device__ __forceinline__ float RouterSigmoidF(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// One warp per expert row (64 blocks of 8 rows): the same accumulation order
// as the generic score kernel, with sixteen loads issued before the dependent
// chain so each warp keeps more requests in flight. Used when no half copy of
// the gate matrix is supplied; bitwise matches MoeRouter for one token.
__global__ void MoeRouterScoreDecodeKernel(const float* __restrict__ sc,
                                          const float* __restrict__ gate_inp,
                                          const float* __restrict__ bias) {
  __shared__ float scs[kMoeRouterIn];
  float* prob = g_router_scratch;
  float* score = g_router_scratch + kMoeExperts;
  const std::uint32_t lane = threadIdx.x % kWarpSize;
  const std::uint32_t warp = threadIdx.x / kWarpSize;
  for (std::uint32_t i = threadIdx.x; i < kMoeRouterIn; i += blockDim.x) {
    scs[i] = sc[i];
  }
  __syncthreads();
  const std::uint32_t e = blockIdx.x * kRouterWarps + warp;
  if (e >= kMoeExperts) {
    return;
  }
  const float* g = gate_inp + static_cast<std::size_t>(e) * kMoeRouterIn;
  float acc = 0.0f;
  for (std::uint32_t d = lane; d < kMoeRouterIn; d += 16 * kWarpSize) {
    float gv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      gv[i] = g[d + static_cast<std::uint32_t>(i) * kWarpSize];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      acc = fmaf(scs[d + static_cast<std::uint32_t>(i) * kWarpSize], gv[i],
                 acc);
    }
  }
  const float total = WaveSum(acc);
  if (lane == 0) {
    const float p = RouterSigmoidF(total);
    prob[e] = p;
    score[e] = p + bias[e];
  }
}

// One warp per expert row (64 blocks of 8 rows), reading the f16 gate copy
// with 16-byte vector loads: each lane owns twelve 8-half chunks (96 halves)
// of the row, and the 3,072-float stream row is staged in shared memory.
__global__ void MoeRouterScoreDecodeFp16Kernel(
    const float* __restrict__ sc, const __half* __restrict__ gate_fp16,
    const float* __restrict__ bias) {
  __shared__ float scs[kMoeRouterIn];
  float* prob = g_router_scratch;
  float* score = g_router_scratch + kMoeExperts;
  const std::uint32_t lane = threadIdx.x % kWarpSize;
  const std::uint32_t warp = threadIdx.x / kWarpSize;
  for (std::uint32_t i = threadIdx.x; i < kMoeRouterIn; i += blockDim.x) {
    scs[i] = sc[i];
  }
  __syncthreads();
  const std::uint32_t e = blockIdx.x * kRouterWarps + warp;
  if (e >= kMoeExperts) {
    return;
  }
  constexpr std::uint32_t kChunks = kMoeRouterIn / 8;      // 384
  constexpr std::uint32_t kPerLane = kChunks / kWarpSize;  // 12
  static_assert(kChunks == kPerLane * kWarpSize, "half chunks tile");
  const uint4* g = reinterpret_cast<const uint4*>(
      gate_fp16 + static_cast<std::size_t>(e) * kMoeRouterIn);
  uint4 gv[kPerLane];
#pragma unroll
  for (std::uint32_t it = 0; it < kPerLane; ++it) {
    gv[it] = g[it * kWarpSize + lane];
  }
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
#pragma unroll
  for (std::uint32_t it = 0; it < kPerLane; ++it) {
    const std::uint32_t base = (it * kWarpSize + lane) * 8;
    const float4 s0 = *reinterpret_cast<const float4*>(scs + base);
    const float4 s1 = *reinterpret_cast<const float4*>(scs + base + 4);
    __half hv[8];
    __builtin_memcpy(hv, &gv[it], 16);
    acc0 = fmaf(s0.x, __half2float(hv[0]), acc0);
    acc1 = fmaf(s0.y, __half2float(hv[1]), acc1);
    acc2 = fmaf(s0.z, __half2float(hv[2]), acc2);
    acc3 = fmaf(s0.w, __half2float(hv[3]), acc3);
    acc0 = fmaf(s1.x, __half2float(hv[4]), acc0);
    acc1 = fmaf(s1.y, __half2float(hv[5]), acc1);
    acc2 = fmaf(s1.z, __half2float(hv[6]), acc2);
    acc3 = fmaf(s1.w, __half2float(hv[7]), acc3);
  }
  const float total = WaveSum((acc0 + acc1) + (acc2 + acc3));
  if (lane == 0) {
    const float p = RouterSigmoidF(total);
    prob[e] = p;
    score[e] = p + bias[e];
  }
}

// One load of the 3072-wide gate per expert across speculative rows.
// Preserve the four independent accumulators used by single-token decode.
template<unsigned N>
__global__ void MoeRouterScoreRowsKernel(
    const float* __restrict__ sc, const __half* __restrict__ gate_fp16,
    const float* __restrict__ bias, float* __restrict__ scores) {
  const unsigned lane = threadIdx.x % kWarpSize;
  const unsigned warp = threadIdx.x / kWarpSize;
  const std::uint32_t e = blockIdx.x * kRouterWarps + warp;
  if (e >= kMoeExperts) {
    return;
  }
  constexpr std::uint32_t kChunks = kMoeRouterIn / 8;      // 384
  constexpr std::uint32_t kPerLane = kChunks / kWarpSize;  // 12
  static_assert(kChunks == kPerLane * kWarpSize, "half chunks tile");
  const uint4* g = reinterpret_cast<const uint4*>(
      gate_fp16 + static_cast<std::size_t>(e) * kMoeRouterIn);
  float sums[N][4]{};
#pragma unroll 4
  for (unsigned it = 0; it < kPerLane; ++it) {
    const unsigned base = it * kWarpSize + lane;
    const uint4 packed = g[base];
    __half halves[8];
    __builtin_memcpy(halves, &packed, 16);
    float coeff[8];
#pragma unroll
    for (int i=0; i<8; ++i) coeff[i] = __half2float(halves[i]);
#pragma unroll
    for (unsigned row = 0; row < N; ++row) {
      const float* x = sc + row * kMoeRouterIn + base * 8;
#pragma unroll
      for (int i=0; i<8; ++i)
        sums[row][i%4] = fmaf(x[i], coeff[i], sums[row][i%4]);
    }
  }
#pragma unroll
  for (unsigned row = 0; row < N; ++row) {
    const float* v = sums[row];
    const float total = WaveSum((v[0] + v[1]) + (v[2] + v[3]));
    if (lane == 0) {
      const float p = RouterSigmoidF(total);
      float* prob = scores + row * 2 * kMoeExperts;
      prob[e] = p;
      prob[e+kMoeExperts] = p + bias[e];
    }
  }
}

// Single-token top-10 selection over the 512 probabilities and scores, same
// tie order and normalization as the generic selection kernel. All 256
// threads take part: each owns two experts in registers and the block picks
// one maximum per round (warp shuffles, then one cross-warp step in shared).
// When the 10th and 11th scores are within 1e-3, the block recomputes exact
// F32 scores for the boundary band (every expert within 1e-3 of the 10th
// score) and selects from those, so the top-10 set matches the F32 router.
__global__ void MoeRouterTopKDecodeKernel(const float* __restrict__ sc,
                                          const float* __restrict__ gate_inp,
                                          const float* __restrict__ bias,
                                          std::int32_t* __restrict__ ids,
                                          float* __restrict__ weights,
                                          const float* scores, float floor,
                                          bool leave_out) {
  sc += blockIdx.x * kMoeRouterIn;
  ids += blockIdx.x * kMoeTopK;
  weights += blockIdx.x * kMoeTopK;
  __shared__ float s_prob[kMoeExperts];
  __shared__ float s_score[kMoeExperts];
  __shared__ float s_eprob[kMoeExperts];
  __shared__ float s_cscore[kMoeExperts];
  __shared__ float s_sc[kMoeRouterIn];
  __shared__ std::int32_t s_cand[kMoeExperts];
  __shared__ float s_val[kRouterWarps];
  __shared__ std::int32_t s_idx[kRouterWarps];
  __shared__ std::int32_t s_ids[kMoeTopK];
  __shared__ std::int32_t s_pick;
  __shared__ std::uint32_t s_ncand;
  __shared__ std::uint32_t s_recheck;
  __shared__ float s_bound;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % kWarpSize;
  const std::uint32_t warp = tid / kWarpSize;
  const float* prob = scores ? scores + 2 * blockIdx.x * kMoeExperts : g_router_scratch;
  const float* score = prob + kMoeExperts;
  for (std::uint32_t e = tid; e < kMoeExperts; e += blockDim.x) {
    s_prob[e] = prob[e];
    s_score[e] = score[e];
  }
  if (tid == 0) {
    s_ncand = 0;
  }
  __syncthreads();

  const std::uint32_t e0 = tid;
  const std::uint32_t e1 = tid + kRouterThreads;
  const float s0 = s_score[e0];
  const float s1 = s_score[e1];
  bool u0 = false;
  bool u1 = false;
  for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
    float best = -INFINITY;
    std::int32_t best_i = -1;
    if (!u0) {
      best = s0;
      best_i = static_cast<std::int32_t>(e0);
    }
    if (!u1) {
      const std::int32_t e = static_cast<std::int32_t>(e1);
      if (s1 > best || (s1 == best && (best_i < 0 || e < best_i))) {
        best = s1;
        best_i = e;
      }
    }
    for (int offset = static_cast<int>(kWarpSize) / 2; offset > 0;
         offset >>= 1) {
      const float ov = __shfl_down(best, offset);
      const std::int32_t oi = __shfl_down(best_i, offset);
      if (ov > best ||
          (ov == best && oi >= 0 && (best_i < 0 || oi < best_i))) {
        best = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = best;
      s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
      float top = s_val[0];
      std::int32_t top_i = s_idx[0];
      for (std::uint32_t w = 1; w < kRouterWarps; ++w) {
        if (s_val[w] > top ||
            (s_val[w] == top && s_idx[w] >= 0 &&
             (top_i < 0 || s_idx[w] < top_i))) {
          top = s_val[w];
          top_i = s_idx[w];
        }
      }
      s_ids[k] = top_i;
      s_pick = top_i;
      if (k == kMoeTopK - 1) {
        s_bound = top;
      }
    }
    __syncthreads();
    if (s_pick == static_cast<std::int32_t>(e0)) {
      u0 = true;
    }
    if (s_pick == static_cast<std::int32_t>(e1)) {
      u1 = true;
    }
  }

  float best = -INFINITY;
  std::int32_t best_i = -1;
  if (!u0) {
    best = s0;
    best_i = static_cast<std::int32_t>(e0);
  }
  if (!u1) {
    const std::int32_t e = static_cast<std::int32_t>(e1);
    if (s1 > best || (s1 == best && (best_i < 0 || e < best_i))) {
      best = s1;
      best_i = e;
    }
  }
  for (int offset = static_cast<int>(kWarpSize) / 2; offset > 0;
       offset >>= 1) {
    const float ov = __shfl_down(best, offset);
    const std::int32_t oi = __shfl_down(best_i, offset);
    if (ov > best ||
        (ov == best && oi >= 0 && (best_i < 0 || oi < best_i))) {
      best = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float top = s_val[0];
    for (std::uint32_t w = 1; w < kRouterWarps; ++w) {
      if (s_val[w] > top) {
        top = s_val[w];
      }
    }
    s_recheck = (s_bound - top <= 1e-3f) ? 1u : 0u;
    if (s_recheck == 0) {
      float sum = 0.0f;
      for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
        if (s_ids[k] >= 0) {
          sum += s_prob[static_cast<std::uint32_t>(s_ids[k])];
        }
      }
      const float norm = sum > 0.0f ? kMoeWeightsScale / sum : 0.0f;
      // A slot below floor * sum counts as nothing, as in the generic
      // router: weight 0, and id -2 when the caller leaves such slots out.
      const float limit = floor * sum;
      for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
        const std::uint32_t e = static_cast<std::uint32_t>(
            s_ids[k] >= 0 ? s_ids[k] : 0);
        const bool kept = MoeFloorKept(s_prob[e], limit);
        ids[k] = kept || !leave_out ? static_cast<std::int32_t>(e) : -2;
        weights[k] = kept ? s_prob[e] * norm : 0.0f;
      }
    }
  }
  __syncthreads();
  if (s_recheck == 0) {
    return;
  }
  // Exact F32 recheck over the boundary band: all experts whose approximate
  // score is within 1e-3 of the 10th score.
  const float thresh = s_bound - 1e-3f;
  for (std::uint32_t i = tid; i < kMoeRouterIn; i += blockDim.x) {
    s_sc[i] = sc[i];
  }
  for (std::uint32_t e = tid; e < kMoeExperts; e += blockDim.x) {
    if (s_score[e] >= thresh) {
      const std::uint32_t at = atomicAdd(&s_ncand, 1u);
      if (at < kMoeExperts) {
        s_cand[at] = static_cast<std::int32_t>(e);
      }
    }
  }
  __syncthreads();
  const std::uint32_t ncand = s_ncand;
  constexpr std::uint32_t kPerLaneRef = kMoeRouterIn / kWarpSize;
  static_assert(kPerLaneRef % 16 == 0, "reference steps tile in groups of 16");
  for (std::uint32_t c = warp; c < ncand; c += kRouterWarps) {
    const std::uint32_t e = static_cast<std::uint32_t>(s_cand[c]);
    const float* g = gate_inp + static_cast<std::size_t>(e) * kMoeRouterIn;
    float acc = 0.0f;
    for (std::uint32_t i = 0; i < kPerLaneRef; i += 16) {
      float gv[16];
#pragma unroll
      for (std::uint32_t j = 0; j < 16; ++j) {
        gv[j] = g[lane + (i + j) * kWarpSize];
      }
#pragma unroll
      for (std::uint32_t j = 0; j < 16; ++j) {
        acc = fmaf(s_sc[lane + (i + j) * kWarpSize], gv[j], acc);
      }
    }
    const float total = WaveSum(acc);
    if (lane == 0) {
      const float p = RouterSigmoidF(total);
      s_eprob[e] = p;
      s_cscore[c] = p + bias[e];
    }
  }
  __syncthreads();

  const std::uint32_t c0 = tid;
  const std::uint32_t c1 = tid + kRouterThreads;
  const bool v0 = c0 < ncand;
  const bool v1 = c1 < ncand;
  const std::int32_t ec0 = v0 ? s_cand[c0] : -1;
  const std::int32_t ec1 = v1 ? s_cand[c1] : -1;
  const float cs0 = v0 ? s_cscore[c0] : -INFINITY;
  const float cs1 = v1 ? s_cscore[c1] : -INFINITY;
  u0 = false;
  u1 = false;
  for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
    float best_e = -INFINITY;
    std::int32_t best_id = -1;
    if (v0 && !u0) {
      best_e = cs0;
      best_id = ec0;
    }
    if (v1 && !u1) {
      if (cs1 > best_e ||
          (cs1 == best_e && (best_id < 0 || ec1 < best_id))) {
        best_e = cs1;
        best_id = ec1;
      }
    }
    for (int offset = static_cast<int>(kWarpSize) / 2; offset > 0;
         offset >>= 1) {
      const float ov = __shfl_down(best_e, offset);
      const std::int32_t oi = __shfl_down(best_id, offset);
      if (ov > best_e ||
          (ov == best_e && oi >= 0 && (best_id < 0 || oi < best_id))) {
        best_e = ov;
        best_id = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = best_e;
      s_idx[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
      float top_e = s_val[0];
      std::int32_t top_id = s_idx[0];
      for (std::uint32_t w = 1; w < kRouterWarps; ++w) {
        if (s_val[w] > top_e ||
            (s_val[w] == top_e && s_idx[w] >= 0 &&
             (top_id < 0 || s_idx[w] < top_id))) {
          top_e = s_val[w];
          top_id = s_idx[w];
        }
      }
      s_ids[k] = top_id;
      s_pick = top_id;
    }
    __syncthreads();
    if (v0 && s_pick == ec0) {
      u0 = true;
    }
    if (v1 && s_pick == ec1) {
      u1 = true;
    }
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
      if (s_ids[k] >= 0) {
        sum += s_eprob[static_cast<std::uint32_t>(s_ids[k])];
      }
    }
    const float norm = sum > 0.0f ? kMoeWeightsScale / sum : 0.0f;
    // As above, over the exact recheck probabilities.
    const float limit = floor * sum;
    for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
      const std::uint32_t e = static_cast<std::uint32_t>(
          s_ids[k] >= 0 ? s_ids[k] : 0);
      const bool kept = MoeFloorKept(s_eprob[e], limit);
      ids[k] = kept || !leave_out ? static_cast<std::int32_t>(e) : -2;
      weights[k] = kept ? s_eprob[e] * norm : 0.0f;
    }
  }
}

__global__ void RouterToFp16Kernel(const float* __restrict__ src,
                                   __half* __restrict__ dst,
                                   std::size_t count) {
  const std::size_t at =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (at + 4 <= count) {
    const float4 v = *reinterpret_cast<const float4*>(src + at);
    union {
      __half2 h;
      std::uint32_t u;
    } a, b;
    a.h = __floats2half2_rn(v.x, v.y);
    b.h = __floats2half2_rn(v.z, v.w);
    uint2 packed;
    packed.x = a.u;
    packed.y = b.u;
    *reinterpret_cast<uint2*>(dst + at) = packed;
  } else {
    for (std::size_t i = at; i < count && i < at + 4; ++i) {
      dst[i] = __float2half_rn(src[i]);
    }
  }
}

}  // namespace

bool GdpFrontFused(const float* x, const float* weight, float* state,
                   float* out, const float* beta_in, const float* alpha_in,
                   const float* dt_b, const float* ssm_a, float* beta_out,
                   float* g_out, hipStream_t stream) {
  if (x == nullptr || weight == nullptr || state == nullptr ||
      out == nullptr || beta_in == nullptr || alpha_in == nullptr ||
      dt_b == nullptr || ssm_a == nullptr || beta_out == nullptr ||
      g_out == nullptr) {
    return false;
  }
  constexpr unsigned kThreads = 256;
  constexpr unsigned kWarpsPerBlock = kThreads / kWarpSize;
  const unsigned blocks =
      (static_cast<unsigned>(kFrontRows) + kWarpsPerBlock - 1) /
      kWarpsPerBlock;
  GdpFrontFusedKernel<<<blocks, kThreads, 0, stream>>>(
      x, weight, state, out, beta_in, alpha_in, dt_b, ssm_a, beta_out,
      g_out);
  return hipGetLastError() == hipSuccess;
}

bool GdpRecurrentEpilogue(const float* mixed, const float* beta,
                          const float* g, float* state, const float* gate,
                          const float* norm_w, float* out,
                          hipStream_t stream) {
  if (mixed == nullptr || beta == nullptr || g == nullptr ||
      state == nullptr || gate == nullptr || norm_w == nullptr ||
      out == nullptr) {
    return false;
  }
  constexpr unsigned kThreads = 256;
  GdpRecurrentEpilogueKernel<<<kGdpHeads, kThreads, 0, stream>>>(
      mixed, beta, g, state, gate, norm_w, out);
  return hipGetLastError() == hipSuccess;
}

bool RouterToFp16(const float* src, __half* dst, std::size_t count,
                  hipStream_t stream) {
  if (src == nullptr || dst == nullptr) {
    return false;
  }
  if (count == 0) {
    return true;
  }
  constexpr std::size_t kPerBlock = std::size_t{kRouterThreads} * 4;
  const std::size_t blocks = (count + kPerBlock - 1) / kPerBlock;
  if (blocks > 0x7fffffffU) {
    return false;
  }
  RouterToFp16Kernel<<<static_cast<unsigned>(blocks), kRouterThreads, 0,
                       stream>>>(src, dst, count);
  return hipGetLastError() == hipSuccess;
}

bool MoeRouterVerify(const float* sc, const float* gate_inp,
                     const __half* gate_fp16, const float* bias,
                     std::int32_t* ids, float* weights, float* scores,
                     unsigned rows, hipStream_t stream, float floor,
                     bool leave_out) {
  if (!sc || !gate_inp || !gate_fp16 || !bias || !ids || !weights ||
      !scores || rows < 2 || rows > 4) return false;
  floor = MoeClampFloor(floor);
  constexpr unsigned blocks = kMoeExperts / kRouterWarps;
  if (rows == 2)
    MoeRouterScoreRowsKernel<2><<<blocks, kRouterThreads, 0, stream>>>(
        sc, gate_fp16, bias, scores);
  else if (rows == 4)
    MoeRouterScoreRowsKernel<4><<<blocks, kRouterThreads, 0, stream>>>(
        sc, gate_fp16, bias, scores);
  else
    MoeRouterScoreRowsKernel<3><<<blocks, kRouterThreads, 0, stream>>>(
        sc, gate_fp16, bias, scores);
  if (hipGetLastError() != hipSuccess) return false;
  MoeRouterTopKDecodeKernel<<<rows, kRouterThreads, 0, stream>>>(
      sc, gate_inp, bias, ids, weights, scores, floor, leave_out);
  return hipGetLastError() == hipSuccess;
}

bool MoeRouterDecode(const float* sc, const float* gate_inp,
                     const __half* gate_fp16, const float* bias,
                     std::int32_t* ids, float* weights, hipStream_t stream,
                     float floor, bool leave_out) {
  if (sc == nullptr || gate_inp == nullptr || bias == nullptr ||
      ids == nullptr || weights == nullptr) {
    return false;
  }
  floor = MoeClampFloor(floor);
  constexpr unsigned kBlocks = kMoeExperts / kRouterWarps;
  if (gate_fp16 != nullptr) {
    MoeRouterScoreDecodeFp16Kernel<<<kBlocks, kRouterThreads, 0, stream>>>(
        sc, gate_fp16, bias);
  } else {
    MoeRouterScoreDecodeKernel<<<kBlocks, kRouterThreads, 0, stream>>>(
        sc, gate_inp, bias);
  }
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  MoeRouterTopKDecodeKernel<<<1, kRouterThreads, 0, stream>>>(
      sc, gate_inp, bias, ids, weights, nullptr, floor, leave_out);
  return hipGetLastError() == hipSuccess;
}

}  // namespace superroc::models::nemochonk::rocm
