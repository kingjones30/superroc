#include "src/core/amd/wmma.hpp"
#include <cstdlib>
// NemoChonk GDP layer, ROCm kernels: one fused front end (causal conv +
// SiLU, q/k normalisation, the beta/gate scalars) writing packed planes,
// the three-sub-step gated delta recurrence in per-token and chunked forms,
// and the gated RMSNorm epilogue. Fixed model geometry from CONTRACT §3; one
// warp owns a state row in the per-token form, so a row's reduction order is
// stable across the token loop and through a caller's segment split.

#include "src/models/nemochonk/kernels/rocm/gdp.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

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

__device__ __forceinline__ float4 Mul4(float4 a, float4 b) {
  return float4{a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};
}

__device__ __forceinline__ float4 Fma4(float4 a, float4 b, float4 c) {
  return float4{fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z),
                fmaf(a.w, b.w, c.w)};
}

__device__ __forceinline__ float4 Silu4(float4 v) {
  return float4{SiluF(v.x), SiluF(v.y), SiluF(v.z), SiluF(v.w)};
}

__device__ __forceinline__ float4 Scale4(float4 v, float s) {
  return float4{v.x * s, v.y * s, v.z * s, v.w * s};
}

// Four inputs of one token row at `offset`; negative times read the state.
// Projection GEMMs write complete Q, K and V planes. Convolution
// history stays token-major, including at a short chunk boundary.
__device__ __forceinline__ std::size_t GdpPlaneOffset(
    unsigned channel, unsigned tokens, unsigned t) {
  const unsigned start = channel >= kGdpVOffset ? kGdpVOffset :
                         channel >= kGdpKOffset ? kGdpKOffset : 0;
  const unsigned width = channel >= kGdpVOffset ? kGdpVWidth :
                         channel >= kGdpKOffset ? kGdpKWidth : kGdpQWidth;
  return static_cast<std::size_t>(start) * tokens +
         static_cast<std::size_t>(t) * width + channel - start;
}

__device__ __forceinline__ float4 LoadRow4(const float* x, const float* state_in,
                                           int ti, int offset) {
  const float* p =
      ti >= 0 ? x + static_cast<std::size_t>(ti) * kGdpChannels + offset
              : state_in +
                    static_cast<std::size_t>(ti + kGdpConvStateRows) *
                        kGdpChannels +
                    offset;
  return *reinterpret_cast<const float4*>(p);
}

// Four halves as floats: one 8-byte load (the element offset is a multiple
// of four, so it stays 8-byte aligned), then convert before any arithmetic.
__device__ __forceinline__ float4 LoadHalf4(const __half* p) {
  const uint2 packed = *reinterpret_cast<const uint2*>(p);
  return float4{
      __half2float(__ushort_as_half(static_cast<std::uint16_t>(packed.x))),
      __half2float(
          __ushort_as_half(static_cast<std::uint16_t>(packed.x >> 16))),
      __half2float(__ushort_as_half(static_cast<std::uint16_t>(packed.y))),
      __half2float(
          __ushort_as_half(static_cast<std::uint16_t>(packed.y >> 16)))};
}

__device__ __forceinline__ uint2 PackHalves(float a, float b, float c, float d) {
  uint2 r;
  r.x = static_cast<unsigned>(
            __builtin_bit_cast(std::uint16_t, __float2half(a))) |
        (static_cast<unsigned>(
             __builtin_bit_cast(std::uint16_t, __float2half(b)))
         << 16);
  r.y = static_cast<unsigned>(
            __builtin_bit_cast(std::uint16_t, __float2half(c))) |
        (static_cast<unsigned>(
             __builtin_bit_cast(std::uint16_t, __float2half(d)))
         << 16);
  return r;
}

// Fused front end: causal conv + SiLU + the q/k L2 norms, writing the packed
// F16 planes the recurrence kernels read. One block owns a 128-channel group
// (a q head, a k sub-step head, or a pair of v heads) for a tile of tokens;
// each wave walks its span with the three previous inputs held in registers,
// so every projection row is read from global memory once. Group 0's blocks
// also derive beta and g for their token tile.
constexpr int kPrepTileTokens = 512;  // per block: 8 waves x 64 tokens
constexpr int kPrepSpan = kPrepTileTokens / 8;
constexpr int kPrepGroups = 132;  // 24 q + 72 k + 36 v head pairs

template<bool Planar, typename XElem = float>
__global__ void GdpConvPrepKernel(const XElem* __restrict__ x,
                                  const float* __restrict__ weight,
                                  const float* __restrict__ state_in,
                                  const float* __restrict__ beta_in,
                                  const float* __restrict__ alpha_in,
                                  const float* __restrict__ dt_b,
                                  const float* __restrict__ ssm_a,
                                  __half* __restrict__ packed,
                                  float* __restrict__ beta_out,
                                  float* __restrict__ g_out,
                                  std::uint32_t tokens) {
  const int group = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y) * kPrepTileTokens;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int t0 = tile + wave * kPrepSpan;

  const std::size_t q_elems =
      static_cast<std::size_t>(kGdpHeads) * tokens * kGdpKeyDim;
  const std::size_t k_elems =
      static_cast<std::size_t>(kGdpHeads) * 3u * tokens * kGdpKeyDim;
  int xoff;          // first channel of the group in a projection row
  bool norm;         // q and k groups are L2-normalised, v groups are not
  __half* out;       // this lane's head plane (q/k groups)
  float* outv;       // this lane's head plane (v groups, F32)
  int row_stride;    // halves per output row (128 or 64)
  int row_mul;       // output row = row_mul * token + row_add
  int row_add;
  int out_lane;      // this lane's first half in an output row
  if (group < kGdpHeads) {
    const int h = group;
    xoff = h * kGdpKeyDim;
    norm = true;
    out = packed + static_cast<std::size_t>(h) * tokens * kGdpKeyDim;
    row_stride = kGdpKeyDim;
    row_mul = 1;
    row_add = 0;
    out_lane = 4 * lane;
  } else if (group < kGdpHeads + 72) {
    const int idx = group - kGdpHeads;
    const int sub = idx / kGdpHeads;
    const int h = idx % kGdpHeads;
    xoff = kGdpKOffset + sub * kGdpQWidth + h * kGdpKeyDim;
    norm = true;
    out = packed + q_elems +
          static_cast<std::size_t>(h) * 3u * tokens * kGdpKeyDim;
    row_stride = kGdpKeyDim;
    row_mul = 3;
    row_add = sub;
    out_lane = 4 * lane;
  } else {
    const int idx = group - (kGdpHeads + 72);
    const int sub = idx / 12;
    const int hp = idx % 12;
    xoff = kGdpVOffset + sub * kGdpHeads * kGdpValueDim + hp * 128;
    norm = false;
    const int h = 2 * hp + (lane >> 4);
    out = packed;
    outv = reinterpret_cast<float*>(packed + q_elems + k_elems) +
           static_cast<std::size_t>(h) * 3u * tokens * kGdpValueDim;
    row_stride = kGdpValueDim;
    row_mul = 3;
    row_add = sub;
    out_lane = 4 * (lane & 15);
  }

  if (t0 < static_cast<int>(tokens)) {
  // The four taps of this lane's four channels, transposed so wtap[k] holds
  // tap k of every channel. Tap 3 multiplies the current input.
  const float* wb = weight + (xoff + 4 * lane) * kGdpConvTaps;
  const float4 wc0 = *reinterpret_cast<const float4*>(wb);
  const float4 wc1 = *reinterpret_cast<const float4*>(wb + kGdpConvTaps);
  const float4 wc2 = *reinterpret_cast<const float4*>(wb + 2 * kGdpConvTaps);
  const float4 wc3 = *reinterpret_cast<const float4*>(wb + 3 * kGdpConvTaps);
  const float4 wtap[kGdpConvTaps] = {
      float4{wc0.x, wc1.x, wc2.x, wc3.x}, float4{wc0.y, wc1.y, wc2.y, wc3.y},
      float4{wc0.z, wc1.z, wc2.z, wc3.z}, float4{wc0.w, wc1.w, wc2.w, wc3.w}};

  const int in_lane = xoff + 4 * lane;
  auto read = [&](int t) {
    if (t < 0) {
      // History rows are the F32 convolution state in either element type.
      return LoadRow4(reinterpret_cast<const float*>(x), state_in, t, in_lane);
    }
    if constexpr (std::is_same_v<XElem, __half>) {
      const std::size_t at =
          Planar ? GdpPlaneOffset(in_lane, tokens, t)
                 : static_cast<std::size_t>(t) * kGdpChannels + in_lane;
      return LoadHalf4(x + at);
    } else if constexpr (Planar) {
      return *reinterpret_cast<const float4*>(
          x + GdpPlaneOffset(in_lane, tokens, t));
    }
    return LoadRow4(reinterpret_cast<const float*>(x), state_in, t, in_lane);
  };
  float4 win[kGdpConvStateRows] = {read(t0-3), read(t0-2), read(t0-1)};
  for (int i = 0; i < kPrepSpan; ++i) {
    const int t = t0 + i;
    if (t >= static_cast<int>(tokens)) {
      break;
    }
    const float4 cur = read(t);
    float4 v = Silu4(Fma4(wtap[3], cur,
                          Fma4(wtap[2], win[2],
                               Fma4(wtap[1], win[1], Mul4(wtap[0], win[0])))));
    if (norm) {
      const float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      v = Scale4(v, rsqrtf(WaveSum(ss) + 1e-6f));
      *reinterpret_cast<uint2*>(out +
                                static_cast<std::size_t>(row_mul * t + row_add) *
                                    row_stride +
                                out_lane) = PackHalves(v.x, v.y, v.z, v.w);
    } else {
      *reinterpret_cast<float4*>(outv +
                                 static_cast<std::size_t>(row_mul * t + row_add) *
                                     row_stride +
                                 out_lane) = v;
    }
    win[0] = win[1];
    win[1] = win[2];
    win[2] = cur;
  }
  }

  // beta = sigmoid and g = softplus(alpha + dt_b) * a for this tile.
  if (group == 0) {
    const int remain = static_cast<int>(tokens) - tile;
    const int tile_tokens = remain < kPrepTileTokens ? remain : kPrepTileTokens;
    const int pairs = tile_tokens * kGdpHeads;
    for (int idx = static_cast<int>(threadIdx.x); idx < pairs;
         idx += static_cast<int>(blockDim.x)) {
      const int t = tile + idx / kGdpHeads;
      const int h = idx % kGdpHeads;
      g_out[static_cast<std::size_t>(t) * kGdpHeads + h] =
          SoftplusF(alpha_in[static_cast<std::size_t>(t) * kGdpHeads + h] +
                    dt_b[h]) *
          ssm_a[h];
#pragma unroll
      for (int s = 0; s < kGdpSubSteps; ++s) {
        const std::size_t at =
            static_cast<std::size_t>(t) * kGdpBetaWidth + s * kGdpHeads + h;
        beta_out[at] = SigmoidF(beta_in[at]);
      }
    }
  }
}

/// Carries the last three inputs into the conv state. In-place safe: a row is
/// read before any row it would overwrite needs it.
template<bool Planar = false, typename XElem = float>
__global__ void GdpConvStateKernel(const XElem* x, const float* state_in,
                                   float* state_out, std::uint32_t tokens) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= static_cast<std::uint32_t>(kGdpChannels)) {
    return;
  }
#pragma unroll
  for (int r = 0; r < kGdpConvStateRows; ++r) {
    const int ti = static_cast<int>(tokens) - kGdpConvStateRows + r;
    // The saved state stays F32: a half input converts on the way in.
    float value;
    if (ti >= 0) {
      const std::size_t at = Planar ? GdpPlaneOffset(c, tokens, ti)
                                    : static_cast<std::size_t>(ti) *
                                              kGdpChannels +
                                          c;
      if constexpr (std::is_same_v<XElem, __half>) {
        value = __half2float(x[at]);
      } else {
        value = x[at];
      }
    } else {
      value = state_in[(ti + kGdpConvStateRows) * kGdpChannels + c];
    }
    state_out[r * kGdpChannels + c] = value;
  }
}

/// F32 mixed-row front end (the form GdpConvSiluLauncher + GdpPrepLauncher
/// expose): one thread per channel walks a chunk of tokens with the four
/// taps held in registers. Tokens are independent (the input rows are
/// read-only), so the chunk split cannot change the result.
template<int kChunk>
__global__ void GdpConvSiluKernel(const float* x, const float* weight,
                                  const float* state_in, float* out,
                                  std::uint32_t tokens) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= static_cast<std::uint32_t>(kGdpChannels)) {
    return;
  }
  float w[kGdpConvTaps];
#pragma unroll
  for (int k = 0; k < kGdpConvTaps; ++k) {
    w[k] = weight[static_cast<std::size_t>(c) * kGdpConvTaps + k];
  }
  const std::uint32_t first = blockIdx.y * kChunk;
  const std::uint32_t chunk_end = first + static_cast<std::uint32_t>(kChunk);
  const std::uint32_t last = chunk_end < tokens ? chunk_end : tokens;
  for (std::uint32_t t = first; t < last; ++t) {
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kGdpConvTaps; ++k) {
      // Window position k is time t - 3 + k; negative times read the state.
      const int ti = static_cast<int>(t) - (kGdpConvTaps - 1) + k;
      const float value =
          ti >= 0
              ? x[static_cast<std::size_t>(ti) * kGdpChannels + c]
              : state_in[(ti + kGdpConvStateRows) * kGdpChannels + c];
      acc += w[k] * value;
    }
    out[static_cast<std::size_t>(t) * kGdpChannels + c] = SiluF(acc);
  }
}

/// One warp per (token, part) row of the F32 mixed layout: part 0 is q,
/// parts 1..3 are the k sub-steps. Each lane holds four of the 128 dims.
__global__ void GdpPrepNormKernel(float* mixed, std::uint32_t rows) {
  constexpr unsigned kPrepParts = 1 + kGdpSubSteps;
  const std::uint32_t warp =
      blockIdx.x * (blockDim.x / kWarpSize) + threadIdx.x / kWarpSize;
  if (warp >= rows) {
    return;
  }
  const std::uint32_t per_token = warp % (kGdpHeads * kPrepParts);
  const std::uint32_t t = warp / (kGdpHeads * kPrepParts);
  const std::uint32_t h = per_token / kPrepParts;
  const std::uint32_t part = per_token % kPrepParts;
  const std::uint32_t lane = threadIdx.x % kWarpSize;
  const int offset =
      part == 0
          ? static_cast<int>(h) * kGdpKeyDim
          : kGdpKOffset + static_cast<int>(part - 1) * kGdpQWidth +
                static_cast<int>(h) * kGdpKeyDim;
  float* row =
      mixed + static_cast<std::size_t>(t) * kGdpChannels + offset;
  constexpr int kPerLane = kGdpKeyDim / kWarpSize;
  float v[kPerLane];
  float sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    v[r] = row[r * kWarpSize + lane];
    sum += v[r] * v[r];
  }
  const float scale = rsqrtf(WaveSum(sum) + 1e-6f);
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    row[r * kWarpSize + lane] = v[r] * scale;
  }
}

/// One thread per (token, head): the beta of all three sub-steps and the log
/// decay. beta_out may alias beta_in.
__global__ void GdpPrepScalarsKernel(const float* beta_in, const float* alpha_in,
                                     const float* dt_b, const float* ssm_a,
                                     float* beta_out, float* g_out,
                                     std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const std::uint32_t h = i % kGdpHeads;
  const std::uint32_t t = i / kGdpHeads;
  // The alpha row is [T][24]; dt_b and ssm_a are per head.
  g_out[i] = SoftplusF(alpha_in[i] + dt_b[h]) * ssm_a[h];
  const std::size_t base = static_cast<std::size_t>(t) * kGdpBetaWidth;
#pragma unroll
  for (int s = 0; s < kGdpSubSteps; ++s) {
    const std::size_t at = base + s * kGdpHeads + h;
    beta_out[at] = SigmoidF(beta_in[at]);
  }
}

/// One block per head; warp w owns state rows w, w + warps, ... of the 64
/// value dims. The q and the three k vectors of a token are loaded once per
/// warp and reused for all of its rows.
template<bool kPacked>
__global__ void GdpRecurrentKernel(const void* in, const float* beta,
                                   const float* g, float* state, float* o,
                                   std::uint32_t tokens, bool fork_leaf = false) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t warp = threadIdx.x / kWarpSize;
  const std::uint32_t lane = threadIdx.x % kWarpSize;
  const std::uint32_t warps = blockDim.x / kWarpSize;
  constexpr int kPerLane = kGdpKeyDim / kWarpSize;
  float* S = state + static_cast<std::size_t>(h) * kGdpValueDim * kGdpKeyDim;
  const float out_scale = rsqrtf(static_cast<float>(kGdpKeyDim));
  const float* __restrict__ mixed = static_cast<const float*>(in);
  const __half* __restrict__ packed = static_cast<const __half*>(in);
  const __half* __restrict__ qp =
      packed + static_cast<std::size_t>(h) * tokens * kGdpKeyDim;
  const __half* __restrict__ kp =
      packed + static_cast<std::size_t>(kGdpHeads) * tokens * kGdpKeyDim +
      static_cast<std::size_t>(h) * 3u * tokens * kGdpKeyDim;
  const float* __restrict__ vp =
      reinterpret_cast<const float*>(
          packed + static_cast<std::size_t>(kGdpHeads) * tokens * kGdpKeyDim +
          static_cast<std::size_t>(kGdpHeads) * 3u * tokens * kGdpKeyDim) +
      static_cast<std::size_t>(h) * 3u * tokens * kGdpValueDim;
  // Evaluate the alternate leaf first without advancing state. Both
  // leaves read their common parent. The primary commits normally.
  for (std::uint32_t step = 0; step < tokens; ++step) {
    const bool alternate = fork_leaf && step + 2 == tokens;
    const unsigned t = alternate ? step + 1 :
        (fork_leaf && step + 1 == tokens ? step - 1 : step);
    float q[kPerLane];
    float k[kGdpSubSteps][kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      if constexpr (kPacked) {
        q[r] = __half2float(qp[static_cast<std::size_t>(t) * kGdpKeyDim +
                               r * kWarpSize + lane]);
      } else {
        q[r] = mixed[static_cast<std::size_t>(t) * kGdpChannels +
                     h * kGdpKeyDim + r * kWarpSize + lane];
      }
    }
#pragma unroll
    for (int s = 0; s < kGdpSubSteps; ++s) {
#pragma unroll
      for (int r = 0; r < kPerLane; ++r) {
        if constexpr (kPacked) {
          k[s][r] = __half2float(
              kp[static_cast<std::size_t>(t * 3u + s) * kGdpKeyDim +
                 r * kWarpSize + lane]);
        } else {
          k[s][r] = mixed[static_cast<std::size_t>(t) * kGdpChannels +
                          kGdpKOffset + s * kGdpQWidth + h * kGdpKeyDim +
                          r * kWarpSize + lane];
        }
      }
    }
    float b[kGdpSubSteps];
#pragma unroll
    for (int s = 0; s < kGdpSubSteps; ++s) {
      b[s] = beta[static_cast<std::size_t>(t) * kGdpBetaWidth + s * kGdpHeads +
                  h];
    }
    const float decay = __expf(g[static_cast<std::size_t>(t) * kGdpHeads + h]);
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
        float v;
        if constexpr (kPacked) {
          v = vp[static_cast<std::size_t>(t * 3u + s) * kGdpValueDim + j];
        } else {
          v = mixed[static_cast<std::size_t>(t) * kGdpChannels + kGdpVOffset +
                    s * kGdpHeads * kGdpValueDim + h * kGdpValueDim + j];
        }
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
        o[(static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpValueDim + j] =
            acc * out_scale;
      }
#pragma unroll
      for (int r = 0; r < kPerLane; ++r) {
        if (!alternate) srow[r * kWarpSize + lane] = state_row[r];
      }
    }
  }
}

// Two linear verification rows share a state row. Each warp owns a
// complete value dimension for both tokens. Keep the four key elements
// per lane live across tokens and publish the final state once.
__global__ __launch_bounds__(256) void GdpVerifyTwo(
    const float* mixed, const float* beta, const float* g, float* state, float* o) {
  static_assert(kGdpValueDim == 64 && kWarpSize == 32);
  constexpr int kPerLane = kGdpKeyDim / kWarpSize;
  const unsigned h = blockIdx.x / 8;
  const unsigned j = (blockIdx.x % 8) * 8 + threadIdx.x / kWarpSize;
  const unsigned lane = threadIdx.x % kWarpSize;
  const float out_scale = rsqrtf(static_cast<float>(kGdpKeyDim));
  float* srow = state + (h * kGdpValueDim + j) * kGdpKeyDim;
  float state_row[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) state_row[r] = srow[r * kWarpSize + lane];
#pragma unroll
  for (unsigned t = 0; t < 2; ++t) {
    float q[kPerLane];
    float k[kGdpSubSteps][kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      q[r] = mixed[static_cast<std::size_t>(t) * kGdpChannels +
                   h * kGdpKeyDim + r * kWarpSize + lane];
    }
#pragma unroll
    for (int s = 0; s < kGdpSubSteps; ++s) {
#pragma unroll
      for (int r = 0; r < kPerLane; ++r) {
        k[s][r] = mixed[static_cast<std::size_t>(t) * kGdpChannels +
                        kGdpKOffset + s * kGdpQWidth + h * kGdpKeyDim +
                        r * kWarpSize + lane];
      }
    }
    float b[kGdpSubSteps];
#pragma unroll
    for (int s = 0; s < kGdpSubSteps; ++s) {
      b[s] = beta[static_cast<std::size_t>(t) * kGdpBetaWidth + s * kGdpHeads +
                  h];
    }
    const float decay = __expf(g[static_cast<std::size_t>(t) * kGdpHeads + h]);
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
      float v;
      v = mixed[static_cast<std::size_t>(t) * kGdpChannels + kGdpVOffset +
                s * kGdpHeads * kGdpValueDim + h * kGdpValueDim + j];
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
      o[(static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpValueDim + j] =
          acc * out_scale;
    }
  }
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) srow[r * kWarpSize + lane] = state_row[r];
}

/// One warp per (token, head) row of 64 value dims: gate, RMSNorm over the
/// row, then the per-channel scale. `half` stores halves at `out`.
__global__ void GdpEpilogueKernel(const float* o, const float* gate,
                                  const float* norm_w, float* out,
                                  std::uint32_t rows, bool half) {
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / kWarpSize) + threadIdx.x / kWarpSize;
  if (row >= rows) {
    return;
  }
  const std::uint32_t lane = threadIdx.x % kWarpSize;
  const std::uint32_t t = row / kGdpHeads;
  const std::uint32_t h = row % kGdpHeads;
  constexpr int kPerLane = kGdpValueDim / kWarpSize;
  const float* raw = o + static_cast<std::size_t>(row) * kGdpValueDim;
  const float* gate_row =
      gate + static_cast<std::size_t>(t) * kGdpGateWidth + h * kGdpValueDim;
  float value[kPerLane];
  float sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    const int j = r * kWarpSize + lane;
    value[r] = raw[j] * SiluF(gate_row[j]);
    sum += value[r] * value[r];
  }
  const float scale = rsqrtf(WaveSum(sum) / kGdpValueDim + 1e-5f);
  const std::size_t at =
      static_cast<std::size_t>(t) * kGdpGateWidth + h * kGdpValueDim;
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    const int j = r * kWarpSize + lane;
    float v = value[r] * scale * norm_w[h * kGdpValueDim + j];
    if (half) {
      // A float first, as in the row with a cast after it: one instruction
      // that multiplies and casts rounds once and moves the last bit.
      asm volatile("" : "+v"(v));
      reinterpret_cast<__half*>(out)[at + j] = __float2half_rn(v);
    } else {
      out[at + j] = v;
    }
  }
}

void CheckLaunch(const char* what) {
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(error));
  }
}

}  // namespace

std::size_t GdpPackedBytes(int tokens) {
  if (tokens <= 0) {
    return 0;
  }
  const std::size_t t = static_cast<std::size_t>(tokens);
  const std::size_t halves = static_cast<std::size_t>(kGdpHeads) * t *
                                 kGdpKeyDim +
                             static_cast<std::size_t>(kGdpHeads) * 3 * t *
                                 kGdpKeyDim;
  const std::size_t floats =
      static_cast<std::size_t>(kGdpHeads) * 3 * t * kGdpValueDim;
  return halves * sizeof(__half) + floats * sizeof(float);
}

void GdpPlanePrepLauncher(const float* x, const float* weight,
                         const float* state_in, const float* beta_in,
                         const float* alpha_in, const float* dt_b,
                         const float* ssm_a, __half* packed, float* state_out,
                         float* beta_out, float* g_out, int tokens,
                         hipStream_t stream, bool x_half) {
  if (tokens <= 0) {
    return;
  }
  constexpr unsigned kThreads = 256;
  const unsigned tiles =
      (static_cast<unsigned>(tokens) + kPrepTileTokens - 1) / kPrepTileTokens;
  const unsigned blocks = (kGdpChannels + kThreads - 1) / kThreads;
  if (x_half) {
    const auto* xh = reinterpret_cast<const __half*>(x);
    GdpConvPrepKernel<true, __half>
        <<<dim3(kPrepGroups, tiles), kThreads, 0, stream>>>(
            xh, weight, state_in, beta_in, alpha_in, dt_b, ssm_a, packed,
            beta_out, g_out, static_cast<std::uint32_t>(tokens));
    GdpConvStateKernel<true, __half><<<blocks, kThreads, 0, stream>>>(
        xh, state_in, state_out, static_cast<std::uint32_t>(tokens));
  } else {
    GdpConvPrepKernel<true><<<dim3(kPrepGroups, tiles), kThreads, 0, stream>>>(
        x, weight, state_in, beta_in, alpha_in, dt_b, ssm_a, packed, beta_out,
        g_out, static_cast<std::uint32_t>(tokens));
    GdpConvStateKernel<true><<<blocks, kThreads, 0, stream>>>(
        x, state_in, state_out, static_cast<std::uint32_t>(tokens));
  }
  CheckLaunch("GdpConvPrep");
}

void GdpConvPrepLauncher(const float* x, const float* weight,
                         const float* state_in, const float* beta_in,
                         const float* alpha_in, const float* dt_b,
                         const float* ssm_a, __half* packed, float* state_out,
                         float* beta_out, float* g_out, int tokens,
                         hipStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  constexpr unsigned kThreads = 256;
  const unsigned tiles =
      (static_cast<unsigned>(tokens) + kPrepTileTokens - 1) / kPrepTileTokens;
  GdpConvPrepKernel<false><<<dim3(kPrepGroups, tiles), kThreads, 0, stream>>>(
      x, weight, state_in, beta_in, alpha_in, dt_b, ssm_a, packed, beta_out,
      g_out, static_cast<std::uint32_t>(tokens));
  const unsigned blocks = (kGdpChannels + kThreads - 1) / kThreads;
  GdpConvStateKernel<false><<<blocks, kThreads, 0, stream>>>(
      x, state_in, state_out, static_cast<std::uint32_t>(tokens));
  CheckLaunch("GdpConvPrep");
}

void GdpConvSiluLauncher(const float* x, const float* weight,
                         const float* state_in, float* out, float* state_out,
                         int tokens, hipStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  constexpr unsigned kThreads = 256;
  constexpr int kChunk = 32;
  const unsigned channels = kGdpChannels;
  const unsigned blocks = (channels + kThreads - 1) / kThreads;
  const unsigned token_blocks = (static_cast<unsigned>(tokens) + kChunk - 1) / kChunk;
  GdpConvSiluKernel<kChunk><<<dim3(blocks, token_blocks), kThreads, 0, stream>>>(
      x, weight, state_in, out, static_cast<std::uint32_t>(tokens));
  GdpConvStateKernel<false><<<blocks, kThreads, 0, stream>>>(
      x, state_in, state_out, static_cast<std::uint32_t>(tokens));
  CheckLaunch("GdpConvSilu");
}

void GdpPrepLauncher(float* mixed, const float* beta_in, const float* alpha_in,
                     const float* dt_b, const float* ssm_a, float* beta_out,
                     float* g_out, int tokens, hipStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  constexpr unsigned kThreads = 256;
  constexpr unsigned kPrepParts = 1 + kGdpSubSteps;
  const unsigned warp_rows = static_cast<unsigned>(tokens) * kGdpHeads *
                             kPrepParts;
  const unsigned warps_per_block = kThreads / kWarpSize;
  GdpPrepNormKernel<<<(warp_rows + warps_per_block - 1) / warps_per_block,
                      kThreads, 0, stream>>>(mixed, warp_rows);
  const unsigned count = static_cast<unsigned>(tokens) * kGdpHeads;
  GdpPrepScalarsKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                         stream>>>(beta_in, alpha_in, dt_b, ssm_a, beta_out,
                                   g_out, count);
  CheckLaunch("GdpPrep");
}

/// Small-batch front end in one launch: one block per 128-channel group
/// (24 q heads, 72 k sub-step heads, 36 v head-pairs), one warp per token.
/// Each lane holds four channels in the same strided order the norm kernel
/// reduces (lane + r * 32), computes the four-tap conv + SiLU from the three
/// separate projection planes, applies the q/k L2 norm across the warp, and
/// writes the mixed row (when requested) and the normalised F32 rows. Warp 0
/// carries the last three inputs into the conv state after a block barrier,
/// so the state update matches the two-step chain in place; block 0 derives
/// beta and g. Every arithmetic expression and its order matches the
/// two-step kernels, so the results are identical bit for bit.
constexpr int kSmallFrontWarps = 8;
constexpr int kSmallFrontThreads = kSmallFrontWarps * kWarpSize;
static_assert(kPrepGroups * 128 == kGdpChannels, "small front groups cover");

__global__ void __launch_bounds__(kSmallFrontThreads) GdpSmallFrontKernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ weight,
    const float* __restrict__ state_in, const float* __restrict__ beta_in,
    const float* __restrict__ alpha_in, const float* __restrict__ dt_b,
    const float* __restrict__ ssm_a, float* __restrict__ mixed,
    float* __restrict__ conved, float* __restrict__ state_out,
    float* __restrict__ beta_out, float* __restrict__ g_out,
    std::uint32_t tokens, bool fork_leaf) {
  const int group = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  int xoff;         // first channel of the group in a mixed row
  int soff;         // first channel of the group in its source plane row
  const float* src; // the projection plane this group reads
  int src_stride;
  bool norm;
  if (group < kGdpHeads) {
    xoff = group * kGdpKeyDim;
    soff = group * kGdpKeyDim;
    src = q;
    src_stride = kGdpQWidth;
    norm = true;
  } else if (group < kGdpHeads + 72) {
    const int idx = group - kGdpHeads;
    xoff = kGdpKOffset + idx * kGdpKeyDim;
    soff = idx * kGdpKeyDim;
    src = k;
    src_stride = kGdpKWidth;
    norm = true;
  } else {
    const int idx = group - (kGdpHeads + 72);
    xoff = kGdpVOffset + idx * 128;
    soff = idx * 128;
    src = v;
    src_stride = kGdpVWidth;
    norm = false;
  }

  if (warp < static_cast<int>(tokens)) {
    float wt[4][kGdpConvTaps];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float* wb =
          weight + static_cast<std::size_t>(xoff + r * 32 + lane) *
                       kGdpConvTaps;
#pragma unroll
      for (int tap = 0; tap < kGdpConvTaps; ++tap) {
        wt[r][tap] = wb[tap];
      }
    }
    for (int t = warp; t < static_cast<int>(tokens);
         t += kSmallFrontWarps) {
      float values[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int s = soff + r * 32 + lane;
        const int c = xoff + r * 32 + lane;
        float acc = 0.0f;
        float cur = 0.0f;
#pragma unroll
        for (int tap = 0; tap < kGdpConvTaps; ++tap) {
          const bool sibling = fork_leaf && t + 1 == static_cast<int>(tokens);
          const int ti = t - (kGdpConvTaps - 1) + tap -
                         (sibling && tap != kGdpConvTaps - 1);
          const float value =
              ti >= 0
                  ? src[static_cast<std::size_t>(ti) * src_stride + s]
                  : state_in[(ti + kGdpConvStateRows) * kGdpChannels + c];
          if (tap == kGdpConvTaps - 1) {
            cur = value;
          }
          acc += wt[r][tap] * value;
        }
        if (mixed != nullptr) {
          mixed[static_cast<std::size_t>(t) * kGdpChannels + c] = cur;
        }
        values[r] = SiluF(acc);
      }
      if (norm) {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          sum += values[r] * values[r];
        }
        const float scale = rsqrtf(WaveSum(sum) + 1e-6f);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          conved[static_cast<std::size_t>(t) * kGdpChannels + xoff +
                 r * 32 + lane] = values[r] * scale;
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          conved[static_cast<std::size_t>(t) * kGdpChannels + xoff +
                 r * 32 + lane] = values[r];
        }
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int c = xoff + r * 32 + lane;
      const int s = soff + r * 32 + lane;
#pragma unroll
      for (int row = 0; row < kGdpConvStateRows; ++row) {
        const int ti = static_cast<int>(tokens) - fork_leaf - kGdpConvStateRows + row;
        const float value =
            ti >= 0
                ? src[static_cast<std::size_t>(ti) * src_stride + s]
                : state_in[(ti + kGdpConvStateRows) * kGdpChannels + c];
        state_out[static_cast<std::size_t>(row) * kGdpChannels + c] = value;
      }
    }
  }
  if (group == 0) {
    for (std::uint32_t i = threadIdx.x;
         i < tokens * static_cast<std::uint32_t>(kGdpHeads);
         i += blockDim.x) {
      const std::uint32_t h = i % kGdpHeads;
      const std::uint32_t t = i / kGdpHeads;
      g_out[i] = SoftplusF(alpha_in[i] + dt_b[h]) * ssm_a[h];
      const std::size_t base =
          static_cast<std::size_t>(t) * kGdpBetaWidth;
#pragma unroll
      for (int s = 0; s < kGdpSubSteps; ++s) {
        const std::size_t at = base + static_cast<std::size_t>(s) * kGdpHeads + h;
        beta_out[at] = SigmoidF(beta_in[at]);
      }
    }
  }
}

void GdpSmallFrontLauncher(const float* q, const float* k, const float* v,
                           const float* weight, const float* state_in,
                           const float* beta_in, const float* alpha_in,
                           const float* dt_b, const float* ssm_a,
                           float* mixed, float* conved, float* state_out,
                           float* beta_out, float* g_out, int tokens,
                           hipStream_t stream, bool fork_leaf) {
  if (tokens <= 0) {
    return;
  }
  GdpSmallFrontKernel<<<kPrepGroups, kSmallFrontThreads, 0, stream>>>(
      q, k, v, weight, state_in, beta_in, alpha_in, dt_b, ssm_a, mixed,
      conved, state_out, beta_out, g_out, static_cast<std::uint32_t>(tokens), fork_leaf);
  CheckLaunch("GdpSmallFront");
}

void GdpRecurrentLauncher(const __half* packed, const float* beta,
                          const float* g, float* state, float* o, int tokens,
                          hipStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  constexpr unsigned kThreads = 256;
  GdpRecurrentKernel<true><<<kGdpHeads, kThreads, 0, stream>>>(
      packed, beta, g, state, o, static_cast<std::uint32_t>(tokens));
  CheckLaunch("GdpRecurrent");
}

void GdpRecurrentLauncher(const float* mixed, const float* beta, const float* g,
                          float* state, float* o, int tokens,
                          hipStream_t stream, bool fork_leaf) {
  if (tokens <= 0) {
    return;
  }
  constexpr unsigned kThreads = 256;
  if (tokens == 2 && !fork_leaf) {
    static const bool enabled = [] {
      const char* e = std::getenv("SUPERROC_NEMO_GDP_PAIR");
      return e && e[0] == '1' && !e[1];
    }();
    if (enabled) {
      GdpVerifyTwo<<<kGdpHeads * 8, 256, 0, stream>>>(mixed, beta, g, state, o);
      CheckLaunch("GdpVerifyTwo");
      return;
    }
  }
  GdpRecurrentKernel<false><<<kGdpHeads, kThreads, 0, stream>>>(
      mixed, beta, g, state, o, static_cast<std::uint32_t>(tokens), fork_leaf);
  CheckLaunch("GdpRecurrent");
}

void GdpEpilogueLauncher(const float* o, const float* gate, const float* norm_w,
                         float* out, int tokens, hipStream_t stream,
                         bool half) {
  if (tokens <= 0) {
    return;
  }
  constexpr unsigned kThreads = 256;
  const unsigned rows = static_cast<unsigned>(tokens) * kGdpHeads;
  const unsigned warps_per_block = kThreads / kWarpSize;
  GdpEpilogueKernel<<<(rows + warps_per_block - 1) / warps_per_block, kThreads,
                      0, stream>>>(o, gate, norm_w, out, rows, half);
  CheckLaunch("GdpEpilogue");
}

// ---------------------------------------------------------------------------
// Chunked prefill. A chunk holds 32 consecutive rows of the sub-step
// sequence (token 0 step 0, step 1, step 2, token 1 step 0, ...), and the
// gated delta rule over those rows is linear in the chunk-start state:
//
//   L[r]    = sum of the log decays of rows 0..r (step 0 carries g, the
//             other steps carry 0)
//   A[r][s] = beta_r * exp(L_r - L_s) * (k_r . k_s)              s < r
//   yt[r]   = beta_r * (v_r - exp(L_r) * (K S^T)[r])
//   u       = (I + A)^-1 yt
//   o[r]    = exp(L_r) * (Q S^T)[r] + P[r][s] u[s],
//             P[r][s] = exp(L_r - L_s) * (q_r . k_s)            s <= r
//   S'      = exp(L_C-1) S + K^T (w u),  w_r = exp(L_C-1 - L_r)
//
// (I + A) is unit lower triangular; it is inverted in 16-row blocks: the
// two diagonal blocks at once, then a forward substitution for the lower
// block. q is only read on a token's last sub-step, so y and o run over
// the output rows alone (at most 11 per chunk). Every matrix product is a
// 16x16x16 F16 multiply with F32 accumulation; the state stays F32 in
// registers, split across wave pairs by key half (see the kernel below).

namespace {

constexpr int kKeyTiles = kGdpKeyDim / 16;  // state key tiles
constexpr int kKhPitch = 136;
constexpr int kQtPitch = 24;
constexpr int kAfPitch = 20;

using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
using v4f = float __attribute__((ext_vector_type(4)));
using v4u = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v8f ChunkWmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

// An empty volatile asm that reads and writes v, so the value keeps its
// place relative to the barrier asm.
__device__ __forceinline__ void Pin(v8f& v) { asm volatile("" : "+v"(v)); }

__device__ __forceinline__ v8f Zero8() {
  return v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

__device__ __forceinline__ __half HalfZero() {
  return __builtin_bit_cast(__half, static_cast<std::uint16_t>(0));
}

__device__ __forceinline__ void LdsSync() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// A fragment of a row-major F16 matrix: lane l holds row (r0 + l%16), 16
// halves from column c0. A B fragment of M^T is the same load on M.
__device__ __forceinline__ v16h LoadA(const __half* base, int r0, int c0,
                                      int pitch) {
  const int row = r0 + (static_cast<int>(threadIdx.x) & 15);
  const __half* p = base + row * pitch + c0;
  v16h frag;
  __builtin_memcpy(&frag, p, sizeof(frag));
  return frag;
}

__device__ __forceinline__ unsigned Pack2(float a, float b) {
  const unsigned lo = static_cast<unsigned>(
      __builtin_bit_cast(std::uint16_t, __float2half(a)));
  const unsigned hi = static_cast<unsigned>(
      __builtin_bit_cast(std::uint16_t, __float2half(b)));
  return lo | (hi << 16);
}

__device__ __forceinline__ unsigned PermHalf(unsigned v) {
  return static_cast<unsigned>(__builtin_amdgcn_permlanex16(
      static_cast<int>(v), static_cast<int>(v), 0x76543210,
      static_cast<int>(0xfedcba98u), false, false));
}

__device__ __forceinline__ _Float16 HalfAt(unsigned dw, int hi) {
  const unsigned bits = hi ? (dw >> 16) : (dw & 0xffffu);
  return __builtin_bit_cast(_Float16, static_cast<unsigned short>(bits));
}

// Accumulator D (element e is row 2e + l/16, column l%16) to a B fragment
// of the same matrix, k along the row. Lane l takes lane l^16's packed
// halves, then interleaves the two parities.
__device__ __forceinline__ v16h ToB(v8f d) {
  const int upper = (static_cast<int>(threadIdx.x) >> 4) & 1;
  const unsigned o0 = Pack2(d[0], d[1]);
  const unsigned o1 = Pack2(d[2], d[3]);
  const unsigned o2 = Pack2(d[4], d[5]);
  const unsigned o3 = Pack2(d[6], d[7]);
  const unsigned p0 = PermHalf(o0);
  const unsigned p1 = PermHalf(o1);
  const unsigned p2 = PermHalf(o2);
  const unsigned p3 = PermHalf(o3);
  v16h b;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const unsigned od = e < 2 ? o0 : e < 4 ? o1 : e < 6 ? o2 : o3;
    const unsigned pd = e < 2 ? p0 : e < 4 ? p1 : e < 6 ? p2 : p3;
    const _Float16 lo = HalfAt(od, e & 1);
    const _Float16 hi = HalfAt(pd, e & 1);
    b[2 * e] = upper ? hi : lo;
    b[2 * e + 1] = upper ? lo : hi;
  }
  return b;
}

// (w u)[e] = w[2e + l/16] * u[e], then the B fragment: the state update
// weights each row by its chunk decay before the multiply.
__device__ __forceinline__ v16h WeightB(const float* w, v8f u) {
  const int half = (static_cast<int>(threadIdx.x) >> 4) & 1;
  v8f p;
#pragma unroll
  for (int e = 0; e < 8; ++e) p[e] = w[2 * e + half] * u[e];
  return ToB(p);
}

__device__ __forceinline__ unsigned PackH(__half a, __half b) {
  const unsigned lo = static_cast<unsigned>(
      __builtin_bit_cast(std::uint16_t, a));
  const unsigned hi = static_cast<unsigned>(
      __builtin_bit_cast(std::uint16_t, b));
  return lo | (hi << 16);
}

// Eight halves as one 16-byte store. The first half is the low bytes.
__device__ __forceinline__ void DsWrite8(__half* dst, __half h0, __half h1,
                                        __half h2, __half h3, __half h4,
                                        __half h5, __half h6, __half h7) {
  v4u v;
  v[0] = PackH(h0, h1);
  v[1] = PackH(h2, h3);
  v[2] = PackH(h4, h5);
  v[3] = PackH(h6, h7);
  *reinterpret_cast<v4u*>(__builtin_assume_aligned(dst, 16)) = v;
}

__device__ __forceinline__ v4f DsRead4(const float* p) {
  const float4 v =
      *reinterpret_cast<const float4*>(__builtin_assume_aligned(p, 16));
  return v4f{v.x, v.y, v.z, v.w};
}

// Forward substitution keeps one F32 column in named fields so the 16
// values stay in registers.
struct Col16 {
  float v0, v1, v2, v3, v4, v5, v6, v7;
  float v8, v9, v10, v11, v12, v13, v14, v15;
};

#define COL_SET(C, R, V)                                                   \
  do {                                                                     \
    switch (R) {                                                           \
      case 0:                                                              \
        (C).v0 = (V);                                                      \
        break;                                                             \
      case 1:                                                              \
        (C).v1 = (V);                                                      \
        break;                                                             \
      case 2:                                                              \
        (C).v2 = (V);                                                      \
        break;                                                             \
      case 3:                                                              \
        (C).v3 = (V);                                                      \
        break;                                                             \
      case 4:                                                              \
        (C).v4 = (V);                                                      \
        break;                                                             \
      case 5:                                                              \
        (C).v5 = (V);                                                      \
        break;                                                             \
      case 6:                                                              \
        (C).v6 = (V);                                                      \
        break;                                                             \
      case 7:                                                              \
        (C).v7 = (V);                                                      \
        break;                                                             \
      case 8:                                                              \
        (C).v8 = (V);                                                      \
        break;                                                             \
      case 9:                                                              \
        (C).v9 = (V);                                                      \
        break;                                                             \
      case 10:                                                             \
        (C).v10 = (V);                                                     \
        break;                                                             \
      case 11:                                                             \
        (C).v11 = (V);                                                     \
        break;                                                             \
      case 12:                                                             \
        (C).v12 = (V);                                                     \
        break;                                                             \
      case 13:                                                             \
        (C).v13 = (V);                                                     \
        break;                                                             \
      case 14:                                                             \
        (C).v14 = (V);                                                     \
        break;                                                             \
      default:                                                             \
        (C).v15 = (V);                                                     \
        break;                                                             \
    }                                                                      \
  } while (0)

// T = (I + A)^-1 for one 16x16 unit lower block. Lane c owns column c.
// kAfPitch is 20: 16 live columns plus padding so the next row is 16-byte
// aligned for the float4 loads.
__device__ __forceinline__ void SolveDiag(const float* af, __half* tm,
                                         int c) {
  asm volatile("" : "+v"(c));
  Col16 col{};
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float* ap = af + r * kAfPitch;
    const v4f a0 = DsRead4(ap + 0);
    const v4f a1 = DsRead4(ap + 4);
    const v4f a2 = DsRead4(ap + 8);
    const v4f a3 = DsRead4(ap + 12);
    float acc = (r == c) ? 1.f : 0.f;
    if (0 < r) acc -= a0[0] * col.v0;
    if (1 < r) acc -= a0[1] * col.v1;
    if (2 < r) acc -= a0[2] * col.v2;
    if (3 < r) acc -= a0[3] * col.v3;
    if (4 < r) acc -= a1[0] * col.v4;
    if (5 < r) acc -= a1[1] * col.v5;
    if (6 < r) acc -= a1[2] * col.v6;
    if (7 < r) acc -= a1[3] * col.v7;
    if (8 < r) acc -= a2[0] * col.v8;
    if (9 < r) acc -= a2[1] * col.v9;
    if (10 < r) acc -= a2[2] * col.v10;
    if (11 < r) acc -= a2[3] * col.v11;
    if (12 < r) acc -= a3[0] * col.v12;
    if (13 < r) acc -= a3[1] * col.v13;
    if (14 < r) acc -= a3[2] * col.v14;
    COL_SET(col, r, acc);
    tm[r * kQtPitch + c] = __float2half(acc);
  }
}

// Prefill chunk geometry: 32 rows, so the WY work per token stays at half
// the 64-row form and one 16-row tile covers a chunk's output slots.
constexpr int kC2Steps = 32;
constexpr int kC2Blocks = kC2Steps / 16;
constexpr int kC2Slots = 16;
constexpr int kC2KtPitch = 40;
constexpr int kC2PmPitch = 40;
constexpr int kC2Lower = kC2Blocks * (kC2Blocks - 1) / 2;
constexpr int kC2Ablocks = kC2Blocks * (kC2Blocks + 1) / 2;

// One block per head, eight waves: wave pairs split the key dimension, so
// each wave holds four state tiles (16 values x 64 keys) in registers and
// the two state reads reduce across the pair through LDS. Two waves per
// SIMD hide the multiply latency that one wave would leave exposed, and
// the next chunk's K and q rows are prefetched into registers so their
// global latency overlaps the current chunk. The key-tile loops carry an
// explicit no-unroll pragma: fully unrolled, the scheduler hoists every
// fragment load at once and the kernel spills.
constexpr int kPrefillWaves = 8;
constexpr int kPrefillThreads = kWarpSize * kPrefillWaves;
constexpr int kPrefillTiles = kKeyTiles / 2;

struct alignas(16) GdpChunkPrefillLds {
  __half kh[kC2Steps][kKhPitch];
  __half qh[kC2Slots][kKhPitch];
  __half kt[kGdpKeyDim][kC2KtPitch];
  __half tm[kC2Blocks][16][kQtPitch];
  __half lm[kC2Lower][16][kQtPitch];
  float af[kC2Blocks][16][kAfPitch];
  __half pm[kC2Slots][kC2PmPitch];
  float lsum[kC2Steps];
  float gam[kC2Steps];
  float wgt[kC2Steps];
  float bet[kC2Steps];
  int row_of_slot[kC2Slots];
  float red[kPrefillWaves][3][8][kWarpSize];
};
static_assert(sizeof(GdpChunkPrefillLds) <= 64 * 1024, "prefill LDS budget");
static_assert(offsetof(GdpChunkPrefillLds, kt) % 16 == 0, "prefill kt align");
static_assert(offsetof(GdpChunkPrefillLds, af) % 16 == 0, "prefill af align");
static_assert(offsetof(GdpChunkPrefillLds, pm) % 16 == 0, "prefill pm align");
static_assert(offsetof(GdpChunkPrefillLds, red) % 16 == 0, "prefill red align");

// One lane's four values of a k row (step = token * 3 + sub-step), from the
// packed F16 plane or converted from an F32 mixed row.
template<bool kPacked>
__device__ __forceinline__ uint2 LoadKRow4(const float* __restrict__ mixed,
                                           const __half* __restrict__ kp,
                                           std::uint32_t step, int h, int lane) {
  if constexpr (kPacked) {
    return *reinterpret_cast<const uint2*>(
        kp + static_cast<std::size_t>(step) * kGdpKeyDim + 4 * lane);
  } else {
    const float4 f = *reinterpret_cast<const float4*>(
        mixed + static_cast<std::size_t>(step / 3u) * kGdpChannels +
        kGdpKOffset + (step % 3u) * kGdpQWidth + h * kGdpKeyDim + 4 * lane);
    return PackHalves(f.x, f.y, f.z, f.w);
  }
}

template<bool kPacked>
__device__ __forceinline__ uint2 LoadQRow4(const float* __restrict__ mixed,
                                           const __half* __restrict__ qp,
                                           std::uint32_t step, int h, int lane) {
  if constexpr (kPacked) {
    return *reinterpret_cast<const uint2*>(
        qp + static_cast<std::size_t>(step / 3u) * kGdpKeyDim + 4 * lane);
  } else {
    const float4 f = *reinterpret_cast<const float4*>(
        mixed + static_cast<std::size_t>(step / 3u) * kGdpChannels +
        h * kGdpKeyDim + 4 * lane);
    return PackHalves(f.x, f.y, f.z, f.w);
  }
}

template<bool kPacked>
__device__ __forceinline__ float LoadV1(const float* __restrict__ mixed,
                                        const float* __restrict__ vp,
                                        std::uint32_t step, int h, int val) {
  if constexpr (kPacked) {
    return vp[static_cast<std::size_t>(step) * kGdpValueDim + val];
  } else {
    return mixed[static_cast<std::size_t>(step / 3u) * kGdpChannels +
                 kGdpVOffset + (step % 3u) * kGdpHeads * kGdpValueDim +
                 h * kGdpValueDim + val];
  }
}

template<bool kPacked>
__global__ void __launch_bounds__(kPrefillThreads) GdpChunkPrefillKernel(
    const void* __restrict__ in, const float* __restrict__ beta,
    const float* __restrict__ g, const float* __restrict__ gate,
    const float* __restrict__ norm_w, float* __restrict__ state,
    float* __restrict__ o, float* __restrict__ epi, std::uint32_t steps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int half = lane >> 4;
  const int vtile = wave >> 1;
  const int khalf = wave & 1;
  const int h = static_cast<int>(blockIdx.x);
  const int val = 16 * vtile + (lane & 15);
  const std::uint32_t chunks = (steps + kC2Steps - 1) / kC2Steps;

  __shared__ GdpChunkPrefillLds lds;
  const __half* kh_p = &lds.kh[0][0];
  const __half* qh_p = &lds.qh[0][0];
  const __half* kt_p = &lds.kt[0][0];
  const __half* pm_p = &lds.pm[0][0];
  const float q_scale = rsqrtf(static_cast<float>(kGdpKeyDim));
  // This head's packed planes: q rows per token, k and v rows per step.
  const float* __restrict__ mixed = static_cast<const float*>(in);
  const __half* __restrict__ packed = static_cast<const __half*>(in);
  const std::uint32_t tokens = steps / 3u;
  const __half* __restrict__ qp =
      packed + static_cast<std::size_t>(h) * tokens * kGdpKeyDim;
  const __half* __restrict__ kp =
      packed + static_cast<std::size_t>(kGdpHeads) * tokens * kGdpKeyDim +
      static_cast<std::size_t>(h) * steps * kGdpKeyDim;
  const float* __restrict__ vp =
      reinterpret_cast<const float*>(
          packed + static_cast<std::size_t>(kGdpHeads) * tokens * kGdpKeyDim +
          static_cast<std::size_t>(kGdpHeads) * steps * kGdpKeyDim) +
      static_cast<std::size_t>(h) * steps * kGdpValueDim;

  v8f st[kPrefillTiles];
#pragma unroll
  for (int jl = 0; jl < kPrefillTiles; ++jl) {
    const int jb = kPrefillTiles * khalf + jl;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 16 * jb + 2 * e + half;
      st[jl][e] = state[(static_cast<std::size_t>(h) * kGdpValueDim + val) *
                            kGdpKeyDim +
                        key];
    }
  }

  // The next chunk's K and q rows ride in registers across the chunk
  // loop, so their global latency overlaps the current chunk's work. Each
  // lane holds four packed halves (one uint2) per row.
  uint2 kreg[4];
  uint2 qreg[4];
  #pragma unroll
  for (int r0 = 0; r0 < 4; ++r0) {
    const int r = 4 * wave + r0;
    const std::uint32_t step = 0u + static_cast<std::uint32_t>(r);
    uint2 kv = {0u, 0u};
    uint2 qv = {0u, 0u};
    if (step < steps) {
      kv = LoadKRow4<kPacked>(mixed, kp, step, h, lane);
      if ((step % 3u) == 2u) {
        qv = LoadQRow4<kPacked>(mixed, qp, step, h, lane);
      }
    }
    kreg[r0] = kv;
    qreg[r0] = qv;
  }

  for (std::uint32_t c = 0; c < chunks; ++c) {
    const std::uint32_t base = c * kC2Steps;
    const int nvalid = static_cast<int>(
        steps - base < static_cast<std::uint32_t>(kC2Steps)
            ? steps - base
            : static_cast<std::uint32_t>(kC2Steps));
    const int phase = static_cast<int>((2u + 3u - (base % 3u)) % 3u);
    const int nslots =
        nvalid > phase ? (nvalid - 1 - phase) / 3 + 1 : 0;

    for (int i = tid; i < kC2Slots * kKhPitch; i += kPrefillThreads) {
      (&lds.qh[0][0])[i] = HalfZero();
    }
    if (wave == 0) {
      for (int s = lane; s < kC2Slots; s += kWarpSize) {
        lds.row_of_slot[s] = s < nslots ? phase + 3 * s : -1;
      }
    }
    LdsSync();

    // K and q rows: this chunk's prefetched rows go to LDS, then the
    // next chunk's rows are issued.
#pragma unroll
    for (int r0 = 0; r0 < 4; ++r0) {
      const int r = 4 * wave + r0;
      *reinterpret_cast<uint2*>(&lds.kh[r][4 * lane]) = kreg[r0];
      const std::uint32_t step = base + static_cast<std::uint32_t>(r);
      if (step < steps && (step % 3u) == 2u) {
        // q rows stay unscaled in F16 (one rounding); the 1/sqrt(128)
        // output scale is applied once, in F32, at the o store below,
        // since everything between is linear in q.
        const int slot = (r - phase) / 3;
        *reinterpret_cast<uint2*>(&lds.qh[slot][4 * lane]) = qreg[r0];
      }
    }
    if (c + 1 < chunks) {
      #pragma unroll
      for (int r0 = 0; r0 < 4; ++r0) {
        const int r = 4 * wave + r0;
        const std::uint32_t step = (base + kC2Steps) + static_cast<std::uint32_t>(r);
        uint2 kv = {0u, 0u};
        uint2 qv = {0u, 0u};
        if (step < steps) {
          kv = LoadKRow4<kPacked>(mixed, kp, step, h, lane);
          if ((step % 3u) == 2u) {
            qv = LoadQRow4<kPacked>(mixed, qp, step, h, lane);
          }
        }
        kreg[r0] = kv;
        qreg[r0] = qv;
      }
    }
    // The value rows are fetched here so the global latency overlaps
    // the WY build and the state reads below.
    float vreg[kC2Blocks * 8];
#pragma unroll
    for (int idx = 0; idx < kC2Blocks * 8; ++idx) {
      const int rl = 2 * (idx & 7) + half;
      const std::uint32_t step =
          base + 16 * static_cast<std::uint32_t>(idx >> 3) +
          static_cast<std::uint32_t>(rl);
      float v = 0.f;
      if (step < steps) {
        v = LoadV1<kPacked>(mixed, vp, step, h, val);
      }
      vreg[idx] = v;
    }
    for (int r = tid; r < kC2Steps; r += kPrefillThreads) {
      const std::uint32_t step = base + static_cast<std::uint32_t>(r);
      float b = 0.f;
      if (step < steps) {
        const std::uint32_t token = step / 3u;
        const std::uint32_t sub = step % 3u;
        b = beta[static_cast<std::size_t>(token) * kGdpBetaWidth +
                 static_cast<std::size_t>(sub) * kGdpHeads + h];
      }
      lds.bet[r] = b;
    }
    if (wave == 0) {
      const std::uint32_t step = base + static_cast<std::uint32_t>(lane);
      float p = 0.f;
      if (step < steps && (step % 3u) == 0u) {
        p = g[static_cast<std::size_t>(step / 3u) * kGdpHeads + h];
      }
#pragma unroll
      for (int s = 1; s <= 16; s <<= 1) {
        const float y = __shfl_up(p, s, 32);
        if (lane >= s) p += y;
      }
      lds.lsum[lane] = p;
    }
    LdsSync();
    for (int r = tid; r < kC2Steps; r += kPrefillThreads) {
      const float l = lds.lsum[r];
      lds.gam[r] = __expf(l);
      lds.wgt[r] = __expf(lds.lsum[kC2Steps - 1] - l);
    }
    {
      const int key = tid & 127;
      const int s0 = (tid >> 7) * 16;
      DsWrite8(&lds.kt[key][s0], lds.kh[s0 + 0][key], lds.kh[s0 + 1][key],
               lds.kh[s0 + 2][key], lds.kh[s0 + 3][key],
               lds.kh[s0 + 4][key], lds.kh[s0 + 5][key],
               lds.kh[s0 + 6][key], lds.kh[s0 + 7][key]);
      DsWrite8(&lds.kt[key][s0 + 8], lds.kh[s0 + 8][key],
               lds.kh[s0 + 9][key], lds.kh[s0 + 10][key],
               lds.kh[s0 + 11][key], lds.kh[s0 + 12][key],
               lds.kh[s0 + 13][key], lds.kh[s0 + 14][key],
               lds.kh[s0 + 15][key]);
    }

    for (int b = wave; b < kC2Ablocks; b += kPrefillWaves) {
      int bi = 0;
      int bj = b;
      while (bj > bi) {
        ++bi;
        bj -= bi;
      }
      v8f acc = Zero8();
#pragma clang loop unroll(disable)
      for (int jb = 0; jb < kKeyTiles; ++jb) {
        const v16h fa = LoadA(kh_p, 16 * bi, 16 * jb, kKhPitch);
        const v16h fb = LoadA(kh_p, 16 * bj, 16 * jb, kKhPitch);
        acc = ChunkWmma(fa, fb, acc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tr = 2 * e + half;
        const int tc = lane & 15;
        const int gr = 16 * bi + tr;
        const int gc = 16 * bj + tc;
        const float value =
            lds.bet[gr] * __expf(lds.lsum[gr] - lds.lsum[gc]) * acc[e];
        if (bi == bj) {
          lds.af[bi][tr][tc] = tc < tr ? value : 0.f;
        } else {
          lds.lm[0][tr][tc] = __float2half(-value);
        }
      }
    }
    // P needs only K, q and the decay prefix, so two waves build it
    // beside the A blocks instead of after the substitution.
    if (wave == 3 || wave == 4) {
      const int p = wave - 3;
      v8f acc = Zero8();
#pragma clang loop unroll(disable)
      for (int jb = 0; jb < kKeyTiles; ++jb) {
        acc = ChunkWmma(LoadA(qh_p, 0, 16 * jb, kKhPitch),
                        LoadA(kh_p, 16 * p, 16 * jb, kKhPitch), acc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int slot = 2 * e + half;
        const int s_row = 16 * p + (lane & 15);
        const int row_c = lds.row_of_slot[slot];
        float value = 0.f;
        if (row_c >= s_row) {
          value = __expf(lds.lsum[row_c] - lds.lsum[s_row]) * acc[e];
        }
        lds.pm[slot][s_row] = __float2half(value);
      }
    }
    LdsSync();
    if (lane < 16 && wave < kC2Blocks) {
      SolveDiag(&lds.af[wave][0][0], &lds.tm[wave][0][0], lane);
    }
    LdsSync();
    // Partial state reads over this wave's key half, then the pair sum.
    v8f accx[kC2Blocks];
    v8f yc = Zero8();
#pragma unroll
    for (int i = 0; i < kC2Blocks; ++i) accx[i] = Zero8();
#pragma unroll
    for (int jl = 0; jl < kPrefillTiles; ++jl) {
      const int jb = kPrefillTiles * khalf + jl;
      const v16h sb = ToB(st[jl]);
      accx[0] = ChunkWmma(LoadA(kh_p, 0, 16 * jb, kKhPitch), sb, accx[0]);
      accx[1] = ChunkWmma(LoadA(kh_p, 16, 16 * jb, kKhPitch), sb, accx[1]);
      yc = ChunkWmma(LoadA(qh_p, 0, 16 * jb, kKhPitch), sb, yc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      lds.red[wave][0][e][lane] = accx[0][e];
      lds.red[wave][1][e][lane] = accx[1][e];
      lds.red[wave][2][e][lane] = yc[e];
    }
    LdsSync();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      accx[0][e] += lds.red[wave ^ 1][0][e][lane];
      accx[1][e] += lds.red[wave ^ 1][1][e][lane];
      yc[e] += lds.red[wave ^ 1][2][e][lane];
    }

    v8f u[kC2Blocks];
#pragma unroll
    for (int i = 0; i < kC2Blocks; ++i) {
      v8f yt;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rl = 2 * e + half;
        yt[e] = lds.bet[16 * i + rl] *
                (vreg[8 * i + e] - lds.gam[16 * i + rl] * accx[i][e]);
      }
      v8f sum = yt;
      if (i > 0) {
        sum = ChunkWmma(LoadA(&lds.lm[0][0][0], 0, 0, kQtPitch), ToB(u[0]),
                        sum);
      }
      u[i] = ChunkWmma(LoadA(&lds.tm[i][0][0], 0, 0, kQtPitch), ToB(sum),
                       Zero8());
    }

    {
      v8f acc;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int slot = 2 * e + half;
        const int row_c = lds.row_of_slot[slot];
        acc[e] = row_c >= 0 ? lds.gam[row_c] * yc[e] : 0.f;
      }
#pragma unroll
      for (int sb = 0; sb < kC2Blocks; ++sb) {
        acc = ChunkWmma(LoadA(pm_p, 0, 16 * sb, kC2PmPitch), ToB(u[sb]),
                        acc);
      }
      if (khalf == 0) {
        // Gated values staged in the dead kh bytes for the epilogue below:
        // [slot][64] floats; kh's last reader was the state read, separated
        // from here by the reduction barrier.
        float* stage = reinterpret_cast<float*>(&lds.kh[0][0]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int slot = 2 * e + half;
          const int row_c = lds.row_of_slot[slot];
          if (row_c >= 0) {
            const std::uint32_t step =
                base + static_cast<std::uint32_t>(row_c);
            const std::uint32_t token = step / 3u;
            const float ov = acc[e] * q_scale;
            if (o != nullptr) {
              o[(static_cast<std::size_t>(token) * kGdpHeads + h) *
                    kGdpValueDim +
                val] = ov;
            }
            if (epi != nullptr) {
              stage[slot * kGdpValueDim + val] = ov;
            }
          }
        }
      }
    }
    // Fused epilogue, gate half: each wave prefetches silu(gate) for the two
    // slots it will normalise after the state update, so the global latency
    // hides under the update's multiplies.
    float greg[4] = {0.f, 0.f, 0.f, 0.f};
    if (epi != nullptr) {
#pragma unroll
      for (int s0 = 0; s0 < 2; ++s0) {
        const int slot = wave + 8 * s0;
        const int row_c = lds.row_of_slot[slot];
        if (row_c >= 0) {
          const std::uint32_t step =
              base + static_cast<std::uint32_t>(row_c);
          const std::uint32_t token = step / 3u;
          const float* grow = gate + static_cast<std::size_t>(token) *
                                         kGdpGateWidth +
                                     h * kGdpValueDim;
          greg[2 * s0] = SiluF(grow[lane]);
          greg[2 * s0 + 1] = SiluF(grow[kWarpSize + lane]);
        }
      }
    }

    const float scale = lds.gam[kC2Steps - 1];
    const v16h bw0 = WeightB(&lds.wgt[0], u[0]);
    const v16h bw1 = WeightB(&lds.wgt[16], u[1]);
#pragma unroll
    for (int jl = 0; jl < kPrefillTiles; ++jl) {
      const int jb = kPrefillTiles * khalf + jl;
      v8f tile = st[jl];
#pragma unroll
      for (int e = 0; e < 8; ++e) tile[e] *= scale;
      tile = ChunkWmma(LoadA(kt_p, 16 * jb, 0, kC2KtPitch), bw0, tile);
      tile = ChunkWmma(LoadA(kt_p, 16 * jb, 16, kC2KtPitch), bw1, tile);
      st[jl] = tile;
    }
    LdsSync();
    // Fused epilogue, norm half: per-slot RMSNorm over the 64 staged
    // values (visible after the barrier above), then the ssm_norm scale.
    if (epi != nullptr) {
      float* stage = reinterpret_cast<float*>(&lds.kh[0][0]);
#pragma unroll
      for (int s0 = 0; s0 < 2; ++s0) {
        const int slot = wave + 8 * s0;
        // Wave zero can populate the next chunk's slot map after
        // the last barrier. Derive this slot from current-chunk values
        // so slower waves cannot observe the next phase or tail length.
        const int row_c = slot < nslots ? phase + 3 * slot : -1;
        if (row_c >= 0) {
          const std::uint32_t step =
              base + static_cast<std::uint32_t>(row_c);
          const std::uint32_t token = step / 3u;
          const float a = stage[slot * kGdpValueDim + lane] * greg[2 * s0];
          const float b =
              stage[slot * kGdpValueDim + kWarpSize + lane] * greg[2 * s0 + 1];
          const float scale =
              rsqrtf(WaveSum(a * a + b * b) / kGdpValueDim + 1e-5f);
          float* dst = epi + static_cast<std::size_t>(token) * kGdpGateWidth +
                       h * kGdpValueDim;
          dst[lane] = a * scale * norm_w[h * kGdpValueDim + lane];
          dst[kWarpSize + lane] =
              b * scale * norm_w[h * kGdpValueDim + kWarpSize + lane];
        }
      }
    }
  }

#pragma unroll
  for (int jl = 0; jl < kPrefillTiles; ++jl) {
    const int jb = kPrefillTiles * khalf + jl;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 16 * jb + 2 * e + half;
      state[(static_cast<std::size_t>(h) * kGdpValueDim + val) * kGdpKeyDim +
            key] = st[jl][e];
    }
  }
}

#undef COL_SET

}  // namespace

void GdpChunkPrefillLauncher(const __half* packed, const float* beta,
                             const float* g, const float* gate,
                             const float* norm_w, float* state, float* o,
                             float* epi, int tokens, hipStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  const std::uint32_t steps = static_cast<std::uint32_t>(tokens) * 3u;
  GdpChunkPrefillKernel<true><<<kGdpHeads, kPrefillThreads, 0, stream>>>(
      packed, beta, g, gate, norm_w, state, o, epi, steps);
  CheckLaunch("GdpChunkPrefill");
}

void GdpChunkPrefillLauncher(const float* mixed, const float* beta,
                             const float* g, float* state, float* o,
                             int tokens, hipStream_t stream) {
  if (tokens <= 0) {
    return;
  }
  const std::uint32_t steps = static_cast<std::uint32_t>(tokens) * 3u;
  GdpChunkPrefillKernel<false><<<kGdpHeads, kPrefillThreads, 0, stream>>>(
      mixed, beta, g, nullptr, nullptr, state, o, nullptr, steps);
  CheckLaunch("GdpChunkPrefill");
}

/// Verify-rollback state copies: the gated-delta-product recurrent states of
/// all blocks and the residual streams live in separate buffers, so a verify
/// pass snapshots them into one contiguous buffer before the trunk runs and
/// restores them from it on a rejected pass. One launch per direction keeps
/// the small per-block copies off the host path.
namespace {

constexpr std::uint32_t kSnapshotThreads = 256;
constexpr std::uint32_t kSnapshotBlocks = 320;

__global__ void GdpSnapshotCopyKernel(float* const* conv_ptrs,
                                      float* const* delta_ptrs,
                                      const float* streams, float* snapshot,
                                      std::uint32_t blocks,
                                      std::uint32_t conv_vecs,
                                      std::uint32_t delta_vecs,
                                      std::uint32_t stream_vecs) {
  const std::uint32_t stride = blockDim.x * gridDim.x;
  const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  float4* dst = reinterpret_cast<float4*>(snapshot);
  const float4* src_streams = reinterpret_cast<const float4*>(streams);
  std::size_t off = 0;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const float4* src =
        reinterpret_cast<const float4*>(conv_ptrs[b]);
    for (std::uint32_t i = tid; i < conv_vecs; i += stride) {
      dst[off + i] = src[i];
    }
    off += conv_vecs;
    src = reinterpret_cast<const float4*>(delta_ptrs[b]);
    for (std::uint32_t i = tid; i < delta_vecs; i += stride) {
      dst[off + i] = src[i];
    }
    off += delta_vecs;
  }
  for (std::uint32_t i = tid; i < stream_vecs; i += stride) {
    dst[off + i] = src_streams[i];
  }
}

__global__ void GdpSnapshotRestoreKernel(float* const* conv_ptrs,
                                         float* const* delta_ptrs,
                                         float* streams,
                                         const float* snapshot,
                                         std::uint32_t blocks,
                                         std::uint32_t conv_vecs,
                                         std::uint32_t delta_vecs,
                                         std::uint32_t stream_vecs) {
  const std::uint32_t stride = blockDim.x * gridDim.x;
  const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const float4* src = reinterpret_cast<const float4*>(snapshot);
  float4* dst_streams = reinterpret_cast<float4*>(streams);
  std::size_t off = 0;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    float4* dst = reinterpret_cast<float4*>(conv_ptrs[b]);
    for (std::uint32_t i = tid; i < conv_vecs; i += stride) {
      dst[i] = src[off + i];
    }
    off += conv_vecs;
    dst = reinterpret_cast<float4*>(delta_ptrs[b]);
    for (std::uint32_t i = tid; i < delta_vecs; i += stride) {
      dst[i] = src[off + i];
    }
    off += delta_vecs;
  }
  for (std::uint32_t i = tid; i < stream_vecs; i += stride) {
    dst_streams[i] = src[off + i];
  }
}

}  // namespace

void GdpSnapshotCopyLauncher(float* const* conv_ptrs,
                             float* const* delta_ptrs, std::uint32_t blocks,
                             const float* streams, float* snapshot,
                             std::uint32_t conv_vecs,
                             std::uint32_t delta_vecs,
                             std::uint32_t stream_vecs,
                             hipStream_t stream) {
  if (blocks == 0) {
    return;
  }
  GdpSnapshotCopyKernel<<<kSnapshotBlocks, kSnapshotThreads, 0, stream>>>(
      conv_ptrs, delta_ptrs, streams, snapshot, blocks, conv_vecs, delta_vecs,
      stream_vecs);
  CheckLaunch("GdpSnapshotCopy");
}

void GdpSnapshotRestoreLauncher(float* const* conv_ptrs,
                                float* const* delta_ptrs, std::uint32_t blocks,
                                float* streams, const float* snapshot,
                                std::uint32_t conv_vecs,
                                std::uint32_t delta_vecs,
                                std::uint32_t stream_vecs,
                                hipStream_t stream) {
  if (blocks == 0) {
    return;
  }
  GdpSnapshotRestoreKernel<<<kSnapshotBlocks, kSnapshotThreads, 0, stream>>>(
      conv_ptrs, delta_ptrs, streams, snapshot, blocks, conv_vecs, delta_vecs,
      stream_vecs);
  CheckLaunch("GdpSnapshotRestore");
}

}  // namespace superroc::models::nemochonk::rocm
