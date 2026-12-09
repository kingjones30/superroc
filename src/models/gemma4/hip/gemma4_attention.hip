// gemma4_attention.hip — implementations of gemma4_attention.hpp.
//
// Kernels:
//   QkNormRopeKernel  per-head RMS norm, RoPE and the F16 cache write of a
//                     sliding block (q, k, v) or a full block (q, V-hat).
//   FullDecodeKernel  one query row over a full block's V-hat plane, K formed
//                     on read (layout L1), split over the keys.
//   SlidingDecodeKernel  one query row over a sliding block's ring window,
//                     split over the keys.
//   CombineKernel     merges the split partials (max, sum, accumulator).
//
// Wave size 32 (the default of gfx1151). Every reduction has one fixed order
// per kernel and shape, so a launch gives the same bits on every run.
//
// RoPE angles follow the running-product rule of the reference forward:
// theta_0 = position, theta_{i+1} = theta_i * base^(-2 / head_dim) in f32,
// angle_i = theta_i / factor_i; base^(-2 / head_dim) is computed on the host
// with the same expression as the reference. The rotation of a pair is
// (x0 cos - x1 sin, x0 sin + x1 cos) with every product rounded, without
// contraction, so every kernel that forms the same K gets the same bits.

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/models/gemma4/hip/gemma4_attention.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

constexpr int kWave = 32;

// A pair whose frequency factor exceeds 2^64 is applied as the identity: at
// every position below 2^24 its angle is below 2^-40, so cos is 1.0 in f32
// and the sin term is below 2^-40 of the partner value.
constexpr float kIdentityFactor = 18446744073709551616.0F;

constexpr std::uint32_t kFullDim = 512;
constexpr std::uint32_t kSlidingDim = 256;

// Full decode: each wave owns 4 query heads of one KV head; a lane owns
// dims [8 lane, 8 lane + 8) and [256 + 8 lane, 256 + 8 lane + 8), i.e. both
// halves of the RoPE pairs 8 lane .. 8 lane + 7.
constexpr int kFullHeadsPerWave = 4;
constexpr int kFullBatch = 2;                      // keys per score reduction
constexpr std::uint32_t kFullTableEntries = 2048;  // cos/sin pairs in LDS
constexpr std::uint32_t kFullMaxSplits = 128;
constexpr std::uint32_t kFullMinChunk = 64;

// Sliding decode: one wave per (split, KV head) with the 2 query heads of
// that KV head; a lane owns dims [8 lane, 8 lane + 8).
constexpr int kSlidingGroup = 2;
constexpr int kSlidingBatch = 8;
constexpr std::uint32_t kSlidingChunk = 64;

constexpr std::uint32_t kCombineThreads = 256;
constexpr std::uint32_t kMaxCombineSplits = 256;

[[nodiscard]] __host__ float ThetaScale(const Gemma4RopeParams& rope) {
  // The reference forward's expression, evaluated the same way.
  return std::pow(rope.base, -2.0F / static_cast<float>(rope.head_dim));
}

__device__ __forceinline__ float HalfBitsToFloat(std::uint32_t bits) {
  return __half2float(__ushort_as_half(static_cast<std::uint16_t>(bits)));
}

__device__ __forceinline__ std::uint32_t FloatToHalfBits(float x) {
  return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ void Unpack8(const uint4& u, float (&f)[8]) {
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = HalfBitsToFloat(w[i] & 0xFFFFU);
    f[2 * i + 1] = HalfBitsToFloat(w[i] >> 16);
  }
}

/// theta of pair `pair` at position `pos` by the running product.
__device__ __forceinline__ float RopeTheta(std::uint32_t pos,
                                           std::uint32_t pair,
                                           float theta_scale) {
  float theta = static_cast<float>(pos);
  for (std::uint32_t i = 0; i < pair; ++i) {
    theta = __fmul_rn(theta, theta_scale);
  }
  return theta;
}

/// (x0, x1) <- (x0 cs - x1 sn, x0 sn + x1 cs), every product rounded.
__device__ __forceinline__ void RotatePair(float& x0, float& x1, float cs,
                                           float sn) {
#pragma clang fp contract(off)
  const float a = x0 * cs - x1 * sn;
  const float b = x0 * sn + x1 * cs;
  x0 = a;
  x1 = b;
}

/// cos and sin of pair `pair`'s angle; (1, 0) for an identity pair.
__device__ __forceinline__ void PairCosSin(float theta, float factor, float& cs,
                                           float& sn) {
  if (factor > kIdentityFactor) {
    cs = 1.0F;
    sn = 0.0F;
    return;
  }
  const float angle = theta / factor;
  sincosf(angle, &sn, &cs);
}

/// Sum over the wave, the same bits in every lane.
__device__ __forceinline__ float WaveSum(float x) {
#pragma unroll
  for (int bit = 16; bit >= 1; bit >>= 1) {
    x += __shfl_xor(x, bit, kWave);
  }
  return x;
}

/// Reduce-scatter of kN per-lane partial sums over the wave. On return
/// lane l holds the full sum of entry l / (32 / kN) (the same bits in each
/// lane of that group).
template<int kN>
__device__ __forceinline__ float ReduceScatter(float (&v)[kN], int lane) {
  static_assert(kN >= 1 && kN <= kWave && (kN & (kN - 1)) == 0);
  int cnt = kN;
#pragma unroll
  for (int bit = 16; bit >= 1; bit >>= 1) {
    if (cnt > 1) {
      const int half = cnt / 2;
      const bool upper = (lane & bit) != 0;
#pragma unroll
      for (int i = 0; i < kN / 2; ++i) {
        if (i < half) {
          const float send = upper ? v[i] : v[i + half];
          const float keep = upper ? v[i + half] : v[i];
          v[i] = keep + __shfl_xor(send, bit, kWave);
        }
      }
      cnt = half;
    } else {
      v[0] += __shfl_xor(v[0], bit, kWave);
    }
  }
  return v[0];
}

__device__ __forceinline__ float ReadLane(float x, int lane) {
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), lane));
}

// ---------------------------------------------------------------------------
// q / k / v norm, RoPE and cache write.
// ---------------------------------------------------------------------------

struct NormRopeArgs {
  float* q;
  float* k;  // sliding: k projection; full: the K projection p (-> V-hat)
  float* v;  // sliding: v projection; full: null
  const float* q_norm;
  const float* k_norm;  // sliding k weight; full: null
  const float* factors;
  std::uint16_t* k_out;  // sliding ring K plane, full V-hat plane
  std::uint16_t* v_out;  // sliding ring V plane, full null
  float eps;
  float theta_scale;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t ring_rows;  // 0: plane rows = positions
  bool sliding;
};

/// One wave per (row, head item). Items of a row: q heads, then k heads
/// (sliding: norm with k_norm, RoPE, write K; full: weightless norm, write
/// V-hat), then (sliding only) v heads (weightless norm, write V).
/// kPairs = head_dim / 64 pairs per lane; a lane owns both halves of pairs
/// [kPairs lane, kPairs lane + kPairs).
template<int kPairs>
__global__ void __launch_bounds__(128) QkNormRopeKernel(const NormRopeArgs a) {
  constexpr std::uint32_t kDim = 64 * kPairs;
  constexpr std::uint32_t kHalf = kDim / 2;
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t wave = threadIdx.x / kWave;
  const std::uint32_t items_per_row =
      a.q_heads + a.kv_heads * (a.sliding ? 2U : 1U);
  const std::uint64_t item =
      static_cast<std::uint64_t>(blockIdx.x) * (blockDim.x / kWave) + wave;
  if (item >= static_cast<std::uint64_t>(a.n_rows) * items_per_row) {
    return;
  }
  const auto r = static_cast<std::uint32_t>(item / items_per_row);
  const auto it = static_cast<std::uint32_t>(item % items_per_row);
  const std::uint32_t pos = a.pos0 + r;

  float* src = nullptr;
  const float* w = nullptr;
  std::uint16_t* dst = nullptr;
  bool rope = false;
  std::uint32_t head = 0;
  if (it < a.q_heads) {
    head = it;
    src = a.q + (static_cast<std::size_t>(r) * a.q_heads + head) * kDim;
    w = a.q_norm;
    rope = true;
  } else if (it < a.q_heads + a.kv_heads) {
    head = it - a.q_heads;
    src = a.k + (static_cast<std::size_t>(r) * a.kv_heads + head) * kDim;
    w = a.k_norm;
    rope = a.sliding;
    dst = a.k_out;
  } else {
    head = it - a.q_heads - a.kv_heads;
    src = a.v + (static_cast<std::size_t>(r) * a.kv_heads + head) * kDim;
    dst = a.v_out;
  }

  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * kPairs;
  float lo[kPairs];
  float hi[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; i += 4) {
    const float4 x0 = *reinterpret_cast<const float4*>(src + d0 + i);
    const float4 x1 = *reinterpret_cast<const float4*>(src + kHalf + d0 + i);
    lo[i] = x0.x;
    lo[i + 1] = x0.y;
    lo[i + 2] = x0.z;
    lo[i + 3] = x0.w;
    hi[i] = x1.x;
    hi[i + 1] = x1.y;
    hi[i + 2] = x1.z;
    hi[i + 3] = x1.w;
  }

  float ss = 0.0F;
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    ss = __fadd_rn(ss, __fmul_rn(lo[i], lo[i]));
  }
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    ss = __fadd_rn(ss, __fmul_rn(hi[i], hi[i]));
  }
  ss = WaveSum(ss);
  const float mean = ss / static_cast<float>(kDim);
  const float scale = 1.0F / sqrtf(mean + a.eps);
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    lo[i] = __fmul_rn(lo[i], scale);
    hi[i] = __fmul_rn(hi[i], scale);
  }
  if (w != nullptr) {
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      lo[i] = __fmul_rn(lo[i], w[d0 + i]);
      hi[i] = __fmul_rn(hi[i], w[kHalf + d0 + i]);
    }
  }

  if (rope) {
    float theta = RopeTheta(pos, d0, a.theta_scale);
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      const float factor = a.factors != nullptr ? a.factors[d0 + i] : 1.0F;
      float cs = 1.0F;
      float sn = 0.0F;
      PairCosSin(theta, factor, cs, sn);
      if (factor <= kIdentityFactor) {
        RotatePair(lo[i], hi[i], cs, sn);
      }
      theta = __fmul_rn(theta, a.theta_scale);
    }
  }

#pragma unroll
  for (int i = 0; i < kPairs; i += 4) {
    *reinterpret_cast<float4*>(src + d0 + i) =
        make_float4(lo[i], lo[i + 1], lo[i + 2], lo[i + 3]);
    *reinterpret_cast<float4*>(src + kHalf + d0 + i) =
        make_float4(hi[i], hi[i + 1], hi[i + 2], hi[i + 3]);
  }

  if (dst != nullptr) {
    const std::uint32_t row = a.ring_rows != 0 ? pos % a.ring_rows : pos;
    std::uint16_t* out =
        dst + (static_cast<std::size_t>(row) * a.kv_heads + head) * kDim;
#pragma unroll
    for (int i = 0; i < kPairs; i += 4) {
      const uint2 l2 = make_uint2(
          FloatToHalfBits(lo[i]) | (FloatToHalfBits(lo[i + 1]) << 16),
          FloatToHalfBits(lo[i + 2]) | (FloatToHalfBits(lo[i + 3]) << 16));
      const uint2 h2 = make_uint2(
          FloatToHalfBits(hi[i]) | (FloatToHalfBits(hi[i + 1]) << 16),
          FloatToHalfBits(hi[i + 2]) | (FloatToHalfBits(hi[i + 3]) << 16));
      *reinterpret_cast<uint2*>(out + d0 + i) = l2;
      *reinterpret_cast<uint2*>(out + kHalf + d0 + i) = h2;
    }
  }
}

// ---------------------------------------------------------------------------
// Online softmax state of one wave: per head the running max, the running
// sum and the lane's accumulator slice.
// ---------------------------------------------------------------------------

/// Writes the wave's result: the normalized row when there is one split,
/// else the split's partial (acc, max, sum). A lane's slice is kSegs runs of
/// 8 dims at `off`.
template<int kHeads, int kSegs>
__device__ __forceinline__ void WriteSplit(
    const float (&acc)[kHeads][kSegs * 8], const float (&m)[kHeads],
    const float (&l)[kHeads], const std::uint32_t (&off)[kSegs],
    std::uint32_t head0, std::uint32_t q_heads, std::uint32_t dim,
    std::uint32_t split, std::uint32_t n_splits, int lane, float* out,
    float* part_acc, float* part_ml) {
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    const std::uint32_t qh = head0 + static_cast<std::uint32_t>(h);
    float* dst = nullptr;
    float mul = 1.0F;
    if (n_splits == 1) {
      dst = out + static_cast<std::size_t>(qh) * dim;
      mul = 1.0F / l[h];
    } else {
      const std::size_t slot = static_cast<std::size_t>(split) * q_heads + qh;
      dst = part_acc + slot * dim;
      if (lane == 0) {
        part_ml[slot * 2] = m[h];
        part_ml[slot * 2 + 1] = l[h];
      }
    }
#pragma unroll
    for (int s = 0; s < kSegs; ++s) {
      const int b = s * 8;
      *reinterpret_cast<float4*>(dst + off[s]) =
          make_float4(acc[h][b] * mul, acc[h][b + 1] * mul, acc[h][b + 2] * mul,
                      acc[h][b + 3] * mul);
      *reinterpret_cast<float4*>(dst + off[s] + 4) =
          make_float4(acc[h][b + 4] * mul, acc[h][b + 5] * mul,
                      acc[h][b + 6] * mul, acc[h][b + 7] * mul);
    }
  }
}

// ---------------------------------------------------------------------------
// Shared pieces of the attention kernels.
// ---------------------------------------------------------------------------

/// Number of leading pairs that rotate: 1 + the last pair whose factor is not
/// above kIdentityFactor (all pairs without factors). Block-wide; every
/// thread returns the same value.
__device__ std::uint32_t RotatingPairs(const float* factors, std::uint32_t half,
                                       int* s_rot) {
  if (threadIdx.x == 0) {
    *s_rot = factors == nullptr ? static_cast<int>(half) : 0;
  }
  __syncthreads();
  if (factors != nullptr) {
    for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
      if (!(factors[i] > kIdentityFactor)) {
        atomicMax(s_rot, static_cast<int>(i + 1));
      }
    }
  }
  __syncthreads();
  return static_cast<std::uint32_t>(*s_rot);
}

/// Keys per tile so that tile x rot cos/sin pairs fit the LDS table.
__device__ __forceinline__ std::uint32_t TileKeys(std::uint32_t rot) {
  std::uint32_t tk = 32;
  while (rot != 0 && tk * rot > kFullTableEntries) {
    tk /= 2;
  }
  return tk;
}

/// table[k * rot + p] = (cos, sin) of pair p at position tb + k for the keys
/// tb .. te - 1 (te - tb <= tk). Thread t owns key t % tk and a contiguous
/// range of pairs, so its running product starts once.
__device__ void FillRopeTable(float2* table, std::uint32_t tb, std::uint32_t te,
                              std::uint32_t tk, std::uint32_t rot,
                              const float* factors, float theta_scale) {
  if (rot == 0) {
    return;
  }
  const std::uint32_t ranges = blockDim.x / tk;
  const std::uint32_t range = (rot + ranges - 1) / ranges;
  const std::uint32_t kk = threadIdx.x % tk;
  const std::uint32_t p_begin = (threadIdx.x / tk) * range;
  const std::uint32_t p_end = min(p_begin + range, rot);
  const std::uint32_t t = tb + kk;
  if (t >= te || p_begin >= p_end) {
    return;
  }
  float theta = RopeTheta(t, p_begin, theta_scale);
  for (std::uint32_t p = p_begin; p < p_end; ++p) {
    const float factor = factors != nullptr ? factors[p] : 1.0F;
    float cs = 1.0F;
    float sn = 0.0F;
    PairCosSin(theta, factor, cs, sn);
    table[kk * rot + p] = make_float2(cs, sn);
    theta = __fmul_rn(theta, theta_scale);
  }
}

/// K of one full-block key on a lane's 16 dims (layout L1): f32(V-hat) *
/// k_norm, then the rotation of the lane's pairs below `rot` with the key's
/// table row `tr`. Every K read of a full block goes through this function.
__device__ __forceinline__ void FormFullKey(const uint4& vlo, const uint4& vhi,
                                            const float (&kn)[16],
                                            const float2* tr, std::uint32_t d0,
                                            std::uint32_t rot, float (&kl)[8],
                                            float (&kh)[8]) {
  Unpack8(vlo, kl);
  Unpack8(vhi, kh);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    kl[e] = __fmul_rn(kl[e], kn[e]);
    kh[e] = __fmul_rn(kh[e], kn[8 + e]);
  }
  if (d0 < rot) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      if (d0 + e < rot) {
        const float2 c = tr[d0 + e];
        RotatePair(kl[e], kh[e], c.x, c.y);
      }
    }
  }
}

/// Partial q . k of kH heads over a lane's kD dims, into part[0 .. kH).
template<int kH, int kD>
__device__ __forceinline__ void PartialDots(const float (&q)[kH][kD],
                                            const float (&k)[kD], float* part) {
#pragma unroll
  for (int h = 0; h < kH; ++h) {
    float s = 0.0F;
#pragma unroll
    for (int e = 0; e < kD; ++e) {
      s = fmaf(q[h][e], k[e], s);
    }
    part[h] = s;
  }
}

/// Wave-wide scores from per-lane partials: sc[i] = sum over lanes of
/// part[i], the same bits in every lane.
template<int kN>
__device__ __forceinline__ void WaveScores(float (&part)[kN], int lane,
                                           float (&sc)[kN]) {
  ReduceScatter<kN>(part, lane);
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    sc[i] = ReadLane(part[0], i * (kWave / kN));
  }
}

/// Online softmax step over kB keys: sc[j * kH + h] is the score of key j
/// for head h (-inf for a masked key), vf[j] the key's value slice.
template<int kH, int kB, int kD>
__device__ __forceinline__ void OnlineUpdate(const float (&sc)[kH * kB],
                                             const float (&vf)[kB][kD],
                                             float (&m)[kH], float (&l)[kH],
                                             float (&acc)[kH][kD]) {
#pragma unroll
  for (int h = 0; h < kH; ++h) {
    float mx = m[h];
#pragma unroll
    for (int j = 0; j < kB; ++j) {
      mx = fmaxf(mx, sc[j * kH + h]);
    }
    if (mx == -INFINITY) {
      continue;  // every key of the batch masked and nothing seen yet
    }
    const float alpha = expf(m[h] - mx);
    float p[kB];
    float psum = 0.0F;
#pragma unroll
    for (int j = 0; j < kB; ++j) {
      p[j] = expf(sc[j * kH + h] - mx);
      psum += p[j];
    }
    l[h] = l[h] * alpha + psum;
    m[h] = mx;
#pragma unroll
    for (int e = 0; e < kD; ++e) {
      float x = acc[h][e] * alpha;
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        x = fmaf(p[j], vf[j][e], x);
      }
      acc[h][e] = x;
    }
  }
}

template<int kH, int kD>
__device__ __forceinline__ void InitState(float (&m)[kH], float (&l)[kH],
                                          float (&acc)[kH][kD]) {
#pragma unroll
  for (int h = 0; h < kH; ++h) {
    m[h] = -INFINITY;
    l[h] = 0.0F;
#pragma unroll
    for (int e = 0; e < kD; ++e) {
      acc[h][e] = 0.0F;
    }
  }
}

/// q of kH heads from head0 on a lane's slice: 8 dims at d0 and, for the
/// full head, 8 more at d0 + 256.
template<int kH, int kD>
__device__ __forceinline__ void LoadQ(const float* q, std::uint32_t head0,
                                      std::uint32_t dim, std::uint32_t d0,
                                      float (&out)[kH][kD]) {
#pragma unroll
  for (int h = 0; h < kH; ++h) {
    const float* qr = q + static_cast<std::size_t>(head0 + h) * dim;
#pragma unroll
    for (int s = 0; s < kD / 8; ++s) {
      const float* src = qr + d0 + static_cast<std::uint32_t>(s) * (dim / 2);
      const float4 a0 = *reinterpret_cast<const float4*>(src);
      const float4 a1 = *reinterpret_cast<const float4*>(src + 4);
      out[h][8 * s] = a0.x;
      out[h][8 * s + 1] = a0.y;
      out[h][8 * s + 2] = a0.z;
      out[h][8 * s + 3] = a0.w;
      out[h][8 * s + 4] = a1.x;
      out[h][8 * s + 5] = a1.y;
      out[h][8 * s + 6] = a1.z;
      out[h][8 * s + 7] = a1.w;
    }
  }
}

template<int kB>
__device__ __forceinline__ void UnpackValues(const uint4 (&lo)[kB],
                                             const uint4 (&hi)[kB],
                                             float (&vf)[kB][16]) {
#pragma unroll
  for (int j = 0; j < kB; ++j) {
    float x[8];
    Unpack8(lo[j], x);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      vf[j][e] = x[e];
    }
    Unpack8(hi[j], x);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      vf[j][8 + e] = x[e];
    }
  }
}

// ---------------------------------------------------------------------------
// Full block decode (layout L1).
// ---------------------------------------------------------------------------

struct FullDecodeArgs {
  const float* q;
  const std::uint16_t* vhat;
  const float* k_norm;
  const float* factors;
  float* out;
  float* part_acc;
  float* part_ml;
  float theta_scale;
  std::uint32_t n_keys;
  std::uint32_t chunk;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
};

/// One query row over plane rows 0 .. n_keys - 1. Block = q_heads / 4 waves;
/// wave w owns query heads 4w .. 4w + 3 (one KV head); grid = key splits.
__global__ void __launch_bounds__(256)
    FullDecodeKernel(const FullDecodeArgs a) {
  constexpr int kH = kFullHeadsPerWave;
  constexpr int kB = kFullBatch;
  constexpr int kN = kH * kB;
  constexpr std::uint32_t kHalf = kFullDim / 2;
  __shared__ float2 table[kFullTableEntries];
  __shared__ int s_rot;

  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t wave = threadIdx.x / kWave;
  const std::uint32_t head0 = wave * kH;
  const std::uint32_t g = head0 / (a.q_heads / a.kv_heads);
  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * 8;

  const std::uint32_t rot = RotatingPairs(a.factors, kHalf, &s_rot);
  const std::uint32_t tk = TileKeys(rot);

  float q[kH][16];
  LoadQ<kH, 16>(a.q, head0, kFullDim, d0, q);
  float kn[16];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    kn[e] = a.k_norm[d0 + e];
    kn[8 + e] = a.k_norm[kHalf + d0 + e];
  }
  float m[kH];
  float l[kH];
  float acc[kH][16];
  InitState<kH, 16>(m, l, acc);

  const std::uint32_t t_begin = blockIdx.x * a.chunk;
  const std::uint32_t t_end = min(t_begin + a.chunk, a.n_keys);
  const std::size_t row_stride =
      static_cast<std::size_t>(a.kv_heads) * kFullDim;
  const std::uint16_t* plane = a.vhat + static_cast<std::size_t>(g) * kFullDim;

  for (std::uint32_t tb = t_begin; tb < t_end; tb += tk) {
    const std::uint32_t te = min(tb + tk, t_end);
    __syncthreads();
    FillRopeTable(table, tb, te, tk, rot, a.factors, a.theta_scale);
    __syncthreads();

    for (std::uint32_t kb = tb; kb < te; kb += kB) {
      uint4 vlo[kB];
      uint4 vhi[kB];
      float part[kN];
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        const std::uint32_t tt = min(kb + j, te - 1);
        const std::uint16_t* row = plane + tt * row_stride;
        vlo[j] = *reinterpret_cast<const uint4*>(row + d0);
        vhi[j] = *reinterpret_cast<const uint4*>(row + kHalf + d0);
        float k[16];
        float kl[8];
        float kh[8];
        FormFullKey(vlo[j], vhi[j], kn, table + (tt - tb) * rot, d0, rot, kl,
                    kh);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          k[e] = kl[e];
          k[8 + e] = kh[e];
        }
        PartialDots<kH, 16>(q, k, part + j * kH);
      }
      float sc[kN];
      WaveScores<kN>(part, lane, sc);
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        if (kb + j >= te) {
#pragma unroll
          for (int h = 0; h < kH; ++h) {
            sc[j * kH + h] = -INFINITY;
          }
        }
      }
      float vf[kB][16];
      UnpackValues<kB>(vlo, vhi, vf);
      OnlineUpdate<kH, kB, 16>(sc, vf, m, l, acc);
    }
  }

  const std::uint32_t off[2] = {d0, kHalf + d0};
  WriteSplit<kH, 2>(acc, m, l, off, head0, a.q_heads, kFullDim, blockIdx.x,
                    gridDim.x, lane, a.out, a.part_acc, a.part_ml);
}

// ---------------------------------------------------------------------------
// Full block prompt pass (layout L1).
// ---------------------------------------------------------------------------

constexpr std::uint32_t kFullPrefillWaves = 8;
constexpr std::uint32_t kFullTileKeys = 32;  // LDS rows of the V-hat tile

struct FullPrefillArgs {
  const float* q;
  const std::uint16_t* vhat;
  const float* k_norm;
  const float* factors;
  float* out;
  float theta_scale;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t rows_per_block;
};

/// Query rows pos0 + r0 .. of one KV head (grid.y), causal. A wave owns 4
/// query heads of one row; the block shares one LDS tile of V-hat rows and
/// one cos/sin table per tile of keys.
__global__ void __launch_bounds__(256)
    FullPrefillKernel(const FullPrefillArgs a) {
  constexpr int kH = kFullHeadsPerWave;
  constexpr int kB = kFullBatch;
  constexpr int kN = kH * kB;
  constexpr std::uint32_t kHalf = kFullDim / 2;
  constexpr std::uint32_t kRowVec = kFullDim / 8;  // uint4 per row
  __shared__ float2 table[kFullTableEntries];
  __shared__ uint4 tile[kFullTileKeys * kRowVec];
  __shared__ int s_rot;

  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t wave = threadIdx.x / kWave;
  const std::uint32_t group = a.q_heads / a.kv_heads;
  const std::uint32_t waves_per_row = group / kH;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t r = blockIdx.x * a.rows_per_block + wave / waves_per_row;
  const bool active = r < a.n_rows;
  const std::uint32_t head0 = g * group + (wave % waves_per_row) * kH;
  const std::uint32_t pos = a.pos0 + r;
  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * 8;

  const std::uint32_t rot = RotatingPairs(a.factors, kHalf, &s_rot);
  const std::uint32_t tk = min(TileKeys(rot), kFullTileKeys);

  float q[kH][16];
  float m[kH];
  float l[kH];
  float acc[kH][16];
  InitState<kH, 16>(m, l, acc);
  if (active) {
    LoadQ<kH, 16>(a.q + static_cast<std::size_t>(r) * a.q_heads * kFullDim,
                  head0, kFullDim, d0, q);
  }
  float kn[16];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    kn[e] = a.k_norm[d0 + e];
    kn[8 + e] = a.k_norm[kHalf + d0 + e];
  }

  const std::uint32_t last_row =
      min(blockIdx.x * a.rows_per_block + a.rows_per_block, a.n_rows) - 1;
  const std::uint32_t t_end = a.pos0 + last_row + 1;
  const std::size_t row_stride =
      static_cast<std::size_t>(a.kv_heads) * kFullDim;
  const std::uint16_t* plane = a.vhat + static_cast<std::size_t>(g) * kFullDim;

  for (std::uint32_t tb = 0; tb < t_end; tb += tk) {
    const std::uint32_t te = min(tb + tk, t_end);
    __syncthreads();
    FillRopeTable(table, tb, te, tk, rot, a.factors, a.theta_scale);
    for (std::uint32_t i = threadIdx.x; i < (te - tb) * kRowVec;
         i += blockDim.x) {
      const std::uint32_t key = i / kRowVec;
      tile[i] = *reinterpret_cast<const uint4*>(
          plane + (tb + key) * row_stride + (i % kRowVec) * 8);
    }
    __syncthreads();
    if (!active || tb > pos) {
      continue;
    }
    const std::uint32_t te_row = min(te, pos + 1);
    for (std::uint32_t kb = tb; kb < te_row; kb += kB) {
      uint4 vlo[kB];
      uint4 vhi[kB];
      float part[kN];
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        const std::uint32_t tt = min(kb + j, te_row - 1);
        const uint4* row = tile + (tt - tb) * kRowVec;
        vlo[j] = row[lane];
        vhi[j] = row[kRowVec / 2 + lane];
        float k[16];
        float kl[8];
        float kh[8];
        FormFullKey(vlo[j], vhi[j], kn, table + (tt - tb) * rot, d0, rot, kl,
                    kh);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          k[e] = kl[e];
          k[8 + e] = kh[e];
        }
        PartialDots<kH, 16>(q, k, part + j * kH);
      }
      float sc[kN];
      WaveScores<kN>(part, lane, sc);
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        if (kb + j >= te_row) {
#pragma unroll
          for (int h = 0; h < kH; ++h) {
            sc[j * kH + h] = -INFINITY;
          }
        }
      }
      float vf[kB][16];
      UnpackValues<kB>(vlo, vhi, vf);
      OnlineUpdate<kH, kB, 16>(sc, vf, m, l, acc);
    }
  }

  if (active) {
    const std::uint32_t off[2] = {d0, kHalf + d0};
    WriteSplit<kH, 2>(
        acc, m, l, off, head0, a.q_heads, kFullDim, 0, 1, lane,
        a.out + static_cast<std::size_t>(r) * a.q_heads * kFullDim, nullptr,
        nullptr);
  }
}

// ---------------------------------------------------------------------------
// Sliding block decode and prompt pass.
// ---------------------------------------------------------------------------

struct SlidingDecodeArgs {
  const float* q;
  const std::uint16_t* k;
  const std::uint16_t* v;
  float* out;
  float* part_acc;
  float* part_ml;
  std::uint32_t lo;      // first key position
  std::uint32_t n_keys;  // keys lo .. lo + n_keys - 1
  std::uint32_t chunk;
  std::uint32_t rows;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
};

/// One wave per (key split, KV head) with that KV head's 2 query heads.
__global__ void __launch_bounds__(32)
    SlidingDecodeKernel(const SlidingDecodeArgs a) {
  constexpr int kH = kSlidingGroup;
  constexpr int kB = kSlidingBatch;
  constexpr int kN = kH * kB;
  const int lane = static_cast<int>(threadIdx.x);
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t head0 = g * kH;
  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * 8;

  float q[kH][8];
  LoadQ<kH, 8>(a.q, head0, kSlidingDim, d0, q);
  float m[kH];
  float l[kH];
  float acc[kH][8];
  InitState<kH, 8>(m, l, acc);

  const std::uint32_t i_begin = blockIdx.x * a.chunk;
  const std::uint32_t i_end = min(i_begin + a.chunk, a.n_keys);
  const std::size_t row_stride =
      static_cast<std::size_t>(a.kv_heads) * kSlidingDim;
  const std::size_t head_off = static_cast<std::size_t>(g) * kSlidingDim + d0;

  for (std::uint32_t ib = i_begin; ib < i_end; ib += kB) {
    float vf[kB][8];
    float part[kN];
#pragma unroll
    for (int j = 0; j < kB; ++j) {
      const std::uint32_t ii = min(ib + j, i_end - 1);
      const std::uint32_t row = (a.lo + ii) % a.rows;
      const std::size_t off = row * row_stride + head_off;
      float kf[8];
      Unpack8(*reinterpret_cast<const uint4*>(a.k + off), kf);
      Unpack8(*reinterpret_cast<const uint4*>(a.v + off), vf[j]);
      PartialDots<kH, 8>(q, kf, part + j * kH);
    }
    float sc[kN];
    WaveScores<kN>(part, lane, sc);
#pragma unroll
    for (int j = 0; j < kB; ++j) {
      if (ib + j >= i_end) {
#pragma unroll
        for (int h = 0; h < kH; ++h) {
          sc[j * kH + h] = -INFINITY;
        }
      }
    }
    OnlineUpdate<kH, kB, 8>(sc, vf, m, l, acc);
  }

  const std::uint32_t off[1] = {d0};
  WriteSplit<kH, 1>(acc, m, l, off, head0, a.q_heads, kSlidingDim, blockIdx.x,
                    gridDim.x, lane, a.out, a.part_acc, a.part_ml);
}

constexpr std::uint32_t kSlidingPrefillRows = 8;  // one wave per row
constexpr std::uint32_t kSlidingTileKeys = 32;

struct SlidingPrefillArgs {
  const float* q;
  const std::uint16_t* k;
  const std::uint16_t* v;
  float* out;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t rows;
  std::uint32_t window;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
};

/// Query rows of one KV head (grid.y), 8 rows per block (one wave each, both
/// query heads of the KV head); the block shares LDS tiles of K and V rows
/// over the union of its rows' windows.
__global__ void __launch_bounds__(kSlidingPrefillRows* kWave)
    SlidingPrefillKernel(const SlidingPrefillArgs a) {
  constexpr int kH = kSlidingGroup;
  constexpr int kB = kSlidingBatch;
  constexpr int kN = kH * kB;
  constexpr std::uint32_t kRowVec = kSlidingDim / 8;  // uint4 per row
  __shared__ uint4 ktile[kSlidingTileKeys * kRowVec];
  __shared__ uint4 vtile[kSlidingTileKeys * kRowVec];

  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t wave = threadIdx.x / kWave;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t r0 = blockIdx.x * kSlidingPrefillRows;
  const std::uint32_t r = r0 + wave;
  const bool active = r < a.n_rows;
  const std::uint32_t pos = a.pos0 + r;
  const std::uint32_t lo_row = pos + 1 > a.window ? pos + 1 - a.window : 0;
  const std::uint32_t head0 = g * kH;
  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * 8;

  float q[kH][8];
  float m[kH];
  float l[kH];
  float acc[kH][8];
  InitState<kH, 8>(m, l, acc);
  if (active) {
    LoadQ<kH, 8>(a.q + static_cast<std::size_t>(r) * a.q_heads * kSlidingDim,
                 head0, kSlidingDim, d0, q);
  }

  const std::uint32_t first_pos = a.pos0 + r0;
  const std::uint32_t t_begin =
      first_pos + 1 > a.window ? first_pos + 1 - a.window : 0;
  const std::uint32_t t_end = a.pos0 + min(r0 + kSlidingPrefillRows, a.n_rows);
  const std::size_t row_stride =
      static_cast<std::size_t>(a.kv_heads) * kSlidingDim;

  for (std::uint32_t tb = t_begin; tb < t_end; tb += kSlidingTileKeys) {
    const std::uint32_t te = min(tb + kSlidingTileKeys, t_end);
    __syncthreads();
    for (std::uint32_t i = threadIdx.x; i < (te - tb) * kRowVec;
         i += blockDim.x) {
      const std::uint32_t key = i / kRowVec;
      const std::size_t off = ((tb + key) % a.rows) * row_stride +
                              static_cast<std::size_t>(g) * kSlidingDim +
                              (i % kRowVec) * 8;
      ktile[i] = *reinterpret_cast<const uint4*>(a.k + off);
      vtile[i] = *reinterpret_cast<const uint4*>(a.v + off);
    }
    __syncthreads();
    if (!active || tb > pos || te <= lo_row) {
      continue;
    }
    const std::uint32_t kb0 = max(tb, lo_row);
    const std::uint32_t te_row = min(te, pos + 1);
    for (std::uint32_t kb = kb0; kb < te_row; kb += kB) {
      float vf[kB][8];
      float part[kN];
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        const std::uint32_t tt = min(kb + j, te_row - 1);
        float kf[8];
        Unpack8(ktile[(tt - tb) * kRowVec + lane], kf);
        Unpack8(vtile[(tt - tb) * kRowVec + lane], vf[j]);
        PartialDots<kH, 8>(q, kf, part + j * kH);
      }
      float sc[kN];
      WaveScores<kN>(part, lane, sc);
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        if (kb + j >= te_row) {
#pragma unroll
          for (int h = 0; h < kH; ++h) {
            sc[j * kH + h] = -INFINITY;
          }
        }
      }
      OnlineUpdate<kH, kB, 8>(sc, vf, m, l, acc);
    }
  }

  if (active) {
    const std::uint32_t off[1] = {d0};
    WriteSplit<kH, 1>(
        acc, m, l, off, head0, a.q_heads, kSlidingDim, 0, 1, lane,
        a.out + static_cast<std::size_t>(r) * a.q_heads * kSlidingDim, nullptr,
        nullptr);
  }
}

// ---------------------------------------------------------------------------
// Split combine: out = sum_s e^(m_s - M) acc_s / sum_s e^(m_s - M) l_s.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kCombineThreads)
    CombineKernel(const float* __restrict__ part_acc,
                  const float* __restrict__ part_ml, std::uint32_t n_splits,
                  std::uint32_t q_heads, std::uint32_t dim,
                  float* __restrict__ out) {
  __shared__ float wts[kMaxCombineSplits];
  __shared__ float s_inv;
  const std::uint32_t h = blockIdx.x;
  float mx = -INFINITY;
  for (std::uint32_t s = 0; s < n_splits; ++s) {
    mx = fmaxf(mx, part_ml[(static_cast<std::size_t>(s) * q_heads + h) * 2]);
  }
  for (std::uint32_t s = threadIdx.x; s < n_splits; s += blockDim.x) {
    wts[s] =
        expf(part_ml[(static_cast<std::size_t>(s) * q_heads + h) * 2] - mx);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (std::uint32_t s = 0; s < n_splits; ++s) {
      sum = fmaf(wts[s],
                 part_ml[(static_cast<std::size_t>(s) * q_heads + h) * 2 + 1],
                 sum);
    }
    s_inv = 1.0F / sum;
  }
  __syncthreads();
  const float inv = s_inv;
  for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float x = 0.0F;
    for (std::uint32_t s = 0; s < n_splits; ++s) {
      x = fmaf(wts[s],
               part_acc[(static_cast<std::size_t>(s) * q_heads + h) * dim + d],
               x);
    }
    out[static_cast<std::size_t>(h) * dim + d] = x * inv;
  }
}

// ---------------------------------------------------------------------------
// Host side.
// ---------------------------------------------------------------------------

struct SplitPlan {
  std::uint32_t chunk;
  std::uint32_t splits;
};

[[nodiscard]] SplitPlan FullSplits(std::uint32_t n_keys) {
  std::uint32_t chunk = (n_keys + kFullMaxSplits - 1) / kFullMaxSplits;
  chunk = (chunk + 31U) / 32U * 32U;
  chunk = std::max(chunk, kFullMinChunk);
  return {chunk, (n_keys + chunk - 1) / chunk};
}

[[nodiscard]] SplitPlan SlidingSplits(std::uint32_t n_keys) {
  return {kSlidingChunk, (n_keys + kSlidingChunk - 1) / kSlidingChunk};
}

[[nodiscard]] std::size_t PartialBytes(std::uint32_t splits,
                                       std::uint32_t q_heads,
                                       std::uint32_t dim) {
  return static_cast<std::size_t>(splits) * q_heads * (dim + 2U) *
         sizeof(float);
}

[[nodiscard]] bool Aligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0;
}

[[nodiscard]] Gemma4Status LaunchStatus() {
  return hipGetLastError() == hipSuccess ? Gemma4Status::kOk
                                         : Gemma4Status::kLaunchFailed;
}

[[nodiscard]] bool RopeOk(const Gemma4RopeParams& rope, std::uint32_t dim) {
  return rope.head_dim == dim && rope.base > 1.0F && std::isfinite(rope.base);
}

Gemma4Status LaunchNormRope(const NormRopeArgs& a, std::uint32_t dim,
                            hipStream_t stream) {
  const std::uint64_t items = static_cast<std::uint64_t>(a.n_rows) *
                              (a.q_heads + a.kv_heads * (a.sliding ? 2U : 1U));
  constexpr std::uint32_t kWavesPerBlock = 4;
  const std::uint64_t blocks = (items + kWavesPerBlock - 1) / kWavesPerBlock;
  if (blocks > 0x7FFFFFFFULL) {
    return Gemma4Status::kBadArgument;
  }
  const dim3 grid(static_cast<unsigned>(blocks));
  const dim3 block(kWavesPerBlock * kWave);
  if (dim == kSlidingDim) {
    hipLaunchKernelGGL(QkNormRopeKernel<4>, grid, block, 0, stream, a);
  } else {
    hipLaunchKernelGGL(QkNormRopeKernel<8>, grid, block, 0, stream, a);
  }
  return LaunchStatus();
}

Gemma4Status LaunchCombine(float* part_acc, float* part_ml,
                           std::uint32_t splits, std::uint32_t q_heads,
                           std::uint32_t dim, float* out, hipStream_t stream) {
  hipLaunchKernelGGL(CombineKernel, dim3(q_heads), dim3(kCombineThreads), 0,
                     stream, part_acc, part_ml, splits, q_heads, dim, out);
  return LaunchStatus();
}

}  // namespace

Gemma4Status Gemma4QkNormRopeWriteSliding(
    float* q, float* k, float* v, const float* q_norm, const float* k_norm,
    float eps, const Gemma4RopeParams& rope, std::uint32_t pos0,
    std::uint32_t n_rows, std::uint32_t q_heads, const Gemma4RingView& ring,
    hipStream_t stream) {
  if (n_rows == 0) {
    return Gemma4Status::kOk;
  }
  if (q == nullptr || k == nullptr || v == nullptr || q_norm == nullptr ||
      k_norm == nullptr || ring.k == nullptr || ring.v == nullptr ||
      !Aligned16(q) || !Aligned16(k) || !Aligned16(v) || !Aligned16(ring.k) ||
      !Aligned16(ring.v) || ring.head_dim != kSlidingDim ||
      !RopeOk(rope, kSlidingDim) || ring.kv_heads == 0 || q_heads == 0 ||
      q_heads % ring.kv_heads != 0 || ring.window == 0 ||
      ring.rows < ring.window ||
      static_cast<std::uint64_t>(n_rows) + ring.window > ring.rows ||
      static_cast<std::uint64_t>(pos0) + n_rows > 0xFFFFFFFFULL ||
      !(eps > 0.0F)) {
    return Gemma4Status::kBadArgument;
  }
  NormRopeArgs a{};
  a.q = q;
  a.k = k;
  a.v = v;
  a.q_norm = q_norm;
  a.k_norm = k_norm;
  a.factors = rope.factors;
  a.k_out = ring.k;
  a.v_out = ring.v;
  a.eps = eps;
  a.theta_scale = ThetaScale(rope);
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.q_heads = q_heads;
  a.kv_heads = ring.kv_heads;
  a.ring_rows = ring.rows;
  a.sliding = true;
  return LaunchNormRope(a, kSlidingDim, stream);
}

Gemma4Status Gemma4QkNormRopeWriteFull(float* q, float* p, const float* q_norm,
                                       float eps, const Gemma4RopeParams& rope,
                                       std::uint32_t pos0, std::uint32_t n_rows,
                                       std::uint32_t q_heads,
                                       const Gemma4FullPlaneView& plane,
                                       hipStream_t stream) {
  if (n_rows == 0) {
    return Gemma4Status::kOk;
  }
  if (q == nullptr || p == nullptr || q_norm == nullptr ||
      plane.vhat == nullptr || !Aligned16(q) || !Aligned16(p) ||
      !Aligned16(plane.vhat) || plane.head_dim != kFullDim ||
      !RopeOk(rope, kFullDim) || plane.kv_heads == 0 || q_heads == 0 ||
      q_heads % plane.kv_heads != 0 ||
      static_cast<std::uint64_t>(pos0) + n_rows > plane.capacity ||
      !(eps > 0.0F)) {
    return Gemma4Status::kBadArgument;
  }
  NormRopeArgs a{};
  a.q = q;
  a.k = p;
  a.v = nullptr;
  a.q_norm = q_norm;
  a.k_norm = nullptr;
  a.factors = rope.factors;
  a.k_out = plane.vhat;
  a.v_out = nullptr;
  a.eps = eps;
  a.theta_scale = ThetaScale(rope);
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.q_heads = q_heads;
  a.kv_heads = plane.kv_heads;
  a.ring_rows = 0;
  a.sliding = false;
  return LaunchNormRope(a, kFullDim, stream);
}

std::size_t Gemma4AttnDecodeScratchBytes(std::uint32_t max_context,
                                         std::uint32_t q_heads) {
  const SplitPlan full = FullSplits(std::max(max_context, 1U));
  const SplitPlan sliding = SlidingSplits(1024);
  return std::max(PartialBytes(full.splits, q_heads, kFullDim),
                  PartialBytes(sliding.splits, q_heads, kSlidingDim));
}

Gemma4Status Gemma4AttnSlidingDecode(const float* q, const Gemma4RingView& ring,
                                     std::uint32_t pos, std::uint32_t q_heads,
                                     float* out, void* scratch,
                                     std::size_t scratch_bytes,
                                     hipStream_t stream) {
  if (q == nullptr || out == nullptr || ring.k == nullptr ||
      ring.v == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(ring.k) || !Aligned16(ring.v) ||
      ring.head_dim != kSlidingDim || ring.kv_heads == 0 ||
      q_heads != ring.kv_heads * kSlidingGroup || ring.window == 0 ||
      ring.rows < ring.window) {
    return Gemma4Status::kBadArgument;
  }
  const std::uint32_t lo = pos + 1 > ring.window ? pos + 1 - ring.window : 0;
  const std::uint32_t n_keys = pos + 1 - lo;
  const SplitPlan plan = SlidingSplits(n_keys);
  float* part_acc = nullptr;
  float* part_ml = nullptr;
  if (plan.splits > 1) {
    if (scratch == nullptr || !Aligned16(scratch) ||
        plan.splits > kMaxCombineSplits ||
        PartialBytes(plan.splits, q_heads, kSlidingDim) > scratch_bytes) {
      return Gemma4Status::kBadArgument;
    }
    part_acc = static_cast<float*>(scratch);
    part_ml = part_acc +
              static_cast<std::size_t>(plan.splits) * q_heads * kSlidingDim;
  }
  SlidingDecodeArgs a{};
  a.q = q;
  a.k = ring.k;
  a.v = ring.v;
  a.out = out;
  a.part_acc = part_acc;
  a.part_ml = part_ml;
  a.lo = lo;
  a.n_keys = n_keys;
  a.chunk = plan.chunk;
  a.rows = ring.rows;
  a.q_heads = q_heads;
  a.kv_heads = ring.kv_heads;
  hipLaunchKernelGGL(SlidingDecodeKernel, dim3(plan.splits, ring.kv_heads),
                     dim3(kWave), 0, stream, a);
  Gemma4Status st = LaunchStatus();
  if (st != Gemma4Status::kOk || plan.splits == 1) {
    return st;
  }
  return LaunchCombine(part_acc, part_ml, plan.splits, q_heads, kSlidingDim,
                       out, stream);
}

Gemma4Status Gemma4AttnSlidingPrefill(const float* q,
                                      const Gemma4RingView& ring,
                                      std::uint32_t pos0, std::uint32_t n_rows,
                                      std::uint32_t q_heads, float* out,
                                      hipStream_t stream) {
  if (n_rows == 0) {
    return Gemma4Status::kOk;
  }
  if (q == nullptr || out == nullptr || ring.k == nullptr ||
      ring.v == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(ring.k) || !Aligned16(ring.v) ||
      ring.head_dim != kSlidingDim || ring.kv_heads == 0 ||
      q_heads != ring.kv_heads * kSlidingGroup || ring.window == 0 ||
      static_cast<std::uint64_t>(n_rows) + ring.window > ring.rows ||
      static_cast<std::uint64_t>(pos0) + n_rows > 0xFFFFFFFFULL) {
    return Gemma4Status::kBadArgument;
  }
  SlidingPrefillArgs a{};
  a.q = q;
  a.k = ring.k;
  a.v = ring.v;
  a.out = out;
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.rows = ring.rows;
  a.window = ring.window;
  a.q_heads = q_heads;
  a.kv_heads = ring.kv_heads;
  const dim3 grid((n_rows + kSlidingPrefillRows - 1) / kSlidingPrefillRows,
                  ring.kv_heads);
  hipLaunchKernelGGL(SlidingPrefillKernel, grid,
                     dim3(kSlidingPrefillRows * kWave), 0, stream, a);
  return LaunchStatus();
}

Gemma4Status Gemma4AttnFullDecode(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos, std::uint32_t q_heads,
    float* out, void* scratch, std::size_t scratch_bytes, hipStream_t stream) {
  if (q == nullptr || out == nullptr || k_norm == nullptr ||
      plane.vhat == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(plane.vhat) || plane.head_dim != kFullDim ||
      !RopeOk(rope, kFullDim) || plane.kv_heads == 0 || q_heads == 0 ||
      q_heads % plane.kv_heads != 0 ||
      (q_heads / plane.kv_heads) % kFullHeadsPerWave != 0 ||
      q_heads / kFullHeadsPerWave * kWave > 256 || pos >= plane.capacity) {
    return Gemma4Status::kBadArgument;
  }
  const std::uint32_t n_keys = pos + 1;
  const SplitPlan plan = FullSplits(n_keys);
  float* part_acc = nullptr;
  float* part_ml = nullptr;
  if (plan.splits > 1) {
    if (scratch == nullptr || !Aligned16(scratch) ||
        plan.splits > kMaxCombineSplits ||
        PartialBytes(plan.splits, q_heads, kFullDim) > scratch_bytes) {
      return Gemma4Status::kBadArgument;
    }
    part_acc = static_cast<float*>(scratch);
    part_ml =
        part_acc + static_cast<std::size_t>(plan.splits) * q_heads * kFullDim;
  }
  FullDecodeArgs a{};
  a.q = q;
  a.vhat = plane.vhat;
  a.k_norm = k_norm;
  a.factors = rope.factors;
  a.out = out;
  a.part_acc = part_acc;
  a.part_ml = part_ml;
  a.theta_scale = ThetaScale(rope);
  a.n_keys = n_keys;
  a.chunk = plan.chunk;
  a.q_heads = q_heads;
  a.kv_heads = plane.kv_heads;
  hipLaunchKernelGGL(FullDecodeKernel, dim3(plan.splits),
                     dim3(q_heads / kFullHeadsPerWave * kWave), 0, stream, a);
  Gemma4Status st = LaunchStatus();
  if (st != Gemma4Status::kOk || plan.splits == 1) {
    return st;
  }
  return LaunchCombine(part_acc, part_ml, plan.splits, q_heads, kFullDim, out,
                       stream);
}

Gemma4Status Gemma4AttnFullPrefill(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos0, std::uint32_t n_rows,
    std::uint32_t q_heads, float* out, hipStream_t stream) {
  if (n_rows == 0) {
    return Gemma4Status::kOk;
  }
  if (q == nullptr || out == nullptr || k_norm == nullptr ||
      plane.vhat == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(plane.vhat) || plane.head_dim != kFullDim ||
      !RopeOk(rope, kFullDim) || plane.kv_heads == 0 || q_heads == 0 ||
      q_heads % plane.kv_heads != 0 ||
      (q_heads / plane.kv_heads) % kFullHeadsPerWave != 0 ||
      q_heads / plane.kv_heads / kFullHeadsPerWave > kFullPrefillWaves ||
      static_cast<std::uint64_t>(pos0) + n_rows > plane.capacity) {
    return Gemma4Status::kBadArgument;
  }
  const std::uint32_t waves_per_row =
      q_heads / plane.kv_heads / kFullHeadsPerWave;
  FullPrefillArgs a{};
  a.q = q;
  a.vhat = plane.vhat;
  a.k_norm = k_norm;
  a.factors = rope.factors;
  a.out = out;
  a.theta_scale = ThetaScale(rope);
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.q_heads = q_heads;
  a.kv_heads = plane.kv_heads;
  a.rows_per_block = kFullPrefillWaves / waves_per_row;
  const dim3 grid((n_rows + a.rows_per_block - 1) / a.rows_per_block,
                  plane.kv_heads);
  hipLaunchKernelGGL(FullPrefillKernel, grid,
                     dim3(a.rows_per_block * waves_per_row * kWave), 0, stream,
                     a);
  return LaunchStatus();
}

}  // namespace superroc::models::gemma4::gpu
