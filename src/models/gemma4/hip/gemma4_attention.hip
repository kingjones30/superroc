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
//   WmmaPrefillKernel prompt chunk on the matrix units (full and sliding).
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
#include <cstdlib>
#include <limits>

#include "src/core/amd/wmma.hpp"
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
constexpr std::uint32_t kFullTableEntries = 2112;  // cos/sin pairs in LDS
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

/// sin and cos of x >= 0 below 2^20: x - k pi/2 in three parts with fused
/// multiply-adds (the first one is exact: k < 2^20 and pi/2 rounded to f32
/// leave a difference that fits 24 bits), then the minimax polynomials of the
/// usual f32 library on [-pi/4, pi/4] and the quadrant of k. About one ulp
/// from the correctly rounded values; a fixed function, so every kernel gets
/// the same bits for the same angle.
__device__ __forceinline__ void SinCos(float x, float& sn, float& cs) {
  constexpr float kTwoOverPi = 0.636619772367581343F;
  constexpr float kP1 = 1.57079637050628662109375F;
  constexpr float kP2 = -4.371138828673793E-8F;
  constexpr float kP3 = -1.7151245100058819E-15F;
  const float k = rintf(x * kTwoOverPi);
  float r = fmaf(-k, kP1, x);
  r = fmaf(-k, kP2, r);
  r = fmaf(-k, kP3, r);
  const float r2 = r * r;
  const float s = fmaf(r * r2,
                       fmaf(r2, fmaf(r2, -1.9515295891E-4F, 8.3321608736E-3F),
                            -1.6666654611E-1F),
                       r);
  const float c =
      fmaf(r2 * r2,
           fmaf(r2, fmaf(r2, 2.443315711809948E-5F, -1.388731625493765E-3F),
                4.166664568298827E-2F),
           fmaf(-0.5F, r2, 1.0F));
  switch (static_cast<int>(k) & 3) {
    case 0:
      sn = s;
      cs = c;
      break;
    case 1:
      sn = c;
      cs = -s;
      break;
    case 2:
      sn = -s;
      cs = -c;
      break;
    default:
      sn = -c;
      cs = s;
      break;
  }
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
  if (angle >= 0.0F && angle < 1048576.0F) {
    SinCos(angle, sn, cs);
  } else {
    sincosf(angle, &sn, &cs);
  }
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
          // Read both entries, then select between the values. Written as
          // upper ? v[i] : v[i + half] the choice is between two addresses,
          // and the compiler then keeps the array in memory.
          const float lower_sum = v[i];
          const float upper_sum = v[i + half];
          const float send = upper ? lower_sum : upper_sum;
          const float keep = upper ? upper_sum : lower_sum;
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
  while (rot != 0 && (tk + 1) * rot > kFullTableEntries) {
    tk /= 2;
  }
  return tk;
}

/// table[p * (tk + 1) + k] = (cos, sin) of pair p at position tb + k (pair
/// major, padded so a fill and a read by consecutive lanes use different
/// banks) for the keys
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
    table[p * (tk + 1) + kk] = make_float2(cs, sn);
    theta = __fmul_rn(theta, theta_scale);
  }
}

/// K of one full-block key on a lane's 16 dims (layout L1) before the RoPE
/// rotation: f32(V-hat) * k_norm.
__device__ __forceinline__ void UnpackFullKey(const uint4& vlo,
                                              const uint4& vhi,
                                              const float (&kn)[16],
                                              float (&kl)[8], float (&kh)[8]) {
  Unpack8(vlo, kl);
  Unpack8(vhi, kh);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    kl[e] = __fmul_rn(kl[e], kn[e]);
    kh[e] = __fmul_rn(kh[e], kn[8 + e]);
  }
}

/// RoPE of one full-block key on a lane's pairs below `rot` with the key's
/// cos/sin entries tr[pair * tr_stride]. Callers guard the lane's d0 so this
/// runs inside one divergent region.
__device__ __forceinline__ void RotateFullKey(float (&kl)[8], float (&kh)[8],
                                              const float2* tr,
                                              std::uint32_t tr_stride,
                                              std::uint32_t d0,
                                              std::uint32_t rot) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (d0 + e < rot) {
      const float2 c = tr[(d0 + e) * tr_stride];
      RotatePair(kl[e], kh[e], c.x, c.y);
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

/// Partial q . k of kH heads over 16 dims given as the two halves of a full
/// key, in the same order as PartialDots over the joined 16-dim vector.
template<int kH>
__device__ __forceinline__ void PartialDotsHalves(const float (&q)[kH][16],
                                                  const float (&kl)[8],
                                                  const float (&kh)[8],
                                                  float* part) {
#pragma unroll
  for (int h = 0; h < kH; ++h) {
    float s = 0.0F;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      s = fmaf(q[h][e], kl[e], s);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      s = fmaf(q[h][8 + e], kh[e], s);
    }
    part[h] = s;
  }
}

/// Wave-wide scores from per-lane partials, in place: sc[i] = sum over lanes
/// of part[i], the same bits in every lane.
template<int kN>
__device__ __forceinline__ void WaveScores(float (&sc)[kN], int lane) {
  ReduceScatter<kN>(sc, lane);
  const float red = sc[0];
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    sc[i] = ReadLane(red, i * (kWave / kN));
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
      float kl[kB][8];
      float kh[kB][8];
      float part[kN];
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        const std::uint32_t tt =
            min(kb + static_cast<std::uint32_t>(j), te - 1);
        const std::uint16_t* row = plane + tt * row_stride;
        vlo[j] = *reinterpret_cast<const uint4*>(row + d0);
        vhi[j] = *reinterpret_cast<const uint4*>(row + kHalf + d0);
        UnpackFullKey(vlo[j], vhi[j], kn, kl[j], kh[j]);
      }
      if (d0 < rot) {
        // One divergent region for the whole batch, so the scores of the
        // first key are not live across a second region.
#pragma unroll
        for (int j = 0; j < kB; ++j) {
          const std::uint32_t tt =
              min(kb + static_cast<std::uint32_t>(j), te - 1);
          RotateFullKey(kl[j], kh[j], table + (tt - tb), tk + 1, d0, rot);
        }
      }
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        PartialDotsHalves<kH>(q, kl[j], kh[j], part + j * kH);
      }
      WaveScores<kN>(part, lane);
#pragma unroll
      for (int j = 0; j < kB; ++j) {
        if (kb + j >= te) {
#pragma unroll
          for (int h = 0; h < kH; ++h) {
            part[j * kH + h] = -INFINITY;
          }
        }
      }
      float vf[kB][16];
      UnpackValues<kB>(vlo, vhi, vf);
      OnlineUpdate<kH, kB, 16>(part, vf, m, l, acc);
    }
  }

  const std::uint32_t off[2] = {d0, kHalf + d0};
  WriteSplit<kH, 2>(acc, m, l, off, head0, a.q_heads, kFullDim, blockIdx.x,
                    gridDim.x, lane, a.out, a.part_acc, a.part_ml);
}

// ---------------------------------------------------------------------------
// Sliding block decode.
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
    WaveScores<kN>(part, lane);
#pragma unroll
    for (int j = 0; j < kB; ++j) {
      if (ib + j >= i_end) {
#pragma unroll
        for (int h = 0; h < kH; ++h) {
          part[j * kH + h] = -INFINITY;
        }
      }
    }
    OnlineUpdate<kH, kB, 8>(part, vf, m, l, acc);
  }

  const std::uint32_t off[1] = {d0};
  WriteSplit<kH, 1>(acc, m, l, off, head0, a.q_heads, kSlidingDim, blockIdx.x,
                    gridDim.x, lane, a.out, a.part_acc, a.part_ml);
}

// ---------------------------------------------------------------------------
// Multi-row verify: several query rows in one pass, so a K/V row is read once
// for all of them. A wave owns one (row, KV head / head group) exactly as in
// the single-row kernels, but the rows of a block take their K/V from a block
// shared tile in LDS that is filled from global memory once per key, and every
// wave runs the single-row arithmetic for its row unchanged, so each row's
// bits equal that row's single-row result. Sliding: the block's windows are a
// few keys apart, so the tile is a kB-key batch widened by the rows' shift; it
// rolls forward kB keys at a time and each position is loaded once per split.
// An empty split (a row shorter than the block's split count) writes
// max = -inf, sum = 0, acc = 0, which the combine drops exactly
// (weight expf(-inf - M) = 0).
// ---------------------------------------------------------------------------

struct SlidingVerifyArgs {
  const float* q;
  const std::uint16_t* k;
  const std::uint16_t* v;
  float* out;
  float* part_acc;  // n_rows regions, acc_stride floats apart
  float* part_ml;   // n_rows regions, ml_stride floats apart
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t chunk;
  std::uint32_t rows;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t window;
  std::uint32_t acc_stride;
  std::uint32_t ml_stride;
};

/// One wave per (row, KV head) of a block; grid = splits x KV heads x groups.
/// The block's K/V tile is a rolling kB-key batch widened by the rows' shift
/// (kRows - 1 keys), so a ring row is loaded once per split for every row.
template<int kRows>
__global__ void __launch_bounds__(kRows* kWave)
    SlidingVerifyKernel(const SlidingVerifyArgs a) {
  constexpr int kH = kSlidingGroup;
  constexpr int kB = kSlidingBatch;
  constexpr int kN = kH * kB;
  constexpr int kSlots = kB + kRows - 1;
  __shared__
      __attribute__((aligned(16))) std::uint16_t s_k[kSlots * kSlidingDim];
  __shared__
      __attribute__((aligned(16))) std::uint16_t s_v[kSlots * kSlidingDim];

  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t w = static_cast<std::uint32_t>(threadIdx.x) / kWave;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t head0 = g * kH;
  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * 8;
  const std::uint32_t row = blockIdx.z * kRows + w;
  const bool active = row < a.n_rows;
  // An idle wave follows the last live row and only joins the barriers.
  const std::uint32_t rr = active ? row : a.n_rows - 1;
  const std::uint32_t pos = a.pos0 + rr;
  const std::uint32_t lo = pos + 1 > a.window ? pos + 1 - a.window : 0;
  const std::uint32_t n_keys = pos + 1 - lo;

  const float* qrow =
      a.q + static_cast<std::size_t>(rr) * a.q_heads * kSlidingDim;
  float q[kH][8];
  LoadQ<kH, 8>(qrow, head0, kSlidingDim, d0, q);
  float m[kH];
  float l[kH];
  float acc[kH][8];
  InitState<kH, 8>(m, l, acc);

  // The split is one range of key offsets ii for every row of the group: it
  // ends where the group's last row (the most keys) ends, and its tile starts
  // at the window of the first row that has keys in it.
  const std::uint32_t i_begin = blockIdx.x * a.chunk;
  const std::uint32_t g0 = blockIdx.z * kRows;
  const std::uint32_t g_last =
      min(g0 + static_cast<std::uint32_t>(kRows), a.n_rows) - 1;
  const std::uint32_t p_last = a.pos0 + g_last;
  const std::uint32_t lo_last =
      p_last + 1 > a.window ? p_last + 1 - a.window : 0;
  const std::uint32_t i_end = min(i_begin + a.chunk, p_last + 1 - lo_last);
  std::uint32_t g_first = g0;
  while (g_first <= g_last) {
    const std::uint32_t p = a.pos0 + g_first;
    const std::uint32_t lp = p + 1 > a.window ? p + 1 - a.window : 0;
    if (p + 1 - lp > i_begin) {
      break;
    }
    ++g_first;
  }
  const std::uint32_t lo_first =
      g_first <= g_last
          ? (a.pos0 + g_first + 1 > a.window ? a.pos0 + g_first + 1 - a.window
                                             : 0)
          : 0;
  const std::uint32_t row_end =
      active ? min(i_begin + a.chunk, n_keys) : i_begin;
  const std::uint32_t shift = lo - lo_first;

  const std::size_t row_stride =
      static_cast<std::size_t>(a.kv_heads) * kSlidingDim;
  const std::size_t head_off = static_cast<std::size_t>(g) * kSlidingDim;
  const std::uint32_t base = lo_first + i_begin;
  if (i_end > i_begin) {
    std::uint32_t loaded = 0;
    for (std::uint32_t ib = i_begin; ib < i_end; ib += kB) {
      const std::uint32_t u0 = ib - i_begin;
      const std::uint32_t len = min(static_cast<std::uint32_t>(kB), i_end - ib);
      // Every key this batch needs: offsets u0 .. u0 + len - 1 + shift_last.
      const std::uint32_t need = u0 + len + (lo_last - lo_first);
      const std::uint32_t nload = need - loaded;
      for (std::uint32_t t = threadIdx.x; t < nload * (kSlidingDim / 8);
           t += blockDim.x) {
        const std::uint32_t s = t / (kSlidingDim / 8);
        const std::uint32_t c = t % (kSlidingDim / 8);
        const std::uint32_t u = loaded + s;
        const std::uint32_t ring_row = (base + u) % a.rows;
        const std::size_t off =
            static_cast<std::size_t>(ring_row) * row_stride + head_off + c * 8;
        const std::uint32_t slot = u % kSlots;
        *reinterpret_cast<uint4*>(s_k + slot * kSlidingDim + c * 8) =
            *reinterpret_cast<const uint4*>(a.k + off);
        *reinterpret_cast<uint4*>(s_v + slot * kSlidingDim + c * 8) =
            *reinterpret_cast<const uint4*>(a.v + off);
      }
      loaded = need;
      __syncthreads();
      if (row_end > ib) {
        float vf[kB][8];
        float part[kN];
        std::uint32_t slot = (shift + u0) % kSlots;
#pragma unroll
        for (int j = 0; j < kB; ++j) {
          const std::uint32_t jj =
              min(ib + static_cast<std::uint32_t>(j), row_end - 1);
          float kf[8];
          Unpack8(
              *reinterpret_cast<const uint4*>(s_k + slot * kSlidingDim + d0),
              kf);
          Unpack8(
              *reinterpret_cast<const uint4*>(s_v + slot * kSlidingDim + d0),
              vf[j]);
          PartialDots<kH, 8>(q, kf, part + j * kH);
          // Keys past the row's last one repeat that key, so they keep its
          // slot; only a key that moves on takes the next slot.
          if (jj + 1 < row_end) {
            slot = slot + 1 == kSlots ? 0 : slot + 1;
          }
        }
        WaveScores<kN>(part, lane);
#pragma unroll
        for (int j = 0; j < kB; ++j) {
          if (ib + j >= row_end) {
#pragma unroll
            for (int h = 0; h < kH; ++h) {
              part[j * kH + h] = -INFINITY;
            }
          }
        }
        OnlineUpdate<kH, kB, 8>(part, vf, m, l, acc);
      }
      __syncthreads();
    }
  }

  if (!active) {
    return;
  }
  float* outrow =
      a.out + static_cast<std::size_t>(row) * a.q_heads * kSlidingDim;
  float* pacc = a.part_acc + static_cast<std::size_t>(row) * a.acc_stride;
  float* pml = a.part_ml + static_cast<std::size_t>(row) * a.ml_stride;
  const std::uint32_t off[1] = {d0};
  WriteSplit<kH, 1>(acc, m, l, off, head0, a.q_heads, kSlidingDim, blockIdx.x,
                    gridDim.x, lane, outrow, pacc, pml);
}

struct FullVerifyArgs {
  const float* q;
  const std::uint16_t* vhat;
  const float* k_norm;
  const float* factors;
  float* out;
  float* part_acc;  // n_rows regions, acc_stride floats apart
  float* part_ml;   // n_rows regions, ml_stride floats apart
  float theta_scale;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t n_keys_max;  // pos0 + n_rows
  std::uint32_t chunk;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t acc_stride;
  std::uint32_t ml_stride;
};

/// A block owns one KV head (blockIdx.y) and kRows rows (blockIdx.z group);
/// each row's group / 4 query heads run in hpr waves over one shared key
/// split. The rows read the same plane rows, so the block stages a sub-tile
/// of keys in LDS and loads each plane row once for all of them. Block =
/// kRows rows x hpr head waves x kWave lanes; the launcher keeps hpr at most
/// two, which is the bound below, so the register allocator sees the real
/// block size (a larger bound would cap registers for waves that never run).
template<int kRows>
__global__ void __launch_bounds__(kRows * 2 * kWave)
    FullVerifyKernel(const FullVerifyArgs a) {
  constexpr int kH = kFullHeadsPerWave;
  constexpr int kB = kFullBatch;
  constexpr int kN = kH * kB;
  constexpr std::uint32_t kHalf = kFullDim / 2;
  constexpr std::uint32_t kStage = 8;  // keys staged per LDS sub-tile
  __shared__ float2 table[kFullTableEntries];
  __shared__ int s_rot;
  __shared__
      __attribute__((aligned(16))) std::uint16_t s_vhat[kStage * kFullDim];

  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const std::uint32_t wv = static_cast<std::uint32_t>(threadIdx.x) / kWave;
  const std::uint32_t group = a.q_heads / a.kv_heads;
  const std::uint32_t hpr = group / kFullHeadsPerWave;
  const std::uint32_t row_in = wv / hpr;
  const std::uint32_t head_wave = wv % hpr;
  const std::uint32_t row = blockIdx.z * kRows + row_in;
  const bool active = row < a.n_rows;
  // Idle waves of the last group keep row = n_rows - 1 so every thread reaches
  // the tile syncthreads; they write nothing.
  const std::uint32_t rr = active ? row : a.n_rows - 1;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t head0 = g * group + head_wave * kH;
  const std::uint32_t d0 = static_cast<std::uint32_t>(lane) * 8;

  const std::uint32_t rot = RotatingPairs(a.factors, kHalf, &s_rot);
  const std::uint32_t tk = TileKeys(rot);

  const float* qrow = a.q + static_cast<std::size_t>(rr) * a.q_heads * kFullDim;
  float q[kH][16];
  LoadQ<kH, 16>(qrow, head0, kFullDim, d0, q);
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

  const std::uint32_t n_keys_r = a.pos0 + rr + 1;
  const std::uint32_t t_begin = blockIdx.x * a.chunk;
  const std::uint32_t t_end = min(t_begin + a.chunk, a.n_keys_max);
  const std::size_t row_stride =
      static_cast<std::size_t>(a.kv_heads) * kFullDim;
  const std::uint16_t* plane = a.vhat + static_cast<std::size_t>(g) * kFullDim;

  for (std::uint32_t tb = t_begin; tb < t_end; tb += tk) {
    const std::uint32_t te = min(tb + tk, t_end);
    FillRopeTable(table, tb, te, tk, rot, a.factors, a.theta_scale);
    for (std::uint32_t sb = tb; sb < te; sb += kStage) {
      const std::uint32_t se = min(sb + kStage, te);
      const std::uint32_t staged = se - sb;
      for (std::uint32_t t = threadIdx.x; t < staged * (kFullDim / 8);
           t += blockDim.x) {
        const std::uint32_t s = t / (kFullDim / 8);
        const std::uint32_t c = t % (kFullDim / 8);
        const std::uint16_t* prow = plane + (sb + s) * row_stride;
        *reinterpret_cast<uint4*>(s_vhat + s * kFullDim + c * 8) =
            *reinterpret_cast<const uint4*>(prow + c * 8);
      }
      __syncthreads();

      // Waves of a partial group have no row of their own: they join the
      // barriers but skip every key, so the group costs what its live rows
      // cost. All threads still reach the closing syncthreads.
      if (active) {
        for (std::uint32_t kb = sb; kb < se; kb += kB) {
          uint4 vlo[kB];
          uint4 vhi[kB];
          float kl[kB][8];
          float kh[kB][8];
          float part[kN];
#pragma unroll
          for (int j = 0; j < kB; ++j) {
            const std::uint32_t tt =
                min(kb + static_cast<std::uint32_t>(j), se - 1);
            const std::uint32_t sl = tt - sb;
            vlo[j] =
                *reinterpret_cast<const uint4*>(s_vhat + sl * kFullDim + d0);
            vhi[j] = *reinterpret_cast<const uint4*>(s_vhat + sl * kFullDim +
                                                     kHalf + d0);
            UnpackFullKey(vlo[j], vhi[j], kn, kl[j], kh[j]);
          }
          if (d0 < rot) {
#pragma unroll
            for (int j = 0; j < kB; ++j) {
              const std::uint32_t tt =
                  min(kb + static_cast<std::uint32_t>(j), se - 1);
              RotateFullKey(kl[j], kh[j], table + (tt - tb), tk + 1, d0, rot);
            }
          }
#pragma unroll
          for (int j = 0; j < kB; ++j) {
            PartialDotsHalves<kH>(q, kl[j], kh[j], part + j * kH);
          }
          WaveScores<kN>(part, lane);
          // This row sees keys up to its own position; later keys are masked
          // as the single-row pass masks the keys past its last one.
#pragma unroll
          for (int j = 0; j < kB; ++j) {
            if (kb + static_cast<std::uint32_t>(j) >= n_keys_r) {
#pragma unroll
              for (int h = 0; h < kH; ++h) {
                part[j * kH + h] = -INFINITY;
              }
            }
          }
          float vf[kB][16];
          UnpackValues<kB>(vlo, vhi, vf);
          OnlineUpdate<kH, kB, 16>(part, vf, m, l, acc);
        }
      }
      __syncthreads();
    }
  }

  if (!active) {
    return;
  }
  // Where the wave writes, formed again from the thread index behind an empty
  // asm statement: addresses taken from the values above are computed at the
  // start and hold vector registers through the whole key loop, which has
  // none to spare.
  std::uint32_t tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const std::uint32_t wave_out = tid / kWave;
  const std::size_t row_out = blockIdx.z * kRows + wave_out / hpr;
  const std::uint32_t head_out = g * group + (wave_out % hpr) * kH;
  float* outrow = a.out + row_out * a.q_heads * kFullDim;
  float* pacc = a.part_acc + row_out * a.acc_stride;
  float* pml = a.part_ml + row_out * a.ml_stride;
  const std::uint32_t off[2] = {d0, kHalf + d0};
  WriteSplit<kH, 2>(acc, m, l, off, head_out, a.q_heads, kFullDim, blockIdx.x,
                    gridDim.x, lane, outrow, pacc, pml);
}

// ---------------------------------------------------------------------------
// Prompt pass on the matrix units (WMMA 16x16x16, f16 in, f32 accumulate).
//
// A block owns one KV head and 32 A rows = (query row, query head of the
// group) pairs: 4 query rows x 8 heads (full) or 16 query rows x 2 heads
// (sliding), as two 16-row blocks. Keys go in tiles of 16.
//
// Precision: every f32 operand is split into f16 hi + lo (x = hi + lo to
// about 2^-22), so the products keep f32 accuracy:
// - full block, a pair group that rotates: q (hi, lo) times K (hi, lo) where
//   K = rope_t(f32(V-hat) * k_norm) is formed exactly as FormFullKey does and
//   scaled by 16; three products (the lo x lo term is below 2^-22).
// - full block, pairs that do not rotate: (q * k_norm * 16) (hi, lo) times the
//   stored F16 V-hat, which is exact in f16 (k_norm folded into q).
// - sliding block: q (hi, lo) times the stored F16 K.
// - values: P * 2^14 (hi, lo) times the stored F16 V; the sum of P is kept in
//   f32 and the output is acc / (sum * 2^14).
// Scores are the sum of the per-wave partials in wave order, times 1/16
// (full) or 1 (sliding). Every order is fixed per shape.
// ---------------------------------------------------------------------------

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ v16h LoadHalfFrag(const std::uint16_t* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

/// hi = f16(x), lo = f16(x - hi) for 16 values.
__device__ __forceinline__ void SplitFrag(const float (&x)[16], v16h& hi,
                                          v16h& lo) {
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const _Float16 h = static_cast<_Float16>(x[e]);
    hi[e] = h;
    lo[e] = static_cast<_Float16>(x[e] - static_cast<float>(h));
  }
}

constexpr float kWmmaScoreScale = 16.0F;  // full block: K and q * k_norm
constexpr float kWmmaPScale = 16384.0F;   // 2^14 on P before the split
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaRows = 32;  // A rows per block
constexpr std::uint32_t kWmmaMaxTableRot = 64;

template<bool kFull>
struct WmmaShape {
  static constexpr std::uint32_t kDim = kFull ? kFullDim : kSlidingDim;
  static constexpr std::uint32_t kGroup = kFull ? 8 : kSlidingGroup;
  static constexpr std::uint32_t kKSteps = kDim / 16;
  static constexpr std::uint32_t kChunks = kKSteps / 4;  // 4 k-steps each
  static constexpr std::uint32_t kWaves = 2 * kChunks;
  static constexpr std::uint32_t kThreads = kWaves * kWave;
  static constexpr std::uint32_t kQueryRows = kWmmaRows / kGroup;
  static constexpr std::uint32_t kVtStride = kWmmaKeys + 8;
  static constexpr std::uint32_t kPStride = kWmmaKeys + 8;
  static constexpr std::uint32_t kPvTiles = 4;  // dim tiles per wave
};

struct WmmaPrefillArgs {
  const float* q;
  const std::uint16_t* kplane;  // full: V-hat plane; sliding: ring K
  const std::uint16_t* vplane;  // full: V-hat plane; sliding: ring V
  const float* k_norm;          // full only
  const float* factors;         // full only
  const std::uint16_t* krot;    // FullPromptKernel: pre-formed K halves
  float* out;
  float theta_scale;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t ring_rows;  // sliding: ring rows; full: 0
  std::uint32_t window;     // sliding: window; full: 0
  std::uint32_t half_out;
};

// ---------------------------------------------------------------------------
// Pre-formed rotated K of the full prompt pass.
//
// K = rope(f32(V-hat) * k_norm) * 16 for the steps that rotate, split into
// f16 hi + lo exactly as the pass does, once per (key, KV head) instead of
// once per tile on half the waves. Scratch layout (uint16_t), one row per
// (key, KV head, half):
//   base = ((key * kv_heads + g) * 2 + hilo) * rot_dims
//   rot_steps = ceil(rot_pairs / 16), rot_dims = 32 * rot_steps
// The stored steps are those with (ks * 16) % 256 < rot_pairs: low steps
// ks 0 .. rot_steps - 1 at d = ks * 16 + e (head dims), then high steps
// ks 16 .. 16 + rot_steps - 1 at d = 16 * rot_steps + (ks - 16) * 16 + e.
// ---------------------------------------------------------------------------

constexpr std::uint32_t kKrotThreads = 256;  // 8 waves

struct KrotFormArgs {
  const std::uint16_t* vplane;
  const float* k_norm;
  const float* factors;
  std::uint16_t* krot;
  float theta_scale;
  std::uint32_t n_keys;
  std::uint32_t kv_heads;
  std::uint32_t rot_pairs;
};

/// One wave per (key, KV head); lane p owns pair p, p + 32, ...
__global__ void KrotFormKernel(const KrotFormArgs a) {
  constexpr std::uint32_t kDim = kFullDim;
  constexpr std::uint32_t kHalf = kFullDim / 2;
  __shared__ float s_kn[kDim];
  __shared__ float s_fac[kHalf];
  for (std::uint32_t i = threadIdx.x; i < kDim; i += blockDim.x) {
    s_kn[i] = a.k_norm[i];
    if (i < kHalf) {
      s_fac[i] = a.factors != nullptr ? a.factors[i] : 1.0F;
    }
  }
  __syncthreads();

  const std::uint32_t wave = threadIdx.x / kWave;
  const std::uint32_t lane = threadIdx.x % kWave;
  const std::uint32_t idx = blockIdx.x * (kKrotThreads / kWave) + wave;
  const std::uint32_t total = a.n_keys * a.kv_heads;
  if (idx >= total) {
    return;
  }
  const std::uint32_t key = idx / a.kv_heads;
  const std::uint32_t g = idx % a.kv_heads;
  const std::uint32_t rot_steps = (a.rot_pairs + 15) / 16;
  const std::uint32_t rot_dims = 32 * rot_steps;
  const std::uint32_t pair_limit = 16 * rot_steps;
  const std::size_t row_stride = static_cast<std::size_t>(a.kv_heads) * kDim;
  const std::uint16_t* row = a.vplane +
                             static_cast<std::size_t>(key) * row_stride +
                             static_cast<std::size_t>(g) * kDim;
  std::uint16_t* hi =
      a.krot + (static_cast<std::size_t>(idx) * 2 + 0) * rot_dims;
  std::uint16_t* lo =
      a.krot + (static_cast<std::size_t>(idx) * 2 + 1) * rot_dims;

  for (std::uint32_t p = lane; p < pair_limit; p += kWave) {
    float kl = __fmul_rn(HalfBitsToFloat(row[p]), s_kn[p]);
    float kh = __fmul_rn(HalfBitsToFloat(row[p + kHalf]), s_kn[p + kHalf]);
    if (p < a.rot_pairs) {
      const float factor = s_fac[p];
      const float theta = RopeTheta(key, p, a.theta_scale);
      float cs = 1.0F;
      float sn = 0.0F;
      if (a.rot_pairs <= kWmmaMaxTableRot) {
        // The pass's tile table path: PairCosSin of the same running product.
        PairCosSin(theta, factor, cs, sn);
      } else if (!(factor > kIdentityFactor)) {
        // The pass's per-element path beyond the table's pair limit.
        sincosf(theta / factor, &sn, &cs);
      }
      RotatePair(kl, kh, cs, sn);
    }
    kl *= kWmmaScoreScale;
    kh *= kWmmaScoreScale;
    const _Float16 hl = static_cast<_Float16>(kl);
    const _Float16 ll = static_cast<_Float16>(kl - static_cast<float>(hl));
    const _Float16 hh = static_cast<_Float16>(kh);
    const _Float16 lh = static_cast<_Float16>(kh - static_cast<float>(hh));
    hi[p] = __builtin_bit_cast(std::uint16_t, hl);
    lo[p] = __builtin_bit_cast(std::uint16_t, ll);
    hi[pair_limit + p] = __builtin_bit_cast(std::uint16_t, hh);
    lo[pair_limit + p] = __builtin_bit_cast(std::uint16_t, lh);
  }
}

/// Column fragment of a transposed tile t[dim][key]: element e is
/// t[(dim0 + e) * stride + key].
__device__ __forceinline__ void LoadColumn(const std::uint16_t* t,
                                           std::uint32_t dim0,
                                           std::uint32_t key,
                                           std::uint32_t stride,
                                           std::uint16_t (&out)[16]) {
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    out[e] = t[(dim0 + static_cast<std::uint32_t>(e)) * stride + key];
  }
}

/// The same 16 halves as LoadColumn, read from one key row of the full block's
/// V-hat plane: element e is dim dim0 + e of that row. `row` is half-aligned
/// to 32 bytes, so the run is two 16-byte vector loads.
__device__ __forceinline__ void LoadRow16(const std::uint16_t* row,
                                          std::uint16_t (&out)[16]) {
  const uint4 u0 = *reinterpret_cast<const uint4*>(row);
  const uint4 u1 = *reinterpret_cast<const uint4*>(row + 8);
  const std::uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[2 * i] = static_cast<std::uint16_t>(w[i] & 0xFFFFU);
    out[2 * i + 1] = static_cast<std::uint16_t>(w[i] >> 16);
  }
}

__device__ __forceinline__ v16h BitsToFrag(const std::uint16_t (&b)[16]) {
  v16h f;
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    f[e] = __builtin_bit_cast(_Float16, b[e]);
  }
  return f;
}

/// Stores one prefetched 8-half run of key `key`, dims c * 8 .., into the
/// transposed tile.
__device__ __forceinline__ void StoreTransposed(std::uint16_t* t,
                                                std::uint32_t stride,
                                                std::uint32_t key,
                                                std::uint32_t c,
                                                const uint4& u) {
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    t[(c * 8 + 2 * e) * stride + key] =
        static_cast<std::uint16_t>(w[e] & 0xFFFFU);
    t[(c * 8 + 2 * e + 1) * stride + key] =
        static_cast<std::uint16_t>(w[e] >> 16);
  }
}

/// Block barrier that waits only for this wave's LDS operations. Unlike
/// __syncthreads it does not wait for outstanding global loads, so a tile
/// prefetched into registers keeps loading across the barrier (gfx11
/// s_waitcnt: vmcnt [15:10] = 63, lgkmcnt [9:4] = 0, expcnt [2:0] = 7).
__device__ __forceinline__ void LdsBarrier() {
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  __builtin_amdgcn_s_waitcnt(0xFC07);
  __builtin_amdgcn_s_barrier();
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
}

/// Queries, keys and weights as two halves each: the second one carries what
/// the first one rounds away, and every product runs twice (three times where
/// the key rotates). LeanPromptKernel takes one half.
template<bool kFull>
__global__ void __launch_bounds__(WmmaShape<kFull>::kThreads)
    WmmaPrefillKernel(const WmmaPrefillArgs a) {
  using S = WmmaShape<kFull>;
  constexpr std::uint32_t kDim = S::kDim;
  constexpr std::uint32_t kHalf = kDim / 2;
  constexpr std::uint32_t kGroup = S::kGroup;
  constexpr std::uint32_t kChunks = S::kChunks;
  constexpr std::uint32_t kRuns = kWmmaKeys * (kDim / 8);  // uint4 per tile
  constexpr std::uint32_t kRunsPerThread = kRuns / S::kThreads;
  static_assert(kRuns % S::kThreads == 0, "tile runs per thread");

  // Value tile (and, full block, the key tile: the same rows) transposed:
  // [dim][key]. A sliding block keeps its K tile in kt.
  __shared__ __attribute__((aligned(16))) std::uint16_t vt[kDim * S::kVtStride];
  __shared__ __attribute__((
      aligned(16))) std::uint16_t kt[kFull ? 1 : kDim * S::kVtStride];
  __shared__
      __attribute__((aligned(16))) std::uint16_t p_hi[kWmmaRows * S::kPStride];
  __shared__
      __attribute__((aligned(16))) std::uint16_t p_lo[kWmmaRows * S::kPStride];
  __shared__ float spart[S::kWaves][16][17];
  __shared__ float row_m[kWmmaRows];
  __shared__ float row_l[kWmmaRows];
  __shared__ float row_alpha[kWmmaRows];
  __shared__ float2 table[kFull ? (kWmmaKeys + 1) * kWmmaMaxTableRot : 1];
  __shared__ float s_kn[kFull ? kDim : 1];
  __shared__ float s_fac[kFull ? kHalf : 1];
  __shared__ int s_rot;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub = tid % 16;
  const std::uint32_t half_id = (tid % kWave) / 16;
  const std::uint32_t wave = tid / kWave;
  const std::uint32_t rb = wave / kChunks;     // 16-row block
  const std::uint32_t chunk = wave % kChunks;  // k-steps / dim tiles
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t abs_start =
      (a.pos0 / S::kQueryRows) * S::kQueryRows + blockIdx.x * S::kQueryRows;
  const std::size_t row_stride = static_cast<std::size_t>(a.kv_heads) * kDim;
  [[maybe_unused]] const std::uint16_t* ktile = kFull ? vt : kt;

  std::uint32_t rot = 0;
  if constexpr (kFull) {
    // k_norm and the factors in LDS: the tile loop reads them between
    // barriers, where a global load would stall every wave.
    for (std::uint32_t i = tid; i < kDim; i += blockDim.x) {
      s_kn[i] = a.k_norm[i];
      if (i < kHalf) {
        s_fac[i] = a.factors != nullptr ? a.factors[i] : 1.0F;
      }
    }
    rot = RotatingPairs(a.factors, kHalf, &s_rot);
  }
  [[maybe_unused]] const float* factors_lds =
      a.factors != nullptr ? s_fac : nullptr;
  if (tid < kWmmaRows) {
    row_m[tid] = -INFINITY;
    row_l[tid] = 0.0F;
  }

  // A fragments of this wave's 4 k-steps: lane row = rb * 16 + sub.
  const std::uint32_t arow = rb * 16 + sub;
  const std::uint32_t a_qr = arow / kGroup;
  const std::uint32_t a_abs = abs_start + a_qr;
  const bool a_live = a_abs >= a.pos0 && a_abs < a.pos0 + a.n_rows;
  const std::uint32_t a_rel = a_live ? a_abs - a.pos0 : 0;
  const float* qrow = a.q + (static_cast<std::size_t>(a_rel) * a.q_heads +
                             g * kGroup + arow % kGroup) *
                                kDim;
  // k-step of slot m: full chunk j holds j, j + 8, j + 16, j + 24, i.e. the
  // low and high halves of pair groups j and j + 8.
  v16h q_hi[4];
  v16h q_lo[4];
  bool rot_slot[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const std::uint32_t ks = chunk + static_cast<std::uint32_t>(m) * kChunks;
    const std::uint32_t pair0 = (ks * 16) % kHalf;
    rot_slot[m] = kFull && pair0 < rot;
    float x[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 v =
          a_live ? *reinterpret_cast<const float4*>(qrow + ks * 16 + e)
                 : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      x[e] = v.x;
      x[e + 1] = v.y;
      x[e + 2] = v.z;
      x[e + 3] = v.w;
    }
    if (kFull && !rot_slot[m]) {
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        x[e] = __fmul_rn(x[e], a.k_norm[ks * 16 + e]) * kWmmaScoreScale;
      }
    }
    SplitFrag(x, q_hi[m], q_lo[m]);
  }

  // Value sums: f32 per tile from the matrix units, accumulated here with
  // round-to-nearest adds (a long chain inside the accumulator drifts).
  float o[S::kPvTiles][8];
#pragma unroll
  for (int t = 0; t < static_cast<int>(S::kPvTiles); ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[t][i] = 0.0F;
    }
  }

  const std::uint32_t abs_end =
      min(abs_start + S::kQueryRows, a.pos0 + a.n_rows);
  const std::uint32_t t_end = abs_end;
  // The block's first absolute row's window start. Key positions below it
  // are masked for every row of the block in every launch shape, whatever
  // the ring holds there (the position's own row, a ring alias's row, a row
  // a snapshot restore did not upload).
  [[maybe_unused]] const std::uint32_t ws_block =
      abs_start + 1 > a.window ? abs_start + 1 - a.window : 0;
  std::uint32_t t_begin = 0;
  if constexpr (!kFull) {
    t_begin = (ws_block / kWmmaKeys) * kWmmaKeys;
  }
  [[maybe_unused]] const bool use_table =
      kFull && rot != 0 && rot <= kWmmaMaxTableRot;

  // Prefetch of one tile: each thread owns kRunsPerThread 8-half runs.
  uint4 pv[kRunsPerThread];
  uint4 pk[kFull ? 1 : kRunsPerThread];
  const auto prefetch = [&](std::uint32_t tb) {
    const std::uint32_t te = min(tb + kWmmaKeys, t_end);
#pragma unroll
    for (std::uint32_t j = 0; j < kRunsPerThread; ++j) {
      const std::uint32_t i = tid + j * S::kThreads;
      const std::uint32_t key = i % kWmmaKeys;
      const std::uint32_t c = i / kWmmaKeys;
      const std::uint32_t t = min(tb + key, te - 1);
      const std::size_t row = kFull ? t : t % a.ring_rows;
      const std::size_t off =
          row * row_stride + static_cast<std::size_t>(g) * kDim + c * 8;
      pv[j] = *reinterpret_cast<const uint4*>(a.vplane + off);
      if constexpr (!kFull) {
        pk[j] = *reinterpret_cast<const uint4*>(a.kplane + off);
        // A key below the block's window start is weighted by an exact +0
        // for every row of the block, and on the matrix unit a +0 weight
        // only stays neutral while its products are +0: a negative value
        // half turns the product into -0 and the row sum drifts (probe
        // H39/H39b). So the value tile loads +0.0 there by key position,
        // whatever memory holds. The K tile is unchanged: the score of a
        // masked key is forced to -inf before the softmax sees it.
        if (tb + key < ws_block) {
          pv[j] = make_uint4(0U, 0U, 0U, 0U);
        }
      }
    }
  };
  prefetch(t_begin);

  for (std::uint32_t tb = t_begin; tb < t_end; tb += kWmmaKeys) {
    const std::uint32_t te = min(tb + kWmmaKeys, t_end);
    LdsBarrier();
#pragma unroll
    for (std::uint32_t j = 0; j < kRunsPerThread; ++j) {
      const std::uint32_t i = tid + j * S::kThreads;
      StoreTransposed(vt, S::kVtStride, i % kWmmaKeys, i / kWmmaKeys, pv[j]);
      if constexpr (!kFull) {
        StoreTransposed(kt, S::kVtStride, i % kWmmaKeys, i / kWmmaKeys, pk[j]);
      }
    }
    if (tb + kWmmaKeys < t_end) {
      prefetch(tb + kWmmaKeys);
    }
    if (use_table) {
      FillRopeTable(table, tb, te, kWmmaKeys, rot, factors_lds, a.theta_scale);
    }
    LdsBarrier();

    // Partial scores of this wave's k-steps for key tb + sub.
    {
      v8f c;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] = 0.0F;
      }
      const std::uint32_t key_l = min(tb + sub, te - 1) - tb;
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        // Slots grp (low half) and grp + 2 (high half) of a full pair group.
        const int ml = grp;
        const int mh = grp + 2;
        const std::uint32_t ks_l =
            chunk + static_cast<std::uint32_t>(ml) * kChunks;
        const std::uint32_t ks_h =
            chunk + static_cast<std::uint32_t>(mh) * kChunks;
        std::uint16_t bl_bits[16];
        std::uint16_t bh_bits[16];
        if constexpr (kFull) {
          // The key's V-hat row itself: the tile holds the same rows, so
          // the fragments are bit-identical to LoadColumn's from the tile,
          // without the 16 scalar LDS reads per fragment.
          const std::uint16_t* krow = a.vplane + (tb + key_l) * row_stride +
                                      static_cast<std::size_t>(g) * kDim;
          LoadRow16(krow + ks_l * 16, bl_bits);
          LoadRow16(krow + ks_h * 16, bh_bits);
        } else {
          LoadColumn(ktile, ks_l * 16, key_l, S::kVtStride, bl_bits);
          LoadColumn(ktile, ks_h * 16, key_l, S::kVtStride, bh_bits);
        }
        if (kFull && rot_slot[ml]) {
          // K of pairs ks_l * 16 .. + 15, both halves, as FormFullKey
          // forms it, then scaled by 16.
          float kl[16];
          float kh[16];
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            kl[e] = __fmul_rn(HalfBitsToFloat(bl_bits[e]), s_kn[ks_l * 16 + e]);
            kh[e] = __fmul_rn(HalfBitsToFloat(bh_bits[e]), s_kn[ks_h * 16 + e]);
          }
          const std::uint32_t p0 = ks_l * 16;
          const std::uint32_t key_t = tb + key_l;
          if (use_table) {
            const float2* tr = table + key_l;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              if (p0 + e < rot) {
                const float2 cs = tr[(p0 + e) * (kWmmaKeys + 1)];
                RotatePair(kl[e], kh[e], cs.x, cs.y);
              }
            }
          } else {
            float theta = RopeTheta(key_t, p0, a.theta_scale);
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              if (p0 + e < rot) {
                const float factor =
                    factors_lds != nullptr ? factors_lds[p0 + e] : 1.0F;
                // More than 64 rotating pairs (not this model's factors):
                // the library sincosf keeps this kernel's registers in
                // bounds; K differs from the table path by about one ulp.
                float cs = 1.0F;
                float sn = 0.0F;
                if (!(factor > kIdentityFactor)) {
                  sincosf(theta / factor, &sn, &cs);
                }
                RotatePair(kl[e], kh[e], cs, sn);
              }
              theta = __fmul_rn(theta, a.theta_scale);
            }
          }
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            kl[e] *= kWmmaScoreScale;
            kh[e] *= kWmmaScoreScale;
          }
          v16h bh;
          v16h bl;
          SplitFrag(kl, bh, bl);
          c = Wmma(q_hi[ml], bh, c);
          c = Wmma(q_hi[ml], bl, c);
          c = Wmma(q_lo[ml], bh, c);
          SplitFrag(kh, bh, bl);
          c = Wmma(q_hi[mh], bh, c);
          c = Wmma(q_hi[mh], bl, c);
          c = Wmma(q_lo[mh], bh, c);
        } else {
          const v16h bl = BitsToFrag(bl_bits);
          c = Wmma(q_hi[ml], bl, c);
          c = Wmma(q_lo[ml], bl, c);
          const v16h bh = BitsToFrag(bh_bits);
          c = Wmma(q_hi[mh], bh, c);
          c = Wmma(q_lo[mh], bh, c);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        spart[wave][2 * i + half_id][sub] = c[i];
      }
    }
    LdsBarrier();

    // Online softmax: 16 lanes per A row (one per key).
    for (std::uint32_t e = tid; e < kWmmaRows * kWmmaKeys; e += blockDim.x) {
      const std::uint32_t ar = e / kWmmaKeys;
      const std::uint32_t key = e % kWmmaKeys;
      const std::uint32_t qr = ar / kGroup;
      const std::uint32_t abs_pos = abs_start + qr;
      const std::uint32_t t = tb + key;
      bool valid = abs_pos >= a.pos0 && abs_pos < a.pos0 + a.n_rows && t < te &&
                   t <= abs_pos;
      if constexpr (!kFull) {
        valid = valid && t + a.window > abs_pos;
      }
      float s = 0.0F;
      const std::uint32_t b = ar / 16;
#pragma unroll
      for (std::uint32_t j = 0; j < kChunks; ++j) {
        s += spart[b * kChunks + j][ar % 16][key];
      }
      if constexpr (kFull) {
        s *= 1.0F / kWmmaScoreScale;
      }
      s = valid ? s : -INFINITY;
      float mx = s;
#pragma unroll
      for (int bit = 8; bit >= 1; bit >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, bit, 16));
      }
      const float m_old = row_m[ar];
      const float m_new = fmaxf(m_old, mx);
      float alpha = 1.0F;
      float p = 0.0F;
      if (m_new != -INFINITY) {
        alpha = expf(m_old - m_new);
        p = valid ? expf(s - m_new) : 0.0F;
      }
      float sum = p;
#pragma unroll
      for (int bit = 8; bit >= 1; bit >>= 1) {
        sum += __shfl_xor(sum, bit, 16);
      }
      const float ps = p * kWmmaPScale;
      const _Float16 h = static_cast<_Float16>(ps);
      const _Float16 lo = static_cast<_Float16>(ps - static_cast<float>(h));
      p_hi[ar * S::kPStride + key] = __builtin_bit_cast(std::uint16_t, h);
      p_lo[ar * S::kPStride + key] = __builtin_bit_cast(std::uint16_t, lo);
      if (key == 0) {
        row_m[ar] = m_new;
        row_l[ar] = row_l[ar] * alpha + sum;
        row_alpha[ar] = alpha;
      }
    }
    LdsBarrier();

    // Values: this wave's 4 dim tiles of row block rb.
    {
      float al[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        al[i] = row_alpha[rb * 16 + 2 * i + half_id];
      }
      const v16h ah = LoadHalfFrag(p_hi + (rb * 16 + sub) * S::kPStride);
      [[maybe_unused]] v16h alo;
      alo = LoadHalfFrag(p_lo + (rb * 16 + sub) * S::kPStride);
      // The tile that holds this block's own positions also holds keys past
      // them and, sliding, below the window start: masked for these rows but
      // real or absent depending on where the launch ends. The matrix unit's
      // sum of a row is not independent of B rows its A row weights by zero:
      // a zero-weight product changes it exactly when it is a negative zero
      // (H39/H39b). So this tile's value fragment is split by sign into
      // V+ = max(V, +0) and V- = max(-V, +0) and the sum is
      // (P hi + P lo) * V+ - (P hi + P lo) * V-: every masked slot's product
      // is then +0 in both calls and cannot reach the sum. Every other tile
      // has the same keys in every launch shape and stays at two calls.
      const bool own_tile = tb == (abs_start / kWmmaKeys) * kWmmaKeys;
#pragma unroll
      for (int t = 0; t < static_cast<int>(S::kPvTiles); ++t) {
        const std::uint32_t dim =
            (chunk * S::kPvTiles + static_cast<std::uint32_t>(t)) * 16 + sub;
        v8f c;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          c[i] = 0.0F;
        }
        if (own_tile) {
          const v16h b = LoadHalfFrag(vt + dim * S::kVtStride);
          v16h bp;
          v16h bn;
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const _Float16 v = b[e];
            const bool neg =
                (__builtin_bit_cast(std::uint16_t, v) & 0x8000U) != 0;
            bp[e] = neg ? static_cast<_Float16>(0.0F) : v;
            bn[e] =
                neg ? static_cast<_Float16>(-v) : static_cast<_Float16>(0.0F);
          }
          c = Wmma(ah, bp, c);
          c = Wmma(alo, bp, c);
          v8f cn;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            cn[i] = 0.0F;
          }
          cn = Wmma(ah, bn, cn);
          cn = Wmma(alo, bn, cn);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            c[i] = c[i] - cn[i];
          }
        } else {
          const v16h b = LoadHalfFrag(vt + dim * S::kVtStride);
          c = Wmma(ah, b, c);
          c = Wmma(alo, b, c);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o[t][i] = o[t][i] * al[i] + c[i];
        }
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t ar = rb * 16 + 2 * i + half_id;
    const std::uint32_t qr = ar / kGroup;
    const std::uint32_t abs_pos = abs_start + qr;
    if (abs_pos < a.pos0 || abs_pos >= a.pos0 + a.n_rows) {
      continue;
    }
    const std::uint32_t rel = abs_pos - a.pos0;
    const float inv = 1.0F / (row_l[ar] * kWmmaPScale);
    float* orow = a.out + (static_cast<std::size_t>(rel) * a.q_heads +
                           g * kGroup + ar % kGroup) *
                              kDim;
#pragma unroll
    for (int t = 0; t < static_cast<int>(S::kPvTiles); ++t) {
      const std::uint32_t dim =
          (chunk * S::kPvTiles + static_cast<std::uint32_t>(t)) * 16 + sub;
      orow[dim] = o[t][i] * inv;
    }
  }
}

// ---------------------------------------------------------------------------
// The full prompt pass over pre-formed keys, from global memory to registers.
//
// The products, their order and the softmax are those of WmmaPrefillKernel
// <true>, so the output has the same bits. What differs is how the operands
// travel. The keys of the pairs that do not rotate are the stored values
// themselves, so one read of a cache row serves both; the block reads every row
// once, one tile ahead, and holds few enough registers that two blocks share a
// work-group processor.
// ---------------------------------------------------------------------------

// One tile holds 16 x 16 values, a fragment per lane of a half wave: the first
// eight values of the fragments and the last eight lie in two runs of 16 x 16
// bytes, so neighbouring lanes read different memory banks; eight more halves
// per tile keep the stores of one cache row off a single bank.
constexpr std::uint32_t kTileHalf = 128;
constexpr std::uint32_t kTile = 264;

__device__ __forceinline__ v16h LoadTileRow(const std::uint16_t* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + kTileHalf);
  return cvt.f;
}

/// The scheduler moves nothing across: loads for the next tile stay behind the
/// last use of the registers they fill.
__device__ __forceinline__ void KeepOrder() {
  __builtin_amdgcn_sched_barrier(0);
}

/// Finishes a fragment here. Left alone, the compiler keeps sixteen halves in
/// registers of their own, or the parts of a sum, until the end of the block.
template<typename T>
__device__ __forceinline__ void Finish(T& f) {
  using v8u =
      __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;
  v8u w = __builtin_bit_cast(v8u, f);
  asm volatile("" : "+v"(w));
  f = __builtin_bit_cast(T, w);
}

/// Zeros for one sum, written where they are used: the first product overwrites
/// them. Zeros the compiler places itself move out of the loop and hold eight
/// registers per sum for good.
__device__ __forceinline__ v8f Zeros() {
  v8f z;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float x;
    asm volatile("v_mov_b32_e32 %0, 0" : "=v"(x));
    z[i] = x;
  }
  return z;
}

/// Two 16-row blocks of (prompt row, query head) pairs, eight waves each: four
/// prompt rows under the eight query heads of one KV head. The first
/// 16 * kRotSteps pairs rotate.
constexpr std::uint32_t kRotSteps = 4;

__global__ void __launch_bounds__(512, 8)
    FullPromptKernel(const WmmaPrefillArgs a) {
  constexpr std::uint32_t kDim = kFullDim;
  constexpr std::uint32_t kGroup = 8;   // query heads per KV head
  constexpr std::uint32_t kChunks = 8;  // waves per 16-row block
  constexpr std::uint32_t kRows = 32;
  constexpr std::uint32_t kQueryRows = kRows / kGroup;
  constexpr std::uint32_t kPStride = kWmmaKeys + 8;
  constexpr std::uint32_t kPvTiles = 4;  // dim tiles per wave

  // Values [dim][key], and keys [key][dim]: 32 steps of 16 dims, then the low
  // parts of the steps that rotate.
  __shared__ __attribute__((aligned(16))) std::uint16_t vt[32 * kTile];
  __shared__ __attribute__((
      aligned(16))) std::uint16_t kt[(32 + 2 * kRotSteps) * kTile];
  // Weights: the high parts of all rows, then the low parts.
  __shared__
      __attribute__((aligned(16))) std::uint16_t p_lds[2 * kRows * kPStride];
  __shared__ float spart[2 * kChunks][16][17];
  __shared__ float row_m[kRows];
  __shared__ float row_l[kRows];
  __shared__ float row_alpha[kRows];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub = tid % 16;
  const std::uint32_t half_id = (tid % kWave) / 16;
  // One value for all lanes, which the compiler cannot see: what follows from
  // it stays in scalar registers.
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const std::uint32_t rb = wave / kChunks;
  const std::uint32_t chunk = wave % kChunks;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t abs_start =
      (a.pos0 / kQueryRows + blockIdx.x) * kQueryRows;
  const std::uint32_t t_end = min(abs_start + kQueryRows, a.pos0 + a.n_rows);
  const std::size_t row_stride = static_cast<std::size_t>(a.kv_heads) * kDim;
  if (tid < kRows) {
    row_m[tid] = -INFINITY;
    row_l[tid] = 0.0F;
  }

  // The wave's 4 k-steps j, j + 8, j + 16, j + 24: the low and high halves of
  // pair groups j and j + 8. Only group j can rotate.
  const bool rot = chunk < kRotSteps;
  const std::uint32_t arow = rb * 16 + sub;
  const std::uint32_t a_abs = abs_start + arow / kGroup;
  const bool a_live = a_abs >= a.pos0 && a_abs < a.pos0 + a.n_rows;
  const float* qrow =
      a.q + (static_cast<std::size_t>(a_live ? a_abs - a.pos0 : 0) * a.q_heads +
             g * kGroup + arow % kGroup) *
                kDim;
  v16h q_hi[4];
  v16h q_lo[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    // A step that rotates takes its scale from the key (KrotFormKernel); the
    // others carry it here. A row outside this pass counts as zeros.
    const std::uint32_t ks = chunk + static_cast<std::uint32_t>(m) * kChunks;
    const bool scaled = m % 2 != 0 || !rot;
    float x[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 v = *reinterpret_cast<const float4*>(qrow + ks * 16 + e);
      const float4 n = *reinterpret_cast<const float4*>(a.k_norm + ks * 16 + e);
      const float vs[4] = {v.x, v.y, v.z, v.w};
      const float ns[4] = {n.x, n.y, n.z, n.w};
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const float y = a_live ? vs[f] : 0.0F;
        x[e + f] = scaled ? __fmul_rn(y, ns[f]) * kWmmaScoreScale : y;
      }
    }
    SplitFrag(x, q_hi[m], q_lo[m]);
    Finish(q_hi[m]);
    Finish(q_lo[m]);
  }

  v8f o[kPvTiles];
#pragma unroll
  for (int t = 0; t < static_cast<int>(kPvTiles); ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[t][i] = 0.0F;
    }
  }

  // A thread reads eight values of keys 2n and 2n + 1 of a tile, and eight
  // halves of one key's rotated steps.
  const std::uint32_t v_key = tid % 8 * 2;
  const std::uint32_t v_run = tid / 8;   // of 64
  const std::uint32_t r_run = tid / 16;  // of 32: 16 high parts, 16 low ones
  const std::uint32_t v_step = v_run / 2;
  const std::uint32_t r_step = r_run % 16 / 2;  // steps 0 .. 3 and 16 .. 19
  // Plain vectors: one compiler keeps a uint4 that a lambda captures in stack
  // memory.
  using v4u =
      __attribute__((__vector_size__(4 * sizeof(std::uint32_t)))) std::uint32_t;
  v4u pv0;
  v4u pv1;
  v4u pr;
  const auto fetch = [&](std::uint32_t tb) {
    const std::uint32_t last = t_end - 1;
    const std::uint16_t* col =
        a.vplane + static_cast<std::size_t>(g) * kDim + v_run * 8;
    pv0 =
        *reinterpret_cast<const v4u*>(col + min(tb + v_key, last) * row_stride);
    pv1 = *reinterpret_cast<const v4u*>(col +
                                        min(tb + v_key + 1, last) * row_stride);
    pr = *reinterpret_cast<const v4u*>(
        a.krot +
        ((static_cast<std::size_t>(min(tb + sub, last)) * a.kv_heads + g) * 32 +
         r_run) *
            8);
  };

  // One pointer per use of shared memory; the steps and tiles are constant
  // offsets from it.
  std::uint16_t* const v_to =
      vt + v_step * kTile + v_key / 8 * kTileHalf + v_run % 2 * 64 + v_key % 8;
  std::uint16_t* const k_to =
      kt + v_step * kTile + v_run % 2 * kTileHalf + v_key * 8;
  std::uint16_t* const r_to = kt +
                              (r_run >= 16          ? 32 + r_step
                               : r_step < kRotSteps ? r_step
                                                    : 16 + r_step - kRotSteps) *
                                  kTile +
                              r_run % 2 * kTileHalf + sub * 8;
  const std::uint16_t* const key = kt + chunk * kTile + sub * 8;
  const std::uint16_t* const value = vt + chunk * kPvTiles * kTile + sub * 8;
  float* const part_to = &spart[wave][half_id][sub];
  const std::uint32_t ar = tid / kWmmaKeys;
  const float* const part = &spart[ar / 16 * kChunks][ar % 16][sub];
  std::uint16_t* const p_to = p_lds + ar * kPStride + sub;
  const std::uint16_t* const weight = p_lds + arow * kPStride;
  const float* const scale = row_alpha + rb * 16 + half_id;
  const std::uint32_t abs_pos = abs_start + ar / kGroup;

  const std::uint32_t own = abs_start / kWmmaKeys * kWmmaKeys;
  fetch(0);
  // The block's own positions lie in the last tile, which needs the split by
  // sign of WmmaPrefillKernel and nothing of the next one.
  const auto tile = [&](std::uint32_t tb, auto last) {
    constexpr bool kLast = decltype(last)::value;
    LdsBarrier();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      *reinterpret_cast<std::uint32_t*>(v_to + e * 16) =
          (pv0[e] & 0xFFFFU) | (pv1[e] << 16);
      *reinterpret_cast<std::uint32_t*>(v_to + e * 16 + 8) =
          (pv0[e] >> 16) | (pv1[e] & 0xFFFF0000U);
    }
    if (v_step % 16 >= kRotSteps) {
      *reinterpret_cast<v4u*>(k_to) = pv0;
      *reinterpret_cast<v4u*>(k_to + 8) = pv1;
    }
    *reinterpret_cast<v4u*>(r_to) = pr;
    KeepOrder();
    if constexpr (!kLast) {
      fetch(tb + kWmmaKeys);
    }
    LdsBarrier();

    // Partial scores of this wave's k-steps for key tb + sub.
    {
      v8f c = Zeros();
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const v16h h = LoadTileRow(key + m * 16 * kTile);
        c = Wmma(q_hi[2 * m], h, c);
        if (rot) {
          c = Wmma(q_hi[2 * m], LoadTileRow(key + (32 + m * kRotSteps) * kTile),
                   c);
        }
        c = Wmma(q_lo[2 * m], h, c);
        KeepOrder();
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const v16h h = LoadTileRow(key + (8 + m * 16) * kTile);
        c = Wmma(q_hi[2 * m + 1], h, c);
        c = Wmma(q_lo[2 * m + 1], h, c);
        KeepOrder();
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        part_to[2 * i * 17] = c[i];
      }
    }
    LdsBarrier();

    // Online softmax: 16 lanes per row, one per key.
    {
      const std::uint32_t t = tb + sub;
      const bool valid = abs_pos >= a.pos0 && abs_pos < a.pos0 + a.n_rows &&
                         t < t_end && t <= abs_pos;
      float s = 0.0F;
#pragma unroll
      for (std::uint32_t j = 0; j < kChunks; ++j) {
        s += part[j * 16 * 17];
      }
      s *= 1.0F / kWmmaScoreScale;
      s = valid ? s : -INFINITY;
      float mx = s;
#pragma unroll
      for (int bit = 8; bit >= 1; bit >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, bit, 16));
      }
      const float m_old = row_m[ar];
      const float m_new = fmaxf(m_old, mx);
      float alpha = 1.0F;
      float p = 0.0F;
      if (m_new != -INFINITY) {
        alpha = expf(m_old - m_new);
        p = valid ? expf(s - m_new) : 0.0F;
      }
      float sum = p;
#pragma unroll
      for (int bit = 8; bit >= 1; bit >>= 1) {
        sum += __shfl_xor(sum, bit, 16);
      }
      const float ps = p * kWmmaPScale;
      const _Float16 h = static_cast<_Float16>(ps);
      const _Float16 lo = static_cast<_Float16>(ps - static_cast<float>(h));
      p_to[0] = __builtin_bit_cast(std::uint16_t, h);
      p_to[kRows * kPStride] = __builtin_bit_cast(std::uint16_t, lo);
      if (sub == 0) {
        row_m[ar] = m_new;
        row_l[ar] = row_l[ar] * alpha + sum;
        row_alpha[ar] = alpha;
      }
    }
    LdsBarrier();

    // Values: this wave's 4 dim tiles of row block rb.
    {
      float al[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        al[i] = scale[2 * i];
      }
      const v16h ah = LoadHalfFrag(weight);
      [[maybe_unused]] v16h alo;
      alo = LoadHalfFrag(weight + kRows * kPStride);
#pragma unroll
      for (int t = 0; t < static_cast<int>(kPvTiles); ++t) {
        const v16h b = LoadTileRow(value + t * kTile);
        v8f c = Zeros();
        if constexpr (kLast) {
          v16h part;
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const bool neg =
                (__builtin_bit_cast(std::uint16_t, _Float16(b[e])) & 0x8000U) !=
                0;
            part[e] = neg ? static_cast<_Float16>(0.0F) : b[e];
          }
          c = Wmma(ah, part, c);
          c = Wmma(alo, part, c);
          Finish(c);
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const bool neg =
                (__builtin_bit_cast(std::uint16_t, _Float16(b[e])) & 0x8000U) !=
                0;
            part[e] = neg ? static_cast<_Float16>(-b[e])
                          : static_cast<_Float16>(0.0F);
          }
          v8f cn = Wmma(ah, part, Zeros());
          cn = Wmma(alo, part, cn);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            c[i] = c[i] - cn[i];
          }
        } else {
          c = Wmma(ah, b, c);
          c = Wmma(alo, b, c);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o[t][i] = o[t][i] * al[i] + c[i];
        }
        Finish(o[t]);
      }
    }
  };
  for (std::uint32_t tb = 0; tb < own; tb += kWmmaKeys) {
    tile(tb, std::false_type{});
  }
  tile(own, std::true_type{});
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t row = rb * 16 + 2 * i + half_id;
    const std::uint32_t at = abs_start + row / kGroup;
    if (at < a.pos0 || at >= a.pos0 + a.n_rows) {
      continue;
    }
    const float inv = 1.0F / (row_l[row] * kWmmaPScale);
    float* orow = a.out + (static_cast<std::size_t>(at - a.pos0) * a.q_heads +
                           g * kGroup + row % kGroup) *
                              kDim;
#pragma unroll
    for (int t = 0; t < static_cast<int>(kPvTiles); ++t) {
      orow[(chunk * kPvTiles + static_cast<std::uint32_t>(t)) * 16 + sub] =
          o[t][i] * inv;
    }
  }
}

// ---------------------------------------------------------------------------
// The prompt pass with queries, keys and weights as one half each: sliding
// blocks, and full blocks over pre-formed keys.
//
// A block holds 64 (prompt row, query head) pairs of one KV head and sweeps the
// keys in tiles of 16. A step has one long phase, the values of a tile and the
// partial scores of the next one, and one short phase between two barriers: the
// softmax, and the move of the next operands from registers to shared memory.
// Global loads are issued two tiles ahead.
//
// Weights refer to a maximum that moves only when a score is e^kLeanReach above
// it: a half holds such a weight as exactly as one below 1. In most tiles the
// value sums then need no scaling and stay in the matrix units' accumulators,
// and the sum of the weights stays on its thread until the end.
//
// A row's bits do not depend on the pass it is in: blocks and tiles start from
// its position, and the tiles that some rows of a block see and others do not,
// at both ends of the window, take the split by sign of WmmaPrefillKernel.
// ---------------------------------------------------------------------------

/// e^4 = 54.6 times kLeanPScale fits a half.
constexpr float kLeanReach = 4.0F;
constexpr float kLeanPScale = 1024.0F;
/// Rows of heads a block takes. A full block leaves the matrix units idle at
/// its two barriers a tile unless more waves share them: 768 threads are six
/// waves per SIMD, as many as its registers allow.
template<bool kFull>
constexpr std::uint32_t kLeanRows = kFull ? 96 : 64;

/// b = above - below, both without a negative half, a zero included.
__device__ __forceinline__ void SignParts(const v16h& b, v16h& above,
                                          v16h& below) {
  using v8u =
      __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;
  using v2s =
      __attribute__((__vector_size__(2 * sizeof(std::int16_t)))) std::int16_t;
  const v8u w = __builtin_bit_cast(v8u, b);
  v8u up;
  v8u down;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t one = w[i];
    const std::uint32_t minus = __builtin_bit_cast(
        std::uint32_t, static_cast<v2s>(__builtin_bit_cast(v2s, one) >> 15));
    up[i] = one & ~minus;
    down[i] = one & minus & 0x7FFF7FFFU;
  }
  above = __builtin_bit_cast(v16h, up);
  below = __builtin_bit_cast(v16h, down);
}

/// Prompt rows of one block, and the blocks of a pass. They start at multiples
/// of kLeanQueryRows, wherever the pass starts.
template<bool kFull>
constexpr std::uint32_t kLeanQueryRows =
    kLeanRows<kFull> / (kFull ? 8 : kSlidingGroup);

template<bool kFull>
std::uint32_t LeanBlocks(std::uint32_t pos0, std::uint32_t n_rows) {
  constexpr std::uint32_t kRows = kLeanQueryRows<kFull>;
  return (pos0 % kRows + n_rows + kRows - 1) / kRows;
}

/// Four waves share the k-steps of sixteen rows in a full block, two in a
/// sliding one.
template<bool kFull>
constexpr std::uint32_t kLeanThreads =
    kLeanRows<kFull> / 16 * ((kFull ? kFullDim : kSlidingDim) / 128) * kWave;

template<bool kFull>
__global__ void __launch_bounds__(kLeanThreads<kFull>, 6)
    LeanPromptKernel(const WmmaPrefillArgs a) {
  constexpr std::uint32_t kDim = kFull ? kFullDim : kSlidingDim;
  constexpr std::uint32_t kGroup = kFull ? 8 : kSlidingGroup;
  constexpr std::uint32_t kSteps = kDim / 16;
  constexpr std::uint32_t kWaveSteps = 8;  // k-steps, and dim tiles, per wave
  constexpr std::uint32_t kChunks = kSteps / kWaveSteps;  // waves per 16 rows
  constexpr std::uint32_t kRows = kLeanRows<kFull>;
  constexpr std::uint32_t kQueryRows = kLeanQueryRows<kFull>;
  constexpr std::uint32_t kPStride = kWmmaKeys + 8;
  constexpr std::uint32_t kThreads = kRows / 16 * kChunks * kWave;
  static_assert(kThreads == kLeanThreads<kFull>);
  // Rows whose softmax one thread takes part in.
  constexpr std::uint32_t kRowsPerThread = kRows * kWmmaKeys / kThreads;

  __shared__ __attribute__((aligned(16))) std::uint16_t vt[kSteps * kTile];
  __shared__ __attribute__((aligned(16))) std::uint16_t kt[kSteps * kTile];
  __shared__ __attribute__((aligned(16))) std::uint16_t p_lds[kRows * kPStride];
  __shared__ float spart[kRows / 16 * kChunks][16][17];
  __shared__ float row_scale[kRows];
  __shared__ std::uint32_t row_moved[kRows];  // tile of the last move, plus 1
  __shared__ std::uint32_t tile_moved[kRows / 16];  // the same for 16 rows

  // The sums of the weights at the end. A full block has no room left: there
  // they lie where the last scores were, which nobody reads behind the last
  // tile's second barrier.
  __shared__ float own_mass[kFull ? 1 : kRows];
  float* const row_mass = kFull ? &spart[0][0][0] : own_mass;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub = tid % 16;
  const std::uint32_t half_id = (tid % kWave) / 16;
  // One value for all lanes, which the compiler cannot see: what follows from
  // it stays in scalar registers.
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const std::uint32_t rb = wave / kChunks;
  const std::uint32_t chunk = wave % kChunks;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t abs_start =
      (a.pos0 / kQueryRows + blockIdx.x) * kQueryRows;
  const std::uint32_t t_end = min(abs_start + kQueryRows, a.pos0 + a.n_rows);
  const std::size_t row_stride = static_cast<std::size_t>(a.kv_heads) * kDim;
  if (tid < kRows) {
    row_moved[tid] = 0;
    tile_moved[tid / 16] = 0;
  }

  // The wave's k-steps chunk + m * kChunks. In a full block these are the low
  // and high halves of two groups of pairs, and a step that rotates takes its
  // scale from the key (KrotFormKernel); the others carry it here. A row
  // outside this pass counts as zeros.
  const std::uint32_t arow = rb * 16 + sub;
  const std::uint32_t a_abs = abs_start + arow / kGroup;
  const bool a_live = a_abs >= a.pos0 && a_abs < a.pos0 + a.n_rows;
  const float* qrow =
      a.q + (static_cast<std::size_t>(a_live ? a_abs - a.pos0 : 0) * a.q_heads +
             g * kGroup + arow % kGroup) *
                kDim;
  v16h q[kWaveSteps];
#pragma unroll
  for (std::uint32_t m = 0; m < kWaveSteps; ++m) {
    const std::uint32_t ks = chunk + m * kChunks;
    const bool scaled = kFull && ks % 16 >= kRotSteps;
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 v = *reinterpret_cast<const float4*>(qrow + ks * 16 + e);
      float4 n = {kWmmaScoreScale, kWmmaScoreScale, kWmmaScoreScale,
                  kWmmaScoreScale};
      if constexpr (kFull)
        n = *reinterpret_cast<const float4*>(a.k_norm + ks * 16 + e);
      const float vs[4] = {v.x, v.y, v.z, v.w};
      const float ns[4] = {n.x, n.y, n.z, n.w};
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const float y = a_live ? vs[f] : 0.0F;
        q[m][e + f] = static_cast<_Float16>(
            scaled ? __fmul_rn(y, ns[f]) * kWmmaScoreScale : y);
      }
    }
    Finish(q[m]);
  }

  v8f o[kWaveSteps];
#pragma unroll
  for (int t = 0; t < static_cast<int>(kWaveSteps); ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o[t][i] = 0.0F;
  }
  float top[kRowsPerThread];
  float mass[kRowsPerThread];
#pragma unroll
  for (std::uint32_t r = 0; r < kRowsPerThread; ++r) {
    top[r] = -std::numeric_limits<float>::max();
    mass[r] = 0.0F;
  }

  // A sliding block starts at the tile where its first row's window starts, in
  // this pass or not.
  const auto reach_of = [&](std::uint32_t pos) {
    return !kFull && pos + 1 > a.window ? pos + 1 - a.window : 0U;
  };
  const std::uint32_t own = abs_start / kWmmaKeys * kWmmaKeys;
  const std::uint32_t first = reach_of(abs_start) / kWmmaKeys * kWmmaKeys;
  const std::uint32_t last = (t_end - 1) / kWmmaKeys * kWmmaKeys;
  // Up to the window start of the block's last row.
  const std::uint32_t edge =
      kFull ? 0U : min(own, reach_of(abs_start + kQueryRows - 1));
  // The sliding blocks of a pass read windows that start 32 keys apart. Each
  // from its own start, they would keep all of them in flight at once, far more
  // than the cache holds. So a block begins at the multiple of the window
  // length inside its range and takes the keys before it afterwards: all blocks
  // that run together then read the same two or three tiles.
  const std::uint32_t round = max(a.window / kWmmaKeys, 1U) * kWmmaKeys;
  const std::uint32_t turn = (first + round - 1) / round * round;
  const std::uint32_t begin = kFull || turn > last ? first : turn;
  const auto after = [&](std::uint32_t tb) {
    return !kFull && tb == last ? first : tb + kWmmaKeys;
  };

  // Plain vectors: one compiler keeps a uint4 that a lambda captures in stack
  // memory.
  using v4u =
      __attribute__((__vector_size__(4 * sizeof(std::uint32_t)))) std::uint32_t;
  // A thread moves eight values of keys 2n and 2n + 1 of a tile, and in a full
  // block eight halves of one key's rotated steps, the high parts only.
  const std::uint32_t v_key = tid % 8 * 2;
  const std::uint32_t v_run = tid / 8;  // eight dims each
  const std::uint32_t v_step = v_run / 2;
  const std::uint32_t r_run = tid / 16;
  const std::uint32_t r_step = r_run / 2;  // steps 0 .. 3 and 16 .. 19
  // A tile has one thread for each of its dims; the other waves move nothing.
  const bool moves = kThreads == kDim || wave < kDim / kWave;
  v4u v_now[2];
  v4u v_next[2];
  v4u k_next[2];
  // Loads what the thread moves of the tile at `tb` of a plane. The last tile
  // reads its last key again for the keys that are not there.
  const auto row_of = [&](std::uint32_t tb, std::uint32_t key) {
    const std::uint32_t reach = min(tb, t_end - 1);
    const std::uint32_t t = reach + min(key, t_end - 1 - reach);
    if constexpr (kFull) {
      return static_cast<std::size_t>(t);
    } else {
      const std::uint32_t at = reach % a.ring_rows + (t - reach);
      return static_cast<std::size_t>(at < a.ring_rows ? at : at - a.ring_rows);
    }
  };
  const std::size_t col = static_cast<std::size_t>(g) * kDim + v_run * 8;
  const auto load = [&](const std::uint16_t* plane, std::uint32_t tb, v4u* to) {
#pragma unroll
    for (std::uint32_t n = 0; n < 2; ++n)
      to[n] = *reinterpret_cast<const v4u*>(
          plane + row_of(tb, v_key + n) * row_stride + col);
  };
  // Keys that no row of this pass sees may hold anything: their values are
  // zeros here, and the matrix units see +0 products only.
  const std::uint32_t seen = reach_of(max(abs_start, a.pos0));
  // The keys of the tile at `tb`. The keys of a full block are its values, so
  // both come at once; a sliding block takes the values one tile later.
  const auto fetch = [&](std::uint32_t tb) {
    if (!moves)
      return;
    if constexpr (kFull) {
      load(a.vplane, tb, v_next);
      if (r_run < 16) {
        k_next[0] = *reinterpret_cast<const v4u*>(
            a.krot + ((row_of(tb, sub) * a.kv_heads + g) * 32 + r_run) * 8);
      }
    } else {
      load(a.kplane, tb, k_next);
    }
  };
  // The values of the tile before the one that is fetched next.
  const auto advance = [&](std::uint32_t tb) {
    if constexpr (kFull) {
      v_now[0] = v_next[0];
      v_now[1] = v_next[1];
    } else {
      load(a.vplane, tb, v_now);
      if (tb < seen) {
#pragma unroll
        for (std::uint32_t n = 0; n < 2; ++n) {
          if (tb + v_key + n < seen)
            v_now[n] = v4u{};
        }
      }
    }
  };

  // One pointer per use of shared memory; the steps and tiles are constant
  // offsets from it. Values lie [dim][key], keys [key][dim].
  std::uint16_t* const v_to =
      vt + v_step * kTile + v_key / 8 * kTileHalf + v_run % 2 * 64 + v_key % 8;
  std::uint16_t* const k_to =
      kt + v_step * kTile + v_run % 2 * kTileHalf + v_key * 8;
  std::uint16_t* const r_to =
      kt + (r_step < kRotSteps ? r_step : 16 + r_step - kRotSteps) * kTile +
      r_run % 2 * kTileHalf + sub * 8;
  const auto stage_v = [&] {
    if (!moves)
      return;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      *reinterpret_cast<std::uint32_t*>(v_to + e * 16) =
          (v_now[0][e] & 0xFFFFU) | (v_now[1][e] << 16);
      *reinterpret_cast<std::uint32_t*>(v_to + e * 16 + 8) =
          (v_now[0][e] >> 16) | (v_now[1][e] & 0xFFFF0000U);
    }
  };
  const auto stage_k = [&] {
    if (!moves)
      return;
    if constexpr (kFull) {
      // The keys of the pairs that do not rotate are the stored values.
      if (v_step % 16 >= kRotSteps) {
        *reinterpret_cast<v4u*>(k_to) = v_next[0];
        *reinterpret_cast<v4u*>(k_to + 8) = v_next[1];
      }
      if (r_run < 16)
        *reinterpret_cast<v4u*>(r_to) = k_next[0];
    } else {
      *reinterpret_cast<v4u*>(k_to) = k_next[0];
      *reinterpret_cast<v4u*>(k_to + 8) = k_next[1];
    }
  };

  const std::uint16_t* const key = kt + chunk * kTile + sub * 8;
  const std::uint16_t* const value = vt + chunk * kWaveSteps * kTile + sub * 8;
  float* const part_to = &spart[wave][half_id][sub];
  // Partial scores of this wave's k-steps for the keys in shared memory.
  const auto score = [&] {
    v8f c = Zeros();
    v16h ahead = LoadTileRow(key);
    KeepOrder();
#pragma unroll
    for (std::uint32_t m = 0; m < kWaveSteps; ++m) {
      const v16h k = ahead;
      if (m + 1 < kWaveSteps)
        ahead = LoadTileRow(key + (m + 1) * kChunks * kTile);
      c = Wmma(q[m], k, c);
      KeepOrder();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      part_to[2 * i * 17] = c[i];
  };

  fetch(begin);
  stage_k();
  advance(begin);
  fetch(after(begin));
  LdsBarrier();
  score();

  // kEdge: some rows' windows start in this tile. kOwn: the tile holds rows of
  // this block. kMore: another tile follows.
  const auto step = [&](std::uint32_t tb, auto edge_tag, auto own_tag,
                        auto more_tag) {
    constexpr bool kEdge = decltype(edge_tag)::value;
    constexpr bool kOwn = decltype(own_tag)::value;
    constexpr bool kMore = decltype(more_tag)::value;
    LdsBarrier();
#pragma unroll
    for (std::uint32_t r = 0; r < kRowsPerThread; ++r) {
      const std::uint32_t row = r * (kThreads / 16) + tid / 16;
      const float* const part = &spart[row / 16 * kChunks][row % 16][sub];
      float s = part[0];
#pragma unroll
      for (std::uint32_t j = 1; j < kChunks; ++j)
        s += part[j * 16 * 17];
      if constexpr (kFull)
        s *= 1.0F / kWmmaScoreScale;
      if constexpr (kEdge || kOwn) {
        const std::uint32_t t = tb + sub;
        const std::uint32_t pos = abs_start + row / kGroup;
        bool see = true;
        if constexpr (kOwn)
          see = t < t_end && t <= pos;
        if constexpr (!kFull)
          see = see && t + a.window > pos;
        s = see ? s : -INFINITY;
      }
      if (__ballot(s > top[r] + kLeanReach) != 0) {
        float mx = s;
#pragma unroll
        for (int bit = 8; bit >= 1; bit >>= 1)
          mx = fmaxf(mx, __shfl_xor(mx, bit, 16));
        if (mx > top[r] + kLeanReach) {
          const float by = __expf(top[r] - mx);
          top[r] = mx;
          mass[r] *= by;
          if (sub == 0) {
            row_scale[row] = by;
            row_moved[row] = tb + 1;
            tile_moved[row / 16] = tb + 1;
          }
        }
      }
      const auto h = static_cast<_Float16>(__expf(s - top[r]) * kLeanPScale);
      p_lds[row * kPStride + sub] = __builtin_bit_cast(std::uint16_t, h);
      // The sum takes the weights as the products do.
      mass[r] += static_cast<float>(h);
    }
    stage_v();
    if constexpr (kMore) {
      stage_k();
      KeepOrder();
      const std::uint32_t next = after(tb);
      advance(next);
      fetch(after(next));
    }
    LdsBarrier();

    if (__builtin_amdgcn_readfirstlane(tile_moved[rb]) == tb + 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t row = rb * 16 + 2 * i + half_id;
        const float by = row_moved[row] == tb + 1 ? row_scale[row] : 1.0F;
#pragma unroll
        for (int t = 0; t < static_cast<int>(kWaveSteps); ++t)
          o[t][i] *= by;
      }
    }
    const v16h p = LoadHalfFrag(p_lds + arow * kPStride);
    v16h ahead = LoadTileRow(value);
    KeepOrder();
#pragma unroll
    for (std::uint32_t t = 0; t < kWaveSteps; ++t) {
      const v16h b = ahead;
      if (t + 1 < kWaveSteps)
        ahead = LoadTileRow(value + (t + 1) * kTile);
      if constexpr (kEdge || kOwn) {
        v16h above;
        v16h below;
        SignParts(b, above, below);
        o[t] = Wmma(p, above, o[t]);
        const v8f c = Wmma(p, below, Zeros());
#pragma unroll
        for (int i = 0; i < 8; ++i)
          o[t][i] -= c[i];
      } else {
        o[t] = Wmma(p, b, o[t]);
      }
      Finish(o[t]);
      KeepOrder();
    }
    if constexpr (kMore)
      score();
  };
  using Yes = std::true_type;
  using No = std::false_type;
  std::uint32_t tb = begin;
  if constexpr (kFull) {
    for (; tb < own; tb += kWmmaKeys)
      step(tb, No{}, No{}, Yes{});
    for (; tb < last; tb += kWmmaKeys)
      step(tb, Yes{}, Yes{}, Yes{});
    step(tb, Yes{}, Yes{}, No{});
  } else {
    // The scores that follow the last tile here are read by nobody.
    for (; tb < edge; tb += kWmmaKeys)
      step(tb, Yes{}, No{}, Yes{});
    for (; tb < own; tb += kWmmaKeys)
      step(tb, No{}, No{}, Yes{});
    for (; tb <= last; tb += kWmmaKeys)
      step(tb, Yes{}, Yes{}, Yes{});
    if (begin != first) {
      for (tb = first; tb < min(edge, begin); tb += kWmmaKeys)
        step(tb, Yes{}, No{}, Yes{});
      for (; tb < begin; tb += kWmmaKeys)
        step(tb, No{}, No{}, Yes{});
    }
  }

#pragma unroll
  for (std::uint32_t r = 0; r < kRowsPerThread; ++r) {
#pragma unroll
    for (int bit = 8; bit >= 1; bit >>= 1)
      mass[r] += __shfl_xor(mass[r], bit, 16);
    if (sub == 0)
      row_mass[r * (kThreads / 16) + tid / 16] = mass[r];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t row = rb * 16 + 2 * i + half_id;
    const std::uint32_t at = abs_start + row / kGroup;
    if (at < a.pos0 || at >= a.pos0 + a.n_rows)
      continue;
    const float inv = 1.0F / row_mass[row];
    const std::size_t obase =
        (static_cast<std::size_t>(at - a.pos0) * a.q_heads + g * kGroup +
         row % kGroup) *
        kDim;
#pragma unroll
    for (int t = 0; t < static_cast<int>(kWaveSteps); ++t) {
      const std::size_t oi =
          obase + (chunk * kWaveSteps + static_cast<std::uint32_t>(t)) * 16 +
          sub;
      const float v = o[t][i] * inv;
      if (a.half_out != 0) {
        reinterpret_cast<__half*>(a.out)[oi] = static_cast<__half>(v);
      } else {
        a.out[oi] = v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Reply steps over long conversations on the matrix units: up to four query
// rows of one KV head over one split of the keys, for the decode step and the
// verify pass alike.
//
// The products are the lean ones of FullPromptKernel: queries, keys and
// weights as one half each. The keys that rotate are formed here, two pairs of
// one key per thread and tile; their angles start from the reference rule at
// the split's first tile and advance by 16 positions a tile. A split leaves its
// maximum, its sum and its weighted values for CombineKernel.
//
// A row's bits do not depend on the rows beside it: the splits, the tiles and
// the order of every sum follow from its position. The tile that holds the
// row's own position takes the split by sign of WmmaPrefillKernel, every tile
// before it the plain product, whichever the other rows of the block need.
// ---------------------------------------------------------------------------

struct FullSplitArgs {
  const float* q;
  const std::uint16_t* vplane;
  const float* k_norm;
  const float* factors;
  float* part_acc;  // n_rows regions, acc_stride floats apart
  float* part_ml;   // n_rows regions, ml_stride floats apart
  float theta_scale;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t chunk;  // keys a split, a multiple of kWmmaKeys
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t acc_stride;
  std::uint32_t ml_stride;
};

constexpr std::uint32_t kSplitRows = 4;        // query rows a block
constexpr std::uint32_t kFullSplitFrom = 256;  // keys from which it is used

__global__ void __launch_bounds__(512, 8)
    FullSplitKernel(const FullSplitArgs a) {
  constexpr std::uint32_t kDim = kFullDim;
  constexpr std::uint32_t kGroup = 8;   // query heads per KV head
  constexpr std::uint32_t kChunks = 8;  // waves per 16-row block
  constexpr std::uint32_t kRows = kSplitRows * kGroup;
  constexpr std::uint32_t kPStride = kWmmaKeys + 8;
  constexpr std::uint32_t kPvTiles = 4;  // dim tiles per wave

  // Values [dim][key] and keys [key][dim] in the layout of FullPromptKernel.
  __shared__ __attribute__((aligned(16))) std::uint16_t vt[32 * kTile];
  __shared__ __attribute__((aligned(16))) std::uint16_t kt[32 * kTile];
  __shared__ __attribute__((aligned(16))) std::uint16_t p_lds[kRows * kPStride];
  __shared__ float spart[2 * kChunks][16][17];
  __shared__ float row_m[kRows];
  __shared__ float row_l[kRows];
  __shared__ float row_alpha[kRows];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub = tid % 16;
  const std::uint32_t half_id = (tid % kWave) / 16;
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const std::uint32_t rb = wave / kChunks;
  const std::uint32_t chunk = wave % kChunks;
  const std::uint32_t g = blockIdx.y;
  const std::uint32_t row0 = blockIdx.z * kSplitRows;  // of the launch
  const std::uint32_t t_begin = blockIdx.x * a.chunk;
  const std::uint32_t t_end = min(t_begin + a.chunk, a.pos0 + a.n_rows);
  const std::size_t row_stride = static_cast<std::size_t>(a.kv_heads) * kDim;
  if (tid < kRows) {
    row_m[tid] = -INFINITY;
    row_l[tid] = 0.0F;
  }

  const bool rot = chunk < kRotSteps;
  const std::uint32_t arow = rb * 16 + sub;
  const std::uint32_t a_row = row0 + arow / kGroup;
  const bool a_live = a_row < a.n_rows;
  const float* qrow =
      a.q + (static_cast<std::size_t>(a_live ? a_row : 0) * a.q_heads +
             g * kGroup + arow % kGroup) *
                kDim;
  v16h q_hi[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    // As in FullPromptKernel: a step that rotates takes its scale from the
    // key, the others carry it here. A row outside the launch counts as zeros.
    const std::uint32_t ks = chunk + static_cast<std::uint32_t>(m) * kChunks;
    const bool scaled = m % 2 != 0 || !rot;
    float x[16];
#pragma unroll
    for (int e = 0; e < 16; e += 4) {
      const float4 v = *reinterpret_cast<const float4*>(qrow + ks * 16 + e);
      const float4 n = *reinterpret_cast<const float4*>(a.k_norm + ks * 16 + e);
      const float vs[4] = {v.x, v.y, v.z, v.w};
      const float ns[4] = {n.x, n.y, n.z, n.w};
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const float y = a_live ? vs[f] : 0.0F;
        x[e + f] = scaled ? __fmul_rn(y, ns[f]) * kWmmaScoreScale : y;
      }
    }
    v16h rest;
    SplitFrag(x, q_hi[m], rest);
    Finish(q_hi[m]);
  }

  v8f o[kPvTiles];
#pragma unroll
  for (int t = 0; t < static_cast<int>(kPvTiles); ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[t][i] = 0.0F;
    }
  }

  // Two pairs of the key tb + sub for each thread: 32 runs of 2 pairs.
  const std::uint32_t pair0 = tid / 16 * 2;
  float cs[2];
  float sn[2];
  float cs16[2];
  float sn16[2];
  float kn_lo[2];
  float kn_hi[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const std::uint32_t p = pair0 + static_cast<std::uint32_t>(e);
    const float factor = a.factors != nullptr ? a.factors[p] : 1.0F;
    PairCosSin(RopeTheta(t_begin + sub, p, a.theta_scale), factor, cs[e],
               sn[e]);
    PairCosSin(RopeTheta(kWmmaKeys, p, a.theta_scale), factor, cs16[e],
               sn16[e]);
    kn_lo[e] = a.k_norm[p] * kWmmaScoreScale;
    kn_hi[e] = a.k_norm[kDim / 2 + p] * kWmmaScoreScale;
  }

  // A thread reads eight values of keys 2n and 2n + 1 of a tile, and the two
  // pairs it rotates.
  const std::uint32_t v_key = tid % 8 * 2;
  const std::uint32_t v_run = tid / 8;  // of 64
  const std::uint32_t v_step = v_run / 2;
  using v4u =
      __attribute__((__vector_size__(4 * sizeof(std::uint32_t)))) std::uint32_t;
  v4u pv0;
  v4u pv1;
  std::uint32_t pr_lo;
  std::uint32_t pr_hi;
  const auto fetch = [&](std::uint32_t tb) {
    const std::uint32_t last = t_end - 1;
    const std::uint16_t* head = a.vplane + static_cast<std::size_t>(g) * kDim;
    const std::uint16_t* col = head + v_run * 8;
    pv0 =
        *reinterpret_cast<const v4u*>(col + min(tb + v_key, last) * row_stride);
    pv1 = *reinterpret_cast<const v4u*>(col +
                                        min(tb + v_key + 1, last) * row_stride);
    const std::uint16_t* pair = head + min(tb + sub, last) * row_stride + pair0;
    pr_lo = *reinterpret_cast<const std::uint32_t*>(pair);
    pr_hi = *reinterpret_cast<const std::uint32_t*>(pair + kDim / 2);
  };

  std::uint16_t* const v_to =
      vt + v_step * kTile + v_key / 8 * kTileHalf + v_run % 2 * 64 + v_key % 8;
  std::uint16_t* const k_to =
      kt + v_step * kTile + v_run % 2 * kTileHalf + v_key * 8;
  std::uint16_t* const r_to = kt + pair0 / 16 * kTile +
                              pair0 % 16 / 8 * kTileHalf + sub * 8 + pair0 % 8;
  const std::uint16_t* const key = kt + chunk * kTile + sub * 8;
  const std::uint16_t* const value = vt + chunk * kPvTiles * kTile + sub * 8;
  float* const part_to = &spart[wave][half_id][sub];
  const std::uint32_t ar = tid / kWmmaKeys;
  const float* const part = &spart[ar / 16 * kChunks][ar % 16][sub];
  std::uint16_t* const p_to = p_lds + ar * kPStride + sub;
  const std::uint16_t* const weight = p_lds + arow * kPStride;
  const float* const scale = row_alpha + rb * 16 + half_id;
  const std::uint32_t s_row = row0 + ar / kGroup;
  const std::uint32_t s_pos = a.pos0 + s_row;

  // The first tile that holds a position of this block's rows.
  const std::uint32_t own = (a.pos0 + row0) / kWmmaKeys * kWmmaKeys;
  fetch(t_begin);
  const auto tile = [&](std::uint32_t tb, auto ending) {
    constexpr bool kEnding = decltype(ending)::value;
    LdsBarrier();
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      *reinterpret_cast<std::uint32_t*>(v_to + e * 16) =
          (pv0[e] & 0xFFFFU) | (pv1[e] << 16);
      *reinterpret_cast<std::uint32_t*>(v_to + e * 16 + 8) =
          (pv0[e] >> 16) | (pv1[e] & 0xFFFF0000U);
    }
    if (v_step % 16 >= kRotSteps) {
      *reinterpret_cast<v4u*>(k_to) = pv0;
      *reinterpret_cast<v4u*>(k_to + 8) = pv1;
    }
    {
      float lo[2] = {HalfBitsToFloat(pr_lo & 0xFFFFU) * kn_lo[0],
                     HalfBitsToFloat(pr_lo >> 16) * kn_lo[1]};
      float hi[2] = {HalfBitsToFloat(pr_hi & 0xFFFFU) * kn_hi[0],
                     HalfBitsToFloat(pr_hi >> 16) * kn_hi[1]};
      std::uint32_t w[2] = {0, 0};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        RotatePair(lo[e], hi[e], cs[e], sn[e]);
        w[0] |= FloatToHalfBits(lo[e]) << (16 * e);
        w[1] |= FloatToHalfBits(hi[e]) << (16 * e);
        RotatePair(cs[e], sn[e], cs16[e], sn16[e]);
      }
      *reinterpret_cast<std::uint32_t*>(r_to) = w[0];
      *reinterpret_cast<std::uint32_t*>(r_to + 16 * kTile) = w[1];
    }
    KeepOrder();
    if (tb + kWmmaKeys < t_end) {
      fetch(tb + kWmmaKeys);
    }
    LdsBarrier();

    // Partial scores of this wave's k-steps for key tb + sub.
    {
      v8f c = Zeros();
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        c = Wmma(q_hi[2 * m], LoadTileRow(key + m * 16 * kTile), c);
        KeepOrder();
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        c = Wmma(q_hi[2 * m + 1], LoadTileRow(key + (8 + m * 16) * kTile), c);
        KeepOrder();
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        part_to[2 * i * 17] = c[i];
      }
    }
    LdsBarrier();

    // Online softmax: 16 lanes per row, one per key.
    {
      const std::uint32_t t = tb + sub;
      const bool valid = s_row < a.n_rows && t < t_end && t <= s_pos;
      float s = 0.0F;
#pragma unroll
      for (std::uint32_t j = 0; j < kChunks; ++j) {
        s += part[j * 16 * 17];
      }
      s *= 1.0F / kWmmaScoreScale;
      s = valid ? s : -INFINITY;
      float mx = s;
#pragma unroll
      for (int bit = 8; bit >= 1; bit >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, bit, 16));
      }
      const float m_old = row_m[ar];
      const float m_new = fmaxf(m_old, mx);
      float alpha = 1.0F;
      float p = 0.0F;
      if (m_new != -INFINITY) {
        alpha = expf(m_old - m_new);
        p = valid ? expf(s - m_new) : 0.0F;
      }
      float sum = p;
#pragma unroll
      for (int bit = 8; bit >= 1; bit >>= 1) {
        sum += __shfl_xor(sum, bit, 16);
      }
      p_to[0] = static_cast<std::uint16_t>(FloatToHalfBits(p * kWmmaPScale));
      if (sub == 0) {
        row_m[ar] = m_new;
        row_l[ar] = row_l[ar] * alpha + sum;
        row_alpha[ar] = alpha;
      }
    }
    LdsBarrier();

    // Values: this wave's 4 dim tiles of row block rb.
    {
      float al[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        al[i] = scale[2 * i];
      }
      const v16h ah = LoadHalfFrag(weight);
#pragma unroll
      for (int t = 0; t < static_cast<int>(kPvTiles); ++t) {
        const v16h b = LoadTileRow(value + t * kTile);
        v8f c = Wmma(ah, b, Zeros());
        if constexpr (kEnding) {
          v16h side;
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const bool neg =
                (__builtin_bit_cast(std::uint16_t, _Float16(b[e])) & 0x8000U) !=
                0;
            side[e] = neg ? static_cast<_Float16>(0.0F) : b[e];
          }
          v8f cp = Wmma(ah, side, Zeros());
          Finish(cp);
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            const bool neg =
                (__builtin_bit_cast(std::uint16_t, _Float16(b[e])) & 0x8000U) !=
                0;
            side[e] = neg ? static_cast<_Float16>(-b[e])
                          : static_cast<_Float16>(0.0F);
          }
          const v8f cn = Wmma(ah, side, Zeros());
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const std::uint32_t at =
                a.pos0 + row0 + (rb * 16 + 2 * i + half_id) / kGroup;
            c[i] = at / kWmmaKeys * kWmmaKeys == tb ? cp[i] - cn[i] : c[i];
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o[t][i] = o[t][i] * al[i] + c[i];
        }
        Finish(o[t]);
      }
    }
  };
  std::uint32_t tb = t_begin;
  for (; tb < t_end && tb < own; tb += kWmmaKeys) {
    tile(tb, std::false_type{});
  }
  for (; tb < t_end; tb += kWmmaKeys) {
    tile(tb, std::true_type{});
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t row = rb * 16 + 2 * i + half_id;
    const std::uint32_t at = row0 + row / kGroup;
    if (at >= a.n_rows) {
      continue;
    }
    const std::size_t slot = static_cast<std::size_t>(blockIdx.x) * a.q_heads +
                             g * kGroup + row % kGroup;
    if (chunk == 0 && sub == 0) {
      float* pml = a.part_ml + static_cast<std::size_t>(at) * a.ml_stride;
      pml[slot * 2] = row_m[row];
      pml[slot * 2 + 1] = row_l[row];
    }
    float* pacc =
        a.part_acc + static_cast<std::size_t>(at) * a.acc_stride + slot * kDim;
#pragma unroll
    for (int t = 0; t < static_cast<int>(kPvTiles); ++t) {
      pacc[(chunk * kPvTiles + static_cast<std::uint32_t>(t)) * 16 + sub] =
          o[t][i] * (1.0F / kWmmaPScale);
    }
  }
}

// ---------------------------------------------------------------------------
// Split combine: out = sum_s e^(m_s - M) acc_s / sum_s e^(m_s - M) l_s.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(kCombineThreads)
    CombineKernel(const float* __restrict__ part_acc,
                  const float* __restrict__ part_ml, std::uint32_t n_splits,
                  std::uint32_t q_heads, std::uint32_t dim,
                  std::uint32_t acc_stride, std::uint32_t ml_stride,
                  float* __restrict__ out) {
  __shared__ float wts[kMaxCombineSplits];
  __shared__ float s_inv;
  const std::uint32_t h = blockIdx.x;
  // One block per query head and row; the rows lie a stride apart.
  const std::size_t row = blockIdx.y;
  part_acc += row * acc_stride;
  part_ml += row * ml_stride;
  out += row * q_heads * dim;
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

/// Work-group processors of the current device, which is what HIP counts as
/// multiprocessors on this family (20 on a GPU of 40 compute units).
[[nodiscard]] std::uint32_t WorkGroupProcessors() {
  thread_local int last = -1;
  thread_local std::uint32_t processors = 20;
  int device = 0;
  if (hipGetDevice(&device) == hipSuccess && device != last) {
    int count = 0;
    if (hipDeviceGetAttribute(&count, hipDeviceAttributeMultiprocessorCount,
                              device) == hipSuccess &&
        count > 0) {
      processors = static_cast<std::uint32_t>(count);
      last = device;
    }
  }
  return processors;
}

/// The splits of FullSplitKernel: as many as let the blocks of one row group
/// run at once, two on a work-group processor. With more, some wait for a whole
/// block, and every split adds its partial sums to what CombineKernel reads.
[[nodiscard]] SplitPlan MatrixSplits(std::uint32_t n_keys,
                                     std::uint32_t kv_heads) {
  const std::uint32_t most =
      std::clamp(2U * WorkGroupProcessors() / kv_heads, 1U, kFullMaxSplits);
  std::uint32_t chunk = (n_keys + most - 1) / most;
  chunk = std::max((chunk + 31U) / 32U * 32U, kFullMinChunk);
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

/// n_rows rows whose partials lie acc_stride and ml_stride floats apart.
Gemma4Status LaunchCombine(float* part_acc, float* part_ml,
                           std::uint32_t splits, std::uint32_t q_heads,
                           std::uint32_t dim, float* out, hipStream_t stream,
                           std::uint32_t n_rows = 1,
                           std::uint32_t acc_stride = 0,
                           std::uint32_t ml_stride = 0) {
  hipLaunchKernelGGL(CombineKernel, dim3(q_heads, n_rows),
                     dim3(kCombineThreads), 0, stream, part_acc, part_ml,
                     splits, q_heads, dim, acc_stride, ml_stride, out);
  return LaunchStatus();
}

/// SUPERROC_G4_SPLIT_ATTENTION, read once: 0 keeps the full attention of the
/// reply steps on the one-row and shared-row kernels at every length.
[[nodiscard]] bool SplitAttentionOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_G4_SPLIT_ATTENTION");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
  }();
  return on;
}

/// Whether a row over `n_keys` keys takes FullSplitKernel. A function of the
/// row's own length, so the decode step and every verify pass agree on it.
[[nodiscard]] bool TakesFullSplit(std::uint32_t n_keys,
                                  const Gemma4RopeParams& rope,
                                  std::uint32_t group) {
  return n_keys >= kFullSplitFrom && group == 8 && rope.rot_pairs != 0 &&
         rope.rot_pairs <= 16 * kRotSteps && SplitAttentionOn();
}

Gemma4Status LaunchFullSplit(const float* q, const Gemma4FullPlaneView& plane,
                             const float* k_norm, const Gemma4RopeParams& rope,
                             std::uint32_t pos0, std::uint32_t n_rows,
                             std::uint32_t q_heads, const SplitPlan& plan,
                             float* part_acc, float* part_ml, float* out,
                             hipStream_t stream) {
  FullSplitArgs a{};
  a.q = q;
  a.vplane = plane.vhat;
  a.k_norm = k_norm;
  a.factors = rope.factors;
  a.part_acc = part_acc;
  a.part_ml = part_ml;
  a.theta_scale = ThetaScale(rope);
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.chunk = plan.chunk;
  a.q_heads = q_heads;
  a.kv_heads = plane.kv_heads;
  a.acc_stride = plan.splits * q_heads * kFullDim;
  a.ml_stride = plan.splits * q_heads * 2;
  hipLaunchKernelGGL(
      FullSplitKernel,
      dim3(plan.splits, plane.kv_heads, (n_rows + kSplitRows - 1) / kSplitRows),
      dim3(512), 0, stream, a);
  const Gemma4Status st = LaunchStatus();
  return st != Gemma4Status::kOk
             ? st
             : LaunchCombine(part_acc, part_ml, plan.splits, q_heads, kFullDim,
                             out, stream, n_rows, a.acc_stride, a.ml_stride);
}

}  // namespace

Gemma4Status Gemma4QkNormRopeWriteSliding(
    float* q, float* k, float* v, const float* q_norm, const float* k_norm,
    float eps, const Gemma4RopeParams& rope, std::uint32_t pos0,
    std::uint32_t n_rows, std::uint32_t q_heads, const Gemma4RingView& ring,
    hipStream_t stream) {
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
  if (n_rows == 0) {
    return Gemma4Status::kOk;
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
  if (q == nullptr || p == nullptr || q_norm == nullptr ||
      plane.vhat == nullptr || !Aligned16(q) || !Aligned16(p) ||
      !Aligned16(plane.vhat) || plane.head_dim != kFullDim ||
      !RopeOk(rope, kFullDim) || plane.kv_heads == 0 || q_heads == 0 ||
      q_heads % plane.kv_heads != 0 ||
      static_cast<std::uint64_t>(pos0) + n_rows > plane.capacity ||
      !(eps > 0.0F)) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0) {
    return Gemma4Status::kOk;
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
      ring.rows < ring.window || pos >= 0x7FFFFFFFU) {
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
                                      hipStream_t stream, bool lean,
                                      bool half_out) {
  if (q == nullptr || out == nullptr || ring.k == nullptr ||
      ring.v == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(ring.k) || !Aligned16(ring.v) ||
      ring.head_dim != kSlidingDim || ring.kv_heads == 0 ||
      q_heads != ring.kv_heads * kSlidingGroup || ring.window == 0 ||
      static_cast<std::uint64_t>(n_rows) + ring.window > ring.rows ||
      static_cast<std::uint64_t>(pos0) + n_rows > 0xFFFFFFFFULL) {
    return Gemma4Status::kBadArgument;
  }
  if (half_out && !lean) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0) {
    return Gemma4Status::kOk;
  }
  WmmaPrefillArgs a{};
  a.q = q;
  a.kplane = ring.k;
  a.vplane = ring.v;
  a.out = out;
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.q_heads = q_heads;
  a.kv_heads = ring.kv_heads;
  a.ring_rows = ring.rows;
  a.window = ring.window;
  a.half_out = half_out ? 1u : 0u;
  using S = WmmaShape<false>;
  const std::uint32_t n_blocks =
      (pos0 % S::kQueryRows + n_rows + S::kQueryRows - 1) / S::kQueryRows;
  const dim3 grid(n_blocks, ring.kv_heads);
  if (lean) {
    hipLaunchKernelGGL(LeanPromptKernel<false>,
                       dim3(LeanBlocks<false>(pos0, n_rows), ring.kv_heads),
                       dim3(256), 0, stream, a);
  } else {
    hipLaunchKernelGGL(WmmaPrefillKernel<false>, grid, dim3(S::kThreads), 0,
                       stream, a);
  }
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
  const bool split = TakesFullSplit(n_keys, rope, q_heads / plane.kv_heads);
  const SplitPlan plan =
      split ? MatrixSplits(n_keys, plane.kv_heads) : FullSplits(n_keys);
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
    if (split)
      return LaunchFullSplit(q, plane, k_norm, rope, pos, 1, q_heads, plan,
                             part_acc, part_ml, out, stream);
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

std::size_t Gemma4AttnVerifyScratchBytes(std::uint32_t max_context,
                                         std::uint32_t q_heads,
                                         std::uint32_t n_rows) {
  // Full splits peak at 128 keys per split plan once the context reaches
  // 8,192 keys; below that the peak is the split count at max_context itself.
  const std::uint32_t peak_full =
      max_context >= 8192 ? kFullMaxSplits
                          : FullSplits(std::max(max_context, 1U)).splits;
  const std::size_t full = static_cast<std::size_t>(n_rows) *
                           PartialBytes(peak_full, q_heads, kFullDim);
  const std::size_t sliding =
      static_cast<std::size_t>(n_rows) *
      PartialBytes(SlidingSplits(1024).splits, q_heads, kSlidingDim);
  return std::max(full, sliding);
}

Gemma4Status Gemma4AttnSlidingVerify(const float* q, const Gemma4RingView& ring,
                                     std::uint32_t pos0, std::uint32_t n_rows,
                                     std::uint32_t q_heads, float* out,
                                     void* scratch, std::size_t scratch_bytes,
                                     hipStream_t stream) {
  if (q == nullptr || out == nullptr || ring.k == nullptr ||
      ring.v == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(ring.k) || !Aligned16(ring.v) ||
      ring.head_dim != kSlidingDim || ring.kv_heads == 0 ||
      q_heads != ring.kv_heads * kSlidingGroup || ring.window == 0 ||
      ring.rows < ring.window || n_rows == 0 ||
      static_cast<std::uint64_t>(pos0) + n_rows > 0x7FFFFFFFULL) {
    return Gemma4Status::kBadArgument;
  }
  // A sliding row has at most `window` keys, so the group's last row (the most
  // keys) fixes the splits for every row; the split boundaries sit at the same
  // key offsets as the one-row pass, and a group with fewer keys leaves the
  // extra splits empty (the combine drops them).
  const std::uint32_t p_max = pos0 + n_rows - 1;
  const std::uint32_t lo_max =
      p_max + 1 > ring.window ? p_max + 1 - ring.window : 0;
  const SplitPlan plan = SlidingSplits(p_max + 1 - lo_max);
  const std::uint32_t acc_stride = plan.splits * q_heads * kSlidingDim;
  const std::uint32_t ml_stride = plan.splits * q_heads * 2;
  float* part_acc = nullptr;
  float* part_ml = nullptr;
  if (plan.splits > 1) {
    if (scratch == nullptr || !Aligned16(scratch) ||
        plan.splits > kMaxCombineSplits ||
        static_cast<std::size_t>(n_rows) *
                (static_cast<std::size_t>(acc_stride) + ml_stride) *
                sizeof(float) >
            scratch_bytes) {
      return Gemma4Status::kBadArgument;
    }
    part_acc = static_cast<float*>(scratch);
    part_ml = part_acc + static_cast<std::size_t>(n_rows) * acc_stride;
  }
  constexpr std::uint32_t kRows = 8;
  SlidingVerifyArgs a{};
  a.q = q;
  a.k = ring.k;
  a.v = ring.v;
  a.out = out;
  a.part_acc = part_acc;
  a.part_ml = part_ml;
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.chunk = plan.chunk;
  a.rows = ring.rows;
  a.q_heads = q_heads;
  a.kv_heads = ring.kv_heads;
  a.window = ring.window;
  a.acc_stride = acc_stride;
  a.ml_stride = ml_stride;
  if (plan.splits == 0) {
    return Gemma4Status::kOk;
  }
  const std::uint32_t groups = (n_rows + kRows - 1) / kRows;
  hipLaunchKernelGGL((SlidingVerifyKernel<kRows>),
                     dim3(plan.splits, ring.kv_heads, groups),
                     dim3(kRows * kWave), 0, stream, a);
  Gemma4Status st = LaunchStatus();
  if (st != Gemma4Status::kOk || plan.splits == 1) {
    return st;
  }
  return LaunchCombine(part_acc, part_ml, plan.splits, q_heads, kSlidingDim,
                       out, stream, n_rows, acc_stride, ml_stride);
}

Gemma4Status Gemma4AttnFullVerify(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos0, std::uint32_t n_rows,
    std::uint32_t q_heads, float* out, void* scratch, std::size_t scratch_bytes,
    hipStream_t stream) {
  if (q == nullptr || out == nullptr || k_norm == nullptr ||
      plane.vhat == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(plane.vhat) || plane.head_dim != kFullDim ||
      !RopeOk(rope, kFullDim) || plane.kv_heads == 0 || q_heads == 0 ||
      q_heads % plane.kv_heads != 0 ||
      (q_heads / plane.kv_heads) % kFullHeadsPerWave != 0 ||
      q_heads / kFullHeadsPerWave > 8 || n_rows == 0 ||
      static_cast<std::uint64_t>(pos0) + n_rows > plane.capacity) {
    return Gemma4Status::kBadArgument;
  }
  const std::uint32_t group = q_heads / plane.kv_heads;
  const bool split = TakesFullSplit(pos0 + n_rows, rope, group);
  const auto plan_of = [&](std::uint32_t n_keys) {
    return split ? MatrixSplits(n_keys, plane.kv_heads) : FullSplits(n_keys);
  };
  const SplitPlan plan = plan_of(pos0 + n_rows);
  // Rows share one chunk and one kernel unless the window straddles a step of
  // either; then the rows run one at a time, which is the single-row result by
  // construction.
  bool shared = true;
  for (std::uint32_t r = 0; r < n_rows; ++r) {
    if (plan_of(pos0 + r + 1).chunk != plan.chunk ||
        TakesFullSplit(pos0 + r + 1, rope, group) != split) {
      shared = false;
      break;
    }
  }
  // The shared kernel runs one head wave (4 query heads) per row per 8 heads
  // of the group, two at most (its launch bound); a wider group keeps the
  // one-row pass.
  const std::uint32_t hpr = group / kFullHeadsPerWave;
  if (hpr > 2) {
    shared = false;
  }
  if (!shared) {
    for (std::uint32_t r = 0; r < n_rows; ++r) {
      const Gemma4Status rs = Gemma4AttnFullDecode(
          q + static_cast<std::size_t>(r) * q_heads * kFullDim, plane, k_norm,
          rope, pos0 + r, q_heads,
          out + static_cast<std::size_t>(r) * q_heads * kFullDim, scratch,
          scratch_bytes, stream);
      if (rs != Gemma4Status::kOk) {
        return rs;
      }
    }
    return Gemma4Status::kOk;
  }
  const std::uint32_t acc_stride = plan.splits * q_heads * kFullDim;
  const std::uint32_t ml_stride = plan.splits * q_heads * 2;
  float* part_acc = nullptr;
  float* part_ml = nullptr;
  if (plan.splits > 1) {
    if (scratch == nullptr || !Aligned16(scratch) ||
        plan.splits > kMaxCombineSplits ||
        static_cast<std::size_t>(n_rows) *
                (static_cast<std::size_t>(acc_stride) + ml_stride) *
                sizeof(float) >
            scratch_bytes) {
      return Gemma4Status::kBadArgument;
    }
    part_acc = static_cast<float*>(scratch);
    part_ml = part_acc + static_cast<std::size_t>(n_rows) * acc_stride;
    if (split)
      return LaunchFullSplit(q, plane, k_norm, rope, pos0, n_rows, q_heads,
                             plan, part_acc, part_ml, out, stream);
  }
  constexpr std::uint32_t kRows = 4;
  FullVerifyArgs a{};
  a.q = q;
  a.vhat = plane.vhat;
  a.k_norm = k_norm;
  a.factors = rope.factors;
  a.out = out;
  a.part_acc = part_acc;
  a.part_ml = part_ml;
  a.theta_scale = ThetaScale(rope);
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.n_keys_max = pos0 + n_rows;
  a.chunk = plan.chunk;
  a.q_heads = q_heads;
  a.kv_heads = plane.kv_heads;
  a.acc_stride = acc_stride;
  a.ml_stride = ml_stride;
  if (plan.splits == 0) {
    return Gemma4Status::kOk;
  }
  const std::uint32_t groups = (n_rows + kRows - 1) / kRows;
  hipLaunchKernelGGL((FullVerifyKernel<kRows>),
                     dim3(plan.splits, plane.kv_heads, groups),
                     dim3(kRows * hpr * kWave), 0, stream, a);
  Gemma4Status st = LaunchStatus();
  if (st != Gemma4Status::kOk || plan.splits == 1) {
    return st;
  }
  return LaunchCombine(part_acc, part_ml, plan.splits, q_heads, kFullDim, out,
                       stream, n_rows, acc_stride, ml_stride);
}

std::size_t Gemma4AttnFullPrefillScratchBytes(std::uint32_t n_keys,
                                              std::uint32_t kv_heads,
                                              std::uint32_t rot_pairs) {
  const std::uint32_t rot_steps = (rot_pairs + 15) / 16;
  return static_cast<std::size_t>(n_keys) * kv_heads * 2 * (32 * rot_steps) *
         sizeof(std::uint16_t);
}

Gemma4Status Gemma4AttnFullPrefill(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos0, std::uint32_t n_rows,
    std::uint32_t q_heads, float* out, void* scratch, std::size_t scratch_bytes,
    std::uint32_t rot_pairs, hipStream_t stream, bool lean, bool half_out) {
  using S = WmmaShape<true>;
  if (q == nullptr || out == nullptr || k_norm == nullptr ||
      plane.vhat == nullptr || !Aligned16(q) || !Aligned16(out) ||
      !Aligned16(plane.vhat) || plane.head_dim != kFullDim ||
      !RopeOk(rope, kFullDim) || plane.kv_heads == 0 ||
      q_heads != plane.kv_heads * S::kGroup ||
      static_cast<std::uint64_t>(pos0) + n_rows > plane.capacity) {
    return Gemma4Status::kBadArgument;
  }
  const std::uint32_t n_keys = pos0 + n_rows;
  const std::uint32_t n_blocks =
      (pos0 % S::kQueryRows + n_rows + S::kQueryRows - 1) / S::kQueryRows;
  const dim3 grid(n_blocks, plane.kv_heads);
  // The fast form takes keys formed beforehand and the 4 rotating steps of
  // both model sizes; anything else forms each key where it is read.
  const bool preformed =
      scratch != nullptr && Aligned16(scratch) &&
      (rot_pairs + 15) / 16 == kRotSteps &&
      scratch_bytes >=
          Gemma4AttnFullPrefillScratchBytes(n_keys, plane.kv_heads, rot_pairs);
  if (half_out && (!lean || !preformed)) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0) {
    return Gemma4Status::kOk;
  }
  WmmaPrefillArgs a{};
  a.q = q;
  a.kplane = plane.vhat;
  a.vplane = plane.vhat;
  a.k_norm = k_norm;
  a.factors = rope.factors;
  a.out = out;
  a.theta_scale = ThetaScale(rope);
  a.pos0 = pos0;
  a.n_rows = n_rows;
  a.q_heads = q_heads;
  a.kv_heads = plane.kv_heads;
  a.half_out = half_out ? 1u : 0u;
  if (!preformed) {
    // Without pre-formed keys there is the exact form only.
    hipLaunchKernelGGL(WmmaPrefillKernel<true>, grid, dim3(S::kThreads), 0,
                       stream, a);
    return LaunchStatus();
  }
  std::uint16_t* krot = static_cast<std::uint16_t*>(scratch);
  a.krot = krot;
  KrotFormArgs f{};
  f.vplane = plane.vhat;
  f.k_norm = k_norm;
  f.factors = rope.factors;
  f.krot = krot;
  f.theta_scale = a.theta_scale;
  f.n_keys = n_keys;
  f.kv_heads = plane.kv_heads;
  f.rot_pairs = rot_pairs;
  constexpr std::uint32_t kPerBlock = kKrotThreads / kWave;
  const std::uint32_t total = n_keys * plane.kv_heads;
  hipLaunchKernelGGL(KrotFormKernel, dim3((total + kPerBlock - 1) / kPerBlock),
                     dim3(kKrotThreads), 0, stream, f);
  Gemma4Status st = LaunchStatus();
  if (st != Gemma4Status::kOk) {
    return st;
  }
  if (lean) {
    hipLaunchKernelGGL(LeanPromptKernel<true>,
                       dim3(LeanBlocks<true>(pos0, n_rows), plane.kv_heads),
                       dim3(kLeanThreads<true>), 0, stream, a);
  } else {
    hipLaunchKernelGGL(FullPromptKernel, grid, dim3(512), 0, stream, a);
  }
  return LaunchStatus();
}

Gemma4Status Gemma4AttnFullPrefill(
    const float* q, const Gemma4FullPlaneView& plane, const float* k_norm,
    const Gemma4RopeParams& rope, std::uint32_t pos0, std::uint32_t n_rows,
    std::uint32_t q_heads, float* out, hipStream_t stream, bool lean) {
  return Gemma4AttnFullPrefill(q, plane, k_norm, rope, pos0, n_rows, q_heads,
                               out, nullptr, 0, 0, stream, lean);
}

}  // namespace superroc::models::gemma4::gpu
