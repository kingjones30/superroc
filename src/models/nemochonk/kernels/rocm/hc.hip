#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "src/models/nemochonk/kernels/rocm/hc.hpp"

namespace superroc::models::nemochonk::rocm {
namespace {

static_assert(kHcStreams == 3, "the stream mix below is written for three");

constexpr std::uint32_t kThreads = 256;

/// Sum over one wave; every lane receives the total.
__device__ __forceinline__ float WaveSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

/// Sum over the block; every thread receives the total. The caller may use it
/// twice in a row: the second call's first barrier ends the first call's read.
__device__ __forceinline__ float BlockSum(float v, float* shared) {
  v = WaveSum(v);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
  }
  return total;
}

/// Float to bfloat16 bits, round to nearest even (not truncation). The
/// float is settled first, as in HalfPair, so the rounding sees one value.
__device__ __forceinline__ std::uint16_t ToBf16(float v) {
  asm volatile("" : "+v"(v));
  std::uint32_t bits = __builtin_bit_cast(std::uint32_t, v);
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return 0x7fc0;  // NaN stays a quiet NaN, never an infinity.
  }
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

/// Bfloat16 bits back to the float with those bits.
__device__ __forceinline__ float FromBf16(std::uint16_t bits) {
  return __builtin_bit_cast(float, static_cast<std::uint32_t>(bits) << 16);
}

/// Four bfloat16 stream values as floats: one 8-byte load (stream element
/// offsets are multiples of four, so the load stays 8-byte aligned).
__device__ __forceinline__ float4 LoadBf16_4(const std::uint16_t* p) {
  const uint2 packed = *reinterpret_cast<const uint2*>(p);
  return float4{FromBf16(static_cast<std::uint16_t>(packed.x)),
                FromBf16(static_cast<std::uint16_t>(packed.x >> 16)),
                FromBf16(static_cast<std::uint16_t>(packed.y)),
                FromBf16(static_cast<std::uint16_t>(packed.y >> 16))};
}

/// Four floats into bfloat16 stream values, one 8-byte store.
__device__ __forceinline__ void StoreBf16_4(std::uint16_t* p, float4 v) {
  uint2 packed;
  packed.x = static_cast<std::uint32_t>(ToBf16(v.x)) |
             (static_cast<std::uint32_t>(ToBf16(v.y)) << 16);
  packed.y = static_cast<std::uint32_t>(ToBf16(v.z)) |
             (static_cast<std::uint32_t>(ToBf16(v.w)) << 16);
  *reinterpret_cast<uint2*>(p) = packed;
}

/// Two values as halves, packed. Both are settled as floats first: the compiler
/// otherwise folds the product before the cast into one instruction that rounds
/// once, and the row would no longer match a float row and a cast after it.
__device__ __forceinline__ std::uint32_t HalfPair(float lo, float hi) {
  asm volatile("" : "+v"(lo), "+v"(hi));
  return static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(lo))) |
         (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hi)))
          << 16);
}

/// One token per block, four hidden elements per thread per step. The fast
/// path holds the mixed row in registers between the norm and the store, so
/// every stream element is read once. `kVecs` is fixed by the model width.
template <bool kPair, bool kBf16 = false>
__global__ void HcReadFastKernel(const float* __restrict__ x,
                                 const float* __restrict__ w0,
                                 const float* __restrict__ g0,
                                 float* __restrict__ out0,
                                 const float* __restrict__ w1,
                                 const float* __restrict__ g1,
                                 float* __restrict__ out1, float eps) {
  constexpr std::uint32_t kVecs = kHcHidden / (4 * kThreads);
  static_assert(kHcHidden == kVecs * 4 * kThreads, "width covers whole steps");
  __shared__ float shared[32];
  const std::size_t base =
      static_cast<std::size_t>(blockIdx.x) * kHcStreams * kHcHidden;
  const float* x0 = x + base;
  const float* x1 = x0 + kHcHidden;
  const float* x2 = x1 + kHcHidden;
  const auto* xb = reinterpret_cast<const std::uint16_t*>(x);
  const std::uint16_t* x0b = xb + base;
  const std::uint16_t* x1b = x0b + kHcHidden;
  const std::uint16_t* x2b = x1b + kHcHidden;
  const float a = w0[0];
  const float b = w0[1];
  const float c = w0[2];
  const float d = kPair ? w1[0] : 0.0f;
  const float e = kPair ? w1[1] : 0.0f;
  const float f = kPair ? w1[2] : 0.0f;
  float4 m0[kVecs];
  float4 m1[kVecs];
  float ss0 = 0.0f;
  float ss1 = 0.0f;
#pragma unroll
  for (std::uint32_t v = 0; v < kVecs; ++v) {
    const std::uint32_t i = (v * kThreads + threadIdx.x) * 4;
    float4 r0;
    float4 r1;
    float4 r2;
    if constexpr (kBf16) {
      r0 = LoadBf16_4(x0b + i);
      r1 = LoadBf16_4(x1b + i);
      r2 = LoadBf16_4(x2b + i);
    } else {
      r0 = *reinterpret_cast<const float4*>(x0 + i);
      r1 = *reinterpret_cast<const float4*>(x1 + i);
      r2 = *reinterpret_cast<const float4*>(x2 + i);
    }
    m0[v].x = a * r0.x + b * r1.x + c * r2.x;
    m0[v].y = a * r0.y + b * r1.y + c * r2.y;
    m0[v].z = a * r0.z + b * r1.z + c * r2.z;
    m0[v].w = a * r0.w + b * r1.w + c * r2.w;
    ss0 += m0[v].x * m0[v].x;
    ss0 += m0[v].y * m0[v].y;
    ss0 += m0[v].z * m0[v].z;
    ss0 += m0[v].w * m0[v].w;
    if constexpr (kPair) {
      m1[v].x = d * r0.x + e * r1.x + f * r2.x;
      m1[v].y = d * r0.y + e * r1.y + f * r2.y;
      m1[v].z = d * r0.z + e * r1.z + f * r2.z;
      m1[v].w = d * r0.w + e * r1.w + f * r2.w;
      ss1 += m1[v].x * m1[v].x;
      ss1 += m1[v].y * m1[v].y;
      ss1 += m1[v].z * m1[v].z;
      ss1 += m1[v].w * m1[v].w;
    }
  }
  const float scale0 =
      rsqrtf(BlockSum(ss0, shared) / static_cast<float>(kHcHidden) + eps);
  float scale1 = 0.0f;
  if constexpr (kPair) {
    scale1 =
        rsqrtf(BlockSum(ss1, shared) / static_cast<float>(kHcHidden) + eps);
  }
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * kHcHidden;
  float* o0 = out0 + row;
  float* o1 = kPair ? out1 + row : nullptr;
#pragma unroll
  for (std::uint32_t v = 0; v < kVecs; ++v) {
    const std::uint32_t i = (v * kThreads + threadIdx.x) * 4;
    const float4 gv0 = *reinterpret_cast<const float4*>(g0 + i);
    const float4 out_0 = float4{m0[v].x * scale0 * gv0.x,
                                m0[v].y * scale0 * gv0.y,
                                m0[v].z * scale0 * gv0.z,
                                m0[v].w * scale0 * gv0.w};
    *reinterpret_cast<float4*>(o0 + i) = out_0;
    if constexpr (kPair) {
      const float4 gv1 = *reinterpret_cast<const float4*>(g1 + i);
      const float4 out_1 = float4{m1[v].x * scale1 * gv1.x,
                                  m1[v].y * scale1 * gv1.y,
                                  m1[v].z * scale1 * gv1.z,
                                  m1[v].w * scale1 * gv1.w};
      *reinterpret_cast<float4*>(o1 + i) = out_1;
    }
  }
}

/// Write + read in one launch (fixed model width): one token per block, four
/// hidden elements per thread per step. The stream update is stored and held
/// in registers; the read takes the updated rows from there, so the streams
/// are read and written once. `kPair` also mixes and normalizes the second
/// read row (HcRead2). `kHalf` stores the first read row as halves at `out0`.
/// The arithmetic matches HcWriteVecKernel followed by HcReadFastKernel.
template<bool kPair, bool kHalf, bool kBf16 = false>
__global__ void HcWriteReadFastKernel(
    float* __restrict__ x, const float* __restrict__ mix,
    const float* __restrict__ inject, const float* __restrict__ u,
    const float* __restrict__ rw0, const float* __restrict__ rg0,
    float* __restrict__ out0, const float* __restrict__ rw1,
    const float* __restrict__ rg1, float* __restrict__ out1, float eps,
    const float* __restrict__ residual, __half* __restrict__ out1_half) {
  constexpr std::uint32_t kVecs = kHcHidden / (4 * kThreads);
  static_assert(kHcHidden == kVecs * 4 * kThreads, "width covers whole steps");
  __shared__ float shared[32];
  const float m00 = mix[0];
  const float m01 = mix[1];
  const float m02 = mix[2];
  const float m10 = mix[3];
  const float m11 = mix[4];
  const float m12 = mix[5];
  const float m20 = mix[6];
  const float m21 = mix[7];
  const float m22 = mix[8];
  const float iw0 = inject[0];
  const float iw1 = inject[1];
  const float iw2 = inject[2];
  const float a = rw0[0];
  const float b = rw0[1];
  const float c = rw0[2];
  const float d = kPair ? rw1[0] : 0.0f;
  const float e = kPair ? rw1[1] : 0.0f;
  const float f = kPair ? rw1[2] : 0.0f;
  const std::size_t base =
      static_cast<std::size_t>(blockIdx.x) * kHcStreams * kHcHidden;
  float* x0 = x + base;
  float* x1 = x0 + kHcHidden;
  float* x2 = x1 + kHcHidden;
  auto* xb = reinterpret_cast<std::uint16_t*>(x);
  std::uint16_t* x0b = xb + base;
  std::uint16_t* x1b = x0b + kHcHidden;
  std::uint16_t* x2b = x1b + kHcHidden;
  const float* ut = u + static_cast<std::size_t>(blockIdx.x) * kHcHidden;
  const float* rest = residual == nullptr
                          ? nullptr
                          : residual + static_cast<std::size_t>(blockIdx.x) *
                                           kHcHidden;
  float4 m0[kVecs];
  float4 m1[kVecs];
  float ss0 = 0.0f;
  float ss1 = 0.0f;
#pragma unroll
  for (std::uint32_t v = 0; v < kVecs; ++v) {
    const std::uint32_t i = (v * kThreads + threadIdx.x) * 4;
    float4 r0;
    float4 r1;
    float4 r2;
    if constexpr (kBf16) {
      r0 = LoadBf16_4(x0b + i);
      r1 = LoadBf16_4(x1b + i);
      r2 = LoadBf16_4(x2b + i);
    } else {
      r0 = *reinterpret_cast<const float4*>(x0 + i);
      r1 = *reinterpret_cast<const float4*>(x1 + i);
      r2 = *reinterpret_cast<const float4*>(x2 + i);
    }
    float4 uv = *reinterpret_cast<const float4*>(ut + i);
    if (rest != nullptr) {
      const float4 rv = *reinterpret_cast<const float4*>(rest + i);
      uv = float4{uv.x + rv.x, uv.y + rv.y, uv.z + rv.z, uv.w + rv.w};
    }
    const float4 s0 =
        float4{m00 * r0.x + m01 * r1.x + m02 * r2.x + iw0 * uv.x,
               m00 * r0.y + m01 * r1.y + m02 * r2.y + iw0 * uv.y,
               m00 * r0.z + m01 * r1.z + m02 * r2.z + iw0 * uv.z,
               m00 * r0.w + m01 * r1.w + m02 * r2.w + iw0 * uv.w};
    const float4 s1 =
        float4{m10 * r0.x + m11 * r1.x + m12 * r2.x + iw1 * uv.x,
               m10 * r0.y + m11 * r1.y + m12 * r2.y + iw1 * uv.y,
               m10 * r0.z + m11 * r1.z + m12 * r2.z + iw1 * uv.z,
               m10 * r0.w + m11 * r1.w + m12 * r2.w + iw1 * uv.w};
    const float4 s2 =
        float4{m20 * r0.x + m21 * r1.x + m22 * r2.x + iw2 * uv.x,
               m20 * r0.y + m21 * r1.y + m22 * r2.y + iw2 * uv.y,
               m20 * r0.z + m21 * r1.z + m22 * r2.z + iw2 * uv.z,
               m20 * r0.w + m21 * r1.w + m22 * r2.w + iw2 * uv.w};
    if constexpr (kBf16) {
      // The read below uses the register values, not the rounded stores.
      StoreBf16_4(x0b + i, s0);
      StoreBf16_4(x1b + i, s1);
      StoreBf16_4(x2b + i, s2);
    } else {
      *reinterpret_cast<float4*>(x0 + i) = s0;
      *reinterpret_cast<float4*>(x1 + i) = s1;
      *reinterpret_cast<float4*>(x2 + i) = s2;
    }
    m0[v].x = a * s0.x + b * s1.x + c * s2.x;
    m0[v].y = a * s0.y + b * s1.y + c * s2.y;
    m0[v].z = a * s0.z + b * s1.z + c * s2.z;
    m0[v].w = a * s0.w + b * s1.w + c * s2.w;
    ss0 += m0[v].x * m0[v].x;
    ss0 += m0[v].y * m0[v].y;
    ss0 += m0[v].z * m0[v].z;
    ss0 += m0[v].w * m0[v].w;
    if constexpr (kPair) {
      m1[v].x = d * s0.x + e * s1.x + f * s2.x;
      m1[v].y = d * s0.y + e * s1.y + f * s2.y;
      m1[v].z = d * s0.z + e * s1.z + f * s2.z;
      m1[v].w = d * s0.w + e * s1.w + f * s2.w;
      ss1 += m1[v].x * m1[v].x;
      ss1 += m1[v].y * m1[v].y;
      ss1 += m1[v].z * m1[v].z;
      ss1 += m1[v].w * m1[v].w;
    }
  }
  const float scale0 =
      rsqrtf(BlockSum(ss0, shared) / static_cast<float>(kHcHidden) + eps);
  float scale1 = 0.0f;
  if constexpr (kPair) {
    scale1 =
        rsqrtf(BlockSum(ss1, shared) / static_cast<float>(kHcHidden) + eps);
  }
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * kHcHidden;
  float* o0 = out0 + row;
  float* o1 = kPair ? out1 + row : nullptr;
#pragma unroll
  for (std::uint32_t v = 0; v < kVecs; ++v) {
    const std::uint32_t i = (v * kThreads + threadIdx.x) * 4;
    const float4 gv0 = *reinterpret_cast<const float4*>(rg0 + i);
    const float4 out_0 = float4{m0[v].x * scale0 * gv0.x,
                                m0[v].y * scale0 * gv0.y,
                                m0[v].z * scale0 * gv0.z,
                                m0[v].w * scale0 * gv0.w};
    if constexpr (kHalf) {
      *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out0) + row + i) =
          make_uint2(HalfPair(out_0.x, out_0.y), HalfPair(out_0.z, out_0.w));
    } else {
      *reinterpret_cast<float4*>(o0 + i) = out_0;
    }
    if constexpr (kPair) {
      const float4 gv1 = *reinterpret_cast<const float4*>(rg1 + i);
      const float4 out_1 = float4{m1[v].x * scale1 * gv1.x,
                                  m1[v].y * scale1 * gv1.y,
                                  m1[v].z * scale1 * gv1.z,
                                  m1[v].w * scale1 * gv1.w};
      *reinterpret_cast<float4*>(o1 + i) = out_1;
      if (out1_half != nullptr)
        *reinterpret_cast<uint2*>(out1_half + row + i) =
            make_uint2(HalfPair(out_1.x, out_1.y), HalfPair(out_1.z, out_1.w));
    }
  }
}

/// Any width: one token per block, scalar, two passes over the streams (the
/// second rebuilds the mixed row rather than holding rows of unknown length).
template <bool kPair>
__global__ void HcReadGenericKernel(const float* __restrict__ x,
                                    const float* __restrict__ w0,
                                    const float* __restrict__ g0,
                                    float* __restrict__ out0,
                                    const float* __restrict__ w1,
                                    const float* __restrict__ g1,
                                    float* __restrict__ out1,
                                    std::uint32_t hidden, float eps) {
  __shared__ float shared[32];
  const std::size_t base =
      static_cast<std::size_t>(blockIdx.x) * kHcStreams * hidden;
  const float* x0 = x + base;
  const float* x1 = x0 + hidden;
  const float* x2 = x1 + hidden;
  const float a = w0[0];
  const float b = w0[1];
  const float c = w0[2];
  const float d = kPair ? w1[0] : 0.0f;
  const float e = kPair ? w1[1] : 0.0f;
  const float f = kPair ? w1[2] : 0.0f;
  float ss0 = 0.0f;
  float ss1 = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v0 = a * x0[i] + b * x1[i] + c * x2[i];
    ss0 += v0 * v0;
    if constexpr (kPair) {
      const float v1 = d * x0[i] + e * x1[i] + f * x2[i];
      ss1 += v1 * v1;
    }
  }
  const float scale0 =
      rsqrtf(BlockSum(ss0, shared) / static_cast<float>(hidden) + eps);
  float scale1 = 0.0f;
  if constexpr (kPair) {
    scale1 = rsqrtf(BlockSum(ss1, shared) / static_cast<float>(hidden) + eps);
  }
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * hidden;
  float* o0 = out0 + row;
  float* o1 = kPair ? out1 + row : nullptr;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v0 = a * x0[i] + b * x1[i] + c * x2[i];
    o0[i] = v0 * scale0 * g0[i];
    if constexpr (kPair) {
      const float v1 = d * x0[i] + e * x1[i] + f * x2[i];
      o1[i] = v1 * scale1 * g1[i];
    }
  }
}

/// One token per block; each thread owns four hidden elements across all
/// three streams, so the in-place update needs no cross-thread exchange.
template<bool kBf16 = false>
__global__ void HcWriteVecKernel(float* __restrict__ x,
                                 const float* __restrict__ mix,
                                 const float* __restrict__ w,
                                 const float* __restrict__ u,
                                 std::uint32_t hidden,
                                 const float* __restrict__ residual) {
  const float m00 = mix[0];
  const float m01 = mix[1];
  const float m02 = mix[2];
  const float m10 = mix[3];
  const float m11 = mix[4];
  const float m12 = mix[5];
  const float m20 = mix[6];
  const float m21 = mix[7];
  const float m22 = mix[8];
  const float w0 = w[0];
  const float w1 = w[1];
  const float w2 = w[2];
  const std::size_t base =
      static_cast<std::size_t>(blockIdx.x) * kHcStreams * hidden;
  float* x0 = x + base;
  float* x1 = x0 + hidden;
  float* x2 = x1 + hidden;
  auto* xb = reinterpret_cast<std::uint16_t*>(x);
  std::uint16_t* x0b = xb + base;
  std::uint16_t* x1b = x0b + hidden;
  std::uint16_t* x2b = x1b + hidden;
  const float* ut = u + static_cast<std::size_t>(blockIdx.x) * hidden;
  const float* rest = residual == nullptr
                          ? nullptr
                          : residual + static_cast<std::size_t>(blockIdx.x) *
                                           hidden;
  for (std::uint32_t i = threadIdx.x * 4; i < hidden; i += blockDim.x * 4) {
    float4 r0;
    float4 r1;
    float4 r2;
    if constexpr (kBf16) {
      r0 = LoadBf16_4(x0b + i);
      r1 = LoadBf16_4(x1b + i);
      r2 = LoadBf16_4(x2b + i);
    } else {
      r0 = *reinterpret_cast<const float4*>(x0 + i);
      r1 = *reinterpret_cast<const float4*>(x1 + i);
      r2 = *reinterpret_cast<const float4*>(x2 + i);
    }
    float4 uv = *reinterpret_cast<const float4*>(ut + i);
    if (rest != nullptr) {
      const float4 rv = *reinterpret_cast<const float4*>(rest + i);
      uv = float4{uv.x + rv.x, uv.y + rv.y, uv.z + rv.z, uv.w + rv.w};
    }
    const float4 o0 = float4{m00 * r0.x + m01 * r1.x + m02 * r2.x + w0 * uv.x,
                             m00 * r0.y + m01 * r1.y + m02 * r2.y + w0 * uv.y,
                             m00 * r0.z + m01 * r1.z + m02 * r2.z + w0 * uv.z,
                             m00 * r0.w + m01 * r1.w + m02 * r2.w + w0 * uv.w};
    const float4 o1 = float4{m10 * r0.x + m11 * r1.x + m12 * r2.x + w1 * uv.x,
                             m10 * r0.y + m11 * r1.y + m12 * r2.y + w1 * uv.y,
                             m10 * r0.z + m11 * r1.z + m12 * r2.z + w1 * uv.z,
                             m10 * r0.w + m11 * r1.w + m12 * r2.w + w1 * uv.w};
    const float4 o2 = float4{m20 * r0.x + m21 * r1.x + m22 * r2.x + w2 * uv.x,
                             m20 * r0.y + m21 * r1.y + m22 * r2.y + w2 * uv.y,
                             m20 * r0.z + m21 * r1.z + m22 * r2.z + w2 * uv.z,
                             m20 * r0.w + m21 * r1.w + m22 * r2.w + w2 * uv.w};
    if constexpr (kBf16) {
      StoreBf16_4(x0b + i, o0);
      StoreBf16_4(x1b + i, o1);
      StoreBf16_4(x2b + i, o2);
    } else {
      *reinterpret_cast<float4*>(x0 + i) = o0;
      *reinterpret_cast<float4*>(x1 + i) = o1;
      *reinterpret_cast<float4*>(x2 + i) = o2;
    }
  }
}

__global__ void HcWriteGenericKernel(float* __restrict__ x,
                                     const float* __restrict__ mix,
                                     const float* __restrict__ w,
                                     const float* __restrict__ u,
                                     std::uint32_t hidden,
                                     const float* __restrict__ residual) {
  const float m00 = mix[0];
  const float m01 = mix[1];
  const float m02 = mix[2];
  const float m10 = mix[3];
  const float m11 = mix[4];
  const float m12 = mix[5];
  const float m20 = mix[6];
  const float m21 = mix[7];
  const float m22 = mix[8];
  const float w0 = w[0];
  const float w1 = w[1];
  const float w2 = w[2];
  const std::size_t base =
      static_cast<std::size_t>(blockIdx.x) * kHcStreams * hidden;
  float* x0 = x + base;
  float* x1 = x0 + hidden;
  float* x2 = x1 + hidden;
  const float* ut = u + static_cast<std::size_t>(blockIdx.x) * hidden;
  const float* rest = residual == nullptr
                          ? nullptr
                          : residual + static_cast<std::size_t>(blockIdx.x) *
                                           hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float r0 = x0[i];
    const float r1 = x1[i];
    const float r2 = x2[i];
    const float uv = rest == nullptr ? ut[i] : ut[i] + rest[i];
    x0[i] = m00 * r0 + m01 * r1 + m02 * r2 + w0 * uv;
    x1[i] = m10 * r0 + m11 * r1 + m12 * r2 + w1 * uv;
    x2[i] = m20 * r0 + m21 * r1 + m22 * r2 + w2 * uv;
  }
}

/// In-place F32 to bfloat16 pack of the chunks [first, first + chunks), four
/// values each. Chunk k is stored inside the bytes of chunk k / 2, so a launch
/// may only cover chunks whose targets were read before: the launcher starts
/// with one block, whose threads all read before any of them stores, and then
/// doubles the range.
__global__ void HcPackBf16Kernel(float* x, std::size_t first,
                                 std::size_t chunks) {
  const std::size_t at =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool mine = at < chunks;
  const std::size_t chunk = first + at;
  float4 v{};
  if (mine) {
    v = reinterpret_cast<const float4*>(x)[chunk];
  }
  __syncthreads();
  if (mine) {
    StoreBf16_4(reinterpret_cast<std::uint16_t*>(x) + chunk * 4, v);
  }
}

/// One token's streams from bfloat16 to F32 (a separate output buffer).
__global__ void HcUnpackRowBf16Kernel(const std::uint16_t* __restrict__ x,
                                      float* __restrict__ out,
                                      std::uint32_t token,
                                      std::uint32_t hidden) {
  const std::size_t base = static_cast<std::size_t>(token) * kHcStreams * hidden;
  for (std::uint32_t i = threadIdx.x * 4; i < kHcStreams * hidden;
       i += blockDim.x * 4) {
    const float4 v = LoadBf16_4(x + base + i);
    *reinterpret_cast<float4*>(out + i) = v;
  }
}

bool Launched(hipError_t error) { return error == hipSuccess; }

}  // namespace

bool HcRead(const float* x, const float* w, const float* g, float* out,
            std::uint32_t tokens, std::uint32_t hidden, float eps,
            hipStream_t stream, bool bf16) {
  if (x == nullptr || w == nullptr || g == nullptr || out == nullptr ||
      hidden == 0 || (bf16 && hidden != kHcHidden)) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (hidden == kHcHidden) {
    if (bf16) {
      hipLaunchKernelGGL((HcReadFastKernel<false, true>), dim3(tokens),
                         dim3(kThreads), 0, stream, x, w, g, out, nullptr,
                         nullptr, nullptr, eps);
    } else {
      hipLaunchKernelGGL(HcReadFastKernel<false>, dim3(tokens), dim3(kThreads),
                         0, stream, x, w, g, out, nullptr, nullptr, nullptr,
                         eps);
    }
  } else {
    hipLaunchKernelGGL(HcReadGenericKernel<false>, dim3(tokens),
                       dim3(kThreads), 0, stream, x, w, g, out, nullptr,
                       nullptr, nullptr, hidden, eps);
  }
  return Launched(hipGetLastError());
}

bool HcRead2(const float* x, const float* w0, const float* g0, float* out0,
             const float* w1, const float* g1, float* out1,
             std::uint32_t tokens, std::uint32_t hidden, float eps,
             hipStream_t stream, bool bf16) {
  if (x == nullptr || w0 == nullptr || g0 == nullptr || out0 == nullptr ||
      w1 == nullptr || g1 == nullptr || out1 == nullptr || hidden == 0 ||
      (bf16 && hidden != kHcHidden)) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (hidden == kHcHidden) {
    if (bf16) {
      hipLaunchKernelGGL((HcReadFastKernel<true, true>), dim3(tokens),
                         dim3(kThreads), 0, stream, x, w0, g0, out0, w1, g1,
                         out1, eps);
    } else {
      hipLaunchKernelGGL(HcReadFastKernel<true>, dim3(tokens), dim3(kThreads),
                         0, stream, x, w0, g0, out0, w1, g1, out1, eps);
    }
  } else {
    hipLaunchKernelGGL(HcReadGenericKernel<true>, dim3(tokens),
                       dim3(kThreads), 0, stream, x, w0, g0, out0, w1, g1,
                       out1, hidden, eps);
  }
  return Launched(hipGetLastError());
}

bool HcWrite(float* x, const float* mix, const float* w, const float* u,
             std::uint32_t tokens, std::uint32_t hidden, hipStream_t stream,
             bool bf16) {
  if (x == nullptr || mix == nullptr || w == nullptr || u == nullptr ||
      hidden == 0 || (bf16 && hidden != kHcHidden)) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (bf16) {
    hipLaunchKernelGGL(HcWriteVecKernel<true>, dim3(tokens), dim3(kThreads), 0,
                       stream, x, mix, w, u, hidden, nullptr);
    return Launched(hipGetLastError());
  }
  if (hidden % 4 == 0) {
    hipLaunchKernelGGL(HcWriteVecKernel<false>, dim3(tokens), dim3(kThreads), 0,
                       stream, x, mix, w, u, hidden, nullptr);
  } else {
    hipLaunchKernelGGL(HcWriteGenericKernel, dim3(tokens), dim3(kThreads), 0,
                       stream, x, mix, w, u, hidden, nullptr);
  }
  return Launched(hipGetLastError());
}

bool HcWriteRead(float* x, const float* mix, const float* inject,
                 const float* u, const float* rw, const float* rg, float* out,
                 std::uint32_t tokens, std::uint32_t hidden, float eps,
                 hipStream_t stream, const float* residual, bool half,
                 bool bf16) {
  if (x == nullptr || mix == nullptr || inject == nullptr || u == nullptr ||
      rw == nullptr || rg == nullptr || out == nullptr || hidden == 0 ||
      ((half || bf16) && hidden != kHcHidden)) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (hidden == kHcHidden) {
    if (half && bf16) {
      HcWriteReadFastKernel<false, true, true>
          <<<tokens, kThreads, 0, stream>>>(x, mix, inject, u, rw, rg, out,
                                            nullptr, nullptr, nullptr, eps,
                                            residual, nullptr);
    } else if (half) {
      HcWriteReadFastKernel<false, true><<<tokens, kThreads, 0, stream>>>(
          x, mix, inject, u, rw, rg, out, nullptr, nullptr, nullptr, eps,
          residual, nullptr);
    } else if (bf16) {
      HcWriteReadFastKernel<false, false, true>
          <<<tokens, kThreads, 0, stream>>>(x, mix, inject, u, rw, rg, out,
                                            nullptr, nullptr, nullptr, eps,
                                            residual, nullptr);
    } else {
      HcWriteReadFastKernel<false, false><<<tokens, kThreads, 0, stream>>>(
          x, mix, inject, u, rw, rg, out, nullptr, nullptr, nullptr, eps,
          residual, nullptr);
    }
    return Launched(hipGetLastError());
  }
  if (hidden % 4 == 0) {
    hipLaunchKernelGGL(HcWriteVecKernel<false>, dim3(tokens), dim3(kThreads), 0,
                       stream, x, mix, inject, u, hidden, residual);
  } else {
    hipLaunchKernelGGL(HcWriteGenericKernel, dim3(tokens), dim3(kThreads), 0,
                       stream, x, mix, inject, u, hidden, residual);
  }
  if (!Launched(hipGetLastError())) {
    return false;
  }
  return HcRead(x, rw, rg, out, tokens, hidden, eps, stream);
}

bool HcWriteRead2(float* x, const float* mix, const float* inject,
                  const float* u, const float* rw0, const float* rg0,
                  float* out0, const float* rw1, const float* rg1, float* out1,
                  std::uint32_t tokens, std::uint32_t hidden, float eps,
                  hipStream_t stream, const float* residual, bool half,
                  __half* out1_half, bool bf16) {
  if (x == nullptr || mix == nullptr || inject == nullptr || u == nullptr ||
      rw0 == nullptr || rg0 == nullptr || out0 == nullptr || rw1 == nullptr ||
      rg1 == nullptr || out1 == nullptr || hidden == 0 ||
      ((half || bf16 || out1_half != nullptr) && hidden != kHcHidden)) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (hidden == kHcHidden) {
    if (half && bf16) {
      HcWriteReadFastKernel<true, true, true>
          <<<tokens, kThreads, 0, stream>>>(x, mix, inject, u, rw0, rg0, out0,
                                            rw1, rg1, out1, eps, residual,
                                            out1_half);
    } else if (half) {
      HcWriteReadFastKernel<true, true><<<tokens, kThreads, 0, stream>>>(
          x, mix, inject, u, rw0, rg0, out0, rw1, rg1, out1, eps, residual,
          out1_half);
    } else if (bf16) {
      HcWriteReadFastKernel<true, false, true>
          <<<tokens, kThreads, 0, stream>>>(x, mix, inject, u, rw0, rg0, out0,
                                            rw1, rg1, out1, eps, residual,
                                            out1_half);
    } else {
      HcWriteReadFastKernel<true, false><<<tokens, kThreads, 0, stream>>>(
          x, mix, inject, u, rw0, rg0, out0, rw1, rg1, out1, eps, residual,
          out1_half);
    }
    return Launched(hipGetLastError());
  }
  if (hidden % 4 == 0) {
    hipLaunchKernelGGL(HcWriteVecKernel<false>, dim3(tokens), dim3(kThreads), 0,
                       stream, x, mix, inject, u, hidden, residual);
  } else {
    hipLaunchKernelGGL(HcWriteGenericKernel, dim3(tokens), dim3(kThreads), 0,
                       stream, x, mix, inject, u, hidden, residual);
  }
  if (!Launched(hipGetLastError())) {
    return false;
  }
  return HcRead2(x, rw0, rg0, out0, rw1, rg1, out1, tokens, hidden, eps,
                 stream);
}

bool HcStreamsPackBf16(float* x, std::uint32_t tokens, std::uint32_t hidden,
                       hipStream_t stream) {
  if (x == nullptr || hidden != kHcHidden) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  const std::size_t chunks =
      static_cast<std::size_t>(tokens) * kHcStreams * hidden / 4;
  // [0, 64), [64, 128), [128, 256) and so on: each range is stored into the
  // half of the buffer that the launches before it have read.
  for (std::size_t first = 0; first < chunks;) {
    const std::size_t span = first == 0 ? kThreads : first;
    const std::size_t part = std::min(span, chunks - first);
    const auto blocks =
        static_cast<unsigned>((part + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(HcPackBf16Kernel, dim3(blocks), dim3(kThreads), 0,
                       stream, x, first, part);
    if (!Launched(hipGetLastError())) {
      return false;
    }
    first += part;
  }
  return true;
}

bool HcStreamRowUnpackBf16(const float* x, float* out, std::uint32_t token,
                           std::uint32_t hidden, hipStream_t stream) {
  if (x == nullptr || out == nullptr || hidden == 0 || hidden % 4 != 0) {
    return false;
  }
  hipLaunchKernelGGL(HcUnpackRowBf16Kernel, dim3(1), dim3(kThreads), 0, stream,
                     reinterpret_cast<const std::uint16_t*>(x), out, token,
                     hidden);
  return Launched(hipGetLastError());
}

}  // namespace superroc::models::nemochonk::rocm
