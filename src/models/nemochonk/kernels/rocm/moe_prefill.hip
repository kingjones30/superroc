#include "src/core/amd/wmma.hpp"
#include "src/models/nemochonk/kernels/rocm/moe_prefill.hpp"

#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdlib>
#include <cstdint>

// Grouped W8A8 WMMA prefill for the latent MoE, adapted from the core FP4
// prefill kernel (Fp4Int8GemmKernel: FP4 weights x int8 activations, 256
// threads, 8 wave32 WMMA fragments, LDS staging with one-stage prefetch,
// epilogue transposed through LDS). Changes:
//   * router: f16 WMMA GEMM ranks the 512 experts per token against the
//     engine's f16 copy of the gate; the top-10 kernel re-checks the
//     leading candidates with the decode router's f16 math (and falls back
//     to all 512 experts when the approximate margin is too small), so
//     selected ids and weights match the decode router's f16 math exactly.
//   * weight decode: GGUF MXFP4 blocks - E8M0 scale byte first, then 32
//     E2M1 values, byte j holding element j (low nibble) and element
//     j + 16 (high), the layout of the shared MXFP4 dequantizer. Codes are
//     the dequantizer's E2M1 values {0,1,2,3,4,6,8,12} (exact in int8,
//     |code| <= 12) and the block scale is halved, so dw * dx * code
//     reproduces the dequantizer's value exactly. No interleaving permutes:
//     the low nibbles are elements 0..15 in order, the high nibbles 16..31.
//   * grid: (weight row tile, 128-pair group), the group mapped to its
//     expert by a binary search over the device tile prefix, so an
//     expert's weights are streamed once per 128-pair group and the grid
//     needs no host readback (extra blocks exit on the prefix total).
//     blockIdx.x is the row tile, the fastest-dispatched dimension: the
//     blocks of one expert run consecutively (expert-major order), so its
//     quantised activation tiles stay in L2 while all its weight tiles
//     pass instead of being re-read from memory by every row tile.
//   * up epilogue: the clamped squared relu,
//     act(x) = (max(0, 16 * tanh(x / 16)))^2, and per-32-block int8
//     quantisation of the hidden activation, written straight into the
//     down GEMM's tiles.
namespace superroc::models::nemochonk::rocm {
namespace {

constexpr std::uint32_t kLanes = 32;
constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kActTileTokens = 16;
constexpr std::uint32_t kActTileBytes = 576;
constexpr std::uint32_t kActScaleOffset = 512;
/// Down-GEMM output per pair: int8 codes for the latent vector followed by
/// one f16 scale per 32-element block (24 blocks for 768 elements).
constexpr std::uint32_t kDownPairBytes =
    kMoeLatent + (kMoeLatent / 32) * 2;
constexpr std::uint32_t kMxfp4BlockBytes = 17;
constexpr std::uint32_t kOwnedDown = kMoeLatent / kThreads;  // 3
// Weight rows per grouped-GEMM block: one 128-row pass (BM 128, RT 1), so
// the group's quantised activation tiles are re-staged once per 128 rows.
// BK 2 keeps the staged operands at 18432 B of LDS; BK 4 measured slower.
constexpr std::uint32_t kMoePrefillRowTile = 128;
constexpr int kPairsPerGroup = 128;
constexpr int kSubtilesPerGroup = kPairsPerGroup / static_cast<int>(kActTileTokens);

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return SR_WMMA_I8(true, a, true, b, c, true);
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

/// act(x) = (max(0, 16 * tanh(x / 16)))^2, the routed experts' activation.
/// Evaluated as the square of a degree 3/3 rational fit of tanh on
/// u = x / 16 in [0, 7] (max relative error of act 1.1e-5 in float32; u is
/// clamped to 0 below, matching act = 0 for x <= 0, and to 7 above, where
/// act is within 7.4e-6 relative of 256).
__device__ __forceinline__ float ClampedSquaredRelu(float x) {
  constexpr float kP0 = 0.9999999515308796f;
  constexpr float kP1 = 0.12402980178525391f;
  constexpr float kP2 = 0.002365536516991357f;
  constexpr float kP3 = 4.336230796773225e-06f;
  constexpr float kQ0 = 1.0f;
  constexpr float kQ1 = 0.45736147030263663f;
  constexpr float kQ2 = 0.02148913588516605f;
  constexpr float kQ3 = 0.0001518449306000429f;
  const float u = fminf(fmaxf(x * 0.0625f, 0.0f), 7.0f);
  const float t = u * u;
  const float p = fmaf(fmaf(fmaf(kP3, t, kP2), t, kP1), t, kP0);
  const float q = fmaf(fmaf(fmaf(kQ3, t, kQ2), t, kQ1), t, kQ0);
  const float th = u * p * __builtin_amdgcn_rcpf(q);
  return 256.0f * (th * th);
}

/// E8M0 exponent byte to float (the scale of one MXFP4 block); same decode
/// as the routed kernel's.
__device__ __forceinline__ float E8m0ToFloat(std::uint8_t e) {
  const std::uint32_t bits =
      e == 0 ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
  return __uint_as_float(bits);
}

/// Four E2M1 nibbles (bits [3:0] of each byte of `nib`) -> two dwords of
/// unscaled half2 values: magnitudes {0,1,2,3,4,6,8,12} with the nibble sign
/// bits in bit 15 / bit 31. Low bytes are zero; the high bytes come from an
/// 8-entry table selected with byte permutes.
__device__ __forceinline__ uint2 E2m1NibblesToHalf2(std::uint32_t nib) {
  constexpr std::uint32_t kTabLo = 0x42403C00u;  // high bytes of 0,1,2,3
  constexpr std::uint32_t kTabHi = 0x4A484644u;  // high bytes of 4,6,8,12
  const std::uint32_t mag = nib & 0x07070707u;
  const std::uint32_t idx0 = __builtin_amdgcn_perm(mag, 0u, 0x05000400u);
  const std::uint32_t idx1 = __builtin_amdgcn_perm(mag, 0u, 0x07000600u);
  const std::uint32_t p0 = __builtin_amdgcn_perm(kTabHi, kTabLo, idx0);
  const std::uint32_t p1 = __builtin_amdgcn_perm(kTabHi, kTabLo, idx1);
  const std::uint32_t s = nib & 0x08080808u;
  const std::uint32_t s0 = __builtin_amdgcn_perm(s, 0u, 0x05000400u);
  const std::uint32_t s1 = __builtin_amdgcn_perm(s, 0u, 0x07000600u);
  return make_uint2(p0 | (s0 << 4), p1 | (s1 << 4));
}

/// A half2 dword times a broadcast half2 scale.
__device__ __forceinline__ std::uint32_t MulHalf2(std::uint32_t a,
                                                  __half2 b) {
  __half2 ha;
  __builtin_memcpy(&ha, &a, sizeof(a));
  ha = __hmul2(ha, b);
  std::uint32_t r;
  __builtin_memcpy(&r, &ha, sizeof(r));
  return r;
}

/// Bits of one half2 value.
__device__ __forceinline__ std::uint32_t Half2Bits(__half2 h) {
  std::uint32_t r;
  __builtin_memcpy(&r, &h, sizeof(r));
  return r;
}

/// Four packed signed int8 values -> two scaled half2 dwords.
template<bool Packed>
__device__ __forceinline__ uint2 DecodeInt8x4(std::uint32_t w, __half2 hs) {
  if constexpr (Packed) {
    // Half values from 1024 through 1279 are spaced exactly one apart.
    // Flip the int8 sign bit to bias by 128, insert the exponent, then
    // subtract both biases in half2 before the original scale multiply.
    const unsigned biased = w ^ 0x80808080u;
    const auto unpack = [] (unsigned bits) {
      __half2 v;
      __builtin_memcpy(&v, &bits, sizeof(v));
      return Half2Bits(__hsub2(v, __float2half2_rn(1152.0f)));
    };
    const auto a = __builtin_amdgcn_perm(0x64646464u, biased, 0x04010400u);
    const auto b = __builtin_amdgcn_perm(0x64646464u, biased, 0x04030402u);
    return make_uint2(MulHalf2(unpack(a), hs), MulHalf2(unpack(b), hs));
  }
  const float f0 = static_cast<float>(static_cast<std::int8_t>(w));
  const float f1 = static_cast<float>(static_cast<std::int8_t>(w >> 8));
  const float f2 = static_cast<float>(static_cast<std::int8_t>(w >> 16));
  const float f3 = static_cast<float>(static_cast<std::int8_t>(w >> 24));
  const __half2 h0 = __floats2half2_rn(f0, f1);
  const __half2 h1 = __floats2half2_rn(f2, f3);
  return make_uint2(MulHalf2(Half2Bits(h0), hs), MulHalf2(Half2Bits(h1), hs));
}

/// Four signed int8 values in order -> one packed dword.
__device__ __forceinline__ std::uint32_t PackInt8x4(float a, float b, float c,
                                                    float d) {
  return static_cast<std::uint32_t>(
             static_cast<std::uint8_t>(
                 static_cast<std::int8_t>(__float2int_rn(a)))) |
         (static_cast<std::uint32_t>(
              static_cast<std::uint8_t>(
                  static_cast<std::int8_t>(__float2int_rn(b))))
          << 8) |
         (static_cast<std::uint32_t>(
              static_cast<std::uint8_t>(
                  static_cast<std::int8_t>(__float2int_rn(c))))
          << 16) |
         (static_cast<std::uint32_t>(
              static_cast<std::uint8_t>(
                  static_cast<std::int8_t>(__float2int_rn(d))))
          << 24);
}

/// Two half2 dwords times a broadcast half2 scale.
__device__ __forceinline__ uint2 ScalePair(uint2 p, __half2 s) {
  return make_uint2(MulHalf2(p.x, s), MulHalf2(p.y, s));
}

/// One 16-pair activation tile (one 32-element K block) as half values:
/// pair p's 32 elements are 64 contiguous bytes at p * 64.
constexpr int kActF16TileBytes = static_cast<int>(kActTileTokens) * 32 * 2;

/// The expert of a global 128-pair group index: the last e with
/// tiles[e] <= group. tiles[512] is the group total.
__device__ __forceinline__ int GroupExpert(const std::int32_t* tiles,
                                           int group) {
  int lo = 0;
  int hi = static_cast<int>(kMoeExperts) - 1;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (tiles[mid + 1] <= group) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

__device__ __forceinline__ float BlockSum(float v, float* shared) {
  v = WaveSum(v);
  const int lane = static_cast<int>(threadIdx.x % kLanes);
  const int warp = static_cast<int>(threadIdx.x / kLanes);
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / kLanes); ++w) {
    total += shared[w];
  }
  return total;
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

/// Router logits as an f16 WMMA GEMM: the engine's f16 copy of the gate
/// [512][3072] times sc [tokens][3072]^T, the activations rounded to f16 as
/// they are staged and accumulated in f32. The result only ranks the
/// experts per token; the top-10 kernel re-checks the leading candidates
/// with the decode router's f16 math. One block owns 128 experts x 64
/// tokens: eight wave32 WMMA tiles (2 expert groups x 4 token groups),
/// 32 f32 accumulators per thread, 24 KiB of LDS with one-stage prefetch.
constexpr std::uint32_t kRouterBM = 128;
constexpr std::uint32_t kRouterBN = 64;
constexpr std::uint32_t kRouterBK = 2;
constexpr std::uint32_t kRouterWM = 2;
constexpr std::uint32_t kRouterWN = 4;
static_assert(kMoeExperts % kRouterBM == 0, "router expert rows tile");
static_assert(kMoeRouterIn % (32 * kRouterBK) == 0, "router K stages tile");

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

/// Rounds gate_inp [512][3072] f32 to f16 once per gate at load time
/// (MoePrefillGateToF16), with the rounding the router GEMM used to apply
/// while staging; the decode router reads the same copy.
__global__ void MoeGateF16Kernel(const float* __restrict__ gate_inp,
                                 std::uint16_t* __restrict__ gate_f16) {
  constexpr int kChunks =
      static_cast<int>(kMoeExperts * kMoeRouterIn / 8);  // 8 values/thread
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= kChunks) {
    return;
  }
  const auto* src = reinterpret_cast<const float4*>(gate_inp) + 2 * idx;
  const float4 v0 = src[0];
  const float4 v1 = src[1];
  const __half2 h[4] = {
      __floats2half2_rn(v0.x, v0.y), __floats2half2_rn(v0.z, v0.w),
      __floats2half2_rn(v1.x, v1.y), __floats2half2_rn(v1.z, v1.w)};
  uint4 packed;
  __builtin_memcpy(&packed, h, 16);
  reinterpret_cast<uint4*>(gate_f16)[idx] = packed;
}

__launch_bounds__(256) __global__ void MoeRouterF16GemmKernel(
    const float* __restrict__ sc,
    const std::uint16_t* __restrict__ gate_f16,
    float* __restrict__ logits, std::uint32_t tokens) {
  constexpr int kRowTiles = kRouterBM / 16;
  constexpr int kTokTiles = kRouterBN / 16;
  constexpr int kWaveRowTiles = kRowTiles / kRouterWM;
  constexpr int kWaveTokTiles = kTokTiles / kRouterWN;
  static_assert(kRouterWM * kRouterWN == 8, "256 threads is 8 waves");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  static_assert(kWaveTokTiles == 1, "one 16-token tile per wave");
  constexpr int kAUnits = kRouterBM * kRouterBK;  // one unit per thread
  constexpr int kBUnits = kRouterBN * kRouterBK;  // first half of block
  static_assert(kAUnits == static_cast<int>(kThreads), "A units per thread");
  static_assert(kBUnits <= static_cast<int>(kThreads), "B units fit");
  constexpr int kLdsChunks =
      static_cast<int>(kRouterBK * (kRouterBM + kRouterBN) * 4);
  constexpr int kTransposeChunks =
      8 * 16 * 36 * static_cast<int>(sizeof(float)) / 16;
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[kRouterBM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[kRouterBN][4]>(
      s_lds + (kRouterBK * kRouterBM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / static_cast<int>(kRouterWN);
  const int wave_tok = wave_id % static_cast<int>(kRouterWN);
  const int r_block =
      static_cast<int>(blockIdx.x) * static_cast<int>(kRouterBM);
  const std::uint32_t t_block = blockIdx.y * kRouterBN;
  const int num_kb = static_cast<int>(kMoeRouterIn / 32);

  const int a_row = tid / static_cast<int>(kRouterBK);
  const int a_kk = tid % static_cast<int>(kRouterBK);
  const int b_t = tid / static_cast<int>(kRouterBK);
  const int b_kk = tid % static_cast<int>(kRouterBK);
  const std::uint32_t b_token = t_block + static_cast<std::uint32_t>(b_t);
  const bool b_live = tid < kBUnits && b_token < tokens;

  // One 32-float K block of a row, rounded to 16 half2 values.
  const auto to_u4 = [](const float4 v0, const float4 v1) {
    __half2 h[4];
    h[0] = __floats2half2_rn(v0.x, v0.y);
    h[1] = __floats2half2_rn(v0.z, v0.w);
    h[2] = __floats2half2_rn(v1.x, v1.y);
    h[3] = __floats2half2_rn(v1.z, v1.w);
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
  };

  uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 a2 = make_uint4(0u, 0u, 0u, 0u);
  uint4 a3 = make_uint4(0u, 0u, 0u, 0u);
  uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 b2 = make_uint4(0u, 0u, 0u, 0u);
  uint4 b3 = make_uint4(0u, 0u, 0u, 0u);
  const auto fetch_stage = [&](int kb0) {
    const auto* gp = reinterpret_cast<const uint4*>(
        gate_f16 + static_cast<std::size_t>(r_block + a_row) * kMoeRouterIn +
        static_cast<std::size_t>(kb0 + a_kk) * 32);
    a0 = gp[0];
    a1 = gp[1];
    a2 = gp[2];
    a3 = gp[3];
    if (b_live) {
      const auto* sp = reinterpret_cast<const float4*>(
          sc + static_cast<std::size_t>(b_token) * kMoeRouterIn +
          static_cast<std::size_t>(kb0 + b_kk) * 32);
      b0 = to_u4(sp[0], sp[1]);
      b1 = to_u4(sp[2], sp[3]);
      b2 = to_u4(sp[4], sp[5]);
      b3 = to_u4(sp[6], sp[7]);
    } else {
      b0 = make_uint4(0u, 0u, 0u, 0u);
      b1 = make_uint4(0u, 0u, 0u, 0u);
      b2 = make_uint4(0u, 0u, 0u, 0u);
      b3 = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  const auto commit_stage = [&]() {
    s_a[a_kk][a_row][swizzle(a_row, 0)] = a0;
    s_a[a_kk][a_row][swizzle(a_row, 1)] = a1;
    s_a[a_kk][a_row][swizzle(a_row, 2)] = a2;
    s_a[a_kk][a_row][swizzle(a_row, 3)] = a3;
    if (tid < kBUnits) {
      s_b[b_kk][b_t][swizzle(b_t, 0)] = b0;
      s_b[b_kk][b_t][swizzle(b_t, 1)] = b1;
      s_b[b_kk][b_t][swizzle(b_t, 2)] = b2;
      s_b[b_kk][b_t][swizzle(b_t, 3)] = b3;
    }
  };

  v8f acc[kWaveRowTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
    acc[i] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  }
  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += static_cast<int>(kRouterBK)) {
    commit_stage();
    __syncthreads();
    if (kb0 + static_cast<int>(kRouterBK) < num_kb) {
      fetch_stage(kb0 + static_cast<int>(kRouterBK));
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < static_cast<int>(kRouterBK); ++kb) {
      const int t = wave_tok * 16 + sub_lane;
      uint4 bc[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        bc[q] = s_b[kb][t][swizzle(t, q)];
      }
      v16h b_lo;
      v16h b_hi;
      __builtin_memcpy(&b_lo, &bc[0], 32);
      __builtin_memcpy(&b_hi, &bc[2], 32);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = ((wave_row * kWaveRowTiles) + i) * 16 + sub_lane;
        uint4 ac[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          ac[q] = s_a[kb][row][swizzle(row, q)];
        }
        v16h a_lo;
        v16h a_hi;
        __builtin_memcpy(&a_lo, &ac[0], 32);
        __builtin_memcpy(&a_hi, &ac[2], 32);
        acc[i] = WmmaF16(a_lo, b_lo, acc[i]);
        acc[i] = WmmaF16(a_hi, b_hi, acc[i]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  // Transpose through LDS, 16 tokens x 32 rows per wave and row-tile pair.
  constexpr unsigned kOutputStride = 36;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(s_lds));
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] = acc[i][l];
      tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
          acc[i + 1][l];
    }
    __builtin_amdgcn_wave_barrier();
    const std::size_t r0 =
        static_cast<std::size_t>(r_block) +
        static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
    const std::size_t t0 = static_cast<std::size_t>(t_block) +
                           static_cast<std::size_t>(wave_tok * 16);
    const int tok_l = lane_id >> 1;
    const int row_l = (lane_id & 1) * 16;
    const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
    const auto* src = reinterpret_cast<const float4*>(
        tile_scratch + (tok_l * kOutputStride) + row_l);
    if (tok < tokens) {
      auto* dst = reinterpret_cast<float4*>(
          logits + tok * kMoeExperts + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        dst[q] = src[q];
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

/// Top-10 selection with an exact re-check. The WMMA router GEMM ranks the
/// experts from f16-rounded activations against the f16 gate copy; this
/// block (one per token) picks the 12 highest approx-scored experts,
/// recomputes their logits with the decode router's f16 math (fmaf of the
/// f32 activation against the f16 gate value, the decode kernel's
/// lane-strided k accumulation, then the same xor-tree sum read on lane
/// 0), and selects the top-10 from those exact scores with ties to the
/// lower expert id. If the approx margin between ranks 10 and 13 is below
/// kRouterMargin (the f16 ranking could then have missed a true top-10
/// expert; NaN counts as small), it instead recomputes all 512 experts
/// exactly and selects from those. Weights are p / sum p * 3.16 over the
/// selected slots in ascending slot order.
constexpr int kRouteCandidates = 12;
constexpr float kRouterMargin = 2.5e-3f;

/// Diagnostic: tokens whose approximate margin was inconclusive and forced
/// the all-512 exact recheck (MoePrefillResetFallbacks/ReadFallbacks).
__device__ std::uint32_t g_moe_prefill_fallbacks = 0;

/// Four exact router dots sharing each scs load. The gate rows are the f16
/// copy the decode router reads; each product is fmaf of the f32 activation
/// against the converted f16 value, with the decode kernel's accumulation
/// order (d = lane, lane + 32, ...), so the rechecked logits are
/// bit-identical to the decode router's f16 math.
__device__ __forceinline__ void ExactRouterDotQuad(const float* scs,
                                                   const std::uint16_t* g0,
                                                   const std::uint16_t* g1,
                                                   const std::uint16_t* g2,
                                                   const std::uint16_t* g3,
                                                   int lane, float* out0,
                                                   float* out1, float* out2,
                                                   float* out3) {
  const auto* h0 = reinterpret_cast<const __half*>(g0);
  const auto* h1 = reinterpret_cast<const __half*>(g1);
  const auto* h2 = reinterpret_cast<const __half*>(g2);
  const auto* h3 = reinterpret_cast<const __half*>(g3);
  float a0 = 0.0f;
  float a1 = 0.0f;
  float a2 = 0.0f;
  float a3 = 0.0f;
#pragma unroll 8
  for (std::uint32_t d = static_cast<std::uint32_t>(lane); d < kMoeRouterIn;
       d += kLanes) {
    const float x = scs[d];
    a0 = fmaf(x, __half2float(h0[d]), a0);
    a1 = fmaf(x, __half2float(h1[d]), a1);
    a2 = fmaf(x, __half2float(h2[d]), a2);
    a3 = fmaf(x, __half2float(h3[d]), a3);
  }
  *out0 = WaveSum(a0);
  *out1 = WaveSum(a1);
  *out2 = WaveSum(a2);
  *out3 = WaveSum(a3);
}

__launch_bounds__(256) __global__ void MoeTopkRecheckKernel(
    const float* __restrict__ logits, const float* __restrict__ sc,
    const std::uint16_t* __restrict__ gate_f16, const float* __restrict__ bias,
    std::int32_t* __restrict__ ids, float* __restrict__ weights,
    float floor) {
  __shared__ float prob[kMoeExperts];
  __shared__ float score[kMoeExperts];
  __shared__ std::uint8_t used[kMoeExperts];
  __shared__ float w_score[kLanes];
  __shared__ int w_index[kLanes];
  __shared__ float scs[kMoeRouterIn];
  __shared__ int cand[kRouteCandidates];
  __shared__ float cand_logit[kRouteCandidates];
  __shared__ float c_prob[kRouteCandidates];
  __shared__ float c_score[kRouteCandidates];
  __shared__ float s_rank[kRouteCandidates + 1];
  __shared__ std::int32_t s_ids[kMoeTopK];
  __shared__ int w_cand[(kThreads / kLanes) * (kRouteCandidates + 1)];
  __shared__ float w_cand_score[(kThreads / kLanes) *
                                 (kRouteCandidates + 1)];
  constexpr int kPerWarp = kRouteCandidates + 1;
  constexpr int kWarpEntries =
      static_cast<int>(kThreads / kLanes) * kPerWarp;
  const std::uint32_t t = blockIdx.x;
  const int lane = static_cast<int>(threadIdx.x % kLanes);
  const int warp = static_cast<int>(threadIdx.x / kLanes);
  const std::uint32_t e0 = threadIdx.x * 2;
  const std::uint32_t e1 = e0 + 1;
  const float none = __uint_as_float(0xff800000u);  // -inf
  // Each warp owns 64 consecutive experts (two per lane) and finds its own
  // top-13 with warp shuffles only; the union of the eight local lists
  // contains the global top-13, which warp 0 selects next. Ties go to the
  // lower expert id, exactly as in the single-list selection.
  const float s0 = Sigmoid(logits[t * kMoeExperts + e0]) + bias[e0];
  const float s1 = Sigmoid(logits[t * kMoeExperts + e1]) + bias[e1];
  bool used0 = false;
  bool used1 = false;
#pragma unroll 1
  for (int r = 0; r < kPerWarp; ++r) {
    float bs = none;
    int bi = -1;
    if (!used0) {
      bs = s0;
      bi = static_cast<int>(e0);
    }
    if (!used1 && (bi < 0 || s1 > bs)) {
      bs = s1;
      bi = static_cast<int>(e1);
    }
#pragma unroll
    for (int off = static_cast<int>(kLanes) / 2; off > 0; off >>= 1) {
      const float os = __shfl_xor(bs, off);
      const int oi = __shfl_xor(bi, off);
      if (oi >= 0 &&
          (bi < 0 || os > bs || (os == bs && oi < bi))) {
        bs = os;
        bi = oi;
      }
    }
    if (bi == static_cast<int>(e0)) {
      used0 = true;
    } else if (bi == static_cast<int>(e1)) {
      used1 = true;
    }
    if (lane == 0) {
      w_cand[warp * kPerWarp + r] = bi;
      w_cand_score[warp * kPerWarp + r] = bs;
    }
  }
  {
    const float4* src = reinterpret_cast<const float4*>(
        sc + static_cast<std::size_t>(t) * kMoeRouterIn);
#pragma unroll
    for (int o = 0; o < 3; ++o) {
      const int i =
          static_cast<int>(threadIdx.x) + o * static_cast<int>(kThreads);
      reinterpret_cast<float4*>(scs)[i] = src[i];
    }
  }
  __syncthreads();
  if (warp == 0) {
    int id0 = -1;
    int id1 = -1;
    int id2 = -1;
    int id3 = -1;
    float sc0 = none;
    float sc1 = none;
    float sc2 = none;
    float sc3 = none;
    bool u0 = false;
    bool u1 = false;
    bool u2 = false;
    bool u3 = false;
    const int slot0 = lane;
    const int slot1 = lane + static_cast<int>(kLanes);
    const int slot2 = lane + 2 * static_cast<int>(kLanes);
    const int slot3 = lane + 3 * static_cast<int>(kLanes);
    if (slot0 < kWarpEntries) {
      id0 = w_cand[slot0];
      sc0 = w_cand_score[slot0];
    }
    if (slot1 < kWarpEntries) {
      id1 = w_cand[slot1];
      sc1 = w_cand_score[slot1];
    }
    if (slot2 < kWarpEntries) {
      id2 = w_cand[slot2];
      sc2 = w_cand_score[slot2];
    }
    if (slot3 < kWarpEntries) {
      id3 = w_cand[slot3];
      sc3 = w_cand_score[slot3];
    }
#pragma unroll 1
    for (int r = 0; r < kPerWarp; ++r) {
      float bs = none;
      int bi = -1;
      if (!u0 && id0 >= 0) {
        bs = sc0;
        bi = id0;
      }
      if (!u1 && id1 >= 0 &&
          (bi < 0 || sc1 > bs || (sc1 == bs && id1 < bi))) {
        bs = sc1;
        bi = id1;
      }
      if (!u2 && id2 >= 0 &&
          (bi < 0 || sc2 > bs || (sc2 == bs && id2 < bi))) {
        bs = sc2;
        bi = id2;
      }
      if (!u3 && id3 >= 0 &&
          (bi < 0 || sc3 > bs || (sc3 == bs && id3 < bi))) {
        bs = sc3;
        bi = id3;
      }
#pragma unroll
      for (int off = static_cast<int>(kLanes) / 2; off > 0; off >>= 1) {
        const float os = __shfl_xor(bs, off);
        const int oi = __shfl_xor(bi, off);
        if (oi >= 0 &&
            (bi < 0 || os > bs || (os == bs && oi < bi))) {
          bs = os;
          bi = oi;
        }
      }
      if (id0 == bi) {
        u0 = true;
      } else if (id1 == bi) {
        u1 = true;
      } else if (id2 == bi) {
        u2 = true;
      } else if (id3 == bi) {
        u3 = true;
      }
      if (lane == 0) {
        if (r < kRouteCandidates) {
          cand[r] = bi;
        }
        s_rank[r] = bs;
      }
    }
  }
  __syncthreads();
  const float margin = s_rank[kMoeTopK - 1] - s_rank[kRouteCandidates];
  const bool fallback = !(margin >= kRouterMargin);
  if (!fallback) {
    constexpr int kWarps = static_cast<int>(kThreads / kLanes);
    constexpr int kQuads = kRouteCandidates / 4;
    static_assert(kRouteCandidates % 4 == 0 && kQuads <= kWarps,
                  "each active warp rechecks one candidate quad");
    if (warp < kQuads) {
      float t0 = 0.0f;
      float t1 = 0.0f;
      float t2 = 0.0f;
      float t3 = 0.0f;
      ExactRouterDotQuad(
          scs,
          gate_f16 +
              static_cast<std::size_t>(cand[warp]) * kMoeRouterIn,
          gate_f16 +
              static_cast<std::size_t>(cand[warp + kQuads]) * kMoeRouterIn,
          gate_f16 +
              static_cast<std::size_t>(cand[warp + 2 * kQuads]) * kMoeRouterIn,
          gate_f16 +
              static_cast<std::size_t>(cand[warp + 3 * kQuads]) * kMoeRouterIn,
          lane, &t0, &t1, &t2, &t3);
      if (lane == 0) {
        cand_logit[warp] = t0;
        cand_logit[warp + kQuads] = t1;
        cand_logit[warp + 2 * kQuads] = t2;
        cand_logit[warp + 3 * kQuads] = t3;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < kRouteCandidates; ++r) {
        const float p = Sigmoid(cand_logit[r]);
        c_prob[r] = p;
        c_score[r] = p + bias[cand[r]];
      }
      std::uint32_t pick = 0;
      float sel_prob[kMoeTopK];
      std::int32_t sel_id[kMoeTopK];
#pragma unroll
      for (int k = 0; k < static_cast<int>(kMoeTopK); ++k) {
        float bs = none;
        int bj = -1;
        int be = -1;
#pragma unroll
        for (int r = 0; r < kRouteCandidates; ++r) {
          if ((pick & (1u << r)) != 0) {
            continue;
          }
          const float v = c_score[r];
          const int e = cand[r];
          if (v > bs || (v == bs && (bj < 0 || e < be))) {
            bs = v;
            bj = r;
            be = e;
          }
        }
        pick |= 1u << bj;
        sel_prob[k] = c_prob[bj];
        sel_id[k] = be;
      }
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < static_cast<int>(kMoeTopK); ++k) {
        sum += sel_prob[k];
      }
      const float norm = sum > 0.0f ? kMoeWeightsScale / sum : 0.0f;
      // A slot below floor * sum counts as nothing: weight 0, the id stays
      // (prompts sort by id, so every pair still sorts into its expert).
      const float limit = floor * sum;
      std::int32_t* out_ids = ids + t * kMoeTopK;
      float* out_w = weights + t * kMoeTopK;
#pragma unroll
      for (int k = 0; k < static_cast<int>(kMoeTopK); ++k) {
        out_ids[k] = sel_id[k];
        out_w[k] =
            MoeFloorKept(sel_prob[k], limit) ? sel_prob[k] * norm : 0.0f;
      }
    }
    return;
  }
  // Fallback: the approximate ranking was inconclusive; recompute all 512
  // experts with the decode router's f16 math and select from those. Each
  // warp runs four dots together so their fma chains overlap.
  {
    if (threadIdx.x == 0) {
      (void)atomicAdd(&g_moe_prefill_fallbacks, 1u);
    }
    constexpr int kWarps = static_cast<int>(kThreads / kLanes);
    const int base = warp * 4;
    for (int e = base; e < static_cast<int>(kMoeExperts); e += 4 * kWarps) {
      float t0 = 0.0f;
      float t1 = 0.0f;
      float t2 = 0.0f;
      float t3 = 0.0f;
      ExactRouterDotQuad(
          scs,
          gate_f16 + static_cast<std::size_t>(e) * kMoeRouterIn,
          gate_f16 + static_cast<std::size_t>(e + 1) * kMoeRouterIn,
          gate_f16 + static_cast<std::size_t>(e + 2) * kMoeRouterIn,
          gate_f16 + static_cast<std::size_t>(e + 3) * kMoeRouterIn, lane,
          &t0, &t1, &t2, &t3);
      if (lane == 0) {
        const float ts[4] = {t0, t1, t2, t3};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const std::uint32_t ex = static_cast<std::uint32_t>(e + q);
          const float p = Sigmoid(ts[q]);
          prob[ex] = p;
          score[ex] = p + bias[e + q];
        }
      }
    }
  }
  for (std::uint32_t o = 0; o < kMoeExperts / kThreads; ++o) {
    used[threadIdx.x + o * kThreads] = 0;
  }
  __syncthreads();
  for (int k = 0; k < static_cast<int>(kMoeTopK); ++k) {
    float bs = none;
    int bi = -1;
    if (used[e0] == 0) {
      bs = score[e0];
      bi = static_cast<int>(e0);
    }
    if (used[e1] == 0 &&
        (bi < 0 || score[e1] > bs ||
         (score[e1] == bs && static_cast<int>(e1) < bi))) {
      bs = score[e1];
      bi = static_cast<int>(e1);
    }
#pragma unroll
    for (int off = static_cast<int>(kLanes) / 2; off > 0; off >>= 1) {
      const float os = __shfl_xor(bs, off);
      const int oi = __shfl_xor(bi, off);
      if (oi >= 0 && (bi < 0 || os > bs || (os == bs && oi < bi))) {
        bs = os;
        bi = oi;
      }
    }
    if (lane == 0) {
      w_score[warp] = bs;
      w_index[warp] = bi;
    }
    __syncthreads();
    bs = none;
    bi = -1;
#pragma unroll
    for (int w = 0; w < static_cast<int>(kThreads / kLanes); ++w) {
      const float os = w_score[w];
      const int oi = w_index[w];
      if (oi >= 0 && (bi < 0 || os > bs || (os == bs && oi < bi))) {
        bs = os;
        bi = oi;
      }
    }
    if (threadIdx.x == 0 && bi >= 0) {
      used[static_cast<std::uint32_t>(bi)] = 1;
      s_ids[k] = static_cast<std::int32_t>(bi);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < static_cast<int>(kMoeTopK); ++k) {
      sum += prob[static_cast<std::uint32_t>(s_ids[k])];
    }
    const float norm = sum > 0.0f ? kMoeWeightsScale / sum : 0.0f;
    // As above, with the id staying: the sort below reads every id.
    const float limit = floor * sum;
    std::int32_t* out_ids = ids + t * kMoeTopK;
    float* out_w = weights + t * kMoeTopK;
#pragma unroll
    for (int k = 0; k < static_cast<int>(kMoeTopK); ++k) {
      const std::uint32_t e = static_cast<std::uint32_t>(s_ids[k]);
      out_ids[k] = static_cast<std::int32_t>(e);
      out_w[k] = MoeFloorKept(prob[e], limit) ? prob[e] * norm : 0.0f;
    }
  }
}

// ---------------------------------------------------------------------------
// Counting sort by expert
// ---------------------------------------------------------------------------

__global__ void MoeHistKernel(const std::int32_t* __restrict__ ids,
                              std::int32_t* __restrict__ counts,
                              std::uint32_t pairs) {
  const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) {
    return;
  }
  const std::int32_t e = ids[p];
  if (e < 0 || e >= static_cast<std::int32_t>(kMoeExperts)) {
    return;
  }
  atomicAdd(counts + e, 1);
}

/// One block: exclusive prefixes of counts (pair positions) and of
/// ceil(count/128) (128-pair group tiles).
__global__ void MoeScanKernel(const std::int32_t* __restrict__ counts,
                              std::int32_t* __restrict__ off,
                              std::int32_t* __restrict__ tiles) {
  __shared__ std::int32_t c[kMoeExperts];
  __shared__ std::int32_t b[kMoeExperts];
  const int tid = static_cast<int>(threadIdx.x);
  c[2 * tid] = counts[2 * tid];
  c[2 * tid + 1] = counts[2 * tid + 1];
  __syncthreads();
#pragma unroll
  for (int s = 1; s < static_cast<int>(kMoeExperts); s <<= 1) {
    const std::int32_t v0 = 2 * tid >= s ? c[2 * tid - s] : 0;
    const std::int32_t v1 = 2 * tid + 1 >= s ? c[2 * tid + 1 - s] : 0;
    __syncthreads();
    c[2 * tid] += v0;
    c[2 * tid + 1] += v1;
    __syncthreads();
  }
  // inclusive -> exclusive; off[512] closes the array
  if (tid == 0) {
    off[0] = 0;
  }
  off[2 * tid + 1] = c[2 * tid];
  off[2 * tid + 2] = c[2 * tid + 1];
  __syncthreads();
  b[2 * tid] = (counts[2 * tid] + kPairsPerGroup - 1) / kPairsPerGroup;
  b[2 * tid + 1] = (counts[2 * tid + 1] + kPairsPerGroup - 1) / kPairsPerGroup;
  __syncthreads();
#pragma unroll
  for (int s = 1; s < static_cast<int>(kMoeExperts); s <<= 1) {
    const std::int32_t v0 = 2 * tid >= s ? b[2 * tid - s] : 0;
    const std::int32_t v1 = 2 * tid + 1 >= s ? b[2 * tid + 1 - s] : 0;
    __syncthreads();
    b[2 * tid] += v0;
    b[2 * tid + 1] += v1;
    __syncthreads();
  }
  if (tid == 0) {
    tiles[0] = 0;
  }
  tiles[2 * tid + 1] = b[2 * tid];
  tiles[2 * tid + 2] = b[2 * tid + 1];
}

/// Marks, per expert, which tokens chose it (one bit per token). The bit
/// for (expert, token) has a single value, so the idempotent OR gives the
/// same bitmap whatever the launch order is.
__global__ void MoeMarkChosenKernel(const std::int32_t* __restrict__ ids,
                                    std::uint32_t* __restrict__ chosen,
                                    std::uint32_t words,
                                    std::uint32_t pairs) {
  const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) {
    return;
  }
  const std::int32_t e = ids[p];
  if (e < 0 || e >= static_cast<std::int32_t>(kMoeExperts)) {
    return;
  }
  const std::uint32_t t = p / kMoeTopK;
  atomicOr(chosen + static_cast<std::uint32_t>(e) * words + (t >> 5),
           1u << (t & 31));
}

// One wave walks each expert's bitmap once. Write the rank at the start
// of each word into unused qz storage. Scatter then needs only that rank
// and one masked popcount, independent of the number of preceding tokens.
__global__ void MoeWordRanksKernel(const std::uint32_t* __restrict__ chosen,
                                   std::uint32_t* __restrict__ ranks,
                                   std::uint32_t words) {
  const unsigned e = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const std::size_t base = static_cast<std::size_t>(e) * words;
  unsigned carry = 0;
  for (unsigned start = 0; start < words; start += kLanes) {
    const unsigned i = start + lane;
    const unsigned count = i < words ? __builtin_popcount(chosen[base + i]) : 0u;
    unsigned sum = count;
#pragma unroll
    for (unsigned delta = 1; delta < kLanes; delta *= 2) {
      const unsigned prev = __shfl_up(sum, delta, kLanes);
      if (lane >= delta) sum += prev;
    }
    if (i < words) ranks[base + i] = carry + sum - count;
    carry += __shfl(sum, 31, kLanes);
  }
}

// Experimental prefill only. Rank by actual mixture weight (router bias
// is for selection), breaking ties by slot. Remove a prefix of the weakest
// routes only within the cumulative mass budget, with at least five kept.
// Hist, mark and scatter ignore negative IDs. The cleared position for a
// removed slot refers to a live row and its combine weight is zero.
__global__ void MoeBoundMassKernel(std::int32_t* __restrict__ ids,
                                    float* __restrict__ weights,
                                    unsigned tokens, float fraction) {
  static_assert(kMoeTopK == 10);
  const unsigned t = blockIdx.x * (kThreads / kLanes) + threadIdx.x / kLanes;
  if (t >= tokens) return;
  const unsigned slot = threadIdx.x % kLanes;
  const unsigned pos = t * kMoeTopK + slot;
  const float own = slot < kMoeTopK ? weights[pos] : 0.f;
  float total = 0.f, cumulative = 0.f;
  unsigned rank = 0;
#pragma unroll
  for (unsigned j = 0; j < kMoeTopK; ++j) {
    const float weight = __shfl(own, j, kLanes);
    total += weight;
    const bool weaker = weight < own || (weight == own && j < slot);
    rank += weaker;
    cumulative += (weaker || j == slot) ? weight : 0.f;
  }
  if (slot < kMoeTopK && rank < 5 && total > 0 && cumulative <= total * fraction) {
    ids[pos] = -1;
    weights[pos] = 0.f;
  }
}

/// Deterministic scatter: pair p = t * 10 + slot of expert e lands at
/// off[e] plus the number of e's pairs ordered before it: every token
/// below t that chose e (popcount of the chosen bitmap below t) plus
/// every earlier slot of t that chose e. The within-expert order is
/// ascending (token, slot), a pure function of ids.
template<bool Indexed>
__global__ void MoeScatterKernel(const std::int32_t* __restrict__ ids,
                                 const std::uint32_t* __restrict__ chosen,
                                 const std::int32_t* __restrict__ off,
                                 std::int32_t* __restrict__ token_of_pair,
                                 std::int32_t* __restrict__ pos_of_pair,
                                 const std::uint32_t* __restrict__ ranks,
                                 std::uint32_t words,
                                 std::uint32_t pairs) {
  const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) {
    return;
  }
  const std::int32_t e = ids[p];
  if (e < 0 || e >= static_cast<std::int32_t>(kMoeExperts)) {
    return;
  }
  const std::uint32_t t = p / kMoeTopK;
  const std::uint32_t slot = p % kMoeTopK;
  const std::uint32_t* bits =
      chosen + static_cast<std::uint32_t>(e) * words;
  std::uint32_t rank = 0;
  if constexpr (Indexed) {
    rank = ranks[static_cast<std::size_t>(e) * words + (t >> 5)];
  } else {
    for (std::uint32_t w = 0; w < (t >> 5); ++w) {
      rank += static_cast<std::uint32_t>(__builtin_popcount(bits[w]));
    }
  }
  rank += static_cast<std::uint32_t>(
      __builtin_popcount(bits[t >> 5] & ((1u << (t & 31)) - 1u)));
  for (std::uint32_t s = 0; s < slot; ++s) {
    rank += ids[static_cast<std::size_t>(t) * kMoeTopK + s] == e ? 1u : 0u;
  }
  const std::int32_t pos =
      off[e] + static_cast<std::int32_t>(rank);
  token_of_pair[pos] = static_cast<std::int32_t>(t);
  pos_of_pair[p] = pos;
}

// ---------------------------------------------------------------------------
// Activation quantisation
// ---------------------------------------------------------------------------

/// z[t][768] -> half values, gathered into the sorted 16-pair tiles. One
/// wave per (16-pair tile, 32-element block): lanes 0..15 own the tile's
/// pairs. Dead subtiles are skipped; dead pairs in a live subtile are
/// zero-filled so every tile the grouped GEMM reads is written.
__global__ void MoeQuantZKernel(const float* __restrict__ z,
                                const std::int32_t* __restrict__ tiles,
                                const std::int32_t* __restrict__ off,
                                const std::int32_t* __restrict__ counts,
                                const std::int32_t* __restrict__ token_of_pair,
                                std::uint8_t* __restrict__ qz) {
  constexpr int kBlocks = static_cast<int>(kMoeLatent / 32);
  const int unit = blockIdx.x * 8 + static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int tile = unit / kBlocks;
  const int kb = unit % kBlocks;
  if (tile >= tiles[kMoeExperts] * kSubtilesPerGroup ||
      lane >= static_cast<int>(kActTileTokens)) {
    return;
  }
  const int group = tile / kSubtilesPerGroup;
  const int expert = GroupExpert(tiles, group);
  const int local_group = group - tiles[expert];
  const int subtile_base =
      local_group * kPairsPerGroup +
      (tile % kSubtilesPerGroup) * static_cast<int>(kActTileTokens);
  const std::int32_t n_e = counts[expert];
  // Subtiles past the expert's live pairs are never read by the grouped
  // GEMM: skip their stores entirely instead of zero-filling dead tiles.
  if (subtile_base >= n_e) {
    return;
  }
  const int l = subtile_base + lane;
  std::uint8_t* out_tile =
      qz + (static_cast<std::size_t>(tile) * kBlocks + kb) * kActF16TileBytes;
  __half2 hs[16];
  if (l < n_e) {
    const int tok = token_of_pair[off[expert] + l];
    const float* src =
        z + static_cast<std::size_t>(tok) * kMoeLatent + kb * 32;
    const auto* vsrc = reinterpret_cast<const float4*>(src);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 v = vsrc[q];
      hs[2 * q] = __floats2half2_rn(v.x, v.y);
      hs[2 * q + 1] = __floats2half2_rn(v.z, v.w);
    }
  } else {
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      hs[q] = __float2half2_rn(0.0f);
    }
  }
  uint4 chunks[4];
  __builtin_memcpy(&chunks[0], &hs[0], 16);
  __builtin_memcpy(&chunks[1], &hs[4], 16);
  __builtin_memcpy(&chunks[2], &hs[8], 16);
  __builtin_memcpy(&chunks[3], &hs[12], 16);
  auto* dst = reinterpret_cast<uint4*>(out_tile + lane * 64);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    dst[c] = chunks[c];
  }
}

struct RowCodes {
  uint4 codes;
  float scale;
};

/// Sixteen of a pair's 32 up outputs (the lane beside holds the others): the
/// clamped squared relu, then int8 codes with one scale for all 32.
__device__ __forceinline__ RowCodes UpCodes(float4 v0, float4 v1, float4 v2,
                                            float4 v3) {
  const float a0 = ClampedSquaredRelu(v0.x);
  const float a1 = ClampedSquaredRelu(v0.y);
  const float a2 = ClampedSquaredRelu(v0.z);
  const float a3 = ClampedSquaredRelu(v0.w);
  const float a4 = ClampedSquaredRelu(v1.x);
  const float a5 = ClampedSquaredRelu(v1.y);
  const float a6 = ClampedSquaredRelu(v1.z);
  const float a7 = ClampedSquaredRelu(v1.w);
  const float a8 = ClampedSquaredRelu(v2.x);
  const float a9 = ClampedSquaredRelu(v2.y);
  const float a10 = ClampedSquaredRelu(v2.z);
  const float a11 = ClampedSquaredRelu(v2.w);
  const float a12 = ClampedSquaredRelu(v3.x);
  const float a13 = ClampedSquaredRelu(v3.y);
  const float a14 = ClampedSquaredRelu(v3.z);
  const float a15 = ClampedSquaredRelu(v3.w);
  float amax = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                     fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
  amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(a8, a9), fmaxf(a10, a11)),
                           fmaxf(fmaxf(a12, a13), fmaxf(a14, a15))));
  // The pair's 32 values are split over lanes 2p and 2p+1.
  amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
  const float d = amax / 127.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  const uint4 codes = make_uint4(
      PackInt8x4(a0 * id, a1 * id, a2 * id, a3 * id),
      PackInt8x4(a4 * id, a5 * id, a6 * id, a7 * id),
      PackInt8x4(a8 * id, a9 * id, a10 * id, a11 * id),
      PackInt8x4(a12 * id, a13 * id, a14 * id, a15 * id));
  return {codes, d};
}

/// The same for the down outputs, whose codes are signed.
__device__ __forceinline__ RowCodes DownCodes(float4 v0, float4 v1, float4 v2,
                                              float4 v3) {
  // Down output is stored as int8 with one f16 scale per 32-row
  // block: the pair's 768-row vector is contiguous, then its 24
  // scales; combine reads half the bytes of f16 output. The two lanes
  // of pair tl hold rows 0..15 and 16..31 of the block.
  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)),
            fmaxf(fabsf(v0.z), fabsf(v0.w))),
      fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)),
            fmaxf(fabsf(v1.z), fabsf(v1.w))));
  amax = fmaxf(
      amax,
      fmaxf(fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)),
                  fmaxf(fabsf(v2.z), fabsf(v2.w))),
            fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)),
                  fmaxf(fabsf(v3.z), fabsf(v3.w)))));
  amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
  const float d = amax / 127.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  const uint4 codes = make_uint4(
      PackInt8x4(v0.x * id, v0.y * id, v0.z * id, v0.w * id),
      PackInt8x4(v1.x * id, v1.y * id, v1.z * id, v1.w * id),
      PackInt8x4(v2.x * id, v2.y * id, v2.z * id, v2.w * id),
      PackInt8x4(v3.x * id, v3.y * id, v3.z * id, v3.w * id));
  return {codes, d};
}

// ---------------------------------------------------------------------------
// Grouped W8A8 WMMA GEMM
// ---------------------------------------------------------------------------

/// Grouped GEMM over the sorted pairs: for every 128-pair group of expert e,
/// y[pair][r] = sum_k W_e[r][k] * x[group][pair][k] with f16 WMMA operands
/// and f32 accumulation. W is decoded from GGUF MXFP4 to scaled f16 in
/// staging; x is f16 in the 16-pair tiles for the up GEMM (z) and int8 with
/// a per-pair f32 scale for the down GEMM (hidden activation). With
/// kActQuantize (up) the epilogue applies the clamped squared relu and
/// stores int8 codes + scale into the 16-pair output tiles; otherwise
/// (down) it stores f16. Dead pair
/// lanes carry exact zeros; the down epilogue stores only live pairs, so it
/// can never spill into the next expert's positions.
// Transpose the 128-row by two-block stage once during load. The
// next 256 byte scales precede 256 consecutive aligned code vectors.
__global__ void PackExpertPanelsKernel(const unsigned char* src,
                                       unsigned char* dst, unsigned blocks) {
  const unsigned lane = threadIdx.x;
  const unsigned stages = blocks / 2;
  const unsigned group = blockIdx.x / stages;
  const unsigned stage = blockIdx.x % stages;
  const unsigned row = group * 128 + lane / 2;
  const auto* block = src + (static_cast<size_t>(row) * blocks +
                              stage * 2 + lane % 2) * 17;
  auto* panel = dst + static_cast<size_t>(blockIdx.x) * 256 * 17;
  panel[lane] = block[0];
  uint4 v;
  __builtin_memcpy(&v, block + 1, 16);
  reinterpret_cast<uint4*>(panel + 256)[lane] = v;
}

template <int BM, int BN, int BK, int RT, bool kActQuantize, bool Panel,
          bool Packed = false>
__launch_bounds__(256) __global__ void MoeGroupGemmKernel(
    const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ x,
    std::uint8_t* __restrict__ xq, std::uint8_t* __restrict__ y,
    const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ off,
    const std::int32_t* __restrict__ counts, std::size_t k, std::size_t m,
    std::size_t expert_stride) {
  // 256 threads is 8 waves. Each wave owns one 32-row pair (two WMMA row
  // tiles) and a subset of the token subtiles; the live token subtiles are
  // therefore spread evenly over all waves and SIMDs instead of loading one
  // pair of waves per subtile.
  static_assert(BM % 32 == 0, "row pairs of 32 rows");
  static_assert(BN % 16 == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  static_assert(BN == kPairsPerGroup, "one 128-pair group per token block");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kRowPairs = kRowTiles / 2;
  constexpr int kWaves = 8;
  static_assert(kRowPairs <= kWaves && kWaves % kRowPairs == 0,
                "row pairs divide the waves");
  constexpr int kSubsets = kWaves / kRowPairs;
  static_assert(kTokTiles % kSubsets == 0, "subtiles divide the wave subsets");
  constexpr int kSubPerWave = kTokTiles / kSubsets;
  // How dead subtiles are skipped. LLVM 23 merges all 64 accumulator registers
  // after every skip that it takes for divergent (304 register moves a stage,
  // over 192 registers: one block per compute unit instead of two). A count
  // that is the same in every lane and leaving the loop at the first dead
  // subtile cure both. LLVM 22 makes neither mistake and its down product is 1
  // to 5 % slower in that form.
  constexpr bool kUniformSkips = __clang_major__ >= 23;
  static_assert(kSubPerWave >= 1, "at least one subtile per wave");

  static_assert(BK == 2, "two K blocks per stage");
  constexpr int kABytes = BK * BM * 4 * 16;
  constexpr int kBBytes = BK * BN * 4 * 16;
  constexpr int kOperandBytes = kABytes + kBBytes;
  constexpr int kEpilogueBytes = 8 * 16 * 32 * 4;
  constexpr int kLdsBytes =
      kOperandBytes > kEpilogueBytes ? kOperandBytes : kEpilogueBytes;
  static_assert(kLdsBytes >= kOperandBytes, "operands fit");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  uint4* const s_a = reinterpret_cast<uint4*>(lds);
  uint4* const s_b = reinterpret_cast<uint4*>(lds + kABytes);
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };
  const auto a_at = [&](int kb, int row, int c) -> uint4& {
    return s_a[((kb * BM + row) * 4) + swizzle(row, c)];
  };
  const auto b_at = [&](int kb, int row, int c) -> uint4& {
    return s_b[((kb * BN + row) * 4) + swizzle(row, c)];
  };

  // blockIdx.y = 128-pair group (slow, expert-major), blockIdx.x = weight
  // row tile (fast): all row tiles of one expert are dispatched together.
  const int pair_tile = static_cast<int>(blockIdx.y);
  if (pair_tile >= tiles[kMoeExperts]) {
    return;
  }
  const int expert = GroupExpert(tiles, pair_tile);
  const int local_group = pair_tile - tiles[expert];
  const std::int32_t n_e = counts[expert];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_rowpair = wave_id % kRowPairs;
  const int wave_subset = wave_id / kRowPairs;
  const int wave_sub_base = wave_subset * kSubPerWave;

  // Each block walks the RT weight-row tiles of its 128-pair group one
  // after another, so the group's quantised activation chunks are
  // re-staged from L1 per row tile instead of being re-streamed from
  // memory by RT separate blocks.
  for (int rt = 0; rt < RT; ++rt) {
    const std::size_t r_block =
        (static_cast<std::size_t>(blockIdx.x) * RT + rt) * BM;

    v8f acc0[kSubPerWave];
    v8f acc1[kSubPerWave];
  #pragma unroll
    for (int j = 0; j < kSubPerWave; ++j) {
      acc0[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
      acc1[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }

    // Staging registers for the next K stage, fetched one stage ahead so the
    // scattered 17-byte block reads overlap the WMMA work.
    constexpr int kPrefetch = (BM * BK) / 256;
    std::uint32_t r_packed[kPrefetch][4];
    std::uint32_t r_scale[kPrefetch];
    bool r_live[kPrefetch];
    uint4 rb0;
    uint4 rb1;
    uint4 rb2;
    uint4 rb3;
    uint4 rraw0;
    uint4 rraw1;
    // Values for every lane, live or not: LLVM 23 keeps the unset lanes of a
    // conditional fetch in scratch memory and writes them there every stage.
    if constexpr (kUniformSkips)
      rb0 = rb1 = rb2 = rb3 = rraw0 = rraw1 = make_uint4(0u, 0u, 0u, 0u);
    float rscale = 0.0f;
    const int b_tile = wave_id;  // one wave per 16-pair subtile

    const int num_kb = static_cast<int>(k / 32);
    const int m_i = static_cast<int>(m);
    const std::uint8_t* w_row[kPrefetch];
    float row_live[kPrefetch];
  #pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
      const int r_clamped = (r < m_i) ? r : (m_i - 1);
      w_row[p] = w + static_cast<std::size_t>(expert) * expert_stride +
                 (static_cast<std::size_t>(r_clamped) * num_kb) *
                     kMxfp4BlockBytes;
      row_live[p] = (r < m_i) ? 1.0F : 0.0F;
    }
    // x tile of this wave's 16-pair subtile: 8 subtiles per 128-pair group.
    const std::size_t x_tile =
        static_cast<std::size_t>(kSubtilesPerGroup * tiles[expert] +
                                 local_group * kSubtilesPerGroup + b_tile) *
        num_kb;
    // 16-pair subtiles past the expert's live pairs would only ever touch
    // zero activation scales: skip their staging and WMMA work; the
    // epilogue still writes their zero tiles for the consumer GEMM.
    const bool b_live =
        b_tile < kTokTiles &&
        local_group * kPairsPerGroup +
                b_tile * static_cast<int>(kActTileTokens) <
            static_cast<int>(n_e);

    const auto fetch_stage = [&](int kb0) {
  #pragma unroll
      for (int p = 0; p < kPrefetch; ++p) {
        const int kb = kb0 + (((p * 256) + tid) % BK);
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const bool live = row_live[p] > 0.5F && kb < num_kb;
        if constexpr (Panel) {
          static_assert(BM == 128 && BK == 2 && kPrefetch == 1);
          const auto* panel = w + static_cast<size_t>(expert) * expert_stride +
              (r_block * num_kb + static_cast<size_t>(kb0) * BM) * 17;
          r_scale[p] = panel[tid];
          const uint4 codes = reinterpret_cast<const uint4*>(panel + 256)[tid];
          __builtin_memcpy(r_packed[p], &codes, 16);
        } else {
          const auto* blk = w_row[p] + static_cast<size_t>(kb_clamped) *
                                           kMxfp4BlockBytes;
          r_scale[p] = blk[0];
          __builtin_memcpy(r_packed[p], blk + 1, 16);
        }
        r_live[p] = live;
      }
      if (b_live) {
        const int kb_lane = lane_id >> 4;
        const int pair_lane = lane_id & 15;
        const int kb = kb0 + kb_lane;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        if constexpr (kActQuantize) {
          // Up GEMM reads f16 z tiles.
          const auto* tile =
              x + (x_tile + static_cast<std::size_t>(kb_clamped)) *
                      kActF16TileBytes;
          const auto* src =
              reinterpret_cast<const uint4*>(tile + pair_lane * 64);
          rb0 = src[0];
          rb1 = src[1];
          rb2 = src[2];
          rb3 = src[3];
        } else {
          // Down GEMM reads int8 act(up) tiles: pair p's first 16 codes at
          // p * 16, the next 16 at 256 + p * 16, its f32 scale at +512.
          // Decode waits for commit_stage so the loads overlap a full
          // stage of WMMA work.
          const bool pair_live =
              local_group * kPairsPerGroup +
                  b_tile * static_cast<int>(kActTileTokens) + pair_lane <
              static_cast<int>(n_e);
          if (pair_live) {
            const auto* tile =
                x + (x_tile + static_cast<std::size_t>(kb_clamped)) *
                        kActTileBytes;
            rraw0 = *reinterpret_cast<const uint4*>(tile + pair_lane * 16);
            rraw1 =
                *reinterpret_cast<const uint4*>(tile + 256 + pair_lane * 16);
            rscale = reinterpret_cast<const float*>(tile + kActScaleOffset)
                         [pair_lane];
          } else {
            rraw0 = make_uint4(0u, 0u, 0u, 0u);
            rraw1 = make_uint4(0u, 0u, 0u, 0u);
            rscale = 0.0f;
          }
        }
      }
    };

    const auto commit_stage = [&]() {
  #pragma unroll
      for (int p = 0; p < kPrefetch; ++p) {
        const int idx = (p * 256) + tid;
        const int rr = idx / BK;
        const int kk = idx % BK;
        const __half2 hs = __float2half2_rn(
            E8m0ToFloat(static_cast<std::uint8_t>(r_scale[p])) * 0.5f *
            (r_live[p] ? 1.0f : 0.0f));
        const uint2 lo0 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][0]), hs);
        const uint2 lo1 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][1]), hs);
        const uint2 lo2 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][2]), hs);
        const uint2 lo3 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][3]), hs);
        const uint2 hi0 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][0] >> 4), hs);
        const uint2 hi1 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][1] >> 4), hs);
        const uint2 hi2 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][2] >> 4), hs);
        const uint2 hi3 =
            ScalePair(E2m1NibblesToHalf2(r_packed[p][3] >> 4), hs);
        const uint4 c0 = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
        const uint4 c1 = make_uint4(lo2.x, lo2.y, lo3.x, lo3.y);
        const uint4 c2 = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
        const uint4 c3 = make_uint4(hi2.x, hi2.y, hi3.x, hi3.y);
        a_at(kk, rr, 0) = c0;
        a_at(kk, rr, 1) = c1;
        a_at(kk, rr, 2) = c2;
        a_at(kk, rr, 3) = c3;
      }
      if (b_live) {
        const int kb_lane = lane_id >> 4;
        const int pair_lane = lane_id & 15;
        const int rowb = b_tile * 16 + pair_lane;
        if constexpr (kActQuantize) {
          b_at(kb_lane, rowb, 0) = rb0;
          b_at(kb_lane, rowb, 1) = rb1;
          b_at(kb_lane, rowb, 2) = rb2;
          b_at(kb_lane, rowb, 3) = rb3;
        } else {
          const bool pair_live =
              local_group * kPairsPerGroup +
                  b_tile * static_cast<int>(kActTileTokens) + pair_lane <
              static_cast<int>(n_e);
          if (pair_live) {
            const __half2 hs = __float2half2_rn(rscale);
            const uint2 d0 = DecodeInt8x4<Packed>(rraw0.x, hs);
            const uint2 d1 = DecodeInt8x4<Packed>(rraw0.y, hs);
            const uint2 d2 = DecodeInt8x4<Packed>(rraw0.z, hs);
            const uint2 d3 = DecodeInt8x4<Packed>(rraw0.w, hs);
            const uint2 d4 = DecodeInt8x4<Packed>(rraw1.x, hs);
            const uint2 d5 = DecodeInt8x4<Packed>(rraw1.y, hs);
            const uint2 d6 = DecodeInt8x4<Packed>(rraw1.z, hs);
            const uint2 d7 = DecodeInt8x4<Packed>(rraw1.w, hs);
            b_at(kb_lane, rowb, 0) = make_uint4(d0.x, d0.y, d1.x, d1.y);
            b_at(kb_lane, rowb, 1) = make_uint4(d2.x, d2.y, d3.x, d3.y);
            b_at(kb_lane, rowb, 2) = make_uint4(d4.x, d4.y, d5.x, d5.y);
            b_at(kb_lane, rowb, 3) = make_uint4(d6.x, d6.y, d7.x, d7.y);
          } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            b_at(kb_lane, rowb, 0) = z4;
            b_at(kb_lane, rowb, 1) = z4;
            b_at(kb_lane, rowb, 2) = z4;
            b_at(kb_lane, rowb, 3) = z4;
          }
        }
      }
    };

    // The live subtiles of this wave are the first ones of its subset.
    int live_subtiles = 0;
    if constexpr (kUniformSkips) {
      const int wave_pairs = n_e - local_group * kPairsPerGroup -
                             wave_sub_base * static_cast<int>(kActTileTokens);
      live_subtiles = __builtin_amdgcn_readfirstlane(
          (max(wave_pairs, 0) + static_cast<int>(kActTileTokens) - 1) /
          static_cast<int>(kActTileTokens));
    }
    const auto dead = [&](int j) {
      if constexpr (kUniformSkips)
        return j >= live_subtiles;
      return local_group * kPairsPerGroup +
                 (wave_sub_base + j) * static_cast<int>(kActTileTokens) >=
             static_cast<int>(n_e);
    };

    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      commit_stage();
      __syncthreads();
      if (kb0 + BK < num_kb) {
        fetch_stage(kb0 + BK);
      }

      // Subtiles past the expert's live pairs have no work: skip their
      // operand loads and WMMAs (the loop's block barriers stay outside).
      if (!dead(0)) {
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
          const int row0 = wave_rowpair * 32 + sub_lane;
          const int row1 = row0 + 16;
          uint4 ac0[4];
          uint4 ac1[4];
  #pragma unroll
          for (int q = 0; q < 4; ++q) {
            ac0[q] = a_at(kb, row0, q);
            ac1[q] = a_at(kb, row1, q);
          }
          v16h a_lo0;
          v16h a_hi0;
          v16h a_lo1;
          v16h a_hi1;
          __builtin_memcpy(&a_lo0, &ac0[0], 32);
          __builtin_memcpy(&a_hi0, &ac0[2], 32);
          __builtin_memcpy(&a_lo1, &ac1[0], 32);
          __builtin_memcpy(&a_hi1, &ac1[2], 32);
  #pragma unroll
          for (int j = 0; j < kSubPerWave; ++j) {
            const int ts = wave_sub_base + j;
            if (dead(j)) {
              if constexpr (kUniformSkips)
                break;
              continue;
            }
            const int rowb = ts * 16 + sub_lane;
            uint4 bc[4];
  #pragma unroll
            for (int q = 0; q < 4; ++q) {
              bc[q] = b_at(kb, rowb, q);
            }
            v16h b_lo;
            v16h b_hi;
            __builtin_memcpy(&b_lo, &bc[0], 32);
            __builtin_memcpy(&b_hi, &bc[2], 32);
            acc0[j] = WmmaF16(a_lo0, b_lo, acc0[j]);
            acc0[j] = WmmaF16(a_hi0, b_hi, acc0[j]);
            acc1[j] = WmmaF16(a_lo1, b_lo, acc1[j]);
            acc1[j] = WmmaF16(a_hi1, b_hi, acc1[j]);
          }
  #if __clang_major__ >= 23
          // LLVM 23 hoists the next K block's operands above this one's WMMAs,
          // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not.
          __builtin_amdgcn_sched_barrier(0);
  #endif
        }
      }
      __syncthreads();
    }

    // Epilogue through LDS: this wave's 32 rows x 16 pairs per live token
    // subtile, then either the clamped squared relu as f16 into the output
    // tiles or the f32 store.
    __syncthreads();
    constexpr unsigned kOutputStride = 32;
    static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
    float* tile_scratch =
        reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
    const std::size_t r0 =
        r_block + static_cast<std::size_t>(wave_rowpair) * 32;
  #pragma unroll
    for (int j = 0; j < kSubPerWave; ++j) {
      const int ts = wave_sub_base + j;
      // Dead 16-pair subtiles carry no output: skip their epilogue (and,
      // for the up GEMM, their zero tiles that the down GEMM never reads).
      if (local_group * kPairsPerGroup +
              ts * static_cast<int>(kActTileTokens) >=
          static_cast<int>(n_e)) {
        continue;
      }
  #pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc0[j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc1[j][l];
      }
      __builtin_amdgcn_wave_barrier();
      // Lane pair (2p, 2p+1) holds pair p's 32 rows as two float4 halves.
      const int tl = lane_id >> 1;
      const int row_half = (lane_id & 1) * 16;
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tl * kOutputStride) + row_half);
      const float4 v0 = src[0];
      const float4 v1 = src[1];
      const float4 v2 = src[2];
      const float4 v3 = src[3];
      if constexpr (kActQuantize) {
        // The 32 rows are one 32-block of the output: apply the activation
        // and quantise to int8 with one f32 scale per pair. Dead pair lanes
        // carry exact zeros (zero activation codes and zero scale).
        const int kb = static_cast<int>(r0 / 32);
        std::uint8_t* out_tile =
            xq + (static_cast<std::size_t>(
                      kSubtilesPerGroup * tiles[expert] +
                      local_group * kSubtilesPerGroup + ts) *
                      (m / 32) +
                  kb) *
                     kActTileBytes;
        const auto [codes, d] = UpCodes(v0, v1, v2, v3);
        // Codes 0..15 (even lane) and 16..31 (odd lane) of pair p at
        // p * 16 and 256 + p * 16; the scale at 512 + p * 4. Dead pairs are
        // never stored; the down GEMM stages exact zeros for them.
        if (local_group * kPairsPerGroup +
                ts * static_cast<int>(kActTileTokens) + tl <
            static_cast<int>(n_e)) {
          *reinterpret_cast<uint4*>(out_tile + (lane_id & 1) * 256 +
                                    tl * 16) = codes;
          if ((lane_id & 1) == 0) {
            *reinterpret_cast<float*>(out_tile + kActScaleOffset + tl * 4) = d;
          }
        }
      } else if (local_group * kPairsPerGroup +
                     ts * static_cast<int>(kActTileTokens) + tl <
                 static_cast<int>(n_e)) {
        const std::size_t pair_pos = static_cast<std::size_t>(
            off[expert] + local_group * kPairsPerGroup +
            ts * static_cast<int>(kActTileTokens) + tl);
        const auto [codes, d] = DownCodes(v0, v1, v2, v3);
        std::uint8_t* pair_row = y + pair_pos * kDownPairBytes;
        *reinterpret_cast<uint4*>(pair_row + r0 +
                                  static_cast<std::size_t>(row_half)) = codes;
        if ((lane_id & 1) == 0) {
          const int kb = static_cast<int>(r0 / 32);
          *reinterpret_cast<__half*>(pair_row + kMoeLatent + kb * 2) =
              __float2half_rn(d);
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
    // The epilogue reused LDS as scratch: barrier before the next row
    // block re-stages its operands.
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Expert products with the weights in registers
// ---------------------------------------------------------------------------

constexpr int kRowsBlock = 256;  // weight rows a work group: 8 waves of 32
constexpr int kRowsChunk = 64;   // K values a stage: two weight blocks
// Eight halves of padding move each activation row four LDS banks on.
constexpr int kRowsStride = kRowsChunk + 8;
constexpr int kRowsBuffer = kPairsPerGroup * kRowsStride;
// Fully routed prompt rows from which the forms with the weights in registers
// are faster:
// with fewer pairs an expert its weights are what a launch waits for, and the
// other form reads those better.
constexpr std::uint32_t kRowsUpFrom = 1536;
constexpr std::uint32_t kRowsDownFrom = 3072;
constexpr int kRowsFragments = kSubtilesPerGroup;
// Exponents whose sixteen code values are all normal halves, or all zero.
constexpr unsigned kRowsNormalFrom = 114;
constexpr unsigned kRowsNormalTo = 139;
constexpr unsigned kRowsZeroBelow = 104;

using v16h_lds = v16h __attribute__((aligned(16)));
// Plain vectors: the compiler keeps copies of uint4 in scratch memory here.
using words4 = std::uint32_t __attribute__((ext_vector_type(4)));

/// High bytes of the halves {0, 1, 2, 3} and {4, 6, 8, 12} times the block's
/// scale (their low bytes are zero).
struct ScaledCodes {
  std::uint32_t low, high;
};

__device__ __forceinline__ bool PlainScale(std::uint32_t exponent) {
  return exponent - kRowsNormalFrom <= kRowsNormalTo - kRowsNormalFrom ||
         exponent < kRowsZeroBelow;
}

__device__ __forceinline__ ScaledCodes ScaleCodes(std::uint32_t exponent) {
  std::uint32_t add = (exponent - kRowsNormalFrom) << 2;
  add |= add << 8;
  add |= add << 16;
  const bool zero = exponent < kRowsZeroBelow;
  return {zero ? 0U : 0x0A080400U + (add & 0xFFFFFF00U),
          zero ? 0U : 0x12100E0CU + add};
}

/// A block's first (Upper = false) or last sixteen weights as halves.
template <bool Upper>
__device__ __forceinline__ v16h DecodeScaled(uint4 codes, ScaledCodes table) {
  union {
    std::uint32_t w[8];
    v16h h;
  } out;
  const std::uint32_t in[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t index = (Upper ? in[i] >> 4 : in[i]) & 0x07070707U;
    const std::uint32_t sign = Upper ? in[i] : in[i] << 4;
    const std::uint32_t bytes =
        (sign & 0x80808080U) |
        __builtin_amdgcn_perm(table.high, table.low, index);
    out.w[2 * i] = __builtin_amdgcn_perm(bytes, bytes, 0x010C000CU);
    out.w[2 * i + 1] = __builtin_amdgcn_perm(bytes, bytes, 0x030C020CU);
  }
  return out.h;
}

/// The same by multiplication, for scales that make subnormal halves: a WMMA
/// rounds those otherwise than equal normal numbers, so they are not rescaled.
template <bool Upper>
__device__ __forceinline__ v16h DecodeProducts(uint4 codes,
                                               std::uint32_t exponent) {
  const __half2 hs = __float2half2_rn(
      E8m0ToFloat(static_cast<std::uint8_t>(exponent)) * 0.5f);
  const std::uint32_t in[4] = {codes.x, codes.y, codes.z, codes.w};
  union {
    uint2 w[4];
    v16h h;
  } out;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out.w[i] =
        ScalePair(E2m1NibblesToHalf2(Upper ? in[i] >> 4 : in[i]), hs);
  return out.h;
}

/// Every lane's value of the lane sixteen further.
__device__ __forceinline__ v16h OtherHalf(v16h v) {
  union {
    v16h h;
    std::uint32_t w[8];
  } u;
  u.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    std::uint32_t unset;  // every lane is written
    u.w[i] = __builtin_amdgcn_permlanex16(unset, u.w[i], 0x76543210U,
                                          0xFEDCBA98U, false, false);
#pragma clang diagnostic pop
  }
  return u.h;
}

/// The product of MoeGroupGemmKernel, value for value, with another division
/// of labour. A WMMA computes the even token rows in lanes 0 to 15 and the odd
/// ones in lanes 16 to 31, each half from its own copy of the weights. Here
/// the halves hold different weight rows: a lane decodes one row, straight
/// from memory into registers, and after an exchange between the halves the
/// same decoded weights and the same activation load serve a second WMMA. All
/// eight waves have work however few pairs an expert has; only the
/// activations go through LDS, two stages of 64 values in turn.
template <bool Up>
__global__ __launch_bounds__(kRowsBlock)
    __attribute__((amdgpu_waves_per_eu(6))) void
    MoeRowsKernel(const std::uint8_t* __restrict__ w,
                  const std::uint8_t* __restrict__ x,
                  std::uint8_t* __restrict__ y,
                  const std::int32_t* __restrict__ tiles,
                  const std::int32_t* __restrict__ off,
                  const std::int32_t* __restrict__ counts) {
  constexpr int kBlocks =
      static_cast<int>(Up ? kMoeLatent : kMoeExpertHidden) / 32;
  constexpr int kOut = static_cast<int>(Up ? kMoeExpertHidden : kMoeLatent);
  constexpr int kChunks = kBlocks / 2;
  constexpr int kRowBytes = kBlocks * static_cast<int>(kMxfp4BlockBytes);
  constexpr int kTileBytes =
      Up ? kActF16TileBytes : static_cast<int>(kActTileBytes);
  __shared__ __attribute__((aligned(16))) _Float16
      lds[2][kRowsBuffer];

  const auto uniform = [](int v) {
    return __builtin_amdgcn_readfirstlane(v);
  };
  const int group = static_cast<int>(blockIdx.y);
  if (group >= tiles[kMoeExperts])
    return;
  const int expert = uniform(GroupExpert(tiles, group));
  const int first_pair = (group - uniform(tiles[expert])) * kPairsPerGroup;
  const int pairs = uniform(min(counts[expert] - first_pair, kPairsPerGroup));
  const int fragments = (pairs + 15) / 16;
  const int row0 = static_cast<int>(blockIdx.x) * kRowsBlock;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = uniform(tid >> 5);
  const int lane = tid & 31, in16 = lane & 15, half = lane >> 4;

  // Weights: one row a lane, a block's scale byte before its sixteen code
  // bytes, fetched one stage ahead.
  const std::uint8_t* const w0 =
      w + (static_cast<std::size_t>(expert) * kOut + row0) * kRowBytes;
  const std::uint32_t row_at = static_cast<std::uint32_t>(tid) * kRowBytes;
  uint4 codes[2];
  std::uint32_t exponent[2];
  const auto load_weights = [&](int chunk, int b) {
    const std::uint8_t* from =
        w0 + static_cast<std::size_t>(2 * chunk + b) * kMxfp4BlockBytes;
    exponent[b] = from[row_at];
    __builtin_memcpy(&codes[b], from + 1 + row_at, 16);
  };

  // Activations: a stage is 2 * fragments tiles of 16 pairs by 32 values; a
  // wave brings one or two of them.
  const std::uint8_t* const x0 =
      x + static_cast<std::size_t>(kSubtilesPerGroup) * group * kBlocks *
              kTileBytes;
  words4 act[2] = {}, act_high[2] = {};
  float act_scale[2] = {};
  const auto load_tile = [&](int p, int chunk) {
    const int t = wave + 8 * p;
    if (t >= 2 * fragments)
      return;
    const std::uint8_t* tile =
        x0 + static_cast<std::size_t>((t / 2) * kBlocks + 2 * chunk + t % 2) *
                 kTileBytes;
    if constexpr (Up) {
      const auto* from = reinterpret_cast<const words4*>(
          tile + static_cast<std::uint32_t>(in16 * 64 + half * 32));
      act[p] = from[0];
      act_high[p] = from[1];
    } else {
      act[p] = *reinterpret_cast<const words4*>(
          tile + static_cast<std::uint32_t>(half * 256 + in16 * 16));
      act_scale[p] = *reinterpret_cast<const float*>(
          tile + kActScaleOffset + static_cast<std::uint32_t>(in16 * 4));
    }
  };
  const auto store_tile = [&](int p, int buffer) {
    const int t = wave + 8 * p;
    if (t >= 2 * fragments)
      return;
    auto* to = reinterpret_cast<words4*>(
        &lds[buffer][((t / 2) * 16 + in16) * kRowsStride + (t % 2) * 32 +
                     half * 16]);
    if constexpr (Up) {
      to[0] = act[p];
      to[1] = act_high[p];
    } else {
      const __half2 hs = __float2half2_rn(act_scale[p]);
      const uint2 d0 = DecodeInt8x4<true>(act[p].x, hs);
      const uint2 d1 = DecodeInt8x4<true>(act[p].y, hs);
      const uint2 d2 = DecodeInt8x4<true>(act[p].z, hs);
      const uint2 d3 = DecodeInt8x4<true>(act[p].w, hs);
      to[0] = words4{d0.x, d0.y, d1.x, d1.y};
      to[1] = words4{d2.x, d2.y, d3.x, d3.y};
    }
  };
  const auto load_acts = [&](int chunk) {
    load_tile(0, chunk);
    load_tile(1, chunk);
  };
  const auto store_acts = [&](int buffer) {
    store_tile(0, buffer);
    store_tile(1, buffer);
  };

  // [0]: sums of the lane's own row, [1]: of the row sixteen lanes away; value
  // e belongs to pair 2 e + half of the fragment.
  v8f acc[kRowsFragments][2] = {};
  const auto multiply = [&](int buffer, int at, v16h own) {
#pragma unroll
    for (int m = 0; m < kRowsFragments; ++m)
      // Keeps a step's decoding and loads behind the products before it.
      asm volatile("" : "+v"(acc[m][0]), "+v"(acc[m][1]));
    const v16h other = OtherHalf(own);
#pragma unroll
    for (int m = 0; m < kRowsFragments; ++m) {
      if (m >= fragments)
        break;
      const v16h a = *reinterpret_cast<const v16h_lds*>(
          &lds[buffer][at + m * 16 * kRowsStride]);
      acc[m][0] = WmmaF16(a, own, acc[m][0]);
      acc[m][1] = WmmaF16(a, other, acc[m][1]);
      // Both products stay here: LLVM 22 moves one of them behind the loop
      // otherwise and keeps the pairs of every fragment in registers.
      asm volatile("" : "+v"(acc[m][0]), "+v"(acc[m][1]));
    }
  };

  load_acts(0);
  load_weights(0, 0);
  load_weights(0, 1);
  store_acts(0);
  __syncthreads();
  for (int chunk = 0; chunk < kChunks; ++chunk) {
    const bool more = chunk + 1 < kChunks;
    if (more)
      load_acts(chunk + 1);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint4 q = codes[b];
      const std::uint32_t scale = exponent[b];
      if (more)
        load_weights(chunk + 1, b);
      // One branch for the wave: about one block in seventy has such a scale.
      const bool plain = __builtin_amdgcn_ballot_w32(!PlainScale(scale)) == 0;
      const ScaledCodes table = ScaleCodes(scale);
      const int at = in16 * kRowsStride + b * 32;
      multiply(chunk & 1, at, plain ? DecodeScaled<false>(q, table)
                            : DecodeProducts<false>(q, scale));
      multiply(chunk & 1, at + 16, plain ? DecodeScaled<true>(q, table)
                                 : DecodeProducts<true>(q, scale));
    }
    if (more)
      store_acts((chunk + 1) & 1);
    __syncthreads();
  }

  // As in MoeGroupGemmKernel: each wave turns its 32 rows by 16 pairs through
  // LDS so that two lanes hold a pair's 32 values.
  constexpr int kTurn = 16 * 32;
  static_assert(8 * kTurn * sizeof(float) <= sizeof(lds));
  float* const turn = reinterpret_cast<float*>(&lds[0][0]) + wave * kTurn;
  const int out_block = (row0 + wave * 32) / 32;
#pragma unroll
  for (int m = 0; m < kRowsFragments; ++m) {
    if (m >= fragments)
      break;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      turn[(2 * e + half) * 32 + lane] = acc[m][0][e];
      turn[(2 * e + half) * 32 + (lane ^ 16)] = acc[m][1][e];
    }
    __builtin_amdgcn_wave_barrier();
    const int pair = lane >> 1, upper = lane & 1;
    const auto* v =
        reinterpret_cast<const float4*>(turn + pair * 32 + upper * 16);
    const float4 v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
    const RowCodes out =
        Up ? UpCodes(v0, v1, v2, v3) : DownCodes(v0, v1, v2, v3);
    if (m * 16 + pair < pairs) {
      if constexpr (Up) {
        std::uint8_t* tile =
            y + (static_cast<std::size_t>(kSubtilesPerGroup * group + m) *
                     (kOut / 32) +
                 out_block) *
                    kActTileBytes;
        *reinterpret_cast<uint4*>(tile + upper * 256 + pair * 16) = out.codes;
        if (upper == 0)
          *reinterpret_cast<float*>(tile + kActScaleOffset + pair * 4) =
              out.scale;
      } else {
        std::uint8_t* row = y + static_cast<std::size_t>(off[expert] +
                                                         first_pair + m * 16 +
                                                         pair) *
                                    kDownPairBytes;
        *reinterpret_cast<uint4*>(row + out_block * 32 + upper * 16) =
            out.codes;
        if (upper == 0)
          *reinterpret_cast<__half*>(row + kMoeLatent + out_block * 2) =
              __float2half_rn(out.scale);
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// ---------------------------------------------------------------------------
// Combine
// ---------------------------------------------------------------------------

/// One block per token: r = sum over the ten slots, ascending, of
/// w[slot] * down_out[pos], then rmsnorm(r) * routed_norm. The slot order
/// matches the reference, so the result is deterministic.
__global__ void MoeCombineKernel(const std::uint8_t* __restrict__ down_out,
                                 const float* __restrict__ weights,
                                 const std::int32_t* __restrict__ pos_of_pair,
                                 const float* __restrict__ routed_norm,
                                 float* __restrict__ out, float eps) {
  __shared__ float shared[kLanes];
  const std::uint32_t t = blockIdx.x;
  const std::int32_t* pos = pos_of_pair + t * kMoeTopK;
  const float* w = weights + t * kMoeTopK;
  float acc[kOwnedDown];
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    acc[o] = 0.0f;
  }
  for (std::uint32_t s = 0; s < kMoeTopK; ++s) {
    const std::size_t p = static_cast<std::size_t>(pos[s]);
    const float wgt = w[s];
    const std::uint8_t* row = down_out + p * kDownPairBytes;
    const auto* scales =
        reinterpret_cast<const __half*>(row + kMoeLatent);
#pragma unroll
    for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
      const std::uint32_t idx = threadIdx.x + o * kThreads;
      const float d = __half2float(scales[idx >> 5]);
      const float q =
          static_cast<float>(static_cast<std::int8_t>(row[idx]));
      acc[o] += wgt * d * q;
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    ss += acc[o] * acc[o];
  }
  const float scale =
      rsqrtf(BlockSum(ss, shared) / static_cast<float>(kMoeLatent) + eps);
  float* orow = out + t * kMoeLatent;
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    orow[threadIdx.x + o * kThreads] =
        acc[o] * scale * routed_norm[threadIdx.x + o * kThreads];
  }
}

bool Launched(hipError_t error) { return error == hipSuccess; }

constexpr std::size_t AlignUp(std::size_t v, std::size_t m) {
  return (v + m - 1) / m * m;
}

std::size_t TilesUpperBound(std::uint32_t tokens) {
  const std::size_t pairs = static_cast<std::size_t>(tokens) * kMoeTopK;
  return (pairs / kMoePrefillPairTile + kMoeExperts) * kSubtilesPerGroup;
}

}  // namespace

std::size_t MoePrefillWorkBytes(std::uint32_t tokens) {
  const std::size_t pairs = static_cast<std::size_t>(tokens) * kMoeTopK;
  const std::size_t tiles16 = TilesUpperBound(tokens);
  const std::size_t align = 256;
  std::size_t total = 0;
  total += AlignUp(static_cast<std::size_t>(tokens) * kMoeExperts * 4, align);
  total += AlignUp(pairs * 4, align);              // ids
  total += AlignUp(pairs * 4, align);              // weights
  total += AlignUp(kMoeExperts * 4, align);        // counts
  total += AlignUp(static_cast<std::size_t>(kMoeExperts) *
                       ((tokens + 31) / 32) * 4, align);  // chosen bits
  total += AlignUp((kMoeExperts + 1) * 4, align);  // off
  total += AlignUp((kMoeExperts + 1) * 4, align);  // tiles
  total += AlignUp(pairs * 4, align);              // token_of_pair
  total += AlignUp(pairs * 4, align);              // pos_of_pair
  total += AlignUp(tiles16 * (kMoeLatent / 32) * kActF16TileBytes, align);
  total += AlignUp(tiles16 * (kMoeExpertHidden / 32) * kActTileBytes, align);
  total += AlignUp(pairs * kDownPairBytes, align);  // down_out (int8+f16)
  return total;
}

MoePrefillWork MoePrefillMakeWork(void* buffer, std::uint32_t tokens) {
  auto* base = static_cast<std::uint8_t*>(buffer);
  const std::size_t pairs = static_cast<std::size_t>(tokens) * kMoeTopK;
  const std::size_t tiles16 = TilesUpperBound(tokens);
  const std::size_t align = 256;
  std::size_t at = 0;
  auto take = [&](std::size_t bytes) {
    auto* out = base + at;
    at += AlignUp(bytes, align);
    return out;
  };
  MoePrefillWork work{};
  work.logits = reinterpret_cast<float*>(take(tokens * kMoeExperts * 4));
  work.ids = reinterpret_cast<std::int32_t*>(take(pairs * 4));
  work.weights = reinterpret_cast<float*>(take(pairs * 4));
  work.counts = reinterpret_cast<std::int32_t*>(take(kMoeExperts * 4));
  work.chosen = reinterpret_cast<std::uint32_t*>(
      take(static_cast<std::size_t>(kMoeExperts) * ((tokens + 31) / 32) * 4));
  work.off = reinterpret_cast<std::int32_t*>(take((kMoeExperts + 1) * 4));
  work.tiles = reinterpret_cast<std::int32_t*>(take((kMoeExperts + 1) * 4));
  work.token_of_pair = reinterpret_cast<std::int32_t*>(take(pairs * 4));
  work.pos_of_pair = reinterpret_cast<std::int32_t*>(take(pairs * 4));
  work.qz = take(tiles16 * (kMoeLatent / 32) * kActF16TileBytes);
  work.qh = take(tiles16 * (kMoeExpertHidden / 32) * kActTileBytes);
  work.down_out =
      reinterpret_cast<std::uint16_t*>(take(pairs * kDownPairBytes));
  return work;
}

bool MoePrefillRouter(const float* sc, const std::uint16_t* gate_f16,
                      const float* bias, float* logits, std::int32_t* ids,
                      float* weights, std::uint32_t tokens,
                      hipStream_t stream, float floor) {
  if (sc == nullptr || gate_f16 == nullptr || bias == nullptr ||
      logits == nullptr || ids == nullptr || weights == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (!MoePrefillRouterGemm(sc, gate_f16, logits, tokens, stream)) {
    return false;
  }
  return MoePrefillTopk(sc, gate_f16, bias, logits, ids, weights, tokens,
                        stream, floor);
}

bool MoePrefillRouterGemm(const float* sc, const std::uint16_t* gate_f16,
                         float* logits, std::uint32_t tokens,
                         hipStream_t stream) {
  if (sc == nullptr || gate_f16 == nullptr || logits == nullptr ||
      tokens == 0) {
    return true;
  }
  // Expert tiles are the fastest grid dimension: the blocks of one token
  // tile run back to back, so its sc tile is read from memory once and the
  // whole gate stays warm in cache across token tiles.
  const dim3 grid(kMoeExperts / kRouterBM,
                  (tokens + kRouterBN - 1) / kRouterBN);
  hipLaunchKernelGGL(MoeRouterF16GemmKernel, grid, dim3(kThreads), 0, stream,
                     sc, gate_f16, logits, tokens);
  return Launched(hipGetLastError());
}

bool MoePrefillTopk(const float* sc, const std::uint16_t* gate_f16,
                    const float* bias, const float* logits,
                    std::int32_t* ids, float* weights, std::uint32_t tokens,
                    hipStream_t stream, float floor) {
  if (sc == nullptr || gate_f16 == nullptr || bias == nullptr ||
      logits == nullptr || ids == nullptr || weights == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  floor = MoeClampFloor(floor);
  hipLaunchKernelGGL(MoeTopkRecheckKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, logits, sc, gate_f16, bias, ids, weights, floor);
  return Launched(hipGetLastError());
}

bool MoePrefillResetFallbacks(hipStream_t stream) {
  (void)stream;
  const std::uint32_t zero = 0;
  return hipMemcpyToSymbol(g_moe_prefill_fallbacks, &zero,
                            sizeof(zero), 0, hipMemcpyHostToDevice) ==
         hipSuccess;
}

std::uint32_t MoePrefillReadFallbacks() {
  std::uint32_t count = 0;
  if (hipMemcpyFromSymbol(&count, g_moe_prefill_fallbacks, sizeof(count)) !=
      hipSuccess) {
    return 0xFFFFFFFFu;
  }
  const std::uint32_t zero = 0;
  (void)hipMemcpyToSymbol(g_moe_prefill_fallbacks, &zero, sizeof(zero), 0,
                          hipMemcpyHostToDevice);
  return count;
}

bool MoePrefillGateToF16(const float* gate_inp, std::uint16_t* gate_f16,
                         hipStream_t stream) {
  if (gate_inp == nullptr || gate_f16 == nullptr) {
    return false;
  }
  constexpr std::uint32_t kChunks = kMoeExperts * kMoeRouterIn / 8;
  hipLaunchKernelGGL(MoeGateF16Kernel,
                     dim3((kChunks + kThreads - 1) / kThreads),
                     dim3(kThreads), 0, stream, gate_inp, gate_f16);
  return Launched(hipGetLastError());
}

bool MoePrefillSort(const std::int32_t* ids, std::uint32_t tokens,
                    const MoePrefillWork& work, hipStream_t stream) {
  if (ids == nullptr || work.counts == nullptr || work.chosen == nullptr ||
      work.off == nullptr || work.tiles == nullptr ||
      work.token_of_pair == nullptr || work.pos_of_pair == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  const std::uint32_t pairs = tokens * kMoeTopK;
  const std::uint32_t words = (tokens + 31) / 32;
  if (hipMemsetAsync(work.counts, 0, kMoeExperts * sizeof(std::int32_t),
                     stream) != hipSuccess) {
    return false;
  }
  if (hipMemsetAsync(work.pos_of_pair, 0, pairs * sizeof(std::int32_t),
                     stream) != hipSuccess) {
    return false;
  }
  if (hipMemsetAsync(work.chosen, 0,
                     static_cast<std::size_t>(kMoeExperts) * words *
                         sizeof(std::uint32_t),
                     stream) != hipSuccess) {
    return false;
  }
  hipLaunchKernelGGL(MoeHistKernel, dim3((pairs + kThreads - 1) / kThreads),
                     dim3(kThreads), 0, stream, ids, work.counts, pairs);
  if (!Launched(hipGetLastError())) {
    return false;
  }
  hipLaunchKernelGGL(MoeMarkChosenKernel,
                     dim3((pairs + kThreads - 1) / kThreads), dim3(kThreads),
                     0, stream, ids, work.chosen, words, pairs);
  if (!Launched(hipGetLastError())) {
    return false;
  }
  hipLaunchKernelGGL(MoeScanKernel, dim3(1), dim3(kMoeExperts / 2), 0, stream,
                     work.counts, work.off, work.tiles);
  if (!Launched(hipGetLastError())) {
    return false;
  }
  static const bool indexed = [] {
    const char* v = std::getenv("SUPERROC_NEMO_PREFILL_SCAN");
    return v && v[0] == '1' && v[1] == 0;
  }();
  const std::size_t qz_bytes = TilesUpperBound(tokens) * (kMoeLatent / 32) *
                               kActF16TileBytes;
  if (indexed && work.qz && words >= 32 &&
      static_cast<std::size_t>(words) * kMoeExperts * sizeof(std::uint32_t) <= qz_bytes) {
    auto* ranks = reinterpret_cast<std::uint32_t*>(work.qz);
    hipLaunchKernelGGL(MoeWordRanksKernel, dim3(kMoeExperts), dim3(kLanes),
                       0, stream, work.chosen, ranks, words);
    if (!Launched(hipGetLastError())) return false;
    hipLaunchKernelGGL((MoeScatterKernel<true>), dim3((pairs + kThreads - 1) / kThreads),
                       dim3(kThreads), 0, stream, ids, work.chosen, work.off,
                       work.token_of_pair, work.pos_of_pair, ranks, words, pairs);
  } else {
    hipLaunchKernelGGL((MoeScatterKernel<false>), dim3((pairs + kThreads - 1) / kThreads),
                       dim3(kThreads), 0, stream, ids, work.chosen, work.off,
                       work.token_of_pair, work.pos_of_pair, nullptr, words, pairs);
  }
  return Launched(hipGetLastError());
}

bool MoePrefillQuant(const float* z, const MoePrefillWork& work,
                     std::uint32_t tokens, hipStream_t stream) {
  if (z == nullptr || work.qz == nullptr || work.tiles == nullptr ||
      work.off == nullptr || work.counts == nullptr ||
      work.token_of_pair == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  constexpr std::uint32_t kBlocks = kMoeLatent / 32;
  const std::size_t units = TilesUpperBound(tokens) * kBlocks;
  hipLaunchKernelGGL(MoeQuantZKernel,
                     dim3(static_cast<std::uint32_t>((units + 7) / 8)),
                     dim3(kThreads), 0, stream, z, work.tiles, work.off,
                     work.counts, work.token_of_pair, work.qz);
  return Launched(hipGetLastError());
}

bool PackExpertPanels(const void* src, void* dst, unsigned rows, unsigned cols,
                      hipStream_t stream) {
  if (!src || !dst || rows % 128 || cols % 64) return false;
  const unsigned stages = kMoeExperts * (rows / 128) * (cols / 64);
  PackExpertPanelsKernel<<<stages, 256, 0, stream>>>(
      static_cast<const unsigned char*>(src), static_cast<unsigned char*>(dst),
      cols / 32);
  return Launched(hipGetLastError());
}

bool MoePrefillExpertsUp(const void* up_exps, const MoePrefillWork& work,
                         std::uint32_t tokens, hipStream_t stream, bool panel,
                         bool rows) {
  if (up_exps == nullptr || work.qz == nullptr || work.qh == nullptr ||
      work.tiles == nullptr || work.off == nullptr || work.counts == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  const std::size_t pairs = static_cast<std::size_t>(tokens) * kMoeTopK;
  constexpr std::uint32_t kRowsPerBlock = kMoePrefillRowTile;
  static_assert(kMoeExpertHidden % kRowsPerBlock == 0 &&
                    kMoeLatent % kRowsPerBlock == 0,
                "full row blocks");
  const dim3 grid(kMoeExpertHidden / kRowsPerBlock,
                  MoePrefillGridY(pairs));
  if (rows && !panel) {
    const dim3 whole(kMoeExpertHidden / kRowsBlock, grid.y);
    MoeRowsKernel<true><<<whole, kRowsBlock, 0, stream>>>(
        static_cast<const std::uint8_t*>(up_exps), work.qz, work.qh, work.tiles,
        work.off, work.counts);
    return Launched(hipGetLastError());
  }
  if (panel) {
    hipLaunchKernelGGL((MoeGroupGemmKernel<128, 128, 2, 1, true, true>), grid,
                       dim3(kThreads), 0, stream,
                       static_cast<const std::uint8_t*>(up_exps), work.qz,
                       work.qh, nullptr, work.tiles, work.off, work.counts,
                       kMoeLatent, kMoeExpertHidden, kMoeUpExpertBytes);
  } else {
    hipLaunchKernelGGL((MoeGroupGemmKernel<128, 128, 2, 1, true, false>), grid,
                       dim3(kThreads), 0, stream,
                       static_cast<const std::uint8_t*>(up_exps), work.qz,
                       work.qh, nullptr, work.tiles, work.off, work.counts,
                       kMoeLatent, kMoeExpertHidden, kMoeUpExpertBytes);
  }
  return Launched(hipGetLastError());
}

bool MoePrefillExpertsDown(const void* down_exps, const MoePrefillWork& work,
                           std::uint32_t tokens, hipStream_t stream, bool panel,
                           bool rows) {
  if (down_exps == nullptr || work.qh == nullptr ||
      work.down_out == nullptr || work.tiles == nullptr ||
      work.off == nullptr || work.counts == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  const std::size_t pairs = static_cast<std::size_t>(tokens) * kMoeTopK;
  constexpr std::uint32_t kRowsPerBlock = kMoePrefillRowTile;
  const dim3 grid(kMoeLatent / kRowsPerBlock,
                  MoePrefillGridY(pairs));
  if (rows && !panel) {
    const dim3 whole(kMoeLatent / kRowsBlock, grid.y);
    MoeRowsKernel<false><<<whole, kRowsBlock, 0, stream>>>(
        static_cast<const std::uint8_t*>(down_exps), work.qh,
        reinterpret_cast<std::uint8_t*>(work.down_out), work.tiles, work.off,
        work.counts);
    return Launched(hipGetLastError());
  }
  static const bool packed = [] {
    const char* e = std::getenv("SUPERROC_NEMO_PACKED_ACT");
    return e && e[0] == '1' && !e[1];
  }();
  if (!panel && packed) {
    hipLaunchKernelGGL((MoeGroupGemmKernel<128, 128, 2, 1, false, false, true>), grid,
                       dim3(kThreads), 0, stream,
                       static_cast<const std::uint8_t*>(down_exps), work.qh,
                       nullptr, reinterpret_cast<std::uint8_t*>(work.down_out),
                       work.tiles, work.off, work.counts, kMoeExpertHidden,
                       kMoeLatent, kMoeDownExpertBytes);
  } else if (panel) {
    hipLaunchKernelGGL((MoeGroupGemmKernel<128, 128, 2, 1, false, true>), grid,
                       dim3(kThreads), 0, stream,
                       static_cast<const std::uint8_t*>(down_exps), work.qh,
                       nullptr, reinterpret_cast<std::uint8_t*>(work.down_out),
                       work.tiles, work.off, work.counts, kMoeExpertHidden,
                       kMoeLatent, kMoeDownExpertBytes);
  } else {
    hipLaunchKernelGGL((MoeGroupGemmKernel<128, 128, 2, 1, false, false>), grid,
                       dim3(kThreads), 0, stream,
                       static_cast<const std::uint8_t*>(down_exps), work.qh,
                       nullptr, reinterpret_cast<std::uint8_t*>(work.down_out),
                       work.tiles, work.off, work.counts, kMoeExpertHidden,
                       kMoeLatent, kMoeDownExpertBytes);
  }
  return Launched(hipGetLastError());
}

bool MoePrefillCombine(const MoePrefillWork& work, const float* routed_norm,
                       float* out, std::uint32_t tokens, float eps,
                       hipStream_t stream) {
  if (work.down_out == nullptr || work.weights == nullptr ||
      work.pos_of_pair == nullptr || routed_norm == nullptr ||
      out == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(MoeCombineKernel, dim3(tokens), dim3(kThreads), 0, stream,
                     reinterpret_cast<const std::uint8_t*>(work.down_out),
                     work.weights, work.pos_of_pair, routed_norm, out, eps);
  return Launched(hipGetLastError());
}

std::uint32_t MoePrefillSkipFrom(const char* text) {
  if (text == nullptr)
    return 4096;
  char* end = nullptr;
  const unsigned long from = std::strtoul(text, &end, 10);
  return end != text && *end == '\0' && from >= 512 && from <= 65536
             ? static_cast<std::uint32_t>(from)
             : 4096;
}

bool MoePrefill(const float* sc, const std::uint16_t* gate_f16,
                const float* bias, const float* z, const void* up_exps,
                const void* down_exps, const float* routed_norm, float* out,
                std::uint32_t tokens, float eps, void* work,
                std::size_t work_bytes, hipStream_t stream, bool panel,
                bool scored, float floor,
                const std::function<bool()>& between) {
  if (work == nullptr || work_bytes < MoePrefillWorkBytes(tokens)) {
    return false;
  }
  const MoePrefillWork w = MoePrefillMakeWork(work, tokens);
  if (!(scored ? MoePrefillTopk(sc, gate_f16, bias, w.logits, w.ids, w.weights,
                                tokens, stream, floor)
               : MoePrefillRouter(sc, gate_f16, bias, w.logits, w.ids,
                                  w.weights, tokens, stream, floor))) {
    return false;
  }
  static const unsigned mass = [] {
    const char* v = std::getenv("SUPERROC_NEMO_PREFILL_MASS");
    return v && v[0] >= '1' && v[0] <= '8' && !v[1] ?
        static_cast<unsigned>(v[0] - '0') : 0u;
  }();
  // Counted as fully routed rows: the bound below leaves a row at least half of
  // its routes.
  std::uint32_t routed = tokens;
  // Passes of fewer rows route in full; a recipe may set another bound.
  static const std::uint32_t mass_from =
      MoePrefillSkipFrom(std::getenv("SUPERROC_NEMO_PREFILL_MASS_FROM"));
  // Keep the last 256 tokens of every large prefill call fully routed.
  if (mass && tokens >= mass_from) {
    routed = tokens / 2;
    constexpr unsigned waves = kThreads / kLanes;
    const unsigned eligible = tokens - 256;
    hipLaunchKernelGGL(MoeBoundMassKernel, dim3((eligible + waves - 1) / waves),
                       dim3(kThreads), 0, stream, w.ids, w.weights,
                       eligible, static_cast<float>(mass) * 0.05f);
    if (!Launched(hipGetLastError())) return false;
  }
  if (!MoePrefillSort(w.ids, tokens, w, stream)) {
    return false;
  }
  if (!MoePrefillQuant(z, w, tokens, stream)) {
    return false;
  }
  if (!MoePrefillExpertsUp(up_exps, w, tokens, stream, panel,
                           !panel && routed >= kRowsUpFrom)) {
    return false;
  }
  if (between && !between()) {
    return false;
  }
  if (!MoePrefillExpertsDown(down_exps, w, tokens, stream, panel,
                             !panel && routed >= kRowsDownFrom)) {
    return false;
  }
  return MoePrefillCombine(w, routed_norm, out, tokens, eps, stream);
}

}  // namespace superroc::models::nemochonk::rocm
