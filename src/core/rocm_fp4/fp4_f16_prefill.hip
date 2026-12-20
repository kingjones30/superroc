#include "src/core/rocm_fp4/q4_down91.hpp"
#include "src/core/rocm_fp4/q4_ssm86.hpp"
#include "src/core/rocm_fp4/q4_ssm78.hpp"
// The Flash-Next
// FP4->F16 prefill kernels, promoted byte-exact from
// src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp at 1194fea
// (Fp4Int8GemmKernel, Fp4DenseF16GEMMKernel, Fp4SplitF16GemmKernel,
// Fp4SsmF16GemmKernel + the four launchers). Namespaces and code are
// unchanged, so kernel symbols and numerics are identical; the qwen
// family calls the same launchers for ROC FP4 prefill. Compile flags
// must match kernels.hip.cpp (-ffast-math -fno-finite-math-only; set in
// src/models/qwen/CMakeLists.txt next to this file's registration).
#include <cstdlib>
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

// Launch counting (LFN_DECODE_PROFILE) shared with kernels.hip.cpp.
#include "src/core/rocm_fp4/grid_tile.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/lfn_launch.hpp"

// These kernels exchange data between waves through LDS only. Global inputs are read-only and
// output stores follow the final exchange, so a barrier needs no global read cache invalidate,
// which would also drop the L0 lines of every other group on the compute unit.
__device__ __forceinline__ __attribute__((convergent)) void LfnLdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}
#define __syncthreads LfnLdsBarrier


#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(kernelName, numBlocks, numThreads, memPerBlock, streamId, ...) \
  do {                                                                                    \
    ::superroc::models::qwen38_flash_next::rocm::LfnNoteLaunch();                             \
    kernelName<<<(numBlocks), (numThreads), (memPerBlock), (streamId)>>>(__VA_ARGS__);   \
  } while (0)

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

// ---- copied deps: these stay in kernels.hip.cpp too. They are
// TU-local (anonymous namespace) one-paragraph helpers the moved kernels
// need; copying keeps the Flash-Next TU untouched. ----
constexpr unsigned kThreads = 256;

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}

/// The W8A8 GEMM's activation tiles: 16 tokens x one 32-wide K block,
/// codes in fragment order (two 256-byte halves of 16 tokens x 16 codes)
/// followed by the sixteen per-token scales.
constexpr std::size_t kQ8ActTileTokens = 16;
constexpr std::size_t kQ8ActTileBytes = 576;
constexpr std::size_t kQ8ActScaleOffset = 512;

// F16 WMMA fragments (wave32): sixteen halves per lane, eight F32
// accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float result = SiluF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}
constexpr unsigned kSsmProjectionTileTokens = 32;
constexpr std::uint32_t kSsmConvTaps = 4;

// The fused projection leaves each 32-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y * kSsmProjectionTileTokens + blockIdx.z;
  if (c >= channels || t >= n_tokens) {
    return;
  }
  const float4 taps = *reinterpret_cast<const float4*>(w + c * 4);
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int src = static_cast<int>(t) - 3 + j;
    v[j] = src < 0 ? history[static_cast<std::size_t>(src + 3) * channels + c]
                   : qkv[static_cast<std::size_t>(src) * stride + c];
  }
  out[static_cast<std::size_t>(t) * channels + c] =
      SsmConv4Value(taps, v[0], v[1], v[2], v[3]);
}

inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}


/// W8A8 WMMA GEMM over FP4 FAST weights: the same block/
/// grid plan, LDS layout, activation side and epilogue as
/// W8A8BlockedWmmaGEMMKernel, with the weight fetch swapped. One 17-byte
/// block decodes to 32 int8 codes (exact: |code| <= 10) plus the ue4m3
/// block scale as the per-block float scale, so the int8 math matches the
/// F32 oracle up to the activation quantization, exactly like the Q8_0
/// route. FAST only: one dw per block cannot express type 100's two
/// scales (the launcher enforces it). y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, bool kFast,
         bool kHcDown = false>
__launch_bounds__(256) __global__ void Fp4Int8GemmKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k,
    std::uint32_t order = 0) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  static_assert(kFast, "one dw per block cannot express type 100");
  constexpr std::size_t kBlockBytes = 17;  // FAST blocks only (see above)
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const std::size_t r_block = static_cast<std::size_t>(row_tile) * BM;
  const std::size_t t_block = static_cast<std::size_t>(tok_tile) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  // Results stay raw until the commit: arithmetic on a load result here would
  // make the stage wait for every outstanding load before its matrix work.
  constexpr int kPrefetch = (BM * BK) / 256;
  std::uint32_t r_packed[kPrefetch][4];
  std::uint32_t r_scale[kPrefetch];
  bool r_live[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  float r_dx_live[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const std::uint8_t* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_bytes + (static_cast<std::size_t>(r_clamped) * num_blocks *
                          kBlockBytes);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      // One 17-byte FAST block -> 32 int8 codes + the float block scale.
      // Dead units read the last block with scale byte 0x00 = +0.
      const bool live = row_live[p] > 0.5F && kb < num_kb;
      const std::uint8_t* blk =
          w_row[p] + static_cast<std::size_t>(kb_clamped) * kBlockBytes;
      __builtin_memcpy(r_packed[p], blk, 16);
      // The scale byte is the top of a word that overlaps the codes.
      __builtin_memcpy(&r_scale[p], blk + 13, 4);
      r_live[p] = live;
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = reinterpret_cast<const float*>(
            tile + kQ8ActScaleOffset)[lane_id & 15];
        r_dx_live[i] = (kb < num_kb) ? 1.0F : 0.0F;
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      std::uint32_t q0[4];
      std::uint32_t q1[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        fp4_f16::Fp4NibblesToInt8(r_packed[p][j], q0[j]);
        fp4_f16::Fp4NibblesToInt8(r_packed[p][j] >> 4, q1[j]);
      }
      int32x4_t v0;
      int32x4_t v1;
      __builtin_memcpy(&v0, q0, 16);
      __builtin_memcpy(&v1, q1, 16);
      s_a[kk][rs][rl] = v0;
      s_a[kk][rs][16 + rl] = v1;
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] =
          fp4_f16::Fp4ScaleByteToFloat(
              r_live[p] ? static_cast<std::uint8_t>(r_scale[p] >> 24) : 0);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx_live[i] * r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

#include "src/core/rocm_fp4/q4_down91.inc"

}  // namespace

// Dense/split/SSM kernels at plain rocm:: scope, exactly as in base
// (base kernels.hip.cpp:30-4731 is the only anonymous block; the int8
// kernel at :3715 is inside it, dense/split/SSM/boundary are outside).
// This keeps every moved kernel symbol byte-identical (symdiff-clean).
/// Dense F16 WMMA GEMM over ROCmFP4 weights: the same block/grid plan,
/// LDS layout, swizzle, K16 product order and epilogue as DenseF16GEMMKernel,
/// with the weight fetch/decode swapped. One 32-element block is 16 code
/// bytes plus 1 (kFast, type 101) or 2 (type 100) ue4m3 scale bytes; rows are
/// 17/18 bytes per block, so block loads are memcpy (byte-granular safe on
/// unaligned type-101 rows). Fp4DecodeBlock decodes to F16 exactly as the
/// weights are committed to LDS; activations are F16 rows, accumulation F32,
/// launched on the caller's stream. Plain GEMM only: no HcMix/SsmConv/
/// attention fusions and no row groups (every FP4 mixer/attention projection
/// calls the plain Dense leg). y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, bool kFast>
__launch_bounds__(256) __global__ void Fp4DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    std::uint32_t order = 0) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * (BM + BN) * 4;
  static_assert(kLdsChunks * 16 >= 8 * 512 * 4, "epilogue transposes 16 KB");
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + (BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  constexpr std::size_t kBlockBytes = kFast ? 17 : 18;
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  // Launch order (GridTile), same as DenseF16GEMMKernel: every dot product
  // keeps its K order, so this is numerics-neutral.
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const int r_block = static_cast<int>(row_tile) * BM;
  const int t_block = static_cast<int>(tok_tile) * BN;

  // Weight fetch unit p of a thread: row (p * 256 + tid) / BK, K block
  // (p * 256 + tid) % BK of the stage; rows past m read the last row with
  // a zero scale (scale byte 0x00 decodes to +0, and code 8's -0 times +0
  // plus +0 is +0, so dead units contribute exact zeros).
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? r : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) * kBlockBytes;
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = t_block + (idx / BK);
    b_ptr[p] = idx < kBUnits && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) * k)
                   : nullptr;
  }
  std::uint32_t a_packed[kAPer][4];
  std::uint8_t a_s0[kAPer];
  std::uint8_t a_s1[kAPer];
  uint4 b_data[kBPer][4];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const bool live = a_live[p] && kb < num_kb;
      const std::uint8_t* blk =
          a_ptr[p] +
          (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * kBlockBytes);
      __builtin_memcpy(a_packed[p], blk, 16);
      a_s0[p] = live ? blk[16] : 0;
      a_s1[p] = live ? (kFast ? blk[16] : blk[17]) : 0;
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      __half2 h[16];
      fp4_f16::Fp4DecodeBlock(a_packed[p], a_s0[p], a_s1[p], h);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint4 v;
        __builtin_memcpy(&v, &h[4 * c], 16);
        s_a[kk][row][swizzle(row, c)] = v;
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = b_data[p][c];
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    // Keeps the next stage's loads ahead of the matrix work: scheduled
    // freely, the compiler sinks them below it and the commit waits on
    // the full memory latency.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_a[kb][row][swizzle(row, q)];
        }
        __builtin_memcpy(&a_lo[i], &c[0], 32);
        __builtin_memcpy(&a_hi[i], &c[2], 32);
      }
      // SPL: fence the a-load / b-load / WMMA phases so the scheduler
      // cannot overlap their LDS-read temporaries and fragment pairs
      // across the unrolled j copies (that overlap spilled 12-13 VGPRs
      // to scratch at 256 VGPR). Scheduling only: the operations and
      // their order per output element are unchanged.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_b[kb][t][swizzle(t, q)];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        __builtin_memcpy(&b_hi, &c[2], 32);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  constexpr unsigned kOutputTokens = 16;
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row], with 32 output rows per token.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          static_cast<std::size_t>(t_block) +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
        auto* dst = reinterpret_cast<float4*>(
            y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          dst[q] = src[q];
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            y[(tok * m) + r] =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Split-output FP4 GEMM: the same tile, fetch and
/// transpose as Fp4DenseF16GEMMKernel, but rows [h*512, h*512+256) store to
/// `q` and rows [h*512+256, h*512+512) to `gate` (UnpackQGateKernel's
/// per-head interleave), so the separate unpack disappears. 16-row halves
/// never straddle the 256-row boundary (r0+row_l is 16-aligned), so each
/// half stores coalesced through one pointer + offset. q/gate are
/// [batch][m/2]. (8,1) tile only.
// Split-output addressing for Fp4SplitF16GemmKernel (device only).
__device__ __forceinline__ float* Fp4SplitOut(float* q, float* gate,
                                             std::size_t tok, std::size_t r,
                                             std::size_t width) {
  const std::size_t h = r / 512;
  const std::size_t j = r % 512;
  const std::size_t off =
      tok * width + h * 256 + (j < 256 ? j : j - 256);
  return (j < 256 ? q : gate) + off;
}

// kPlain stores one [batch][m] matrix through `q`. Default false keeps the
// split q|gate store of every existing instantiation.
template<int BM, int BN, int BK, int WM, int WN, bool kFast, bool kPlain = false>
__launch_bounds__(256) __global__ void Fp4SplitF16GemmKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ q, float* __restrict__ gate, std::size_t batch,
    std::size_t m, std::size_t k, std::uint32_t order = 0) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * (BM + BN) * 4;
  static_assert(kLdsChunks * 16 >= 8 * 512 * 4, "epilogue transposes 16 KB");
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + (BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  constexpr std::size_t kBlockBytes = kFast ? 17 : 18;
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const int r_block = static_cast<int>(row_tile) * BM;
  const int t_block = static_cast<int>(tok_tile) * BN;

  // Weight fetch unit p of a thread: row (p * 256 + tid) / BK, K block
  // (p * 256 + tid) % BK of the stage; rows past m read the last row with
  // a zero scale (scale byte 0x00 decodes to +0, and code 8's -0 times +0
  // plus +0 is +0, so dead units contribute exact zeros).
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? r : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) * kBlockBytes;
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = t_block + (idx / BK);
    b_ptr[p] = idx < kBUnits && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) * k)
                   : nullptr;
  }
  std::uint32_t a_packed[kAPer][4];
  std::uint8_t a_s0[kAPer];
  std::uint8_t a_s1[kAPer];
  uint4 b_data[kBPer][4];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const bool live = a_live[p] && kb < num_kb;
      const std::uint8_t* blk =
          a_ptr[p] +
          (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * kBlockBytes);
      __builtin_memcpy(a_packed[p], blk, 16);
      a_s0[p] = live ? blk[16] : 0;
      a_s1[p] = live ? (kFast ? blk[16] : blk[17]) : 0;
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      __half2 h[16];
      fp4_f16::Fp4DecodeBlock(a_packed[p], a_s0[p], a_s1[p], h);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint4 v;
        __builtin_memcpy(&v, &h[4 * c], 16);
        s_a[kk][row][swizzle(row, c)] = v;
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = b_data[p][c];
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    // Keeps the next stage's loads ahead of the matrix work: scheduled
    // freely, the compiler sinks them below it and the commit waits on
    // the full memory latency.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_a[kb][row][swizzle(row, q)];
        }
        __builtin_memcpy(&a_lo[i], &c[0], 32);
        __builtin_memcpy(&a_hi[i], &c[2], 32);
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_b[kb][t][swizzle(t, q)];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  constexpr unsigned kOutputTokens = 16;
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row], with 32 output rows per token.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          static_cast<std::size_t>(t_block) +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      if constexpr (kPlain) {
        (void)gate;
        const auto* src = reinterpret_cast<const float4*>(
            tile_scratch + (tok_l * kOutputStride) + row_l);
        if (tok < batch && r0 + 32 <= m) {
          auto* f0 = reinterpret_cast<float4*>(
              q + tok * m + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            f0[v] = src[v];
          }
        } else if (tok < batch) {
          for (int v = 0; v < 16; ++v) {
            const std::size_t r = r0 + static_cast<std::size_t>(row_l + v);
            if (r >= m) {
              continue;
            }
            q[tok * m + r] =
                tile_scratch[(tok_l * kOutputStride) + row_l + v];
          }
        }
        __builtin_amdgcn_wave_barrier();
      } else {
      const std::size_t width = m / 2;
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        // Each lane stores its 16-row half (the pair covers 32 rows); a
        // 16-row half never straddles the 256-row q|gate boundary (ro is
        // 16-aligned), so one pointer + offset stays coalesced and all
        // offsets are multiples of 16 (float4-aligned).
        const std::size_t ro = r0 + row_l;
        auto* f0 = reinterpret_cast<float4*>(
            Fp4SplitOut(q, gate, tok, ro, width));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          f0[v] = src[v];
        }
      } else if (tok < batch) {
        for (int v = 0; v < 16; ++v) {
          const std::size_t r = r0 + row_l + v;
          if (r >= m) {
            continue;
          }
          const float value =
              tile_scratch[(tok_l * kOutputStride) + row_l + v];
          *Fp4SplitOut(q, gate, tok, r, width) = value;
        }
      }
      __builtin_amdgcn_wave_barrier();
      }
    }
  }
}

/// Register-weight dense FP4 F16 GEMM: the <256,128,2,8,1> tile of
/// Fp4SplitF16GemmKernel with the weight side held in registers like the
/// SSM kernel's register mode (each lane decodes its own two rows at its
/// parity K block; the peer half supplies the other K block through
/// permlanex16). Activations still stage through LDS. Same K16 product
/// order and plain [batch][m] store as Fp4DenseF16GEMMKernel, so results
/// are bit-identical to the LDS-staged kernel.
template<bool kFast, bool kSwiGLU = false>
__launch_bounds__(256) __global__ void Fp4RegWF16GemmKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    std::uint32_t order = 0, const float* __restrict__ gate_in = nullptr,
    __half* __restrict__ y16 = nullptr) {
  constexpr int BM = 256;
  constexpr int BN = 128;
  constexpr int BK = 2;
  constexpr int kWaveRowTiles = 2;
  constexpr int kWaveTokTiles = 8;
  constexpr int kBUnits = BN * BK;
  constexpr int kBPer = (kBUnits + 255) / 256;
  constexpr int kLdsChunks = BK * BN * 4;
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds);
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  constexpr std::size_t kBlockBytes = kFast ? 17 : 18;
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const int r_block = static_cast<int>(row_tile) * BM;
  const int t_block = static_cast<int>(tok_tile) * BN;

  const int owned_k = (sub_lane & 1) ^ half_id;
  const auto owned_row = [=](int p) { return wave_id * 32 + p * 16 + sub_lane; };
  const std::uint8_t* a_ptr[2];
  bool a_live[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r = r_block + owned_row(p);
    a_live[p] = r < m_i;
    a_ptr[p] = w_bytes + static_cast<std::size_t>(a_live[p] ? r : (m_i - 1)) *
                             static_cast<std::size_t>(num_kb) * kBlockBytes;
  }
  static_assert(kBPer == 1, "register tile stages one activation unit");
  const int b_tok = t_block + (tid / BK);
  const __half* b_ptr = b_tok < static_cast<int>(batch)
                            ? x + (static_cast<std::size_t>(b_tok) * k)
                            : nullptr;
  std::uint32_t a_packed[2][4];
  std::uint8_t a_s0[2];
  std::uint8_t a_s1[2];
  // Scalar staging values, not an indexed array: some compilers keep
  // array-typed staging in scratch under the newer toolchain.
  uint4 b_data0, b_data1, b_data2, b_data3;
  // Decoded rows as vector registers: some compilers put array-typed
  // staging in scratch where vector values stay in registers.
  using v8u = __attribute__((__vector_size__(8 * sizeof(std::uint32_t))))
  std::uint32_t;
  v8u owned_lo[2];
  v8u owned_hi[2];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int kb = kb0 + owned_k;
      const bool live = a_live[p] && kb < num_kb;
      const std::uint8_t* blk =
          a_ptr[p] +
          (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * kBlockBytes);
      __builtin_memcpy(a_packed[p], blk, 16);
      a_s0[p] = live ? blk[16] : 0;
      a_s1[p] = live ? (kFast ? blk[16] : blk[17]) : 0;
    }
    {
      const int kb = kb0 + (tid % BK);
      if (b_ptr != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr + (kb * 32));
        b_data0 = src[0];
        b_data1 = src[1];
        b_data2 = src[2];
        b_data3 = src[3];
      } else {
        b_data0 = make_uint4(0u, 0u, 0u, 0u);
        b_data1 = make_uint4(0u, 0u, 0u, 0u);
        b_data2 = make_uint4(0u, 0u, 0u, 0u);
        b_data3 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      __half2 h[16];
      fp4_f16::Fp4DecodeBlock(a_packed[p], a_s0[p], a_s1[p], h);
      __builtin_memcpy(&owned_lo[p], &h[0], 32);
      __builtin_memcpy(&owned_hi[p], &h[8], 32);
    }
    {
      const int t = tid / BK;
      const int kk = tid % BK;
      s_b[kk][t][swizzle(t, 0)] = b_data0;
      s_b[kk][t][swizzle(t, 1)] = b_data1;
      s_b[kk][t][swizzle(t, 2)] = b_data2;
      s_b[kk][t][swizzle(t, 3)] = b_data3;
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        if (kb == 0) {
          __builtin_memcpy(&a_lo[i], &owned_lo[i], 32);
          __builtin_memcpy(&a_hi[i], &owned_hi[i], 32);
        } else {
          v8u peer_lo;
          v8u peer_hi;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            const unsigned vl = owned_lo[i][q];
            const unsigned vh = owned_hi[i][q];
            peer_lo[q] = __builtin_amdgcn_permlanex16(
                vl, vl, 0x76543210u, 0xfedcba98u, false, false);
            peer_hi[q] = __builtin_amdgcn_permlanex16(
                vh, vh, 0x76543210u, 0xfedcba98u, false, false);
          }
          __builtin_memcpy(&a_lo[i], &peer_lo, 32);
          __builtin_memcpy(&a_hi[i], &peer_hi, 32);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (j * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_b[kb][t][swizzle(t, q)];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        __builtin_memcpy(&b_hi, &c[2], 32);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }

  constexpr unsigned kOutputStride = 36;
  constexpr unsigned kOutputTokens = 16;
  const bool m4 = (m % 4) == 0;
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((wave_id * kWaveRowTiles + i) * 16);
      const std::size_t t0 =
          static_cast<std::size_t>(t_block) + static_cast<std::size_t>(j * 16);
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if constexpr (kSwiGLU) {
        if (tok < batch) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l);
          __half hv[16];
#pragma unroll
          for (int q = 0; q < 16; ++q) {
            const std::size_t rr = r + static_cast<std::size_t>(q);
            const float u =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            const float g = rr < m ? gate_in[(tok * m) + rr] : 0.0F;
            const float sig = 1.0F / (1.0F + expf(-g));
            float val = (g * sig) * u;
            asm volatile("" : "+v"(val));
            hv[q] = __float2half_rn(val);
          }
          if (r + 16 <= m && ((tok * m + r) % 8 == 0)) {
            auto* dst = reinterpret_cast<uint4*>(y16 + (tok * m) + r);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              uint4 packed;
              __builtin_memcpy(&packed, &hv[8 * q], 16);
              dst[q] = packed;
            }
          } else {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
              if (r + static_cast<std::size_t>(q) < m) {
                y16[(tok * m) + r + static_cast<std::size_t>(q)] = hv[q];
              }
            }
          }
        }
      } else if (tok < batch && r0 + 32 <= m && m4) {
        auto* dst = reinterpret_cast<float4*>(
            y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          dst[q] = src[q];
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            y[(tok * m) + r] =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Fused SSM projection over split FP4 weights: rows [0,kSplitT) read
/// the qkv tensor, rows [kSplitT,m) the gate tensor — one activation
/// pass, like the stacked Q8_0 ssm_in — with the SsmConv epilogue copied
/// from DenseF16GEMMKernel, so the separate SsmConv4Kernel disappears.
/// Same block/grid plan, LDS layout, swizzle, K16 product order as
/// Fp4DenseF16GEMMKernel. y is [batch][m] (raw), conv_out is
/// [batch][kChannelsT]. kFastQkv/kFastGate: 17-byte (101) vs 18-byte
/// (100) blocks. The 128x128 trial uses a 4x2 wave grid at hidden width 2048.
template<int BM, int BN, int BK, int WM, int WN, bool kFastQkv,
         bool kFastGate, int kSplitT = 10240,
         int kChannelsT = 10240, bool kCompact = false, bool kReg43 = false,
         bool kPlane78 = false, bool kView86 = false, unsigned kPipe94 = 0,
         bool kRegWide = false>
__launch_bounds__(256) __global__ void Fp4SsmF16GemmKernel(
    const void* __restrict__ w0, const void* __restrict__ w1,
    const __half* __restrict__ x, float* __restrict__ y, std::size_t batch,
    std::size_t m, std::size_t k, const float* __restrict__ conv_w,
    float* __restrict__ conv_out, std::uint32_t checkpoint_tokens = 0,
    std::uint32_t checkpoint2_tokens = 0, std::uint32_t order = 0) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  // With one token wave every weight row belongs to exactly one wave.
  // The register path only needs the activation plane during projection.
  static_assert(!kReg43 || (BM == 256 && WM == 8 && WN == 1 && BN == 128 &&
                            BK == 2 && !kFastQkv && !kFastGate &&
                            kSplitT == 8192 && kChannelsT == 8192));
  // Same register-held weight tiles as kReg43, for the 16384-by-2560
  // projection (split and channels 10240). The K trip count is constant
  // so the peer exchange stays the one already used at width 2048.
  static_assert(!kRegWide || (BM == 256 && WM == 8 && WN == 1 && BN == 128 &&
                              BK == 2 && !kCompact && !kPlane78 && !kView86 &&
                              kPipe94 == 0 && !kReg43 && kSplitT == 10240 &&
                              kChannelsT == 10240));
  constexpr bool kReg = kReg43 || kRegWide;
  static_assert(!kPipe94 || kView86);
  constexpr bool ping94 = (kPipe94 & 1) != 0;
  constexpr bool both94 = (kPipe94 & 2) != 0;
  constexpr int kWeightChunks = kReg ? 0 : BK * BM * 4;
  constexpr int kLdsChunks = kWeightChunks + BK * BN * 4 * (ping94 ? 2 : 1);
  static_assert(kLdsChunks * 16 >= 8 * 512 * 4, "epilogue transposes 16 KB");
  constexpr int kTransposeChunks = 8 * kSsmProjectionTileTokens * (kCompact ? 32 : 36) * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + kWeightChunks);
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  static_assert(BN == 128 && BK == 2 &&
                ((BM == 256 && WM == 8 && WN == 1) ||
                 (BM == 128 && WM == 4 && WN == 2 &&
                  kSplitT == 8192 && kChannelsT == 8192)),
                "invalid SSM staging geometry");
  constexpr std::size_t kSplit = static_cast<std::size_t>(kSplitT);
  constexpr std::size_t kTszQkv = kFastQkv ? 17 : 18;
  constexpr std::size_t kTszGate = kFastGate ? 17 : 18;
  if constexpr (kReg43) {
    k = 2048;
    m = 12288;
  } else if constexpr (kRegWide) {
    k = 2560;
    m = 16384;
  }
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w0_bytes = static_cast<const std::uint8_t*>(w0);
  const auto* w1_bytes = static_cast<const std::uint8_t*>(w1);

  // Native 256x128 REG43 tiles have exactly 512 A blocks and 256 B
  // blocks. All threads participate. Keeping unreachable partial-row
  // branches in the expanded path duplicated the 32 live half2 values.
  const int tid = kView86 ? static_cast<int>(threadIdx.x & 255u)
                          : static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const int r_block = static_cast<int>(row_tile) * BM;
  const int t_block = static_cast<int>(tok_tile) * BN;

  // Like the register path of RoutedF16GEMMKernel, on gfx1151 the
  // consuming half of a WMMA A row is its parity. Fetch K32 block 0
  // there and block 1 in its peer. Each wave covers two 16-row groups.
  const int owned_k = (sub_lane & 1) ^ half_id;
  const auto owned_row = [=](int p) { return wave_id * 32 + p * 16 + sub_lane; };

  // Default weight fetch unit p: row (p * 256 + tid) / BK, K block
  // (p * 256 + tid) % BK of the stage; rows past m read the last row with
  // a zero scale (scale byte 0x00 decodes to +0, and code 8's -0 times +0
  // plus +0 is +0, so dead units contribute exact zeros).
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
  bool a_qkv[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (kReg ? owned_row(p) : idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    const int rc = a_live[p] ? r : (m_i - 1);
    a_qkv[p] = static_cast<std::size_t>(rc) < kSplit;
    const std::size_t ro = a_qkv[p] ? static_cast<std::size_t>(rc)
                                    : static_cast<std::size_t>(rc) - kSplit;
    a_ptr[p] = (a_qkv[p] ? w0_bytes : w1_bytes) + ro *
                   static_cast<std::size_t>(num_kb) *
                   (a_qkv[p] ? kTszQkv : kTszGate);
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = t_block + (idx / BK);
    b_ptr[p] = idx < kBUnits && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) * k)
                   : nullptr;
  }
  std::uint32_t a_packed[kAPer][4];
  std::uint8_t a_s0[kAPer];
  std::uint8_t a_s1[kAPer];
  uint4 b_data[kBPer][4];

  uint4 next86[kView86 ? (both94 ? 8 : 4) : 1];
  const auto fetch_stage = [&](int kb0) {
    static_assert(!kPlane78 || (kReg43 && !kCompact));
    static_assert(!kView86 || (kReg43 && !kPlane78 && kAPer == 2));
    if constexpr (kView86) {
      // PF94 can prefetch both row tiles. SSM86 defers the high row
      // until commit to reduce live register count.
      const auto* stage = reinterpret_cast<const uint4*>(w0_bytes +
          (row_tile * 32 + kb0 / 2) * ::superroc::core::ssm86::kStage);
#pragma unroll
      for (int c = 0; c < (both94 ? 8 : 4); ++c)
        next86[c] = stage[c * 256 + tid];
    } else if constexpr (kPlane78) {
      const auto* stage = w0_bytes +
          (row_tile * 32 + kb0 / 2) * ::superroc::core::ssm78::kStage;
      const auto* codes = reinterpret_cast<const uint4*>(stage);
      const unsigned scales = reinterpret_cast<const unsigned*>(stage + 8192)[tid];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint4 raw = codes[256 * p + tid];
        __builtin_memcpy(a_packed[p], &raw, 16);
        a_s0[p] = static_cast<std::uint8_t>(scales >> (16 * p));
        a_s1[p] = static_cast<std::uint8_t>(scales >> (16 * p + 8));
      }
    } else {
#pragma unroll
      for (int p = 0; p < kAPer; ++p) {
        const int kb = kb0 + (kReg ? owned_k : ((p * 256) + tid) % BK);
        const bool live = a_live[p] && kb < num_kb;
        const std::size_t tsz = a_qkv[p] ? kTszQkv : kTszGate;
        const std::uint8_t* blk =
            a_ptr[p] + (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * tsz);
        __builtin_memcpy(a_packed[p], blk, 16);
        a_s0[p] = live ? blk[16] : 0;
        const int s1off = (a_qkv[p] ? kFastQkv : kFastGate) ? 16 : 17;
        a_s1[p] = live ? blk[s1off] : 0;
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };

  // Every half2 travels as its exact 32-bit payload. Preserve it across
  // the next global prefetch and the first two K16 matrix operations.
  std::uint32_t owned[kReg ? kAPer : 1][16];
  const auto commit_stage = [&](int stage_k) {
    if constexpr (kView86) {
      static_assert(kAPer == 2 && kBPer == 1 && BM == 256 && BN == 128);
      const auto* stage = reinterpret_cast<const uint4*>(w0_bytes +
          (row_tile * 32 + stage_k / 2) * ::superroc::core::ssm86::kStage);
      __builtin_memcpy(owned[0], next86, sizeof(owned[0]));
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 high = both94 ? next86[4 + c] : stage[(4 + c) * 256 + tid];
        __builtin_memcpy(owned[1] + 4 * c, &high, sizeof(high));
      }
    } else {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      __half2 h[16];
      fp4_f16::Fp4DecodeBlock(a_packed[p], a_s0[p], a_s1[p], h);
      if constexpr (kReg) {
        __builtin_memcpy(owned[p], h, sizeof(h));
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v;
          __builtin_memcpy(&v, &h[4 * c], 16);
          s_a[kk][row][swizzle(row, c)] = v;
        }
      }
    }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (!kView86 && idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk + (ping94 ? (stage_k & BK) : 0)][t][swizzle(t, c)] = b_data[p][c];
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage(kb0);
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    // Keeps the next stage's loads ahead of the matrix work: scheduled
    // freely, the compiler sinks them below it and the commit waits on
    // the full memory latency.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        if constexpr (kReg) {
          if (kb == 0) {
            __builtin_memcpy(&a_lo[i], owned[i], 32);
            __builtin_memcpy(&a_hi[i], owned[i] + 8, 32);
          } else {
            std::uint32_t peer[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) {
              const unsigned v = owned[i][q];
              peer[q] = __builtin_amdgcn_permlanex16(
                  v, v, 0x76543210u, 0xfedcba98u, false, false);
            }
            __builtin_memcpy(&a_lo[i], peer, 32);
            __builtin_memcpy(&a_hi[i], peer + 8, 32);
          }
        } else {
          const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            c[q] = s_a[kb][row][swizzle(row, q)];
          }
          __builtin_memcpy(&a_lo[i], &c[0], 32);
          __builtin_memcpy(&a_hi[i], &c[2], 32);
        }
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_b[kb + (ping94 ? (kb0 & BK) : 0)][t][swizzle(t, q)];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
      }
    }
    // The next stage writes the other 16 KiB bank. Its post-commit
    // barrier retires every reader before this bank is reused.
    if constexpr (!ping94) __syncthreads();
  }
  // Both banks alias the output transpose.
  if constexpr (ping94) __syncthreads();

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  // Replace padding with an XOR of the four-float column group.
  // Keep vector alignment and the exact convolution neighborhood.
  constexpr unsigned kOutputStride = kCompact ? 32 : 36;
  const auto scratch = [](unsigned t, unsigned col) {
    if constexpr (kCompact)
      return t * 32U + (col ^ ((t & 7U) * 4U));
    return t * 36U + col;
  };
  constexpr unsigned kOutputTokens = kSsmProjectionTileTokens;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(kWaveTokTiles % kOutputGroups == 0);
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // scratch[token][row], with 32 output rows per token.
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const unsigned tile_t = sub_lane + group * 16;
          tile_scratch[scratch(tile_t, 2 * l + half_id)] = acc[i][j + group][l];
          tile_scratch[scratch(tile_t, 16 + 2 * l + half_id)] =
              acc[i + 1][j + group][l];
        }
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          static_cast<std::size_t>(t_block) +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
        const int tok_l = (lane_id >> 1) + group * 16;
        const int row_l = (lane_id & 1) * 16;
        const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
        constexpr std::uint32_t channels =
            static_cast<std::uint32_t>(kChannelsT);
        if (tok < batch) {
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const unsigned row = r0 + row_l + v * 4;
            if (row >= m)
              continue;
            const float4 current = *reinterpret_cast<const float4*>(
                tile_scratch + scratch(tok_l, row_l + v * 4));
            // Raw rows survive where a later reader needs them: tile edges
            // (the boundary convolution), the pass end (the next history)
            // and the three rows before each checkpoint (its history).
            if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                tok + 3 >= batch ||
                (tok < checkpoint_tokens && tok + 3 >= checkpoint_tokens) ||
                (tok < checkpoint2_tokens && tok + 3 >= checkpoint2_tokens)) {
              *reinterpret_cast<float4*>(y + tok * m + row) = current;
            }
            if (row < channels && tok_l >= 3) {
              const float4 x0 = *reinterpret_cast<const float4*>(
                  tile_scratch + scratch(tok_l - 3, row_l + v * 4));
              const float4 x1 = *reinterpret_cast<const float4*>(
                  tile_scratch + scratch(tok_l - 2, row_l + v * 4));
              const float4 x2 = *reinterpret_cast<const float4*>(
                  tile_scratch + scratch(tok_l - 1, row_l + v * 4));
              const float4 w0 =
                  *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
              const float4 w1 =
                  *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
              const float4 w2 =
                  *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
              const float4 w3 =
                  *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
              const float4 value{
                  SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                  SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                  SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                  SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
              *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                  value;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}


// Batches from here on take the fused and row-grouped F16 shapes. Only the
// launch order and the fusion change, so the text does not.
constexpr std::size_t kF16WideRows = 128;

bool Q4Down91(const void* packed, const void* x, void* y, std::uint32_t batch,
              bool hc, hipStream_t stream) {
  if (!packed || !x || !y || !batch || batch % 128 ||
      !(core::down91::Mode() & (hc ? 2u : 1u))) return false;
  static const unsigned ssm_order = core::down91::Order(false);
  static const unsigned hc_order = core::down91::Order(true);
  const auto* w = static_cast<const std::uint8_t*>(packed);
  const auto* act = static_cast<const std::uint8_t*>(x);
  if (hc) {
    static const int marker = std::fprintf(stderr, "Q4_DOWN91 active hc group=%u\n", hc_order);
    (void)marker;
    hipLaunchKernelGGL((Q4Down91Kernel<true>), dim3(batch / 128, 4), dim3(256),
                       0, stream, w, act, static_cast<__half*>(y), hc_order);
  } else {
    static const int marker = std::fprintf(stderr, "Q4_DOWN91 active ssm group=%u\n", ssm_order);
    (void)marker;
    // Only change the projection geometry on the explicitly selected path.
    static const unsigned split = [] {
      const char* s = std::getenv("SUPERROC_Q4_SSM115");
      const unsigned mode = s && (s[0]=='1' || s[0]=='2') && !s[1] ? unsigned(*s-'0') : 0u;
      if (mode) std::fprintf(stderr, "Q4_SSM115 mode=%u\n", mode);
      return mode;
    }();
    const auto launch = [&]<unsigned Mode>() {
      constexpr unsigned panel = Mode ? 64 : 128;
      hipLaunchKernelGGL((Q4Down91Kernel<false, Mode>), dim3(batch / panel, 16), dim3(256),
                         0, stream, w, act, static_cast<float*>(y), ssm_order);
    };
    if (split == 1) launch.template operator()<1>();
    else if (split == 2) launch.template operator()<2>();
    else launch.template operator()<0>();
  }
  return true;
}

bool Fp4Int8Gemm(const void* w, const void* x_tiled, float* out,
                 std::size_t batch, std::size_t m, std::size_t k, bool fast,
                 hipStream_t stream, std::uint32_t order) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0 || !fast) {
    return false;  // FAST (type 101) only: one scale per block
  }
  // Launch order: one token tile walks every row tile (GridTile).
  const std::uint32_t tg = order == kTokGroupDefault ? 1u : order;
  // The same tile plan as W8A8Gemm (the activation side is identical).
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((Fp4Int8GemmKernel<kNarrowBM, kBN, 4, 2, 4, true>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, batch,
                       m, k, tg);
  } else if (batch >= 96) {
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((Fp4Int8GemmKernel<kBM, kBN, 2, 4, 2, true>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k,
                       tg);
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((Fp4Int8GemmKernel<kBM, kBN, 4, 4, 2, true>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  }
  return true;
}

bool Fp4HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                      std::uint32_t n_tokens, hipStream_t stream,
                      std::uint32_t rows, std::uint32_t cols,
                      std::uint32_t order) {
  // Written and tested for 320 rows over K = 10240 and 256 rows over K = 8192,
  // the two mixer shapes (HcDownF16Gemm takes the same two).
  const bool known =
      (rows == 320 && cols == 10240) || (rows == 256 && cols == 8192);
  if (n_tokens < 96 || w == nullptr || x_tiled == nullptr || out == nullptr ||
      !known) {
    return false;
  }
  // The narrow tile plan of Fp4Int8Gemm (64-row tiles); the kernel covers a
  // partial last token tile itself. By default pairs of token tiles walk the
  // row tiles (GridTile; 4.00 -> 3.90 ms against the row-group order at
  // 16,384 rows and 320 x 10240).
  if (order == kTokGroupDefault)
    order = 2;
  hipLaunchKernelGGL((Fp4Int8GemmKernel<64, 128, 4, 2, 4, true, true>),
                     dim3((n_tokens + 127) / 128, rows / 64), dim3(kThreads),
                     0, stream, w, x_tiled, out,
                     static_cast<std::size_t>(n_tokens),
                     static_cast<std::size_t>(rows),
                     static_cast<std::size_t>(cols), order);
  return true;
}

template<int BM, int BN, int BK, int WM, int WN>
bool LaunchFp4DenseF16(const void* w, const __half* x, float* out,
                       std::size_t batch, std::size_t m, std::size_t k,
                       bool fast, hipStream_t stream, std::uint32_t order) {
  const dim3 grid(static_cast<unsigned int>((batch + BN - 1) / BN),
                  static_cast<unsigned int>((m + BM - 1) / BM));
  if (fast) {
    hipLaunchKernelGGL((Fp4DenseF16GEMMKernel<BM, BN, BK, WM, WN, true>), grid,
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       order);
  } else {
    hipLaunchKernelGGL((Fp4DenseF16GEMMKernel<BM, BN, BK, WM, WN, false>),
                       grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       order);
  }
  return true;
}

namespace {
// Inkling's wide dense shapes on the (2,8,1) FP4 tile. Read once;
// SUPERROC_FP4_DENSE_INKTILE=0 restores today's choice.
bool InkTileEnabledOnce() {
  static const bool kEnabled = [] {
    const char* e = std::getenv("SUPERROC_FP4_DENSE_INKTILE");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return kEnabled;
}
}  // namespace

namespace {
// Measured launch orders for the dense 6656-hidden shapes on the
// register tile (every order returns the same bits); 1 elsewhere. The
// output projection flips at 4096 rows: token-major below, row-major
// at and above.
std::uint32_t RegWOrder(std::size_t batch, std::size_t m, std::size_t k,
                        std::uint32_t order) {
  if (order != kTokGroupDefault) {
    return order;
  }
  if (m == 6656 && k == 4096) return batch >= 4096 ? 0x101u : 0u;
  if (m == 19968 && k == 6656) return 8u;
  if (m == 4096 && k == 6656) return 0x104u;
  if (m == 6656 && k == 19968) return 0u;
  return 1u;
}
}  // namespace

bool Fp4RegWF16Gemm(const void* w, const __half* x, float* out,
                    std::size_t batch, std::size_t m, std::size_t k, bool fast,
                    hipStream_t stream, std::uint32_t order) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  const std::uint32_t tg = RegWOrder(batch, m, k, order);
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>((m + 255) / 256));
  if (fast) {
    hipLaunchKernelGGL((Fp4RegWF16GemmKernel<true>), grid, dim3(kThreads), 0,
                       stream, w, x, out, batch, m, k, tg);
  } else {
    hipLaunchKernelGGL((Fp4RegWF16GemmKernel<false>), grid, dim3(kThreads), 0,
                       stream, w, x, out, batch, m, k, tg);
  }
  return true;
}

bool Fp4RegWUpSwiGLUGemm(const void* w, const __half* x, const float* gate,
                         __half* out, std::size_t batch, std::size_t m,
                         std::size_t k, bool fast, hipStream_t stream,
                         std::uint32_t order) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0 || gate == nullptr ||
      out == nullptr) {
    return false;
  }
  const std::uint32_t tg = RegWOrder(batch, m, k, order);
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>((m + 255) / 256));
  if (fast) {
    hipLaunchKernelGGL((Fp4RegWF16GemmKernel<true, true>), grid,
                       dim3(kThreads), 0, stream, w, x, nullptr, batch, m, k,
                       tg, gate, out);
  } else {
    hipLaunchKernelGGL((Fp4RegWF16GemmKernel<false, true>), grid,
                       dim3(kThreads), 0, stream, w, x, nullptr, batch, m, k,
                       tg, gate, out);
  }
  return true;
}

bool Fp4DenseF16GemmTile(int tile, const void* w, const __half* x, float* out,
                         std::size_t batch, std::size_t m, std::size_t k,
                         bool fast, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  switch (tile) {
    case 0:
      return LaunchFp4DenseF16<256, 128, 2, 8, 1>(w, x, out, batch, m, k, fast,
                                                  stream,
                                                  1u);
    case 1:
      return LaunchFp4DenseF16<256, 128, 1, 4, 2>(w, x, out, batch, m, k, fast,
                                                  stream,
                                                  1u);
    case 2:
      return LaunchFp4DenseF16<64, 128, 2, 2, 4>(w, x, out, batch, m, k, fast,
                                                 stream,
                                                 1u);
    case 3:
      return LaunchFp4DenseF16<128, 64, 4, 4, 2>(w, x, out, batch, m, k, fast,
                                                 stream,
                                                 1u);
    default:
      return false;
  }
}

bool Fp4DenseF16Gemm(const void* w, const __half* x, float* out,
                     std::size_t batch, std::size_t m, std::size_t k, bool fast,
                     hipStream_t stream, std::uint32_t order) {
  static const bool kNarrowWide = [] {
    const char* e = std::getenv("SUPERROC_Q4_NARROW_WIDE");
    if (e != nullptr && std::strcmp(e, "1") == 0) {
      std::fprintf(stderr,
                   "SUPERROC_Q4_NARROW_WIDE 1 (narrow FP4 prompt projections on the wide tile)\n");
      return true;
    }
    return false;
  }();
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  if (order == kTokGroupDefault) {
    // SUPERROC_F16_GEMM_ORDER replaces the launcher's own walk with an
    // explicit GridTile order (decimal or 0x hex; every order returns the
    // same bits). Unset = today's walk exactly. Read and printed once.
    static const std::uint32_t kEnvOrder = [] {
      const char* e = std::getenv("SUPERROC_F16_GEMM_ORDER");
      if (e == nullptr || *e == '\0')
        return kTokGroupDefault;
      const unsigned long v = std::strtoul(e, nullptr, 0);
      if (v >= kTokGroupUpward)
        std::printf("SUPERROC_F16_GEMM_ORDER order=0x%lX\n", v);
      else
        std::printf("SUPERROC_F16_GEMM_ORDER order=%lu\n", v);
      std::fflush(stdout);
      return static_cast<std::uint32_t>(v);
    }();
    order = kEnvOrder != kTokGroupDefault
                ? kEnvOrder
                : 1u;  // one token tile walks every row tile (GridTile)
  }
  // Inkling's wide dense shapes (q/gate m 3072 k 2304, output m 2304
  // k 3072) on the (2,8,1) FP4 tile. Narrow (m,k) conditions so no other
  // model's shape changes route. SUPERROC_FP4_DENSE_INKTILE=0 falls through
  // to today's choice below.
  if (InkTileEnabledOnce() && batch >= 96 &&
      ((m == 3072 && k == 2304) || (m == 2304 && k == 3072))) {
    return LaunchFp4DenseF16<256, 128, 2, 8, 1>(w, x, out, batch, m, k, fast,
                                                stream, order);
  }
  // The (8, 1) variant hides the
  // heavier FP4 decode best on every wide shape (6144x2560 1.45x on (4, 2)
  // vs 1.00-1.06x on (8, 1); 2560x2560 1.29x vs 0.99x), so it covers all
  // wide FP4 shapes from batch >= 96; the narrow tile covers m <= 1024
  // (640x2560 1.47x wide vs 1.13x narrow; narrow is also faster than Q8_0's
  // wide choice there). The shallow-K 10240x320 stays on (8, 1) as a
  // backstop (1.35-1.47x; the executor keeps it on the W8A8 route, which
  // wins). Plain row mapping throughout (no HcMix interleave: the FP4 mixer
  // calls the plain Dense leg).
  // The shared-expert down projection (2560 rows, K below 6144) keeps the
  // (4, 2) tile.
  if (batch >= kF16WideRows && m == 2560 && k != 6144) {
    return LaunchFp4DenseF16<256, 128, 1, 4, 2>(w, x, out, batch, m, k, fast,
                                                stream, order);
  }
  if (kNarrowWide && batch >= 1024 && m % 256 == 0 && m <= 1024) {
    struct Mk {
      std::size_t m;
      std::size_t k;
    };
    static Mk seen[8];
    static int nseen = 0;
    bool known = false;
    for (int i = 0; i < nseen; ++i) {
      if (seen[i].m == m && seen[i].k == k) {
        known = true;
        break;
      }
    }
    if (!known && nseen < 8) {
      seen[nseen].m = m;
      seen[nseen].k = k;
      ++nseen;
      std::fprintf(stderr, "SUPERROC_Q4_NARROW_WIDE m=%zu k=%zu\n", m, k);
    }
    return LaunchFp4DenseF16<256, 128, 1, 4, 2>(w, x, out, batch, m, k, fast,
                                                stream, order);
  }
  if (m <= 1024 && batch >= 96) {
    return LaunchFp4DenseF16<64, 128, 2, 2, 4>(w, x, out, batch, m, k, fast,
                                               stream, order);
  }
  if (batch >= 96) {
    if (m >= 2560 && (k == 320 || k == 640 || k == 2560 || k == 6144)) {
      // Eight row-wave groups reuse each weight fragment across the token
      // tile and keep fewer weight fragments live.
      return LaunchFp4DenseF16<256, 128, 2, 8, 1>(w, x, out, batch, m, k, fast,
                                                  stream, order);
    }
    if (k == 6656 || k == 19968) {
      // Glimmer's projections (hidden 6656, FFN 19968): the (4, 2) tile's
      // one-unit weight fetch makes newer compilers demote its stage buffers
      // to scratch memory, and the two-unit (8, 1) fetch is faster on both
      // supported compilers (2K prompt +27 % with ROCm 7.2.4, +39 % with
      // 10.2; outputs unchanged).
      return LaunchFp4DenseF16<256, 128, 2, 8, 1>(w, x, out, batch, m, k, fast,
                                                  stream, order);
    }
    return LaunchFp4DenseF16<256, 128, 1, 4, 2>(w, x, out, batch, m, k, fast,
                                                stream, order);
  }
  return LaunchFp4DenseF16<128, 64, 4, 4, 2>(w, x, out, batch, m, k, fast,
                                             stream, order);
}



bool Fp4SplitF16Gemm(const void* w, const __half* x, float* q, float* gate,
                     std::size_t batch, std::size_t m, std::size_t k,
                     bool fast, hipStream_t stream, std::uint32_t order) {
  if (batch < 96 || !((m == 12288 && k == 2560) || (m == 8192 && k == 2048))) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  const std::uint32_t tg = order == kTokGroupDefault ? 1u : order;
  if (fast) {
    hipLaunchKernelGGL((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, true>), grid,
                       dim3(kThreads), 0, stream, w, x, q, gate, batch, m, k,
                       tg);
  } else {
    hipLaunchKernelGGL((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, false>), grid,
                       dim3(kThreads), 0, stream, w, x, q, gate, batch, m, k,
                       tg);
  }
  return true;
}

bool Fp4DenseRegF16Gemm(const void* w, const __half* x, float* out,
                        std::uint32_t n_tokens, std::uint32_t m,
                        std::uint32_t k, bool fast, hipStream_t stream,
                        bool plain, std::uint32_t order) {
  if (out == nullptr || n_tokens == 0u || (n_tokens % 128u) != 0u ||
      (m % 256u) != 0u || (k % 256u) != 0u) {
    return false;
  }
  const dim3 grid(n_tokens / 128u, m / 256u);
  // plain=false is the kernel's split q|gate store (the rows of one 512-row
  // group alternate between `out` and the null `gate`), not a dense output:
  // only the plain=true instantiations are valid dense GEMMs, and callers
  // gate the false variant off before any launch.
  // The trailing kernel argument is the GridTile launch order (the kernel
  // feeds it to GridTile), default 1 = the order every call passed before
  // this parameter existed.
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(kThreads), 0, stream, w, x, out,
                       nullptr, static_cast<std::size_t>(n_tokens),
                       static_cast<std::size_t>(m), static_cast<std::size_t>(k),
                       order);
  };
  if (fast) {
    plain ? launch((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, true, true>))
          : launch((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, true, false>));
  } else {
    plain ? launch((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, false, true>))
          : launch((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, false, false>));
  }
  return true;
}

bool Fp4SsmF16Gemm(const void* w0, const void* w1, const __half* x,
                   const float* conv_w, const float* history, float* qkvz,
                   float* convolved, std::uint32_t n_tokens, std::uint32_t m,
                   std::uint32_t k, std::uint32_t channels,
                   std::uint32_t kernel, hipStream_t stream, bool fast_qkv,
                   bool fast_gate, std::uint32_t checkpoint_tokens,
                   std::uint32_t checkpoint2_tokens, std::uint32_t order) {
  return Fp4SsmF16Gemm78(nullptr, w0, w1, x, conv_w, history, qkvz, convolved,
                         n_tokens, m, k, channels, kernel, stream, fast_qkv,
                         fast_gate, checkpoint_tokens, checkpoint2_tokens, order);
}

bool Fp4SsmF16Gemm78(const void* packed78, const void* w0, const void* w1, const __half* x,
                   const float* conv_w, const float* history, float* qkvz,
                   float* convolved, std::uint32_t n_tokens, std::uint32_t m,
                   std::uint32_t k, std::uint32_t channels,
                   std::uint32_t kernel, hipStream_t stream, bool fast_qkv,
                   bool fast_gate, std::uint32_t checkpoint_tokens,
                   std::uint32_t checkpoint2_tokens, std::uint32_t order) {
  const bool wide2560 = m == 16384 && k == 2560 && channels == 10240;
  const bool wide2048 = m == 12288 && k == 2048 && channels == 8192;
  if (n_tokens < kF16WideRows || (!wide2560 && !wide2048) ||
      kernel != kSsmConvTaps) {
    return false;
  }
  // Launch order (GridTile), measured against the row-group order: single
  // token tiles at 2048 wide, groups of eight at 2560 wide.
  if (order == kTokGroupDefault)
    order = wide2048 ? 1 : 8;
  static const bool narrow = [] {
    const char* v = std::getenv("SUPERROC_Q4_SSM_128");
    return v && v[0] == '1' && !v[1];
  }();
  const bool small = wide2048 && narrow;
  const dim3 grid((n_tokens + 127) / 128, m / (small ? 128 : 256));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(kThreads), 0, stream, w0, w1, x,
                       qkvz, std::size_t{n_tokens}, std::size_t{m},
                       std::size_t{k}, conv_w, convolved, checkpoint_tokens,
                       checkpoint2_tokens, order);
  };
  if (wide2048) {
    if (fast_qkv || fast_gate) {
      return false;  // the 12288-row geometry is type 100 on both halves
    }
    static const bool compact = [] {
      const char* v = std::getenv("SUPERROC_Q4_SSM_XOR");
      return v && v[0] == '1' && !v[1];
    }();
    static const int reg43 = [] {
      const char* v = std::getenv("SUPERROC_Q4_SSM_REG43");
      if (!v || (v[0] != '1' && v[0] != '2') || v[1]) return 0;
      return v[0] - '0';
    }();
    const auto supports_reg43 = [] {
      int device = 0;
      if (hipGetDevice(&device) != hipSuccess) return false;
      static thread_local int cached_device = -1;
      static thread_local bool supported = false;
      if (device != cached_device) {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, device) != hipSuccess) return false;
        supported = std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 &&
                    (props.gcnArchName[7] == 0 || props.gcnArchName[7] == ':');
        cached_device = device;
      }
      return supported;
    };
    if (!small && reg43 && supports_reg43()) {
      static const bool shown = [] {
        std::fprintf(stderr, "SUPERROC_Q4_SSM_REG43 mode=%d rows=256\n", reg43);
        return true;
      }();
      (void)shown;
      const unsigned group78 = ::superroc::core::ssm78::Mode();
      const unsigned group86 = ::superroc::core::ssm86::Mode();
      if (packed78 && group86 && reg43 == 1) {
        static const bool show86 = [group86] {
          std::fprintf(stderr, "Q4_SSM86 active group=%u\n", group86);
          return true;
        }();
        (void)show86;
        w0 = packed78;
        static const unsigned mode94 = [] {
          const char* p = std::getenv("SUPERROC_Q4_PF94");
          return p && p[0] >= '1' && p[0] <= '4' && !p[1] ?
              static_cast<unsigned>(p[0] - '0') : 0u;
        }();
        // Only the paired operator fixture requests the signed view control.
        const bool ctrl94 = order == 0xfffffffeu && std::getenv("SUPERROC_TEST_PF94");
        const unsigned use94 = ctrl94 ? 0u : mode94;
        if (use94) {
          static const bool logged94 = [] {
            std::fprintf(stderr, "Q4_PF94 active mode=%u\n", mode94);
            return true;
          }();
          (void)logged94;
        }
        order = group86;
        if (use94 == 1)
          launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true, 1>);
        else if (use94 == 2)
          launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true, 2>);
        else if (use94 == 3)
          launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true, 3>);
        else if (use94 == 4)
          launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, true, true, false, true, 3>);
        else
          launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true>);
      } else if (packed78 && group78 && reg43 == 1) {
        static const bool show78 = [group78] {
          std::fprintf(stderr, "Q4_SSM78 active group=%u\n", group78);
          return true;
        }();
        (void)show78;
        w0 = packed78;
        order = group78;
        launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, true>);
      } else if (reg43 == 1)
        launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true>);
      else
        launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, true, true>);
    } else if (small && compact) {
      static const bool shown = [] {
        std::fprintf(stderr, "Q4_SSM_XOR stride=32 bytes=32768\n");
        return true;
      }();
      (void)shown;
      launch(Fp4SsmF16GemmKernel<128, 128, 2, 4, 2, false, false, 8192, 8192, true>);
    } else if (small) {
      static const bool shown = [] {
        std::fprintf(stderr, "Q4_SSM_128 rows=128 waves=4x2\n");
        return true;
      }();
      (void)shown;
      launch(Fp4SsmF16GemmKernel<128, 128, 2, 4, 2, false, false, 8192, 8192>);
    } else {
      launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192>);
    }
  } else if (!fast_gate) {
    return false;  // the 16384-row geometry keeps its type-101 gate
  } else {
    // SUPERROC_FN_SSM_REG=1: hold the weight tiles in registers, the same
    // staging the 12288-row projection uses. Off keeps the shared-memory
    // staging. gfx1151 only; the peer exchange is that device's layout.
    static const bool asked = [] {
      const char* v = std::getenv("SUPERROC_FN_SSM_REG");
      return v && v[0] == '1' && !v[1];
    }();
    const auto gfx1151 = [] {
      int device = 0;
      if (hipGetDevice(&device) != hipSuccess) return false;
      static thread_local int cached = -1;
      static thread_local bool ok = false;
      if (device != cached) {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, device) != hipSuccess) return false;
        ok = std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 &&
             (props.gcnArchName[7] == '\0' || props.gcnArchName[7] == ':');
        cached = device;
      }
      return ok;
    };
    const bool reg_wide = asked && gfx1151();
    if (reg_wide) {
      static const bool shown = [] {
        std::fprintf(stderr, "SUPERROC_FN_SSM_REG 1 rows=256 k=2560\n");
        return true;
      }();
      (void)shown;
    }
    if (reg_wide && fast_qkv)
      launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, true, true, 10240, 10240,
                                 false, false, false, false, 0, true>);
    else if (reg_wide)
      launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, true, 10240, 10240,
                                 false, false, false, false, 0, true>);
    else if (fast_qkv)
      launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, true, true>);
    else
      launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, true>);
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels),
           (n_tokens + kSsmProjectionTileTokens - 1) / kSsmProjectionTileTokens,
           3),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}


// Occupancy proof: every instantiation must hold >= 2
// waves/SIMD (one wave issues WMMA at half rate). 256-thread blocks are 8
// wave32 waves; a gfx1151 CU has 4 SIMDs; waves/SIMD = blocks * 2.
int Fp4F16PrefillMinWavesPerSimd(char* report, std::size_t report_bytes) {
  struct Entry {
    const char* name;
    const void* func;
  };
  const Entry entries[] = {
      {"dense<64,128,2,2,4,f>", (const void*)Fp4DenseF16GEMMKernel<64, 128, 2, 2, 4, false>},
      {"dense<64,128,2,2,4,t>", (const void*)Fp4DenseF16GEMMKernel<64, 128, 2, 2, 4, true>},
      {"dense<256,128,2,8,1,f>", (const void*)Fp4DenseF16GEMMKernel<256, 128, 2, 8, 1, false>},
      {"dense<256,128,2,8,1,t>", (const void*)Fp4DenseF16GEMMKernel<256, 128, 2, 8, 1, true>},
      {"dense<256,128,1,4,2,f>", (const void*)Fp4DenseF16GEMMKernel<256, 128, 1, 4, 2, false>},
      {"dense<256,128,1,4,2,t>", (const void*)Fp4DenseF16GEMMKernel<256, 128, 1, 4, 2, true>},
      {"dense<128,64,4,4,2,f>", (const void*)Fp4DenseF16GEMMKernel<128, 64, 4, 4, 2, false>},
      {"dense<128,64,4,4,2,t>", (const void*)Fp4DenseF16GEMMKernel<128, 64, 4, 4, 2, true>},
      {"split<256,128,2,8,1,f>", (const void*)Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, false>},
      {"split<256,128,2,8,1,t>", (const void*)Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, true>},
      {"ssm<256,128,2,8,1,f,t>", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, true>},
      {"ssm<256,128,2,8,1,t,t>", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, true, true>},
      {"ssm-regw-f", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, true, 10240, 10240, false, false, false, false, 0, true>},
      {"ssm-regw-t", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, true, true, 10240, 10240, false, false, false, false, 0, true>},
      {"ssm<256,128,2,8,1,f,f,8192>", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192>},
      {"ssm-reg43", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true>},
      {"ssm-view86", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true>},
      {"ssm-pf94-1", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true, 1>},
      {"ssm-pf94-2", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true, 2>},
      {"ssm-pf94-3", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, false, true, false, true, 3>},
      {"ssm-pf94-4", (const void*)Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192, true, true, false, true, 3>},
      {"ssm-boundary", (const void*)SsmConvBoundaryKernel},
      {"int8<64,128,4,2,4>", (const void*)Fp4Int8GemmKernel<64, 128, 4, 2, 4, true>},
      {"int8<64,128,4,2,4,hc>", (const void*)Fp4Int8GemmKernel<64, 128, 4, 2, 4, true, true>},
      {"int8<128,128,2,4,2>", (const void*)Fp4Int8GemmKernel<128, 128, 2, 4, 2, true>},
      {"int8<128,64,4,4,2>", (const void*)Fp4Int8GemmKernel<128, 64, 4, 4, 2, true>},
  };
  if (report != nullptr && report_bytes > 0) report[0] = '\0';
  int min_waves = 1000000;
  for (const Entry& e : entries) {
    int blocks = 0;
    const hipError_t rc = hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, e.func, 256, 0);
    if (rc != hipSuccess || blocks <= 0) {
      if (report != nullptr && report_bytes > 0) {
        std::snprintf(report, report_bytes, "OCCUPANCY-QUERY-FAIL %s rc=%d\n",
                      e.name, static_cast<int>(rc));
      }
      return -1;
    }
    const int waves = blocks * 200;  // blocks * 8 waves / 4 SIMD, x100
    if (waves < min_waves) min_waves = waves;
    if (report != nullptr && report_bytes > 0) {
      char line[128];
      std::snprintf(line, sizeof(line), "%s blocks=%d waves_per_simd=%.2f\n",
                    e.name, blocks, waves / 100.0);
      std::strncat(report, line, report_bytes - std::strlen(report) - 1);
    }
  }
  return min_waves;
}

}  // namespace superroc::models::qwen38_flash_next::rocm
