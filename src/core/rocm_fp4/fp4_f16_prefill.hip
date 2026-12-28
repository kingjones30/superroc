#include "src/core/hip/gpu_iommu.hpp"
#include "src/core/amd/wmma.hpp"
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

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "src/core/crypto/sha256.hpp"
#include "src/core/diagnostics/build_info.hpp"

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
  return SR_WMMA_F16(a, b, c);
}

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return SR_WMMA_I8(true, a, true, b, c, true);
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
/// block decodes to 32 int8 codes (exact: |code| <= 20) plus the ue4m3
/// block scale as the per-block float scale, so the int8 math matches the
/// F32 oracle up to the activation quantization, exactly like the Q8_0
/// route. FAST only: one dw per block cannot express type 100's two
/// scales (the launcher enforces it). y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, bool kFast,
         bool kHcDown = false>
__launch_bounds__((WM * WN * 32)) __global__ void Fp4Int8GemmKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k,
    std::uint32_t order = 0) {
  static_assert(WM * WN >= BN / 16 && (BM * BK) % (WM * WN * 32) == 0);
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 2 KB per wave to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= WM * WN * 512 * 4, "epilogue needs one scratch tile per wave");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  // Only FAST and Q8_0 have a single scale per block.
  constexpr std::size_t kBlockBytes = kFast ? 17 : 34;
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
  constexpr int kBlockThreads = WM * WN * 32;
  constexpr int kPrefetch = (BM * BK) / kBlockThreads;
  std::uint32_t r_packed[kPrefetch][4];
  int32x4_t q8_lo[kPrefetch], q8_hi[kPrefetch];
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
    const int r = static_cast<int>(r_block) + (((p * kBlockThreads) + tid) / BK);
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
      const int kb = kb0 + (((p * kBlockThreads) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      // One 17-byte FAST block -> 32 int8 codes + the float block scale.
      // Dead units read the last block with scale byte 0x00 = +0.
      const bool live = row_live[p] > 0.5F && kb < num_kb;
      const std::uint8_t* blk =
          w_row[p] + static_cast<std::size_t>(kb_clamped) * kBlockBytes;
      if constexpr (kFast) {
        __builtin_memcpy(r_packed[p], blk, 16);
        __builtin_memcpy(&r_scale[p], blk + 13, 4);
      } else {
        __builtin_memcpy(&q8_lo[p], blk + 2, 16);
        __builtin_memcpy(&q8_hi[p], blk + 18, 16);
        __builtin_memcpy(&r_scale[p], blk, 4);
      }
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
      const int idx = (p * kBlockThreads) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      std::uint32_t s0[4], s1[4];
      const int ds = (rl % 2 == 0) ? (rl / 2) : (8 + rl / 2);
      if constexpr (kFast) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          fp4_f16::Fp4NibblesToInt8(r_packed[p][j], s0[j]);
          fp4_f16::Fp4NibblesToInt8(r_packed[p][j] >> 4, s1[j]);
        }
        s_dw[kk][rs][ds] = fp4_f16::Fp4ScaleByteToFloat(
            r_live[p] ? static_cast<std::uint8_t>(r_scale[p] >> 24) : 0);
        __builtin_memcpy(&s_a[kk][rs][rl], s0, 16);
        __builtin_memcpy(&s_a[kk][rs][16 + rl], s1, 16);
      } else {
        s_a[kk][rs][rl] = q8_lo[p];
        s_a[kk][rs][16 + rl] = q8_hi[p];
        const auto d = __builtin_bit_cast(__half, static_cast<std::uint16_t>(r_scale[p]));
        s_dw[kk][rs][ds] = r_live[p] ? __half2float(d) : 0.0f;
      }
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
            if constexpr (kFast)
              acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
            else
              acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, float(c[l])), dw[i][l], acc[i][j][l]);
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
  static_assert(WM * WN * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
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

using Fp4U32x4 =
    __attribute__((__vector_size__(4 * sizeof(std::uint32_t)))) std::uint32_t;
using Fp4U32x8 =
    __attribute__((__vector_size__(8 * sizeof(std::uint32_t)))) std::uint32_t;

__device__ __forceinline__ int Fp4SwizzleChunk(int row, int c) {
  return c ^ ((row >> 1) & 3);
}

__device__ __forceinline__ v16h Fp4PackU32x4Pair(Fp4U32x4 lo, Fp4U32x4 hi) {
  const Fp4U32x8 words = {lo[0], lo[1], lo[2], lo[3],
                          hi[0], hi[1], hi[2], hi[3]};
  return __builtin_bit_cast(v16h, words);
}

__device__ __forceinline__ Fp4U32x4 Fp4LoadUnalignedU32x4(
    const std::uint8_t* ptr) {
  Fp4U32x4 v;
  __builtin_memcpy(&v, ptr, sizeof(v));
  return v;
}

__device__ __forceinline__ Fp4U32x4 Fp4DecodePairToU32x4(std::uint32_t w0,
                                                         std::uint32_t w1,
                                                         __half2 sc) {
  std::uint32_t c0 = 0;
  std::uint32_t c1 = 0;
  std::uint32_t c2 = 0;
  std::uint32_t c3 = 0;
  fp4_f16::Fp4NibblesToCodes(w0, c0, c1);
  fp4_f16::Fp4NibblesToCodes(w1, c2, c3);
  const __half2 h0 = fp4_f16::Fp4ScaleCodes(c0, sc);
  const __half2 h1 = fp4_f16::Fp4ScaleCodes(c1, sc);
  const __half2 h2 = fp4_f16::Fp4ScaleCodes(c2, sc);
  const __half2 h3 = fp4_f16::Fp4ScaleCodes(c3, sc);
  return Fp4U32x4{__builtin_bit_cast(std::uint32_t, h0),
                  __builtin_bit_cast(std::uint32_t, h1),
                  __builtin_bit_cast(std::uint32_t, h2),
                  __builtin_bit_cast(std::uint32_t, h3)};
}

template<bool kFast>
__device__ __forceinline__ void Fp4FetchAUnit(
    const std::uint8_t* __restrict__ ptr, bool row_live, int kb, int num_kb,
    Fp4U32x4& codes, std::uint8_t& s0, std::uint8_t& s1) {
  constexpr std::size_t kBlockBytes = kFast ? 17 : 18;
  const bool live = row_live && kb < num_kb;
  const std::uint8_t* blk =
      ptr + (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * kBlockBytes);
  codes = Fp4LoadUnalignedU32x4(blk);
  s0 = live ? blk[16] : 0;
  if constexpr (kFast) {
    s1 = s0;
  } else {
    s1 = live ? blk[17] : 0;
  }
}

template<int BM, int BK>
__device__ __forceinline__ void Fp4CommitAUnit(int idx, int k_a_units,
                                               Fp4U32x4 codes, std::uint8_t s0,
                                               std::uint8_t s1,
                                               Fp4U32x4 (*s_a)[BM][4]) {
  if (idx >= k_a_units) {
    return;
  }
  const int row = idx / BK;
  const int kk = idx % BK;
  const __half2 sc_lo = fp4_f16::Fp4Scale1(s0);
  const __half2 sc_hi = fp4_f16::Fp4Scale1(s1);
  s_a[kk][row][Fp4SwizzleChunk(row, 0)] =
      Fp4DecodePairToU32x4(codes[0], codes[1], sc_lo);
  s_a[kk][row][Fp4SwizzleChunk(row, 1)] =
      Fp4DecodePairToU32x4(codes[2], codes[3], sc_lo);
  s_a[kk][row][Fp4SwizzleChunk(row, 2)] =
      Fp4DecodePairToU32x4(codes[0] >> 4, codes[1] >> 4, sc_hi);
  s_a[kk][row][Fp4SwizzleChunk(row, 3)] =
      Fp4DecodePairToU32x4(codes[2] >> 4, codes[3] >> 4, sc_hi);
}

template<int BK>
__device__ __forceinline__ void Fp4FetchBUnit(
    const __half* __restrict__ b_ptr, int tid, int kb0, int num_kb,
    Fp4U32x4& b0, Fp4U32x4& b1, Fp4U32x4& b2, Fp4U32x4& b3) {
  const int kb = kb0 + (tid % BK);
  if (b_ptr != nullptr && kb < num_kb) {
    const auto* src = reinterpret_cast<const Fp4U32x4*>(b_ptr + (kb * 32));
    b0 = src[0];
    b1 = src[1];
    b2 = src[2];
    b3 = src[3];
  } else {
    const Fp4U32x4 zero = {0u, 0u, 0u, 0u};
    b0 = zero;
    b1 = zero;
    b2 = zero;
    b3 = zero;
  }
}

template<int BN, int BK>
__device__ __forceinline__ void Fp4CommitBUnit(int tid, int k_b_units,
                                               Fp4U32x4 b0, Fp4U32x4 b1,
                                               Fp4U32x4 b2, Fp4U32x4 b3,
                                               Fp4U32x4 (*s_b)[BN][4]) {
  if (tid >= k_b_units) {
    return;
  }
  const int t = tid / BK;
  const int kk = tid % BK;
  s_b[kk][t][Fp4SwizzleChunk(t, 0)] = b0;
  s_b[kk][t][Fp4SwizzleChunk(t, 1)] = b1;
  s_b[kk][t][Fp4SwizzleChunk(t, 2)] = b2;
  s_b[kk][t][Fp4SwizzleChunk(t, 3)] = b3;
}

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
    std::uint32_t order, std::uint32_t x_stride) {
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
  static_assert(kAPer >= 1 && kAPer <= 2,
                "Fp4DenseF16GEMMKernel stages 1 or 2 A units per thread");
  static_assert(kBPer == 1,
                "Fp4DenseF16GEMMKernel stages 1 B unit per thread");

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * (BM + BN) * 4;
  static_assert(kLdsChunks * 16 >= 8 * 512 * 4, "epilogue transposes 16 KB");
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<Fp4U32x4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<Fp4U32x4(*)[BN][4]>(s_lds + (BK * BM * 4));

  constexpr std::size_t kBlockBytes = kFast ? 17 : 18;
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  // Waves with neighbouring numbers go to different SIMDs. Those that hold the
  // same tokens are neighbours, so that the work of a tile only partly filled
  // with tokens spreads over all SIMDs. The tile of 64 tokens would need more
  // registers for it.
  constexpr bool kSpread = BN == 128;
  const int wave_row = kSpread ? wave_id % WM : wave_id / WN;
  const int wave_tok = kSpread ? wave_id / WM : wave_id % WN;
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
  const int a0_idx = tid;
  const int a0_r = r_block + (a0_idx / BK);
  const bool a0_live = a0_idx < kAUnits && a0_r < m_i;
  const std::uint8_t* const a0_ptr =
      w_bytes + static_cast<std::size_t>(a0_live ? a0_r : (m_i - 1)) *
                    static_cast<std::size_t>(num_kb) * kBlockBytes;
  const int a1_idx = 256 + tid;
  const int a1_r = r_block + (a1_idx / BK);
  const bool a1_live = (kAPer == 2) && a1_idx < kAUnits && a1_r < m_i;
  const std::uint8_t* const a1_ptr =
      (kAPer == 2)
          ? (w_bytes + static_cast<std::size_t>(a1_live ? a1_r : (m_i - 1)) *
                           static_cast<std::size_t>(num_kb) * kBlockBytes)
          : nullptr;
  const int b_t = t_block + (tid / BK);
  const __half* const b_ptr =
      tid < kBUnits && b_t < static_cast<int>(batch)
          ? x + (static_cast<std::size_t>(b_t) * x_stride)
          : nullptr;
  Fp4U32x4 a0_codes = {0u, 0u, 0u, 0u};
  std::uint8_t a0_s0 = 0;
  std::uint8_t a0_s1 = 0;
  Fp4U32x4 a1_codes = {0u, 0u, 0u, 0u};
  std::uint8_t a1_s0 = 0;
  std::uint8_t a1_s1 = 0;
  Fp4U32x4 b0 = {0u, 0u, 0u, 0u};
  Fp4U32x4 b1 = {0u, 0u, 0u, 0u};
  Fp4U32x4 b2 = {0u, 0u, 0u, 0u};
  Fp4U32x4 b3 = {0u, 0u, 0u, 0u};

  v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  // A wave whose tokens all lie behind the last one stages its share of the
  // weights and leaves out the matrix work.
  const bool has_tokens =
      !kSpread ||
      t_block + (wave_tok * kWaveTokTiles * 16) < static_cast<int>(batch);

  Fp4FetchAUnit<kFast>(a0_ptr, a0_live, a0_idx % BK, num_kb, a0_codes, a0_s0,
                       a0_s1);
  if constexpr (kAPer == 2) {
    Fp4FetchAUnit<kFast>(a1_ptr, a1_live, a1_idx % BK, num_kb, a1_codes, a1_s0,
                         a1_s1);
  }
  Fp4FetchBUnit<BK>(b_ptr, tid, 0, num_kb, b0, b1, b2, b3);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    Fp4CommitAUnit<BM, BK>(a0_idx, kAUnits, a0_codes, a0_s0, a0_s1, s_a);
    if constexpr (kAPer == 2) {
      Fp4CommitAUnit<BM, BK>(a1_idx, kAUnits, a1_codes, a1_s0, a1_s1, s_a);
    }
    Fp4CommitBUnit<BN, BK>(tid, kBUnits, b0, b1, b2, b3, s_b);
    __syncthreads();
    if (kb0 + BK < num_kb) {
      const int next_kb0 = kb0 + BK;
      Fp4FetchAUnit<kFast>(a0_ptr, a0_live, next_kb0 + (a0_idx % BK), num_kb,
                           a0_codes, a0_s0, a0_s1);
      if constexpr (kAPer == 2) {
        Fp4FetchAUnit<kFast>(a1_ptr, a1_live, next_kb0 + (a1_idx % BK), num_kb,
                             a1_codes, a1_s0, a1_s1);
      }
      Fp4FetchBUnit<BK>(b_ptr, tid, next_kb0, num_kb, b0, b1, b2, b3);
    }
    // Keeps the next stage's loads ahead of the matrix work: scheduled
    // freely, the compiler sinks them below it and the commit waits on
    // the full memory latency.
    __builtin_amdgcn_sched_barrier(0);
    if (has_tokens) {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
        const Fp4U32x4 c0 = s_a[kb][row][Fp4SwizzleChunk(row, 0)];
        const Fp4U32x4 c1 = s_a[kb][row][Fp4SwizzleChunk(row, 1)];
        const Fp4U32x4 c2 = s_a[kb][row][Fp4SwizzleChunk(row, 2)];
        const Fp4U32x4 c3 = s_a[kb][row][Fp4SwizzleChunk(row, 3)];
        a_lo[i] = Fp4PackU32x4Pair(c0, c1);
        a_hi[i] = Fp4PackU32x4Pair(c2, c3);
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
        const Fp4U32x4 c0 = s_b[kb][t][Fp4SwizzleChunk(t, 0)];
        const Fp4U32x4 c1 = s_b[kb][t][Fp4SwizzleChunk(t, 1)];
        const Fp4U32x4 c2 = s_b[kb][t][Fp4SwizzleChunk(t, 2)];
        const Fp4U32x4 c3 = s_b[kb][t][Fp4SwizzleChunk(t, 3)];
        const v16h b_lo = Fp4PackU32x4Pair(c0, c1);
        const v16h b_hi = Fp4PackU32x4Pair(c2, c3);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
        __builtin_amdgcn_sched_barrier(0);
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
    std::size_t m, std::size_t k, std::uint32_t order,
    std::uint32_t x_stride) {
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
                   ? x + (static_cast<std::size_t>(t) * x_stride)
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


#include "src/core/rocm_fp4/fp4_short_rows.inc"

/// Register-weight dense FP4 F16 GEMM: the <256,128,2,8,1> tile of
/// Fp4SplitF16GemmKernel with the weight side held in registers like the
/// SSM kernel's register mode (each lane decodes its own two rows at its
/// parity K block; the peer half supplies the other K block through
/// permlanex16). Activations still stage through LDS. Same K16 product
/// order and plain [batch][m] store as Fp4DenseF16GEMMKernel, so results
/// are bit-identical to the LDS-staged kernel. kPartial leaves out the columns
/// of 16 tokens that lie behind the last one; whole tiles are faster without
/// the question.
/// kBlocks = 2 puts two row tiles in one group of 512 threads: they fetch the
/// activation tile once instead of twice, and every output bit stays the same.
template<bool kFast, bool kSwiGLU = false, bool kPartial = false,
         int kBlocks = 1>
__launch_bounds__(256 * kBlocks) __global__ void Fp4RegWF16GemmKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    std::uint32_t order = 0, const float* __restrict__ gate_in = nullptr,
    __half* __restrict__ y16 = nullptr, std::size_t row_k = 0) {
  static_assert(kBlocks == 1 || kBlocks == 2);
  constexpr int BM = 256 * kBlocks;
  constexpr int BN = 128;
  constexpr int BK = 2;
  constexpr int kWaveRowTiles = 2;
  constexpr int kWaveTokTiles = 8;
  constexpr int kBUnits = BN * BK;
  constexpr int kBPer = (kBUnits + 255) / 256;
  constexpr int kLdsChunks = BK * BN * 4;
  constexpr int kTransposeChunks =
      kBlocks * 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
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
                             ((row_k == 0 ? k : row_k) / 32) * kBlockBytes;
  }
  static_assert(kBPer == 1, "register tile stages one activation unit");
  // The threads of a group share the fetch of the activation tile: 64 bytes
  // each, or 32 bytes each where the group holds two row tiles.
  const int b_unit = tid / kBlocks;
  const int b_part = tid % kBlocks;
  const int b_tok = t_block + (b_unit / BK);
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
      const int kb = kb0 + (b_unit % BK);
      if (b_ptr != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr + (kb * 32));
        if constexpr (kBlocks == 1) {
          b_data0 = src[0];
          b_data1 = src[1];
          b_data2 = src[2];
          b_data3 = src[3];
        } else {
          b_data0 = src[2 * b_part];
          b_data1 = src[2 * b_part + 1];
        }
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
      const int t = b_unit / BK;
      const int kk = b_unit % BK;
      if constexpr (kBlocks == 1) {
        s_b[kk][t][swizzle(t, 0)] = b_data0;
        s_b[kk][t][swizzle(t, 1)] = b_data1;
        s_b[kk][t][swizzle(t, 2)] = b_data2;
        s_b[kk][t][swizzle(t, 3)] = b_data3;
      } else {
        s_b[kk][t][swizzle(t, 2 * b_part)] = b_data0;
        s_b[kk][t][swizzle(t, 2 * b_part + 1)] = b_data1;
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
        if (kPartial && t_block + (j * 16) >= static_cast<int>(batch)) {
          continue;
        }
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
    std::uint32_t checkpoint2_tokens = 0, std::uint32_t order = 0,
    std::uint32_t x_stride = 0) {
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
                   ? x + (static_cast<std::size_t>(t) * x_stride)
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


#include "src/core/rocm_fp4/fp4_lane_gemm.inc"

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
  if (batch <= 95 && TryPackedShortRows(w, x_tiled, out, batch, m, k, true, stream))
    return true;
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
                       bool fast, hipStream_t stream, std::uint32_t order,
                       std::size_t x_stride) {
  const dim3 grid(static_cast<unsigned int>((batch + BN - 1) / BN),
                  static_cast<unsigned int>((m + BM - 1) / BM));
  if (fast) {
    hipLaunchKernelGGL((Fp4DenseF16GEMMKernel<BM, BN, BK, WM, WN, true>), grid,
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       order, static_cast<std::uint32_t>(x_stride));
  } else {
    hipLaunchKernelGGL((Fp4DenseF16GEMMKernel<BM, BN, BK, WM, WN, false>),
                       grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       order, static_cast<std::uint32_t>(x_stride));
  }
  return true;
}

namespace {
// Wide dense shapes on the (2,8,1) FP4 tile. Read once;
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

// The four existing dense FP4 tile instantiations:
// 0 = <256,128,2,8,1>, 1 = <256,128,1,4,2>, 2 = <64,128,2,2,4>,
// 3 = <128,64,4,4,2>.
constexpr int kDenseTileCount = 4;

bool LaunchFp4DenseF16ByIndex(int tile, const void* w, const __half* x,
                              float* out, std::size_t batch, std::size_t m,
                              std::size_t k, bool fast, hipStream_t stream,
                              std::uint32_t order, std::size_t x_stride) {
  switch (tile) {
    case 0:
      return LaunchFp4DenseF16<256, 128, 2, 8, 1>(w, x, out, batch, m, k, fast,
                                                  stream, order, x_stride);
    case 1:
      return LaunchFp4DenseF16<256, 128, 1, 4, 2>(w, x, out, batch, m, k, fast,
                                                  stream, order, x_stride);
    case 2:
      return LaunchFp4DenseF16<64, 128, 2, 2, 4>(w, x, out, batch, m, k, fast,
                                                 stream, order, x_stride);
    case 3:
      return LaunchFp4DenseF16<128, 64, 4, 4, 2>(w, x, out, batch, m, k, fast,
                                                 stream, order, x_stride);
    default:
      return false;
  }
}

// The fixed rule used when tuning is disabled (SUPERROC_FP4_TILE_TUNE=0)
// and as the default/reference tile for a measured shape.
int DefaultDenseTile(bool narrow_wide, std::size_t batch, std::size_t m,
                     std::size_t k) {
  // Wide dense shapes (q/gate m 3072 k 2304, output m 2304
  // k 3072) on the (2,8,1) FP4 tile. Narrow (m,k) conditions so no other
  // shape changes route. SUPERROC_FP4_DENSE_INKTILE=0 falls through
  // to today's choice below.
  if (InkTileEnabledOnce() && batch >= 96 &&
      ((m == 3072 && k == 2304) || (m == 2304 && k == 3072))) {
    return 0;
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
    return 1;
  }
  if (narrow_wide && batch >= 1024 && m % 256 == 0 && m <= 1024) {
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
    return 1;
  }
  if (m <= 1024 && batch >= 96) {
    return 2;
  }
  if (batch >= 96) {
    if (m >= 2560 && (k == 320 || k == 640 || k == 2560 || k == 6144)) {
      // Eight row-wave groups reuse each weight fragment across the token
      // tile and keep fewer weight fragments live.
      return 0;
    }
    if (k == 6656 || k == 19968) {
      // (2, 8, 1) for the wide FP4 shapes with K 6656 / 19968: the (4, 2)
      // tile's one-unit weight fetch (kAPer = 1) makes newer compilers
      // demote the stage buffers to scratch memory on this kernel; the
      // two-unit fetch keeps every stage buffer in registers on both
      // supported compilers.
      return 0;
    }
    return 1;
  }
  return 3;
}

// ---- Per-shape dense FP4 tile measurement ---------------------------------
//
// A wide prompt GEMM shape (m, k, weight type) is measured once per process
// (and remembered in a cache file across loads): every tile whose output
// equals the default tile's bit for bit is timed on the caller's stream
// (one warm launch, three timed launches), and the fastest is kept.
// Opt-in: SUPERROC_FP4_TILE_TUNE=1 enables tuning with the cache, =force
// re-measures instead of reading the cache; unset or any other value keeps
// the fixed rule. The bit-for-bit comparison uses one measurement input, so
// a chosen tile can still round differently on other inputs (Qwen4 replies
// changed with it on). Any failure keeps the default tile.

enum class DenseTileTuneMode { kOff, kCache, kForce };

DenseTileTuneMode DenseTileTuneModeOnce() {
  const char* e = std::getenv("SUPERROC_FP4_TILE_TUNE");
  if (e != nullptr && std::strcmp(e, "1") == 0) return DenseTileTuneMode::kCache;
  if (e != nullptr && std::strcmp(e, "force") == 0) {
    return DenseTileTuneMode::kForce;
  }
  return DenseTileTuneMode::kOff;
}

struct DenseTileDeviceId {
  std::string gpu;
  std::string gfx;
  std::string hip_runtime;
  std::string engine_build;
};

using DenseTileMap =
    std::map<std::tuple<std::size_t, std::size_t, int>, int>;

struct DenseTileTuningState {
  DenseTileTuneMode mode = DenseTileTuneMode::kOff;
  bool cache_enabled = false;
  std::string cache_dir;
  std::string cache_path;
  std::string model_sha;
  DenseTileDeviceId device;
  std::mutex mutex;
  DenseTileMap tiles;
  std::set<std::tuple<std::size_t, std::size_t, int>> logged;
};

std::string HexPrefix(const std::array<std::uint8_t, 32>& digest,
                      std::size_t hex_chars) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(hex_chars);
  for (std::size_t i = 0; i < hex_chars && i / 2 < digest.size(); ++i) {
    const std::uint8_t byte = digest[i / 2];
    out.push_back(kHex[(i % 2 == 0) ? (byte >> 4) : (byte & 0x0Fu)]);
  }
  return out;
}

std::string SanitizeHeader(std::string_view text) {
  std::string out(text);
  for (char& c : out) {
    if (c == '\n' || c == '\r') c = ' ';
  }
  return out;
}

std::string SanitizeFileNamePart(std::string_view text, std::size_t max_len) {
  std::string out;
  out.reserve(max_len);
  for (char c : text) {
    if (out.size() >= max_len) break;
    const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                      c == '-';
    out.push_back(keep ? c : '_');
  }
  return out.empty() ? std::string("x") : out;
}

std::string FormatMs(double ms) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3f", ms);
  return buf;
}

bool ParseUnsigned(std::string_view text, std::size_t* value) {
  if (text.empty()) return false;
  std::size_t parsed = 0;
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (ec != std::errc{} || ptr != text.data() + text.size()) return false;
  *value = parsed;
  return true;
}

// Engine build identity: the running executable's size, first and last MiB,
// plus the compiled-in engine build strings. A rebuilt engine binary gets a
// different identifier and therefore a fresh measurement.
std::string EngineBuildId() {
  crypto::Sha256Hasher hasher;
  const std::string_view release = diagnostics::kEngineReleaseVersion;
  const std::string_view revision = diagnostics::kEngineRevision;
  hasher.Update({reinterpret_cast<const std::uint8_t*>(release.data()),
                 release.size()});
  hasher.Update({reinterpret_cast<const std::uint8_t*>(revision.data()),
                 revision.size()});
  const int fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return {};
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    close(fd);
    return {};
  }
  const std::uint64_t size = static_cast<std::uint64_t>(st.st_size);
  std::uint8_t size_le[8];
  for (int i = 0; i < 8; ++i) {
    size_le[i] = static_cast<std::uint8_t>((size >> (8 * i)) & 0xFFu);
  }
  hasher.Update(std::span<const std::uint8_t>(size_le, 8));
  constexpr std::uint64_t kWindow = 1u << 20;
  std::vector<std::uint8_t> buffer(static_cast<std::size_t>(kWindow));
  const auto read_at = [&](std::uint64_t offset, std::uint64_t length) -> bool {
    std::uint64_t done = 0;
    while (done < length) {
      const std::uint64_t left = length - done;
      const std::size_t want = static_cast<std::size_t>(
          left < buffer.size() ? left : buffer.size());
      const ssize_t got =
          pread(fd, buffer.data(), want, static_cast<off_t>(offset + done));
      if (got <= 0) return false;
      hasher.Update(std::span<const std::uint8_t>(
          buffer.data(), static_cast<std::size_t>(got)));
      done += static_cast<std::uint64_t>(got);
    }
    return true;
  };
  bool ok = read_at(0, size < kWindow ? size : kWindow);
  if (ok && size > kWindow) ok = read_at(size - kWindow, kWindow);
  close(fd);
  if (!ok) return {};
  return HexPrefix(hasher.Finish(), 16);
}

bool EndsWithGguf(std::string_view path) {
  constexpr std::string_view kSuffix = ".gguf";
  if (path.size() < kSuffix.size()) return false;
  const std::string_view tail = path.substr(path.size() - kSuffix.size());
  for (std::size_t i = 0; i < kSuffix.size(); ++i) {
    char c = tail[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (c != kSuffix[i]) return false;
  }
  return true;
}

void CollectOpenModelFiles(std::set<std::string>* paths) {
  DIR* dir = opendir("/proc/self/fd");
  if (dir == nullptr) return;
  while (dirent* ent = readdir(dir)) {
    if (ent->d_name[0] == '.') continue;
    char link_path[64];
    std::snprintf(link_path, sizeof(link_path), "/proc/self/fd/%s",
                  ent->d_name);
    char target[4096];
    const ssize_t len = readlink(link_path, target, sizeof(target) - 1);
    if (len <= 0 || static_cast<std::size_t>(len) >= sizeof(target)) continue;
    const std::string path(target, static_cast<std::size_t>(len));
    if (!EndsWithGguf(path)) continue;
    if (path.rfind("/proc/", 0) == 0 || path.rfind("/dev/", 0) == 0) continue;
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    paths->insert(path);
  }
  closedir(dir);
}

void CollectCmdlineModelFiles(std::set<std::string>* paths) {
  const int fd = open("/proc/self/cmdline", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return;
  std::string data;
  char buf[4096];
  for (;;) {
    const ssize_t got = read(fd, buf, sizeof(buf));
    if (got <= 0) break;
    data.append(buf, static_cast<std::size_t>(got));
    if (data.size() > (1u << 20)) break;
  }
  close(fd);
  std::vector<std::string> args;
  std::size_t start = 0;
  while (start < data.size()) {
    std::size_t end = data.find('\0', start);
    if (end == std::string::npos) end = data.size();
    args.emplace_back(data.substr(start, end - start));
    start = end + 1;
  }
  for (std::size_t i = 0; i + 1 < args.size(); ++i) {
    if (args[i] != "-m" && args[i] != "--model") continue;
    const std::string& path = args[i + 1];
    if (!EndsWithGguf(path)) continue;
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    paths->insert(path);
  }
}

// SHA-256 of the model file's size and first 4 MiB (all distinct open .gguf
// files in path order); returned as a 16-hex-character prefix. Read-only
// and cheap enough to compute at first use.
bool HashModelFilePrefix(const std::string& path, std::uint64_t max_bytes,
                         crypto::Sha256Hasher* hasher) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    close(fd);
    return false;
  }
  const std::uint64_t size = static_cast<std::uint64_t>(st.st_size);
  std::uint8_t size_le[8];
  for (int i = 0; i < 8; ++i) {
    size_le[i] = static_cast<std::uint8_t>((size >> (8 * i)) & 0xFFu);
  }
  hasher->Update(std::span<const std::uint8_t>(size_le, 8));
  std::uint64_t remaining = size < max_bytes ? size : max_bytes;
  std::uint64_t offset = 0;
  std::vector<std::uint8_t> buffer(1u << 16);
  while (remaining > 0) {
    const std::size_t want = static_cast<std::size_t>(
        remaining < buffer.size() ? remaining : buffer.size());
    const ssize_t got =
        pread(fd, buffer.data(), want, static_cast<off_t>(offset));
    if (got <= 0) {
      close(fd);
      return false;
    }
    hasher->Update(std::span<const std::uint8_t>(
        buffer.data(), static_cast<std::size_t>(got)));
    offset += static_cast<std::uint64_t>(got);
    remaining -= static_cast<std::uint64_t>(got);
  }
  close(fd);
  return true;
}

std::string ModelShaPrefix() {
  std::set<std::string> paths;
  CollectOpenModelFiles(&paths);
  if (paths.empty()) CollectCmdlineModelFiles(&paths);
  if (paths.empty()) return {};
  crypto::Sha256Hasher hasher;
  for (const std::string& path : paths) {
    if (!HashModelFilePrefix(path, 4u << 20, &hasher)) return {};
  }
  return HexPrefix(hasher.Finish(), 16);
}

bool ResolveDenseTileCacheDir(std::string* out_dir) {
  const char* xdg = std::getenv("XDG_CACHE_HOME");
  std::filesystem::path root;
  if (xdg != nullptr && *xdg != '\0') {
    root = xdg;
  } else {
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') return false;
    root = std::filesystem::path(home) / ".cache";
  }
  std::error_code ec;
  const std::filesystem::path base = root / "superroc";
  std::filesystem::create_directories(base, ec);
  if (ec) return false;
  const std::filesystem::path dir = base / "fp4-dense-tiles-v1";
  if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return false;
  struct stat st{};
  if (stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) ||
      st.st_uid != geteuid() || (st.st_mode & 0077) != 0) {
    return false;
  }
  *out_dir = dir.string();
  return true;
}

std::string DenseTileCacheFile(const DenseTileDeviceId& device,
                               const std::string& model_sha) {
  return SanitizeFileNamePart(device.gpu, 32) + "_" +
         SanitizeFileNamePart(device.gfx, 16) + "_hip" +
         SanitizeFileNamePart(device.hip_runtime, 16) + "_b" +
         SanitizeFileNamePart(device.engine_build, 16) + "_m" +
         SanitizeFileNamePart(model_sha, 16) + ".txt";
}

void ReadDenseTileCache(const std::string& path,
                        const DenseTileDeviceId& device,
                        const std::string& model_sha, DenseTileMap* tiles) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return;
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
      (st.st_mode & 0022) != 0 || st.st_size < 0 ||
      st.st_size > (1 << 20)) {
    close(fd);
    return;
  }
  std::string data(static_cast<std::size_t>(st.st_size), '\0');
  std::size_t filled = 0;
  while (filled < data.size()) {
    const ssize_t got = read(fd, data.data() + filled, data.size() - filled);
    if (got <= 0) {
      close(fd);
      return;
    }
    filled += static_cast<std::size_t>(got);
  }
  close(fd);
  bool first_line = true;
  bool gpu_ok = false;
  bool gfx_ok = false;
  bool rt_ok = false;
  bool build_ok = false;
  bool model_ok = false;
  DenseTileMap parsed;
  const std::string_view all(data);
  std::size_t pos = 0;
  while (pos < all.size()) {
    const std::size_t nl = all.find('\n', pos);
    const std::string_view line =
        nl == std::string_view::npos ? all.substr(pos) : all.substr(pos, nl - pos);
    pos = nl == std::string_view::npos ? all.size() : nl + 1;
    if (first_line) {
      if (line != "fp4-dense-tiles-v1") return;
      first_line = false;
      continue;
    }
    if (line.empty()) continue;
    if (line.substr(0, 4) == "gpu=") {
      gpu_ok = line.substr(4) == device.gpu;
      continue;
    }
    if (line.substr(0, 4) == "gfx=") {
      gfx_ok = line.substr(4) == device.gfx;
      continue;
    }
    if (line.substr(0, 12) == "hip_runtime=") {
      rt_ok = line.substr(12) == device.hip_runtime;
      continue;
    }
    if (line.substr(0, 13) == "engine_build=") {
      build_ok = line.substr(13) == device.engine_build;
      continue;
    }
    if (line.substr(0, 10) == "model_sha=") {
      model_ok = line.substr(10) == model_sha;
      continue;
    }
    std::string_view tok[4];
    int ntok = 0;
    std::size_t p = 0;
    while (p < line.size() && ntok < 4) {
      while (p < line.size() && line[p] == ' ') ++p;
      if (p >= line.size()) break;
      const std::size_t q = line.find(' ', p);
      const std::size_t end = q == std::string_view::npos ? line.size() : q;
      tok[ntok++] = line.substr(p, end - p);
      p = end;
    }
    if (ntok != 4) return;
    std::size_t m = 0;
    std::size_t k = 0;
    std::size_t fast = 0;
    std::size_t tile = 0;
    if (!ParseUnsigned(tok[0], &m) || !ParseUnsigned(tok[1], &k) ||
        !ParseUnsigned(tok[2], &fast) || !ParseUnsigned(tok[3], &tile)) {
      return;
    }
    if (m == 0 || k == 0 || fast > 1 ||
        tile >= static_cast<std::size_t>(kDenseTileCount)) {
      return;
    }
    parsed.emplace(std::make_tuple(m, k, static_cast<int>(fast)),
                   static_cast<int>(tile));
  }
  if (!gpu_ok || !gfx_ok || !rt_ok || !build_ok || !model_ok) return;
  *tiles = std::move(parsed);
}

void WriteDenseTileCache(const std::string& path,
                         const DenseTileDeviceId& device,
                         const std::string& model_sha,
                         const DenseTileMap& tiles) {
  std::string body;
  body.reserve(256 + tiles.size() * 48);
  body += "fp4-dense-tiles-v1\n";
  body += "gpu=" + SanitizeHeader(device.gpu) + "\n";
  body += "gfx=" + SanitizeHeader(device.gfx) + "\n";
  body += "hip_runtime=" + SanitizeHeader(device.hip_runtime) + "\n";
  body += "engine_build=" + SanitizeHeader(device.engine_build) + "\n";
  body += "model_sha=" + SanitizeHeader(model_sha) + "\n";
  for (const auto& entry : tiles) {
    const auto& key = entry.first;
    body += std::to_string(std::get<0>(key)) + " " +
            std::to_string(std::get<1>(key)) + " " +
            std::to_string(std::get<2>(key)) + " " +
            std::to_string(entry.second) + "\n";
  }
  const std::string tmp =
      path + ".tmp." + std::to_string(static_cast<long>(getpid()));
  const int fd =
      open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW,
           0600);
  if (fd < 0) return;
  std::size_t written = 0;
  bool ok = true;
  while (written < body.size()) {
    const ssize_t got =
        write(fd, body.data() + written, body.size() - written);
    if (got <= 0) {
      ok = false;
      break;
    }
    written += static_cast<std::size_t>(got);
  }
  if (close(fd) != 0) ok = false;
  if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    (void)unlink(tmp.c_str());
  }
}

DenseTileTuningState& DenseTileTuning() {
  static DenseTileTuningState state;
  static const bool initialized = [](DenseTileTuningState& s) {
    try {
      s.mode = DenseTileTuneModeOnce();
      if (s.mode == DenseTileTuneMode::kOff) return true;
      int device = 0;
      if (hipGetDevice(&device) != hipSuccess) {
        s.mode = DenseTileTuneMode::kOff;
        return true;
      }
      hipDeviceProp_t prop{};
      if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        s.mode = DenseTileTuneMode::kOff;
        return true;
      }
      s.device.gpu = SanitizeHeader(prop.name);
      s.device.gfx = SanitizeHeader(prop.gcnArchName);
      int runtime = 0;
      if (hipRuntimeGetVersion(&runtime) != hipSuccess) {
        s.mode = DenseTileTuneMode::kOff;
        return true;
      }
      s.device.hip_runtime = std::to_string(runtime);
      s.device.engine_build = EngineBuildId();
      s.model_sha = ModelShaPrefix();
      if (!s.device.engine_build.empty() && !s.model_sha.empty()) {
        std::string dir;
        if (ResolveDenseTileCacheDir(&dir)) {
          s.cache_dir = dir;
          s.cache_path = dir + "/" + DenseTileCacheFile(s.device, s.model_sha);
          s.cache_enabled = true;
          if (s.mode == DenseTileTuneMode::kCache) {
            ReadDenseTileCache(s.cache_path, s.device, s.model_sha, &s.tiles);
          }
        }
      }
    } catch (...) {
      s.mode = DenseTileTuneMode::kOff;
      s.cache_enabled = false;
      s.tiles.clear();
    }
    return true;
  }(state);
  (void)initialized;
  return state;
}

// SHA-256 of `elements` floats read back from `out` on `stream`, streamed
// through a small host buffer. Returns an empty string on any HIP error.
std::string HashDeviceOutput(const float* out, std::size_t elements,
                             hipStream_t stream) {
  crypto::Sha256Hasher hasher;
  constexpr std::size_t kChunkBytes = 1u << 22;
  std::vector<std::uint8_t> buffer(kChunkBytes);
  const std::uint8_t* bytes = reinterpret_cast<const std::uint8_t*>(out);
  const std::size_t total = elements * sizeof(float);
  std::size_t offset = 0;
  while (offset < total) {
    const std::size_t want =
        total - offset < buffer.size() ? total - offset : buffer.size();
    if (hipMemcpyAsync(buffer.data(), bytes + offset, want,
                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
      return {};
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return {};
    hasher.Update(
        std::span<const std::uint8_t>(buffer.data(), want));
    offset += want;
  }
  return hasher.FinishHex();
}

int DecideDenseTile(const void* w, const __half* x, float* out,
                    std::size_t batch, std::size_t m, std::size_t k, bool fast,
                    std::uint32_t order, int default_tile,
                    hipStream_t stream, std::size_t x_stride) {
  DenseTileTuningState& state = DenseTileTuning();
  if (state.mode == DenseTileTuneMode::kOff) return default_tile;
  const std::tuple<std::size_t, std::size_t, int> key(m, k, fast ? 1 : 0);
  std::lock_guard<std::mutex> lock(state.mutex);
  const auto found = state.tiles.find(key);
  if (found != state.tiles.end()) {
    if (state.logged.insert(key).second) {
      std::fprintf(stderr,
                   "FP4_DENSE_TILE m=%zu k=%zu type=%d batch=%zu default=%d "
                   "tiles=cached skipped=none winner=%d ms=0.000 "
                   "source=cache model=%s\n",
                   m, k, fast ? 101 : 100, batch, default_tile, found->second,
                   state.model_sha.empty() ? "none" : state.model_sha.c_str());
      std::fflush(stderr);
    }
    return found->second;
  }
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &capture) == hipSuccess &&
      capture != hipStreamCaptureStatusNone) {
    return default_tile;
  }
  if (w == nullptr || x == nullptr || out == nullptr ||
      m > std::numeric_limits<std::size_t>::max() / batch) {
    return default_tile;
  }
  const std::size_t elements = batch * m;
  const auto tune_start = std::chrono::steady_clock::now();
  try {
    // The default tile's output is the bit-for-bit reference on this call.
    if (!LaunchFp4DenseF16ByIndex(default_tile, w, x, out, batch, m, k, fast,
                                  stream, order, x_stride)) {
      return default_tile;
    }
    const std::string ref_digest =
        HashDeviceOutput(out, elements, stream);
    if (ref_digest.empty()) {
      const double total_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - tune_start)
              .count();
      std::fprintf(stderr,
                   "FP4_DENSE_TILE m=%zu k=%zu type=%d batch=%zu default=%d "
                   "tiles=none skipped=all:readfail winner=%d ms=%.3f "
                   "source=error model=%s\n",
                   m, k, fast ? 101 : 100, batch, default_tile, default_tile,
                   total_ms,
                   state.model_sha.empty() ? "none" : state.model_sha.c_str());
      std::fflush(stderr);
      return default_tile;
    }
    std::array<bool, kDenseTileCount> eligible{};
    std::array<std::string, kDenseTileCount> skipped{};
    eligible[static_cast<std::size_t>(default_tile)] = true;
    bool abort_tune = false;
    for (int tile = 0; tile < kDenseTileCount; ++tile) {
      if (tile == default_tile) continue;
      const std::size_t idx = static_cast<std::size_t>(tile);
      if (!LaunchFp4DenseF16ByIndex(tile, w, x, out, batch, m, k, fast, stream, order, x_stride)) {
        skipped[idx] = "launch";
        continue;
      }
      const std::string digest = HashDeviceOutput(out, elements, stream);
      if (digest.empty()) {
        skipped[idx] = "readfail";
        abort_tune = true;
        break;
      }
      if (digest != ref_digest) {
        skipped[idx] = "differs";
        continue;
      }
      eligible[idx] = true;
    }
    std::array<double, kDenseTileCount> median_ms{};
    std::array<bool, kDenseTileCount> timed{};
    if (!abort_tune) {
      for (int tile = 0; tile < kDenseTileCount; ++tile) {
        const std::size_t idx = static_cast<std::size_t>(tile);
        if (!eligible[idx]) continue;
        // Warm one launch, then time three launches on the caller's stream.
        if (!LaunchFp4DenseF16ByIndex(tile, w, x, out, batch, m, k, fast,
                                      stream, order, x_stride)) {
          abort_tune = true;
          break;
        }
        std::array<hipEvent_t, 6> events{};
        bool ok = true;
        for (std::size_t i = 0; i < events.size(); ++i) {
          if (hipEventCreate(&events[i]) != hipSuccess) {
            events[i] = nullptr;
            ok = false;
            break;
          }
        }
        if (ok) {
          for (int rep = 0; rep < 3; ++rep) {
            if (hipEventRecord(events[2 * rep], stream) != hipSuccess ||
                !LaunchFp4DenseF16ByIndex(tile, w, x, out, batch, m, k, fast,
                                          stream, order, x_stride) ||
                hipEventRecord(events[2 * rep + 1], stream) != hipSuccess) {
              ok = false;
              break;
            }
          }
        }
        double samples[3] = {0.0, 0.0, 0.0};
        if (ok) {
          for (int rep = 0; rep < 3; ++rep) {
            float ms = 0.0F;
            if (hipEventSynchronize(events[2 * rep + 1]) != hipSuccess ||
                hipEventElapsedTime(&ms, events[2 * rep],
                                    events[2 * rep + 1]) != hipSuccess) {
              ok = false;
              break;
            }
            samples[rep] = static_cast<double>(ms);
          }
        }
        for (hipEvent_t& event : events) {
          if (event != nullptr) (void)hipEventDestroy(event);
        }
        if (!ok) {
          abort_tune = true;
          break;
        }
        std::sort(samples, samples + 3);
        median_ms[idx] = samples[1];
        timed[idx] = true;
      }
    }
    if (abort_tune) {
      const double total_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - tune_start)
              .count();
      std::fprintf(stderr,
                   "FP4_DENSE_TILE m=%zu k=%zu type=%d batch=%zu default=%d "
                   "tiles=none skipped=all:error winner=%d ms=%.3f "
                   "source=error model=%s\n",
                   m, k, fast ? 101 : 100, batch, default_tile, default_tile,
                   total_ms,
                   state.model_sha.empty() ? "none" : state.model_sha.c_str());
      std::fflush(stderr);
      return default_tile;
    }
    int winner = default_tile;
    double best_ms = std::numeric_limits<double>::infinity();
    for (int tile = 0; tile < kDenseTileCount; ++tile) {
      const std::size_t idx = static_cast<std::size_t>(tile);
      if (!timed[idx]) continue;
      if (median_ms[idx] < best_ms) {
        best_ms = median_ms[idx];
        winner = tile;
      }
    }
    if (!timed[static_cast<std::size_t>(winner)]) winner = default_tile;
    const double total_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tune_start)
            .count();
    std::string tiles_field;
    for (int tile = 0; tile < kDenseTileCount; ++tile) {
      const std::size_t idx = static_cast<std::size_t>(tile);
      if (!timed[idx]) continue;
      if (!tiles_field.empty()) tiles_field += ",";
      tiles_field += std::to_string(tile) + ":" + FormatMs(median_ms[idx]);
    }
    if (tiles_field.empty()) tiles_field = "none";
    std::string skipped_field;
    for (int tile = 0; tile < kDenseTileCount; ++tile) {
      const std::size_t idx = static_cast<std::size_t>(tile);
      if (eligible[idx] || skipped[idx].empty()) continue;
      if (!skipped_field.empty()) skipped_field += ",";
      skipped_field += std::to_string(tile) + ":" + skipped[idx];
    }
    if (skipped_field.empty()) skipped_field = "none";
    std::fprintf(stderr,
                 "FP4_DENSE_TILE m=%zu k=%zu type=%d batch=%zu default=%d "
                 "tiles=%s skipped=%s winner=%d ms=%.3f source=measured "
                 "model=%s\n",
                 m, k, fast ? 101 : 100, batch, default_tile,
                 tiles_field.c_str(), skipped_field.c_str(), winner, total_ms,
                 state.model_sha.empty() ? "none" : state.model_sha.c_str());
    std::fflush(stderr);
    state.tiles[key] = winner;
    (void)state.logged.insert(key);
    if (state.cache_enabled) {
      WriteDenseTileCache(state.cache_path, state.device, state.model_sha,
                          state.tiles);
    }
    return winner;
  } catch (...) {
    std::fprintf(stderr,
                 "FP4_DENSE_TILE m=%zu k=%zu type=%d batch=%zu default=%d "
                 "tiles=none skipped=all:exception winner=%d ms=0.000 "
                 "source=error model=%s\n",
                 m, k, fast ? 101 : 100, batch, default_tile, default_tile,
                 state.model_sha.empty() ? "none" : state.model_sha.c_str());
    std::fflush(stderr);
    return default_tile;
  }
}

// Off unless the switch is set to "1": the down product of a prompt puts two
// row tiles in one group. Which form is faster depends on the machine: the
// power limit, and how much each fetch from the memory costs. `superroc tune`
// measures it. Read once.
bool DownPairsOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FP4_DOWN_PAIRS");
    return e != nullptr && std::strcmp(e, "1") == 0;
  }();
  return on;
}

// Measured launch orders for the dense 6656-hidden shapes on the
// register tile (every order returns the same bits); 1 elsewhere. They
// were timed as whole sets inside real prompt passes of 2048 and 4096
// rows: what one projection leaves in the cache changes the time of the
// next, so a sweep of a single projection picks other values.
std::uint32_t RegWOrder(std::size_t batch, std::size_t m, std::size_t k,
                        std::uint32_t order) {
  if (order != kTokGroupDefault) {
    return order;
  }
  if (m == 4096 && k == 6656) return 8u;
  if (m == 19968 && k == 6656) return batch >= 2048 ? 6u : 8u;
  if (m == 6656 && k == 19968) return DownPairsOn() ? 6u | kRowTilePairs : 6u;
  return 1u;
}

/// Starts the register-weight kernel in the form `order` names: one row tile
/// a group, or two of them that share the fetch of the activations (not with
/// the SwiGLU epilogue).
template<bool kSwiGLU, bool kPartial>
void LaunchRegW(bool fast, std::uint32_t order, const void* w, const __half* x,
                float* y, std::size_t batch, std::size_t m, std::size_t k,
                hipStream_t stream, const float* gate, __half* y16,
                std::size_t row_k) {
  const bool pairs = !kSwiGLU && (order & kRowTilePairs) != 0;
  const unsigned rows = pairs ? 512 : 256;
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>((m + rows - 1) / rows));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(rows), 0, stream, w, x, y, batch,
                       m, k, order, gate, y16, row_k);
  };
  if constexpr (!kSwiGLU) {
    if (pairs) {
      fast ? launch((Fp4RegWF16GemmKernel<true, false, kPartial, 2>))
           : launch((Fp4RegWF16GemmKernel<false, false, kPartial, 2>));
      return;
    }
  }
  fast ? launch((Fp4RegWF16GemmKernel<true, kSwiGLU, kPartial>))
       : launch((Fp4RegWF16GemmKernel<false, kSwiGLU, kPartial>));
}
}  // namespace

// On unless the switch is set to "0". Read once.
bool Fp4ShortRowsOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FP4_SHORT_ROWS");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  return on;
}

bool TryPackedShortRows(const void* w, const void* x, float* y, std::size_t n,
                        std::size_t m, std::size_t k, bool fast, hipStream_t stream) {
  return TryShortRows(Entry::kPacked, w, static_cast<const __half*>(x), y,
                      n, m, k, fast, stream, k);
}

void PackedShortReference(const void* w, const void* x, float* y, std::size_t n,
                          std::size_t m, std::size_t k, bool fast, hipStream_t stream) {
  if (!fast) return W8A8ShortReference(w, x, y, n, m, k, stream);
  const dim3 grid((n + 63) / 64, (m + 127) / 128);
  hipLaunchKernelGGL((Fp4Int8GemmKernel<128, 64, 4, 4, 2, true>), grid,
                     dim3(256), 0, stream, w, x, y, n, m, k);
}

std::vector<ShortRowsRule> Fp4ShortRowsRules() {
  std::vector<ShortRowsRule> rules;
  for (const auto& row : kShortRows)
    rules.push_back(row.rule);
  return rules;
}

std::uint32_t Fp4RegWLaunchOrder(std::size_t batch, std::size_t m,
                                 std::size_t k) {
  return RegWOrder(batch, m, k, kTokGroupDefault);
}

bool Fp4DenseLaneGemmTakes(std::size_t batch, std::size_t m, std::size_t k) {
  return batch > Fp4DenseShortTokens() && LaneGemmTakes(batch, m, k);
}

// The Qwen 27B long-prompt lane route: the widest product it takes. Its groups
// read the weights in many places at once. Where an IOMMU stands before the
// GPU, products of 17,408 columns lose by that (24 instead of 17 ms, 31 with
// pages of 4 KiB) and keep the large tile; products of up to 6,144 columns win
// everywhere. SUPERROC_QWEN_FP4_LANE=0 turns the route off, 1 gives it every
// width, a larger number (6144) is the widest product it takes.
std::size_t QwenFp4LaneMostColumns() {
  static const std::size_t most = []() -> std::size_t {
    constexpr std::size_t kAll = std::numeric_limits<std::size_t>::max();
    const char* v = std::getenv("SUPERROC_QWEN_FP4_LANE");
    if (v != nullptr && std::strcmp(v, "0") == 0)
      return 0;
    if (v != nullptr && std::strcmp(v, "1") == 0)
      return kAll;
    if (const auto columns = v == nullptr ? 0 : std::strtoull(v, nullptr, 10);
        columns > 1)
      return columns;
    int device = 0;
    char bus[32] = {};
    const bool direct =
        hipGetDevice(&device) == hipSuccess &&
        hipDeviceGetPCIBusId(bus, sizeof(bus), device) == hipSuccess &&
        superroc::hip::ReadGpuIommu(superroc::hip::GpuDeviceDir(bus)) ==
            superroc::hip::GpuIommu::kOff;
    return direct ? kAll : 6144;
  }();
  return most;
}

// The order in which the groups of a launch start (GridTile): four token tiles
// walk the row tiles together, eight for the pair, so they read the same
// weights at the same time. One token tile at a time holds five times as many
// weight pages open. Timed as whole prompts, with an IOMMU and without.
// SUPERROC_QWEN_FP4_LANE_ORDER=WIDE,NARROW,PAIR sets it for products beyond
// 6,144 columns, for narrower ones and for the pair.
static std::uint32_t QwenFp4LaneOrder(std::size_t k, bool pair) {
  static const auto orders = [] {
    std::array<unsigned, 3> o{4, 4, 8};
    if (const char* v = std::getenv("SUPERROC_QWEN_FP4_LANE_ORDER")) {
      (void)std::sscanf(v, "%u,%u,%u", &o[0], &o[1], &o[2]);
    }
    return o;
  }();
  return orders[pair ? 2 : k > 6144 ? 0 : 1];
}

// Shapes the Qwen large tile takes today: batch >= 512, m a multiple
// of m_align (256 alone, 128 for the pair) and k of 256, gfx1151.
// Singles also need m >= 1024, where the large tile starts for FP4;
// the pair kernel is the large tile at any m.
static bool QwenFp4LaneTakes(std::size_t batch, std::size_t m, std::size_t k,
                             std::size_t m_align) {
  return k <= QwenFp4LaneMostColumns() && LaneGemmEnabled() && batch >= 512 &&
         batch != 0 && m != 0 && k != 0 && m % m_align == 0 && k % 256 == 0;
}

bool QwenFp4LaneStoreGemm(const void* w, const __half* x, float* y,
                          std::size_t batch, std::size_t m, std::size_t k,
                          bool fast, hipStream_t stream) {
  if (m < 1024 || !QwenFp4LaneTakes(batch, m, k, 256)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(
        kernel_fn, grid, dim3(kThreads), 0, stream, w, w, x, y, nullptr,
        nullptr, static_cast<std::uint32_t>(batch),
        static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(k),
        static_cast<std::uint32_t>(m), 0U, 0U, QwenFp4LaneOrder(k, false),
        static_cast<std::uint32_t>(k));
  };
  fast
      ? launch(
            (Fp4LaneGemmKernel<LaneGemmOut::kDense, true, true, false, true>))
      : launch((
            Fp4LaneGemmKernel<LaneGemmOut::kDense, false, false, false, true>));
  return true;
}

bool QwenFp4LaneHalfGemm(const void* w, const __half* x, __half* y,
                         std::size_t batch, std::size_t m, std::size_t k,
                         bool fast, hipStream_t stream) {
  if (m < 1024 || !QwenFp4LaneTakes(batch, m, k, 256)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(
        kernel_fn, grid, dim3(kThreads), 0, stream, w, w, x,
        reinterpret_cast<float*>(y), nullptr, nullptr,
        static_cast<std::uint32_t>(batch), static_cast<std::uint32_t>(m),
        static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(m), 0U, 0U,
        QwenFp4LaneOrder(k, false), static_cast<std::uint32_t>(k));
  };
  fast
      ? launch((Fp4LaneGemmKernel<LaneGemmOut::kHalf, true, true, false, true>))
      : launch(
            (Fp4LaneGemmKernel<LaneGemmOut::kHalf, false, false, false, true>));
  return true;
}

bool QwenFp4LaneResidualGemm(const void* w, const __half* x, float* y,
                             std::size_t batch, std::size_t m, std::size_t k,
                             bool fast, hipStream_t stream) {
  if (m < 1024 || !QwenFp4LaneTakes(batch, m, k, 256)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(
        kernel_fn, grid, dim3(kThreads), 0, stream, w, w, x, y, nullptr,
        nullptr, static_cast<std::uint32_t>(batch),
        static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(k),
        static_cast<std::uint32_t>(m), 0U, 0U, QwenFp4LaneOrder(k, false),
        static_cast<std::uint32_t>(k));
  };
  fast
      ? launch((
            Fp4LaneGemmKernel<LaneGemmOut::kResidual, true, true, false, true>))
      : launch((Fp4LaneGemmKernel<LaneGemmOut::kResidual, false, false, false,
                                  true>));
  return true;
}

bool QwenFp4LanePairGemm(const void* gate, const void* up, const __half* x,
                         __half* y, std::size_t batch, std::size_t m,
                         std::size_t k, bool fast, hipStream_t stream) {
  if (!QwenFp4LaneTakes(batch, m, k, 128)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 128));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(kThreads), 0, stream, gate, up, x,
                       y, static_cast<std::uint32_t>(batch),
                       static_cast<std::uint32_t>(m),
                       static_cast<std::uint32_t>(k), QwenFp4LaneOrder(k, true),
                       static_cast<std::uint32_t>(k));
  };
  fast ? launch((Fp4LanePairGemmKernel<true, true>))
       : launch((Fp4LanePairGemmKernel<false, true>));
  return true;
}

bool Fp4RegWF16Gemm(const void* w, const __half* x, float* out,
                    std::size_t batch, std::size_t m, std::size_t k, bool fast,
                    hipStream_t stream, std::uint32_t order) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  if (TryShortRows(Entry::kRegister, w, x, out, batch, m, k, fast, stream, k))
    return true;
  const std::uint32_t tg = RegWOrder(batch, m, k, order);
  if (PartialTokenTile(batch)) {
    LaunchRegW<false, true>(fast, tg, w, x, out, batch, m, k, stream, nullptr,
                            nullptr, 0);
  } else {
    LaunchRegW<false, false>(fast, tg, w, x, out, batch, m, k, stream, nullptr,
                             nullptr, 0);
  }
  return true;
}

bool Fp4RegWF16GemmPart(const void* w, std::size_t row_k, const __half* x,
                        float* out, std::size_t batch, std::size_t m,
                        std::size_t k, bool fast, hipStream_t stream,
                        std::uint32_t order) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0 || row_k % 32 != 0 ||
      row_k < k) {
    return false;
  }
  // The order of the whole matrix is the best one for its parts too.
  const std::uint32_t tg = RegWOrder(batch, m, row_k, order);
  LaunchRegW<false, false>(fast, tg, w, x, out, batch, m, k, stream, nullptr,
                           nullptr, row_k);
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
  if (TryShortRows(Entry::kSwiGlu, w, x, nullptr, batch, m, k, fast, stream, k,
                   gate, out)) {
    return true;
  }
  const std::uint32_t tg = RegWOrder(batch, m, k, order);
  if (PartialTokenTile(batch)) {
    LaunchRegW<true, true>(fast, tg, w, x, nullptr, batch, m, k, stream, gate,
                           out, 0);
  } else {
    LaunchRegW<true, false>(fast, tg, w, x, nullptr, batch, m, k, stream, gate,
                            out, 0);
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
                                                  stream, 1u, k);
    case 1:
      return LaunchFp4DenseF16<256, 128, 1, 4, 2>(w, x, out, batch, m, k, fast,
                                                  stream, 1u, k);
    case 2:
      return LaunchFp4DenseF16<64, 128, 2, 2, 4>(w, x, out, batch, m, k, fast,
                                                 stream, 1u, k);
    case 3:
      return LaunchFp4DenseF16<128, 64, 4, 4, 2>(w, x, out, batch, m, k, fast,
                                                 stream, 1u, k);
    default:
      return false;
  }
}

std::size_t Fp4DenseShortTokens() {
  static const std::size_t tokens = [] {
    const char* e = std::getenv("SUPERROC_FP4_DENSE_SHORT");
    return e == nullptr ? std::size_t{128}
                        : static_cast<std::size_t>(std::strtoul(e, nullptr, 10));
  }();
  return tokens;
}

// The measured launch order of the dense shapes: 1, where one token tile walks
// every row tile, except for a hidden size of 5,376. There four token tiles
// side by side share each weight tile and take 6 % less time from 512 tokens
// on; two, three, six and the one-way walk are slower or equal. The narrower
// models show no difference.
static std::uint32_t DenseOrder(std::size_t batch, std::size_t m, std::size_t k) {
  return batch >= 384 && (m == 5376 || k == 5376) ? 4U : 1U;
}

bool Fp4DenseF16Gemm(const void* w, const __half* x, float* out,
                     std::size_t batch, std::size_t m, std::size_t k, bool fast,
                     hipStream_t stream, std::uint32_t order,
                     std::size_t x_stride) {
  if (x_stride == 0)
    x_stride = k;
  static const bool kNarrowWide = [] {
    const char* e = std::getenv("SUPERROC_Q4_NARROW_WIDE");
    if (e != nullptr && std::strcmp(e, "1") == 0) {
      std::fprintf(stderr,
                   "SUPERROC_Q4_NARROW_WIDE 1 (narrow FP4 prompt projections on the wide tile)\n");
      return true;
    }
    return false;
  }();
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0 || x_stride < k ||
      x_stride % 8 != 0) {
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
    order = kEnvOrder != kTokGroupDefault ? kEnvOrder
                                          : DenseOrder(batch, m, k);
  }
  if (batch <= Fp4DenseShortTokens()) {
    if (TryShortRows(Entry::kDense, w, x, out, batch, m, k, fast, stream,
                     x_stride))
      return true;
    return LaunchFp4DenseF16ByIndex(2, w, x, out, batch, m, k, fast, stream,
                                    order, x_stride);
  }
  if (LaneGemmTakes(batch, m, k)) {
    LaunchLaneGemm<LaneGemmOut::kDense>(w, x, out, nullptr, batch, m, k, fast,
                                        stream, order, x_stride);
    return true;
  }
  const int default_tile = DefaultDenseTile(kNarrowWide, batch, m, k);
  int tile = default_tile;
  if (batch >= 96) {
    tile = DecideDenseTile(w, x, out, batch, m, k, fast, order, default_tile,
                           stream, x_stride);
  }
  return LaunchFp4DenseF16ByIndex(tile, w, x, out, batch, m, k, fast, stream,
                                  order, x_stride);
}



bool Fp4DenseHalfGemm(const void* w, const __half* x, __half* out,
                      std::size_t batch, std::size_t m, std::size_t k,
                      bool fast, hipStream_t stream) {
  if (!LaneGemmTakes(batch, m, k)) {
    return false;
  }
  LaunchLaneGemm<LaneGemmOut::kHalf>(w, x, reinterpret_cast<float*>(out),
                                     nullptr, batch, m, k, fast, stream, 1u,
                                     k);
  return true;
}

bool Fp4SplitF16Gemm(const void* w, const __half* x, float* q, float* gate,
                     std::size_t batch, std::size_t m, std::size_t k,
                     bool fast, hipStream_t stream, std::uint32_t order,
                     std::size_t x_stride) {
  if (x_stride == 0)
    x_stride = k;
  if (batch < 96 || x_stride < k || x_stride % 8 != 0 ||
      !((m == 12288 && k == 2560) || (m == 8192 && k == 2048))) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / 256));
  const std::uint32_t tg = order == kTokGroupDefault ? 1u : order;
  if (LaneGemmTakes(batch, m, k)) {
    LaunchLaneGemm<LaneGemmOut::kSplit>(w, x, q, gate, batch, m, k, fast,
                                        stream, tg, x_stride);
    return true;
  }
  if (fast) {
    hipLaunchKernelGGL((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, true>), grid,
                       dim3(kThreads), 0, stream, w, x, q, gate, batch, m, k,
                       tg, static_cast<std::uint32_t>(x_stride));
  } else {
    hipLaunchKernelGGL((Fp4SplitF16GemmKernel<256, 128, 2, 8, 1, false>), grid,
                       dim3(kThreads), 0, stream, w, x, q, gate, batch, m, k,
                       tg, static_cast<std::uint32_t>(x_stride));
  }
  return true;
}

bool Fp4DenseRegF16Gemm(const void* w, const __half* x, float* out,
                        std::uint32_t n_tokens, std::uint32_t m,
                        std::uint32_t k, bool fast, hipStream_t stream,
                        bool plain, std::uint32_t order,
                        std::uint32_t x_stride, bool half_out) {
  if (x_stride == 0)
    x_stride = k;
  if (x_stride < k || x_stride % 8 != 0)
    return false;
  if (out == nullptr || n_tokens == 0u || (n_tokens % 128u) != 0u ||
      (m % 256u) != 0u || (k % 256u) != 0u) {
    return false;
  }
  if (plain && LaneGemmTakes(n_tokens, m, k)) {
    if (half_out)
      LaunchLaneGemm<LaneGemmOut::kHalf>(w, x, out, nullptr, n_tokens, m, k,
                                         fast, stream, order, x_stride);
    else
      LaunchLaneGemm<LaneGemmOut::kDense>(w, x, out, nullptr, n_tokens, m, k,
                                          fast, stream, order, x_stride);
    return true;
  }
  if (half_out)
    return false;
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
                       order, x_stride);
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
                   std::uint32_t checkpoint2_tokens, std::uint32_t order,
                   std::uint32_t x_stride, bool channels_only) {
  if (x_stride == 0)
    x_stride = k;
  if (x_stride < k || x_stride % 8 != 0)
    return false;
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
  const dim3 grid((n_tokens + 127) / 128,
                  (channels_only ? channels : m) / (small ? 128 : 256));
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(kThreads), 0, stream, w0, w1, x,
                       qkvz, std::size_t{n_tokens}, std::size_t{m},
                       std::size_t{k}, conv_w, convolved, checkpoint_tokens,
                       checkpoint2_tokens, order, x_stride);
  };
  const bool lane = LaneGemmTakes(n_tokens, m, k);
  const auto launch_lane = [&](auto kernel_fn) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(kThreads), 0, stream, w0, w1, x,
                       qkvz, convolved, conv_w, n_tokens, m, k, channels,
                       checkpoint_tokens, checkpoint2_tokens, order, x_stride);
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
    } else if (lane) {
      launch_lane(Fp4LaneGemmKernel<LaneGemmOut::kConv, false, false>);
    } else {
      launch(Fp4SsmF16GemmKernel<256, 128, 2, 8, 1, false, false, 8192, 8192>);
    }
  } else if (!fast_gate) {
    return false;  // the 16384-row geometry keeps its type-101 gate
  } else if (lane) {
    if (fast_qkv) {
      launch_lane(Fp4LaneGemmKernel<LaneGemmOut::kConv, true, true>);
    } else {
      launch_lane(Fp4LaneGemmKernel<LaneGemmOut::kConv, false, true>);
    }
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
      {"lane-dense-f", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kDense, false, false>},
      {"lane-dense-t", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kDense, true, true>},
      {"lane-own-dense-f",
       (const void*)Fp4LaneGemmKernel<LaneGemmOut::kDense, false,
                                      false, false, true>},
      {"lane-own-dense-t",
       (const void*)Fp4LaneGemmKernel<LaneGemmOut::kDense, true,
                                      true, false, true>},
      {"lane-own-half-f",
       (const void*)Fp4LaneGemmKernel<LaneGemmOut::kHalf, false,
                                      false, false, true>},
      {"lane-own-half-t",
       (const void*)Fp4LaneGemmKernel<LaneGemmOut::kHalf, true,
                                      true, false, true>},
      {"lane-own-res-f",
       (const void*)Fp4LaneGemmKernel<LaneGemmOut::kResidual,
                                      false, false, false, true>},
      {"lane-own-res-t",
       (const void*)Fp4LaneGemmKernel<LaneGemmOut::kResidual,
                                      true, true, false, true>},
      {"lane-pair-f", (const void*)Fp4LanePairGemmKernel<false, true>},
      {"lane-pair-t", (const void*)Fp4LanePairGemmKernel<true, true>},
      {"lane-half-f", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kHalf, false, false>},
      {"lane-half-t", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kHalf, true, true>},
      {"lane-split-f", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kSplit, false, false>},
      {"lane-split-t", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kSplit, true, true>},
      {"lane-conv-ff", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kConv, false, false>},
      {"lane-conv-ft", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kConv, false, true>},
      {"lane-conv-tt", (const void*)Fp4LaneGemmKernel<LaneGemmOut::kConv, true, true>},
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
