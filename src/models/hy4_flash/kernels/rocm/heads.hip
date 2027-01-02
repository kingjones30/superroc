#include <cmath>
#include <cstdint>
#include <type_traits>

#include "src/core/amd/wmma.hpp"
#include "src/models/hy4_flash/kernels/rocm/heads.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

// Waves of a block hand data to each other through LDS only, so the barrier
// needs no invalidate of the global read cache.
__device__ __forceinline__ __attribute__((convergent)) void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// One Q8_0 block (a half scale, 32 signed bytes) to 32 halves. A byte with its
// sign bit turned is a level 0..255: 1024 + level is a half with that byte as
// its low bits, and the one fused step (level * d - 128 d) rounds once.
__device__ __forceinline__ void Q8BlockToHalves(const std::uint32_t words[8],
                                                __half d, __half2 h[16]) {
  constexpr std::uint32_t kHalf1024 = 0x64646464U;
  const __half2 magic = __float2half2_rn(-1024.0F);
  const __half2 scale = __float2half2_rn(__half2float(d));
  const __half2 bias = __float2half2_rn(-128.0F * __half2float(d));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t levels = words[i] ^ 0x80808080U;
    const std::uint32_t lo =
        __builtin_amdgcn_perm(levels, kHalf1024, 0x01050004U);
    const std::uint32_t hi =
        __builtin_amdgcn_perm(levels, kHalf1024, 0x03070206U);
    h[2 * i] =
        __hfma2(__hadd2(__builtin_bit_cast(__half2, lo), magic), scale, bias);
    h[2 * i + 1] =
        __hfma2(__hadd2(__builtin_bit_cast(__half2, hi), magic), scale, bias);
  }
}

/// Pair i uses t, h or w as the header lists: h on 1,4,..,28 and w on
/// 2,5,..,29; every other pair, 30 and 31 included, uses t.
__device__ __forceinline__ float RopePos(const std::int32_t* pos, int pair) {
  if (pair >= 1 && pair <= 28 && (pair % 3) == 1) {
    return static_cast<float>(pos[1]);
  }
  if (pair >= 2 && pair <= 29 && (pair % 3) == 2) {
    return static_cast<float>(pos[2]);
  }
  return static_cast<float>(pos[0]);
}

__device__ __forceinline__ void RotatePair(float x0, float x1, float pos,
                                           float theta, int pair, float* y0,
                                           float* y1) {
  const float freq = powf(
      theta, -2.0f * static_cast<float>(pair) / static_cast<float>(kMlaRope));
  const float angle = pos * freq;
  float s = 0.0f;
  float c = 0.0f;
  sincosf(angle, &s, &c);
  *y0 = x0 * c - x1 * s;
  *y1 = x1 * c + x0 * s;
}

__device__ __forceinline__ __half ToHalf(float v) {
  return __float2half_rn(v);
}

__device__ __forceinline__ __half ToHalf(__half v) {
  return v;
}

// y[t][h][0..m) = W[h][m][k] . x[t][h][0..k) for the Q8_0 matrix of every
// head, times sigmoid(gate[t][h][row]) when kGated, with the rotated tail of
// the queries when kRope. InT is the token side element type (floats:
// 256 bytes a lane; halves: 128 bytes a lane); OutT is the row element type
// (halves for the queries, floats for the gated values).
//
// A block takes one head, 256 of its rows and BN tokens; eight waves of 32
// rows each multiply 16 x 16 tiles over stages of two blocks of 32 columns.
// The grid is (token tile, head, row tile) with the token tile fastest, so
// the 256 x k tile of the head (52 KB for the queries, 136 KB for the
// values) stays in the cache while all token tiles use it.
template<int BN, int BM, int kBlock, typename InT, typename OutT, bool kGated>
__launch_bounds__(kBlock) __global__
    void HeadGemmKernel(const std::uint8_t* __restrict__ w,
                        const InT* __restrict__ x,
                        const float* __restrict__ gate, OutT* __restrict__ out,
                        std::uint32_t tokens, std::uint32_t heads, int m, int k,
                        std::uint32_t x_stride, std::uint32_t out_stride) {
  constexpr int BK = 2;
  constexpr int kWaves = kBlock / 32;
  constexpr int kWaveRowTiles = BM / 16 / kWaves;
  constexpr int kTokTiles = BN / 16;
  constexpr int kAPer = BM * BK / kBlock;
  constexpr int kBThreads = BN;
  static_assert(BN % 16 == 0 && kBThreads <= kBlock);
  static_assert(kWaveRowTiles == 1 || kWaveRowTiles == 2);
  static_assert(kBlock == 256 || kBlock == 512);
  constexpr int kBlockBytes = 34;
  constexpr int kScratchStride = 36;

  constexpr int kStage = BK * (BM + BN) * 4;
  constexpr int kTurn = kWaves * 16 * kScratchStride / 4;
  __shared__
      __attribute__((aligned(16))) uint4 s_lds[kStage < kTurn ? kTurn : kStage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + (BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const std::uint32_t t_block = blockIdx.x * BN;
  const std::uint32_t head = blockIdx.y;
  const int r_block = static_cast<int>(blockIdx.z) * BM;
  const int num_kb = k / 32;

  const std::uint8_t* mat =
      w + static_cast<std::size_t>(head) * static_cast<std::size_t>(m) *
              static_cast<std::size_t>(num_kb) * kBlockBytes;
  const std::uint8_t* a_ptr[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    a_ptr[p] =
        mat + static_cast<std::size_t>(r_block + (((p * kBlock) + tid) / BK)) *
                  static_cast<std::size_t>(num_kb) * kBlockBytes;
  }
  const std::uint32_t my_tok = t_block + static_cast<std::uint32_t>(tid);
  const InT* b_ptr =
      tid < kBThreads && my_tok < tokens
          ? x + (static_cast<std::size_t>(my_tok) * heads + head) * x_stride
          : nullptr;

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  // Plain blocks, no lambdas: the stage buffers die at the closing brace
  // and lend their registers to the next stage.
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    {
      // Matrix side as it is: Q8BlockToHalves into s_a.
      const std::uint8_t* blk[kAPer];
#pragma unroll
      for (int p = 0; p < kAPer; ++p) {
        blk[p] = a_ptr[p] + (kb0 + (((p * kBlock) + tid) % BK)) * kBlockBytes;
      }
#pragma unroll
      for (int p = 0; p < kAPer; ++p) {
        const int idx = (p * kBlock) + tid;
        __half2 h[16];
        __half d = __half(0.0F);
        __builtin_memcpy(&d, blk[p], 2);
        std::uint32_t words[8];
        __builtin_memcpy(words, blk[p] + 2, 32);
        Q8BlockToHalves(words, d, h);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v;
          __builtin_memcpy(&v, &h[4 * c], 16);
          s_a[idx % BK][idx / BK][swizzle(idx / BK, c)] = v;
        }
      }
    }
    {
      // Token side: 64 values a lane, two planes of 32, turned into halves
      // straight into s_b. Sixteen-wide vector loads: one L2 line each.
      if (tid < kBThreads) {
        InT b_in[16];
        __half b_half[16];
#pragma unroll
        for (int p = 0; p < BK; ++p) {
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            if (b_ptr != nullptr) {
              __builtin_memcpy(b_in, b_ptr + ((kb0 + p) * 32 + q * 16),
                               sizeof(b_in));
            } else {
#pragma unroll
              for (int c = 0; c < 16; ++c) {
                b_in[c] = static_cast<InT>(0);
              }
            }
#pragma unroll
            for (int c = 0; c < 16; ++c) {
              b_half[c] = ToHalf(b_in[c]);
            }
            uint4 v0;
            uint4 v1;
            __builtin_memcpy(&v0, &b_half[0], 16);
            __builtin_memcpy(&v1, &b_half[8], 16);
            s_b[p][tid][swizzle(tid, 2 * q)] = v0;
            s_b[p][tid][swizzle(tid, 2 * q + 1)] = v1;
          }
        }
      }
    }
    LdsBarrier();
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (((wave * kWaveRowTiles) + i) * 16) + sub;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          c[q] = s_a[kb][row][swizzle(row, q)];
        }
        __builtin_memcpy(&a_lo[i], &c[0], 32);
        __builtin_memcpy(&a_hi[i], &c[2], 32);
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const int t = (j * 16) + sub;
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
          acc[i][j] = WmmaF16(a_lo[i], b_lo, acc[i][j]);
          acc[i][j] = WmmaF16(a_hi[i], b_hi, acc[i][j]);
        }
      }
    }
    LdsBarrier();
  }

  // Turn each pair of tiles through LDS: a lane then owns 16 rows of a token.
  // With one row tile a wave (BM 128) the first half of the lanes writes;
  // the barriers stay wave-wide.
  static_assert(kWaveRowTiles == 1 || kWaveRowTiles == 2);
  float* scratch =
      reinterpret_cast<float*>(s_lds) + (wave * 16 * kScratchStride);
  const int tok_l = kWaveRowTiles == 2 ? (lane >> 1) : sub;
  const int row_l = kWaveRowTiles == 2 ? ((lane & 1) * 16) : 0;
  const int r0 = r_block + (wave * kWaveRowTiles * 16) + row_l;
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        scratch[(sub * kScratchStride) + (i * 16) + (2 * l) + half_id] =
            acc[i][j][l];
      }
    }
    __builtin_amdgcn_wave_barrier();
    const std::uint32_t tok =
        t_block + static_cast<std::uint32_t>(j * 16 + tok_l);
    if (tok < tokens && (kWaveRowTiles == 2 || half_id == 0)) {
      const std::uint32_t at = tok * heads + head;
      const auto* src = reinterpret_cast<const float4*>(
          scratch + (tok_l * kScratchStride) + row_l);
      if constexpr (kGated) {
        // Scalar gate: one live row value and one sigmoid at a time.
        float* dst = out + static_cast<std::size_t>(at) * out_stride + r0;
        const float* s = scratch + (tok_l * kScratchStride) + row_l;
        const float* gg = gate + static_cast<std::size_t>(at) * out_stride + r0;
#pragma unroll
        for (int v = 0; v < 16; ++v) {
          const float z = gg[v];
          dst[v] = s[v] * (1.0F / (1.0F + expf(-z)));
        }
      } else {
        __half* base = out + at * out_stride + r0;
        auto* dst = reinterpret_cast<__half2*>(base);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const float4 y = src[v];
          dst[2 * v] = __floats2half2_rn(y.x, y.y);
          dst[2 * v + 1] = __floats2half2_rn(y.z, y.w);
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// The rotated tail of the queries with halves out. A lane is one pair: its
// angle is worked out once a token and used for all heads. Kept as a second
// kernel: the fused turn recomputes every angle for every head, and the
// table of all pairs beside the stage does not fit in local memory.
__global__ void MlaHeadRopeKernel(const float* __restrict__ q,
                                  const std::int32_t* __restrict__ pos,
                                  float theta, std::uint32_t heads,
                                  __half* __restrict__ out) {
  const std::uint32_t t = blockIdx.x;
  const int pair = static_cast<int>(threadIdx.x) & 31;
  const float freq = powf(
      theta, -2.0f * static_cast<float>(pair) / static_cast<float>(kMlaRope));
  float s = 0.0f;
  float c = 0.0f;
  sincosf(RopePos(pos + static_cast<std::size_t>(t) * 3, pair) * freq, &s, &c);
  for (std::uint32_t h = threadIdx.x / 32; h < heads; h += blockDim.x / 32) {
    const std::size_t at = static_cast<std::size_t>(t) * heads + h;
    const float x0 = q[at * kMlaHeadDim + kMlaNope + 2 * pair];
    const float x1 = q[at * kMlaHeadDim + kMlaNope + 2 * pair + 1];
    out[at * kMlaRow + kMlaLatent + 2 * pair] =
        __float2half_rn(x0 * c - x1 * s);
    out[at * kMlaRow + kMlaLatent + 2 * pair + 1] =
        __float2half_rn(x1 * c + x0 * s);
  }
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

template<int BN, int BM, int kBlock>
bool HeadQueries(const void* k_b, const float* q, const std::int32_t* pos,
                 float theta, std::uint32_t heads, __half* query,
                 std::uint32_t tokens, hipStream_t stream) {
  if (k_b == nullptr || q == nullptr || pos == nullptr || query == nullptr) {
    return false;
  }
  if (heads != 32 && heads != 64) {
    return false;
  }
  if (tokens < 9 || tokens > 2048) {
    return false;
  }
  const auto* bytes = static_cast<const std::uint8_t*>(k_b);
  const dim3 grid((tokens + BN - 1) / BN, heads, kMlaLatent / BM);
  hipLaunchKernelGGL((HeadGemmKernel<BN, BM, kBlock, float, __half, false>),
                     grid, dim3(kBlock), 0, stream, bytes, q, nullptr, query,
                     tokens, heads, static_cast<int>(kMlaLatent),
                     static_cast<int>(kMlaNope), kMlaHeadDim, kMlaRow);
  const bool gemm = Launched(hipPeekAtLastError());
  hipLaunchKernelGGL(MlaHeadRopeKernel, dim3(tokens), dim3(kThreads), 0, stream,
                     q, pos, theta, heads, query);
  return Launched(hipPeekAtLastError()) && gemm;
}

template<int BN, int BM, int kBlock>
bool HeadValues(const void* v_b, const __half* lat, const float* gate,
                std::uint32_t heads, float* out, std::uint32_t tokens,
                hipStream_t stream) {
  if (v_b == nullptr || lat == nullptr || gate == nullptr || out == nullptr) {
    return false;
  }
  if (heads != 32 && heads != 64) {
    return false;
  }
  if (tokens < 9 || tokens > 2048) {
    return false;
  }
  const auto* bytes = static_cast<const std::uint8_t*>(v_b);
  const dim3 grid((tokens + BN - 1) / BN, heads, kMlaHeadDim / BM);
  hipLaunchKernelGGL((HeadGemmKernel<BN, BM, kBlock, __half, float, true>),
                     grid, dim3(kBlock), 0, stream, bytes, lat, gate, out,
                     tokens, heads, static_cast<int>(kMlaHeadDim),
                     static_cast<int>(kMlaLatent), kMlaLatent, kMlaHeadDim);
  return Launched(hipPeekAtLastError());
}

}  // namespace

// One 512-lane block per (token tile, head, row tile): 16 waves share the
// 256 x 128 tile with 64 vector registers of sums a lane, under 200 vector
// registers with no scratch memory. The 256-lane form is 3 to 5% faster
// but needs 211/233 vector registers.
bool MlaHeadQueries(const void* k_b, const float* q, const std::int32_t* pos,
                    float theta, std::uint32_t heads, __half* query,
                    std::uint32_t tokens, hipStream_t stream) {
  return HeadQueries<128, 256, 512>(k_b, q, pos, theta, heads, query, tokens,
                                    stream);
}

bool MlaHeadValues(const void* v_b, const __half* lat, const float* gate,
                   std::uint32_t heads, float* out, std::uint32_t tokens,
                   hipStream_t stream) {
  return HeadValues<128, 256, 512>(v_b, lat, gate, heads, out, tokens, stream);
}

// One thread turns one half into a float.
__global__ void MlaCastHalvesKernel(const __half* __restrict__ in,
                                    float* __restrict__ out, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = __half2float(in[i]);
  }
}

bool MlaHalvesToFloat(const __half* in, float* out, std::uint32_t n,
                      hipStream_t stream) {
  if (in == nullptr || out == nullptr || n == 0) {
    return false;
  }
  constexpr std::uint32_t kBlock = 256;
  hipLaunchKernelGGL(MlaCastHalvesKernel, dim3((n + kBlock - 1) / kBlock),
                     dim3(kBlock), 0, stream, in, out, n);
  return Launched(hipPeekAtLastError());
}

}  // namespace superroc::models::hy4_flash::rocm
