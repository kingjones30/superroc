#include <cmath>
#include <cstdint>

#include "src/core/amd/wmma.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kTile = 16;
constexpr float kAttnScale = 1.0f / 16.0f;
constexpr float kRmsEps = 1e-5f;

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ float WaveSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

__device__ __forceinline__ float WaveMax(float v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor(v, offset));
  }
  return v;
}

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
  const int waves = static_cast<int>(blockDim.x / warpSize);
  for (int w = 0; w < waves; ++w) {
    total += shared[w];
  }
  return total;
}

__device__ __forceinline__ float BlockMax(float v, float* shared) {
  v = WaveMax(v);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float best = shared[0];
  const int waves = static_cast<int>(blockDim.x / warpSize);
  for (int w = 1; w < waves; ++w) {
    best = fmaxf(best, shared[w]);
  }
  return best;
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

__host__ __device__ __forceinline__ int TypeCode(core::GgmlType type) {
  return static_cast<int>(static_cast<std::uint16_t>(type));
}

__host__ __device__ __forceinline__ bool TypeOk(core::GgmlType type) {
  const int code = TypeCode(type);
  return code == SUPERROC_FP4_Q8_0 || code == SUPERROC_FP4_Q4_0_ROCMFP4 ||
         code == SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
}

__device__ __forceinline__ std::size_t RowBytes(core::GgmlType type, int cols) {
  return superroc_fp4_row_bytes(TypeCode(type), cols);
}

__device__ float DecodeDot(int qtype, const std::uint8_t* row, const float* x,
                           int cols) {
  float sum = 0.0f;
  const int tsz = superroc_fp4_type_size(qtype);
  for (int i = 0; i < cols; ++i) {
    const std::uint8_t* blk =
        row + static_cast<std::size_t>(i / 32) * static_cast<std::size_t>(tsz);
    sum += superroc_fp4_term_f32(superroc_fp4_term_block(qtype, blk, i % 32)) *
           x[i];
  }
  return sum;
}

__global__ void MlaCacheRowsKernel(const float* __restrict__ kv_a,
                                   const float* __restrict__ norm,
                                   const std::int32_t* __restrict__ pos,
                                   float theta, __half* __restrict__ rows) {
  __shared__ float shared[32];
  __shared__ float latent[kMlaLatent];
  const std::uint32_t t = blockIdx.x;
  const float* src = kv_a + static_cast<std::size_t>(t) * kMlaRow;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < kMlaLatent; i += blockDim.x) {
    const float v = src[i];
    latent[i] = v;
    ss += v * v;
  }
  ss = BlockSum(ss, shared);
  const float inv = rsqrtf(ss / static_cast<float>(kMlaLatent) + kRmsEps);
  __half* dst = rows + static_cast<std::size_t>(t) * kMlaRow;
  for (std::uint32_t i = threadIdx.x; i < kMlaLatent; i += blockDim.x) {
    dst[i] = __float2half_rn(latent[i] * inv * norm[i]);
  }
  if (threadIdx.x < kMlaRope / 2) {
    const int pair = static_cast<int>(threadIdx.x);
    float y0 = 0.0f;
    float y1 = 0.0f;
    RotatePair(src[kMlaLatent + 2 * pair], src[kMlaLatent + 2 * pair + 1],
               RopePos(pos + static_cast<std::size_t>(t) * 3, pair), theta,
               pair, &y0, &y1);
    dst[kMlaLatent + 2 * pair] = __float2half_rn(y0);
    dst[kMlaLatent + 2 * pair + 1] = __float2half_rn(y1);
  }
}

__global__ void MlaQueryRowsKernel(int qtype,
                                   const std::uint8_t* __restrict__ k_b,
                                   const float* __restrict__ q,
                                   const std::int32_t* __restrict__ pos,
                                   float theta, std::uint32_t heads,
                                   float* __restrict__ out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const float* qt = q + (static_cast<std::size_t>(t) * heads + h) * kMlaHeadDim;
  float* ot = out + (static_cast<std::size_t>(t) * heads + h) * kMlaRow;
  const std::size_t rb =
      superroc_fp4_row_bytes(qtype, static_cast<int>(kMlaNope));
  const std::uint8_t* mat = k_b + static_cast<std::size_t>(h) * kMlaLatent * rb;
  for (std::uint32_t row = threadIdx.x; row < kMlaLatent; row += blockDim.x) {
    ot[row] = DecodeDot(qtype, mat + static_cast<std::size_t>(row) * rb, qt,
                        static_cast<int>(kMlaNope));
  }
  if (threadIdx.x < kMlaRope / 2) {
    const int pair = static_cast<int>(threadIdx.x);
    float y0 = 0.0f;
    float y1 = 0.0f;
    RotatePair(qt[kMlaNope + 2 * pair], qt[kMlaNope + 2 * pair + 1],
               RopePos(pos + static_cast<std::size_t>(t) * 3, pair), theta,
               pair, &y0, &y1);
    ot[kMlaLatent + 2 * pair] = y0;
    ot[kMlaLatent + 2 * pair + 1] = y1;
  }
}

__global__ void MlaValueRowsKernel(int qtype,
                                   const std::uint8_t* __restrict__ v_b,
                                   const float* __restrict__ lat,
                                   const float* __restrict__ gate,
                                   std::uint32_t heads,
                                   float* __restrict__ out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const float* lt =
      lat + (static_cast<std::size_t>(t) * heads + h) * kMlaLatent;
  const float* gt =
      gate + (static_cast<std::size_t>(t) * heads + h) * kMlaHeadDim;
  float* ot = out + (static_cast<std::size_t>(t) * heads + h) * kMlaHeadDim;
  const std::size_t rb =
      superroc_fp4_row_bytes(qtype, static_cast<int>(kMlaLatent));
  const std::uint8_t* mat =
      v_b + static_cast<std::size_t>(h) * kMlaHeadDim * rb;
  for (std::uint32_t v = threadIdx.x; v < kMlaHeadDim; v += blockDim.x) {
    const float sum = DecodeDot(qtype, mat + static_cast<std::size_t>(v) * rb,
                                lt, static_cast<int>(kMlaLatent));
    const float g = gt[v];
    ot[v] = (1.0f / (1.0f + expf(-g))) * sum;
  }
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

// y[t][h][0..m) = W[h][m][k] . x[t][h][0..k) for the Q8_0 matrix of every
// head, times sigmoid(gate[t][h][row]) when kGated. A block takes one head,
// 256 of its rows and BN tokens; eight waves of 32 rows each multiply 16 x 16
// tiles over stages of two blocks of 32 columns.
template<int BN, bool kGated>
__launch_bounds__(256) __global__
    void MlaHeadGemmKernel(const std::uint8_t* __restrict__ w,
                           const float* __restrict__ x,
                           const float* __restrict__ gate,
                           float* __restrict__ out, std::uint32_t tokens,
                           std::uint32_t heads, int m, int k,
                           std::uint32_t x_stride, std::uint32_t out_stride) {
  constexpr int BM = 256;
  constexpr int BK = 2;
  constexpr int kWaves = 8;
  constexpr int kWaveRowTiles = BM / 16 / kWaves;
  constexpr int kTokTiles = BN / 16;
  constexpr int kAPer = BM * BK / 256;
  constexpr int kBUnits = BN * BK;
  static_assert(BN % 16 == 0 && kBUnits <= 256);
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
  const int row_tiles = m / BM;
  const std::uint32_t head = blockIdx.y / static_cast<unsigned>(row_tiles);
  const int r_block =
      static_cast<int>(blockIdx.y % static_cast<unsigned>(row_tiles)) * BM;
  const std::uint32_t t_block = blockIdx.x * BN;
  const int num_kb = k / 32;

  const std::uint8_t* mat =
      w + static_cast<std::size_t>(head) * static_cast<std::size_t>(m) *
              static_cast<std::size_t>(num_kb) * kBlockBytes;
  const std::uint8_t* a_ptr[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    a_ptr[p] =
        mat + static_cast<std::size_t>(r_block + (((p * 256) + tid) / BK)) *
                  static_cast<std::size_t>(num_kb) * kBlockBytes;
  }
  const std::uint32_t my_tok = t_block + static_cast<std::uint32_t>(tid / BK);
  const float* b_ptr =
      tid < kBUnits && my_tok < tokens
          ? x + (static_cast<std::size_t>(my_tok) * heads + head) * x_stride
          : nullptr;

  std::uint32_t a_words[kAPer][8];
  __half a_d[kAPer];
  float b_in[32];
  const auto fetch = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const std::uint8_t* blk =
          a_ptr[p] + (kb0 + (((p * 256) + tid) % BK)) * kBlockBytes;
      __builtin_memcpy(&a_d[p], blk, 2);
      __builtin_memcpy(a_words[p], blk + 2, 32);
    }
    if (b_ptr != nullptr) {
      __builtin_memcpy(b_in, b_ptr + ((kb0 + (tid % BK)) * 32), sizeof(b_in));
    } else {
#pragma unroll
      for (int c = 0; c < 32; ++c) {
        b_in[c] = 0.0F;
      }
    }
  };
  const auto commit = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      __half2 h[16];
      Q8BlockToHalves(a_words[p], a_d[p], h);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint4 v;
        __builtin_memcpy(&v, &h[4 * c], 16);
        s_a[idx % BK][idx / BK][swizzle(idx / BK, c)] = v;
      }
    }
    if (tid < kBUnits) {
      __half h[32];
#pragma unroll
      for (int c = 0; c < 32; ++c) {
        h[c] = __float2half_rn(b_in[c]);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint4 v;
        __builtin_memcpy(&v, &h[8 * c], 16);
        s_b[tid % BK][tid / BK][swizzle(tid / BK, c)] = v;
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  fetch(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit();
    LdsBarrier();
    if (kb0 + BK < num_kb) {
      fetch(kb0 + BK);
    }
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
  float* scratch =
      reinterpret_cast<float*>(s_lds) + (wave * 16 * kScratchStride);
  const int tok_l = lane >> 1;
  const int row_l = (lane & 1) * 16;
  const int r0 = r_block + (wave * kWaveRowTiles * 16) + row_l;
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      scratch[(sub * kScratchStride) + (2 * l) + half_id] = acc[0][j][l];
      scratch[(sub * kScratchStride) + 16 + (2 * l) + half_id] = acc[1][j][l];
    }
    __builtin_amdgcn_wave_barrier();
    const std::uint32_t tok =
        t_block + static_cast<std::uint32_t>(j * 16 + tok_l);
    if (tok < tokens) {
      const std::size_t at = static_cast<std::size_t>(tok) * heads + head;
      const auto* src = reinterpret_cast<const float4*>(
          scratch + (tok_l * kScratchStride) + row_l);
      auto* dst = reinterpret_cast<float4*>(out + at * out_stride + r0);
      const float4* g =
          kGated ? reinterpret_cast<const float4*>(gate + at * kMlaHeadDim + r0)
                 : nullptr;
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        float4 y = src[v];
        if constexpr (kGated) {
          const float4 z = g[v];
          y.x *= 1.0F / (1.0F + expf(-z.x));
          y.y *= 1.0F / (1.0F + expf(-z.y));
          y.z *= 1.0F / (1.0F + expf(-z.z));
          y.w *= 1.0F / (1.0F + expf(-z.w));
        }
        dst[v] = y;
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// The rotated part of the queries. A lane is one pair: its angle is worked
// out once a token and used for all heads.
__global__ void MlaQueryRopeKernel(const float* __restrict__ q,
                                   const std::int32_t* __restrict__ pos,
                                   float theta, std::uint32_t heads,
                                   float* __restrict__ out) {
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
    out[at * kMlaRow + kMlaLatent + 2 * pair] = x0 * c - x1 * s;
    out[at * kMlaRow + kMlaLatent + 2 * pair + 1] = x1 * c + x0 * s;
  }
}

__device__ __forceinline__ v16h LoadHalf16(const __half* p) {
  v16h f;
  __builtin_memcpy(&f, p, sizeof(f));
  return f;
}

__device__ __forceinline__ v16h ZeroHalf16() {
  v16h f;
  __half z[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    z[i] = __float2half_rn(0.0f);
  }
  __builtin_memcpy(&f, z, sizeof(f));
  return f;
}

/// 16 x 16 half tile: lane `sub` holds row `sub`; afterwards it holds column
/// `sub`. Four xor rounds (8, 4, 2, 1) inside each half of the wave.
__device__ __forceinline__ v16h Turn16(v16h in) {
  unsigned short v[16];
  __builtin_memcpy(v, &in, sizeof(v));
  const int lane = static_cast<int>(threadIdx.x) & 15;
#pragma unroll
  for (int mask = 8; mask > 0; mask >>= 1) {
    unsigned short incoming[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      incoming[j] =
          static_cast<unsigned short>(__shfl_xor(static_cast<int>(v[j]), mask));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((lane & mask) == 0) {
        if ((j & mask) != 0) {
          v[j] = incoming[j - mask];
        }
      } else if ((j & mask) == 0) {
        v[j] = incoming[j + mask];
      }
    }
  }
  v16h out;
  __builtin_memcpy(&out, v, sizeof(out));
  return out;
}

__device__ __forceinline__ float HalfMax16(float v) {
  v = fmaxf(v, __shfl_xor(v, 8));
  v = fmaxf(v, __shfl_xor(v, 4));
  v = fmaxf(v, __shfl_xor(v, 2));
  v = fmaxf(v, __shfl_xor(v, 1));
  return v;
}

__device__ __forceinline__ float HalfSum16(float v) {
  v += __shfl_xor(v, 8);
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 2);
  v += __shfl_xor(v, 1);
  return v;
}

__device__ __forceinline__ std::uint32_t QueryToken(bool heads_tile,
                                                    std::uint32_t qi) {
  return heads_tile ? blockIdx.y : blockIdx.y * kTile + qi;
}

__device__ __forceinline__ std::uint32_t QueryHead(bool heads_tile,
                                                   std::uint32_t qi) {
  return heads_tile ? blockIdx.x * kTile + qi : blockIdx.x;
}

__device__ __forceinline__ bool QueryExists(bool heads_tile, std::uint32_t qi,
                                            std::uint32_t heads,
                                            std::uint32_t tokens) {
  const std::uint32_t t = QueryToken(heads_tile, qi);
  const std::uint32_t h = QueryHead(heads_tile, qi);
  return t < tokens && h < heads;
}

__device__ std::int32_t SlotRow(const std::int32_t* index, std::uint32_t token,
                                std::uint32_t slot, std::uint32_t n_slots,
                                std::uint32_t row_begin) {
  if (slot >= n_slots) {
    return -1;
  }
  if (index != nullptr) {
    return index[static_cast<std::size_t>(token) * kMlaListWidth + slot];
  }
  return static_cast<std::int32_t>(row_begin + slot);
}

__device__ bool SlotLive(int window, const std::int32_t* index,
                         std::uint32_t start, std::uint32_t token,
                         std::uint32_t tokens, std::int32_t row) {
  if (token >= tokens || row < 0) {
    return false;
  }
  if (index != nullptr && window == 0) {
    return true;
  }
  if (window != 0) {
    const std::int32_t last = static_cast<std::int32_t>(start + token);
    const std::int32_t first =
        last >= static_cast<std::int32_t>(kMlaWindow - 1)
            ? last - static_cast<std::int32_t>(kMlaWindow - 1)
            : 0;
    return row >= first && row <= last;
  }
  return row <= static_cast<std::int32_t>(start + token);
}

/// One workgroup owns 16 queries. Rows walk in chunks of 512.
template<bool kHeads>
__global__ __launch_bounds__(256) void MlaAttendTileKernel(
    const float* __restrict__ query, const __half* __restrict__ cache,
    const float* __restrict__ sinks, std::uint32_t heads,
    const std::int32_t* __restrict__ index,
    const std::int32_t* __restrict__ counts, std::uint32_t start,
    std::uint32_t tokens, float* __restrict__ lat, int window) {
  __shared__ __half q[kTile][kMlaRow];
  __shared__ float s[kTile][kMlaLatent];
  __shared__ float run_m[kTile];
  __shared__ float run_l[kTile];
  __shared__ float corr[kTile];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int wave = tid >> 5;
  if (kHeads) {
    if (blockIdx.y >= tokens) {
      return;
    }
  } else if (blockIdx.y * kTile >= tokens || blockIdx.x >= heads) {
    return;
  }

  const std::uint32_t list_token = kHeads ? blockIdx.y : 0;
  for (std::uint32_t i = threadIdx.x; i < kTile * kMlaRow; i += blockDim.x) {
    const std::uint32_t qi = i / kMlaRow;
    const std::uint32_t d = i % kMlaRow;
    __half hv = __float2half_rn(0.0f);
    if (QueryExists(kHeads, qi, heads, tokens)) {
      const std::uint32_t t = QueryToken(kHeads, qi);
      const std::uint32_t h = QueryHead(kHeads, qi);
      hv = __float2half_rn(
          query[(static_cast<std::size_t>(t) * heads + h) * kMlaRow + d]);
    }
    q[qi][d] = hv;
  }

  std::uint32_t row_begin = 0;
  std::uint32_t n_slots = 0;
  const std::uint32_t t0 = kHeads ? blockIdx.y : blockIdx.y * kTile;
  const std::uint32_t t_last =
      kHeads ? t0 : (t0 + kTile - 1 < tokens ? t0 + kTile - 1 : tokens - 1);
  if (index != nullptr && window == 0) {
    n_slots = (list_token < tokens && counts != nullptr)
                  ? static_cast<std::uint32_t>(counts[list_token])
                  : 0;
    if (n_slots > kMlaListWidth) {
      n_slots = kMlaListWidth;
    }
    row_begin = 0;
  } else if (window != 0) {
    const std::uint32_t last0 = start + t0;
    row_begin = last0 >= (kMlaWindow - 1) ? last0 - (kMlaWindow - 1) : 0;
    n_slots = start + t_last + 1 - row_begin;
  } else {
    row_begin = 0;
    n_slots = start + t_last + 1;
  }

  if (tid < static_cast<int>(kTile)) {
    const std::uint32_t h = QueryHead(kHeads, static_cast<std::uint32_t>(tid));
    run_m[tid] = h < heads ? sinks[h] : 0.0f;
    run_l[tid] = 1.0f;
    corr[tid] = 1.0f;
  }

  v8f acc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    acc[c] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  }
  __syncthreads();

  const std::uint32_t n_chunks = (n_slots + kMlaLatent - 1) / kMlaLatent;
  for (std::uint32_t chunk = 0; chunk < n_chunks; ++chunk) {
    const std::uint32_t chunk_base = chunk * kMlaLatent;

    for (int rt = 0; rt < 4; ++rt) {
      const int tile = wave + rt * 8;
      // The slots before n_slots are the live rows of some query of the tile;
      // the scores mask each query's own.
      const bool tile_live =
          chunk_base + static_cast<std::uint32_t>(tile * 16) < n_slots;
      if (!tile_live) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          s[2 * l + half][tile * 16 + sub] = -INFINITY;
        }
        continue;
      }
      v8f c = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
      const std::uint32_t slot =
          chunk_base + static_cast<std::uint32_t>(tile * 16 + sub);
      const std::int32_t row =
          SlotRow(index, list_token, slot, n_slots, row_begin);
      for (int k = 0; k < 36; ++k) {
        const v16h a = LoadHalf16(&q[sub][k * 16]);
        v16h b = ZeroHalf16();
        if (row >= 0) {
          b = LoadHalf16(cache + static_cast<std::size_t>(row) * kMlaRow +
                         static_cast<std::uint32_t>(k * 16));
        }
        c = WmmaF16(a, b, c);
      }
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int qi = 2 * l + half;
        const std::uint32_t tq =
            QueryToken(kHeads, static_cast<std::uint32_t>(qi));
        const bool live = QueryExists(kHeads, static_cast<std::uint32_t>(qi),
                                      heads, tokens) &&
                          SlotLive(window, index, start, tq, tokens, row) &&
                          (index == nullptr || window != 0 || slot < n_slots);
        s[qi][tile * 16 + sub] = live ? c[l] * kAttnScale : -INFINITY;
      }
    }
    __syncthreads();

    const int qid = tid >> 4;
    const int part = tid & 15;
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      local_max = fmaxf(local_max, s[qid][part * 32 + j]);
    }
    const float chunk_max = HalfMax16(local_max);
    const float old_m = run_m[qid];
    const float old_l = run_l[qid];
    const float nm = fmaxf(old_m, chunk_max);
    const float step_corr = expf(old_m - nm);
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float raw = s[qid][part * 32 + j];
      const float w = raw == -INFINITY ? 0.0f : expf(raw - nm);
      s[qid][part * 32 + j] = w;
      local_sum += w;
    }
    const float chunk_sum = HalfSum16(local_sum);
    __syncthreads();
    if (part == 0) {
      corr[qid] = step_corr;
      run_l[qid] = old_l * step_corr + chunk_sum;
      run_m[qid] = nm;
    }
    __syncthreads();

#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[c][l] *= corr[2 * l + half];
      }
    }
    for (int tile = 0; tile < 32; ++tile) {
      // The slots before n_slots are the live rows of some query of the tile;
      // the scores mask each query's own.
      const bool tile_live =
          chunk_base + static_cast<std::uint32_t>(tile * 16) < n_slots;
      if (!tile_live) {
        continue;
      }
      __half pa[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pa[i] = __float2half_rn(s[sub][tile * 16 + i]);
      }
      v16h a;
      __builtin_memcpy(&a, pa, sizeof(a));
      const std::uint32_t slot =
          chunk_base + static_cast<std::uint32_t>(tile * 16 + sub);
      const std::int32_t row =
          SlotRow(index, list_token, slot, n_slots, row_begin);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        v16h packed = ZeroHalf16();
        if (row >= 0) {
          packed = LoadHalf16(cache + static_cast<std::size_t>(row) * kMlaRow +
                              static_cast<std::uint32_t>(wave * 64 + c * 16));
        }
        const v16h b = Turn16(packed);
        acc[c] = WmmaF16(a, b, acc[c]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int c = 0; c < 4; ++c) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int qi = 2 * l + half;
      if (!QueryExists(kHeads, static_cast<std::uint32_t>(qi), heads, tokens)) {
        continue;
      }
      const std::uint32_t t =
          QueryToken(kHeads, static_cast<std::uint32_t>(qi));
      const std::uint32_t h = QueryHead(kHeads, static_cast<std::uint32_t>(qi));
      const std::uint32_t col =
          static_cast<std::uint32_t>(wave * 64 + c * 16 + sub);
      const float denom = run_l[qi];
      lat[(static_cast<std::size_t>(t) * heads + h) * kMlaLatent + col] =
          denom > 0.0f ? acc[c][l] / denom : 0.0f;
    }
  }
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

bool AttendLaunch(const float* query, const __half* cache, const float* sinks,
                  std::uint32_t heads, const std::int32_t* index,
                  const std::int32_t* counts, std::uint32_t start,
                  std::uint32_t tokens, float* lat, hipStream_t stream,
                  int window) {
  if (query == nullptr || cache == nullptr || sinks == nullptr ||
      lat == nullptr) {
    return false;
  }
  if (heads == 0 || (heads % kTile) != 0) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > 2048) {
    return false;
  }
  if (window == 0 && index == nullptr && start + tokens > 2048) {
    return false;
  }
  if (index != nullptr && counts == nullptr) {
    return false;
  }
  if (index != nullptr || tokens <= 8) {
    const dim3 grid(heads / kTile, tokens);
    hipLaunchKernelGGL(MlaAttendTileKernel<true>, grid, dim3(kThreads), 0,
                       stream, query, cache, sinks, heads, index, counts, start,
                       tokens, lat, window);
    return Launched(hipPeekAtLastError());
  }
  // All heads read the same cache rows: the heads of one tile of tokens go
  // out together, so the rows are still in the cache for the next head.
  const dim3 grid(heads, (tokens + kTile - 1) / kTile);
  hipLaunchKernelGGL(MlaAttendTileKernel<false>, grid, dim3(kThreads), 0,
                     stream, query, cache, sinks, heads, index, counts, start,
                     tokens, lat, window);
  return Launched(hipPeekAtLastError());
}

template<bool kGated>
void HeadGemm(const void* w, const float* x, const float* gate, float* out,
              std::uint32_t tokens, std::uint32_t heads, std::uint32_t m,
              std::uint32_t k, std::uint32_t x_stride, std::uint32_t out_stride,
              hipStream_t stream) {
  const auto* bytes = static_cast<const std::uint8_t*>(w);
  const std::uint32_t row_tiles = heads * (m / 256);
  if (tokens <= 16) {
    hipLaunchKernelGGL((MlaHeadGemmKernel<16, kGated>), dim3(1, row_tiles),
                       dim3(kThreads), 0, stream, bytes, x, gate, out, tokens,
                       heads, static_cast<int>(m), static_cast<int>(k),
                       x_stride, out_stride);
    return;
  }
  hipLaunchKernelGGL(
      (MlaHeadGemmKernel<128, kGated>), dim3((tokens + 127) / 128, row_tiles),
      dim3(kThreads), 0, stream, bytes, x, gate, out, tokens, heads,
      static_cast<int>(m), static_cast<int>(k), x_stride, out_stride);
}

}  // namespace

bool MlaCacheRows(const float* kv_a, const float* norm, const std::int32_t* pos,
                  float theta, __half* rows, std::uint32_t tokens,
                  hipStream_t stream) {
  if (kv_a == nullptr || norm == nullptr || pos == nullptr || rows == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > 2048) {
    return false;
  }
  hipLaunchKernelGGL(MlaCacheRowsKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, kv_a, norm, pos, theta, rows);
  return Launched(hipPeekAtLastError());
}

bool MlaQueryRows(core::GgmlType type, const void* k_b, const float* q,
                  const std::int32_t* pos, float theta, std::uint32_t heads,
                  float* out, std::uint32_t tokens, hipStream_t stream) {
  if (k_b == nullptr || q == nullptr || pos == nullptr || out == nullptr) {
    return false;
  }
  if (!TypeOk(type) || (heads != 32 && heads != 64)) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > 2048) {
    return false;
  }
  if (TypeCode(type) == SUPERROC_FP4_Q8_0) {
    HeadGemm<false>(k_b, q, nullptr, out, tokens, heads, kMlaLatent, kMlaNope,
                    kMlaHeadDim, kMlaRow, stream);
    hipLaunchKernelGGL(MlaQueryRopeKernel, dim3(tokens), dim3(kThreads), 0,
                       stream, q, pos, theta, heads, out);
    return Launched(hipPeekAtLastError());
  }
  hipLaunchKernelGGL(MlaQueryRowsKernel, dim3(tokens, heads), dim3(kThreads), 0,
                     stream, static_cast<int>(type),
                     static_cast<const std::uint8_t*>(k_b), q, pos, theta,
                     heads, out);
  return Launched(hipPeekAtLastError());
}

bool MlaAttendWindow(const float* query, const __half* cache,
                     const float* sinks, std::uint32_t heads,
                     std::uint32_t start, std::uint32_t tokens, float* lat,
                     hipStream_t stream) {
  return AttendLaunch(query, cache, sinks, heads, nullptr, nullptr, start,
                      tokens, lat, stream, 1);
}

bool MlaAttendRows(const float* query, const __half* cache, const float* sinks,
                   std::uint32_t heads, const std::int32_t* index,
                   const std::int32_t* counts, std::uint32_t start,
                   std::uint32_t tokens, float* lat, hipStream_t stream) {
  return AttendLaunch(query, cache, sinks, heads, index, counts, start, tokens,
                      lat, stream, 0);
}

bool MlaValueRows(core::GgmlType type, const void* v_b, const float* lat,
                  const float* gate, std::uint32_t heads, float* out,
                  std::uint32_t tokens, hipStream_t stream) {
  if (v_b == nullptr || lat == nullptr || gate == nullptr || out == nullptr) {
    return false;
  }
  if (!TypeOk(type) || (heads != 32 && heads != 64)) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > 2048) {
    return false;
  }
  if (TypeCode(type) == SUPERROC_FP4_Q8_0) {
    HeadGemm<true>(v_b, lat, gate, out, tokens, heads, kMlaHeadDim, kMlaLatent,
                   kMlaLatent, kMlaHeadDim, stream);
    return Launched(hipPeekAtLastError());
  }
  hipLaunchKernelGGL(MlaValueRowsKernel, dim3(tokens, heads), dim3(kThreads), 0,
                     stream, static_cast<int>(type),
                     static_cast<const std::uint8_t*>(v_b), lat, gate, heads,
                     out);
  return Launched(hipPeekAtLastError());
}

}  // namespace superroc::models::hy4_flash::rocm
