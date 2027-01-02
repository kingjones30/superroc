#include <cmath>
#include <cstdint>

#include "src/core/amd/wmma.hpp"
#include "src/models/hy4_flash/kernels/rocm/band.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

// Reductions over the lanes of a wave, from the device library.
extern "C" __device__ __attribute__((convergent)) float __ockl_wfred_max_f32(
    float value);
extern "C" __device__ __attribute__((convergent)) float __ockl_wfred_add_f32(
    float value);

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kTokTile = 32;
constexpr std::uint32_t kHeadGroup = 4;
constexpr std::uint32_t kQueries = 128;
constexpr std::uint32_t kRowTile = 128;
constexpr std::uint32_t kStage = 64;
constexpr std::uint32_t kScoreStages = 9;
constexpr std::uint32_t kRMax = 16;
constexpr std::uint32_t kScoreStride = kRowTile * kRMax;
constexpr float kAttnScale = 1.0f / 16.0f;
constexpr std::int16_t kDead = static_cast<std::int16_t>(-32768);

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

int g_fault = 0;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ __attribute__((convergent)) void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

__host__ __device__ __forceinline__ std::uint32_t TokenTiles(
    std::uint32_t tokens) {
  return (tokens + kTokTile - 1) / kTokTile;
}

__host__ __device__ __forceinline__ std::uint32_t HeadGroups(
    std::uint32_t heads) {
  return heads / kHeadGroup;
}

__host__ __device__ __forceinline__ std::size_t ScoreCount(
    std::uint32_t tokens, std::uint32_t heads) {
  return static_cast<std::size_t>(TokenTiles(tokens)) * HeadGroups(heads) *
         kQueries * kScoreStride;
}

__device__ __forceinline__ void TileRows(int window, std::uint32_t start,
                                         std::uint32_t tokens,
                                         std::uint32_t tile, int fault,
                                         std::uint32_t* row_begin,
                                         std::uint32_t* n_rows) {
  const std::uint32_t t0 = tile * kTokTile;
  const std::uint32_t t_last =
      t0 + kTokTile - 1 < tokens ? t0 + kTokTile - 1 : tokens - 1;
  if (window != 0) {
    const std::uint32_t last0 = start + t0;
    *row_begin = last0 >= (kMlaWindow - 1) ? last0 - (kMlaWindow - 1) : 0;
    *n_rows = start + t_last + 1 - *row_begin;
  } else {
    *row_begin = 0;
    *n_rows = start + t_last + 1;
  }
  if (fault == 2) {
    // Test only: the oldest row of the window is left out.
    *row_begin += 1;
    *n_rows -= 1;
  }
}

__device__ __forceinline__ bool RowLive(int window, std::uint32_t start,
                                        std::uint32_t token,
                                        std::uint32_t tokens, int row,
                                        int fault) {
  if (token >= tokens || row < 0) {
    return false;
  }
  if (window != 0) {
    const int last = static_cast<int>(start + token);
    int first = last >= static_cast<int>(kMlaWindow - 1)
                    ? last - static_cast<int>(kMlaWindow - 1)
                    : 0;
    int hi = last;
    if (fault == 1) {
      first = last >= static_cast<int>(kMlaWindow)
                  ? last - static_cast<int>(kMlaWindow)
                  : 0;
      hi = last + 1;
    }
    return row >= first && row <= hi;
  }
  int last = static_cast<int>(start + token);
  if (fault == 1) {
    last += 1;
  }
  return row <= last;
}

__device__ __forceinline__ std::int16_t QuantScore(float acc) {
  const float score = acc * kAttnScale;
  int q = static_cast<int>(lrintf(score * 128.0f));
  if (q > 32767) {
    q = 32767;
  }
  if (q < -32767) {
    q = -32767;
  }
  return static_cast<std::int16_t>(q);
}

template<bool kWindow>
__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8))) __global__
    void MlaBandScoreKernel(const __half* __restrict__ query,
                            const __half* __restrict__ cache,
                            std::uint32_t heads, std::uint32_t start,
                            std::uint32_t tokens,
                            std::int16_t* __restrict__ scores, int fault) {
  constexpr int kSwizzleMask = 7;
  __shared__ __attribute__((aligned(16))) uint4 s_a[128][8];
  __shared__ __attribute__((aligned(16))) uint4 s_b[128][8];
  const auto swizzle = [](int row, int c) {
    return c ^ ((row >> 1) & kSwizzleMask);
  };

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int row_tile = static_cast<int>(blockIdx.x);
  const std::uint32_t group = blockIdx.y;
  const std::uint32_t tile = blockIdx.z;

  std::uint32_t row_begin = 0;
  std::uint32_t n_rows = 0;
  TileRows(kWindow ? 1 : 0, start, tokens, tile, fault, &row_begin, &n_rows);
  if (static_cast<std::uint32_t>(row_tile) * kRowTile >= n_rows) {
    return;
  }

  const int a_row = tid >> 1;
  const int col0 = (tid & 1) * 32;
  uint4 ah0, ah1, ah2, ah3;
  uint4 bh0, bh1, bh2, bh3;

  const auto fetch = [&](int stage) {
    const int k0 = stage * 64;
    const int local_row = row_tile * 128 + a_row;
    const uint4 z{0, 0, 0, 0};
    if (local_row < static_cast<int>(n_rows)) {
      const __half* src = cache +
                          (static_cast<std::size_t>(row_begin) +
                           static_cast<std::uint32_t>(local_row)) *
                              kMlaRow +
                          static_cast<std::uint32_t>(k0 + col0);
      __builtin_memcpy(&ah0, src, 16);
      __builtin_memcpy(&ah1, src + 8, 16);
      __builtin_memcpy(&ah2, src + 16, 16);
      __builtin_memcpy(&ah3, src + 24, 16);
    } else {
      ah0 = z;
      ah1 = z;
      ah2 = z;
      ah3 = z;
    }
    const std::uint32_t tok_in = static_cast<std::uint32_t>(a_row) / kHeadGroup;
    const std::uint32_t h_in = static_cast<std::uint32_t>(a_row) % kHeadGroup;
    const std::uint32_t token = tile * kTokTile + tok_in;
    const std::uint32_t head = group * kHeadGroup + h_in;
    if (token < tokens && head < heads) {
      const __half* src =
          query + (static_cast<std::size_t>(token) * heads + head) * kMlaRow +
          static_cast<std::uint32_t>(k0 + col0);
      __builtin_memcpy(&bh0, src, 16);
      __builtin_memcpy(&bh1, src + 8, 16);
      __builtin_memcpy(&bh2, src + 16, 16);
      __builtin_memcpy(&bh3, src + 24, 16);
    } else {
      bh0 = z;
      bh1 = z;
      bh2 = z;
      bh3 = z;
    }
  };

  const auto commit = [&]() {
    const int g0 = col0 >> 3;
    s_a[a_row][swizzle(a_row, g0)] = ah0;
    s_a[a_row][swizzle(a_row, g0 + 1)] = ah1;
    s_a[a_row][swizzle(a_row, g0 + 2)] = ah2;
    s_a[a_row][swizzle(a_row, g0 + 3)] = ah3;
    s_b[a_row][swizzle(a_row, g0)] = bh0;
    s_b[a_row][swizzle(a_row, g0 + 1)] = bh1;
    s_b[a_row][swizzle(a_row, g0 + 2)] = bh2;
    s_b[a_row][swizzle(a_row, g0 + 3)] = bh3;
  };

  const v8f zero = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  v8f acc0 = zero;
  v8f acc1 = zero;
  v8f acc2 = zero;
  v8f acc3 = zero;
  v8f acc4 = zero;
  v8f acc5 = zero;
  v8f acc6 = zero;
  v8f acc7 = zero;

  fetch(0);
#pragma unroll 1
  for (int stage = 0; stage < static_cast<int>(kScoreStages); ++stage) {
    commit();
    LdsBarrier();
    if (stage + 1 < static_cast<int>(kScoreStages)) {
      fetch(stage + 1);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const int row = wave * 16 + sub;
      uint4 ac0 = s_a[row][swizzle(row, ks * 2)];
      uint4 ac1 = s_a[row][swizzle(row, ks * 2 + 1)];
      v16h a;
      uint4 ac[2] = {ac0, ac1};
      __builtin_memcpy(&a, ac, 32);
      uint4 bc[2];
      v16h b;
      const int q0 = sub;
      bc[0] = s_b[q0][swizzle(q0, ks * 2)];
      bc[1] = s_b[q0][swizzle(q0, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc0 = WmmaF16(a, b, acc0);
      const int q1 = 16 + sub;
      bc[0] = s_b[q1][swizzle(q1, ks * 2)];
      bc[1] = s_b[q1][swizzle(q1, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc1 = WmmaF16(a, b, acc1);
      const int q2 = 32 + sub;
      bc[0] = s_b[q2][swizzle(q2, ks * 2)];
      bc[1] = s_b[q2][swizzle(q2, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc2 = WmmaF16(a, b, acc2);
      const int q3 = 48 + sub;
      bc[0] = s_b[q3][swizzle(q3, ks * 2)];
      bc[1] = s_b[q3][swizzle(q3, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc3 = WmmaF16(a, b, acc3);
      const int q4 = 64 + sub;
      bc[0] = s_b[q4][swizzle(q4, ks * 2)];
      bc[1] = s_b[q4][swizzle(q4, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc4 = WmmaF16(a, b, acc4);
      const int q5 = 80 + sub;
      bc[0] = s_b[q5][swizzle(q5, ks * 2)];
      bc[1] = s_b[q5][swizzle(q5, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc5 = WmmaF16(a, b, acc5);
      const int q6 = 96 + sub;
      bc[0] = s_b[q6][swizzle(q6, ks * 2)];
      bc[1] = s_b[q6][swizzle(q6, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc6 = WmmaF16(a, b, acc6);
      const int q7 = 112 + sub;
      bc[0] = s_b[q7][swizzle(q7, ks * 2)];
      bc[1] = s_b[q7][swizzle(q7, ks * 2 + 1)];
      __builtin_memcpy(&b, bc, 32);
      acc7 = WmmaF16(a, b, acc7);
    }
    LdsBarrier();
  }

  const std::uint32_t n_groups = HeadGroups(heads);
  const std::size_t block_base =
      (static_cast<std::size_t>(tile) * n_groups + group) * kQueries *
      kScoreStride;
  float* s_score = reinterpret_cast<float*>(s_a);
  const auto dump = [&](int j, v8f acc) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      s_score[(j * 16 + sub) * 16 + 2 * l + half_id] = acc[l];
    }
  };
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (wave == w) {
      dump(0, acc0);
      dump(1, acc1);
      dump(2, acc2);
      dump(3, acc3);
      dump(4, acc4);
      dump(5, acc5);
      dump(6, acc6);
      dump(7, acc7);
    }
    LdsBarrier();
    for (int i = tid; i < 128 * 16; i += 256) {
      const int q = i >> 4;
      const int r = i & 15;
      const int local_row = row_tile * 128 + w * 16 + r;
      const std::uint32_t tok_in = static_cast<std::uint32_t>(q) / kHeadGroup;
      const std::uint32_t token = tile * kTokTile + tok_in;
      const int cache_row = static_cast<int>(row_begin) + local_row;
      std::int16_t out = kDead;
      if (token < tokens && local_row < static_cast<int>(n_rows) &&
          RowLive(kWindow ? 1 : 0, start, token, tokens, cache_row, fault)) {
        out = QuantScore(s_score[q * 16 + r]);
      }
      scores[block_base + static_cast<std::size_t>(q) * kScoreStride +
             static_cast<std::uint32_t>(local_row)] = out;
    }
    LdsBarrier();
  }
}

// Largest score and one over the sum of e^(score - largest) of every query.
// The rows of scores lie 4,096 bytes apart, one a query: a lane that walks a
// row of its own reads two bytes of a line, and the lines of a wave share one
// cache set. So a wave takes one query and its lanes read 16 bytes each.
__launch_bounds__(256) __global__
    void MlaBandStatsKernel(const float* __restrict__ sinks,
                            std::uint32_t heads, std::uint32_t start,
                            std::uint32_t tokens, int window,
                            const std::int16_t* __restrict__ scores,
                            float* __restrict__ stats, int fault) {
  constexpr std::uint32_t kLanes = 32;
  constexpr std::uint32_t kPerLane = 8;
  constexpr std::uint32_t kChunk = kLanes * kPerLane;
  const std::uint32_t group = blockIdx.x;
  const std::uint32_t tile = blockIdx.y;
  const std::uint32_t lane = threadIdx.x % kLanes;
  std::uint32_t row_begin = 0;
  std::uint32_t n_rows = 0;
  TileRows(window, start, tokens, tile, fault, &row_begin, &n_rows);
  const std::uint32_t n_groups = HeadGroups(heads);
  const std::size_t block = static_cast<std::size_t>(tile) * n_groups + group;
  const std::int16_t* sbase = scores + block * kQueries * kScoreStride;
  float* dbase = stats + block * kQueries * 2;

  for (std::uint32_t q = threadIdx.x / kLanes; q < kQueries;
       q += kThreads / kLanes) {
    const std::uint32_t token = tile * kTokTile + q / kHeadGroup;
    const std::uint32_t head = group * kHeadGroup + q % kHeadGroup;
    float m = 0.0f;
    float inverse = 0.0f;
    if (token < tokens && head < heads) {
      const uint4* row = reinterpret_cast<const uint4*>(
          sbase + static_cast<std::size_t>(q) * kScoreStride);
      const float sink = sinks[head];
      const auto each = [&](auto&& take) {
        for (std::uint32_t at = 0; at < n_rows; at += kChunk) {
          const std::uint32_t first = at + lane * kPerLane;
          if (first >= n_rows) {
            break;
          }
          const uint4 raw = row[first / kPerLane];
          const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
          for (std::uint32_t k = 0; k < kPerLane; ++k) {
            const std::int16_t value =
                static_cast<std::int16_t>(words[k / 2] >> (16 * (k % 2)));
            if (first + k < n_rows && value != kDead) {
              take(static_cast<float>(value) * (1.0f / 128.0f));
            }
          }
        }
      };
      float most = sink;
      each([&](float score) { most = fmaxf(most, score); });
      m = __ockl_wfred_max_f32(most);
      float part = lane == 0 && fault != 3 ? expf(sink - m) : 0.0f;
      each([&](float score) { part += expf(score - m); });
      const float sum = __ockl_wfred_add_f32(part);
      inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    if (lane == 0) {
      dbase[q * 2] = m;
      dbase[q * 2 + 1] = inverse;
    }
  }
}

__launch_bounds__(256) __global__ void MlaBandValueKernel(
    const __half* __restrict__ cache, std::uint32_t heads, std::uint32_t start,
    std::uint32_t tokens, int window, const std::int16_t* __restrict__ scores,
    const float* __restrict__ stats, __half* __restrict__ lat, int fault) {
  __shared__ __attribute__((aligned(16))) uint4 s_p[128][8];
  __shared__ __attribute__((aligned(16))) uint4 s_c[128][8];
  const auto swizzle_p = [](int row, int c) { return c ^ ((row >> 1) & 7); };
  const auto swizzle_c = [](int col, int c) { return c ^ ((col >> 1) & 7); };

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int col_tile = static_cast<int>(blockIdx.x);
  const std::uint32_t group = blockIdx.y;
  const std::uint32_t tile = blockIdx.z;

  std::uint32_t row_begin = 0;
  std::uint32_t n_rows = 0;
  TileRows(window, start, tokens, tile, fault, &row_begin, &n_rows);
  const int n_stages = static_cast<int>((n_rows + kStage - 1) / kStage);

  const std::uint32_t n_groups = HeadGroups(heads);
  const std::size_t block = static_cast<std::size_t>(tile) * n_groups + group;
  const std::int16_t* sbase = scores + block * kQueries * kScoreStride;
  const float* dbase = stats + block * kQueries * 2;

  const int p_row = tid >> 1;
  const int p_col0 = (tid & 1) * 32;
  const int c_row = tid >> 2;
  const int c_col0 = (tid & 3) * 32;
  uint4 p_hold[4];
  uint4 c_hold[4];

  const auto fetch = [&](int stage) {
    const int r0 = stage * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __half p_tmp[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int r = r0 + p_col0 + i * 8 + k;
        float p = 0.0f;
        if (r < static_cast<int>(n_rows)) {
          const std::int16_t raw =
              sbase[static_cast<std::size_t>(p_row) * kScoreStride +
                    static_cast<std::uint32_t>(r)];
          if (raw != kDead) {
            const float score = static_cast<float>(raw) * (1.0f / 128.0f);
            p = expf(score - dbase[p_row * 2]) * dbase[p_row * 2 + 1];
          }
        }
        p_tmp[k] = __float2half_rn(p);
      }
      __builtin_memcpy(&p_hold[i], p_tmp, 16);
    }
    const int r = r0 + c_row;
    if (r < static_cast<int>(n_rows)) {
      const __half* src = cache +
                          (static_cast<std::size_t>(row_begin) +
                           static_cast<std::uint32_t>(r)) *
                              kMlaRow +
                          static_cast<std::uint32_t>(col_tile * 128 + c_col0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __builtin_memcpy(&c_hold[i], src + i * 8, 16);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        c_hold[i] = uint4{0, 0, 0, 0};
      }
    }
  };

  const auto commit = [&]() {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int g = (p_col0 >> 3) + i;
      s_p[p_row][swizzle_p(p_row, g)] = p_hold[i];
    }
    __half ch[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __builtin_memcpy(ch + i * 8, &c_hold[i], 16);
    }
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      const int col = c_col0 + k;
      const int g = c_row >> 3;
      reinterpret_cast<__half*>(&s_c[col][swizzle_c(col, g)])[c_row & 7] =
          ch[k];
    }
  };

  v8f acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  }

  if (n_stages > 0) {
    fetch(0);
  }
#pragma unroll 1
  for (int stage = 0; stage < n_stages; ++stage) {
    commit();
    LdsBarrier();
    if (stage + 1 < n_stages) {
      fetch(stage + 1);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int q = wave * 16 + sub;
      uint4 pc[2];
      pc[0] = s_p[q][swizzle_p(q, ks * 2)];
      pc[1] = s_p[q][swizzle_p(q, ks * 2 + 1)];
      v16h a;
      __builtin_memcpy(&a, pc, 32);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = j * 16 + sub;
        uint4 cc[2];
        cc[0] = s_c[col][swizzle_c(col, ks * 2)];
        cc[1] = s_c[col][swizzle_c(col, ks * 2 + 1)];
        v16h b;
        __builtin_memcpy(&b, cc, 32);
        acc[j] = WmmaF16(a, b, acc[j]);
      }
    }
    LdsBarrier();
  }

#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int q = wave * 16 + 2 * l + half_id;
      const std::uint32_t tok_in = static_cast<std::uint32_t>(q) / kHeadGroup;
      const std::uint32_t h_in = static_cast<std::uint32_t>(q) % kHeadGroup;
      const std::uint32_t token = tile * kTokTile + tok_in;
      const std::uint32_t head = group * kHeadGroup + h_in;
      if (token >= tokens || head >= heads) {
        continue;
      }
      const std::uint32_t col =
          static_cast<std::uint32_t>(col_tile * 128 + j * 16 + sub);
      lat[(static_cast<std::size_t>(token) * heads + head) * kMlaLatent + col] =
          __float2half_rn(acc[j][l]);
    }
  }
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

bool ArgsOk(const void* a, const void* b, const void* c, const void* d,
            std::uint32_t heads, std::uint32_t start, std::uint32_t tokens,
            int window) {
  if (a == nullptr || b == nullptr || c == nullptr || d == nullptr) {
    return false;
  }
  if (tokens < 9 || tokens > 2048) {
    return false;
  }
  if (heads == 0 || (heads % kHeadGroup) != 0) {
    return false;
  }
  if (window == 0 && start + tokens > 2048) {
    return false;
  }
  return true;
}

std::int16_t* ScorePtr(void* work) {
  return static_cast<std::int16_t*>(work);
}

float* StatsPtr(void* work, std::uint32_t tokens, std::uint32_t heads) {
  const std::size_t bytes = ScoreCount(tokens, heads) * sizeof(std::int16_t);
  const std::size_t aligned = (bytes + 255u) & ~std::size_t{255};
  return reinterpret_cast<float*>(static_cast<char*>(work) + aligned);
}

}  // namespace

std::size_t MlaBandWorkBytes(std::uint32_t tokens, std::uint32_t heads) {
  if (tokens == 0 || heads == 0) {
    return 0;
  }
  const std::size_t bytes = ScoreCount(tokens, heads) * sizeof(std::int16_t);
  const std::size_t aligned = (bytes + 255u) & ~std::size_t{255};
  const std::size_t stats = static_cast<std::size_t>(TokenTiles(tokens)) *
                            HeadGroups(heads) * kQueries * 2 * sizeof(float);
  return aligned + stats;
}

void MlaBandSetFault(int fault) {
  g_fault = fault;
}

bool MlaBandLaunchScore(const __half* query, const __half* cache,
                        std::uint32_t heads, std::uint32_t start,
                        std::uint32_t tokens, int window, void* work,
                        hipStream_t stream) {
  if (!ArgsOk(query, cache, work, work, heads, start, tokens, window)) {
    return false;
  }
  const std::uint32_t row_tiles = window != 0 ? 5u : 16u;
  const dim3 grid(row_tiles, HeadGroups(heads), TokenTiles(tokens));
  if (window != 0) {
    hipLaunchKernelGGL((MlaBandScoreKernel<true>), grid, dim3(kThreads), 0,
                       stream, query, cache, heads, start, tokens,
                       ScorePtr(work), g_fault);
  } else {
    hipLaunchKernelGGL((MlaBandScoreKernel<false>), grid, dim3(kThreads), 0,
                       stream, query, cache, heads, start, tokens,
                       ScorePtr(work), g_fault);
  }
  return Launched(hipPeekAtLastError());
}

bool MlaBandLaunchStats(const float* sinks, std::uint32_t heads,
                        std::uint32_t start, std::uint32_t tokens, int window,
                        void* work, hipStream_t stream) {
  if (sinks == nullptr || work == nullptr) {
    return false;
  }
  if (tokens < 9 || tokens > 2048 || heads == 0 || (heads % kHeadGroup) != 0) {
    return false;
  }
  if (window == 0 && start + tokens > 2048) {
    return false;
  }
  const dim3 grid(HeadGroups(heads), TokenTiles(tokens));
  hipLaunchKernelGGL(MlaBandStatsKernel, grid, dim3(kThreads), 0, stream, sinks,
                     heads, start, tokens, window, ScorePtr(work),
                     StatsPtr(work, tokens, heads), g_fault);
  return Launched(hipPeekAtLastError());
}

bool MlaBandLaunchValue(const __half* cache, std::uint32_t heads,
                        std::uint32_t start, std::uint32_t tokens, int window,
                        void* work, __half* lat, hipStream_t stream) {
  if (cache == nullptr || work == nullptr || lat == nullptr) {
    return false;
  }
  if (tokens < 9 || tokens > 2048 || heads == 0 || (heads % kHeadGroup) != 0) {
    return false;
  }
  if (window == 0 && start + tokens > 2048) {
    return false;
  }
  const dim3 grid(kMlaLatent / 128, HeadGroups(heads), TokenTiles(tokens));
  hipLaunchKernelGGL(MlaBandValueKernel, grid, dim3(kThreads), 0, stream, cache,
                     heads, start, tokens, window, ScorePtr(work),
                     StatsPtr(work, tokens, heads), lat, g_fault);
  return Launched(hipPeekAtLastError());
}

bool MlaBandAttend(const __half* query, const __half* cache, const float* sinks,
                   std::uint32_t heads, std::uint32_t start,
                   std::uint32_t tokens, int window, void* work, __half* lat,
                   hipStream_t stream) {
  if (!ArgsOk(query, cache, sinks, lat, heads, start, tokens, window) ||
      work == nullptr) {
    return false;
  }
  if (!MlaBandLaunchScore(query, cache, heads, start, tokens, window, work,
                          stream)) {
    return false;
  }
  if (!MlaBandLaunchStats(sinks, heads, start, tokens, window, work, stream)) {
    return false;
  }
  return MlaBandLaunchValue(cache, heads, start, tokens, window, work, lat,
                            stream);
}

}  // namespace superroc::models::hy4_flash::rocm
