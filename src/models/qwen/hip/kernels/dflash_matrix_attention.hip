// Attention of a DFlash drafter's block on the matrix unit: all rows of the
// block in one read of the keys and values that its window holds.
//
// The keys (the window's history, then the block's own) go in runs of 128. A
// workgroup takes one KV head and one run for up to eight block rows. Its eight
// waves score sixteen keys each for the four query heads of every row, take the
// weights against the run's largest score, and add sixteen dimensions each of
// the run's weighted values. The runs are merged by a second launch.
//
// Queries, keys and values enter as halves. That changes a draft now and then,
// never a reply: the target model checks every drafted token.
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/matrix_rows.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"

namespace superroc::hip::kernels {
namespace {

using namespace matrix_rows;

constexpr std::uint32_t kDim = 128;     // of a head
constexpr std::uint32_t kKeys = 16;     // of a tile
constexpr std::uint32_t kGroup = 4;     // query heads per KV head
constexpr std::uint32_t kTileRows = 4;  // block rows of a tile of 16 pairs
constexpr std::uint32_t kSlices = kDim / 16;
constexpr std::uint32_t kWaves = 8;  // of a workgroup: a key tile and a slice
constexpr std::uint32_t kThreads = 32 * kWaves;
constexpr std::uint32_t kRun = kWaves * kKeys;
constexpr std::uint32_t kMaxRuns = 64;
constexpr float kWeightScale = 1024.0F;  // keeps small weights exact as halves
static_assert(kSlices == kWaves);

struct BlockArgs {
  const float* q;       // [row][head][kDim]
  const float* hist_k;  // ring [slot][KV head][kDim]
  const float* hist_v;
  const float* block_k;  // [row][KV head][kDim]
  const float* block_v;
  float* acc;  // [run][row][head][kDim]
  float* top;  // [run][row][head]{largest score, sum}
  const std::uint32_t* device_pos;
  std::uint32_t current_pos;
  std::uint32_t history_length;
  std::uint32_t rows;
  std::uint32_t window;
  std::uint32_t kv_heads;
  std::uint32_t capacity;
  float scale;
  bool causal;
};

/// Four floats as halves.
__device__ __forceinline__ void ToHalves(float4 x, _Float16* to) {
  to[0] = static_cast<_Float16>(x.x);
  to[1] = static_cast<_Float16>(x.y);
  to[2] = static_cast<_Float16>(x.z);
  to[3] = static_cast<_Float16>(x.w);
}

/// blockIdx: KV head, run, group of kTiles * kTileRows block rows.
template<std::uint32_t kTiles>
__global__ void __launch_bounds__(kThreads)
    BlockAttentionKernel(const BlockArgs a) {
  __shared__
      __attribute__((aligned(16))) std::uint16_t qt[kTiles * kSlices * kTile];
  __shared__
      __attribute__((aligned(16))) std::uint16_t vt[kWaves * kSlices * kTile];
  __shared__
      __attribute__((aligned(16))) std::uint16_t pt[kTiles * kWaves * kTile];
  __shared__ float s_top[kTiles * 16];
  __shared__ float s_sum[kWaves][kTiles * 16];

  std::uint32_t current_pos = a.current_pos;
  std::uint32_t history_length = a.history_length;
  if (a.device_pos != nullptr) {
    current_pos = __builtin_amdgcn_readfirstlane(*a.device_pos);
    history_length = current_pos;
  }
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half_id = lane / 16;
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const std::uint32_t kv = blockIdx.x;
  const std::uint32_t row0 = blockIdx.z * kTiles * kTileRows;
  const std::uint32_t kv_dim = a.kv_heads * kDim;
  const std::size_t q_dim = std::size_t{kv_dim} * kGroup;
  const std::uint32_t start =
      current_pos + 1 > a.window ? current_pos + 1 - a.window : 0;
  const std::uint32_t history =
      history_length > start ? history_length - start : 0;
  const std::uint32_t total = history + a.rows;
  const std::uint32_t slot0 = start % a.capacity;
  const std::uint32_t run = blockIdx.y * kRun;

  // Pair p of a tile: block row p / kGroup, query head p % kGroup.
  if (threadIdx.x < kTiles * 16) {
    s_top[threadIdx.x] = -INFINITY;
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    // Eight values of a pair for each thread.
    const std::uint32_t pair = threadIdx.x % 16;
    const std::uint32_t at = threadIdx.x / 16 * 8;
    const std::uint32_t row = row0 + t * kTileRows + pair / kGroup;
    const float* from = a.q + (row < a.rows ? row : 0) * q_dim +
                        (kv * kGroup + pair % kGroup) * kDim + at;
    _Float16 x[8];
    ToHalves(*reinterpret_cast<const float4*>(from) * a.scale, x);
    ToHalves(*reinterpret_cast<const float4*>(from + 4) * a.scale, x + 4);
    std::uint16_t* const to = qt + t * kSlices * kTile + at / 16 * kTile +
                              at % 16 / 8 * kTileHalf + pair * 8;
#pragma unroll
    for (std::uint32_t e = 0; e < 8; ++e) {
      to[e] = __builtin_bit_cast(std::uint16_t, x[e]);
    }
  }

  // Of key `at` of the window: its place in the ring or in the block.
  const auto place = [&](const float* hist, const float* block,
                         std::uint32_t at) {
    at = min(at, total - 1);
    std::uint32_t slot = slot0 + at;
    slot = slot >= a.capacity ? slot - a.capacity : slot;
    return at < history
               ? hist + std::size_t{slot} * kv_dim + kv * kDim
               : block + std::size_t{at - history} * kv_dim + kv * kDim;
  };
  // A lane reads half of key `sub` for the scores, the lane 16 further on the
  // other half, and 32 values each of the keys 2n and 2n + 1 of its tile.
  const std::uint32_t v_key = lane % 8 * 2;
  const std::uint32_t v_dim = lane / 8 * 32;
  float4 k_raw[kDim / 8];
  float4 v_raw[2][8];
  {
    const auto* k = reinterpret_cast<const float4*>(
        place(a.hist_k, a.block_k, run + wave * kKeys + sub) +
        half_id * (kDim / 2));
    const auto* v0 = reinterpret_cast<const float4*>(
        place(a.hist_v, a.block_v, run + wave * kKeys + v_key) + v_dim);
    const auto* v1 = reinterpret_cast<const float4*>(
        place(a.hist_v, a.block_v, run + wave * kKeys + v_key + 1) + v_dim);
#pragma unroll
    for (std::uint32_t j = 0; j < kDim / 8; ++j) {
      k_raw[j] = k[j];
    }
#pragma unroll
    for (std::uint32_t j = 0; j < 8; ++j) {
      v_raw[0][j] = v0[j];
      v_raw[1][j] = v1[j];
    }
  }
  __syncthreads();

  v8f s[kTiles];
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    s[t] = Zeros();
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kSlices / 2; ++j) {
    union {
      _Float16 h[16];
      v16h f;
      std::uint32_t w[8];
    } mine;
    union {
      v16h f;
      std::uint32_t w[8];
    } other;
#pragma unroll
    for (std::uint32_t e = 0; e < 4; ++e) {
      ToHalves(k_raw[j * 4 + e], mine.h + e * 4);
    }
    mine.f = Finish(mine.f);
#pragma unroll
    for (std::uint32_t e = 0; e < 8; ++e) {
      other.w[e] = Neighbour<16>(mine.w[e]);
    }
    const v16h low = Finish(half_id == 0 ? mine.f : other.f);
    const v16h high = Finish(half_id == 0 ? other.f : mine.f);
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
      const std::uint16_t* const from =
          qt + (t * kSlices + j) * kTile + sub * 8;
      s[t] = Wmma(LoadTileRow(from), low, s[t]);
      s[t] = Wmma(LoadTileRow(from + kSlices / 2 * kTile), high, s[t]);
      KeepOrder();
    }
  }
  std::uint16_t* const v_to = vt + (wave * kSlices + v_dim / 16) * kTile +
                              v_key / 8 * kTileHalf + v_key % 8;
#pragma unroll
  for (std::uint32_t j = 0; j < 8; ++j) {
    _Float16 x[4];
    _Float16 y[4];
    ToHalves(v_raw[0][j], x);
    ToHalves(v_raw[1][j], y);
#pragma unroll
    for (std::uint32_t e = 0; e < 4; ++e) {
      const std::uint32_t d = j * 4 + e;
      *reinterpret_cast<std::uint32_t*>(v_to + d / 16 * kTile + d % 16 * 8) =
          __builtin_bit_cast(std::uint32_t, v2h{x[e], y[e]});
    }
    KeepOrder();
  }

  const std::uint32_t key = run + wave * kKeys + sub;
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t row = row0 + t * kTileRows + i / 2;
      const std::uint32_t own = key - history;  // of a block key
      const bool seen =
          row < a.rows &&
          (key < history ? start + key + a.window > current_pos + row
                         : key < total && (!a.causal || own <= row) &&
                               own < row + a.window && row < own + a.window);
      s[t][i] = seen ? s[t][i] : -INFINITY;
      const float top = HalfWaveMax(s[t][i]);
      if (sub == 0) {
        atomicMax(&s_top[t * 16 + 2 * i + half_id], top);
      }
    }
    s[t] = Finish(s[t]);
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    std::uint16_t* const p_to = pt + (t * kWaves + wave) * kTile +
                                sub / 8 * kTileHalf + half_id * 8 + sub % 8;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t pair = t * 16 + 2 * i + half_id;
      const float p = s[t][i] == -INFINITY ? 0.0F : expf(s[t][i] - s_top[pair]);
      p_to[i * 16] = __builtin_bit_cast(
          std::uint16_t, static_cast<_Float16>(p * kWeightScale));
      const float sum = HalfWaveSum(p);
      if (sub == 0) {
        s_sum[wave][pair] = sum;
      }
    }
  }
  __syncthreads();

  const std::size_t base = std::size_t{blockIdx.y} * a.rows;
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    v8f o = Zeros();
#pragma unroll
    for (std::uint32_t j = 0; j < kWaves; ++j) {
      o = Wmma(LoadTileRow(pt + (t * kWaves + j) * kTile + sub * 8),
               LoadTileRow(vt + (j * kSlices + wave) * kTile + sub * 8), o);
      KeepOrder();
    }
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t row = row0 + t * kTileRows + i / 2;
      if (row < a.rows) {
        a.acc[(base + row) * q_dim +
              (kv * kGroup + (2 * i + half_id) % kGroup) * kDim + wave * 16 +
              sub] = o[i] * (1.0F / kWeightScale);
      }
    }
  }
  if (threadIdx.x < kTiles * 16) {
    const std::uint32_t pair = threadIdx.x;
    const std::uint32_t row = row0 + pair / kGroup;
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      sum += s_sum[w][pair];
    }
    if (row < a.rows) {
      float* to = a.top + ((base + row) * a.kv_heads * kGroup + kv * kGroup +
                           pair % kGroup) *
                              2;
      to[0] = s_top[pair];
      to[1] = sum;
    }
  }
}

/// Merges the runs of one head of one row a wave.
__global__ void __launch_bounds__(kThreads)
    BlockMergeKernel(const float* acc, const float* top, float* out,
                     std::uint32_t row_heads, std::uint32_t runs) {
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t at =
      __builtin_amdgcn_readfirstlane(blockIdx.x * kWaves + threadIdx.x / 32);
  if (at >= row_heads) {
    return;
  }
  float best = -INFINITY;
  for (std::uint32_t r = 0; r < runs; ++r) {
    best = fmaxf(best, top[(std::size_t{r} * row_heads + at) * 2]);
  }
  constexpr std::uint32_t kAhead = 8;
  float sum = 0.0F;
  float4 o = {0.0F, 0.0F, 0.0F, 0.0F};
  for (std::uint32_t r = 0; r < runs; r += kAhead) {
    float4 x[kAhead];
    float2 y[kAhead];
#pragma unroll
    for (std::uint32_t j = 0; j < kAhead; ++j) {
      const std::size_t from =
          std::size_t{min(r + j, runs - 1)} * row_heads + at;
      x[j] = reinterpret_cast<const float4*>(acc + from * kDim)[lane];
      y[j] = reinterpret_cast<const float2*>(top)[from];
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kAhead; ++j) {
      const float w =
          r + j < runs && y[j].x > -INFINITY ? expf(y[j].x - best) : 0.0F;
      sum += w * y[j].y;
      o += x[j] * w;
    }
  }
  reinterpret_cast<float4*>(out + std::size_t{at} * kDim)[lane] =
      o * (sum > 0.0F ? 1.0F / sum : 0.0F);
}

bool MatrixAttentionOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_DFLASH_ATTN_MATRIX");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return on;
}

}  // namespace

bool LaunchDFlashNonCausalAttentionMatrix(
    const float* q, const float* injected_k, const float* injected_v,
    const float* block_k, const float* block_v, float* out,
    std::uint32_t current_pos, std::uint32_t history_length,
    std::uint32_t block_count, std::uint32_t sliding_window,
    std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, float scale, hipStream_t stream,
    std::uint32_t history_capacity, float* scratch,
    std::size_t scratch_elements, bool causal,
    const std::uint32_t* d_current_pos) {
  if (!MatrixAttentionOn() || scratch == nullptr || block_count == 0 ||
      head_dim != kDim || num_kv_heads == 0 ||
      num_q_heads != num_kv_heads * kGroup || sliding_window == 0 ||
      history_capacity == 0) {
    return false;
  }
  // A captured launch serves every position: it takes the runs of a full
  // window, and those behind the last key weigh nothing.
  const std::uint32_t start =
      current_pos + 1 > sliding_window ? current_pos + 1 - sliding_window : 0;
  const std::uint64_t history =
      d_current_pos != nullptr
          ? sliding_window - 1
          : (history_length > start ? history_length - start : 0);
  const std::uint64_t runs = (history + block_count + kRun - 1) / kRun;
  const std::size_t rows = std::size_t{block_count} * num_q_heads;
  if (runs > kMaxRuns || history > history_capacity ||
      runs * rows * (kDim + 2) > scratch_elements) {
    return false;
  }
  BlockArgs a{};
  a.q = q;
  a.hist_k = injected_k;
  a.hist_v = injected_v;
  a.block_k = block_k;
  a.block_v = block_v;
  a.acc = scratch;
  a.top = scratch + runs * rows * kDim;
  a.device_pos = d_current_pos;
  a.current_pos = current_pos;
  a.history_length = history_length;
  a.rows = block_count;
  a.window = sliding_window;
  a.kv_heads = num_kv_heads;
  a.capacity = history_capacity;
  a.scale = scale;
  a.causal = causal;
  const auto n = static_cast<std::uint32_t>(runs);
  if (block_count <= kTileRows) {
    BlockAttentionKernel<1><<<dim3(num_kv_heads, n), kThreads, 0, stream>>>(a);
  } else {
    BlockAttentionKernel<2>
        <<<dim3(num_kv_heads, n,
                (block_count + 2 * kTileRows - 1) / (2 * kTileRows)),
           kThreads, 0, stream>>>(a);
  }
  SUPERROC_CHECK_LAUNCH("BlockAttentionKernel");
  BlockMergeKernel<<<(static_cast<std::uint32_t>(rows) + kWaves - 1) / kWaves,
                     kThreads, 0, stream>>>(
      a.acc, a.top, out, static_cast<std::uint32_t>(rows), n);
  SUPERROC_CHECK_LAUNCH("BlockMergeKernel");
  return true;
}

}  // namespace superroc::hip::kernels
#endif  // defined(ENGINE_ENABLE_HIP)
