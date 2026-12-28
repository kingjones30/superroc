// Attention of Inkling's reply steps over the whole conversation, for one row
// or the rows of a check pass, from the int8 shadow of the K/V planes: one
// read per key and one pass over the keys.
//
// The keys go in tiles of 16 and runs of eight tiles, both counted from
// position 0. The blocks of a KV head take the runs in turn, so together they
// read its planes from front to back: with a stretch of the keys for each
// block instead, the memory gives a quarter to a third less. A block serves up
// to five query rows, each with the three query heads of its group: fifteen
// pairs in the sixteen rows of the matrix unit. Each of its waves scores one
// tile of the run; the weights are taken against the largest score so far; then
// each wave adds sixteen dimensions of the run's weighted values. The next run
// is read meanwhile.
//
// The int8 values enter the products as exact halves. A key's scale multiplies
// its scores, a value's scale the weight that stands before it.
//
// A row's bits do not depend on the rows beside it: the runs and their blocks
// follow from the positions, and from a tile that holds keys behind the first
// row on, every row takes its own copy of the values, zero behind its position.
//
// A layer with a window reads half-precision K and V from a ring: a row sees
// `window` keys, itself included. The pass starts at the run of the first
// row's oldest key, and a plane row is the key's place in the ring. Keys
// outside a row's window or behind its position weigh nothing.
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <type_traits>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/matrix_rows.hpp"
#include "src/models/inkling2/hip/inkling2_full_attention.hpp"
#include "src/models/inkling2/hip/inkling2_qfold.hpp"
#include "src/models/inkling2/inkling2_state.hpp"

namespace superroc::hip {
namespace {

using namespace matrix_rows;

constexpr std::uint32_t kDim = 128;  // of a head
constexpr std::uint32_t kKeys = 16;  // of a tile
constexpr std::uint32_t kGroup = 3;  // query heads per KV head
constexpr std::uint32_t kRows = 5;   // query rows a wave
constexpr std::uint32_t kSlices = kDim / 16;
constexpr float kQueryScale = 0.0625F;  // keeps q in range as halves
constexpr float kScoreScale = 1.4142135623730951F;  // 16 / sqrt(128)
constexpr float kWeightScale = 256.0F;
constexpr std::uint32_t kWaves = 8;  // of a block, one tile and one slice each
constexpr std::uint32_t kThreads = 32 * kWaves;
constexpr std::uint32_t kRun = kWaves * kKeys;
constexpr std::uint32_t kSplits = 7;  // blocks per KV head and five rows
static_assert(kSlices == kWaves);

struct FullRowsArgs {
  const float* q;
  const std::int8_t* k;
  const std::int8_t* v;
  const float* k_scale;
  const float* v_scale;
  const float* table;
  float* part;  // per row: [split][head]{max, sum}, then [split][head][kDim]
  std::uint32_t q_stride;
  std::uint32_t table_stride;
  std::uint32_t part_stride;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t splits;
  std::uint32_t heads;
  std::uint32_t extent;
  std::uint32_t plane_rows;
};

/// Sixteen signed bytes as halves, exactly. A byte b with its sign bit flipped
/// is b + 128; behind the byte 0x64 it reads as the half 1024 + 128 + b.
__device__ __forceinline__ v16h Widen(uint4 raw) {
  const std::uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
  v8u h;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t u = w[i] ^ 0x80808080U;
    h[2 * i] = __builtin_amdgcn_perm(0x64646464U, u, 0x04010400U);
    h[2 * i + 1] = __builtin_amdgcn_perm(0x64646464U, u, 0x04030402U);
  }
  return __builtin_bit_cast(v16h, h) - static_cast<_Float16>(1152.0F);
}

/// Byte `at` of two words with their sign bits flipped as two halves, the first
/// word's in the low one.
__device__ __forceinline__ std::uint32_t Weave(std::uint32_t a, std::uint32_t b,
                                               std::uint32_t at) {
  const std::uint32_t h =
      __builtin_amdgcn_perm(b, a, 0x0C040C00U + at * 0x00010001U) | 0x64006400U;
  return __builtin_bit_cast(std::uint32_t, __builtin_bit_cast(v2h, h) -
                                               static_cast<_Float16>(1152.0F));
}

/// A block takes one KV head (blockIdx.y) and five rows (.z), and of the runs
/// of 128 keys every `splits`-th. Its eight waves score one tile of a run each,
/// then add the values of the whole run, sixteen dimensions a wave.
__global__ void __launch_bounds__(kThreads)
    FullRowsKernel(const FullRowsArgs a) {
  __shared__ __attribute__((aligned(16))) std::uint16_t qt[kSlices * kTile];
  __shared__
      __attribute__((aligned(16))) std::uint16_t vt[kWaves * kSlices * kTile];
  __shared__ __attribute__((aligned(16))) std::uint16_t pt[kWaves * kTile];
  __shared__ float s_top[16];  // the largest score of a pair so far
  __shared__ float s_sum[kWaves][16];

  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half_id = lane / 16;
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const std::uint32_t row0 = blockIdx.z * kRows;
  const std::uint32_t rows = min(a.n_rows - row0, kRows);
  const std::uint32_t t_end = a.pos0 + a.n_rows;
  const std::uint32_t plane = blockIdx.y * a.plane_rows;
  const std::uint32_t head0 = blockIdx.y * kGroup;

  // Pair p = row * kGroup + head. Element i of a sum belongs to the pair
  // 2 i + half_id, the column to key `sub` or to a dimension. A pair without a
  // row weighs nothing and is never written.
  const auto row_of = [&](std::uint32_t i) {
    return half_id == 0 ? 2 * i / kGroup : (2 * i + 1) / kGroup;
  };
  const auto head_of = [&](std::uint32_t i) {
    return head0 + (half_id == 0 ? 2 * i % kGroup : (2 * i + 1) % kGroup);
  };
  if (threadIdx.x < 16) {
    s_top[threadIdx.x] = threadIdx.x < rows * kGroup ? -INFINITY : INFINITY;
  }
  {
    // Eight values of a pair for each thread.
    const std::uint32_t pair = threadIdx.x % 16;
    const std::uint32_t at = threadIdx.x / 16 * 8;
    const std::uint32_t r = pair / kGroup;
    const bool live = r < rows;
    const float* from =
        a.q + static_cast<std::size_t>(row0 + (live ? r : 0)) * a.q_stride +
        static_cast<std::size_t>(head0 + pair % kGroup) * kDim + at;
    std::uint16_t* const to =
        qt + at / 16 * kTile + at % 16 / 8 * kTileHalf + pair * 8;
#pragma unroll
    for (std::uint32_t e = 0; e < 8; e += 4) {
      const float4 x = *reinterpret_cast<const float4*>(from + e);
      const float f[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        to[e + j] = __builtin_bit_cast(
            std::uint16_t,
            static_cast<_Float16>(live ? f[j] * kQueryScale : 0.0F));
      }
    }
  }
  float m[8];
  float l[8];
  v8f o;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.0F;
    o[i] = 0.0F;
  }

  // A lane reads half of key `sub` for the scores, the lane 16 further on the
  // other half, and 32 values each of the keys 2n and 2n + 1 of the tile.
  const std::uint32_t v_key = lane % 8 * 2;
  const std::uint32_t v_dim = lane / 8 * 32;
  uint4 k_raw[kSlices / 2];
  uint4 v_raw[4];
  float k_scale;
  float v_scale;
  const auto fetch = [&](std::uint32_t tb) {
    const std::uint32_t last = t_end - 1;
    const std::uint32_t key = plane + min(tb + sub, last);
    const std::uint32_t k_at = key * kDim + half_id * (kDim / 2);
    const std::uint32_t v0 = (plane + min(tb + v_key, last)) * kDim + v_dim;
    const std::uint32_t v1 = (plane + min(tb + v_key + 1, last)) * kDim + v_dim;
#pragma unroll
    for (std::uint32_t s = 0; s < kSlices / 2; ++s) {
      k_raw[s] = LoadAt<uint4>(a.k + s * 16, k_at);
    }
    k_scale = LoadAt<float>(a.k_scale, key * sizeof(float));
    v_scale = LoadAt<float>(a.v_scale, key * sizeof(float));
#pragma unroll
    for (std::uint32_t j = 0; j < 2; ++j) {
      v_raw[j] = LoadAt<uint4>(a.v + j * 16, v0);
      v_raw[2 + j] = LoadAt<uint4>(a.v + j * 16, v1);
    }
  };

  std::uint16_t* const v_to = vt + wave * kSlices * kTile + v_dim / 16 * kTile +
                              v_key / 8 * kTileHalf + v_key % 8;
  std::uint16_t* const p_to =
      pt + wave * kTile + sub / 8 * kTileHalf + half_id * 8 + sub % 8;
  const std::uint32_t step = a.splits * kRun;
  const std::uint32_t begin = blockIdx.x * kRun;
  if (begin < t_end) {
    fetch(begin + wave * kKeys);
  }
  __syncthreads();
  for (std::uint32_t run = begin; run < t_end; run += step) {
    const std::uint32_t tb = run + wave * kKeys;
    v8f s = Zeros();
#pragma unroll
    for (std::uint32_t j = 0; j < kSlices / 2; ++j) {
      const uint4 mine = k_raw[j];
      const uint4 other = {Neighbour<16>(mine.x), Neighbour<16>(mine.y),
                           Neighbour<16>(mine.z), Neighbour<16>(mine.w)};
      const std::uint16_t* const from = qt + j * kTile + sub * 8;
      s = Wmma(LoadTileRow(from), Finish(Widen(half_id == 0 ? mine : other)),
               s);
      KeepOrder();
      s = Wmma(LoadTileRow(from + kSlices / 2 * kTile),
               Finish(Widen(half_id == 0 ? other : mine)), s);
      KeepOrder();
    }
    // Done here: put off to their use, the products would keep the whole
    // tile's keys in registers behind the next read.
    s = Finish(s);
    const float to_score = k_scale * kScoreScale;
    const float to_weight = v_scale * kWeightScale;
#pragma unroll
    for (std::uint32_t j = 0; j < 2; ++j) {
      const std::uint32_t x[4] = {v_raw[j].x, v_raw[j].y, v_raw[j].z,
                                  v_raw[j].w};
      const std::uint32_t y[4] = {v_raw[2 + j].x, v_raw[2 + j].y,
                                  v_raw[2 + j].z, v_raw[2 + j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
#pragma unroll
        for (std::uint32_t b = 0; b < 4; ++b) {
          *reinterpret_cast<std::uint32_t*>(v_to + j * kTile +
                                            (w * 4 + b) * 8) =
              Weave(x[w] ^ 0x80808080U, y[w] ^ 0x80808080U, b);
        }
        KeepOrder();
      }
    }
    if (run + step < t_end) {
      fetch(tb + step);
    }

    // The bias of a key's distance, and nothing behind a row's position.
    const std::uint32_t key = tb + sub;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t r = row_of(i);
      const std::uint32_t at = a.pos0 + row0 + r;
      const std::uint32_t distance = min(at > key ? at - key : 0U, a.extent);
      const float bias =
          LoadAt<float>(a.table, ((row0 + (r < rows ? r : 0)) * a.table_stride +
                                  distance * a.heads + head_of(i)) *
                                     sizeof(float));
      s[i] = key <= at ? s[i] * to_score + bias : -INFINITY;
    }
    s = Finish(s);
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const float top = HalfWaveMax(s[i]);
      if (sub == 0) {
        atomicMax(&s_top[2 * i + half_id], top);
      }
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const float now = s_top[2 * i + half_id];
      // One while the largest score stays, also before a row's first key.
      const float shrink = now > m[i] ? expf(m[i] - now) : 1.0F;
      m[i] = now;
      o[i] *= shrink;
      const float p = s[i] == -INFINITY ? 0.0F : expf(s[i] - now);
      l[i] = l[i] * shrink + p;
      p_to[i * 16] = __builtin_bit_cast(std::uint16_t,
                                        static_cast<_Float16>(p * to_weight));
    }
    o = Finish(o);
    __syncthreads();

    // The run's values, sixteen dimensions of every tile.
    const std::uint16_t* const v_from = vt + wave * kTile + sub * 8;
#pragma unroll
    for (std::uint32_t j = 0; j < kWaves; ++j) {
      const std::uint32_t t0 = run + j * kKeys;
      const v16h weights = LoadTileRow(pt + j * kTile + sub * 8);
      const v16h values = LoadTileRow(v_from + j * kSlices * kTile);
      if (t0 + kKeys - 1 <= a.pos0) {
        o = Wmma(weights, values, o);
      } else {
        for (std::uint32_t r = 0; r < rows; ++r) {
          const std::uint32_t at = a.pos0 + row0 + r;
          const std::uint32_t keep = at < t0 ? 0 : min(at - t0 + 1, kKeys);
          v8u kept = __builtin_bit_cast(v8u, values);
#pragma unroll
          for (std::uint32_t e = 0; e < 8; ++e) {
            kept[e] &= keep >= 2 * e + 2   ? 0xFFFFFFFFU
                       : keep == 2 * e + 1 ? 0x0000FFFFU
                                           : 0U;
          }
          const v8f sum = Wmma(weights, __builtin_bit_cast(v16h, kept), o);
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            o[i] = row_of(i) == r ? sum[i] : o[i];
          }
          o = Finish(o);
        }
      }
      KeepOrder();
    }
    __syncthreads();
  }

#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const float sum = HalfWaveSum(l[i]);
    if (sub == 0) {
      s_sum[wave][2 * i + half_id] = sum;
    }
  }
  __syncthreads();
  if (threadIdx.x < rows * kGroup) {
    const std::uint32_t pair = threadIdx.x;
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      sum += s_sum[w][pair];
    }
    float* part =
        a.part + static_cast<std::size_t>(row0 + pair / kGroup) * a.part_stride;
    const std::size_t slot =
        static_cast<std::size_t>(blockIdx.x) * a.heads + head0 + pair % kGroup;
    part[slot * 2] = s_top[pair];
    part[slot * 2 + 1] = sum;
  }
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const std::uint32_t r = row_of(i);
    if (r < rows) {
      const std::size_t slot =
          static_cast<std::size_t>(blockIdx.x) * a.heads + head_of(i);
      a.part[static_cast<std::size_t>(row0 + r) * a.part_stride +
             static_cast<std::size_t>(a.splits) * a.heads * 2 + slot * kDim +
             wave * 16 + sub] = o[i] * (1.0F / kWeightScale);
    }
  }
}

struct CombineArgs {
  const float* part;
  const float* gate;  // null: none
  float* out;
  std::int8_t* codes;  // null: the block format is not written
  float* deltas;
  std::uint32_t part_stride;
  std::uint32_t gate_stride;
  std::uint32_t out_stride;
  std::uint32_t splits;
  std::uint32_t heads;
};

/// The splits of a row become its output: sum of e^(m_s - M) o_s over the sum
/// of e^(m_s - M) l_s and the silent key e^-M, times the gate's sigmoid. One
/// value per thread; blockIdx.y is the row.
__global__ void __launch_bounds__(256) FullCombineKernel(const CombineArgs a) {
  constexpr std::uint32_t kBatch = 8;
  const std::uint32_t at = blockIdx.x * 256 + threadIdx.x;
  if (at >= a.heads * kDim) {
    return;
  }
  const std::size_t row = blockIdx.y;
  const std::uint32_t head = at / kDim;
  const float* part = a.part + row * a.part_stride;
  const float* sums =
      part + static_cast<std::size_t>(a.splits) * a.heads * 2 + at;
  const auto pair_of = [&](std::uint32_t s) {
    return reinterpret_cast<const float2*>(part)[s * a.heads + head];
  };
  float top = -INFINITY;
  for (std::uint32_t s = 0; s < a.splits; s += kBatch) {
    float2 x[kBatch];
#pragma unroll
    for (std::uint32_t j = 0; j < kBatch; ++j) {
      x[j] = pair_of(min(s + j, a.splits - 1));
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kBatch; ++j) {
      top = fmaxf(top, x[j].x);
    }
  }
  float weight = expf(-top);
  float sum = 0.0F;
  for (std::uint32_t s = 0; s < a.splits; s += kBatch) {
    float2 x[kBatch];
    float y[kBatch];
#pragma unroll
    for (std::uint32_t j = 0; j < kBatch; ++j) {
      const std::uint32_t i = min(s + j, a.splits - 1);
      x[j] = pair_of(i);
      y[j] = sums[static_cast<std::size_t>(i) * a.heads * kDim];
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kBatch; ++j) {
      const float w = s + j < a.splits ? expf(x[j].x - top) : 0.0F;
      weight += w * x[j].y;
      sum += w * y[j];
    }
  }
  float v = sum / weight;
  if (a.gate != nullptr) {
    v *= 1.0F / (1.0F + expf(-a.gate[row * a.gate_stride + at]));
  }
  a.out[row * a.out_stride + at] = v;
  if (a.codes != nullptr) {
    Inkling2QFoldAttnWave(v, at, a.codes, a.deltas);
  }
}

/// SUPERROC_INK_FULL_ONEPASS, read once: 0 keeps the kernels that read the keys
/// for the scores and the values after them.
bool OnePassOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_FULL_ONEPASS");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return on;
}

constexpr float kWindowWeightScale = 1024.0F;
constexpr std::uint32_t kWindowSplits = 9;  // a run each for 1,024 keys

struct WindowRowsArgs {
  const float* q;
  const __half* k;
  const __half* v;
  const float* table;
  float* part;
  std::uint32_t q_stride;
  std::uint32_t table_stride;
  std::uint32_t part_stride;
  std::uint32_t pos0;
  std::uint32_t n_rows;
  std::uint32_t splits;
  std::uint32_t heads;
  std::uint32_t extent;
  std::uint32_t plane_rows;
  std::uint32_t window;
};

/// FullRowsKernel for rows that see `window` keys, half-precision planes. A
/// block takes one KV head, five rows and every `splits`-th run of 128 keys
/// from the first row's oldest.
template<std::uint32_t kTiles>
__global__ void __launch_bounds__(kThreads)
    WindowRowsKernel(const WindowRowsArgs a) {
  __shared__
      __attribute__((aligned(16))) std::uint16_t qt[kTiles * kSlices * kTile];
  __shared__
      __attribute__((aligned(16))) std::uint16_t vt[kWaves * kSlices * kTile];
  __shared__
      __attribute__((aligned(16))) std::uint16_t pt[kTiles * kWaves * kTile];
  __shared__ float s_top[kTiles * 16];
  __shared__ float s_sum[kWaves][kTiles * 16];

  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half_id = lane / 16;
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const std::uint32_t row0 = blockIdx.z * kTiles * kRows;
  const std::uint32_t rows = min(a.n_rows - row0, kTiles * kRows);
  const auto oldest = [&](std::uint32_t at) {
    return at >= a.window ? at + 1 - a.window : 0U;
  };
  const std::uint32_t t_first = oldest(a.pos0);
  const std::uint32_t t_common = oldest(a.pos0 + a.n_rows - 1);
  const std::uint32_t t_end = a.pos0 + a.n_rows;
  const std::uint32_t plane = blockIdx.y * a.plane_rows;
  const std::uint32_t head0 = blockIdx.y * kGroup;

  const auto row_of = [&](std::uint32_t i) {
    return half_id == 0 ? 2 * i / kGroup : (2 * i + 1) / kGroup;
  };
  const auto head_of = [&](std::uint32_t i) {
    return head0 + (half_id == 0 ? 2 * i % kGroup : (2 * i + 1) % kGroup);
  };
  if (threadIdx.x < kTiles * 16) {
    const std::uint32_t t = threadIdx.x / 16;
    const std::uint32_t pair = threadIdx.x % 16;
    const std::uint32_t r = t * kRows + pair / kGroup;
    s_top[threadIdx.x] =
        pair < kRows * kGroup && r < rows ? -INFINITY : INFINITY;
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    const std::uint32_t pair = threadIdx.x % 16;
    const std::uint32_t at = threadIdx.x / 16 * 8;
    const std::uint32_t r = t * kRows + pair / kGroup;
    const bool live = pair < kRows * kGroup && r < rows;
    const float* from =
        a.q + static_cast<std::size_t>(row0 + (live ? r : 0)) * a.q_stride +
        static_cast<std::size_t>(head0 + pair % kGroup) * kDim + at;
    std::uint16_t* const to = qt + (t * kSlices + at / 16) * kTile +
                              at % 16 / 8 * kTileHalf + pair * 8;
#pragma unroll
    for (std::uint32_t e = 0; e < 8; e += 4) {
      const float4 x = *reinterpret_cast<const float4*>(from + e);
      const float f[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        to[e + j] = __builtin_bit_cast(
            std::uint16_t,
            static_cast<_Float16>(live ? f[j] * kQueryScale : 0.0F));
      }
    }
  }
  float m[kTiles][8];
  float l[kTiles][8];
  v8f o[kTiles];
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      m[t][i] = -INFINITY;
      l[t][i] = 0.0F;
      o[t][i] = 0.0F;
    }
  }

  const std::uint32_t v_key = lane % 8 * 2;
  const std::uint32_t v_dim = lane / 8 * 32;
  uint4 k_raw[kSlices];
  uint4 v_raw[2][4];
  const std::uint32_t ring0 = t_first / a.plane_rows * a.plane_rows;
  const auto fetch = [&](std::uint32_t tb) {
    const auto slot_of = [&](std::uint32_t key) {
      key = min(max(key, t_first), t_end - 1);
      std::uint32_t slot = key - ring0;
      slot = min(slot, slot - a.plane_rows);
      slot = min(slot, slot - a.plane_rows);
      return slot;
    };
    const std::uint32_t k_at =
        ((plane + slot_of(tb + sub)) * kDim + half_id * (kDim / 2)) * 2;
    const std::uint32_t v0 = ((plane + slot_of(tb + v_key)) * kDim + v_dim) * 2;
    const std::uint32_t v1 =
        ((plane + slot_of(tb + v_key + 1)) * kDim + v_dim) * 2;
#pragma unroll
    for (std::uint32_t s = 0; s < kSlices; ++s) {
      k_raw[s] = LoadAt<uint4>(a.k, k_at + s * 16);
    }
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      v_raw[0][j] = LoadAt<uint4>(a.v, v0 + j * 16);
      v_raw[1][j] = LoadAt<uint4>(a.v, v1 + j * 16);
    }
  };

  std::uint16_t* const v_to = vt + (wave * kSlices + v_dim / 16) * kTile +
                              v_key / 8 * kTileHalf + v_key % 8;
  std::uint16_t* const p_to =
      pt + wave * kTile + sub / 8 * kTileHalf + half_id * 8 + sub % 8;
  const std::uint32_t step = a.splits * kRun;
  const std::uint32_t run0 = t_first / kRun;
  const std::uint32_t begin =
      (run0 + (blockIdx.x + a.splits - run0 % a.splits) % a.splits) * kRun;
  if (begin < t_end) {
    fetch(begin + wave * kKeys);
  }
  __syncthreads();
  for (std::uint32_t run = begin; run < t_end; run += step) {
    const std::uint32_t tb = run + wave * kKeys;
    v8f s[kTiles];
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
      s[t] = Zeros();
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kSlices / 2; ++j) {
      union Fragment {
        uint4 u[2];
        std::uint32_t w[8];
        v16h f;
      };
      Fragment mine;
      Fragment other;
      mine.u[0] = k_raw[2 * j];
      mine.u[1] = k_raw[2 * j + 1];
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
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
      s[t] = Finish(s[t]);
    }
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const std::uint32_t x[4] = {v_raw[0][j].x, v_raw[0][j].y, v_raw[0][j].z,
                                  v_raw[0][j].w};
      const std::uint32_t y[4] = {v_raw[1][j].x, v_raw[1][j].y, v_raw[1][j].z,
                                  v_raw[1][j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
        const std::uint32_t d = j * 8 + w * 2;
        std::uint16_t* const to = v_to + d / 16 * kTile + d % 16 * 8;
        *reinterpret_cast<std::uint32_t*>(to) =
            __builtin_amdgcn_perm(y[w], x[w], 0x05040100U);
        *reinterpret_cast<std::uint32_t*>(to + 8) =
            __builtin_amdgcn_perm(y[w], x[w], 0x07060302U);
      }
      KeepOrder();
    }
    if (run + step < t_end) {
      fetch(tb + step);
    }

    const std::uint32_t key = tb + sub;
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t r = t * kRows + row_of(i);
        const std::uint32_t at = a.pos0 + row0 + r;
        const std::uint32_t distance = min(at > key ? at - key : 0U, a.extent);
        const float bias = LoadAt<float>(
            a.table, ((row0 + (r < rows ? r : 0)) * a.table_stride +
                      distance * a.heads + head_of(i)) *
                         sizeof(float));
        s[t][i] = key <= at && key >= oldest(at) ? s[t][i] * kScoreScale + bias
                                                 : -INFINITY;
      }
      s[t] = Finish(s[t]);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const float top = HalfWaveMax(s[t][i]);
        if (sub == 0) {
          atomicMax(&s_top[t * 16 + 2 * i + half_id], top);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const float now = s_top[t * 16 + 2 * i + half_id];
        const float shrink = now > m[t][i] ? expf(m[t][i] - now) : 1.0F;
        m[t][i] = now;
        o[t][i] *= shrink;
        const float p = s[t][i] == -INFINITY ? 0.0F : expf(s[t][i] - now);
        l[t][i] = l[t][i] * shrink + p;
        p_to[t * kWaves * kTile + i * 16] = __builtin_bit_cast(
            std::uint16_t, static_cast<_Float16>(p * kWindowWeightScale));
      }
      o[t] = Finish(o[t]);
    }
    __syncthreads();

    const std::uint16_t* const v_from = vt + wave * kTile + sub * 8;
#pragma unroll
    for (std::uint32_t j = 0; j < kWaves; ++j) {
      const std::uint32_t t0 = run + j * kKeys;
      const v16h values = LoadTileRow(v_from + j * kSlices * kTile);
      if (t0 + kKeys - 1 <= a.pos0 && t0 >= t_common) {
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t) {
          o[t] = Wmma(LoadTileRow(pt + (t * kWaves + j) * kTile + sub * 8),
                      values, o[t]);
        }
      } else {
#pragma unroll
        for (std::uint32_t t = 0; t < kTiles; ++t) {
          const v16h weights =
              LoadTileRow(pt + (t * kWaves + j) * kTile + sub * 8);
#pragma unroll
          for (std::uint32_t r = 0; r < kRows; ++r) {
            const std::uint32_t row = t * kRows + r;
            if (row >= rows) {
              continue;
            }
            const std::uint32_t at = a.pos0 + row0 + row;
            const std::uint32_t from = oldest(at) > t0 ? oldest(at) - t0 : 0;
            const std::uint32_t to = at < t0 ? 0 : at - t0 + 1;
            v8u kept = __builtin_bit_cast(v8u, values);
#pragma unroll
            for (std::uint32_t e = 0; e < 8; ++e) {
              kept[e] &=
                  (2 * e >= from && 2 * e < to ? 0x0000FFFFU : 0U) |
                  (2 * e + 1 >= from && 2 * e + 1 < to ? 0xFFFF0000U : 0U);
            }
            const v8f sum = Wmma(weights, __builtin_bit_cast(v16h, kept), o[t]);
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              o[t][i] = row_of(i) == r ? sum[i] : o[t][i];
            }
            o[t] = Finish(o[t]);
          }
        }
      }
      KeepOrder();
    }
    __syncthreads();
  }

#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const float sum = HalfWaveSum(l[t][i]);
      if (sub == 0) {
        s_sum[wave][t * 16 + 2 * i + half_id] = sum;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < kTiles * 16) {
    const std::uint32_t pair = threadIdx.x;
    const std::uint32_t t = pair / 16;
    const std::uint32_t p = pair % 16;
    const std::uint32_t r = t * kRows + p / kGroup;
    if (p < kRows * kGroup && r < rows) {
      float sum = 0.0F;
#pragma unroll
      for (std::uint32_t w = 0; w < kWaves; ++w) {
        sum += s_sum[w][pair];
      }
      float* part = a.part + static_cast<std::size_t>(row0 + r) * a.part_stride;
      const std::size_t slot =
          static_cast<std::size_t>(blockIdx.x) * a.heads + head0 + p % kGroup;
      part[slot * 2] = s_top[pair];
      part[slot * 2 + 1] = sum;
    }
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t r = t * kRows + row_of(i);
      if (r < rows) {
        const std::size_t slot =
            static_cast<std::size_t>(blockIdx.x) * a.heads + head_of(i);
        a.part[static_cast<std::size_t>(row0 + r) * a.part_stride +
               static_cast<std::size_t>(a.splits) * a.heads * 2 + slot * kDim +
               wave * 16 + sub] = o[t][i] * (1.0F / kWindowWeightScale);
      }
    }
  }
}

}  // namespace

bool LaunchInkling2FullAttentionRows(const Inkling2FullAttention& x,
                                     hipStream_t stream) {
  if (!OnePassOn() || x.rows == 0 || x.head_dim != kDim || x.kv_heads == 0 ||
      x.heads != x.kv_heads * kGroup || x.q == nullptr || x.table == nullptr ||
      x.out == nullptr || x.k == nullptr || x.v == nullptr ||
      x.k_scale == nullptr || x.v_scale == nullptr || x.partials == nullptr ||
      x.pos0 + x.rows > x.plane_rows ||
      std::uint64_t{x.kv_heads} * x.plane_rows * kDim > UINT32_MAX ||
      (x.codes != nullptr && (x.rows != 1 || x.deltas == nullptr))) {
    return false;
  }
  static_assert(kSplits <= models::inkling2::kInkling2DattnMaxSplits);
  FullRowsArgs a{};
  a.q = x.q;
  a.k = x.k;
  a.v = x.v;
  a.k_scale = x.k_scale;
  a.v_scale = x.v_scale;
  a.table = x.table;
  a.part = x.partials;
  a.q_stride = x.q_stride;
  a.table_stride = x.table_stride;
  a.part_stride = x.partials_stride;
  a.pos0 = x.pos0;
  a.n_rows = x.rows;
  a.splits = kSplits;
  a.heads = x.heads;
  a.extent = x.extent;
  a.plane_rows = x.plane_rows;
  hipLaunchKernelGGL(FullRowsKernel,
                     dim3(a.splits, x.kv_heads, (x.rows + kRows - 1) / kRows),
                     dim3(kThreads), 0, stream, a);
  HIP_CHECK(hipGetLastError());
  CombineArgs c{};
  c.part = x.partials;
  c.gate = x.gate;
  c.out = x.out;
  c.codes = x.codes;
  c.deltas = x.deltas;
  c.part_stride = x.partials_stride;
  c.gate_stride = x.gate_stride;
  c.out_stride = x.out_stride;
  c.splits = a.splits;
  c.heads = x.heads;
  hipLaunchKernelGGL(FullCombineKernel,
                     dim3((x.heads * kDim + 255) / 256, x.rows), dim3(256), 0,
                     stream, c);
  HIP_CHECK(hipGetLastError());
  return true;
}

bool Inkling2WindowAttentionOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_WINDOW_ONEPASS");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return on;
}

bool LaunchInkling2WindowAttentionRows(const Inkling2WindowAttention& x,
                                       hipStream_t stream) {
  if (!Inkling2WindowAttentionOn() || x.rows == 0 || x.rows > 8 || x.head_dim != kDim ||
      x.heads != x.kv_heads * kGroup || x.q == nullptr || x.k == nullptr ||
      x.v == nullptr || x.table == nullptr || x.partials == nullptr ||
      x.out == nullptr || x.window == 0 || x.window > x.plane_rows ||
      (x.pos0 + x.rows > x.window && x.plane_rows < x.window + x.rows - 1) ||
      (x.codes != nullptr && (x.rows != 1 || x.deltas == nullptr))) {
    return false;
  }
  WindowRowsArgs a{};
  a.q = x.q;
  a.k = x.k;
  a.v = x.v;
  a.table = x.table;
  a.part = x.partials;
  a.q_stride = x.q_stride;
  a.table_stride = x.table_stride;
  a.part_stride = x.partials_stride;
  a.pos0 = x.pos0;
  a.n_rows = x.rows;
  a.splits = kWindowSplits;
  a.heads = x.heads;
  a.extent = x.extent;
  a.plane_rows = x.plane_rows;
  a.window = x.window;
  hipLaunchKernelGGL((WindowRowsKernel<1>),
                     dim3(a.splits, x.kv_heads, (x.rows + kRows - 1) / kRows),
                     dim3(kThreads), 0, stream, a);
  HIP_CHECK(hipGetLastError());
  CombineArgs c{};
  c.part = x.partials;
  c.gate = x.gate;
  c.out = x.out;
  c.codes = x.codes;
  c.deltas = x.deltas;
  c.part_stride = x.partials_stride;
  c.gate_stride = x.gate_stride;
  c.out_stride = x.out_stride;
  c.splits = a.splits;
  c.heads = x.heads;
  hipLaunchKernelGGL(FullCombineKernel,
                     dim3((x.heads * kDim + 255) / 256, x.rows), dim3(256), 0,
                     stream, c);
  HIP_CHECK(hipGetLastError());
  return true;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
