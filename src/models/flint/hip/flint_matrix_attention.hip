// Attention of reply steps and check passes over the whole conversation, from
// half-precision K/V planes with 128 values a head and 8 or 16 query heads per
// KV head (Flint, Muse Glimmer): all rows of a launch in one read of the keys,
// on the matrix unit.
//
// The keys go in tiles of 16 and runs of eight tiles, both counted from
// position 0. The blocks of a KV head take the runs in turn, so together they
// read the planes from front to back. Each of a block's eight waves scores one
// tile of the run; the weights are taken against the largest score so far; then
// each wave adds sixteen dimensions of the run's weighted values. The next run
// is read meanwhile.
//
// A layer with a window starts at the run that holds the first row's oldest
// key. Its planes may be a ring; the entries the pass itself has overwritten
// are then read from the caller's copy.
//
// A row's bits do not depend on the rows beside it: the runs and their blocks
// follow from the positions, and in a tile with keys that not every row sees,
// each row takes its own copy of the values, zero outside its keys.
#if defined(ENGINE_ENABLE_HIP)
#include <cstddef>
#include <cstdlib>
#include <string_view>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/matrix_rows.hpp"
#include "src/core/model_config.hpp"
#include "src/models/flint/hip/flint_matrix_attention.hpp"

namespace superroc::hip {
namespace {

using namespace matrix_rows;

constexpr std::uint32_t kDim = 128;  // of a head
constexpr std::uint32_t kKeys = 16;  // of a tile
constexpr std::uint32_t kSlices = kDim / 16;
constexpr std::uint32_t kWaves = 8;  // of a block, one tile and one slice each
constexpr std::uint32_t kThreads = 32 * kWaves;
constexpr std::uint32_t kRun = kWaves * kKeys;
constexpr std::uint32_t kBlocks = 40;  // that share the runs of a pass
constexpr float kQueryScale = 0.08838834764831845F;  // 1 / sqrt(128)
constexpr float kWeightScale = 1024.0F;  // keeps small weights exact as halves
static_assert(kSlices == kWaves);
// The mirrored ring is a whole number of turns of these runs and blocks.
static_assert(kRun == core::ModelConfig::kAttentionRunKeys &&
              kBlocks == core::ModelConfig::kAttentionRunBlocks);

struct RowsArgs {
  const float* q;   // [row][head][kDim]
  const __half* k;  // of the layer: [position][KV head][kDim]
  const __half* v;
  const __half* old_k;         // entries of a ring from before the pass, as
  const __half* old_v;         //   [row][KV head][kDim]; null: none
  float* part;                 // [row][head][split]{max, sum, values[kDim]}
  const std::uint32_t* d_pos;  // of the first row
  std::uint32_t rows;
  std::uint32_t kv_heads;
  std::uint32_t splits;
  std::uint32_t context;  // positions the planes hold
  std::uint32_t window;   // keys a row sees; 0: all
};

/// blockIdx: KV head, split, group of rows. kTiles tiles of 16 (row, query
/// head) pairs each.
template<std::uint32_t kGroup, std::uint32_t kTiles, bool kWindow>
__global__ void __launch_bounds__(kThreads) MatrixRowsKernel(const RowsArgs a) {
  constexpr std::uint32_t kTileRows = 16 / kGroup;
  __shared__
      __attribute__((aligned(16))) std::uint16_t qt[kTiles * kSlices * kTile];
  __shared__
      __attribute__((aligned(16))) std::uint16_t vt[kWaves * kSlices * kTile];
  __shared__
      __attribute__((aligned(16))) std::uint16_t pt[kTiles * kWaves * kTile];
  __shared__ float s_top[kTiles * 16];  // the largest score of a pair so far
  __shared__ float s_sum[kWaves][kTiles * 16];

  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half_id = lane / 16;
  const std::uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const std::uint32_t pos0 = __builtin_amdgcn_readfirstlane(*a.d_pos);
  const std::uint32_t row0 = blockIdx.z * kTiles * kTileRows;
  const std::uint32_t rows = min(a.rows - row0, kTiles * kTileRows);
  const std::uint32_t t_end =
      kWindow ? pos0 + a.rows : min(pos0 + a.rows, a.context);
  // The oldest key of the row at a position.
  const auto oldest = [&](std::uint32_t at) {
    return kWindow && at >= a.window ? at + 1 - a.window : 0U;
  };
  const std::uint32_t t_first = oldest(pos0);
  const std::uint32_t t_common = oldest(pos0 + a.rows - 1);
  const std::uint32_t kv_bytes = a.kv_heads * kDim * 2;
  const std::uint32_t kv_at = blockIdx.x * kDim * 2;
  const std::uint32_t heads = a.kv_heads * kGroup;
  const std::uint32_t head0 = blockIdx.x * kGroup;

  // Pair p of a tile: row p / kGroup of the tile, query head p % kGroup.
  // Element i of a sum belongs to the pair 2 i + half_id, the column to key
  // `sub` or to a dimension.
  if (threadIdx.x < kTiles * 16) {
    s_top[threadIdx.x] = -INFINITY;
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
    // Eight values of a pair for each thread.
    const std::uint32_t pair = threadIdx.x % 16;
    const std::uint32_t at = threadIdx.x / 16 * 8;
    const std::uint32_t r = t * kTileRows + pair / kGroup;
    const float* from = a.q +
                        (std::size_t{row0 + (r < rows ? r : 0)} * heads +
                         head0 + pair % kGroup) *
                            kDim +
                        at;
    std::uint16_t* const to = qt + (t * kSlices + at / 16) * kTile +
                              at % 16 / 8 * kTileHalf + pair * 8;
#pragma unroll
    for (std::uint32_t e = 0; e < 8; e += 4) {
      const float4 x = *reinterpret_cast<const float4*>(from + e);
      const float f[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        to[e + j] = __builtin_bit_cast(
            std::uint16_t, static_cast<_Float16>(f[j] * kQueryScale));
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

  // A lane reads half of key `sub` for the scores, the lane 16 further on the
  // other half, and 32 values each of the keys 2n and 2n + 1 of the tile.
  const std::uint32_t v_key = lane % 8 * 2;
  const std::uint32_t v_dim = lane / 8 * 32;
  uint4 k_raw[kSlices];
  uint4 v_raw[2][4];
  const std::uint32_t ring0 = kWindow ? t_first / a.context * a.context : 0;
  const auto fetch = [&](std::uint32_t tb) {
    const auto at = [&](const __half* plane, const __half* old,
                        std::uint32_t key, std::uint32_t offset) {
      key = min(max(key, t_first), t_end - 1);
      if constexpr (kWindow) {
        const std::uint32_t row = key + a.context - pos0;
        const bool kept = old != nullptr && key < pos0 && row < a.rows;
        // The keys span two rings and a few rows at most.
        std::uint32_t slot = key - ring0;
        slot = min(slot, slot - a.context);
        slot = min(slot, slot - a.context);
        return reinterpret_cast<const char*>(kept ? old : plane) +
               ((kept ? row : slot) * kv_bytes + kv_at + offset);
      } else {
        return key * kv_bytes + kv_at + offset;
      }
    };
    const auto load = [](const __half* plane, auto from, std::uint32_t j) {
      if constexpr (kWindow) {
        return *reinterpret_cast<const uint4*>(from + j * 16);
      } else {
        return LoadAt<uint4>(plane + j * 8, from);
      }
    };
    const auto k_at = at(a.k, a.old_k, tb + sub, half_id * kDim);
    const auto v0 = at(a.v, a.old_v, tb + v_key, v_dim * 2);
    const auto v1 = at(a.v, a.old_v, tb + v_key + 1, v_dim * 2);
#pragma unroll
    for (std::uint32_t j = 0; j < kSlices; ++j) {
      k_raw[j] = load(a.k, k_at, j);
    }
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      v_raw[0][j] = load(a.v, v0, j);
      v_raw[1][j] = load(a.v, v1, j);
    }
  };

  std::uint16_t* const v_to = vt + (wave * kSlices + v_dim / 16) * kTile +
                              v_key / 8 * kTileHalf + v_key % 8;
  std::uint16_t* const p_to =
      pt + wave * kTile + sub / 8 * kTileHalf + half_id * 8 + sub % 8;
  const std::uint32_t step = a.splits * kRun;
  const std::uint32_t run0 = t_first / kRun;
  const std::uint32_t begin =
      kWindow
          ? (run0 + (blockIdx.y + a.splits - run0 % a.splits) % a.splits) * kRun
          : blockIdx.y * kRun;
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
    // Done here: put off to their use, the products would keep the whole
    // tile's keys in registers behind the next read.
#pragma unroll
    for (std::uint32_t t = 0; t < kTiles; ++t) {
      s[t] = Finish(s[t]);
    }
    // Values 2w and 2w + 1 of two keys, those of one dimension side by side.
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
        const std::uint32_t r = t * kTileRows + 2 * i / kGroup;
        const std::uint32_t at = pos0 + row0 + r;
        s[t][i] =
            r < rows && key <= at && key >= oldest(at) ? s[t][i] : -INFINITY;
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
        // One while the largest score stays, also before a row's first key.
        const float shrink = now > m[t][i] ? expf(m[t][i] - now) : 1.0F;
        m[t][i] = now;
        o[t][i] *= shrink;
        const float p = s[t][i] == -INFINITY ? 0.0F : expf(s[t][i] - now);
        l[t][i] = l[t][i] * shrink + p;
        p_to[t * kWaves * kTile + i * 16] = __builtin_bit_cast(
            std::uint16_t, static_cast<_Float16>(p * kWeightScale));
      }
      o[t] = Finish(o[t]);
    }
    __syncthreads();

    // The run's values, sixteen dimensions of every tile.
    const std::uint16_t* const v_from = vt + wave * kTile + sub * 8;
#pragma unroll
    for (std::uint32_t j = 0; j < kWaves; ++j) {
      const std::uint32_t t0 = run + j * kKeys;
      const v16h values = LoadTileRow(v_from + j * kSlices * kTile);
      if (t0 + kKeys - 1 <= pos0 && t0 >= t_common) {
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
          for (std::uint32_t tr = 0; tr < kTileRows; ++tr) {
            const std::uint32_t at = pos0 + row0 + t * kTileRows + tr;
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
              o[t][i] = 2 * i / kGroup == tr ? sum[i] : o[t][i];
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
  const auto part_of = [&](std::uint32_t pair) {
    return a.part + ((std::size_t{row0 + pair / kGroup} * heads + head0 +
                      pair % kGroup) *
                         a.splits +
                     blockIdx.y) *
                        (kDim + 2);
  };
  if (threadIdx.x < rows * kGroup) {
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      sum += s_sum[w][threadIdx.x];
    }
    float* const to = part_of(threadIdx.x);
    to[0] = s_top[threadIdx.x];
    to[1] = sum;
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t pair = t * 16 + 2 * i + half_id;
      if (pair < rows * kGroup) {
        part_of(pair)[2 + wave * 16 + sub] = o[t][i] * (1.0F / kWeightScale);
      }
    }
  }
}

template<std::uint32_t kGroup, bool kWindow>
void Launch(const RowsArgs& a, hipStream_t stream) {
  constexpr std::uint32_t kTileRows = 16 / kGroup;
  // Three tiles fill the group memory of a block; the usual one or two leave
  // registers for more waves.
  const std::uint32_t tiles = (a.rows + kTileRows - 1) / kTileRows;
  const auto grid = [&](std::uint32_t per_block) {
    return dim3(a.kv_heads, a.splits, (tiles + per_block - 1) / per_block);
  };
  if (tiles == 1) {
    MatrixRowsKernel<kGroup, 1, kWindow><<<grid(1), kThreads, 0, stream>>>(a);
  } else {
    MatrixRowsKernel<kGroup, 2, kWindow><<<grid(2), kThreads, 0, stream>>>(a);
  }
}

}  // namespace

bool FlintMatrixRowsOn() noexcept {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FLINT_ATTN_MATRIX");
    return e == nullptr || std::string_view(e) != "0";
  }();
  return on;
}

std::uint32_t FlintMatrixRowsSplits(std::uint32_t num_kv_heads,
                                    std::uint32_t n_splits) noexcept {
  return num_kv_heads == 0
             ? 0
             : min((kBlocks + num_kv_heads - 1) / num_kv_heads, n_splits);
}

bool LaunchFlintMatrixRows(const FlintMatrixRows& x, hipStream_t stream) {
  if (!FlintMatrixRowsOn() || x.head_dim != kDim || x.kv_heads == 0 ||
      x.rows == 0 || x.splits == 0 || x.context == 0 ||
      std::uint64_t{x.context} * x.kv_heads * kDim * 2 > UINT32_MAX ||
      (x.window != 0 && x.window > x.context)) {
    return false;
  }
  RowsArgs a{};
  a.q = x.q;
  a.k = x.k;
  a.v = x.v;
  a.old_k = x.old_k;
  a.old_v = x.old_v;
  a.part = x.partial;
  a.d_pos = x.d_pos;
  a.rows = x.rows;
  a.kv_heads = x.kv_heads;
  a.splits = x.splits;
  a.context = x.context;
  a.window = x.window;
  if (x.heads == x.kv_heads * 8) {
    x.window != 0 ? Launch<8, true>(a, stream) : Launch<8, false>(a, stream);
  } else if (x.heads == x.kv_heads * 16) {
    x.window != 0 ? Launch<16, true>(a, stream) : Launch<16, false>(a, stream);
  } else {
    return false;
  }
  return true;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
