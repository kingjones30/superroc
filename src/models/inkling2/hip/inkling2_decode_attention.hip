// Inkling 2 Loop split-K decode attention (V2): one block per (position
// split, KV head); each block serves its KV head's whole query group from a
// single read of its K/V rows, then a one-block combine folds the splits.
// Numerics copy LaunchInkling2DecodeAttentionF16 exactly (host
// 1/sqrt(head_dim), table holds <bias, r> - sink, zero-logit sink in the
// denominator); only the summation order changes.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/inkling2_full_attention.hpp"
#include "src/models/inkling2/hip/inkling2_kfast.hpp"
#include "src/models/inkling2/hip/inkling2_qfold.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kV2Threads = 256;
// Fixed 512-cell slices: splits grow with depth so one block is one
// (split, kv head) over at most 512 cells; 32768 cells -> 64 splits
// (512 blocks), 65536 -> 128 splits (1024 blocks). K AND V rows
// stream through shared 16-cell tiles with one float4 (16-byte) load per
// thread; the V tile is reused across the group's heads, so V is read
// once, not 3x. Shared is ~17.6KB, so 3 blocks stay resident per CU.
constexpr std::uint32_t kV2CellsPerSplit = 512;
constexpr std::uint32_t kV2TileCells = 16;
constexpr std::uint32_t kV2MaxHeadDim = 128;
constexpr std::uint32_t kV2MaxGroup = 8;
constexpr float kV2NegInf = -3.402823466e+38F;

void V2CheckLaunch(const char* name) {
  HIP_CHECK(hipGetLastError());
  (void)name;
}

// Split-K two-phase split kernel (occupancy rewrite). One block serves
// kv_head's whole query group over its slice [c0, c1) (<= 512 cells).
// K AND V rows stream through shared in 16-cell tiles (the V tile is
// reused across the group's heads: one global V read per row) with one
// float4 (16-byte) load per thread (rows are 256-byte pitched, hence
// 16-byte aligned for any jt; halves unpack from registers with scalar
// stores; scalar fallback when head_dim % 8 != 0). Dots stay serial over d
// in V1's order, so the global scores are bit-identical to the V1 oracle;
// only the max/sum/out summation order changes (F32 accumulation, inside
// the 1e-5 test gate). Shared is Q 4KB + K stage 4KB + V tile 4KB + O 4KB
// + weights/aux ~1.6KB = ~17.6KB, so 3 blocks stay resident per CU.
// Barriers: Q-init (cross-thread s_q), K-tile load + tile-end and V-tile
// load + tile-end (other threads' s_stage/s_v/s_w), the max/sum per-h
// pairs (next iteration overwrites s_aux while the leader still reads it),
// and the pre-partials fence.
__global__ void Inkling2DecodeAttentionV2SplitKernel(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* partials, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    std::uint32_t n_splits, float inv_scale) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ float s_q[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ __half s_stage[kV2TileCells][kV2MaxHeadDim];
  __shared__ __half s_v[kV2TileCells][kV2MaxHeadDim];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_w[kV2MaxGroup][kV2TileCells];
  __shared__ float s_aux[kV2Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q group rows once; O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_q[g][d] =
        q[(static_cast<std::size_t>(kv_head * group + g)) * head_dim + d];
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): at most
  // ceil(8*512/256) = 16 each. Scores stay in registers between phases.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV2Threads)
          : 0U;
  float s_sco[16];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  // Phase A: K tiles -> serial dots (V1 order) -> global scores + local max.
  const bool k_vec = (head_dim % 8U) == 0;
  const std::uint32_t k_vec_row = head_dim / 8U;
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kV2TileCells) {
    const std::uint32_t jt =
        t0 + kV2TileCells < nc ? kV2TileCells : nc - t0;
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2Threads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* kr =
            k_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 k4 = reinterpret_cast<const float4*>(kr)[v];
        const __half* kh = reinterpret_cast<const __half*>(&k4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_stage[j][8U * v + u] = kh[u];
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2Threads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        const std::uint32_t cell = c0 + t0 + j;
        s_stage[j][d] =
            (k_base + (kv_head_base + cache_row(cell)) * head_dim)[d];
      }
    }
    __syncthreads();
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV2Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      float acc = 0.0F;
      for (std::uint32_t d = 0; d < head_dim; ++d) {
        acc += s_q[h][d] * __half2float(s_stage[j - t0][d]);
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + j;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score = acc * inv_scale +
                          table[static_cast<std::size_t>(bucket) * heads + head];
      scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[k] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
    }
    __syncthreads();
  }

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV2Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: weights from register scores, then O rows from the V tile
  // (k_vec declared before Phase A covers both tiles).
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kV2TileCells) {
    const std::uint32_t jt =
        t0 + kV2TileCells < nc ? kV2TileCells : nc - t0;
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV2Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    // V tile through shared (M1 pattern): the weights above and this load
    // touch disjoint shared regions, so no barrier between them. One
    // global V read per row, reused across the group's heads by the (head,
    // dim) owners — the old direct-V pattern re-read each row per head
    // (3x bytes from DRAM).
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2Threads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* vr =
            v_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 v4 = reinterpret_cast<const float4*>(vr)[v];
        const __half* vh = reinterpret_cast<const __half*>(&v4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_v[j][8U * v + u] = vh[u];
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2Threads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        s_v[j][d] =
            (v_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim)[d];
      }
    }
    __syncthreads();
    // O update partitioned over (head, dim): each pair has exactly one
    // owner thread, so no races; V comes from the shared tile.
    for (std::uint32_t round = 0;
         round * kV2Threads < group * head_dim; ++round) {
      const std::uint32_t idx = tid + round * kV2Threads;
      const bool valid = idx < group * head_dim;
      const std::uint32_t h = valid ? idx / head_dim : 0U;
      const std::uint32_t d = valid ? idx % head_dim : 0U;
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        if (valid) {
          acc += s_w[h][j] * __half2float(s_v[j][d]);
        }
      }
      if (valid) {
        s_o[h][d] += acc;
      }
    }
    __syncthreads();
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV2Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row.
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }
}

// V4 (n_cells > 8192): 64-cell tiles + register prefetch (one 32-cell
// try ran 2-6% slower everywhere — more barriers per split — so 64 stands).
// Same slices
// (512-cell), partials layout and combine as V3; scores bit-identical to
// V3/V1 (each dot stays serial over d in V1's order over the same s_q values
// and table). One shared tile (64x128 halves = 16 KB) serves K in phase A
// and V in phase B. Global loads go through a per-thread float4 register
// file first (one full tile = 64*16 = 1024 float4, 4 per thread): before
// computing tile t the loads of tile t+1 are issued into registers, so the
// t+1 DRAM latency overlaps the tile-t ALU; after the compute one
// __syncthreads (all threads done reading the shared tile), store
// registers -> shared, one __syncthreads (tile fully written). Pair
// ownership stays V3's (p = tid + 256*k over the slice, s_sco[16] register
// scores): within a tile the computing pairs are exactly the spec's (h, j)
// set with j in the tile, only indexed slice-globally, so phase B
// (weights/max/sum order) is V3's code unchanged. Barriers kept:
//  - Q-init (cross-thread s_q),
//  - per tile: post-compute (readers done before overwrite) + post-store
//    (writers done before reads); the prefetch itself (global -> registers)
//    needs none (thread-private destination, consumed in order),
//  - per-head max/sum pairs (next iteration overwrites s_aux while the
//    leader still reads it) and the pre-partials fence (as V3).
// Shared: Q 4KB + O 4KB + tile 16KB + s_w 2KB + s_aux 1KB + m/l 64B
// = 27616 B, so 2 blocks stay resident per CU.
constexpr std::uint32_t kV4Threads = 256;
constexpr std::uint32_t kV4TileCells = 64;
// Measurement modes (test-only, never routed in production): 0 = V4,
// 1 = phase-A dot replaced by a trivial staged-K read (loads stay live,
// phase B unchanged), 2 = phase-B O update replaced by a trivial staged-V
// read (phase A unchanged). Scores/partials stay data-dependent on the
// staged tiles, so no load is dead.
template <int kMode = 0>
__global__ void Inkling2DecodeAttentionV2SplitKernelV4(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* partials, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    std::uint32_t n_splits, float inv_scale) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ float s_q[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ __half s_tile[kV4TileCells][kV2MaxHeadDim];
  __shared__ float s_w[kV2MaxGroup][kV4TileCells];
  __shared__ float s_aux[kV4Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q group rows once; O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV4Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_q[g][d] =
        q[(static_cast<std::size_t>(kv_head * group + g)) * head_dim + d];
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): at most
  // ceil(8*512/256) = 16 each. Scores stay in registers between phases.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV4Threads)
          : 0U;
  float s_sco[16];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  // float4 register file: one full 64-cell tile is 64 rows x 16 float4/row
  // = 1024 float4 = 4 per thread. Stale lanes (i past the tile) are never
  // read: the store below guards with the same condition.
  const std::uint32_t k_vec_row = head_dim / 8U;
  float4 r_pref[4] = {};
  auto load_tile = [&](const __half* base, std::uint32_t t0,
                       std::uint32_t jt) {
    for (std::uint32_t t = 0; t < 4; ++t) {
      const std::uint32_t i = tid + kV4Threads * t;
      if (i >= jt * k_vec_row) {
        continue;
      }
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t v = i % k_vec_row;
      const __half* row =
          base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
      r_pref[t] = reinterpret_cast<const float4*>(row)[v];
    }
  };
  auto store_tile = [&](std::uint32_t jt) {
    for (std::uint32_t t = 0; t < 4; ++t) {
      const std::uint32_t i = tid + kV4Threads * t;
      if (i >= jt * k_vec_row) {
        continue;
      }
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t v = i % k_vec_row;
      const float4 k4 = r_pref[t];
      const __half* kh = reinterpret_cast<const __half*>(&k4);
      for (std::uint32_t u = 0; u < 8U; ++u) {
        s_tile[j][8U * v + u] = kh[u];
      }
    }
  };

  const std::uint32_t n_tiles = (nc + kV4TileCells - 1U) / kV4TileCells;
  const std::uint32_t jt0 = n_tiles == 1 ? nc : kV4TileCells;

  // Phase A: K tiles -> serial dots (V1 order) -> global scores + local max.
  load_tile(k_base, 0, jt0);
  store_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * kV4TileCells;
    const std::uint32_t jt =
        t0 + kV4TileCells < nc ? kV4TileCells : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + kV4TileCells;
    const std::uint32_t njt =
        has_next ? (nt0 + kV4TileCells < nc ? kV4TileCells : nc - nt0) : 0U;
    if (has_next) {
      load_tile(k_base, nt0, njt);  // issued before the compute below, so
                                    // the next tile's DRAM latency overlaps
                                    // this tile's dots.
    }
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV4Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      float acc = 0.0F;
      if constexpr (kMode == 1) {
        acc += __half2float(s_tile[j - t0][0]);
      } else {
        for (std::uint32_t d = 0; d < head_dim; ++d) {
          acc += s_q[h][d] * __half2float(s_tile[j - t0][d]);
        }
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + j;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score = acc * inv_scale +
                          table[static_cast<std::size_t>(bucket) * heads + head];
      scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[k] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
    }
    __syncthreads();  // all threads done reading s_tile before overwrite.
    if (has_next) {
      store_tile(njt);
      __syncthreads();  // tile t+1 fully written before any thread reads it.
    }
  }

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: weights from register scores, then O rows from the 64-row V
  // tile (one global V read per row, reused across the group's heads by the
  // (head, dim) owners — same order as V3).
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  load_tile(v_base, 0, jt0);
  store_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * kV4TileCells;
    const std::uint32_t jt =
        t0 + kV4TileCells < nc ? kV4TileCells : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + kV4TileCells;
    const std::uint32_t njt =
        has_next ? (nt0 + kV4TileCells < nc ? kV4TileCells : nc - nt0) : 0U;
    if (has_next) {
      load_tile(v_base, nt0, njt);
    }
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV4Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    // One barrier orders both the weights (s_w, all owners) and the V tile
    // (stored last iteration) before the O update; the prefetch above needs
    // none (thread-private registers).
    __syncthreads();
    for (std::uint32_t round = 0;
         round * kV4Threads < group * head_dim; ++round) {
      const std::uint32_t idx = tid + round * kV4Threads;
      const bool valid = idx < group * head_dim;
      const std::uint32_t h = valid ? idx / head_dim : 0U;
      const std::uint32_t d = valid ? idx % head_dim : 0U;
      float acc = 0.0F;
      if constexpr (kMode == 2) {
        if (valid) {
          acc += __half2float(s_tile[0][d]);
        }
      } else {
        for (std::uint32_t j = 0; j < jt; ++j) {
          if (valid) {
            acc += s_w[h][j] * __half2float(s_tile[j][d]);
          }
        }
      }
      if (valid) {
        s_o[h][d] += acc;
      }
    }
    __syncthreads();  // all threads done reading s_tile/s_w before overwrite.
    if (has_next) {
      store_tile(njt);
      __syncthreads();
    }
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row.
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV4Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }
}

// V5 (n_cells > 8192): V4 with the phase-A dot in packed FP16 pairs.
// Q is staged once per block as __half2 (2 KB; the F32 Q is gone) and each
// pair dot is head_dim/2 x v_dot2_f32_f16 over (q2, k2) with F32
// accumulation. Accumulation order changes (pairwise over d-pairs, not
// serial over d), so scores are no longer bitwise vs V4 (unit gate rel L2).
// Loads, tiles, barriers, slices, weights/max/sum/combine order = V4.
// Shared: Q 2KB + O 4KB + tile 16KB + s_w 2KB + s_aux 1KB + m/l 64B
// = 25664 B, so 2 blocks stay resident per CU.
__global__ void Inkling2DecodeAttentionV2SplitKernelV5(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* partials, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    std::uint32_t n_splits, float inv_scale) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ __half2 s_q2[kV2MaxGroup][kV2MaxHeadDim / 2];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ __half s_tile[kV4TileCells][kV2MaxHeadDim];
  __shared__ float s_w[kV2MaxGroup][kV4TileCells];
  __shared__ float s_aux[kV4Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;
  const std::uint32_t half_dim = head_dim / 2U;

  // Q group rows once, packed as half2 (V5 routes only when head_dim % 8
  // == 0, so half_dim is even and every pair is in bounds).
  for (std::uint32_t i = tid; i < group * half_dim; i += kV4Threads) {
    const std::uint32_t g = i / half_dim;
    const std::uint32_t e = i % half_dim;
    const float* qr =
        q + (static_cast<std::size_t>(kv_head * group + g)) * head_dim;
    __half2 qp;
    qp.x = __float2half(qr[2U * e]);
    qp.y = __float2half(qr[2U * e + 1U]);
    s_q2[g][e] = qp;
  }
  // O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV4Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): at most
  // ceil(8*512/256) = 16 each. Scores stay in registers between phases.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV4Threads)
          : 0U;
  float s_sco[16];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  // float4 register file: one full 64-cell tile is 64 rows x 16 float4/row
  // = 1024 float4 = 4 per thread. Stale lanes (i past the tile) are never
  // read: the store below guards with the same condition.
  const std::uint32_t k_vec_row = head_dim / 8U;
  float4 r_pref[4] = {};
  auto load_tile = [&](const __half* base, std::uint32_t t0,
                       std::uint32_t jt) {
    for (std::uint32_t t = 0; t < 4; ++t) {
      const std::uint32_t i = tid + kV4Threads * t;
      if (i >= jt * k_vec_row) {
        continue;
      }
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t v = i % k_vec_row;
      const __half* row =
          base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
      r_pref[t] = reinterpret_cast<const float4*>(row)[v];
    }
  };
  auto store_tile = [&](std::uint32_t jt) {
    for (std::uint32_t t = 0; t < 4; ++t) {
      const std::uint32_t i = tid + kV4Threads * t;
      if (i >= jt * k_vec_row) {
        continue;
      }
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t v = i % k_vec_row;
      const float4 k4 = r_pref[t];
      const __half* kh = reinterpret_cast<const __half*>(&k4);
      for (std::uint32_t u = 0; u < 8U; ++u) {
        s_tile[j][8U * v + u] = kh[u];
      }
    }
  };

  const std::uint32_t n_tiles = (nc + kV4TileCells - 1U) / kV4TileCells;
  const std::uint32_t jt0 = n_tiles == 1 ? nc : kV4TileCells;

  // Phase A: K tiles -> packed-pair dots (v_dot2_f32_f16) -> global scores
  // + local max. K rows are 256-byte pitched, so every even-d pair address
  // is 4-byte aligned for the half2 load.
  load_tile(k_base, 0, jt0);
  store_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * kV4TileCells;
    const std::uint32_t jt =
        t0 + kV4TileCells < nc ? kV4TileCells : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + kV4TileCells;
    const std::uint32_t njt =
        has_next ? (nt0 + kV4TileCells < nc ? kV4TileCells : nc - nt0) : 0U;
    if (has_next) {
      load_tile(k_base, nt0, njt);  // issued before the compute below, so
                                    // the next tile's DRAM latency overlaps
                                    // this tile's dots.
    }
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV4Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const __half2* k2row =
          reinterpret_cast<const __half2*>(&s_tile[j - t0][0]);
      float acc = 0.0F;
      for (std::uint32_t e = 0; e < half_dim; ++e) {
        acc = __builtin_amdgcn_fdot2(s_q2[h][e], k2row[e], acc, false);
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + j;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score = acc * inv_scale +
                          table[static_cast<std::size_t>(bucket) * heads + head];
      scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[k] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
    }
    __syncthreads();  // all threads done reading s_tile before overwrite.
    if (has_next) {
      store_tile(njt);
      __syncthreads();  // tile t+1 fully written before any thread reads it.
    }
  }

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: weights from register scores, then O rows from the 64-row V
  // tile (one global V read per row, reused across the group's heads by the
  // (head, dim) owners — same order as V4).
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  load_tile(v_base, 0, jt0);
  store_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * kV4TileCells;
    const std::uint32_t jt =
        t0 + kV4TileCells < nc ? kV4TileCells : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + kV4TileCells;
    const std::uint32_t njt =
        has_next ? (nt0 + kV4TileCells < nc ? kV4TileCells : nc - nt0) : 0U;
    if (has_next) {
      load_tile(v_base, nt0, njt);
    }
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV4Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    // One barrier orders both the weights (s_w, all owners) and the V tile
    // (stored last iteration) before the O update; the prefetch above needs
    // none (thread-private registers).
    __syncthreads();
    for (std::uint32_t round = 0;
         round * kV4Threads < group * head_dim; ++round) {
      const std::uint32_t idx = tid + round * kV4Threads;
      const bool valid = idx < group * head_dim;
      const std::uint32_t h = valid ? idx / head_dim : 0U;
      const std::uint32_t d = valid ? idx % head_dim : 0U;
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        if (valid) {
          acc += s_w[h][j] * __half2float(s_tile[j][d]);
        }
      }
      if (valid) {
        s_o[h][d] += acc;
      }
    }
    __syncthreads();  // all threads done reading s_tile/s_w before overwrite.
    if (has_next) {
      store_tile(njt);
      __syncthreads();
    }
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row.
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV4Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }
}

// V6 (n_cells > 1024 by default; previously 4608): V5's split-K structure (same grid, 512-cell
// slices, same partials layout, same combine kernel) with the inner math on
// the WMMA matrix cores (gfx1151). Per kv head, a 16-row query tile holds
// that head's group query rows (rows group..15 are zero); K comes in 16-key
// x 16-dim tiles with f32 accumulate over head_dim 128 (8 steps: wave w
// covers dims 16*w..16*w+15, summed across waves), scale/rel-bias and the
// slice max/sum in f32 exactly as V5 applies them; then P x V with WMMA as
// well (P converted to f16, V tiles 16 keys x 16 dims). Fragment layout and
// LDS staging copy the inkling2 WMMA prefill kernel: A holds row L%16 and
// 16 contiguous k, B is fed a transposed tile, C element i is row 2i + L/16,
// column L%16. Q is scaled by the f16-exact 2^-4 before conversion with the
// sqrt(2) score factor after (1/sqrt(128) = sqrt(2)/16), so the staged Q is
// V5's half Q scaled exactly; scores differ from V5 only by the WMMA
// accumulation order. head_dim must be 128 (the router and the forced entry
// enforce it).
using inkling2_dattn_v6_v16h =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using inkling2_dattn_v6_v8f =
    __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ inkling2_dattn_v6_v8f Inkling2DattnV6Wmma(
    inkling2_dattn_v6_v16h a, inkling2_dattn_v6_v16h b,
    inkling2_dattn_v6_v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ inkling2_dattn_v6_v16h Inkling2DattnV6LoadFrag(
    const __half* p) {
  union {
    inkling2_dattn_v6_v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

__global__ void Inkling2DecodeAttentionV2SplitKernelV6(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* partials, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    std::uint32_t n_splits, float /*inv_scale*/) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6ScoreScale = 1.4142135623730951F;

  __shared__ __half s_qh[16][128];
  __shared__ __half kv_lds[128 * 24];
  __shared__ float s_frag[8][32][4];
  __shared__ __half p_lds[16][24];
  __shared__ float s_aux[kV4Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q tile: group live rows scaled by the f16-exact 2^-4, rows group..15
  // zero (the WMMA row tile is 16 rows; dead rows are never written back).
  for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
    const std::uint32_t r = i / head_dim;
    const std::uint32_t d = i % head_dim;
    float v = 0.0F;
    if (r < group) {
      v = q[(static_cast<std::size_t>(kv_head * group + r)) * head_dim + d] *
          0.0625F;
    }
    s_qh[r][d] = __float2half(v);
  }
  // P dead rows stay zero for the whole split (live rows are rewritten per
  // tile before the P x V WMMA reads them).
  for (std::uint32_t i = tid; i < (16U - group) * 16U; i += kV4Threads) {
    p_lds[group + i / 16U][i % 16U] = __float2half(0.0F);
  }
  // O accumulators (per wave: this wave's 16-dim tile over all 16 rows).
  inkling2_dattn_v6_v8f o_acc = {};

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs (h, j) of a tile, dense: qq = h*jt + jj. group*jt <= 128
  // < 256, so a thread claims at most one pair per 16-key tile: at most 32
  // over the split (nc <= 512 with 512-cell slices).
  float s_sco[32];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }
  std::uint32_t nsp = 0;

  // K staging: one 16-key tile is 16 rows x 16 float4/row = 256 float4 =
  // one per thread; the next tile's loads (registers) overlap this tile's
  // WMMA below. kv_lds rows are keys with the +8 pad past 128 dims.
  const std::uint32_t k_vec_row = head_dim / 8U;
  float4 k_pre = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  auto load_k_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    float4 v = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const __half* row =
          k_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
      v = reinterpret_cast<const float4*>(row)[vi];
    }
    k_pre = v;
  };
  auto store_k_tile = [&](std::uint32_t jt) {
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const float4 k4 = k_pre;
      const __half* kh = reinterpret_cast<const __half*>(&k4);
      // Packed row: float4 vi holds dims 8*vi..8*vi+7 (V5's 8*v rule), so
      // the row reads back as 128 contiguous dims for the WMMA fragments.
      for (std::uint32_t u = 0; u < 8U; ++u) {
        kv_lds[j * 136U + 8U * vi + u] = kh[u];
      }
    }
  };

  const std::uint32_t n_tiles = (nc + 15U) / 16U;
  const std::uint32_t jt0 = n_tiles == 1 ? nc : 16U;

  // Phase A: K tiles -> WMMA scores (spilled, summed across the 8 dim
  // waves) -> global scores + local max. Score = S*sqrt(2) + table.
  load_k_tile(0, jt0);
  store_k_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t jt = t0 + 16U < nc ? 16U : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + 16U;
    const std::uint32_t njt =
        has_next ? (nt0 + 16U < nc ? 16U : nc - nt0) : 0U;
    if (has_next) {
      load_k_tile(nt0, njt);
    }
    {
      const std::uint32_t d0 = wave * 16U;
      const inkling2_dattn_v6_v16h q_frag =
          Inkling2DattnV6LoadFrag(&s_qh[sub][d0]);
      const inkling2_dattn_v6_v16h k_frag =
          Inkling2DattnV6LoadFrag(&kv_lds[sub * 136U + d0]);
      inkling2_dattn_v6_v8f s_acc = {};
      s_acc = Inkling2DattnV6Wmma(q_frag, k_frag, s_acc);
      for (std::uint32_t i = 0; i < 4U; ++i) {
        s_frag[wave][lane][i] = s_acc[i];
      }
    }
    __syncthreads();
    for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
      const std::uint32_t h = qq / jt;
      const std::uint32_t jj = qq % jt;
      const std::uint32_t frag_lane = ((h & 1U) << 4U) | jj;
      const std::uint32_t frag_i = h >> 1U;
      float s = 0.0F;
#pragma unroll
      for (std::uint32_t w = 0; w < 8U; ++w) {
        s += s_frag[w][frag_lane][frag_i];
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + t0 + jj;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score =
          s * kV6ScoreScale + table[bucket * heads + head];
      scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[nsp] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
      ++nsp;
    }
    __syncthreads();
    if (has_next) {
      store_k_tile(njt);
      __syncthreads();
    }
  }

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }
  // Phase B: weights from the register scores against the slice max, then
  // O rows from the transposed 16-key V tile (one global V read per row,
  // reused across the group's heads). P is converted to f16 for the WMMA;
  // the V transpose (dims x keys) copies the Qwen layout (one key per lane,
  // conflict-free LDS writes). o_acc accumulates in registers with no
  // rescale: the weights already use the final slice max, as in V5.
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  auto stage_v_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    const std::uint32_t v_key = lane % 16U;
    const std::uint32_t v_slice = (tid / 16U) * 8U;
    uint4 v = make_uint4(0U, 0U, 0U, 0U);
    if (v_key < jt) {
      const __half* row =
          v_base + (kv_head_base + cache_row(c0 + t0 + v_key)) * head_dim;
      v = reinterpret_cast<const uint4*>(row + v_slice)[0];
    }
    const __half* vh = reinterpret_cast<const __half*>(&v);
    for (std::uint32_t u = 0; u < 8U; ++u) {
      kv_lds[(v_slice + u) * 24U + v_key] =
          v_key < jt ? vh[u] : __float2half(0.0F);
    }
  };
  std::uint32_t nsq = 0;
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t jt = t0 + 16U < nc ? 16U : nc - t0;
    stage_v_tile(t0, jt);
    // Same dense traversal as phase A, so nsq replays nsp exactly.
    for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
      const std::uint32_t h = qq / jt;
      const std::uint32_t jj = qq % jt;
      const float w = expf(s_sco[nsq] - s_m[h]);
      p_lds[h][jj] = __float2half(w);
      lsum[h] += w;
      ++nsq;
    }
    __syncthreads();
    // O += P x V for this tile's 16 keys: wave w owns dims 16*w..16*w+15.
    {
      const std::uint32_t d0 = wave * 16U;
      const inkling2_dattn_v6_v16h v_frag =
          Inkling2DattnV6LoadFrag(&kv_lds[(d0 + sub) * 24U]);
      const inkling2_dattn_v6_v16h p_frag =
          Inkling2DattnV6LoadFrag(&p_lds[sub][0]);
      o_acc = Inkling2DattnV6Wmma(p_frag, v_frag, o_acc);
    }
    __syncthreads();
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row. m/l match V5's layout exactly;
  // O comes from the per-wave registers (wave w owns dims 16*w..16*w+15).
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  {
    const std::uint32_t d = wave * 16U + sub;
    for (std::uint32_t i = 0; i < 8U; ++i) {
      const std::uint32_t r = 2U * i + half_id;
      if (r < group) {
        const std::uint32_t head = kv_head * group + r;
        float* prow = partials +
                      (static_cast<std::size_t>(head) * n_splits + split) *
                          (static_cast<std::size_t>(head_dim) + 2);
        prow[2 + d] = o_acc[i];
      }
    }
  }
}

// V6 over the int8 shadow of the full-slot planes. Identical
// structure, splits, online softmax, partials layout and combine as V6; only
// the K/V plane loads change: each key row is head_dim int8 values scaled by
// its per-(head,row) float scale before the WMMA stages (K) / P x V tile (V).
// The shadow is quantized by Inkling2FullKvQuantRowsKernel right before this
// launch, so reads stay stream-ordered with the F16 writers. head_dim must be
// 128, like V6.
__global__ void Inkling2DecodeAttentionV2SplitKernelV6I8(
    const float* q, const std::int8_t* k_base, const std::int8_t* v_base,
    const float* k_scales, const float* v_scales, const float* table,
    float* scores, std::uint32_t scores_stride, float* partials,
    std::uint32_t heads, std::uint32_t group, std::uint32_t head_dim,
    std::uint32_t n_cells, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t pos, std::uint32_t extent, std::uint32_t n_splits,
    float /*inv_scale*/) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6ScoreScale = 1.4142135623730951F;

  __shared__ __half s_qh[16][128];
  __shared__ __half kv_lds[128 * 24];
  __shared__ float s_frag[8][32][4];
  __shared__ __half p_lds[16][24];
  __shared__ float s_aux[kV4Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q tile: group live rows scaled by the f16-exact 2^-4, rows group..15
  // zero (identical to V6).
  for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
    const std::uint32_t r = i / head_dim;
    const std::uint32_t d = i % head_dim;
    float v = 0.0F;
    if (r < group) {
      v = q[(static_cast<std::size_t>(kv_head * group + r)) * head_dim + d] *
          0.0625F;
    }
    s_qh[r][d] = __float2half(v);
  }
  for (std::uint32_t i = tid; i < (16U - group) * 16U; i += kV4Threads) {
    p_lds[group + i / 16U][i % 16U] = __float2half(0.0F);
  }
  inkling2_dattn_v6_v8f o_acc = {};

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  float s_sco[32];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }
  std::uint32_t nsp = 0;

  // K staging: one 16-key tile is 16 rows x head_dim/8 int8 loads per row;
  // the packed row is expanded to halves (x * row scale) into kv_lds exactly
  // where V6 stages the F16 halves.
  const std::uint32_t k_vec_row = head_dim / 8U;
  float4 k_pre = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  auto load_k_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    float4 v = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const std::uint32_t row = cache_row(c0 + t0 + j);
      const std::int8_t* src =
          k_base + (kv_head_base + row) * head_dim + 8U * vi;
      const float s = k_scales[kv_head_base + row];
      __half* kh = reinterpret_cast<__half*>(&v);
      for (std::uint32_t u = 0; u < 8U; ++u) {
        kh[u] = __float2half(static_cast<float>(src[u]) * s);
      }
    }
    k_pre = v;
  };
  auto store_k_tile = [&](std::uint32_t jt) {
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const float4 k4 = k_pre;
      const __half* kh = reinterpret_cast<const __half*>(&k4);
      for (std::uint32_t u = 0; u < 8U; ++u) {
        kv_lds[j * 136U + 8U * vi + u] = kh[u];
      }
    }
  };

  const std::uint32_t n_tiles = (nc + 15U) / 16U;
  const std::uint32_t jt0 = n_tiles == 1 ? nc : 16U;

  // Phase A: K tiles -> WMMA scores (identical to V6).
  load_k_tile(0, jt0);
  store_k_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t jt = t0 + 16U < nc ? 16U : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + 16U;
    const std::uint32_t njt =
        has_next ? (nt0 + 16U < nc ? 16U : nc - nt0) : 0U;
    if (has_next) {
      load_k_tile(nt0, njt);
    }
    {
      const std::uint32_t d0 = wave * 16U;
      const inkling2_dattn_v6_v16h q_frag =
          Inkling2DattnV6LoadFrag(&s_qh[sub][d0]);
      const inkling2_dattn_v6_v16h k_frag =
          Inkling2DattnV6LoadFrag(&kv_lds[sub * 136U + d0]);
      inkling2_dattn_v6_v8f s_acc = {};
      s_acc = Inkling2DattnV6Wmma(q_frag, k_frag, s_acc);
      for (std::uint32_t i = 0; i < 4U; ++i) {
        s_frag[wave][lane][i] = s_acc[i];
      }
    }
    __syncthreads();
    for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
      const std::uint32_t h = qq / jt;
      const std::uint32_t jj = qq % jt;
      const std::uint32_t frag_lane = ((h & 1U) << 4U) | jj;
      const std::uint32_t frag_i = h >> 1U;
      float s = 0.0F;
#pragma unroll
      for (std::uint32_t w = 0; w < 8U; ++w) {
        s += s_frag[w][frag_lane][frag_i];
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + t0 + jj;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score =
          s * kV6ScoreScale + table[bucket * heads + head];
      scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[nsp] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
      ++nsp;
    }
    __syncthreads();
    if (has_next) {
      store_k_tile(njt);
      __syncthreads();
    }
  }

  // Per-head slice max (identical to V6).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }
  // Phase B: V tiles from the int8 shadow (x * row scale), then P x V exactly
  // as V6.
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  auto stage_v_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    const std::uint32_t v_key = lane % 16U;
    const std::uint32_t v_slice = (tid / 16U) * 8U;
    __half vh[8];
    for (std::uint32_t u = 0; u < 8U; ++u) {
      vh[u] = __float2half(0.0F);
    }
    if (v_key < jt) {
      const std::uint32_t row = cache_row(c0 + t0 + v_key);
      const std::int8_t* src =
          v_base + (kv_head_base + row) * head_dim + v_slice;
      const float s = v_scales[kv_head_base + row];
      for (std::uint32_t u = 0; u < 8U; ++u) {
        vh[u] = __float2half(static_cast<float>(src[u]) * s);
      }
    }
    for (std::uint32_t u = 0; u < 8U; ++u) {
      kv_lds[(v_slice + u) * 24U + v_key] = vh[u];
    }
  };
  std::uint32_t nsq = 0;
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t jt = t0 + 16U < nc ? 16U : nc - t0;
    stage_v_tile(t0, jt);
    for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
      const std::uint32_t h = qq / jt;
      const std::uint32_t jj = qq % jt;
      const float w = expf(s_sco[nsq] - s_m[h]);
      p_lds[h][jj] = __float2half(w);
      lsum[h] += w;
      ++nsq;
    }
    __syncthreads();
    {
      const std::uint32_t d0 = wave * 16U;
      const inkling2_dattn_v6_v16h v_frag =
          Inkling2DattnV6LoadFrag(&kv_lds[(d0 + sub) * 24U]);
      const inkling2_dattn_v6_v16h p_frag =
          Inkling2DattnV6LoadFrag(&p_lds[sub][0]);
      o_acc = Inkling2DattnV6Wmma(p_frag, v_frag, o_acc);
    }
    __syncthreads();
  }

  // Per-head slice sum and partials (identical to V6).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  {
    const std::uint32_t d = wave * 16U + sub;
    for (std::uint32_t i = 0; i < 8U; ++i) {
      const std::uint32_t r = 2U * i + half_id;
      if (r < group) {
        const std::uint32_t head = kv_head * group + r;
        float* prow = partials +
                      (static_cast<std::size_t>(head) * n_splits + split) *
                          (static_cast<std::size_t>(head_dim) + 2);
        prow[2 + d] = o_acc[i];
      }
    }
  }
}

// Quantize full-slot plane rows [row_begin, row_end) into the int8
// shadow. One wave (32 lanes) per (head, row) pair, blockIdx.x = pair; each
// lane strides the row's head_dim values. s = absmax(row, head) / 127 (s = 1
// when the absmax is 0), int8 = roundf(x / s) clamped to +-127, one scale per
// (slot, K|V, head, row). Same rule as Flint's int8 plane.
__device__ __forceinline__ std::int8_t Inkling2Kv8QuantValue(float x,
                                                             float s) {
  float q = roundf(x / s);
  q = fminf(127.0F, fmaxf(-127.0F, q));
  return static_cast<std::int8_t>(q);
}

__global__ void Inkling2FullKvQuantRowsKernel(
    const __half* k_plane, const __half* v_plane, std::int8_t* k8,
    std::int8_t* v8, float* k_scales, float* v_scales, std::uint32_t head_dim,
    std::uint32_t plane_rows, std::uint32_t row_begin,
    std::uint32_t row_count) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t pair = blockIdx.x;
  const std::uint32_t head = pair / row_count;
  const std::uint32_t row = row_begin + (pair - head * row_count);
  const std::size_t row_base =
      (static_cast<std::size_t>(head) * plane_rows + row) * head_dim;
  const __half* krow = k_plane + row_base;
  const __half* vrow = v_plane + row_base;
  float kmax = 0.0F;
  float vmax = 0.0F;
  for (std::uint32_t d = lane; d < head_dim; d += 32U) {
    kmax = fmaxf(kmax, fabsf(__half2float(krow[d])));
    vmax = fmaxf(vmax, fabsf(__half2float(vrow[d])));
  }
  for (std::uint32_t off = 16U; off > 0U; off >>= 1U) {
    kmax = fmaxf(kmax, __shfl_xor(kmax, off));
    vmax = fmaxf(vmax, __shfl_xor(vmax, off));
  }
  const float ks = kmax > 0.0F ? kmax / 127.0F : 1.0F;
  const float vs = vmax > 0.0F ? vmax / 127.0F : 1.0F;
  const std::size_t scale_idx =
      static_cast<std::size_t>(head) * plane_rows + row;
  if (lane == 0U) {
    k_scales[scale_idx] = ks;
    v_scales[scale_idx] = vs;
  }
  for (std::uint32_t d = lane; d < head_dim; d += 32U) {
    k8[row_base + d] = Inkling2Kv8QuantValue(__half2float(krow[d]), ks);
    v8[row_base + d] = Inkling2Kv8QuantValue(__half2float(vrow[d]), vs);
  }
}

// V6s (n_cells > 1024 by default; previously 4608): V6's WMMA scores (Phase A) with V5's f32 P x V
// (Phase B) verbatim — P is never rounded to f16, so V6's 2e-4 floor is
// gone; the measured limiter (the per-key QK dots) stays on the WMMA
// cores. Per (split, kv head), 256 threads = 8 wave32s:
// - Q tile 16x128 in LDS, group rows live scaled by f16-exact 2^-4 (so the
//   staged Q = V5's half Q scaled exactly), rows group..15 zero.
// - Phase A over 16-key K tiles (V6's stride-136 staging): S by WMMA (wave
//   w = dim k-slice 16w..16w+15, f32 accumulate), fragments spilled to LDS
//   and summed across waves; score = S*sqrt(2) + table (1/sqrt(128) =
//   sqrt(2)/16), scores to global + register s_sco in V5's owner order +
//   local max, exactly V5's downstream (scores differ from V5 only by the
//   WMMA accumulation order).
// - Phase B over 32-key V tiles: weights from register scores vs slice max,
//   O rows from the shared V tile in f32, reused across the group's heads —
//   V5's loop verbatim (same order, same rounding); slice-sum and partials
//   = V5's layout exactly.
// - The K staging (first 16*136 halves) and the V tile (32x128 halves, one
//   float4 per thread per row-half) share one __half array (disjoint
//   phases); LDS ~26 KB, so 2 blocks stay resident per CU like V5.
// head_dim must be 128 (the router and the forced entry enforce it).
__global__ void Inkling2DecodeAttentionV2SplitKernelV6s(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* partials, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    std::uint32_t n_splits, float /*inv_scale*/) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6sScoreScale = 1.4142135623730951F;
  constexpr std::uint32_t kV6sTileKeys = 16U;
  constexpr std::uint32_t kV6sVTile = 32U;

  __shared__ __half s_qh[16][128];
  __shared__ __half kv_lds[kV6sVTile * 128];
  __shared__ float s_frag[8][32][4];
  __shared__ float s_w[kV2MaxGroup][kV6sVTile];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_aux[kV4Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q tile: group live rows scaled by the f16-exact 2^-4, rows group..15
  // zero (the WMMA row tile is 16 rows; dead rows are never written back).
  // O accumulators start at zero (V5's Phase B adds into them).
  for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
    const std::uint32_t r = i / head_dim;
    const std::uint32_t d = i % head_dim;
    float v = 0.0F;
    if (r < group) {
      v = q[(static_cast<std::size_t>(kv_head * group + r)) * head_dim + d] *
          0.0625F;
    }
    s_qh[r][d] = __float2half(v);
  }
  for (std::uint32_t i = tid; i < group * head_dim; i += kV4Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_o[g][d] = 0.0F;
  }

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): at most
  // ceil(8*512/256) = 16 each (nc <= 512 with 512-cell slices). Scores stay
  // in registers between phases, exactly like V5.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV4Threads)
          : 0U;
  float s_sco[16];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  // K staging: one 16-key tile is 16 rows x 16 float4/row = 256 float4 =
  // one per thread; the next tile's loads (registers) overlap this tile's
  // WMMA below. kv_lds rows are keys with the +8 pad past 128 dims.
  const std::uint32_t k_vec_row = head_dim / 8U;
  float4 k_pre = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  auto load_k_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    float4 v = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const __half* row =
          k_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
      v = reinterpret_cast<const float4*>(row)[vi];
    }
    k_pre = v;
  };
  auto store_k_tile = [&](std::uint32_t jt) {
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const float4 k4 = k_pre;
      const __half* kh = reinterpret_cast<const __half*>(&k4);
      // Packed row: float4 vi holds dims 8*vi..8*vi+7 (V5's 8*v rule), so
      // the row reads back as 128 contiguous dims for the WMMA fragments.
      for (std::uint32_t u = 0; u < 8U; ++u) {
        kv_lds[j * 136U + 8U * vi + u] = kh[u];
      }
    }
  };

  const std::uint32_t n_tiles = (nc + kV6sTileKeys - 1U) / kV6sTileKeys;
  const std::uint32_t jt0 = n_tiles == 1 ? nc : kV6sTileKeys;

  // Phase A: K tiles -> WMMA scores (spilled, summed across the 8 dim
  // waves) -> global scores + local max, in V5's owner order. Score =
  // S*sqrt(2) + table.
  load_k_tile(0, jt0);
  store_k_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * kV6sTileKeys;
    const std::uint32_t jt = t0 + kV6sTileKeys < nc ? kV6sTileKeys : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + kV6sTileKeys;
    const std::uint32_t njt =
        has_next ? (nt0 + kV6sTileKeys < nc ? kV6sTileKeys : nc - nt0) : 0U;
    if (has_next) {
      load_k_tile(nt0, njt);
    }
    {
      const std::uint32_t d0 = wave * 16U;
      const inkling2_dattn_v6_v16h q_frag =
          Inkling2DattnV6LoadFrag(&s_qh[sub][d0]);
      const inkling2_dattn_v6_v16h k_frag =
          Inkling2DattnV6LoadFrag(&kv_lds[sub * 136U + d0]);
      inkling2_dattn_v6_v8f s_acc = {};
      s_acc = Inkling2DattnV6Wmma(q_frag, k_frag, s_acc);
      for (std::uint32_t i = 0; i < 4U; ++i) {
        s_frag[wave][lane][i] = s_acc[i];
      }
    }
    __syncthreads();
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV4Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const std::uint32_t jj = j - t0;
      const std::uint32_t frag_lane = ((h & 1U) << 4U) | jj;
      const std::uint32_t frag_i = h >> 1U;
      float s = 0.0F;
#pragma unroll
      for (std::uint32_t w = 0; w < 8U; ++w) {
        s += s_frag[w][frag_lane][frag_i];
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + j;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score =
          s * kV6sScoreScale + table[bucket * heads + head];
      scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[k] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
    }
    __syncthreads();
    if (has_next) {
      store_k_tile(njt);
      __syncthreads();
    }
  }

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: V5's loop verbatim over 32-key tiles (weights from register
  // scores, O rows from the shared V tile in f32, one global V read per
  // row reused across the group's heads). P never leaves f32.
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  auto stage_v_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t i = tid + kV4Threads * t;
      if (i >= jt * k_vec_row) {
        continue;
      }
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const __half* row =
          v_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
      // Global row is 256-byte pitched (float4-aligned); the shared store
      // is element-wise halves (V5's rule), so no shared-alignment
      // requirement beyond halves.
      const float4 v4 = reinterpret_cast<const float4*>(row)[vi];
      const __half* vh = reinterpret_cast<const __half*>(&v4);
      for (std::uint32_t u = 0; u < 8U; ++u) {
        kv_lds[j * 128U + 8U * vi + u] = vh[u];
      }
    }
  };
  const std::uint32_t n_vtiles = (nc + kV6sVTile - 1U) / kV6sVTile;
  const std::uint32_t vjt0 = n_vtiles == 1 ? nc : kV6sVTile;
  stage_v_tile(0, vjt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_vtiles; ++tt) {
    const std::uint32_t t0 = tt * kV6sVTile;
    const std::uint32_t jt =
        t0 + kV6sVTile < nc ? kV6sVTile : nc - t0;
    const bool has_next = tt + 1 < n_vtiles;
    const std::uint32_t nt0 = t0 + kV6sVTile;
    const std::uint32_t njt =
        has_next ? (nt0 + kV6sVTile < nc ? kV6sVTile : nc - nt0) : 0U;
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV4Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    // One barrier orders both the weights (s_w, all owners) and the V tile
    // (stored last iteration) before the O update.
    __syncthreads();
    for (std::uint32_t round = 0;
         round * kV4Threads < group * head_dim; ++round) {
      const std::uint32_t idx = tid + round * kV4Threads;
      const bool valid = idx < group * head_dim;
      const std::uint32_t h = valid ? idx / head_dim : 0U;
      const std::uint32_t d = valid ? idx % head_dim : 0U;
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        if (valid) {
          acc += s_w[h][j] * __half2float(kv_lds[j * 128U + d]);
        }
      }
      if (valid) {
        s_o[h][d] += acc;
      }
    }
    __syncthreads();
    if (has_next) {
      stage_v_tile(nt0, njt);
      __syncthreads();
    }
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row (V5's layout exactly).
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV4Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }
}

// Small-n path (total n_cells <= 4096, MALL-resident): the same slice
// grid, but owner threads dot straight from global K with half2 loads — no
// staging, no tiles — and weights stream through a 256-cell shared window,
// so a block holds ~12 __syncthreads total. Dots accumulate in scalar
// d = 0..127 order exactly like V1, so the global scores stay bit-identical;
// only the max/sum/out summation order changes (inside the 1e-5 test gate).
// 512 threads per block: 3 pairs each at (group 3, slice 512).
// UNROUTED (kept for reference) — the small-n range runs M1 with fine
// slices instead (8-16 blocks at < 0.5/CU could not hide the serial
// key-loop + sync latency; see the Launch comment).
constexpr std::uint32_t kV2S1Threads = 512;
constexpr std::uint32_t kV2S1SubTiles = 256;
__global__ void Inkling2DecodeAttentionV2SplitKernelS1(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* partials, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    std::uint32_t n_splits, float inv_scale) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ float s_q[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_w[kV2MaxGroup][kV2S1SubTiles];
  __shared__ float s_aux[kV2S1Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q group rows once; O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2S1Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_q[g][d] =
        q[(static_cast<std::size_t>(kv_head * group + g)) * head_dim + d];
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 512*k over [0, group*nc): at most
  // ceil(8*512/512) = 8 each. Scores stay in registers between phases.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV2S1Threads)
          : 0U;
  float s_sco[8];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  // Phase A: serial dots (V1 order) straight from global K.
  for (std::uint32_t k = 0; k < npairs; ++k) {
    const std::size_t p = static_cast<std::size_t>(tid) +
                          static_cast<std::size_t>(kV2S1Threads) * k;
    const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
    const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
    const std::uint32_t cell = c0 + j;
    const __half* kr =
        k_base + (kv_head_base + cache_row(cell)) * head_dim;
    float acc = 0.0F;
    for (std::uint32_t d = 0; d < head_dim; d += 2) {
      const __half2 k2 = reinterpret_cast<const __half2*>(kr)[d / 2];
      acc += s_q[h][d] * __half2float(k2.x);
      acc += s_q[h][d + 1] * __half2float(k2.y);
    }
    const std::uint32_t head = kv_head * group + h;
    const std::uint32_t bucket = cell < extent ? cell : extent;
    const float score = acc * inv_scale +
                        table[static_cast<std::size_t>(bucket) * heads + head];
    scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
    s_sco[k] = score;
    if (score > lmax[h]) {
      lmax[h] = score;
    }
  }
  __syncthreads();

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV2S1Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: weights from register scores through a 256-cell shared window,
  // then O rows straight from V (d-consecutive, coalesced).
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kV2S1SubTiles) {
    const std::uint32_t jt =
        t0 + kV2S1SubTiles < nc ? kV2S1SubTiles : nc - t0;
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV2S1Threads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    __syncthreads();
    for (std::uint32_t idx = tid; idx < group * head_dim; idx += kV2S1Threads) {
      const std::uint32_t h = idx / head_dim;
      const std::uint32_t d = idx % head_dim;
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        const std::uint32_t cell = c0 + t0 + j;
        acc += s_w[h][j] *
               __half2float(
                   (v_base + (kv_head_base + cache_row(cell)) * head_dim)[d]);
      }
      s_o[h][d] += acc;
    }
    __syncthreads();
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV2S1Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row.
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2S1Threads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }
}

// Mid path (1024 < n_cells <= 8192): S1's register dots (half2,
// serial d-order, scores bit-identical to V1) with the V rows staged
// through shared once per block instead of re-read at every head —
// the S1-small direct-V pattern re-reads each row per head (3x bytes),
// which is free from MALL but not from DRAM. Weights stream through a
// 32-cell shared window; V streams through a 32-row shared tile reused
// across the 3 heads by the (head, dim) owners. 256 threads (grid:
// slices of 1024, few concurrent MALL/DRAM streams), ~18KB shared.
constexpr std::uint32_t kV2MThreads = 256;
constexpr std::uint32_t kV2MSubTiles = 32;
__global__ void Inkling2DecodeAttentionV2SplitKernelM1(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* partials, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    std::uint32_t n_splits, float inv_scale) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ float s_q[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_w[kV2MaxGroup][kV2MSubTiles];
  __shared__ __half s_v[kV2MSubTiles][kV2MaxHeadDim];
  __shared__ float s_aux[kV2MThreads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q group rows once; O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_q[g][d] =
        q[(static_cast<std::size_t>(kv_head * group + g)) * head_dim + d];
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): at most
  // ceil(8*1024/256) = 32 each. Scores stay in registers between phases.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV2MThreads)
          : 0U;
  float s_sco[32];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  // 16-byte V-tile loads need head_dim divisible by 8 (float4 of
  // halves); the scalar fallback covers the rest. (k_vec declared here
  // covers Phase B below.)
  const bool k_vec = (head_dim % 8U) == 0;
  const std::uint32_t k_vec_row = head_dim / 8U;

  // Phase A: serial dots (V1 order) straight from global K (whole slice,
  // no tiles: 12 pairs max at group 3).
  for (std::uint32_t k = 0; k < npairs; ++k) {
    const std::size_t p = static_cast<std::size_t>(tid) +
                          static_cast<std::size_t>(kV2MThreads) * k;
    const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
    const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
    const std::uint32_t cell = c0 + j;
    const __half* kr =
        k_base + (kv_head_base + cache_row(cell)) * head_dim;
    float acc = 0.0F;
    for (std::uint32_t d = 0; d < head_dim; d += 2) {
      const __half2 k2 = reinterpret_cast<const __half2*>(kr)[d / 2];
      acc += s_q[h][d] * __half2float(k2.x);
      acc += s_q[h][d + 1] * __half2float(k2.y);
    }
    const std::uint32_t head = kv_head * group + h;
    const std::uint32_t bucket = cell < extent ? cell : extent;
    const float score = acc * inv_scale +
                        table[static_cast<std::size_t>(bucket) * heads + head];
    scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
    s_sco[k] = score;
    if (score > lmax[h]) {
      lmax[h] = score;
    }
  }
  __syncthreads();

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: weights from register scores through a 32-cell shared window,
  // then O rows from the 32-row shared V tile (one global V read per row,
  // reused across the 3 heads by the (head, dim) owners).
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kV2MSubTiles) {
    const std::uint32_t jt =
        t0 + kV2MSubTiles < nc ? kV2MSubTiles : nc - t0;
    // Weights (owner threads, register scores) and the V tile load touch
    // disjoint shared regions, so no barrier between them — one barrier
    // orders both before the O update, one more before the next tile.
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV2MThreads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    // 16-byte V-tile loads (the V3 pattern) where head_dim allows
    // them; the staged values are identical, only the load width changes.
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2MThreads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* vr =
            v_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 v4 = reinterpret_cast<const float4*>(vr)[v];
        const __half* vh = reinterpret_cast<const __half*>(&v4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_v[j][8U * v + u] = vh[u];
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2MThreads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        s_v[j][d] =
            (v_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim)[d];
      }
    }
    __syncthreads();
    for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
      const std::uint32_t h = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        acc += s_w[h][j] * __half2float(s_v[j][d]);
      }
      s_o[h][d] += acc;
    }
    __syncthreads();
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row.
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }
}

// S2: single-launch short-n path (n_cells <= 1024). Same per-cell math
// as M1 above (serial d-order half2 dots from the same Q and table, so the
// scores are bit-identical), but each K row is read once per kv head: K is
// staged through the same 32-cell shared tile V uses (16-byte float4 loads)
// instead of re-read from global memory once per query head. The combine
// folds in the same launch: the last block to finish for a kv head (an
// atomic counter per kv head in a small device scratch, reset by that last
// block) merges that head's splits exactly like the V2 combine kernel below
// (same split-ascending order, same sink term, same gate epilogue), so one
// launch serves the whole slot. Grid: ceil(n/64) splits x kv_heads, capped
// at 15 splits (n=1024 -> 15x8 = 120 blocks = the resident slots, no
// spillover wave; n=513 -> 9x8 = 72; 40 CUs). Shared is
// Q 4KB + O 4KB + K/V tile 8KB + weights 1KB + aux 1KB + m/l, the same
// ~18.5KB as M1, so 3 blocks stay resident per CU (SWZ=1 pads to 19,264 B,
// still 3/CU). The last-block protocol
// assumes the launches sharing `done` are ordered on one stream (true for
// the decode loop and the tests: each kv head's counter runs 0..n_splits
// exactly once per launch).
// measurement probes (microbench only; probe != 0 changes outputs):
// 0 = today's kernel; 1 = skip the QK dots (K tile loads stay live via a
// trivial staged-tile read, weights forced to 1); 2 = skip the PV
// accumulation (V tile loads stay, the O update is skipped); 3 = skip the
// last-block combine fold (arrival vote, fence and sync stay, the fold is
// skipped). Picked by SUPERROC_INK_DATTN_PROBE (read once, DattnS2Probe).
// opt-in parallel score phase (SUPERROC_INK_DATTN_QKPAR=1, read once,
// DattnS2Qkpar): 8 threads per (head, cell) pair, each 16 dims (8 half2
// steps, same d order inside its slice), __shfl_xor reduction over the 8
// lanes (offsets 4, 2, 1); 3 x 32 x 8 = 768 items -> 3 per thread. Only the
// Phase-A dots are parallel; table term, softmax, PV and combine unchanged.
// 64-cell tiles (SUPERROC_INK_DATTN_TILE64=1, read once, DattnS2Tile64,
// on top of QKPAR): kTileCells = 64 halves the tile iterations and syncs;
// the 8-threads-per-score layout covers 3 x 64 x 8 = 1536 items (6 per
// thread). K/V staging, table term, softmax, PV and combine unchanged.
// Conflict-free LDS layout for S2, opt-in via
// SUPERROC_INK_DATTN_SWZ=1 (read once, DattnS2Swz; kSwz template below).
// s_kv rows are padded 128 -> 136 halves (stride 68 dwords = 4 mod 32, so
// consecutive rows no longer alias the same banks) and the half2 column c
// is stored at c ^ ((c >> 5) & 1): the upper 32 columns flip their LSB, so
// a wave's 8 QKPAR lanes (16-dim slices 16l..16l+15 of one row) and the PV
// column readers hit 8 distinct banks instead of colliding 2-way on
// lanes l and l+4. s_w rows are padded 32 -> 40 floats (stride 40 = 8 mod
// 32). Both maps are bijections: the same values are written and read in
// the same order, so the bits are identical. Growth: s_kv +512 B, s_w +256
// B = +768 B (18,496 -> 19,264 B, still 64 KB / 19,264 = 3 blocks/CU).
// SWZ applies to the probe-0 (production) instantiations only; the probe
// kernels keep today's layout.
template <int kSwz>
__device__ __forceinline__ std::uint32_t S2KvHalf2(std::uint32_t c) {
  if constexpr (kSwz == 1) {
    return c ^ ((c >> 5) & 1U);
  } else {
    return c;
  }
}
template <int kSwz>
__device__ __forceinline__ std::uint32_t S2KvHalf(std::uint32_t d) {
  if constexpr (kSwz == 1) {
    return ((S2KvHalf2<kSwz>(d >> 1)) << 1) | (d & 1U);
  } else {
    return d;
  }
}
constexpr std::uint32_t kV2S2TileCells = 32;
template <int kProbe = 0, int kQkpar = 0, int kTileCells = 32, int kSwz = 0,
          int kFast = 0>
__global__ void Inkling2DecodeAttentionV2SplitKernelS2(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride,
    float* out, float* partials, std::uint32_t* done, std::uint32_t heads,
    std::uint32_t group, std::uint32_t head_dim, std::uint32_t n_cells,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t pos,
    std::uint32_t extent, std::uint32_t n_splits, float inv_scale,
    const float* gate, std::int8_t* qs, float* ds) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t c0 = (split * n_cells) / n_splits;
  const std::uint32_t c1 = ((split + 1) * n_cells) / n_splits;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ float s_q[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ __half
      s_kv[kTileCells][kV2MaxHeadDim + (kSwz == 1 ? 8U : 0U)];
  __shared__ float s_w[kV2MaxGroup][kTileCells + (kSwz == 1 ? 8U : 0U)];
  // SUPERROC_INK_DECODE_KFAST bit 1: the kFast path reduces up to three per-head slices in parallel,
  // so it needs one 256-entry row per head (+2 KB LDS, 19,264 -> 21,312 B,
  // still 3 blocks/CU); the default path keeps the single 256-entry row.
  __shared__ float s_aux[kFast == 1 ? 3U : 1U][kV2MThreads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  // pairs per slot in the 8-threads-per-score layout (3 x 32 x 8 =
  // 768 items -> 3 per thread at 32-cell tiles; 3 x 64 x 8 = 1536 ->
  // 6 per thread at 64-cell tiles).
  constexpr std::uint32_t kPairsPerSlot = 3U * kTileCells / 32U;

  const std::uint32_t nc = c1 - c0;

  // Q group rows once; O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_q[g][d] =
        q[(static_cast<std::size_t>(kv_head * group + g)) * head_dim + d];
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): the S2 split rule keeps
  // nc <= 64, so at most ceil(8*64/256) = 2 each. Scores stay in registers.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV2MThreads)
          : 0U;
  float s_sco[4];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  const bool k_vec = (head_dim % 8U) == 0;
  const std::uint32_t k_vec_row = head_dim / 8U;

  // Stage one 32-cell V tile into s_kv (one float4 per thread). Phase B calls
  // this per tile; the kFast path also calls it once for tile 0 right after
  // Phase A so its global reads overlap the two per-head reductions.
  auto load_v_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2MThreads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* vr =
            v_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 v4 = reinterpret_cast<const float4*>(vr)[v];
        const __half* vh = reinterpret_cast<const __half*>(&v4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_kv[j][S2KvHalf<kSwz>(8U * v + u)] = vh[u];  // SWZ
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2MThreads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        s_kv[j][S2KvHalf<kSwz>(d)] =  // SWZ
            (v_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim)[d];
      }
    }
  };

  // Phase A: K tiles staged once per kv head (one float4 per thread, same
  // 16-byte pattern as M1's V tile), then serial dots (M1's order) from the
  // staged tile -> global scores + local max.
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kTileCells) {
    const std::uint32_t jt =
        t0 + kTileCells < nc ? kTileCells : nc - t0;
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2MThreads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* kr =
            k_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 k4 = reinterpret_cast<const float4*>(kr)[v];
        const __half* kh = reinterpret_cast<const __half*>(&k4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_kv[j][S2KvHalf<kSwz>(8U * v + u)] = kh[u];  // SWZ
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2MThreads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        s_kv[j][S2KvHalf<kSwz>(d)] =  // SWZ
            (k_base + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim)[d];
      }
    }
    __syncthreads();
    if constexpr (kQkpar == 1 && kProbe != 1) {
      // 8 threads per (head, cell) pair. Slot = tid / 8 (0..31), lane
      // = tid % 8. Each slot owns pairs slot + 32*k (k < kPairsPerSlot:
      // 3 per thread at 32-cell tiles, 6 at 64-cell tiles); the 8 lanes
      // of a slot share one (h, jj) and slice the 128
      // dims into 16-dim pieces (8 half2 steps, same d order inside the
      // slice), then a __shfl_xor reduction over the 8 lanes (offsets 4, 2,
      // 1). Lane 0 writes the score (table term unchanged) and updates the
      // thread-local max; other lanes keep lmax at -inf so the later
      // s_aux max reduction stays exact.
      const std::uint32_t slot = tid / 8U;
      const std::uint32_t lane = tid % 8U;
      const std::uint32_t slice = head_dim / 8U;
      for (std::uint32_t k = 0; k < kPairsPerSlot; ++k) {
        const std::uint32_t pair = slot + 32U * k;
        if (pair >= group * jt) {
          continue;
        }
        const std::uint32_t h = pair / jt;
        const std::uint32_t jj = pair % jt;
        const __half* kr = s_kv[jj];
        float part = 0.0F;
        const std::uint32_t d0 = lane * slice;
        for (std::uint32_t u = 0; u < slice / 2U; ++u) {
          const std::uint32_t d = d0 + 2U * u;
          const __half2 k2 = reinterpret_cast<const __half2*>(kr)[  // SWZ
              S2KvHalf2<kSwz>(d / 2)];
          part += s_q[h][d] * __half2float(k2.x);
          part += s_q[h][d + 1] * __half2float(k2.y);
        }
        part += __shfl_xor(part, 4);
        part += __shfl_xor(part, 2);
        part += __shfl_xor(part, 1);
        if (lane == 0) {
          // Register scores (s_sco) cannot survive across tiles in the
          // slot layout (k is per-tile here, but Phase B reruns the tile
          // loop), so Phase B reloads the score from the global scores
          // buffer written here; only lmax (a max, order-independent)
          // is kept in registers.
          const std::uint32_t j = t0 + jj;
          const std::uint32_t head = kv_head * group + h;
          const std::uint32_t cell = c0 + j;
          const std::uint32_t bucket = cell < extent ? cell : extent;
          const float score =
              part * inv_scale +
              table[static_cast<std::size_t>(bucket) * heads + head];
          scores[static_cast<std::size_t>(head) * scores_stride + cell] =
              score;
          if (score > lmax[h]) {
            lmax[h] = score;
          }
        }
      }
    } else {
      for (std::uint32_t k = 0; k < npairs; ++k) {
        const std::size_t p = static_cast<std::size_t>(tid) +
                              static_cast<std::size_t>(kV2MThreads) * k;
        const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
        const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
        if (j < t0 || j >= t0 + jt) {
          continue;
        }
        const __half* kr = s_kv[j - t0];
        float acc = 0.0F;
        if constexpr (kProbe == 1) {
          // probe 1: skip the dots; one staged-tile read keeps the K
          // tile loads live (weights are forced to 1 in phase B).
          acc = __half2float(kr[0]);
        } else {
          for (std::uint32_t d = 0; d < head_dim; d += 2) {
            const __half2 k2 = reinterpret_cast<const __half2*>(kr)[  // SWZ
                S2KvHalf2<kSwz>(d / 2)];
            acc += s_q[h][d] * __half2float(k2.x);
            acc += s_q[h][d + 1] * __half2float(k2.y);
          }
        }
        const std::uint32_t head = kv_head * group + h;
        const std::uint32_t cell = c0 + j;
        const std::uint32_t bucket = cell < extent ? cell : extent;
        const float score =
            acc * inv_scale +
            table[static_cast<std::size_t>(bucket) * heads + head];
        scores[static_cast<std::size_t>(head) * scores_stride + cell] = score;
        s_sco[k] = score;
        if (score > lmax[h]) {
          lmax[h] = score;
        }
      }
    }
    __syncthreads();
  }

  // SUPERROC_INK_DECODE_KFAST bit 1: overlap Phase B's first V tile with the reductions below; Phase
  // B skips its tile-0 V load (same V values, just read earlier).
  if constexpr (kFast == 1) {
    if (nc > 0) {
      const std::uint32_t jt0 = nc < kTileCells ? nc : kTileCells;
      load_v_tile(0, jt0);
    }
  }

  // Per-head slice max (max is order-independent, so this is exact).
  if constexpr (kFast == 1) {
    // Group-parallel: threads 0..group-1 each scan their own 256-entry row in
    // ascending order (max is order-independent), two barriers instead of 2
    // per head. Falls back to the serial scans when group > 3 (no extra LDS).
    if (group <= 3U) {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_aux[h][tid] = lmax[h];
      }
      __syncthreads();
      if (tid < group) {
        float m = kV2NegInf;
        for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
          m = fmaxf(m, s_aux[tid][t]);
        }
        s_m[tid] = m;
      }
      __syncthreads();
    } else {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_aux[0][tid] = lmax[h];
        __syncthreads();
        if (tid == h) {
          float m = kV2NegInf;
          for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
            m = fmaxf(m, s_aux[0][t]);
          }
          s_m[h] = m;
        }
        __syncthreads();
      }
    }
  } else {
    for (std::uint32_t h = 0; h < group; ++h) {
      s_aux[0][tid] = lmax[h];
      __syncthreads();
      if (tid == h) {
        float m = kV2NegInf;
        for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
          m = fmaxf(m, s_aux[0][t]);
        }
        s_m[h] = m;
      }
      __syncthreads();
    }
  }

  // Phase B: weights from register scores through a 32-cell shared window,
  // then O rows from the 32-row shared V tile (one global V read per row,
  // reused across the 3 heads by the (head, dim) owners). Identical to M1.
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kTileCells) {
    const std::uint32_t jt =
        t0 + kTileCells < nc ? kTileCells : nc - t0;
    // Weights (owner threads, register scores) and the V tile load touch
    // disjoint shared regions, so no barrier between them — one barrier
    // orders both before the O update, one more before the next tile.
    // the QKPAR score layout is slot-based (Phase A lane 0 wrote
    // s_sco[k] for pair slot + 32*k), so the weight owner is lane 0 of each
    // slot; other lanes keep lsum at 0 so the later s_aux sum stays exact.
    if constexpr (kQkpar == 1 && kProbe != 1) {
      // weight owner is lane 0 of each slot (same per-tile pair layout
      // as Phase A). Scores come from the global scores buffer (Phase A
      // wrote this block's cells there; block syncs cover visibility);
      // other lanes keep lsum at 0 so the later s_aux sum stays exact.
      const std::uint32_t slot = tid / 8U;
      const std::uint32_t lane = tid % 8U;
      if (lane == 0) {
        for (std::uint32_t k = 0; k < kPairsPerSlot; ++k) {
          const std::uint32_t pair = slot + 32U * k;
          if (pair >= group * jt) {
            continue;
          }
          const std::uint32_t h = pair / jt;
          const std::uint32_t jj = pair % jt;
          const std::uint32_t j = t0 + jj;
          const std::uint32_t head = kv_head * group + h;
          const std::uint32_t cell = c0 + j;
          const float s =
              scores[static_cast<std::size_t>(head) * scores_stride + cell];
          const float w = expf(s - s_m[h]);
          s_w[h][jj] = w;
          lsum[h] += w;
        }
      }
    } else {
      for (std::uint32_t k = 0; k < npairs; ++k) {
        const std::size_t p = static_cast<std::size_t>(tid) +
                              static_cast<std::size_t>(kV2MThreads) * k;
        const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
        const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
        if (j < t0 || j >= t0 + jt) {
          continue;
        }
        // probe 1: weights forced to 1 (dots already skipped in phase A).
        const float w =
            (kProbe == 1) ? 1.0F : expf(s_sco[k] - s_m[h]);
        s_w[h][j - t0] = w;
        lsum[h] += w;
      }
    }
    // kFast already staged tile 0 before the reductions.
    if (!(kFast == 1 && t0 == 0)) {
      load_v_tile(t0, jt);
    }
    __syncthreads();
    // probe 2: skip the PV accumulation (V tile loads above stay live).
    if constexpr (kProbe != 2) {
      for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
        const std::uint32_t h = i / head_dim;
        const std::uint32_t d = i % head_dim;
        float acc = 0.0F;
        for (std::uint32_t j = 0; j < jt; ++j) {
          acc += s_w[h][j] * __half2float(s_kv[j][S2KvHalf<kSwz>(d)]);
        }
        s_o[h][d] += acc;
      }
    }
    __syncthreads();
  }

  // Per-head slice sum.
  if constexpr (kFast == 1) {
    // Group-parallel, each head's 256 entries still summed in ascending t
    // (same association -> bit-identical). Serial fallback for group > 3.
    if (group <= 3U) {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_aux[h][tid] = lsum[h];
      }
      __syncthreads();
      if (tid < group) {
        float l = 0.0F;
        for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
          l += s_aux[tid][t];
        }
        s_l[tid] = l;
      }
      __syncthreads();
    } else {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_aux[0][tid] = lsum[h];
        __syncthreads();
        if (tid == h) {
          float l = 0.0F;
          for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
            l += s_aux[0][t];
          }
          s_l[h] = l;
        }
        __syncthreads();
      }
    }
  } else {
    for (std::uint32_t h = 0; h < group; ++h) {
      s_aux[0][tid] = lsum[h];
      __syncthreads();
      if (tid == h) {
        float l = 0.0F;
        for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
          l += s_aux[0][t];
        }
        s_l[h] = l;
      }
      __syncthreads();
    }
  }

  // Partials for head h, split s at [(h * n_splits + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row. (No fence here: the sum
  // reduction's loop-end barrier already covers s_m/s_l.)
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }

  // Single-launch combine: this block's partials must be visible device-wide
  // before the last finisher reads them. One arrival vote per BLOCK (thread
  // 0): the last block to finish for this kv head folds exactly like
  // Inkling2DecodeAttentionV2CombineKernel (same split-ascending order,
  // same sink term, same gate epilogue) and resets this kv head's counter
  // for the next launch. (A per-thread vote would admit a single thread,
  // not a block, and diverge at the barriers below.)
  // Every wave writes a part of the row, so the block waits for all of them
  // before thread 0 votes. The last block's second fence drops the shader
  // array's cache (a barrier only drops the CU's), which can hold a line it
  // shares with a neighbour's partials from before they were written.
  __threadfence();
  __syncthreads();
  __shared__ unsigned s2_last;
  if (tid == 0) {
    s2_last =
        (atomicAdd(done + kv_head, 1U) + 1U == n_splits) ? 1U : 0U;
    if (s2_last != 0U) {
      __threadfence();
    }
  }
  __syncthreads();
  // probe 3: skip the last-block combine fold (the arrival vote, fence
  // and sync above stay, so the protocol cost remains in the timing).
  if (s2_last != 0U && kProbe != 3) {
    // All n_splits votes are in (that is what the count means), so no block
    // will touch the counter again until the next launch: the reset fits
    // anywhere in the tail, no fence needed after the fold.
    if (tid == 0) {
      done[kv_head] = 0U;
    }
    for (std::uint32_t h = tid; h < group; h += kV2MThreads) {
      const std::uint32_t head = kv_head * group + h;
      float m = kV2NegInf;
      for (std::uint32_t s = 0; s < n_splits; ++s) {
        const float ms =
            partials[(static_cast<std::size_t>(head) * n_splits + s) *
                     row_elems];
        if (ms > m) {
          m = ms;
        }
      }
      float l = expf(-m);
      for (std::uint32_t s = 0; s < n_splits; ++s) {
        const float* prow = partials +
                            (static_cast<std::size_t>(head) * n_splits + s) *
                                row_elems;
        l += prow[1] * expf(prow[0] - m);
      }
      s_m[h] = m;
      s_l[h] = l;
    }
    __syncthreads();
    for (std::uint32_t p = tid; p < group * head_dim; p += kV2MThreads) {
      const std::uint32_t h = p / head_dim;
      const std::uint32_t d = p % head_dim;
      const std::uint32_t head = kv_head * group + h;
      const float m = s_m[h];
      const float l = s_l[h];
      float acc = 0.0F;
      for (std::uint32_t s = 0; s < n_splits; ++s) {
        const float* prow = partials +
                            (static_cast<std::size_t>(head) * n_splits + s) *
                                row_elems;
        acc += prow[2 + d] * expf(prow[0] - m);
      }
      // epilogue, same operations in the same order as the V2
      // combine kernel: sigmoid(gate) scaling, or the plain write.
      const float o = acc / l;
      const std::uint32_t oi = static_cast<std::uint32_t>(
          static_cast<std::size_t>(head) * head_dim + d);
      float v;
      if (gate != nullptr) {
        const float g =
            gate[static_cast<std::size_t>(head) * head_dim + d];
        v = o * (1.0F / (1.0F + expf(-g)));
      } else {
        v = o;
      }
      out[oi] = v;
      // QFOLD_ATTN: this wave owns the q8_1 block oi/32; quantise it from the
      // values it just wrote, so the S4 quant launch can be skipped.
      if (qs != nullptr) {
        Inkling2QFoldAttnWave(v, oi, qs, ds);
      }
    }
  }
}

// One block folds every head's splits: m = max max_s,
// l = sum_s sum_s * exp(m_s - m) + exp(-m) (the zero-logit sink),
// out = sum_s out_s * exp(m_s - m) / l.
// `gate` (the attention gate projection, [heads][head_dim]) scales
// the output by sigmoid(gate) at the final write — the same multiply the
// separate Inkling2SigmoidMulKernel does (x *= 1/(1+exp(-g))), same two
// roundings in the same order, so the bits are identical. Null keeps the
// old epilogue exactly.
__global__ void Inkling2DecodeAttentionV2CombineKernel(
    const float* partials, float* out, std::uint32_t heads,
    std::uint32_t head_dim, std::uint32_t n_splits, const float* gate) {
  const std::uint32_t tid = threadIdx.x;
  __shared__ float s_m[24 * 2];
  for (std::uint32_t h = tid; h < heads; h += kV2Threads) {
    const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
    float m = kV2NegInf;
    for (std::uint32_t s = 0; s < n_splits; ++s) {
      const float ms =
          partials[(static_cast<std::size_t>(h) * n_splits + s) * row_elems];
      if (ms > m) {
        m = ms;
      }
    }
    float l = expf(-m);
    for (std::uint32_t s = 0; s < n_splits; ++s) {
      const float* prow = partials +
                          (static_cast<std::size_t>(h) * n_splits + s) *
                              row_elems;
      l += prow[1] * expf(prow[0] - m);
    }
    s_m[2 * h] = m;
    s_m[2 * h + 1] = l;
  }
  __syncthreads();
  const std::uint32_t pairs = heads * head_dim;
  for (std::uint32_t p = tid; p < pairs; p += kV2Threads) {
    const std::uint32_t h = p / head_dim;
    const std::uint32_t d = p % head_dim;
    const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
    const float m = s_m[2 * h];
    const float l = s_m[2 * h + 1];
    float acc = 0.0F;
    for (std::uint32_t s = 0; s < n_splits; ++s) {
      const float* prow = partials +
                          (static_cast<std::size_t>(h) * n_splits + s) *
                              row_elems;
      acc += prow[2 + d] * expf(prow[0] - m);
    }
    const float o = acc / l;
    if (gate != nullptr) {
      const float g =
          gate[static_cast<std::size_t>(h) * head_dim + d];
      out[static_cast<std::size_t>(h) * head_dim + d] =
          o * (1.0F / (1.0F + expf(-g)));
    } else {
      out[static_cast<std::size_t>(h) * head_dim + d] = o;
    }
  }
}

// SUPERROC_INK_DATTN_COMBINE_WIDE=1: the same fold as
// Inkling2DecodeAttentionV2CombineKernel, launched over
// ceil(heads * head_dim / 256) blocks so each thread owns ONE (head, dim)
// pair instead of one block of 256 threads walking the pairs with a 256
// stride (latency-bound: 1.83 ms per token at 32K, 65 splits). Every thread
// runs the one-block kernel's arithmetic unchanged: its head's m / l with
// the head loop's expressions (redundant per thread, same order), then the
// pair loop body's serial split-ascending loop, the same max / rescale /
// sum expressions and the same gate epilogue. Only which thread does which
// pair moved, so the bits are identical. Keep these lines equal to the
// one-block kernel's.
__global__ void Inkling2DecodeAttentionV2CombineWideKernel(
    const float* partials, float* out, std::uint32_t heads,
    std::uint32_t head_dim, std::uint32_t n_splits, const float* gate,
    std::int8_t* qs, float* ds) {
  const std::uint32_t pairs = heads * head_dim;
  const std::uint32_t p = blockIdx.x * kV2Threads + threadIdx.x;
  if (p >= pairs) {
    return;
  }
  const std::uint32_t h = p / head_dim;
  const std::uint32_t d = p % head_dim;
  // Per-head scalars: the one-block kernel's head loop, verbatim.
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  float m = kV2NegInf;
  for (std::uint32_t s = 0; s < n_splits; ++s) {
    const float ms =
        partials[(static_cast<std::size_t>(h) * n_splits + s) * row_elems];
    if (ms > m) {
      m = ms;
    }
  }
  float l = expf(-m);
  for (std::uint32_t s = 0; s < n_splits; ++s) {
    const float* prow = partials +
                        (static_cast<std::size_t>(h) * n_splits + s) *
                            row_elems;
    l += prow[1] * expf(prow[0] - m);
  }
  // Per-pair fold: the one-block kernel's pair loop body, verbatim.
  float acc = 0.0F;
  for (std::uint32_t s = 0; s < n_splits; ++s) {
    const float* prow = partials +
                        (static_cast<std::size_t>(h) * n_splits + s) *
                            row_elems;
    acc += prow[2 + d] * expf(prow[0] - m);
  }
  const float o = acc / l;
  float v;
  if (gate != nullptr) {
    const float g =
        gate[static_cast<std::size_t>(h) * head_dim + d];
    v = o * (1.0F / (1.0F + expf(-g)));
  } else {
    v = o;
  }
  out[p] = v;
  // QFOLD_ATTN: p is this lane's out index, so the wave owns block p/32.
  if (qs != nullptr) {
    Inkling2QFoldAttnWave(v, p, qs, ds);
  }
}

// V5 rows: S2 with blockIdx.z = row-in-group. Block (split, kv_head, rr)
// does row r = row_base + rr's exact single-row S2 work on row r's q/table/
// scores/out/gate/partials buffers and (kv_head, r) done counter, at its
// pos_r = pos0 + r with its n_cells_r/n_splits_r, over the shared KV planes.
// Blocks with split >= n_splits_r exit before voting, so each (kv_head, r)
// counter runs 0..n_splits_r exactly once per launch.
__global__ void Inkling2DecodeAttentionV2SplitKernelS2Rows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride,
    std::uint32_t scores_row_stride, float* out, std::uint32_t out_stride,
    float* partials, std::uint32_t partials_row_stride, std::uint32_t* done,
    std::uint32_t rows_total, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, std::uint32_t pos0, std::uint32_t extent,
    float inv_scale, const float* gate, std::uint32_t gate_stride,
    std::uint32_t row_base, std::uint32_t s2_cells, std::uint32_t s2_cap,
    std::int8_t* qs_rows, std::uint32_t qs_stride, float* ds_rows,
    std::uint32_t ds_stride,
    const __half* const* k_rows, const __half* const* v_rows,
    const std::uint32_t* pos_rows) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t rr = blockIdx.z;
  const std::uint32_t r = row_base + rr;
  const __half* k_plane = k_rows != nullptr ? k_rows[r] : k_base;
  const __half* v_plane = v_rows != nullptr ? v_rows[r] : v_base;
  const std::uint32_t pos_r = pos_rows != nullptr ? pos_rows[r] : pos0 + r;
  const std::uint32_t n_cells_r =
      ring != 0 ? (pos_r + 1 < window ? pos_r + 1 : window)
                : (pos_r + 1 < plane_rows ? pos_r + 1 : plane_rows);
  // same split rule as the host router (DattnV2RouteRow); geometry
  // arrives as launch arguments because device code cannot read env.
  std::uint32_t n_splits_r = (n_cells_r + s2_cells - 1U) / s2_cells;
  if (n_splits_r < 1U) {
    n_splits_r = 1U;
  }
  if (n_splits_r > s2_cap) {
    n_splits_r = s2_cap;
  }
  if (split >= n_splits_r) {
    return;
  }
  const float* qr = q + static_cast<std::size_t>(r) * q_stride;
  const float* tabler = table + static_cast<std::size_t>(r) * table_stride;
  float* scoresr = scores + static_cast<std::size_t>(r) * scores_row_stride;
  float* outr = out + static_cast<std::size_t>(r) * out_stride;
  float* partialsr =
      partials + static_cast<std::size_t>(r) * partials_row_stride;
  const float* gater =
      gate != nullptr ? gate + static_cast<std::size_t>(r) * gate_stride
                      : nullptr;
  const std::uint32_t c0 = (split * n_cells_r) / n_splits_r;
  const std::uint32_t c1 = ((split + 1) * n_cells_r) / n_splits_r;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ float s_q[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ __half s_kv[kV2S2TileCells][kV2MaxHeadDim];
  __shared__ float s_w[kV2MaxGroup][kV2S2TileCells];
  __shared__ float s_aux[kV2MThreads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q group rows once; O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_q[g][d] =
        qr[(static_cast<std::size_t>(kv_head * group + g)) * head_dim + d];
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos_r - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): the S2 split rule keeps
  // nc <= 64, so at most ceil(8*64/256) = 2 each. Scores stay in registers.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV2MThreads)
          : 0U;
  float s_sco[4];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  const bool k_vec = (head_dim % 8U) == 0;
  const std::uint32_t k_vec_row = head_dim / 8U;

  // Phase A: K tiles staged once per kv head (one float4 per thread, same
  // 16-byte pattern as M1's V tile), then serial dots (M1's order) from the
  // staged tile -> global scores + local max.
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kV2S2TileCells) {
    const std::uint32_t jt =
        t0 + kV2S2TileCells < nc ? kV2S2TileCells : nc - t0;
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2MThreads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* kr =
            k_plane + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 k4 = reinterpret_cast<const float4*>(kr)[v];
        const __half* kh = reinterpret_cast<const __half*>(&k4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_kv[j][8U * v + u] = kh[u];
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2MThreads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        s_kv[j][d] =
            (k_plane + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim)[d];
      }
    }
    __syncthreads();
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV2MThreads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const __half* kr = s_kv[j - t0];
      float acc = 0.0F;
      for (std::uint32_t d = 0; d < head_dim; d += 2) {
        const __half2 k2 = reinterpret_cast<const __half2*>(kr)[d / 2];
        acc += s_q[h][d] * __half2float(k2.x);
        acc += s_q[h][d + 1] * __half2float(k2.y);
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + j;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score = acc * inv_scale +
                          tabler[static_cast<std::size_t>(bucket) * heads + head];
      scoresr[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[k] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
    }
    __syncthreads();
  }

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: weights from register scores through a 32-cell shared window,
  // then O rows from the 32-row shared V tile (one global V read per row,
  // reused across the 3 heads by the (head, dim) owners). Identical to M1.
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kV2S2TileCells) {
    const std::uint32_t jt =
        t0 + kV2S2TileCells < nc ? kV2S2TileCells : nc - t0;
    // Weights (owner threads, register scores) and the V tile load touch
    // disjoint shared regions, so no barrier between them — one barrier
    // orders both before the O update, one more before the next tile.
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV2MThreads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2MThreads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* vr =
            v_plane + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 v4 = reinterpret_cast<const float4*>(vr)[v];
        const __half* vh = reinterpret_cast<const __half*>(&v4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_kv[j][8U * v + u] = vh[u];
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2MThreads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        s_kv[j][d] =
            (v_plane + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim)[d];
      }
    }
    __syncthreads();
    for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
      const std::uint32_t h = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        acc += s_w[h][j] * __half2float(s_kv[j][d]);
      }
      s_o[h][d] += acc;
    }
    __syncthreads();
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits_r + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row. (No fence here: the sum
  // reduction's loop-end barrier already covers s_m/s_l.)
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partialsr +
                  (static_cast<std::size_t>(head) * n_splits_r + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partialsr +
                  (static_cast<std::size_t>(head) * n_splits_r + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }

  // Single-launch combine: this block's partials must be visible device-wide
  // before the last finisher reads them. One arrival vote per BLOCK (thread
  // 0): the last block to finish for this (kv head, row) folds exactly like
  // Inkling2DecodeAttentionV2CombineKernel (same split-ascending order,
  // same sink term, same gate epilogue) and resets this (kv head, row)
  // counter for the next launch. (A per-thread vote would admit a single
  // thread, not a block, and diverge at the barriers below.)
  // The block waits for all its waves before the vote; the last block fences
  // again before it reads (see the single-row kernel).
  __threadfence();
  __syncthreads();
  __shared__ unsigned s2_last;
  if (tid == 0) {
    s2_last =
        (atomicAdd(done + static_cast<std::size_t>(kv_head) * rows_total + r,
                   1U) +
         1U == n_splits_r)
            ? 1U
            : 0U;
    if (s2_last != 0U) {
      __threadfence();
    }
  }
  __syncthreads();
  if (s2_last != 0U) {
    // All n_splits_r votes are in (that is what the count means), so no block
    // will touch the counter again until the next launch: the reset fits
    // anywhere in the tail, no fence needed after the fold.
    if (tid == 0) {
      done[static_cast<std::size_t>(kv_head) * rows_total + r] = 0U;
    }
    for (std::uint32_t h = tid; h < group; h += kV2MThreads) {
      const std::uint32_t head = kv_head * group + h;
      float m = kV2NegInf;
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float ms =
            partialsr[(static_cast<std::size_t>(head) * n_splits_r + s) *
                      row_elems];
        if (ms > m) {
          m = ms;
        }
      }
      float l = expf(-m);
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float* prow = partialsr +
                            (static_cast<std::size_t>(head) * n_splits_r + s) *
                                row_elems;
        l += prow[1] * expf(prow[0] - m);
      }
      s_m[h] = m;
      s_l[h] = l;
    }
    __syncthreads();
    for (std::uint32_t p = tid; p < group * head_dim; p += kV2MThreads) {
      const std::uint32_t h = p / head_dim;
      const std::uint32_t d = p % head_dim;
      const std::uint32_t head = kv_head * group + h;
      const float m = s_m[h];
      const float l = s_l[h];
      float acc = 0.0F;
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float* prow = partialsr +
                            (static_cast<std::size_t>(head) * n_splits_r + s) *
                                row_elems;
        acc += prow[2 + d] * expf(prow[0] - m);
      }
      // epilogue, same operations in the same order as the V2
      // combine kernel: sigmoid(gate) scaling, or the plain write.
      // QFOLD_ATTN: the rows producer also writes the row's S4 Q8_1
      // (same per-wave helper the single row uses) when qs_rows is set.
      const float o = acc / l;
      float v;
      if (gater != nullptr) {
        const float g =
            gater[static_cast<std::size_t>(head) * head_dim + d];
        v = o * (1.0F / (1.0F + expf(-g)));
      } else {
        v = o;
      }
      const std::uint32_t oi =
          static_cast<std::uint32_t>(head) * head_dim + d;
      outr[static_cast<std::size_t>(oi)] = v;
      if (qs_rows != nullptr && ds_rows != nullptr) {
        std::int8_t* qs_r =
            qs_rows + static_cast<std::size_t>(r) * qs_stride;
        float* ds_r = ds_rows + static_cast<std::size_t>(r) * ds_stride;
        Inkling2QFoldAttnWave(v, oi, qs_r, ds_r);
      }
    }
  }
}

// V5 rows: M1 with blockIdx.z = row-in-group, plus S2's in-launch combine
// tail (same fold, same epilogue) on the (kv_head, r) done counter, so one
// launch serves the group's rows exactly like one M1 split launch plus the
// V2 combine per row. n_splits_r repeats the M1 slice rule for row r's
// n_cells_r; blocks with split >= n_splits_r exit before voting.
__global__ void Inkling2DecodeAttentionV2SplitKernelM1Rows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride,
    std::uint32_t scores_row_stride, float* out, std::uint32_t out_stride,
    float* partials, std::uint32_t partials_row_stride, std::uint32_t* done,
    std::uint32_t rows_total, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, std::uint32_t pos0, std::uint32_t extent,
    float inv_scale, const float* gate, std::uint32_t gate_stride,
    std::uint32_t row_base, std::int8_t* qs_rows, std::uint32_t qs_stride,
    float* ds_rows, std::uint32_t ds_stride,
    const __half* const* k_rows, const __half* const* v_rows,
    const std::uint32_t* pos_rows) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t rr = blockIdx.z;
  const std::uint32_t r = row_base + rr;
  const __half* k_plane = k_rows != nullptr ? k_rows[r] : k_base;
  const __half* v_plane = v_rows != nullptr ? v_rows[r] : v_base;
  const std::uint32_t pos_r = pos_rows != nullptr ? pos_rows[r] : pos0 + r;
  const std::uint32_t n_cells_r =
      ring != 0 ? (pos_r + 1 < window ? pos_r + 1 : window)
                : (pos_r + 1 < plane_rows ? pos_r + 1 : plane_rows);
  const bool use_small_r = n_cells_r <= 1024U && (head_dim % 2U) == 0U;
  std::uint32_t cells_per_split_r;
  if (use_small_r) {
    cells_per_split_r = (n_cells_r + 15U) / 16U;
    if (cells_per_split_r < 1U) {
      cells_per_split_r = 1U;
    }
  } else if (group <= 4U && n_cells_r >= 4608U) {
    cells_per_split_r = 2048U;
  } else {
    cells_per_split_r = 1024U;
  }
  std::uint32_t n_splits_r =
      (n_cells_r + cells_per_split_r - 1U) / cells_per_split_r;
  if (n_splits_r < 1U) {
    n_splits_r = 1U;
  }
  if (n_splits_r > models::inkling2::kInkling2DattnMaxSplits) {
    n_splits_r = models::inkling2::kInkling2DattnMaxSplits;
  }
  if (split >= n_splits_r) {
    return;
  }
  const float* qr = q + static_cast<std::size_t>(r) * q_stride;
  const float* tabler = table + static_cast<std::size_t>(r) * table_stride;
  float* scoresr = scores + static_cast<std::size_t>(r) * scores_row_stride;
  float* outr = out + static_cast<std::size_t>(r) * out_stride;
  float* partialsr =
      partials + static_cast<std::size_t>(r) * partials_row_stride;
  const float* gater =
      gate != nullptr ? gate + static_cast<std::size_t>(r) * gate_stride
                      : nullptr;
  const std::uint32_t c0 = (split * n_cells_r) / n_splits_r;
  const std::uint32_t c1 = ((split + 1) * n_cells_r) / n_splits_r;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  __shared__ float s_q[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_o[kV2MaxGroup][kV2MaxHeadDim];
  __shared__ float s_w[kV2MaxGroup][kV2MSubTiles];
  __shared__ __half s_v[kV2MSubTiles][kV2MaxHeadDim];
  __shared__ float s_aux[kV2MThreads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q group rows once; O accumulators start at zero.
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    s_q[g][d] =
        qr[(static_cast<std::size_t>(kv_head * group + g)) * head_dim + d];
    s_o[g][d] = 0.0F;
  }
  __syncthreads();

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos_r - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs p = tid + 256*k over [0, group*nc): at most
  // ceil(8*1024/256) = 32 each. Scores stay in registers between phases.
  const std::size_t total_pairs = static_cast<std::size_t>(group) * nc;
  const std::uint32_t npairs =
      tid < total_pairs
          ? 1U + static_cast<std::uint32_t>((total_pairs - 1U - tid) /
                                            kV2MThreads)
          : 0U;
  float s_sco[32];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }

  // 16-byte V-tile loads need head_dim divisible by 8 (float4 of
  // halves); the scalar fallback covers the rest. (k_vec declared here
  // covers Phase B below.)
  const bool k_vec = (head_dim % 8U) == 0;
  const std::uint32_t k_vec_row = head_dim / 8U;

  // Phase A: serial dots (V1 order) straight from global K (whole slice,
  // no tiles: 12 pairs max at group 3).
  for (std::uint32_t k = 0; k < npairs; ++k) {
    const std::size_t p = static_cast<std::size_t>(tid) +
                          static_cast<std::size_t>(kV2MThreads) * k;
    const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
    const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
    const std::uint32_t cell = c0 + j;
    const __half* kr =
        k_plane + (kv_head_base + cache_row(cell)) * head_dim;
    float acc = 0.0F;
    for (std::uint32_t d = 0; d < head_dim; d += 2) {
      const __half2 k2 = reinterpret_cast<const __half2*>(kr)[d / 2];
      acc += s_q[h][d] * __half2float(k2.x);
      acc += s_q[h][d + 1] * __half2float(k2.y);
    }
    const std::uint32_t head = kv_head * group + h;
    const std::uint32_t bucket = cell < extent ? cell : extent;
    const float score = acc * inv_scale +
                        tabler[static_cast<std::size_t>(bucket) * heads + head];
    scoresr[static_cast<std::size_t>(head) * scores_stride + cell] = score;
    s_sco[k] = score;
    if (score > lmax[h]) {
      lmax[h] = score;
    }
  }
  __syncthreads();

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }

  // Phase B: weights from register scores through a 32-cell shared window,
  // then O rows from the 32-row shared V tile (one global V read per row,
  // reused across the 3 heads by the (head, dim) owners).
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 < nc; t0 += kV2MSubTiles) {
    const std::uint32_t jt =
        t0 + kV2MSubTiles < nc ? kV2MSubTiles : nc - t0;
    // Weights (owner threads, register scores) and the V tile load touch
    // disjoint shared regions, so no barrier between them — one barrier
    // orders both before the O update, one more before the next tile.
    for (std::uint32_t k = 0; k < npairs; ++k) {
      const std::size_t p = static_cast<std::size_t>(tid) +
                            static_cast<std::size_t>(kV2MThreads) * k;
      const std::uint32_t h = static_cast<std::uint32_t>(p / nc);
      const std::uint32_t j = static_cast<std::uint32_t>(p % nc);
      if (j < t0 || j >= t0 + jt) {
        continue;
      }
      const float w = expf(s_sco[k] - s_m[h]);
      s_w[h][j - t0] = w;
      lsum[h] += w;
    }
    // 16-byte V-tile loads (the V3 pattern) where head_dim allows
    // them; the staged values are identical, only the load width changes.
    if (k_vec) {
      for (std::uint32_t i = tid; i < jt * k_vec_row; i += kV2MThreads) {
        const std::uint32_t j = i / k_vec_row;
        const std::uint32_t v = i % k_vec_row;
        const __half* vr =
            v_plane + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
        const float4 v4 = reinterpret_cast<const float4*>(vr)[v];
        const __half* vh = reinterpret_cast<const __half*>(&v4);
        for (std::uint32_t u = 0; u < 8U; ++u) {
          s_v[j][8U * v + u] = vh[u];
        }
      }
    } else {
      for (std::uint32_t i = tid; i < jt * head_dim; i += kV2MThreads) {
        const std::uint32_t j = i / head_dim;
        const std::uint32_t d = i % head_dim;
        s_v[j][d] =
            (v_plane + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim)[d];
      }
    }
    __syncthreads();
    for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
      const std::uint32_t h = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        acc += s_w[h][j] * __half2float(s_v[j][d]);
      }
      s_o[h][d] += acc;
    }
    __syncthreads();
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV2MThreads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits_r + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row.
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partialsr +
                  (static_cast<std::size_t>(head) * n_splits_r + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < group * head_dim; i += kV2MThreads) {
    const std::uint32_t g = i / head_dim;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partialsr +
                  (static_cast<std::size_t>(head) * n_splits_r + split) *
                      row_elems;
    prow[2 + d] = s_o[g][d];
  }

  // Single-launch combine on the (kv_head, r) counter: the last block to
  // finish folds exactly like Inkling2DecodeAttentionV2CombineKernel (same
  // split-ascending order, same sink term, same gate epilogue) and resets
  // the counter for the next launch.
  // The block waits for all its waves before the vote; the last block fences
  // again before it reads (see the single-row kernel).
  __threadfence();
  __syncthreads();
  __shared__ unsigned s2_last;
  if (tid == 0) {
    s2_last =
        (atomicAdd(done + static_cast<std::size_t>(kv_head) * rows_total + r,
                   1U) +
         1U == n_splits_r)
            ? 1U
            : 0U;
    if (s2_last != 0U) {
      __threadfence();
    }
  }
  __syncthreads();
  if (s2_last != 0U) {
    if (tid == 0) {
      done[static_cast<std::size_t>(kv_head) * rows_total + r] = 0U;
    }
    for (std::uint32_t h = tid; h < group; h += kV2MThreads) {
      const std::uint32_t head = kv_head * group + h;
      float m = kV2NegInf;
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float ms =
            partialsr[(static_cast<std::size_t>(head) * n_splits_r + s) *
                      row_elems];
        if (ms > m) {
          m = ms;
        }
      }
      float l = expf(-m);
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float* prow = partialsr +
                            (static_cast<std::size_t>(head) * n_splits_r + s) *
                                row_elems;
        l += prow[1] * expf(prow[0] - m);
      }
      s_m[h] = m;
      s_l[h] = l;
    }
    __syncthreads();
    for (std::uint32_t p = tid; p < group * head_dim; p += kV2MThreads) {
      const std::uint32_t h = p / head_dim;
      const std::uint32_t d = p % head_dim;
      const std::uint32_t head = kv_head * group + h;
      const float m = s_m[h];
      const float l = s_l[h];
      float acc = 0.0F;
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float* prow = partialsr +
                            (static_cast<std::size_t>(head) * n_splits_r + s) *
                                row_elems;
        acc += prow[2 + d] * expf(prow[0] - m);
      }
      // QFOLD_ATTN: as in the S2 rows tail above.
      const float o = acc / l;
      float v;
      if (gater != nullptr) {
        const float g =
            gater[static_cast<std::size_t>(head) * head_dim + d];
        v = o * (1.0F / (1.0F + expf(-g)));
      } else {
        v = o;
      }
      const std::uint32_t oi =
          static_cast<std::uint32_t>(head) * head_dim + d;
      outr[static_cast<std::size_t>(oi)] = v;
      if (qs_rows != nullptr && ds_rows != nullptr) {
        std::int8_t* qs_r =
            qs_rows + static_cast<std::size_t>(r) * qs_stride;
        float* ds_r = ds_rows + static_cast<std::size_t>(r) * ds_stride;
        Inkling2QFoldAttnWave(v, oi, qs_r, ds_r);
      }
    }
  }
}

// V5 rows: V6 with blockIdx.z = row-in-group, plus S2's in-launch combine
// tail (same fold, same epilogue) on the (kv_head, r) done counter, so one
// launch serves the group's rows exactly like one V6 split launch plus the
// V2 combine per row. n_splits_r repeats the 512-cell slice rule for row
// r's n_cells_r; blocks with split >= n_splits_r exit before voting.
__global__ void Inkling2DecodeAttentionV2SplitKernelV6Rows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride,
    std::uint32_t scores_row_stride, float* out, std::uint32_t out_stride,
    float* partials, std::uint32_t partials_row_stride, std::uint32_t* done,
    std::uint32_t rows_total, std::uint32_t heads, std::uint32_t group,
    std::uint32_t head_dim, std::uint32_t plane_rows, std::uint32_t ring,
    std::uint32_t window, std::uint32_t pos0, std::uint32_t extent,
    float /*inv_scale*/, const float* gate, std::uint32_t gate_stride,
    std::uint32_t row_base, std::int8_t* qs_rows, std::uint32_t qs_stride,
    float* ds_rows, std::uint32_t ds_stride,
    const __half* const* k_rows, const __half* const* v_rows,
    const std::uint32_t* pos_rows) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t rr = blockIdx.z;
  const std::uint32_t r = row_base + rr;
  const __half* k_plane = k_rows != nullptr ? k_rows[r] : k_base;
  const __half* v_plane = v_rows != nullptr ? v_rows[r] : v_base;
  const std::uint32_t pos_r = pos_rows != nullptr ? pos_rows[r] : pos0 + r;
  const std::uint32_t n_cells_r =
      ring != 0 ? (pos_r + 1 < window ? pos_r + 1 : window)
                : (pos_r + 1 < plane_rows ? pos_r + 1 : plane_rows);
  std::uint32_t n_splits_r = (n_cells_r + 511U) / 512U;
  if (n_splits_r < 1U) {
    n_splits_r = 1U;
  }
  if (n_splits_r > models::inkling2::kInkling2DattnMaxSplits) {
    n_splits_r = models::inkling2::kInkling2DattnMaxSplits;
  }
  if (split >= n_splits_r) {
    return;
  }
  const float* qr = q + static_cast<std::size_t>(r) * q_stride;
  const float* tabler = table + static_cast<std::size_t>(r) * table_stride;
  float* scoresr = scores + static_cast<std::size_t>(r) * scores_row_stride;
  float* outr = out + static_cast<std::size_t>(r) * out_stride;
  float* partialsr =
      partials + static_cast<std::size_t>(r) * partials_row_stride;
  const float* gater =
      gate != nullptr ? gate + static_cast<std::size_t>(r) * gate_stride
                      : nullptr;
  const std::uint32_t c0 = (split * n_cells_r) / n_splits_r;
  const std::uint32_t c1 = ((split + 1) * n_cells_r) / n_splits_r;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6ScoreScale = 1.4142135623730951F;

  __shared__ __half s_qh[16][128];
  __shared__ __half kv_lds[128 * 24];
  __shared__ float s_frag[8][32][4];
  __shared__ __half p_lds[16][24];
  __shared__ float s_aux[kV4Threads];
  __shared__ float s_m[kV2MaxGroup];
  __shared__ float s_l[kV2MaxGroup];

  const std::uint32_t nc = c1 - c0;

  // Q tile: group live rows scaled by the f16-exact 2^-4, rows group..15
  // zero (the WMMA row tile is 16 rows; dead rows are never written back).
  for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
    const std::uint32_t rq = i / head_dim;
    const std::uint32_t d = i % head_dim;
    float v = 0.0F;
    if (rq < group) {
      v = qr[(static_cast<std::size_t>(kv_head * group + rq)) * head_dim + d] *
          0.0625F;
    }
    s_qh[rq][d] = __float2half(v);
  }
  // P dead rows stay zero for the whole split (live rows are rewritten per
  // tile before the P x V WMMA reads them).
  for (std::uint32_t i = tid; i < (16U - group) * 16U; i += kV4Threads) {
    p_lds[group + i / 16U][i % 16U] = __float2half(0.0F);
  }
  // O accumulators (per wave: this wave's 16-dim tile over all 16 rows).
  inkling2_dattn_v6_v8f o_acc = {};

  auto cache_row = [&](std::uint32_t cell) -> std::uint32_t {
    const std::uint32_t cell_pos = pos_r - cell;
    return ring != 0 ? cell_pos % plane_rows : cell_pos;
  };

  // Owned pairs (h, j) of a tile, dense: qq = h*jt + jj. group*jt <= 128
  // < 256, so a thread claims at most one pair per 16-key tile: at most 32
  // over the split (nc <= 512 with 512-cell slices).
  float s_sco[32];
  float lmax[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lmax[h] = kV2NegInf;
  }
  std::uint32_t nsp = 0;

  // K staging: one 16-key tile is 16 rows x 16 float4/row = 256 float4 =
  // one per thread; the next tile's loads (registers) overlap this tile's
  // WMMA below. kv_lds rows are keys with the +8 pad past 128 dims.
  const std::uint32_t k_vec_row = head_dim / 8U;
  float4 k_pre = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  auto load_k_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    float4 v = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const __half* row =
          k_plane + (kv_head_base + cache_row(c0 + t0 + j)) * head_dim;
      v = reinterpret_cast<const float4*>(row)[vi];
    }
    k_pre = v;
  };
  auto store_k_tile = [&](std::uint32_t jt) {
    const std::uint32_t i = tid;
    if (i < jt * k_vec_row) {
      const std::uint32_t j = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const float4 k4 = k_pre;
      const __half* kh = reinterpret_cast<const __half*>(&k4);
      // Packed row: float4 vi holds dims 8*vi..8*vi+7 (V5's 8*v rule), so
      // the row reads back as 128 contiguous dims for the WMMA fragments.
      for (std::uint32_t u = 0; u < 8U; ++u) {
        kv_lds[j * 136U + 8U * vi + u] = kh[u];
      }
    }
  };

  const std::uint32_t n_tiles = (nc + 15U) / 16U;
  const std::uint32_t jt0 = n_tiles == 1 ? nc : 16U;

  // Phase A: K tiles -> WMMA scores (spilled, summed across the 8 dim
  // waves) -> global scores + local max. Score = S*sqrt(2) + table.
  load_k_tile(0, jt0);
  store_k_tile(jt0);
  __syncthreads();
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t jt = t0 + 16U < nc ? 16U : nc - t0;
    const bool has_next = tt + 1 < n_tiles;
    const std::uint32_t nt0 = t0 + 16U;
    const std::uint32_t njt =
        has_next ? (nt0 + 16U < nc ? 16U : nc - nt0) : 0U;
    if (has_next) {
      load_k_tile(nt0, njt);
    }
    {
      const std::uint32_t d0 = wave * 16U;
      const inkling2_dattn_v6_v16h q_frag =
          Inkling2DattnV6LoadFrag(&s_qh[sub][d0]);
      const inkling2_dattn_v6_v16h k_frag =
          Inkling2DattnV6LoadFrag(&kv_lds[sub * 136U + d0]);
      inkling2_dattn_v6_v8f s_acc = {};
      s_acc = Inkling2DattnV6Wmma(q_frag, k_frag, s_acc);
      for (std::uint32_t i = 0; i < 4U; ++i) {
        s_frag[wave][lane][i] = s_acc[i];
      }
    }
    __syncthreads();
    for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
      const std::uint32_t h = qq / jt;
      const std::uint32_t jj = qq % jt;
      const std::uint32_t frag_lane = ((h & 1U) << 4U) | jj;
      const std::uint32_t frag_i = h >> 1U;
      float s = 0.0F;
#pragma unroll
      for (std::uint32_t w = 0; w < 8U; ++w) {
        s += s_frag[w][frag_lane][frag_i];
      }
      const std::uint32_t head = kv_head * group + h;
      const std::uint32_t cell = c0 + t0 + jj;
      const std::uint32_t bucket = cell < extent ? cell : extent;
      const float score =
          s * kV6ScoreScale + tabler[bucket * heads + head];
      scoresr[static_cast<std::size_t>(head) * scores_stride + cell] = score;
      s_sco[nsp] = score;
      if (score > lmax[h]) {
        lmax[h] = score;
      }
      ++nsp;
    }
    __syncthreads();
    if (has_next) {
      store_k_tile(njt);
      __syncthreads();
    }
  }

  // Per-head slice max (max is order-independent, so this is exact).
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lmax[h];
    __syncthreads();
    if (tid == h) {
      float m = kV2NegInf;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        m = fmaxf(m, s_aux[t]);
      }
      s_m[h] = m;
    }
    __syncthreads();
  }
  // Phase B: weights from the register scores against the slice max, then
  // O rows from the transposed 16-key V tile (one global V read per row,
  // reused across the group's heads). P is converted to f16 for the WMMA;
  // the V transpose (dims x keys) copies the Qwen layout (one key per lane,
  // conflict-free LDS writes). o_acc accumulates in registers with no
  // rescale: the weights already use the final slice max, as in V5.
  float lsum[8];
  for (std::uint32_t h = 0; h < group; ++h) {
    lsum[h] = 0.0F;
  }
  auto stage_v_tile = [&](std::uint32_t t0, std::uint32_t jt) {
    const std::uint32_t v_key = lane % 16U;
    const std::uint32_t v_slice = (tid / 16U) * 8U;
    uint4 v = make_uint4(0U, 0U, 0U, 0U);
    if (v_key < jt) {
      const __half* row =
          v_plane + (kv_head_base + cache_row(c0 + t0 + v_key)) * head_dim;
      v = reinterpret_cast<const uint4*>(row + v_slice)[0];
    }
    const __half* vh = reinterpret_cast<const __half*>(&v);
    for (std::uint32_t u = 0; u < 8U; ++u) {
      kv_lds[(v_slice + u) * 24U + v_key] =
          v_key < jt ? vh[u] : __float2half(0.0F);
    }
  };
  std::uint32_t nsq = 0;
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t jt = t0 + 16U < nc ? 16U : nc - t0;
    stage_v_tile(t0, jt);
    // Same dense traversal as phase A, so nsq replays nsp exactly.
    for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
      const std::uint32_t h = qq / jt;
      const std::uint32_t jj = qq % jt;
      const float w = expf(s_sco[nsq] - s_m[h]);
      p_lds[h][jj] = __float2half(w);
      lsum[h] += w;
      ++nsq;
    }
    __syncthreads();
    // O += P x V for this tile's 16 keys: wave w owns dims 16*w..16*w+15.
    {
      const std::uint32_t d0 = wave * 16U;
      const inkling2_dattn_v6_v16h v_frag =
          Inkling2DattnV6LoadFrag(&kv_lds[(d0 + sub) * 24U]);
      const inkling2_dattn_v6_v16h p_frag =
          Inkling2DattnV6LoadFrag(&p_lds[sub][0]);
      o_acc = Inkling2DattnV6Wmma(p_frag, v_frag, o_acc);
    }
    __syncthreads();
  }

  // Per-head slice sum.
  for (std::uint32_t h = 0; h < group; ++h) {
    s_aux[tid] = lsum[h];
    __syncthreads();
    if (tid == h) {
      float l = 0.0F;
      for (std::uint32_t t = 0; t < kV4Threads; ++t) {
        l += s_aux[t];
      }
      s_l[h] = l;
    }
    __syncthreads();
  }

  // Partials for head h, split s at [(h * n_splits_r + s) * (head_dim + 2)]:
  // max, sum, then the unnormalized out row. m/l match V5's layout exactly;
  // O comes from the per-wave registers (wave w owns dims 16*w..16*w+15).
  __syncthreads();
  if (tid < group) {
    const std::uint32_t head = kv_head * group + tid;
    float* prow = partialsr +
                  (static_cast<std::size_t>(head) * n_splits_r + split) *
                      (static_cast<std::size_t>(head_dim) + 2);
    prow[0] = s_m[tid];
    prow[1] = s_l[tid];
  }
  {
    const std::uint32_t d = wave * 16U + sub;
    for (std::uint32_t i = 0; i < 8U; ++i) {
      const std::uint32_t rh = 2U * i + half_id;
      if (rh < group) {
        const std::uint32_t head = kv_head * group + rh;
        float* prow = partialsr +
                      (static_cast<std::size_t>(head) * n_splits_r + split) *
                          (static_cast<std::size_t>(head_dim) + 2);
        prow[2 + d] = o_acc[i];
      }
    }
  }

  // Single-launch combine on the (kv_head, r) counter: the last block to
  // finish folds exactly like Inkling2DecodeAttentionV2CombineKernel (same
  // split-ascending order, same sink term, same gate epilogue) and resets
  // the counter for the next launch.
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  // The block waits for all its waves before the vote; the last block fences
  // again before it reads (see the single-row kernel).
  __threadfence();
  __syncthreads();
  __shared__ unsigned s2_last;
  if (tid == 0) {
    s2_last =
        (atomicAdd(done + static_cast<std::size_t>(kv_head) * rows_total + r,
                   1U) +
         1U == n_splits_r)
            ? 1U
            : 0U;
    if (s2_last != 0U) {
      __threadfence();
    }
  }
  __syncthreads();
  if (s2_last != 0U) {
    if (tid == 0) {
      done[static_cast<std::size_t>(kv_head) * rows_total + r] = 0U;
    }
    for (std::uint32_t h = tid; h < group; h += kV4Threads) {
      const std::uint32_t head = kv_head * group + h;
      float m = kV2NegInf;
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float ms =
            partialsr[(static_cast<std::size_t>(head) * n_splits_r + s) *
                      row_elems];
        if (ms > m) {
          m = ms;
        }
      }
      float l = expf(-m);
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float* prow = partialsr +
                            (static_cast<std::size_t>(head) * n_splits_r + s) *
                                row_elems;
        l += prow[1] * expf(prow[0] - m);
      }
      s_m[h] = m;
      s_l[h] = l;
    }
    __syncthreads();
    for (std::uint32_t p = tid; p < group * head_dim; p += kV4Threads) {
      const std::uint32_t h = p / head_dim;
      const std::uint32_t d = p % head_dim;
      const std::uint32_t head = kv_head * group + h;
      const float m = s_m[h];
      const float l = s_l[h];
      float acc = 0.0F;
      for (std::uint32_t s = 0; s < n_splits_r; ++s) {
        const float* prow = partialsr +
                            (static_cast<std::size_t>(head) * n_splits_r + s) *
                                row_elems;
        acc += prow[2 + d] * expf(prow[0] - m);
      }
      // QFOLD_ATTN: as in the S2 rows tail above.
      const float o = acc / l;
      float v;
      if (gater != nullptr) {
        const float g =
            gater[static_cast<std::size_t>(head) * head_dim + d];
        v = o * (1.0F / (1.0F + expf(-g)));
      } else {
        v = o;
      }
      const std::uint32_t oi =
          static_cast<std::uint32_t>(head) * head_dim + d;
      outr[static_cast<std::size_t>(oi)] = v;
      if (qs_rows != nullptr && ds_rows != nullptr) {
        std::int8_t* qs_r =
            qs_rows + static_cast<std::size_t>(r) * qs_stride;
        float* ds_r = ds_rows + static_cast<std::size_t>(r) * ds_stride;
        Inkling2QFoldAttnWave(v, oi, qs_r, ds_r);
      }
    }
  }
}

// The S2 split kernel (QKPAR scores, 32-cell tiles) for kR rows of one visit
// at once. Row r sits at pos0 + r, reads min(pos0 + r + 1, window) cells
// (window = the plane rows on a full-context visit) and splits them like the
// one-row kernel; every row of the launch has the same split count. A row's
// cell c (a distance) is the plane row of position pos0 + r - c (modulo the
// plane on a windowed visit), so in each 32-cell tile the rows need nearly
// the same positions: the block stages their union once (at most kR - 1 more
// rows than one tile) and runs each row's arithmetic exactly as the one-row
// S2 kernel runs it (same pair ownership, same dot slices and order, same
// per-thread max and sum, same tile order, same combine), so a row's scores,
// partials and output are the one-row kernel's bits. Per-row q, table,
// scores, out, partials and gate at their row strides. group <= 3.
constexpr std::uint32_t kS2RowsGroup = 3;
template <int kR, int kSwz, int kFast>
__global__ void __launch_bounds__(kV2MThreads)
    Inkling2DecodeAttentionS2SharedRowsKernel(
        const float* q, std::uint32_t q_stride, const __half* k_base,
        const __half* v_base, const float* table, std::uint32_t table_stride,
        float* scores, std::uint32_t scores_stride,
        std::uint32_t scores_row_stride, float* out, std::uint32_t out_stride,
        float* partials, std::uint32_t partials_row_stride,
        std::uint32_t* done, std::uint32_t heads, std::uint32_t group,
        std::uint32_t head_dim, std::uint32_t window,
        std::uint32_t plane_rows, std::uint32_t pos0, std::uint32_t extent,
        std::uint32_t n_splits, float inv_scale, const float* gate,
        std::uint32_t gate_stride) {
  constexpr std::uint32_t kTileCells = 32;
  constexpr std::uint32_t kPairsPerSlot = 3U;
  constexpr std::uint32_t kG = kS2RowsGroup;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;

  // Each row's split of its own cells, and the position of its first cell.
  std::uint32_t c0[kR], nc[kR], base[kR];
  std::uint32_t nc_max = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const std::uint32_t pos_r = pos0 + static_cast<std::uint32_t>(r);
    const std::uint32_t n_r = pos_r + 1U < window ? pos_r + 1U : window;
    c0[r] = (split * n_r) / n_splits;
    nc[r] = ((split + 1) * n_r) / n_splits - c0[r];
    base[r] = pos_r - c0[r];
    nc_max = nc[r] > nc_max ? nc[r] : nc_max;
  }

  __shared__ float s_q[kR][kG][kV2MaxHeadDim];
  __shared__ __half
      s_kv[kTileCells + kR - 1][kV2MaxHeadDim + (kSwz == 1 ? 8U : 0U)];
  __shared__ float s_w[kR][kG][kTileCells + (kSwz == 1 ? 8U : 0U)];
  // Per-thread maxima and sums of the 32 score owners (lane 0 of each 8-lane
  // slot); every other thread holds -inf / +0 there, which leaves a max and
  // an ascending sum unchanged, so folding the owners alone gives the
  // one-row kernel's 256-entry results bit for bit.
  __shared__ float s_red[kR][kG][kV2MThreads / 8U];
  __shared__ float s_m[kR][kG];
  __shared__ float s_l[kR][kG];

  for (std::uint32_t i = tid; i < kR * group * head_dim; i += kV2MThreads) {
    const std::uint32_t r = i / (group * head_dim);
    const std::uint32_t g = (i / head_dim) % group;
    const std::uint32_t d = i % head_dim;
    s_q[r][g][d] = q[static_cast<std::size_t>(r) * q_stride +
                     (static_cast<std::size_t>(kv_head * group + g)) *
                         head_dim +
                     d];
  }
  __syncthreads();

  // Rows' cells in the tile starting at t0: row r's cell c0 + t0 + jj is the
  // position base[r] - t0 - jj; the union runs down from the highest first
  // position (hi), and row r reads union row jj + (hi - (base[r] - t0)).
  auto tile_jt = [&](int r, std::uint32_t t0) -> std::uint32_t {
    return t0 >= nc[r] ? 0U
                       : (t0 + kTileCells < nc[r] ? kTileCells : nc[r] - t0);
  };
  auto tile_hi = [&](std::uint32_t t0) -> std::uint32_t {
    std::uint32_t hi = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (t0 < nc[r] && base[r] - t0 > hi) {
        hi = base[r] - t0;
      }
    }
    return hi;
  };
  auto tile_rows = [&](std::uint32_t t0, std::uint32_t hi) -> std::uint32_t {
    std::uint32_t nu = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      if (jt != 0) {
        const std::uint32_t last = hi - (base[r] - t0) + jt;
        nu = last > nu ? last : nu;
      }
    }
    return nu;
  };
  const std::uint32_t k_vec_row = head_dim / 8U;
  auto load_tile = [&](const __half* src_base, std::uint32_t hi,
                       std::uint32_t nu) {
    for (std::uint32_t i = tid; i < nu * k_vec_row; i += kV2MThreads) {
      const std::uint32_t u = i / k_vec_row;
      const std::uint32_t v = i % k_vec_row;
      const __half* src =
          src_base + (kv_head_base + (hi - u) % plane_rows) * head_dim;
      const float4 x4 = reinterpret_cast<const float4*>(src)[v];
      const __half* xh = reinterpret_cast<const __half*>(&x4);
      for (std::uint32_t w = 0; w < 8U; ++w) {
        s_kv[u][S2KvHalf<kSwz>(8U * v + w)] = xh[w];
      }
    }
  };

  float lmax[kR][kG];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t h = 0; h < kG; ++h) {
      lmax[r][h] = kV2NegInf;
    }
  }
  const std::uint32_t slot = tid / 8U;
  const std::uint32_t lane = tid % 8U;
  const std::uint32_t slice = head_dim / 8U;

  // Phase A: scores and per-thread maxima, row after row on the shared tile.
  for (std::uint32_t t0 = 0; t0 < nc_max; t0 += kTileCells) {
    const std::uint32_t hi = tile_hi(t0);
    load_tile(k_base, hi, tile_rows(t0, hi));
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      const std::uint32_t off = hi - (base[r] - t0);
      const float* trow = table + static_cast<std::size_t>(r) * table_stride;
      float* srow = scores + static_cast<std::size_t>(r) * scores_row_stride;
      for (std::uint32_t k = 0; k < kPairsPerSlot; ++k) {
        const std::uint32_t pair = slot + 32U * k;
        if (pair >= group * jt) {
          continue;
        }
        const std::uint32_t h = pair / jt;
        const std::uint32_t jj = pair % jt;
        const __half* kr = s_kv[jj + off];
        float part = 0.0F;
        const std::uint32_t d0 = lane * slice;
        for (std::uint32_t u = 0; u < slice / 2U; ++u) {
          const std::uint32_t d = d0 + 2U * u;
          const __half2 k2 =
              reinterpret_cast<const __half2*>(kr)[S2KvHalf2<kSwz>(d / 2)];
          part += s_q[r][h][d] * __half2float(k2.x);
          part += s_q[r][h][d + 1] * __half2float(k2.y);
        }
        part += __shfl_xor(part, 4);
        part += __shfl_xor(part, 2);
        part += __shfl_xor(part, 1);
        if (lane == 0) {
          const std::uint32_t head = kv_head * group + h;
          const std::uint32_t cell = c0[r] + t0 + jj;
          const std::uint32_t bucket = cell < extent ? cell : extent;
          const float score =
              part * inv_scale +
              trow[static_cast<std::size_t>(bucket) * heads + head];
          srow[static_cast<std::size_t>(head) * scores_stride + cell] = score;
          if (score > lmax[r][h]) {
            lmax[r][h] = score;
          }
        }
      }
    }
    __syncthreads();
  }

  if constexpr (kFast == 1) {
    if (nc_max > 0) {
      const std::uint32_t hi0 = tile_hi(0);
      load_tile(v_base, hi0, tile_rows(0, hi0));
    }
  }
  // Per-row, per-head maxima (order-independent).
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_red[r][h][slot] = lmax[r][h];
      }
    }
  }
  __syncthreads();
  if (tid < kR * group) {
    const std::uint32_t r = tid / group;
    const std::uint32_t h = tid % group;
    float m = kV2NegInf;
    for (std::uint32_t t = 0; t < kV2MThreads / 8U; ++t) {
      m = fmaxf(m, s_red[r][h][t]);
    }
    s_m[r][h] = m;
  }
  __syncthreads();

  // Phase B: weights from the scores each row wrote, then each row's O from
  // the shared V tile.
  float lsum[kR][kG];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t h = 0; h < kG; ++h) {
      lsum[r][h] = 0.0F;
    }
  }
  // O of item i = tid + 256 * k: row i / (group * head_dim), its head and
  // dim; the same item every tile, so each sum runs in the one-row order.
  constexpr std::uint32_t kItems = (kR * kG * kV2MaxHeadDim + kV2MThreads -
                                    1U) / kV2MThreads;
  float o_acc[kItems];
#pragma unroll
  for (std::uint32_t k = 0; k < kItems; ++k) {
    o_acc[k] = 0.0F;
  }
  for (std::uint32_t t0 = 0; t0 < nc_max; t0 += kTileCells) {
    const std::uint32_t hi = tile_hi(t0);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        const std::uint32_t jt = tile_jt(r, t0);
        const float* srow =
            scores + static_cast<std::size_t>(r) * scores_row_stride;
        for (std::uint32_t k = 0; k < kPairsPerSlot; ++k) {
          const std::uint32_t pair = slot + 32U * k;
          if (pair >= group * jt) {
            continue;
          }
          const std::uint32_t h = pair / jt;
          const std::uint32_t jj = pair % jt;
          const std::uint32_t head = kv_head * group + h;
          const std::uint32_t cell = c0[r] + t0 + jj;
          const float sc =
              srow[static_cast<std::size_t>(head) * scores_stride + cell];
          const float w = expf(sc - s_m[r][h]);
          s_w[r][h][jj] = w;
          lsum[r][h] += w;
        }
      }
    }
    if (!(kFast == 1 && t0 == 0)) {
      load_tile(v_base, hi, tile_rows(t0, hi));
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t k = 0; k < kItems; ++k) {
      const std::uint32_t i = tid + kV2MThreads * k;
      if (i >= kR * group * head_dim) {
        continue;
      }
      const std::uint32_t r = i / (group * head_dim);
      const std::uint32_t h = (i / head_dim) % group;
      const std::uint32_t d = i % head_dim;
      std::uint32_t jt = 0, off = 0;
#pragma unroll
      for (int rr = 0; rr < kR; ++rr) {
        if (static_cast<std::uint32_t>(rr) == r) {
          jt = tile_jt(rr, t0);
          off = hi - (base[rr] - t0);
        }
      }
      float acc = 0.0F;
      for (std::uint32_t j = 0; j < jt; ++j) {
        acc += s_w[r][h][j] *
               __half2float(s_kv[j + off][S2KvHalf<kSwz>(d)]);
      }
      o_acc[k] += acc;
    }
    __syncthreads();
  }

  // Per-row, per-head sums (the owners' entries in ascending t).
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_red[r][h][slot] = lsum[r][h];
      }
    }
  }
  __syncthreads();
  if (tid < kR * group) {
    const std::uint32_t r = tid / group;
    const std::uint32_t h = tid % group;
    float l = 0.0F;
    for (std::uint32_t t = 0; t < kV2MThreads / 8U; ++t) {
      l += s_red[r][h][t];
    }
    s_l[r][h] = l;
  }
  __syncthreads();

  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  for (std::uint32_t i = tid; i < kR * group; i += kV2MThreads) {
    const std::uint32_t r = i / group;
    const std::uint32_t h = i % group;
    const std::uint32_t head = kv_head * group + h;
    float* prow = partials + static_cast<std::size_t>(r) * partials_row_stride +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[0] = s_m[r][h];
    prow[1] = s_l[r][h];
  }
#pragma unroll
  for (std::uint32_t k = 0; k < kItems; ++k) {
    const std::uint32_t i = tid + kV2MThreads * k;
    if (i >= kR * group * head_dim) {
      continue;
    }
    const std::uint32_t r = i / (group * head_dim);
    const std::uint32_t g = (i / head_dim) % group;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + g;
    float* prow = partials + static_cast<std::size_t>(r) * partials_row_stride +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[2 + d] = o_acc[k];
  }

  // Last-block combine per kv head, every row, in the one-row kernel's
  // order (same fences and vote protocol).
  __threadfence();
  __syncthreads();
  __shared__ unsigned s2_last;
  if (tid == 0) {
    s2_last = (atomicAdd(done + kv_head, 1U) + 1U == n_splits) ? 1U : 0U;
    if (s2_last != 0U) {
      __threadfence();
    }
  }
  __syncthreads();
  if (s2_last == 0U) {
    return;
  }
  if (tid == 0) {
    done[kv_head] = 0U;
  }
  for (std::uint32_t i = tid; i < kR * group; i += kV2MThreads) {
    const std::uint32_t r = i / group;
    const std::uint32_t h = i % group;
    const std::uint32_t head = kv_head * group + h;
    const float* rp =
        partials + static_cast<std::size_t>(r) * partials_row_stride;
    float m = kV2NegInf;
    for (std::uint32_t sp = 0; sp < n_splits; ++sp) {
      const float ms =
          rp[(static_cast<std::size_t>(head) * n_splits + sp) * row_elems];
      if (ms > m) {
        m = ms;
      }
    }
    float l = expf(-m);
    for (std::uint32_t sp = 0; sp < n_splits; ++sp) {
      const float* prow =
          rp + (static_cast<std::size_t>(head) * n_splits + sp) * row_elems;
      l += prow[1] * expf(prow[0] - m);
    }
    s_m[r][h] = m;
    s_l[r][h] = l;
  }
  __syncthreads();
  for (std::uint32_t i = tid; i < kR * group * head_dim; i += kV2MThreads) {
    const std::uint32_t r = i / (group * head_dim);
    const std::uint32_t h = (i / head_dim) % group;
    const std::uint32_t d = i % head_dim;
    const std::uint32_t head = kv_head * group + h;
    const float* rp =
        partials + static_cast<std::size_t>(r) * partials_row_stride;
    const float m = s_m[r][h];
    const float l = s_l[r][h];
    float acc = 0.0F;
    for (std::uint32_t sp = 0; sp < n_splits; ++sp) {
      const float* prow =
          rp + (static_cast<std::size_t>(head) * n_splits + sp) * row_elems;
      acc += prow[2 + d] * expf(prow[0] - m);
    }
    const float o = acc / l;
    const std::size_t oi = static_cast<std::size_t>(head) * head_dim + d;
    float v;
    if (gate != nullptr) {
      const float g =
          gate[static_cast<std::size_t>(r) * gate_stride + oi];
      v = o * (1.0F / (1.0F + expf(-g)));
    } else {
      v = o;
    }
    out[static_cast<std::size_t>(r) * out_stride + oi] = v;
  }
}

// The V6 split kernel (WMMA scores and P x V over 16-key tiles) for kR rows
// of one full-context visit at once. Row r sits at pos0 + r, reads
// min(pos0 + r + 1, plane_rows) cells and splits them like the one-row
// kernel; every row of the launch has the same split count. Row r's cell c
// is the plane row pos0 + r - c, so per 16-key tile the rows need nearly the
// same keys: the block stages their union (at most kR - 1 more keys) once
// and runs each row's WMMA, score, max, weight, sum and P x V steps exactly
// as the one-row kernel does (same pair ownership, same per-tile order, the
// owners' max and ascending sum). Keys past a row's tile enter its P x V with
// zero weight AND zero value, as in the one-row kernel's tile (the matrix
// unit does not return the same bits for a zero weight times a nonzero
// value), so a row's scores and partials are the one-row kernel's bits. The
// combine runs per row after it.
// kI8 reads the int8 shadow planes instead of the F16 planes: each staged
// row expands to halves exactly as the one-row Inkling2DecodeAttentionV2Split
// KernelV6I8 does (x * the row's [head][row] float scale), so a row's bits
// equal the one-row int8 V6 path's bits — the same contract the F16 form
// holds vs the F16 V6. The F16 instantiation keeps the old body.
template <int kR, bool kI8>
__global__ void __launch_bounds__(kV4Threads)
    Inkling2DecodeAttentionV6SharedRowsKernel(
        const float* q, std::uint32_t q_stride, const __half* k_base,
        const __half* v_base, const std::int8_t* k8, const std::int8_t* v8,
        const float* k8_scales, const float* v8_scales, const float* table,
        std::uint32_t table_stride,
        float* scores, std::uint32_t scores_stride,
        std::uint32_t scores_row_stride, float* partials,
        std::uint32_t partials_row_stride, std::uint32_t heads,
        std::uint32_t group, std::uint32_t head_dim, std::uint32_t plane_rows,
        std::uint32_t pos0, std::uint32_t extent, std::uint32_t n_splits) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6ScoreScale = 1.4142135623730951F;
  constexpr std::uint32_t kKeys = 16U + kR - 1U;

  std::uint32_t c0[kR], nc[kR], base[kR];
  std::uint32_t nc_max = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const std::uint32_t pos_r = pos0 + static_cast<std::uint32_t>(r);
    const std::uint32_t n_r = pos_r + 1U < plane_rows ? pos_r + 1U : plane_rows;
    c0[r] = (split * n_r) / n_splits;
    nc[r] = ((split + 1) * n_r) / n_splits - c0[r];
    base[r] = pos_r - c0[r];
    nc_max = nc[r] > nc_max ? nc[r] : nc_max;
  }

  __shared__ __half s_qh[16][128];
  __shared__ __half k_lds[kKeys * 136U];
  __shared__ __half v_lds[128 * 24];
  __shared__ float s_frag[8][32][4];
  __shared__ __half p_lds[16][24];
  __shared__ float s_red[kR][3][48];
  __shared__ float s_m[kR][3];
  __shared__ float s_l[kR][3];

  // Q fragments of every row in registers (this wave's 16-dim slice), each
  // staged through the one-row kernel's Q tile: live rows scaled by 2^-4,
  // dead rows zero.
  inkling2_dattn_v6_v16h q_frag[kR];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
      const std::uint32_t hr = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float v = 0.0F;
      if (hr < group) {
        v = q[static_cast<std::size_t>(r) * q_stride +
              (static_cast<std::size_t>(kv_head * group + hr)) * head_dim +
              d] *
            0.0625F;
      }
      s_qh[hr][d] = __float2half(v);
    }
    __syncthreads();
    q_frag[r] = Inkling2DattnV6LoadFrag(&s_qh[sub][wave * 16U]);
    __syncthreads();
  }
  for (std::uint32_t i = tid; i < (16U - group) * 16U; i += kV4Threads) {
    p_lds[group + i / 16U][i % 16U] = __float2half(0.0F);
  }

  auto tile_jt = [&](int r, std::uint32_t t0) -> std::uint32_t {
    return t0 >= nc[r] ? 0U : (t0 + 16U < nc[r] ? 16U : nc[r] - t0);
  };
  auto tile_hi = [&](std::uint32_t t0) -> std::uint32_t {
    std::uint32_t hi = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (t0 < nc[r] && base[r] - t0 > hi) {
        hi = base[r] - t0;
      }
    }
    return hi;
  };
  auto tile_keys = [&](std::uint32_t t0, std::uint32_t hi) -> std::uint32_t {
    std::uint32_t nu = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      if (jt != 0) {
        const std::uint32_t last = hi - (base[r] - t0) + jt;
        nu = last > nu ? last : nu;
      }
    }
    return nu;
  };
  const std::uint32_t k_vec_row = head_dim / 8U;

  float lmax[kR][3];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t h = 0; h < 3U; ++h) {
      lmax[r][h] = kV2NegInf;
    }
  }
  const std::uint32_t n_tiles = (nc_max + 15U) / 16U;

  // Phase A: per tile, the union K rows once, then each row's WMMA scores.
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t hi = tile_hi(t0);
    const std::uint32_t nu = tile_keys(t0, hi);
    for (std::uint32_t i = tid; i < nu * k_vec_row; i += kV4Threads) {
      const std::uint32_t u = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const std::size_t prow = kv_head_base + (hi - u);
      if (kI8) {
        const std::int8_t* src = k8 + prow * head_dim + 8U * vi;
        const float s = k8_scales[prow];
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] =
              __float2half(static_cast<float>(src[w]) * s);
        }
      } else {
        const float4 k4 =
            reinterpret_cast<const float4*>(k_base + prow * head_dim)[vi];
        const __half* kh = reinterpret_cast<const __half*>(&k4);
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] = kh[w];
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      const std::uint32_t off = hi - (base[r] - t0);
      if (jt != 0) {
        const std::uint32_t d0 = wave * 16U;
        const inkling2_dattn_v6_v16h k_frag =
            Inkling2DattnV6LoadFrag(&k_lds[(sub + off) * 136U + d0]);
        inkling2_dattn_v6_v8f s_acc = {};
        s_acc = Inkling2DattnV6Wmma(q_frag[r], k_frag, s_acc);
        for (std::uint32_t i = 0; i < 4U; ++i) {
          s_frag[wave][lane][i] = s_acc[i];
        }
      }
      __syncthreads();
      const float* trow = table + static_cast<std::size_t>(r) * table_stride;
      float* srow = scores + static_cast<std::size_t>(r) * scores_row_stride;
      for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
        const std::uint32_t h = qq / jt;
        const std::uint32_t jj = qq % jt;
        const std::uint32_t frag_lane = ((h & 1U) << 4U) | jj;
        const std::uint32_t frag_i = h >> 1U;
        float sc = 0.0F;
#pragma unroll
        for (std::uint32_t w = 0; w < 8U; ++w) {
          sc += s_frag[w][frag_lane][frag_i];
        }
        const std::uint32_t head = kv_head * group + h;
        const std::uint32_t cell = c0[r] + t0 + jj;
        const std::uint32_t bucket = cell < extent ? cell : extent;
        const float score = sc * kV6ScoreScale + trow[bucket * heads + head];
        srow[static_cast<std::size_t>(head) * scores_stride + cell] = score;
        if (score > lmax[r][h]) {
          lmax[r][h] = score;
        }
      }
      __syncthreads();
    }
  }

  // Per-row, per-head maxima over the score owners (threads 0..47; the rest
  // hold -inf, order-independent).
  if (tid < 48U) {
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_red[r][h][tid] = lmax[r][h];
      }
    }
  }
  __syncthreads();
  if (tid < kR * group) {
    const std::uint32_t r = tid / group;
    const std::uint32_t h = tid % group;
    float m = kV2NegInf;
    for (std::uint32_t t = 0; t < 48U; ++t) {
      m = fmaxf(m, s_red[r][h][t]);
    }
    s_m[r][h] = m;
  }
  __syncthreads();

  // Phase B: per tile, the union V keys transposed once (keys past the union
  // zero), then each row's weights and P x V.
  float lsum[kR][3];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t h = 0; h < 3U; ++h) {
      lsum[r][h] = 0.0F;
    }
  }
  inkling2_dattn_v6_v8f o_acc[kR];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    o_acc[r] = inkling2_dattn_v6_v8f{};
  }
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t hi = tile_hi(t0);
    const std::uint32_t nu = tile_keys(t0, hi);
    for (std::uint32_t i = tid; i < 24U * 16U; i += kV4Threads) {
      const std::uint32_t u = i / 16U;
      const std::uint32_t slice = (i % 16U) * 8U;
      uint4 v = make_uint4(0U, 0U, 0U, 0U);
      if (u < nu) {
        const std::size_t prow = kv_head_base + (hi - u);
        if (kI8) {
          const std::int8_t* src = v8 + prow * head_dim + slice;
          const float s = v8_scales[prow];
          __half* vh8 = reinterpret_cast<__half*>(&v);
          for (std::uint32_t w = 0; w < 8U; ++w) {
            vh8[w] = __float2half(static_cast<float>(src[w]) * s);
          }
        } else {
          v = reinterpret_cast<const uint4*>(v_base + prow * head_dim +
                                             slice)[0];
        }
      }
      const __half* vh = reinterpret_cast<const __half*>(&v);
      for (std::uint32_t w = 0; w < 8U; ++w) {
        v_lds[(slice + w) * 24U + u] = vh[w];
      }
    }
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      const std::uint32_t off = hi - (base[r] - t0);
      const float* srow =
          scores + static_cast<std::size_t>(r) * scores_row_stride;
      for (std::uint32_t qq = tid; qq < group * 16U; qq += kV4Threads) {
        const std::uint32_t h = qq / 16U;
        const std::uint32_t jj = qq % 16U;
        if (jj >= jt) {
          p_lds[h][jj] = __float2half(0.0F);
        }
      }
      for (std::uint32_t qq = tid; qq < group * jt; qq += kV4Threads) {
        const std::uint32_t h = qq / jt;
        const std::uint32_t jj = qq % jt;
        const std::uint32_t head = kv_head * group + h;
        const std::uint32_t cell = c0[r] + t0 + jj;
        const float w = expf(
            srow[static_cast<std::size_t>(head) * scores_stride + cell] -
            s_m[r][h]);
        p_lds[h][jj] = __float2half(w);
        lsum[r][h] += w;
      }
      __syncthreads();
      if (jt != 0) {
        const std::uint32_t d0 = wave * 16U;
        union {
          inkling2_dattn_v6_v16h f;
          __half hv[16];
        } vf;
        const __half* vrow = &v_lds[(d0 + sub) * 24U + off];
#pragma unroll
        for (std::uint32_t k = 0; k < 16U; ++k) {
          vf.hv[k] = k < jt ? vrow[k] : __float2half(0.0F);
        }
        const inkling2_dattn_v6_v16h p_frag =
            Inkling2DattnV6LoadFrag(&p_lds[sub][0]);
        o_acc[r] = Inkling2DattnV6Wmma(p_frag, vf.f, o_acc[r]);
      }
      __syncthreads();
    }
  }

  // Per-row, per-head sums over the owners in ascending t (the others hold
  // +0, which leaves the sum unchanged).
  if (tid < 48U) {
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      for (std::uint32_t h = 0; h < group; ++h) {
        s_red[r][h][tid] = lsum[r][h];
      }
    }
  }
  __syncthreads();
  if (tid < kR * group) {
    const std::uint32_t r = tid / group;
    const std::uint32_t h = tid % group;
    float l = 0.0F;
    for (std::uint32_t t = 0; t < 48U; ++t) {
      l += s_red[r][h][t];
    }
    s_l[r][h] = l;
  }
  __syncthreads();

  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  if (tid < kR * group) {
    const std::uint32_t r = tid / group;
    const std::uint32_t h = tid % group;
    const std::uint32_t head = kv_head * group + h;
    float* prow = partials + static_cast<std::size_t>(r) * partials_row_stride +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[0] = s_m[r][h];
    prow[1] = s_l[r][h];
  }
  const std::uint32_t d = wave * 16U + sub;
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t i = 0; i < 8U; ++i) {
      const std::uint32_t hr = 2U * i + half_id;
      if (hr < group) {
        const std::uint32_t head = kv_head * group + hr;
        float* prow = partials +
                      static_cast<std::size_t>(r) * partials_row_stride +
                      (static_cast<std::size_t>(head) * n_splits + split) *
                          row_elems;
        prow[2 + d] = o_acc[r][i];
      }
    }
  }
}

// Wave-per-row variant of the shared-rows kernel (selected by
// SUPERROC_INK_DATTN_V6_WAVROW=1, default off). The default form runs the
// rows serially per tile: kR WMMA + score + weight passes between barriers,
// ~25 barriers per tile, and the per-row score loop uses 48 of 256 threads.
// Here each 32-lane wave owns ONE row for all eight 16-dim slices: the row's
// Q fragments live in registers, so per tile every wave runs its own row's
// eight WMMA slices, score stores and weights in parallel, with five
// barriers per tile. The s_frag / p_lds / s_red shared round-trips of the
// default form disappear (per-row P slices and lane shuffles instead).
// Bit contract: per (row, slice) the WMMA operands are the default form's,
// each slice's C starts at zero and the d-ascending score adds match the
// default form's wave-ascending s_frag reduce, so scores, m (an
// order-free max) and the per-(row, slice) P x V accumulation chains are
// bit-identical to the default kernel. Only l's partial grouping changes
// (same w multiset summed per fixed (h, jj) then across the 16 jj lanes
// ascending, instead of the 48-slot thread reduce), a rounding-level move
// carried into out by the combine.
template <int kR, bool kI8>
__global__ void __launch_bounds__(kV4Threads)
    Inkling2DecodeAttentionV6SharedRowsKernelWr(
        const float* q, std::uint32_t q_stride, const __half* k_base,
        const __half* v_base, const std::int8_t* k8, const std::int8_t* v8,
        const float* k8_scales, const float* v8_scales, const float* table,
        std::uint32_t table_stride,
        float* scores, std::uint32_t scores_stride,
        std::uint32_t scores_row_stride, float* partials,
        std::uint32_t partials_row_stride, std::uint32_t heads,
        std::uint32_t group, std::uint32_t head_dim, std::uint32_t plane_rows,
        std::uint32_t pos0, std::uint32_t extent, std::uint32_t n_splits) {
  static_assert(kR >= 2 && kR <= 8, "one wave per row");
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6ScoreScale = 1.4142135623730951F;
  constexpr std::uint32_t kKeys = 16U + kR - 1U;

  std::uint32_t c0[kR], nc[kR], base[kR];
  std::uint32_t nc_max = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const std::uint32_t pos_r = pos0 + static_cast<std::uint32_t>(r);
    const std::uint32_t n_r = pos_r + 1U < plane_rows ? pos_r + 1U : plane_rows;
    c0[r] = (split * n_r) / n_splits;
    nc[r] = ((split + 1) * n_r) / n_splits - c0[r];
    base[r] = pos_r - c0[r];
    nc_max = nc[r] > nc_max ? nc[r] : nc_max;
  }

  __shared__ __half s_qh[16][128];
  __shared__ __half k_lds[kKeys * 136U];
  __shared__ __half v_lds[128 * 24];
  __shared__ __half p_wr[kR][16][24];
  __shared__ float s_lred[kR][3][16];
  __shared__ float s_mred[kR][3];

  // This wave's row: all eight 16-dim Q fragments in registers, staged row
  // by row through the one-row kernel's Q tile (live rows scaled by the
  // f16-exact 2^-4, dead rows zero — the default form's staging).
  inkling2_dattn_v6_v16h q_fr[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    q_fr[d] = inkling2_dattn_v6_v16h{};
  }
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
      const std::uint32_t hr = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float v = 0.0F;
      if (hr < group) {
        v = q[static_cast<std::size_t>(r) * q_stride +
              (static_cast<std::size_t>(kv_head * group + hr)) * head_dim +
              d] *
            0.0625F;
      }
      s_qh[hr][d] = __float2half(v);
    }
    __syncthreads();
    if (wave == r) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        q_fr[d] = Inkling2DattnV6LoadFrag(&s_qh[sub][d * 16U]);
      }
    }
    __syncthreads();
  }
  // Dead head rows of this wave's P slice stay zero for the whole split
  // (live rows are rewritten per tile before the P x V WMMA reads them).
  if (wave < kR) {
    for (std::uint32_t i = lane; i < (16U - group) * 16U; i += 32U) {
      p_wr[wave][group + i / 16U][i % 16U] = __float2half(0.0F);
    }
  }

  auto tile_jt = [&](int r, std::uint32_t t0) -> std::uint32_t {
    return t0 >= nc[r] ? 0U : (t0 + 16U < nc[r] ? 16U : nc[r] - t0);
  };
  auto tile_hi = [&](std::uint32_t t0) -> std::uint32_t {
    std::uint32_t hi = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (t0 < nc[r] && base[r] - t0 > hi) {
        hi = base[r] - t0;
      }
    }
    return hi;
  };
  auto tile_keys = [&](std::uint32_t t0, std::uint32_t hi) -> std::uint32_t {
    std::uint32_t nu = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      if (jt != 0) {
        const std::uint32_t last = hi - (base[r] - t0) + jt;
        nu = last > nu ? last : nu;
      }
    }
    return nu;
  };
  const std::uint32_t k_vec_row = head_dim / 8U;
  const std::uint32_t n_tiles = (nc_max + 15U) / 16U;

  // Lane L owns the score pairs (h = 2i + L/16, jj = L%16), i = 0..7 — the
  // WMMA C-fragment positions; the running max and sum below cover only
  // the live ones (h < group, jj < jt).
  float m_run[8];
  float l_run[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m_run[i] = kV2NegInf;
    l_run[i] = 0.0F;
  }

  // Phase A: per tile, the union K rows once (all threads), then each
  // wave scores its own row over all eight dim slices from registers.
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t hi = tile_hi(t0);
    const std::uint32_t nu = tile_keys(t0, hi);
    for (std::uint32_t i = tid; i < nu * k_vec_row; i += kV4Threads) {
      const std::uint32_t u = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const std::size_t prow = kv_head_base + (hi - u);
      if (kI8) {
        const std::int8_t* src = k8 + prow * head_dim + 8U * vi;
        const float s = k8_scales[prow];
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] =
              __float2half(static_cast<float>(src[w]) * s);
        }
      } else {
        const float4 k4 =
            reinterpret_cast<const float4*>(k_base + prow * head_dim)[vi];
        const __half* kh = reinterpret_cast<const __half*>(&k4);
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] = kh[w];
        }
      }
    }
    __syncthreads();
    if (wave < kR) {
      const std::uint32_t jt = tile_jt(static_cast<int>(wave), t0);
      if (jt != 0U) {
        const std::uint32_t off = hi - (base[wave] - t0);
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sc[i] = 0.0F;
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const inkling2_dattn_v6_v16h k_frag =
              Inkling2DattnV6LoadFrag(&k_lds[(sub + off) * 136U + d * 16U]);
          const inkling2_dattn_v6_v8f part =
              Inkling2DattnV6Wmma(q_fr[d], k_frag, inkling2_dattn_v6_v8f{});
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            sc[i] += part[i];
          }
        }
        const float* trow =
            table + static_cast<std::size_t>(wave) * table_stride;
        float* srow =
            scores + static_cast<std::size_t>(wave) * scores_row_stride;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const std::uint32_t h =
              2U * static_cast<std::uint32_t>(i) + half_id;
          if (h < group && sub < jt) {
            const std::uint32_t head = kv_head * group + h;
            const std::uint32_t cell = c0[wave] + t0 + sub;
            const std::uint32_t bucket = cell < extent ? cell : extent;
            const float score =
                sc[i] * kV6ScoreScale + trow[bucket * heads + head];
            srow[static_cast<std::size_t>(head) * scores_stride + cell] =
                score;
            m_run[i] = score > m_run[i] ? score : m_run[i];
          }
        }
      }
    }
    __syncthreads();
  }

  // Per-row maxima: reduce the 16 lanes that own head h's keys (xor masks
  // below 16 keep the two half-wave head groups apart; max is order-free).
  if (wave < kR) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float m = m_run[i];
      m = fmaxf(m, __shfl_xor(m, 1U, 32U));
      m = fmaxf(m, __shfl_xor(m, 2U, 32U));
      m = fmaxf(m, __shfl_xor(m, 4U, 32U));
      m = fmaxf(m, __shfl_xor(m, 8U, 32U));
      m_run[i] = m;
    }
  }

  // Phase B: per tile, the union V keys transposed once (all threads, keys
  // past the union zero), then each wave writes its row's weights into its
  // own P slice and runs its row's eight P x V slices.
  inkling2_dattn_v6_v8f o_acc[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    o_acc[d] = inkling2_dattn_v6_v8f{};
  }
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t hi = tile_hi(t0);
    const std::uint32_t nu = tile_keys(t0, hi);
    for (std::uint32_t i = tid; i < 24U * 16U; i += kV4Threads) {
      const std::uint32_t u = i / 16U;
      const std::uint32_t slice = (i % 16U) * 8U;
      uint4 v = make_uint4(0U, 0U, 0U, 0U);
      if (u < nu) {
        const std::size_t prow = kv_head_base + (hi - u);
        if (kI8) {
          const std::int8_t* src = v8 + prow * head_dim + slice;
          const float s = v8_scales[prow];
          __half* vh8 = reinterpret_cast<__half*>(&v);
          for (std::uint32_t w = 0; w < 8U; ++w) {
            vh8[w] = __float2half(static_cast<float>(src[w]) * s);
          }
        } else {
          v = reinterpret_cast<const uint4*>(v_base + prow * head_dim +
                                             slice)[0];
        }
      }
      const __half* vh = reinterpret_cast<const __half*>(&v);
      for (std::uint32_t w = 0; w < 8U; ++w) {
        v_lds[(slice + w) * 24U + u] = vh[w];
      }
    }
    __syncthreads();
    if (wave < kR) {
      const std::uint32_t jt = tile_jt(static_cast<int>(wave), t0);
      const std::uint32_t off = hi - (base[wave] - t0);
      for (std::uint32_t qq = lane; qq < group * 16U; qq += 32U) {
        const std::uint32_t h = qq / 16U;
        const std::uint32_t jj = qq % 16U;
        if (jj >= jt) {
          p_wr[wave][h][jj] = __float2half(0.0F);
        }
      }
      float* srow =
          scores + static_cast<std::size_t>(wave) * scores_row_stride;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t h =
            2U * static_cast<std::uint32_t>(i) + half_id;
        if (h < group && sub < jt) {
          const std::uint32_t head = kv_head * group + h;
          const std::uint32_t cell = c0[wave] + t0 + sub;
          const float w = expf(
              srow[static_cast<std::size_t>(head) * scores_stride + cell] -
              m_run[i]);
          p_wr[wave][h][sub] = __float2half(w);
          l_run[i] += w;
        }
      }
    }
    __syncthreads();
    if (wave < kR) {
      const std::uint32_t jt = tile_jt(static_cast<int>(wave), t0);
      if (jt != 0U) {
        const std::uint32_t off = hi - (base[wave] - t0);
        const inkling2_dattn_v6_v16h p_frag =
            Inkling2DattnV6LoadFrag(&p_wr[wave][sub][0]);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          union {
            inkling2_dattn_v6_v16h f;
            __half hv[16];
          } vf;
          const __half* vrow = &v_lds[(static_cast<std::uint32_t>(d) * 16U +
                                       sub) * 24U + off];
#pragma unroll
          for (std::uint32_t k = 0; k < 16U; ++k) {
            vf.hv[k] = k < jt ? vrow[k] : __float2half(0.0F);
          }
          o_acc[d] = Inkling2DattnV6Wmma(p_frag, vf.f, o_acc[d]);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: per-row head maxima and lane-partial sums to shared; one
  // thread per (row, head) sums the 16 jj lanes ascending, exactly the
  // default form's partial order up to the grouping change above.
  if (wave < kR) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t h =
          2U * static_cast<std::uint32_t>(i) + half_id;
      if (h < group) {
        s_lred[wave][h][sub] = l_run[i];
        if (sub == 0U) {
          s_mred[wave][h] = m_run[i];
        }
      }
    }
  }
  __syncthreads();
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  if (tid < static_cast<std::uint32_t>(kR) * group) {
    const std::uint32_t r = tid / group;
    const std::uint32_t h = tid % group;
    float l = 0.0F;
    for (std::uint32_t jj = 0; jj < 16U; ++jj) {
      l += s_lred[r][h][jj];
    }
    const std::uint32_t head = kv_head * group + h;
    float* prow = partials + static_cast<std::size_t>(r) * partials_row_stride +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[0] = s_mred[r][h];
    prow[1] = l;
  }
  if (wave < kR) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t hr =
            2U * static_cast<std::uint32_t>(i) + half_id;
        if (hr < group) {
          const std::uint32_t head = kv_head * group + hr;
          float* prow =
              partials +
              static_cast<std::size_t>(wave) * partials_row_stride +
              (static_cast<std::size_t>(head) * n_splits + split) *
                  row_elems;
          prow[2 + static_cast<std::uint32_t>(d) * 16U + sub] = o_acc[d][i];
        }
      }
    }
  }
}


// Fused-phase variant of the wave-per-row kernel (SUPERROC_INK_DATTN_V6_WAVROW=1
// plus SUPERROC_INK_DATTN_V6_FUSED=1, both default off). The Wr form above
// writes every raw score to the global scores plane in Phase A and reads it
// back in a second per-tile pass in Phase B, after a global max reduction:
// ~350 MB of scores round-trip per 8-row step at 29K cells, five barriers per
// tile, two passes over the staged tiles. This variant runs ONE pass: per
// tile it stages the union K rows and the transposed union V tile together,
// then each wave scores its row, folds the tile into the running softmax
// state ONLINE (per-(row, head) tile max over the same xor masks, l and o
// rescaled by exp(old_max - new_max)) and runs the same tile's P x V slices.
// Raw scores never leave the kernel; three barriers per tile. Contract vs
// the default kernel: m stays exact (order-free max of the same scores);
// l and o carry the online rescale rounding, so out is not bit-identical -
// the gates are the tolerance mode of inkling2_verify_shared_test
// (SUPERROC_INK_TEST_ATOL for out, SUPERROC_INK_TEST_POATOL for the
// partials' o slots) and greedy texts.
template <int kR, bool kI8>
__global__ void __launch_bounds__(kV4Threads)
    Inkling2DecodeAttentionV6SharedRowsKernelWrF(
        const float* q, std::uint32_t q_stride, const __half* k_base,
        const __half* v_base, const std::int8_t* k8, const std::int8_t* v8,
        const float* k8_scales, const float* v8_scales, const float* table,
        std::uint32_t table_stride, float* /*scores*/,
        std::uint32_t /*scores_stride*/, std::uint32_t /*scores_row_stride*/,
        float* partials, std::uint32_t partials_row_stride,
        std::uint32_t heads, std::uint32_t group, std::uint32_t head_dim,
        std::uint32_t plane_rows, std::uint32_t pos0, std::uint32_t extent,
        std::uint32_t n_splits) {
  static_assert(kR >= 2 && kR <= 8, "one wave per row");
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6ScoreScale = 1.4142135623730951F;
  constexpr std::uint32_t kKeys = 16U + kR - 1U;

  std::uint32_t c0[kR], nc[kR], base[kR];
  std::uint32_t nc_max = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const std::uint32_t pos_r = pos0 + static_cast<std::uint32_t>(r);
    const std::uint32_t n_r = pos_r + 1U < plane_rows ? pos_r + 1U : plane_rows;
    c0[r] = (split * n_r) / n_splits;
    nc[r] = ((split + 1) * n_r) / n_splits - c0[r];
    base[r] = pos_r - c0[r];
    nc_max = nc[r] > nc_max ? nc[r] : nc_max;
  }

  __shared__ __half s_qh[16][128];
  __shared__ __half k_lds[kKeys * 136U];
  __shared__ __half v_lds[128 * 24];
  __shared__ __half p_wr[kR][16][24];
  __shared__ float s_lred[kR][3][16];
  __shared__ float s_mred[kR][3];

  inkling2_dattn_v6_v16h q_fr[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    q_fr[d] = inkling2_dattn_v6_v16h{};
  }
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
      const std::uint32_t hr = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float v = 0.0F;
      if (hr < group) {
        v = q[static_cast<std::size_t>(r) * q_stride +
              (static_cast<std::size_t>(kv_head * group + hr)) * head_dim +
              d] *
            0.0625F;
      }
      s_qh[hr][d] = __float2half(v);
    }
    __syncthreads();
    if (wave == r) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        q_fr[d] = Inkling2DattnV6LoadFrag(&s_qh[sub][d * 16U]);
      }
    }
    __syncthreads();
  }
  if (wave < kR) {
    for (std::uint32_t i = lane; i < (16U - group) * 16U; i += 32U) {
      p_wr[wave][group + i / 16U][i % 16U] = __float2half(0.0F);
    }
  }

  auto tile_jt = [&](int r, std::uint32_t t0) -> std::uint32_t {
    return t0 >= nc[r] ? 0U : (t0 + 16U < nc[r] ? 16U : nc[r] - t0);
  };
  auto tile_hi = [&](std::uint32_t t0) -> std::uint32_t {
    std::uint32_t hi = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (t0 < nc[r] && base[r] - t0 > hi) {
        hi = base[r] - t0;
      }
    }
    return hi;
  };
  auto tile_keys = [&](std::uint32_t t0, std::uint32_t hi) -> std::uint32_t {
    std::uint32_t nu = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      if (jt != 0) {
        const std::uint32_t last = hi - (base[r] - t0) + jt;
        nu = last > nu ? last : nu;
      }
    }
    return nu;
  };
  const std::uint32_t k_vec_row = head_dim / 8U;
  const std::uint32_t n_tiles = (nc_max + 15U) / 16U;

  float m_run[8];
  float l_run[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m_run[i] = kV2NegInf;
    l_run[i] = 0.0F;
  }
  inkling2_dattn_v6_v8f o_acc[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    o_acc[d] = inkling2_dattn_v6_v8f{};
  }

  // One pass over the tiles: K and V staged together, then per wave the
  // online softmax update (tile max, rescale, weights) and the same tile's
  // P x V slices. Empty tiles (jt == 0) leave the running state untouched.
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t hi = tile_hi(t0);
    const std::uint32_t nu = tile_keys(t0, hi);
    for (std::uint32_t i = tid; i < nu * k_vec_row; i += kV4Threads) {
      const std::uint32_t u = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const std::size_t prow = kv_head_base + (hi - u);
      if (kI8) {
        const std::int8_t* src = k8 + prow * head_dim + 8U * vi;
        const float s = k8_scales[prow];
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] =
              __float2half(static_cast<float>(src[w]) * s);
        }
      } else {
        const float4 k4 =
            reinterpret_cast<const float4*>(k_base + prow * head_dim)[vi];
        const __half* kh = reinterpret_cast<const __half*>(&k4);
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] = kh[w];
        }
      }
    }
    for (std::uint32_t i = tid; i < 24U * 16U; i += kV4Threads) {
      const std::uint32_t u = i / 16U;
      const std::uint32_t slice = (i % 16U) * 8U;
      uint4 v = make_uint4(0U, 0U, 0U, 0U);
      if (u < nu) {
        const std::size_t prow = kv_head_base + (hi - u);
        if (kI8) {
          const std::int8_t* src = v8 + prow * head_dim + slice;
          const float s = v8_scales[prow];
          __half* vh8 = reinterpret_cast<__half*>(&v);
          for (std::uint32_t w = 0; w < 8U; ++w) {
            vh8[w] = __float2half(static_cast<float>(src[w]) * s);
          }
        } else {
          v = reinterpret_cast<const uint4*>(v_base + prow * head_dim +
                                             slice)[0];
        }
      }
      const __half* vh = reinterpret_cast<const __half*>(&v);
      for (std::uint32_t w = 0; w < 8U; ++w) {
        v_lds[(slice + w) * 24U + u] = vh[w];
      }
    }
    __syncthreads();
    if (wave < kR) {
      const std::uint32_t jt = tile_jt(static_cast<int>(wave), t0);
      if (jt != 0U) {
        const std::uint32_t off = hi - (base[wave] - t0);
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sc[i] = 0.0F;
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const inkling2_dattn_v6_v16h k_frag =
              Inkling2DattnV6LoadFrag(&k_lds[(sub + off) * 136U + d * 16U]);
          const inkling2_dattn_v6_v8f part =
              Inkling2DattnV6Wmma(q_fr[d], k_frag, inkling2_dattn_v6_v8f{});
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            sc[i] += part[i];
          }
        }
        const float* trow =
            table + static_cast<std::size_t>(wave) * table_stride;
        float score[8];
        float m_t[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          score[i] = 0.0F;
          m_t[i] = kV2NegInf;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const std::uint32_t h =
              2U * static_cast<std::uint32_t>(i) + half_id;
          if (h < group && sub < jt) {
            const std::uint32_t head = kv_head * group + h;
            const std::uint32_t cell = c0[wave] + t0 + sub;
            const std::uint32_t bucket = cell < extent ? cell : extent;
            score[i] = sc[i] * kV6ScoreScale + trow[bucket * heads + head];
            m_t[i] = score[i] > m_t[i] ? score[i] : m_t[i];
          }
        }
        // Per-(row, head) tile max across the 16 jj lanes (xor masks below
        // 16 keep the two half-wave head groups apart; max is order-free),
        // then the online rescale factors. Dead heads keep corr = 1 so the
        // accumulators below never see exp(-inf - -inf) = NaN.
        float corr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const std::uint32_t h =
              2U * static_cast<std::uint32_t>(i) + half_id;
          if (h < group) {
            float m = m_t[i];
            m = fmaxf(m, __shfl_xor(m, 1U, 32U));
            m = fmaxf(m, __shfl_xor(m, 2U, 32U));
            m = fmaxf(m, __shfl_xor(m, 4U, 32U));
            m = fmaxf(m, __shfl_xor(m, 8U, 32U));
            const float next = m > m_run[i] ? m : m_run[i];
            corr[i] = expf(m_run[i] - next);
            m_run[i] = next;
          } else {
            corr[i] = 1.0F;
          }
        }
        for (std::uint32_t qq = lane; qq < group * 16U; qq += 32U) {
          const std::uint32_t h = qq / 16U;
          const std::uint32_t jj = qq % 16U;
          if (jj >= jt) {
            p_wr[wave][h][jj] = __float2half(0.0F);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const std::uint32_t h =
              2U * static_cast<std::uint32_t>(i) + half_id;
          if (h < group) {
            if (sub < jt) {
              const float w = expf(score[i] - m_run[i]);
              p_wr[wave][h][sub] = __float2half(w);
              l_run[i] = l_run[i] * corr[i] + w;
            } else {
              l_run[i] = l_run[i] * corr[i];
            }
          }
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o_acc[d][i] = o_acc[d][i] * corr[i];
          }
        }
      }
    }
    __syncthreads();
    if (wave < kR) {
      const std::uint32_t jt = tile_jt(static_cast<int>(wave), t0);
      if (jt != 0U) {
        const std::uint32_t off = hi - (base[wave] - t0);
        const inkling2_dattn_v6_v16h p_frag =
            Inkling2DattnV6LoadFrag(&p_wr[wave][sub][0]);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          union {
            inkling2_dattn_v6_v16h f;
            __half hv[16];
          } vf;
          const __half* vrow = &v_lds[(static_cast<std::uint32_t>(d) * 16U +
                                       sub) * 24U + off];
#pragma unroll
          for (std::uint32_t k = 0; k < 16U; ++k) {
            vf.hv[k] = k < jt ? vrow[k] : __float2half(0.0F);
          }
          o_acc[d] = Inkling2DattnV6Wmma(p_frag, vf.f, o_acc[d]);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: the Wr form's (m exact from the online max, l summed across
  // the 16 jj lanes ascending, o per (row, dim slice)).
  if (wave < kR) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t h =
          2U * static_cast<std::uint32_t>(i) + half_id;
      if (h < group) {
        s_lred[wave][h][sub] = l_run[i];
        if (sub == 0U) {
          s_mred[wave][h] = m_run[i];
        }
      }
    }
  }
  __syncthreads();
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  if (tid < static_cast<std::uint32_t>(kR) * group) {
    const std::uint32_t r = tid / group;
    const std::uint32_t h = tid % group;
    float l = 0.0F;
    for (std::uint32_t jj = 0; jj < 16U; ++jj) {
      l += s_lred[r][h][jj];
    }
    const std::uint32_t head = kv_head * group + h;
    float* prow = partials + static_cast<std::size_t>(r) * partials_row_stride +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[0] = s_mred[r][h];
    prow[1] = l;
  }
  if (wave < kR) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t hr =
            2U * static_cast<std::uint32_t>(i) + half_id;
        if (hr < group) {
          const std::uint32_t head = kv_head * group + hr;
          float* prow =
              partials +
              static_cast<std::size_t>(wave) * partials_row_stride +
              (static_cast<std::size_t>(head) * n_splits + split) *
                  row_elems;
          prow[2 + static_cast<std::uint32_t>(d) * 16U + sub] = o_acc[d][i];
        }
      }
    }
  }
}

// M-pack variant of the shared-rows kernel (SUPERROC_INK_DATTN_V6_MPACK=1,
// default off; rows >= the SUPERROC_INK_DATTN_V6_MPACK_MIN floor, default 5
// like the wave-per-row form). The default and
// wave-per-row forms put one row's 16 head slots in the WMMA M dimension, so
// every 16x16x16 issue carries only `group` (3) live M rows and the block
// issues kR x 8 score + kR x 8 P x V instructions per tile. This form packs
// the (row, head) PAIRS of all rows into M - npairs = kR x group pairs,
// h-major (pair = h * kR + r), in ceil(npairs / 16) packs of 16 M slots (24
// of 32 live at 8 rows x group 3) - and walks the staged key union in two
// 16-key windows, because the rows' cell windows sit at different offsets
// inside the union (spread <= kR - 1, so the union spans at most
// 16 + kR - 1 <= 23 staged keys). Per tile, each of the first 2 * npacks
// waves owns one (window, pack): the pack's pair tile is the WMMA A side
// for all eight dim slices, so one score issue covers up to 16 pairs x 16
// keys and one P x V issue up to 16 pairs x 16 dims - half the MFMA issues
// of the wave-per-row form at 8 rows.
// Window masking: row r's cells are staged keys [off, off + jt), which can
// cross the window boundary; every (pair, staged key) outside its row's
// window is masked (no score store, zero weight) - the per-row masking of
// the older forms moved to pair granularity. Staged keys past the union
// stay zero in the V tile (a live pair's zero weight must meet a zero
// value); keys inside the union but outside a pair's window meet that
// pair's zero weight with a live value, which is the one place this form
// knowingly leaves the wave-per-row bit contract (see below).
// Bit contract vs the wave-per-row form: per (pair, staged key) the WMMA
// operands hold the same values, the eight dim slices sum in registers in
// the same ascending order and the table bias applies the same way, so
// every stored score is bit-identical and m (an order-free max) is
// bit-identical. l's partial grouping moves (per (window, key column)
// across tiles instead of per (head, key) across tiles) and o's per-tile
// key contraction splits at the window boundary, so l and o move at
// rounding level; the gates are the tolerance mode of
// inkling2_verify_shared_test (ATOL / POATOL; m stays byte-identical) and
// greedy texts.
template <int kR, bool kI8>
__global__ void __launch_bounds__(kV4Threads)
    Inkling2DecodeAttentionV6SharedRowsKernelWm(
        const float* q, std::uint32_t q_stride, const __half* k_base,
        const __half* v_base, const std::int8_t* k8, const std::int8_t* v8,
        const float* k8_scales, const float* v8_scales, const float* table,
        std::uint32_t table_stride,
        float* scores, std::uint32_t scores_stride,
        std::uint32_t scores_row_stride, float* partials,
        std::uint32_t partials_row_stride, std::uint32_t heads,
        std::uint32_t group, std::uint32_t head_dim, std::uint32_t plane_rows,
        std::uint32_t pos0, std::uint32_t extent, std::uint32_t n_splits) {
  static_assert(kR >= 2 && kR <= 8, "pairs tile");
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t kv_head = blockIdx.y;
  const std::size_t kv_head_base =
      static_cast<std::size_t>(kv_head) * plane_rows;
  constexpr float kV6ScoreScale = 1.4142135623730951F;

  // Pair tile: npairs = kR x group (row, head) pairs, pair = h * kR + r;
  // pack p holds pairs 16p..16p+15 as the WMMA A rows (the launcher caps
  // group at 3, so npairs <= 24 and npacks <= 2).
  const std::uint32_t npairs = static_cast<std::uint32_t>(kR) * group;
  const std::uint32_t npacks = (npairs + 15U) / 16U;

  std::uint32_t c0[kR], nc[kR], base[kR];
  std::uint32_t nc_max = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const std::uint32_t pos_r = pos0 + static_cast<std::uint32_t>(r);
    const std::uint32_t n_r = pos_r + 1U < plane_rows ? pos_r + 1U : plane_rows;
    c0[r] = (split * n_r) / n_splits;
    nc[r] = ((split + 1) * n_r) / n_splits - c0[r];
    base[r] = pos_r - c0[r];
    nc_max = nc[r] > nc_max ? nc[r] : nc_max;
  }

  // k_lds holds 32 staged rows because window 1's fragment loads read rows
  // 16..31 (rows past the union are stale; their key columns are always
  // masked, so their scores are never stored); v_lds holds 32 key columns
  // for the same reason, but every column past the union is re-zeroed each
  // tile - a live pair's zero weight meets a zero value there, never a
  // stale one (a stale inf would turn the zero product into a NaN that
  // poisons the pair's o).
  __shared__ __half s_qh[16][128];
  __shared__ __half k_lds[32 * 136U];
  __shared__ __half v_lds[128 * 32];
  __shared__ __half p_pack[2][2][16][16];
  __shared__ float s_mwin[2][24];
  __shared__ float s_lred[4][256];

  // Combo wave w < 2 * npacks owns window (w & 1) x pack (w >> 1) and holds
  // its pack's eight Q slices in registers, staged pack by pack through
  // the one-row kernel's Q tile (live pairs scaled by the f16-exact 2^-4,
  // dead pair rows zero - the older forms' staging).
  inkling2_dattn_v6_v16h q_fr[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    q_fr[d] = inkling2_dattn_v6_v16h{};
  }
  for (std::uint32_t p = 0; p < npacks; ++p) {
    for (std::uint32_t i = tid; i < 16U * head_dim; i += kV4Threads) {
      const std::uint32_t mr = i / head_dim;
      const std::uint32_t d = i % head_dim;
      float v = 0.0F;
      const std::uint32_t pair = p * 16U + mr;
      if (pair < npairs) {
        const std::uint32_t h = pair / kR;
        const std::uint32_t r = pair % kR;
        v = q[static_cast<std::size_t>(r) * q_stride +
              (static_cast<std::size_t>(kv_head * group + h)) * head_dim +
              d] *
            0.0625F;
      }
      s_qh[mr][d] = __float2half(v);
    }
    __syncthreads();
    if (wave >= 2U * p && wave < 2U * p + 2U) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        q_fr[d] = Inkling2DattnV6LoadFrag(&s_qh[sub][d * 16U]);
      }
    }
    __syncthreads();
  }

  auto tile_jt = [&](int r, std::uint32_t t0) -> std::uint32_t {
    return t0 >= nc[r] ? 0U : (t0 + 16U < nc[r] ? 16U : nc[r] - t0);
  };
  auto tile_hi = [&](std::uint32_t t0) -> std::uint32_t {
    std::uint32_t hi = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (t0 < nc[r] && base[r] - t0 > hi) {
        hi = base[r] - t0;
      }
    }
    return hi;
  };
  auto tile_keys = [&](std::uint32_t t0, std::uint32_t hi) -> std::uint32_t {
    std::uint32_t nu = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const std::uint32_t jt = tile_jt(r, t0);
      if (jt != 0) {
        const std::uint32_t last = hi - (base[r] - t0) + jt;
        nu = last > nu ? last : nu;
      }
    }
    return nu;
  };
  const std::uint32_t k_vec_row = head_dim / 8U;
  const std::uint32_t n_tiles = (nc_max + 15U) / 16U;

  const std::uint32_t win = wave & 1U;
  const std::uint32_t pack = wave >> 1U;
  float m_run[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m_run[i] = kV2NegInf;
  }

  // Phase A: per tile, the union K rows once (all threads), then each combo
  // wave scores its pack's pairs against its 16-key window over all eight
  // dim slices from registers; the slice partials sum in the same ascending
  // order as the wave-per-row form, so the stored scores are its bits.
  // Window 1 is skipped while the union fits one window.
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t hi = tile_hi(t0);
    const std::uint32_t nu = tile_keys(t0, hi);
    for (std::uint32_t i = tid; i < nu * k_vec_row; i += kV4Threads) {
      const std::uint32_t u = i / k_vec_row;
      const std::uint32_t vi = i % k_vec_row;
      const std::size_t prow = kv_head_base + (hi - u);
      if (kI8) {
        const std::int8_t* src = k8 + prow * head_dim + 8U * vi;
        const float s = k8_scales[prow];
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] =
              __float2half(static_cast<float>(src[w]) * s);
        }
      } else {
        const float4 k4 =
            reinterpret_cast<const float4*>(k_base + prow * head_dim)[vi];
        const __half* kh = reinterpret_cast<const __half*>(&k4);
        for (std::uint32_t w = 0; w < 8U; ++w) {
          k_lds[u * 136U + 8U * vi + w] = kh[w];
        }
      }
    }
    __syncthreads();
    if (wave < 2U * npacks && (win == 0U || nu > 16U)) {
      const std::uint32_t w0 = win * 16U;
      float sc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sc[i] = 0.0F;
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const inkling2_dattn_v6_v16h k_frag =
            Inkling2DattnV6LoadFrag(&k_lds[(w0 + sub) * 136U + d * 16U]);
        const inkling2_dattn_v6_v8f part = Inkling2DattnV6Wmma(
            q_fr[d], k_frag, inkling2_dattn_v6_v8f{});
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sc[i] += part[i];
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t pair =
            pack * 16U + 2U * static_cast<std::uint32_t>(i) + half_id;
        if (pair < npairs) {
          const std::uint32_t h = pair / kR;
          const std::uint32_t r = pair % kR;
          const std::uint32_t jt = tile_jt(static_cast<int>(r), t0);
          const std::uint32_t off = hi - (base[r] - t0);
          const std::uint32_t u = w0 + sub;
          if (jt != 0U && u >= off && u - off < jt) {
            const std::uint32_t head = kv_head * group + h;
            const std::uint32_t cell = c0[r] + t0 + (u - off);
            const std::uint32_t bucket = cell < extent ? cell : extent;
            const float* trow =
                table + static_cast<std::size_t>(r) * table_stride;
            float* srow =
                scores + static_cast<std::size_t>(r) * scores_row_stride;
            const float score =
                sc[i] * kV6ScoreScale + trow[bucket * heads + head];
            srow[static_cast<std::size_t>(head) * scores_stride + cell] =
                score;
            m_run[i] = score > m_run[i] ? score : m_run[i];
          }
        }
      }
    }
    __syncthreads();
  }

  // Per (window, pair) maxima: each pair's 16 key lanes reduce with the xor
  // masks below 16 (the two half-wave pair groups stay apart, as in the
  // wave-per-row form), then lane 0 of each pair row writes the window
  // partial; the pair max is the order-free max of the two window partials.
  if (wave < 2U * npacks) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float m = m_run[i];
      m = fmaxf(m, __shfl_xor(m, 1U, 32U));
      m = fmaxf(m, __shfl_xor(m, 2U, 32U));
      m = fmaxf(m, __shfl_xor(m, 4U, 32U));
      m = fmaxf(m, __shfl_xor(m, 8U, 32U));
      m_run[i] = m;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t pair =
          pack * 16U + 2U * static_cast<std::uint32_t>(i) + half_id;
      if (pair < npairs && sub == 0U) {
        s_mwin[win][pair] = m_run[i];
      }
    }
  }
  __syncthreads();

  // Phase B: per tile, stage the union V keys transposed once (columns past
  // the union zero - see the shared declaration note), write every pack's
  // weights for both windows (thread t owns pair row t/16, key column t%16
  // of each combo; out-of-window slots get zero), then all eight waves run
  // the P x V slices for their own 16-dim tile, windows ascending so the
  // per-pair o accumulation order stays fixed.
  float l_acc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    l_acc[c] = 0.0F;
  }
  inkling2_dattn_v6_v8f o_acc[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    o_acc[p] = inkling2_dattn_v6_v8f{};
  }
  const std::uint32_t slot_m = tid / 16U;
  const std::uint32_t slot_k = tid % 16U;
  for (std::uint32_t tt = 0; tt < n_tiles; ++tt) {
    const std::uint32_t t0 = tt * 16U;
    const std::uint32_t hi = tile_hi(t0);
    const std::uint32_t nu = tile_keys(t0, hi);
    for (std::uint32_t i = tid; i < 32U * 16U; i += kV4Threads) {
      const std::uint32_t u = i / 16U;
      const std::uint32_t slice = (i % 16U) * 8U;
      uint4 v = make_uint4(0U, 0U, 0U, 0U);
      if (u < nu) {
        const std::size_t prow = kv_head_base + (hi - u);
        if (kI8) {
          const std::int8_t* src = v8 + prow * head_dim + slice;
          const float s = v8_scales[prow];
          __half* vh8 = reinterpret_cast<__half*>(&v);
          for (std::uint32_t w = 0; w < 8U; ++w) {
            vh8[w] = __float2half(static_cast<float>(src[w]) * s);
          }
        } else {
          v = reinterpret_cast<const uint4*>(v_base + prow * head_dim +
                                             slice)[0];
        }
      }
      const __half* vh = reinterpret_cast<const __half*>(&v);
      for (std::uint32_t w = 0; w < 8U; ++w) {
        v_lds[(slice + w) * 32U + u] = vh[w];
      }
    }
    // Weights: combo c = window (c & 1) + 2 x pack (c >> 1). Window 1 has
    // no live keys while the union fits one window, and the P x V pass
    // below skips it on the same condition, so its pack slice is never
    // read stale.
    for (std::uint32_t c = 0; c < 2U * npacks; ++c) {
      const std::uint32_t cw = c & 1U;
      const std::uint32_t cp = c >> 1U;
      if (cw == 1U && nu <= 16U) {
        continue;
      }
      const std::uint32_t w0 = cw * 16U;
      const std::uint32_t pair = cp * 16U + slot_m;
      __half w16 = __float2half(0.0F);
      if (pair < npairs) {
        const std::uint32_t h = pair / kR;
        const std::uint32_t r = pair % kR;
        const std::uint32_t jt = tile_jt(static_cast<int>(r), t0);
        const std::uint32_t off = hi - (base[r] - t0);
        const std::uint32_t u = w0 + slot_k;
        if (jt != 0U && u >= off && u - off < jt) {
          const std::uint32_t head = kv_head * group + h;
          const std::uint32_t cell = c0[r] + t0 + (u - off);
          float* srow =
              scores + static_cast<std::size_t>(r) * scores_row_stride;
          const float s =
              srow[static_cast<std::size_t>(head) * scores_stride + cell];
          const float m = fmaxf(s_mwin[0][pair], s_mwin[1][pair]);
          const float wgt = expf(s - m);
          w16 = __float2half(wgt);
          l_acc[c] += wgt;
        }
      }
      p_pack[cw][cp][slot_m][slot_k] = w16;
    }
    __syncthreads();
    const std::uint32_t n_win = nu > 16U ? 2U : 1U;
    for (std::uint32_t w = 0; w < n_win; ++w) {
      for (std::uint32_t p = 0; p < npacks; ++p) {
        const inkling2_dattn_v6_v16h p_frag =
            Inkling2DattnV6LoadFrag(&p_pack[w][p][sub][0]);
        const inkling2_dattn_v6_v16h v_frag = Inkling2DattnV6LoadFrag(
            &v_lds[(wave * 16U + sub) * 32U + w * 16U]);
        o_acc[p] = Inkling2DattnV6Wmma(p_frag, v_frag, o_acc[p]);
      }
    }
    __syncthreads();
  }

  // Epilogue: l partials per (combo, slot) to shared, then one thread per
  // pair sums the pair's (window, key column) slots in window-major
  // ascending order and writes the pair max and sum; the o slices go back
  // per (pair, dim tile) from the P x V waves' registers.
  for (std::uint32_t c = 0; c < 2U * npacks; ++c) {
    s_lred[c][tid] = l_acc[c];
  }
  __syncthreads();
  const std::size_t row_elems = static_cast<std::size_t>(head_dim) + 2;
  if (tid < npairs) {
    const std::uint32_t pair = tid;
    const std::uint32_t p = pair / 16U;
    const std::uint32_t mr = pair % 16U;
    const std::uint32_t h = pair / kR;
    const std::uint32_t r = pair % kR;
    const std::uint32_t head = kv_head * group + h;
    float l = 0.0F;
    for (std::uint32_t w2 = 0; w2 < 2U; ++w2) {
      const float* lrow = s_lred[w2 + 2U * p];
      for (std::uint32_t k = 0; k < 16U; ++k) {
        l += lrow[mr * 16U + k];
      }
    }
    float* prow = partials + static_cast<std::size_t>(r) * partials_row_stride +
                  (static_cast<std::size_t>(head) * n_splits + split) *
                      row_elems;
    prow[0] = fmaxf(s_mwin[0][pair], s_mwin[1][pair]);
    prow[1] = l;
  }
  for (std::uint32_t p = 0; p < npacks; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t pair =
          p * 16U + 2U * static_cast<std::uint32_t>(i) + half_id;
      if (pair < npairs) {
        const std::uint32_t h = pair / kR;
        const std::uint32_t r = pair % kR;
        const std::uint32_t head = kv_head * group + h;
        float* prow =
            partials + static_cast<std::size_t>(r) * partials_row_stride +
            (static_cast<std::size_t>(head) * n_splits + split) * row_elems;
        prow[2 + wave * 16U + sub] = o_acc[p][i];
      }
    }
  }
}
}  // namespace

// S2 split geometry knobs (read once; unset or malformed = today's
// 64 cells per split / 15-split cap). Cells clamp to [1, 1024], cap to
// [1, kInkling2DattnMinSplits]; the cap never exceeds kInkling2DattnMinSplits
// (= 128), so the partials buffer — with room for at least that many in
// inkling2_state.hpp (s.dattn_partials) via
// Inkling2DattnV2PartialsElements — needs no growth for any allowed value.
std::uint32_t DattnS2CellsPerSplit() {
  static const std::uint32_t kCells = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_S2_CELLS");
    if (e == nullptr || e[0] == '\0') {
      return 64U;
    }
    char* end = nullptr;
    const unsigned long v = std::strtoul(e, &end, 10);
    // The S2 kernels keep at most four score pairs per thread (s_sco[4]),
    // so a split may hold at most 64 cells; larger values fall back.
    if (end == e || *end != '\0' || v < 1UL || v > 64UL) {
      return 64U;
    }
    return static_cast<std::uint32_t>(v);
  }();
  return kCells;
}
std::uint32_t DattnS2SplitCap() {
  static const std::uint32_t kCap = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_S2_CAP");
    if (e == nullptr || e[0] == '\0') {
      return 15U;
    }
    char* end = nullptr;
    const unsigned long v = std::strtoul(e, &end, 10);
    if (end == e || *end != '\0' || v < 1UL ||
        v > models::inkling2::kInkling2DattnMinSplits) {
      return 15U;
    }
    return static_cast<std::uint32_t>(v);
  }();
  return kCap;
}

// probe picker (read once; unset or malformed = 0 = today's kernel).
// Probes change outputs: microbench only, never production.
int DattnS2Probe() {
  static const int kProbe = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_PROBE");
    if (e == nullptr || e[0] == '\0') {
      return 0;
    }
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 0L || v > 3L) {
      return 0;
    }
    return static_cast<int>(v);
  }();
  return kProbe;
}

// parallel-score opt-in (read once; =1 enables the 8-threads-per-score
// Phase A, default 0 = today's serial dots). Quality-gated, opt-in only.
int DattnS2Qkpar() {
  static const int kQkpar = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_QKPAR");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    return 0;
  }();
  return kQkpar;
}

// Half-open attended-cell windows for an opt-in form. Unset or empty:
// every length passes (today's behaviour). Otherwise one or more
// "lo:hi" ranges, comma-separated, and the form runs only when the
// call's attended cells n satisfy lo <= n < hi for some range. A
// present but unparsable value matches nothing (the form stays off).
struct DattnCellGate {
  bool restricted;
  int n;
  std::uint32_t lo[4];
  std::uint32_t hi[4];
};

static bool DattnParseU32(const char*& p, std::uint32_t* out) {
  if (p == nullptr || *p < '0' || *p > '9') {
    return false;
  }
  std::uint64_t v = 0;
  while (*p >= '0' && *p <= '9') {
    v = v * 10ULL + static_cast<std::uint64_t>(*p - '0');
    if (v > 0xFFFFFFFFULL) {
      return false;
    }
    ++p;
  }
  *out = static_cast<std::uint32_t>(v);
  return true;
}

static DattnCellGate DattnParseCellGate(const char* env) {
  DattnCellGate g{};
  if (env == nullptr || env[0] == '\0') {
    return g;
  }
  g.restricted = true;
  const char* p = env;
  while (*p != '\0') {
    if (g.n >= 4) {
      g.n = 0;
      return g;
    }
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    if (!DattnParseU32(p, &lo) || *p != ':') {
      g.n = 0;
      return g;
    }
    ++p;
    if (!DattnParseU32(p, &hi) || lo >= hi) {
      g.n = 0;
      return g;
    }
    g.lo[g.n] = lo;
    g.hi[g.n] = hi;
    ++g.n;
    if (*p == ',') {
      ++p;
      if (*p == '\0') {
        g.n = 0;
        return g;
      }
      continue;
    }
    if (*p != '\0') {
      g.n = 0;
      return g;
    }
  }
  return g;
}

static bool DattnCellGateAllows(const DattnCellGate& g, std::uint32_t n_cells) {
  if (!g.restricted) {
    return true;
  }
  for (int i = 0; i < g.n; ++i) {
    if (n_cells >= g.lo[i] && n_cells < g.hi[i]) {
      return true;
    }
  }
  return false;
}

static DattnCellGate DattnCellGateFromEnv(const char* name) {
  const char* e = std::getenv(name);
  DattnCellGate g = DattnParseCellGate(e);
  if (g.restricted && g.n == 0) {
    std::fprintf(stderr,
                 "inkling2: %s unparsable, that form stays off\n", name);
  }
  return g;
}

// wave-per-row V6 shared-rows form (read once; =1 routes the full-context
// shared-rows launch to Inkling2DecodeAttentionV6SharedRowsKernelWr — for
// rows >= 5 only, where the form wins; see the launcher): each 32-lane
// wave owns one row's eight dim slices, so the per-tile row loop's serial
// WMMA/score/weight passes and their barriers become parallel wave passes.
// Scores, m and the P x V chains stay bit-identical to the default kernel;
// only l's partial grouping moves (rounding-level). Default 0 = the
// default kernel. Opt-in, microbench/quality-gated.
// SUPERROC_INK_DATTN_V6_WAVROW_CELLS, when set, further limits the form
// to calls whose attended cells fall in those ranges.
int DattnV6WaveRow() {
  static const int kWr = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V6_WAVROW");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    return 0;
  }();
  return kWr;
}

// Attended-cell window for the wave-per-row form. Unset: every call
// passes. Set: the form runs only for n in [lo, hi).
static bool DattnV6WaveRowCells(std::uint32_t n_cells) {
  static const DattnCellGate kGate =
      DattnCellGateFromEnv("SUPERROC_INK_DATTN_V6_WAVROW_CELLS");
  return DattnCellGateAllows(kGate, n_cells);
}

// Fused-phase opt-in (read once; =1 replaces the wave-per-row kernel with
// the one-pass online-softmax form — raw scores never touch the global
// scores plane and the per-tile barrier count drops from five to three).
// l and o carry the online rescale rounding, so out is not bit-identical to
// the default kernel; quality-gated (tolerance test + greedy texts), never
// production until those pass. Requires SUPERROC_INK_DATTN_V6_WAVROW=1.
int DattnV6Fused() {
  static const int kFused = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V6_FUSED");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    return 0;
  }();
  return kFused;
}

// M-pack opt-in (read once; =1 routes the full-context shared-rows launch
// to Inkling2DecodeAttentionV6SharedRowsKernelWm - rows >= the
// SUPERROC_INK_DATTN_V6_MPACK_MIN floor, default 5 like the wave-per-row
// form): all rows' (row, head) pairs pack into the WMMA M
// dimension (24 of 32 slots live at 8 rows), halving the MFMA issues per
// tile; scores and m stay bit-identical, l and o move at rounding level
// (window-split key contraction, shared V tile), so the gates are the
// tolerance test + greedy texts. Independent of
// SUPERROC_INK_DATTN_V6_WAVROW; SUPERROC_INK_DATTN_V6_FUSED wins if both
// are set. Default 0 = the wave-per-row/default route.
int DattnV6Mpack() {
  static const int kMp = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V6_MPACK");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    return 0;
  }();
  return kMp;
}

// M-pack rows floor (read once; the minimum row count at which the M-pack
// form engages when SUPERROC_INK_DATTN_V6_MPACK=1). Default 5 = the
// measured win set (the wave-per-row form's n=2 regression set that gate);
// 2..4 engage the served setup's low-row verify mix (verify rows ~2.8 at 29K) and
// is a bench A/B first - the form has never been measured below 5.
// Out-of-range or unparsable values fall back to 5.
int DattnV6MpackMin() {
  static const int kMin = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V6_MPACK_MIN");
    if (e != nullptr) {
      const int v = std::atoi(e);
      if (v >= 2 && v <= 8) {
        return v;
      }
    }
    return 5;
  }();
  return kMin;
}

// Attended-cell window for the M-pack form. Unset: every call passes.
// Set: the form runs only for n in [lo, hi). Several ranges are written
// lo:hi,lo:hi (the served mix uses a gap between the short and long wins).
static bool DattnV6MpackCells(std::uint32_t n_cells) {
  static const DattnCellGate kGate =
      DattnCellGateFromEnv("SUPERROC_INK_DATTN_V6_MPACK_CELLS");
  return DattnCellGateAllows(kGate, n_cells);
}

// Wide combine opt-in (read once; =1 launches the combine over
// ceil(pairs / 256) blocks, one (head, dim) pair per thread, default 0 =
// today's one block). Bit-identical by construction (same per-pair
// expressions), so it is an exactness-gated opt-in, not a quality-gated one.
int DattnCombineWide() {
  static const int kWide = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_COMBINE_WIDE");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    return 0;
  }();
  return kWide;
}

// 64-cell-tile opt-in (read once; =1 takes the 64-cell S2 variant,
// default 0 = today's 32-cell tiles). Only takes effect on top of QKPAR=1;
// without QKPAR the 32-cell kernel runs. Quality-gated, opt-in only.
int DattnS2Tile64() {
  static const int kTile64 = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_TILE64");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    return 0;
  }();
  return kTile64;
}

// Conflict-free LDS layout opt-in (read once; =1 pads + swizzles
// the S2 s_kv/s_w layouts, default 0 = today's layout). Bit-identical by
// construction (same values, same order), so exactness-gated, opt-in only.
// Applies to the probe-0 (production) S2 instantiations; probe kernels keep
// today's layout.
int DattnS2Swz() {
  static const int kSwz = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_SWZ");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    return 0;
  }();
  return kSwz;
}

// S2 serves n_cells <= 1024 (float4 K/V tiles need head_dim % 8 == 0;
// the model and the test use 128) unless SUPERROC_INK_DATTN_S2=0 (= M1).
bool UseDattnS2(std::uint32_t n_cells, std::uint32_t head_dim) {
  if (n_cells == 0 || n_cells > 1024 || head_dim % 8 != 0) {
    return false;
  }
  static const bool kAllow = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_S2");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return kAllow;
}

// S2 last-block counters: one device uint32 per kv head, zeroed once at
// allocation; the last finisher of each launch resets its head's counter, so
// no per-launch clear is needed. Sized for 64 kv heads (the model uses 8).
// `owned` is the caller's session-owned buffer (the arena's
// d_inkling_s2_done, one per session): two sessions must never share the
// counters, because one session's arrival votes would release the other's
// combine early and reset the shared count. Null keeps a single process-wide
// buffer for tests and benches that run one session.
std::uint32_t* DattnS2Done(std::uint32_t kv_heads, std::uint32_t* owned) {
  constexpr std::uint32_t kCap = models::inkling2::kInkling2DattnS2DoneCap;
  if (kv_heads == 0 || kv_heads > kCap) {
    throw std::runtime_error("inkling2 decode s2: kv_heads out of range");
  }
  if (owned != nullptr) {
    return owned;
  }
  static std::uint32_t* s_done = nullptr;
  if (s_done == nullptr) {
    HIP_CHECK(hipMalloc(&s_done, kCap * sizeof(std::uint32_t)));
    HIP_CHECK(hipMemset(s_done, 0, kCap * sizeof(std::uint32_t)));
  }
  return s_done;
}

// entry for tests: true when the V2 router would take the S2 kernel for
// this shape (same rule as the launcher branch below).
bool Inkling2DattnV2UsesS2(std::uint32_t n_cells, std::uint32_t head_dim) {
  return n_cells <= 1024 && n_cells != 0 && head_dim % 2 == 0 &&
         UseDattnS2(n_cells, head_dim);
}

// V5 serves n_cells > 8192 (half2 Q/K pairs need head_dim % 8 == 0;
// the model and the test use 128) unless SUPERROC_INK_DATTN_V5=0 (= V4).
bool UseDattnV5(std::uint32_t n_cells, std::uint32_t head_dim) {
  if (n_cells <= 8192 || head_dim % 8 != 0) {
    return false;
  }
  static const bool kAllow = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V5");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return kAllow;
}

// V6 serves n_cells > 4608 (the WMMA fragment layout needs
// head_dim == 128; the model and the test use 128) unless
// SUPERROC_INK_DATTN_V6=0 (= today's M1 path below 8192, V5 above).
// threshold swept down to n_cells > 1024 (V6 beats M1 at every
// tested n >= 1025: 45 vs 80 us/slot at 1025, 88 vs 244 at 4608).
// SUPERROC_INK_DATTN_V6S=1 serves the V6s kernel (WMMA scores, f32 P x V)
// instead (it missed its 150 GB/s target; kept for reference).
// V6 (f16 P x V) vs V6s (WMMA scores, f32 P x V) inside the n > 1024
// range (previously 4608). V6 is the default (it won every gate;
// kernel); SUPERROC_INK_DATTN_V6S=1 opts into the V6s kernel instead.
// SUPERROC_INK_DATTN_V6=0 still restores the M1/V5 paths.
bool UseDattnV6s() {
  static const bool kAllow = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V6S");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return kAllow;
}
bool UseDattnV6(std::uint32_t n_cells, std::uint32_t head_dim) {
  if (n_cells <= 1024 || head_dim != 128) {
    return false;
  }
  static const bool kAllow = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V6");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return kAllow;
}

// The int8 V6 variant replaces the F16 V6 kernel exactly where the
// router would take V6 (n_cells > 1024, head_dim 128, SUPERROC_INK_DATTN_V6
// not 0) and V6s is not opted in. Callers keep the lazy catch-up counter for
// precisely this condition.
bool Inkling2DattnV2UsesKv8(std::uint32_t n_cells, std::uint32_t head_dim) {
  return UseDattnV6(n_cells, head_dim) && !UseDattnV6s();
}

// Quantize F16 plane rows [row_begin, row_end) of one full slot
// into its int8 shadow (one wave per (head, row); see the kernel above).
void LaunchInkling2FullKvQuantRows(
    const __half* k_plane, const __half* v_plane, std::int8_t* k8,
    std::int8_t* v8, float* k_scales, float* v_scales,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t plane_rows,
    std::uint32_t row_begin, std::uint32_t row_end, hipStream_t stream) {
  if (row_end <= row_begin) {
    return;
  }
  if (k_plane == nullptr || v_plane == nullptr || k8 == nullptr ||
      v8 == nullptr || k_scales == nullptr || v_scales == nullptr) {
    throw std::runtime_error(
        "inkling2 kv8 quant: shadow plane pointers are null");
  }
  if (kv_heads == 0 || head_dim == 0 || plane_rows == 0 ||
      row_end > plane_rows) {
    throw std::runtime_error("inkling2 kv8 quant: invalid geometry");
  }
  const std::uint32_t row_count = row_end - row_begin;
  const std::uint64_t blocks =
      static_cast<std::uint64_t>(kv_heads) * row_count;
  if (blocks > 0x7FFFFFFFULL) {
    throw std::length_error("inkling2 kv8 quant: grid exceeds 2^31-1 blocks");
  }
  Inkling2FullKvQuantRowsKernel<<<static_cast<std::uint32_t>(blocks), 32, 0,
                                  stream>>>(
      k_plane, v_plane, k8, v8, k_scales, v_scales, head_dim, plane_rows,
      row_begin, row_count);
}

// V4 serves n_cells > 8192 (float4 tiles need head_dim % 8 == 0;
// the model and the test use 128) unless SUPERROC_INK_DATTN_V4=0.
bool UseDattnV4(std::uint32_t n_cells, std::uint32_t head_dim) {
  if (n_cells <= 8192 || head_dim % 8 != 0) {
    return false;
  }
  static const bool kAllow = [] {
    const char* e = std::getenv("SUPERROC_INK_DATTN_V4");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  return kAllow;
}

int Inkling2DattnV2MaxActiveBlocks(std::uint32_t n_cells) {
  // Matches the Launch branch below (head_dim 128: S1/M1 need even head_dim;
  // the occupancy probe assumes head_dim 128 like the model and the test).
  // n <= 1024 reports S2 (the default), M1 (DATTN_S2=0).
  // n > 8192 reports V5 (the default), V4 (DATTN_V5=0) or V3
  // (both off).
  const bool s2 = n_cells <= 1024 && UseDattnS2(n_cells, 128U);
  const bool v6 = !s2 && UseDattnV6(n_cells, 128U);
  const bool m1 = !s2 && !v6 && n_cells <= 8192;
  const bool v5 = !m1 && !s2 && !v6 && UseDattnV5(n_cells, 128U);
  const bool v4 = !m1 && !s2 && !v6 && !v5 && UseDattnV4(n_cells, 128U);
  const void* func =
      s2 ? (const void*)Inkling2DecodeAttentionV2SplitKernelS2<0, 0>
      : v6 && UseDattnV6s() ? (const void*)Inkling2DecodeAttentionV2SplitKernelV6s
      : v6 ? (const void*)Inkling2DecodeAttentionV2SplitKernelV6
      : m1 ? (const void*)Inkling2DecodeAttentionV2SplitKernelM1
         : v5 ? (const void*)Inkling2DecodeAttentionV2SplitKernelV5
         : v4 ? (const void*)Inkling2DecodeAttentionV2SplitKernelV4<0>
              : (const void*)Inkling2DecodeAttentionV2SplitKernel;
  const int threads = m1 ? kV2MThreads : kV2Threads;
  int blocks = 0;
  HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, func,
                                                         threads, 0));
  return blocks;
}

// The split kernels' combine launch. Default: today's one block of
// kV2Threads. SUPERROC_INK_DATTN_COMBINE_WIDE=1: ceil(pairs / 256) blocks
// of the wide kernel (one pair per thread, same bits).
// Returns true only when the wide kernel wrote the Q8_1 slot (qs/ds
// non-null and every wave owns a whole, 32-aligned block: pairs % 32 == 0).
bool LaunchV2Combine(const float* partials, float* out, std::uint32_t heads,
                     std::uint32_t head_dim, std::uint32_t n_splits,
                     const float* gate, hipStream_t stream, const char* name,
                     std::int8_t* qs, float* ds) {
  if (DattnCombineWide() != 0) {
    const std::uint32_t pairs = heads * head_dim;
    const std::uint32_t blocks = (pairs + kV2Threads - 1) / kV2Threads;
    const bool fold = qs != nullptr && ds != nullptr && (pairs % 32U) == 0U;
    Inkling2DecodeAttentionV2CombineWideKernel<<<blocks, kV2Threads, 0,
                                                 stream>>>(
        partials, out, heads, head_dim, n_splits, gate,
        fold ? qs : nullptr, fold ? ds : nullptr);
    V2CheckLaunch(name);
    return fold;
  }
  Inkling2DecodeAttentionV2CombineKernel<<<1, kV2Threads, 0, stream>>>(
      partials, out, heads, head_dim, n_splits, gate);
  V2CheckLaunch(name);
  return false;
}

bool LaunchInkling2DecodeAttentionWindow(const Inkling2WindowAttention& x,
                                         hipStream_t stream) {
  if (DattnS2Probe() != 0) {
    return false;
  }
  for (std::uint32_t r = 0; r < x.rows; ++r) {
    if (!UseDattnS2(std::min(x.pos0 + r + 1U, x.window), x.head_dim)) {
      return false;
    }
  }
  return LaunchInkling2WindowAttentionRows(x, stream);
}

bool LaunchInkling2DecodeAttentionV2(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate, std::int8_t* qs, float* ds,
    const std::int8_t* k8, const std::int8_t* v8, const float* k8_scales,
    const float* v8_scales, std::uint32_t* owned_done) {
  if (kv_heads == 0 || heads == 0 || heads % kv_heads != 0) {
    throw std::runtime_error("inkling2 decode v2: heads must be a nonzero "
                             "multiple of kv_heads");
  }
  const std::uint32_t group = heads / kv_heads;
  if (group == 0 || group > kV2MaxGroup) {
    throw std::runtime_error("inkling2 decode v2: group out of range");
  }
  if (head_dim == 0 || head_dim > kV2MaxHeadDim) {
    throw std::runtime_error("inkling2 decode v2: head_dim out of range");
  }
  if (heads > 24) {
    throw std::runtime_error("inkling2 decode v2: heads out of range");
  }
  if (n_cells == 0 || plane_rows == 0) {
    throw std::runtime_error("inkling2 decode v2: empty position range");
  }
  if (partials == nullptr) {
    throw std::runtime_error("inkling2 decode v2: partials is null");
  }
  if (!UseDattnV6(n_cells, head_dim) && (k_base == nullptr || v_base == nullptr)) {
    throw std::runtime_error(
        "inkling2 decode v2: rows this short read the half-precision planes");
  }
  // Path by cell count. n <= 1024 now runs the M1 kernel with
  // fine slices (16 splits: 32 cells each at n=512, 64 at n=1024, so
  // 16*8 = 128 blocks >= 3 blocks/CU resident). The old S1 range (512-cell
  // slices, 8-16 blocks total, < 0.5 blocks/CU) was latency-bound: one
  // block per CU cannot hide the serial key-loop + sync latency. M1
  // (1024 < n <= 8192) keeps S1's register dots (half2, serial d-order,
  // scores bit-identical to V1) but stages V through shared once per
  // block: S1's direct-V pattern re-reads each row per head (3x bytes),
  // free from MALL but not from DRAM. V3 (n > 8192) stages K too and
  // streams coalesced. S1/M1 need even head_dim for their half2 loads,
  // else they fall back to V3.
  //
  // Routing (measured, A-B): the n > 8192
  // M1-deep try is REJECTED — M1 with 2048-cell slices runs 16384/32768/
  // 65536 in 2652/6492/12760 us vs V3's 1352/2674/5103 (A-B, stable
  // within 1% deep): M1's 3x K re-reads stop being cache-absorbed past
  // ~33 MB footprint (the M1-deep finding, reproduced). So V3 keeps
  // n > 8192 at every group and M1 keeps n <= 8192, exactly that split.
  // M1 keeps S1's register dots (half2, serial d-order, scores bit-identical
  // to V1) but stages V through shared once per block. Slice boundaries stay
  // proportional ((split * n_cells) / n_splits), so the combine order is
  // unchanged and exact.
  // Slice rule: middle slice sizes are cursed on this GPU (nc 256..1152
  // runs 2.5-8x slower than nc 128 or nc >= 1366 at the same n; A-B-A-B
  // reproduced). Group <= 4 takes 2048-cell slices at n >= 4608 (nc in
  // [1153, 2048] everywhere: 8192 -> 4 splits) and the old 1024-cell slices
  // below 4608 cells (4097: 159 us vs 252 with 2048-cell; 1100: 83 vs 153;
  // 2048: 146 vs 355; 3000: 160 vs 245); group >= 5 keeps 1024-cell slices.
  // The small-n range (n <= 1024) takes 16 fine splits. The S1 kernel
  // above is kept but unrouted. n > 8192 takes the V5 kernel by
  // default (SUPERROC_INK_DATTN_V5=0 = V4, which keeps its own =0 = V3
  // escape); same 512-cell slices and combine. n > 1024 takes the
  // V6 kernel by default (SUPERROC_INK_DATTN_V6=0 = M1 at 1024 < n <= 8192,
  // V5 above; SUPERROC_INK_DATTN_V6S=1 = the V6s kernel instead); same
  // 512-cell slices and combine as V5.
  const bool use_small = n_cells <= 1024 && head_dim % 2 == 0;
  const bool use_s1 = false;  // unrouted (kept for reference).
  // S2 takes the small-n range by default (SUPERROC_INK_DATTN_S2=0 keeps
  // today's M1 path); larger n keep the rules below unchanged.
  const bool use_s2 = use_small && UseDattnS2(n_cells, head_dim);
  // V6 takes n > 1024 by default (SUPERROC_INK_DATTN_V6=0 keeps
  // today's M1 path at 1024 < n <= 8192 and the V5 path above;
  // SUPERROC_INK_DATTN_V6S=1 takes V6s instead); S2's range is disjoint.
  // V6 reuses V5's 512-cell slices (cells_per_split stays 512).
  const bool use_v6 = !use_s2 && UseDattnV6(n_cells, head_dim);
  const bool use_m1 = !use_s1 && !use_s2 && !use_v6 &&
                      (use_small || (n_cells <= 8192 && head_dim % 2 == 0));
  std::uint32_t cells_per_split = 512U;
  if (use_m1 && !use_small) {
    if (group <= 4 && n_cells >= 4608U) {
      cells_per_split = 2048U;
    } else {
      // Group >= 5 (1024-cell to n <= 8192), or group <= 4 below 4608
      // cells (the older rule: 1024-cell slices, 202 us at n=4097).
      cells_per_split = 1024U;
    }
  }
  if (use_small) {
    // Fine slices: always 16 splits in the small-n range.
    cells_per_split = (n_cells + 15U) / 16U;
    if (cells_per_split < 1U) {
      cells_per_split = 1U;
    }
  }
  std::uint32_t n_splits = (n_cells + cells_per_split - 1) / cells_per_split;
  if (use_s2) {
    // ~64 cells per split (nc <= 64 always): n=1024 -> 15 splits
    // (120 blocks = exactly the 40-CU x 3-resident slots, no spillover
    // wave; 16 splits = 128 blocks spills 8 into a second wave ~2x time),
    // n=513 -> 9 (72 blocks), n=777 -> 13 (104). That is 80-160 blocks at
    // n=1024 and 40-80 at n=513 on the 40-CU part.
    // geometry from SUPERROC_INK_DATTN_S2_CELLS / _S2_CAP (64 / 15
    // when unset).
    const std::uint32_t s2_cells = DattnS2CellsPerSplit();
    const std::uint32_t s2_cap = DattnS2SplitCap();
    n_splits = (n_cells + s2_cells - 1U) / s2_cells;
    if (n_splits < 1) {
      n_splits = 1;
    }
    if (n_splits > s2_cap) {
      n_splits = s2_cap;
    }
  }
  if (n_splits < 1) {
    n_splits = 1;
  }
  if (n_splits > models::inkling2::kInkling2DattnMaxSplits) {
    n_splits = models::inkling2::kInkling2DattnMaxSplits;
  }
  const float inv_scale =
      1.0F / std::sqrt(static_cast<float>(head_dim));
  if (use_s2 && (ring != 0 || n_cells == pos + 1U)) {
    Inkling2WindowAttention one;
    one.q = q;
    one.k = k_base;
    one.v = v_base;
    one.table = table;
    one.gate = gate;
    one.partials = partials;
    one.out = out;
    one.codes = ds != nullptr ? qs : nullptr;
    one.deltas = ds;
    one.heads = heads;
    one.kv_heads = kv_heads;
    one.head_dim = head_dim;
    one.plane_rows = plane_rows;
    one.pos0 = pos;
    one.extent = extent;
    one.window = n_cells;
    if (LaunchInkling2DecodeAttentionWindow(one, stream)) {
      return one.codes != nullptr;
    }
  }
  if (use_v6 && !UseDattnV6s() && ring == 0 && n_cells == pos + 1U) {
    Inkling2FullAttention full;
    full.q = q;
    full.k = k8;
    full.v = v8;
    full.k_scale = k8_scales;
    full.v_scale = v8_scales;
    full.table = table;
    full.gate = gate;
    full.partials = partials;
    full.out = out;
    full.codes = ds != nullptr ? qs : nullptr;
    full.deltas = ds;
    full.heads = heads;
    full.kv_heads = kv_heads;
    full.head_dim = head_dim;
    full.plane_rows = plane_rows;
    full.pos0 = pos;
    full.extent = extent;
    if (LaunchInkling2FullAttentionRows(full, stream)) {
      return full.codes != nullptr;
    }
  }
  const dim3 grid(n_splits, kv_heads);
  // QFOLD_ATTN: the caller mapped the GENERIC Q8_1 slot (qs/ds). The kernel
  // that writes `out` also writes it when every wave owns a whole 32-aligned
  // block; `folded` says the slot now holds the full row, so the separate
  // quant launch can be skipped. Any other path leaves folded == false.
  bool folded = false;
  const std::uint32_t pairs_all = heads * head_dim;
  const bool fold_req = qs != nullptr && ds != nullptr;
  if (use_s2) {
    std::uint32_t* done = DattnS2Done(kv_heads, owned_done);
    // probe dispatch (SUPERROC_INK_DATTN_PROBE, read once; 0 = today).
    // parallel-score dispatch (SUPERROC_INK_DATTN_QKPAR=1, read once).
    // 64-cell-tile dispatch (SUPERROC_INK_DATTN_TILE64=1, read once,
    // on top of QKPAR=1; without QKPAR the 32-cell kernel runs).
    const int s2_probe = DattnS2Probe();
    const int s2_qkpar = DattnS2Qkpar();
    const int s2_tile64 = (s2_qkpar == 1) ? DattnS2Tile64() : 0;
    const int s2_swz = (s2_probe == 0) ? DattnS2Swz() : 0;
    // One kv_head writes group*head_dim consecutive out values; that base
    // must be 32-aligned for a wave to own exactly one whole q8_1 block, and
    // a whole wave must be in range. probe 3 skips the out write entirely.
    const bool s2_fold = fold_req &&
                         ((static_cast<std::uint32_t>(group) * head_dim) % 32U) ==
                             0U &&
                         s2_probe != 3;
    std::int8_t* const s2_qs = s2_fold ? qs : nullptr;
    float* const s2_ds = s2_fold ? ds : nullptr;
    folded = s2_fold;
    if (s2_qkpar == 1 && s2_tile64 == 1) {
      if (s2_probe == 1) {
        Inkling2DecodeAttentionV2SplitKernelS2<1, 1, 64>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      } else if (s2_probe == 2) {
        Inkling2DecodeAttentionV2SplitKernelS2<2, 1, 64>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      } else if (s2_probe == 3) {
        Inkling2DecodeAttentionV2SplitKernelS2<3, 1, 64>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      } else {
        if (s2_swz == 1) {
          Inkling2DecodeAttentionV2SplitKernelS2<0, 1, 64, 1>
              <<<grid, kV2MThreads, 0, stream>>>(
                  q, k_base, v_base, table, scores, scores_stride, out,
                  partials, done, heads, group, head_dim, n_cells, plane_rows,
                  ring, pos, extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
        } else {
          Inkling2DecodeAttentionV2SplitKernelS2<0, 1, 64, 0>
              <<<grid, kV2MThreads, 0, stream>>>(
                  q, k_base, v_base, table, scores, scores_stride, out,
                  partials, done, heads, group, head_dim, n_cells, plane_rows,
                  ring, pos, extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
        }
      }
    } else if (s2_qkpar == 1) {
      if (s2_probe == 1) {
        Inkling2DecodeAttentionV2SplitKernelS2<1, 1>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      } else if (s2_probe == 2) {
        Inkling2DecodeAttentionV2SplitKernelS2<2, 1>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      } else if (s2_probe == 3) {
        Inkling2DecodeAttentionV2SplitKernelS2<3, 1>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      } else {
        const bool kfast = Inkling2DecodeKfast(1);
        if (s2_swz == 1) {
          if (kfast) {
            Inkling2DecodeAttentionV2SplitKernelS2<0, 1, 32, 1, 1>
                <<<grid, kV2MThreads, 0, stream>>>(
                    q, k_base, v_base, table, scores, scores_stride, out,
                    partials, done, heads, group, head_dim, n_cells,
                    plane_rows, ring, pos, extent, n_splits, inv_scale, gate,
                    s2_qs, s2_ds);
          } else {
            Inkling2DecodeAttentionV2SplitKernelS2<0, 1, 32, 1>
                <<<grid, kV2MThreads, 0, stream>>>(
                    q, k_base, v_base, table, scores, scores_stride, out,
                    partials, done, heads, group, head_dim, n_cells,
                    plane_rows, ring, pos, extent, n_splits, inv_scale, gate,
                    s2_qs, s2_ds);
          }
        } else {
          if (kfast) {
            Inkling2DecodeAttentionV2SplitKernelS2<0, 1, 32, 0, 1>
                <<<grid, kV2MThreads, 0, stream>>>(
                    q, k_base, v_base, table, scores, scores_stride, out,
                    partials, done, heads, group, head_dim, n_cells,
                    plane_rows, ring, pos, extent, n_splits, inv_scale, gate,
                    s2_qs, s2_ds);
          } else {
            Inkling2DecodeAttentionV2SplitKernelS2<0, 1, 32, 0>
                <<<grid, kV2MThreads, 0, stream>>>(
                    q, k_base, v_base, table, scores, scores_stride, out,
                    partials, done, heads, group, head_dim, n_cells,
                    plane_rows, ring, pos, extent, n_splits, inv_scale, gate,
                    s2_qs, s2_ds);
          }
        }
      }
    } else if (s2_probe == 1) {
      Inkling2DecodeAttentionV2SplitKernelS2<1, 0>
          <<<grid, kV2MThreads, 0, stream>>>(
              q, k_base, v_base, table, scores, scores_stride, out, partials,
              done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
              extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
    } else if (s2_probe == 2) {
      Inkling2DecodeAttentionV2SplitKernelS2<2, 0>
          <<<grid, kV2MThreads, 0, stream>>>(
              q, k_base, v_base, table, scores, scores_stride, out, partials,
              done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
              extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
    } else if (s2_probe == 3) {
      Inkling2DecodeAttentionV2SplitKernelS2<3, 0>
          <<<grid, kV2MThreads, 0, stream>>>(
              q, k_base, v_base, table, scores, scores_stride, out, partials,
              done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
              extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
    } else {
      if (s2_swz == 1) {
        Inkling2DecodeAttentionV2SplitKernelS2<0, 0, 32, 1>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      } else {
        Inkling2DecodeAttentionV2SplitKernelS2<0, 0, 32, 0>
            <<<grid, kV2MThreads, 0, stream>>>(
                q, k_base, v_base, table, scores, scores_stride, out, partials,
                done, heads, group, head_dim, n_cells, plane_rows, ring, pos,
                extent, n_splits, inv_scale, gate, s2_qs, s2_ds);
      }
    }
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelS2");
  } else if (use_s1) {
    Inkling2DecodeAttentionV2SplitKernelS1<<<grid, kV2S1Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelS1");
  } else if (use_m1) {
    Inkling2DecodeAttentionV2SplitKernelM1<<<grid, kV2MThreads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelM1");
  } else if (use_v6) {
    if (UseDattnV6s()) {
      Inkling2DecodeAttentionV2SplitKernelV6s<<<grid, kV4Threads, 0, stream>>>(
          q, k_base, v_base, table, scores, scores_stride, partials, heads,
          group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
          inv_scale);
      V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV6s");
    } else if (k8 != nullptr && v8 != nullptr && k8_scales != nullptr &&
               v8_scales != nullptr) {
      // The full shadow covers rows [0, n_cells) of this slot (the
      // caller's lazy catch-up, same stream), so the int8 V6 reads it in place
      // of the F16 planes; same splits/combine as V6.
      Inkling2DecodeAttentionV2SplitKernelV6I8<<<grid, kV4Threads, 0,
                                                 stream>>>(
          q, k8, v8, k8_scales, v8_scales, table, scores, scores_stride,
          partials, heads, group, head_dim, n_cells, plane_rows, ring, pos,
          extent, n_splits, inv_scale);
      V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV6I8");
    } else {
      Inkling2DecodeAttentionV2SplitKernelV6<<<grid, kV4Threads, 0, stream>>>(
          q, k_base, v_base, table, scores, scores_stride, partials, heads,
          group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
          inv_scale);
      V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV6");
    }
  } else if (UseDattnV5(n_cells, head_dim)) {
    Inkling2DecodeAttentionV2SplitKernelV5<<<grid, kV4Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV5");
  } else if (UseDattnV4(n_cells, head_dim)) {
    Inkling2DecodeAttentionV2SplitKernelV4<0><<<grid, kV4Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV4");
  } else {
    Inkling2DecodeAttentionV2SplitKernel<<<grid, kV2Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernel");
  }
  // Every variant above launches exactly one split kernel; the S2 path folds
  // the combine into it, other paths add one combine launch below.
  if (!use_s2) {
    // S2 folds the combine in the same launch (last finisher per kv head);
    // every other path keeps the separate combine launch. The wide combine
    // kernel writes the Q8_1 slot when it can (fold_req + whole waves).
    folded = LaunchV2Combine(
                 partials, out, heads, head_dim, n_splits, gate, stream,
                 "Inkling2DecodeAttentionV2CombineKernel",
                 fold_req && (pairs_all % 32U) == 0U ? qs : nullptr,
                 fold_req && (pairs_all % 32U) == 0U ? ds : nullptr);
  }
  return folded;
}

// Forced entries for A-B tests: the same checks as V2, fixed 512-cell
// slices (V3's rule, capped at kInkling2DattnMaxSplits), then the V3 or V4
// split kernel and the shared combine. Fail closed like the router.
void CheckForcedSplit(std::uint32_t heads, std::uint32_t kv_heads,
                      std::uint32_t head_dim, std::uint32_t n_cells,
                      std::uint32_t plane_rows, const float* partials) {
  if (kv_heads == 0 || heads == 0 || heads % kv_heads != 0) {
    throw std::runtime_error("inkling2 decode v3/v4: heads must be a nonzero "
                             "multiple of kv_heads");
  }
  if (heads / kv_heads == 0 || heads / kv_heads > kV2MaxGroup) {
    throw std::runtime_error("inkling2 decode v3/v4: group out of range");
  }
  if (head_dim == 0 || head_dim > kV2MaxHeadDim) {
    throw std::runtime_error("inkling2 decode v3/v4: head_dim out of range");
  }
  if (heads > 24) {
    throw std::runtime_error("inkling2 decode v3/v4: heads out of range");
  }
  if (n_cells == 0 || plane_rows == 0) {
    throw std::runtime_error("inkling2 decode v3/v4: empty position range");
  }
  if (partials == nullptr) {
    throw std::runtime_error("inkling2 decode v3/v4: partials is null");
  }
}

void LaunchSplitForced(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate, int v4mode) {
  CheckForcedSplit(heads, kv_heads, head_dim, n_cells, plane_rows, partials);
  if (v4mode != 0 && head_dim % 8 != 0) {
    throw std::runtime_error("inkling2 decode v4: head_dim must divide 8");
  }
  if ((v4mode == 5 || v4mode == 6) && head_dim != 128) {
    throw std::runtime_error("inkling2 decode v6/v6s: head_dim must be 128");
  }
  if (v4mode == 2 || v4mode == 3) {
    // Test switch: the no-dot / no-O variants never run in
    // production; the harness sets SUPERROC_INK_I15A=1.
    static const bool kAllow = [] {
      const char* e = std::getenv("SUPERROC_INK_I15A");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (!kAllow) {
      throw std::runtime_error("inkling2 decode v4-noarith: test-only, "
                               "set SUPERROC_INK_I15A=1");
    }
  }
  const std::uint32_t group = heads / kv_heads;
  std::uint32_t n_splits =
      (n_cells + kV2CellsPerSplit - 1) / kV2CellsPerSplit;
  if (n_splits < 1) {
    n_splits = 1;
  }
  if (n_splits > models::inkling2::kInkling2DattnMaxSplits) {
    n_splits = models::inkling2::kInkling2DattnMaxSplits;
  }
  const float inv_scale =
      1.0F / std::sqrt(static_cast<float>(head_dim));
  const dim3 grid(n_splits, kv_heads);
  if (v4mode == 1) {
    Inkling2DecodeAttentionV2SplitKernelV4<0>
        <<<grid, kV4Threads, 0, stream>>>(
            q, k_base, v_base, table, scores, scores_stride, partials, heads,
            group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
            inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV4(forced)");
  } else if (v4mode == 2) {
    Inkling2DecodeAttentionV2SplitKernelV4<1>
        <<<grid, kV4Threads, 0, stream>>>(
            q, k_base, v_base, table, scores, scores_stride, partials, heads,
            group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
            inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV4NoDot(forced)");
  } else if (v4mode == 3) {
    Inkling2DecodeAttentionV2SplitKernelV4<2>
        <<<grid, kV4Threads, 0, stream>>>(
            q, k_base, v_base, table, scores, scores_stride, partials, heads,
            group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
            inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV4NoO(forced)");
  } else if (v4mode == 4) {
    Inkling2DecodeAttentionV2SplitKernelV5<<<grid, kV4Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV5(forced)");
  } else if (v4mode == 5) {
    Inkling2DecodeAttentionV2SplitKernelV6<<<grid, kV4Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV6(forced)");
  } else if (v4mode == 6) {
    Inkling2DecodeAttentionV2SplitKernelV6s<<<grid, kV4Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV6s(forced)");
  } else {
    Inkling2DecodeAttentionV2SplitKernel<<<grid, kV2Threads, 0, stream>>>(
        q, k_base, v_base, table, scores, scores_stride, partials, heads,
        group, head_dim, n_cells, plane_rows, ring, pos, extent, n_splits,
        inv_scale);
    V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernel(forced)");
  }
  (void)LaunchV2Combine(partials, out, heads, head_dim, n_splits, gate, stream,
                        "Inkling2DecodeAttentionV2CombineKernel(forced)",
                        nullptr, nullptr);
}

void LaunchInkling2DecodeAttentionV3(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate) {
  LaunchSplitForced(q, k_base, v_base, table, scores, scores_stride, out,
                    partials, heads, kv_heads, head_dim, n_cells, plane_rows,
                    ring, pos, extent, stream, gate, 0);
}

void LaunchInkling2DecodeAttentionV4(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate) {
  LaunchSplitForced(q, k_base, v_base, table, scores, scores_stride, out,
                    partials, heads, kv_heads, head_dim, n_cells, plane_rows,
                    ring, pos, extent, stream, gate, 1);
}

// Test-only measurement variants: V4 with the phase-A dot (NoDot) or
// the phase-B O update (NoO) replaced by a trivial staged-tile read.
// Guarded by SUPERROC_INK_I15A=1; never routed in production.
void LaunchInkling2DecodeAttentionV4NoDot(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate) {
  LaunchSplitForced(q, k_base, v_base, table, scores, scores_stride, out,
                    partials, heads, kv_heads, head_dim, n_cells, plane_rows,
                    ring, pos, extent, stream, gate, 2);
}

void LaunchInkling2DecodeAttentionV4NoO(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate) {
  LaunchSplitForced(q, k_base, v_base, table, scores, scores_stride, out,
                    partials, heads, kv_heads, head_dim, n_cells, plane_rows,
                    ring, pos, extent, stream, gate, 3);
}

// forced entry for A-B tests: the V6 split kernel with the same
// checks (plus head_dim == 128), fixed 512-cell slices and combine as
// V3/V4/V5.
void LaunchInkling2DecodeAttentionV6(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate) {
  LaunchSplitForced(q, k_base, v_base, table, scores, scores_stride, out,
                    partials, heads, kv_heads, head_dim, n_cells, plane_rows,
                    ring, pos, extent, stream, gate, 5);
}

// Forced entry for A-B tests: the V6s split kernel (WMMA scores, f32
// P x V) with the same checks (plus head_dim == 128), fixed 512-cell
// slices and combine as V3/V4/V5/V6.
void LaunchInkling2DecodeAttentionV6s(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate) {
  LaunchSplitForced(q, k_base, v_base, table, scores, scores_stride, out,
                    partials, heads, kv_heads, head_dim, n_cells, plane_rows,
                    ring, pos, extent, stream, gate, 6);
}

// Forced entry for A-B tests: the V5 split kernel with the same
// checks, fixed 512-cell slices and combine as V3/V4.
void LaunchInkling2DecodeAttentionV5(
    const float* q, const __half* k_base, const __half* v_base,
    const float* table, float* scores, std::uint32_t scores_stride, float* out,
    float* partials, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, std::uint32_t n_cells, std::uint32_t plane_rows,
    std::uint32_t ring, std::uint32_t pos, std::uint32_t extent,
    hipStream_t stream, const float* gate) {
  LaunchSplitForced(q, k_base, v_base, table, scores, scores_stride, out,
                    partials, heads, kv_heads, head_dim, n_cells, plane_rows,
                    ring, pos, extent, stream, gate, 4);
}

bool LaunchInkling2DecodeAttentionV6SharedRows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride,
    std::uint32_t scores_row_stride, float* out, std::uint32_t out_stride,
    float* partials, std::uint32_t partials_row_stride, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t plane_rows,
    std::uint32_t pos0, std::uint32_t extent, std::uint32_t rows,
    hipStream_t stream, const float* gate, std::uint32_t gate_stride,
    const std::int8_t* k8, const std::int8_t* v8, const float* k8_scales,
    const float* v8_scales) {
  if (rows < 2 || rows > 8 || kv_heads == 0 || heads % kv_heads != 0 ||
      head_dim != 128U || plane_rows == 0) {
    return false;
  }
  const std::uint32_t group = heads / kv_heads;
  if (group == 0 || group > 3U || UseDattnV6s()) {
    return false;
  }
  if (UseDattnV6(pos0 + 1U, head_dim)) {
    Inkling2FullAttention full;
    full.q = q;
    full.q_stride = q_stride;
    full.k = k8;
    full.v = v8;
    full.k_scale = k8_scales;
    full.v_scale = v8_scales;
    full.table = table;
    full.table_stride = table_stride;
    full.gate = gate;
    full.gate_stride = gate_stride;
    full.partials = partials;
    full.partials_stride = partials_row_stride;
    full.out = out;
    full.out_stride = out_stride;
    full.heads = heads;
    full.kv_heads = kv_heads;
    full.head_dim = head_dim;
    full.plane_rows = plane_rows;
    full.pos0 = pos0;
    full.extent = extent;
    full.rows = rows;
    if (LaunchInkling2FullAttentionRows(full, stream)) {
      return true;
    }
  }
  std::uint32_t n_splits = 0;
  // Largest per-row attended length. The rows of one call differ by at
  // most rows-1, so this is the call's attended cells.
  std::uint32_t n_attn = 0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint32_t n_r =
        pos0 + r + 1U < plane_rows ? pos0 + r + 1U : plane_rows;
    if (n_r > n_attn) {
      n_attn = n_r;
    }
    // The one-row router's V6 condition (not S2) and its 512-cell slices.
    if ((n_r <= 1024U && UseDattnS2(n_r, head_dim)) ||
        !UseDattnV6(n_r, head_dim)) {
      return false;
    }
    std::uint32_t s_r = (n_r + 511U) / 512U;
    s_r = s_r < 1U ? 1U : s_r;
    if (s_r > models::inkling2::kInkling2DattnMaxSplits) {
      s_r = models::inkling2::kInkling2DattnMaxSplits;
    }
    if (r != 0 && s_r != n_splits) {
      return false;
    }
    n_splits = s_r;
  }
  const dim3 grid(n_splits, kv_heads);
  // All four shadow pointers (the caller's lazy catch-up covered
  // [0, pos0 + rows) of the shared plane) select the int8 variant; any null
  // keeps the F16 kernel. Same checks and refusals either way.
  const bool use_i8 = k8 != nullptr && v8 != nullptr && k8_scales != nullptr &&
                      v8_scales != nullptr;
  // Rows-gated: the form wins at n=8 (88.7 -> 81.3 ms at 28,640 cells,
  // attention 34.95 -> 27.91 event-ms) and ties at n=4, but loses at n<=3
  // (38.8 -> 43.0 at n=2, 28,640): few active waves leave the SIMDs idle
  // against the default form's one-row-per-issue spread. 5+ rows saturate
  // the waves, so the form engages only there. A cell window, when set,
  // further requires n_attn in [lo, hi); unset keeps this row gate alone.
  const bool wr = DattnV6WaveRow() != 0 && rows >= 5U &&
                  DattnV6WaveRowCells(n_attn);
  // Fused one-pass form on top of the wave-per-row form (same rows gate;
  // SUPERROC_INK_DATTN_V6_FUSED selects it only when the wave-per-row form
  // is already selected).
  const bool fused = wr && DattnV6Fused() != 0;
  // M-pack form on the same rows gate (floor = DattnV6MpackMin, default 5):
  // all rows' (row, head) pairs in the
  // WMMA M dimension, about half the MFMA issues per tile at 8 rows
  // (SUPERROC_INK_DATTN_V6_MPACK selects it; the fused form wins if both
  // are set). Its cell window is independent. When both windows contain
  // n_attn and the fused form is off, M-pack is the one that runs.
  const bool mp = !fused && DattnV6Mpack() != 0 &&
                  rows >= static_cast<std::uint32_t>(DattnV6MpackMin()) &&
                  DattnV6MpackCells(n_attn);
  static const bool kCellGate = [] {
    const char* a = std::getenv("SUPERROC_INK_DATTN_V6_WAVROW_CELLS");
    const char* b = std::getenv("SUPERROC_INK_DATTN_V6_MPACK_CELLS");
    return (a != nullptr && a[0] != '\0') || (b != nullptr && b[0] != '\0');
  }();
  if (kCellGate) {
    static int last_form = -1;
    const int form = fused ? 3 : (mp ? 2 : (wr ? 1 : 0));
    if (form != last_form) {
      last_form = form;
      std::fprintf(stderr,
                   "inkling2: shared-rows form %s at cells %u rows %u\n",
                   fused ? "wavrow-fused"
                         : (mp ? "mpack" : (wr ? "wavrow" : "rowloop")),
                   static_cast<unsigned>(n_attn),
                   static_cast<unsigned>(rows));
    }
  }
#define INK_V6_ROWS_LAUNCH(RR, I8, KERN)                                       \
  KERN<RR, I8><<<grid, kV4Threads, 0, stream>>>(                               \
      q, q_stride, k_base, v_base, (I8) ? k8 : nullptr,                        \
      (I8) ? v8 : nullptr, (I8) ? k8_scales : nullptr,                         \
      (I8) ? v8_scales : nullptr, table, table_stride, scores,                \
      scores_stride, scores_row_stride, partials, partials_row_stride,          \
      heads, group, head_dim, plane_rows, pos0, extent, n_splits);
#define INK_V6_ROWS(RR)                                                        \
  if (use_i8) {                                                                \
    if (fused) {                                                               \
      INK_V6_ROWS_LAUNCH(RR, true, Inkling2DecodeAttentionV6SharedRowsKernelWrF) \
    } else if (mp) {                                                           \
      INK_V6_ROWS_LAUNCH(RR, true, Inkling2DecodeAttentionV6SharedRowsKernelWm) \
    } else if (wr) {                                                           \
      INK_V6_ROWS_LAUNCH(RR, true, Inkling2DecodeAttentionV6SharedRowsKernelWr) \
    } else {                                                                   \
      INK_V6_ROWS_LAUNCH(RR, true, Inkling2DecodeAttentionV6SharedRowsKernel)  \
    }                                                                          \
  } else {                                                                     \
    if (fused) {                                                               \
      INK_V6_ROWS_LAUNCH(RR, false, Inkling2DecodeAttentionV6SharedRowsKernelWrF) \
    } else if (mp) {                                                           \
      INK_V6_ROWS_LAUNCH(RR, false, Inkling2DecodeAttentionV6SharedRowsKernelWm) \
    } else if (wr) {                                                           \
      INK_V6_ROWS_LAUNCH(RR, false, Inkling2DecodeAttentionV6SharedRowsKernelWr) \
    } else {                                                                   \
      INK_V6_ROWS_LAUNCH(RR, false, Inkling2DecodeAttentionV6SharedRowsKernel) \
    }                                                                          \
  }
  switch (rows) {
    case 2:
      INK_V6_ROWS(2);
      break;
    case 3:
      INK_V6_ROWS(3);
      break;
    case 4:
      INK_V6_ROWS(4);
      break;
    case 5:
      INK_V6_ROWS(5);
      break;
    case 6:
      INK_V6_ROWS(6);
      break;
    case 7:
      INK_V6_ROWS(7);
      break;
    default:
      INK_V6_ROWS(8);
      break;
  }
#undef INK_V6_ROWS
#undef INK_V6_ROWS_LAUNCH
  V2CheckLaunch("Inkling2DecodeAttentionV6SharedRowsKernel");
  static bool said = false;
  if (!said) {
    said = true;
    std::fprintf(stderr,
                 "inkling2: shared-tile full-context verify attention ran "
                 "(rows=%u, pos0=%u, form=%s)\n",
                 static_cast<unsigned>(rows), static_cast<unsigned>(pos0),
                 fused ? "wavrow-fused"
                       : (mp ? "mpack" : (wr ? "wavrow" : "rowloop")));
  }
  for (std::uint32_t r = 0; r < rows; ++r) {
    (void)LaunchV2Combine(
        partials + static_cast<std::size_t>(r) * partials_row_stride,
        out + static_cast<std::size_t>(r) * out_stride, heads, head_dim,
        n_splits,
        gate != nullptr ? gate + static_cast<std::size_t>(r) * gate_stride
                        : nullptr,
        stream, "Inkling2DecodeAttentionV2CombineKernel", nullptr, nullptr);
  }
  return true;
}

bool LaunchInkling2DecodeAttentionS2SharedRows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride,
    std::uint32_t scores_row_stride, float* out, std::uint32_t out_stride,
    float* partials, std::uint32_t partials_row_stride, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim, std::uint32_t plane_rows,
    std::uint32_t window, std::uint32_t pos0, std::uint32_t extent,
    std::uint32_t rows, hipStream_t stream, const float* gate,
    std::uint32_t gate_stride, std::uint32_t* owned_done) {
  if (rows < 2 || rows > 8 || kv_heads == 0 || heads % kv_heads != 0 ||
      head_dim != kV2MaxHeadDim || window == 0 || window > plane_rows) {
    return false;
  }
  const std::uint32_t group = heads / kv_heads;
  if (group == 0 || group > kS2RowsGroup) {
    return false;
  }
  Inkling2WindowAttention all;
  all.q = q;
  all.q_stride = q_stride;
  all.k = k_base;
  all.v = v_base;
  all.table = table;
  all.table_stride = table_stride;
  all.gate = gate;
  all.gate_stride = gate_stride;
  all.partials = partials;
  all.partials_stride = partials_row_stride;
  all.out = out;
  all.out_stride = out_stride;
  all.heads = heads;
  all.kv_heads = kv_heads;
  all.head_dim = head_dim;
  all.plane_rows = plane_rows;
  all.pos0 = pos0;
  all.extent = extent;
  all.rows = rows;
  all.window = window;
  if (LaunchInkling2DecodeAttentionWindow(all, stream)) {
    return true;
  }
  // Every row must take the production S2 form and the same split count
  // (the one-row router's rule per row).
  if (DattnS2Probe() != 0 || DattnS2Qkpar() != 1 || DattnS2Tile64() != 0) {
    return false;
  }
  const std::uint32_t s2_cells = DattnS2CellsPerSplit();
  std::uint32_t n_splits = 0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint32_t n_r = pos0 + r + 1U < window ? pos0 + r + 1U : window;
    if (!UseDattnS2(n_r, head_dim)) {
      return false;
    }
    std::uint32_t s_r = (n_r + s2_cells - 1U) / s2_cells;
    s_r = s_r < 1U ? 1U : s_r;
    s_r = s_r > DattnS2SplitCap() ? DattnS2SplitCap() : s_r;
    if (s_r > models::inkling2::kInkling2DattnMaxSplits) {
      s_r = models::inkling2::kInkling2DattnMaxSplits;
    }
    if (r != 0 && s_r != n_splits) {
      return false;
    }
    n_splits = s_r;
  }
  std::uint32_t* done = DattnS2Done(kv_heads, owned_done);
  const float inv_scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  const dim3 grid(n_splits, kv_heads);
  const bool swz = DattnS2Swz() == 1;
  const bool kfast = Inkling2DecodeKfast(1);
#define INK_S2_ROWS(RR, SW, KF)                                               \
  Inkling2DecodeAttentionS2SharedRowsKernel<RR, SW, KF>                       \
      <<<grid, kV2MThreads, 0, stream>>>(                                     \
          q, q_stride, k_base, v_base, table, table_stride, scores,           \
          scores_stride, scores_row_stride, out, out_stride, partials,        \
          partials_row_stride, done, heads, group, head_dim, window,          \
          plane_rows, pos0, extent, n_splits, inv_scale, gate, gate_stride)
#define INK_S2_ROWS_R(RR)            \
  if (swz && kfast) {                \
    INK_S2_ROWS(RR, 1, 1);           \
  } else if (swz) {                  \
    INK_S2_ROWS(RR, 1, 0);           \
  } else if (kfast) {                \
    INK_S2_ROWS(RR, 0, 1);           \
  } else {                           \
    INK_S2_ROWS(RR, 0, 0);           \
  }
  switch (rows) {
    case 2:
      INK_S2_ROWS_R(2);
      break;
    case 3:
      INK_S2_ROWS_R(3);
      break;
    case 4:
      INK_S2_ROWS_R(4);
      break;
    case 5:
      INK_S2_ROWS_R(5);
      break;
    case 6:
      INK_S2_ROWS_R(6);
      break;
    case 7:
      INK_S2_ROWS_R(7);
      break;
    default:
      INK_S2_ROWS_R(8);
      break;
  }
#undef INK_S2_ROWS_R
#undef INK_S2_ROWS
  V2CheckLaunch("Inkling2DecodeAttentionS2SharedRowsKernel");
  return true;
}


namespace {
// V5 rows host routing: mirrors LaunchInkling2DecodeAttentionV2's path
// predicates and per-row split counts exactly (same integer math), so the
// rows launcher groups consecutive same-path rows and each row's kernel
// recomputes the identical n_cells_r/n_splits_r on device. Rows that would
// take V6s (opt-in), V5, V4 or V3 throw: the rows launcher covers the
// S2/M1/V6 paths the lane's planes (<= 4096 cells) can reach.
enum class DattnRowsPath : std::uint8_t { kS2, kM1, kV6 };
struct DattnRowsRoute {
  DattnRowsPath path;
  std::uint32_t n_cells;
  std::uint32_t n_splits;
};
DattnRowsRoute DattnV2RouteRow(std::uint32_t pos_r, std::uint32_t ring,
                               std::uint32_t window, std::uint32_t plane_rows,
                               std::uint32_t group, std::uint32_t head_dim) {
  DattnRowsRoute route{DattnRowsPath::kS2, 0, 1};
  route.n_cells = ring != 0 ? (pos_r + 1 < window ? pos_r + 1 : window)
                            : (pos_r + 1 < plane_rows ? pos_r + 1
                                                     : plane_rows);
  const std::uint32_t n = route.n_cells;
  const bool use_small = n <= 1024U && head_dim % 2U == 0U;
  const bool use_s2 = use_small && UseDattnS2(n, head_dim);
  const bool use_v6 = !use_s2 && UseDattnV6(n, head_dim);
  if (use_s2) {
    route.path = DattnRowsPath::kS2;
    const std::uint32_t s2_cells = DattnS2CellsPerSplit();
    const std::uint32_t s2_cap = DattnS2SplitCap();
    std::uint32_t s = (n + s2_cells - 1U) / s2_cells;
    if (s < 1U) {
      s = 1U;
    }
    if (s > s2_cap) {
      s = s2_cap;
    }
    route.n_splits = s;
    return route;
  }
  if (use_v6) {
    if (UseDattnV6s()) {
      throw std::runtime_error(
          "inkling2 decode rows: V6s path (SUPERROC_INK_DATTN_V6S=1) has no "
          "rows kernel");
    }
    route.path = DattnRowsPath::kV6;
    std::uint32_t s = (n + 511U) / 512U;
    if (s < 1U) {
      s = 1U;
    }
    if (s > models::inkling2::kInkling2DattnMaxSplits) {
      s = models::inkling2::kInkling2DattnMaxSplits;
    }
    route.n_splits = s;
    return route;
  }
  const bool use_m1 = use_small || (n <= 8192U && head_dim % 2U == 0U);
  if (use_m1) {
    route.path = DattnRowsPath::kM1;
    std::uint32_t cps;
    if (use_small) {
      cps = (n + 15U) / 16U;
      if (cps < 1U) {
        cps = 1U;
      }
    } else if (group <= 4U && n >= 4608U) {
      cps = 2048U;
    } else {
      cps = 1024U;
    }
    std::uint32_t s = (n + cps - 1U) / cps;
    if (s < 1U) {
      s = 1U;
    }
    if (s > models::inkling2::kInkling2DattnMaxSplits) {
      s = models::inkling2::kInkling2DattnMaxSplits;
    }
    route.n_splits = s;
    return route;
  }
  throw std::runtime_error(
      "inkling2 decode rows: row routes to V5/V4/V3 (n > 8192); the rows "
      "launcher covers S2/M1/V6 only");
}
}  // namespace

void LaunchInkling2DecodeAttentionV2Rows(
    const float* q, std::uint32_t q_stride, const __half* k_base,
    const __half* v_base, const float* table, std::uint32_t table_stride,
    float* scores, std::uint32_t scores_stride,
    std::uint32_t scores_row_stride, float* out, std::uint32_t out_stride,
    float* partials, std::uint32_t partials_row_stride, std::uint32_t* done,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t pos0, std::uint32_t extent, std::uint32_t rows,
    hipStream_t stream, const float* gate, std::uint32_t gate_stride,
    std::int8_t* qs_rows, std::uint32_t qs_stride, float* ds_rows,
    std::uint32_t ds_stride, const __half* const* k_rows,
    const __half* const* v_rows, const std::uint32_t* pos_rows,
    const std::uint32_t* pos_host) {
  if (rows == 0 || rows > 8) {
    throw std::runtime_error("inkling2 decode rows: rows outside 1..8");
  }
  if (kv_heads == 0 || heads == 0 || heads % kv_heads != 0) {
    throw std::runtime_error(
        "inkling2 decode rows: heads must be a nonzero multiple of "
        "kv_heads");
  }
  const std::uint32_t group = heads / kv_heads;
  if (group == 0 || group > kV2MaxGroup) {
    throw std::runtime_error("inkling2 decode rows: group out of range");
  }
  if (head_dim == 0 || head_dim > kV2MaxHeadDim) {
    throw std::runtime_error("inkling2 decode rows: head_dim out of range");
  }
  if (heads > 24) {
    throw std::runtime_error("inkling2 decode rows: heads out of range");
  }
  if (plane_rows == 0 || (ring != 0 && window == 0)) {
    throw std::runtime_error("inkling2 decode rows: empty position range");
  }
  if (q == nullptr || k_base == nullptr || v_base == nullptr ||
      table == nullptr || scores == nullptr || out == nullptr ||
      partials == nullptr || done == nullptr) {
    throw std::runtime_error("inkling2 decode rows: null pointer");
  }
  const float inv_scale =
      1.0F / std::sqrt(static_cast<float>(head_dim));
  // One launch per maximal consecutive same-path run of rows (positions are
  // monotonic, so at most one S2/M1 group plus one V6 group can occur).
  // Cross-session rows carry their own positions, which may be out of order,
  // so routing reads the host position array when one is supplied.
  auto pos_at = [&](std::uint32_t i) {
    return pos_host != nullptr ? pos_host[i] : pos0 + i;
  };
  std::uint32_t r = 0;
  while (r < rows) {
    DattnRowsRoute first =
        DattnV2RouteRow(pos_at(r), ring, window, plane_rows, group, head_dim);
    std::uint32_t run = 1;
    std::uint32_t s_max = first.n_splits;
    while (r + run < rows) {
      DattnRowsRoute next = DattnV2RouteRow(pos_at(r + run), ring, window,
                                           plane_rows, group, head_dim);
      if (next.path != first.path) {
        break;
      }
      if (next.n_splits > s_max) {
        s_max = next.n_splits;
      }
      ++run;
    }
    const dim3 grid(s_max, kv_heads, run);
    switch (first.path) {
      case DattnRowsPath::kS2:
        Inkling2DecodeAttentionV2SplitKernelS2Rows<<<grid, kV2MThreads, 0,
                                                    stream>>>(
            q, q_stride, k_base, v_base, table, table_stride, scores,
            scores_stride, scores_row_stride, out, out_stride, partials,
            partials_row_stride, done, rows, heads, group, head_dim,
            plane_rows, ring, window, pos0, extent, inv_scale, gate,
            gate_stride, r, DattnS2CellsPerSplit(), DattnS2SplitCap(),
            qs_rows, qs_stride, ds_rows, ds_stride, k_rows, v_rows, pos_rows);
        V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelS2Rows");
        break;
      case DattnRowsPath::kM1:
        Inkling2DecodeAttentionV2SplitKernelM1Rows<<<grid, kV2MThreads, 0,
                                                    stream>>>(
            q, q_stride, k_base, v_base, table, table_stride, scores,
            scores_stride, scores_row_stride, out, out_stride, partials,
            partials_row_stride, done, rows, heads, group, head_dim,
            plane_rows, ring, window, pos0, extent, inv_scale, gate,
            gate_stride, r, qs_rows, qs_stride, ds_rows, ds_stride, k_rows, v_rows, pos_rows);
        V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelM1Rows");
        break;
      case DattnRowsPath::kV6:
        Inkling2DecodeAttentionV2SplitKernelV6Rows<<<grid, kV4Threads, 0,
                                                    stream>>>(
            q, q_stride, k_base, v_base, table, table_stride, scores,
            scores_stride, scores_row_stride, out, out_stride, partials,
            partials_row_stride, done, rows, heads, group, head_dim,
            plane_rows, ring, window, pos0, extent, inv_scale, gate,
            gate_stride, r, qs_rows, qs_stride, ds_rows, ds_stride, k_rows, v_rows, pos_rows);
        V2CheckLaunch("Inkling2DecodeAttentionV2SplitKernelV6Rows");
        break;
    }
    r += run;
  }
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
