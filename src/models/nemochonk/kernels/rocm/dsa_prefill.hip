#include "src/core/amd/wmma.hpp"
#include <cstdlib>
#include "src/models/nemochonk/kernels/rocm/dsa_compact.hpp"
#include "src/models/nemochonk/kernels/rocm/dsa_prefill.hpp"

#include <cstddef>

// Tiled prefill for the DSA layers. The dense kernel runs 2 tokens x 16
// heads per block and walks 16-key tiles: QK^T and PV are raw f16 WMMA
// (f32 accumulate) with the Q and K/V fragments held in registers or
// loaded straight from the caches, scores meet in LDS, the online
// softmax is shared across the threads of a row, and each wave owns
// (row-tile, dim-tile) accumulator fragments across key tiles. The
// indexer scores
// kernel is the same GEMM shape over the 64 (token, head) rows of 16
// tokens, with the relu^1 + wI-weighted head combine in the epilogue; the
// top-k kernel radix-selects the top-2048 per query over the precomputed
// scores; the sparse kernel gathers the selected K/V rows once per token
// and shares them across all 16 heads.
namespace superroc::models::nemochonk::rocm {
namespace {

constexpr std::uint32_t kLanes = 32;
constexpr std::uint32_t kThreads = 256;
constexpr float kAttnScale = 1.0f / 16.0f;

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

/// The fragment's 16 halves = two 8-half LDS chunks; the chunk positions
/// are swizzled by row (the core kernel's `c ^ ((row >> 1) & 3)`), so a
/// wave's fragment reads cover all bank groups instead of one.
__device__ __forceinline__ int Swz(int row, int chunk) {
  return chunk ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int Swz2(int row, int chunk) {
  return chunk ^ (row & 1);
}

__device__ __forceinline__ v16h LdHalves(const __half* row_base, int chunk0,
                                         int row) {
  const int sw = Swz(row, chunk0);
  uint4 raw;
  __builtin_memcpy(&raw, row_base + sw * 8, 16);
  uint4 raw2;
  __builtin_memcpy(&raw2, row_base + Swz(row, chunk0 + 1) * 8, 16);
  v16h v;
  __builtin_memcpy(&v, &raw, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &raw2, 16);
  return v;
}

/// The same for 16-half (two-chunk) rows.
__device__ __forceinline__ v16h LdHalvesSwz2(const __half* row_base, int row) {
  uint4 raw;
  __builtin_memcpy(&raw, row_base + Swz2(row, 0) * 8, 16);
  uint4 raw2;
  __builtin_memcpy(&raw2, row_base + Swz2(row, 1) * 8, 16);
  v16h v;
  __builtin_memcpy(&v, &raw, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &raw2, 16);
  return v;
}

/// Stages one 8-half chunk of `row` into the swizzled slot.
__device__ __forceinline__ void StHalves(__half* row_base, int chunk,
                                         int row, const __half* src) {
  uint4 raw;
  __builtin_memcpy(&raw, src, 16);
  __builtin_memcpy(row_base + Swz(row, chunk) * 8, &raw, 16);
}

// ---------------------------------------------------------------------------
// Dense causal flash attention
// ---------------------------------------------------------------------------

constexpr std::uint32_t kDenseBlockTokens = 2;
constexpr std::uint32_t kDenseRows = kDenseBlockTokens * kDsaHeads;  // 32
constexpr std::uint32_t kKeyTile = 16;

__global__ void __launch_bounds__(kThreads) DsaPrefillDenseKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ out,
    std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t context) {
  // Per-quarter-K partial scores: each wave reduces one row tile over a
  // quarter of the head-dim steps; the softmax sums the four slots.
  __shared__ float s_s[4][kDenseRows][kKeyTile];
  __shared__ __half s_p[kDenseBlockTokens][kDsaHeads][kKeyTile];
  __shared__ float s_corr[kDenseRows];
  __shared__ float s_l[kDenseRows];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const std::uint32_t bx = blockIdx.x;

  // This wave's Q fragments: one 16-row tile (one token's heads) and 4
  // of the 16 dim steps, converted once for the whole key walk.
  const int rt_q = wave / 4;
  const int kc0 = (wave % 4) * 4;
  const std::uint32_t qt = bx * kDenseBlockTokens + rt_q;
  v16h qa[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int kc = kc0 + p;
    __half tmp[16];
    if (qt < tokens) {
      const float* src =
          q + (static_cast<std::size_t>(qt) * kDsaHeads + sub) * kDsaHeadDim +
                  kc * 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        tmp[i] = __float2half_rn(src[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        tmp[i] = __float2half_rn(0.0f);
      }
    }
    __builtin_memcpy(&qa[p], tmp, 32);
  }
  if (tid < static_cast<int>(kDenseRows)) {
    s_l[tid] = 0.0f;
    s_corr[tid] = 1.0f;
  }

  // Per-row online-softmax state, replicated over the row's threads.
  float m_run = -INFINITY;
  float l_run = 0.0f;
  // PV fragments of this wave's 4 (row tile, dim tile) pairs, live
  // across key tiles.
  v8f acc[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    acc[p] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  }

  // Every row attends from key 0 (causal from the sequence start), so
  // the tile walk always begins at the first tile; rows mask keys above
  // their own position.
  const std::uint32_t last_token =
      bx * kDenseBlockTokens + kDenseBlockTokens < tokens
          ? bx * kDenseBlockTokens + kDenseBlockTokens
          : tokens;
  const std::int32_t pos_last =
      static_cast<std::int32_t>(start_pos + last_token - 1);

  for (std::int32_t kt0 = 0; kt0 <= pos_last;
       kt0 += static_cast<std::int32_t>(kKeyTile)) {
    // The PV value fragments are gathered now so their latency overlaps
    // the QK and softmax phases instead of stalling the PV phase.
    __half bhv[4][16];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int dt = (wave * 4 + p) % 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::int32_t kpos = kt0 + i;
        const bool live =
            kpos >= 0 && kpos < static_cast<std::int32_t>(context);
        bhv[p][i] = live ? v_cache[static_cast<std::size_t>(kpos) *
                                       kDsaHeadDim +
                                   dt * 16 + sub]
                         : __float2half_rn(0.0f);
      }
    }

    const std::int32_t kkey = kt0 + sub;
    const bool kok =
        kkey >= 0 && kkey < static_cast<std::int32_t>(context);
    const __half* krow =
        k_cache + static_cast<std::size_t>(kok ? kkey : 0) * kDsaHeadDim;
    v8f cq = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int kc = kc0 + p;
      __half bh[16];
      if (kok) {
        __builtin_memcpy(bh, krow + kc * 16, 32);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          bh[i] = __float2half_rn(0.0f);
        }
      }
      v16h b;
      __builtin_memcpy(&b, bh, 32);
      cq = WmmaF16(qa[p], b, cq);
    }
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      s_s[wave % 4][rt_q * 16 + 2 * l + half][sub] = cq[l];
    }
    __syncthreads();

    // Online softmax, eight threads per row (two keys each) sharing the
    // max and weight sum through shuffles.
    {
      const int r = tid >> 3;
      const int qq = tid & 7;
      const std::uint32_t t = bx * kDenseBlockTokens + r / kDsaHeads;
      const std::int32_t pos =
          t < tokens ? static_cast<std::int32_t>(start_pos + t) : -1;
      const int rt = r / static_cast<int>(kDsaHeads);
      const int rl = r % static_cast<int>(kDsaHeads);
      float sv[2];
      float mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int j = qq * 2 + i;
        const std::int32_t kpos = kt0 + j;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          sum += s_s[w][r][j];
        }
        sv[i] = kpos <= pos ? sum * kAttnScale : -INFINITY;
        mx = fmaxf(mx, sv[i]);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 1));
      mx = fmaxf(mx, __shfl_xor(mx, 2));
      mx = fmaxf(mx, __shfl_xor(mx, 4));
      if (mx == -INFINITY) {
        // Nothing new for this row: keep the accumulator as it was.
        if (qq == 0) {
          s_corr[r] = 1.0f;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int j = qq * 2 + i;
          s_p[rt][rl][Swz2(rl, j / 8) * 8 + j % 8] =
              __float2half_rn(0.0f);
        }
      } else {
        const float nm = fmaxf(m_run, mx);
        const float corr = expf(m_run - nm);
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float w = expf(sv[i] - nm);
          sv[i] = w;
          part += w;
        }
        part += __shfl_xor(part, 1);
        part += __shfl_xor(part, 2);
        part += __shfl_xor(part, 4);
        const float ls = l_run * corr + part;
        if (qq == 0) {
          s_corr[r] = corr;
          s_l[r] = ls;
        }
        m_run = nm;
        l_run = ls;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int j = qq * 2 + i;
          s_p[rt][rl][Swz2(rl, j / 8) * 8 + j % 8] =
              __float2half_rn(sv[i]);
        }
      }
    }
    __syncthreads();

    // PV: each wave owns 4 (row tile, dim tile) fragments for good.
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int pair = wave * 4 + p;
      const int rt = pair / 16;
      const int dt = pair % 16;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[p][l] *= s_corr[rt * 16 + 2 * l + half];
      }
      const v16h a = LdHalvesSwz2(&s_p[rt][sub][0], sub);
      v16h b;
      __builtin_memcpy(&b, bhv[p], 32);
      acc[p] = WmmaF16(a, b, acc[p]);
    }
    // No barrier here: the next tile's shared writes are ordered after
    // this tile's reads by the two barriers inside the tile.
  }

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int pair = wave * 4 + p;
    const int rt = pair / 16;
    const int dt = pair % 16;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int row = rt * 16 + 2 * l + half;
      const std::uint32_t t = bx * kDenseBlockTokens + row / kDsaHeads;
      if (t < tokens) {
        const float denom = s_l[row];
        out[(t * kDsaHeads + row % kDsaHeads) * kDsaHeadDim + dt * 16 + sub] =
            denom > 0.0f ? acc[p][l] / denom : 0.0f;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Indexer scores
// ---------------------------------------------------------------------------

constexpr std::uint32_t kIdxBlockTokens = 16;
constexpr std::uint32_t kIdxRows = kIdxBlockTokens * kDsaIndexerHeads;  // 64
/// Keys one block walks: the query tile is staged once and reused for
/// every 16-key tile of the chunk instead of once per tile.
constexpr std::uint32_t kIdxKeysPerBlock = 1024;

__global__ void __launch_bounds__(kThreads) DsaIndexerScoresKernel(
    const float* __restrict__ q_index, const float* __restrict__ weights,
    const __half* __restrict__ key_cache, float* __restrict__ scores,
    std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t context,
    bool topk_only) {
  __shared__ float s_s[2][kIdxRows][kKeyTile];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const std::uint32_t bx = blockIdx.x;
  const std::uint32_t chunk = blockIdx.y * kIdxKeysPerBlock;
  const std::uint32_t chunk_end =
      chunk + kIdxKeysPerBlock < context ? chunk + kIdxKeysPerBlock
                                         : context;

  // A chunk past the last query position of the block is all future
  // keys: fill the causal -inf directly and skip the GEMM.
  const std::uint32_t last_t = tokens - 1 < bx * kIdxBlockTokens +
                                                kIdxBlockTokens - 1
                                   ? tokens - 1
                                   : bx * kIdxBlockTokens +
                                         kIdxBlockTokens - 1;
  if (topk_only && (start_pos + last_t < kDsaTopK ||
                    chunk > start_pos + last_t)) return;
  if (chunk > start_pos + last_t) {
    for (std::uint32_t idx = tid;
         idx < kIdxBlockTokens * (chunk_end - chunk); idx += kThreads) {
      const std::uint32_t tt = idx / (chunk_end - chunk);
      const std::uint32_t j = idx % (chunk_end - chunk);
      const std::uint32_t t = bx * kIdxBlockTokens + tt;
      if (t < tokens) {
        scores[static_cast<std::size_t>(t) * context + chunk + j] =
            -INFINITY;
      }
    }
    return;
  }

  // This wave's Q fragments: one 16-row tile of (token, head) rows and
  // 4 of the 8 dim steps, converted once for the whole chunk. The K
  // fragments are loaded straight from the key cache per tile.
  const int rt_q = wave / 2;
  const int kc0 = (wave % 2) * 4;
  const std::uint32_t qrow =
      bx * kIdxRows + static_cast<std::uint32_t>(rt_q * 16 + sub);
  const std::uint32_t qt = qrow / kDsaIndexerHeads;
  v16h qa[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int kc = kc0 + p;
    __half tmp[16];
    if (qt < tokens) {
      const float* src =
          q_index + static_cast<std::size_t>(qrow) * kDsaIndexerDim + kc * 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        tmp[i] = __float2half_rn(src[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        tmp[i] = __float2half_rn(0.0f);
      }
    }
    __builtin_memcpy(&qa[p], tmp, 32);
  }
  for (std::uint32_t kt0 = chunk; kt0 < chunk_end; kt0 += kKeyTile) {
    if (kt0 > start_pos + last_t) {
      if (topk_only) break;
      const std::uint32_t tt = tid / kKeyTile;
      const std::uint32_t j = tid % kKeyTile;
      const std::uint32_t t = bx * kIdxBlockTokens + tt;
      if (t < tokens && kt0 + j < context) {
        scores[static_cast<std::size_t>(t) * context + kt0 + j] = -INFINITY;
      }
      continue;
    }
  // 64 rows x 16 keys, k = 128 in 8 steps: each wave owns one row tile
  // and 4 of the 8 chunks, accumulating in registers.
  const std::uint32_t kpos = kt0 + static_cast<std::uint32_t>(sub);
  const bool ok = kpos < context;
  const __half* krow =
      key_cache + static_cast<std::size_t>(ok ? kpos : 0) * kDsaIndexerDim;
  v8f cq = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int kc = kc0 + p;
    __half bh[16];
    if (ok) {
      __builtin_memcpy(bh, krow + kc * 16, 32);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        bh[i] = __float2half_rn(0.0f);
      }
    }
    v16h b;
    __builtin_memcpy(&b, bh, 32);
    cq = WmmaF16(qa[p], b, cq);
  }
#pragma unroll
  for (int l = 0; l < 8; ++l) {
    s_s[wave % 2][rt_q * 16 + 2 * l + half][sub] = cq[l];
  }
  __syncthreads();

  // Combine the four indexer heads: score = sum_h w[h] * relu(dot).
  const std::uint32_t tt = tid / kKeyTile;       // token in block
  const std::uint32_t j = tid % kKeyTile;        // key in tile
  const std::uint32_t t = bx * kIdxBlockTokens + tt;
  if (t < tokens && kt0 + j < context) {
    float s = 0.0f;
#pragma unroll
    for (std::uint32_t h = 0; h < kDsaIndexerHeads; ++h) {
      s += weights[static_cast<std::size_t>(t) * kDsaIndexerHeads + h] *
           fmaxf(s_s[0][tt * kDsaIndexerHeads + h][j] +
                     s_s[1][tt * kDsaIndexerHeads + h][j],
                 0.0f);
    }
    scores[static_cast<std::size_t>(t) * context + kt0 + j] =
        kt0 + j <= start_pos + t ? s : -INFINITY;
  }
  __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Top-k over the precomputed scores
// ---------------------------------------------------------------------------

/// One block per query: a radix select over the score keys. Four passes
/// histogram one key byte at a time (most significant first) in shared
/// memory; each pass keeps the byte that holds the keep-th key and
/// discards the bytes above it from the count still wanted. The result
/// is the exact threshold key: every key above it is kept, plus as many
/// keys equal to it as the list still needs (ties in position order). A final
/// pass emits the winners in stable order.
template<bool Split>
__global__ void __launch_bounds__(kThreads) DsaIndexerTopkKernel(
    const float* __restrict__ scores, std::int32_t* __restrict__ index_out,
    std::int32_t* __restrict__ count_out, std::uint32_t tokens,
    std::uint32_t start_pos, std::uint32_t context) {
  static_assert(kThreads == 256);
  // Shard the high-contention exponent histogram across 8 lanes.
  __shared__ unsigned shards[Split ? kThreads * 8 : 1];
  __shared__ unsigned tails[8];
  __shared__ std::uint32_t s_bins[kThreads];
  __shared__ std::uint32_t s_bstar;
  __shared__ std::uint32_t s_prefix;
  __shared__ std::uint32_t s_want;

  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::int32_t pos = static_cast<std::int32_t>(start_pos + t);
  const std::uint32_t n =
      pos + 1 < static_cast<std::int32_t>(context)
          ? static_cast<std::uint32_t>(pos + 1)
          : context;
  const std::uint32_t keep = n < kDsaTopK ? n : kDsaTopK;
  const float* row = scores + static_cast<std::size_t>(t) * context;
  std::int32_t* out_row =
      index_out + static_cast<std::size_t>(t) * kDsaTopK;
  if (keep >= n) {
    for (std::uint32_t j = tid; j < n; j += kThreads) {
      out_row[j] = static_cast<std::int32_t>(j);
    }
    if (tid == 0) {
      count_out[t] = static_cast<std::int32_t>(n);
    }
    return;
  }
  if (tid == 0) {
    s_prefix = 0;
    s_want = keep;
  }
  __syncthreads();
  std::uint32_t prefix = 0;
  std::uint32_t want = keep;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if constexpr (Split) {
      if (shift >= 16) {
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) shards[tid + w * kThreads] = 0;
      }
    }
    s_bins[tid] = 0;
    if (tid == 0) {
      s_bstar = 0;
    }
    __syncthreads();
    for (std::uint32_t j = tid; j < n; j += kThreads) {
      const std::uint32_t key = ScoreKey(row[j]);
      if (shift == 24 || (key >> (shift + 8)) == prefix) {
        const auto bin = (key >> shift) & 0xFFu;
        if (Split && shift >= 16)
          atomicAdd(&shards[bin * 8 + (tid & 7)], 1u);
        else
          atomicAdd(&s_bins[bin], 1u);
      }
    }
    __syncthreads();
    if constexpr (Split) {
      const unsigned lane = tid & 31, wave = tid >> 5;
      unsigned sum = s_bins[tid];
      if (shift >= 16) {
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) sum += shards[tid * 8 + w];
      }
      // The rank above each bin is its wave suffix plus later wave totals.
#pragma unroll
      for (unsigned d = 1; d < 32; d <<= 1) {
        const unsigned next = __shfl_down(sum, d, 32);
        if (lane + d < 32) sum += next;
      }
      if (!lane) tails[wave] = sum;
      __syncthreads();
#pragma unroll
      for (unsigned w = 1; w < 8; ++w)
        if (w > wave) sum += tails[w];
      s_bins[tid] = sum;
      __syncthreads();
    } else {
      // Inclusive suffix sums: s_bins[b] ends as the count at byte b or
      // above, within the prefix-matching subset.
      for (std::uint32_t offset = 1; offset < kThreads; offset <<= 1) {
        const std::uint32_t add =
            tid + offset < kThreads ? s_bins[tid + offset] : 0u;
        __syncthreads();
        s_bins[tid] += add;
        __syncthreads();
      }
    }
    if (s_bins[tid] >= want) {
      atomicMax(&s_bstar, tid);
    }
    __syncthreads();
    if (tid == 0) {
      const std::uint32_t bstar = s_bstar;
      const std::uint32_t above =
          bstar + 1 < kThreads ? s_bins[bstar + 1] : 0u;
      s_want = want - above;
      s_prefix = (prefix << 8) | bstar;
    }
    __syncthreads();
    want = s_want;
    prefix = s_prefix;
    __syncthreads();
  }
  if (tid == 0) count_out[t] = static_cast<std::int32_t>(keep);
  DsaCompact<kThreads, 0>(row, n, prefix, keep, want, out_row);
}

// ---------------------------------------------------------------------------
// Sparse attention over gathered rows
// ---------------------------------------------------------------------------

/// Two tokens per block: each token's 16 query heads form one WMMA
/// row tile, so every gathered K/V row serves all of its token's heads
/// at once. The Q fragments live in registers across the whole key
/// walk and the K/V fragments are loaded straight from the caches (the
/// fragment element order is the natural row order the staged loads
/// restore), so shared memory only carries the score partials and the
/// softmax weights. Key tiles of 16 walk both tokens' index lists in
/// lockstep; eight threads per head share the online softmax.
template<bool WaveKeys>
__global__ void __launch_bounds__(kThreads) DsaPrefillSparseKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const std::int32_t* __restrict__ index_out,
    const std::int32_t* __restrict__ count_out, float* __restrict__ out,
    std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t context) {
  __shared__ float s_s[4][kDenseRows][kKeyTile];
  __shared__ __half s_p[kDenseBlockTokens][kDsaHeads][kKeyTile];
  __shared__ float s_corr[kDenseRows];
  __shared__ float s_l[kDenseRows];
  __shared__ std::int32_t s_idx[kDenseBlockTokens][kKeyTile];
  // The tile's gathered V rows, staged with wide loads; the PV
  // fragments are then read from here instead of scalar global loads.
  __shared__ __attribute__((aligned(16)))
  __half s_v[kDenseBlockTokens][kKeyTile][kDsaHeadDim];

  const std::uint32_t t0 = blockIdx.x * kDenseBlockTokens;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;

  int n_tok[2];
  std::int32_t pos_tok[2];
  const std::int32_t* list_tok[2];
#pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
    const std::uint32_t t = t0 + rt;
    int n = t < tokens ? count_out[t] : 0;
    n = n < 0 ? 0 : n;
    n = n > static_cast<int>(kDsaTopK) ? static_cast<int>(kDsaTopK) : n;
    n_tok[rt] = n;
    pos_tok[rt] = static_cast<std::int32_t>(start_pos + t);
    list_tok[rt] = index_out + static_cast<std::size_t>(t) * kDsaTopK;
  }
  const int n_max = n_tok[0] > n_tok[1] ? n_tok[0] : n_tok[1];

  // This wave's Q fragments: one token's 16 heads and 4 of the 16 dim
  // steps, converted once and reused for every key tile.
  const int rt_q = wave / 4;
  const int kc0 = (wave % 4) * 4;
  const std::uint32_t qt = t0 + rt_q;
  v16h qa[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int kc = kc0 + p;
    __half tmp[16];
    if (qt < tokens) {
      const float* src =
          q + (static_cast<std::size_t>(qt) * kDsaHeads + sub) * kDsaHeadDim +
                  kc * 16;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        tmp[i] = __float2half_rn(src[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        tmp[i] = __float2half_rn(0.0f);
      }
    }
    __builtin_memcpy(&qa[p], tmp, 32);
  }
  if (tid < static_cast<int>(kDenseRows)) {
    s_l[tid] = 0.0f;
    s_corr[tid] = 1.0f;
  }

  float m_run = -INFINITY;
  float l_run = 0.0f;
  v8f acc[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    acc[p] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  }

  for (int base = 0; base < n_max; base += static_cast<int>(kKeyTile)) {
    // A wave owns the same token for QK, the eight-lane softmax and PV.
    // Replicate its tile's indices in lanes 0..15 and 16..31. Each wave
    // stages four entire V rows for its own token, one row per iteration.
    static_assert(kThreads == 256 && kKeyTile == 16 && kDsaHeadDim == 256);
    std::int32_t j;
    if constexpr (WaveKeys) {
      j = base + sub < n_tok[rt_q] ? list_tok[rt_q][base + sub] : -1;
    } else {
      if (tid < 2 * static_cast<int>(kKeyTile)) {
        const int rt = tid >> 4;
        const int i = tid & 15;
        s_idx[rt][i] = base + i < n_tok[rt] ? list_tok[rt][base + i] : -1;
      }
      __syncthreads();
      j = s_idx[rt_q][sub];
    }

    for (std::uint32_t idx = tid;
         idx < kDenseBlockTokens * kKeyTile * (kDsaHeadDim / 8);
         idx += kThreads) {
      const std::uint32_t rt = WaveKeys ? rt_q : idx / (kKeyTile * (kDsaHeadDim / 8));
      const std::uint32_t rem = idx % (kKeyTile * (kDsaHeadDim / 8));
      const std::uint32_t key = WaveKeys ? (wave % 4) + 4 * (idx / kThreads)
                                         : rem / (kDsaHeadDim / 8);
      const std::uint32_t c = rem % (kDsaHeadDim / 8);
      const std::int32_t ji = WaveKeys ? __shfl(j, key, 32) : s_idx[rt][key];
      const bool live = ji >= 0 && ji <= pos_tok[rt] &&
                        ji < static_cast<std::int32_t>(context);
      if (live) {
        __builtin_memcpy(&s_v[rt][key][c * 8],
                         v_cache + static_cast<std::size_t>(ji) * kDsaHeadDim +
                             c * 8,
                         16);
      } else {
        __half z[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          z[i] = __float2half_rn(0.0f);
        }
        __builtin_memcpy(&s_v[rt][key][c * 8], z, 16);
      }
    }
    // With wave-local indices, one barrier covers both V and the QK
    // partials. Load V before the softmax barrier so the next iteration
    // may overwrite it immediately after PV reads its register fragments.
    __half bhv[4][16];
    auto read_v = [&]() {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int pair = wave * 4 + p;
        const int rt = pair / 16;
        const int dt = pair % 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          bhv[p][i] = s_v[rt][i][dt * 16 + sub];
        }
      }
    };
    if constexpr (!WaveKeys) {
      __syncthreads();
      read_v();
    }

    const bool ok = j >= 0 && j <= pos_tok[rt_q] &&
                    j < static_cast<std::int32_t>(context);
    const __half* krow =
        k_cache + static_cast<std::size_t>(ok ? j : 0) * kDsaHeadDim;
    v8f cq = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int kc = kc0 + p;
      __half bh[16];
      if (ok) {
        __builtin_memcpy(bh, krow + kc * 16, 32);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          bh[i] = __float2half_rn(0.0f);
        }
      }
      v16h b;
      __builtin_memcpy(&b, bh, 32);
      cq = WmmaF16(qa[p], b, cq);
    }
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      s_s[wave % 4][rt_q * 16 + 2 * l + half][sub] = cq[l];
    }
    __syncthreads();

    if constexpr (WaveKeys) read_v();

    // Online softmax, eight threads per head (two keys each) sharing
    // the max and weight sum through shuffles.
    {
      const int r = tid >> 3;
      const int qq = tid & 7;
      const int rt = r >> 4;
      const int rl = r & 15;
      const std::int32_t pos = pos_tok[rt];
      float sv[2];
      float mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int jj = qq * 2 + i;
        const std::int32_t kpos = WaveKeys ? __shfl(j, jj, 32) : s_idx[rt][jj];
        const bool live = kpos >= 0 && kpos <= pos &&
                          kpos < static_cast<std::int32_t>(context);
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          sum += s_s[w][r][jj];
        }
        sv[i] = live ? sum * kAttnScale : -INFINITY;
        mx = fmaxf(mx, sv[i]);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 1));
      mx = fmaxf(mx, __shfl_xor(mx, 2));
      mx = fmaxf(mx, __shfl_xor(mx, 4));
      if (mx == -INFINITY) {
        if (qq == 0) {
          s_corr[r] = 1.0f;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int jj = qq * 2 + i;
          s_p[rt][rl][Swz2(rl, jj / 8) * 8 + jj % 8] =
              __float2half_rn(0.0f);
        }
      } else {
        const float nm = fmaxf(m_run, mx);
        const float corr = expf(m_run - nm);
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float w = expf(sv[i] - nm);
          sv[i] = w;
          part += w;
        }
        part += __shfl_xor(part, 1);
        part += __shfl_xor(part, 2);
        part += __shfl_xor(part, 4);
        const float ls = l_run * corr + part;
        if (qq == 0) {
          s_corr[r] = corr;
          s_l[r] = ls;
        }
        m_run = nm;
        l_run = ls;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int jj = qq * 2 + i;
          s_p[rt][rl][Swz2(rl, jj / 8) * 8 + jj % 8] =
              __float2half_rn(sv[i]);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int pair = wave * 4 + p;
      const int rt = pair / 16;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[p][l] *= s_corr[rt * 16 + 2 * l + half];
      }
      const v16h a = LdHalvesSwz2(&s_p[rt][sub][0], sub);
      v16h b;
      __builtin_memcpy(&b, bhv[p], 32);
      acc[p] = WmmaF16(a, b, acc[p]);
    }
    // The next QK barrier protects s_p and s_corr from reuse. The last
    // PV only reads s_l, written before the softmax barrier.
    if constexpr (!WaveKeys) __syncthreads();
  }
  if (n_max == 0) __syncthreads();

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int pair = wave * 4 + p;
    const int rt = pair / 16;
    const int dt = pair % 16;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int row = rt * 16 + 2 * l + half;
      const std::uint32_t t = t0 + row / kDsaHeads;
      if (t < tokens) {
        const float denom = s_l[row];
        out[(t * kDsaHeads + row % kDsaHeads) * kDsaHeadDim + dt * 16 + sub] =
            denom > 0.0f ? acc[p][l] / denom : 0.0f;
      }
    }
  }
}

/// Raw WMMA fragment dump for the layout probe: lane reads 16 halves of
/// `a` and 16 halves of `b` exactly as the kernels' fragment loads do,
/// runs one f16 WMMA, and writes its 8 raw f32 accumulator values.
__global__ void __launch_bounds__(kThreads) DsaWmmaProbeKernel(
    const __half* __restrict__ a, const __half* __restrict__ b,
    float* __restrict__ frags) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid >= 32) {
    return;
  }
  const int sub = tid & 15;
  v16h va;
  __builtin_memcpy(&va, a + sub * 16, 32);
  v16h vb;
  __builtin_memcpy(&vb, b + sub * 16, 32);
  v8f c = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  c = WmmaF16(va, vb, c);
#pragma unroll
  for (int l = 0; l < 8; ++l) {
    frags[tid * 8 + l] = c[l];
  }
}

bool Launched(hipError_t error) { return error == hipSuccess; }

}  // namespace

bool DsaPrefillWmmaProbe(const __half* a, const __half* b, float* frags,
                         hipStream_t stream) {
  if (a == nullptr || b == nullptr || frags == nullptr) {
    return false;
  }
  hipLaunchKernelGGL(DsaWmmaProbeKernel, dim3(1), dim3(kThreads), 0, stream,
                     a, b, frags);
  return Launched(hipGetLastError());
}

bool DsaPrefillAttentionDense(const float* q, const __half* k_cache,
                              const __half* v_cache, float* out,
                              std::uint32_t tokens, std::uint32_t start_pos,
                              std::uint32_t context, hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      out == nullptr || context == 0) {
    return false;
  }
  if (static_cast<std::uint64_t>(start_pos) + tokens > context) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  const dim3 grid((tokens + kDenseBlockTokens - 1) / kDenseBlockTokens);
  hipLaunchKernelGGL(DsaPrefillDenseKernel, grid, dim3(kThreads), 0, stream, q,
                     k_cache, v_cache, out, tokens, start_pos, context);
  return Launched(hipGetLastError());
}

bool DsaPrefillIndexerScores(const float* q_index, const float* weights,
                             const __half* key_cache, float* scores,
                             std::uint32_t tokens, std::uint32_t start_pos,
                             std::uint32_t context, hipStream_t stream,
                             bool topk_only) {
  if (q_index == nullptr || weights == nullptr || key_cache == nullptr ||
      scores == nullptr || context == 0) {
    return false;
  }
  if (static_cast<std::uint64_t>(start_pos) + tokens > context) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  const dim3 grid((tokens + kIdxBlockTokens - 1) / kIdxBlockTokens,
                  (context + kIdxKeysPerBlock - 1) / kIdxKeysPerBlock);
  hipLaunchKernelGGL(DsaIndexerScoresKernel, grid, dim3(kThreads), 0, stream,
                     q_index, weights, key_cache, scores, tokens, start_pos,
                     context, topk_only);
  return Launched(hipGetLastError());
}

bool DsaPrefillIndexerTopk(const float* scores, std::int32_t* index_out,
                           std::int32_t* count_out, std::uint32_t tokens,
                           std::uint32_t start_pos, std::uint32_t context,
                           hipStream_t stream) {
  if (scores == nullptr || index_out == nullptr || count_out == nullptr ||
      context == 0) {
    return false;
  }
  if (static_cast<std::uint64_t>(start_pos) + tokens > context) {
    return false;
  }
  if (context <= kDsaTopK) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  static const bool split = [] {
    const char* v = std::getenv("SUPERROC_NEMO_SHARD_TOPK");
    return v && v[0] == '1' && !v[1];
  }();
  if (split) {
    DsaIndexerTopkKernel<true><<<tokens, kThreads, 0, stream>>>(
        scores, index_out, count_out, tokens, start_pos, context);
  } else {
    DsaIndexerTopkKernel<false><<<tokens, kThreads, 0, stream>>>(
        scores, index_out, count_out, tokens, start_pos, context);
  }
  return Launched(hipGetLastError());
}

bool DsaPrefillIndexerSelect(const float* q_index, const float* weights,
                             const __half* key_cache, float* work,
                             std::size_t room, std::int32_t* index_out,
                             std::int32_t* count_out, std::uint32_t tokens,
                             std::uint32_t start_pos, std::uint32_t context,
                             hipStream_t stream, bool topk_only) {
  if (context == 0 || room / context < kIdxBlockTokens) {
    return false;
  }
  const auto fit =
      static_cast<std::uint32_t>(std::min<std::size_t>(room / context, tokens) /
                                 kIdxBlockTokens * kIdxBlockTokens);
  const std::uint32_t rows = fit == 0 ? tokens : fit;
  for (std::uint32_t at = 0; at < tokens;) {
    const std::uint32_t n = std::min(rows, tokens - at);
    const std::uint32_t start = start_pos + at;
    // Keys after the block's last row are never read. The top-k step wants
    // more keys than it keeps.
    const std::uint32_t seen =
        std::min(context, std::max(start + n, kDsaTopK + 1));
    if (!DsaPrefillIndexerScores(
            q_index + static_cast<std::size_t>(at) * kDsaIndexerHeads *
                          kDsaIndexerDim,
            weights + static_cast<std::size_t>(at) * kDsaIndexerHeads,
            key_cache, work, n, start, seen, stream, topk_only) ||
        !DsaPrefillIndexerTopk(
            work, index_out + static_cast<std::size_t>(at) * kDsaTopK,
            count_out + at, n, start, seen, stream)) {
      return false;
    }
    at += n;
  }
  return true;
}

bool DsaPrefillAttentionSparse(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::int32_t* index_out, const std::int32_t* count_out, float* out,
    std::uint32_t tokens, std::uint32_t start_pos, std::uint32_t context,
    hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      index_out == nullptr || count_out == nullptr || out == nullptr ||
      context == 0) {
    return false;
  }
  if (static_cast<std::uint64_t>(start_pos) + tokens > context) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  static const bool wave_keys = [] {
    const char* v = std::getenv("SUPERROC_NEMO_WAVE_KEYS");
    return v && v[0] == '1' && !v[1];
  }();
  const dim3 grid((tokens + kDenseBlockTokens - 1) / kDenseBlockTokens);
  if (wave_keys) {
    DsaPrefillSparseKernel<true><<<grid, kThreads, 0, stream>>>(
        q, k_cache, v_cache, index_out, count_out, out, tokens, start_pos,
        context);
  } else {
    DsaPrefillSparseKernel<false><<<grid, kThreads, 0, stream>>>(
        q, k_cache, v_cache, index_out, count_out, out, tokens, start_pos,
        context);
  }
  return Launched(hipGetLastError());
}

}  // namespace superroc::models::nemochonk::rocm
