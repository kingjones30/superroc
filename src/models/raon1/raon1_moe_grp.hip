// raon1_moe_grp.hip — the prompt pass's routed experts as device-grouped
// W8A8 int8-WMMA GEMMs on the Q8_0 artifact (SUPERROC_RAON1_PF_MOE_GRP=1).
//
// This is Ling's grouped route (src/models/ling3/kernels/ling3_wmma.hip,
// k_wmma_grp<64,16,4,4,1,64>) with a block_q8_0 weight fetch in place of the
// ROCmFP4 nibble decode; every other part — the grouping contract
// (ling3_moe_group_batch), the tiled Q8_1 activation layout
// (ling3_wmma_quant), the LDS staging, the wave64 WMMA builtin, the
// lane-ownership epilogue and the per-32-block float accumulation — is
// Ling's, unchanged. It is declared in raon1_kernels.hpp.
//
// Why a new file: raon1_kernels.hip compiles without the wavefrontsize64
// target feature and holds no WMMA; this file needs -mwavefrontsize64 for
// __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64 on gfx1151 (the same per-source
// flag ling3_wmma.hip carries). Nothing else in the raon1 package changes.
//
// Q8_0 weight layout (block_q8_0, 34 bytes): bytes 0..1 are the fp16 block
// scale d, bytes 2..17 the int8 values of elements 0..15, bytes 18..33 the
// int8 values of elements 16..31. Both 16-element halves share d, so the
// per-half epilogue terms both carry dw = d and the sum is d * dx * (c0 + c1)
// over the 32-block. The exact-fp32 path in the tree decodes the same bytes
// in the same element order, so the only numeric difference is the Q8_1
// activation quantisation this switch accepts.
//
// Discipline kept from Ling:
//   * weight loads never leave their row: the row is clamped to n-1 and the
//     k-block to num_kb-1, and an out-of-range block's scale is multiplied
//     by zero (bit-identical to zero-filling the operands);
//   * the 16-byte qs load is a memcpy from inside a 34-byte block;
//   * activation bytes are the tiles the quantiser wrote (the grid is exactly
//     the per-group tile counts);
//   * y writes are (slot, row) inside the group only, when y_scale is null
//     the top-6 weight is applied later by moe_sum_batch exactly as today.
// Determinism: int32 WMMA dot + one k-ascending float += per 32-block per
// output element, no atomics; the same binary reproduces the same bytes.

#include "src/core/amd/wmma.hpp"
#include "src/models/raon1/raon1_kernels.hpp"
#include "src/models/ling3/kernels/ling3_wmma.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/hip_launch_check.hpp"

namespace superroc::models::raon1::gpu {
namespace {

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;

constexpr int kActTileBytes = LING3_WMMA_ACT_TILE_BYTES;
constexpr int kActScaleOffset = 512;

// ---------------------------------------------------------------------------
// Q8_0 -> int8 decode of one 16-element sub-block (see the file header).
// `sub16` indexes 16-element sub-blocks of the row; sub16 & 1 selects the
// half. The 16-byte qs load is a memcpy from inside the 34-byte block and
// cannot walk off the row.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q8_0_sub16(const uint8_t* __restrict__ row,
                                           int sub16, int32x4_t& q,
                                           float& scale) {
  const int b = sub16 >> 1;
  const int half = sub16 & 1;
  const uint8_t* blk = row + static_cast<size_t>(b) * 34;
  __half d;
  __builtin_memcpy(&d, blk, sizeof(__half));
  scale = __half2float(d);
  __builtin_memcpy(&q, blk + 2 + half * 16, 16);
}

// ---------------------------------------------------------------------------
// Q4_K decode of one 32-element sub-block (block 256 = 8 sub-blocks of 32;
// fp16 d and dmin, 6-bit scale sc and min m per sub-block, unsigned 4-bit q):
// w = d * sc * q - dmin * m. The caller passes kb, the 32-wide K index;
// block = kb / 8, sub = kb % 8. The 32 codes are the low or high nibbles of
// the pair's 32 bytes, staged as unsigned bytes 0..15 for the integer WMMA,
// exactly as the ROCmFP4 nibble path stages its operands. The scale helper
// mirrors the qwen decoder and the CPU oracle.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q4k_scales(const uint8_t* __restrict__ packed,
                                           int sub, uint8_t& sc,
                                           uint8_t& m) {
  if (sub < 4) {
    sc = packed[sub] & 0x3FU;
    m = packed[sub + 4] & 0x3FU;
    return;
  }
  sc = static_cast<uint8_t>((packed[sub + 4] & 0x0FU) |
                            ((packed[sub - 4] >> 6U) << 4U));
  m = static_cast<uint8_t>((packed[sub + 4] >> 4U) |
                           ((packed[sub] >> 6U) << 4U));
}

__device__ __forceinline__ void q4k_sub32(const uint8_t* __restrict__ row,
                                          int kb, int32x4_t& q0,
                                          int32x4_t& q1, float& scale,
                                          float& offset) {
  const int block = kb >> 3;
  const int sub = kb & 7;
  const uint8_t* blk = row + static_cast<size_t>(block) * 144;
  __half d_raw;
  __half dmin_raw;
  __builtin_memcpy(&d_raw, blk, sizeof(__half));
  __builtin_memcpy(&dmin_raw, blk + 2, sizeof(__half));
  const float d = __half2float(d_raw);
  const float dmin = __half2float(dmin_raw);
  uint8_t sc = 0;
  uint8_t m = 0;
  q4k_scales(blk + 4, sub, sc, m);
  scale = d * static_cast<float>(sc);
  offset = dmin * static_cast<float>(m);
  const int pair = sub >> 1;
  const bool high = (sub & 1) != 0;
  const uint8_t* qs = blk + 16 + static_cast<size_t>(pair) * 32;
  uint32_t packed[8];
  __builtin_memcpy(packed, qs, 32);
  uint32_t w0[4];
  uint32_t w1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = packed[i] & 0x0F0F0F0FU;
    const uint32_t hi = (packed[i] >> 4U) & 0x0F0F0F0FU;
    const uint32_t v = high ? hi : lo;
    w0[i] = v;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = packed[4 + i] & 0x0F0F0F0FU;
    const uint32_t hi = (packed[4 + i] >> 4U) & 0x0F0F0F0FU;
    const uint32_t v = high ? hi : lo;
    w1[i] = v;
  }
  __builtin_memcpy(&q0, w0, 16);
  __builtin_memcpy(&q1, w1, 16);
}

// ---------------------------------------------------------------------------
// Q5_0 decode of one 32-element block (fp16 d, 4 high-bit bytes, 16 low
// nibbles): value = d * (q - 16) with q 0..31. The codes are staged unsigned
// (0..31, positive in both signed and unsigned int8) and the 16 * sum(x)
// term is subtracted in the epilogue, so no signedness assumption on the
// WMMA builtin is needed: dot = d * dx * (sum(q * x) - 16 * sum(x)).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q5_0_sub32(const uint8_t* __restrict__ row,
                                           int kb, int32x4_t& q0,
                                           int32x4_t& q1, float& scale) {
  const uint8_t* blk = row + static_cast<size_t>(kb) * 22;
  __half d_raw;
  __builtin_memcpy(&d_raw, blk, sizeof(__half));
  scale = __half2float(d_raw);
  uint32_t qh_bits = 0;
  __builtin_memcpy(&qh_bits, blk + 2, 4);
  uint8_t qs[16];
  __builtin_memcpy(qs, blk + 6, 16);
  uint8_t b0[16];
  uint8_t b1[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int hi0 = static_cast<int>((qh_bits >> j) & 1U) << 4;
    const int hi1 = static_cast<int>((qh_bits >> (j + 16)) & 1U) << 4;
    const int lo0 = qs[j] & 0x0FU;
    const int lo1 = (qs[j] >> 4) & 0x0FU;
    b0[j] = static_cast<uint8_t>(lo0 | hi0);
    b1[j] = static_cast<uint8_t>(lo1 | hi1);
  }
  __builtin_memcpy(&q0, b0, 16);
  __builtin_memcpy(&q1, b1, 16);
}

// ---------------------------------------------------------------------------
// Q6_K decode of one 32-element sub-block (block 256 = 8 sub-blocks of 32;
// 210-byte block: ql[128] low nibbles, qh[64] high 2 bits, 16 int8 scales,
// fp16 d at byte 208): w = d * scales[si] * (q - 32), q staged unsigned
// 0..63. The two 16-element halves of a 32-block carry different scales
// (scale index (half * 8) + (segment * 2) + half_id), so both are decoded
// here and the epilogue keeps the per-half (scale, activation-sum) pair:
// dot = d*sc0*(sum(q0*x0) - 32*sum(x0)) + d*sc1*(sum(q1*x1) - 32*sum(x1)).
// Mirrors the exact path's DecodeQuantSub16 kQ6_K case element for element.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q6k_sub32(const uint8_t* __restrict__ row,
                                          int kb, int32x4_t& q0,
                                          int32x4_t& q1, float& dw0,
                                          float& dw1) {
  const int block = kb >> 3;
  const int sub = kb & 7;
  const int half = sub >> 2;
  const int seg = sub & 3;
  const uint8_t* blk = row + static_cast<size_t>(block) * 210;
  __half d_raw;
  __builtin_memcpy(&d_raw, blk + 208, sizeof(__half));
  const float d = __half2float(d_raw);
  const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
  dw0 = d * static_cast<float>(scales[(half * 8) + (seg * 2)]);
  dw1 = d * static_cast<float>(scales[(half * 8) + (seg * 2) + 1]);
  const uint8_t* ql =
      blk + static_cast<size_t>(half) * 64 + ((seg & 1) ? 32 : 0);
  const uint8_t* qh = blk + 128 + static_cast<size_t>(half) * 32;
  const unsigned ql_shift = (seg >= 2) ? 4U : 0U;
  const unsigned qh_shift = 2U * static_cast<unsigned>(seg);
  uint8_t b0[16];
  uint8_t b1[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const unsigned lo = (ql[j] >> ql_shift) & 0xFU;
    const unsigned hi = (qh[j] >> qh_shift) & 0x03U;
    b0[j] = static_cast<uint8_t>((hi << 4U) | lo);
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const unsigned lo = (ql[16 + j] >> ql_shift) & 0xFU;
    const unsigned hi = (qh[16 + j] >> qh_shift) & 0x03U;
    b1[j] = static_cast<uint8_t>((hi << 4U) | lo);
  }
  __builtin_memcpy(&q0, b0, 16);
  __builtin_memcpy(&q1, b1, 16);
}

// Sum of 16 signed int8 lanes in one int32x4 register.
__device__ __forceinline__ int sum_i8_16(int32x4_t v) {
  int s = 0;
  const int8_t* p = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    s += static_cast<int>(p[i]);
  }
  return s;
}

__device__ __forceinline__ int32x4_t wmma_w64(int32x4_t a, int32x4_t b,
                                               int32x4_t c) {
  return SR_WMMA_I8_64(true, a, true, b, c, true);
}

// ---------------------------------------------------------------------------
// the grouped GEMM, Ling's k_wmma_grp with the Q8_0 fetch
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int WM, int WN, int WaveSize>
__global__ __launch_bounds__(WM * WN * WaveSize, 1) void k_moe_grp_q8(
        const uint8_t* __restrict__ W, size_t row_bytes, size_t expert_stride,
        const int* __restrict__ grp_expert, const int* __restrict__ grp_off,
        const int* __restrict__ grp_cnt, const int* __restrict__ grp_zp,
        int n_groups, const int8_t* __restrict__ x_blocks,
        float* __restrict__ y, int k, int n) {
  static_assert(WaveSize == 64 && WM * WN == 4, "w64 instantiation only");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kThreads = WM * WN * WaveSize;
  constexpr int kAcc = 256 / WaveSize;
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  constexpr int kStageWaves = kThreads / 32;
  static_assert(kTokTiles <= kStageWaves);
  constexpr int kStageTiles = 1;
  constexpr int kFetchUnits = BM * BK;
  constexpr int kPrefetch = (kFetchUnits + kThreads - 1) / kThreads;
  constexpr bool kPartialFetch = (kPrefetch * kThreads) != kFetchUnits;

  const int num_kb = k / 32;

  // ---- which (group, token-tile) this block is ----
  // The grid's inner dimension is the group-local 16-token tile prefix;
  // binary search it for this block's group.
  int expert, off, cnt, z, act_tile0;
  {
    int lo = 0;
    int hi = n_groups;
    const int bflat = static_cast<int>(blockIdx.y);
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (grp_zp[mid] <= bflat) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int g = lo;
    z = bflat - grp_zp[g];
    expert = grp_expert[g];
    off = grp_off[g];
    cnt = grp_cnt[g];
    act_tile0 = grp_zp[g] + z * kTokTiles;
  }
  const int t_local = z * BN;  // group-local token base of this block
  if (t_local >= cnt) {
    return;
  }
  const uint8_t* Wg = W + static_cast<size_t>(expert) * expert_stride;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid / WaveSize;
  const int lane_id = tid % WaveSize;
  const int stage_wave = tid >> 5;
  const int stage_lane = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  // row tiles are the inner-loop grid dim.
  const size_t r_block = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);

  float acc[kWaveRowTiles][kWaveTokTiles][kAcc];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        acc[i][j][l] = 0.0f;
      }
    }
  }

  __shared__ int32x4_t s_a[BK][kRowTiles][32];
  __shared__ float s_dw[BK][2][kRowTiles][16];
  __shared__ int32x4_t s_b[BK][kTokTiles][32];
  __shared__ float s_dx[BK][kTokTiles][16];

  // ---- persistent weight-row pointers (clamped) ----
  const uint8_t* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int idx = (p * kThreads) + tid;
    const bool unit_live = !kPartialFetch || idx < kFetchUnits;
    const int idx_c = unit_live ? idx : 0;
    const int r = static_cast<int>(r_block) + (idx_c / BK);
    const int r_c = (r < n) ? r : (n - 1);
    w_row[p] = Wg + static_cast<size_t>(r_c) * row_bytes;
    row_live[p] = (r < n && unit_live) ? 1.0f : 0.0f;
  }

  // ---- activation tile pointers for this block's token span ----
  int b_tile[kStageTiles];
  const int8_t* b_base[kStageTiles];
#pragma unroll
  for (int t = 0; t < kStageTiles; ++t) {
    b_tile[t] = stage_wave + (t * kStageWaves);
    b_base[t] = (b_tile[t] < kTokTiles)
                    ? x_blocks + static_cast<size_t>(act_tile0 + b_tile[t]) *
                                      static_cast<size_t>(num_kb) *
                                      static_cast<size_t>(kActTileBytes)
                    : x_blocks;
  }

  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw0[kPrefetch];
  float r_dw1[kPrefetch];
  int32x4_t r_b[kStageTiles][BK];
  float r_dx[kStageTiles][BK];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      const int idx_c = (!kPartialFetch || idx < kFetchUnits) ? idx : 0;
      const int kb = kb0 + (idx_c % BK);
      const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
      const float live = (kb < num_kb) ? row_live[p] : 0.0f;
      q8_0_sub16(w_row[p], kb_c * 2, r_q0[p], r_dw0[p]);
      q8_0_sub16(w_row[p], kb_c * 2 + 1, r_q1[p], r_dw1[p]);
      r_dw0[p] *= live;
      r_dw1[p] *= live;
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
        const int8_t* tile =
            b_base[t] + static_cast<size_t>(kb_c) * static_cast<size_t>(kActTileBytes);
        // 16 bytes per lane: lanes 0..15 read the k-half-0 tokens, 16..31
        // the k-half-1 tokens (the tiled Q8_1 layout: codes at 0, scales at 512).
        r_b[t][i] = reinterpret_cast<const int32x4_t*>(tile)[stage_lane];
        r_dx[t][i] = ((kb < num_kb) ? 1.0f : 0.0f) *
                     reinterpret_cast<const float*>(tile + kActScaleOffset)
                         [lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      if constexpr (kPartialFetch) {
        if (idx >= kFetchUnits) {
          continue;
        }
      }
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      // w64 D-fragment lane ownership (Ling, verbatim)
      const int slot = (rl % 4) * 4 + rl / 4;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][0][rs][slot] = r_dw0[p];
      s_dw[kk][1][rs][slot] = r_dw1[p];
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile[t]][stage_lane] = r_b[t][i];
        if (stage_lane < 16) {
          s_dx[i][b_tile[t]][stage_lane] = r_dx[t][i];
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
      float dw0[kWaveRowTiles][kAcc];
      float dw1[kWaveRowTiles][kAcc];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
#pragma unroll
        for (int l = 0; l < kAcc; ++l) {
          dw0[i][l] = s_dw[kb][0][rs][(half_id * kAcc) + l];
          dw1[i][l] = s_dw[kb][1][rs][(half_id * kAcc) + l];
        }
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x4_t c0{};
          int32x4_t c1{};
          c0 = wmma_w64(a0[i], b0, c0);
          c1 = wmma_w64(a1[i], b1, c1);
#pragma unroll
          for (int l = 0; l < kAcc; ++l) {
            // Q8_0: both halves share the block scale d.
            acc[i][j][l] += (dw0[i][l] * dx) * static_cast<float>(c0[l]) +
                            (dw1[i][l] * dx) * static_cast<float>(c1[l]);
          }
        }
      }
    }
    __syncthreads();
  }

  // ---- epilogue: straight from the accumulator registers ----
  // Lane (sub_lane, half_id) of accumulator element l owns
  // C(row = (WaveSize/16)*l + half_id, tok = sub_lane) of its wave's
  // 16x16 tile; y is slot/token-major already (y[slot * n + row]), so no
  // LDS round trip and no wave barrier are needed.
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
    const int rs = (wave_row * kWaveRowTiles) + i;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      const int ts = (wave_tok * kWaveTokTiles) + j;
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        const int row = static_cast<int>(r_block) + rs * 16 +
                        ((WaveSize / 16) * l) + half_id;
        const int tok = t_local + ts * 16 + sub_lane;
        if (row < n && tok < cnt) {
          const size_t jrow = static_cast<size_t>(off + tok);
          y[jrow * static_cast<size_t>(n) + static_cast<size_t>(row)] =
              acc[i][j][l];
        }
      }
    }
  }
}

}  // namespace

bool moe_grp_q8(const void* w, std::size_t expert_stride,
                const int* grp_expert, const int* grp_off, const int* grp_cnt,
                const int* grp_zp, int n_groups, int total_tiles,
                const void* q8_x, float* y, int k, int n,
                hipStream_t stream) {
  if (w == nullptr || grp_expert == nullptr || grp_off == nullptr ||
      grp_cnt == nullptr || grp_zp == nullptr || q8_x == nullptr ||
      y == nullptr) {
    return false;
  }
  if (k <= 0 || (k % 32) != 0 || n <= 0 || n_groups <= 0 ||
      total_tiles <= 0) {
    return false;
  }
  constexpr int kBM = 64;
  constexpr int kBN = 16;
  const int row_tiles = (n + kBM - 1) / kBM;
  const dim3 grid(static_cast<unsigned>(row_tiles),
                  static_cast<unsigned>(total_tiles));
  k_moe_grp_q8<kBM, kBN, 4, 4, 1, 64><<<grid, 256, 0, stream>>>(
      static_cast<const uint8_t*>(w),
      static_cast<size_t>(k) / 32 * 34, expert_stride, grp_expert, grp_off,
      grp_cnt, grp_zp, n_groups, static_cast<const int8_t*>(q8_x), y, k, n);
  SUPERROC_CHECK_LAUNCH("raon1 moe_grp_q8");
  return true;
}

// Q4_K grouped GEMM: the same grid, staging, lane ownership and float
// accumulation order as the Q8_0 form; only the weight fetch differs (one
// 32-wide sub-block per kb with its own d * sc scale and dmin * m offset,
// staged as unsigned 0..15) and the epilogue subtracts the offset term with
// the activation sum computed from the staged int8 values.
template <int BM, int BN, int BK, int WM, int WN, int WaveSize>
__global__ __launch_bounds__(WM * WN * WaveSize, 1) void k_moe_grp_q4k(
        const uint8_t* __restrict__ W, size_t row_bytes, size_t expert_stride,
        const int* __restrict__ grp_expert, const int* __restrict__ grp_off,
        const int* __restrict__ grp_cnt, const int* __restrict__ grp_zp,
        int n_groups, const int8_t* __restrict__ x_blocks,
        float* __restrict__ y, int k, int n) {
  static_assert(WaveSize == 64 && WM * WN == 4, "w64 instantiation only");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kThreads = WM * WN * WaveSize;
  constexpr int kAcc = 256 / WaveSize;
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  constexpr int kStageWaves = kThreads / 32;
  static_assert(kTokTiles <= kStageWaves);
  constexpr int kStageTiles = 1;
  constexpr int kFetchUnits = BM * BK;
  constexpr int kPrefetch = (kFetchUnits + kThreads - 1) / kThreads;
  constexpr bool kPartialFetch = (kPrefetch * kThreads) != kFetchUnits;

  const int num_kb = k / 32;

  int expert, off, cnt, z, act_tile0;
  {
    int lo = 0;
    int hi = n_groups;
    const int bflat = static_cast<int>(blockIdx.y);
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (grp_zp[mid] <= bflat) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int g = lo;
    z = bflat - grp_zp[g];
    expert = grp_expert[g];
    off = grp_off[g];
    cnt = grp_cnt[g];
    act_tile0 = grp_zp[g] + z * kTokTiles;
  }
  const int t_local = z * BN;
  if (t_local >= cnt) {
    return;
  }
  const uint8_t* Wg = W + static_cast<size_t>(expert) * expert_stride;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid / WaveSize;
  const int lane_id = tid % WaveSize;
  const int stage_wave = tid >> 5;
  const int stage_lane = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  const size_t r_block = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);

  float acc[kWaveRowTiles][kWaveTokTiles][kAcc];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        acc[i][j][l] = 0.0f;
      }
    }
  }

  __shared__ int32x4_t s_a[BK][kRowTiles][32];
  __shared__ float s_dw[BK][2][kRowTiles][16];
  __shared__ float s_do[BK][2][kRowTiles][16];
  __shared__ int32x4_t s_b[BK][kTokTiles][32];
  __shared__ float s_dx[BK][kTokTiles][16];

  const uint8_t* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int idx = (p * kThreads) + tid;
    const bool unit_live = !kPartialFetch || idx < kFetchUnits;
    const int idx_c = unit_live ? idx : 0;
    const int r = static_cast<int>(r_block) + (idx_c / BK);
    const int r_c = (r < n) ? r : (n - 1);
    w_row[p] = Wg + static_cast<size_t>(r_c) * row_bytes;
    row_live[p] = (r < n && unit_live) ? 1.0f : 0.0f;
  }

  int b_tile[kStageTiles];
  const int8_t* b_base[kStageTiles];
#pragma unroll
  for (int t = 0; t < kStageTiles; ++t) {
    b_tile[t] = stage_wave + (t * kStageWaves);
    b_base[t] = (b_tile[t] < kTokTiles)
                    ? x_blocks + static_cast<size_t>(act_tile0 + b_tile[t]) *
                                      static_cast<size_t>(num_kb) *
                                      static_cast<size_t>(kActTileBytes)
                    : x_blocks;
  }

  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw0[kPrefetch];
  float r_dw1[kPrefetch];
  float r_do0[kPrefetch];
  float r_do1[kPrefetch];
  int32x4_t r_b[kStageTiles][BK];
  float r_dx[kStageTiles][BK];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      const int idx_c = (!kPartialFetch || idx < kFetchUnits) ? idx : 0;
      const int kb = kb0 + (idx_c % BK);
      const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
      const float live = (kb < num_kb) ? row_live[p] : 0.0f;
      float dw = 0.0f;
      float off = 0.0f;
      q4k_sub32(w_row[p], kb_c, r_q0[p], r_q1[p], dw, off);
      r_dw0[p] = dw * live;
      r_dw1[p] = dw * live;
      r_do0[p] = off * live;
      r_do1[p] = off * live;
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
        const int8_t* tile =
            b_base[t] + static_cast<size_t>(kb_c) * static_cast<size_t>(kActTileBytes);
        r_b[t][i] = reinterpret_cast<const int32x4_t*>(tile)[stage_lane];
        r_dx[t][i] = ((kb < num_kb) ? 1.0f : 0.0f) *
                     reinterpret_cast<const float*>(tile + kActScaleOffset)
                         [lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      if constexpr (kPartialFetch) {
        if (idx >= kFetchUnits) {
          continue;
        }
      }
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      const int slot = (rl % 4) * 4 + rl / 4;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][0][rs][slot] = r_dw0[p];
      s_dw[kk][1][rs][slot] = r_dw1[p];
      s_do[kk][0][rs][slot] = r_do0[p];
      s_do[kk][1][rs][slot] = r_do1[p];
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile[t]][stage_lane] = r_b[t][i];
        if (stage_lane < 16) {
          s_dx[i][b_tile[t]][stage_lane] = r_dx[t][i];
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
      float dw0[kWaveRowTiles][kAcc];
      float dw1[kWaveRowTiles][kAcc];
      float do0[kWaveRowTiles][kAcc];
      float do1[kWaveRowTiles][kAcc];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
#pragma unroll
        for (int l = 0; l < kAcc; ++l) {
          dw0[i][l] = s_dw[kb][0][rs][(half_id * kAcc) + l];
          dw1[i][l] = s_dw[kb][1][rs][(half_id * kAcc) + l];
          do0[i][l] = s_do[kb][0][rs][(half_id * kAcc) + l];
          do1[i][l] = s_do[kb][1][rs][(half_id * kAcc) + l];
        }
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
        const float sum_x =
            static_cast<float>(sum_i8_16(b0) + sum_i8_16(b1));
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x4_t c0{};
          int32x4_t c1{};
          c0 = wmma_w64(a0[i], b0, c0);
          c1 = wmma_w64(a1[i], b1, c1);
#pragma unroll
          for (int l = 0; l < kAcc; ++l) {
            acc[i][j][l] += (dw0[i][l] * dx) * static_cast<float>(c0[l]) +
                            (dw1[i][l] * dx) * static_cast<float>(c1[l]) -
                            (do0[i][l] * dx) * sum_x;
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
    const int rs = (wave_row * kWaveRowTiles) + i;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      const int ts = (wave_tok * kWaveTokTiles) + j;
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        const int row = static_cast<int>(r_block) + rs * 16 +
                        ((WaveSize / 16) * l) + half_id;
        const int tok = t_local + ts * 16 + sub_lane;
        if (row < n && tok < cnt) {
          const size_t jrow = static_cast<size_t>(off + tok);
          y[jrow * static_cast<size_t>(n) + static_cast<size_t>(row)] =
              acc[i][j][l];
        }
      }
    }
  }
}

// Q5_0 grouped GEMM: the same grid, staging, lane ownership and float
// accumulation order as the Q8_0 form; only the weight fetch differs (one
// 32-wide block per kb, staged unsigned 0..31) and the epilogue subtracts
// the 16 * sum(x) term with the activation sum from the staged int8 values.
template <int BM, int BN, int BK, int WM, int WN, int WaveSize>
__global__ __launch_bounds__(WM * WN * WaveSize, 1) void k_moe_grp_q5_0(
        const uint8_t* __restrict__ W, size_t row_bytes, size_t expert_stride,
        const int* __restrict__ grp_expert, const int* __restrict__ grp_off,
        const int* __restrict__ grp_cnt, const int* __restrict__ grp_zp,
        int n_groups, const int8_t* __restrict__ x_blocks,
        float* __restrict__ y, int k, int n) {
  static_assert(WaveSize == 64 && WM * WN == 4, "w64 instantiation only");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kThreads = WM * WN * WaveSize;
  constexpr int kAcc = 256 / WaveSize;
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  constexpr int kStageWaves = kThreads / 32;
  static_assert(kTokTiles <= kStageWaves);
  constexpr int kStageTiles = 1;
  constexpr int kFetchUnits = BM * BK;
  constexpr int kPrefetch = (kFetchUnits + kThreads - 1) / kThreads;
  constexpr bool kPartialFetch = (kPrefetch * kThreads) != kFetchUnits;

  const int num_kb = k / 32;

  int expert, off, cnt, z, act_tile0;
  {
    int lo = 0;
    int hi = n_groups;
    const int bflat = static_cast<int>(blockIdx.y);
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (grp_zp[mid] <= bflat) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int g = lo;
    z = bflat - grp_zp[g];
    expert = grp_expert[g];
    off = grp_off[g];
    cnt = grp_cnt[g];
    act_tile0 = grp_zp[g] + z * kTokTiles;
  }
  const int t_local = z * BN;
  if (t_local >= cnt) {
    return;
  }
  const uint8_t* Wg = W + static_cast<size_t>(expert) * expert_stride;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid / WaveSize;
  const int lane_id = tid % WaveSize;
  const int stage_wave = tid >> 5;
  const int stage_lane = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  const size_t r_block = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);

  float acc[kWaveRowTiles][kWaveTokTiles][kAcc];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        acc[i][j][l] = 0.0f;
      }
    }
  }

  __shared__ int32x4_t s_a[BK][kRowTiles][32];
  __shared__ float s_dw[BK][2][kRowTiles][16];
  __shared__ int32x4_t s_b[BK][kTokTiles][32];
  __shared__ float s_dx[BK][kTokTiles][16];

  const uint8_t* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int idx = (p * kThreads) + tid;
    const bool unit_live = !kPartialFetch || idx < kFetchUnits;
    const int idx_c = unit_live ? idx : 0;
    const int r = static_cast<int>(r_block) + (idx_c / BK);
    const int r_c = (r < n) ? r : (n - 1);
    w_row[p] = Wg + static_cast<size_t>(r_c) * row_bytes;
    row_live[p] = (r < n && unit_live) ? 1.0f : 0.0f;
  }

  int b_tile[kStageTiles];
  const int8_t* b_base[kStageTiles];
#pragma unroll
  for (int t = 0; t < kStageTiles; ++t) {
    b_tile[t] = stage_wave + (t * kStageWaves);
    b_base[t] = (b_tile[t] < kTokTiles)
                    ? x_blocks + static_cast<size_t>(act_tile0 + b_tile[t]) *
                                      static_cast<size_t>(num_kb) *
                                      static_cast<size_t>(kActTileBytes)
                    : x_blocks;
  }

  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw0[kPrefetch];
  float r_dw1[kPrefetch];
  int32x4_t r_b[kStageTiles][BK];
  float r_dx[kStageTiles][BK];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      const int idx_c = (!kPartialFetch || idx < kFetchUnits) ? idx : 0;
      const int kb = kb0 + (idx_c % BK);
      const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
      const float live = (kb < num_kb) ? row_live[p] : 0.0f;
      float dw = 0.0f;
      q5_0_sub32(w_row[p], kb_c, r_q0[p], r_q1[p], dw);
      r_dw0[p] = dw * live;
      r_dw1[p] = dw * live;
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
        const int8_t* tile =
            b_base[t] + static_cast<size_t>(kb_c) * static_cast<size_t>(kActTileBytes);
        r_b[t][i] = reinterpret_cast<const int32x4_t*>(tile)[stage_lane];
        r_dx[t][i] = ((kb < num_kb) ? 1.0f : 0.0f) *
                     reinterpret_cast<const float*>(tile + kActScaleOffset)
                         [lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      if constexpr (kPartialFetch) {
        if (idx >= kFetchUnits) {
          continue;
        }
      }
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      const int slot = (rl % 4) * 4 + rl / 4;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][0][rs][slot] = r_dw0[p];
      s_dw[kk][1][rs][slot] = r_dw1[p];
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile[t]][stage_lane] = r_b[t][i];
        if (stage_lane < 16) {
          s_dx[i][b_tile[t]][stage_lane] = r_dx[t][i];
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
      float dw0[kWaveRowTiles][kAcc];
      float dw1[kWaveRowTiles][kAcc];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
#pragma unroll
        for (int l = 0; l < kAcc; ++l) {
          dw0[i][l] = s_dw[kb][0][rs][(half_id * kAcc) + l];
          dw1[i][l] = s_dw[kb][1][rs][(half_id * kAcc) + l];
        }
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
        const float sum_x =
            static_cast<float>(sum_i8_16(b0) + sum_i8_16(b1));
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x4_t c0{};
          int32x4_t c1{};
          c0 = wmma_w64(a0[i], b0, c0);
          c1 = wmma_w64(a1[i], b1, c1);
#pragma unroll
          for (int l = 0; l < kAcc; ++l) {
            acc[i][j][l] += (dw0[i][l] * dx) * static_cast<float>(c0[l]) +
                            (dw1[i][l] * dx) * static_cast<float>(c1[l]) -
                            (dw0[i][l] * dx) * (16.0f * sum_x);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
    const int rs = (wave_row * kWaveRowTiles) + i;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      const int ts = (wave_tok * kWaveTokTiles) + j;
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        const int row = static_cast<int>(r_block) + rs * 16 +
                        ((WaveSize / 16) * l) + half_id;
        const int tok = t_local + ts * 16 + sub_lane;
        if (row < n && tok < cnt) {
          const size_t jrow = static_cast<size_t>(off + tok);
          y[jrow * static_cast<size_t>(n) + static_cast<size_t>(row)] =
              acc[i][j][l];
        }
      }
    }
  }
}

// Q6_K grouped GEMM: the same grid, staging, lane ownership and float
// accumulation order as the Q8_0 form; only the weight fetch differs (one
// 32-wide sub-block per kb with its two per-half scales, staged unsigned
// 0..63) and the epilogue subtracts the 32 * sum(x) term per half with its
// own scale: dot = dw0*dx*(sum(q0*x0) - 32*sum(x0)) + same for half 1.
// k must be a multiple of 256.
template <int BM, int BN, int BK, int WM, int WN, int WaveSize>
__global__ __launch_bounds__(WM * WN * WaveSize, 1) void k_moe_grp_q6k(
        const uint8_t* __restrict__ W, size_t row_bytes, size_t expert_stride,
        const int* __restrict__ grp_expert, const int* __restrict__ grp_off,
        const int* __restrict__ grp_cnt, const int* __restrict__ grp_zp,
        int n_groups, const int8_t* __restrict__ x_blocks,
        float* __restrict__ y, int k, int n) {
  static_assert(WaveSize == 64 && WM * WN == 4, "w64 instantiation only");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kThreads = WM * WN * WaveSize;
  constexpr int kAcc = 256 / WaveSize;
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  constexpr int kStageWaves = kThreads / 32;
  static_assert(kTokTiles <= kStageWaves);
  constexpr int kStageTiles = 1;
  constexpr int kFetchUnits = BM * BK;
  constexpr int kPrefetch = (kFetchUnits + kThreads - 1) / kThreads;
  constexpr bool kPartialFetch = (kPrefetch * kThreads) != kFetchUnits;

  const int num_kb = k / 32;

  int expert, off, cnt, z, act_tile0;
  {
    int lo = 0;
    int hi = n_groups;
    const int bflat = static_cast<int>(blockIdx.y);
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (grp_zp[mid] <= bflat) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int g = lo;
    z = bflat - grp_zp[g];
    expert = grp_expert[g];
    off = grp_off[g];
    cnt = grp_cnt[g];
    act_tile0 = grp_zp[g] + z * kTokTiles;
  }
  const int t_local = z * BN;
  if (t_local >= cnt) {
    return;
  }
  const uint8_t* Wg = W + static_cast<size_t>(expert) * expert_stride;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid / WaveSize;
  const int lane_id = tid % WaveSize;
  const int stage_wave = tid >> 5;
  const int stage_lane = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  const size_t r_block = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);

  float acc[kWaveRowTiles][kWaveTokTiles][kAcc];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        acc[i][j][l] = 0.0f;
      }
    }
  }

  __shared__ int32x4_t s_a[BK][kRowTiles][32];
  __shared__ float s_dw[BK][2][kRowTiles][16];
  __shared__ int32x4_t s_b[BK][kTokTiles][32];
  __shared__ float s_dx[BK][kTokTiles][16];

  const uint8_t* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int idx = (p * kThreads) + tid;
    const bool unit_live = !kPartialFetch || idx < kFetchUnits;
    const int idx_c = unit_live ? idx : 0;
    const int r = static_cast<int>(r_block) + (idx_c / BK);
    const int r_c = (r < n) ? r : (n - 1);
    w_row[p] = Wg + static_cast<size_t>(r_c) * row_bytes;
    row_live[p] = (r < n && unit_live) ? 1.0f : 0.0f;
  }

  int b_tile[kStageTiles];
  const int8_t* b_base[kStageTiles];
#pragma unroll
  for (int t = 0; t < kStageTiles; ++t) {
    b_tile[t] = stage_wave + (t * kStageWaves);
    b_base[t] = (b_tile[t] < kTokTiles)
                    ? x_blocks + static_cast<size_t>(act_tile0 + b_tile[t]) *
                                      static_cast<size_t>(num_kb) *
                                      static_cast<size_t>(kActTileBytes)
                    : x_blocks;
  }

  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw0[kPrefetch];
  float r_dw1[kPrefetch];
  int32x4_t r_b[kStageTiles][BK];
  float r_dx[kStageTiles][BK];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      const int idx_c = (!kPartialFetch || idx < kFetchUnits) ? idx : 0;
      const int kb = kb0 + (idx_c % BK);
      const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
      const float live = (kb < num_kb) ? row_live[p] : 0.0f;
      float dw0 = 0.0f;
      float dw1 = 0.0f;
      q6k_sub32(w_row[p], kb_c, r_q0[p], r_q1[p], dw0, dw1);
      r_dw0[p] = dw0 * live;
      r_dw1[p] = dw1 * live;
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_c = (kb < num_kb) ? kb : (num_kb - 1);
        const int8_t* tile =
            b_base[t] + static_cast<size_t>(kb_c) * static_cast<size_t>(kActTileBytes);
        r_b[t][i] = reinterpret_cast<const int32x4_t*>(tile)[stage_lane];
        r_dx[t][i] = ((kb < num_kb) ? 1.0f : 0.0f) *
                     reinterpret_cast<const float*>(tile + kActScaleOffset)
                         [lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kThreads) + tid;
      if constexpr (kPartialFetch) {
        if (idx >= kFetchUnits) {
          continue;
        }
      }
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      const int slot = (rl % 4) * 4 + rl / 4;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][0][rs][slot] = r_dw0[p];
      s_dw[kk][1][rs][slot] = r_dw1[p];
    }
#pragma unroll
    for (int t = 0; t < kStageTiles; ++t) {
      if (b_tile[t] >= kTokTiles) {
        continue;
      }
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile[t]][stage_lane] = r_b[t][i];
        if (stage_lane < 16) {
          s_dx[i][b_tile[t]][stage_lane] = r_dx[t][i];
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
      float dw0[kWaveRowTiles][kAcc];
      float dw1[kWaveRowTiles][kAcc];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
#pragma unroll
        for (int l = 0; l < kAcc; ++l) {
          dw0[i][l] = s_dw[kb][0][rs][(half_id * kAcc) + l];
          dw1[i][l] = s_dw[kb][1][rs][(half_id * kAcc) + l];
        }
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
        const float sum0 = static_cast<float>(sum_i8_16(b0));
        const float sum1 = static_cast<float>(sum_i8_16(b1));
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x4_t c0{};
          int32x4_t c1{};
          c0 = wmma_w64(a0[i], b0, c0);
          c1 = wmma_w64(a1[i], b1, c1);
#pragma unroll
          for (int l = 0; l < kAcc; ++l) {
            acc[i][j][l] += (dw0[i][l] * dx) * static_cast<float>(c0[l]) +
                            (dw1[i][l] * dx) * static_cast<float>(c1[l]) -
                            ((dw0[i][l] * dx) * (32.0f * sum0) +
                             (dw1[i][l] * dx) * (32.0f * sum1));
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
    const int rs = (wave_row * kWaveRowTiles) + i;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      const int ts = (wave_tok * kWaveTokTiles) + j;
#pragma unroll
      for (int l = 0; l < kAcc; ++l) {
        const int row = static_cast<int>(r_block) + rs * 16 +
                        ((WaveSize / 16) * l) + half_id;
        const int tok = t_local + ts * 16 + sub_lane;
        if (row < n && tok < cnt) {
          const size_t jrow = static_cast<size_t>(off + tok);
          y[jrow * static_cast<size_t>(n) + static_cast<size_t>(row)] =
              acc[i][j][l];
        }
      }
    }
  }
}

bool moe_grp_q4k(const void* w, std::size_t expert_stride,
                 const int* grp_expert, const int* grp_off, const int* grp_cnt,
                 const int* grp_zp, int n_groups, int total_tiles,
                 const void* q8_x, float* y, int k, int n,
                 hipStream_t stream) {
  if (w == nullptr || grp_expert == nullptr || grp_off == nullptr ||
      grp_cnt == nullptr || grp_zp == nullptr || q8_x == nullptr ||
      y == nullptr) {
    return false;
  }
  if (k <= 0 || (k % 256) != 0 || (k % 32) != 0 || n <= 0 || n_groups <= 0 ||
      total_tiles <= 0) {
    return false;
  }
  constexpr int kBM = 64;
  constexpr int kBN = 16;
  const int row_tiles = (n + kBM - 1) / kBM;
  const dim3 grid(static_cast<unsigned>(row_tiles),
                  static_cast<unsigned>(total_tiles));
  k_moe_grp_q4k<kBM, kBN, 4, 4, 1, 64><<<grid, 256, 0, stream>>>(
      static_cast<const uint8_t*>(w),
      static_cast<size_t>(k) / 256 * 144, expert_stride, grp_expert, grp_off,
      grp_cnt, grp_zp, n_groups, static_cast<const int8_t*>(q8_x), y, k, n);
  SUPERROC_CHECK_LAUNCH("raon1 moe_grp_q4k");
  return true;
}

bool moe_grp_q5_0(const void* w, std::size_t expert_stride,
                  const int* grp_expert, const int* grp_off, const int* grp_cnt,
                  const int* grp_zp, int n_groups, int total_tiles,
                  const void* q8_x, float* y, int k, int n,
                  hipStream_t stream) {
  if (w == nullptr || grp_expert == nullptr || grp_off == nullptr ||
      grp_cnt == nullptr || grp_zp == nullptr || q8_x == nullptr ||
      y == nullptr) {
    return false;
  }
  if (k <= 0 || (k % 32) != 0 || n <= 0 || n_groups <= 0 ||
      total_tiles <= 0) {
    return false;
  }
  constexpr int kBM = 64;
  constexpr int kBN = 16;
  const int row_tiles = (n + kBM - 1) / kBM;
  const dim3 grid(static_cast<unsigned>(row_tiles),
                  static_cast<unsigned>(total_tiles));
  k_moe_grp_q5_0<kBM, kBN, 4, 4, 1, 64><<<grid, 256, 0, stream>>>(
      static_cast<const uint8_t*>(w),
      static_cast<size_t>(k) / 32 * 22, expert_stride, grp_expert, grp_off,
      grp_cnt, grp_zp, n_groups, static_cast<const int8_t*>(q8_x), y, k, n);
  SUPERROC_CHECK_LAUNCH("raon1 moe_grp_q5_0");
  return true;
}

bool moe_grp_q6k(const void* w, std::size_t expert_stride,
                 const int* grp_expert, const int* grp_off, const int* grp_cnt,
                 const int* grp_zp, int n_groups, int total_tiles,
                 const void* q8_x, float* y, int k, int n,
                 hipStream_t stream) {
  if (w == nullptr || grp_expert == nullptr || grp_off == nullptr ||
      grp_cnt == nullptr || grp_zp == nullptr || q8_x == nullptr ||
      y == nullptr) {
    return false;
  }
  if (k <= 0 || (k % 256) != 0 || n <= 0 || n_groups <= 0 ||
      total_tiles <= 0) {
    return false;
  }
  constexpr int kBM = 64;
  constexpr int kBN = 16;
  const int row_tiles = (n + kBM - 1) / kBM;
  const dim3 grid(static_cast<unsigned>(row_tiles),
                  static_cast<unsigned>(total_tiles));
  k_moe_grp_q6k<kBM, kBN, 4, 4, 1, 64><<<grid, 256, 0, stream>>>(
      static_cast<const uint8_t*>(w),
      static_cast<size_t>(k) / 256 * 210, expert_stride, grp_expert, grp_off,
      grp_cnt, grp_zp, n_groups, static_cast<const int8_t*>(q8_x), y, k, n);
  SUPERROC_CHECK_LAUNCH("raon1 moe_grp_q6k");
  return true;
}

}  // namespace superroc::models::raon1::gpu
