#include <cstdlib>
#include "src/models/nemochonk/kernels/rocm/moe.hpp"

#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>

namespace superroc::models::nemochonk::rocm {
namespace {

constexpr std::uint32_t kLanes = 32;
constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kOwnedDown = kMoeLatent / kThreads;
constexpr std::uint32_t kUpBlocks = kMoeLatent / 32;
constexpr std::uint32_t kDownBlocks = kMoeExpertHidden / 32;
static_assert(kMoeLatent == kOwnedDown * kThreads, "down rows split evenly");

/// The score pass: one warp per expert row, so a token's 512 rows spread over
/// 64 blocks (well past the 40 compute units at one token).
constexpr std::uint32_t kRouterWarps = kThreads / kLanes;
constexpr std::uint32_t kRouterRowsPerBlock = kRouterWarps;
constexpr std::uint32_t kRouterRowsPerThread = kMoeExperts / kThreads;
static_assert(kMoeExperts % kRouterRowsPerBlock == 0, "expert rows tile");
static_assert(kMoeExperts == kRouterRowsPerThread * kThreads,
              "selection rows split evenly");

constexpr std::uint32_t kUpTileRows = 64;
constexpr std::uint32_t kDownTileRows = 64;
static_assert(kMoeExpertHidden % kUpTileRows == 0, "up rows tile");
static_assert(kMoeLatent % kDownTileRows == 0, "down rows tile");
static_assert(kUpTileRows % kRouterWarps == 0, "up tile row-groups full");
static_assert(kDownTileRows % kRouterWarps == 0, "down tile row-groups full");
/// One q8_1 block is 36 bytes: the half pair d, d*sum(q) and 32 quants.
constexpr std::uint32_t kQ8BlockBytes = 36;
constexpr std::uint32_t kQ8BlockFloats = kQ8BlockBytes / sizeof(float);
static_assert(kQ8BlockBytes % sizeof(float) == 0, "q8_1 block in float slots");
static_assert(kMoeLatent / 32 == 24, "up activation is 24 q8_1 blocks");
static_assert(kMoeExpertHidden / 32 == 128, "hidden activation is 128 blocks");

/// The q8_1 activation block in the layout the reference dot products read:
/// d = amax / 127, s = d * sum(q), then 32 signed quants.
struct MoeQ8Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(MoeQ8Block) == kQ8BlockBytes, "q8_1 block is 36 bytes");

__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

__device__ __forceinline__ float BlockSum(float v, float* shared) {
  v = WaveSum(v);
  const int lane = threadIdx.x % kLanes;
  const int warp = threadIdx.x / kLanes;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / kLanes); ++w) {
    total += shared[w];
  }
  return total;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

/// The clamped squared ReLU of every feed-forward branch in this model:
/// relu(16 * tanh(x / 16))^2, the same form the dense and shared branches
/// apply through the element-wise kernel of the same name.
constexpr float kReluClamp = 16.0f;
__device__ __forceinline__ float ClampedSquaredRelu(float x) {
  const float clamped = fmaxf(0.0f, kReluClamp * tanhf(x / kReluClamp));
  return clamped * clamped;
}

/// The value a four-bit E2M1 code stands for. The reference tables carry
/// these doubled and the dot products halve them; the halved values are used
/// here so both routed paths share one scale convention.
__device__ __forceinline__ float E2m1Value(std::uint32_t nib) {
  switch (nib) {
    case 1: return 0.5f;
    case 2: return 1.0f;
    case 3: return 1.5f;
    case 4: return 2.0f;
    case 5: return 3.0f;
    case 6: return 4.0f;
    case 7: return 6.0f;
    case 9: return -0.5f;
    case 10: return -1.0f;
    case 11: return -1.5f;
    case 12: return -2.0f;
    case 13: return -3.0f;
    case 14: return -4.0f;
    case 15: return -6.0f;
    default: return 0.0f;
  }
}

/// The doubled table the reference dot looks up (E2M1 values times two).
__device__ constexpr std::int8_t kMxfp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ int LoadFourBytes(const std::uint8_t* x,
                                              std::uint32_t word) {
  return static_cast<int>(static_cast<std::uint32_t>(x[4 * word]) |
                          (static_cast<std::uint32_t>(x[4 * word + 1]) << 8) |
                          (static_cast<std::uint32_t>(x[4 * word + 2]) << 16) |
                          (static_cast<std::uint32_t>(x[4 * word + 3]) << 24));
}

/// Bytes of a packed four-bit word selected through the 16-entry table: the
/// low nibbles of the four bytes in `.x`, the high nibbles in `.y`.
__device__ __forceinline__ int2 TableLookup16(int q4) {
  const std::uint32_t* table =
      reinterpret_cast<const std::uint32_t*>(kMxfp4Values);
  const std::uint32_t q_even = static_cast<std::uint32_t>(q4);
  const std::uint32_t q_odd = static_cast<std::uint32_t>(q4) >> 4;
  const std::uint32_t even_low =
      __builtin_amdgcn_perm(table[1], table[0], q_even & 0x07070707u);
  const std::uint32_t odd_low =
      __builtin_amdgcn_perm(table[1], table[0], q_odd & 0x07070707u);
  const std::uint32_t even_high =
      __builtin_amdgcn_perm(table[3], table[2], q_even & 0x07070707u);
  const std::uint32_t odd_high =
      __builtin_amdgcn_perm(table[3], table[2], q_odd & 0x07070707u);
  const std::uint32_t even_mask = 0x03020100u | ((q_even & 0x08080808u) >> 1);
  const std::uint32_t odd_mask = 0x03020100u | ((q_odd & 0x08080808u) >> 1);
  return make_int2(static_cast<int>(__builtin_amdgcn_perm(even_high, even_low,
                                                          even_mask)),
                    static_cast<int>(__builtin_amdgcn_perm(odd_high, odd_low,
                                                           odd_mask)));
}

/// Four signed byte products accumulated into `c`.
__device__ __forceinline__ int Dot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) ||            \
    defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__))
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  const std::int8_t* pa = reinterpret_cast<const std::int8_t*>(&a);
  const std::int8_t* pb = reinterpret_cast<const std::int8_t*>(&b);
  for (int i = 0; i < 4; ++i) {
    c += static_cast<int>(pa[i]) * static_cast<int>(pb[i]);
  }
  return c;
#endif
}

/// E8M0 exponent byte to float (the scale of one MXFP4 block).
__device__ __forceinline__ float E8m0ToFloat(std::uint8_t e) {
  const std::uint32_t bits =
      e == 0 ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
  return __uint_as_float(bits);
}

/// The reference block dot's integer half: `iqs` covers two packed four-bit
/// words (16 values) against four q8 words, exactly as the vector-dot kernel
/// pairs them, so `iqs` 0 and 2 walk one 32-value block.
__device__ __forceinline__ int Mxfp4Q8Partial(const std::uint8_t* qs4,
                                               const std::int8_t* q8,
                                               std::uint32_t iqs) {
  const int* q8i = reinterpret_cast<const int*>(q8) + iqs;
  int sumi = 0;
#pragma unroll
  for (std::uint32_t l = 0; l < 2; ++l) {
    const int2 v = TableLookup16(LoadFourBytes(qs4, iqs + l));
    sumi = Dot4(v.x, q8i[l], sumi);
    sumi = Dot4(v.y, q8i[l + 4], sumi);
  }
  return sumi;
}

/// One 32-value MXFP4 block against one q8_1 block.
__device__ __forceinline__ float Mxfp4Q8BlockDot(const MoeMxfp4Block* block,
                                                  const MoeQ8Block* q8) {
  const float d = E8m0ToFloat(block->e) * 0.5f * __low2float(q8->ds);
  const int sumi = Mxfp4Q8Partial(block->qs, q8->qs, 0) +
                   Mxfp4Q8Partial(block->qs, q8->qs, 2);
  return d * static_cast<float>(sumi);
}

/// One block per (token, expert-row tile): the 3,072-wide stream read goes to
/// shared once, then each of the eight warps walks the tile in groups of
/// kStep rows and leaves a sigmoid and its biased score behind. A group keeps
/// kStep gate rows in flight, which is what the wide tiers need: each row is
/// a single 128-byte request per warp step, so one row at a time leaves the
/// cache path with too few requests outstanding. The tile comes from the
/// grid's x dimension and `rows_per_block`, the token from y; every tile is a
/// multiple of kRouterWarps * kStep so the groups are always full.
template <std::uint32_t kStep>
__global__ void MoeRouterScoreKernel(const float* __restrict__ sc,
                                     const float* __restrict__ gate_inp,
                                     const float* __restrict__ bias,
                                     float* __restrict__ prob,
                                     float* __restrict__ score,
                                     std::uint32_t rows_per_block) {
  __shared__ float scs[kMoeRouterIn];
  const std::uint32_t t = blockIdx.y;
  const float* row = sc + static_cast<std::size_t>(t) * kMoeRouterIn;
  for (std::uint32_t i = threadIdx.x; i < kMoeRouterIn; i += blockDim.x) {
    scs[i] = row[i];
  }
  __syncthreads();
  const std::uint32_t warp = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t begin = blockIdx.x * rows_per_block;
  const std::uint32_t end = begin + rows_per_block;
  for (std::uint32_t e0 = begin + warp * kStep; e0 + kStep <= end;
       e0 += kRouterWarps * kStep) {
    const float* g = gate_inp + static_cast<std::size_t>(e0) * kMoeRouterIn;
    float acc[kStep];
#pragma unroll
    for (std::uint32_t s = 0; s < kStep; ++s) {
      acc[s] = 0.0f;
    }
    for (std::uint32_t d = lane; d < kMoeRouterIn; d += kLanes) {
      const float x = scs[d];
#pragma unroll
      for (std::uint32_t s = 0; s < kStep; ++s) {
        acc[s] = fmaf(x, g[static_cast<std::size_t>(s) * kMoeRouterIn + d],
                      acc[s]);
      }
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStep; ++s) {
      const float total = WaveSum(acc[s]);
      if (lane == 0) {
        const std::uint32_t e = e0 + s;
        const std::size_t at =
            static_cast<std::size_t>(t) * kMoeExperts + e;
        const float p = Sigmoid(total);
        prob[at] = p;
        score[at] = p + bias[e];
      }
    }
  }
}

/// One block per token: the 512 sigmoid probabilities and biased scores come
/// into shared, then ten rounds each pick the largest unused score (ties to
/// the lower expert id) with warp shuffles and one cross-warp step. Round
/// results close the weights p / sum p * 3.16.
__global__ void MoeRouterTopKKernel(const float* __restrict__ prob,
                                    const float* __restrict__ score,
                                    std::int32_t* __restrict__ ids,
                                    float* __restrict__ weights, float floor,
                                    bool leave_out) {
  __shared__ float s_prob[kMoeExperts];
  __shared__ float s_score[kMoeExperts];
  __shared__ std::uint8_t s_used[kMoeExperts];
  __shared__ float s_val[kRouterWarps];
  __shared__ std::int32_t s_idx[kRouterWarps];
  __shared__ std::int32_t s_ids[kMoeTopK];
  const std::uint32_t t = blockIdx.x;
  const float* p_row = prob + static_cast<std::size_t>(t) * kMoeExperts;
  const float* s_row = score + static_cast<std::size_t>(t) * kMoeExperts;
  for (std::uint32_t e = threadIdx.x; e < kMoeExperts; e += blockDim.x) {
    s_prob[e] = p_row[e];
    s_score[e] = s_row[e];
    s_used[e] = 0;
  }
  __syncthreads();
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t warp = threadIdx.x / kLanes;
  for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
    float best = -INFINITY;
    std::int32_t best_i = -1;
    for (std::uint32_t o = 0; o < kRouterRowsPerThread; ++o) {
      const std::uint32_t e = threadIdx.x + o * kThreads;
      if (s_used[e] != 0) {
        continue;
      }
      const float v = s_score[e];
      if (v > best || (v == best && (best_i < 0 ||
                                     static_cast<std::int32_t>(e) < best_i))) {
        best = v;
        best_i = static_cast<std::int32_t>(e);
      }
    }
    for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
      const float ov = __shfl_down(best, offset);
      const std::int32_t oi = __shfl_down(best_i, offset);
      if (ov > best ||
          (ov == best && oi >= 0 && (best_i < 0 || oi < best_i))) {
        best = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = best;
      s_idx[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float top = s_val[0];
      std::int32_t top_i = s_idx[0];
      for (std::uint32_t w = 1; w < kRouterWarps; ++w) {
        if (s_val[w] > top ||
            (s_val[w] == top && s_idx[w] >= 0 &&
             (top_i < 0 || s_idx[w] < top_i))) {
          top = s_val[w];
          top_i = s_idx[w];
        }
      }
      s_ids[k] = top_i;
      if (top_i >= 0) {
        s_used[static_cast<std::uint32_t>(top_i)] = 1;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
      if (s_ids[k] >= 0) {
        sum += s_prob[static_cast<std::uint32_t>(s_ids[k])];
      }
    }
    const float norm = sum > 0.0f ? kMoeWeightsScale / sum : 0.0f;
    std::int32_t* out_ids = ids + static_cast<std::size_t>(t) * kMoeTopK;
    float* out_w = weights + static_cast<std::size_t>(t) * kMoeTopK;
    // A slot below floor * sum counts as nothing: weight 0, and id -2 when
    // the caller leaves such slots out. The kept weights keep their scale,
    // no renormalising.
    const float limit = floor * sum;
    for (std::uint32_t k = 0; k < kMoeTopK; ++k) {
      // A pick always lands on one of the 512 rows; the guard keeps a
      // hypothetical empty round away from an out-of-range read.
      const std::uint32_t e = static_cast<std::uint32_t>(
          s_ids[k] >= 0 ? s_ids[k] : 0);
      const bool kept = MoeFloorKept(s_prob[e], limit);
      out_ids[k] =
          kept || !leave_out ? static_cast<std::int32_t>(e) : -2;
      out_w[k] = kept ? s_prob[e] * norm : 0.0f;
    }
  }
}

/// One block per token. For each selected expert the up projection fills a
/// shared 4,096-wide activation with the clamped squared ReLU, the down
/// projection reads it back and accumulates into three rows per thread.
/// rmsnorm over the 768 accumulated rows closes the layer.
__global__ void MoeRoutedKernel(const float* __restrict__ z,
                                const std::int32_t* __restrict__ ids,
                                const float* __restrict__ weights,
                                const std::uint8_t* __restrict__ up_exps,
                                const std::uint8_t* __restrict__ down_exps,
                                const float* __restrict__ routed_norm,
                                float* __restrict__ out, float eps) {
  __shared__ float zs[kMoeLatent];
  __shared__ float hs[kMoeExpertHidden];
  __shared__ float e2m1[16];
  __shared__ float shared[kLanes];
  const std::uint32_t t = blockIdx.x;
  if (threadIdx.x < 16) {
    e2m1[threadIdx.x] = E2m1Value(threadIdx.x);
  }
  const float* zrow = z + static_cast<std::size_t>(t) * kMoeLatent;
  for (std::uint32_t i = threadIdx.x; i < kMoeLatent; i += blockDim.x) {
    zs[i] = zrow[i];
  }
  __syncthreads();

  float acc[kOwnedDown];
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    acc[o] = 0.0f;
  }
  const std::int32_t* row_ids = ids + static_cast<std::size_t>(t) * kMoeTopK;
  const float* row_w = weights + static_cast<std::size_t>(t) * kMoeTopK;
  for (std::uint32_t slot = 0; slot < kMoeTopK; ++slot) {
    // A left-out slot reads no weights and adds nothing; its weight is 0.
    // The test is uniform: every thread of the block reads the same id.
    if (row_ids[slot] == -2 || row_w[slot] == 0.0f) {
      continue;
    }
    const std::uint32_t expert = static_cast<std::uint32_t>(row_ids[slot]);
    const float wgt = row_w[slot];
    const std::uint8_t* up =
        up_exps + static_cast<std::size_t>(expert) * kMoeUpExpertBytes;
    const std::uint8_t* down =
        down_exps + static_cast<std::size_t>(expert) * kMoeDownExpertBytes;
    // up: one row of the 4,096 per thread step, 24 MXFP4 blocks per row.
    for (std::uint32_t r = threadIdx.x; r < kMoeExpertHidden;
         r += blockDim.x) {
      const std::uint8_t* row = up + static_cast<std::size_t>(r) * kUpBlocks * 17;
      float s = 0.0f;
      for (std::uint32_t b = 0; b < kUpBlocks; ++b) {
        const std::uint8_t* blk = row + b * 17;
        const float scale = E8m0ToFloat(blk[0]);
        const std::uint8_t* qs = blk + 1;
        float part = 0.0f;
#pragma unroll
        for (std::uint32_t q = 0; q < 16; ++q) {
          // Byte q carries element q in the low nibble and element q + 16 in
          // the high nibble.
          const std::uint32_t byte = qs[q];
          part += zs[b * 32 + q] * e2m1[byte & 0xF];
          part += zs[b * 32 + q + 16] * e2m1[byte >> 4];
        }
        s += scale * part;
      }
      hs[r] = ClampedSquaredRelu(s);
    }
    __syncthreads();
    // down: three rows per thread, 128 MXFP4 blocks per row.
    for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
      const std::uint32_t r = threadIdx.x + o * blockDim.x;
      const std::uint8_t* row =
          down + static_cast<std::size_t>(r) * kDownBlocks * 17;
      float s = 0.0f;
      for (std::uint32_t b = 0; b < kDownBlocks; ++b) {
        const std::uint8_t* blk = row + b * 17;
        const float scale = E8m0ToFloat(blk[0]);
        const std::uint8_t* qs = blk + 1;
        float part = 0.0f;
#pragma unroll
        for (std::uint32_t q = 0; q < 16; ++q) {
          const std::uint32_t byte = qs[q];
          part += hs[b * 32 + q] * e2m1[byte & 0xF];
          part += hs[b * 32 + q + 16] * e2m1[byte >> 4];
        }
        s += scale * part;
      }
      acc[o] += wgt * s;
    }
    __syncthreads();
  }

  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    ss += acc[o] * acc[o];
  }
  const float scale =
      rsqrtf(BlockSum(ss, shared) / static_cast<float>(kMoeLatent) + eps);
  float* orow = out + static_cast<std::size_t>(t) * kMoeLatent;
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    const std::uint32_t d = threadIdx.x + o * blockDim.x;
    orow[d] = acc[o] * scale * routed_norm[d];
  }
}

__device__ __forceinline__ float WaveMax(float v) {
#pragma unroll
  for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor(v, offset));
  }
  return v;
}

/// One 32-value q8_1 block per warp: each lane holds its own value, the block
/// scale is the warp maximum over 127, and lane 0 stores the pair the dot
/// products read (d, and d times the sum of the quants).
__device__ __forceinline__ void QuantizeQ8Warp(float value, std::int8_t* qs,
                                               __half2* ds,
                                               std::uint32_t lane) {
  const float amax = WaveMax(fabsf(value));
  const float d = amax / 127.0f;
  const std::int8_t q =
      amax == 0.0f ? 0 : static_cast<std::int8_t>(roundf(value / d));
  const float sumq = WaveSum(static_cast<float>(static_cast<int>(q)));
  qs[lane] = q;
  if (lane == 0) {
    *ds = make_half2(d, d * sumq);
  }
}

/// z -> q8_1 blocks, one block per token: 24 blocks over the eight warps.
__global__ void MoeRoutedQuantizeZKernel(const float* __restrict__ z,
                                         MoeQ8Block* __restrict__ z8,
                                         const int* ids, unsigned* routes, const float* weights, unsigned keep) {
  if (keep && threadIdx.x < kMoeTopK) {
    // Only the direct quantized path can consume this compact map. Every entry
    // is written: one of a left-out slot leads to its id -2, for which no kernel
    // reads an expert, and the second map marks that slot invalid.
    const unsigned slot=threadIdx.x, base=blockIdx.x*kMoeTopK;
    const bool empty = ids[base+slot] == -2;
    const float w=weights[base+slot];
    unsigned rank=0;
#pragma unroll
    for (unsigned j=0;j<kMoeTopK;++j) {
      const float other=weights[base+j];
      // Keep a unique deterministic order even for malformed weights.
      rank += isnan(w) ? (!isnan(other) || j<slot)
                       : (other>w || (other==w && j<slot));
    }
    if (rank<keep) routes[blockIdx.x*keep+rank]=base+slot;
    routes[gridDim.x*keep+base+slot]=rank<keep && !empty;
  } else if (!keep && routes && gridDim.x == 2 && threadIdx.x < 32) {
    const unsigned i = blockIdx.x * kMoeTopK + threadIdx.x;
    const int own = threadIdx.x < kMoeTopK ? ids[i] : -1;
    const int alt = threadIdx.x < kMoeTopK
        ? ids[(1 - blockIdx.x) * kMoeTopK + threadIdx.x] : -2;
    // A left-out slot shares with nothing, not even another left-out slot.
    unsigned pack = (threadIdx.x < kMoeTopK && own == -2) ? 0 : i + 1;
#pragma unroll
    for (unsigned j = 0; j < kMoeTopK; ++j) {
      if (own != -2 && own == __shfl(alt, j, 32))
        pack = blockIdx.x ? 0 : (pack | ((kMoeTopK + j + 1) << 8));
    }
    if (threadIdx.x < kMoeTopK) routes[i] = pack;
  } else if (routes && threadIdx.x < kMoeTopK) {
    const unsigned i = blockIdx.x * kMoeTopK + threadIdx.x;
    // A left-out slot owns no expert row, so it joins no duplicate group.
    if (ids[i] == -2) {
      routes[i] = 0;
    } else {
      unsigned pack = 0;
      for (int j = gridDim.x * kMoeTopK - 1; j >= 0; --j) {
        if (ids[j] == ids[i]) pack = (pack << 8) | (j + 1);
      }
      routes[i] = ((pack & 255) == i + 1) ? pack : 0;
    }
  }
  const std::uint32_t t = blockIdx.x;
  const float* row = z + static_cast<std::size_t>(t) * kMoeLatent;
  MoeQ8Block* out = z8 + static_cast<std::size_t>(t) * kUpBlocks;
  const std::uint32_t warp = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  for (std::uint32_t b = warp; b < kUpBlocks; b += kRouterWarps) {
    QuantizeQ8Warp(row[b * 32 + lane], out[b].qs, &out[b].ds, lane);
  }
}

/// Up projection for one (token, slot) row tile: a warp per output row, one
/// lane per q8_1 block of the 768-wide z, the clamped squared ReLU of each
/// row written into h.
__device__ __forceinline__ void MoeRoutedUpTile(const MoeQ8Block* __restrict__ z8,
                                  const std::int32_t* __restrict__ ids,
                                  const std::uint8_t* __restrict__ up_exps,
                                  float* __restrict__ h) {
  const std::uint32_t t = blockIdx.y / kMoeTopK;
  const std::uint32_t slot = blockIdx.y % kMoeTopK;
  // A left-out slot writes no hidden row; the combine skips its weight of 0.
  // The test is uniform: every thread of the block reads the same id.
  if (ids[static_cast<std::size_t>(t) * kMoeTopK + slot] == -2) {
    return;
  }
  const std::uint32_t expert = static_cast<std::uint32_t>(
      ids[static_cast<std::size_t>(t) * kMoeTopK + slot]);
  const MoeMxfp4Block* up = reinterpret_cast<const MoeMxfp4Block*>(
      up_exps + static_cast<std::size_t>(expert) * kMoeUpExpertBytes);
  const MoeQ8Block* zq = z8 + static_cast<std::size_t>(t) * kUpBlocks;
  float* hrow =
      h + (static_cast<std::size_t>(t) * kMoeTopK + slot) * kMoeExpertHidden;
  const std::uint32_t warp = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t begin = blockIdx.x * kUpTileRows;
  for (std::uint32_t r = begin + warp; r < begin + kUpTileRows;
       r += kRouterWarps) {
    float s = 0.0f;
    if (lane < kUpBlocks) {
      s = Mxfp4Q8BlockDot(
          up + static_cast<std::size_t>(r) * kUpBlocks + lane, zq + lane);
    }
    s = WaveSum(s);
    if (lane == 0) {
      hrow[r] = ClampedSquaredRelu(s);
    }
  }
}

// Keep the two 32-value activation blocks local until quantization.
template<bool Stripe = false>
__global__ __launch_bounds__(256) void VerifyUpQ8(const MoeQ8Block* __restrict__ z8,
                                  const std::int32_t* __restrict__ ids,
                                  const std::uint8_t* __restrict__ up_exps,
                                  MoeQ8Block* __restrict__ h8, const unsigned* map = nullptr) {
  const unsigned idx=Stripe ? blockIdx.x : blockIdx.y;
  const unsigned slot_id=map ? map[idx] : idx;
  const unsigned tile_id = Stripe ? blockIdx.y : blockIdx.x;
  const std::uint32_t t = slot_id / kMoeTopK;
  const std::uint32_t slot = slot_id % kMoeTopK;
  // A left-out slot writes no activation block; the combine skips its weight
  // of 0. The map never holds one, this covers the direct launch.
  if (ids[static_cast<std::size_t>(t) * kMoeTopK + slot] == -2) {
    return;
  }
  const std::uint32_t expert = static_cast<std::uint32_t>(
      ids[static_cast<std::size_t>(t) * kMoeTopK + slot]);
  const MoeMxfp4Block* up = reinterpret_cast<const MoeMxfp4Block*>(
      up_exps + static_cast<std::size_t>(expert) * kMoeUpExpertBytes);
  const MoeQ8Block* zq = z8 + static_cast<std::size_t>(t) * kUpBlocks;
  static_assert(kUpTileRows % kLanes == 0 &&
                kUpTileRows / kLanes <= kRouterWarps,
                "one warp per complete Q8 activation block");
  __shared__ float values[kUpTileRows];
  const std::uint32_t warp = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t begin = tile_id * kUpTileRows;
  for (std::uint32_t r = begin + warp; r < begin + kUpTileRows;
       r += kRouterWarps) {
    float s = 0.0f;
    if (lane < kUpBlocks) {
      s = Mxfp4Q8BlockDot(
          up + static_cast<std::size_t>(r) * kUpBlocks + lane, zq + lane);
    }
    s = WaveSum(s);
    if (lane == 0) {
      values[r-begin] = ClampedSquaredRelu(s);
    }
  }
  __syncthreads();
  if (warp < kUpTileRows/kLanes) {
    const unsigned col = warp*kLanes+lane;
    MoeQ8Block* out = h8 + slot_id*kDownBlocks + begin/kLanes + warp;
    QuantizeQ8Warp(values[col], out->qs, &out->ds, lane);
  }
}

// A token that selects an already active expert shares the up weight
// fetch. Preserve independent FP32 reductions and one Q8 output per slot.
// With different expert choices, run the normal single-row body.
template<unsigned N>
__device__ __forceinline__ void SharedUpTile(const MoeQ8Block* z8,
    const MoeMxfp4Block* w, MoeQ8Block* h8, unsigned pack, float* scratch) {
  const unsigned lane = threadIdx.x % kLanes;
  const unsigned warp = threadIdx.x / kLanes;
  const unsigned start = blockIdx.x * kUpTileRows;
  unsigned slots[N];
#pragma unroll
  for (unsigned i = 0; i < N; ++i)
    slots[i] = ((pack >> (8*i)) & 255u) - 1;
  for (unsigned r = warp; r < kUpTileRows; r += kRouterWarps) {
    float v[N]{};
    if (lane < kUpBlocks) {
      const auto* block = w + (start+r) * kUpBlocks + lane;
      // Reuse the original signed dot product, with exactly the same
      // scale and integer grouping for every row in the match.
#pragma unroll
      for (unsigned i = 0; i < N; ++i) {
        const auto* a = z8 + (slots[i] / kMoeTopK) * kUpBlocks + lane;
        v[i] = Mxfp4Q8BlockDot(block, a);
      }
    }
#pragma unroll
    for (unsigned i = 0; i < N; ++i) {
      const float sum = WaveSum(v[i]);
      if (!lane) scratch[i*kUpTileRows+r] = ClampedSquaredRelu(sum);
    }
  }
  __syncthreads();
  constexpr unsigned per = kUpTileRows/kLanes;
  static_assert(N*per <= kRouterWarps);
  if (warp < N*per) {
    const unsigned which = warp/per;
    auto* out = h8 + slots[which]*kDownBlocks + start/kLanes + warp%per;
    QuantizeQ8Warp(scratch[threadIdx.x], out->qs, &out->ds, lane);
  }
}

template<unsigned Max>
__global__ __launch_bounds__(256) void SharedUpVerify(
    const MoeQ8Block* __restrict__ z8, const int* __restrict__ ids,
    const unsigned* __restrict__ routes, const std::uint8_t* __restrict__ up,
    MoeQ8Block* __restrict__ h8) {
  const unsigned pack = routes[blockIdx.y];
  if (!pack) return;
  // The duplicate search leaves -2 out of every pack; this keeps a stale
  // pack away from an out-of-range read.
  if (ids[blockIdx.y] == -2) return;
  const auto* w = reinterpret_cast<const MoeMxfp4Block*>(
      up + static_cast<std::size_t>(ids[blockIdx.y])*kMoeUpExpertBytes);
  __shared__ float scratch[Max*kUpTileRows];
  if constexpr (Max == 3) {
    if (pack >> 16) {
      SharedUpTile<3>(z8,w,h8,pack,scratch);
      return;
    }
  }
  if (pack >> 8) SharedUpTile<2>(z8,w,h8,pack,scratch);
  else SharedUpTile<1>(z8,w,h8,pack,scratch);
}

/// h -> q8_1 blocks, one block per (token, slot): 128 blocks per row.
__global__ void MoeRoutedQuantizeHKernel(const float* __restrict__ h,
                                         MoeQ8Block* __restrict__ h8) {
  const std::uint32_t row = blockIdx.x;
  const float* src = h + static_cast<std::size_t>(row) * kMoeExpertHidden;
  MoeQ8Block* out = h8 + static_cast<std::size_t>(row) * kDownBlocks;
  const std::uint32_t warp = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  for (std::uint32_t b = warp; b < kDownBlocks; b += kRouterWarps) {
    QuantizeQ8Warp(src[b * 32 + lane], out[b].qs, &out[b].ds, lane);
  }
}

/// Down projection for one (token, slot) row tile: a warp per output row of
/// the 768, each lane taking four of the 128 q8_1 blocks of h.
template<bool Stripe = false>
__device__ __forceinline__ void MoeRoutedDownTile(const MoeQ8Block* __restrict__ h8,
                                    const std::int32_t* __restrict__ ids,
                                    const std::uint8_t* __restrict__ down_exps,
                                    float* __restrict__ partial, const unsigned* map = nullptr) {
  constexpr unsigned Tile = Stripe ? 16 : kDownTileRows;
  static_assert(kMoeLatent % Tile == 0 && Tile % kRouterWarps == 0);
  const unsigned idx=Stripe ? blockIdx.x : blockIdx.y;
  const unsigned slot_id=map ? map[idx] : idx;
  const unsigned tile_id = Stripe ? blockIdx.y : blockIdx.x;
  const std::uint32_t t = slot_id / kMoeTopK;
  const std::uint32_t slot = slot_id % kMoeTopK;
  // A left-out slot writes no partial row; the combine skips its weight of 0.
  // The map never holds one, this covers the direct launch.
  if (ids[static_cast<std::size_t>(t) * kMoeTopK + slot] == -2) {
    return;
  }
  const std::uint32_t expert = static_cast<std::uint32_t>(
      ids[static_cast<std::size_t>(t) * kMoeTopK + slot]);
  const MoeMxfp4Block* down = reinterpret_cast<const MoeMxfp4Block*>(
      down_exps + static_cast<std::size_t>(expert) * kMoeDownExpertBytes);
  const MoeQ8Block* hq =
      h8 + (static_cast<std::size_t>(t) * kMoeTopK + slot) * kDownBlocks;
  float* prow = partial + (static_cast<std::size_t>(t) * kMoeTopK + slot) *
                              kMoeLatent;
  const std::uint32_t warp = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t begin = tile_id * Tile;
  for (std::uint32_t r = begin + warp; r < begin + Tile;
       r += kRouterWarps) {
    const MoeMxfp4Block* row =
        down + static_cast<std::size_t>(r) * kDownBlocks;
    float s = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < kDownBlocks / kLanes; ++i) {
      const std::uint32_t b = lane + i * kLanes;
      s += Mxfp4Q8BlockDot(row + b, hq + b);
    }
    s = WaveSum(s);
    if (lane == 0) {
      prow[r] = s;
    }
  }
}

__global__ void MoeRoutedUpKernel(const MoeQ8Block* __restrict__ z8,
                                  const std::int32_t* __restrict__ ids,
                                  const std::uint8_t* __restrict__ up_exps,
                                  float* __restrict__ h) {
  MoeRoutedUpTile(z8, ids, up_exps, h);
}

template<bool Stripe = false>
__global__ void MoeRoutedDownKernel(const MoeQ8Block* __restrict__ h8,
                                    const std::int32_t* __restrict__ ids,
                                    const std::uint8_t* __restrict__ down_exps,
                                    float* __restrict__ partial, const unsigned* map = nullptr) {
  MoeRoutedDownTile<Stripe>(h8, ids, down_exps, partial, map);
}

// The owner decodes a weight block once for all matching slots. Each
// lane retains the original block sequence and wave reduction order.
template <bool Up, int Rows>
__global__ void MoeUnionKernel(const MoeQ8Block* __restrict__ input,
                               const int* __restrict__ ids,
                               const unsigned* __restrict__ routes,
                               const std::uint8_t* __restrict__ weights,
                               float* __restrict__ output) {
  const unsigned pack = routes[blockIdx.y];
  if (!pack) return;
  // The duplicate search leaves -2 out of every pack; this keeps a stale
  // pack away from an out-of-range read. The single-slot path checks the id
  // again inside its tile.
  if (ids[blockIdx.y] == -2) return;
  if (pack <= 255) {
    if constexpr (Up)
      MoeRoutedUpTile(input, ids, weights, output);
    else
      MoeRoutedDownTile(input, ids, weights, output);
    return;
  }
  constexpr unsigned blocks = Up ? kUpBlocks : kDownBlocks;
  constexpr unsigned width = Up ? kMoeExpertHidden : kMoeLatent;
  constexpr unsigned tile = Up ? kUpTileRows : kDownTileRows;
  const auto* base = reinterpret_cast<const MoeMxfp4Block*>(weights) +
      static_cast<std::size_t>(ids[blockIdx.y]) * width * blocks;
  const unsigned lane = threadIdx.x % kLanes;
  const unsigned start = blockIdx.x * tile;
  for (unsigned r = start + threadIdx.x / kLanes; r < start + tile;
       r += kRouterWarps) {
    float sum[Rows]{};
#pragma unroll
    for (unsigned b = lane; b < blocks; b += kLanes) {
      const auto* w = base + r * blocks + b;
      const float d = E8m0ToFloat(w->e) * 0.5f;
      int2 v[4];
#pragma unroll
      for (unsigned k = 0; k < 4; ++k)
        v[k] = TableLookup16(LoadFourBytes(w->qs, k));
#pragma unroll
      for (int j = 0; j < Rows; ++j) {
        const unsigned slot = (pack >> (8 * j)) & 255;
        if (!slot) continue;
        const unsigned src = Up ? (slot - 1) / kMoeTopK : slot - 1;
        const auto* q = input + src * blocks + b;
        const int* a = reinterpret_cast<const int*>(q->qs);
        int acc = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc = Dot4(v[k].x, a[k], acc);
          acc = Dot4(v[k].y, a[k + 4], acc);
        }
        sum[j] += (d * __low2float(q->ds)) * static_cast<float>(acc);
      }
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      const unsigned slot = (pack >> (8 * j)) & 255;
      if (!slot) continue;
      const float v = WaveSum(sum[j]);
      if (lane == 0)
        output[(slot - 1) * width + r] = Up ? ClampedSquaredRelu(v) : v;
    }
  }
}

/// Weighted sum of the ten slot rows, rmsnorm, routed_norm: one block per
/// token, three of the 768 rows per thread.
__global__ void MoeRoutedCombineKernel(const float* __restrict__ partial,
                                       const float* __restrict__ weights,
                                       const float* __restrict__ routed_norm,
                                       float* __restrict__ out, float eps, const unsigned* valid) {
  __shared__ float shared[kLanes];
  const std::uint32_t t = blockIdx.x;
  float acc[kOwnedDown];
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    acc[o] = 0.0f;
  }
  for (std::uint32_t slot = 0; slot < kMoeTopK; ++slot) {
    if (valid && !valid[t*kMoeTopK+slot]) continue;
    const float w = weights[static_cast<std::size_t>(t) * kMoeTopK + slot];
    // A zero weight adds nothing, and its row may hold old memory: 0 times
    // infinity is not a number, so the row is not read at all.
    if (w == 0.0f) continue;
    const float* p = partial +
                     (static_cast<std::size_t>(t) * kMoeTopK + slot) *
                         kMoeLatent;
#pragma unroll
    for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
      acc[o] = fmaf(w, p[threadIdx.x + o * kThreads], acc[o]);
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    ss += acc[o] * acc[o];
  }
  const float scale =
      rsqrtf(BlockSum(ss, shared) / static_cast<float>(kMoeLatent) + eps);
  float* orow = out + static_cast<std::size_t>(t) * kMoeLatent;
#pragma unroll
  for (std::uint32_t o = 0; o < kOwnedDown; ++o) {
    const std::uint32_t d = threadIdx.x + o * kThreads;
    orow[d] = acc[o] * scale * routed_norm[d];
  }
}

bool Launched(hipError_t error) { return error == hipSuccess; }

/// A device buffer that outlives a call: the launchers are single-threaded, so
/// one buffer grown on demand keeps the steady-state path allocation-free.
/// Growing synchronizes first, because a previous call may still be reading
/// the old buffer on its stream.
struct PersistentBuffer {
  float* data = nullptr;
  std::size_t capacity = 0;
};

float* Reserve(PersistentBuffer& buffer, std::size_t floats) {
  if (floats <= buffer.capacity) {
    return buffer.data;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    return nullptr;
  }
  if (buffer.data != nullptr) {
    (void)hipFree(buffer.data);
    buffer.data = nullptr;
    buffer.capacity = 0;
  }
  void* allocation = nullptr;
  if (hipMalloc(&allocation, floats * sizeof(float)) != hipSuccess) {
    return nullptr;
  }
  buffer.data = static_cast<float*>(allocation);
  buffer.capacity = floats;
  return buffer.data;
}

/// Scores and probabilities for every token (the router's two passes).
PersistentBuffer g_router_scratch;
/// Quantized activations, hidden rows and per-slot rows for the routed path.
PersistentBuffer g_routed_scratch;

/// Expert rows per block and rows each warp keeps in flight. A small batch
/// spreads over 64 blocks per token, where the gate streams from memory and
/// one row per warp already saturates it; wider batches use fewer blocks (so
/// the 12 KiB stream row is not copied 64 times per token) and four rows per
/// warp step, because those reads come from cache and request depth is then
/// the limit.
struct RouterTiling {
  std::uint32_t rows;
  std::uint32_t step;
};

RouterTiling RouterTile(std::uint32_t tokens) {
  if (tokens <= 32) {
    return {kRouterRowsPerBlock, 1};  // 64 blocks per token
  }
  if (tokens <= 128) {
    return {64, 4};  // 8 blocks per token
  }
  return {128, 4};  // 4 blocks per token
}

}  // namespace

bool MoeRouter(const float* sc, const float* gate_inp, const float* bias,
               std::int32_t* ids, float* weights, std::uint32_t tokens,
               hipStream_t stream, float floor, bool leave_out) {
  if (sc == nullptr || gate_inp == nullptr || bias == nullptr ||
      ids == nullptr || weights == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  // Ten slots share one token, so the largest share is at least a tenth and
  // the heaviest expert always stays.
  floor = MoeClampFloor(floor);
  const std::size_t per_token = 2 * static_cast<std::size_t>(kMoeExperts);
  float* scratch = Reserve(g_router_scratch, per_token * tokens);
  if (scratch == nullptr) {
    return false;
  }
  float* prob = scratch;
  float* score = scratch + static_cast<std::size_t>(tokens) * kMoeExperts;
  const RouterTiling tile = RouterTile(tokens);
  const dim3 score_grid(kMoeExperts / tile.rows, tokens);
  if (tile.step == 1) {
    hipLaunchKernelGGL(MoeRouterScoreKernel<1>, score_grid, dim3(kThreads), 0,
                       stream, sc, gate_inp, bias, prob, score, tile.rows);
  } else {
    hipLaunchKernelGGL(MoeRouterScoreKernel<4>, score_grid, dim3(kThreads), 0,
                       stream, sc, gate_inp, bias, prob, score, tile.rows);
  }
  if (!Launched(hipGetLastError())) {
    return false;
  }
  hipLaunchKernelGGL(MoeRouterTopKKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, prob, score, ids, weights, floor, leave_out);
  return Launched(hipGetLastError());
}

bool MoeRouted(const float* z, const std::int32_t* ids,
               const float* weights, const void* up_exps,
               const void* down_exps, const float* routed_norm, float* out,
               std::uint32_t tokens, float eps, hipStream_t stream, bool dedup) {
  if (z == nullptr || ids == nullptr || weights == nullptr ||
      up_exps == nullptr || down_exps == nullptr || routed_norm == nullptr ||
      out == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  const std::uint8_t* up = static_cast<const std::uint8_t*>(up_exps);
  const std::uint8_t* down = static_cast<const std::uint8_t*>(down_exps);
  if (tokens > kMoeRoutedFastTokens) {
    hipLaunchKernelGGL(MoeRoutedKernel, dim3(tokens), dim3(kThreads), 0,
                       stream, z, ids, weights, up, down, routed_norm, out,
                       eps);
    return Launched(hipGetLastError());
  }
  // Quantized-activation path: one arena holds z8, h8, h and the slot rows.
  const std::size_t rows = static_cast<std::size_t>(tokens) * kMoeTopK;
  const std::size_t z_blocks = static_cast<std::size_t>(tokens) * kUpBlocks;
  const std::size_t row_blocks = rows * kDownBlocks;
  const std::size_t floats = (z_blocks + row_blocks) * kQ8BlockFloats +
                             rows * (kMoeExpertHidden + kMoeLatent);
  float* arena = Reserve(g_routed_scratch, floats + 2*rows);
  if (arena == nullptr) {
    return false;
  }
  MoeQ8Block* z8 = reinterpret_cast<MoeQ8Block*>(arena);
  MoeQ8Block* h8 = z8 + z_blocks;
  float* h = reinterpret_cast<float*>(h8 + row_blocks);
  float* partial = h + rows * kMoeExpertHidden;
  auto* routes = dedup && tokens >= 2 && tokens <= 4
      ? reinterpret_cast<unsigned*>(arena + floats) : nullptr;
  static const unsigned share = [] {
    const char* v = std::getenv("SUPERROC_NEMO_SHARE_UP");
    return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? unsigned(v[0]-'0') : 0u;
  }();
  const bool join = !routes && ((tokens == 2 && (share & 1u)) ||
                                (tokens == 3 && (share & 2u)));
  static const bool fused_up = [] {
    const char* v = std::getenv("SUPERROC_NEMO_FUSED_UP");
    return v && v[0]=='1' && !v[1];
  }();
  static const bool fused_multi = [] {
    const char* v = std::getenv("SUPERROC_NEMO_EXPERT3");
    return v && v[0] == '1' && !v[1];
  }();
  // Each y tile owns one (token, slot) row. Increasing gridUp.y needs
  // no change to its two local Q8 blocks. Union routes have other owners.
  const bool direct_h = !routes &&
      ((tokens == 2 && fused_up) ||
       ((tokens == 3 || tokens == 4) && fused_multi));
  // Sweep the same output slice across every routed slot first. Two
  // tokens that picked the same expert can now reuse cache lines without
  // sorting, merging slots, or adding a synchronization point.
  static const unsigned stripe = [] {
    const char* e = std::getenv("SUPERROC_NEMO_STRIPE");
    return e && e[0] >= '1' && e[0] <= '3' && !e[1] ? unsigned(e[0]-'0') : 0u;
  }();
  static const unsigned limit=[] {
    const char* e=std::getenv("SUPERROC_NEMO_VERIFY_KEEP");
    return e && e[0]>='5' && e[0]<='9' && !e[1] ? unsigned(e[0]-'0') : 0u;
  }();
  const unsigned keep=direct_h && tokens<=3 ? limit : 0;
  auto* plan = (join || keep) ? reinterpret_cast<unsigned*>(arena + floats) : routes;
  hipLaunchKernelGGL(MoeRoutedQuantizeZKernel, dim3(tokens), dim3(kThreads),
                     0, stream, z, z8, ids, plan, weights, keep);
  if (!Launched(hipGetLastError())) return false;
  const dim3 gridUp(kMoeExpertHidden / kUpTileRows, rows);
  if (keep) {
    VerifyUpQ8<false><<<dim3(kMoeExpertHidden/kUpTileRows,tokens*keep),kThreads,0,stream>>>(
        z8,ids,up,h8,plan);
  } else if (direct_h && join) {
    if (tokens == 2)
      SharedUpVerify<2><<<gridUp,kThreads,0,stream>>>(z8,ids,plan,up,h8);
    else
      SharedUpVerify<3><<<gridUp,kThreads,0,stream>>>(z8,ids,plan,up,h8);
  } else if (direct_h && (stripe & 1u)) {
    const dim3 slices(rows, kMoeExpertHidden / kUpTileRows);
    VerifyUpQ8<true><<<slices,kThreads,0,stream>>>(z8,ids,up,h8);
  } else if (direct_h) {
    VerifyUpQ8<false><<<gridUp,kThreads,0,stream>>>(z8,ids,up,h8);
  } else if (!routes) {
    MoeRoutedUpKernel<<<gridUp, kThreads, 0, stream>>>(z8, ids, up, h);
  } else if (tokens == 2) {
    MoeUnionKernel<true, 2><<<gridUp, kThreads, 0, stream>>>(
        z8, ids, routes, up, h);
  } else {
    MoeUnionKernel<true, 4><<<gridUp, kThreads, 0, stream>>>(
        z8, ids, routes, up, h);
  }
  if (!Launched(hipGetLastError())) {
    return false;
  }
  if (!direct_h) {
    hipLaunchKernelGGL(MoeRoutedQuantizeHKernel, dim3(rows), dim3(kThreads), 0,
                       stream, h, h8);
    if (!Launched(hipGetLastError())) {
      return false;
    }
  }
  const dim3 gridDown(kMoeLatent / kDownTileRows, rows);
  if (keep) {
    MoeRoutedDownKernel<true><<<dim3(tokens*keep,kMoeLatent/16),kThreads,0,stream>>>(
        h8,ids,down,partial,plan);
  } else if (direct_h && (stripe & 2u)) {
    const dim3 slices(rows, kMoeLatent / 16);
    MoeRoutedDownKernel<true><<<slices, kThreads, 0, stream>>>(h8, ids, down, partial);
  } else if (!routes) {
    MoeRoutedDownKernel<false><<<gridDown, kThreads, 0, stream>>>(h8, ids, down, partial);
  } else if (tokens == 2) {
    MoeUnionKernel<false, 2><<<gridDown, kThreads, 0, stream>>>(
        h8, ids, routes, down, partial);
  } else {
    MoeUnionKernel<false, 4><<<gridDown, kThreads, 0, stream>>>(
        h8, ids, routes, down, partial);
  }
  if (!Launched(hipGetLastError())) {
    return false;
  }
  hipLaunchKernelGGL(MoeRoutedCombineKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, partial, weights, routed_norm, out, eps, keep ? plan+tokens*keep : nullptr);
  return Launched(hipGetLastError());
}

}  // namespace superroc::models::nemochonk::rocm
