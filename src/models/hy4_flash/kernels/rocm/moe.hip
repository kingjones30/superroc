#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/amd/wmma.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/hy4_flash/kernels/rocm/moe.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint32_t kLanes = 32;
constexpr std::uint32_t kWarps = kThreads / kLanes;
constexpr std::uint32_t kTile = 16;

// The score pass: one warp per expert row, so a token's 512 rows spread over
// 64 blocks. Slots per thread in the selection pass.
constexpr std::uint32_t kRouterWarps = kWarps;
constexpr std::uint32_t kRouterRowsPerBlock = kRouterWarps;
constexpr std::uint32_t kRouterRowsPerThread = kMoeExperts / kThreads;
static_assert(kMoeExperts % kRouterRowsPerBlock == 0, "expert rows tile");
static_assert(kMoeExperts == kRouterRowsPerThread * kThreads,
              "selection rows split evenly");
static_assert(kMoeUsed <= kMoeExperts, "slots fit the expert set");

namespace qfn = superroc::models::qwen38_flash_next::rocm;

__device__ __forceinline__ float WaveSum(float v) {
  for (int offset = 32 / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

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

PersistentBuffer g_router_scratch;

// One block per (token, expert-row tile): the 3,072-wide stream row goes to
// shared once, then each warp walks the tile in groups of kStep rows and leaves
// a sigmoid and its biased score behind. A group keeps kStep gate rows in
// flight. The tile comes from the grid's x dimension and rows_per_block, the
// token from y; every tile is a multiple of kRouterWarps * kStep so the groups
// are always full.
template<std::uint32_t kStep>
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
        acc[s] =
            fmaf(x, g[static_cast<std::size_t>(s) * kMoeRouterIn + d], acc[s]);
      }
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStep; ++s) {
      const float total = WaveSum(acc[s]);
      if (lane == 0) {
        const std::uint32_t e = e0 + s;
        const std::size_t at = static_cast<std::size_t>(t) * kMoeExperts + e;
        const float p = Sigmoid(total);
        prob[at] = p;
        score[at] = p + bias[e];
      }
    }
  }
}

// Wide passes of the router: one block works out 128 tokens by 128 experts
// with the matrix instruction of the chip. The 3,072 columns come in 96
// stages of 32; gate and token tiles become halves as they load and each keep
// two stages (32 KiB together), so the next stage reads while the current one
// is multiplied. Eight waves: wave w owns tokens 16w .. 16w+15 and all 128
// experts, eight 16x16 accumulators that stay in float32. A stage is two K
// tiles of 16: the wave's token rows load once a K tile, then the eight expert
// tiles follow, acc[c] = WmmaF16(token tile, expert tile, acc[c]).
constexpr std::uint32_t kRouterHalfTokens = 128;
constexpr std::uint32_t kRouterHalfExperts = 128;
constexpr std::uint32_t kRouterHalfStage = 32;
constexpr std::uint32_t kRouterHalfStages = kMoeRouterIn / kRouterHalfStage;
constexpr std::uint32_t kRouterHalfAcc = kRouterHalfExperts / kTile;
static_assert(kRouterHalfTokens == kRouterHalfExperts, "square 128 block");
static_assert(kMoeRouterIn % kRouterHalfStage == 0, "columns split by stage");
static_assert(kRouterHalfStage == 2 * kTile, "two K tiles a stage");

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaF16(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ v16h LoadHalf16(const __half* p) {
  v16h f;
  __builtin_memcpy(&f, p, sizeof(f));
  return f;
}

__global__ __launch_bounds__(kThreads) void MoeRouterHalfKernel(
    const float* __restrict__ a, const float* __restrict__ gate_inp,
    const float* __restrict__ bias, float* __restrict__ prob,
    float* __restrict__ score, std::uint32_t tokens) {
  __shared__ __attribute__((
      aligned(32))) __half s_a[2][kRouterHalfTokens * kRouterHalfStage];
  __shared__ __attribute__((
      aligned(32))) __half s_g[2][kRouterHalfExperts * kRouterHalfStage];

  const std::uint32_t t0 = blockIdx.x * kRouterHalfTokens;
  const std::uint32_t e0 = blockIdx.y * kRouterHalfExperts;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t row = tid >> 1;                    // 0 .. 127
  const std::uint32_t c0 = (tid & 1U) != 0U ? 16U : 0U;  // half a row a thread

  const auto load_stage = [&](std::uint32_t stage, std::uint32_t buf) {
    const std::uint32_t kc = stage * kRouterHalfStage + c0;
    const std::uint32_t toff = row * kRouterHalfStage + c0;
    const std::uint32_t t = t0 + row;
    if (t < tokens) {
      const float* src = a + static_cast<std::size_t>(t) * kMoeRouterIn + kc;
#pragma unroll
      for (std::uint32_t j = 0; j < 16; ++j) {
        s_a[buf][toff + j] = __float2half_rn(src[j]);
      }
    } else {
      // A token of the last tile that does not exist loads as zero and its
      // sums are never written.
#pragma unroll
      for (std::uint32_t j = 0; j < 16; ++j) {
        s_a[buf][toff + j] = __float2half_rn(0.0f);
      }
    }
    const float* gsrc =
        gate_inp + static_cast<std::size_t>(e0 + row) * kMoeRouterIn + kc;
#pragma unroll
    for (std::uint32_t j = 0; j < 16; ++j) {
      s_g[buf][toff + j] = __float2half_rn(gsrc[j]);
    }
  };

  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane & 15U;  // output column / input row in a tile
  const std::uint32_t half = lane >> 4;  // output row parity
  const std::uint32_t arow = kTile * wave + sub;  // this lane's token row

  v8f acc[kRouterHalfAcc];
#pragma unroll
  for (std::uint32_t c = 0; c < kRouterHalfAcc; ++c) {
    acc[c] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  }

  load_stage(0, 0);
  __syncthreads();
  for (std::uint32_t stage = 0; stage < kRouterHalfStages; ++stage) {
    const std::uint32_t buf = stage & 1U;
    if (stage + 1 < kRouterHalfStages) {
      load_stage(stage + 1, 1U - buf);
    }
#pragma unroll
    for (std::uint32_t kt = 0; kt < 2; ++kt) {
      const v16h av =
          LoadHalf16(&s_a[buf][arow * kRouterHalfStage + kt * kTile]);
#pragma unroll
      for (std::uint32_t c = 0; c < kRouterHalfAcc; ++c) {
        const v16h bv = LoadHalf16(
            &s_g[buf][(kTile * c + sub) * kRouterHalfStage + kt * kTile]);
        acc[c] = WmmaF16(av, bv, acc[c]);
      }
    }
    __syncthreads();
  }

  // Which lane holds which output, as MlaAttendTileKernel reads its scores:
  // row 2 * l + half, column sub.
  const std::uint32_t base = t0 + kTile * wave;
#pragma unroll
  for (std::uint32_t c = 0; c < kRouterHalfAcc; ++c) {
    const std::uint32_t e = e0 + kTile * c + sub;
    const float b = bias[e];
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::uint32_t t = base + 2U * l + half;
      if (t < tokens) {
        const std::size_t at = static_cast<std::size_t>(t) * kMoeExperts + e;
        const float p = Sigmoid(acc[c][l]);
        prob[at] = p;
        score[at] = p + b;
      }
    }
  }
}

// One block per token: the 512 sigmoid probabilities and biased scores come
// into shared, then 16 rounds each pick the largest unused score (ties to the
// lower expert id) with warp shuffles and one cross-warp step. Slot weights
// close to scale * p / sum(p) over the 16 picks, in float32.
__global__ void MoeRouterTopKKernel(const float* __restrict__ prob,
                                    const float* __restrict__ score,
                                    std::int32_t* __restrict__ ids,
                                    float* __restrict__ weights) {
  __shared__ float s_prob[kMoeExperts];
  __shared__ float s_score[kMoeExperts];
  __shared__ std::uint8_t s_used[kMoeExperts];
  __shared__ float s_val[kRouterWarps];
  __shared__ std::int32_t s_idx[kRouterWarps];
  __shared__ std::int32_t s_ids[kMoeUsed];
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
  for (std::uint32_t k = 0; k < kMoeUsed; ++k) {
    float best = -INFINITY;
    std::int32_t best_i = -1;
    for (std::uint32_t o = 0; o < kRouterRowsPerThread; ++o) {
      const std::uint32_t e = threadIdx.x + o * kThreads;
      if (s_used[e] != 0) {
        continue;
      }
      const float v = s_score[e];
      if (v > best || (v == best &&
                       (best_i < 0 || static_cast<std::int32_t>(e) < best_i))) {
        best = v;
        best_i = static_cast<std::int32_t>(e);
      }
    }
    for (int offset = static_cast<int>(kLanes) / 2; offset > 0; offset >>= 1) {
      const float ov = __shfl_down(best, offset);
      const std::int32_t oi = __shfl_down(best_i, offset);
      if (ov > best || (ov == best && oi >= 0 && (best_i < 0 || oi < best_i))) {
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
        if (s_val[w] > top || (s_val[w] == top && s_idx[w] >= 0 &&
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
    for (std::uint32_t k = 0; k < kMoeUsed; ++k) {
      if (s_ids[k] >= 0) {
        sum += s_prob[static_cast<std::uint32_t>(s_ids[k])];
      }
    }
    const float norm = sum > 0.0f ? kMoeScale / sum : 0.0f;
    std::int32_t* out_ids = ids + static_cast<std::size_t>(t) * kMoeUsed;
    float* out_w = weights + static_cast<std::size_t>(t) * kMoeUsed;
    for (std::uint32_t k = 0; k < kMoeUsed; ++k) {
      // A pick always lands on one of the 512 rows; the guard keeps a
      // hypothetical empty round away from an out-of-range read.
      const std::uint32_t e =
          static_cast<std::uint32_t>(s_ids[k] >= 0 ? s_ids[k] : 0);
      out_ids[k] = static_cast<std::int32_t>(e);
      out_w[k] = s_prob[e] * norm;
    }
  }
}

std::uint32_t AppendBlocks(const std::uint32_t* counts, int n_expert,
                           std::uint32_t tile_rows, std::uint32_t row_tiles,
                           std::int32_t* tiles, std::uint32_t n_tiles) {
  const std::uint32_t experts = static_cast<std::uint32_t>(n_expert);
  const std::uint32_t begin = n_tiles;
  std::uint32_t full = 0;
  std::uint32_t light = 0;
  for (std::uint32_t e = 0; e < experts; ++e) {
    const std::uint32_t r = counts[e];
    full += r / tile_rows;
    light += r % tile_rows != 0 ? 1U : 0U;
  }
  const std::uint32_t total = full + light;
  std::uint32_t e_full = 0;
  std::uint32_t j_full = 0;
  std::uint32_t e_light = 0;
  std::uint32_t done_full = 0;
  std::uint32_t done_light = 0;
  const auto next_full = [&] {
    while (e_full < experts && j_full >= counts[e_full] / tile_rows) {
      ++e_full;
      j_full = 0;
    }
    return e_full | ((j_full++) << 16);
  };
  const auto next_light = [&] {
    while (e_light < experts && counts[e_light] % tile_rows == 0) {
      ++e_light;
    }
    const std::uint32_t tile = e_light | ((counts[e_light] / tile_rows) << 16);
    ++e_light;
    return tile;
  };
  for (std::uint32_t t = 0; t < total; ++t) {
    const bool take_full =
        done_light == light ||
        (done_full < full && static_cast<std::uint64_t>(done_full) * light <=
                                 static_cast<std::uint64_t>(done_light) * full);
    const std::uint32_t tile = take_full ? next_full() : next_light();
    done_full += take_full ? 1U : 0U;
    done_light += take_full ? 0U : 1U;
    for (std::uint32_t r = 0; r < row_tiles; ++r) {
      tiles[n_tiles++] = static_cast<std::int32_t>((tile & 0x3FFU) | (r << 10) |
                                                   (tile & 0xFFFF0000U));
    }
  }
  return n_tiles - begin;
}

__global__ void MoePromptCombineKernel(const __half* __restrict__ down_half,
                                       const float* __restrict__ weights,
                                       float* __restrict__ y,
                                       std::uint32_t tokens) {
  const std::uint32_t t = blockIdx.x;
  if (t >= tokens) {
    return;
  }
  const float* w = weights + static_cast<std::size_t>(t) * kMoeUsed;
  const __half* rows =
      down_half + static_cast<std::size_t>(t) * kMoeUsed * kMoeWidth;
  float* orow = y + static_cast<std::size_t>(t) * kMoeWidth;
  for (std::uint32_t i = threadIdx.x; i < kMoeWidth; i += blockDim.x) {
    double acc = 0.0;
    for (std::uint32_t s = 0; s < kMoeUsed; ++s) {
      const float part =
          __half2float(rows[static_cast<std::size_t>(s) * kMoeWidth + i]);
      acc += static_cast<double>(w[s]) * static_cast<double>(part);
    }
    orow[i] = static_cast<float>(acc);
  }
}

// Expert rows per block and rows each warp keeps in flight. A small batch
// spreads over 64 blocks per token, where the gate streams from memory and one
// row per warp already saturates it; wider batches use fewer blocks (so the
// 12 KiB stream row is not copied 64 times per token) and four rows per warp
// step, because those reads come from cache and request depth is then the
// limit.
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

// The score path the router took before the tile kernel: one block per
// (token, expert tile), kStep gate rows a warp step. MoeRouter keeps it for
// batches of 128 tokens or less; the test holds it against the tile kernel.
bool MoeRouterLegacy(const float* a, const float* gate_inp, const float* bias,
                     std::int32_t* ids, float* weights, std::uint32_t tokens,
                     hipStream_t stream) {
  if (a == nullptr || gate_inp == nullptr || bias == nullptr ||
      ids == nullptr || weights == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > kMoePromptRows) {
    return false;
  }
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
                       stream, a, gate_inp, bias, prob, score, tile.rows);
  } else {
    hipLaunchKernelGGL(MoeRouterScoreKernel<4>, score_grid, dim3(kThreads), 0,
                       stream, a, gate_inp, bias, prob, score, tile.rows);
  }
  if (!Launched(hipPeekAtLastError())) {
    return false;
  }
  hipLaunchKernelGGL(MoeRouterTopKKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, prob, score, ids, weights);
  return Launched(hipPeekAtLastError());
}

bool MoeRouter(const float* a, const float* gate_inp, const float* bias,
               std::int32_t* ids, float* weights, std::uint32_t tokens,
               hipStream_t stream) {
  if (a == nullptr || gate_inp == nullptr || bias == nullptr ||
      ids == nullptr || weights == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > kMoePromptRows) {
    return false;
  }
  if (tokens <= kRouterHalfTokens) {
    return MoeRouterLegacy(a, gate_inp, bias, ids, weights, tokens, stream);
  }
  const std::size_t per_token = 2 * static_cast<std::size_t>(kMoeExperts);
  float* scratch = Reserve(g_router_scratch, per_token * tokens);
  if (scratch == nullptr) {
    return false;
  }
  float* prob = scratch;
  float* score = scratch + static_cast<std::size_t>(tokens) * kMoeExperts;
  // The token index is the fastest grid dimension, so each gate tile of 128
  // experts stays in the cache while every token tile of the batch reads it.
  const dim3 tile_grid((tokens + kRouterHalfTokens - 1) / kRouterHalfTokens,
                       kMoeExperts / kRouterHalfExperts);
  hipLaunchKernelGGL(MoeRouterHalfKernel, tile_grid, dim3(kThreads), 0, stream,
                     a, gate_inp, bias, prob, score, tokens);
  if (!Launched(hipPeekAtLastError())) {
    return false;
  }
  hipLaunchKernelGGL(MoeRouterTopKKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, prob, score, ids, weights);
  return Launched(hipPeekAtLastError());
}

namespace {
// Says why the shared expert kernels refused: their code is lost otherwise.
bool ExpertsDone(int code, std::uint32_t rows) {
  if (code != 0) {
    std::fprintf(stderr, "hy4_flash experts: code %d for %u rows\n", code,
                 rows);
  }
  return code == 0;
}
}  // namespace

bool MoeExpertsRows(const MoeStacks& experts, const float* z,
                    const std::int32_t* ids, const float* weights, float* out,
                    std::uint32_t tokens, hipStream_t stream) {
  if (z == nullptr || ids == nullptr || weights == nullptr || out == nullptr ||
      experts.gate == nullptr || experts.up == nullptr ||
      experts.down == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > kMoeDecodeRows) {
    return false;
  }
  std::uint16_t type_raw = 0;
  std::memcpy(&type_raw, &experts.type, sizeof(type_raw));
  if (type_raw != 100 && type_raw != 101) {
    return false;
  }
  const int qtype = static_cast<int>(type_raw);
  // The batch path refuses a single row; one token takes the per-row entry,
  // which the header says computes the same bits.
  if (tokens == 1) {
    const int rc = superroc_fp4_expert_ffn_dev(
        qtype, experts.gate, experts.up, experts.down, z, ids, weights,
        static_cast<int>(kMoeUsed), static_cast<int>(kMoeExperts),
        static_cast<int>(kMoeWidth), static_cast<int>(kMoeWidth), kMoeLimit,
        out, stream);
    return ExpertsDone(rc, tokens);
  }
  const int rc = superroc_fp4_expert_ffn_dev_batch(
      qtype, experts.gate, experts.up, experts.down, z, ids, weights,
      static_cast<int>(tokens), static_cast<int>(kMoeUsed),
      static_cast<int>(kMoeExperts), static_cast<int>(kMoeWidth),
      static_cast<int>(kMoeWidth), kMoeLimit, out, stream, 1);
  return ExpertsDone(rc, tokens);
}

std::size_t MoePromptWorkBytes(std::uint32_t tokens) {
  if (tokens < 9 || tokens > kMoePromptRows) {
    return 0;
  }
  const std::size_t slots = static_cast<std::size_t>(tokens) * kMoeUsed;
  const std::size_t experts = kMoeExperts;
  const std::size_t compact_rows =
      qfn::RoutedCompactRows(slots, experts) * sizeof(std::int32_t);
  const std::size_t cap =
      32 * ((slots + experts * 15) / 16 + experts + 1) * sizeof(std::int32_t);
  return experts * sizeof(std::uint32_t) +
         (experts + 1) * sizeof(std::int32_t) + experts * sizeof(std::int32_t) +
         2 * compact_rows + cap +
         static_cast<std::size_t>(tokens) * kMoeWidth * sizeof(__half) +
         slots * static_cast<std::size_t>(kMoeWidth) * sizeof(__half) * 2;
}

static bool MoeExpertsPromptImpl(const MoeStacks& experts, const float* z,
                                 const std::int32_t* ids, const float* weights,
                                 float* out, std::uint32_t tokens, void* work,
                                 std::uint32_t down_tile_rows,
                                 hipStream_t stream) {
  if (z == nullptr || ids == nullptr || weights == nullptr || out == nullptr ||
      work == nullptr || experts.gate == nullptr || experts.up == nullptr ||
      experts.down == nullptr || down_tile_rows == 0) {
    return false;
  }
  if (tokens < 9 || tokens > kMoePromptRows) {
    return false;
  }
  std::uint16_t type_raw = 0;
  std::memcpy(&type_raw, &experts.type, sizeof(type_raw));
  if (type_raw != 100 && type_raw != 101) {
    return false;
  }
  const qfn::WeightType wt = type_raw == 100
                                 ? qfn::WeightType::kQ4_0_ROCMFP4
                                 : qfn::WeightType::kQ4_0_ROCMFP4_FAST;
  const std::size_t slots = static_cast<std::size_t>(tokens) * kMoeUsed;
  const std::size_t compact_rows = qfn::RoutedCompactRows(slots, kMoeExperts);
  const std::size_t cap =
      32 * ((slots + kMoeExperts * 15) / 16 + kMoeExperts + 1);
  char* p = static_cast<char*>(work);
  auto* counts = reinterpret_cast<std::uint32_t*>(p);
  p += kMoeExperts * sizeof(std::uint32_t);
  auto* bounds = reinterpret_cast<std::int32_t*>(p);
  p += (kMoeExperts + 1) * sizeof(std::int32_t);
  auto* cursors = reinterpret_cast<std::int32_t*>(p);
  p += kMoeExperts * sizeof(std::int32_t);
  auto* rows_token = reinterpret_cast<std::int32_t*>(p);
  p += compact_rows * sizeof(std::int32_t);
  auto* rows_slot = reinterpret_cast<std::int32_t*>(p);
  p += compact_rows * sizeof(std::int32_t);
  auto* blocks = reinterpret_cast<std::int32_t*>(p);
  p += cap * sizeof(std::int32_t);
  auto* x_half = reinterpret_cast<__half*>(p);
  p += static_cast<std::size_t>(tokens) * kMoeWidth * sizeof(__half);
  auto* up_half = reinterpret_cast<__half*>(p);
  p += slots * kMoeWidth * sizeof(__half);
  auto* down_half = reinterpret_cast<__half*>(p);

  qfn::ExpertCounts(ids, counts, tokens, kMoeExperts, kMoeUsed, stream);
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  std::vector<std::uint32_t> counts_host(kMoeExperts);
  if (hipMemcpyAsync(counts_host.data(), counts,
                     kMoeExperts * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                     stream) != hipSuccess) {
    return false;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return false;
  }
  const std::uint32_t row_tiles_down = (kMoeWidth + 127) / 128;
  std::vector<std::int32_t> blocks_host(cap);
  std::uint32_t n_tiles = 0;
  const std::uint32_t down_blocks =
      AppendBlocks(counts_host.data(), kMoeExperts, down_tile_rows,
                   row_tiles_down, blocks_host.data(), n_tiles);
  n_tiles += down_blocks;
  const std::uint32_t pair_offset = n_tiles;
  // The limited gate/up launch has its rows of outputs in its own grid: one
  // entry for an expert and 128 of its tokens, without a row tile.
  for (std::uint32_t e = 0; e < kMoeExperts; ++e) {
    for (std::uint32_t j = 0; j * 128 < counts_host[e]; ++j) {
      blocks_host[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
    }
  }
  const std::uint32_t pair_tiles = n_tiles - pair_offset;
  if (n_tiles != 0 &&
      hipMemcpyAsync(blocks, blocks_host.data(),
                     static_cast<std::size_t>(n_tiles) * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    return false;
  }
  qfn::RoutedCompact(ids, counts, bounds, cursors, rows_token, rows_slot,
                     tokens, kMoeUsed, kMoeExperts, stream);
  qfn::NarrowActivations(z, x_half, false,
                         static_cast<std::size_t>(tokens) * kMoeWidth, stream);
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  if (!qfn::RoutedLimitedGatedF16Gemm(experts.gate, experts.up, wt, x_half,
                                      blocks + pair_offset, pair_tiles, bounds,
                                      rows_token, rows_slot, up_half, kMoeWidth,
                                      kMoeWidth, kMoeLimit, stream)) {
    return false;
  }
  if (!qfn::RoutedMappedF16Gemm(experts.down, wt, up_half, blocks, down_blocks,
                                bounds, rows_slot, rows_slot, down_half,
                                kMoeWidth, kMoeWidth, stream)) {
    return false;
  }
  hipLaunchKernelGGL(MoePromptCombineKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, down_half, weights, out, tokens);
  return Launched(hipPeekAtLastError());
}

bool MoeExpertsPrompt(const MoeStacks& experts, const float* z,
                      const std::int32_t* ids, const float* weights, float* out,
                      std::uint32_t tokens, void* work, hipStream_t stream) {
  if (tokens < 9 || tokens > kMoePromptRows) {
    return false;
  }
  return MoeExpertsPromptImpl(experts, z, ids, weights, out, tokens, work, 64,
                              stream);
}

bool MoeExpertsPromptWide(const MoeStacks& experts, const float* z,
                          const std::int32_t* ids, const float* weights,
                          float* out, std::uint32_t tokens, void* work,
                          hipStream_t stream) {
  if (tokens < 9 || tokens > kMoePromptRows) {
    return false;
  }
  // The pair tiles already group 128 rows of an expert; the down tiles grow
  // to the same width, so one read of each projection's weights serves up
  // to 128 rows. The gathered rows and their order do not change.
  return MoeExpertsPromptImpl(experts, z, ids, weights, out, tokens, work, 128,
                              stream);
}

}  // namespace superroc::models::hy4_flash::rocm
