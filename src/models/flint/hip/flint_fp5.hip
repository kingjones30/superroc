// Flint attention matrices in ROCmFP5 blocks (file type 141): the fused reply
// launches of the Q8_0 path with 5.25-bit weights, and the separate reply and
// prompt products.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/flint/hip/flint_fp5.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/core/hip/rows_epilogue.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/vision/rope.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kFp5HeadDim = 128U;
constexpr std::size_t kFp5Bytes = core::kFp5BlockBytes;

FlintLaunchStatus Ok() noexcept { return {true, nullptr}; }

FlintLaunchStatus Bad(const char* error) noexcept { return {false, error}; }

FlintLaunchStatus CheckLaunch(const char* what) noexcept {
  if (hipGetLastError() != hipSuccess) {
    return Bad(what);
  }
  return Ok();
}

[[noreturn]] void Refuse(const char* role) {
  throw std::runtime_error(std::string("flint ROCmFP5 projection refused: ") +
                           (role != nullptr ? role : "matrix"));
}

// The 21 bytes of one block: four words of low nibbles, the fifth bits and
// the scale.
struct Fp5Block {
  std::uint32_t words[4];
  std::uint32_t high;
  float scale;
};

__device__ __forceinline__ Fp5Block LoadFp5Block(const std::uint8_t* blk) {
  Fp5Block b;
  __builtin_memcpy(b.words, blk, 16);
  __builtin_memcpy(&b.high, blk + 16, 4);
  b.scale = core::Fp5ScaleOf(blk[20]);
  return b;
}

// Weights 4 * group to 4 * group + 3 as four signed bytes 2 u - 31.
__device__ __forceinline__ std::uint32_t Fp5Group(const Fp5Block& b,
                                                  std::uint32_t group) {
  const std::uint32_t word = b.words[group & 3U];
  const std::uint32_t nibbles = group < 4U ? word : word >> 4U;
  return core::Fp5Codes(core::Fp5Levels(nibbles, b.high >> (4U * group)));
}

// dot += the four products of a group, in the order of the Q8_0 bodies.
__device__ __forceinline__ void Fp5Dot4(float& dot, std::uint32_t p,
                                        const float4& xv) {
  dot += static_cast<float>(static_cast<std::int8_t>(p & 0xFFU)) * xv.x;
  dot += static_cast<float>(static_cast<std::int8_t>((p >> 8U) & 0xFFU)) *
         xv.y;
  dot += static_cast<float>(static_cast<std::int8_t>((p >> 16U) & 0xFFU)) *
         xv.z;
  dot += static_cast<float>(static_cast<std::int8_t>((p >> 24U) & 0xFFU)) *
         xv.w;
}

// One row pair of a ROCmFP5 matrix per wave: the block order and reduction of
// FlintQ8RowPair.
__device__ __forceinline__ void FlintFp5RowPair(const void* __restrict__ w,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                std::size_t m0,
                                                std::size_t K) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t num_blocks = K / 32U;
  const auto* row0 =
      static_cast<const std::uint8_t*>(w) + m0 * num_blocks * kFp5Bytes;
  const auto* row1 = row0 + num_blocks * kFp5Bytes;
  float sum0 = 0.0F;
  float sum1 = 0.0F;
  for (std::size_t b = lane; b < num_blocks; b += 32U) {
    const float* xb = x + b * 32U;
    const Fp5Block b0 = LoadFp5Block(row0 + b * kFp5Bytes);
    const Fp5Block b1 = LoadFp5Block(row1 + b * kFp5Bytes);
    float dot0 = 0.0F;
    float dot1 = 0.0F;
#pragma unroll
    for (std::uint32_t group = 0; group < 8U; ++group) {
      const float4 xv = *reinterpret_cast<const float4*>(xb + group * 4U);
      Fp5Dot4(dot0, Fp5Group(b0, group), xv);
      Fp5Dot4(dot1, Fp5Group(b1, group), xv);
    }
    sum0 += b0.scale * dot0;
    sum1 += b1.scale * dot1;
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum0 += __shfl_xor(sum0, off);
    sum1 += __shfl_xor(sum1, off);
  }
  if (lane == 0U) {
    y[m0] = sum0;
    y[m0 + 1U] = sum1;
  }
}

// The rows of one ROCmFP5 matrix that a workgroup owns, for kRows
// activations: the staging, block order and reduction of
// SmallBatchQ8_0RowsBody.
template <std::uint32_t kWaves, std::uint32_t kRows>
__device__ __forceinline__ void FlintFp5RowsBody(const void* __restrict__ w,
                                                 const float* __restrict__ x,
                                                 float* __restrict__ y,
                                                 std::size_t m, std::size_t k,
                                                 std::size_t matrix_block) {
  constexpr std::uint32_t kPair = 2U;
  constexpr std::uint32_t kTile = 32U;
  constexpr std::uint32_t kVectors = 8U;
  constexpr std::uint32_t kStride = 36U;
  constexpr std::uint32_t kTileStride = kTile * kStride;
  __shared__ __align__(16) float staged_x[kRows * kTileStride];

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wave = threadIdx.x >> 5U;
  const std::size_t row_base = ((matrix_block * kWaves) + wave) * kPair;
  const std::size_t num_blocks = k / 32U;
  const auto* base = static_cast<const std::uint8_t*>(w);
  float sums[kPair][kRows] = {};

  for (std::size_t tile_base = 0; tile_base < num_blocks; tile_base += kTile) {
    constexpr std::uint32_t kTileVectors = kRows * kTile * kVectors;
    for (std::uint32_t flat = threadIdx.x; flat < kTileVectors;
         flat += blockDim.x) {
      const std::uint32_t token = flat / (kTile * kVectors);
      const std::uint32_t within = flat % (kTile * kVectors);
      const std::uint32_t block = within / kVectors;
      const std::uint32_t vector = within % kVectors;
      const std::size_t source_block = tile_base + block;
      float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
      if (source_block < num_blocks) {
        value = *reinterpret_cast<const float4*>(
            x + (token * k) + (source_block * 32U) + (vector * 4U));
      }
      *reinterpret_cast<float4*>(staged_x + (token * kTileStride) +
                                 (block * kStride + vector * 4U)) = value;
    }
    __syncthreads();

    const std::size_t block = tile_base + lane;
    if (block < num_blocks) {
      Fp5Block rows[kPair];
#pragma unroll
      for (std::uint32_t r = 0; r < kPair; ++r) {
        const std::size_t row = row_base + r;
        const std::size_t safe_row = row < m ? row : m - 1;
        rows[r] = LoadFp5Block(base + ((safe_row * num_blocks) + block) *
                                          kFp5Bytes);
      }
      float block_dots[kPair][kRows] = {};
#pragma unroll
      for (std::uint32_t group = 0; group < kVectors; ++group) {
        std::uint32_t packed[kPair];
#pragma unroll
        for (std::uint32_t r = 0; r < kPair; ++r) {
          packed[r] = Fp5Group(rows[r], group);
        }
#pragma unroll
        for (std::uint32_t token = 0; token < kRows; ++token) {
          const float4 xv = *reinterpret_cast<const float4*>(
              staged_x + token * kTileStride + lane * kStride + group * 4U);
#pragma unroll
          for (std::uint32_t r = 0; r < kPair; ++r) {
            Fp5Dot4(block_dots[r][token], packed[r], xv);
          }
        }
      }
#pragma unroll
      for (std::uint32_t r = 0; r < kPair; ++r) {
#pragma unroll
        for (std::uint32_t token = 0; token < kRows; ++token) {
          sums[r][token] += rows[r].scale * block_dots[r][token];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (std::uint32_t r = 0; r < kPair; ++r) {
#pragma unroll
    for (std::uint32_t token = 0; token < kRows; ++token) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        sums[r][token] += __shfl_xor(sums[r][token], offset);
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0; r < kPair; ++r) {
      const std::size_t row = row_base + r;
      if (row >= m) {
        continue;
      }
#pragma unroll
      for (std::uint32_t token = 0; token < kRows; ++token) {
        y[(token * m) + row] = sums[r][token];
      }
    }
  }
}

// ---- q, k, v with the head split -------------------------------------------
// Launches of it must not overlap (one reply stream per process).
constexpr std::uint32_t kFp5HeadCounters = 256U;
__device__ unsigned int flint_fp5_head_counter[kFp5HeadCounters];

struct FlintQkvHeadsFp5 {
  const void* w[3];
  float* y[3];
  const float* norm_w[2];
  float* cache[2];
  __half* kv_f16;
  const std::uint32_t* d_pos;
  const std::uint32_t* d_slot;
  std::uint32_t ring_rows;
  std::size_t plane;
  std::uint32_t layer;
  std::uint32_t use_rope;
  std::uint32_t max_context;
  std::uint32_t num_heads;
  std::uint32_t num_kv_heads;
  std::uint32_t rotary_dim;
  float rope_theta;
  float eps;
};

// One rope pair inside a head slice, the body of FlintFusedRopePair.
__device__ __forceinline__ void FlintFp5RopePair(float* xh, std::uint32_t pair,
                                                 std::uint32_t half_rot,
                                                 std::uint32_t rotary_dim,
                                                 std::uint32_t pos,
                                                 float rope_theta) {
  const float exponent =
      static_cast<float>(2 * pair) / static_cast<float>(rotary_dim);
  const float inv_freq = 1.0F / powf(rope_theta, exponent);
  const float angle =
      models::qwen::vision::RopePosition(nullptr, pos, pair) * inv_freq;
  const float cos_val = cosf(angle);
  const float sin_val = sinf(angle);
  const std::uint32_t idx0 = pair;
  const std::uint32_t idx1 = pair + half_rot;
  const float x0 = xh[idx0];
  const float x1 = xh[idx1];
  xh[idx0] = x0 * cos_val - x1 * sin_val;
  xh[idx1] = x0 * sin_val + x1 * cos_val;
}

// Finishes head `h` of matrix `seg` for the rows from `first` on: a group of
// 128 threads per row, one value per thread, as FlintFinishHead.
template <std::uint32_t kRows>
__device__ __forceinline__ void FlintFp5FinishHead(const FlintQkvHeadsFp5& a,
                                                   std::uint32_t seg,
                                                   std::uint32_t h,
                                                   std::uint32_t first,
                                                   float* values,
                                                   float* sums) {
  constexpr std::uint32_t kDim = kFp5HeadDim;
  const std::uint32_t tid = threadIdx.x % kDim;
  const std::uint32_t slot = threadIdx.x / kDim;
  const std::uint32_t r = first + slot;
  const bool mine = r < kRows;
  const std::size_t stride =
      static_cast<std::size_t>(seg == 0U ? a.num_heads : a.num_kv_heads) * kDim;
  float* const out =
      a.y[seg] + (mine ? r : 0U) * stride + static_cast<std::size_t>(h) * kDim;
  float value = mine ? rows_epilogue::ReadOther(out + tid) : 0.0F;
  if (seg < 2U) {
    sums[threadIdx.x] = value * value;
    __syncthreads();
    for (std::uint32_t half = kDim / 2U; half > 0U; half /= 2U) {
      if (tid < half) {
        sums[threadIdx.x] += sums[threadIdx.x + half];
      }
      __syncthreads();
    }
    const float mean_sq = sums[slot * kDim] / static_cast<float>(kDim);
    const float inv_rms = rsqrtf(mean_sq + a.eps);
    const float w = a.norm_w[seg] != nullptr ? a.norm_w[seg][tid] : 1.0F;
    float* const head = values + slot * kDim;
    head[tid] = (value * inv_rms) * w;
    __syncthreads();
    const std::uint32_t half_rot = a.rotary_dim / 2U;
    if (a.use_rope != 0U && mine && tid < half_rot) {
      FlintFp5RopePair(head, tid, half_rot, a.rotary_dim, a.d_pos[r],
                       a.rope_theta);
    }
    __syncthreads();
    value = head[tid];
    if (mine) {
      out[tid] = value;
    }
  }
  const std::uint32_t store =
      a.d_slot != nullptr ? a.d_slot[r] : a.d_pos[r];
  if (!mine || seg == 0U || store >= a.max_context) {
    return;
  }
  const std::size_t pos = store;
  a.cache[seg - 1U][((static_cast<std::size_t>(a.layer) * a.num_kv_heads + h) *
                         a.max_context +
                     pos) *
                        kDim +
                    tid] = value;
  if (a.kv_f16 != nullptr) {
    a.kv_f16[(seg - 1U) * a.plane +
             static_cast<std::size_t>(a.layer) * a.max_context *
                 a.num_kv_heads * kDim +
             (pos * a.num_kv_heads + h) * kDim + tid] = __float2half_rn(value);
  }
  if (a.ring_rows != 0U) {
    const std::uint32_t mirror =
        store < a.ring_rows ? store + a.ring_rows : store - a.ring_rows;
    a.cache[seg - 1U][((static_cast<std::size_t>(a.layer) * a.num_kv_heads +
                        h) *
                           a.max_context +
                       mirror) *
                          kDim +
                      tid] = value;
    if (a.kv_f16 != nullptr) {
      a.kv_f16[(seg - 1U) * a.plane +
               static_cast<std::size_t>(a.layer) * a.max_context *
                   a.num_kv_heads * kDim +
               (static_cast<std::size_t>(mirror) * a.num_kv_heads + h) * kDim +
               tid] = __float2half_rn(value);
    }
  }
}

// FlintQkvHeadsKernel on ROCmFP5 blocks. One row: 256 threads, 16 output
// values per block. Two to eight rows: 512 threads, 32 output values of every
// row per block; the head is finished four rows at a time.
template <std::uint32_t kRows>
__launch_bounds__(kRows == 1U ? 256U : 512U, 1) __global__
    void FlintQkvHeadsFp5Kernel(FlintQkvHeadsFp5 a,
                                const float* __restrict__ x, std::size_t K) {
  constexpr std::uint32_t kWaves = kRows == 1U ? 8U : 16U;
  constexpr std::uint32_t kValues = kWaves * 2U;
  constexpr std::uint32_t kHeadBlocks = kFp5HeadDim / kValues;
  constexpr std::uint32_t kTurn = kWaves * 32U / kFp5HeadDim;
  const std::uint32_t q_blocks = a.num_heads * kHeadBlocks;
  const std::uint32_t kv_blocks = a.num_kv_heads * kHeadBlocks;
  std::uint32_t seg = 0U;
  std::uint32_t block = blockIdx.x;
  if (block >= q_blocks) {
    block -= q_blocks;
    seg = 1U;
    if (block >= kv_blocks) {
      block -= kv_blocks;
      seg = 2U;
    }
  }
  if constexpr (kRows == 1U) {
    FlintFp5RowPair(a.w[seg], x, a.y[seg],
                    block * kValues + (threadIdx.x >> 5U) * 2U, K);
  } else {
    FlintFp5RowsBody<kWaves, kRows>(
        a.w[seg], x, a.y[seg],
        static_cast<std::size_t>(seg == 0U ? a.num_heads : a.num_kv_heads) *
            kFp5HeadDim,
        K, block);
  }
  __threadfence();
  __shared__ int last;
  __shared__ float values[kWaves * 32U];
  __shared__ float sums[kWaves * 32U];
  const std::uint32_t h = block / kHeadBlocks;
  unsigned int* const counter =
      flint_fp5_head_counter +
      (seg == 0U ? h : a.num_heads + (seg - 1U) * a.num_kv_heads + h);
  __syncthreads();
  if (threadIdx.x == 0U) {
    last = atomicAdd(counter, 1U) == kHeadBlocks - 1U ? 1 : 0;
    if (last != 0) {
      *counter = 0U;
    }
  }
  __syncthreads();
  if (last == 0) {
    return;
  }
  __threadfence();
  FlintFp5FinishHead<kRows>(a, seg, h, 0U, values, sums);
  if constexpr (kRows > kTurn) {
    __syncthreads();
    FlintFp5FinishHead<kRows>(a, seg, h, kTurn, values, sums);
  }
}

// ---- attn_output with the residual add, norm and Q8_1 ----------------------
// Two launches of it must not overlap (one reply stream per process).
__device__ unsigned int flint_fp5_add_norm_counter = 0U;

// SmallBatchQ8_0RowsAddNormQ8Kernel on ROCmFP5 blocks, for one to eight rows.
template <std::uint32_t kRows>
__launch_bounds__(kRows == 1U ? 256U : 512U, 1) __global__
    void FlintFp5RowsAddNormQ8Kernel(const void* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y, std::size_t m,
                                     std::size_t k,
                                     rows_epilogue::AddNorm norm,
                                     std::int8_t* __restrict__ qs,
                                     float* __restrict__ ds) {
  constexpr std::uint32_t kWaves = kRows == 1U ? 8U : 16U;
  if constexpr (kRows == 1U) {
    FlintFp5RowPair(w, x, y, (blockIdx.x * kWaves + (threadIdx.x >> 5U)) * 2U,
                    k);
  } else {
    FlintFp5RowsBody<kWaves, kRows>(w, x, y, m, k, blockIdx.x);
  }
  __threadfence();
  if (!rows_epilogue::FinishedLast(&flint_fp5_add_norm_counter, gridDim.x)) {
    return;
  }
  rows_epilogue::RunAddNorm<static_cast<int>(kRows), kWaves * 32U>(norm, y,
                                                                   nullptr);
  rows_epilogue::RunQuantize<static_cast<int>(kRows)>(norm.normed, qs, ds,
                                                      norm.dim);
}

// Calls `launch` with the row count as a template argument.
template <typename Launch>
void ForRows(std::size_t rows, const Launch& launch) {
  switch (rows) {
    case 1:
      launch.template operator()<1U>();
      break;
    case 2:
      launch.template operator()<2U>();
      break;
    case 3:
      launch.template operator()<3U>();
      break;
    case 4:
      launch.template operator()<4U>();
      break;
    case 5:
      launch.template operator()<5U>();
      break;
    case 6:
      launch.template operator()<6U>();
      break;
    case 7:
      launch.template operator()<7U>();
      break;
    default:
      launch.template operator()<8U>();
      break;
  }
}

}  // namespace

bool FlintHasFp5(const models::QwenModelWeights& weights) {
  return std::ranges::any_of(weights.layers, [](const auto& layer) {
    return IsFlintFp5(layer.attn_q.type) || IsFlintFp5(layer.attn_k.type) ||
           IsFlintFp5(layer.attn_v.type) ||
           IsFlintFp5(layer.attn_output.type);
  });
}

FlintLaunchStatus LaunchFlintQkvHeadsFp5(
    const void* const w[3], const float* x, std::size_t hidden, float* q,
    float* k, float* v, const float* q_norm, const float* k_norm,
    float* k_cache, float* v_cache, void* kv_f16, std::uint32_t layer,
    const std::uint32_t* d_pos, std::uint32_t rows, bool use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    hipStream_t stream, const std::uint32_t* d_slot,
    std::uint32_t ring_rows) {
  if (w[0] == nullptr || w[1] == nullptr || w[2] == nullptr || x == nullptr ||
      q == nullptr || k == nullptr || v == nullptr || k_cache == nullptr ||
      v_cache == nullptr || d_pos == nullptr || rows == 0U ||
      rows > kFlintFp5Rows || head_dim != kFp5HeadDim || num_heads == 0U ||
      num_kv_heads == 0U || num_heads * head_dim > 4096U ||
      num_kv_heads > num_heads ||
      num_heads + 2U * num_kv_heads > kFp5HeadCounters || hidden == 0U ||
      hidden > 4096U || hidden % 32U != 0U || rotary_dim > head_dim ||
      rotary_dim % 2U != 0U || max_context == 0U) {
    return Bad("flint qkv heads fp5 refused by host audit");
  }
  const FlintQkvHeadsFp5 args{{w[0], w[1], w[2]},
                              {q, k, v},
                              {q_norm, k_norm},
                              {k_cache, v_cache},
                              static_cast<__half*>(kv_f16),
                              d_pos,
                              d_slot,
                              ring_rows,
                              plane,
                              layer,
                              use_rope ? 1U : 0U,
                              max_context,
                              num_heads,
                              num_kv_heads,
                              rotary_dim,
                              rope_theta,
                              eps};
  ForRows(rows, [&]<std::uint32_t kRows>() {
    constexpr std::uint32_t kValues = kRows == 1U ? 16U : 32U;
    FlintQkvHeadsFp5Kernel<kRows>
        <<<(num_heads + 2U * num_kv_heads) * (kFp5HeadDim / kValues),
           kValues * 16U, 0, stream>>>(args, x, hidden);
  });
  return CheckLaunch("flint qkv heads fp5 launch failed");
}

bool TryLaunchFlintFp5RowsAddNormQ8(const void* w, const float* x, float* y,
                                    std::size_t rows, std::size_t m,
                                    std::size_t k, float* hidden,
                                    const float* norm_weight, float* normed,
                                    float eps, std::int8_t* qs, float* ds,
                                    hipStream_t stream) {
  if (w == nullptr || x == nullptr || y == nullptr || hidden == nullptr ||
      normed == nullptr || qs == nullptr || ds == nullptr || rows == 0 ||
      rows > kFlintFp5Rows || m == 0 || m > 4096 || m % 32 != 0 || k == 0 ||
      k > 4096 || k % 32 != 0) {
    return false;
  }
  const rows_epilogue::AddNorm norm{hidden, norm_weight, normed,
                                    static_cast<std::uint32_t>(m), eps};
  ForRows(rows, [&]<std::uint32_t kRows>() {
    constexpr std::uint32_t kValues = kRows == 1U ? 16U : 32U;
    FlintFp5RowsAddNormQ8Kernel<kRows>
        <<<static_cast<unsigned int>(m / kValues), kValues * 16U, 0,
           stream>>>(w, x, y, m, k, norm, qs, ds);
  });
  if (hipGetLastError() != hipSuccess) {
    throw std::runtime_error("flint fp5 add norm launch failed");
  }
  return true;
}

void FlintFp5Rows(const void* weight, const float* input, float* output,
                  std::size_t rows, std::size_t m, std::size_t k,
                  hipStream_t stream, const char* role) {
  // The width must be one the load warmed, as on the 4-bit path.
  if (rows == 0 || !RocmFp4ShapeOk(m, k)) {
    Refuse(role);
  }
  for (std::size_t first = 0; first < rows; first += kFlintFp5Rows) {
    const std::size_t piece = std::min(kFlintFp5Rows, rows - first);
    const std::int8_t* codes = nullptr;
    const float* scales = nullptr;
    if (superroc_fp4_quant_m(input + first * k, static_cast<int>(piece),
                             static_cast<int>(k), stream, &codes,
                             &scales) != SUPERROC_FP4_OK ||
        !core::Fp5DenseRows(weight, codes, scales, output + first * m,
                            static_cast<int>(k), static_cast<int>(m),
                            static_cast<int>(piece), stream)) {
      Refuse(role);
    }
  }
}

void FlintFp5Prompt(const void* weight, const __half* half_input,
                    float* output, std::size_t rows, std::size_t m,
                    std::size_t k, hipStream_t stream, const char* role) {
  if (!core::Fp5DenseGemm(weight, half_input, output, nullptr, rows, m, k, 0,
                          1U, stream)) {
    Refuse(role);
  }
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
