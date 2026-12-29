// Single-token projection GEMVs: Q8_0, single-scale ROCmFP4 (type 101) and
// ROCmFP5 (type 141).
// A wave is split into subwarps of L lanes; each subwarp owns one output row
// and its lanes stride the 32-element blocks of that row. L is the largest
// of 32, 16, 8 that divides the row's block count, so all lanes stay active
// when a row's block count is 24 or 48 (8 and 16 lanes per row, four and two
// rows per wave). Several projections of the same weight format can share
// one launch: blocks are laid out segment by segment and each block resolves
// its segment from the block index.

#include "src/models/nemochonk/kernels/rocm/gemv.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <memory>

#include "src/core/hip/split_head_rows.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/models/qwen/hip/kernels/fp4_decode.hpp"

namespace superroc::models::nemochonk::rocm {
namespace {

constexpr std::uint32_t kWaveSize = 32;
constexpr std::uint32_t kWarpsPerBlock = 4;
constexpr std::uint32_t kThreadsPerBlock = kWaveSize * kWarpsPerBlock;
constexpr std::uint32_t kQ8BlockElems = 32;
constexpr std::size_t kFp4BlockBytes = 17;
constexpr std::size_t kFp5BlockBytes =
    static_cast<std::size_t>(superroc::core::kFp5BlockBytes);

struct Q8Block {
  __half d;
  std::int8_t qs[kQ8BlockElems];
};
static_assert(sizeof(Q8Block) == 34, "block_q8_0 must be 34 bytes");

struct GemvSegment {
  const void* a;
  const float* x;
  float* y;
  std::uint32_t rows;
  std::uint32_t cols;
};

struct GemvArgs {
  GemvSegment seg[kNcGemvMaxMatrices];
  std::uint32_t blocks[kNcGemvMaxMatrices];
  std::uint32_t count;
};

// Lanes per output row: 32 when the row's block count is a multiple of 32
// (or not a multiple of 8), 16 when it is a multiple of 16, else 8.
std::uint32_t LanesPerRow(std::uint64_t cols) {
  const std::uint64_t num_blocks = cols / kQ8BlockElems;
  if ((num_blocks % 32) == 0 || (num_blocks % 8) != 0) {
    return 32;
  }
  if ((num_blocks % 16) == 0) {
    return 16;
  }
  return 8;
}

__device__ __forceinline__ bool ResolveSegment(const GemvArgs& args,
                                               std::uint32_t block,
                                               GemvSegment* seg,
                                               std::uint32_t* local) {
  std::uint32_t rest = block;
  for (std::uint32_t i = 0; i < args.count; ++i) {
    if (rest < args.blocks[i]) {
      *seg = args.seg[i];
      *local = rest;
      return true;
    }
    rest -= args.blocks[i];
  }
  return false;
}

// One 32-element Q8_0 block, f32 with four partial sums to shorten the
// rounding chain.
__device__ __forceinline__ float Q8BlockDot(const Q8Block& w,
                                            const float* xb) {
  float d0 = 0.0F;
  float d1 = 0.0F;
  float d2 = 0.0F;
  float d3 = 0.0F;
#pragma unroll
  for (int i = 0; i < static_cast<int>(kQ8BlockElems); i += 4) {
    d0 += static_cast<float>(w.qs[i + 0]) * xb[i + 0];
    d1 += static_cast<float>(w.qs[i + 1]) * xb[i + 1];
    d2 += static_cast<float>(w.qs[i + 2]) * xb[i + 2];
    d3 += static_cast<float>(w.qs[i + 3]) * xb[i + 3];
  }
  const float dot = (d0 + d1) + (d2 + d3);
  return __half2float(w.d) * dot;
}

__device__ __forceinline__ float Fp4CodeByte(std::uint32_t codes,
                                             int shift) {
  const std::uint32_t byte = (codes >> shift) & 0xFFU;
  return static_cast<float>(static_cast<std::int8_t>(byte));
}

// One 17-byte type-101 block: 16 packed nibble bytes (low nibble of byte j is
// element j, high nibble is element j + 16) plus the shared scale byte.
__device__ __forceinline__ float Fp4BlockDot(const std::uint8_t* blk,
                                             const float* xb) {
  std::uint32_t packed[4];
  __builtin_memcpy(packed, blk, 16);
  const float scale = superroc::hip::RocmFp4Ue4m3Select(blk[16]);
  float d0 = 0.0F;
  float d1 = 0.0F;
  float d2 = 0.0F;
  float d3 = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t locodes =
        superroc::hip::RocmFp4Lookup4(packed[i] & 0x0F0F0F0FU);
    const std::uint32_t hicodes =
        superroc::hip::RocmFp4Lookup4((packed[i] >> 4) & 0x0F0F0F0FU);
    const float* xl = xb + i * 4;
    const float* xh = xb + 16 + i * 4;
    const float lo0 = Fp4CodeByte(locodes, 0);
    const float lo1 = Fp4CodeByte(locodes, 8);
    const float lo2 = Fp4CodeByte(locodes, 16);
    const float lo3 = Fp4CodeByte(locodes, 24);
    const float hi0 = Fp4CodeByte(hicodes, 0);
    const float hi1 = Fp4CodeByte(hicodes, 8);
    const float hi2 = Fp4CodeByte(hicodes, 16);
    const float hi3 = Fp4CodeByte(hicodes, 24);
    if ((i & 1) == 0) {
      d0 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
      d2 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
    } else {
      d1 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
      d3 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
    }
  }
  return scale * ((d0 + d1) + (d2 + d3));
}

// One 21-byte type-141 block: 16 packed nibble bytes (the low nibble of byte
// j is element j, the high nibble is element j + 16), the fifth bits of the
// 32 elements in four little-endian bytes, and the shared scale byte. The
// order of the operations is Fp4BlockDot's; only the decode differs.
__device__ __forceinline__ float Fp5BlockDot(const std::uint8_t* blk,
                                             const float* xb) {
  std::uint32_t packed[4];
  __builtin_memcpy(packed, blk, 16);
  std::uint32_t high;
  __builtin_memcpy(&high, blk + 16, 4);
  const float scale = superroc::core::Fp5ScaleOf(blk[20]);
  float d0 = 0.0F;
  float d1 = 0.0F;
  float d2 = 0.0F;
  float d3 = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t locodes = superroc::core::Fp5Codes(
        superroc::core::Fp5Levels(packed[i], high >> (4 * i)));
    const std::uint32_t hicodes = superroc::core::Fp5Codes(
        superroc::core::Fp5Levels(packed[i] >> 4, high >> (16 + 4 * i)));
    const float* xl = xb + i * 4;
    const float* xh = xb + 16 + i * 4;
    const float lo0 = Fp4CodeByte(locodes, 0);
    const float lo1 = Fp4CodeByte(locodes, 8);
    const float lo2 = Fp4CodeByte(locodes, 16);
    const float lo3 = Fp4CodeByte(locodes, 24);
    const float hi0 = Fp4CodeByte(hicodes, 0);
    const float hi1 = Fp4CodeByte(hicodes, 8);
    const float hi2 = Fp4CodeByte(hicodes, 16);
    const float hi3 = Fp4CodeByte(hicodes, 24);
    if ((i & 1) == 0) {
      d0 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
      d2 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
    } else {
      d1 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
      d3 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
    }
  }
  return scale * ((d0 + d1) + (d2 + d3));
}

// Kahan-compensated f32 row sum update: keeps the per-lane sum's rounding
// error near one ulp while staying in f32.
__device__ __forceinline__ void AddCompensated(float* sum, float* comp,
                                               float value) {
  const float y = value - *comp;
  const float t = *sum + y;
  *comp = (t - *sum) - y;
  *sum = t;
}

template <std::uint32_t L>
__global__ __launch_bounds__(kThreadsPerBlock) void NcGemvQ8Kernel(
    GemvArgs args) {
  constexpr std::uint32_t kRowsPerWarp = kWaveSize / L;
  const std::uint32_t wave = threadIdx.x / kWaveSize;
  const std::uint32_t lane = threadIdx.x % kWaveSize;
  GemvSegment seg;
  std::uint32_t local = 0;
  if (!ResolveSegment(args, blockIdx.x, &seg, &local)) {
    return;
  }
  const std::uint32_t sub = lane / L;
  const std::uint32_t sub_lane = lane % L;
  const std::uint32_t row =
      (local * kWarpsPerBlock + wave) * kRowsPerWarp + sub;
  if (row >= seg.rows) {
    return;
  }
  const std::uint32_t num_blocks = seg.cols / kQ8BlockElems;
  const Q8Block* row_ptr =
      static_cast<const Q8Block*>(seg.a) +
      static_cast<std::size_t>(row) * num_blocks;
  float sum = 0.0F;
  float comp = 0.0F;
  for (std::uint32_t b = sub_lane; b < num_blocks; b += L) {
    const float* xb = seg.x + static_cast<std::size_t>(b) * kQ8BlockElems;
    AddCompensated(&sum, &comp, Q8BlockDot(row_ptr[b], xb));
  }
#pragma unroll
  for (int off = static_cast<int>(L / 2); off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off);
  }
  if (sub_lane == 0) {
    seg.y[row] = sum;
  }
}

template <std::uint32_t L>
__global__ __launch_bounds__(kThreadsPerBlock) void NcGemvFp4Kernel(
    GemvArgs args) {
  constexpr std::uint32_t kRowsPerWarp = kWaveSize / L;
  const std::uint32_t wave = threadIdx.x / kWaveSize;
  const std::uint32_t lane = threadIdx.x % kWaveSize;
  GemvSegment seg;
  std::uint32_t local = 0;
  if (!ResolveSegment(args, blockIdx.x, &seg, &local)) {
    return;
  }
  const std::uint32_t sub = lane / L;
  const std::uint32_t sub_lane = lane % L;
  const std::uint32_t row =
      (local * kWarpsPerBlock + wave) * kRowsPerWarp + sub;
  if (row >= seg.rows) {
    return;
  }
  const std::uint32_t num_blocks = seg.cols / kQ8BlockElems;
  const std::uint8_t* row_ptr =
      static_cast<const std::uint8_t*>(seg.a) +
      static_cast<std::size_t>(row) * num_blocks * kFp4BlockBytes;
  float sum = 0.0F;
  for (std::uint32_t b = sub_lane; b < num_blocks; b += L) {
    const float* xb = seg.x + static_cast<std::size_t>(b) * kQ8BlockElems;
    const std::uint8_t* blk =
        row_ptr + static_cast<std::size_t>(b) * kFp4BlockBytes;
    sum += Fp4BlockDot(blk, xb);
  }
#pragma unroll
  for (int off = static_cast<int>(L / 2); off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off);
  }
  if (sub_lane == 0) {
    seg.y[row] = sum;
  }
}

// The type-141 kernel: the same grid, the same block order and the same
// reduction as NcGemvFp4Kernel, with the 21-byte blocks of ROCmFP5.
template <std::uint32_t L>
__global__ __launch_bounds__(kThreadsPerBlock) void NcGemvFp5Kernel(
    GemvArgs args) {
  constexpr std::uint32_t kRowsPerWarp = kWaveSize / L;
  const std::uint32_t wave = threadIdx.x / kWaveSize;
  const std::uint32_t lane = threadIdx.x % kWaveSize;
  GemvSegment seg;
  std::uint32_t local = 0;
  if (!ResolveSegment(args, blockIdx.x, &seg, &local)) {
    return;
  }
  const std::uint32_t sub = lane / L;
  const std::uint32_t sub_lane = lane % L;
  const std::uint32_t row =
      (local * kWarpsPerBlock + wave) * kRowsPerWarp + sub;
  if (row >= seg.rows) {
    return;
  }
  const std::uint32_t num_blocks = seg.cols / kQ8BlockElems;
  const std::uint8_t* row_ptr =
      static_cast<const std::uint8_t*>(seg.a) +
      static_cast<std::size_t>(row) * num_blocks * kFp5BlockBytes;
  float sum = 0.0F;
  for (std::uint32_t b = sub_lane; b < num_blocks; b += L) {
    const float* xb = seg.x + static_cast<std::size_t>(b) * kQ8BlockElems;
    const std::uint8_t* blk =
        row_ptr + static_cast<std::size_t>(b) * kFp5BlockBytes;
    sum += Fp5BlockDot(blk, xb);
  }
#pragma unroll
  for (int off = static_cast<int>(L / 2); off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off);
  }
  if (sub_lane == 0) {
    seg.y[row] = sum;
  }
}

// Multi-row verify variant of the single-token kernels: one subwarp of L lanes
// owns one output row for every token row, strides the blocks exactly as the
// single-token kernel does for that output row, and keeps one accumulator per
// token (compensated for Q8_0), so the weight row is read once for all tokens
// while every token's row keeps the single-token launch's arithmetic and
// reduction order bit for bit.
template <std::uint32_t L, std::uint32_t M>
__global__ __launch_bounds__(kThreadsPerBlock) void NcGemvVerifyQ8Kernel(
    const void* a, const float* x, float* y, std::uint32_t rows,
    std::uint32_t cols) {
  constexpr std::uint32_t kRowsPerWarp = kWaveSize / L;
  const std::uint32_t wave = threadIdx.x / kWaveSize;
  const std::uint32_t lane = threadIdx.x % kWaveSize;
  const std::uint32_t sub = lane / L;
  const std::uint32_t sub_lane = lane % L;
  const std::uint32_t row =
      (blockIdx.x * kWarpsPerBlock + wave) * kRowsPerWarp + sub;
  if (row >= rows) {
    return;
  }
  const std::uint32_t num_blocks = cols / kQ8BlockElems;
  const Q8Block* row_ptr = static_cast<const Q8Block*>(a) +
                           static_cast<std::size_t>(row) * num_blocks;
  float sum[M];
  float comp[M];
#pragma unroll
  for (std::uint32_t t = 0; t < M; ++t) {
    sum[t] = 0.0F;
    comp[t] = 0.0F;
  }
  for (std::uint32_t b = sub_lane; b < num_blocks; b += L) {
    const Q8Block& w = row_ptr[b];
    const float* xb = x + static_cast<std::size_t>(b) * kQ8BlockElems;
    const float d = __half2float(w.d);
    // The per-block dot, unrolled exactly as Q8BlockDot over each token's
    // activation row in turn; the weight bytes are read once.
    float dot[M];
#pragma unroll
    for (std::uint32_t t = 0; t < M; ++t) {
      float d0 = 0.0F;
      float d1 = 0.0F;
      float d2 = 0.0F;
      float d3 = 0.0F;
      const float* xbt = xb + static_cast<std::size_t>(t) * cols;
#pragma unroll
      for (int i = 0; i < static_cast<int>(kQ8BlockElems); i += 4) {
        d0 += static_cast<float>(w.qs[i + 0]) * xbt[i + 0];
        d1 += static_cast<float>(w.qs[i + 1]) * xbt[i + 1];
        d2 += static_cast<float>(w.qs[i + 2]) * xbt[i + 2];
        d3 += static_cast<float>(w.qs[i + 3]) * xbt[i + 3];
      }
      dot[t] = d * ((d0 + d1) + (d2 + d3));
    }
#pragma unroll
    for (std::uint32_t t = 0; t < M; ++t) {
      AddCompensated(&sum[t], &comp[t], dot[t]);
    }
  }
#pragma unroll
  for (std::uint32_t t = 0; t < M; ++t) {
#pragma unroll
    for (int off = static_cast<int>(L / 2); off > 0; off >>= 1) {
      sum[t] += __shfl_xor(sum[t], off);
    }
    if (sub_lane == 0) {
      y[static_cast<std::size_t>(t) * rows + row] = sum[t];
    }
  }
}

template <std::uint32_t L, std::uint32_t M>
__global__ __launch_bounds__(kThreadsPerBlock) void NcGemvVerifyFp4Kernel(
    const void* a, const float* x, float* y, std::uint32_t rows,
    std::uint32_t cols) {
  constexpr std::uint32_t kRowsPerWarp = kWaveSize / L;
  const std::uint32_t wave = threadIdx.x / kWaveSize;
  const std::uint32_t lane = threadIdx.x % kWaveSize;
  const std::uint32_t sub = lane / L;
  const std::uint32_t sub_lane = lane % L;
  const std::uint32_t row =
      (blockIdx.x * kWarpsPerBlock + wave) * kRowsPerWarp + sub;
  if (row >= rows) {
    return;
  }
  const std::uint32_t num_blocks = cols / kQ8BlockElems;
  const std::uint8_t* row_ptr =
      static_cast<const std::uint8_t*>(a) +
      static_cast<std::size_t>(row) * num_blocks * kFp4BlockBytes;
  float sum[M];
#pragma unroll
  for (std::uint32_t t = 0; t < M; ++t) {
    sum[t] = 0.0F;
  }
  for (std::uint32_t b = sub_lane; b < num_blocks; b += L) {
    const std::uint8_t* blk =
        row_ptr + static_cast<std::size_t>(b) * kFp4BlockBytes;
    const float* xb = x + static_cast<std::size_t>(b) * kQ8BlockElems;
    const float scale = superroc::hip::RocmFp4Ue4m3Select(blk[16]);
    std::uint32_t packed[4];
    __builtin_memcpy(packed, blk, 16);
    // The per-block dot, unrolled exactly as Fp4BlockDot over each token's
    // activation row in turn; the weight block is decoded once.
    float dot[M];
#pragma unroll
    for (std::uint32_t t = 0; t < M; ++t) {
      float d0 = 0.0F;
      float d1 = 0.0F;
      float d2 = 0.0F;
      float d3 = 0.0F;
      const float* xbt = xb + static_cast<std::size_t>(t) * cols;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t locodes =
            superroc::hip::RocmFp4Lookup4(packed[i] & 0x0F0F0F0FU);
        const std::uint32_t hicodes =
            superroc::hip::RocmFp4Lookup4((packed[i] >> 4) & 0x0F0F0F0FU);
        const float* xl = xbt + i * 4;
        const float* xh = xbt + 16 + i * 4;
        const float lo0 = Fp4CodeByte(locodes, 0);
        const float lo1 = Fp4CodeByte(locodes, 8);
        const float lo2 = Fp4CodeByte(locodes, 16);
        const float lo3 = Fp4CodeByte(locodes, 24);
        const float hi0 = Fp4CodeByte(hicodes, 0);
        const float hi1 = Fp4CodeByte(hicodes, 8);
        const float hi2 = Fp4CodeByte(hicodes, 16);
        const float hi3 = Fp4CodeByte(hicodes, 24);
        if ((i & 1) == 0) {
          d0 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
          d2 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
        } else {
          d1 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
          d3 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
        }
      }
      dot[t] = scale * ((d0 + d1) + (d2 + d3));
    }
#pragma unroll
    for (std::uint32_t t = 0; t < M; ++t) {
      sum[t] += dot[t];
    }
  }
#pragma unroll
  for (std::uint32_t t = 0; t < M; ++t) {
#pragma unroll
    for (int off = static_cast<int>(L / 2); off > 0; off >>= 1) {
      sum[t] += __shfl_xor(sum[t], off);
    }
    if (sub_lane == 0) {
      y[static_cast<std::size_t>(t) * rows + row] = sum[t];
    }
  }
}

// The type-141 multi-row verify kernel: the same grid, the same block order
// and the same reduction as NcGemvVerifyFp4Kernel, with the 21-byte blocks of
// ROCmFP5. The weight block is decoded once for all the token rows.
template <std::uint32_t L, std::uint32_t M>
__global__ __launch_bounds__(kThreadsPerBlock) void NcGemvVerifyFp5Kernel(
    const void* a, const float* x, float* y, std::uint32_t rows,
    std::uint32_t cols) {
  constexpr std::uint32_t kRowsPerWarp = kWaveSize / L;
  const std::uint32_t wave = threadIdx.x / kWaveSize;
  const std::uint32_t lane = threadIdx.x % kWaveSize;
  const std::uint32_t sub = lane / L;
  const std::uint32_t sub_lane = lane % L;
  const std::uint32_t row =
      (blockIdx.x * kWarpsPerBlock + wave) * kRowsPerWarp + sub;
  if (row >= rows) {
    return;
  }
  const std::uint32_t num_blocks = cols / kQ8BlockElems;
  const std::uint8_t* row_ptr =
      static_cast<const std::uint8_t*>(a) +
      static_cast<std::size_t>(row) * num_blocks * kFp5BlockBytes;
  float sum[M];
#pragma unroll
  for (std::uint32_t t = 0; t < M; ++t) {
    sum[t] = 0.0F;
  }
  for (std::uint32_t b = sub_lane; b < num_blocks; b += L) {
    const std::uint8_t* blk =
        row_ptr + static_cast<std::size_t>(b) * kFp5BlockBytes;
    const float* xb = x + static_cast<std::size_t>(b) * kQ8BlockElems;
    const float scale = superroc::core::Fp5ScaleOf(blk[20]);
    std::uint32_t packed[4];
    __builtin_memcpy(packed, blk, 16);
    std::uint32_t high;
    __builtin_memcpy(&high, blk + 16, 4);
    // The codes of the block, decoded once for all the token rows.
    std::uint32_t locodes[4];
    std::uint32_t hicodes[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      locodes[i] = superroc::core::Fp5Codes(
          superroc::core::Fp5Levels(packed[i], high >> (4 * i)));
      hicodes[i] = superroc::core::Fp5Codes(
          superroc::core::Fp5Levels(packed[i] >> 4, high >> (16 + 4 * i)));
    }
    // The per-block dot, unrolled exactly as Fp5BlockDot over each token's
    // activation row in turn; the weight block is decoded once.
    float dot[M];
#pragma unroll
    for (std::uint32_t t = 0; t < M; ++t) {
      float d0 = 0.0F;
      float d1 = 0.0F;
      float d2 = 0.0F;
      float d3 = 0.0F;
      const float* xbt = xb + static_cast<std::size_t>(t) * cols;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float* xl = xbt + i * 4;
        const float* xh = xbt + 16 + i * 4;
        const float lo0 = Fp4CodeByte(locodes[i], 0);
        const float lo1 = Fp4CodeByte(locodes[i], 8);
        const float lo2 = Fp4CodeByte(locodes[i], 16);
        const float lo3 = Fp4CodeByte(locodes[i], 24);
        const float hi0 = Fp4CodeByte(hicodes[i], 0);
        const float hi1 = Fp4CodeByte(hicodes[i], 8);
        const float hi2 = Fp4CodeByte(hicodes[i], 16);
        const float hi3 = Fp4CodeByte(hicodes[i], 24);
        if ((i & 1) == 0) {
          d0 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
          d2 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
        } else {
          d1 += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
          d3 += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
        }
      }
      dot[t] = scale * ((d0 + d1) + (d2 + d3));
    }
#pragma unroll
    for (std::uint32_t t = 0; t < M; ++t) {
      sum[t] += dot[t];
    }
  }
#pragma unroll
  for (std::uint32_t t = 0; t < M; ++t) {
#pragma unroll
    for (int off = static_cast<int>(L / 2); off > 0; off >>= 1) {
      sum[t] += __shfl_xor(sum[t], off);
    }
    if (sub_lane == 0) {
      y[static_cast<std::size_t>(t) * rows + row] = sum[t];
    }
  }
}

// Reuse each activation load for adjacent outputs. Each accumulator
// keeps its own FP32 order, including the final wave reduction.
template<unsigned M, unsigned C, unsigned W>
__device__ __forceinline__ void PairBody(unsigned block,
    const unsigned char* w, const float* x, float* y, unsigned rows, unsigned cols) {
  const unsigned lane = threadIdx.x & 31;
  const unsigned row = (block * W + threadIdx.x / 32) * C;
  const unsigned nb = cols / 32;
  float sum[C][M] = {};
  for (unsigned b = lane; b < nb; b += 32) {
    unsigned code[C][4];
    float scale[C];
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
      const auto* blk = w + ((row + c) * nb + b) * 17;
      __builtin_memcpy(code[c], blk, 16);
      scale[c] = superroc::core::Fp4ScaleSelect(SUPERROC_FP4_STEPS, blk[16]);
    }
#pragma unroll
    for (unsigned t = 0; t < M; ++t) {
      const float* xb = x + t * cols + b * 32;
      float d0[C]={}, d1[C]={}, d2[C]={}, d3[C]={};
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const float* xl = xb + i * 4;
        const float* xh = xl + 16;
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
          const unsigned v = code[c][i];
          const auto locodes = superroc::hip::RocmFp4Lookup4(v & 0x0F0F0F0FU);
          const auto hicodes = superroc::hip::RocmFp4Lookup4((v >> 4) & 0x0F0F0F0FU);
          const float lo0 = Fp4CodeByte(locodes, 0);
          const float lo1 = Fp4CodeByte(locodes, 8);
          const float lo2 = Fp4CodeByte(locodes, 16);
          const float lo3 = Fp4CodeByte(locodes, 24);
          const float hi0 = Fp4CodeByte(hicodes, 0);
          const float hi1 = Fp4CodeByte(hicodes, 8);
          const float hi2 = Fp4CodeByte(hicodes, 16);
          const float hi3 = Fp4CodeByte(hicodes, 24);
          if ((i & 1) == 0) {
            d0[c] += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
            d2[c] += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
          } else {
            d1[c] += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
            d3[c] += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
          }
        }
      }
#pragma unroll
      for (unsigned c=0; c < C; ++c)
        sum[c][t] += scale[c] * ((d0[c]+d1[c]) + (d2[c]+d3[c]));
    }
  }
#pragma unroll
  for (unsigned c=0; c < C; ++c) {
#pragma unroll
    for (unsigned t=0; t < M; ++t) {
      float s = sum[c][t];
#pragma unroll
      for (int j=16; j; j >>= 1) s += __shfl_xor(s,j);
      if (!lane) y[t*rows+row+c] = s;
    }
  }
}

template<unsigned M, unsigned C=2, unsigned W=4>
__global__ __launch_bounds__(32 * W, M == 4 && C == 2 && W == 4 ? 12 : 1)
void NcVerifyPair(
    const unsigned char* w, const float* x, float* y, unsigned rows, unsigned cols) {
  PairBody<M,C,W>(blockIdx.x, w, x, y, rows, cols);
}

// The type-141 body: the same rows, the same block order and the same
// reduction as PairBody, with the 21-byte blocks of ROCmFP5. Each weight
// block is decoded once for all the token rows.
template<unsigned M, unsigned C, unsigned W>
__device__ __forceinline__ void PairBodyFp5(unsigned block,
    const unsigned char* w, const float* x, float* y, unsigned rows, unsigned cols) {
  const unsigned lane = threadIdx.x & 31;
  const unsigned row = (block * W + threadIdx.x / 32) * C;
  const unsigned nb = cols / 32;
  float sum[C][M] = {};
  for (unsigned b = lane; b < nb; b += 32) {
    unsigned loc[C][4];
    unsigned hic[C][4];
    float scale[C];
#pragma unroll
    for (unsigned c = 0; c < C; ++c) {
      const auto* blk = w + ((row + c) * nb + b) * kFp5BlockBytes;
      unsigned packed[4];
      __builtin_memcpy(packed, blk, 16);
      unsigned high;
      __builtin_memcpy(&high, blk + 16, 4);
      scale[c] = superroc::core::Fp5ScaleOf(blk[20]);
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        loc[c][i] = superroc::core::Fp5Codes(
            superroc::core::Fp5Levels(packed[i], high >> (4 * i)));
        hic[c][i] = superroc::core::Fp5Codes(
            superroc::core::Fp5Levels(packed[i] >> 4, high >> (16 + 4 * i)));
      }
    }
#pragma unroll
    for (unsigned t = 0; t < M; ++t) {
      const float* xb = x + t * cols + b * 32;
      float d0[C]={}, d1[C]={}, d2[C]={}, d3[C]={};
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const float* xl = xb + i * 4;
        const float* xh = xl + 16;
#pragma unroll
        for (unsigned c = 0; c < C; ++c) {
          const float lo0 = Fp4CodeByte(loc[c][i], 0);
          const float lo1 = Fp4CodeByte(loc[c][i], 8);
          const float lo2 = Fp4CodeByte(loc[c][i], 16);
          const float lo3 = Fp4CodeByte(loc[c][i], 24);
          const float hi0 = Fp4CodeByte(hic[c][i], 0);
          const float hi1 = Fp4CodeByte(hic[c][i], 8);
          const float hi2 = Fp4CodeByte(hic[c][i], 16);
          const float hi3 = Fp4CodeByte(hic[c][i], 24);
          if ((i & 1) == 0) {
            d0[c] += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
            d2[c] += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
          } else {
            d1[c] += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
            d3[c] += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
          }
        }
      }
#pragma unroll
      for (unsigned c=0; c < C; ++c)
        sum[c][t] += scale[c] * ((d0[c]+d1[c]) + (d2[c]+d3[c]));
    }
  }
#pragma unroll
  for (unsigned c=0; c < C; ++c) {
#pragma unroll
    for (unsigned t=0; t < M; ++t) {
      float s = sum[c][t];
#pragma unroll
      for (int j=16; j; j >>= 1) s += __shfl_xor(s,j);
      if (!lane) y[t*rows+row+c] = s;
    }
  }
}

template<unsigned M, unsigned C=2, unsigned W=4>
__global__ __launch_bounds__(32 * W, M == 4 && C == 2 && W == 4 ? 12 : 1)
void NcVerifyPairFp5(
    const unsigned char* w, const float* x, float* y, unsigned rows, unsigned cols) {
  PairBodyFp5<M,C,W>(blockIdx.x, w, x, y, rows, cols);
}

// Six disjoint destinations, one activation matrix. Preserve the 32-lane
// arithmetic of the independent kernels; only the block mapping changes.
struct GdpSix {
  const unsigned char* w[6];
  float* y[6];
};

template<unsigned M>
__global__ __launch_bounds__(128) void GdpVerifySix(GdpSix args, const float* x) {
  unsigned b = blockIdx.x;
  constexpr unsigned tiles[] = {384, 1152, 576, 3, 9, 192};
#pragma unroll
  for (unsigned i = 0; i < 6; ++i) {
    if (b < tiles[i]) {
      PairBody<M,2,4>(b, args.w[i], x, args.y[i], tiles[i]*8, 3072);
      return;
    }
    b -= tiles[i];
  }
}

// The type-141 group of six: the same tiles and the same body as
// GdpVerifySix, with the 21-byte blocks of ROCmFP5.
template<unsigned M>
__global__ __launch_bounds__(128) void GdpVerifySixFp5(GdpSix args, const float* x) {
  unsigned b = blockIdx.x;
  constexpr unsigned tiles[] = {384, 1152, 576, 3, 9, 192};
#pragma unroll
  for (unsigned i = 0; i < 6; ++i) {
    if (b < tiles[i]) {
      PairBodyFp5<M,2,4>(b, args.w[i], x, args.y[i], tiles[i]*8, 3072);
      return;
    }
    b -= tiles[i];
  }
}


struct PairedMatrices {
  const unsigned char* w[4];
  const float* x[4];
  float* y[4];
};

// The latent-down and shared input projections read different rows. Only
// scheduling is shared, and both destination arrays stay independent.
template<bool Attention, unsigned M>
__global__ __launch_bounds__(128) void VerifyInputs(PairedMatrices m) {
  unsigned b = blockIdx.x;
  if constexpr (Attention) {
    if (b < 512)
      PairBody<M,2,4>(b,m.w[0],m.x[0],m.y[0],4096,3072);
    else if (b < 544)
      PairBody<M,2,4>(b-512,m.w[1],m.x[1],m.y[1],256,3072);
    else if (b < 576)
      PairBody<M,2,4>(b-544,m.w[2],m.x[2],m.y[2],256,3072);
    else
      PairBody<M,2,4>(b-576,m.w[3],m.x[3],m.y[3],128,3072);
  } else if (b < 96) {
    PairBody<M,2,4>(b,m.w[0],m.x[0],m.y[0],768,3072);
  } else {
    PairBody<M,2,4>(b-96,m.w[1],m.x[1],m.y[1],4096,3072);
  }
}

// The type-141 input groups: the same scheduling as VerifyInputs, with the
// 21-byte blocks of ROCmFP5.
template<bool Attention, unsigned M>
__global__ __launch_bounds__(128) void VerifyInputsFp5(PairedMatrices m) {
  unsigned b = blockIdx.x;
  if constexpr (Attention) {
    if (b < 512)
      PairBodyFp5<M,2,4>(b,m.w[0],m.x[0],m.y[0],4096,3072);
    else if (b < 544)
      PairBodyFp5<M,2,4>(b-512,m.w[1],m.x[1],m.y[1],256,3072);
    else if (b < 576)
      PairBodyFp5<M,2,4>(b-544,m.w[2],m.x[2],m.y[2],256,3072);
    else
      PairBodyFp5<M,2,4>(b-576,m.w[3],m.x[3],m.y[3],128,3072);
  } else if (b < 96) {
    PairBodyFp5<M,2,4>(b,m.w[0],m.x[0],m.y[0],768,3072);
  } else {
    PairBodyFp5<M,2,4>(b-96,m.w[1],m.x[1],m.y[1],4096,3072);
  }
}

// One Q8_0 row dot with the exact arithmetic of NcGemvQ8Kernel<32>: the
// lanes stride the 32-element blocks, each block is summed by Q8BlockDot,
// the per-lane block sums are Kahan compensated in ascending block order,
// and the lanes reduce with the xor-shuffle tree. Every lane returns the
// row total.
__device__ __forceinline__ float Q8RowDotWarp(const Q8Block* row_ptr,
                                              std::uint32_t num_blocks,
                                              const float* x,
                                              std::uint32_t lane) {
  float sum = 0.0F;
  float comp = 0.0F;
  for (std::uint32_t b = lane; b < num_blocks; b += 32) {
    const float* xb = x + static_cast<std::size_t>(b) * kQ8BlockElems;
    AddCompensated(&sum, &comp, Q8BlockDot(row_ptr[b], xb));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off);
  }
  return sum;
}

// Inserts (v, i) into a descending 16-entry top list held in registers.
__device__ __forceinline__ void Top16Insert(float* vals, std::int32_t* ids,
                                            float v, std::int32_t i) {
  float cv = v;
  std::int32_t ci = i;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    if (cv > vals[k] || (cv == vals[k] && ci < ids[k])) {
      const float tv = vals[k];
      const std::int32_t ti = ids[k];
      vals[k] = cv;
      ids[k] = ci;
      cv = tv;
      ci = ti;
    }
  }
}

// Merges two descending 16-entry lists (by value, then by row) at
// `a` and `b` into `out`, keeping the top 16.
__device__ __forceinline__ void MergeTop16(const float* a,
                                           const std::int32_t* ai,
                                           const float* b,
                                           const std::int32_t* bi, float* out,
                                           std::int32_t* outi) {
  int i = 0;
  int j = 0;
  for (int k = 0; k < 16; ++k) {
    const float va = i < 16 ? a[i] : -__int_as_float(0x7f800000);
    const float vb = j < 16 ? b[j] : -__int_as_float(0x7f800000);
    const std::int32_t ia = i < 16 ? ai[i] : 0x7fffffff;
    const std::int32_t ib = j < 16 ? bi[j] : 0x7fffffff;
    if (va > vb || (va == vb && ia < ib)) {
      out[k] = va;
      outi[k] = ia;
      ++i;
    } else {
      out[k] = vb;
      outi[k] = ib;
      ++j;
    }
  }
}

// One selection block: the top 16 screen rows of its slice into
// top_vals/top_ids[block], and its partial head-input norm sum into
// meta_d[8 + block]. Block 0 also zeroes the survivor count.
__global__ __launch_bounds__(256) void NcHeadSelectKernel(
    const float* screen, const float* x, std::uint32_t rows,
    std::uint32_t cols, std::int32_t* meta_i, double* meta_d,
    float* top_vals, std::int32_t* top_ids) {
  __shared__ float s_vals[256 * 16];
  __shared__ std::int32_t s_ids[256 * 16];
  __shared__ float t_vals[128 * 16];
  __shared__ std::int32_t t_ids[128 * 16];
  __shared__ double s_red[256];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t slice =
      (rows + gridDim.x - 1) / gridDim.x;
  const std::uint32_t begin = blockIdx.x * slice;
  const std::uint32_t end = begin + slice < rows ? begin + slice : rows;
  float vals[16];
  std::int32_t ids[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    vals[k] = -__int_as_float(0x7f800000);
    ids[k] = 0x7fffffff;
  }
  for (std::uint32_t i = begin + tid; i < end; i += 256) {
    const float v = screen[i];
    if (v > vals[15] ||
        (v == vals[15] && static_cast<std::int32_t>(i) < ids[15])) {
      Top16Insert(vals, ids, v, static_cast<std::int32_t>(i));
    }
  }
  double partial = 0.0;
  for (std::uint32_t j = tid; j < cols; j += 256) {
    const double xj = static_cast<double>(x[j]);
    partial += xj * xj;
  }
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    s_vals[tid * 16 + k] = vals[k];
    s_ids[tid * 16 + k] = ids[k];
  }
  s_red[tid] = partial;
  __syncthreads();
#pragma unroll
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < static_cast<std::uint32_t>(stride)) {
      s_red[tid] += s_red[tid + stride];
    }
    __syncthreads();
  }
  // Parallel merge tree over the 256 thread lists: at each step the
  // active threads merge one pair of lists into the other buffer.
  float* srcv = s_vals;
  std::int32_t* srci = s_ids;
  float* dstv = t_vals;
  std::int32_t* dsti = t_ids;
  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tid < static_cast<std::uint32_t>(stride)) {
      MergeTop16(srcv + (2 * tid) * 16, srci + (2 * tid) * 16,
                 srcv + (2 * tid + 1) * 16, srci + (2 * tid + 1) * 16,
                 dstv + tid * 16, dsti + tid * 16);
    }
    __syncthreads();
    float* tv = srcv;
    std::int32_t* ti = srci;
    srcv = dstv;
    srci = dsti;
    dstv = tv;
    dsti = ti;
    __syncthreads();
  }
  if (tid == 0) {
    // Only block 0 partitions the input over its threads, so its block
    // sum is the whole squared norm; the other blocks contribute zero.
    meta_d[8 + blockIdx.x] = blockIdx.x == 0 ? s_red[0] : 0.0;
    if (blockIdx.x == 0) {
      meta_i[0] = 0;
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      top_vals[blockIdx.x * 16 + k] = srcv[k];
      top_ids[blockIdx.x * 16 + k] = srci[k];
    }
  }
}

__global__ __launch_bounds__(512) void NcHeadExactTopKernel(
    const void* q8_weights, const float* x, std::uint32_t cols,
    std::int32_t* meta_i, double* meta_d, const float* top_vals,
    const std::int32_t* top_ids, std::uint32_t top_blocks) {
  __shared__ float s_exact[16];
  __shared__ float s_vals[256 * 16];
  __shared__ std::int32_t s_ids[256 * 16];
  __shared__ float t_vals[128 * 16];
  __shared__ std::int32_t t_ids[128 * 16];
  const std::uint32_t total = top_blocks * 16;
  for (std::uint32_t s = threadIdx.x; s < total; s += blockDim.x) {
    s_vals[s] = top_vals[s];
    s_ids[s] = top_ids[s];
  }
  for (std::uint32_t s = total + threadIdx.x; s < 256 * 16; s += blockDim.x) {
    s_vals[s] = -__int_as_float(0x7f800000);
    s_ids[s] = 0x7fffffff;
  }
  __syncthreads();
  float* srcv = s_vals;
  std::int32_t* srci = s_ids;
  float* dstv = t_vals;
  std::int32_t* dsti = t_ids;
  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (threadIdx.x < static_cast<std::uint32_t>(stride)) {
      MergeTop16(srcv + (2 * threadIdx.x) * 16, srci + (2 * threadIdx.x) * 16,
                 srcv + (2 * threadIdx.x + 1) * 16,
                 srci + (2 * threadIdx.x + 1) * 16, dstv + threadIdx.x * 16,
                 dsti + threadIdx.x * 16);
    }
    __syncthreads();
    float* tv = srcv;
    std::int32_t* ti = srci;
    srcv = dstv;
    srci = dsti;
    dstv = tv;
    dsti = ti;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    double norm_sq = 0.0;
    for (std::uint32_t b = 0; b < top_blocks; ++b) {
      norm_sq += meta_d[8 + b];
    }
    meta_d[0] = sqrt(norm_sq) * 1.001 + 1.0e-12;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      meta_i[1 + k] = srci[k] == 0x7fffffff ? -1 : srci[k];
    }
  }
  __syncthreads();
  const std::uint32_t warp = threadIdx.x / 32;
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t num_blocks = cols / kQ8BlockElems;
  if (warp < 16) {
    const std::int32_t row = meta_i[1 + warp];
    float value = -__int_as_float(0x7f800000);
    if (row >= 0) {
      const Q8Block* row_ptr =
          static_cast<const Q8Block*>(q8_weights) +
          static_cast<std::size_t>(static_cast<std::uint32_t>(row)) *
              num_blocks;
      value = Q8RowDotWarp(row_ptr, num_blocks, x, lane);
    }
    if (lane == 0) {
      s_exact[warp] = value;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float best = s_exact[0];
#pragma unroll
    for (int k = 1; k < 16; ++k) {
      best = fmaxf(best, s_exact[k]);
    }
    meta_d[1] = static_cast<double>(best);
  }
}

__global__ __launch_bounds__(256) void NcHeadCompactKernel(
    const float* screen, const float* err_norm, const float* norm_sum,
    float* logits, std::int32_t* survivors, std::int32_t* meta_i,
    const double* meta_d, std::uint32_t rows, float margin) {
  const double norm = meta_d[0];
  const double threshold = meta_d[1] - static_cast<double>(margin);
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows;
       i += stride) {
    const double upper = static_cast<double>(screen[i]) +
                         static_cast<double>(err_norm[i]) * norm +
                         kNcHeadScreenGamma *
                             static_cast<double>(norm_sum[i]) * norm;
    if (upper >= threshold) {
      const std::int32_t at = atomicAdd(&meta_i[0], 1);
      if (at < static_cast<std::int32_t>(kNcHeadScreenMaxSurvivors)) {
        survivors[at] = static_cast<std::int32_t>(i);
      }
    } else {
      logits[i] = -__int_as_float(0x7f800000);
    }
  }
}

__global__ __launch_bounds__(128) void NcHeadExactKernel(
    const void* q8_weights, const float* x, float* logits,
    const std::int32_t* survivors, const std::int32_t* meta_i,
    std::uint32_t rows, std::uint32_t cols) {
  const std::uint32_t warp =
      blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const std::uint32_t num_warps = gridDim.x * (blockDim.x / 32);
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t num_blocks = cols / kQ8BlockElems;
  const Q8Block* base = static_cast<const Q8Block*>(q8_weights);
  const std::int32_t count = meta_i[0];
  if (count <= static_cast<std::int32_t>(kNcHeadScreenMaxSurvivors)) {
    for (std::int32_t at = static_cast<std::int32_t>(warp); at < count;
         at += static_cast<std::int32_t>(num_warps)) {
      const std::uint32_t row =
          static_cast<std::uint32_t>(survivors[at]);
      const float value =
          Q8RowDotWarp(base + static_cast<std::size_t>(row) * num_blocks,
                       num_blocks, x, lane);
      if (lane == 0) {
        logits[row] = value;
      }
    }
  } else {
    for (std::uint32_t row = warp; row < rows; row += num_warps) {
      const float value =
          Q8RowDotWarp(base + static_cast<std::size_t>(row) * num_blocks,
                       num_blocks, x, lane);
      if (lane == 0) {
        logits[row] = value;
      }
    }
  }
}


// Keep a frequent prefix and
// select one ID per wave from the previous target distribution. Every
// proposal still goes through the full Q8 verifier.
__global__ void DraftBands(const Q8Block* weights, const float* x,
                           const float* prior, float* scores,
                           unsigned bands, unsigned blocks) {
  const unsigned wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (wave >= bands) return;
  const unsigned lane = threadIdx.x % 32;
  unsigned id = kNcDraftPrefix + wave * 32 + lane;
  float best = prior[id];
  for (int stride = 16; stride; stride >>= 1) {
    const float alt = __shfl_xor(best, stride, 32);
    const unsigned other = __shfl_xor(id, stride, 32);
    if (alt > best || (alt == best && other < id)) {
      best = alt;
      id = other;
    }
  }
  id = __shfl(id, 0, 32);
  const float score = Q8RowDotWarp(weights + id * blocks, blocks, x, lane);
  if (lane == 0) {
    scores[kNcDraftPrefix + wave] = score;
    scores[kNcDraftPrefix + bands + wave] = static_cast<float>(id);
  }
}

struct DraftPair {
  float first, second;
  unsigned best, other;

  __device__ void Add(float x, unsigned i) {
    if (x > first || (x == first && i < best)) {
      second = first;
      other = best;
      first = x;
      best = i;
    } else if (x > second || (x == second && i < other)) {
      second = x;
      other = i;
    }
  }
  __device__ void Reduce() {
    for (int d = 16; d; d /= 2) {
      const float a = __shfl_xor(first, d, 32);
      const float b = __shfl_xor(second, d, 32);
      const unsigned i = __shfl_xor(best, d, 32);
      const unsigned j = __shfl_xor(other, d, 32);
      Add(a, i);
      Add(b, j);
    }
  }
};

__global__ void DraftPickKernel(const float* scores, unsigned rows,
                                unsigned bands, DraftPick* output, bool shortlist) {
  __shared__ DraftPair wave[8];
  DraftPair p{-INFINITY, -INFINITY, ~0u, ~0u};
  for (unsigned i = threadIdx.x; i < rows; i += blockDim.x)
    p.Add(scores[i], i);
  p.Reduce();
  if (!(threadIdx.x % 32)) wave[threadIdx.x / 32] = p;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  p = threadIdx.x < 8 ? wave[threadIdx.x] : DraftPair{-INFINITY, -INFINITY, ~0u, ~0u};
  p.Reduce();
  const auto decode = [&](unsigned i) {
    if (i >= rows) return ~0u;
    return bands && i >= kNcDraftPrefix
        ? static_cast<unsigned>(scores[i + bands]) : i;
  };
  // Reuse the existing eight disjoint wave reductions. No second scan,
  // extra draft forward or full vocabulary transfer.
  if (shortlist && threadIdx.x < 16) {
    const auto pair = wave[threadIdx.x / 2];
    const bool odd = threadIdx.x & 1;
    output->ids[threadIdx.x] = decode(odd ? pair.other : pair.best);
    output->scores[threadIdx.x] = odd ? pair.second : pair.first;
  }
  if (threadIdx.x == 0) {
    output->id = decode(p.best);
    output->sibling = decode(p.other);
    output->gap = isfinite(p.first) ? p.first - p.second : -1.0f;
  }
}

}  // namespace

bool NcDraftPick(const float* scores, unsigned rows, bool band,
                 DraftPick* output, hipStream_t stream, bool shortlist) {
  const unsigned bands = band ? (rows - kNcDraftPrefix) / 32 : 0;
  DraftPickKernel<<<1, 256, 0, stream>>>(
      scores, band ? kNcDraftPrefix + bands : rows, bands, output, shortlist);
  return hipGetLastError() == hipSuccess;
}

bool NcDraftBandLaunch(const void* q8, const void* q4, const float* x,
                       const float* prior, float* scores, std::uint32_t rows,
                       std::uint32_t cols, hipStream_t stream) {
  if (rows <= kNcDraftPrefix || rows % 32 || rows > (1u << 24) ||
      cols % 1024 || !cols || !prior || !q8 || !q4 || !x || !scores)
    return false;
  NcGemvMatrix mat{};
  mat.weights = q4;
  mat.x = x;
  mat.y = scores;
  mat.rows = kNcDraftPrefix;
  mat.cols = cols;
  mat.type = kNcGgmlRocmFp4Fast;
  if (!NcGemvLaunch(&mat, 1, stream)) return false;
  const unsigned bands = (rows - kNcDraftPrefix) / 32;
  DraftBands<<<(bands + 3) / 4, 128, 0, stream>>>(
      static_cast<const Q8Block*>(q8), x, prior, scores, bands, cols / 32);
  return hipGetLastError() == hipSuccess;
}

bool GdpVerifyGroup(const NcGemvMatrix (&m)[6], unsigned tokens,
                    hipStream_t stream) {
  if (tokens < 2 || tokens > 4) return false;
  constexpr unsigned rows[] = {3072,9216,4608,24,72,1536};
  // The six matrices share one weight format: the 4-bit set or the 5.25-bit
  // set. A mix of the two has no group kernel and is refused.
  const bool fp5 = m[0].type == kNcGgmlRocmFp5;
  const core::GgmlType type = fp5 ? kNcGgmlRocmFp5 : kNcGgmlRocmFp4Fast;
  GdpSix args{};
  unsigned blocks = 0;
  for (unsigned i=0; i<6; ++i) {
    if (m[i].type != type || m[i].cols != 3072 ||
        m[i].rows != rows[i] || !m[i].weights || !m[i].y || !m[i].x ||
        m[i].x != m[0].x) return false;
    args.w[i] = static_cast<const unsigned char*>(m[i].weights);
    args.y[i] = m[i].y;
    blocks += rows[i]/8;
  }
  if (fp5) {
    if (tokens == 4)
      GdpVerifySixFp5<4><<<blocks,128,0,stream>>>(args,m[0].x);
    else if (tokens == 3)
      GdpVerifySixFp5<3><<<blocks,128,0,stream>>>(args,m[0].x);
    else
      GdpVerifySixFp5<2><<<blocks,128,0,stream>>>(args,m[0].x);
  } else if (tokens == 4)
    GdpVerifySix<4><<<blocks,128,0,stream>>>(args,m[0].x);
  else if (tokens == 3)
    GdpVerifySix<3><<<blocks,128,0,stream>>>(args,m[0].x);
  else
    GdpVerifySix<2><<<blocks,128,0,stream>>>(args,m[0].x);
  return true; // Caller checks the actual launch, no retry on a GPU error.
}

bool VerifyInputGroup(const NcGemvMatrix* m, unsigned n, unsigned tokens,
                      hipStream_t stream) {
  if (tokens < 2 || tokens > 4) return false;
  if (!m || (n != 2 && n != 4)) return false;
  constexpr unsigned attn[4] = {4096,256,256,128};
  constexpr unsigned shared[2] = {768,4096};
  // The group shares one weight format: the 4-bit set or the 5.25-bit set.
  const bool fp5 = m[0].type == kNcGgmlRocmFp5;
  const core::GgmlType type = fp5 ? kNcGgmlRocmFp5 : kNcGgmlRocmFp4Fast;
  PairedMatrices a{};
  for (unsigned i=0; i<n; ++i) {
    if (m[i].type != type || m[i].cols != 3072 ||
        m[i].rows != (n==4 ? attn[i] : shared[i]) ||
        !m[i].weights || !m[i].y || !m[i].x) return false;
    a.w[i] = static_cast<const unsigned char*>(m[i].weights);
    a.x[i] = m[i].x;
    a.y[i] = m[i].y;
  }
  if (fp5) {
    if (tokens == 4) {
      if (n == 4) VerifyInputsFp5<true,4><<<592,128,0,stream>>>(a);
      else VerifyInputsFp5<false,4><<<608,128,0,stream>>>(a);
    } else if (tokens == 3) {
      if (n == 4) VerifyInputsFp5<true,3><<<592,128,0,stream>>>(a);
      else VerifyInputsFp5<false,3><<<608,128,0,stream>>>(a);
    } else {
      if (n == 4) VerifyInputsFp5<true,2><<<592,128,0,stream>>>(a);
      else VerifyInputsFp5<false,2><<<608,128,0,stream>>>(a);
    }
  } else if (tokens == 4) {
    if (n == 4) VerifyInputs<true,4><<<592,128,0,stream>>>(a);
    else VerifyInputs<false,4><<<608,128,0,stream>>>(a);
  } else if (tokens == 3) {
    if (n == 4) VerifyInputs<true,3><<<592,128,0,stream>>>(a);
    else VerifyInputs<false,3><<<608,128,0,stream>>>(a);
  } else {
    if (n == 4) VerifyInputs<true,2><<<592,128,0,stream>>>(a);
    else VerifyInputs<false,2><<<608,128,0,stream>>>(a);
  }
  return true;
}

bool NcGemvSupported(core::GgmlType type, std::uint64_t rows,
                     std::uint64_t cols) {
  if (rows == 0 || cols == 0 || (cols % kQ8BlockElems) != 0) {
    return false;
  }
  if (rows > std::numeric_limits<std::uint32_t>::max() ||
      cols > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  return type == kNcGgmlQ8_0 ||
         type == kNcGgmlRocmFp4Fast ||
         type == kNcGgmlRocmFp5;
}

bool NcGemvCanFuse(const NcGemvMatrix* matrices, std::uint32_t count) {
  if (matrices == nullptr || count == 0 || count > kNcGemvMaxMatrices) {
    return false;
  }
  const core::GgmlType type = matrices[0].type;
  std::uint32_t lanes_per_row = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const NcGemvMatrix& m = matrices[i];
    if (m.weights == nullptr || m.x == nullptr || m.y == nullptr ||
        m.type != type || !NcGemvSupported(m.type, m.rows, m.cols)) {
      return false;
    }
    const std::uint32_t l = LanesPerRow(m.cols);
    if (i == 0) {
      lanes_per_row = l;
    } else if (l != lanes_per_row) {
      return false;
    }
  }
  return true;
}

bool NcGemvLaunch(const NcGemvMatrix* matrices, std::uint32_t count,
                  hipStream_t stream) {
  if (!NcGemvCanFuse(matrices, count)) {
    return false;
  }
  const std::uint32_t lanes_per_row = LanesPerRow(matrices[0].cols);
  const std::uint64_t rows_per_block = static_cast<std::uint64_t>(
      kWarpsPerBlock) * (kWaveSize / lanes_per_row);
  GemvArgs args{};
  args.count = count;
  std::uint64_t total_blocks = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    const NcGemvMatrix& m = matrices[i];
    const std::uint64_t blocks = (m.rows + rows_per_block - 1) / rows_per_block;
    args.seg[i].a = m.weights;
    args.seg[i].x = m.x;
    args.seg[i].y = m.y;
    args.seg[i].rows = static_cast<std::uint32_t>(m.rows);
    args.seg[i].cols = static_cast<std::uint32_t>(m.cols);
    args.blocks[i] = static_cast<std::uint32_t>(blocks);
    total_blocks += blocks;
  }
  if (total_blocks == 0 ||
      total_blocks > static_cast<std::uint64_t>(
                         std::numeric_limits<int>::max())) {
    return false;
  }
  const std::uint32_t grid = static_cast<std::uint32_t>(total_blocks);
  const bool q8 = matrices[0].type == kNcGgmlQ8_0;
  const bool fp5 = matrices[0].type == kNcGgmlRocmFp5;
  if (q8) {
    if (lanes_per_row == 8) {
      NcGemvQ8Kernel<8><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    } else if (lanes_per_row == 16) {
      NcGemvQ8Kernel<16><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    } else {
      NcGemvQ8Kernel<32><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    }
  } else if (fp5) {
    if (lanes_per_row == 8) {
      NcGemvFp5Kernel<8><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    } else if (lanes_per_row == 16) {
      NcGemvFp5Kernel<16><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    } else {
      NcGemvFp5Kernel<32><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    }
  } else {
    if (lanes_per_row == 8) {
      NcGemvFp4Kernel<8><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    } else if (lanes_per_row == 16) {
      NcGemvFp4Kernel<16><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    } else {
      NcGemvFp4Kernel<32><<<grid, kThreadsPerBlock, 0, stream>>>(args);
    }
  }
  return hipGetLastError() == hipSuccess;
}

namespace {

// The weight formats the multi-row verify path reads.
enum class NcVerifyFormat { kQ8, kFp4, kFp5 };

template <std::uint32_t L, std::uint32_t M>
void LaunchNcGemvVerifyM(NcVerifyFormat format, const void* weights,
                         const float* x, float* y, std::uint32_t rows,
                         std::uint32_t cols, std::uint32_t grid,
                         hipStream_t stream) {
  if (format == NcVerifyFormat::kQ8) {
    NcGemvVerifyQ8Kernel<L, M>
        <<<grid, kThreadsPerBlock, 0, stream>>>(weights, x, y, rows, cols);
  } else if (format == NcVerifyFormat::kFp5) {
    NcGemvVerifyFp5Kernel<L, M>
        <<<grid, kThreadsPerBlock, 0, stream>>>(weights, x, y, rows, cols);
  } else {
    NcGemvVerifyFp4Kernel<L, M>
        <<<grid, kThreadsPerBlock, 0, stream>>>(weights, x, y, rows, cols);
  }
}

template <std::uint32_t M>
void LaunchNcGemvVerifyMLanes(NcVerifyFormat format, std::uint32_t lanes,
                              const void* weights, const float* x, float* y,
                              std::uint32_t rows, std::uint32_t cols,
                              std::uint32_t grid, hipStream_t stream) {
  if (lanes == 8) {
    LaunchNcGemvVerifyM<8, M>(format, weights, x, y, rows, cols, grid, stream);
  } else if (lanes == 16) {
    LaunchNcGemvVerifyM<16, M>(format, weights, x, y, rows, cols, grid, stream);
  } else {
    LaunchNcGemvVerifyM<32, M>(format, weights, x, y, rows, cols, grid, stream);
  }
}

}  // namespace

namespace {
// Three verified rows use the same vocabulary matrix. Decode each packed
// word before visiting tokens. Keep the per-token dot and wave trees intact.
__global__ __launch_bounds__(128) void Head267(const unsigned char* w,
    const float* x, float* y, unsigned rows) {
  constexpr unsigned nb = 3072 / 32;
  const unsigned lane = threadIdx.x & 31;
  const unsigned row = (blockIdx.x * 4 + threadIdx.x / 32) * 2;
  float sum[2][3] = {};
#pragma unroll 1
  for (unsigned b = lane; b < nb; b += 32) {
#pragma unroll
    for (unsigned c = 0; c < 2; ++c) {
      const auto* blk = w + ((row + c) * nb + b) * 17;
      unsigned code[4];
      __builtin_memcpy(code, blk, 16);
      const float scale = superroc::hip::RocmFp4Ue4m3Select(blk[16]);
      float d0[3]={}, d1[3]={}, d2[3]={}, d3[3]={};
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned v = code[i];
        const auto locodes = superroc::hip::RocmFp4Lookup4(v & 0x0F0F0F0FU);
        const auto hicodes = superroc::hip::RocmFp4Lookup4((v >> 4) & 0x0F0F0F0FU);
        const float lo0 = Fp4CodeByte(locodes, 0);
        const float lo1 = Fp4CodeByte(locodes, 8);
        const float lo2 = Fp4CodeByte(locodes, 16);
        const float lo3 = Fp4CodeByte(locodes, 24);
        const float hi0 = Fp4CodeByte(hicodes, 0);
        const float hi1 = Fp4CodeByte(hicodes, 8);
        const float hi2 = Fp4CodeByte(hicodes, 16);
        const float hi3 = Fp4CodeByte(hicodes, 24);
#pragma unroll
        for (unsigned t = 0; t < 3; ++t) {
          const float* xl = x + t * 3072 + b * 32 + i * 4;
          const float* xh = xl + 16;
          if ((i & 1) == 0) {
            d0[t] += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
            d2[t] += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
          } else {
            d1[t] += (lo0 * xl[0] + lo1 * xl[1]) + (lo2 * xl[2] + lo3 * xl[3]);
            d3[t] += (hi0 * xh[0] + hi1 * xh[1]) + (hi2 * xh[2] + hi3 * xh[3]);
          }
        }
      }
#pragma unroll
      for (unsigned t = 0; t < 3; ++t)
        sum[c][t] += scale * ((d0[t]+d1[t]) + (d2[t]+d3[t]));
    }
  }
#pragma unroll
  for (unsigned c = 0; c < 2; ++c) {
#pragma unroll
    for (unsigned t = 0; t < 3; ++t) {
      float value = sum[c][t];
#pragma unroll
      for (int j = 16; j; j >>= 1) value += __shfl_xor(value, j);
      if (!lane) y[t * rows + row + c] = value;
    }
  }
}

__global__ void ShortPeak(const float* y, unsigned rows, float* peak) {
  const unsigned t = threadIdx.x;
  y += blockIdx.x * rows;
  float m = -INFINITY;
  for (unsigned r=t; r<rows; r+=256) m = fmaxf(m,y[r]);
  for (int k=16;k;k/=2) m = fmaxf(m,__shfl_xor(m,k,32));
  __shared__ float top[8];
  if (!(t%32)) top[t/32]=m;
  __syncthreads();
  if (!t) {
    for (unsigned i=1;i<8;++i) m=fmaxf(m,top[i]);
    peak[blockIdx.x]=m;
  }
}

// One wave scans 32 vocabulary entries. Mask the cold entries and
// re-evaluate the remaining candidates with the original Q8 reduction.
__global__ void ShortRefine(const Q8Block* w, const float* x, float* y,
                            unsigned rows, unsigned cols, const float* peak,
                            float margin) {
  const unsigned t=blockIdx.y;
  const unsigned lane=threadIdx.x%32;
  const unsigned start=blockIdx.x*128+(threadIdx.x/32)*32;
  y+=t*rows;
  const bool keep=y[start+lane]>=peak[t]-margin;
  unsigned live=static_cast<unsigned>(__ballot(keep));
  // Preserve ranking within each cold draft band. A constant mask
  // makes the next draft fall back to the first ID in every band.
  if (!keep) y[start+lane]-=128.0F;
  while (live) {
    const unsigned row=start+__ffs(live)-1;
    const float dot=Q8RowDotWarp(w+size_t(row)*(cols/32),cols/32,x+t*cols,lane);
    if (!lane) y[row]=dot;
    live&=live-1;
  }
}
} // namespace

bool NcScreen267(const void* fp4, const float* x, float* y, unsigned rows,
                 bool alternate) {
  if (!fp4 || !x || !y || !rows || rows % 128 || rows > 262144) return false;
  const auto* w = static_cast<const unsigned char*>(fp4);
  if (alternate)
    Head267<<<rows / 8, 128>>>(w, x, y, rows);
  else
    NcVerifyPair<3><<<rows / 8, 128>>>(w, x, y, rows, 3072);
  return hipGetLastError() == hipSuccess;
}

bool NcShortHead(const void* q8, const void* fp4, const float* x, float* y,
                 unsigned rows, unsigned cols, unsigned tokens, float* peak,
                 float margin) {
  if (!fp4 || !q8 || !peak || rows%128 || cols!=3072 || tokens<2 || tokens>3)
    return false;
  const auto* w=static_cast<const unsigned char*>(fp4);
  if (tokens==2)
    NcVerifyPair<2><<<rows/8,128>>>(w,x,y,rows,cols);
  else {
    static const bool alternate = [] {
      const char* v = std::getenv("SUPERROC_NEMO_HEAD267");
      return !(v && v[0] == '0' && !v[1]);
    }();
    if (!NcScreen267(fp4, x, y, rows, alternate)) return false;
  }
  if (hipGetLastError()!=hipSuccess) return false;
  ShortPeak<<<tokens,256>>>(y,rows,peak);
  if (hipGetLastError()!=hipSuccess) return false;
  ShortRefine<<<dim3(rows/128,tokens),128>>>(static_cast<const Q8Block*>(q8),
      x,y,rows,cols,peak,margin);
  return hipGetLastError()==hipSuccess;
}

bool NcGemvVerifyM(const void* weights, core::GgmlType type, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols,
                   std::uint32_t tokens, hipStream_t stream) {
  if (weights == nullptr || x == nullptr || y == nullptr || tokens < 2 ||
      tokens > 8 || !NcGemvSupported(type, rows, cols)) {
    return false;
  }
  const std::uint32_t lanes = LanesPerRow(cols);
  const std::uint64_t rows_per_block = static_cast<std::uint64_t>(
      kWarpsPerBlock) * (kWaveSize / lanes);
  const std::uint64_t grid64 = (rows + rows_per_block - 1) / rows_per_block;
  if (grid64 == 0 || grid64 > std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  const std::uint32_t r = static_cast<std::uint32_t>(rows);
  const std::uint32_t c = static_cast<std::uint32_t>(cols);
  const std::uint32_t grid = static_cast<std::uint32_t>(grid64);
  const bool q8 = type == kNcGgmlQ8_0;
  const NcVerifyFormat format = q8 ? NcVerifyFormat::kQ8
      : (type == kNcGgmlRocmFp5 ? NcVerifyFormat::kFp5
                                : NcVerifyFormat::kFp4);
  static const bool four = [] {
    const char* flag = std::getenv("SUPERROC_NEMO_VERIFY4");
    return flag && flag[0] == '1' && !flag[1];
  }();
  if (!q8 && lanes == 32 && r % 8 == 0 && c % 1024 == 0 &&
      r <= 65536 && c <= 16384 && (tokens == 2 || tokens == 3 || (four && tokens == 4))) {
    const auto* w = static_cast<const unsigned char*>(weights);
    // Narrow outputs need more waves. Long reductions amortize four
    // neighboring outputs. Neither case changes the lane reduction.
    if (format == NcVerifyFormat::kFp5) {
      if (tokens == 2 && r == 3072 && c == 12288)
        NcVerifyPairFp5<2,4,4><<<r / 16, 128, 0, stream>>>(w,x,y,r,c);
      else if (tokens == 2 && (r == 128 || r == 256) && c == 3072)
        NcVerifyPairFp5<2,1,8><<<r / 8, 256, 0, stream>>>(w,x,y,r,c);
      else if (tokens == 2)
        NcVerifyPairFp5<2><<<r / 8, 128, 0, stream>>>(w,x,y,r,c);
      else if (tokens == 4)
        NcVerifyPairFp5<4><<<r / 8, 128, 0, stream>>>(w,x,y,r,c);
      else
        NcVerifyPairFp5<3><<<r / 8, 128, 0, stream>>>(w,x,y,r,c);
      return hipGetLastError() == hipSuccess;
    }
    if (tokens == 2 && r == 3072 && c == 12288)
      NcVerifyPair<2,4,4><<<r / 16, 128, 0, stream>>>(w,x,y,r,c);
    else if (tokens == 2 && (r == 128 || r == 256) && c == 3072)
      NcVerifyPair<2,1,8><<<r / 8, 256, 0, stream>>>(w,x,y,r,c);
    else if (tokens == 2)
      NcVerifyPair<2><<<r / 8, 128, 0, stream>>>(w,x,y,r,c);
    else if (tokens == 4)
      NcVerifyPair<4><<<r / 8, 128, 0, stream>>>(w,x,y,r,c);
    else
      NcVerifyPair<3><<<r / 8, 128, 0, stream>>>(w,x,y,r,c);
    return hipGetLastError() == hipSuccess;
  }
  switch (tokens) {
    case 2:
      LaunchNcGemvVerifyMLanes<2>(format, lanes, weights, x, y, r, c, grid,
                                  stream);
      break;
    case 3:
      LaunchNcGemvVerifyMLanes<3>(format, lanes, weights, x, y, r, c, grid,
                                  stream);
      break;
    case 4:
      LaunchNcGemvVerifyMLanes<4>(format, lanes, weights, x, y, r, c, grid,
                                  stream);
      break;
    case 5:
      LaunchNcGemvVerifyMLanes<5>(format, lanes, weights, x, y, r, c, grid,
                                  stream);
      break;
    case 6:
      LaunchNcGemvVerifyMLanes<6>(format, lanes, weights, x, y, r, c, grid,
                                  stream);
      break;
    case 7:
      LaunchNcGemvVerifyMLanes<7>(format, lanes, weights, x, y, r, c, grid,
                                  stream);
      break;
    default:
      LaunchNcGemvVerifyMLanes<8>(format, lanes, weights, x, y, r, c, grid,
                                  stream);
      break;
  }
  return hipGetLastError() == hipSuccess;
}

bool NcHeadScreenLaunch(const void* q8_weights, const void* fp4_weights,
                        const float* err_norm, const float* norm_sum,
                        const float* x, float* logits,
                        const NcHeadScreenWork& work, std::uint64_t rows,
                        std::uint64_t cols, float margin,
                        hipStream_t stream) {
  if (q8_weights == nullptr || fp4_weights == nullptr || err_norm == nullptr ||
      norm_sum == nullptr || x == nullptr || logits == nullptr ||
      work.screen == nullptr || work.survivors == nullptr ||
      work.meta_i == nullptr || work.meta_d == nullptr ||
      work.top_vals == nullptr || work.top_ids == nullptr || rows == 0 ||
      cols == 0 || (cols % kQ8BlockElems) != 0 ||
      rows > std::numeric_limits<std::uint32_t>::max() ||
      cols > std::numeric_limits<std::uint32_t>::max() || !(margin >= 0.0F)) {
    return false;
  }
  const std::uint32_t r32 = static_cast<std::uint32_t>(rows);
  const std::uint32_t c32 = static_cast<std::uint32_t>(cols);
  NcGemvMatrix screen_mat{};
  screen_mat.weights = fp4_weights;
  screen_mat.x = x;
  screen_mat.y = work.screen;
  screen_mat.rows = rows;
  screen_mat.cols = cols;
  screen_mat.type = kNcGgmlRocmFp4Fast;
  if (!NcGemvLaunch(&screen_mat, 1, stream)) {
    return false;
  }
  const std::uint32_t top_blocks = r32 < 256 ? r32 : 256;
  NcHeadSelectKernel<<<top_blocks, 256, 0, stream>>>(
      work.screen, x, r32, c32, work.meta_i, work.meta_d, work.top_vals,
      work.top_ids);
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  NcHeadExactTopKernel<<<1, 512, 0, stream>>>(q8_weights, x, c32, work.meta_i,
                                              work.meta_d, work.top_vals,
                                              work.top_ids, top_blocks);
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  const std::uint32_t compact_blocks =
      (r32 + 255) / 256 < 1024 ? (r32 + 255) / 256 : 1024;
  NcHeadCompactKernel<<<compact_blocks, 256, 0, stream>>>(
      work.screen, err_norm, norm_sum, logits, work.survivors, work.meta_i,
      work.meta_d, r32, margin);
  if (hipGetLastError() != hipSuccess) {
    return false;
  }
  NcHeadExactKernel<<<1024, 128, 0, stream>>>(q8_weights, x, logits,
                                              work.survivors, work.meta_i,
                                              r32, c32);
  return hipGetLastError() == hipSuccess;
}

namespace {

/// One head row for the two-stage head: the body of NcGemvVerifyQ8Kernel<32>,
/// which is NcGemvQ8Kernel<32>'s for every input.
struct NcHeadRow : superroc::hip::split_head::PlainRow {
  const Q8Block* weights;
  const float* x;
  std::uint32_t cols;

  template <int n>
  __device__ __forceinline__ void Values(int row, float (&sum)[n]) const {
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint32_t num_blocks = cols / kQ8BlockElems;
    const Q8Block* row_ptr =
        weights + static_cast<std::size_t>(row) * num_blocks;
    float comp[n];
#pragma unroll
    for (int t = 0; t < n; ++t) {
      sum[t] = 0.0F;
      comp[t] = 0.0F;
    }
    for (std::uint32_t b = lane; b < num_blocks; b += 32) {
      const Q8Block w = row_ptr[b];
#pragma unroll
      for (int t = 0; t < n; ++t) {
        AddCompensated(&sum[t], &comp[t],
                       Q8BlockDot(w, x + static_cast<std::size_t>(t) * cols +
                                         b * kQ8BlockElems));
      }
    }
#pragma unroll
    for (int t = 0; t < n; ++t) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sum[t] += __shfl_xor(sum[t], off);
      }
    }
  }
};

}  // namespace

std::unique_ptr<superroc::hip::split_head::Rows> NcSplitHeadRows(
    const void* weights, core::GgmlType type, std::uint32_t rows,
    std::uint32_t cols) {
  if (weights == nullptr || type != kNcGgmlQ8_0 ||
      !NcGemvSupported(type, rows, cols) || LanesPerRow(cols) != 32) {
    return nullptr;
  }
  return superroc::hip::split_head::MakeFloatRows(
      static_cast<int>(cols),
      [=](const float* x) {
        return NcHeadRow{{}, static_cast<const Q8Block*>(weights), x, cols};
      },
      [=](const float* x, float* logits, int n, hipStream_t stream) {
        if (n > 1) {
          return NcGemvVerifyM(weights, type, x, logits, rows, cols,
                               static_cast<std::uint32_t>(n), stream);
        }
        NcGemvMatrix head;
        head.weights = weights;
        head.type = type;
        head.rows = rows;
        head.cols = cols;
        head.x = x;
        head.y = logits;
        return NcGemvLaunch(&head, 1, stream);
      });
}

}  // namespace superroc::models::nemochonk::rocm
