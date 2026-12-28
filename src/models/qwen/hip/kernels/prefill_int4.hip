#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include "src/models/qwen/hip/ops/prefill_int4.hpp"

#include <hip/hip_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "src/core/hip_launch_check.hpp"
#include "src/models/qwen/hip/detail/int4_route_file.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

// Waves exchange data through LDS only, so a barrier needs no global cache invalidate.
__device__ __forceinline__ __attribute__((convergent)) void Int4LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

namespace superroc::hip {
namespace {
__device__ __forceinline__ __half Int4RoundActivation(float value) {
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}
__device__ __forceinline__ float Int4Ue4m3(std::uint32_t e) {
  if (e > 0x7EU)
    return 0.F;
  const std::uint32_t exp = (e >> 3U) & 15U, man = e & 7U;
  if (exp == 0U)
    return static_cast<float>(man) * SUPERROC_FP4_STEPS.low;
  union {
    std::uint32_t u;
    float f;
  } cast;
  cast.u = ((exp + SUPERROC_FP4_STEPS.float_exponent) << 23U) | (man << 20U);
  return cast.f;
}
// FP4 code: the step of the set in use (fp4_steps.hpp).
__device__ __forceinline__ float Int4Code(std::uint32_t nibble) {
  return static_cast<float>(::superroc::core::Fp4StepOf(SUPERROC_FP4_STEPS, nibble));
}
__device__ __forceinline__ std::uint64_t Int4Nibble(float v, float step) {
  const float q = fminf(fmaxf(floorf(v / step + 0.5F), -7.F), 7.F);
  return static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<int>(q)) & 15U);
}
// Deterministic sum over the 256 threads of a group.
__device__ __forceinline__ float Int4Reduce(float* sums, std::uint32_t tid, float sum) {
  sums[tid] = sum;
  Int4LdsBarrier();
  for (std::uint32_t stride = 128; stride != 0U; stride /= 2U) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    Int4LdsBarrier();
  }
  return sums[0];
}

template <bool Fast>
__device__ __forceinline__ float Int4Fp4Value(const std::uint8_t* row, std::uint32_t column) {
  constexpr std::uint32_t kStride = Fast ? 17U : 18U;
  const std::uint32_t j = column % 32U;
  const std::uint8_t* block = row + static_cast<std::size_t>(column / 32U) * kStride;
  const std::uint32_t byte = block[j % 16U];
  const std::uint32_t nibble = j < 16U ? byte & 15U : byte >> 4U;
  return Int4Code(nibble) * Int4Ue4m3(block[(Fast || j < 16U) ? 16U : 17U]);
}

// The steps a row tries, as multiples of the clip rule's. The answer can only rise.
constexpr std::uint32_t kInt4RowStepTries = 7;
__device__ __forceinline__ float Int4RowStepTry(std::uint32_t c) {
  return c < 5U ? 1.F + 0.25F * static_cast<float>(c) : static_cast<float>(c - 2U);
}

template <bool Fast>
__global__ void Int4EncodeFp4(const std::uint8_t* __restrict__ w, std::uint8_t* __restrict__ out,
                              float* __restrict__ row_scale, const std::uint32_t* __restrict__ order,
                              const float* __restrict__ inverse, std::uint32_t k_in, std::uint32_t k_out, float clip) {
  constexpr std::uint32_t kStride = Fast ? 17U : 18U;
  __shared__ float sums[256];
  const std::uint32_t row = blockIdx.x, tid = threadIdx.x, steps = k_out / 16U;
  const std::uint8_t* src = w + static_cast<std::size_t>(row) * ((k_in / 32U) * kStride);
  auto* dst = reinterpret_cast<std::uint64_t*>(out + static_cast<std::size_t>(row) * (k_out / 2U));
  float sum = 0.F;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t entry = order[s * 16U + j];
      if (entry <= kInt4ColumnMask) {
        const float v = Int4Fp4Value<Fast>(src, entry);
        sum += v * v;
      }
    }
  }
  const float first = fmaxf(sqrtf(Int4Reduce(sums, tid, sum) / static_cast<float>(k_in)) * clip / 7.F, 1e-12F);
  float input_energy = 0.F;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t p = s * 16U + j;
      if (order[p] <= kInt4ColumnMask)
        input_energy += 1.F / (inverse[p] * inverse[p]);
    }
  }
  const float rounding = kInt4RowClipShare / 12.F * Int4Reduce(sums, tid, input_energy);
  float step = first;
  for (std::uint32_t c = 0; c < kInt4RowStepTries; ++c) {
    step = first * Int4RowStepTry(c);
    float clipped = 0.F;
    for (std::uint32_t s = tid; s < steps; s += 256U) {
      for (std::uint32_t j = 0; j < 16U; ++j) {
        const std::uint32_t p = s * 16U + j, entry = order[p];
        if (entry <= kInt4ColumnMask) {
          const float d = fabsf(Int4Fp4Value<Fast>(src, entry)) - 7.F * step;
          if (d > 0.5F * step)
            clipped += d * d / (inverse[p] * inverse[p]);
        }
      }
    }
    if (Int4Reduce(sums, tid, clipped) <= rounding * step * step)
      break;
  }
  if (tid == 0U)
    row_scale[row] = step;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    std::uint64_t packed = 0U;
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t entry = order[s * 16U + j];
      if (entry == kInt4NoColumn)
        continue;
      const float v = Int4Fp4Value<Fast>(src, entry & kInt4ColumnMask);
      if ((entry & kInt4FinePass) != 0U) {
        const float coarse = fminf(fmaxf(floorf(v / step + 0.5F), -7.F), 7.F);
        packed |= Int4Nibble(v - coarse * step, step / 16.F) << (4U * j);
      } else {
        packed |= Int4Nibble(v, step) << (4U * j);
      }
    }
    dst[s] = packed;
  }
}

// One token per block, its row staged in LDS with 16-byte loads so both passes gather from
// LDS, and the plan's order and steps read 64 bytes at a time. A thread sums and packs the
// same values in the same order as the global form below, so every bit matches it.
__global__ void Int4PackHalfLds(const __half* __restrict__ x, std::uint8_t* __restrict__ out,
                                float* __restrict__ token_scale, const std::uint32_t* __restrict__ order,
                                const float* __restrict__ inverse, float base, std::uint32_t k_in,
                                std::uint32_t k_out, float clip) {
  __shared__ float sums[256];
  extern __shared__ __align__(16) __half row[];
  const std::uint32_t t = blockIdx.x, tid = threadIdx.x, steps = k_out / 16U;
  const __half* src = x + static_cast<std::size_t>(t) * k_in;
  auto* dst = reinterpret_cast<std::uint64_t*>(out + static_cast<std::size_t>(t) * (k_out / 2U));
  if ((k_in & 7U) == 0U) {
    for (std::uint32_t v = tid; v < k_in / 8U; v += 256U)
      reinterpret_cast<uint4*>(row)[v] = reinterpret_cast<const uint4*>(src)[v];
  } else {
    for (std::uint32_t c = tid; c < k_in; c += 256U)
      row[c] = src[c];
  }
  Int4LdsBarrier();
  const auto load_plan = [&](std::uint32_t s, std::uint32_t (&ord)[16], float (&inv)[16]) {
    const uint4* o = reinterpret_cast<const uint4*>(order + static_cast<std::size_t>(s) * 16U);
    const float4* f = reinterpret_cast<const float4*>(inverse + static_cast<std::size_t>(s) * 16U);
#pragma unroll
    for (std::uint32_t q = 0; q < 4U; ++q) {
      const uint4 ov = o[q];
      const float4 fv = f[q];
      ord[q * 4U + 0U] = ov.x;
      ord[q * 4U + 1U] = ov.y;
      ord[q * 4U + 2U] = ov.z;
      ord[q * 4U + 3U] = ov.w;
      inv[q * 4U + 0U] = fv.x;
      inv[q * 4U + 1U] = fv.y;
      inv[q * 4U + 2U] = fv.z;
      inv[q * 4U + 3U] = fv.w;
    }
  };
  float sum = 0.F;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    std::uint32_t ord[16];
    float inv[16];
    load_plan(s, ord, inv);
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t entry = ord[j];
      if (entry <= kInt4ColumnMask) {
        const float v = __half2float(row[entry]) * inv[j];
        sum += v * v;
      }
    }
  }
  const float step = fmaxf(sqrtf(Int4Reduce(sums, tid, sum) / static_cast<float>(k_in)) * clip / 7.F, 1e-12F);
  if (tid == 0U)
    token_scale[t] = step * base;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    std::uint32_t ord[16];
    float inv[16];
    load_plan(s, ord, inv);
    std::uint64_t packed = 0U;
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t entry = ord[j];
      if (entry == kInt4NoColumn)
        continue;
      const float v = __half2float(row[entry & kInt4ColumnMask]) * inv[j];
      if ((entry & kInt4FineInput) != 0U) {
        const float coarse = fminf(fmaxf(floorf(v / step + 0.5F), -7.F), 7.F);
        packed |= Int4Nibble(v - coarse * step, step / 16.F) << (4U * j);
      } else {
        packed |= Int4Nibble(v, step) << (4U * j);
      }
    }
    dst[s] = packed;
  }
}

__global__ void Int4PackHalf(const __half* __restrict__ x, std::uint8_t* __restrict__ out,
                             float* __restrict__ token_scale, const std::uint32_t* __restrict__ order,
                             const float* __restrict__ inverse, float base, std::uint32_t k_in, std::uint32_t k_out,
                             float clip) {
  __shared__ float sums[256];
  const std::uint32_t t = blockIdx.x, tid = threadIdx.x, steps = k_out / 16U;
  const __half* src = x + static_cast<std::size_t>(t) * k_in;
  auto* dst = reinterpret_cast<std::uint64_t*>(out + static_cast<std::size_t>(t) * (k_out / 2U));
  float sum = 0.F;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t p = s * 16U + j, entry = order[p];
      if (entry <= kInt4ColumnMask) {
        const float v = __half2float(src[entry]) * inverse[p];
        sum += v * v;
      }
    }
  }
  const float step = fmaxf(sqrtf(Int4Reduce(sums, tid, sum) / static_cast<float>(k_in)) * clip / 7.F, 1e-12F);
  if (tid == 0U)
    token_scale[t] = step * base;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    std::uint64_t packed = 0U;
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t p = s * 16U + j, entry = order[p];
      if (entry == kInt4NoColumn)
        continue;
      const float v = __half2float(src[entry & kInt4ColumnMask]) * inverse[p];
      if ((entry & kInt4FineInput) != 0U) {
        const float coarse = fminf(fmaxf(floorf(v / step + 0.5F), -7.F), 7.F);
        packed |= Int4Nibble(v - coarse * step, step / 16.F) << (4U * j);
      } else {
        packed |= Int4Nibble(v, step) << (4U * j);
      }
    }
    dst[s] = packed;
  }
}

// Widest row the LDS form stages (48 KB of half floats); wider rows keep the global form.
constexpr std::uint32_t kInt4PackLdsColumns = 24576;

// Rotates one staged block through a float LDS buffer: normalized Sylvester FWHT, the same
// butterfly order as detail::FwhtBlock. One half rounding on write-back.
__device__ __forceinline__ void Int4RotateStaged(__half* row, float* blk, std::uint32_t tid, std::uint32_t k_in,
                                                 std::uint32_t block) {
  const float scale = block == 256U ? (1.F / 16.F) : (1.F / 11.3137085F);
  for (std::uint32_t base = 0; base < k_in; base += block) {
    if (tid < block)
      blk[tid] = __half2float(row[base + tid]);
    Int4LdsBarrier();
    for (std::uint32_t len = 1; len < block; len *= 2U) {
      if (tid < block && (tid & len) == 0U) {
        const float u = blk[tid], v = blk[tid + len];
        blk[tid] = u + v;
        blk[tid + len] = u - v;
      }
      Int4LdsBarrier();
    }
    if (tid < block)
      row[base + tid] = __float2half_rn(blk[tid] * scale);
  }
  Int4LdsBarrier();
}

// Int4PackHalfLds with the staged row smoothed (when smooth is set) and rotated first; the
// sum and pack loops are unchanged.
__global__ void Int4PackHalfLdsRot(const __half* __restrict__ x, std::uint8_t* __restrict__ out,
                                   float* __restrict__ token_scale, const std::uint32_t* __restrict__ order,
                                   const float* __restrict__ inverse, float base, std::uint32_t k_in,
                                   std::uint32_t k_out, float clip, std::uint32_t block,
                                   const float* __restrict__ smooth) {
  __shared__ float sums[256];
  __shared__ float blk[256];
  extern __shared__ __align__(16) __half row[];
  const std::uint32_t t = blockIdx.x, tid = threadIdx.x, steps = k_out / 16U;
  const __half* src = x + static_cast<std::size_t>(t) * k_in;
  auto* dst = reinterpret_cast<std::uint64_t*>(out + static_cast<std::size_t>(t) * (k_out / 2U));
  if ((k_in & 7U) == 0U) {
    for (std::uint32_t v = tid; v < k_in / 8U; v += 256U)
      reinterpret_cast<uint4*>(row)[v] = reinterpret_cast<const uint4*>(src)[v];
  } else {
    for (std::uint32_t c = tid; c < k_in; c += 256U)
      row[c] = src[c];
  }
  Int4LdsBarrier();
  if (smooth != nullptr) {
    for (std::uint32_t c = tid; c < k_in; c += 256U)
      row[c] = __float2half_rn(__half2float(row[c]) / smooth[c]);
    Int4LdsBarrier();
  }
  Int4RotateStaged(row, blk, tid, k_in, block);
  const auto load_plan = [&](std::uint32_t s, std::uint32_t (&ord)[16], float (&inv)[16]) {
    const uint4* o = reinterpret_cast<const uint4*>(order + static_cast<std::size_t>(s) * 16U);
    const float4* f = reinterpret_cast<const float4*>(inverse + static_cast<std::size_t>(s) * 16U);
#pragma unroll
    for (std::uint32_t q = 0; q < 4U; ++q) {
      const uint4 ov = o[q];
      const float4 fv = f[q];
      ord[q * 4U + 0U] = ov.x;
      ord[q * 4U + 1U] = ov.y;
      ord[q * 4U + 2U] = ov.z;
      ord[q * 4U + 3U] = ov.w;
      inv[q * 4U + 0U] = fv.x;
      inv[q * 4U + 1U] = fv.y;
      inv[q * 4U + 2U] = fv.z;
      inv[q * 4U + 3U] = fv.w;
    }
  };
  float sum = 0.F;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    std::uint32_t ord[16];
    float inv[16];
    load_plan(s, ord, inv);
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t entry = ord[j];
      if (entry <= kInt4ColumnMask) {
        const float v = __half2float(row[entry]) * inv[j];
        sum += v * v;
      }
    }
  }
  const float step = fmaxf(sqrtf(Int4Reduce(sums, tid, sum) / static_cast<float>(k_in)) * clip / 7.F, 1e-12F);
  if (tid == 0U)
    token_scale[t] = step * base;
  for (std::uint32_t s = tid; s < steps; s += 256U) {
    std::uint32_t ord[16];
    float inv[16];
    load_plan(s, ord, inv);
    std::uint64_t packed = 0U;
    for (std::uint32_t j = 0; j < 16U; ++j) {
      const std::uint32_t entry = ord[j];
      if (entry == kInt4NoColumn)
        continue;
      const float v = __half2float(row[entry & kInt4ColumnMask]) * inv[j];
      if ((entry & kInt4FineInput) != 0U) {
        const float coarse = fminf(fmaxf(floorf(v / step + 0.5F), -7.F), 7.F);
        packed |= Int4Nibble(v - coarse * step, step / 16.F) << (4U * j);
      } else {
        packed |= Int4Nibble(v, step) << (4U * j);
      }
    }
    dst[s] = packed;
  }
}

// One token block per workgroup, rotated in place in global memory. Only the fallback for
// rows wider than the LDS form stages.
__global__ void Int4RotateHalfInPlace(__half* __restrict__ x, std::uint32_t k_in, std::uint32_t block,
                                      const float* __restrict__ smooth) {
  __shared__ float blk[256];
  const std::uint32_t tid = threadIdx.x, blocks = k_in / block;
  __half* row = x + (static_cast<std::size_t>(blockIdx.x / blocks) * k_in) +
                static_cast<std::size_t>(blockIdx.x % blocks) * block;
  const float scale = block == 256U ? (1.F / 16.F) : (1.F / 11.3137085F);
  if (tid < block)
    blk[tid] = __half2float(row[tid]) / (smooth != nullptr ? smooth[(blockIdx.x % blocks) * block + tid] : 1.F);
  Int4LdsBarrier();
  for (std::uint32_t len = 1; len < block; len *= 2U) {
    if (tid < block && (tid & len) == 0U) {
      const float u = blk[tid], v = blk[tid + len];
      blk[tid] = u + v;
      blk[tid + len] = u - v;
    }
    Int4LdsBarrier();
  }
  if (tid < block)
    row[tid] = __float2half_rn(blk[tid] * scale);
}

using Int4V2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using Int4V8 = __attribute__((__vector_size__(8 * sizeof(int)))) int;

enum class Int4Mode { kPair, kStore, kStoreResidual };

// kPair: even 16-row fragments are gate and odd ones up, for the same logical rows, with
// SwiGLU applied and half floats written. kStore: one matrix, floats written.
// kStoreResidual: like kStore, the product added onto ru and the sum written.
// Row tiles run in groups so one token tile serves several rows before it leaves the cache.
template <Int4Mode Mode, int WM, int WN, int BK>
__launch_bounds__(WM* WN * 32) __global__ void Int4GemmKernel(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu, const std::uint8_t* __restrict__ x,
    void* __restrict__ out, const float* __restrict__ rg, const float* __restrict__ ru, const float* __restrict__ ts,
    Int4Shifts shifts, int batch, int m, int k) {
  constexpr bool kPair = Mode == Int4Mode::kPair;
  constexpr bool kResidual = Mode == Int4Mode::kStoreResidual;
  constexpr int BM = 256, BN = 256;
  constexpr int kThreads = WM * WN * 32;
  constexpr int RS = BM / 16, TS = BN / 16, WRS = RS / WM, WTS = TS / WN;
  constexpr int PFA = (BM * BK + kThreads - 1) / kThreads, PFB = (BN * BK + kThreads - 1) / kThreads;
  static_assert(!kPair || WRS % 2 == 0);
  __shared__ __attribute__((aligned(16))) std::uint64_t s_a[BK][RS][16];
  __shared__ __attribute__((aligned(16))) std::uint64_t s_b[BK][TS][16];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, sl = lane & 15, wr = wave / WN, wt = wave % WN;
  constexpr unsigned kGroup = 8U;
  const unsigned first = (blockIdx.y / kGroup) * kGroup, within = (blockIdx.y - first) * gridDim.x + blockIdx.x;
  const unsigned rows_in_group = min(kGroup, gridDim.y - first);
  const int r_block = (first + within % rows_in_group) * (kPair ? BM / 2 : BM), t_block = (within / rows_in_group) * BN;
  const std::size_t bytes = k / 2;
  const int ksteps = k / 16;
  Int4V8 acc[WRS][WTS] = {};
  const std::uint8_t* wr_p[PFA];
  std::uint64_t ra[PFA], rb[PFB];
#pragma unroll
  for (int p = 0; p < PFA; ++p) {
    const int physical = (p * kThreads + tid) / BK;
    if constexpr (kPair) {
      const int r = r_block + (physical / 32) * 16 + physical % 16;
      wr_p[p] = (physical % 32 >= 16 ? wu : wg) + static_cast<std::size_t>(r < m ? r : m - 1) * bytes;
    } else {
      const int r = r_block + physical;
      wr_p[p] = wg + static_cast<std::size_t>(r < m ? r : m - 1) * bytes;
    }
  }
  const std::uint8_t* xr_p[PFB];
#pragma unroll
  for (int p = 0; p < PFB; ++p) {
    const int t = t_block + (p * kThreads + tid) / BK;
    xr_p[p] = x + static_cast<std::size_t>(t < batch ? t : batch - 1) * bytes;
  }
  const auto fetch = [&](int ks0) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int ks = (p * kThreads + tid) % BK;
      ra[p] = *reinterpret_cast<const std::uint64_t*>(wr_p[p] + static_cast<std::size_t>(ks0 + ks) * 8U);
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int ks = (p * kThreads + tid) % BK;
      rb[p] = *reinterpret_cast<const std::uint64_t*>(xr_p[p] + static_cast<std::size_t>(ks0 + ks) * 8U);
    }
  };
  fetch(0);
  const bool live = t_block + wt * WTS * 16 < batch;
  int next_shift = 0;
  for (int ks0 = 0; ks0 < ksteps; ks0 += BK) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BM * BK)
        s_a[ks][row / 16][row % 16] = ra[p];
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BN * BK)
        s_b[ks][row / 16][row % 16] = rb[p];
    }
    Int4LdsBarrier();
    if (ks0 + BK < ksteps)
      fetch(ks0 + BK);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int ks = 0; ks < BK && live; ++ks) {
      if (next_shift < shifts.count && ks0 + ks == shifts.at[next_shift]) {
        const int bits = shifts.bits[next_shift++];
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
#pragma unroll
          for (int j = 0; j < WTS; ++j)
            acc[i][j] <<= bits;
        }
      }
      Int4V2 a[WRS];
#pragma unroll
      for (int i = 0; i < WRS; ++i)
        a[i] = *reinterpret_cast<const Int4V2*>(&s_a[ks][wr * WRS + i][sl]);
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const Int4V2 b = *reinterpret_cast<const Int4V2*>(&s_b[ks][wt * WTS + j][sl]);
#pragma unroll
        for (int i = 0; i < WRS; ++i)
          acc[i][j] = SR_WMMA_I4(true, b, true, a[i], acc[i][j], false);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    Int4LdsBarrier();
  }
  const int hi = lane / 16;
#pragma unroll
  for (int i = 0; i < WRS; i += (kPair ? 2 : 1)) {
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int row = r_block + (kPair ? wr * (WRS / 2) + i / 2 : wr * WRS + i) * 16 + sl;
      const int t0 = t_block + (wt * WTS + j) * 16;
      if (row >= m)
        continue;
      const float sg = rg[row];
      const float su = kPair ? ru[row] : 0.F;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int token = t0 + 2 * l + hi;
        if (token >= batch)
          continue;
        const std::size_t index = static_cast<std::size_t>(token) * m + row;
        const float t_scale = ts[token];
        const float g = static_cast<float>(acc[i][j][l]) * sg * t_scale;
        if constexpr (kPair) {
          const float u = static_cast<float>(acc[i + 1][j][l]) * su * t_scale;
          const float sig = 1.0F / (1.0F + expf(-g));
          static_cast<__half*>(out)[index] = Int4RoundActivation(__fmul_rn(g * sig, u));
        } else if constexpr (kResidual) {
          // One plain fp32 add on the rounded product, so the bits match the
          // separate add kernel that used to run after the store. __fadd_rn is
          // a plain + on this toolchain and the compiler contracts a product
          // into an adjacent add, so the empty asm with the product as an
          // in-out VGPR pins it first. y may alias the residual (ru): each
          // element is read then written by the same thread.
          float gp = g;
          asm volatile("" : "+v"(gp));
          static_cast<float*>(out)[index] = gp + ru[index];
        } else {
          static_cast<float*>(out)[index] = g;
        }
      }
    }
  }
}
// kPair: even 16-row fragments are gate and odd ones up, for the same logical rows, with
// SwiGLU applied and half floats written. kStore: one matrix, floats written.
// kStoreResidual: like kStore, the product added onto ru and the sum written.
// Row tiles run in groups so one token tile serves several rows before it leaves the cache.
// kDouble keeps two LDS stages: the next stage is stored while this one is read, so one
// barrier per stage remains. The sums run in the same order either way, so the bits match.
template <Int4Mode Mode, int WM, int WN, int BK, bool kDouble>
__launch_bounds__(WM* WN * 32) __global__ void Int4GemmKernel(
    const std::uint8_t* __restrict__ wg, const std::uint8_t* __restrict__ wu, const std::uint8_t* __restrict__ x,
    void* __restrict__ out, const float* __restrict__ rg, const float* __restrict__ ru, const float* __restrict__ ts,
    Int4Shifts shifts, int batch, int m, int k) {
  constexpr bool kPair = Mode == Int4Mode::kPair;
  constexpr bool kResidual = Mode == Int4Mode::kStoreResidual;
  constexpr int BM = 256, BN = 256;
  constexpr int kThreads = WM * WN * 32;
  constexpr int RS = BM / 16, TS = BN / 16, WRS = RS / WM, WTS = TS / WN;
  constexpr int PFA = (BM * BK + kThreads - 1) / kThreads, PFB = (BN * BK + kThreads - 1) / kThreads;
  static_assert(!kPair || WRS % 2 == 0);
  constexpr int kStages = kDouble ? 2 : 1;
  __shared__ __attribute__((aligned(16))) std::uint64_t s_a[kStages][BK][RS][16];
  __shared__ __attribute__((aligned(16))) std::uint64_t s_b[kStages][BK][TS][16];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, sl = lane & 15, wr = wave / WN, wt = wave % WN;
  constexpr unsigned kGroup = 8U;
  const unsigned first = (blockIdx.y / kGroup) * kGroup, within = (blockIdx.y - first) * gridDim.x + blockIdx.x;
  const unsigned rows_in_group = min(kGroup, gridDim.y - first);
  const int r_block = (first + within % rows_in_group) * (kPair ? BM / 2 : BM), t_block = (within / rows_in_group) * BN;
  const std::size_t bytes = k / 2;
  const int ksteps = k / 16;
  Int4V8 acc[WRS][WTS] = {};
  const std::uint8_t* wr_p[PFA];
  std::uint64_t ra[PFA], rb[PFB];
#pragma unroll
  for (int p = 0; p < PFA; ++p) {
    const int physical = (p * kThreads + tid) / BK;
    if constexpr (kPair) {
      const int r = r_block + (physical / 32) * 16 + physical % 16;
      wr_p[p] = (physical % 32 >= 16 ? wu : wg) + static_cast<std::size_t>(r < m ? r : m - 1) * bytes;
    } else {
      const int r = r_block + physical;
      wr_p[p] = wg + static_cast<std::size_t>(r < m ? r : m - 1) * bytes;
    }
  }
  const std::uint8_t* xr_p[PFB];
#pragma unroll
  for (int p = 0; p < PFB; ++p) {
    const int t = t_block + (p * kThreads + tid) / BK;
    xr_p[p] = x + static_cast<std::size_t>(t < batch ? t : batch - 1) * bytes;
  }
  const auto fetch = [&](int ks0) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int ks = (p * kThreads + tid) % BK;
      ra[p] = *reinterpret_cast<const std::uint64_t*>(wr_p[p] + static_cast<std::size_t>(ks0 + ks) * 8U);
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int ks = (p * kThreads + tid) % BK;
      rb[p] = *reinterpret_cast<const std::uint64_t*>(xr_p[p] + static_cast<std::size_t>(ks0 + ks) * 8U);
    }
  };
  const auto store = [&](int stage) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BM * BK)
        s_a[stage][ks][row / 16][row % 16] = ra[p];
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BN * BK)
        s_b[stage][ks][row / 16][row % 16] = rb[p];
    }
  };
  fetch(0);
  const bool live = t_block + wt * WTS * 16 < batch;
  int next_shift = 0;
  int stage = 0;
  if constexpr (kDouble) {
    store(0);
    Int4LdsBarrier();
    if (BK < ksteps)
      fetch(BK);
  }
  for (int ks0 = 0; ks0 < ksteps; ks0 += BK) {
    if constexpr (kDouble) {
      // The other stage was last read before the previous barrier.
      if (ks0 + BK < ksteps) {
        store(stage ^ 1);
        if (ks0 + 2 * BK < ksteps)
          fetch(ks0 + 2 * BK);
      }
    } else {
      store(0);
      Int4LdsBarrier();
      if (ks0 + BK < ksteps)
        fetch(ks0 + BK);
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int ks = 0; ks < BK && live; ++ks) {
      if (next_shift < shifts.count && ks0 + ks == shifts.at[next_shift]) {
        const int bits = shifts.bits[next_shift++];
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
#pragma unroll
          for (int j = 0; j < WTS; ++j)
            acc[i][j] <<= bits;
        }
      }
      Int4V2 a[WRS];
#pragma unroll
      for (int i = 0; i < WRS; ++i)
        a[i] = *reinterpret_cast<const Int4V2*>(&s_a[stage][ks][wr * WRS + i][sl]);
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const Int4V2 b = *reinterpret_cast<const Int4V2*>(&s_b[stage][ks][wt * WTS + j][sl]);
#pragma unroll
        for (int i = 0; i < WRS; ++i)
          acc[i][j] = SR_WMMA_I4(true, b, true, a[i], acc[i][j], false);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    Int4LdsBarrier();
    if constexpr (kDouble)
      stage ^= 1;
  }
  const int hi = lane / 16;
#pragma unroll
  for (int i = 0; i < WRS; i += (kPair ? 2 : 1)) {
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int row = r_block + (kPair ? wr * (WRS / 2) + i / 2 : wr * WRS + i) * 16 + sl;
      const int t0 = t_block + (wt * WTS + j) * 16;
      if (row >= m)
        continue;
      const float sg = rg[row];
      const float su = kPair ? ru[row] : 0.F;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const int token = t0 + 2 * l + hi;
        if (token >= batch)
          continue;
        const std::size_t index = static_cast<std::size_t>(token) * m + row;
        const float t_scale = ts[token];
        const float g = static_cast<float>(acc[i][j][l]) * sg * t_scale;
        if constexpr (kPair) {
          const float u = static_cast<float>(acc[i + 1][j][l]) * su * t_scale;
          const float sig = 1.0F / (1.0F + expf(-g));
          static_cast<__half*>(out)[index] = Int4RoundActivation(__fmul_rn(g * sig, u));
        } else if constexpr (kResidual) {
          // One plain fp32 add on the rounded product, so the bits match the
          // separate add kernel that used to run after the store. __fadd_rn is
          // a plain + on this toolchain and the compiler contracts a product
          // into an adjacent add, so the empty asm with the product as an
          // in-out VGPR pins it first. y may alias the residual (ru): each
          // element is read then written by the same thread.
          float gp = g;
          asm volatile("" : "+v"(gp));
          static_cast<float*>(out)[index] = gp + ru[index];
        } else {
          static_cast<float*>(out)[index] = g;
        }
      }
    }
  }
}

// SUPERROC_INT4_FORM picks the GEMM form per launch: 0 = 32 waves, one LDS stage (the first form);
// 1 = 32 waves, two stages; 2 = 16 waves of 4x4 tiles, one stage; 3 = 16 waves, two stages, the
// fastest measured (2048-token 27B GEMMs 3-5 % faster than 0). Every form gives the same bits.
int Int4GemmForm() {
  static const int form = [] {
    const char* e = std::getenv("SUPERROC_INT4_FORM");
    int value = detail::kInt4GemmFormDefault;
    if (const char* wrong = detail::ParseInt4Form(e, &value)) {
      throw std::runtime_error(std::string("SUPERROC_INT4_FORM") + " " + wrong +
                               ": '" + (e != nullptr ? e : "") + "'");
    }
    if (value != detail::kInt4GemmFormDefault) {
      std::fprintf(stderr, "SUPERROC_INT4_FORM=%d\n", value);
    }
    return value;
  }();
  return form;
}
template <Int4Mode Mode, int WM, int WN, bool kDouble>
void LaunchInt4GemmForm(dim3 grid, const std::uint8_t* wg, const std::uint8_t* wu, const std::uint8_t* x, void* out,
                        const float* rg, const float* ru, const float* ts, const Int4Shifts& shifts, std::size_t batch,
                        std::size_t m, std::size_t k_out, hipStream_t stream) {
  Int4GemmKernel<Mode, WM, WN, kInt4BlockSteps, kDouble><<<grid, WM * WN * 32, 0, stream>>>(
      wg, wu, x, out, rg, ru, ts, shifts, static_cast<int>(batch), static_cast<int>(m), static_cast<int>(k_out));
}
template <Int4Mode Mode>
void LaunchInt4GemmAnyForm(dim3 grid, const std::uint8_t* wg, const std::uint8_t* wu, const std::uint8_t* x, void* out,
                           const float* rg, const float* ru, const float* ts, const Int4Shifts& shifts,
                           std::size_t batch, std::size_t m, std::size_t k_out, hipStream_t stream) {
  switch (Int4GemmForm()) {
    case 1:
      LaunchInt4GemmForm<Mode, 8, 4, true>(grid, wg, wu, x, out, rg, ru, ts, shifts, batch, m, k_out, stream);
      break;
    case 2:
      LaunchInt4GemmForm<Mode, 4, 4, false>(grid, wg, wu, x, out, rg, ru, ts, shifts, batch, m, k_out, stream);
      break;
    case 3:
      LaunchInt4GemmForm<Mode, 4, 4, true>(grid, wg, wu, x, out, rg, ru, ts, shifts, batch, m, k_out, stream);
      break;
    default:
      LaunchInt4GemmForm<Mode, 8, 4, false>(grid, wg, wu, x, out, rg, ru, ts, shifts, batch, m, k_out, stream);
      break;
  }
}
bool Int4PackLdsOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INT4_PACK_LDS");
    int value = 0;
    if (const char* wrong = detail::ParseInt4PackLds(e, &value)) {
      throw std::runtime_error(std::string("SUPERROC_INT4_PACK_LDS") + " " + wrong +
                               ": '" + (e != nullptr ? e : "") + "'");
    }
    if (value == 1) {
      std::fprintf(stderr, "SUPERROC_INT4_PACK_LDS=1\n");
    }
    return value == 1;
  }();
  return on;
}
}  // namespace

void LaunchInt4EncodeFp4(superroc::core::GgmlType type, const void* w, std::uint8_t* out, float* row_scale,
                         const std::uint32_t* order, const float* inverse, std::size_t m, std::size_t k_in,
                         std::size_t k_out, float clip, hipStream_t stream) {
  const auto* src = static_cast<const std::uint8_t*>(w);
  if (type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST)
    Int4EncodeFp4<true><<<m, 256, 0, stream>>>(src, out, row_scale, order, inverse, static_cast<std::uint32_t>(k_in),
                                                static_cast<std::uint32_t>(k_out), clip);
  else
    Int4EncodeFp4<false><<<m, 256, 0, stream>>>(src, out, row_scale, order, inverse, static_cast<std::uint32_t>(k_in),
                                                 static_cast<std::uint32_t>(k_out), clip);
  SUPERROC_CHECK_LAUNCH("Int4EncodeFp4");
}
void LaunchInt4PackHalf(const void* x, std::uint8_t* out, float* token_scale, const std::uint32_t* order,
                        const float* inverse, float base, std::size_t batch, std::size_t k_in, std::size_t k_out,
                        float clip, hipStream_t stream) {
  if (Int4PackLdsOn() && k_in <= kInt4PackLdsColumns) {
    Int4PackHalfLds<<<batch, 256, k_in * sizeof(__half), stream>>>(
        static_cast<const __half*>(x), out, token_scale, order, inverse, base, static_cast<std::uint32_t>(k_in),
        static_cast<std::uint32_t>(k_out), clip);
    SUPERROC_CHECK_LAUNCH("Int4PackHalfLds");
    return;
  }
  Int4PackHalf<<<batch, 256, 0, stream>>>(static_cast<const __half*>(x), out, token_scale, order, inverse, base,
                                          static_cast<std::uint32_t>(k_in), static_cast<std::uint32_t>(k_out), clip);
  SUPERROC_CHECK_LAUNCH("Int4PackHalf");
}
void LaunchInt4PackHalfRot(void* x, std::uint8_t* out, float* token_scale, const std::uint32_t* order,
                           const float* inverse, float base, std::size_t batch, std::size_t k_in, std::size_t k_out,
                           float clip, std::size_t block, const float* smooth, hipStream_t stream) {
  // The caller checks block is 128 or 256 and divides k_in.
  // Unset keeps this width test: rows at most kInt4PackLdsColumns already
  // stage in local memory through Int4PackHalfLdsRot.
  (void)Int4PackLdsOn();
  if (k_in <= kInt4PackLdsColumns) {
    Int4PackHalfLdsRot<<<batch, 256, k_in * sizeof(__half), stream>>>(
        static_cast<const __half*>(x), out, token_scale, order, inverse, base, static_cast<std::uint32_t>(k_in),
        static_cast<std::uint32_t>(k_out), clip, static_cast<std::uint32_t>(block), smooth);
    SUPERROC_CHECK_LAUNCH("Int4PackHalfLdsRot");
    return;
  }
  Int4RotateHalfInPlace<<<batch * (k_in / block), 256, 0, stream>>>(static_cast<__half*>(x),
                                                                     static_cast<std::uint32_t>(k_in),
                                                                     static_cast<std::uint32_t>(block), smooth);
  SUPERROC_CHECK_LAUNCH("Int4RotateHalfInPlace");
  Int4PackHalf<<<batch, 256, 0, stream>>>(static_cast<const __half*>(x), out, token_scale, order, inverse, base,
                                          static_cast<std::uint32_t>(k_in), static_cast<std::uint32_t>(k_out), clip);
  SUPERROC_CHECK_LAUNCH("Int4PackHalf");
}
void LaunchInt4GemmPair(const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* x,
                        const float* gate_scale, const float* up_scale, const float* token_scale,
                        const Int4Shifts& shifts, void* y, std::size_t batch, std::size_t m, std::size_t k_out,
                        hipStream_t stream, std::size_t columns) {
  // A whole number of 128-column tiles, so no value past them is written.
  const std::size_t tiles = ((columns != 0 ? columns : m) + 127) / 128;
  if (Int4GemmForm() != detail::kInt4GemmFormDefault) {
    LaunchInt4GemmAnyForm<Int4Mode::kPair>(dim3((batch + 255) / 256, tiles), gate, up, x, y, gate_scale,
                                            up_scale, token_scale, shifts, batch, m, k_out, stream);
    SUPERROC_CHECK_LAUNCH("Int4GemmPair");
    return;
  }
  Int4GemmKernel<Int4Mode::kPair, 8, 4, kInt4BlockSteps><<<dim3((batch + 255) / 256, tiles), 1024, 0, stream>>>(
      gate, up, x, y, gate_scale, up_scale, token_scale, shifts, static_cast<int>(batch), static_cast<int>(m),
      static_cast<int>(k_out));
  SUPERROC_CHECK_LAUNCH("Int4GemmPair");
}
void LaunchInt4GemmStore(const std::uint8_t* w, const std::uint8_t* x, const float* row_scale, const float* token_scale,
                         const Int4Shifts& shifts, float* y, std::size_t batch, std::size_t m, std::size_t k_out,
                         hipStream_t stream) {
  if (Int4GemmForm() != detail::kInt4GemmFormDefault) {
    LaunchInt4GemmAnyForm<Int4Mode::kStore>(dim3((batch + 255) / 256, (m + 255) / 256), w, w, x, y, row_scale,
                                             row_scale, token_scale, shifts, batch, m, k_out, stream);
    SUPERROC_CHECK_LAUNCH("Int4GemmStore");
    return;
  }
  Int4GemmKernel<Int4Mode::kStore, 8, 4, kInt4BlockSteps><<<dim3((batch + 255) / 256, (m + 255) / 256), 1024, 0, stream>>>(
      w, w, x, y, row_scale, row_scale, token_scale, shifts, static_cast<int>(batch), static_cast<int>(m),
      static_cast<int>(k_out));
  SUPERROC_CHECK_LAUNCH("Int4GemmStore");
}
// The down route's store with the residual add folded into its epilogue: one
// plain fp32 add on the rounded product, so the bits match the separate add
// kernel it replaces. y may alias residual (each element is read then
// written by the same thread).
void LaunchInt4GemmStoreResidual(const std::uint8_t* w, const std::uint8_t* x, const float* row_scale,
                                 const float* token_scale, const Int4Shifts& shifts, const float* residual, float* y,
                                 std::size_t batch, std::size_t m, std::size_t k_out, hipStream_t stream) {
  if (Int4GemmForm() != detail::kInt4GemmFormDefault) {
    LaunchInt4GemmAnyForm<Int4Mode::kStoreResidual>(dim3((batch + 255) / 256, (m + 255) / 256), w, w, x, y,
                                                    row_scale, residual, token_scale, shifts, batch, m, k_out,
                                                    stream);
    SUPERROC_CHECK_LAUNCH("Int4GemmStoreResidual");
    return;
  }
  Int4GemmKernel<Int4Mode::kStoreResidual, 8, 4, kInt4BlockSteps><<<dim3((batch + 255) / 256, (m + 255) / 256), 1024, 0, stream>>>(
      w, w, x, y, row_scale, residual, token_scale, shifts, static_cast<int>(batch), static_cast<int>(m),
      static_cast<int>(k_out));
  SUPERROC_CHECK_LAUNCH("Int4GemmStoreResidual");
}
}  // namespace superroc::hip
#endif
