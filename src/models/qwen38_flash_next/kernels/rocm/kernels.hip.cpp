#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <hipcub/block/block_radix_sort.hpp>
#include <stdexcept>
#include <type_traits>

#include "src/core/amd/wmma.hpp"
#include "src/core/canonical.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/grid_tile.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/attention_rows.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/expert_rotation.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/fp4_f16.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/hc267.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/lfn_launch.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/q4route74.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"

// These kernels exchange data between waves through LDS only. Global inputs are
// read-only and output stores follow the final exchange, so a barrier needs no
// global read cache invalidate, which would also drop the L0 lines of every
// other group on the compute unit.
__device__ __forceinline__ __attribute__((convergent)) void LfnLdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}
#define __syncthreads LfnLdsBarrier

// FLASHNEXT: count hipLaunchKernelGGL while LFN_DECODE_PROFILE arms the
// counter.
#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(kernelName, numBlocks, numThreads, memPerBlock, \
                           streamId, ...)                                  \
  do {                                                                     \
    ::superroc::models::qwen38_flash_next::rocm::LfnNoteLaunch();          \
    kernelName<<<(numBlocks), (numThreads), (memPerBlock), (streamId)>>>(  \
        __VA_ARGS__);                                                      \
  } while (0)

// HIP kernels follow the layouts and operator formulas in reference.cpp.

namespace superroc::models::qwen38_flash_next::rocm {
// The tiled projection already enforces the scalar convolution's product
// rounding and FMA order. Reuse its helper in the short-row fused path.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3);
namespace {

constexpr unsigned kThreads = 256;

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}
// exact SITU spelling of SituMergedKernel. The reference disassembly is
// the specification (bundle, SituMergedKernel: full Cody-Waite exp with
// v_exp/v_ldexp, full IEEE divides with v_div_scale/v_rcp/v_fma/v_fmac/
// v_div_fmas/v_div_fixup, tanh small-branch polynomial, tanh large branch
// with bare v_rcp, final two v_mul). #pragma float_control is IGNORED by this
// TU's compiler (build warning; kept because the step prescribes it).
// Exactness comes from __attribute__((optnone)) (precise div_scale lowering,
// no contraction/fusion of plain * and +) plus builtins in reference order:
//  - InkDivRef: the reference 11-op chain (div_scale, rcp, fma, fmac-as-fma,
//    div_scale, mul, fma, fmac-as-fma, fma, div_fmas, div_fixup). Flag mapping
//    verified by local builds: div_scalef(x,y,false) emits (y,y,x),
//    div_scalef(x,y,true) emits (x,y,x); the reference uses (den,den,num)
//    then (num,den,num), so both calls take (num,den) with false then true.
//  - InkExpRef: MUL log2e_hi, RNDNE (rintf), FMA hi residual, FMAMK lo,
//    CVT_I32, ADD, EXP2, LDEXP, then clamp (0 below LO, inf above HI).
//  - InkTanhRef: |x|<0.625 polynomial (x2, C4..C3 fmas, q=|x|*p,
//    t=fma(x2,q,|x|)) else 1-2*rcp(exp(2|x|)+1) (bare rcp like the reference),
//    then copysign (the reference v_bfi). kC4 = 0xBBBAC73D is the s_mov source
//    of the first fmaak (the step lists the four immediate constants).
// 0xC2800000 (-64): in the step's exp clamp set, but grep of the three
// inlined exp sites in SituMergedKernel shows no C2800000 (only
// 42B17218/C2CE8ED0 and the negated pair 42CE8ED0/C2B17218 for the folded
// -g path); kept as a documented constant. Plain * and + stay v_mul/v_add/
// v_sub under optnone. The remap epilogue's asm barrier before __float2half_rn
// is untouched (call site).
#pragma float_control(precise, on, push)
__attribute__((optnone)) __device__ float InkDivRef(float num, float den) {
  bool ignored = false;
  float d = __builtin_amdgcn_div_scalef(num, den, false, &ignored);
  float r = __builtin_amdgcn_rcpf(d);
  float e0 = __ocml_fma_f32(-d, r, 1.0f);
  r = __ocml_fma_f32(e0, r, r);
  bool scc = false;
  float n = __builtin_amdgcn_div_scalef(num, den, true, &scc);
  float q = n * r;
  float e1 = __ocml_fma_f32(-d, q, n);
  q = __ocml_fma_f32(e1, r, q);
  float e2 = __ocml_fma_f32(-d, q, n);
  float f = __builtin_amdgcn_div_fmasf(e2, r, q, scc);
  return __builtin_amdgcn_div_fixupf(f, den, num);
}
__attribute__((optnone)) __device__ float InkExpRef(float x) {
  const float kLog2eHi = __builtin_bit_cast(float, 0x3FB8AA3Bu);
  const float kLog2eLo = __builtin_bit_cast(float, 0x32A5705Fu);
  const float kHi = __builtin_bit_cast(float, 0x42B17218u);
  const float kLo = __builtin_bit_cast(float, 0xC2CE8ED0u);
  const float kNeg64 = __builtin_bit_cast(float, 0xC2800000u);
  (void)kNeg64;  // documented only; absent from the inlined sites (see above)
  if (x < kLo)
    return 0.0f;
  if (x > kHi)
    return __builtin_bit_cast(float, 0x7F800000u);
  float t = kLog2eHi * x;
  float nf = rintf(t);
  float r1 = __ocml_fma_f32(kLog2eHi, x, -t);
  float r = __ocml_fma_f32(x, kLog2eLo, r1);
  int e = static_cast<int>(nf);
  float d = t - nf;
  float f = d + r;
  float y = __builtin_amdgcn_exp2f(f);
  return __builtin_amdgcn_ldexpf(y, e);
}
__attribute__((optnone)) __device__ float InkTanhRef(float x) {
  const float kC0 = __builtin_bit_cast(float, 0x3CA908C9u);
  const float kC1 = __builtin_bit_cast(float, 0xBD5C1C4Eu);
  const float kC2 = __builtin_bit_cast(float, 0x3E088382u);
  const float kC3 = __builtin_bit_cast(float, 0xBEAAAA99u);
  const float kC4 = __builtin_bit_cast(float, 0xBBBAC73Du);
  float ax = fabsf(x);
  float mag;
  if (ax < 0.625f) {
    float x2 = x * x;
    float p = __ocml_fma_f32(kC4, x2, kC0);
    p = __ocml_fma_f32(x2, p, kC1);
    p = __ocml_fma_f32(x2, p, kC2);
    p = __ocml_fma_f32(x2, p, kC3);
    float q = ax * p;
    mag = __ocml_fma_f32(x2, q, ax);
  } else {
    float e = InkExpRef(ax + ax);
    float r = __builtin_amdgcn_rcpf(e + 1.0f);
    mag = __ocml_fma_f32(r, -2.0f, 1.0f);
  }
  return copysignf(mag, x);
}
__attribute__((optnone)) __device__ float InkSituPrecise(float g, float u,
                                                         float beta, float lb) {
  float gb = InkDivRef(g, beta);
  float a = beta * InkTanhRef(gb);
  float v = u;
  if (lb > 0.0f) {
    float ul = InkDivRef(u, lb);
    v = lb * InkTanhRef(ul);
  }
  float e = InkExpRef(-g);
  float s = InkDivRef(1.0f, 1.0f + e);
  float h = a * s;
  h = h * v;
  return h;
}
#pragma float_control(pop)
/// One block_q8_1 (mmq's decode activation format): d and the row sum, then
/// the 32 codes.
struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36);

/// Keeps fast-math from folding a stored value's arithmetic into what
/// follows: the quantization must see exactly the float that was stored.
__device__ __forceinline__ float Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

/// Lane i receives lane (i ^ offset)'s value, as __shfl_xor(v, offset) does
/// across a wave32. On gfx1151 it is a DPP row_xmask (offsets below 16) or
/// v_permlanex16 (16): a register move instead of an LDS crossbar round trip
/// (ds_bpermute). Only the transport differs, so reductions stay bitwise;
/// every lane must be active, as the shuffle's callers already require.
__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ unsigned XorLane(unsigned v, int offset) {
  return static_cast<unsigned>(XorLane(static_cast<int>(v), offset));
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float, XorLane(__builtin_bit_cast(int, v), offset));
}

/// mmq's quantize_q8_1 for element `i` of contiguous rows (row width a
/// multiple of 32), byte for byte: lane i % 32 of an aligned 32-lane group
/// holds element i, and all 32 lanes call this together. A producer that
/// stores `v` and calls this saves the separate quantization launch while
/// handing the projection identical codes.
__device__ __forceinline__ void QuantizeQ8_1Lane(float v, void* y,
                                                 std::size_t i) {
  const float xi = Materialize(v);
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  const std::int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  // The block sum is d*sum(q), as in quantize_q8_1. The steps are spelled
  // out: after the divergent `q`, a `#pragma unroll` loop stays rolled and
  // dispatches XorLane's switch at run time, doubling HcCombineKernel.
  int sumq = q;
  sumq += XorLane(sumq, 16);
  sumq += XorLane(sumq, 8);
  sumq += XorLane(sumq, 4);
  sumq += XorLane(sumq, 2);
  sumq += XorLane(sumq, 1);
  Q8_1Block* blocks = static_cast<Q8_1Block*>(y);
  blocks[i / 32].qs[i % 32] = q;
  if (i % 32 == 0) {
    blocks[i / 32].ds = make_half2(d, d * sumq);
  }
}

/// a / b correctly rounded in a fast-math build: the scaled reciprocal,
/// Newton and fused-multiply-add correction steps the compiler emits for an
/// IEEE float division on gfx11, each kept opaque so that fast math cannot
/// rewrite it.
__device__ __forceinline__ float DivideRn(float a, float b) {
  bool den_flag = false;
  bool num_flag = false;
  const float den =
      Materialize(__builtin_amdgcn_div_scalef(a, b, false, &den_flag));
  const float num =
      Materialize(__builtin_amdgcn_div_scalef(a, b, true, &num_flag));
  float r = Materialize(__builtin_amdgcn_rcpf(den));
  const float e = Materialize(__builtin_fmaf(-den, r, 1.0f));
  r = Materialize(__builtin_fmaf(e, r, r));
  float q = Materialize(num * r);
  float rem = Materialize(__builtin_fmaf(-den, q, num));
  q = Materialize(__builtin_fmaf(rem, r, q));
  rem = Materialize(__builtin_fmaf(-den, q, num));
  const float fmas =
      Materialize(__builtin_amdgcn_div_fmasf(rem, r, q, num_flag));
  return Materialize(__builtin_amdgcn_div_fixupf(fmas, b, a));
}

/// superroc_fp4_k_q8_1_quant for element `i` of contiguous rows (row width
/// a multiple of 32): codes in qs[i], one float scale per 32 in ds[i / 32].
/// The scale is the block's signed maximum over 127, as in that kernel.
/// The shuffle keeps the larger magnitude and, on a magnitude tie, the
/// larger value, so every lane ends with the same winner; that winner can
/// differ in sign from the serial kernel's first maximum only on an exact
/// magnitude tie, which negates the scale and every code together and so
/// leaves each integer dot, and its product with the scale, unchanged.
/// All 32 lanes of an aligned group call this together, as with
/// QuantizeQ8_1Lane.
__device__ __forceinline__ void QuantizeFp4Q8Lane(float v, std::int8_t* qs,
                                                  float* ds, std::size_t i) {
  const float xi = Materialize(v);
  float best = xi;
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_amax = XorLane(amax, offset);
    const float other = XorLane(best, offset);
    if (other_amax > amax || (other_amax == amax && other > best)) {
      amax = other_amax;
      best = other;
    }
  }
  // The reference quantizer is built without fast math, so its two
  // divisions are correctly rounded; here they would be reciprocal
  // multiplies (also through __fdiv_rn), so DivideRn spells out the
  // compiler's correctly rounded sequence.
  const float d = DivideRn(best, 127.0f);
  const float id = d != 0.0f ? DivideRn(1.0f, d) : 0.0f;
  qs[i] = static_cast<std::int8_t>(roundf(Materialize(xi * id)));
  if (i % 32 == 0) {
    ds[i / 32] = d;
  }
}

__device__ __forceinline__ float Bf16ToF32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

/// Reads element i of a Q8_0 / F32 / BF16 / F16 row.
// FLASHNEXT: ROCmFP4 element decode for the wave-per-row weight readers,
// mirroring ggml's rocmfp4.c (and src/core/quant/ggml_dequant.cpp): Codebook10
// magnitude with the sign in bit 3, scaled by an unsigned E4M3 half -- one
// scale per 32 values (fast, 17-byte block) or per 16-value half (dual,
// 18-byte block). Elements 0..15 are the low nibbles of qs[0..15] and
// elements 16..31 the high nibbles of the same bytes.
__device__ __forceinline__ float RocmFp4Code(unsigned nib) {
  return static_cast<float>(core::Fp4StepOf(SUPERROC_FP4_STEPS, nib));
}
__device__ __forceinline__ float RocmFp4ScaleHalf(std::uint8_t e) {
  if (e > 0x7e) {
    return 0.0f;  // NaN/inf encodings decode to zero, as in the fork
  }
  const int exp = (e >> 3) & 0xF;
  const int man = e & 0x7;
  // Scale byte 1 is the unit of the set in use (fp4_steps.hpp).
  return ldexpf(static_cast<float>(exp == 0 ? man : 8 + man),
                exp == 0 ? 0 : exp - 1) *
         SUPERROC_FP4_STEPS.low;
}
__device__ __forceinline__ float RocmFp4ElementDev(bool fast,
                                                   const std::uint8_t* blk,
                                                   std::uint32_t local) {
  const std::uint8_t byte = blk[local & 15u];
  const unsigned nib = local < 16u ? (byte & 0xFu) : (byte >> 4);
  const std::uint8_t e = blk[(!fast && local >= 16u) ? 17 : 16];
  return RocmFp4Code(nib) * RocmFp4ScaleHalf(e);
}

__device__ __forceinline__ float RowElement(const void* row, WeightType type,
                                            std::uint32_t i) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<const float*>(row)[i];
    case WeightType::kBF16:
      return Bf16ToF32(static_cast<const std::uint16_t*>(row)[i]);
    case WeightType::kF16:
      return __half2float(static_cast<const __half*>(row)[i]);
    case WeightType::kQ8_0: {
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 32) * 34;
      const __half d = *reinterpret_cast<const __half*>(blk);
      const auto q = static_cast<const std::int8_t*>(
          static_cast<const void*>(blk + 2))[i % 32];
      return __half2float(d) * static_cast<float>(q);
    }
    case WeightType::kQ4_0_ROCMFP4:
    case WeightType::kQ4_0_ROCMFP4_FAST: {
      const bool fast = type == WeightType::kQ4_0_ROCMFP4_FAST;
      const auto* blk = static_cast<const std::uint8_t*>(row) +
                        static_cast<std::size_t>(i / 32) * (fast ? 17 : 18);
      return RocmFp4ElementDev(fast, blk, i % 32);
    }
  }
  return 0.0f;
}

__device__ __forceinline__ std::size_t RowBytes(WeightType type,
                                                std::uint32_t k) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<std::size_t>(k) * 4;
    case WeightType::kBF16:
    case WeightType::kF16:
      return static_cast<std::size_t>(k) * 2;
    case WeightType::kQ8_0:
      return static_cast<std::size_t>(k / 32) * 34;
    case WeightType::kQ4_0_ROCMFP4:
      return static_cast<std::size_t>(k / 32) * 18;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      return static_cast<std::size_t>(k / 32) * 17;
  }
  return 0;
}

/// Sum over one wave; every lane receives the total. The wave-per-row
/// kernels split rows across lanes (gfx1151 runs wave32).
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  return v;
}

/// Block-wide sum over kThreads threads; every thread receives the total.
__device__ float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
  }
  return total;
}

__device__ float BlockMax(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, XorLane(v, offset));
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = -INFINITY;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total = fmaxf(total, shared[w]);
  }
  return total;
}

__global__ void EmbedKernel(const void* table, WeightType type,
                            const std::int32_t* tokens, float* res,
                            std::uint32_t hidden, std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  const auto* row = static_cast<const std::uint8_t*>(table) +
                    RowBytes(type, hidden) * tokens[t];
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = RowElement(row, type, i);
    for (std::uint32_t s = 0; s < streams; ++s) {
      res[(static_cast<std::size_t>(t) * streams + s) * hidden + i] = v;
    }
  }
}

__global__ void RmsNormKernel(const float* x, const float* gamma, float* out,
                              std::uint32_t group_dim, std::uint32_t groups,
                              float eps) {
  __shared__ float shared[32];
  const std::size_t row = blockIdx.x;
  const float* src = x + row * group_dim;
  float* dst = out + row * group_dim;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    ss += src[i] * src[i];
  }
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
  // A grouped norm shares one gamma row across the groups of a token.
  const float* g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    dst[i] = src[i] * scale * (g != nullptr ? g[i] : 1.0f);
  }
}

/// RmsNormKernel for rows of exactly kPer * kThreads elements: every load,
/// gamma included, is issued before the sum and the scaling pass reuses the
/// registers. Each thread keeps its elements and its fma chain in the same
/// order, so the sums and the outputs are bit for bit those of the loop.
template<unsigned kPer>
__global__ void RmsNormCachedKernel(const float* x, const float* gamma,
                                    float* out, std::uint32_t group_dim,
                                    std::uint32_t groups, float eps) {
  __shared__ float shared[32];
  const std::size_t row = blockIdx.x;
  const float* src = x + row * group_dim;
  float* dst = out + row * group_dim;
  const float* g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim;
  float v[kPer];
  float gv[kPer];
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    v[j] = src[threadIdx.x + j * kThreads];
  }
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    gv[j] = g != nullptr ? g[threadIdx.x + j * kThreads] : 1.0f;
  }
  float ss = 0.0f;
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    ss = Materialize(__builtin_fmaf(v[j], v[j], ss));
  }
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    dst[threadIdx.x + j * kThreads] = Materialize(v[j] * scale) * gv[j];
  }
}

/// RmsNormKernel for narrow rows of kPer * 32 elements, one wave to a row and
/// eight rows to a block (a block per row leaves half its threads idle).
template<unsigned kPer>
__launch_bounds__(kThreads) __global__
    void RmsNormWaveKernel(const float* x, const float* gamma, float* out,
                           std::uint32_t group_dim, std::uint32_t groups,
                           float eps, std::uint32_t n_rows) {
  const std::size_t row =
      std::size_t{blockIdx.x} * (kThreads / 32) + threadIdx.x / 32;
  if (row >= n_rows)
    return;
  const unsigned lane = threadIdx.x % 32;
  const float* const src = x + row * group_dim + lane;
  const float* const g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim + lane;
  float v[kPer];
  float gv[kPer];
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    v[j] = src[j * 32];
    gv[j] = g != nullptr ? g[j * 32] : 1.0f;
  }
  float ss = 0.0f;
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j)
    ss = Materialize(ss + WaveSum(Materialize(v[j] * v[j])));
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j)
    out[row * group_dim + j * 32 + lane] = Materialize(v[j] * scale) * gv[j];
}

template<unsigned kSlots>
__device__ __forceinline__ void Inject267(const float (&v)[kSlots],
                                          const float (&wv)[kSlots][kSlots],
                                          bool live, unsigned streams,
                                          float* inject, unsigned t,
                                          unsigned part, unsigned parts) {
  // All inject dots reduce through one shared pass: wave sums first, then
  // one thread per logit totals the waves.
  __shared__ float partial[kSlots][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
    if (o >= streams) {
      break;
    }
    float dot = 0.0f;
    if (live) {
#pragma unroll
      for (std::uint32_t s = 0; s < kSlots; ++s) {
        if (s < streams) {
          dot = Materialize(dot + wv[o][s] * v[s]);
        }
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < streams) {
    float total = 0.0f;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * streams + threadIdx.x) * parts +
           part] = total;
  }
}

#include "hc267_device.hpp"

/// grid (tokens, hidden chunks of kThreads): the stream loop stays inside
/// the thread. With `inject_w` every block also contributes its slice of the
/// inject dot products, written as partial sums [t][stream][chunk] that
/// HcCombine totals (a fixed-order reduction, so the result is stable).
/// `kStreams` fixes the stream count (0: the `streams` argument, up to 8) so
/// the stream loops unroll: every read is issued up front, the inject
/// weights before the `mixed` store, and the sums still run stream by
/// stream in order.
template<std::uint32_t kStreams>
__global__ void HcMixEpilogueKernel(const float* xn, const float* gate,
                                    const float* inject_w, float* mixed,
                                    float* inject, std::uint32_t hidden,
                                    std::uint32_t streams, void* mixed_q8,
                                    std::int8_t* mixed_fp4_q,
                                    float* mixed_fp4_d) {
  constexpr std::uint32_t kMaxStreams = 8;
  constexpr std::uint32_t kSlots = kStreams != 0 ? kStreams : kMaxStreams;
  if constexpr (kStreams != 0) {
    streams = kStreams;
  }
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(streams) * hidden;
  const float* x = xn + static_cast<std::size_t>(t) * hc_dim;
  const float* g = gate + static_cast<std::size_t>(t) * hc_dim;
  const bool live = i < hidden;
  float v[kSlots];
  float gv[kSlots];
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = live && s < streams ? x[idx] : 0.0f;
    gv[s] = live && s < streams ? g[idx] : 0.0f;
  }
  float wv[kSlots][kSlots];
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kSlots; ++s) {
      wv[o][s] =
          inject_w != nullptr && live && o < streams && s < streams
              ? inject_w[o * hc_dim + static_cast<std::size_t>(s) * hidden + i]
              : 0.0f;
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    if (live && s < streams) {
      acc = Materialize(acc + v[s] * SigmoidF(gv[s]));
    }
  }
  if (live) {
    const float out = acc / static_cast<float>(streams);
    mixed[static_cast<std::size_t>(t) * hidden + i] = out;
    // hidden % 32 == 0, so whole 32-lane groups take this branch together.
    if (mixed_q8 != nullptr) {
      QuantizeQ8_1Lane(out, mixed_q8, static_cast<std::size_t>(t) * hidden + i);
    }
    if (mixed_fp4_q != nullptr) {
      QuantizeFp4Q8Lane(out, mixed_fp4_q, mixed_fp4_d,
                        static_cast<std::size_t>(t) * hidden + i);
    }
  }
  if (inject_w == nullptr) {
    return;
  }
  Inject267<kSlots>(v, wv, live, streams, inject, t, blockIdx.y, gridDim.y);
}

/// Four adjacent hidden lanes per thread. This keeps the stream arithmetic in
/// registers while cutting the number of blocks and inject partials by almost
/// four for the model's 2,560-wide, four-stream rows.
__device__ __forceinline__ float4 Load4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 Load4(const __half* p) {
  const auto packed = *reinterpret_cast<const __half2*>(p);
  const auto packed_hi = *reinterpret_cast<const __half2*>(p + 2);
  const float2 lo = __half22float2(packed);
  const float2 hi = __half22float2(packed_hi);
  return float4{lo.x, lo.y, hi.x, hi.y};
}

/// Four F16 elements, held to F16's finite range; NaN stays NaN.
__device__ __forceinline__ void StoreHalf4(__half* p, const float4& v) {
  const auto held = [](float x) {
    return x > 65504.0F ? 65504.0F : x < -65504.0F ? -65504.0F : x;
  };
  *reinterpret_cast<__half2*>(p) = __floats2half2_rn(held(v.x), held(v.y));
  *reinterpret_cast<__half2*>(p + 2) = __floats2half2_rn(held(v.z), held(v.w));
}

/// One BF16 residual element: the upper half of the F32 bit pattern.
struct Bf16Bits {
  std::uint16_t bits;
};

/// Round to nearest even into BF16 bits; NaN stays NaN.
__device__ __forceinline__ std::uint32_t Bf16Round(float x) {
  const std::uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return (u >> 16) | 0x40u;
  }
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

/// Four residual elements as floats. The F32 form is the plain vector load
/// of the default layout; the BF16 form loads one 8-byte word.
__device__ __forceinline__ float4 LoadRes4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 WidenBf16(uint2 w) {
  return float4{__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)};
}
__device__ __forceinline__ float4 LoadRes4(const __half* p) {
  return Load4(p);
}
__device__ __forceinline__ float4 LoadRes4(const Bf16Bits* p) {
  return WidenBf16(*reinterpret_cast<const uint2*>(p));
}
/// Stores four residual elements, rounding to nearest even for BF16.
__device__ __forceinline__ void StoreRes4(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ void StoreRes4(Bf16Bits* p, float4 v) {
  *reinterpret_cast<uint2*>(p) = uint2{Bf16Round(v.x) | (Bf16Round(v.y) << 16),
                                       Bf16Round(v.z) | (Bf16Round(v.w) << 16)};
}
/// The value a residual element holds after a store and a load.
template<typename ResT>
__device__ __forceinline__ float4 RoundRes4(float4 v) {
  if constexpr (std::is_same_v<ResT, float>) {
    return v;
  } else {
    return float4{__uint_as_float(Bf16Round(v.x) << 16),
                  __uint_as_float(Bf16Round(v.y) << 16),
                  __uint_as_float(Bf16Round(v.z) << 16),
                  __uint_as_float(Bf16Round(v.w) << 16)};
  }
}

template<typename XnT>
__global__ void HcMixEpilogueVec4Kernel(const XnT* xn, const float* gate,
                                        const float* inject_w, float* mixed,
                                        float* inject, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const XnT* x = xn + static_cast<std::size_t>(t) * hc_dim;
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = i < hidden ? Load4(x + idx) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < hidden) {
      const float4 g = *reinterpret_cast<const float4*>(
          gate + static_cast<std::size_t>(t) * hc_dim + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (i < hidden) {
    constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
  }
  if (inject_w == nullptr) {
    return;
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    const float* w = inject_w + static_cast<std::size_t>(o) * hc_dim;
    float dot = 0.0F;
    if (i < hidden) {
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(
            w + static_cast<std::size_t>(s) * hidden + i);
        dot += q.x * v[s].x;
        dot += q.y * v[s].y;
        dot += q.z * v[s].z;
        dot += q.w * v[s].w;
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.y +
           blockIdx.y] = total;
  }
}

/// The W8A8 GEMM's activation tiles: 16 tokens x one 32-wide K block,
/// codes in fragment order (two 256-byte halves of 16 tokens x 16 codes)
/// followed by the sixteen per-token scales.
constexpr std::size_t kQ8ActTileTokens = 16;
constexpr std::size_t kQ8ActTileBytes = 576;
constexpr std::size_t kQ8ActScaleOffset = 512;
__device__ __forceinline__ std::int8_t* Q8ActTile(void* base,
                                                  std::size_t num_blocks,
                                                  std::size_t tt,
                                                  std::size_t kb) {
  return static_cast<std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}

/// One token per block keeps independent rows in flight. The FP32 mixed
/// row, optional F16/Q8 projection inputs and inject partials share one
/// read of the four residual streams. Grid: (inject parts, tokens).
template<bool kMix = true>
__global__ void HcMixEpilogueF16Kernel(const __half* xn, const float* gate,
                                       const float* inject_w, float* mixed,
                                       __half* mixed_half, void* mixed_q8,
                                       float* inject, std::uint32_t hidden,
                                       std::size_t xn_pitch) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t part = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (part * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const bool live = i < hidden;
  float4 wq[kStreams][kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[o][s] = live && inject_w != nullptr
                     ? *reinterpret_cast<const float4*>(
                           inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                           (static_cast<std::size_t>(s) * hidden) + i)
                     : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = (static_cast<std::size_t>(t) * hc_dim) +
                            (static_cast<std::size_t>(s) * hidden) + i;
    v[s] = live ? Load4(xn + t * xn_pitch + std::size_t{s} * hidden + i)
                : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (kMix && live) {
      const float4 g = *reinterpret_cast<const float4*>(gate + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (kMix && live) {
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
    if (mixed_half != nullptr) {
      __half* out = mixed_half + (static_cast<std::size_t>(t) * hidden) + i;
      *reinterpret_cast<__half2*>(out) = __floats2half2_rn(acc.x, acc.y);
      *reinterpret_cast<__half2*>(out + 2) = __floats2half2_rn(acc.z, acc.w);
    }
  }
  if (kMix && mixed_q8 != nullptr) {
    // Eight lanes hold one 32-wide block (every lane joins the reduction).
    float max_abs = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)),
                          fmaxf(fabsf(acc.z), fabsf(acc.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (live) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.w * id))));
      const std::size_t kb = i / 32;
      const std::uint32_t pos = i % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(mixed_q8, hidden / 32, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if (inject_w == nullptr) {
    return;
  }
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float dot = 0.0F;
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      dot += wq[o][s].x * v[s].x;
      dot += wq[o][s].y * v[s].y;
      dot += wq[o][s].z * v[s].z;
      dot += wq[o][s].w * v[s].w;
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }

  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < kThreads / 32; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           part] = total;
  }
}

/// HcCombineKernel's tiled-Q8 store of element i of stream s: a wave holds
/// one 32-wide block of the row, quantized for the next mixer's W8A8 down
/// projection, K = streams * hidden.
__device__ __forceinline__ void QuantizeQ8TiledLane(
    float v, void* xn_q8, std::uint32_t t, std::uint32_t s, std::uint32_t i,
    std::uint32_t hidden, std::uint32_t streams) {
  float max_abs = fabsf(v);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(v * id));
  const std::size_t num_blocks =
      (static_cast<std::size_t>(streams) * hidden) / 32;
  const std::size_t kb = (static_cast<std::size_t>(s) * hidden + i) / 32;
  const std::size_t lane = threadIdx.x & 31u;
  std::int8_t* tile = Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
  const std::size_t tl = t % kQ8ActTileTokens;
  tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
  if (lane == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

/// Up to kMaxParts inject partials held in registers: every load issues
/// before the first add (indices clamped, so none waits behind a branch),
/// and Sum adds parts[0] + ... + parts[n - 1] in order from zero.
struct InjectParts {
  static constexpr std::uint32_t kMaxParts = 16;
  const float* parts;
  std::uint32_t n;
  float v[kMaxParts];

  __device__ __forceinline__ InjectParts(const float* p, std::uint32_t count)
      : parts(p), n(count) {
    if (n - 1 < kMaxParts) {
#pragma unroll
      for (std::uint32_t i = 0; i < kMaxParts; ++i) {
        v[i] = parts[i < n ? i : n - 1];
      }
    }
  }

  __device__ __forceinline__ float Sum() const {
    float total = Materialize(0.0f);
    if (n - 1 >= kMaxParts) {
      for (std::uint32_t i = 0; i < n; ++i) {
        total += parts[i];
      }
      return total;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < kMaxParts; ++i) {
      if (i < n) {
        total = Materialize(total + v[i]);
      }
    }
    return total;
  }
};

/// MoeEpilogueKernel's one-slot result (weights all 1.0f) for one element,
/// in that kernel's expression and Materialize points, so a combine that
/// forms the block output this way leaves the same floats behind.
__device__ __forceinline__ float MoeFusedBlockValue(float down, float shared,
                                                    float sg) {
  float acc = Materialize(0.0f);
  acc = Materialize(acc + 1.0f * down);
  return acc + sg * shared;
}

// Four streams, ten partials, one 256-thread block per 2560-wide row.
// The partials are private to this block. Their first write needs no
// preceding barrier. Keep the exact wave tree and ordered wave totals.
template<bool Moe>
__global__ void Norm34Kernel(float* res, const float* block,
                             const float* inject, const float* gamma, float* xn,
                             void* q8, float eps, const float* shared_out,
                             const float* gate) {
  constexpr unsigned D = 2560;
  const unsigned t = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
  const unsigned row = t * 4 + s;
  const float* parts = inject + row * 10;
  float r[10], b[10], g[10], z[10];
  float sg = 0.0f;
  if constexpr (Moe)
    sg = SigmoidF(gate[t * 513]);
  const InjectParts logit(parts, 10);
#pragma unroll
  for (unsigned j = 0; j < 10; ++j) {
    const unsigned i = lane + j * 256;
    r[j] = res[row * D + i];
    b[j] = block[t * D + i];
    g[j] = gamma[s * D + i];
    if constexpr (Moe)
      z[j] = shared_out[t * D + i];
  }
  const float w = 2.0f * SigmoidF(logit.Sum() / 4.f);
  float ss = 0.f;
#pragma unroll
  for (unsigned j = 0; j < 10; ++j) {
    if constexpr (Moe)
      b[j] = MoeFusedBlockValue(b[j], z[j], sg);
    r[j] = r[j] + b[j] * w;
    res[row * D + lane + j * 256] = r[j];
    ss = Materialize(ss + r[j] * r[j]);
  }
  __shared__ float partial[8];
  ss = WaveSum(ss);
  if (!(lane & 31))
    partial[lane / 32] = ss;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    total += partial[j];
  const float scale = rsqrtf(total / static_cast<float>(D) + eps);
#pragma unroll
  for (unsigned j = 0; j < 10; ++j) {
    const unsigned i = row * D + lane + j * 256;
    const float v = r[j] * scale * g[j];
    xn[i] = v;
    QuantizeQ8_1Lane(v, q8, i);
  }
}

/// grid (tokens, streams): one block owns one residual stream, so the
/// grouped norm of the next mixer reduces over exactly its own elements.
/// `XnT` is float for the reference route and __half for the F16 mixer
/// input route; a non-null `xn_q8` also receives the norm quantized into
/// the tiled Q8 layout (hidden % 32 == 0) for the W8A8 down projection.
template<typename XnT>
__global__ void HcCombineKernel(float* res, const float* block_out,
                                const float* inject, std::uint32_t inject_parts,
                                const float* gamma, XnT* xn, void* xn_q8,
                                std::uint32_t hidden, std::uint32_t streams,
                                float eps, void* xn_q8_1,
                                const float* shared_out = nullptr,
                                const float* moe_gate = nullptr,
                                std::uint32_t gate_stride = 0) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const float* parts =
      inject + (static_cast<std::size_t>(t) * streams + s) * inject_parts;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float* dst = res + base;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const float* g = gamma + static_cast<std::size_t>(s) * hidden;
  // With moe_gate, block_out is the routed experts' output and the block
  // output is MoeFusedBlockValue over it and the gated shared expert (the
  // decode MoE epilogue, formed here instead of in its own launch).
  const float* moe_shared =
      shared_out != nullptr ? shared_out + static_cast<std::size_t>(t) * hidden
                            : nullptr;
  const float moe_sg =
      moe_gate != nullptr
          ? SigmoidF(moe_gate[static_cast<std::size_t>(t) * gate_stride])
          : 0.0f;
  // A row of up to kHeld elements per thread stays in registers between the
  // two passes, every read issued up front (a strided loop of loads behind
  // stores to `res` would wait out each one): the inject partials first, as
  // the update needs their sum before any row element, then the row at
  // clamped indices (a load under `i < hidden` is a branch of its own, and
  // the compiler waits for it there). Lanes past `hidden` never use theirs.
  // Same arithmetic, same order.
  constexpr std::uint32_t kHeld = 10;
  if (hidden != 0 && hidden <= kHeld * blockDim.x) {
    const InjectParts inject_sum(parts, inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = moe_gate != nullptr
                 ? MoeFusedBlockValue(src[k], moe_shared[k], moe_sg)
                 : src[k];
      gv[c] = gamma != nullptr ? g[k] : 0.0f;
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    if (gamma == nullptr) {
      return;
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        xn[base + i] = static_cast<XnT>(v);
        if (xn_q8_1 != nullptr) {
          QuantizeQ8_1Lane(v, xn_q8_1, base + i);
        }
        if (xn_q8 != nullptr) {
          QuantizeQ8TiledLane(v, xn_q8, t, s, i, hidden, streams);
        }
      }
    }
    return;
  }
  const float w = 2.0f * SigmoidF(InjectParts(parts, inject_parts).Sum() /
                                  static_cast<float>(streams));
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float b = moe_gate != nullptr
                        ? MoeFusedBlockValue(src[i], moe_shared[i], moe_sg)
                        : src[i];
    const float v = dst[i] + b * w;
    dst[i] = v;
    ss += v * v;
  }
  if (gamma == nullptr) {
    return;
  }
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = dst[i] * scale * g[i];
    xn[base + i] = static_cast<XnT>(v);
    if (xn_q8_1 != nullptr) {
      // The small-batch mixer down projection's input, as mmq would
      // quantize xn (float rows only; hidden % 32 == 0).
      QuantizeQ8_1Lane(v, xn_q8_1, base + i);
    }
    if (xn_q8 != nullptr) {
      QuantizeQ8TiledLane(v, xn_q8, t, s, i, hidden, streams);
    }
  }
}

/// MoeEpilogueKernel's eight-slot result for one element, in that
/// kernel's expression and Materialize points (k <= kMaxSlots path).
__device__ __forceinline__ float MoeEpilogue8Value(
    const float* expert_out, const float* weights, std::uint32_t t,
    std::uint32_t i, std::uint32_t dim, float shared, float sg) {
  const float* rows = expert_out + static_cast<std::size_t>(t) * 8 * dim + i;
  float w[8];
  float v[8];
#pragma unroll
  for (std::uint32_t s = 0; s < 8; ++s) {
    w[s] = weights[t * 8 + s];
    v[s] = rows[static_cast<std::size_t>(s) * dim];
  }
  float acc = Materialize(0.0f);
#pragma unroll
  for (std::uint32_t s = 0; s < 8; ++s) {
    acc = Materialize(acc + w[s] * v[s]);
  }
  return acc + sg * shared;
}

/// HcCombineKernel<float> with the eight-slot MoE epilogue formed per
/// element instead of read from block_out; same held/strided arithmetic.
__global__ void HcCombineMoe8Kernel(
    float* res, const float* down_e, const float* weights,
    const float* shared_out, const float* moe_gate, std::uint32_t gate_stride,
    const float* inject, std::uint32_t inject_parts, const float* gamma,
    float* xn, void* xn_q8_1, std::uint32_t hidden, std::uint32_t streams,
    float eps) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const float* parts =
      inject + (static_cast<std::size_t>(t) * streams + s) * inject_parts;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float* dst = res + base;
  const float* g =
      gamma != nullptr ? gamma + static_cast<std::size_t>(s) * hidden : nullptr;
  const float* moe_shared = shared_out + static_cast<std::size_t>(t) * hidden;
  const float moe_sg =
      SigmoidF(moe_gate[static_cast<std::size_t>(t) * gate_stride]);
  constexpr std::uint32_t kHeld = 10;
  if (hidden != 0 && hidden <= kHeld * blockDim.x) {
    const InjectParts inject_sum(parts, inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = MoeEpilogue8Value(down_e, weights, t, k, hidden, moe_shared[k],
                               moe_sg);
      gv[c] = gamma != nullptr ? g[k] : 0.0f;
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    if (gamma == nullptr)
      return;
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        xn[base + i] = v;
        if (xn_q8_1 != nullptr)
          QuantizeQ8_1Lane(v, xn_q8_1, base + i);
      }
    }
    return;
  }
  const float w = 2.0f * SigmoidF(InjectParts(parts, inject_parts).Sum() /
                                  static_cast<float>(streams));
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float b =
        MoeEpilogue8Value(down_e, weights, t, i, hidden, moe_shared[i], moe_sg);
    const float v = dst[i] + b * w;
    dst[i] = v;
    ss += v * v;
  }
  if (gamma == nullptr)
    return;
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = dst[i] * scale * g[i];
    xn[base + i] = v;
    if (xn_q8_1 != nullptr)
      QuantizeQ8_1Lane(v, xn_q8_1, base + i);
  }
}

/// Writes inject partial `part` of token t (HcMixEpilogueF16Kernel<false>'s
/// grid (part, t)): `xh` holds this thread's four F16-rounded norm streams
/// at element (part * kThreads + threadIdx.x) * 4, zero past the row.
/// Reuses `shared` behind a barrier.
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const float* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + threadIdx.x) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  float dots[kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float4 wq[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[s] = live ? *reinterpret_cast<const float4*>(
                         inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                         (static_cast<std::size_t>(s) * hidden) + i)
                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
    // The separate kernel's sum from zero: one product, then FMAs in stream
    // and component order.
    float dot = __fmul_rn(wq[0].x, xh[0].x);
    dot = __fmaf_rn(wq[0].y, xh[0].y, dot);
    dot = __fmaf_rn(wq[0].z, xh[0].z, dot);
    dot = __fmaf_rn(wq[0].w, xh[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[s].x, xh[s].x, dot);
      dot = __fmaf_rn(wq[s].y, xh[s].y, dot);
      dot = __fmaf_rn(wq[s].z, xh[s].z, dot);
      dot = __fmaf_rn(wq[s].w, xh[s].w, dot);
    }
    dots[o] = WaveSum(dot);
  }
  __syncthreads();  // earlier readers of `shared`
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o)
      shared[o][wave] = dots[o];
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[threadIdx.x][q];
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * parts +
           part] = total;
  }
}

/// HcCombineKernel over one token's whole hyper-connection row (all streams,
/// float4 lanes): a block owns streams * hidden elements in up to
/// kMaxChunks float4 per thread, keeps the updated residual in registers
/// between the two passes, reduces the four stream norms in one block
/// reduction, and quantizes each 32-wide block over its eight lanes with a
/// four-code store. Rows of four streams up to 2,560 wide.
template<typename XnT, bool kDefer = false, bool kInject = false>
__global__ void HcCombineVec4Kernel(
    float* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr,
    std::size_t xn_pitch = 0) {
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 10;  // 4 x 2560 / 4 / kThreads
  __shared__ float shared[kStreams][kThreads / 32];
  // The F16 norm row, regathered for the next mixer's inject partials.
  __shared__ __half2 s_xn[kInject ? kMaxChunks * kThreads * 2 : 1];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit +=
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p];
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  // A deferred update leaves the residual as it was and keeps the stream
  // weights; the next combine reapplies it (HcCombineMoeF16Kernel).
  if constexpr (kDefer) {
    if (threadIdx.x < kStreams) {
      defer_w[static_cast<std::size_t>(t) * kStreams + threadIdx.x] =
          w[threadIdx.x];
    }
  }
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
  float4 v[kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const std::uint32_t i = e - (s * hidden);
      const float ws = w[s];
      const float4 r = *reinterpret_cast<const float4*>(dst + e);
      const float4 b = *reinterpret_cast<const float4*>(src + i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      if constexpr (!kDefer) {
        *reinterpret_cast<float4*>(dst + e) = v[c];
      }
      const float sq =
          v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
      }
    }
  }
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                 v[c].w * sc * gm.w};
      XnT* out =
          xn +
          (static_cast<std::size_t>(t) * (xn_pitch != 0 ? xn_pitch : hc_dim)) +
          e;
      if constexpr (std::is_same_v<XnT, float>) {
        *reinterpret_cast<float4*>(out) = n;
      } else {
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          s_xn[e / 2] = lo;
          s_xn[e / 2 + 1] = hi;
        }
      }
    }
    if (xn_q8 == nullptr) {
      continue;
    }
    // Eight lanes hold one 32-wide block: absmax over them, then each lane
    // stores its four codes as one word.
    float max_abs =
        fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (e < hc_dim) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.w * id))));
      const std::size_t kb = e / 32;
      const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    __syncthreads();
    for (std::uint32_t c = 0; c < parts; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
      float4 part[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        part[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          const std::size_t e = static_cast<std::size_t>(s) * hidden + i;
          const __half2 lo = s_xn[e / 2];
          const __half2 hi = s_xn[e / 2 + 1];
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden);
    }
  }
}

/// HcCombineVec4Kernel<__half> over a residual stored as ResT (BF16 bits):
/// F32 arithmetic, rounded to nearest even only on store. A separate copy so
/// the F32 kernel keeps its compiled arithmetic.
template<typename ResT, bool kDefer, bool kInject>
__global__ void HcCombineVec4ResKernel(
    ResT* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, __half* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w, const float* inject_w,
    float* inject_out) {
  using XnT = __half;
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 10;  // 4 x 2560 / 4 / kThreads
  __shared__ float shared[kStreams][kThreads / 32];
  // The F16 norm row, regathered for the next mixer's inject partials.
  __shared__ __half2 s_xn[kInject ? kMaxChunks * kThreads * 2 : 1];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit +=
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p];
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  // A deferred update leaves the residual as it was and keeps the stream
  // weights; the next combine reapplies it (HcCombineMoeF16Kernel).
  if constexpr (kDefer) {
    if (threadIdx.x < kStreams) {
      defer_w[static_cast<std::size_t>(t) * kStreams + threadIdx.x] =
          w[threadIdx.x];
    }
  }
  ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
  float4 v[kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const std::uint32_t i = e - (s * hidden);
      const float ws = w[s];
      const float4 r = LoadRes4(dst + e);
      const float4 b = *reinterpret_cast<const float4*>(src + i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      if constexpr (!kDefer) {
        StoreRes4(dst + e, v[c]);
      }
      const float sq =
          v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
      }
    }
  }
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                 v[c].w * sc * gm.w};
      XnT* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
      if constexpr (std::is_same_v<XnT, float>) {
        *reinterpret_cast<float4*>(out) = n;
      } else {
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          s_xn[e / 2] = lo;
          s_xn[e / 2 + 1] = hi;
        }
      }
    }
    if (xn_q8 == nullptr) {
      continue;
    }
    // Eight lanes hold one 32-wide block: absmax over them, then each lane
    // stores its four codes as one word.
    float max_abs =
        fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (e < hc_dim) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.w * id))));
      const std::size_t kb = e / 32;
      const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    __syncthreads();
    for (std::uint32_t c = 0; c < parts; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
      float4 part[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        part[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          const std::size_t e = static_cast<std::size_t>(s) * hidden + i;
          const __half2 lo = s_xn[e / 2];
          const __half2 hi = s_xn[e / 2 + 1];
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden);
    }
  }
}

// The routed outputs are stored as four adjacent halves per lane. Fetch
// all slots before consuming the first one, retaining the packed values
// until their turn in the original ordered F32 accumulation.
template<unsigned Slots>
__device__ __forceinline__ float4 EarlyExpertSum(const __half* rows,
                                                 const float* slot_weights,
                                                 unsigned hidden, unsigned i) {
  static_assert(Slots == 7 || Slots == 8);
  uint2 packed[Slots];
#pragma unroll
  for (unsigned k = 0; k < Slots; ++k) {
    __builtin_memcpy(&packed[k], rows + k * hidden + i, sizeof(uint2));
  }
  float4 b{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (unsigned k = 0; k < Slots; ++k) {
    const float2 lo = __half22float2(__builtin_bit_cast(__half2, packed[k].x));
    const float2 hi = __half22float2(__builtin_bit_cast(__half2, packed[k].y));
    const float w = slot_weights[k];
    b.x = __fmaf_rn(w, lo.x, b.x);
    b.y = __fmaf_rn(w, lo.y, b.y);
    b.z = __fmaf_rn(w, hi.x, b.z);
    b.w = __fmaf_rn(w, hi.y, b.w);
  }
  return b;
}

/// HcCombineVec4Kernel<__half> with the MoE epilogue fused in: the block
/// output row is formed in registers from the routed experts' F16 rows,
/// their weights and the gated shared expert (MoeEpilogueVec4Kernel), so the
/// block output never round-trips memory. Threads own hidden lanes (up to
/// three float4 each) across the four streams.
template<bool kNormalize, bool kPrior = false, bool kInject = false,
         bool kUsed8 = false, unsigned kEarlySlots = 0, bool kLoadRes = false,
         bool kStriped = false>
__global__ void HcCombineMoeF16Kernel(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* prior_out, const float* prior_w,
    const float* inject_w, float* inject_out, std::size_t xn_pitch) {
  if constexpr (kLoadRes) {
    static_assert(kUsed8 && kPrior && kInject && kNormalize);
    hidden = 2048;
    used = 8;
  }
  constexpr std::uint32_t kStreams = 4;
  // The eight-slot specialization is dispatched only for hidden 2048.
  constexpr std::uint32_t kMaxChunks = (kEarlySlots == 8 || kLoadRes) ? 2 : 3;
  __shared__ float shared[kStreams][kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit +=
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p];
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  // The block output: sum of the weighted expert rows plus the gated shared
  // expert, per hidden chunk.
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const __half* rows = expert_out + static_cast<std::size_t>(t) * used * hidden;
  // Reuse the token's routing weights across all hidden chunks.
  float slot_weights[kEarlySlots ? kEarlySlots : 1];
  if constexpr (kEarlySlots != 0) {
#pragma unroll
    for (unsigned k = 0; k < kEarlySlots; ++k)
      slot_weights[k] = weights[t * kEarlySlots + k];
  }
  float4 v[kStreams][kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
    float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kPrior) {
      if (i < hidden)
        prior = *reinterpret_cast<const float4*>(
            prior_out + static_cast<std::size_t>(t) * hidden + i);
    }
    // Read the four independent residual streams while the eight
    // expert contributions are in flight. Keep the old FMA order.
    float4 cached[kStreams];
    if constexpr (kLoadRes) {
#pragma unroll
      for (unsigned s = 0; s < kStreams; ++s)
        cached[s] = *reinterpret_cast<const float4*>(dst + s * hidden + i);
    }
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < hidden) {
      if constexpr (kEarlySlots != 0) {
        b = EarlyExpertSum<kEarlySlots>(rows, slot_weights, hidden, i);
      } else if constexpr (kUsed8) {
        // Eight experts: every row load is issued before the sum, instead
        // of one load and one full memory wait per expert. The sum keeps
        // the loop's compiled order and rounding: one fused multiply-add
        // per expert, in expert order.
        float wk8[8];
        float4 e8[8];
#pragma unroll
        for (std::uint32_t k = 0; k < 8; ++k) {
          wk8[k] = weights[t * 8 + k];
          const auto pos = kStriped ? (i / 128 * 8 + k) * 128 + i % 128
                                    : static_cast<std::size_t>(k) * hidden + i;
          e8[k] = Load4(rows + pos);
        }
#pragma unroll
        for (std::uint32_t k = 0; k < 8; ++k) {
          b.x = __fmaf_rn(wk8[k], e8[k].x, b.x);
          b.y = __fmaf_rn(wk8[k], e8[k].y, b.y);
          b.z = __fmaf_rn(wk8[k], e8[k].z, b.z);
          b.w = __fmaf_rn(wk8[k], e8[k].w, b.w);
        }
      } else {
        for (std::uint32_t k = 0; k < used; ++k) {
          const float wk = weights[t * used + k];
          const float4 e =
              Load4(rows + static_cast<std::size_t>(k) * hidden + i);
          b.x += wk * e.x;
          b.y += wk * e.y;
          b.z += wk * e.z;
          b.w += wk * e.w;
        }
      }
      const float4 sh = *reinterpret_cast<const float4*>(
          shared_out + static_cast<std::size_t>(t) * hidden + i);
      b.x += g * sh.x;
      b.y += g * sh.y;
      b.z += g * sh.z;
      b.w += g * sh.w;
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        float4 r =
            kLoadRes ? cached[s] : *reinterpret_cast<const float4*>(dst + e);
        if constexpr (kPrior) {
          const float pw = prior_w[static_cast<std::size_t>(t) * kStreams + s];
          r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                     __fmaf_rn(prior.z, pw, r.z), __fmaf_rn(prior.w, pw, r.w)};
          // Retain the previous combine's F32 rounding boundary without
          // storing and reloading the intermediate residual.
          asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
        }
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        *reinterpret_cast<float4*>(dst + e) = v[s][c];
        {
          // One square-accumulation order for every instantiation. The
          // deferred path must stay bit-identical to the separate-store
          // path, and fast-math reorders a plain `ss += x*x + ...`
          // differently per template instantiation (gfx1151 stream 3), so
          // the two would start from sums differing in the last F32 bits
          // and disagree in the Q8 block scales. The pinned order is the
          // compiled order of the separate-store build this defers.
          const float4 n = v[s][c];
          if (s == 3) {
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
          } else {
            if (s == 0 && c == 0) {
              ss[s] = __fmul_rn(n.y, n.y);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            }
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
          }
        }
      }
    }
  }
  if constexpr (!kNormalize)
    return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
  const std::size_t tl = t % kQ8ActTileTokens;
  // The next mixer's inject partials (HcMixEpilogueF16Kernel<false>): its
  // part c gives thread x the four streams of the elements this thread
  // holds, so the F16 norm is read back from registers.
  float4 xh[kInject ? kStreams : 1][kInject ? kMaxChunks : 1] = {};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      // Every lane of the wave takes part in the block reductions below,
      // so lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        const float4 g =
            float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                   __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
        n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                   __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
        __half* out = xn + (static_cast<std::size_t>(t) * xn_pitch) + e;
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          xh[s][c] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                            __high2float(hi)};
        }
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each
      // lane stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < hidden) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
  }
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      if (c >= parts)
        break;
      const float4 part[kStreams] = {xh[0][c], xh[1][c], xh[2][c], xh[3][c]};
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden);
    }
  }
}

/// HcCombineMoeF16Kernel over a residual stored as ResT (BF16 bits), as
/// HcCombineVec4ResKernel; a deferred prior update is rounded as its own
/// store would have been.
template<typename ResT, bool kNormalize, bool kPrior, bool kInject>
__global__ void HcCombineMoeF16ResKernel(
    ResT* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* prior_out, const float* prior_w,
    const float* inject_w, float* inject_out) {
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 3;  // 2560 / 4 / kThreads, rounded up
  __shared__ float shared[kStreams][kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit +=
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p];
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
  // The block output: sum of the weighted expert rows plus the gated shared
  // expert, per hidden chunk.
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const __half* rows = expert_out + static_cast<std::size_t>(t) * used * hidden;
  float4 v[kStreams][kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
    float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kPrior) {
      if (i < hidden)
        prior = *reinterpret_cast<const float4*>(
            prior_out + static_cast<std::size_t>(t) * hidden + i);
    }
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < hidden) {
      for (std::uint32_t k = 0; k < used; ++k) {
        const float wk = weights[t * used + k];
        const float4 e = Load4(rows + static_cast<std::size_t>(k) * hidden + i);
        b.x += wk * e.x;
        b.y += wk * e.y;
        b.z += wk * e.z;
        b.w += wk * e.w;
      }
      const float4 sh = *reinterpret_cast<const float4*>(
          shared_out + static_cast<std::size_t>(t) * hidden + i);
      b.x += g * sh.x;
      b.y += g * sh.y;
      b.z += g * sh.z;
      b.w += g * sh.w;
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        float4 r = LoadRes4(dst + e);
        if constexpr (kPrior) {
          const float pw = prior_w[static_cast<std::size_t>(t) * kStreams + s];
          r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                     __fmaf_rn(prior.z, pw, r.z), __fmaf_rn(prior.w, pw, r.w)};
          // The BF16 store the deferred update left out.
          r = RoundRes4<ResT>(r);
          asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
        }
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        StoreRes4(dst + e, v[s][c]);
        {
          // One square-accumulation order for every instantiation. The
          // deferred path must stay bit-identical to the separate-store
          // path, and fast-math reorders a plain `ss += x*x + ...`
          // differently per template instantiation (gfx1151 stream 3), so
          // the two would start from sums differing in the last F32 bits
          // and disagree in the Q8 block scales. The pinned order is the
          // compiled order of the separate-store build this defers.
          const float4 n = v[s][c];
          if (s == 3) {
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
          } else {
            if (s == 0 && c == 0) {
              ss[s] = __fmul_rn(n.y, n.y);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            }
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
          }
        }
      }
    }
  }
  if constexpr (!kNormalize)
    return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
  const std::size_t tl = t % kQ8ActTileTokens;
  // The next mixer's inject partials (HcMixEpilogueF16Kernel<false>): its
  // part c gives thread x the four streams of the elements this thread
  // holds, so the F16 norm is read back from registers.
  float4 xh[kInject ? kStreams : 1][kInject ? kMaxChunks : 1] = {};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      // Every lane of the wave takes part in the block reductions below,
      // so lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        const float4 g =
            float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                   __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
        n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                   __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
        __half* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          xh[s][c] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                            __high2float(hi)};
        }
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each
      // lane stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < hidden) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
  }
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      if (c >= parts)
        break;
      const float4 part[kStreams] = {xh[0][c], xh[1][c], xh[2][c], xh[3][c]};
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden);
    }
  }
}

/// The BF16-residual combines of the wide prompt pass, each for one token per
/// block: a thread owns the same eight elements of all four
/// streams, issues every row load before the first use, and keeps the new
/// norm in registers for the next mixer's inject partials.
/// kMoe: HcCombineMoeF16ResKernel<Bf16Bits, true, true, true> with eight slots;
/// `block` and `block_w` are the deferred update of the previous combine.
/// Otherwise HcCombineVec4ResKernel<Bf16Bits, true, true>: `block` is this
/// combine's update, deferred, and `block_w` receives its stream weights.
/// With `inv_rms` the F16 norm rows stay unwritten: the next mixer rebuilds
/// them from the residual and these four factors per token.
/// kHalf: `block` and `shared_out` are F16 rows, not F32.
/// Four elements of a row of floats, or of halves.
template<bool kHalf>
__device__ __forceinline__ float4 LoadRow4(const void* rows, std::size_t at) {
  if constexpr (kHalf)
    return Load4(static_cast<const __half*>(rows) + at);
  else
    return *reinterpret_cast<const float4*>(static_cast<const float*>(rows) +
                                            at);
}

template<bool kMoe, bool kHalf, unsigned kHidden = 2048, unsigned kSlots = 8>
__launch_bounds__(kThreads) __global__
    void HcCombineBf16Kernel(Bf16Bits* res, const __half* expert_out,
                             const float* weights, const void* shared_out,
                             const float* gate, std::uint32_t gate_stride,
                             const void* block, float* block_w,
                             const float* inject, const float* gamma,
                             __half* xn, void* xn_q8, float eps,
                             const float* inject_w, float* inject_out,
                             float* inv_rms) {
  constexpr unsigned kStreams = 4;
  constexpr unsigned kHc = kStreams * kHidden;
  constexpr unsigned kChunks = (kHidden + kThreads * 4 - 1) / (kThreads * 4);
  constexpr unsigned kParts = kChunks;  // inject partials per logit
  // At 2560 the last chunk is live in the first four waves only.
  constexpr bool kPartial = kHidden % (kThreads * 4) != 0;
  const auto dead = [](unsigned i) { return kPartial && i >= kHidden; };
  __shared__ float shared[kStreams][kThreads / 32];
  const std::size_t t = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned wave = tid >> 5U;
  Bf16Bits* const dst = res + t * kHc;

  // Every row this thread needs, before anything waits.
  uint2 expert[kSlots][kChunks];
  float4 update[kChunks];
  float4 gated[kChunks];
  uint2 old[kStreams][kChunks];
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    const unsigned i = (c * kThreads + tid) * 4;
    if (dead(i))
      continue;
    if constexpr (kMoe) {
#pragma unroll
      for (unsigned k = 0; k < kSlots; ++k)
        expert[k][c] = *reinterpret_cast<const uint2*>(
            expert_out + (t * kSlots + k) * kHidden + i);
      gated[c] = LoadRow4<kHalf>(shared_out, t * kHidden + i);
    }
    update[c] = LoadRow4<kHalf>(block, t * kHidden + i);
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
      old[s][c] = *reinterpret_cast<const uint2*>(dst + s * kHidden + i);
  }
  float w[kStreams];
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
    const float* const logit = inject + (t * kStreams + s) * kParts;
    float sum = logit[0] + logit[1];
    if constexpr (kParts == 3)
      sum += logit[2];
    w[s] = 2.0F * SigmoidF(sum / static_cast<float>(kStreams));
  }
  float slot[kSlots];
  float prior[kStreams];
  float g = 0.0F;
  if constexpr (kMoe) {
#pragma unroll
    for (unsigned k = 0; k < kSlots; ++k)
      slot[k] = weights[t * kSlots + k];
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
      prior[s] = block_w[t * kStreams + s];
    g = SigmoidF(gate[t * gate_stride]);
  } else if (tid < kStreams) {
    block_w[t * kStreams + tid] = w[tid];
  }

  float4 v[kStreams][kChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    const unsigned i = (c * kThreads + tid) * 4;
    if (dead(i)) {
#pragma unroll
      for (unsigned s = 0; s < kStreams; ++s)
        v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      continue;
    }
    float4 b = update[c];
    if constexpr (kMoe) {
      b = float4{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
      for (unsigned k = 0; k < kSlots; ++k) {
        const float2 lo =
            __half22float2(__builtin_bit_cast(__half2, expert[k][c].x));
        const float2 hi =
            __half22float2(__builtin_bit_cast(__half2, expert[k][c].y));
        b.x = __fmaf_rn(slot[k], lo.x, b.x);
        b.y = __fmaf_rn(slot[k], lo.y, b.y);
        b.z = __fmaf_rn(slot[k], hi.x, b.z);
        b.w = __fmaf_rn(slot[k], hi.y, b.w);
      }
      b.x += g * gated[c].x;
      b.y += g * gated[c].y;
      b.z += g * gated[c].z;
      b.w += g * gated[c].w;
    }
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
      float4 r = WidenBf16(old[s][c]);
      if constexpr (kMoe) {
        r = float4{__fmaf_rn(update[c].x, prior[s], r.x),
                   __fmaf_rn(update[c].y, prior[s], r.y),
                   __fmaf_rn(update[c].z, prior[s], r.z),
                   __fmaf_rn(update[c].w, prior[s], r.w)};
        // The rounded store the deferred update left out.
        r = RoundRes4<Bf16Bits>(r);
        asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
      }
      const float4 n{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                     r.w + b.w * w[s]};
      if constexpr (kMoe)
        StoreRes4(dst + s * kHidden + i, n);
      ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
      ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
      ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
      ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
      v[s][c] = n;
    }
  }
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
    ss[s] = WaveSum(ss[s]);
    if (lane == 0)
      shared[s][wave] = ss[s];
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
    float total = 0.0F;
    for (unsigned q = 0; q < kThreads / 32; ++q)
      total += shared[s][q];
    scale[s] = rsqrtf(total / static_cast<float>(kHidden) + eps);
  }
  if (inv_rms != nullptr && tid < kStreams)
    inv_rms[t * kStreams + tid] = scale[tid];

  const std::size_t tl = t % kQ8ActTileTokens;
  __half* const norm = xn + t * kHc;
  float4 xh[kChunks][kStreams];
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s) {
#pragma unroll
    for (unsigned c = 0; c < kChunks; ++c) {
      const unsigned i = (c * kThreads + tid) * 4;
      if (dead(i)) {
        xh[c][s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        continue;
      }
      const unsigned e = s * kHidden + i;
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      const float4 n{__fmul_rn(v[s][c].x, __fmul_rn(gm.x, scale[s])),
                     __fmul_rn(v[s][c].y, __fmul_rn(gm.y, scale[s])),
                     __fmul_rn(v[s][c].z, __fmul_rn(gm.z, scale[s])),
                     __fmul_rn(v[s][c].w, __fmul_rn(gm.w, scale[s]))};
      const __half2 lo = __floats2half2_rn(n.x, n.y);
      const __half2 hi = __floats2half2_rn(n.z, n.w);
      if (inv_rms == nullptr)
        *reinterpret_cast<uint2*>(norm + e) = uint2{
            __builtin_bit_cast(unsigned, lo), __builtin_bit_cast(unsigned, hi)};
      xh[c][s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                        __high2float(hi)};
      // Eight lanes hold one 32-wide block: absmax over them, then each lane
      // stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
#pragma unroll
      for (int off = 4; off > 0; off >>= 1)
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto code = [id](float x) {
        return static_cast<unsigned>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(x * id))));
      };
      const unsigned pos = e % 32;  // 0, 4, ..., 28
      std::int8_t* const tile =
          Q8ActTile(xn_q8, kHc / 32, t / kQ8ActTileTokens, e / 32);
      *reinterpret_cast<unsigned*>(tile + (pos >> 4U) * 256 + tl * 16 +
                                   (pos & 15U)) =
          code(n.x) | (code(n.y) << 8) | (code(n.z) << 16) | (code(n.w) << 24);
      if (pos == 0)
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  tl * sizeof(float)) = d;
    }
  }
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c)
    HcInjectPart(xh[c], inject_w, inject_out, shared, t, c, kParts, kHidden);
}

#include "src/models/qwen38_flash_next/kernels/rocm/hc2560.inc"

/// Widens (kNarrow false) or narrows a BF16 residual, four elements per
/// thread; `count` is a multiple of four.
template<typename ResT, bool kNarrow>
__global__ void ResidualCastKernel(const void* src, void* dst,
                                   std::size_t count) {
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x * 4;
  for (std::size_t e =
           (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) *
           4;
       e < count; e += step) {
    if constexpr (kNarrow) {
      StoreRes4(static_cast<ResT*>(dst) + e,
                LoadRes4(static_cast<const float*>(src) + e));
    } else {
      StoreRes4(static_cast<float*>(dst) + e,
                LoadRes4(static_cast<const ResT*>(src) + e));
    }
  }
}

__global__ void SiluScaleKernel(float* x, float scale, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] = SiluF(x[i] * scale);
  }
}

/// SiluScaleKernel over rows of `k` that also quantizes its output for the
/// next projection into Q8_1 rows of `k_padded` (k % 32 == 0, so 32-lane
/// groups are whole and stay within a row).
__global__ void SiluScaleQ8Kernel(float* x, float scale, std::size_t count,
                                  std::uint32_t k, std::uint32_t k_padded,
                                  void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = SiluF(x[i] * scale);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, (i / k) * k_padded + i % k);
}

/// out = silu(gate) * up as F16, four elements per thread.
__global__ void SwigluHalfKernel(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 __half* __restrict__ out, std::size_t count) {
  const std::size_t i =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) * 4;
  if (i + 4 > count) {
    for (std::size_t j = i; j < count; ++j) {
      out[j] = __float2half(SiluF(gate[j]) * up[j]);
    }
    return;
  }
  const float4 g = *reinterpret_cast<const float4*>(gate + i);
  const float4 u = *reinterpret_cast<const float4*>(up + i);
  const __half2 lo = __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
  const __half2 hi = __floats2half2_rn(SiluF(g.z) * u.z, SiluF(g.w) * u.w);
  *reinterpret_cast<__half2*>(out + i) = lo;
  *reinterpret_cast<__half2*>(out + i + 2) = hi;
}

/// silu(gate) * up over rows of `k` elements, written only as the W8A8
/// tiled Q8 layout: four elements per lane, eight lanes per K block.
__global__ void SwigluQ8Kernel(const float* gate, const float* up, void* out_q8,
                               std::size_t n_rows, std::size_t k) {
  const std::size_t chunk =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t chunks_per_row = k / 4;
  const std::size_t row = chunk / chunks_per_row;
  const std::size_t i = (chunk % chunks_per_row) * 4;
  // Rows past the batch still join the wave reduction below.
  const bool live = row < n_rows;
  float4 v{0.0F, 0.0F, 0.0F, 0.0F};
  if (live) {
    const std::size_t idx = (row * k) + i;
    const float4 g = *reinterpret_cast<const float4*>(gate + idx);
    const float4 u = *reinterpret_cast<const float4*>(up + idx);
    v = float4{SiluF(g.x) * u.x, SiluF(g.y) * u.y, SiluF(g.z) * u.z,
               SiluF(g.w) * u.w};
  }
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  if (!live) {
    return;
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tl = row % kQ8ActTileTokens;
  const std::uint32_t pos = static_cast<std::uint32_t>(i % 32);
  std::int8_t* tile = Q8ActTile(out_q8, k / 32, row / kQ8ActTileTokens, i / 32);
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (pos == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

__global__ void SwigluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    gate[i] = SiluF(gate[i]) * up[i];
  }
}

/// SwigluKernel that also writes the result's FP4 GEMV Q8_1 form (codes in
/// qs[i], one scale per 32 in ds[i / 32]) with QuantizeFp4Q8Lane, as the mix
/// epilogue does. count % 32 == 0: whole 32-lane groups are live or not
/// together.
__global__ void SwigluFp4Q8Kernel(float* gate, const float* up,
                                  std::size_t count, std::int8_t* qs,
                                  float* ds) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    const float v = SiluF(gate[i]) * up[i];
    gate[i] = v;
    QuantizeFp4Q8Lane(v, qs, ds, i);
  }
}

__global__ void SigmoidMulKernel(float* x, const float* g, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] *= SigmoidF(g[i]);
  }
}

/// SigmoidMulKernel that also writes x's unpadded Q8_1 rows (count % 32 == 0).
__global__ void SigmoidMulQ8Kernel(float* x, const float* g, std::size_t count,
                                   void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = x[i] * SigmoidF(g[i]);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, i);
}

template<typename T>
__global__ void NarrowKernel(const float* x, T* out, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    out[i] = T(x[i]);
  }
}

/// 16-bit copies (F16 or BF16) of `cols`-wide F32 rows, `pitch` elements
/// apart. A thread takes four neighbours of one row.
template<bool bf16>
__global__ void NarrowRowsKernel(const float* x, std::uint16_t* out,
                                 std::uint32_t rows, std::uint32_t cols,
                                 std::uint32_t pitch) {
  const std::uint32_t c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const std::uint32_t r = blockIdx.y;
  if (c >= cols || r >= rows)
    return;
  const float4 v = *reinterpret_cast<const float4*>(
      x + static_cast<std::size_t>(r) * cols + c);
  const auto pair = [](float a, float b) {
    if constexpr (bf16)
      return Bf16Round(a) | Bf16Round(b) << 16;
    else
      return __builtin_bit_cast(std::uint32_t, __floats2half2_rn(a, b));
  };
  *reinterpret_cast<uint2*>(out + static_cast<std::size_t>(r) * pitch + c) =
      make_uint2(pair(v.x, v.y), pair(v.z, v.w));
}

/// One wave per weight row, kSmallGemmRows rows per block: the row is read
/// once (four consecutive elements per lane per step) while up to eight
/// tokens accumulate in registers, then a wave reduction per token.
constexpr unsigned kSmallGemmRows = 4;
template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false, unsigned kStepsSet = 0>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{blockIdx.y} * tokens * k;
    out += std::size_t{blockIdx.y} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  const auto* wrow =
      static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * row;
  // A lane's steps are loaded kSteps at a time so their reads overlap (one
  // step at a time leaves a decode-sized projection latency-bound); the
  // steps still accumulate one after another, in order.
  constexpr unsigned kSteps =
      kStepsSet != 0 ? kStepsSet : (kWhole || tokens <= 2 ? 4 : 2);
  const std::uint32_t stride = warpSize * 4;
  float acc[tokens] = {};
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    float wv[kSteps][4];
    float xv[kSteps][tokens][4];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if constexpr (kWhole) {
        // Rows of whole passes (k a multiple of stride * kSteps): every step
        // is in range, so the four elements arrive as one load: 16 bytes for
        // F32, 8 bytes for F16/BF16 (widened exactly, as RowElement does).
        if constexpr (type == WeightType::kF32) {
          const float4 w4 = reinterpret_cast<const float4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          wv[st][0] = w4.x;
          wv[st][1] = w4.y;
          wv[st][2] = w4.z;
          wv[st][3] = w4.w;
        } else {
          static_assert(type == WeightType::kF16 || type == WeightType::kBF16);
          const ushort4 h4 = reinterpret_cast<const ushort4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          if constexpr (type == WeightType::kBF16) {
            wv[st][0] = Bf16ToF32(h4.x);
            wv[st][1] = Bf16ToF32(h4.y);
            wv[st][2] = Bf16ToF32(h4.z);
            wv[st][3] = Bf16ToF32(h4.w);
          } else {
            wv[st][0] = __half2float(__ushort_as_half(h4.x));
            wv[st][1] = __half2float(__ushort_as_half(h4.y));
            wv[st][2] = __half2float(__ushort_as_half(h4.z));
            wv[st][3] = __half2float(__ushort_as_half(h4.w));
          }
        }
#pragma unroll
        for (unsigned j = 0; j < tokens; ++j) {
          const float4 x4 = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(j) * k)[i0 / 4];
          xv[st][j][0] = x4.x;
          xv[st][j][1] = x4.y;
          xv[st][j][2] = x4.z;
          xv[st][j][3] = x4.w;
        }
        continue;
      }
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        wv[st][r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float* xr = x + static_cast<std::size_t>(j) * k + i0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          xv[st][j][r] = i0 + r < k ? xr[r] : 0.0f;
        }
      }
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if (!kWhole && i0 >= k) {
        break;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        if constexpr (kWhole) {
          // The bounds-checked path compiles acc + dot to one FMA chain
          // from acc in element order; spelled out so it cannot reassociate.
          float a = acc[j];
#pragma unroll
          for (unsigned r = 0; r < 4; ++r) {
            a = __builtin_fmaf(wv[st][r], xv[st][j][r], a);
          }
          acc[j] = Materialize(a);
          continue;
        }
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          dot += wv[st][r] * xv[st][j][r];
        }
        acc[j] = Materialize(acc[j] + dot);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

/// BF16 rows of a long reduction over few output rows (Qwen4's 8192-wide
/// hyper-connection down projections: 256 rows): kSplit waves share a row,
/// each over its own contiguous quarter in element order, then one fixed-order
/// sum of their totals. Four times the waves of the one-wave-per-row kernel.
template<unsigned tokens, unsigned kSplit, bool kF16 = false>
__launch_bounds__(kSplit * 32) __global__
    void Bf16SplitGemvKernel(const std::uint16_t* __restrict__ w,
                             const float* __restrict__ x,
                             float* __restrict__ out, std::uint32_t m,
                             std::uint32_t k) {
  __shared__ float part[kSplit][tokens];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t span = k / kSplit;
  const std::uint32_t k0 = wave * span;
  const std::uint16_t* wrow = w + static_cast<std::size_t>(row) * k;
  constexpr unsigned kSteps = 4;
  constexpr std::uint32_t kStride = 32 * 4;
  float acc[tokens] = {};
  for (std::uint32_t base = k0 + lane * 4; base < k0 + span;
       base += kStride * kSteps) {
    ushort4 h[kSteps];
    float4 xv[kSteps][tokens];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = base + st * kStride;
      h[st] = *reinterpret_cast<const ushort4*>(wrow + i0);
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j)
        xv[st][j] = *reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(j) * k + i0);
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const auto widen = [](std::uint16_t v) {
        if constexpr (kF16)
          return __half2float(__ushort_as_half(v));
        else
          return Bf16ToF32(v);
      };
      const float w0 = widen(h[st].x), w1 = widen(h[st].y), w2 = widen(h[st].z),
                  w3 = widen(h[st].w);
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        float a = acc[j];
        a = __builtin_fmaf(w0, xv[st][j].x, a);
        a = __builtin_fmaf(w1, xv[st][j].y, a);
        a = __builtin_fmaf(w2, xv[st][j].z, a);
        a = __builtin_fmaf(w3, xv[st][j].w, a);
        acc[j] = Materialize(a);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0)
      part[wave][j] = total;
  }
  __syncthreads();
  if (threadIdx.x < tokens) {
    float sum = 0.0f;
#pragma unroll
    for (unsigned q = 0; q < kSplit; ++q)
      sum += part[q][threadIdx.x];
    out[static_cast<std::size_t>(threadIdx.x) * m + row] = sum;
  }
}

/// Qwen4 decode mixer down projection (BF16, k a multiple of 8192): four
/// waves per output row, each over a contiguous quarter with 16-byte weight
/// loads (eight BF16) all issued before the FMA chain, then a fixed-order
/// sum of the four wave totals.
template<unsigned tokens>
__launch_bounds__(128) __global__
    void HcBf16DownKernel(const std::uint16_t* __restrict__ w,
                          const float* __restrict__ x, float* __restrict__ out,
                          std::uint32_t m, std::uint32_t k) {
  __shared__ float part[4][tokens];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t span = k / 4;
  const std::uint16_t* wrow = w + static_cast<std::size_t>(row) * k;
  constexpr unsigned kLoads = tokens <= 2 ? 8 : 4;
  float acc[tokens] = {};
  for (std::uint32_t base = wave * span + lane * 8; base < (wave + 1) * span;
       base += 256 * kLoads) {
    uint4 h[kLoads];
#pragma unroll
    for (unsigned st = 0; st < kLoads; ++st)
      h[st] = *reinterpret_cast<const uint4*>(wrow + base + st * 256);
#pragma unroll
    for (unsigned st = 0; st < kLoads; ++st) {
      const std::uint32_t i0 = base + st * 256;
      const std::uint32_t words[4] = {h[st].x, h[st].y, h[st].z, h[st].w};
      float wv[8];
#pragma unroll
      for (unsigned e = 0; e < 4; ++e) {
        wv[2 * e] = Bf16ToF32(static_cast<std::uint16_t>(words[e] & 0xFFFFu));
        wv[2 * e + 1] = Bf16ToF32(static_cast<std::uint16_t>(words[e] >> 16));
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float* xr = x + static_cast<std::size_t>(j) * k + i0;
        const float4 a = *reinterpret_cast<const float4*>(xr);
        const float4 b = *reinterpret_cast<const float4*>(xr + 4);
        float v = acc[j];
        v = __builtin_fmaf(wv[0], a.x, v);
        v = __builtin_fmaf(wv[1], a.y, v);
        v = __builtin_fmaf(wv[2], a.z, v);
        v = __builtin_fmaf(wv[3], a.w, v);
        v = __builtin_fmaf(wv[4], b.x, v);
        v = __builtin_fmaf(wv[5], b.y, v);
        v = __builtin_fmaf(wv[6], b.z, v);
        v = __builtin_fmaf(wv[7], b.w, v);
        acc[j] = Materialize(v);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0)
      part[wave][j] = total;
  }
  __syncthreads();
  if (threadIdx.x < tokens) {
    const float sum =
        ((part[0][threadIdx.x] + part[1][threadIdx.x]) + part[2][threadIdx.x]) +
        part[3][threadIdx.x];
    out[static_cast<std::size_t>(threadIdx.x) * m + row] = sum;
  }
}

/// Qwen4 decode mixer up projection (BF16, rank 256) with the SiluScale of
/// its input folded in: a lane holds eight activated inputs per token and
/// reads eight weights of each of kRows rows with one 16-byte load, all rows'
/// loads in flight before the sums.
template<unsigned tokens, unsigned kRows>
__launch_bounds__(128) __global__
    void HcBf16UpSiluKernel(const std::uint16_t* __restrict__ w,
                            const float* __restrict__ lo, float scale,
                            float* __restrict__ out, std::uint32_t m) {
  constexpr std::uint32_t kRank = 256;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  const std::uint32_t row0 = (blockIdx.x * 4 + wave) * kRows;
  if (row0 >= m)
    return;
  float xs[tokens][8];
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float* xr = lo + static_cast<std::size_t>(j) * kRank + lane * 8;
    const float4 a = *reinterpret_cast<const float4*>(xr);
    const float4 b = *reinterpret_cast<const float4*>(xr + 4);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (unsigned e = 0; e < 8; ++e)
      xs[j][e] = SiluF(v[e] * scale);
  }
  uint4 h[kRows];
#pragma unroll
  for (unsigned r = 0; r < kRows; ++r) {
    const std::uint32_t row = min(row0 + r, m - 1);
    h[r] = *reinterpret_cast<const uint4*>(
        w + static_cast<std::size_t>(row) * kRank + lane * 8);
  }
#pragma unroll
  for (unsigned r = 0; r < kRows; ++r) {
    const std::uint32_t words[4] = {h[r].x, h[r].y, h[r].z, h[r].w};
    float wv[8];
#pragma unroll
    for (unsigned e = 0; e < 4; ++e) {
      wv[2 * e] = Bf16ToF32(static_cast<std::uint16_t>(words[e] & 0xFFFFu));
      wv[2 * e + 1] = Bf16ToF32(static_cast<std::uint16_t>(words[e] >> 16));
    }
#pragma unroll
    for (unsigned j = 0; j < tokens; ++j) {
      float v = 0.0f;
#pragma unroll
      for (unsigned e = 0; e < 8; ++e)
        v = __builtin_fmaf(wv[e], xs[j][e], v);
      const float total = WaveSum(v);
      if (lane == 0 && row0 + r < m)
        out[static_cast<std::size_t>(j) * m + row0 + r] = total;
    }
  }
}

__global__ void PleGateKernel(const float* key_n, const float* query_n,
                              const float* value, float* gated,
                              std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float dot = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dot += key_n[base + i] * query_n[base + i];
  }
  dot = BlockSum(dot, shared);
  const float sc = dot * rsqrtf(static_cast<float>(hidden));
  const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
  const float sign = sc < 0.0f ? -1.0f : (sc > 0.0f ? 1.0f : 0.0f);
  const float gate = SigmoidF(sign * mag);
  const float* v = value + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    gated[base + i] = v[i] * gate;
  }
}

__global__ void PleConvKernel(const float* in, const float* w,
                              const float* history, float* out,
                              std::uint32_t n_tokens, std::uint32_t channels,
                              std::uint32_t kernel, std::uint32_t dilation,
                              std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t) -
        static_cast<std::int32_t>((kernel - 1 - k) * dilation);
    const float v =
        src_t >= 0
            ? in[static_cast<std::size_t>(src_t) * channels + c]
            : history[static_cast<std::size_t>(hist + src_t) * channels + c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// New history row j is row (n_tokens + j) of [history ; in].
__global__ void HistoryShiftKernel(const float* in, std::uint32_t in_stride,
                                   const float* history, float* scratch,
                                   std::uint32_t n_tokens,
                                   std::uint32_t channels, std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(hist) * channels) {
    return;
  }
  const std::uint32_t j = idx / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = n_tokens + j;
  scratch[idx] = src < hist
                     ? history[static_cast<std::size_t>(src) * channels + c]
                     : in[static_cast<std::size_t>(src - hist) * in_stride + c];
}

__global__ void PleInjectKernel(float* res, const float* gated,
                                const float* conv, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    res[i] += gated[i] + conv[i];
  }
}

/// L2-normalizes the convolved q and k of one (token, key head) into the
/// packed [t][kh][d] buffers the recurrence streams from, so the serial loop
/// carries no block-wide reductions. One wave per (token, head) row.
constexpr unsigned kGdnDim = 128;
template<bool kBatch>
__global__ void GdnPrepKernel(const float* conv_out, float* qn, float* kn,
                              std::uint32_t n_rows, std::uint32_t k_heads,
                              std::uint32_t channels, float eps,
                              const GdnBatchItem* batch, std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    n_rows = item.n_tokens * k_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  const std::uint32_t t = row / k_heads;
  const std::uint32_t kh = row % k_heads;
  const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
  const std::uint32_t per_lane = d / warpSize;
  float qv[d / 32];
  float kv[d / 32];
  float qs = 0.0f;
  float ks = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    qv[r] = conv[kh * d + i];
    kv[r] = conv[k_heads * d + kh * d + i];
    qs += qv[r] * qv[r];
    ks += kv[r] * kv[r];
  }
  qs = rsqrtf(WaveSum(qs) + eps);
  ks = rsqrtf(WaveSum(ks) + eps);
  float* q_out = qn + static_cast<std::size_t>(row) * d;
  float* k_out = kn + static_cast<std::size_t>(row) * d;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    q_out[i] = qv[r] * qs;
    k_out[i] = kv[r] * ks;
  }
}

__global__ void GdnPrepKqKernel(const float* conv_out, float* scales,
                                std::uint32_t n_tokens, std::uint32_t k_heads,
                                std::uint32_t channels, float eps) {
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t kh = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (t >= n_tokens || kh >= k_heads) {
    return;
  }
  const float* row = conv_out + static_cast<std::size_t>(t) * channels;
  const auto* q = reinterpret_cast<const float4*>(row + kh * d);
  const auto* k = reinterpret_cast<const float4*>(row + (k_heads + kh) * d);
  const float4 q4 = q[lane];
  const float4 k4 = k[lane];
  float qs = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
  float ks = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
  float kq = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    qs += XorLane(qs, offset);
    ks += XorLane(ks, offset);
    kq += XorLane(kq, offset);
  }
  if (lane == 0) {
    float* dst = scales + (static_cast<std::size_t>(t) * k_heads + kh) * 3;
    dst[0] = rsqrtf(ks + eps);
    dst[1] = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
    dst[2] = kq;
  }
}

__global__ void GdnPrepAbKernel(const float* alpha_beta, const float* a,
                                const float* dt, float* ab, std::size_t count,
                                std::uint32_t v_heads) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const std::uint32_t h = i % v_heads;
  const std::size_t t = i / v_heads;
  const float alpha = alpha_beta[t * 2 * v_heads + h];
  const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
  ab[i * 2] = __expf(a[h] * SoftplusF(alpha + dt[h]));
  ab[i * 2 + 1] = SigmoidF(beta);
}

template<int kMask>
__device__ __forceinline__ float GdnXorAddDpp(float x) {
  const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                            0x160 | kMask, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
}

__device__ __forceinline__ void GdnRowReduce(float& u, float& p) {
  u = GdnXorAddDpp<1>(u);
  p = GdnXorAddDpp<1>(p);
  u = GdnXorAddDpp<2>(u);
  p = GdnXorAddDpp<2>(p);
}

/// Qwen row-split recurrence specialized to the model's 128x128 state. Four
/// lanes own the 32-key slices of a row, eight row groups share a wave and
/// each lane carries kRows state rows. The q/k slices of a token are read from
/// LDS once per lane and applied to all of its rows: with one row per lane
/// the kernel re-read the same 16 float4 for every row and saturated LDS
/// bandwidth. Every row keeps its original per-lane summation order and
/// DPP reduction. A block of kWaves waves covers 8 * kRows * kWaves rows of one
/// head. The block stages four tokens at a time through LDS and keeps three
/// such windows of loads in flight, one window ahead of the one being
/// committed (the conv output is far larger than the caches).
constexpr int kGdnWindow = 4;
constexpr int kGdnWindowsAhead = 3;
constexpr int kGdnRows = 2;   // state rows per lane
constexpr int kGdnWaves = 4;  // waves per block
constexpr int kGdnRowSplitRowsPerBlock = 8 * kGdnRows * kGdnWaves;

template<bool kFuse76>
__launch_bounds__(kGdnWaves * 32) __global__
    void GdnRowSplitKernel(const float* conv_out, const float* scales,
                           const float* ab, float* state, float* raw,
                           std::uint32_t n_tokens, std::uint32_t k_heads,
                           std::uint32_t v_heads, GdnCheckpoint checkpoint,
                           GdnCheckpoint checkpoint2, float eps) {
  constexpr int kRows = kGdnRows;
  constexpr int kWaves = kGdnWaves;
  constexpr int d = kGdnDim;
  constexpr int kThreadsPerBlock = kWaves * 32;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kRowsPerBlock = kRowsPerWave * kWaves;
  constexpr int kW = kGdnWindow;
  constexpr int kQkChunks = kW * (d / 4) * 2;  // q and k float4 per window
  constexpr int kQkPerThread = kQkChunks / kThreadsPerBlock;
  constexpr int kVChunks = kW * kRowsPerBlock;
  constexpr int kVPerThread = kVChunks / kThreadsPerBlock;
  static_assert(kQkChunks % kThreadsPerBlock == 0);
  static_assert(kVChunks % kThreadsPerBlock == 0);
  static_assert(kW * 5 <= kThreadsPerBlock, "scales and decays per window");
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;

  // Row rr of this thread's lane within the block.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // Two window slots: q and k rows, the block's v rows, the three scales
  // and two decays per token.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float s_v[2][kW][kRowsPerBlock];
  __shared__ float s_misc[2][kW][5];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
    const auto* state4 = reinterpret_cast<const float4*>(
        state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = state4[vec0 + i];
    }
  }

  // Window loads: chunk c of the q/k plane is (q or k, token, float4 index),
  // laid out so a token's 128 floats are 32 consecutive chunks.
  const float* qk_src[kQkPerThread];
  int qk_tok[kQkPerThread];
  int qk_which[kQkPerThread];
  int qk_slot[kQkPerThread];
#pragma unroll
  for (int j = 0; j < kQkPerThread; ++j) {
    const int c = tid + j * kThreadsPerBlock;
    qk_which[j] = c >> 7;
    qk_tok[j] = (c >> 5) & 3;
    const int qk_vec = c & 31;
    qk_src[j] =
        conv_out + (qk_which[j] == 0 ? kh : k_heads + kh) * d + (qk_vec * 4);
    // A token's 32 float4 are stored [i][segment] so the four segments of
    // a row's lanes read adjacent 16-byte chunks.
    qk_slot[j] = ((qk_vec % kVec) * kLanesPerRow) + (qk_vec / kVec);
  }
  const float* v_src[kVPerThread];
  int v_tok[kVPerThread];
  int v_row[kVPerThread];
#pragma unroll
  for (int j = 0; j < kVPerThread; ++j) {
    const int e = tid + j * kThreadsPerBlock;
    v_tok[j] = e / kRowsPerBlock;
    v_row[j] = e % kRowsPerBlock;
    v_src[j] = conv_out + 2 * k_heads * d + h * d + blockIdx.x * kRowsPerBlock +
               v_row[j];
  }
  // Qwen4 can form the three Q/K scalars from the vector loads below.
  // Only the two alpha/beta columns then need a global memory read.
  constexpr int misc76 = kFuse76 ? 2 : 5;
  const int m_tok = tid / misc76;
  const int m_idx = kFuse76 ? 3 + (tid & 1) : tid % 5;
  const float* m_src =
      m_idx < 3 ? scales + kh * 3 + m_idx : ab + h * 2 + (m_idx - 3);
  const std::size_t m_stride = m_idx < 3 ? k_heads * 3 : v_heads * 2;

  // Three windows of loads in flight, as named registers (a ring array
  // lands in scratch).
  // Two named q/k vectors: an array of them stayed in private memory
  // (112 B of scratch, reloaded every window).
  static_assert(kQkPerThread == 2, "named q/k window vectors");
  struct Window {
    float4 qk0;
    float4 qk1;
    float v[kVPerThread];
    float m;
  };
  Window r0;
  Window r1;
  Window r2;
  const auto load_window = [&](int w, Window& r) {
    const int last = static_cast<int>(n_tokens) - 1;
    const auto qk_row = [&](int j) {
      const int t_qk = min((w * kW) + qk_tok[j], last);
      return *reinterpret_cast<const float4*>(
          qk_src[j] + static_cast<std::size_t>(t_qk) * channels);
    };
    r.qk0 = qk_row(0);
    r.qk1 = qk_row(1);
#pragma unroll
    for (int j = 0; j < kVPerThread; ++j) {
      const int t_v = min((w * kW) + v_tok[j], last);
      r.v[j] = v_src[j][static_cast<std::size_t>(t_v) * channels];
    }
    if (tid < misc76 * kW) {
      const int t_m = min((w * kW) + m_tok, last);
      r.m = m_src[static_cast<std::size_t>(t_m) * m_stride];
    }
  };
  const auto commit_window = [&](const Window& r, int lds) {
    if constexpr (kFuse76) {
      // Each wave owns exactly one token's q and k float4 vectors in
      // GdnPrepKqKernel order. The existing barrier publishes the results.
      static_assert(kWaves == kW && kW == 4 && kQkPerThread == 2 && d == 128);
      const float4 q4 = r.qk0;
      const float4 k4 = r.qk1;
      // GDN80. Reproduce GdnPrepKqKernel on gfx1151 even where loop
      // unrolling and fast math otherwise choose different FMA seeds.
      const auto dot80 = [](float4 a, float4 b) {
        float v = Materialize(a.x * b.x);
        v = __builtin_fmaf(a.y, b.y, v);
        v = __builtin_fmaf(a.z, b.z, v);
        return __builtin_fmaf(a.w, b.w, v);
      };
      float qs = dot80(q4, q4);
      float ks = dot80(k4, k4);
      float kq = dot80(k4, q4);
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset >>= 1) {
        qs += XorLane(qs, offset);
        ks += XorLane(ks, offset);
        kq += XorLane(kq, offset);
      }
      // Round the final XOR sum before adding epsilon, as in PrepKq.
      ks = Materialize(ks);
      qs = Materialize(qs);
      if (lane == 0) {
        s_misc[lds][wave][0] = rsqrtf(ks + eps);
        s_misc[lds][wave][1] = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
        s_misc[lds][wave][2] = kq;
      }
    }
    s_qk[lds][qk_which[0]][qk_tok[0]][qk_slot[0]] = r.qk0;
    s_qk[lds][qk_which[1]][qk_tok[1]][qk_slot[1]] = r.qk1;
#pragma unroll
    for (int j = 0; j < kVPerThread; ++j) {
      s_v[lds][v_tok[j]][v_row[j]] = r.v[j];
    }
    if (tid < misc76 * kW) {
      s_misc[lds][m_tok][m_idx] = r.m;
    }
  };

  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;
  load_window(0, r0);
  if (n_windows > 1) {
    load_window(1, r1);
  }
  if (n_windows > 2) {
    load_window(2, r2);
  }
  commit_window(r0, 0);
  __syncthreads();
  float* out_base = raw + h * d;
  // `cur` held window w (committed already) and takes window w + 3;
  // `next` holds window w + 1, committed after this window's tokens.
#if defined(__gfx1151__)
  // The token body in hand-allocated dual-issue instructions: register
  // allocation leaves three quarters of these FMAs unpaired, and this kernel
  // is limited by instruction issue. Every chain keeps its operations in
  // their order: decay, then u and p over keys 0..31, then the state update.
  // Banks: state element e is reg % 4 == e, key e + 1, query e + 2.
  using GdnRows = __attribute__((ext_vector_type(32))) float;
  static_assert(kRows == 2 && kVec == 8 && kW == 4 && d == 128);
  GdnRows s0;
  GdnRows s1;
  __builtin_memcpy(&s0, s[0], sizeof(s0));
  __builtin_memcpy(&s1, s[1], sizeof(s1));
  const auto qk_base = static_cast<std::uint32_t>(
      reinterpret_cast<std::uintptr_t>(&s_qk[0][0][0][segment]));
#endif
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    if (w + kGdnWindowsAhead < n_windows) {
      load_window(w + kGdnWindowsAhead, cur);
    }
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
#if defined(__gfx1151__)
      const float decay = s_misc[lds][tl][3];
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
      const std::uint32_t qk_addr = qk_base + lds * 4096U + tl * 512U;
      GdnRows kc_rows;
      GdnRows q_rows;
      float u0;
      float p0;
      float u1;
      float p1;
      asm volatile(
          "ds_load_b128 v[162:165], %[a], offset:0\n"
          "ds_load_b128 v[129:132], %[a], offset:2048\n"
          "ds_load_b128 v[166:169], %[a], offset:64\n"
          "ds_load_b128 v[133:136], %[a], offset:2112\n"
          "ds_load_b128 v[170:173], %[a], offset:128\n"
          "ds_load_b128 v[137:140], %[a], offset:2176\n"
          "ds_load_b128 v[174:177], %[a], offset:192\n"
          "ds_load_b128 v[141:144], %[a], offset:2240\n"
          "ds_load_b128 v[178:181], %[a], offset:256\n"
          "ds_load_b128 v[145:148], %[a], offset:2304\n"
          "ds_load_b128 v[182:185], %[a], offset:320\n"
          "ds_load_b128 v[149:152], %[a], offset:2368\n"
          "ds_load_b128 v[186:189], %[a], offset:384\n"
          "ds_load_b128 v[153:156], %[a], offset:2432\n"
          "ds_load_b128 v[190:193], %[a], offset:448\n"
          "ds_load_b128 v[157:160], %[a], offset:2496\n"
          "v_dual_mul_f32 v64, v198, v64 :: v_dual_mul_f32 v97, v97, v198\n"
          "v_dual_mul_f32 v65, v198, v65 :: v_dual_mul_f32 v96, v96, v198\n"
          "v_dual_mul_f32 v66, v196, v66 :: v_dual_mul_f32 v99, v99, v196\n"
          "v_dual_mul_f32 v67, v196, v67 :: v_dual_mul_f32 v98, v98, v196\n"
          "v_dual_mul_f32 v68, v198, v68 :: v_dual_mul_f32 v101, v101, v198\n"
          "v_dual_mul_f32 v69, v198, v69 :: v_dual_mul_f32 v100, v100, v198\n"
          "v_dual_mul_f32 v70, v196, v70 :: v_dual_mul_f32 v103, v103, v196\n"
          "v_dual_mul_f32 v71, v196, v71 :: v_dual_mul_f32 v102, v102, v196\n"
          "v_dual_mul_f32 v72, v198, v72 :: v_dual_mul_f32 v105, v105, v198\n"
          "v_dual_mul_f32 v73, v198, v73 :: v_dual_mul_f32 v104, v104, v198\n"
          "v_dual_mul_f32 v74, v196, v74 :: v_dual_mul_f32 v107, v107, v196\n"
          "v_dual_mul_f32 v75, v196, v75 :: v_dual_mul_f32 v106, v106, v196\n"
          "v_dual_mul_f32 v76, v198, v76 :: v_dual_mul_f32 v109, v109, v198\n"
          "v_dual_mul_f32 v77, v198, v77 :: v_dual_mul_f32 v108, v108, v198\n"
          "v_dual_mul_f32 v78, v196, v78 :: v_dual_mul_f32 v111, v111, v196\n"
          "v_dual_mul_f32 v79, v196, v79 :: v_dual_mul_f32 v110, v110, v196\n"
          "v_dual_mul_f32 v80, v198, v80 :: v_dual_mul_f32 v113, v113, v198\n"
          "v_dual_mul_f32 v81, v198, v81 :: v_dual_mul_f32 v112, v112, v198\n"
          "v_dual_mul_f32 v82, v196, v82 :: v_dual_mul_f32 v115, v115, v196\n"
          "v_dual_mul_f32 v83, v196, v83 :: v_dual_mul_f32 v114, v114, v196\n"
          "v_dual_mul_f32 v84, v198, v84 :: v_dual_mul_f32 v117, v117, v198\n"
          "v_dual_mul_f32 v85, v198, v85 :: v_dual_mul_f32 v116, v116, v198\n"
          "v_dual_mul_f32 v86, v196, v86 :: v_dual_mul_f32 v119, v119, v196\n"
          "v_dual_mul_f32 v87, v196, v87 :: v_dual_mul_f32 v118, v118, v196\n"
          "v_dual_mul_f32 v88, v198, v88 :: v_dual_mul_f32 v121, v121, v198\n"
          "v_dual_mul_f32 v89, v198, v89 :: v_dual_mul_f32 v120, v120, v198\n"
          "v_dual_mul_f32 v90, v196, v90 :: v_dual_mul_f32 v123, v123, v196\n"
          "v_dual_mul_f32 v91, v196, v91 :: v_dual_mul_f32 v122, v122, v196\n"
          "v_dual_mul_f32 v92, v198, v92 :: v_dual_mul_f32 v125, v125, v198\n"
          "v_dual_mul_f32 v93, v198, v93 :: v_dual_mul_f32 v124, v124, v198\n"
          "v_dual_mul_f32 v94, v196, v94 :: v_dual_mul_f32 v127, v127, v196\n"
          "v_dual_mul_f32 v95, v196, v95 :: v_dual_mul_f32 v126, v126, v196\n"
          "s_waitcnt lgkmcnt(14)\n"
          "v_dual_mul_f32 v200, v64, v129 :: v_dual_mul_f32 v201, v162, v64\n"
          "v_dual_mul_f32 v202, v96, v129 :: v_dual_mul_f32 v203, v162, v96\n"
          "v_dual_fmac_f32 v200, v65, v130 :: v_dual_fmac_f32 v201, v163, v65\n"
          "v_dual_fmac_f32 v202, v97, v130 :: v_dual_fmac_f32 v203, v163, v97\n"
          "v_dual_fmac_f32 v200, v66, v131 :: v_dual_fmac_f32 v201, v164, v66\n"
          "v_dual_fmac_f32 v202, v98, v131 :: v_dual_fmac_f32 v203, v164, v98\n"
          "v_dual_fmac_f32 v200, v67, v132 :: v_dual_fmac_f32 v201, v165, v67\n"
          "v_dual_fmac_f32 v202, v99, v132 :: v_dual_fmac_f32 v203, v165, v99\n"
          "s_waitcnt lgkmcnt(12)\n"
          "v_dual_fmac_f32 v200, v68, v133 :: v_dual_fmac_f32 v201, v166, v68\n"
          "v_dual_fmac_f32 v202, v100, v133 :: v_dual_fmac_f32 v203, v166, "
          "v100\n"
          "v_dual_fmac_f32 v200, v69, v134 :: v_dual_fmac_f32 v201, v167, v69\n"
          "v_dual_fmac_f32 v202, v101, v134 :: v_dual_fmac_f32 v203, v167, "
          "v101\n"
          "v_dual_fmac_f32 v200, v70, v135 :: v_dual_fmac_f32 v201, v168, v70\n"
          "v_dual_fmac_f32 v202, v102, v135 :: v_dual_fmac_f32 v203, v168, "
          "v102\n"
          "v_dual_fmac_f32 v200, v71, v136 :: v_dual_fmac_f32 v201, v169, v71\n"
          "v_dual_fmac_f32 v202, v103, v136 :: v_dual_fmac_f32 v203, v169, "
          "v103\n"
          "s_waitcnt lgkmcnt(10)\n"
          "v_dual_fmac_f32 v200, v72, v137 :: v_dual_fmac_f32 v201, v170, v72\n"
          "v_dual_fmac_f32 v202, v104, v137 :: v_dual_fmac_f32 v203, v170, "
          "v104\n"
          "v_dual_fmac_f32 v200, v73, v138 :: v_dual_fmac_f32 v201, v171, v73\n"
          "v_dual_fmac_f32 v202, v105, v138 :: v_dual_fmac_f32 v203, v171, "
          "v105\n"
          "v_dual_fmac_f32 v200, v74, v139 :: v_dual_fmac_f32 v201, v172, v74\n"
          "v_dual_fmac_f32 v202, v106, v139 :: v_dual_fmac_f32 v203, v172, "
          "v106\n"
          "v_dual_fmac_f32 v200, v75, v140 :: v_dual_fmac_f32 v201, v173, v75\n"
          "v_dual_fmac_f32 v202, v107, v140 :: v_dual_fmac_f32 v203, v173, "
          "v107\n"
          "s_waitcnt lgkmcnt(8)\n"
          "v_dual_fmac_f32 v200, v76, v141 :: v_dual_fmac_f32 v201, v174, v76\n"
          "v_dual_fmac_f32 v202, v108, v141 :: v_dual_fmac_f32 v203, v174, "
          "v108\n"
          "v_dual_fmac_f32 v200, v77, v142 :: v_dual_fmac_f32 v201, v175, v77\n"
          "v_dual_fmac_f32 v202, v109, v142 :: v_dual_fmac_f32 v203, v175, "
          "v109\n"
          "v_dual_fmac_f32 v200, v78, v143 :: v_dual_fmac_f32 v201, v176, v78\n"
          "v_dual_fmac_f32 v202, v110, v143 :: v_dual_fmac_f32 v203, v176, "
          "v110\n"
          "v_dual_fmac_f32 v200, v79, v144 :: v_dual_fmac_f32 v201, v177, v79\n"
          "v_dual_fmac_f32 v202, v111, v144 :: v_dual_fmac_f32 v203, v177, "
          "v111\n"
          "s_waitcnt lgkmcnt(6)\n"
          "v_dual_fmac_f32 v200, v80, v145 :: v_dual_fmac_f32 v201, v178, v80\n"
          "v_dual_fmac_f32 v202, v112, v145 :: v_dual_fmac_f32 v203, v178, "
          "v112\n"
          "v_dual_fmac_f32 v200, v81, v146 :: v_dual_fmac_f32 v201, v179, v81\n"
          "v_dual_fmac_f32 v202, v113, v146 :: v_dual_fmac_f32 v203, v179, "
          "v113\n"
          "v_dual_fmac_f32 v200, v82, v147 :: v_dual_fmac_f32 v201, v180, v82\n"
          "v_dual_fmac_f32 v202, v114, v147 :: v_dual_fmac_f32 v203, v180, "
          "v114\n"
          "v_dual_fmac_f32 v200, v83, v148 :: v_dual_fmac_f32 v201, v181, v83\n"
          "v_dual_fmac_f32 v202, v115, v148 :: v_dual_fmac_f32 v203, v181, "
          "v115\n"
          "s_waitcnt lgkmcnt(4)\n"
          "v_dual_fmac_f32 v200, v84, v149 :: v_dual_fmac_f32 v201, v182, v84\n"
          "v_dual_fmac_f32 v202, v116, v149 :: v_dual_fmac_f32 v203, v182, "
          "v116\n"
          "v_dual_fmac_f32 v200, v85, v150 :: v_dual_fmac_f32 v201, v183, v85\n"
          "v_dual_fmac_f32 v202, v117, v150 :: v_dual_fmac_f32 v203, v183, "
          "v117\n"
          "v_dual_fmac_f32 v200, v86, v151 :: v_dual_fmac_f32 v201, v184, v86\n"
          "v_dual_fmac_f32 v202, v118, v151 :: v_dual_fmac_f32 v203, v184, "
          "v118\n"
          "v_dual_fmac_f32 v200, v87, v152 :: v_dual_fmac_f32 v201, v185, v87\n"
          "v_dual_fmac_f32 v202, v119, v152 :: v_dual_fmac_f32 v203, v185, "
          "v119\n"
          "s_waitcnt lgkmcnt(2)\n"
          "v_dual_fmac_f32 v200, v88, v153 :: v_dual_fmac_f32 v201, v186, v88\n"
          "v_dual_fmac_f32 v202, v120, v153 :: v_dual_fmac_f32 v203, v186, "
          "v120\n"
          "v_dual_fmac_f32 v200, v89, v154 :: v_dual_fmac_f32 v201, v187, v89\n"
          "v_dual_fmac_f32 v202, v121, v154 :: v_dual_fmac_f32 v203, v187, "
          "v121\n"
          "v_dual_fmac_f32 v200, v90, v155 :: v_dual_fmac_f32 v201, v188, v90\n"
          "v_dual_fmac_f32 v202, v122, v155 :: v_dual_fmac_f32 v203, v188, "
          "v122\n"
          "v_dual_fmac_f32 v200, v91, v156 :: v_dual_fmac_f32 v201, v189, v91\n"
          "v_dual_fmac_f32 v202, v123, v156 :: v_dual_fmac_f32 v203, v189, "
          "v123\n"
          "s_waitcnt lgkmcnt(0)\n"
          "v_dual_fmac_f32 v200, v92, v157 :: v_dual_fmac_f32 v201, v190, v92\n"
          "v_dual_fmac_f32 v202, v124, v157 :: v_dual_fmac_f32 v203, v190, "
          "v124\n"
          "v_dual_fmac_f32 v200, v93, v158 :: v_dual_fmac_f32 v201, v191, v93\n"
          "v_dual_fmac_f32 v202, v125, v158 :: v_dual_fmac_f32 v203, v191, "
          "v125\n"
          "v_dual_fmac_f32 v200, v94, v159 :: v_dual_fmac_f32 v201, v192, v94\n"
          "v_dual_fmac_f32 v202, v126, v159 :: v_dual_fmac_f32 v203, v192, "
          "v126\n"
          "v_dual_fmac_f32 v200, v95, v160 :: v_dual_fmac_f32 v201, v193, v95\n"
          "v_dual_fmac_f32 v202, v127, v160 :: v_dual_fmac_f32 v203, v193, "
          "v127\n"
          : "+{v[64:95]}"(s0), "+{v[96:127]}"(s1), "=&{v[129:160]}"(kc_rows),
            "=&{v[162:193]}"(q_rows), "=&{v200}"(u0), "=&{v201}"(p0),
            "=&{v202}"(u1), "=&{v203}"(p1)
          : [a] "v"(qk_addr), "{v196}"(decay), "{v198}"(decay)
          : "memory");
      (void)q_rows;
      GdnRowReduce(u0, p0);
      GdnRowReduce(u1, p1);
      float update0;
      float update1;
      const auto row_out = [&](int rr, float u, float p, float& update) {
        // (v - u * inv_k) * beta with the product fused into the subtract.
        float delta =
            __builtin_fmaf(-u, inv_k, s_v[lds][tl][row_local(rr)]) * beta;
        // Keeps fast-math from folding beta * inv_k across the two products.
        asm volatile("" : "+v"(delta));
        update = delta * inv_k;
        if (segment == 0) {
          out_base[blockIdx.x * kRowsPerBlock + row_local(rr)] =
              __builtin_fmaf(kq, update, p) * q_scale;
        }
      };
      row_out(0, u0, p0, update0);
      row_out(1, u1, p1, update1);
      asm volatile(
          "v_dual_fmac_f32 v64, v204, v129 :: v_dual_fmac_f32 v97, v205, v130\n"
          "v_dual_fmac_f32 v65, v204, v130 :: v_dual_fmac_f32 v96, v205, v129\n"
          "v_dual_fmac_f32 v66, v204, v131 :: v_dual_fmac_f32 v99, v205, v132\n"
          "v_dual_fmac_f32 v67, v204, v132 :: v_dual_fmac_f32 v98, v205, v131\n"
          "v_dual_fmac_f32 v68, v204, v133 :: v_dual_fmac_f32 v101, v205, "
          "v134\n"
          "v_dual_fmac_f32 v69, v204, v134 :: v_dual_fmac_f32 v100, v205, "
          "v133\n"
          "v_dual_fmac_f32 v70, v204, v135 :: v_dual_fmac_f32 v103, v205, "
          "v136\n"
          "v_dual_fmac_f32 v71, v204, v136 :: v_dual_fmac_f32 v102, v205, "
          "v135\n"
          "v_dual_fmac_f32 v72, v204, v137 :: v_dual_fmac_f32 v105, v205, "
          "v138\n"
          "v_dual_fmac_f32 v73, v204, v138 :: v_dual_fmac_f32 v104, v205, "
          "v137\n"
          "v_dual_fmac_f32 v74, v204, v139 :: v_dual_fmac_f32 v107, v205, "
          "v140\n"
          "v_dual_fmac_f32 v75, v204, v140 :: v_dual_fmac_f32 v106, v205, "
          "v139\n"
          "v_dual_fmac_f32 v76, v204, v141 :: v_dual_fmac_f32 v109, v205, "
          "v142\n"
          "v_dual_fmac_f32 v77, v204, v142 :: v_dual_fmac_f32 v108, v205, "
          "v141\n"
          "v_dual_fmac_f32 v78, v204, v143 :: v_dual_fmac_f32 v111, v205, "
          "v144\n"
          "v_dual_fmac_f32 v79, v204, v144 :: v_dual_fmac_f32 v110, v205, "
          "v143\n"
          "v_dual_fmac_f32 v80, v204, v145 :: v_dual_fmac_f32 v113, v205, "
          "v146\n"
          "v_dual_fmac_f32 v81, v204, v146 :: v_dual_fmac_f32 v112, v205, "
          "v145\n"
          "v_dual_fmac_f32 v82, v204, v147 :: v_dual_fmac_f32 v115, v205, "
          "v148\n"
          "v_dual_fmac_f32 v83, v204, v148 :: v_dual_fmac_f32 v114, v205, "
          "v147\n"
          "v_dual_fmac_f32 v84, v204, v149 :: v_dual_fmac_f32 v117, v205, "
          "v150\n"
          "v_dual_fmac_f32 v85, v204, v150 :: v_dual_fmac_f32 v116, v205, "
          "v149\n"
          "v_dual_fmac_f32 v86, v204, v151 :: v_dual_fmac_f32 v119, v205, "
          "v152\n"
          "v_dual_fmac_f32 v87, v204, v152 :: v_dual_fmac_f32 v118, v205, "
          "v151\n"
          "v_dual_fmac_f32 v88, v204, v153 :: v_dual_fmac_f32 v121, v205, "
          "v154\n"
          "v_dual_fmac_f32 v89, v204, v154 :: v_dual_fmac_f32 v120, v205, "
          "v153\n"
          "v_dual_fmac_f32 v90, v204, v155 :: v_dual_fmac_f32 v123, v205, "
          "v156\n"
          "v_dual_fmac_f32 v91, v204, v156 :: v_dual_fmac_f32 v122, v205, "
          "v155\n"
          "v_dual_fmac_f32 v92, v204, v157 :: v_dual_fmac_f32 v125, v205, "
          "v158\n"
          "v_dual_fmac_f32 v93, v204, v158 :: v_dual_fmac_f32 v124, v205, "
          "v157\n"
          "v_dual_fmac_f32 v94, v204, v159 :: v_dual_fmac_f32 v127, v205, "
          "v160\n"
          "v_dual_fmac_f32 v95, v204, v160 :: v_dual_fmac_f32 v126, v205, "
          "v159\n"
          : "+{v[64:95]}"(s0), "+{v[96:127]}"(s1)
          : "{v204}"(update0), "{v205}"(update1), "{v[129:160]}"(kc_rows));
      if (checkpoint.state != nullptr && w * kW + tl + 1 == checkpoint.tokens) {
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
          auto* target = reinterpret_cast<float4*>(
              checkpoint.state + (static_cast<std::size_t>(h) * d + row) * d);
          const GdnRows state = rr == 0 ? s0 : s1;
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            target[vec0 + i] = float4{state[i * 4], state[i * 4 + 1],
                                      state[i * 4 + 2], state[i * 4 + 3]};
          }
        }
      }
      if (checkpoint2.state != nullptr &&
          w * kW + tl + 1 == checkpoint2.tokens) {
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
          auto* target = reinterpret_cast<float4*>(
              checkpoint2.state + (static_cast<std::size_t>(h) * d + row) * d);
          const GdnRows state = rr == 0 ? s0 : s1;
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            target[vec0 + i] = float4{state[i * 4], state[i * 4 + 1],
                                      state[i * 4 + 2], state[i * 4 + 3]};
          }
        }
      }
      out_base += v_heads * d;
#else
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      const float decay = s_misc[lds][tl][3];
      float u[kRows];
      float p[kRows];
      float4 kc[kVec];
      // Each row's u and p are one sequential FMA chain over its 32 keys in
      // natural order, the first term a plain product: the order the
      // single-row kernel compiled to, written out so it cannot change.
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i].x *= decay;
          s[rr][i].y *= decay;
          s[rr][i].z *= decay;
          s[rr][i].w *= decay;
          if (i == 0) {
            u[rr] = s[rr][i].x * kc[i].x;
            p[rr] = s[rr][i].x * qv.x;
          } else {
            u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
            p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
          }
          u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
        }
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        GdnRowReduce(u[rr], p[rr]);
        // (v - u * inv_k) * beta with the product fused into the subtract.
        float delta =
            __builtin_fmaf(-u[rr], inv_k, s_v[lds][tl][row_local(rr)]) * beta;
        // Keeps fast-math from folding beta * inv_k across the two products.
        asm volatile("" : "+v"(delta));
        const float update = delta * inv_k;
        if (segment == 0) {
          out_base[blockIdx.x * kRowsPerBlock + row_local(rr)] =
              __builtin_fmaf(kq, update, p[rr]) * q_scale;
        }
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
          s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
          s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
          s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
        }
        if (checkpoint.state != nullptr &&
            w * kW + tl + 1 == checkpoint.tokens) {
          const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
          auto* target = reinterpret_cast<float4*>(
              checkpoint.state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            target[vec0 + i] = s[rr][i];
        }
        if (checkpoint2.state != nullptr &&
            w * kW + tl + 1 == checkpoint2.tokens) {
          const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
          auto* target = reinterpret_cast<float4*>(
              checkpoint2.state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            target[vec0 + i] = s[rr][i];
        }
      }
      out_base += v_heads * d;
#endif
    }
    // The other slot was last read one window ago (before the previous
    // barrier), so window w + 1 goes in without a second barrier.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1);
    }
    __syncthreads();
  };
  for (int w = 0; w < n_windows; w += kGdnWindowsAhead) {
    window(w, r0, r1);
    window(w + 1, r1, r2);
    window(w + 2, r2, r0);
  }
#if defined(__gfx1151__)
  __builtin_memcpy(s[0], &s0, sizeof(s0));
  __builtin_memcpy(s[1], &s1, sizeof(s1));
#endif
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
    auto* state4 = reinterpret_cast<float4*>(
        state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      state4[vec0 + i] = s[rr][i];
    }
  }
}

/// grid (value heads, row groups): each block owns kGdnRowsPerBlock state
/// rows of one head, kGdnLanes threads per row, each lane a contiguous
/// slice of the key dimension. Rows of the delta rule are independent, so
/// splitting a head over blocks only re-reads its q/k. The token loop is
/// serial; every reduction stays inside a lane group, so the loop runs
/// barrier-free. The raw attention rows go out unnormalized;
/// GdnEpilogueKernel finishes them.
constexpr unsigned kGdnLanes = 4;
constexpr unsigned kGdnRowsPerBlock = 32;

// The original vector kernel rounds error*key and then beta*correction for
// the last element of each lane, fusing the state decay into that result.
// HIP's FP intrinsics alone still permit reassociation of this three-product
// expression under fast-math. Keep its actual instruction sequence explicit.
__device__ __forceinline__ float GdnLastUpdate(float state, float decay,
                                               float error, float key,
                                               float beta) {
  float value;
  asm volatile(
      "v_mul_f32 %0, %1, %2\n\t"
      "v_mul_f32 %0, %0, %3\n\t"
      "v_fma_f32 %0, %4, %5, %0"
      : "=&v"(value)
      : "v"(error), "v"(key), "v"(beta), "v"(state), "v"(decay));
  return value;
}

// 1 = both, 2 = forward only, 3 = replay only. Freeze before graph capture.
int State33Mode() {
  static const int mode = [] {
    const char* s = std::getenv("SUPERROC_FN_STATE33");
    return s && s[0] >= '1' && s[0] <= '3' && !s[1] ? s[0] - '0' : 0;
  }();
  return mode;
}

bool State33Aligned(const float* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0;
}

struct State33Rows {
  float* rows[7]{};
};

template<bool kBatch, bool kShort = false>
__global__ void GdnKernel(
    const float* conv_out, const float* qn, const float* kn,
    const float* alpha_beta, const float* a, const float* dt, float* state,
    float* raw, std::conditional_t<kShort, State33Rows, RollbackRows> snapshots,
    std::uint32_t n_tokens, std::uint32_t k_heads, std::uint32_t v_heads,
    const GdnBatchItem* batch, std::uint32_t active, GdnCheckpoint checkpoint,
    GdnCheckpoint checkpoint2, float* state_out) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    alpha_beta = item.alpha_beta;
    state = item.state;
    state_out = item.state_out;
    raw = item.raw;
    n_tokens = item.n_tokens;
  }
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % k_heads;
  const std::uint32_t j =
      blockIdx.y * (kShort ? 8 : kGdnRowsPerBlock) + threadIdx.x / kGdnLanes;
  const std::uint32_t lane = threadIdx.x % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const float a_h = a[h];
  const float dt_h = dt[h];
  float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
  float row[slice];
  if constexpr (kShort) {
#pragma unroll
    for (std::uint32_t i = 0; i < slice; i += 4) {
      const float4 v = Load4(S + i);
      row[i] = v.x;
      row[i + 1] = v.y;
      row[i + 2] = v.z;
      row[i + 3] = v.w;
    }
  } else {
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      row[i] = S[i];
    }
  }
  const float q_scale = rsqrtf(static_cast<float>(d));
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float* k = kn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float vv = conv_out[static_cast<std::size_t>(t) * channels +
                              2 * k_heads * d + h * d + j];
    const float alpha = alpha_beta[t * 2 * v_heads + h];
    const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
    const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
    const float b = SigmoidF(beta);
    float kr[slice];
    float u = 0.0f;
    const float last = row[slice - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      kr[i] = k[i];
      row[i] *= decay;
      u += row[i] * kr[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      u += XorLane(u, off);
    }
    const float error = vv - u;
    float acc = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      // Preserve the original kernel's contraction: round error*key, then
      // fuse beta*correction into the decayed state. Materializing error*beta
      // for rollback would change this order under fast-math.
      const float correction = __fmul_rn(error, kr[i]);
      row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                              : __fmaf_rn(b, correction, row[i]);
      acc += row[i] * q[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      acc += XorLane(acc, off);
    }
    if (lane == 0) {
      raw[static_cast<std::size_t>(t) * v_heads * d + h * d + j] =
          acc * q_scale;
    }
    if constexpr (!kBatch && !kShort) {
      if (checkpoint.state != nullptr && t + 1 == checkpoint.tokens) {
        float* target =
            checkpoint.state + static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          target[i] = row[i];
      }
      if (checkpoint2.state != nullptr && t + 1 == checkpoint2.tokens) {
        float* target = checkpoint2.state +
                        static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          target[i] = row[i];
      }
    }
    if ((kBatch ? batch[blockIdx.z].state_snapshots.rows[0]
                : snapshots.rows[0]) != nullptr &&
        t + 1 < n_tokens) {
      float* snap = kBatch ? batch[blockIdx.z].state_snapshots.rows[t]
                           : snapshots.rows[t];
      if (j == 0 && h < k_heads) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          snap[h * d + i0 + i] = kr[i];
      }
      if (lane == 0) {
        if (j == 0) {
          snap[k_heads * d + h] = decay;
          snap[k_heads * d + v_heads + h] = b;
        }
        snap[k_heads * d + 2 * v_heads + h * d + j] = error;
      }
    }
  }
  if (state_out != nullptr)
    S = state_out + static_cast<std::size_t>(h) * d * d + j * d + i0;
  if constexpr (kShort) {
#pragma unroll
    for (std::uint32_t i = 0; i < slice; i += 4)
      StoreRes4(S + i, float4{row[i], row[i + 1], row[i + 2], row[i + 3]});
  } else {
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      S[i] = row[i];
    }
  }
}

template<class Rows>
__device__ __forceinline__ void RestoreGdnEntry(
    float* state, const Rows& snapshots, std::uint32_t keep,
    std::uint32_t k_heads, std::uint32_t v_heads, std::size_t i) {
  constexpr std::uint32_t d = kGdnDim;
  if (i >= std::size_t{v_heads} * d * d)
    return;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k = i % d;
  float value = state[i];
  for (std::uint32_t t = 0; t < keep; ++t) {
    const auto* update = snapshots.rows[t];
    const float key = update[(h % k_heads) * d + k];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
    const float correction = __fmul_rn(error, key);
    value = (k + 1) % (d / kGdnLanes) == 0
                ? GdnLastUpdate(value, decay, error, key, beta)
                : __fmaf_rn(beta, correction, __fmul_rn(value, decay));
  }
  state[i] = value;
}

// One wave owns an entire state row. Four adjacent components share
// the same rounded decay, beta and error. Only the .w component can be
// the last entry in a 32-element slice, at lanes 7, 15, 23 and 31.
template<unsigned VH = 48, class Rows>
__device__ __forceinline__ void Replay33(float* state, const Rows& rows,
                                         unsigned keep, unsigned i) {
  const unsigned h = i / (128 * 128), j = (i / 128) % 128, k = i % 128;
  float4 v = Load4(state + i);
  for (unsigned t = 0; t < keep; ++t) {
    const float* update = rows.rows[t];
    const float4 key = Load4(update + (h % 16) * 128 + k);
    const float decay = update[2048 + h];
    const float beta = update[2048 + VH + h];
    const float error = update[2048 + 2 * VH + h * 128 + j];
    v.x = __fmaf_rn(beta, __fmul_rn(error, key.x), __fmul_rn(v.x, decay));
    v.y = __fmaf_rn(beta, __fmul_rn(error, key.y), __fmul_rn(v.y, decay));
    v.z = __fmaf_rn(beta, __fmul_rn(error, key.z), __fmul_rn(v.z, decay));
    v.w = (k & 31U) == 28U
              ? GdnLastUpdate(v.w, decay, error, key.w, beta)
              : __fmaf_rn(beta, __fmul_rn(error, key.w), __fmul_rn(v.w, decay));
  }
  StoreRes4(state + i, v);
}

__global__ void Replay79Kernel(const GdnGroup79 group, unsigned keep) {
  const auto& l = group.layers[blockIdx.y];
  const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  constexpr unsigned state_size = 32 * 128 * 128;
  if (i < state_size) {
    Replay33<32>(l.state, l, keep, i);
  } else {
    const unsigned j = i - state_size;
    StoreRes4(l.conv + j, Load4(l.saved_conv + j));
  }
}
__global__ void Replay33Kernel(float* state, State33Rows rows, unsigned keep) {
  Replay33(state, rows, keep, (blockIdx.x * blockDim.x + threadIdx.x) * 4);
}

__global__ void ReplayGrouped33Kernel(const GdnRestoreGroup group,
                                      unsigned keep) {
  const auto& layer = group.layers[blockIdx.y];
  const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  constexpr unsigned size = 48 * 128 * 128;
  if (i < size) {
    Replay33(layer.state, layer, keep, i);
  } else {
    const unsigned j = i - size;
    StoreRes4(layer.conv + j, Load4(layer.saved_conv + j));
  }
}

__global__ void RestoreGdnStateKernel(float* state, RollbackRows snapshots,
                                      std::uint32_t keep, std::uint32_t k_heads,
                                      std::uint32_t v_heads) {
  RestoreGdnEntry(state, snapshots, keep, k_heads, v_heads,
                  std::size_t{blockIdx.x} * blockDim.x + threadIdx.x);
}

// Each y owns one layer. The trailing x blocks restore that layer's disjoint
// convolution history in the same launch. The host checks the exact geometry.
__global__ void RestoreGdnGroupedKernel(const GdnRestoreGroup group,
                                        std::uint32_t keep,
                                        std::uint32_t v_heads) {
  const GdnRestoreLayer& layer = group.layers[blockIdx.y];
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t state_size = v_heads * kGdnDim * kGdnDim;
  if (i < state_size) {
    RestoreGdnEntry(layer.state, layer, keep, 16, v_heads, i);
  } else {
    const auto j = i - state_size;
    layer.conv[j] = layer.saved_conv[j];
  }
}

/// Per-head RMSNorm of the raw attention rows and the sigmoid output gate,
/// one wave per (token, head) row.
/// A non-null `out_q8` receives the row quantized into the tiled Q8 layout
/// of the ssm_out projection (K = v_heads * d) in place of the F32 row:
/// each wave-wide slice of 32 lanes is one K block. Otherwise a non-null
/// `out_q8_1` also receives the F32 rows' unpadded Q8_1 rows.
template<bool kBatch, bool kTile76 = false>
__global__ void GdnEpilogueKernel(const float* raw, const float* z,
                                  std::uint32_t z_stride, const float* norm_w,
                                  float* out, void* out_q8, __half* out_half,
                                  std::uint32_t n_rows, std::uint32_t v_heads,
                                  float eps, const GdnBatchItem* batch,
                                  std::uint32_t active, void* out_q8_1,
                                  std::uint32_t out_half_stride = 0,
                                  std::int8_t* out_fp4_q = nullptr,
                                  float* out_fp4_d = nullptr) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    raw = item.raw;
    z = item.z;
    out = item.out;
    n_rows = item.n_tokens * v_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  static_assert(!kTile76 || !kBatch);
  // Two consecutive CTAs now cover the 16 tokens of one head's four Q8
  // tiles. The original 32-lane reduction and element order are unchanged.
  const std::size_t row =
      kTile76 ? (((blockIdx.x >> 6) * 16 + (blockIdx.x & 1) * 8 +
                  threadIdx.x / 32) *
                     32 +
                 ((blockIdx.x >> 1) & 31))
              : blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  // z rows are [t][v_heads*d] with a caller-side row stride.
  const float* zrow = z + (row / v_heads) * z_stride + (row % v_heads) * d;
  const std::uint32_t per_lane = d / warpSize;
  const float* src = raw + row * d;
  float v[d / 32];
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    v[r] = src[r * warpSize + lane];
    ss += v[r] * v[r];
  }
  const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
  if (!kTile76 && out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
      if (out_half != nullptr) {
        const auto offset =
            out_half_stride != 0
                ? (row / v_heads) * out_half_stride + (row % v_heads) * d
                : row * d;
        out_half[offset + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
        if (out_fp4_q != nullptr)
          QuantizeFp4Q8Lane(value, out_fp4_q, out_fp4_d, row * d + i);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    const float n = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

/// Fused decode (16 key heads, 32 value heads, 128-wide heads): one
/// workgroup per key head convolves its q/k channels and the v channels
/// of its two value heads, and normalizes q/k, exactly as
/// SsmConv4Kernel<true, false> and GdnPrepKernel<false> do per element.
/// conv_sh[t][c] holds the silu rows: c 0..127 q, 128..255 k, then the
/// two value heads' 128 v channels each. With kShared the normalized q and k
/// replace their rows there and nothing else is published: this file's barrier
/// does not order global memory, so waves of the same block must not read
/// each other's rows back through it.
template<bool kShared>
__device__ __forceinline__ void GdnFusedConvPrep(
    const float* qkv, std::uint32_t qkv_stride, const float* conv_w,
    float* conv_state, float* conv_scratch, float* qn, float* kn,
    const RollbackRows& conv_snapshots, std::uint32_t n_tokens, float eps,
    float (*conv_sh)[512]) {
  constexpr std::uint32_t kHeads = 16;
  constexpr std::uint32_t kSsmConvTaps = 4;
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t channels = (2 * kHeads + 32) * d;
  const std::uint32_t kh = blockIdx.x;
  for (std::uint32_t chan = threadIdx.x; chan < 512; chan += blockDim.x) {
    const std::uint32_t c =
        chan < d ? kh * d + chan
        : chan < 2 * d
            ? (kHeads + kh) * d + chan - d
            : (2 * kHeads + kh + (chan - 2 * d) / d * kHeads) * d + chan % d;
    const float4 taps =
        *reinterpret_cast<const float4*>(conv_w + c * kSsmConvTaps);
    float window[kSsmConvTaps - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
      const std::int32_t src_t = -3 + static_cast<std::int32_t>(i);
      window[i] =
          conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                         channels +
                     c];
    }
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
      const float acc = taps.x * window[0] + taps.y * window[1] +
                        taps.z * window[2] + taps.w * v;
      const float silu = SiluF(acc);
      conv_sh[t][chan] = silu;
      if constexpr (!kShared)
        conv_scratch[static_cast<std::size_t>(t) * channels + c] = silu;
      window[0] = window[1];
      window[1] = window[2];
      window[2] = v;
      if (conv_snapshots.rows[0] != nullptr && t + 1 < n_tokens) {
        float* snapshot = conv_snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
  }
  __syncthreads();
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  if (wave < n_tokens) {
    const std::uint32_t t = wave;
    float qv[d / 32];
    float kv[d / 32];
    float qs = 0.0f;
    float ks = 0.0f;
#pragma unroll
    for (std::uint32_t r = 0; r < d / 32; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      qv[r] = conv_sh[t][i];
      kv[r] = conv_sh[t][d + i];
      qs += qv[r] * qv[r];
      ks += kv[r] * kv[r];
    }
    qs = rsqrtf(WaveSum(qs) + eps);
    ks = rsqrtf(WaveSum(ks) + eps);
    float* q_out = kShared
                       ? conv_sh[t]
                       : qn + (static_cast<std::size_t>(t) * kHeads + kh) * d;
    float* k_out = kShared
                       ? conv_sh[t] + d
                       : kn + (static_cast<std::size_t>(t) * kHeads + kh) * d;
#pragma unroll
    for (std::uint32_t r = 0; r < d / 32; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      q_out[i] = qv[r] * qs;
      k_out[i] = kv[r] * ks;
    }
  }
  __syncthreads();
}

__global__ void GdnConvPrepFusedKernel(const float* qkv,
                                       std::uint32_t qkv_stride,
                                       const float* conv_w, float* conv_state,
                                       float* conv_scratch, float* qn,
                                       float* kn, RollbackRows conv_snapshots,
                                       std::uint32_t n_tokens, float eps) {
  __shared__ float conv_sh[8][512];
  GdnFusedConvPrep<false>(qkv, qkv_stride, conv_w, conv_state, conv_scratch, qn,
                          kn, conv_snapshots, n_tokens, eps, conv_sh);
}

/// The GdnKernel<false> recurrence for one (value head, 32-row group),
/// then the hc50 last-finisher vote: the fourth group of a head writes
/// that head's GdnEpilogueKernel<false> rows and Q8_1 blocks.
__global__ void GdnStateEpilogueFusedKernel(
    const float* conv_scratch, const float* qn, const float* kn,
    const float* alpha_beta, const float* a, const float* dt, float* state,
    float* raw, const float* z, std::uint32_t z_stride, const float* norm_w,
    float* out, void* out_q8_1, RollbackRows state_snapshots,
    std::uint32_t n_tokens, float eps, unsigned* arrivals, float* state_out) {
  constexpr std::uint32_t kHeads = 16;
  constexpr std::uint32_t vHeads = 32;
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % kHeads;
  const std::uint32_t j =
      blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnLanes;
  const std::uint32_t lane = threadIdx.x % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const std::uint32_t channels = (2 * kHeads + vHeads) * d;
  const float a_h = a[h];
  const float dt_h = dt[h];
  float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
  float row[slice];
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i)
    row[i] = S[i];
  const float q_scale = rsqrtf(static_cast<float>(d));
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * kHeads + kh) * d + i0;
    const float* k = kn + (static_cast<std::size_t>(t) * kHeads + kh) * d + i0;
    const float vv = conv_scratch[static_cast<std::size_t>(t) * channels +
                                  2 * kHeads * d + h * d + j];
    const float alpha = alpha_beta[t * 2 * vHeads + h];
    const float beta = alpha_beta[t * 2 * vHeads + vHeads + h];
    const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
    const float b = SigmoidF(beta);
    float kr[slice];
    float u = 0.0f;
    const float last = row[slice - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      kr[i] = k[i];
      row[i] *= decay;
      u += row[i] * kr[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1)
      u += XorLane(u, off);
    const float error = vv - u;
    float acc = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      const float correction = __fmul_rn(error, kr[i]);
      row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                              : __fmaf_rn(b, correction, row[i]);
      acc += row[i] * q[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1)
      acc += XorLane(acc, off);
    if (lane == 0)
      raw[static_cast<std::size_t>(t) * vHeads * d + h * d + j] = acc * q_scale;
    if (state_snapshots.rows[0] != nullptr && t + 1 < n_tokens) {
      float* snap = state_snapshots.rows[t];
      if (j == 0 && h < kHeads) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          snap[h * d + i0 + i] = kr[i];
      }
      if (lane == 0) {
        if (j == 0) {
          snap[kHeads * d + h] = decay;
          snap[kHeads * d + vHeads + h] = b;
        }
        snap[kHeads * d + 2 * vHeads + h * d + j] = error;
      }
    }
  }
  if (state_out != nullptr)
    S = state_out + static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i)
    S[i] = row[i];
  // This file's barrier orders shared memory only, so each wave first waits
  // for its own raw stores (the fence); otherwise a group could be counted
  // with rows still in flight. Device-scope acq_rel chains the four groups of
  // a head. No group spins or resets state: four unsigned increments keep the
  // low two bits even through wraparound. The next call is ordered on the
  // same stream.
  __shared__ unsigned finish;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned old = __hip_atomic_fetch_add(
        arrivals + h, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    finish = (old & 3u) == 3u;
  }
  __syncthreads();
  if (!finish)
    return;
  __threadfence();
  const std::uint32_t elane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  for (std::uint32_t t = wave; t < n_tokens; t += blockDim.x / warpSize) {
    const std::size_t erow = static_cast<std::size_t>(t) * vHeads + h;
    const float* zrow = z + static_cast<std::size_t>(t) * z_stride + h * d;
    float v[d / 32];
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t r = 0; r < d / 32; ++r) {
      const std::uint32_t i = r * warpSize + elane;
      v[r] = __hip_atomic_load(raw + erow * d + i, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
      ss += v[r] * v[r];
    }
    const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
#pragma unroll
    for (std::uint32_t r = 0; r < d / 32; ++r) {
      const std::uint32_t i = r * warpSize + elane;
      const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
      out[erow * d + i] = value;
      if (out_q8_1 != nullptr)
        QuantizeQ8_1Lane(value, out_q8_1, erow * d + i);
    }
  }
}

/// One-launch form: the workgroup above per key head also runs the
/// recurrence for its two value heads (128 threads each, four 32-row
/// chunks in turn) and then its own epilogue waves.
__global__ void GdnFusedOneKernel(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* state, float* out, void* out_q8_1, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, float eps,
    float* state_out) {
  constexpr std::uint32_t kHeads = 16;
  constexpr std::uint32_t vHeads = 32;
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  __shared__ float conv_sh[8][512];
  __shared__ float raw_sh[8][2][128];
  GdnFusedConvPrep<true>(qkv, qkv_stride, conv_w, conv_state, nullptr, nullptr,
                         nullptr, conv_snapshots, n_tokens, eps, conv_sh);
  const std::uint32_t kh = blockIdx.x;
  const std::uint32_t sub = threadIdx.x / 128;
  const std::uint32_t local = threadIdx.x % 128;
  const std::uint32_t h = kh + sub * kHeads;
  const std::uint32_t lane = local % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const float a_h = a[h];
  const float dt_h = dt[h];
  const float q_scale = rsqrtf(static_cast<float>(d));
#pragma unroll
  for (std::uint32_t chunk = 0; chunk < 4; ++chunk) {
    const std::uint32_t j = chunk * kGdnRowsPerBlock + local / kGdnLanes;
    float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
    float row[slice];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i)
      row[i] = S[i];
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const float* q = conv_sh[t] + i0;
      const float* k = conv_sh[t] + d + i0;
      const float vv = conv_sh[t][256 + sub * d + j];
      const float alpha = alpha_beta[t * 2 * vHeads + h];
      const float beta = alpha_beta[t * 2 * vHeads + vHeads + h];
      const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
      const float b = SigmoidF(beta);
      float kr[slice];
      float u = 0.0f;
      const float last = row[slice - 1];
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        kr[i] = k[i];
        row[i] *= decay;
        u += row[i] * kr[i];
      }
#pragma unroll
      for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1)
        u += XorLane(u, off);
      const float error = vv - u;
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        const float correction = __fmul_rn(error, kr[i]);
        row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                                : __fmaf_rn(b, correction, row[i]);
        acc += row[i] * q[i];
      }
#pragma unroll
      for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1)
        acc += XorLane(acc, off);
      if (lane == 0)
        raw_sh[t][sub][j] = acc * q_scale;
      if (state_snapshots.rows[0] != nullptr && t + 1 < n_tokens) {
        float* snap = state_snapshots.rows[t];
        if (j == 0 && sub == 0) {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            snap[h * d + i0 + i] = kr[i];
        }
        if (lane == 0) {
          if (j == 0) {
            snap[kHeads * d + h] = decay;
            snap[kHeads * d + vHeads + h] = b;
          }
          snap[kHeads * d + 2 * vHeads + h * d + j] = error;
        }
      }
    }
    if (state_out != nullptr)
      S = state_out + static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i)
      S[i] = row[i];
  }
  __syncthreads();
  const std::uint32_t elane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  if (wave < n_tokens) {
    const std::uint32_t t = wave;
#pragma unroll
    for (std::uint32_t s2 = 0; s2 < 2; ++s2) {
      const std::uint32_t hh = kh + s2 * kHeads;
      const std::size_t erow = static_cast<std::size_t>(t) * vHeads + hh;
      const float* zrow = z + static_cast<std::size_t>(t) * z_stride + hh * d;
      float v[d / 32];
      float ss = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0; r < d / 32; ++r) {
        const std::uint32_t i = r * warpSize + elane;
        v[r] = raw_sh[t][s2][i];
        ss += v[r] * v[r];
      }
      const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
#pragma unroll
      for (std::uint32_t r = 0; r < d / 32; ++r) {
        const std::uint32_t i = r * warpSize + elane;
        const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
        out[erow * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, erow * d + i);
      }
    }
  }
}

/// Row j of the rolling state after token t is row (t + 1 + j) of the
/// concatenation [history ; rows], for any history depth `hist`.
__global__ void RollingSnapshotKernel(
    const float* rows, std::uint32_t row_stride, const float* history,
    RollbackRows snapshots, std::uint32_t n_tokens, std::uint32_t channels,
    std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t per_token = static_cast<std::size_t>(hist) * channels;
  if (idx >= per_token * n_tokens) {
    return;
  }
  const std::uint32_t t = idx / per_token;
  const std::uint32_t j = (idx % per_token) / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = t + 1 + j;
  snapshots.rows[t][idx % per_token] =
      src < hist ? history[static_cast<std::size_t>(src) * channels + c]
                 : rows[static_cast<std::size_t>(src - hist) * row_stride + c];
}

/// Causal conv over the chunk with the rolling state, SiLU applied.
__global__ void SsmConvKernel(const float* qkv, std::uint32_t qkv_stride,
                              const float* w, const float* conv_state,
                              float* out, std::uint32_t n_tokens,
                              std::uint32_t channels, std::uint32_t kernel) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t = static_cast<std::int32_t>(t) -
                               static_cast<std::int32_t>(kernel - 1 - k);
    const float v =
        src_t >= 0 ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
                   : conv_state[static_cast<std::size_t>(kernel - 1 + src_t) *
                                    channels +
                                c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// SsmConvKernel with one thread per (channel, kTokensPerThread tokens) for
/// the 4-tap kernel: the taps stay in one float4 and the window slides in
/// registers, so a token costs one load and one store instead of eight
/// loads. Lanes run along channels, so every access is a contiguous row.
constexpr std::uint32_t kSsmConvTaps = 4;
constexpr std::uint32_t kSsmConvTokensPerThread = 8;
template<bool kSaveHistory, bool kBatch>
__global__ void SsmConv4Kernel(const float* qkv, std::uint32_t qkv_stride,
                               const float* w, float* conv_state, float* out,
                               std::uint32_t n_tokens, std::uint32_t channels,
                               RollbackRows snapshots,
                               const GdnBatchItem* batch,
                               std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    qkv = item.qkv;
    conv_state = item.conv_state;
    out = item.conv_scratch;
    n_tokens = item.n_tokens;
  }
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t t0 = blockIdx.y * kSsmConvTokensPerThread;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);
  // window[i] holds token t0 - 3 + i.
  float window[kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
    window[i] =
        src_t >= 0
            ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
            : conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                             channels +
                         c];
  }
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTokensPerThread; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
    const float acc = taps.x * window[0] + taps.y * window[1] +
                      taps.z * window[2] + taps.w * v;
    out[static_cast<std::size_t>(t) * channels + c] = SiluF(acc);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
    if constexpr (kSaveHistory) {
      if ((kBatch ? batch[blockIdx.z].conv_snapshots.rows[0]
                  : snapshots.rows[0]) != nullptr &&
          t + 1 < n_tokens) {
        float* snapshot = kBatch ? batch[blockIdx.z].conv_snapshots.rows[t]
                                 : snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
  }
  if constexpr (kSaveHistory) {
    // Only one token tile may update history: each channel then has one
    // owner, which has already consumed all three original history values.
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
  }
}

// Flash Next short verification. Convolve Q and K directly into the
// normalized rows read by the recurrence. Only V must occupy conv_scratch.
// Exactly one lane owns each channel's history and all its prefix records.
template<bool Normalize, unsigned channels = 10240>
__device__ __forceinline__ void FnConvPrep30(
    const float* qkv, unsigned stride, const float* w, float* history,
    float* values, float* qn, float* kn, unsigned tokens, float eps,
    const RollbackRows& saved, unsigned wave, unsigned lane) {
  static_assert(channels == 10240 || channels == 8192);
  constexpr unsigned heads = 16, dim = 128;
  constexpr unsigned count = Normalize ? 4 : 1;
  const unsigned first = Normalize
                             ? wave * dim + lane
                             : 2 * heads * dim + (wave - 2 * heads) * 32 + lane;
  float4 taps[count];
  float window[count][3];
#pragma unroll
  for (unsigned r = 0; r < count; ++r) {
    const unsigned c = first + 32 * r;
    taps[r] = reinterpret_cast<const float4*>(w)[c];
#pragma unroll
    for (unsigned j = 0; j < 3; ++j)
      window[r][j] = history[j * channels + c];
  }
#pragma unroll 1
  for (unsigned t = 0; t < tokens; ++t) {
    float x[count];
    float sum = 0.f;
#pragma unroll
    for (unsigned r = 0; r < count; ++r) {
      const unsigned c = first + r * 32;
      const float v = qkv[std::size_t{t} * stride + c];
      const float conv =
          SsmConv4Value(taps[r], window[r][0], window[r][1], window[r][2], v);
      if constexpr (Normalize) {
        // Keep the original FP32 boundary between convolution and norm.
        x[r] = Materialize(conv);
        sum += x[r] * x[r];
      } else {
        values[t * channels + c] = conv;
      }
      window[r][0] = window[r][1];
      window[r][1] = window[r][2];
      window[r][2] = v;
      if (t + 1 < tokens) {
#pragma unroll
        for (unsigned j = 0; j < 3; ++j)
          saved.rows[t][j * channels + c] = window[r][j];
      }
    }
    if constexpr (Normalize) {
      const float scale = rsqrtf(WaveSum(sum) + eps);
      float* dst = (wave < heads ? qn : kn) + (t * heads + wave % heads) * dim;
#pragma unroll
      for (unsigned r = 0; r < count; ++r)
        dst[r * 32 + lane] = x[r] * scale;
    }
  }
#pragma unroll
  for (unsigned r = 0; r < count; ++r) {
#pragma unroll
    for (unsigned j = 0; j < 3; ++j)
      history[j * channels + first + r * 32] = window[r][j];
  }
}

__global__ void FnConvPrep30Kernel(const float* qkv, unsigned stride,
                                   const float* w, float* history,
                                   float* values, float* qn, float* kn,
                                   unsigned tokens, float eps,
                                   RollbackRows saved) {
  const unsigned wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const unsigned lane = threadIdx.x % 32;
  // 32 Q/K waves of 128 channels and 192 V waves of 32 channels.
  if (wave < 32)
    FnConvPrep30<true>(qkv, stride, w, history, values, qn, kn, tokens, eps,
                       saved, wave, lane);
  else
    FnConvPrep30<false>(qkv, stride, w, history, values, qn, kn, tokens, eps,
                        saved, wave, lane);
}

// Native Qwen4 has the same 32 Q/K waves but 128 V waves. Use the
// same convolution and normalization ordering as FnConvPrep30.
__global__ void Q4ConvPrep82Kernel(const float* qkv, unsigned stride,
                                   const float* w, float* history,
                                   float* values, float* qn, float* kn,
                                   unsigned tokens, float eps,
                                   RollbackRows saved) {
  const unsigned wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const unsigned lane = threadIdx.x % 32;
  if (wave < 32)
    FnConvPrep30<true, 8192>(qkv, stride, w, history, values, qn, kn, tokens,
                             eps, saved, wave, lane);
  else
    FnConvPrep30<false, 8192>(qkv, stride, w, history, values, qn, kn, tokens,
                              eps, saved, wave, lane);
}

__global__ void UnpackQGateKernel(const float* qg, std::uint32_t qg_stride,
                                  float* q, float* gate, float* k, float* v,
                                  std::uint32_t heads, std::uint32_t d,
                                  std::uint32_t kv_width) {
  const std::uint32_t t = blockIdx.x;
  const std::size_t width = static_cast<std::size_t>(heads) * d;
  const float* row = qg + static_cast<std::size_t>(t) * qg_stride;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const std::uint32_t h = i / d;
    const std::uint32_t j = i % d;
    q[t * width + i] = row[h * 2 * d + j];
    gate[t * width + i] = row[h * 2 * d + d + j];
  }
  // A stacked [q|gate ; k ; v] projection carries k and v after the heads.
  if (k != nullptr) {
    for (std::size_t i = threadIdx.x; i < kv_width; i += blockDim.x) {
      k[t * kv_width + i] = row[2 * width + i];
      v[t * kv_width + i] = row[2 * width + kv_width + i];
    }
  }
}

// The request a packed row belongs to, or null for a row whose request is no
// longer served: its private caches must not be touched.
__device__ __forceinline__ const AttentionBatchItem* BatchRowItem(
    const AttentionBatch& batch, std::uint32_t row) {
  for (std::uint32_t i = 0; i < batch.count; ++i) {
    const auto* item = batch.items + i;
    if (row - item->first < item->rows)
      return (batch.active >> i) & 1U ? item : nullptr;
  }
  return nullptr;
}

// Keep each head's original eight-wave reduction. Heads in a block share
// rotary angles; normalization statistics remain independent.
// With k_in/v_in the K/V rows come from separate projections (token-major
// [t][kv_width]) instead of the packed row, so the split route matches
// UnpackQGate + RmsNorm + Rope + StoreKv element for element. The rotary
// keeps the __fmaf_rn form: under -ffast-math RopeKernel's plain
// `a*cos - b*sin` compiles to exactly that (the first product fused into
// the add, the second left as a rounded multiply with its sign folded in),
// and spelling it out pins this site to the same rounding instead of
// leaving the contraction decision to this kernel's surrounding code.
// With kBatch the packed rows belong to several requests: each row takes its
// caches, rotary table and position from its request. The kernels below that
// carry the same flag do the same and share every line of arithmetic.
template<std::uint32_t kHeadsPerBlock, bool kDirect92 = false,
         bool kBatch = false>
__global__ void PrepareAttentionKernel(
    const float* __restrict__ packed, std::uint32_t stride,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* start_pos, float theta,
    float eps, const qwen::vision::DeviceRope* rope,
    const float* __restrict__ k_in = nullptr,
    const float* __restrict__ v_in = nullptr, AttentionBatch batch = {}) {
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  if constexpr (kBatch) {
    const auto* item = BatchRowItem(batch, blockIdx.x);
    if (item == nullptr)
      return;
    k_cache = item->k_cache;
    v_cache = item->v_cache;
    rope = item->rope;
    start_pos = &item->origin;
  }
  const std::uint32_t t = blockIdx.x, first = blockIdx.y * kHeadsPerBlock,
                      tid = threadIdx.x;
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  const std::uint32_t live = min(kHeadsPerBlock, heads + kv_heads - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  // Direct mode reads q from `q`; `row` is then read only on the K path when
  // k_in is absent, exactly as in the packed mode.
  const float* row = packed + std::size_t(t) * stride;
  float values[kHeadsPerBlock];
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    values[j] =
        j < live && tid < d
            ? (query ? (kDirect92 ? q[std::size_t(t) * width + head * d + tid]
                                  : row[head * 2 * d + tid])
               : (kDirect92 || k_in != nullptr)
                   ? k_in[std::size_t(t) * kv_width + head * d + tid]
                   : row[2 * width + head * d + tid])
            : 0.0f;
    float ss = values[j] * values[j];
    // Match the separate RMS kernel's rounded square before its reduction.
    // Otherwise fast-math can contract it with the first shuffle addition.
    asm volatile("" : "+v"(ss));
    ss = WaveSum(ss);
    if (lane == 0)
      partial[j][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w)
      total += partial[j][w];
    const float scale = rsqrtf(total / static_cast<float>(d) + eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query) {
        if constexpr (!kDirect92)
          gate[std::size_t(t) * width + head * d + tid] =
              row[head * 2 * d + d + tid];
      } else
        v_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half((kDirect92 || v_in != nullptr)
                             ? v_in[std::size_t(t) * kv_width + head * d + tid]
                             : row[2 * width + kv_width + head * d + tid]);
    }
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  float sine = 0.0f, cosine = 0.0f;
  if (tid < half) {
    const float freq = powf(
        theta, -2.0f * static_cast<float>(tid) / static_cast<float>(rotary));
    sincosf(qwen::vision::RopePosition(rope, *start_pos + t, tid) * freq, &sine,
            &cosine);
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    if (tid < half) {
      const float a = norm[j][tid], b = norm[j][tid + half];
      const float lo = __fmaf_rn(a, cosine, -__fmul_rn(b, sine)),
                  hi = __fmaf_rn(a, sine, __fmul_rn(b, cosine));
      if (query) {
        q[std::size_t(t) * width + head * d + tid] = lo;
        q[std::size_t(t) * width + head * d + tid + half] = hi;
      } else {
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(lo);
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid +
                half] = __float2half(hi);
      }
    }
    if (tid >= rotary && tid < d) {
      if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
}

template<bool kBatch = false>
__global__ void RopeKernel(float* x, std::uint32_t heads, std::uint32_t d,
                           std::uint32_t rotary_dim,
                           const std::uint32_t* start_pos, float theta,
                           const qwen::vision::DeviceRope* rope,
                           AttentionBatch batch = {}) {
  const std::uint32_t t = blockIdx.x;
  if constexpr (kBatch) {
    const auto* item = BatchRowItem(batch, t);
    if (item == nullptr)
      return;
    rope = item->rope;
    start_pos = &item->origin;
  }
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
    const std::uint32_t h = idx / half;
    const std::uint32_t i = idx % half;
    float* v = x + (static_cast<std::size_t>(t) * heads + h) * d;
    const float freq = powf(
        theta, -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(qwen::vision::RopePosition(rope, *start_pos + t, i) * freq, &s, &c);
    const float a = v[i];
    const float b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
  }
}

__global__ void StoreKvKernel(const float* src, __half* cache,
                              std::uint32_t row_dim,
                              const std::uint32_t* start_pos) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    cache[static_cast<std::size_t>(*start_pos + t) * row_dim + i] =
        __float2half(src[static_cast<std::size_t>(t) * row_dim + i]);
  }
}

template<bool kBatch = false>
__global__ void StoreRowsKernel(const float* src, float* dst,
                                std::uint32_t row_dim,
                                const std::uint32_t* start_pos,
                                std::uint32_t capacity,
                                AttentionBatch batch = {}) {
  const std::uint32_t t = blockIdx.x;
  if constexpr (kBatch) {
    const auto* item = BatchRowItem(batch, t);
    if (item == nullptr)
      return;
    dst = item->index_k;
    start_pos = &item->origin;
    capacity = item->index_capacity;
  }
  const std::uint32_t row = (*start_pos + t) & (capacity - 1);
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    dst[static_cast<std::size_t>(row) * row_dim + i] =
        src[static_cast<std::size_t>(t) * row_dim + i];
  }
}

/// grid: the most blocks a batch can complete. Block b pools raw keys
/// [b*ratio, (b+1)*ratio) once every one of them is stored, i.e. for
/// b in [*first_block, (*start_pos + n_tokens) / ratio).
template<bool kBatch = false>
__global__ void PoolBlocksKernel(
    const float* raw, const float* gamma, __half* blocks,
    const std::uint32_t* first_block, const std::uint32_t* start_pos,
    std::uint32_t n_tokens, std::uint32_t ratio, std::uint32_t dim,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t capacity,
    const qwen::vision::DeviceRope* rope, AttentionBatch batch = {}) {
  __shared__ float v[256];
  __shared__ float shared[32];
  if constexpr (kBatch) {
    // The grid is the completed blocks of every request, one after another.
    const AttentionBatchItem* item = nullptr;
    for (std::uint32_t i = 0; i < batch.count && item == nullptr; ++i) {
      if (blockIdx.x - batch.items[i].pool_first < batch.items[i].pool &&
          ((batch.active >> i) & 1U) != 0)
        item = batch.items + i;
    }
    if (item == nullptr)
      return;
    raw = item->index_k;
    blocks = item->block_k;
    first_block = &item->pool_origin;
    start_pos = &item->position;
    n_tokens = item->rows;
    capacity = item->index_capacity;
    rope = item->rope;
  }
  const std::uint32_t b = *first_block + blockIdx.x;
  if (b >= (*start_pos + n_tokens) / ratio) {
    return;
  }
  const std::uint32_t i = threadIdx.x;
  float mean = 0.0f;
  if (i < dim) {
    for (std::uint32_t r = 0; r < ratio; ++r) {
      const std::uint32_t row = (b * ratio + r) & (capacity - 1);
      mean += raw[static_cast<std::size_t>(row) * dim + i];
    }
    mean /= static_cast<float>(ratio);
  }
  const float ss = BlockSum(i < dim ? mean * mean : 0.0f, shared);
  const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
  if (i < dim) {
    v[i] = mean * scale * gamma[i];
  }
  __syncthreads();
  const std::uint32_t half = rotary_dim / 2;
  float outv = i < dim ? v[i] : 0.0f;
  if (i < rotary_dim) {
    const std::uint32_t p = i < half ? i : i - half;
    const float freq = powf(
        theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary_dim));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(qwen::vision::RopePosition(rope, b * ratio, p) * freq, &s, &c);
    const float a = v[p];
    const float bb = v[p + half];
    outv = i < half ? a * c - bb * s : a * s + bb * c;
  }
  if (i < dim) {
    blocks[static_cast<std::size_t>(b) * dim + i] = __float2half_rn(outv);
  }
}

/// The indexer's rows of a narrow batch in one launch: RmsNormRows and Rope of
/// the queries (in place), StoreRows of the raw keys and PoolIndexerBlocks of
/// the blocks the batch completes. Groups 0 .. n_tokens * heads - 1 take one
/// query head each; the groups behind them store raw key row x and pool the
/// batch's block x. A pooled block takes the batch's own rows from `keys`, not
/// from the ring, so no group needs another's writes, and the ring holds every
/// earlier row it reads apart from the rows the batch stores. The arithmetic
/// and its order are those of the four launches.
__global__ void IndexStepKernel(
    float* q, const float* q_gamma, std::uint32_t heads, const float* keys,
    float* raw, const float* k_gamma, __half* blocks,
    const std::uint32_t* first_block, const std::uint32_t* start_pos,
    std::uint32_t n_tokens, std::uint32_t pool_grid, std::uint32_t ratio,
    std::uint32_t dim, std::uint32_t rotary_dim, float theta, float eps,
    std::uint32_t capacity, const qwen::vision::DeviceRope* rope) {
  __shared__ float v[256];
  __shared__ float shared[32];
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t query_groups = n_tokens * heads;
  const std::uint32_t start = *start_pos;
  const bool query = blockIdx.x < query_groups;
  const std::uint32_t x = query ? blockIdx.x : blockIdx.x - query_groups;
  float value = 0.0f;
  std::uint32_t block = 0;
  std::uint32_t position = start + x / heads;
  float* row = q + static_cast<std::size_t>(x) * dim;
  if (query) {
    value = i < dim ? row[i] : 0.0f;
  } else {
    if (x < n_tokens && i < dim) {
      const std::uint32_t slot = (start + x) & (capacity - 1);
      raw[static_cast<std::size_t>(slot) * dim + i] =
          keys[static_cast<std::size_t>(x) * dim + i];
    }
    block = *first_block + x;
    if (x >= pool_grid || block >= (start + n_tokens) / ratio)
      return;
    position = block * ratio;
    if (i < dim) {
      for (std::uint32_t r = 0; r < ratio; ++r) {
        const std::uint32_t at = position + r;
        value +=
            at >= start
                ? keys[static_cast<std::size_t>(at - start) * dim + i]
                : raw[static_cast<std::size_t>(at & (capacity - 1)) * dim + i];
      }
      value /= static_cast<float>(ratio);
    }
  }
  float square = i < dim ? value * value : 0.0f;
  // The query norm alone sums squares that are already rounded; fast-math
  // could otherwise contract the square with the first addition. The pooled
  // block's sum is spelled like PoolBlocksKernel's and stays as it is.
  if (query)
    asm volatile("" : "+v"(square));
  const float ss = BlockSum(square, shared);
  const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
  float out = 0.0f;
  if (i < dim) {
    const float* gamma = query ? q_gamma : k_gamma;
    out = value * scale * (gamma != nullptr ? gamma[i] : 1.0f);
    v[i] = out;
  }
  __syncthreads();
  const std::uint32_t half = rotary_dim / 2;
  if (i < rotary_dim) {
    const std::uint32_t p = i < half ? i : i - half;
    const float freq = powf(
        theta, -2.0f * static_cast<float>(p) / static_cast<float>(rotary_dim));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(qwen::vision::RopePosition(rope, position, p) * freq, &s, &c);
    const float a = v[p];
    const float b = v[p + half];
    // RopeKernel's rounding, spelled out (see PrepareAttentionKernel).
    out = i < half ? __fmaf_rn(a, c, -__fmul_rn(b, s))
                   : __fmaf_rn(a, s, __fmul_rn(b, c));
  }
  if (i < dim) {
    if (query)
      row[i] = out;
    else
      blocks[static_cast<std::size_t>(block) * dim + i] = __float2half_rn(out);
  }
}

// F16 WMMA fragments (wave32): sixteen halves per lane, eight F32
// accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

// BF16 fragments carry the same sixteen 16-bit lanes.
using v16bf = __attribute__((ext_vector_type(16))) short;

__device__ __forceinline__ v8f WmmaBf16(v16h a, v16h b, v8f c) {
  return SR_WMMA_BF16(__builtin_bit_cast(v16bf, a),
                      __builtin_bit_cast(v16bf, b), c);
}

// Keep indexer queries in F32: narrowing them before ranking can swap blocks
// at the selection boundary. A thread scores one key, reusing it across all
// four heads. Preserve the original wave32 F32 accumulation and reduction
// tree: even tiny changes can exchange blocks at the top-k boundary.
constexpr std::uint32_t kSelectHeads = 4;
constexpr std::uint32_t kSelectDim = 128;

// F16 fragments are used by attention and projection kernels below.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

template<bool kBatch = false>
__global__ void SelectScoreKernel(const float* q, const __half* blocks,
                                  float* scores, std::uint32_t n_tokens,
                                  const std::uint32_t* start_pos,
                                  std::uint32_t first_token,
                                  std::uint32_t ratio, std::uint32_t budget,
                                  std::uint32_t max_blocks,
                                  AttentionBatch batch = {}) {
#pragma clang fp reassociate(off)
  const auto t0 = blockIdx.x;
  if constexpr (kBatch) {
    const auto* item = BatchRowItem(batch, t0);
    if (item == nullptr || item->sparse == 0)
      return;
    blocks = item->block_k;
    start_pos = &item->origin;
  }
  const auto complete = (*start_pos + first_token + t0 + 1) / ratio;
  const auto b = blockIdx.y * blockDim.x + threadIdx.x;
  if (t0 >= n_tokens || complete <= budget || b >= complete)
    return;
  // Load both stored halves together. Unpacking preserves their exact F32
  // values while avoiding a separate narrow memory load for each component.
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  float total = 0.0F;
#pragma unroll
  for (unsigned h = 0; h < kSelectHeads; ++h) {
    __builtin_amdgcn_sched_barrier(0);
    const auto* query = q + (std::size_t{t0} * kSelectHeads + h) * kSelectDim;
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
      float dot = 0.0F;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const auto bits = static_cast<unsigned short>(
            key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
        dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                   dot);
      }
      partial[lane] = dot;
      // Bound query-load hoisting: keeping all 128 scalar values live spills
      // registers on gfx1151. Scheduling groups retain every FMA and sum.
      if ((lane + 1) % 16 == 0)
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
      for (unsigned lane = 0; lane < delta; ++lane)
        partial[lane] += partial[lane + delta];
    }
    total += fmaxf(partial[0], 0.0F);
  }
  scores[std::size_t{t0} * max_blocks + b] = total;
}

// A wide batch's scores: eight tokens of a group share one load and one
// conversion of each key, and the FMAs pair up. This kernel is limited by
// instruction issue. Every score keeps its operations and their order, so its
// bits do not change: same products, same chains, same reduction tree.
constexpr std::uint32_t kSelectGroupTokens = 8;
__launch_bounds__(256) __global__ void SelectScoreGroupKernel(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks) {
#pragma clang fp reassociate(off)
  const std::uint32_t t_first = blockIdx.x * kSelectGroupTokens;
  const std::uint32_t t_end = min(n_tokens, t_first + kSelectGroupTokens);
  const std::uint32_t base = *start_pos + first_token + 1;
  const std::uint32_t last_complete = (base + t_end - 1) / ratio;
  const std::uint32_t b = blockIdx.y * blockDim.x + threadIdx.x;
  if (last_complete <= budget || b >= last_complete)
    return;
#if defined(__gfx1151__)
  using KeyRow = __attribute__((ext_vector_type(32))) float;
  KeyRow k0;
  KeyRow k1;
  KeyRow k2;
  KeyRow k3;
  const __half* key = blocks + std::size_t{b} * kSelectDim;
  asm volatile(
      "global_load_b128 v[32:35], %[a], off offset:0\n"
      "global_load_b128 v[36:39], %[a], off offset:16\n"
      "global_load_b128 v[40:43], %[a], off offset:32\n"
      "global_load_b128 v[44:47], %[a], off offset:48\n"
      "global_load_b128 v[48:51], %[a], off offset:64\n"
      "global_load_b128 v[52:55], %[a], off offset:80\n"
      "global_load_b128 v[56:59], %[a], off offset:96\n"
      "global_load_b128 v[60:63], %[a], off offset:112\n"
      "global_load_b128 v[64:67], %[a], off offset:128\n"
      "global_load_b128 v[68:71], %[a], off offset:144\n"
      "global_load_b128 v[72:75], %[a], off offset:160\n"
      "global_load_b128 v[76:79], %[a], off offset:176\n"
      "global_load_b128 v[80:83], %[a], off offset:192\n"
      "global_load_b128 v[84:87], %[a], off offset:208\n"
      "global_load_b128 v[88:91], %[a], off offset:224\n"
      "global_load_b128 v[92:95], %[a], off offset:240\n"
      "s_waitcnt vmcnt(0)\n"
      "v_cvt_f32_f16_e32 v96, v32.l\n"
      "v_cvt_f32_f16_e32 v97, v32.h\n"
      "v_cvt_f32_f16_e32 v98, v33.l\n"
      "v_cvt_f32_f16_e32 v99, v33.h\n"
      "v_cvt_f32_f16_e32 v100, v34.l\n"
      "v_cvt_f32_f16_e32 v101, v34.h\n"
      "v_cvt_f32_f16_e32 v102, v35.l\n"
      "v_cvt_f32_f16_e32 v103, v35.h\n"
      "v_cvt_f32_f16_e32 v104, v36.l\n"
      "v_cvt_f32_f16_e32 v105, v36.h\n"
      "v_cvt_f32_f16_e32 v106, v37.l\n"
      "v_cvt_f32_f16_e32 v107, v37.h\n"
      "v_cvt_f32_f16_e32 v108, v38.l\n"
      "v_cvt_f32_f16_e32 v109, v38.h\n"
      "v_cvt_f32_f16_e32 v110, v39.l\n"
      "v_cvt_f32_f16_e32 v111, v39.h\n"
      "v_cvt_f32_f16_e32 v112, v40.l\n"
      "v_cvt_f32_f16_e32 v113, v40.h\n"
      "v_cvt_f32_f16_e32 v114, v41.l\n"
      "v_cvt_f32_f16_e32 v115, v41.h\n"
      "v_cvt_f32_f16_e32 v116, v42.l\n"
      "v_cvt_f32_f16_e32 v117, v42.h\n"
      "v_cvt_f32_f16_e32 v118, v43.l\n"
      "v_cvt_f32_f16_e32 v119, v43.h\n"
      "v_cvt_f32_f16_e32 v120, v44.l\n"
      "v_cvt_f32_f16_e32 v121, v44.h\n"
      "v_cvt_f32_f16_e32 v122, v45.l\n"
      "v_cvt_f32_f16_e32 v123, v45.h\n"
      "v_cvt_f32_f16_e32 v124, v46.l\n"
      "v_cvt_f32_f16_e32 v125, v46.h\n"
      "v_cvt_f32_f16_e32 v126, v47.l\n"
      "v_cvt_f32_f16_e32 v127, v47.h\n"
      "v_cvt_f32_f16_e32 v128, v48.l\n"
      "v_cvt_f32_f16_e32 v129, v48.h\n"
      "v_cvt_f32_f16_e32 v130, v49.l\n"
      "v_cvt_f32_f16_e32 v131, v49.h\n"
      "v_cvt_f32_f16_e32 v132, v50.l\n"
      "v_cvt_f32_f16_e32 v133, v50.h\n"
      "v_cvt_f32_f16_e32 v134, v51.l\n"
      "v_cvt_f32_f16_e32 v135, v51.h\n"
      "v_cvt_f32_f16_e32 v136, v52.l\n"
      "v_cvt_f32_f16_e32 v137, v52.h\n"
      "v_cvt_f32_f16_e32 v138, v53.l\n"
      "v_cvt_f32_f16_e32 v139, v53.h\n"
      "v_cvt_f32_f16_e32 v140, v54.l\n"
      "v_cvt_f32_f16_e32 v141, v54.h\n"
      "v_cvt_f32_f16_e32 v142, v55.l\n"
      "v_cvt_f32_f16_e32 v143, v55.h\n"
      "v_cvt_f32_f16_e32 v144, v56.l\n"
      "v_cvt_f32_f16_e32 v145, v56.h\n"
      "v_cvt_f32_f16_e32 v146, v57.l\n"
      "v_cvt_f32_f16_e32 v147, v57.h\n"
      "v_cvt_f32_f16_e32 v148, v58.l\n"
      "v_cvt_f32_f16_e32 v149, v58.h\n"
      "v_cvt_f32_f16_e32 v150, v59.l\n"
      "v_cvt_f32_f16_e32 v151, v59.h\n"
      "v_cvt_f32_f16_e32 v152, v60.l\n"
      "v_cvt_f32_f16_e32 v153, v60.h\n"
      "v_cvt_f32_f16_e32 v154, v61.l\n"
      "v_cvt_f32_f16_e32 v155, v61.h\n"
      "v_cvt_f32_f16_e32 v156, v62.l\n"
      "v_cvt_f32_f16_e32 v157, v62.h\n"
      "v_cvt_f32_f16_e32 v158, v63.l\n"
      "v_cvt_f32_f16_e32 v159, v63.h\n"
      "v_cvt_f32_f16_e32 v160, v64.l\n"
      "v_cvt_f32_f16_e32 v161, v64.h\n"
      "v_cvt_f32_f16_e32 v162, v65.l\n"
      "v_cvt_f32_f16_e32 v163, v65.h\n"
      "v_cvt_f32_f16_e32 v164, v66.l\n"
      "v_cvt_f32_f16_e32 v165, v66.h\n"
      "v_cvt_f32_f16_e32 v166, v67.l\n"
      "v_cvt_f32_f16_e32 v167, v67.h\n"
      "v_cvt_f32_f16_e32 v168, v68.l\n"
      "v_cvt_f32_f16_e32 v169, v68.h\n"
      "v_cvt_f32_f16_e32 v170, v69.l\n"
      "v_cvt_f32_f16_e32 v171, v69.h\n"
      "v_cvt_f32_f16_e32 v172, v70.l\n"
      "v_cvt_f32_f16_e32 v173, v70.h\n"
      "v_cvt_f32_f16_e32 v174, v71.l\n"
      "v_cvt_f32_f16_e32 v175, v71.h\n"
      "v_cvt_f32_f16_e32 v176, v72.l\n"
      "v_cvt_f32_f16_e32 v177, v72.h\n"
      "v_cvt_f32_f16_e32 v178, v73.l\n"
      "v_cvt_f32_f16_e32 v179, v73.h\n"
      "v_cvt_f32_f16_e32 v180, v74.l\n"
      "v_cvt_f32_f16_e32 v181, v74.h\n"
      "v_cvt_f32_f16_e32 v182, v75.l\n"
      "v_cvt_f32_f16_e32 v183, v75.h\n"
      "v_cvt_f32_f16_e32 v184, v76.l\n"
      "v_cvt_f32_f16_e32 v185, v76.h\n"
      "v_cvt_f32_f16_e32 v186, v77.l\n"
      "v_cvt_f32_f16_e32 v187, v77.h\n"
      "v_cvt_f32_f16_e32 v188, v78.l\n"
      "v_cvt_f32_f16_e32 v189, v78.h\n"
      "v_cvt_f32_f16_e32 v190, v79.l\n"
      "v_cvt_f32_f16_e32 v191, v79.h\n"
      "v_cvt_f32_f16_e32 v192, v80.l\n"
      "v_cvt_f32_f16_e32 v193, v80.h\n"
      "v_cvt_f32_f16_e32 v194, v81.l\n"
      "v_cvt_f32_f16_e32 v195, v81.h\n"
      "v_cvt_f32_f16_e32 v196, v82.l\n"
      "v_cvt_f32_f16_e32 v197, v82.h\n"
      "v_cvt_f32_f16_e32 v198, v83.l\n"
      "v_cvt_f32_f16_e32 v199, v83.h\n"
      "v_cvt_f32_f16_e32 v200, v84.l\n"
      "v_cvt_f32_f16_e32 v201, v84.h\n"
      "v_cvt_f32_f16_e32 v202, v85.l\n"
      "v_cvt_f32_f16_e32 v203, v85.h\n"
      "v_cvt_f32_f16_e32 v204, v86.l\n"
      "v_cvt_f32_f16_e32 v205, v86.h\n"
      "v_cvt_f32_f16_e32 v206, v87.l\n"
      "v_cvt_f32_f16_e32 v207, v87.h\n"
      "v_cvt_f32_f16_e32 v208, v88.l\n"
      "v_cvt_f32_f16_e32 v209, v88.h\n"
      "v_cvt_f32_f16_e32 v210, v89.l\n"
      "v_cvt_f32_f16_e32 v211, v89.h\n"
      "v_cvt_f32_f16_e32 v212, v90.l\n"
      "v_cvt_f32_f16_e32 v213, v90.h\n"
      "v_cvt_f32_f16_e32 v214, v91.l\n"
      "v_cvt_f32_f16_e32 v215, v91.h\n"
      "v_cvt_f32_f16_e32 v216, v92.l\n"
      "v_cvt_f32_f16_e32 v217, v92.h\n"
      "v_cvt_f32_f16_e32 v218, v93.l\n"
      "v_cvt_f32_f16_e32 v219, v93.h\n"
      "v_cvt_f32_f16_e32 v220, v94.l\n"
      "v_cvt_f32_f16_e32 v221, v94.h\n"
      "v_cvt_f32_f16_e32 v222, v95.l\n"
      "v_cvt_f32_f16_e32 v223, v95.h\n"
      : "=&{v[96:127]}"(k0), "=&{v[128:159]}"(k1), "=&{v[160:191]}"(k2),
        "=&{v[192:223]}"(k3)
      : [a] "v"(key)
      : "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41",
        "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51",
        "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61",
        "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71",
        "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81",
        "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91",
        "v92", "v93", "v94", "v95", "memory");
  for (std::uint32_t t0 = t_first; t0 < t_end; ++t0) {
    const std::uint32_t complete = (base + t0) / ratio;
    if (complete <= budget)
      continue;
    const float* row = q + std::size_t{t0} * kSelectHeads * kSelectDim;
    float p0;
    float p1;
    float p2;
    float p3;
    asm volatile(
        "s_load_b512 s[32:47], %[q], 0x0\n"
        "s_load_b512 s[48:63], %[q], 0x40\n"
        "s_load_b512 s[64:79], %[q], 0x80\n"
        "s_load_b512 s[80:95], %[q], 0xc0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_mul_f32 v32, s32, v96 :: v_dual_mul_f32 v33, s33, v97\n"
        "v_dual_mul_f32 v34, s34, v98 :: v_dual_mul_f32 v35, s35, v99\n"
        "v_dual_mul_f32 v36, s36, v100 :: v_dual_mul_f32 v37, s37, v101\n"
        "v_dual_mul_f32 v38, s38, v102 :: v_dual_mul_f32 v39, s39, v103\n"
        "v_dual_mul_f32 v40, s40, v104 :: v_dual_mul_f32 v41, s41, v105\n"
        "v_dual_mul_f32 v42, s42, v106 :: v_dual_mul_f32 v43, s43, v107\n"
        "v_dual_mul_f32 v44, s44, v108 :: v_dual_mul_f32 v45, s45, v109\n"
        "v_dual_mul_f32 v46, s46, v110 :: v_dual_mul_f32 v47, s47, v111\n"
        "v_dual_mul_f32 v48, s48, v112 :: v_dual_mul_f32 v49, s49, v113\n"
        "v_dual_mul_f32 v50, s50, v114 :: v_dual_mul_f32 v51, s51, v115\n"
        "v_dual_mul_f32 v52, s52, v116 :: v_dual_mul_f32 v53, s53, v117\n"
        "v_dual_mul_f32 v54, s54, v118 :: v_dual_mul_f32 v55, s55, v119\n"
        "v_dual_mul_f32 v56, s56, v120 :: v_dual_mul_f32 v57, s57, v121\n"
        "v_dual_mul_f32 v58, s58, v122 :: v_dual_mul_f32 v59, s59, v123\n"
        "v_dual_mul_f32 v60, s60, v124 :: v_dual_mul_f32 v61, s61, v125\n"
        "v_dual_mul_f32 v62, s62, v126 :: v_dual_mul_f32 v63, s63, v127\n"
        "v_dual_fmac_f32 v32, s64, v128 :: v_dual_fmac_f32 v33, s65, v129\n"
        "v_dual_fmac_f32 v34, s66, v130 :: v_dual_fmac_f32 v35, s67, v131\n"
        "v_dual_fmac_f32 v36, s68, v132 :: v_dual_fmac_f32 v37, s69, v133\n"
        "v_dual_fmac_f32 v38, s70, v134 :: v_dual_fmac_f32 v39, s71, v135\n"
        "v_dual_fmac_f32 v40, s72, v136 :: v_dual_fmac_f32 v41, s73, v137\n"
        "v_dual_fmac_f32 v42, s74, v138 :: v_dual_fmac_f32 v43, s75, v139\n"
        "v_dual_fmac_f32 v44, s76, v140 :: v_dual_fmac_f32 v45, s77, v141\n"
        "v_dual_fmac_f32 v46, s78, v142 :: v_dual_fmac_f32 v47, s79, v143\n"
        "v_dual_fmac_f32 v48, s80, v144 :: v_dual_fmac_f32 v49, s81, v145\n"
        "v_dual_fmac_f32 v50, s82, v146 :: v_dual_fmac_f32 v51, s83, v147\n"
        "v_dual_fmac_f32 v52, s84, v148 :: v_dual_fmac_f32 v53, s85, v149\n"
        "v_dual_fmac_f32 v54, s86, v150 :: v_dual_fmac_f32 v55, s87, v151\n"
        "v_dual_fmac_f32 v56, s88, v152 :: v_dual_fmac_f32 v57, s89, v153\n"
        "v_dual_fmac_f32 v58, s90, v154 :: v_dual_fmac_f32 v59, s91, v155\n"
        "v_dual_fmac_f32 v60, s92, v156 :: v_dual_fmac_f32 v61, s93, v157\n"
        "v_dual_fmac_f32 v62, s94, v158 :: v_dual_fmac_f32 v63, s95, v159\n"
        "s_load_b512 s[32:47], %[q], 0x100\n"
        "s_load_b512 s[48:63], %[q], 0x140\n"
        "s_load_b512 s[64:79], %[q], 0x180\n"
        "s_load_b512 s[80:95], %[q], 0x1c0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_fmac_f32 v32, s32, v160 :: v_dual_fmac_f32 v33, s33, v161\n"
        "v_dual_fmac_f32 v34, s34, v162 :: v_dual_fmac_f32 v35, s35, v163\n"
        "v_dual_fmac_f32 v36, s36, v164 :: v_dual_fmac_f32 v37, s37, v165\n"
        "v_dual_fmac_f32 v38, s38, v166 :: v_dual_fmac_f32 v39, s39, v167\n"
        "v_dual_fmac_f32 v40, s40, v168 :: v_dual_fmac_f32 v41, s41, v169\n"
        "v_dual_fmac_f32 v42, s42, v170 :: v_dual_fmac_f32 v43, s43, v171\n"
        "v_dual_fmac_f32 v44, s44, v172 :: v_dual_fmac_f32 v45, s45, v173\n"
        "v_dual_fmac_f32 v46, s46, v174 :: v_dual_fmac_f32 v47, s47, v175\n"
        "v_dual_fmac_f32 v48, s48, v176 :: v_dual_fmac_f32 v49, s49, v177\n"
        "v_dual_fmac_f32 v50, s50, v178 :: v_dual_fmac_f32 v51, s51, v179\n"
        "v_dual_fmac_f32 v52, s52, v180 :: v_dual_fmac_f32 v53, s53, v181\n"
        "v_dual_fmac_f32 v54, s54, v182 :: v_dual_fmac_f32 v55, s55, v183\n"
        "v_dual_fmac_f32 v56, s56, v184 :: v_dual_fmac_f32 v57, s57, v185\n"
        "v_dual_fmac_f32 v58, s58, v186 :: v_dual_fmac_f32 v59, s59, v187\n"
        "v_dual_fmac_f32 v60, s60, v188 :: v_dual_fmac_f32 v61, s61, v189\n"
        "v_dual_fmac_f32 v62, s62, v190 :: v_dual_fmac_f32 v63, s63, v191\n"
        "v_dual_fmac_f32 v32, s64, v192 :: v_dual_fmac_f32 v33, s65, v193\n"
        "v_dual_fmac_f32 v34, s66, v194 :: v_dual_fmac_f32 v35, s67, v195\n"
        "v_dual_fmac_f32 v36, s68, v196 :: v_dual_fmac_f32 v37, s69, v197\n"
        "v_dual_fmac_f32 v38, s70, v198 :: v_dual_fmac_f32 v39, s71, v199\n"
        "v_dual_fmac_f32 v40, s72, v200 :: v_dual_fmac_f32 v41, s73, v201\n"
        "v_dual_fmac_f32 v42, s74, v202 :: v_dual_fmac_f32 v43, s75, v203\n"
        "v_dual_fmac_f32 v44, s76, v204 :: v_dual_fmac_f32 v45, s77, v205\n"
        "v_dual_fmac_f32 v46, s78, v206 :: v_dual_fmac_f32 v47, s79, v207\n"
        "v_dual_fmac_f32 v48, s80, v208 :: v_dual_fmac_f32 v49, s81, v209\n"
        "v_dual_fmac_f32 v50, s82, v210 :: v_dual_fmac_f32 v51, s83, v211\n"
        "v_dual_fmac_f32 v52, s84, v212 :: v_dual_fmac_f32 v53, s85, v213\n"
        "v_dual_fmac_f32 v54, s86, v214 :: v_dual_fmac_f32 v55, s87, v215\n"
        "v_dual_fmac_f32 v56, s88, v216 :: v_dual_fmac_f32 v57, s89, v217\n"
        "v_dual_fmac_f32 v58, s90, v218 :: v_dual_fmac_f32 v59, s91, v219\n"
        "v_dual_fmac_f32 v60, s92, v220 :: v_dual_fmac_f32 v61, s93, v221\n"
        "v_dual_fmac_f32 v62, s94, v222 :: v_dual_fmac_f32 v63, s95, v223\n"
        "v_dual_add_f32 v32, v32, v48 :: v_dual_add_f32 v33, v33, v49\n"
        "v_dual_add_f32 v34, v34, v50 :: v_dual_add_f32 v35, v35, v51\n"
        "v_dual_add_f32 v36, v36, v52 :: v_dual_add_f32 v37, v37, v53\n"
        "v_dual_add_f32 v38, v38, v54 :: v_dual_add_f32 v39, v39, v55\n"
        "v_dual_add_f32 v40, v40, v56 :: v_dual_add_f32 v41, v41, v57\n"
        "v_dual_add_f32 v42, v42, v58 :: v_dual_add_f32 v43, v43, v59\n"
        "v_dual_add_f32 v44, v44, v60 :: v_dual_add_f32 v45, v45, v61\n"
        "v_dual_add_f32 v46, v46, v62 :: v_dual_add_f32 v47, v47, v63\n"
        "v_dual_add_f32 v32, v32, v40 :: v_dual_add_f32 v33, v33, v41\n"
        "v_dual_add_f32 v34, v34, v42 :: v_dual_add_f32 v35, v35, v43\n"
        "v_dual_add_f32 v36, v36, v44 :: v_dual_add_f32 v37, v37, v45\n"
        "v_dual_add_f32 v38, v38, v46 :: v_dual_add_f32 v39, v39, v47\n"
        "v_dual_add_f32 v32, v32, v36 :: v_dual_add_f32 v33, v33, v37\n"
        "v_dual_add_f32 v34, v34, v38 :: v_dual_add_f32 v35, v35, v39\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_add_f32 v32, v32, v34 :: v_dual_add_f32 v33, v33, v35\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_add_f32_e32 v28, v32, v33\n"
        "s_load_b512 s[32:47], %[q], 0x200\n"
        "s_load_b512 s[48:63], %[q], 0x240\n"
        "s_load_b512 s[64:79], %[q], 0x280\n"
        "s_load_b512 s[80:95], %[q], 0x2c0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_mul_f32 v32, s32, v96 :: v_dual_mul_f32 v33, s33, v97\n"
        "v_dual_mul_f32 v34, s34, v98 :: v_dual_mul_f32 v35, s35, v99\n"
        "v_dual_mul_f32 v36, s36, v100 :: v_dual_mul_f32 v37, s37, v101\n"
        "v_dual_mul_f32 v38, s38, v102 :: v_dual_mul_f32 v39, s39, v103\n"
        "v_dual_mul_f32 v40, s40, v104 :: v_dual_mul_f32 v41, s41, v105\n"
        "v_dual_mul_f32 v42, s42, v106 :: v_dual_mul_f32 v43, s43, v107\n"
        "v_dual_mul_f32 v44, s44, v108 :: v_dual_mul_f32 v45, s45, v109\n"
        "v_dual_mul_f32 v46, s46, v110 :: v_dual_mul_f32 v47, s47, v111\n"
        "v_dual_mul_f32 v48, s48, v112 :: v_dual_mul_f32 v49, s49, v113\n"
        "v_dual_mul_f32 v50, s50, v114 :: v_dual_mul_f32 v51, s51, v115\n"
        "v_dual_mul_f32 v52, s52, v116 :: v_dual_mul_f32 v53, s53, v117\n"
        "v_dual_mul_f32 v54, s54, v118 :: v_dual_mul_f32 v55, s55, v119\n"
        "v_dual_mul_f32 v56, s56, v120 :: v_dual_mul_f32 v57, s57, v121\n"
        "v_dual_mul_f32 v58, s58, v122 :: v_dual_mul_f32 v59, s59, v123\n"
        "v_dual_mul_f32 v60, s60, v124 :: v_dual_mul_f32 v61, s61, v125\n"
        "v_dual_mul_f32 v62, s62, v126 :: v_dual_mul_f32 v63, s63, v127\n"
        "v_dual_fmac_f32 v32, s64, v128 :: v_dual_fmac_f32 v33, s65, v129\n"
        "v_dual_fmac_f32 v34, s66, v130 :: v_dual_fmac_f32 v35, s67, v131\n"
        "v_dual_fmac_f32 v36, s68, v132 :: v_dual_fmac_f32 v37, s69, v133\n"
        "v_dual_fmac_f32 v38, s70, v134 :: v_dual_fmac_f32 v39, s71, v135\n"
        "v_dual_fmac_f32 v40, s72, v136 :: v_dual_fmac_f32 v41, s73, v137\n"
        "v_dual_fmac_f32 v42, s74, v138 :: v_dual_fmac_f32 v43, s75, v139\n"
        "v_dual_fmac_f32 v44, s76, v140 :: v_dual_fmac_f32 v45, s77, v141\n"
        "v_dual_fmac_f32 v46, s78, v142 :: v_dual_fmac_f32 v47, s79, v143\n"
        "v_dual_fmac_f32 v48, s80, v144 :: v_dual_fmac_f32 v49, s81, v145\n"
        "v_dual_fmac_f32 v50, s82, v146 :: v_dual_fmac_f32 v51, s83, v147\n"
        "v_dual_fmac_f32 v52, s84, v148 :: v_dual_fmac_f32 v53, s85, v149\n"
        "v_dual_fmac_f32 v54, s86, v150 :: v_dual_fmac_f32 v55, s87, v151\n"
        "v_dual_fmac_f32 v56, s88, v152 :: v_dual_fmac_f32 v57, s89, v153\n"
        "v_dual_fmac_f32 v58, s90, v154 :: v_dual_fmac_f32 v59, s91, v155\n"
        "v_dual_fmac_f32 v60, s92, v156 :: v_dual_fmac_f32 v61, s93, v157\n"
        "v_dual_fmac_f32 v62, s94, v158 :: v_dual_fmac_f32 v63, s95, v159\n"
        "s_load_b512 s[32:47], %[q], 0x300\n"
        "s_load_b512 s[48:63], %[q], 0x340\n"
        "s_load_b512 s[64:79], %[q], 0x380\n"
        "s_load_b512 s[80:95], %[q], 0x3c0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_fmac_f32 v32, s32, v160 :: v_dual_fmac_f32 v33, s33, v161\n"
        "v_dual_fmac_f32 v34, s34, v162 :: v_dual_fmac_f32 v35, s35, v163\n"
        "v_dual_fmac_f32 v36, s36, v164 :: v_dual_fmac_f32 v37, s37, v165\n"
        "v_dual_fmac_f32 v38, s38, v166 :: v_dual_fmac_f32 v39, s39, v167\n"
        "v_dual_fmac_f32 v40, s40, v168 :: v_dual_fmac_f32 v41, s41, v169\n"
        "v_dual_fmac_f32 v42, s42, v170 :: v_dual_fmac_f32 v43, s43, v171\n"
        "v_dual_fmac_f32 v44, s44, v172 :: v_dual_fmac_f32 v45, s45, v173\n"
        "v_dual_fmac_f32 v46, s46, v174 :: v_dual_fmac_f32 v47, s47, v175\n"
        "v_dual_fmac_f32 v48, s48, v176 :: v_dual_fmac_f32 v49, s49, v177\n"
        "v_dual_fmac_f32 v50, s50, v178 :: v_dual_fmac_f32 v51, s51, v179\n"
        "v_dual_fmac_f32 v52, s52, v180 :: v_dual_fmac_f32 v53, s53, v181\n"
        "v_dual_fmac_f32 v54, s54, v182 :: v_dual_fmac_f32 v55, s55, v183\n"
        "v_dual_fmac_f32 v56, s56, v184 :: v_dual_fmac_f32 v57, s57, v185\n"
        "v_dual_fmac_f32 v58, s58, v186 :: v_dual_fmac_f32 v59, s59, v187\n"
        "v_dual_fmac_f32 v60, s60, v188 :: v_dual_fmac_f32 v61, s61, v189\n"
        "v_dual_fmac_f32 v62, s62, v190 :: v_dual_fmac_f32 v63, s63, v191\n"
        "v_dual_fmac_f32 v32, s64, v192 :: v_dual_fmac_f32 v33, s65, v193\n"
        "v_dual_fmac_f32 v34, s66, v194 :: v_dual_fmac_f32 v35, s67, v195\n"
        "v_dual_fmac_f32 v36, s68, v196 :: v_dual_fmac_f32 v37, s69, v197\n"
        "v_dual_fmac_f32 v38, s70, v198 :: v_dual_fmac_f32 v39, s71, v199\n"
        "v_dual_fmac_f32 v40, s72, v200 :: v_dual_fmac_f32 v41, s73, v201\n"
        "v_dual_fmac_f32 v42, s74, v202 :: v_dual_fmac_f32 v43, s75, v203\n"
        "v_dual_fmac_f32 v44, s76, v204 :: v_dual_fmac_f32 v45, s77, v205\n"
        "v_dual_fmac_f32 v46, s78, v206 :: v_dual_fmac_f32 v47, s79, v207\n"
        "v_dual_fmac_f32 v48, s80, v208 :: v_dual_fmac_f32 v49, s81, v209\n"
        "v_dual_fmac_f32 v50, s82, v210 :: v_dual_fmac_f32 v51, s83, v211\n"
        "v_dual_fmac_f32 v52, s84, v212 :: v_dual_fmac_f32 v53, s85, v213\n"
        "v_dual_fmac_f32 v54, s86, v214 :: v_dual_fmac_f32 v55, s87, v215\n"
        "v_dual_fmac_f32 v56, s88, v216 :: v_dual_fmac_f32 v57, s89, v217\n"
        "v_dual_fmac_f32 v58, s90, v218 :: v_dual_fmac_f32 v59, s91, v219\n"
        "v_dual_fmac_f32 v60, s92, v220 :: v_dual_fmac_f32 v61, s93, v221\n"
        "v_dual_fmac_f32 v62, s94, v222 :: v_dual_fmac_f32 v63, s95, v223\n"
        "v_dual_add_f32 v32, v32, v48 :: v_dual_add_f32 v33, v33, v49\n"
        "v_dual_add_f32 v34, v34, v50 :: v_dual_add_f32 v35, v35, v51\n"
        "v_dual_add_f32 v36, v36, v52 :: v_dual_add_f32 v37, v37, v53\n"
        "v_dual_add_f32 v38, v38, v54 :: v_dual_add_f32 v39, v39, v55\n"
        "v_dual_add_f32 v40, v40, v56 :: v_dual_add_f32 v41, v41, v57\n"
        "v_dual_add_f32 v42, v42, v58 :: v_dual_add_f32 v43, v43, v59\n"
        "v_dual_add_f32 v44, v44, v60 :: v_dual_add_f32 v45, v45, v61\n"
        "v_dual_add_f32 v46, v46, v62 :: v_dual_add_f32 v47, v47, v63\n"
        "v_dual_add_f32 v32, v32, v40 :: v_dual_add_f32 v33, v33, v41\n"
        "v_dual_add_f32 v34, v34, v42 :: v_dual_add_f32 v35, v35, v43\n"
        "v_dual_add_f32 v36, v36, v44 :: v_dual_add_f32 v37, v37, v45\n"
        "v_dual_add_f32 v38, v38, v46 :: v_dual_add_f32 v39, v39, v47\n"
        "v_dual_add_f32 v32, v32, v36 :: v_dual_add_f32 v33, v33, v37\n"
        "v_dual_add_f32 v34, v34, v38 :: v_dual_add_f32 v35, v35, v39\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_add_f32 v32, v32, v34 :: v_dual_add_f32 v33, v33, v35\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_add_f32_e32 v29, v32, v33\n"
        "s_load_b512 s[32:47], %[q], 0x400\n"
        "s_load_b512 s[48:63], %[q], 0x440\n"
        "s_load_b512 s[64:79], %[q], 0x480\n"
        "s_load_b512 s[80:95], %[q], 0x4c0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_mul_f32 v32, s32, v96 :: v_dual_mul_f32 v33, s33, v97\n"
        "v_dual_mul_f32 v34, s34, v98 :: v_dual_mul_f32 v35, s35, v99\n"
        "v_dual_mul_f32 v36, s36, v100 :: v_dual_mul_f32 v37, s37, v101\n"
        "v_dual_mul_f32 v38, s38, v102 :: v_dual_mul_f32 v39, s39, v103\n"
        "v_dual_mul_f32 v40, s40, v104 :: v_dual_mul_f32 v41, s41, v105\n"
        "v_dual_mul_f32 v42, s42, v106 :: v_dual_mul_f32 v43, s43, v107\n"
        "v_dual_mul_f32 v44, s44, v108 :: v_dual_mul_f32 v45, s45, v109\n"
        "v_dual_mul_f32 v46, s46, v110 :: v_dual_mul_f32 v47, s47, v111\n"
        "v_dual_mul_f32 v48, s48, v112 :: v_dual_mul_f32 v49, s49, v113\n"
        "v_dual_mul_f32 v50, s50, v114 :: v_dual_mul_f32 v51, s51, v115\n"
        "v_dual_mul_f32 v52, s52, v116 :: v_dual_mul_f32 v53, s53, v117\n"
        "v_dual_mul_f32 v54, s54, v118 :: v_dual_mul_f32 v55, s55, v119\n"
        "v_dual_mul_f32 v56, s56, v120 :: v_dual_mul_f32 v57, s57, v121\n"
        "v_dual_mul_f32 v58, s58, v122 :: v_dual_mul_f32 v59, s59, v123\n"
        "v_dual_mul_f32 v60, s60, v124 :: v_dual_mul_f32 v61, s61, v125\n"
        "v_dual_mul_f32 v62, s62, v126 :: v_dual_mul_f32 v63, s63, v127\n"
        "v_dual_fmac_f32 v32, s64, v128 :: v_dual_fmac_f32 v33, s65, v129\n"
        "v_dual_fmac_f32 v34, s66, v130 :: v_dual_fmac_f32 v35, s67, v131\n"
        "v_dual_fmac_f32 v36, s68, v132 :: v_dual_fmac_f32 v37, s69, v133\n"
        "v_dual_fmac_f32 v38, s70, v134 :: v_dual_fmac_f32 v39, s71, v135\n"
        "v_dual_fmac_f32 v40, s72, v136 :: v_dual_fmac_f32 v41, s73, v137\n"
        "v_dual_fmac_f32 v42, s74, v138 :: v_dual_fmac_f32 v43, s75, v139\n"
        "v_dual_fmac_f32 v44, s76, v140 :: v_dual_fmac_f32 v45, s77, v141\n"
        "v_dual_fmac_f32 v46, s78, v142 :: v_dual_fmac_f32 v47, s79, v143\n"
        "v_dual_fmac_f32 v48, s80, v144 :: v_dual_fmac_f32 v49, s81, v145\n"
        "v_dual_fmac_f32 v50, s82, v146 :: v_dual_fmac_f32 v51, s83, v147\n"
        "v_dual_fmac_f32 v52, s84, v148 :: v_dual_fmac_f32 v53, s85, v149\n"
        "v_dual_fmac_f32 v54, s86, v150 :: v_dual_fmac_f32 v55, s87, v151\n"
        "v_dual_fmac_f32 v56, s88, v152 :: v_dual_fmac_f32 v57, s89, v153\n"
        "v_dual_fmac_f32 v58, s90, v154 :: v_dual_fmac_f32 v59, s91, v155\n"
        "v_dual_fmac_f32 v60, s92, v156 :: v_dual_fmac_f32 v61, s93, v157\n"
        "v_dual_fmac_f32 v62, s94, v158 :: v_dual_fmac_f32 v63, s95, v159\n"
        "s_load_b512 s[32:47], %[q], 0x500\n"
        "s_load_b512 s[48:63], %[q], 0x540\n"
        "s_load_b512 s[64:79], %[q], 0x580\n"
        "s_load_b512 s[80:95], %[q], 0x5c0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_fmac_f32 v32, s32, v160 :: v_dual_fmac_f32 v33, s33, v161\n"
        "v_dual_fmac_f32 v34, s34, v162 :: v_dual_fmac_f32 v35, s35, v163\n"
        "v_dual_fmac_f32 v36, s36, v164 :: v_dual_fmac_f32 v37, s37, v165\n"
        "v_dual_fmac_f32 v38, s38, v166 :: v_dual_fmac_f32 v39, s39, v167\n"
        "v_dual_fmac_f32 v40, s40, v168 :: v_dual_fmac_f32 v41, s41, v169\n"
        "v_dual_fmac_f32 v42, s42, v170 :: v_dual_fmac_f32 v43, s43, v171\n"
        "v_dual_fmac_f32 v44, s44, v172 :: v_dual_fmac_f32 v45, s45, v173\n"
        "v_dual_fmac_f32 v46, s46, v174 :: v_dual_fmac_f32 v47, s47, v175\n"
        "v_dual_fmac_f32 v48, s48, v176 :: v_dual_fmac_f32 v49, s49, v177\n"
        "v_dual_fmac_f32 v50, s50, v178 :: v_dual_fmac_f32 v51, s51, v179\n"
        "v_dual_fmac_f32 v52, s52, v180 :: v_dual_fmac_f32 v53, s53, v181\n"
        "v_dual_fmac_f32 v54, s54, v182 :: v_dual_fmac_f32 v55, s55, v183\n"
        "v_dual_fmac_f32 v56, s56, v184 :: v_dual_fmac_f32 v57, s57, v185\n"
        "v_dual_fmac_f32 v58, s58, v186 :: v_dual_fmac_f32 v59, s59, v187\n"
        "v_dual_fmac_f32 v60, s60, v188 :: v_dual_fmac_f32 v61, s61, v189\n"
        "v_dual_fmac_f32 v62, s62, v190 :: v_dual_fmac_f32 v63, s63, v191\n"
        "v_dual_fmac_f32 v32, s64, v192 :: v_dual_fmac_f32 v33, s65, v193\n"
        "v_dual_fmac_f32 v34, s66, v194 :: v_dual_fmac_f32 v35, s67, v195\n"
        "v_dual_fmac_f32 v36, s68, v196 :: v_dual_fmac_f32 v37, s69, v197\n"
        "v_dual_fmac_f32 v38, s70, v198 :: v_dual_fmac_f32 v39, s71, v199\n"
        "v_dual_fmac_f32 v40, s72, v200 :: v_dual_fmac_f32 v41, s73, v201\n"
        "v_dual_fmac_f32 v42, s74, v202 :: v_dual_fmac_f32 v43, s75, v203\n"
        "v_dual_fmac_f32 v44, s76, v204 :: v_dual_fmac_f32 v45, s77, v205\n"
        "v_dual_fmac_f32 v46, s78, v206 :: v_dual_fmac_f32 v47, s79, v207\n"
        "v_dual_fmac_f32 v48, s80, v208 :: v_dual_fmac_f32 v49, s81, v209\n"
        "v_dual_fmac_f32 v50, s82, v210 :: v_dual_fmac_f32 v51, s83, v211\n"
        "v_dual_fmac_f32 v52, s84, v212 :: v_dual_fmac_f32 v53, s85, v213\n"
        "v_dual_fmac_f32 v54, s86, v214 :: v_dual_fmac_f32 v55, s87, v215\n"
        "v_dual_fmac_f32 v56, s88, v216 :: v_dual_fmac_f32 v57, s89, v217\n"
        "v_dual_fmac_f32 v58, s90, v218 :: v_dual_fmac_f32 v59, s91, v219\n"
        "v_dual_fmac_f32 v60, s92, v220 :: v_dual_fmac_f32 v61, s93, v221\n"
        "v_dual_fmac_f32 v62, s94, v222 :: v_dual_fmac_f32 v63, s95, v223\n"
        "v_dual_add_f32 v32, v32, v48 :: v_dual_add_f32 v33, v33, v49\n"
        "v_dual_add_f32 v34, v34, v50 :: v_dual_add_f32 v35, v35, v51\n"
        "v_dual_add_f32 v36, v36, v52 :: v_dual_add_f32 v37, v37, v53\n"
        "v_dual_add_f32 v38, v38, v54 :: v_dual_add_f32 v39, v39, v55\n"
        "v_dual_add_f32 v40, v40, v56 :: v_dual_add_f32 v41, v41, v57\n"
        "v_dual_add_f32 v42, v42, v58 :: v_dual_add_f32 v43, v43, v59\n"
        "v_dual_add_f32 v44, v44, v60 :: v_dual_add_f32 v45, v45, v61\n"
        "v_dual_add_f32 v46, v46, v62 :: v_dual_add_f32 v47, v47, v63\n"
        "v_dual_add_f32 v32, v32, v40 :: v_dual_add_f32 v33, v33, v41\n"
        "v_dual_add_f32 v34, v34, v42 :: v_dual_add_f32 v35, v35, v43\n"
        "v_dual_add_f32 v36, v36, v44 :: v_dual_add_f32 v37, v37, v45\n"
        "v_dual_add_f32 v38, v38, v46 :: v_dual_add_f32 v39, v39, v47\n"
        "v_dual_add_f32 v32, v32, v36 :: v_dual_add_f32 v33, v33, v37\n"
        "v_dual_add_f32 v34, v34, v38 :: v_dual_add_f32 v35, v35, v39\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_add_f32 v32, v32, v34 :: v_dual_add_f32 v33, v33, v35\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_add_f32_e32 v30, v32, v33\n"
        "s_load_b512 s[32:47], %[q], 0x600\n"
        "s_load_b512 s[48:63], %[q], 0x640\n"
        "s_load_b512 s[64:79], %[q], 0x680\n"
        "s_load_b512 s[80:95], %[q], 0x6c0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_mul_f32 v32, s32, v96 :: v_dual_mul_f32 v33, s33, v97\n"
        "v_dual_mul_f32 v34, s34, v98 :: v_dual_mul_f32 v35, s35, v99\n"
        "v_dual_mul_f32 v36, s36, v100 :: v_dual_mul_f32 v37, s37, v101\n"
        "v_dual_mul_f32 v38, s38, v102 :: v_dual_mul_f32 v39, s39, v103\n"
        "v_dual_mul_f32 v40, s40, v104 :: v_dual_mul_f32 v41, s41, v105\n"
        "v_dual_mul_f32 v42, s42, v106 :: v_dual_mul_f32 v43, s43, v107\n"
        "v_dual_mul_f32 v44, s44, v108 :: v_dual_mul_f32 v45, s45, v109\n"
        "v_dual_mul_f32 v46, s46, v110 :: v_dual_mul_f32 v47, s47, v111\n"
        "v_dual_mul_f32 v48, s48, v112 :: v_dual_mul_f32 v49, s49, v113\n"
        "v_dual_mul_f32 v50, s50, v114 :: v_dual_mul_f32 v51, s51, v115\n"
        "v_dual_mul_f32 v52, s52, v116 :: v_dual_mul_f32 v53, s53, v117\n"
        "v_dual_mul_f32 v54, s54, v118 :: v_dual_mul_f32 v55, s55, v119\n"
        "v_dual_mul_f32 v56, s56, v120 :: v_dual_mul_f32 v57, s57, v121\n"
        "v_dual_mul_f32 v58, s58, v122 :: v_dual_mul_f32 v59, s59, v123\n"
        "v_dual_mul_f32 v60, s60, v124 :: v_dual_mul_f32 v61, s61, v125\n"
        "v_dual_mul_f32 v62, s62, v126 :: v_dual_mul_f32 v63, s63, v127\n"
        "v_dual_fmac_f32 v32, s64, v128 :: v_dual_fmac_f32 v33, s65, v129\n"
        "v_dual_fmac_f32 v34, s66, v130 :: v_dual_fmac_f32 v35, s67, v131\n"
        "v_dual_fmac_f32 v36, s68, v132 :: v_dual_fmac_f32 v37, s69, v133\n"
        "v_dual_fmac_f32 v38, s70, v134 :: v_dual_fmac_f32 v39, s71, v135\n"
        "v_dual_fmac_f32 v40, s72, v136 :: v_dual_fmac_f32 v41, s73, v137\n"
        "v_dual_fmac_f32 v42, s74, v138 :: v_dual_fmac_f32 v43, s75, v139\n"
        "v_dual_fmac_f32 v44, s76, v140 :: v_dual_fmac_f32 v45, s77, v141\n"
        "v_dual_fmac_f32 v46, s78, v142 :: v_dual_fmac_f32 v47, s79, v143\n"
        "v_dual_fmac_f32 v48, s80, v144 :: v_dual_fmac_f32 v49, s81, v145\n"
        "v_dual_fmac_f32 v50, s82, v146 :: v_dual_fmac_f32 v51, s83, v147\n"
        "v_dual_fmac_f32 v52, s84, v148 :: v_dual_fmac_f32 v53, s85, v149\n"
        "v_dual_fmac_f32 v54, s86, v150 :: v_dual_fmac_f32 v55, s87, v151\n"
        "v_dual_fmac_f32 v56, s88, v152 :: v_dual_fmac_f32 v57, s89, v153\n"
        "v_dual_fmac_f32 v58, s90, v154 :: v_dual_fmac_f32 v59, s91, v155\n"
        "v_dual_fmac_f32 v60, s92, v156 :: v_dual_fmac_f32 v61, s93, v157\n"
        "v_dual_fmac_f32 v62, s94, v158 :: v_dual_fmac_f32 v63, s95, v159\n"
        "s_load_b512 s[32:47], %[q], 0x700\n"
        "s_load_b512 s[48:63], %[q], 0x740\n"
        "s_load_b512 s[64:79], %[q], 0x780\n"
        "s_load_b512 s[80:95], %[q], 0x7c0\n"
        "s_waitcnt lgkmcnt(0)\n"
        "v_dual_fmac_f32 v32, s32, v160 :: v_dual_fmac_f32 v33, s33, v161\n"
        "v_dual_fmac_f32 v34, s34, v162 :: v_dual_fmac_f32 v35, s35, v163\n"
        "v_dual_fmac_f32 v36, s36, v164 :: v_dual_fmac_f32 v37, s37, v165\n"
        "v_dual_fmac_f32 v38, s38, v166 :: v_dual_fmac_f32 v39, s39, v167\n"
        "v_dual_fmac_f32 v40, s40, v168 :: v_dual_fmac_f32 v41, s41, v169\n"
        "v_dual_fmac_f32 v42, s42, v170 :: v_dual_fmac_f32 v43, s43, v171\n"
        "v_dual_fmac_f32 v44, s44, v172 :: v_dual_fmac_f32 v45, s45, v173\n"
        "v_dual_fmac_f32 v46, s46, v174 :: v_dual_fmac_f32 v47, s47, v175\n"
        "v_dual_fmac_f32 v48, s48, v176 :: v_dual_fmac_f32 v49, s49, v177\n"
        "v_dual_fmac_f32 v50, s50, v178 :: v_dual_fmac_f32 v51, s51, v179\n"
        "v_dual_fmac_f32 v52, s52, v180 :: v_dual_fmac_f32 v53, s53, v181\n"
        "v_dual_fmac_f32 v54, s54, v182 :: v_dual_fmac_f32 v55, s55, v183\n"
        "v_dual_fmac_f32 v56, s56, v184 :: v_dual_fmac_f32 v57, s57, v185\n"
        "v_dual_fmac_f32 v58, s58, v186 :: v_dual_fmac_f32 v59, s59, v187\n"
        "v_dual_fmac_f32 v60, s60, v188 :: v_dual_fmac_f32 v61, s61, v189\n"
        "v_dual_fmac_f32 v62, s62, v190 :: v_dual_fmac_f32 v63, s63, v191\n"
        "v_dual_fmac_f32 v32, s64, v192 :: v_dual_fmac_f32 v33, s65, v193\n"
        "v_dual_fmac_f32 v34, s66, v194 :: v_dual_fmac_f32 v35, s67, v195\n"
        "v_dual_fmac_f32 v36, s68, v196 :: v_dual_fmac_f32 v37, s69, v197\n"
        "v_dual_fmac_f32 v38, s70, v198 :: v_dual_fmac_f32 v39, s71, v199\n"
        "v_dual_fmac_f32 v40, s72, v200 :: v_dual_fmac_f32 v41, s73, v201\n"
        "v_dual_fmac_f32 v42, s74, v202 :: v_dual_fmac_f32 v43, s75, v203\n"
        "v_dual_fmac_f32 v44, s76, v204 :: v_dual_fmac_f32 v45, s77, v205\n"
        "v_dual_fmac_f32 v46, s78, v206 :: v_dual_fmac_f32 v47, s79, v207\n"
        "v_dual_fmac_f32 v48, s80, v208 :: v_dual_fmac_f32 v49, s81, v209\n"
        "v_dual_fmac_f32 v50, s82, v210 :: v_dual_fmac_f32 v51, s83, v211\n"
        "v_dual_fmac_f32 v52, s84, v212 :: v_dual_fmac_f32 v53, s85, v213\n"
        "v_dual_fmac_f32 v54, s86, v214 :: v_dual_fmac_f32 v55, s87, v215\n"
        "v_dual_fmac_f32 v56, s88, v216 :: v_dual_fmac_f32 v57, s89, v217\n"
        "v_dual_fmac_f32 v58, s90, v218 :: v_dual_fmac_f32 v59, s91, v219\n"
        "v_dual_fmac_f32 v60, s92, v220 :: v_dual_fmac_f32 v61, s93, v221\n"
        "v_dual_fmac_f32 v62, s94, v222 :: v_dual_fmac_f32 v63, s95, v223\n"
        "v_dual_add_f32 v32, v32, v48 :: v_dual_add_f32 v33, v33, v49\n"
        "v_dual_add_f32 v34, v34, v50 :: v_dual_add_f32 v35, v35, v51\n"
        "v_dual_add_f32 v36, v36, v52 :: v_dual_add_f32 v37, v37, v53\n"
        "v_dual_add_f32 v38, v38, v54 :: v_dual_add_f32 v39, v39, v55\n"
        "v_dual_add_f32 v40, v40, v56 :: v_dual_add_f32 v41, v41, v57\n"
        "v_dual_add_f32 v42, v42, v58 :: v_dual_add_f32 v43, v43, v59\n"
        "v_dual_add_f32 v44, v44, v60 :: v_dual_add_f32 v45, v45, v61\n"
        "v_dual_add_f32 v46, v46, v62 :: v_dual_add_f32 v47, v47, v63\n"
        "v_dual_add_f32 v32, v32, v40 :: v_dual_add_f32 v33, v33, v41\n"
        "v_dual_add_f32 v34, v34, v42 :: v_dual_add_f32 v35, v35, v43\n"
        "v_dual_add_f32 v36, v36, v44 :: v_dual_add_f32 v37, v37, v45\n"
        "v_dual_add_f32 v38, v38, v46 :: v_dual_add_f32 v39, v39, v47\n"
        "v_dual_add_f32 v32, v32, v36 :: v_dual_add_f32 v33, v33, v37\n"
        "v_dual_add_f32 v34, v34, v38 :: v_dual_add_f32 v35, v35, v39\n"
        "s_delay_alu instid0(VALU_DEP_2)\n"
        "v_dual_add_f32 v32, v32, v34 :: v_dual_add_f32 v33, v33, v35\n"
        "s_delay_alu instid0(VALU_DEP_1)\n"
        "v_add_f32_e32 v31, v32, v33\n"
        : "=&{v28}"(p0), "=&{v29}"(p1), "=&{v30}"(p2), "=&{v31}"(p3)
        : [q] "s"(row), "{v[96:127]}"(k0), "{v[128:159]}"(k1),
          "{v[160:191]}"(k2), "{v[192:223]}"(k3)
        : "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41",
          "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51",
          "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61",
          "v62", "v63", "s32", "s33", "s34", "s35", "s36", "s37", "s38", "s39",
          "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49",
          "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59",
          "s60", "s61", "s62", "s63", "s64", "s65", "s66", "s67", "s68", "s69",
          "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79",
          "s80", "s81", "s82", "s83", "s84", "s85", "s86", "s87", "s88", "s89",
          "s90", "s91", "s92", "s93", "s94", "s95", "memory");
    float total = 0.0F;
    total += fmaxf(p0, 0.0F);
    total += fmaxf(p1, 0.0F);
    total += fmaxf(p2, 0.0F);
    total += fmaxf(p3, 0.0F);
    if (b < complete)
      scores[std::size_t{t0} * max_blocks + b] = total;
  }
#else
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  for (std::uint32_t t0 = t_first; t0 < t_end; ++t0) {
    const std::uint32_t complete = (base + t0) / ratio;
    if (complete <= budget || b >= complete)
      continue;
    float total = 0.0F;
    for (unsigned h = 0; h < kSelectHeads; ++h) {
      const auto* query = q + (std::size_t{t0} * kSelectHeads + h) * kSelectDim;
      float partial[32];
      for (unsigned lane = 0; lane < 32; ++lane) {
        float dot = 0.0F;
        for (unsigned i = 0; i < 4; ++i) {
          const auto bits = static_cast<unsigned short>(
              key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
          dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                     dot);
        }
        partial[lane] = dot;
      }
      for (unsigned delta = 16; delta; delta >>= 1) {
        for (unsigned lane = 0; lane < delta; ++lane)
          partial[lane] += partial[lane + delta];
      }
      total += fmaxf(partial[0], 0.0F);
    }
    scores[std::size_t{t0} * max_blocks + b] = total;
  }
#endif
}

/// Locate a descending histogram rank cooperatively over kBins bins with a
/// kBlock-thread block. Each thread owns consecutive bins (threads past the
/// bins own none); state receives the bin, its remaining rank and count.
template<std::uint32_t kBins, std::uint32_t kBlock>
__device__ void FindHistogramThreshold(const std::uint32_t* histogram,
                                       std::uint32_t wanted,
                                       std::uint32_t* wave_sums,
                                       std::uint32_t* state) {
  constexpr std::uint32_t kBinsPerThread = kBins >= kBlock ? kBins / kBlock : 1;
  static_assert(kBins % kBinsPerThread == 0, "bins split evenly");
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  const bool owner = threadIdx.x < kBins / kBinsPerThread;
  const std::uint32_t first =
      owner ? kBins - 1 - threadIdx.x * kBinsPerThread : 0;
  std::uint32_t count = 0;
  if (owner) {
#pragma unroll
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j)
      count += histogram[first - j];
  }
  std::uint32_t inclusive = count;
#pragma unroll
  for (std::uint32_t distance = 1; distance < 32; distance *= 2) {
    const std::uint32_t other = __shfl_up(inclusive, distance);
    if (lane >= distance)
      inclusive += other;
  }
  if (lane == 31)
    wave_sums[wave] = inclusive;
  __syncthreads();
  std::uint32_t before = inclusive - count;
  for (std::uint32_t w = 0; w < wave; ++w)
    before += wave_sums[w];
  if (owner && before < wanted && before + count >= wanted) {
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j) {
      const std::uint32_t bin = first - j;
      const std::uint32_t bin_count = histogram[bin];
      if (before + bin_count >= wanted) {
        state[0] = bin;
        state[1] = wanted - before;
        state[2] = bin_count;
        break;
      }
      before += bin_count;
    }
  }
  __syncthreads();
}

/// Exact top-k over non-negative score bits. A sample chooses a histogram
/// window; a clipped threshold falls back to the full key range. At most
/// 4096 candidates are refined in LDS; larger bins use the original scores.
/// Every score participates, and the final mask keeps lowest-index ties.
/// Narrow batches use 1,024 threads per row: a single row's passes over its
/// scores are bound by how much one block keeps in flight.
/// With `kList` the row's marked blocks also go, in ascending order, to
/// lists[t * capacity ..] and their number to counts[t], as
/// CompactSelectionKernel writes them from the marks.
template<std::uint32_t kBlock, bool kList>
__device__ __forceinline__ void SelectMarkRow(
    std::uint32_t t, std::uint32_t* mask, const float* scores,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t mask_words,
    std::uint32_t max_blocks, std::uint32_t* lists, std::uint32_t* counts,
    std::uint32_t capacity) {
  __shared__ std::uint32_t candidates[4096];
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t candidate_count;
  __shared__ std::uint32_t wave_ties[kBlock / 32];
  __shared__ std::uint32_t state[3];  // threshold, remaining, bin count
  const std::uint32_t pos = *start_pos + first_token + t;
  const std::uint32_t complete = (pos + 1) / ratio;
  std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
    words[w] = complete <= budget ? 0xFFFFFFFFu : 0u;
  }
  // Other waves set bits in these words with atomicOr further down. The
  // barriers in between wait for LDS only, not for global stores, so
  // finish this initialisation before them.
  __threadfence_block();
  if (complete <= budget) {
    if constexpr (kList) {
      std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
      const std::uint32_t listed = min(complete, capacity);
      for (std::uint32_t b = threadIdx.x; b < listed; b += blockDim.x)
        out[b] = b;
      if (threadIdx.x == 0)
        counts[t] = listed;
    }
    return;
  }
  const auto* sc = reinterpret_cast<const std::uint32_t*>(
      scores + static_cast<std::size_t>(t) * max_blocks);
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  // Short rows already fit the original histogram cheaply.
  const bool windowed = complete >= 4096;
  std::uint32_t maximum = 0;
  if (windowed) {
    maximum = threadIdx.x < min(complete, kThreads) ? sc[threadIdx.x] : 0u;
#pragma unroll
    for (unsigned offset = 16; offset > 0; offset /= 2)
      maximum = max(maximum, XorLane(maximum, offset));
    if (lane == 0)
      wave_ties[wave] = maximum;
    __syncthreads();
    for (unsigned w = 0; w < kBlock / 32; ++w)
      maximum = max(maximum, wave_ties[w]);
  }
  // Finer bins reduce contention among scores with similar exponents.
  // The sample only places the window: clipped tails are still counted.
  unsigned prefix_bits = windowed ? 14 : 20;
  unsigned base =
      (maximum >> prefix_bits) > 2047 ? (maximum >> prefix_bits) - 2047 : 0;
  if (threadIdx.x == 0)
    candidate_count = 0;
  // Visit every score of the row. Aligned rows give each thread four
  // 16-byte loads per step, issued before any of them is used.
  const auto for_each_score = [&](auto&& visit) {
    constexpr std::uint32_t kLoads = 4;
    constexpr std::uint32_t kStep = kLoads * 4;
    for (std::uint32_t b = threadIdx.x * kStep; b < complete;
         b += blockDim.x * kStep) {
      if (b + kStep - 1 < complete && max_blocks % 4 == 0) {
        uint4 v[kLoads];
#pragma unroll
        for (std::uint32_t j = 0; j < kLoads; ++j)
          v[j] = *reinterpret_cast<const uint4*>(sc + b + (j * 4));
#pragma unroll
        for (std::uint32_t j = 0; j < kLoads; ++j) {
          visit(v[j].x);
          visit(v[j].y);
          visit(v[j].z);
          visit(v[j].w);
        }
      } else {
        for (std::uint32_t j = 0; j < kStep && b + j < complete; ++j)
          visit(sc[b + j]);
      }
    }
  };
  for (unsigned attempt = 0; attempt < 2; ++attempt) {
    for (unsigned i = threadIdx.x; i < 4096; i += blockDim.x)
      candidates[i] = 0;
    __syncthreads();
    const auto bin = [&](std::uint32_t value) {
      const auto key = value >> prefix_bits;
      return key > base ? min(key - base, 4095u) : 0u;
    };
    for_each_score(
        [&](std::uint32_t v) { atomicAdd(&candidates[bin(v)], 1u); });
    __syncthreads();
    FindHistogramThreshold<4096, kBlock>(candidates, budget, wave_ties, state);
    if (!windowed || attempt != 0 ||
        (state[0] != 4095 && (state[0] != 0 || base == 0)))
      break;
    // A clipped threshold needs a histogram over the full 32-bit keys.
    prefix_bits = 20;
    base = 0;
  }
  std::uint32_t prefix = (base + state[0]) << prefix_bits;
  std::uint32_t remaining = state[1];
  // Reuse the first histogram as a bounded candidate list. If its bin is
  // larger, later radix passes read the original scores instead.
  const bool compact = state[2] <= 4096 && remaining != state[2];
  const std::uint32_t input_count = compact ? state[2] : complete;
  if (compact) {
    // Candidate order is irrelevant: only their values are refined.
    const auto keep = [&](std::uint32_t v) {
      if ((v & (~0u << prefix_bits)) == prefix)
        candidates[atomicAdd(&candidate_count, 1u)] = v;
    };
    for_each_score(keep);
    __syncthreads();
  }
  // A whole bin can be accepted as soon as its count fills the remaining
  // budget. Otherwise refine the remaining bits, at most eight per pass.
  for (unsigned bits = prefix_bits; bits > 0 && remaining != state[2];) {
    const unsigned digit_bits = min(bits, 8u);
    const std::uint32_t prefix_mask = ~0u << bits;
    bits -= digit_bits;
    const std::uint32_t radix_mask = (1u << digit_bits) - 1;
    if (threadIdx.x < 256)
      hist[threadIdx.x] = 0;
    __syncthreads();
    const auto count_digit = [&](std::uint32_t v) {
      if ((v & prefix_mask) == prefix)
        atomicAdd(&hist[(v >> bits) & radix_mask], 1u);
    };
    if (compact) {
      for (std::uint32_t b = threadIdx.x; b < input_count; b += blockDim.x)
        count_digit(candidates[b]);
    } else {
      for_each_score(count_digit);
    }
    __syncthreads();
    FindHistogramThreshold<256, kBlock>(hist, remaining, wave_ties, state);
    prefix |= state[0] << bits;
    remaining = state[1];
    __syncthreads();
  }
  const std::uint32_t threshold = prefix;
  if constexpr (kList) {
    // Thread i owns mask word i of each window: it reads the word's scores
    // once, and the ranks of its ties and of its blocks come from two scans.
    const auto scan = [&](std::uint32_t count, std::uint32_t* before) {
      std::uint32_t inclusive = count;
#pragma unroll
      for (std::uint32_t distance = 1; distance < 32; distance *= 2) {
        const std::uint32_t other = __shfl_up(inclusive, distance);
        if (lane >= distance)
          inclusive += other;
      }
      if (lane == 31)
        wave_ties[wave] = inclusive;
      __syncthreads();
      *before = inclusive - count;
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < kBlock / 32; ++w) {
        const std::uint32_t value = wave_ties[w];
        if (w < wave)
          *before += value;
        total += value;
      }
      __syncthreads();
      return total;
    };
    const std::uint32_t row_words = (complete + 31) / 32;
    const bool every_tie = remaining == state[2];
    std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
    std::uint32_t ties_before = 0;
    std::uint32_t written = 0;
    for (std::uint32_t w0 = 0; w0 < row_words; w0 += kBlock) {
      const std::uint32_t w = w0 + threadIdx.x;
      const std::uint32_t b0 = w * 32;
      std::uint32_t bits = 0;
      std::uint32_t ties = 0;
      if (w < row_words && b0 + 31 < complete && max_blocks % 4 == 0) {
        uint4 v[8];
#pragma unroll
        for (std::uint32_t j = 0; j < 8; ++j)
          v[j] = *reinterpret_cast<const uint4*>(sc + b0 + (j * 4));
#pragma unroll
        for (std::uint32_t j = 0; j < 8; ++j) {
          const std::uint32_t four[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
          for (std::uint32_t k = 0; k < 4; ++k) {
            bits |= (four[k] > threshold ? 1u : 0u) << (j * 4 + k);
            ties |= (four[k] == threshold ? 1u : 0u) << (j * 4 + k);
          }
        }
      } else if (w < row_words) {
        for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j) {
          bits |= (sc[b0 + j] > threshold ? 1u : 0u) << j;
          ties |= (sc[b0 + j] == threshold ? 1u : 0u) << j;
        }
      }
      if (!every_tie) {
        std::uint32_t before = 0;
        const std::uint32_t total = scan(__popc(ties), &before);
        before += ties_before;
        ties_before += total;
        // The lowest-index ties fill the budget.
        const std::uint32_t take = before < remaining ? remaining - before : 0;
        while (static_cast<std::uint32_t>(__popc(ties)) > take)
          ties &= ~(0x80000000u >> __clz(ties));
      }
      bits |= ties;
      if (w < row_words)
        words[w] = bits;
      std::uint32_t slot = 0;
      const std::uint32_t total = scan(__popc(bits), &slot);
      slot += written;
      written += total;
      for (std::uint32_t rest = bits; rest != 0; rest &= rest - 1) {
        if (slot < capacity)
          out[slot] = b0 + static_cast<std::uint32_t>(__builtin_ctz(rest));
        ++slot;
      }
    }
    if (threadIdx.x == 0)
      counts[t] = min(written, capacity);
    return;
  }
  // Blocks strictly above the threshold are in; the first `remaining` ties
  // in index order fill the budget. Ties are ranked with a wave ballot and
  // a per-chunk scan over the eight waves.
  if (remaining == state[2]) {
    // Every threshold tie fits (in particular, a unique threshold). No
    // prefix scan is needed: each thread writes complete mask words.
    for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += blockDim.x) {
      const std::uint32_t b0 = w * 32;
      std::uint32_t bits = 0;
      if (b0 + 31 < complete && max_blocks % 4 == 0) {
#pragma unroll
        for (std::uint32_t j = 0; j < 32; j += 4) {
          const uint4 v = *reinterpret_cast<const uint4*>(sc + b0 + j);
          bits |= (v.x >= threshold ? 1u : 0u) << j;
          bits |= (v.y >= threshold ? 1u : 0u) << (j + 1);
          bits |= (v.z >= threshold ? 1u : 0u) << (j + 2);
          bits |= (v.w >= threshold ? 1u : 0u) << (j + 3);
        }
      } else {
        for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j)
          bits |= (sc[b0 + j] >= threshold ? 1u : 0u) << j;
      }
      words[w] = bits;
    }
    return;
  }
  std::uint32_t ties_before = 0;
  for (std::uint32_t chunk = 0; chunk < complete; chunk += blockDim.x) {
    const std::uint32_t b = chunk + threadIdx.x;
    const std::uint32_t v = b < complete ? sc[b] : 0u;
    const bool tie = b < complete && v == threshold;
    if (b < complete && v > threshold) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    const std::uint64_t ballot = __ballot(tie);
    if (lane == 0) {
      wave_ties[wave] = static_cast<std::uint32_t>(__popcll(ballot));
    }
    __syncthreads();
    std::uint32_t before = ties_before;
    for (std::uint32_t w = 0; w < wave; ++w) {
      before += wave_ties[w];
    }
    before += static_cast<std::uint32_t>(
        __popcll(ballot & ((std::uint64_t{1} << lane) - 1)));
    if (tie && before < remaining) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    std::uint32_t chunk_ties = 0;
    for (std::uint32_t w = 0; w < kBlock / 32; ++w) {
      chunk_ties += wave_ties[w];
    }
    ties_before += chunk_ties;
    __syncthreads();
  }
}

template<std::uint32_t kBlock, bool kBatch = false>
__launch_bounds__(kBlock) __global__
    void SelectMarkKernel(std::uint32_t* mask, const float* scores,
                          const std::uint32_t* start_pos,
                          std::uint32_t first_token, std::uint32_t ratio,
                          std::uint32_t budget, std::uint32_t mask_words,
                          std::uint32_t max_blocks, AttentionBatch batch = {}) {
  const std::uint32_t t = blockIdx.x;
  if constexpr (kBatch) {
    const auto* item = BatchRowItem(batch, t);
    if (item == nullptr || item->sparse == 0)
      return;
    start_pos = &item->origin;
  }
  SelectMarkRow<kBlock, false>(t, mask, scores, start_pos, first_token, ratio,
                               budget, mask_words, max_blocks, nullptr, nullptr,
                               0);
}

/// SelectMarkKernel and CompactSelectionKernel in one launch: the marks and
/// the lists of rows 0 .. n - 1 of a narrow batch.
template<std::uint32_t kBlock>
__launch_bounds__(kBlock) __global__
    void SelectMarkListKernel(std::uint32_t* mask, const float* scores,
                              const std::uint32_t* start_pos,
                              std::uint32_t ratio, std::uint32_t budget,
                              std::uint32_t mask_words,
                              std::uint32_t max_blocks, std::uint32_t* lists,
                              std::uint32_t* counts, std::uint32_t capacity) {
  SelectMarkRow<kBlock, true>(blockIdx.x, mask, scores, start_pos, 0, ratio,
                              budget, mask_words, max_blocks, lists, counts,
                              capacity);
}

/// Bounded selection prefilter. Each pooled block key k (F16) also has an
/// int8 copy c with one scale s per block, so that s * c approximates k, and
/// two norms: |k - s * c| (the copy's error) and |k|, both rounded up. For a
/// query head q, q . k lies within q . (s c) +- |q| |k - s c| (Cauchy-
/// Schwarz). Summing the four heads' relu over those ends bounds the exact
/// score from below (L) and above (U). Every block whose U is below the k-th
/// largest L cannot be in the exact top-k, so only the others are rescored
/// with the exact F16 arithmetic; the rest keep U, which is below the k-th
/// exact score. The marks are therefore the exact selector's, bit for bit.
constexpr std::uint32_t kShadowMeta = 3;  // scale, error norm, key norm
constexpr std::uint32_t kShadowBins = 4096;

/// grid: blocks to convert; block 128. Converts block b = base + blockIdx.x,
/// base = *first_block (+ 0) when first_block is set, else host_first; stops
/// at (*start_pos + n_tokens) / ratio when start_pos is set, else host_end.
__launch_bounds__(128) __global__
    void ShadowBlocksKernel(const __half* blocks, std::int8_t* shadow,
                            float* meta, const std::uint32_t* first_block,
                            const std::uint32_t* start_pos,
                            std::uint32_t n_tokens, std::uint32_t ratio,
                            std::uint32_t host_first, std::uint32_t host_end) {
  __shared__ float wave_max[4];
  __shared__ double wave_e[4];
  __shared__ double wave_k[4];
  const std::uint32_t b =
      (first_block != nullptr ? *first_block : host_first) + blockIdx.x;
  const std::uint32_t end =
      start_pos != nullptr ? (*start_pos + n_tokens) / ratio : host_end;
  if (b >= end)
    return;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5;
  const float k = __half2float(blocks[std::size_t{b} * kSelectDim + i]);
  float m = fabsf(k);
  for (unsigned offset = 16; offset > 0; offset /= 2)
    m = fmaxf(m, __shfl_xor(m, offset, 32));
  if (lane == 0)
    wave_max[wave] = m;
  __syncthreads();
  m = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
  const float scale = m / 127.0F;
  const float c =
      scale > 0.0F ? fminf(fmaxf(rintf(k / scale), -127.0F), 127.0F) : 0.0F;
  shadow[std::size_t{b} * kSelectDim + i] = static_cast<std::int8_t>(c);
  const double e = static_cast<double>(k) -
                   static_cast<double>(c) * static_cast<double>(scale);
  double ee = e * e;
  double kk = static_cast<double>(k) * static_cast<double>(k);
  for (unsigned offset = 16; offset > 0; offset /= 2) {
    ee += __shfl_xor(ee, offset, 32);
    kk += __shfl_xor(kk, offset, 32);
  }
  if (lane == 0) {
    wave_e[wave] = ee;
    wave_k[wave] = kk;
  }
  __syncthreads();
  if (i == 0) {
    const double se = wave_e[0] + wave_e[1] + wave_e[2] + wave_e[3];
    const double sk = wave_k[0] + wave_k[1] + wave_k[2] + wave_k[3];
    float* out = meta + std::size_t{b} * kShadowMeta;
    out[0] = scale;
    // Round both norms up: the bounds below must never be too tight.
    out[1] = static_cast<float>(sqrt(se) * (1.0 + 1e-6)) * (1.0F + 1e-6F);
    out[2] = static_cast<float>(sqrt(sk) * (1.0 + 1e-6)) * (1.0F + 1e-6F);
  }
}

/// grid rows, block 128: each wave quantizes one query head to int8 (scale
/// = max |q| / 127) and writes the packed values (32 ints per head) and, per
/// head, {scale, |q|, |q - q8|} rounded up, for ShadowScoreKernel.
__launch_bounds__(128) __global__
    void ShadowQueryKernel(const float* q, int* q8, float* q_meta,
                           std::uint32_t n_tokens) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t h = threadIdx.x >> 5;
  if (t >= n_tokens)
    return;
  const float* row_q = q + (std::size_t{t} * kSelectHeads + h) * kSelectDim;
  float v[4];
  float m = 0.0F;
  double sq = 0.0;
  for (unsigned j = 0; j < 4; ++j) {
    v[j] = row_q[lane * 4 + j];
    m = fmaxf(m, fabsf(v[j]));
    sq += static_cast<double>(v[j]) * v[j];
  }
  for (unsigned offset = 16; offset > 0; offset /= 2) {
    m = fmaxf(m, __shfl_xor(m, offset, 32));
    sq += __shfl_xor(sq, offset, 32);
  }
  const float scale = m / 127.0F;
  double ee = 0.0;
  int packed = 0;
  for (unsigned j = 0; j < 4; ++j) {
    const float c = scale > 0.0F
                        ? fminf(fmaxf(rintf(v[j] / scale), -127.0F), 127.0F)
                        : 0.0F;
    const double e = static_cast<double>(v[j]) -
                     static_cast<double>(c) * static_cast<double>(scale);
    ee += e * e;
    packed |= (static_cast<int>(c) & 0xFF) << (8 * j);
  }
  for (unsigned offset = 16; offset > 0; offset /= 2)
    ee += __shfl_xor(ee, offset, 32);
  q8[(std::size_t{t} * kSelectHeads + h) * (kSelectDim / 4) + lane] = packed;
  if (lane == 0) {
    float* out = q_meta + (std::size_t{t} * kSelectHeads + h) * 3;
    out[0] = scale;
    out[1] = static_cast<float>(sqrt(sq) * (1.0 + 1e-6)) * 1.000001F;
    out[2] = static_cast<float>(sqrt(ee) * (1.0 + 1e-6)) * 1.000001F;
  }
}

/// grid (rows, key groups), block 256. Bounds L <= score <= U of every
/// complete block of a row from the int8 copies of the keys and of the query
/// (ShadowQueryKernel): q . k differs from the integer dot product, scaled,
/// by at most |q| |k - k8| + |q - q8| |k8|. U goes to `upper` as F16 rounded
/// up; each L is counted in the row's histogram of its float bits shifted
/// right by 20 (`hist`, kShadowBins per row, zero on entry).
__launch_bounds__(256) __global__
    void ShadowScoreKernel(const int* q8_all, const float* q_meta,
                           const std::int8_t* shadow, const float* meta,
                           __half* upper, std::uint32_t* hist,
                           std::uint32_t n_tokens,
                           const std::uint32_t* start_pos,
                           std::uint32_t first_token, std::uint32_t ratio,
                           std::uint32_t budget, std::uint32_t max_blocks) {
  __shared__ std::uint32_t bins[kShadowBins];
  __shared__ int q8[kSelectHeads * kSelectDim / 4];
  __shared__ float qm[kSelectHeads * 3];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t complete = (*start_pos + first_token + t + 1) / ratio;
  const std::uint32_t first = blockIdx.y * blockDim.x;
  if (t >= n_tokens || complete <= budget || first >= complete)
    return;
  const std::uint32_t i = threadIdx.x;
  if (i < kSelectHeads * kSelectDim / 4)
    q8[i] = q8_all[std::size_t{t} * kSelectHeads * kSelectDim / 4 + i];
  if (i < kSelectHeads * 3)
    qm[i] = q_meta[std::size_t{t} * kSelectHeads * 3 + i];
  for (unsigned j = i; j < kShadowBins; j += 256)
    bins[j] = 0;
  __syncthreads();
  const std::uint32_t b = first + i;
  if (b < complete) {
    const auto* c4 =
        reinterpret_cast<const int4*>(shadow + std::size_t{b} * kSelectDim);
    int4 kv[kSelectDim / 16];
#pragma unroll
    for (unsigned j = 0; j < kSelectDim / 16; ++j)
      kv[j] = c4[j];
    const int* kw = reinterpret_cast<const int*>(kv);
    const float* bm = meta + std::size_t{b} * kShadowMeta;
    const float scale = bm[0];
    const float err = bm[1];
    const float knorm = bm[2];
    float lo = 0.0F;
    float hi = 0.0F;
#pragma unroll
    for (unsigned h = 0; h < kSelectHeads; ++h) {
      int acc = 0;
#pragma unroll
      for (unsigned j = 0; j < kSelectDim / 4; ++j)
        acc = __builtin_amdgcn_sudot4(true, q8[h * (kSelectDim / 4) + j], true,
                                      kw[j], acc, false);
      const float x = static_cast<float>(acc) * qm[h * 3] * scale;
      // |q| |k - k8| + |q - q8| |k8| (|k8| <= |k| + |k - k8|), plus room
      // for the rounding of the exact and the scaled products.
      const float margin = qm[h * 3 + 1] * err * 1.000001F +
                           qm[h * 3 + 2] * (knorm + err) * 1.000001F +
                           2e-5F * qm[h * 3 + 1] * knorm + 1e-30F;
      lo += fmaxf(x - margin, 0.0F);
      hi += fmaxf(x + margin, 0.0F);
    }
    lo *= 1.0F - 1e-5F;
    hi = hi * (1.0F + 1e-5F) + 1e-30F;
    upper[std::size_t{t} * max_blocks + b] = __float2half_ru(hi);
    atomicAdd(&bins[__float_as_uint(lo) >> 20], 1u);
  }
  __syncthreads();
  std::uint32_t* row_hist = hist + std::size_t{t} * kShadowBins;
  for (unsigned j = i; j < kShadowBins; j += 256) {
    if (bins[j] != 0)
      atomicAdd(&row_hist[j], bins[j]);
  }
}

/// grid rows, block 256. tau = the lower edge of the histogram bin that holds
/// the budget-th largest lower bound: at most that bound itself.
__launch_bounds__(256) __global__
    void ShadowTauKernel(std::uint32_t* hist, float* tau,
                         const std::uint32_t* start_pos,
                         std::uint32_t first_token, std::uint32_t ratio,
                         std::uint32_t budget, std::uint32_t* candidates) {
  __shared__ std::uint32_t wave_sums[8];
  __shared__ std::uint32_t state[3];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t complete = (*start_pos + first_token + t + 1) / ratio;
  if (complete <= budget) {
    if (threadIdx.x == 0)
      tau[t] = 0.0F;
    return;
  }
  if (threadIdx.x == 0)
    state[0] = 0;
  __syncthreads();
  FindHistogramThreshold<kShadowBins, 256>(hist + std::size_t{t} * kShadowBins,
                                           budget, wave_sums, state);
  // Leave the histogram zero for the next selection.
  for (std::uint32_t j = threadIdx.x; j < kShadowBins; j += 256)
    hist[std::size_t{t} * kShadowBins + j] = 0;
  if (threadIdx.x == 0) {
    tau[t] = __uint_as_float(state[0] << 20);
    if (candidates != nullptr)
      atomicAdd(&candidates[8 + t], 1u);  // selection rows counted
  }
}

/// grid (rows, key groups), block 256. Appends every block whose upper
/// bound reaches its row's tau to the row's candidate list (block in .y).
__launch_bounds__(256) __global__
    void ShadowCandidateKernel(const __half* upper, const float* tau,
                               std::uint32_t* counts, uint2* list,
                               std::uint32_t n_tokens,
                               const std::uint32_t* start_pos,
                               std::uint32_t first_token, std::uint32_t ratio,
                               std::uint32_t budget, std::uint32_t max_blocks) {
  const auto t0 = blockIdx.x;
  const auto complete = (*start_pos + first_token + t0 + 1) / ratio;
  const auto b = blockIdx.y * blockDim.x + threadIdx.x;
  if (t0 >= n_tokens || complete <= budget || b >= complete)
    return;
  if (__half2float(upper[std::size_t{t0} * max_blocks + b]) < tau[t0])
    return;
  const std::uint32_t slot = atomicAdd(&counts[t0], 1u);
  list[std::size_t{t0} * max_blocks + slot].y = b;
}

/// grid (rows, list groups), block 256: one candidate per thread, scored
/// exactly with SelectScoreKernel's operations in its order (score bits in
/// .x).
__global__ void ShadowRescoreKernel(const float* q, const __half* blocks,
                                    const std::uint32_t* counts, uint2* list,
                                    std::uint32_t* stats,
                                    std::uint32_t n_tokens,
                                    std::uint32_t max_blocks) {
#pragma clang fp reassociate(off)
  const auto t0 = blockIdx.x;
  const auto slot = blockIdx.y * blockDim.x + threadIdx.x;
  if (t0 >= n_tokens || slot >= counts[t0])
    return;
  uint2& entry = list[std::size_t{t0} * max_blocks + slot];
  const std::uint32_t b = entry.y;
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  float total = 0.0F;
#pragma unroll
  for (unsigned h = 0; h < kSelectHeads; ++h) {
    __builtin_amdgcn_sched_barrier(0);
    const auto* query = q + (std::size_t{t0} * kSelectHeads + h) * kSelectDim;
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
      float dot = 0.0F;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const auto bits = static_cast<unsigned short>(
            key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
        dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                   dot);
      }
      partial[lane] = dot;
      if ((lane + 1) % 16 == 0)
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
      for (unsigned lane = 0; lane < delta; ++lane)
        partial[lane] += partial[lane + delta];
    }
    total += fmaxf(partial[0], 0.0F);
  }
  entry.x = __float_as_uint(total);
  if (stats != nullptr)
    atomicAdd(&stats[t0], 1u);
}

/// grid rows, block 1024. The marks of SelectMarkKernel computed from the
/// row's candidate list: every block of the exact top-k (and every block
/// tied with its last member) is a candidate, so the budget highest scores
/// of the list, ties going to the lowest blocks, are the same marks. Resets
/// the row's count for the next selection.
__launch_bounds__(1024) __global__
    void ShadowMarkKernel(std::uint32_t* mask, std::uint32_t* counts,
                          const uint2* list, const std::uint32_t* start_pos,
                          std::uint32_t first_token, std::uint32_t ratio,
                          std::uint32_t budget, std::uint32_t mask_words,
                          std::uint32_t max_blocks) {
  constexpr std::uint32_t kBlock = 1024;
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t wave_sums[kBlock / 32];
  __shared__ std::uint32_t state[3];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = *start_pos + first_token + t;
  const std::uint32_t complete = (pos + 1) / ratio;
  std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x)
    words[w] = complete <= budget ? 0xFFFFFFFFu : 0u;
  // Other waves set bits in these words with atomicOr further down. The
  // barriers in between wait for LDS only, not for global stores, so
  // finish this initialisation before them.
  __threadfence_block();
  if (complete <= budget)
    return;
  const std::uint32_t n = counts[t];
  const uint2* items = list + static_cast<std::size_t>(t) * max_blocks;
  // Radix select over a key (8 bits per pass, most significant first):
  // returns the wanted-th largest key; state[1] = how many items equal to it
  // are still wanted, state[2] = how many items equal it.
  const auto select = [&](auto key_of, auto take, std::uint32_t wanted) {
    std::uint32_t prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
      const std::uint32_t high =
          shift == 24 ? 0u : ~0u << static_cast<unsigned>(shift + 8);
      if (threadIdx.x < 256)
        hist[threadIdx.x] = 0;
      __syncthreads();
      for (std::uint32_t i = threadIdx.x; i < n; i += kBlock) {
        if (!take(items[i]))
          continue;
        const std::uint32_t key = key_of(items[i]);
        if ((key & high) == prefix)
          atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      FindHistogramThreshold<256, kBlock>(hist, wanted, wave_sums, state);
      prefix |= state[0] << shift;
      wanted = state[1];
      __syncthreads();
    }
    return prefix;
  };
  const std::uint32_t threshold =
      select([](uint2 v) { return v.x; }, [](uint2) { return true; }, budget);
  const std::uint32_t take_ties = state[1];
  const std::uint32_t ties = state[2];
  __syncthreads();
  // The lowest-index ties: the take_ties-th largest of ~block among them.
  std::uint32_t last_tie = 0xFFFFFFFFu;
  if (take_ties != ties) {
    last_tie =
        ~select([](uint2 v) { return ~v.y; },
                [threshold](uint2 v) { return v.x == threshold; }, take_ties);
  }
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < n; i += kBlock) {
    const uint2 v = items[i];
    if (v.x > threshold || (v.x == threshold && v.y <= last_tie))
      atomicOr(&words[v.y / 32], 1u << (v.y % 32));
  }
  __syncthreads();
  if (threadIdx.x == 0)
    counts[t] = 0;
}

/// grid n_tokens rows, block 256. Writes row t's selected complete blocks, in
/// ascending order, to lists[t * capacity ..] and their number to counts[t].
/// AttentionKernel would otherwise rebuild this list in every (head, split)
/// block, walking all of the row's mask words each time.
/// Invariant: a row has at most `capacity` selected blocks. SelectMarkKernel
/// marks at most budget = indexer_top_k / compress_ratio blocks per row and
/// the executor passes that budget as `capacity`, so the guards below never
/// trigger; they only keep a broken invariant from writing out of bounds.
template<bool kBatch = false>
__global__ void CompactSelectionKernel(
    const std::uint32_t* mask, std::uint32_t mask_words,
    const std::uint32_t* start_pos, std::uint32_t ratio, std::uint32_t* lists,
    std::uint32_t* counts, std::uint32_t capacity, AttentionBatch batch = {}) {
  // Each thread owns kWords consecutive mask words, so one pass covers
  // 256 * kWords * 32 blocks (131,072 tokens at ratio 4) and the loads are
  // issued together instead of one dependent window at a time.
  constexpr std::uint32_t kWords = 4;
  constexpr std::uint32_t kChunk = 256 * kWords;  // words per pass
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t t = blockIdx.x;
  if constexpr (kBatch) {
    const auto* item = BatchRowItem(batch, t);
    if (item == nullptr || item->sparse == 0)
      return;
    start_pos = &item->origin;
  }
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  const std::uint32_t n_kv = *start_pos + t + 1;
  const std::uint32_t n_complete = n_kv / ratio;  // tail_start / ratio
  const std::uint32_t n_words = (n_complete + 31) / 32;
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = lists + static_cast<std::size_t>(t) * capacity;
  std::uint32_t written = 0;  // selected blocks of the earlier passes
  for (std::uint32_t c0 = 0; c0 < n_words; c0 += kChunk) {
    std::uint32_t bits[kWords];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      bits[j] = w < n_words ? words[w] : 0u;
      // Only complete blocks are listed.
      if ((w + 1) * 32 > n_complete) {
        bits[j] &= w * 32 >= n_complete ? 0u : (1u << (n_complete % 32)) - 1u;
      }
      count += __popc(bits[j]);
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    for (std::uint32_t w = 0; w < wave; ++w) {
      base += wave_total[w];
    }
    std::uint32_t total = 0;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      for (std::uint32_t b = bits[j]; b != 0; b &= b - 1) {
        if (slot < capacity) {
          out[slot] = (w * 32) + static_cast<std::uint32_t>(__builtin_ctz(b));
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next pass
  }
  if (i == 0) {
    counts[t] = min(written, capacity);
  }
}

/// grid (heads, queries), block 256 = head dim. Keys stream in tiles of 256
/// positions: lane j scores key j of the tile, then lane d accumulates
/// value column d with online softmax rescaling. In the sparse window the
/// tiles are gathered from the query's selected blocks (compacted through
/// LDS in windows of 1024 blocks, tiles cut across windows), so the key
/// work costs the budget rather than the context.
/// grid.z splits the key tiles round-robin across `gridDim.z` blocks; with
/// more than one split each block writes (max, sum, unnormalized acc) to
/// `partials[(t * heads + h) * splits + z]` and AttentionMergeKernel
/// combines them, otherwise the normalized row goes straight to `out`.
/// With `lists`/`counts` (CompactSelectionKernel's output, ratio 4 only) the
/// selected blocks are read from the ready-made list instead of being
/// compacted from the mask. The tiles are the same 64-block tiles dealt to the
/// splits in the same order, so the output is bitwise identical.
template<std::uint32_t kGroup, bool kRequests = false>
__global__ void AttentionKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    float* partials, const std::uint32_t* start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
    const std::uint32_t* lists, const std::uint32_t* counts,
    std::uint32_t capacity, std::uint32_t first_row = 0,
    std::uint32_t dense_below = 0, AttentionBatch batch = {}) {
  if constexpr (kRequests) {
    const auto* item = BatchRowItem(batch, blockIdx.y);
    if (item == nullptr)
      return;
    k_cache = item->k_cache;
    v_cache = item->v_cache;
    start_pos = &item->origin;
    if (item->sparse == 0)
      mask = nullptr;
  }
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[kGroup][256];
  __shared__ float p[kGroup][kTile];
  __shared__ float shared[kGroup][8];
  __shared__ std::uint32_t keys[kTile];
  // Room for one carried partial tile at the model's ratio of 4 (under a
  // tile's worth of blocks). A whole tile of keys would push the kernel past
  // 16 KiB of LDS and cost a resident block per CU on multi-row calls; below
  // ratio 4 a partial tile too big to carry is attended in its window.
  constexpr std::uint32_t kCarry = kTile / 4;
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[8];
  // A block serves kGroup query heads of one KV head: every K and V row it
  // loads feeds each head's unchanged arithmetic.
  const std::uint32_t h0 = blockIdx.x * kGroup;
  const std::uint32_t t = blockIdx.y + first_row;
  const std::uint32_t pos = *start_pos + t;
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  // A row before the token budget sweeps every key in the tiles and splits of
  // a dense launch, so its result does not depend on whether a later row of
  // its pass crossed the budget.
  const std::uint32_t* words =
      mask == nullptr || pos < dense_below
          ? nullptr
          : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    qs[g][i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i]
                     : 0.0f;
  }
  __syncthreads();
  float m[kGroup];
  float l[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[kGroup][8] = {};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;

  // Rows are read eight contiguous halves per lane, one 16-byte load, so a
  // wave reads a whole 256-wide row at once. A wave issues the rows of
  // `kBatch` consecutive keys of its 32 before using any, so their loads
  // overlap instead of each waiting out its own latency. Empty lanes read
  // the last key's row and are never used; a batch with no key at all is
  // skipped (returns false).
  constexpr std::uint32_t kBatch = 8;
  const auto load_batch = [&](const __half* head, std::uint32_t base,
                              uint4* rows) {
    bool any = false;
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      any = any || keys[base + b] < n_kv;
    }
    if (!any) {
      return false;
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      const std::uint32_t j = min(keys[base + b], n_kv - 1);
      rows[b] = *reinterpret_cast<const uint4*>(
          head + (static_cast<std::size_t>(j) * kv_stride) + (lane * 8));
    }
    return true;
  };
  const auto unpack8 = [](const uint4& packed, float* out8) {
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  // The block reductions of every head in one pass: each head keeps
  // BlockMax/BlockSum's order (lane tree, then waves in order).
  const auto group_max = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] = fmaxf(v[g], XorLane(v[g], offset));
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = -INFINITY;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total = fmaxf(total, shared[g][w]);
      }
      v[g] = total;
    }
  };
  const auto group_sum = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] += XorLane(v[g], offset);
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = 0.0f;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += shared[g][w];
      }
      v[g] = total;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  const auto tile_step = [&]() {
    float qv[kGroup][8];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        qv[g][j] = qs[g][(lane * 8) + j];
      }
    }
    float s_mine[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      s_mine[g] = -INFINITY;
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(k_head, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        const std::uint32_t j = keys[(wave * 32) + k0 + b];
        float kv[8];
        unpack8(rows[b], kv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          // The lane's eight products in the order fast-math has always
          // summed them, spelled out so the scores stay bitwise.
          float dot = qv[g][7] * kv[7];
          dot = fmaf(qv[g][3], kv[3], dot);
          dot = fmaf(qv[g][5], kv[5], dot);
          dot = fmaf(qv[g][1], kv[1], dot);
          dot = fmaf(qv[g][6], kv[6], dot);
          dot = fmaf(qv[g][2], kv[2], dot);
          dot = fmaf(qv[g][4], kv[4], dot);
          dot = fmaf(qv[g][0], kv[0], dot);
          dot = WaveSum(dot);
          if (lane == k0 + b) {
            s_mine[g] = j < n_kv ? dot * scale : -INFINITY;
          }
        }
      }
    }
    float tile_max[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      tile_max[g] = s_mine[g];
    group_max(tile_max);
    float rescale[kGroup];
    float tile_sum[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float m_new = fmaxf(m[g], tile_max[g]);
      rescale[g] = m[g] == -INFINITY ? 0.0f : __expf(m[g] - m_new);
      const float pj =
          s_mine[g] == -INFINITY ? 0.0f : __expf(s_mine[g] - m_new);
      p[g][i] = pj;
      tile_sum[g] = pj;
      m[g] = m_new;
    }
    group_sum(tile_sum);
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      l[g] = l[g] * rescale[g] + tile_sum[g];
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][x] *= rescale[g];
      }
    }
    __syncthreads();
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(v_head, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        float vv[8];
        unpack8(rows[b], vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          const float w = p[g][(wave * 32) + k0 + b];
          if (w != 0.0f) {
#pragma unroll
            for (std::uint32_t x = 0; x < 8; ++x) {
              acc[g][x] = fmaf(w, vv[x], acc[g][x]);
            }
          }
        }
      }
    }
    __syncthreads();
  };

  if (words == nullptr) {
    for (std::uint32_t tile = split * kTile; tile < n_kv;
         tile += kTile * splits) {
      keys[i] = tile + i < n_kv ? tile + i : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
    const std::uint32_t n_complete = tail_start / ratio;
    const std::uint32_t lane = i & 31u;
    const std::uint32_t wave = i >> 5u;
    // Tiles are cut from the running compacted list, not per window: the
    // budget's ~512 selected blocks make the same eight full tiles at any
    // depth, dealt round-robin over the splits. Cut per window, a deep
    // context scattered them into dozens of mostly empty tiles, and every
    // window holding fewer than one tile's blocks landed on split 0 alone,
    // so decode attention grew with the context instead of the budget.
    const std::uint32_t per_tile = kTile / ratio;
    std::uint32_t carry = 0;    // compacted blocks not yet cut into a tile
    std::uint32_t tile_no = 0;  // tiles cut so far (the same in every split)
    if (lists != nullptr) {
      // The whole row's list is ready (ratio 4: a tile is 64 blocks, exactly
      // the carry room, so the window loop below never attends a partial tile
      // in its window; it cuts full tiles and leaves one trailing partial
      // tile, which is the last tile here).
      const std::uint32_t n = counts[t];
      const std::uint32_t* row = lists + static_cast<std::size_t>(t) * capacity;
      const std::uint32_t entry = i / ratio;   // this thread's block in a tile
      const std::uint32_t offset = i % ratio;  // and its key within the block
      for (std::uint32_t t0 = 0; t0 < n; t0 += per_tile, ++tile_no) {
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t len = min(per_tile, n - t0);
        keys[i] = entry < len ? (row[t0 + entry] * ratio) + offset : n_kv;
        __syncthreads();
        tile_step();
      }
    }
    for (std::uint32_t w0 = 0; lists == nullptr && w0 < n_complete;
         w0 += kWindow) {
      // Thread i owns blocks w0 + 4i .. +3 of the window: flag the selected
      // ones and compact their indices with a block-wide exclusive scan,
      // appending after the carried-over blocks.
      // The four blocks share one mask word: read it once.
      std::uint32_t flags = 0;
      std::uint32_t count = 0;
      const std::uint32_t b0 = w0 + (i * 4);
      const std::uint32_t word = b0 < n_complete ? words[b0 / 32] : 0u;
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t b = b0 + k;
        const bool set = b < n_complete && ((word >> (b % 32)) & 1u);
        flags |= (set ? 1u : 0u) << k;
        count += set ? 1u : 0u;
      }
      std::uint32_t incl = count;
      for (std::uint32_t off = 1; off < 32; off <<= 1) {
        const std::uint32_t v = __shfl_up(incl, off);
        incl += lane >= off ? v : 0u;
      }
      if (lane == 31) {
        wave_total[wave] = incl;
      }
      __syncthreads();
      std::uint32_t base = 0;
      for (std::uint32_t w = 0; w < wave; ++w) {
        base += wave_total[w];
      }
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += wave_total[w];
      }
      std::uint32_t slot = carry + base + incl - count;
      for (std::uint32_t k = 0; k < 4; ++k) {
        if ((flags >> k) & 1u) {
          list[slot++] = w0 + (i * 4) + k;
        }
      }
      __syncthreads();
      const std::uint32_t n = carry + total;
      std::uint32_t t0 = 0;
      for (; t0 < n; t0 += per_tile, ++tile_no) {
        const std::uint32_t len = min(per_tile, n - t0);
        if (len < per_tile && len <= kCarry) {
          break;  // carried into the next window
        }
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t entry = i / ratio;
        keys[i] = entry < len ? (list[t0 + entry] * ratio) + (i % ratio) : n_kv;
        __syncthreads();
        tile_step();
      }
      // Move the partial tile's blocks to the front for the next window.
      carry = t0 < n ? n - t0 : 0;
      if (t0 > 0) {
        const std::uint32_t moved = i < carry ? list[t0 + i] : 0u;
        __syncthreads();
        if (i < carry) {
          list[i] = moved;
        }
      }
      __syncthreads();
    }
    if (carry > 0 && tile_no % splits == split) {
      const std::uint32_t entry = i / ratio;
      keys[i] = entry < carry ? (list[entry] * ratio) + (i % ratio) : n_kv;
      __syncthreads();
      tile_step();
    }
    // The incomplete tail block is always visible.
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  }
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    const std::uint32_t h = h0 + g;
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      red[wave][(lane * 8) + x] = acc[g][x];
    }
    __syncthreads();
    float total = 0.0f;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += red[w][i];
    }
    if (splits == 1) {
      if (i < d) {
        out[(static_cast<std::size_t>(t) * heads + h) * d + i] = total / l[g];
      }
    } else {
      float* part =
          partials +
          ((static_cast<std::size_t>(t) * heads + h) * splits + split) *
              (d + 2);
      if (i < d) {
        part[2 + i] = total;
      }
      if (i == 0) {
        part[0] = m[g];
        part[1] = l[g];
      }
    }
    __syncthreads();  // red is rewritten by the next head
  }
}

/// grid (heads, queries): merges the split partials of one row with the
/// usual log-sum-exp rescaling.
__global__ void AttentionMergeKernel(const float* partials, float* out,
                                     std::uint32_t heads, std::uint32_t d,
                                     std::uint32_t splits) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = threadIdx.x;
  const float* base =
      partials + (static_cast<std::size_t>(t) * heads + h) * splits * (d + 2);
  float m = -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    m = fmaxf(m, base[s * (d + 2)]);
  }
  float l = 0.0f;
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* part = base + s * (d + 2);
    const float ms = part[0];
    const float scale = ms == -INFINITY ? 0.0f : __expf(ms - m);
    l += part[1] * scale;
    if (i < d) {
      acc += part[2 + i] * scale;
    }
  }
  if (i < d) {
    out[(static_cast<std::size_t>(t) * heads + h) * d + i] = acc / l;
  }
}

/// Dense-sweep variant of AttentionKernel for a whole narrow verify batch:
/// one block serves kGroup query heads of one KV head for all kRows query
/// rows and its split `blockIdx.z`, so each 256-key K/V tile is read once and
/// feeds every (head, row) pair. Today one block per (row, split) reads the
/// same cache again for each row.
/// Bitwise identical by construction: every (head, row) pair keeps
/// AttentionKernel's own state and reduction (its q row, m/l/acc, lane tree
/// then the eight waves in order), visits the same tiles in the same order
/// (tile = (split + slot*splits)*256, the per-row loop's sequence for the
/// slots in which that row is still live), and consumes a tile's keys in the
/// same ascending order. A key past a row's causal limit carries the same
/// -INFINITY score and a zero weight, so the address the block picks for a
/// shared tile row cannot reach any pair's result. A tile or 4-key batch that
/// only a later row still sees leaves an earlier row's state untouched: it
/// rescales by exactly 1.0 and adds exactly 0.0.
// Launched with 256 threads: the bound lets the compiler use the full
// register file instead of the 1024-thread default, so the per-pair
// accumulators stay in registers (no scratch).
template<std::uint32_t kRows, std::uint32_t kGroup>
__launch_bounds__(256) __global__
    void AttentionSharedRowsKernel(const float* q, const __half* k_cache,
                                   const __half* v_cache, float* out,
                                   float* partials,
                                   const std::uint32_t* start_pos,
                                   std::uint32_t heads, std::uint32_t kv_heads,
                                   std::uint32_t d) {
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kBatch = 4;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  const std::uint32_t h0 = blockIdx.x * kGroup;
  __shared__ float qs[kGroup][kRows][kTile];
  __shared__ float p[kGroup][kRows][kTile];
  __shared__ float shared[kGroup][kRows][8];
  __shared__ float red[8][kTile];
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  const std::uint32_t pos = *start_pos;
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;
  const float scale = rsqrtf(static_cast<float>(d));
  // Batch row r sits at position pos + r, so its causal limit is pos + r + 1.
  // The largest limit bounds the tiles the block walks and the keys it loads.
  std::uint32_t n_kv[kRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kRows; ++r) {
    n_kv[r] = pos + r + 1;
  }
  const std::uint32_t n_kv_max = pos + kRows;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      qs[g][r][i] =
          i < d ? q[(static_cast<std::size_t>(r) * heads + h0 + g) * d + i]
                : 0.0f;
    }
  }
  __syncthreads();
  float m[kGroup][kRows];
  float l[kGroup][kRows];
  float acc[kGroup][kRows][8];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      m[g][r] = -INFINITY;
      l[g][r] = 0.0f;
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][r][x] = 0.0f;
      }
    }
  }

  // Rows are read eight contiguous halves per lane, one 16-byte load, exactly
  // as the per-row kernel does; a batch whose keys all sit past every row's
  // limit is skipped. Slots past every row's limit are never loaded. A slot
  // past the limit of the shorter rows alone holds the last key any row sees,
  // and reaches those rows only with a zero weight.
  const auto load_batch = [&](const __half* head, std::uint32_t base,
                              std::uint32_t tile, uint4* rows) {
    if (tile + base >= n_kv_max) {
      return false;
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      const std::uint32_t j = min(tile + base + b, n_kv_max - 1);
      rows[b] = *reinterpret_cast<const uint4*>(
          head + (static_cast<std::size_t>(j) * kv_stride) + (lane * 8));
    }
    return true;
  };
  const auto unpack8 = [](const uint4& packed, float* out8) {
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // Each (head, row) pair keeps AttentionKernel's reduction order: the lane
  // tree, then the eight wave partials in order.
  const auto group_max = [&](float (&v)[kGroup][kRows]) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          v[g][r] = fmaxf(v[g][r], XorLane(v[g][r], offset));
        }
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
        for (std::uint32_t r = 0; r < kRows; ++r) {
          shared[g][r][wave] = v[g][r];
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        float total = -INFINITY;
        for (std::uint32_t w = 0; w < 8; ++w) {
          total = fmaxf(total, shared[g][r][w]);
        }
        v[g][r] = total;
      }
    }
  };
  const auto group_sum = [&](float (&v)[kGroup][kRows]) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          v[g][r] += XorLane(v[g][r], offset);
        }
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
        for (std::uint32_t r = 0; r < kRows; ++r) {
          shared[g][r][wave] = v[g][r];
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        float total = 0.0f;
        for (std::uint32_t w = 0; w < 8; ++w) {
          total += shared[g][r][w];
        }
        v[g][r] = total;
      }
    }
  };

  const auto tile_step = [&](std::uint32_t tile) {
    float qv[kGroup][kRows][8];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
        for (std::uint32_t j = 0; j < 8; ++j) {
          qv[g][r][j] = qs[g][r][(lane * 8) + j];
        }
      }
    }
    float s_mine[kGroup][kRows];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        s_mine[g][r] = -INFINITY;
      }
    }
    // Scores: the tile's K rows are loaded once; every (head, row) pair runs
    // its own dot in the fixed eight-product order the per-row kernel uses.
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(k_head, (wave * 32) + k0, tile, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        const std::uint32_t key = tile + (wave * 32) + k0 + b;
        float kv[8];
        unpack8(rows[b], kv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
          for (std::uint32_t r = 0; r < kRows; ++r) {
            float dot = qv[g][r][7] * kv[7];
            dot = fmaf(qv[g][r][3], kv[3], dot);
            dot = fmaf(qv[g][r][5], kv[5], dot);
            dot = fmaf(qv[g][r][1], kv[1], dot);
            dot = fmaf(qv[g][r][6], kv[6], dot);
            dot = fmaf(qv[g][r][2], kv[2], dot);
            dot = fmaf(qv[g][r][4], kv[4], dot);
            dot = fmaf(qv[g][r][0], kv[0], dot);
            dot = WaveSum(dot);
            if (lane == k0 + b) {
              s_mine[g][r] = key < n_kv[r] ? dot * scale : -INFINITY;
            }
          }
        }
      }
    }
    float tile_max[kGroup][kRows];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        tile_max[g][r] = s_mine[g][r];
      }
    }
    group_max(tile_max);
    float rescale[kGroup][kRows];
    float tile_sum[kGroup][kRows];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        const float m_new = fmaxf(m[g][r], tile_max[g][r]);
        rescale[g][r] = m[g][r] == -INFINITY ? 0.0f : __expf(m[g][r] - m_new);
        const float pj =
            s_mine[g][r] == -INFINITY ? 0.0f : __expf(s_mine[g][r] - m_new);
        p[g][r][i] = pj;
        tile_sum[g][r] = pj;
        m[g][r] = m_new;
      }
    }
    group_sum(tile_sum);
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        l[g][r] = l[g][r] * rescale[g][r] + tile_sum[g][r];
#pragma unroll
        for (std::uint32_t x = 0; x < 8; ++x) {
          acc[g][r][x] *= rescale[g][r];
        }
      }
    }
    __syncthreads();
    // Values: the same tile rows, loaded once, weighted per (head, row).
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(v_head, (wave * 32) + k0, tile, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        float vv[8];
        unpack8(rows[b], vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
          for (std::uint32_t r = 0; r < kRows; ++r) {
            const float w = p[g][r][(wave * 32) + k0 + b];
            if (w != 0.0f) {
#pragma unroll
              for (std::uint32_t x = 0; x < 8; ++x) {
                acc[g][r][x] = fmaf(w, vv[x], acc[g][r][x]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  };

  // Slot `slot` is the per-row loop's split + slot*splits tile. Rows that
  // stopped earlier still walk it; for them it is the exact no-op above.
  for (std::uint32_t slot = 0;; ++slot) {
    const std::uint32_t tile = (split + slot * splits) * kTile;
    if (tile >= n_kv_max) {
      break;
    }
    tile_step(tile);
  }
  // Sum the eight wave partials of each pair in order, as the per-row kernel
  // does for each head group.
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::uint32_t h = h0 + g;
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        red[wave][(lane * 8) + x] = acc[g][r][x];
      }
      __syncthreads();
      float total = 0.0f;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += red[w][i];
      }
      if (splits == 1) {
        if (i < d) {
          out[(static_cast<std::size_t>(r) * heads + h) * d + i] =
              total / l[g][r];
        }
      } else {
        float* part =
            partials +
            ((static_cast<std::size_t>(r) * heads + h) * splits + split) *
                (d + 2);
        if (i < d) {
          part[2 + i] = total;
        }
        if (i == 0) {
          part[0] = m[g][r];
          part[1] = l[g][r];
        }
      }
      __syncthreads();  // red is rewritten by the next pair
    }
  }
}

// A slot whose expert weighs less than `floor` of its token's sum gets the
// weight zero and, with leave_out, no expert; so does every slot from `keep`
// on (the slots run from the heaviest down). The heaviest always stays.
// Keep the original block-wide softmax reduction. Selection then stays in
// one wave's registers, retaining probability ordering and lowest-index ties.
// Pack: further workgroups quantize the shared expert's `Width`-wide rows.
template<unsigned MaxExperts, bool Pack = false, bool Router38 = false,
         unsigned Width = 640>
__global__ void RouterTopKKernel(const float* logits, std::uint32_t stride,
                                 std::int32_t* ids, float* weights,
                                 std::uint32_t n_experts, std::uint32_t k,
                                 std::uint32_t k_select, unsigned rows,
                                 const float* shared_values, void* packed,
                                 unsigned padded, float floor, bool leave_out,
                                 std::uint32_t keep, float tail) {
  if constexpr (Pack) {
    if (blockIdx.x >= rows) {
      const unsigned i = (blockIdx.x - rows) * kThreads + threadIdx.x;
      if (i < rows * padded) {
        const unsigned j = i % padded;
        const float v =
            j < Width ? shared_values[(i / padded) * Width + j] : 0.f;
        QuantizeQ8_1Lane(v, packed, i);
      }
      return;
    }
  }
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  const std::uint32_t t = blockIdx.x;
  const float* src = logits + static_cast<std::size_t>(t) * stride;
  float local_max = -INFINITY;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, src[e]);
  }
  const float max_logit = BlockMax(local_max, shared);
  float local_sum = 0.0f;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e + (Router38 ? e / 16 : 0)] = __expf(src[e] - max_logit);
    local_sum += probs[e + (Router38 ? e / 16 : 0)];
  }
  const float denom = BlockSum(local_sum, shared);
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e + (Router38 ? e / 16 : 0)] /= denom;
  }
  __syncthreads();

  if (threadIdx.x >= 32)
    return;
  if constexpr (Router38) {
    static_assert(Pack && MaxExperts == 512 && kThreads == 256);
    // One lane owns a contiguous range of 16 experts. The 17th LDS
    // column avoids bank conflicts when all lanes load the same column.
    const unsigned lane = threadIdx.x;
    float v[16];
#pragma unroll
    for (unsigned j = 0; j < 16; ++j)
      v[j] = probs[lane * 17 + j];
    for (unsigned slot = 0; slot < k_select; ++slot) {
      float local = -1.f;
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        local = fmaxf(local, v[j]);
      // Resolve ties on normalized probabilities. First the lowest
      // range, then the lowest column of that range. Never truncate bits.
      unsigned mask = 0;
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        mask |= v[j] == local ? 1u << j : 0u;
      float best = local;
#pragma unroll
      for (int offset = 16; offset; offset >>= 1)
        best = fmaxf(best, XorLane(best, offset));
      const unsigned ranges = static_cast<unsigned>(__ballot(local == best));
      const unsigned owner = __builtin_ctz(ranges | 0x80000000u);
      const unsigned column = __builtin_ctz(mask | 0x10000u);
      const unsigned index = owner * 16 + __shfl(column, owner, 32);
      if (lane == 0) {
        chosen[slot] = best > -1.f ? index : 0xffffffffu;
        chosen_p[slot] = best;
      }
#pragma unroll
      for (unsigned j = 0; j < 16; ++j)
        if (lane * 16 + j == index)
          v[j] = -1.f;
    }
  } else {
    constexpr unsigned Items = MaxExperts / 32;
    float values[Items];
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      unsigned e = threadIdx.x + j * 32;
      values[j] = e < n_experts ? probs[e] : -1.0f;
    }
    for (unsigned slot = 0; slot < k_select; ++slot) {
      float best = -1.0f;
      unsigned index = 0xffffffffu;
#pragma unroll
      for (unsigned j = 0; j < Items; ++j) {
        unsigned e = threadIdx.x + j * 32;
        if (values[j] > best) {
          best = values[j];
          index = e;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        float other = XorLane(best, offset);
        unsigned oi = XorLane(index, offset);
        if (other > best || (other == best && oi < index)) {
          best = other;
          index = oi;
        }
      }
      if (threadIdx.x == 0) {
        chosen[slot] = index;
        chosen_p[slot] = best;
      }
#pragma unroll
      for (unsigned j = 0; j < Items; ++j) {
        if (threadIdx.x + j * 32 == index)
          values[j] = -1.0f;
      }
    }
  }
  if (threadIdx.x == 0) {
    // The sum runs over k_select, so routing fewer experts does not amplify the
    // ones it keeps.
    float sum = 0.0f;
    for (std::uint32_t slot = 0; slot < k_select; ++slot) {
      sum += chosen_p[slot];
    }
    sum = fmaxf(sum, 6.103515625e-5f);
    // Leave out the lightest tail whose shares add up to at most the tail.
    std::uint32_t n = k;
    float rest = 0.0f;
    if (tail > 0.0F) {
      while (n > 1) {
        const float w = chosen_p[n - 1] / sum;
        if (!(rest + w <= tail))
          break;
        rest += w;
        --n;
      }
    }
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      const float w = chosen_p[slot] / sum;
      const bool kept = slot == 0 || (slot < keep && slot < n && !(w < floor));
      ids[t * k + slot] = kept || !leave_out
                              ? static_cast<std::int32_t>(chosen[slot])
                              : SUPERROC_FP4_NO_EXPERT;
      weights[t * k + slot] = kept ? w : 0.0f;
    }
  }
}

/// grid (tokens, dim chunks of kThreads). Up to kMaxSlots slots, every read
/// is issued before the first product (a slot loop waits out each load in
/// turn), and the sum still runs slot by slot from zero.
__global__ void MoeEpilogueKernel(const float* expert_out, const float* weights,
                                  const float* shared_out, const float* gate,
                                  std::uint32_t gate_stride, float* out,
                                  std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= dim) {
    return;
  }
  constexpr std::uint32_t kMaxSlots = 16;
  if (k <= kMaxSlots) {
    const float* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
    float w[kMaxSlots];
    float v[kMaxSlots];
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      w[s] = s < k ? weights[t * k + s] : 0.0f;
      v[s] = s < k ? rows[static_cast<std::size_t>(s) * dim] : 0.0f;
    }
    const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
    const float sh = shared_out[idx];
    const float g = gate[static_cast<std::size_t>(t) * gate_stride];
    float acc = Materialize(0.0f);
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      if (s < k) {
        acc = Materialize(acc + w[s] * v[s]);
      }
    }
    out[idx] = acc + SigmoidF(g) * sh;
    return;
  }
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < k; ++s) {
    acc += weights[t * k + s] *
           expert_out[(static_cast<std::size_t>(t) * k + s) * dim + i];
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  out[idx] = acc + SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]) *
                       shared_out[idx];
}

/// Four adjacent output lanes per thread: the same reduction over the top-k
/// slots with a quarter of the waves, so the per-wave issue overhead no
/// longer hides the streaming reads.
/// `ExpertT` is float, or __half when the routed down projection wrote its
/// rows as F16.
template<typename ExpertT>
__global__ void MoeEpilogueVec4Kernel(const ExpertT* expert_out,
                                      const float* weights,
                                      const float* shared_out,
                                      const float* gate,
                                      std::uint32_t gate_stride, float* out,
                                      std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  if (i >= dim) {
    return;
  }
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
  const ExpertT* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
  for (std::uint32_t s = 0; s < k; ++s) {
    const float w = weights[t * k + s];
    const float4 v = Load4(rows + static_cast<std::size_t>(s) * dim);
    acc.x += w * v.x;
    acc.y += w * v.y;
    acc.z += w * v.z;
    acc.w += w * v.w;
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const float4 sh = *reinterpret_cast<const float4*>(shared_out + idx);
  acc.x += g * sh.x;
  acc.y += g * sh.y;
  acc.z += g * sh.z;
  acc.w += g * sh.w;
  *reinterpret_cast<float4*>(out + idx) = acc;
}

/// dst[t] = row < 0 ? alt[t] : base[(row + t)]: the draft block's hidden
/// input, a kept trunk row or its own carried residual.
__global__ void MtpHiddenKernel(const float* base, const float* alt,
                                const std::int32_t* row, float* dst,
                                std::uint32_t width) {
  const std::uint32_t t = blockIdx.x;
  const float* src = *row < 0
                         ? alt + static_cast<std::size_t>(t) * width
                         : base + (static_cast<std::size_t>(*row) + t) * width;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    dst[static_cast<std::size_t>(t) * width + i] = src[i];
  }
}

/// MtpHiddenKernel in 16-byte pieces over grid (tokens, chunks of kThreads).
__global__ void MtpHiddenVec4Kernel(const float4* base, const float4* alt,
                                    const std::int32_t* row, float4* dst,
                                    std::uint32_t width4) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= width4) {
    return;
  }
  const float4* src =
      *row < 0 ? alt + static_cast<std::size_t>(t) * width4
               : base + (static_cast<std::size_t>(*row) + t) * width4;
  dst[static_cast<std::size_t>(t) * width4 + i] = src[i];
}

__global__ void MtpAddEmbeddingKernel(const float* embedding, float* residual,
                                      std::uint32_t hidden,
                                      std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < streams * hidden; i += blockDim.x) {
    residual[static_cast<std::size_t>(t) * streams * hidden + i] +=
        embedding[static_cast<std::size_t>(t) * hidden + i % hidden];
  }
}

/// MtpAddEmbeddingKernel in 16-byte pieces over grid (tokens, chunks of
/// kThreads): the same one add per element. `hidden4` is hidden / 4.
__global__ void MtpAddEmbeddingVec4Kernel(const float4* embedding,
                                          float4* residual,
                                          std::uint32_t hidden4,
                                          std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= streams * hidden4) {
    return;
  }
  const float4 a =
      embedding[static_cast<std::size_t>(t) * hidden4 + i % hidden4];
  float4& r = residual[static_cast<std::size_t>(t) * streams * hidden4 + i];
  float4 v = r;
  v.x += a.x;
  v.y += a.y;
  v.z += a.z;
  v.w += a.w;
  r = v;
}

__device__ __forceinline__ ArgmaxCandidate BetterCandidate(ArgmaxCandidate a,
                                                           ArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ ArgmaxCandidate ArgmaxBlock(ArgmaxCandidate best,
                                       ArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1) {
    best = BetterCandidate(
        best, {XorLane(best.value, offset), XorLane(best.index, offset)});
  }
  if (lane == 0) {
    shared[wave] = best;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w) {
      best = BetterCandidate(best, shared[w]);
    }
  }
  return best;
}

__global__ void ArgmaxPartialKernel(const float* logits,
                                    ArgmaxCandidate* partial,
                                    std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.y;
  const float* src = logits + static_cast<std::size_t>(t) * vocab;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vocab;
       i += kArgmaxParts * kThreads) {
    best = BetterCandidate(best, {src[i], static_cast<std::int32_t>(i)});
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    partial[t * kArgmaxParts + blockIdx.x] = best;
  }
}

__global__ void ArgmaxFinishKernel(const float* logits,
                                   const ArgmaxCandidate* partial,
                                   std::int32_t* out, std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts) {
    best = partial[t * kArgmaxParts + threadIdx.x];
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    // std::max_element keeps element zero when it is NaN; later NaNs
    // never replace a finite candidate.
    out[t] =
        isnan(logits[static_cast<std::size_t>(t) * vocab]) ? 0 : best.index;
  }
}

__device__ __forceinline__ PenaltyArgmaxCandidate
BetterPenaltyCandidate(PenaltyArgmaxCandidate a, PenaltyArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ PenaltyArgmaxCandidate PenaltyArgmaxBlock(
    PenaltyArgmaxCandidate best, PenaltyArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1)
    best = BetterPenaltyCandidate(
        best, {__shfl_xor(best.value, offset), __shfl_xor(best.index, offset)});
  if (lane == 0)
    shared[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w)
      best = BetterPenaltyCandidate(best, shared[w]);
  }
  return best;
}

__global__ void PenaltyArgmaxPartialKernel(const float* logits,
                                           GreedyPenaltyRows penalties,
                                           float repeat, float frequency,
                                           float presence,
                                           PenaltyArgmaxCandidate* partial,
                                           std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const unsigned row = blockIdx.y;
  const auto* src = logits + std::size_t(row) * vocab;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (unsigned token = blockIdx.x * kThreads + threadIdx.x; token < vocab;
       token += kArgmaxParts * kThreads) {
    if (!isfinite(src[token]))
      continue;
    auto begin = penalties.offsets[row];
    auto end = penalties.offsets[row + 1];
    while (begin < end) {
      const auto mid = begin + (end - begin) / 2;
      if (penalties.penalties[mid].token < token)
        begin = mid + 1;
      else
        end = mid;
    }
    double value = src[token];
    if (begin < penalties.offsets[row + 1] &&
        penalties.penalties[begin].token == token) {
      const auto penalty = penalties.penalties[begin];
      // Preserve the CPU's FP64 operations. In particular, do not narrow
      // the adjusted logit before comparing close candidates.
      if (penalty.repeated && repeat != 1.0F)
        value = value <= 0 ? __dmul_rn(value, double(repeat))
                           : __ddiv_rn(value, double(repeat));
      value = __dadd_rn(value, -__dmul_rn(double(frequency),
                                          double(penalty.generated_count)));
      if (penalty.generated_count != 0)
        value = __dadd_rn(value, -double(presence));
    }
    best =
        BetterPenaltyCandidate(best, {value, static_cast<std::int32_t>(token)});
  }
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    partial[row * kArgmaxParts + blockIdx.x] = best;
}

__global__ void PenaltyArgmaxFinishKernel(const float* logits,
                                          const PenaltyArgmaxCandidate* partial,
                                          ArgmaxCandidate* out,
                                          std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const auto row = blockIdx.x;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts)
    best = partial[row * kArgmaxParts + threadIdx.x];
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    out[row] =
        best.index < vocab
            ? ArgmaxCandidate{logits[std::size_t(row) * vocab + best.index],
                              best.index}
            : ArgmaxCandidate{NAN, -1};
}

constexpr unsigned kMtpCandidateTile = 1024;

__global__ void GatherArgmaxCandidatesKernel(const float* logits,
                                             const std::uint32_t* ids,
                                             ArgmaxCandidate* out,
                                             std::uint32_t rows,
                                             std::uint32_t vocab) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const auto id = ids[row];
    out[row] = id < vocab
                   ? ArgmaxCandidate{logits[std::size_t(row) * vocab + id],
                                     static_cast<std::int32_t>(id)}
                   : ArgmaxCandidate{NAN, -1};
  }
}

// A token excluded from its tile's top Keep cannot enter the global top Keep.
// Reduce tiles repeatedly, retaining the original order of equal scores.
// Only token IDs need to survive between passes; the original logit buffer
// supplies scores and preserves the sign of zero in the final output.
template<unsigned Keep>
__global__ void MtpCandidateTileKernel(const float* logits,
                                       const std::uint32_t* input,
                                       std::uint32_t* output, float* scores,
                                       std::uint32_t size,
                                       std::uint32_t vocab) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const std::size_t i =
        std::size_t(blockIdx.x) * kMtpCandidateTile + threadIdx.x * 4 + j;
    const auto id = i < size ? (input != nullptr ? input[i] : i) : UINT32_MAX;
    ids[j] = static_cast<std::uint32_t>(id);
    const float value = id < vocab ? logits[id] : -INFINITY;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned rank = threadIdx.x * 4 + j;
    if (rank < min(Keep, size)) {
      output[blockIdx.x * Keep + rank] = ids[j];
      if (scores != nullptr) {
        const float value = ids[j] < vocab ? logits[ids[j]] : -INFINITY;
        scores[rank] = isfinite(value) ? value : -INFINITY;
      }
    }
  }
}

__global__ void CopyKernel(const float* src, float* dst, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}

inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// A barrier for kernels whose waves exchange data through LDS only.
// __syncthreads also waits for every outstanding global load and drops the
// L0 cache, which serializes register prefetches behind the barrier. The
// global inputs are read-only here, so completing LDS traffic is enough.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// Masked prefill attention on the WMMA matrix cores, ported from the Qwen
// 27B route (src/models/qwen/hip/kernels/attention_wmma.hip) to this
// model's 24 x 256 query heads over two KV heads. Wave32 fragment layout: A
// holds row L%16 and 16 contiguous k, B holds column L%16 and 16 contiguous
// k, and C element i is row 2i + L/16, column L%16. Every block owns 32
// queries x 2 heads = 64 rows against one 16-key tile at a time; eight waves
// split as four S tiles x two halves of the head dimension, and the next
// tile's K/V is prefetched into registers behind the current tile's S,
// softmax and PV phases. V reaches LDS transposed with one key per lane so
// the writes stay conflict-free. The optional block mask follows the model's
// sparse selection: keys at or past the query's incomplete tail block are
// always visible, earlier blocks only when their bit is set.
constexpr std::uint32_t kWmmaHeadDim = 256;
constexpr std::uint32_t kWmmaQueryHeads = 24;
constexpr std::uint32_t kWmmaQueryHeadsQwen4 = 16;  // Qwen4-35B-A3B
constexpr std::uint32_t kWmmaKvHeads = 2;
constexpr std::uint32_t kWmmaGqa = kWmmaQueryHeads / kWmmaKvHeads;
constexpr std::uint32_t kWmmaAttnWidth = kWmmaQueryHeads * kWmmaHeadDim;
constexpr std::uint32_t kWmmaKvWidth = kWmmaKvHeads * kWmmaHeadDim;
constexpr std::uint32_t kWmmaHeads = 2;  // query heads per block, divides GQA
// Sixteen queries keep the causal-tail accumulator in registers.
constexpr std::uint32_t kWmmaQueryRows = 16;
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaRatio = 4;
constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;
// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kWmmaHeadDim + 8;
// Union-mask capacity: one bit per 4-token block, 262,144 tokens of context.
constexpr std::uint32_t kWmmaMaxMaskWords = 2048;

/// Two row layouts share the kernel. The dense window packs 16 queries x 2
/// heads (a row block is 16 queries of one head, grid.y over head pairs).
/// The sparse window packs four queries x twelve heads into three row
/// blocks without padding, with adjacent blocks covering both KV heads: the key
/// tiles are gathered from the union of the block's query selections and
/// four selections overlap far less than 32 (measured at 16k depth: 846
/// versus 2,478 selected blocks against 512 per query).
// Attention keeps the full barrier: the light one loses prefill speed at depth.
#pragma push_macro("__syncthreads")
#undef __syncthreads
template<std::uint32_t kGqa, std::uint32_t kQueryRows, std::uint32_t kKeys,
         bool kPackHeads, bool kLongUnion = false>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group = 0) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  // Query heads per KV head: 12 (Flash-Next, 24 heads), 8 (Qwen4-35B-A3B).
  constexpr std::uint32_t kAttnWidth = kGqa * kWmmaKvHeads * kWmmaHeadDim;
  static_assert(kGqa % kWmmaHeads == 0, "head pairs divide the group");
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(
      !kPackHeads || (kQueryRows == 4 && (kQueryRows * kGqa) % 16 == 0),
      "four queries pack twelve heads into three tiles (eight "
      "heads into two)");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kSTiles == kRowBlocks && kSTiles <= 4, "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t pack_group = linear / 2;
  const std::uint32_t pack_head = linear & 1u;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? pack_group : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? pack_head : blockIdx.y / (kGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kGqa
                 : (kv_head * kGqa) +
                       ((blockIdx.y % (kGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kGqa);
  };

  // K and V^T have their own buffers so the next tile's S overlaps this
  // tile's PV (see the key sweep below).
  __shared__ __half k_lds[kKeys * kWmmaKStride];
  __shared__ __attribute__((aligned(16))) __half v_lds[kHeadDim * kVtStride];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  // Dense score rows are padded to 20 floats: the WMMA scatter stays nearly
  // conflict-free and each softmax lane reads its four scores as a float4.
  // The sparse window keeps 17-float rows and scalar reads (faster there).
  constexpr bool kVectorSoftmax = !kPackHeads;
  constexpr std::uint32_t kScoreStride = kVectorSoftmax ? 20 : 17;
  static_assert(kKeys / kSoftmaxLanes == 4, "one float4 of scores per lane");
  __shared__
      __attribute__((aligned(16))) float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __attribute__((aligned(16))) __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  // Rescale factors grouped as [row block][row parity][row / 2]: a lane of
  // the PV phase needs the eight rows of its parity, read as two float4.
  __shared__ __attribute__((aligned(16))) float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q + (static_cast<std::size_t>(live ? local_query : 0) * kAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Four 512-block selections plus their incomplete tail. The same LDS
  // stores a mask for arbitrary wider selections used by operator callers.
  constexpr unsigned kListCapacity = 4 * 512 + 4;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  constexpr unsigned kMemberShift = 28;
  static_assert(kMaskRows <= 32 - kMemberShift, "membership bits fit");
  __shared__ unsigned union_words[kListCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  if (sparse && kLongUnion) {
    // Any number of mask words (contexts past 262,144 tokens): the same
    // consecutive word ranges per thread and the same prefix scan, with the
    // words visited twice (count, then emit) instead of held in registers.
    // The compact list is therefore identical, entry for entry, to the one
    // the register path builds wherever both apply. The launcher admits this
    // path only when the selections are known to fit the compact list.
    const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
    const unsigned word_count = (n_blocks + 31) / 32;
    const unsigned words_per_thread = (word_count + 255) / 256;
    const auto union_bits = [&](unsigned w, unsigned* rows) {
      unsigned bits = 0;
#pragma unroll
      for (unsigned r = 0; r < kMaskRows; ++r) {
        rows[r] = 0;
        if (r < live_rows) {
          rows[r] = mask[size_t(query_start + r) * mask_words + w];
          bits |= rows[r];
        }
      }
      if (w * 32 >= tail_block)
        bits = ~0u;
      else if ((w + 1) * 32 > tail_block)
        bits |= ~0u << (tail_block % 32);
      if ((w + 1) * 32 > n_blocks)
        bits &= (1u << (n_blocks % 32)) - 1u;
      return bits;
    };
    unsigned count = 0;
    for (unsigned j = 0; j < words_per_thread; ++j) {
      const unsigned w = tid * words_per_thread + j;
      if (w < word_count) {
        unsigned rows[kMaskRows];
        count += __popc(union_bits(w, rows));
      }
    }
    unsigned scan = count;
#pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
      unsigned before = __shfl_up(scan, offset, 32);
      if (lane >= offset)
        scan += before;
    }
    if (lane == 31)
      wave_counts[wave] = scan;
    __syncthreads();
    unsigned prefix = scan - count;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      if (w < wave)
        prefix += wave_counts[w];
      selected += wave_counts[w];
    }
    compact = selected <= kListCapacity;
    for (unsigned j = 0; j < words_per_thread; ++j) {
      const unsigned word = tid * words_per_thread + j;
      if (word >= word_count)
        break;
      unsigned rows[kMaskRows];
      unsigned bits = union_bits(word, rows);
      if (compact) {
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((rows[r] >> bit) & 1u) << r;
          union_words[prefix++] = (word * 32 + bit) | (members << kMemberShift);
          bits &= bits - 1;
        }
      } else if (word < kListCapacity) {
        union_words[word] = bits;
      }
    }
    __syncthreads();
  } else if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
    const unsigned word_count = (n_blocks + 31) / 32;
    const unsigned words_per_thread = (word_count + 255) / 256;
    unsigned local_words[8];
    unsigned row_words[8][kMaskRows];
    unsigned count = 0;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned w = tid * words_per_thread + j;
      unsigned bits = 0;
#pragma unroll
      for (unsigned r = 0; r < kMaskRows; ++r)
        row_words[j][r] = 0;
      if (j < words_per_thread && w < word_count) {
#pragma unroll
        for (unsigned r = 0; r < kMaskRows; ++r) {
          if (r < live_rows) {
            row_words[j][r] = mask[size_t(query_start + r) * mask_words + w];
            bits |= row_words[j][r];
          }
        }
        if (w * 32 >= tail_block)
          bits = ~0u;
        else if ((w + 1) * 32 > tail_block)
          bits |= ~0u << (tail_block % 32);
        if ((w + 1) * 32 > n_blocks)
          bits &= (1u << (n_blocks % 32)) - 1u;
      }
      local_words[j] = bits;
      count += __popc(bits);
    }
    unsigned scan = count;
#pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
      unsigned before = __shfl_up(scan, offset, 32);
      if (lane >= offset)
        scan += before;
    }
    if (lane == 31)
      wave_counts[wave] = scan;
    __syncthreads();
    unsigned prefix = scan - count;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      if (w < wave)
        prefix += wave_counts[w];
      selected += wave_counts[w];
    }
    compact = selected <= kListCapacity;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned word = tid * words_per_thread + j;
      unsigned bits = local_words[j];
      if (compact) {
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((row_words[j][r] >> bit) & 1u) << r;
          union_words[prefix++] = (word * 32 + bit) | (members << kMemberShift);
          bits &= bits - 1;
        }
      } else if (j < words_per_thread && word < word_count) {
        union_words[word] = bits;
      }
    }
    __syncthreads();
  }
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_words[b / 32] >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if constexpr (!sparse) {
      // The dense window's tiles are four consecutive blocks.
      tile.count = min(kBlocksPerTile, n_blocks - min(b, n_blocks));
      tile.members = 0;
#pragma unroll
      for (std::uint32_t i = 0; i < kBlocksPerTile; ++i)
        tile.block[i] = b + i < n_blocks ? b + i : n_blocks;
      return b + tile.count;
    }
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
        tile.block[i] =
            b + i < selected ? entry & ((1u << kMemberShift) - 1u) : n_blocks;
        tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    if constexpr (!sparse) {
      const std::uint32_t blk = tile.block[0] + (r / ratio);
      return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
    }
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base =
      v_cache + (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = k_cache + (static_cast<std::size_t>(kv_head) * kHeadDim);

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    const auto* src =
        v_base +
        (static_cast<std::size_t>(live ? key_position : 0) * kWmmaKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      dst[n] =
          live ? *reinterpret_cast<const uint4*>(
                     k_base +
                     (static_cast<std::size_t>(key_position) * kWmmaKvWidth) +
                     d8)
               : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto stage_k = [&](const uint4* regs) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[(key_row * kWmmaKStride) + d8]) =
          regs[n];
    }
  };
  const auto stage_v = [&](const uint4* regs) {
    // Neighbouring lanes hold neighbouring keys of the same dims. Swapping
    // one half with the partner lets each lane store a key pair of one dim
    // as a word: the even lane the even dim, the odd lane the odd dim.
    const bool odd = (v_key & 1u) != 0u;
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const std::uint32_t words[4] = {regs[j].x, regs[j].y, regs[j].z,
                                      regs[j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
        const std::uint32_t own = words[w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t pair =
            odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
                : __builtin_amdgcn_perm(partner, own, 0x05040100U);
        const std::uint32_t dim = v_slice + (j * 8) + (2 * w) + (odd ? 1 : 0);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[(dim * kVtStride) + (v_key & ~1u)]) = pair;
      }
    }
  };

  // --- S = Q K^T of the tile in k_lds. Each half writes its own slot; the
  // reader sums them.
  const auto scores = [&] {
    if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&k_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
        if constexpr (kPackHeads) {
          // Bound temporary K fragments without changing the dot-product
          // sequence. Hoisting all eight LDS fragments raises register use.
          if ((ks + 1) % 2 == 0)
            __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };

  // --- online softmax of the scores in s_lds: kSoftmaxLanes threads per
  // query row ---
  const auto softmax = [&](const Tile& tile) {
    const std::uint32_t rg = tid / kSoftmaxLanes;
    if (rg < kRows) {
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query = row_query(rb, row);
      const bool live_row = row_live(rb, row);
      const std::uint32_t absolute_query = start_pos + local_query;
      // Keys in the query's own incomplete block are always visible; earlier
      // blocks follow the selection mask.
      const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
      // The dense window runs without a selection mask.
      const std::uint32_t* words =
          !sparse || mask == nullptr || !live_row
              ? nullptr
              : mask + static_cast<std::size_t>(local_query) * mask_words;
      float part_max = -INFINITY;
      float vals[kPerLane];
      float s0v[kPerLane];
      float s1v[kPerLane];
      // A lane's four keys form one selection block, so the sparse window
      // decides its mask bit once per lane instead of once per key.
      static_assert(kPerLane == ratio, "one selection block per lane");
      bool block_selected = true;
      std::uint32_t blk = 0;
      if constexpr (sparse) {
        blk = n_blocks;
#pragma unroll
        for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
          if (seg == j) {
            blk = tile.block[j];
          }
        }
        if (words != nullptr && blk < n_blocks && blk * ratio < tail_start) {
          const std::uint32_t member =
              (seg * kMaskRows) + (local_query - query_start);
          block_selected = compact
                               ? ((tile.members >> member) & 1u) != 0u
                               : ((words[blk / 32] >> (blk % 32)) & 1u) != 0u;
        }
      }
      if constexpr (kVectorSoftmax) {
        const float4 s0 = *reinterpret_cast<const float4*>(
            &s_lds[0][rb][row][seg * kPerLane]);
        const float4 s1 = *reinterpret_cast<const float4*>(
            &s_lds[1][rb][row][seg * kPerLane]);
        s0v[0] = s0.x, s0v[1] = s0.y, s0v[2] = s0.z, s0v[3] = s0.w;
        s1v[0] = s1.x, s1v[1] = s1.y, s1v[2] = s1.z, s1v[3] = s1.w;
      } else {
        // Only lanes with a visible block read their scores, which saves
        // LDS bandwidth, but under one condition so the reads share a wait.
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m)
          s0v[m] = s1v[m] = 0.0F;
        if (live_row && block_selected && blk < n_blocks) {
#pragma unroll
          for (std::uint32_t m = 0; m < kPerLane; ++m) {
            const std::uint32_t col = (seg * kPerLane) + m;
            const std::uint32_t s_index = ((col / 16) * kRowBlocks) + rb;
            s0v[m] = s_lds[0][s_index][row][col % 16];
            s1v[m] = s_lds[1][s_index][row][col % 16];
          }
        }
      }
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = tile_key(tile, col);
        const bool valid = live_row && key_position <= absolute_query &&
                           key_position < context_end && block_selected;
        vals[m] = valid ? (s0v[m] + s1v[m]) : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, XorLane(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
      __half p[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p[m] = static_cast<__half>(w);
        if constexpr (!kVectorSoftmax)
          p_lds[rg][(seg * kPerLane) + m] = p[m];
      }
      if constexpr (kVectorSoftmax)
        __builtin_memcpy(&p_lds[rg][seg * kPerLane], p, sizeof(p));
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += XorLane(part_sum, off);
      }
      running_max = next_max;
      // The completed partial sum, then one fused update: written out so
      // fast-math cannot reassociate the reduction into the update.
      running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
      if (seg == 0) {
        row_scale[kVectorSoftmax ? (rb * 16) + ((row % 2) * 8) + (row / 2)
                                 : rg] = prior_scale;
      }
    }
  };

  // --- rescale the running O by the tile's new maximum, then O += P V. A
  // lane touches only rows 2i + half_id, so the factors are read once per
  // row block.
  const auto accumulate = [&](const Tile& tile) {
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
      if constexpr (kVectorSoftmax) {
        const auto* factors = reinterpret_cast<const float4*>(
            &row_scale[(rb * 16) + (half_id * 8)]);
        const float4 f0 = factors[0];
        const float4 f1 = factors[1];
        scale[0] = f0.x, scale[1] = f0.y, scale[2] = f0.z, scale[3] = f0.w;
        scale[4] = f1.x, scale[5] = f1.y, scale[6] = f1.z, scale[7] = f1.w;
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] =
            LoadFrag(&v_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = tile.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > start_pos + query_start) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            v_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }
  };

  // Software-pipelined key sweep. Phase A of step j accumulates tile j's PV
  // while the score waves compute tile j + 1's S; phase B runs tile j + 1's
  // softmax while staging K for tile j + 2 and V for tile j + 1, whose
  // registers were loaded one step earlier. Every row sees the same S, P,
  // rescale and accumulation sequence as a sequential sweep.
  uint4 k_regs[kKRegs] = {};
  uint4 v_regs[kVRegs] = {};
  Tile cur;     // tile j: P in p_lds, V in v_lds
  Tile next;    // tile j + 1: K in k_lds
  Tile k_tile;  // tile j + 2: K in k_regs
  Tile v_tile;  // tile j + 1 V in v_regs
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_regs);
    load_v(cur, v_regs);
  }
  stage_k(k_regs);
  stage_v(v_regs);
  cursor = gather_tile(cursor, next);
  if (next.count != 0) {
    load_k(next, k_regs);
    load_v(next, v_regs);
  }
  SyncLds();
  if (cur.count != 0)
    scores();
  SyncLds();
  if (cur.count != 0)
    softmax(cur);
  stage_k(k_regs);
  v_tile = next;
  cursor = gather_tile(cursor, k_tile);
  if (k_tile.count != 0)
    load_k(k_tile, k_regs);
  SyncLds();

  while (cur.count != 0) {
    // Phase A: k_lds = K(j + 1), v_lds = V(j), p_lds = P(j).
    if (next.count != 0)
      scores();
    accumulate(cur);
    // Finish PV before the barrier. Left alone, the compiler sinks these
    // WMMAs into phase B behind the softmax, which is the critical path.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t)
        asm volatile("" : "+v"(o_acc[rb][t]));
    SyncLds();
    // Phase B.
    if (next.count != 0)
      softmax(next);
    stage_v(v_regs);
    stage_k(k_regs);
    cur = next;
    next = k_tile;
    v_tile = next;
    cursor = gather_tile(cursor, k_tile);
    if (k_tile.count != 0)
      load_k(k_tile, k_regs);
    if (v_tile.count != 0)
      load_v(v_tile, v_regs);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        out[offset] = value;
      }
    }
  }
}
#pragma pop_macro("__syncthreads")

// W8A8 int8 WMMA GEMM over the GGUF Q8_0 weights, ported from the Qwen 27B
// route (src/models/qwen/hip/kernels/prefill_quant_gemm.hip,
// opt-c163-blocked-w8a8 with the opt-c179 addressing). Weights stay in their
// row-major 34-byte block_q8_0 layout; activations are quantized per 32-wide
// block into WMMA B-fragment order:
//
//   tile(tt, kb) = [b0: 16 tokens x 16 bytes]   offset   0
//                  [b1: 16 tokens x 16 bytes]   offset 256
//                  [16 fp32 token scales    ]   offset 512
//
// with tt = token / 16 and kb the 32-element K block, 576 bytes per tile.
struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");
/// W8A8TailKernel limits: tokens past the last full tile and K width.
constexpr std::size_t kW8A8TailMaxTokens = 16;
constexpr std::size_t kW8A8TailMaxK = 10240;

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return SR_WMMA_I8(true, a, true, b, c, true);
}

/// Four elements per lane, eight lanes per 32-wide K block, four blocks per
/// wave: per-block absmax scale, four codes stored as one word straight
/// into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledVec4Kernel(const float* __restrict__ x,
                                          void* __restrict__ y,
                                          std::size_t batch, std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) >> 3u;
  const std::uint32_t lane8 = threadIdx.x & 7u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float4 v = *reinterpret_cast<const float4*>(x + (tok * k) + (blk * 32) +
                                                    (lane8 * 4));
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::uint32_t pos = lane8 * 4;  // 0, 4, ..., 28
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane8 == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

/// One wave per (token, 32-wide K block): per-block absmax scale, codes
/// written straight into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledKernel(const float* __restrict__ x,
                                      void* __restrict__ y, std::size_t batch,
                                      std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float val = x[(tok * k) + (blk * 32) + lane_id];
  float max_abs = fabsf(val);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(val * id));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::size_t half = lane_id >> 4u;
  const std::size_t pos = lane_id & 15u;
  tile[(half * 256) + (tl * 16) + pos] = q;
  if (lane_id == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

// Preserve the separate scale/SiLU kernel's F32 intermediates before narrowing.
// Without these compiler boundaries, fused F16 output can round differently.
__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float result = SiluF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

/// Two-dimensionally blocked W8A8 WMMA GEMM: block = BM rows x BN tokens, BK
/// 32-element K blocks per LDS stage, waves = WM row groups x WN token groups.
/// Out-of-range rows and K blocks are clamped and their scale zeroed, so
/// they contribute exactly zero without divergence. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false>
__launch_bounds__((WM * WN * 32)) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k, std::uint32_t order = 0) {
  static_assert(WM * WN >= BN / 16 && (BM * BK) % (WM * WN * 32) == 0);
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 2 KB per wave to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= WM * WN * 512 * 4,
                "epilogue needs one scratch tile per wave");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const std::size_t r_block = static_cast<std::size_t>(row_tile) * BM;
  const std::size_t t_block = static_cast<std::size_t>(tok_tile) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  // Results stay raw until the commit: arithmetic on a load result here would
  // make the stage wait for every outstanding load before its matrix work.
  constexpr int kBlockThreads = WM * WN * 32;
  constexpr int kPrefetch = (BM * BK) / kBlockThreads;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  std::uint32_t r_d[kPrefetch];
  float r_d_live[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  float r_dx_live[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r =
        static_cast<int>(r_block) + (((p * kBlockThreads) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * kBlockThreads) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      // The block starts with its F16 scale; a word load overlaps the codes.
      __builtin_memcpy(&r_d[p], &blk, 4);
      r_d_live[p] = (kb < num_kb) ? row_live[p] : 0.0F;
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = reinterpret_cast<const float*>(
            tile + kQ8ActScaleOffset)[lane_id & 15];
        r_dx_live[i] = (kb < num_kb) ? 1.0F : 0.0F;
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * kBlockThreads) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      const auto d =
          __builtin_bit_cast(__half, static_cast<std::uint16_t>(r_d[p]));
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] =
          __half2float(d) * r_d_live[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx_live[i] * r_dx[i];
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
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            // The order fast-math compiled (dw * dx) * c to, written out
            // so W8A8TailKernel can repeat it: (dx * c), then one FMA.
            acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, static_cast<float>(c[l])),
                                     dw[i][l], acc[i][j][l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(WM * WN * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m && (m % 4 == 0)) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Gate and up projections of a gated FFN over two Q8_0 tensors of the same
/// shape, with SwiGLU in the epilogue: y[t][r] = F16(silu(g) * u). Each block
/// stages BM / 2 rows of each tensor; a wave holds its gate row tiles and the
/// up row tiles of the same rows, so the product is formed in registers.
/// Every output element runs the K loop, scale order and FMA of
/// W8A8BlockedWmmaGEMMKernel, and the epilogue repeats SwigluHalfKernel's
/// arithmetic, so the result equals W8A8Gemm twice plus SwigluHalf bit for
/// bit. y is [batch][m] F16.
template<int BM, int BN, int BK, int WM, int WN>
__launch_bounds__(256) __global__
    void W8A8SwigluWmmaGEMMKernel(const void* __restrict__ w_gate,
                                  const void* __restrict__ w_up,
                                  const void* __restrict__ x_blocks,
                                  __half* __restrict__ y, std::size_t batch,
                                  std::size_t m, std::size_t k,
                                  std::uint32_t order = 0) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // A wave's first half of row tiles are gate rows, the second half the up
  // rows of the same output rows.
  constexpr int kPairTiles = kWaveRowTiles / 2;
  static_assert(kWaveRowTiles % 2 == 0, "gate and up tiles come in pairs");
  constexpr int kOutRows = BM / 2;

  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  // The epilogue stages 16 tokens x (16 * kPairTiles) F16 results per wave.
  constexpr int kOutStride = (16 * kPairTiles) + 8;
  static_assert(8 * 16 * kOutStride * 2 <= kLdsBytes);
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(order, &row_tile, &tok_tile);
  const std::size_t r_block = static_cast<std::size_t>(row_tile) * kOutRows;
  const std::size_t t_block = static_cast<std::size_t>(tok_tile) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  std::uint32_t r_d[kPrefetch];
  float r_d_live[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  float r_dx_live[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    // Staged row rr is row tile rr / 16 of the block; tile i of wave row wr
    // holds gate (i < kPairTiles) or up rows of output tile wr, i % pairs.
    const int rr = ((p * 256) + tid) / BK;
    const int vt = rr / 16;
    const int wr = vt / kWaveRowTiles;
    const int i = vt % kWaveRowTiles;
    const int r = static_cast<int>(r_block) +
                  (((wr * kPairTiles) + (i % kPairTiles)) * 16) + (rr % 16);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    const auto* base =
        static_cast<const Q8_0Block*>(i < kPairTiles ? w_gate : w_up);
    w_row[p] = base + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      __builtin_memcpy(&r_d[p], &blk, 4);
      r_d_live[p] = (kb < num_kb) ? row_live[p] : 0.0F;
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = reinterpret_cast<const float*>(
            tile + kQ8ActScaleOffset)[lane_id & 15];
        r_dx_live[i] = (kb < num_kb) ? 1.0F : 0.0F;
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      const auto d =
          __builtin_bit_cast(__half, static_cast<std::uint16_t>(r_d[p]));
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] =
          __half2float(d) * r_d_live[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx_live[i] * r_dx[i];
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
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            // The same (dx * c), then one FMA, as the plain kernel.
            acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, static_cast<float>(c[l])),
                                     dw[i][l], acc[i][j][l]);
          }
        }
      }
#if __clang_major__ >= 23
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // SwiGLU per element, rounded to F16, then a transpose through LDS so a
  // lane pair stores one token's 16 * kPairTiles consecutive outputs.
  __syncthreads();
  auto* tile_scratch =
      reinterpret_cast<__half*>(lds) + wave_id * 16 * kOutStride;
#pragma unroll
  for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
    for (int p = 0; p < kPairTiles; ++p) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const float g = acc[p][j][l];
        const float u = acc[kPairTiles + p][j][l];
        tile_scratch[(sub_lane * kOutStride) + (p * 16) + (2 * l) + half_id] =
            __float2half_rn(SiluF(g) * u);
      }
    }
    __builtin_amdgcn_wave_barrier();
    const std::size_t r0 =
        r_block + static_cast<std::size_t>(wave_row * kPairTiles * 16);
    const std::size_t t0 =
        t_block +
        static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
    const int tok_l = lane_id >> 1;
    constexpr int kLaneRows = 8 * kPairTiles;
    const int row_l = (lane_id & 1) * kLaneRows;
    const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
    const __half* src = tile_scratch + (tok_l * kOutStride) + row_l;
    if (tok < batch && r0 + (16 * kPairTiles) <= m &&
        ((tok * m + r0) % 8) == 0) {
      auto* dst = reinterpret_cast<uint4*>(y + (tok * m) + r0 +
                                           static_cast<std::size_t>(row_l));
#pragma unroll
      for (int q = 0; q < kLaneRows / 8; ++q) {
        dst[q] = reinterpret_cast<const uint4*>(src)[q];
      }
    } else if (tok < batch) {
#pragma unroll
      for (int q = 0; q < kLaneRows; ++q) {
        const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
        if (r < m) {
          y[(tok * m) + r] = src[q];
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).
constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  // FP4 blocks are 32 elements in 17 (type 101) or 18 (types 100, 136) bytes.
  // Type 141 packs the same 32 weights in 21 bytes.
  return kType == WeightType::kQ4_K   ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ5_1 ? (k / 32) * sizeof(Q5_1Block)
         : kType == WeightType::kQ4_0_ROCMFP4_FINE ? (k / 32) * 18
         : kType == WeightType::kQ4_0_ROCMFP4      ? (k / 32) * 18
         : kType == WeightType::kQ4_0_ROCMFP4_FAST ? (k / 32) * 17
         : kType == WeightType::kQ5_0_ROCMFP5      ? (k / 32) * 21
                                              : (k / 32) * sizeof(Q8_0Block);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

template<WeightType kType, int BM, int BN, int BK, bool kPair = false,
         bool kBlockMap = false, bool kRegDown = false,
         RoutedF16Epilogue kEpilogue = RoutedF16Epilogue::SwiGLU,
         bool kSituRemap = false, bool kDecodeF16 = false, bool kPacked = false,
         int kPairShift = 0, bool kPairLdsF16 = false,
         bool kLiveDownOnly = false, bool kDownHalf2 = false,
         bool kCompactPair = false, bool kStripe = false, bool kRoute74 = false,
         unsigned kPipe89 = 0, unsigned kShare97 = 0, bool kShort98 = false,
         bool kDeviceTiles = false>
__launch_bounds__((kShare97 == 1 || kShare97 == 4) ? 512 : 256,
#if defined(__gfx1151__)
                  // Keep the single-slot Qwen4 down pipeline inside its
                  // original VGPR budget when the group offset is live. The
                  // 5-bit blocks carry one more word a row.
                  kPipe89 == 1 && !kPair
                      ? (kType == WeightType::kQ5_0_ROCMFP5 ? 12 : 16)
                  :
#endif
                  kPairLdsF16 ? 2
                              : 1) __global__
    void RoutedF16GEMMKernel(
        const void* __restrict__ w, const __half* __restrict__ x,
        const std::int32_t* __restrict__ tiles,
        const std::int32_t* __restrict__ pad_bounds,
        const std::int32_t* __restrict__ rows_in,
        const std::int32_t* __restrict__ rows_out,
        const float* __restrict__ swiglu_gate, float* __restrict__ out,
        __half* __restrict__ out_half, std::size_t m, std::size_t k,
        const void* __restrict__ w_up, int row_group, float situ_beta,
        float situ_lb, std::size_t w_expert_rows, std::size_t x_pitch = 0) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128 || kType == WeightType::kQ4_0_ROCMFP4 ||
                kType == WeightType::kQ4_0_ROCMFP4_FAST ||
                kType == WeightType::kQ4_0_ROCMFP4_FINE ||
                kType == WeightType::kQ5_0_ROCMFP5);
  static_assert(
      kEpilogue == RoutedF16Epilogue::SwiGLU || kPair || kSituRemap,
      "the InkSitu epilogue needs the paired gate/up path or the SITU remap");
  static_assert(!kSituRemap || (!kPair && BM == 128 && !kBlockMap),
                "the SITU remap needs the non-paired BM128 path");
  static_assert(BN % 16 == 0 &&
                (BN / 16 <= 8 ||
                 (BN == 256 && BM == 128 && kPair && kBlockMap && BK == 2 &&
                  (kType == WeightType::kQ4_0_ROCMFP4_FAST ||
                   kType == WeightType::kQ5_0_ROCMFP5))));
  static_assert(BK == 2 || BK == 4,
                "one stage is two (BK 2) or four (BK 4) "
                "32-element K blocks");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  constexpr bool kFP5 = kType == WeightType::kQ5_0_ROCMFP5;
  // ROCmFP4 pair (GGUF types 100/101/136). One stage is two 32-element
  // blocks -- two code chunks plus their scale bytes -- so BK stays 2 and
  // the LDS plan below is unchanged (kChunks = BK, no high bytes).
  // Type 141 shares that 32-weight block, the stage layout and the fetch.
  // Type 136 shares the dual layout with fine scales.
  constexpr bool kFine = kType == WeightType::kQ4_0_ROCMFP4_FINE;
  constexpr bool kFP4 = kType == WeightType::kQ4_0_ROCMFP4 ||
                        kType == WeightType::kQ4_0_ROCMFP4_FAST || kFine ||
                        kFP5;
  constexpr bool kFP4Fast = kType == WeightType::kQ4_0_ROCMFP4_FAST || kFP5;
  static_assert(BK == 2 || (kFP4 && !kPair),
                "BK 4 is only for the FP4 non-pair path");
  // Weights stay in registers: each wave half fetches its own K block of the
  // rows its lanes multiply, and no weight data passes through LDS.
  static_assert(!kRegDown || (kFP4 && !kPair));
  constexpr bool kRegWeights = kPair || kRegDown;
  static_assert(!kFP5 || kRegWeights,
                "type 141 uses the register weight paths only");
  static_assert(!kFP5 || BK == 2, "type 141 stages two K blocks");
  // Packed FP4 weights (RoutedF16PackFp4): per expert, a scale plane of
  // num_kb * m F16 half2 bit pairs followed by a code plane of num_kb * m
  // 16-byte code chunks, both indexed ((kb / 2) * m + row) * 2 + kb % 2.
  // The fetch then takes one aligned 16-byte load plus the ready-made
  // scale pair, so the decode stays bit-identical to the row-major path.
  static_assert(!kPacked || (kFP4 && kRegWeights && BK == 2 && !kBlockMap &&
                             !kSituRemap && !kDecodeF16),
                "packed FP4 weights feed the register path only");
  static_assert(!kFP5 || !kPacked, "type 141 is not packed");
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = kQ8 ? 2 * BK : BK;

  // Separate projections stage codes and affine parameters in LDS, with
  // nearby rows permuted across the bank groups. Paired waves keep them in
  // registers: each half owns the same rows' first or second K16 fragment.
  // Both paths share the activation plane,
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  // Q5_1 rows stage their blocks as stored: a row's BK blocks are 16-byte
  // aligned, so whole 16-byte chunks load coalesced and each wave reads its
  // rows' scale, high bits and codes from LDS.
  constexpr int kQ5Bytes = BK * 24;  // one row's blocks per stage
  constexpr int kCodeBytes = kRegWeights ? 0
                             : kQ5       ? BM * kQ5Bytes
                                         : BM * kChunks * 16;
  constexpr int kHighBytes = !kRegWeights && kQ5K ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = kRegWeights || kQ5 ? 0 : BK * BM * 4;
  // decode FP4 to F16 once at commit. Only the non-register FP4 path
  // stages F16 weights; every F16 weight is bit-identical (same perm +
  // pk_fma arithmetic as the K-loop decode), and the K loop reads F16 with
  // b128 straight into WMMA. Default off (kDecodeF16 = false keeps today).
  constexpr bool kUseF16 = kDecodeF16 && kFP4 && !kRegWeights;
  static_assert(!kUseF16 || BK == 2,
                "the F16 LDS plane holds the two blocks of one stage");
  static_assert(!kFP5 || !kUseF16, "type 141 does not stage F16 weights");
  // Paired gate/up at a wide token tile: the decoded F16 weights are staged
  // once in LDS (one plane per projection) instead of living in the paired
  // wave's registers, which frees the accumulator pressure the wider tile
  // adds. The decode is the same perm + pk_fma arithmetic, so every staged
  // F16 is bit-identical to the register path's. Default off.
  constexpr bool kPairF16 = kPairLdsF16 && kPair && kFP4 && BK == 2 &&
                            !kPacked && !kBlockMap && !kSituRemap;
  static_assert(!kPairLdsF16 || kPairF16,
                "the LDS F16 pair path needs the FP4 pair kernel at BK 2");
  static_assert(!kFP5 || !kPairF16, "type 141 keeps pair weights in registers");
  // BM is 2x the projection rows on the pair path, so the same BM * BK * 32
  // halves hold both planes.
  constexpr int kF16Bytes = (kUseF16 || kPairF16) ? BM * BK * 32 * 2 : 0;
  constexpr int kCodeBytesEff = (kUseF16 || kPairF16) ? 0 : kCodeBytes;
  constexpr int kScaleBytesEff = (kUseF16 || kPairF16) ? 0 : kScaleBytes;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written. The F16
  // weight modes instead have every row and quarter XOR-swizzled by its
  // low index bits, which spreads both the weight fragment loads and the
  // activation writes across the bank groups without the 128-byte pad, so
  // the pair tile's 16 KB weights + 16 KB activations fit two CTAs' LDS.
  static_assert(!kRoute74 ||
                (kBlockMap && kFP4Fast && BK == 2 && BM == 128 && !kPacked &&
                 !kPairLdsF16 &&
                 ((kPair && BN == 128) || (kRegDown && !kPair && BN == 64))));
  static_assert(!kFP5 || !kRoute74, "type 141 does not use the packed view");
  static_assert(!kCompactPair || (kPair && kBlockMap && BM == 128 &&
                                  BN == 128 && BK == 2 && kFP4Fast));
  static_assert(!kPipe89 ||
                (kPipe89 <= 4 && kFP4Fast && BK == 2 && BM == 128 &&
                 kBlockMap && !kRoute74 && !kPacked && !kStripe &&
                 ((kPair && BN == 128 && !kRegDown && !kPairLdsF16) ||
                  (!kPair && BN == 64 && kRegDown && kDownHalf2))));
  constexpr bool kBanks89 = kPipe89 >= 3;
  constexpr bool kWide97 = kShare97 == 1 || kShare97 == 4;
  constexpr bool kTwo97 = kWide97 || kShare97 == 2;
  constexpr bool kPlain97 = !kShort98 && (kShare97 == 3 || kShare97 == 4);
  static_assert(!kShort98 || (kShare97 && (BN == 32 || (BN == 64 && kPair))));
  static_assert(
      !kShare97 ||
      (kShare97 <= 4 && kFP4Fast && BK == 2 &&
       BM == (kShare97 == 2 ? 256 : 128) && kBlockMap && !kRoute74 &&
       !kPacked && !kStripe && !kPipe89 && !kCompactPair &&
       ((kPair && (BN == 128 || kShort98) && !kRegDown && !kPairLdsF16) ||
        (!kPair && (BN == 64 || kShort98) && kRegDown && kDownHalf2))));
  if constexpr (kPipe89 || kShare97) {
    k = kPair ? 2048 : 512;
    m = kPair ? 512 : 2048;
    row_group = 2;
  }
  constexpr bool kActSwz = kUseF16 || kPairF16 || kCompactPair || kBanks89;
  constexpr int kActStride = kActSwz ? BN : BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16 * (kBanks89 ? 2 : 1);
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes =
      kF16Bytes + kCodeBytesEff + kHighBytes + kScaleBytesEff + kActBytes;
  // The SITU remap stages one token chunk's F32 results ([<=64 tokens][128
  // local rows]) through the same bytes once the K loop is done.
  constexpr int kRemapBytes = kSituRemap ? (BN <= 64 ? BN : 64) * 128 * 4 : 0;
  constexpr int kEpilogueBytes =
      kPair        ? BN * (BM / 2 + (kCompactPair ? 0 : 2)) * 2
      : kSituRemap ? kRemapBytes
      // The F32 epilogue's transpose tile; type 141 stages no weights here.
      : kFP5 ? 16 * (BM + 2) * 4
             : 8 * 1024;
  // Two wave groups share one activation plane, then reuse it as
  // disjoint output transpose buffers. Down needs 16 x 130 half2s.
  constexpr int kOut97 =
      kWide97 ? 2 * (kPair ? kEpilogueBytes : 16 * 130 * 4)
              : (kShort98 && !kPair ? 16 * 130 * 4 : kEpilogueBytes);
  constexpr int kLdsBytes = kStageBytes > kOut97 ? kStageBytes : kOut97;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds + kF16Bytes);
  auto* s_high =
      reinterpret_cast<std::uint32_t*>(lds + kF16Bytes + kCodeBytesEff);
  auto* s_scale = reinterpret_cast<std::uint32_t*>(lds + kF16Bytes +
                                                   kCodeBytesEff + kHighBytes);
  auto* s_act = reinterpret_cast<uint4*>(lds + kF16Bytes + kCodeBytesEff +
                                         kHighBytes + kScaleBytesEff);
  auto* s_f16 = reinterpret_cast<__half*>(lds);

  // With a block map, one entry per block: expert | row tile << 10 | tile
  // << 16.
  const std::int32_t tile = kBlockMap
                                ? tiles[kTwo97 ? 2 * blockIdx.x : blockIdx.x]
                                : tiles[blockIdx.y];
  if constexpr (kDeviceTiles) {
    static_assert(!kBlockMap && BN == 16);
    // Each block sees the same entry. Retire unused grid capacity before
    // indexing the expert table or reaching a block barrier.
    if (tile < 0)
      return;
  }
  const int expert = kBlockMap ? tile & 0x3FF : tile & 0xFFFF;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  // ROUTE67 runs are 1..4 consecutive token tiles per channel.
  // Read every second entry and fold its offset within a channel pair.
  // For a run of 3, inputs (even,0),(even,2),(odd,1) map to 0,1,2.
  int tile97 = tile >> 16;
  int channel97 = kBlockMap ? (tile >> 10) & 63 : static_cast<int>(blockIdx.x);
  if constexpr (kShort98) {
    // All short experts are singletons with local tile zero.
    tile97 = 0;
    if constexpr (kTwo97)
      channel97 >>= 1;
  } else if constexpr (kTwo97) {
    const int start = tile97 & -4;
    const int run = std::min(4, (bucket_rows + BN - 1) / BN - start);
    tile97 = start + ((tile97 - start + (channel97 & 1) * run) >> 1);
    channel97 >>= 1;
  }
  const int t_local = tile97 * BN;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  // Merged gate/up stacks (Inkling) pack gate and up rows in one expert
  // tensor: w_expert_rows is that tensor's per-expert row count (0 = m).
  const std::size_t expert_rows = w_expert_rows == 0 ? m : w_expert_rows;
  const auto* w_expert =
      static_cast<const std::uint8_t*>(w) +
      static_cast<std::size_t>(expert) * expert_rows * row_bytes;
  // Packed plane bases for this expert (see the kPacked layout above);
  // the paired path carries separate gate and up packed tensors.
  const uint4* pk_codes = nullptr;
  const std::uint32_t* pk_scales = nullptr;
  const uint4* pk_codes_up = nullptr;
  const std::uint32_t* pk_scales_up = nullptr;
  if constexpr (kPacked) {
    const std::size_t plane =
        static_cast<std::size_t>(num_kb) * static_cast<std::size_t>(m_i);
    const std::size_t eoff = static_cast<std::size_t>(expert) * plane * 20U;
    pk_scales = reinterpret_cast<const std::uint32_t*>(
        static_cast<const std::uint8_t*>(w) + eoff);
    pk_codes = reinterpret_cast<const uint4*>(
        static_cast<const std::uint8_t*>(w) + eoff + (plane * 4U));
    if constexpr (kPair) {
      pk_scales_up = reinterpret_cast<const std::uint32_t*>(
          static_cast<const std::uint8_t*>(w_up) + eoff);
      pk_codes_up = reinterpret_cast<const uint4*>(
          static_cast<const std::uint8_t*>(w_up) + eoff + (plane * 4U));
    }
  }

  const int side97 = kWide97 ? ((threadIdx.x >> 8) & 1) : 0;
  const int tid = kShare97 ? static_cast<int>(threadIdx.x & 255u)
                           : static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = (kWide97 ? 2 * channel97 + side97 : channel97) * kRows;

  // A paired wave owns eight gate rows and their matching eight up rows.
  // Its halves load the two 16-byte chunks of each row's nibble group;
  // each chunk carries one K16 fragment in both K32 blocks. Separate
  // projections use row=tid/2+128u and chunk=tid%2 instead.
  // WMMA reads A only in the lanes whose half equals the row's parity. With
  // FP4 in registers those lanes hold the stage's first K block and their
  // partners across the wave the second, so each lane decodes one block.
  const int f_c =
      kRegWeights
          ? (kFP4 ? static_cast<int>((sub_lane & 1) != half_id) : half_id)
          : tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  const uint4* p_ptr[kWaveRowTiles] = {};
  const std::uint32_t* p_sclp[kWaveRowTiles] = {};
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? wave_id * 8 * kWaveRowTiles + u * 8 + sub_lane % 8
                   : kRegDown ? (wave_id * 16) + (u * 128) + sub_lane
                              : (tid >> 1) + (u * 128));
    // SITU remap: block x covers local rows [0, 128): i < 64 is gate
    // (weight 64*x + i), i >= 64 is up (weight m + 64*x + i - 64). Only the
    // weight-row address changes; fetch, decode and WMMA stay today's, so
    // every accumulator stays bit-identical to the F32 gu_pos value.
    const int remap_x = kSituRemap ? static_cast<int>(blockIdx.x) : 0;
    const int remap_i = kSituRemap ? ((tid >> 1) + (u * 128)) : 0;
    const int remap_r = remap_x * 64 + (remap_i & 63);
    const int wrow =
        kSituRemap ? ((remap_i < 64) ? remap_r : (m_i + remap_r)) : r;
    f_live[u] = kSituRemap ? (remap_r < m_i) : (r < m_i);
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair && !kRoute74) {
      if ((sub_lane & 8) != 0) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * expert_rows * row_bytes;
      }
    }
    // Grouped FP4 experts interleave K blocks inside each group of rows.
    const int f_row = f_live[u] ? wrow : (m_i - 1);
    if constexpr (kRoute74) {
      // Stage-major view. A token tile reuses its channel group's weights.
      constexpr int stages = kPair ? 32 : 8;
      constexpr int channels = kPair ? 8 : 16;
      const int channel = (tile >> 10) & 63;
      f_ptr[u] = static_cast<const std::uint8_t*>(w) +
                 ((expert * channels + channel) * stages) * route74::kStage;
    } else if constexpr (kPacked) {
      const bool is_up = kPair && ((sub_lane & 8) != 0);
      p_ptr[u] = (is_up ? pk_codes_up : pk_codes) +
                 (static_cast<std::size_t>(f_row) * 2);
      p_sclp[u] = (is_up ? pk_scales_up : pk_scales) +
                  (static_cast<std::size_t>(f_row) * 2);
      f_ptr[u] = nullptr;
    } else {
      f_ptr[u] = weights +
                 static_cast<std::size_t>(f_row & -row_group) * row_bytes +
                 static_cast<std::size_t>(f_row & (row_group - 1)) *
                     (kQ8    ? 34
                      : kFP5 ? 21
                             : (kFP4Fast ? 17 : 18));
    }
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  constexpr int kSets = (kPipe89 == 2 || kPipe89 == 4) ? 2 : 1;
  uint4 f_codes_set[kSets][kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d
  // FP4 scale byte(s) as loaded, in the top of a 32-bit word that overlaps the
  // codes. Touching a load result before the stage commits (arithmetic, or a
  // register copy after a narrow load) would make the stage wait for every
  // outstanding load before its matrix work.
  std::uint32_t f_scl_set[kSets][kWaveRowTiles];
  std::uint32_t f_pscl[kWaveRowTiles];  ///< packed: ready scale pair bits
  // BK 4 second K-block pair per thread (blocks kb0 + 2 + f_c).
  uint4 f_codes_b[kWaveRowTiles];
  std::uint32_t f_scl_b[kWaveRowTiles];
  int f_sb32[kWaveRowTiles];  ///< Q4_K: the K block in its superblock
  // Activation stage: BN tokens x (BK * 64) bytes in 16-byte chunks.
  constexpr int kActChunks = BN * BK * 4;
  constexpr int kActFetchBase = BN <= 64 ? 2 : 4;
  // BK 4 doubles the activation stage; keep every BK 2 count identical.
  constexpr int kActFetch = kShort98  ? (kWide97 ? 1 : kActChunks / 256)
                            : kWide97 ? kActChunks / 512
                            : kActFetchBase > (kActChunks + 255) / 256
                                ? kActFetchBase
                                : (kActChunks + 255) / 256;
  uint4 a_data_set[kSets][kActFetch];
  // Q5_1 chunk c is part c % kQ5Parts of row c / kQ5Parts.
  constexpr int kQ5Parts = kQ5Bytes / 16;
  constexpr int kQ5Chunks = BM * kQ5Parts;
  constexpr int kQ5Fetch = kQ5 ? (kQ5Chunks + 255) / 256 : 1;
  static_assert(!kQ5 || kQ5Bytes % 16 == 0);
  const std::uint8_t* q5_src[kQ5Fetch];
  uint4 f_q5[kQ5Fetch];
  if constexpr (kQ5) {
#pragma unroll
    for (int i = 0; i < kQ5Fetch; ++i) {
      const int chunk = tid + (i * 256);
      const int r = r_block + (chunk / kQ5Parts);
      q5_src[i] = chunk < kQ5Chunks
                      ? w_expert +
                            (static_cast<std::size_t>(r < m_i ? r : m_i - 1) *
                             row_bytes) +
                            ((chunk % kQ5Parts) * 16)
                      : nullptr;
    }
  }

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  static_assert(kActChunks <= kActFetch * (kWide97 ? 512 : 256));
  const std::size_t pitch = x_pitch != 0 ? x_pitch : k;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
  // Quarter plane q's slot for token t: padded stride normally, low-bit XOR
  // when the F16 modes spread the planes through the same swizzle as the
  // weight rows.
  const auto act_slot = [](int q, int t) {
    if constexpr (kActSwz) {
      return (q * BN) + (t ^ (q & 7));
    } else {
      return (q * kActStride) + t;
    }
  };
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = kWide97 ? tid + side97 * 256 + i * 512 : tid + i * 256;
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    // The padded slots have no consumer. Redirect to a valid token
    // instead of divergent per-stage load masking in the plain modes.
    a_src[i] =
        kPlain97
            ? x + static_cast<std::size_t>(src >= 0 ? src : 0) * pitch + sub * 8
            : (src >= 0 ? x + static_cast<std::size_t>(src) * pitch + sub * 8
                        : nullptr);
    a_slot[i] = chunk < kActChunks ? act_slot(sub, t) : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&]<int kSet>(int kb0, int code_group) {
    auto& f_codes = f_codes_set[kSet];
    auto& f_scl = f_scl_set[kSet];
    auto& a_data = a_data_set[kSet];
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        f_q5[i] = q5_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(q5_src[i] + (kb0 * 24))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else if constexpr (kFP4) {
        const int kb = kb0 + f_c;
        if constexpr (kRoute74) {
          const auto* stage = f_ptr[u] + (kb0 >> 1) * route74::kStage;
          f_codes[u] = reinterpret_cast<const uint4*>(stage)[tid];
          f_scl[u] = stage[4096 + tid];
        } else if constexpr (kPacked) {
          // One aligned 16-byte code load and the ready-made scale pair;
          // consecutive lanes cover consecutive rows of the same K pair.
          const std::size_t poff = static_cast<std::size_t>(kb >> 1) *
                                       (2U * static_cast<std::size_t>(m_i)) +
                                   static_cast<std::size_t>(kb & 1);
          f_codes[u] = p_ptr[u][poff];
          f_pscl[u] = p_sclp[u][poff];
        } else if constexpr (kFP5) {
          // Type 141: 16 code bytes, four fifth-bit bytes, one scale byte.
          constexpr int kStride = 21;
          const std::uint8_t* blk = f_ptr[u] + (kb * kStride * row_group);
          __builtin_memcpy(&f_codes[u], blk, 16);
          __builtin_memcpy(&f_high[u], blk + 16, 4);
          f_scl[u] = blk[20];
        } else {
          // FP4: K block kb is one 17/18-byte block, 16 code bytes plus the
          // scale byte(s). Rows are byte-packed (type 101 rows are unaligned),
          // so the codes load as bytes; if-constexpr keeps FAST from reading
          // the absent byte 17 (the next row at best, past the tensor at
          // worst).
          constexpr int kStride = kFP4Fast ? 17 : 18;
          const std::uint8_t* blk = f_ptr[u] + (kb * kStride * row_group);
          __builtin_memcpy(&f_codes[u], blk, 16);
          __builtin_memcpy(&f_scl[u], blk + (kStride - 4), 4);
          // BK 4 stages four K blocks; each thread fetches a second block
          // (kb0 + 2 + f_c), so consecutive threads still fetch consecutive
          // blocks on both rounds.
          if constexpr (BK == 4) {
            const std::uint8_t* blk_b =
                f_ptr[u] + ((kb0 + 2 + f_c) * kStride * row_group);
            __builtin_memcpy(&f_codes_b[u], blk_b, 16);
            __builtin_memcpy(&f_scl_b[u], blk_b + (kStride - 4), 4);
          }
        }
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kPair ? code_group == 0 : kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kPair ? code_group * 2 : kb0 % 8) + f_c;
        if constexpr (kPair) {
          // Each unrolled stage supplies a fixed index; no cache selector
          // or addressable private array remains in the compiled loop.
          f_codes[u] = code_cache[u][code_group];
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      a_data[i] = kPlain97 || a_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  // Keep this stage's codes and affine/high-bit parameters live while the
  // next fetch can replace its quantization header and code-cache group.
  uint4 own_codes[kWaveRowTiles];
  std::uint32_t own_scale[kWaveRowTiles];
  std::uint32_t own_high[kWaveRowTiles];
  const auto commit_stage = [&]<int kSet>() {
    auto& f_codes = f_codes_set[kSet];
    auto& f_scl = f_scl_set[kSet];
    auto& a_data = a_data_set[kSet];
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        if (q5_src[i] != nullptr)
          s_codes[tid + (i * 256)] = f_q5[i];
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      std::uint32_t scale_bias_b = 0;  // BK 4 second block pair
      if constexpr (kUseF16 || kPairF16) {
        // decode this chunk's FP4 codes to F16 once, cooperatively.
        // Same perm + pk_fma arithmetic as the K-loop, so bit-identical.
        const std::uint32_t scl = f_live[u] ? f_scl[u] : 0U;
        const std::uint32_t s1 = scl >> 24;
        const std::uint32_t s0 = kFP4Fast ? s1 : ((scl >> 16) & 0xFFU);
        const std::uint32_t sb_bits =
            (kFine ? fp4_f16::Fp4FineScaleHalfBits(s0)
                   : fp4_f16::Fp4ScaleHalfBits(s0)) |
            ((kFine ? fp4_f16::Fp4FineScaleHalfBits(s1)
                    : fp4_f16::Fp4ScaleHalfBits(s1))
             << 16);
        const __half2 sb = __builtin_bit_cast(__half2, sb_bits);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
        const uint4 codes = f_codes[u];
        const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          std::uint32_t c0 = 0;
          std::uint32_t c1 = 0;
          fp4_f16::Fp4NibblesToCodes(words[i], c0, c1);
          h[2 * i] = __hfma2(__builtin_bit_cast(__half2, c0), scale2, zero2);
          h[2 * i + 1] =
              __hfma2(__builtin_bit_cast(__half2, c1), scale2, zero2);
          fp4_f16::Fp4NibblesToCodes(words[i] >> 4U, c0, c1);
          h[8 + 2 * i] = __hfma2(__builtin_bit_cast(__half2, c0), bias2, zero2);
          h[8 + 2 * i + 1] =
              __hfma2(__builtin_bit_cast(__half2, c1), bias2, zero2);
        }
        // Row-major F16 plane, 16-byte slots permuted by the row so the
        // wave's fragment loads spread over all bank groups. Layout only;
        // the staged halves are unchanged.
        int idx;
        if constexpr (kPairF16) {
          // The lane's projection plane and its 8-row tile slot; the K block
          // is the one whose codes it fetched (f_c), so two halves of the
          // wave fill both blocks of the same rows.
          const int proj = (sub_lane & 8) != 0 ? 1 : 0;
          const int rl = wave_id * 8 * kWaveRowTiles + u * 8 + (sub_lane % 8);
          idx = (proj * (BM / 2)) + rl;
        } else {
          idx = row;
        }
        uint4* row4 = reinterpret_cast<uint4*>(s_f16) +
                      static_cast<std::size_t>(idx) * (BK * 4);
        const int sw = idx & 7;
        const uint4* src4 = reinterpret_cast<const uint4*>(&h[0]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          row4[((f_c * 4) + i) ^ sw] = src4[i];
      } else if constexpr (kRegWeights) {
        own_codes[u] = f_codes[u];
        if constexpr (kQ5K || kFP5)
          own_high[u] = f_high[u];
      } else if constexpr (kQ8) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
        // BK 4 stages the second block pair at chunks f_c + 2.
        if constexpr (kFP4 && BK == 4) {
          s_codes[swizzle(row, f_c + 2)] = f_codes_b[u];
        }
      }
      if constexpr (kQ5K && !kPair) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kUseF16 || kPairF16) {
        // scales already folded into the F16 weights above; no
        // s_scale store (s_scale overlaps s_act in this mode).
      } else if constexpr (kQ8) {
      } else if constexpr (kFP4) {
        if constexpr (kFP5) {
          // (2u-31)*s = u*(2s) + (-31s). Both products are exact in F16.
          if (!f_live[u]) {
            scale_bias = 0;
          } else {
            const float s = superroc::core::Fp5ScaleOf(f_scl[u]);
            scale_bias = __builtin_bit_cast(
                std::uint32_t, __floats2half2_rn(2.0F * s, -31.0F * s));
          }
        } else if constexpr (kPacked) {
          // The packer stored the finished (scale0, scale1) half2 bits; a
          // dead row zeroes out here like on the row-major path.
          scale_bias = f_live[u] ? f_pscl[u] : 0U;
        } else {
          // FP4: the staged (scale, bias) pair carries (scale0, scale1) as F16
          // (type 101 sets both from its one scale byte). A dead row still
          // decodes its clamped codes, so its scales zero out here.
          const std::uint32_t scl = f_live[u] ? f_scl[u] : 0U;
          const std::uint32_t s1 = kRoute74 ? scl : scl >> 24;
          const std::uint32_t s0 = kFP4Fast ? s1 : ((scl >> 16) & 0xFFU);
          scale_bias = (kFine ? fp4_f16::Fp4FineScaleHalfBits(s0)
                              : fp4_f16::Fp4ScaleHalfBits(s0)) |
                       ((kFine ? fp4_f16::Fp4FineScaleHalfBits(s1)
                               : fp4_f16::Fp4ScaleHalfBits(s1))
                        << 16);
          // BK 4 stages the second block pair's scales the same way.
          if constexpr (BK == 4) {
            const std::uint32_t scl_b = f_live[u] ? f_scl_b[u] : 0U;
            const std::uint32_t s1_b = scl_b >> 24;
            const std::uint32_t s0_b =
                kFP4Fast ? s1_b : ((scl_b >> 16) & 0xFFU);
            scale_bias_b = (kFine ? fp4_f16::Fp4FineScaleHalfBits(s0_b)
                                  : fp4_f16::Fp4ScaleHalfBits(s0_b)) |
                           ((kFine ? fp4_f16::Fp4FineScaleHalfBits(s1_b)
                                   : fp4_f16::Fp4ScaleHalfBits(s1_b))
                            << 16);
          }
        }
      } else {
        const int sb32 = f_sb32[u];
        // The first four scale/min bytes live in y/z. Their remaining
        // low nibbles share w; the high two bits reuse those same y/z bytes.
        // Decode the fixed words directly, avoiding header-member selection.
        const uint4 h = f_header[u];
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const std::uint32_t scale_byte = h.y >> shift;
        const std::uint32_t min_byte = h.z >> shift;
        std::uint32_t sc;
        std::uint32_t mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const std::uint32_t packed = h.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (kUseF16 || kPairF16) {
      } else if constexpr (kRegWeights)
        own_scale[u] = scale_bias;
      else {
        s_scale[(f_c * BM) + row] = scale_bias;
        // BK 4 stages the second block pair's scales at chunks f_c + 2.
        if constexpr (kFP4 && BK == 4) {
          s_scale[((f_c + 2) * BM) + row] = scale_bias_b;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if ((kShare97 && !kShort98) || a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  // FP4 codes ride biased by +32, so the magic is -1056.
  const float kMagicValue = kFP4 ? -1056.0F : (kQ8 ? -1152.0F : -1024.0F);
  const __half2 magic = __floats2half2_rn(kMagicValue, kMagicValue);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kQ8 && !kQ5 && !kRegWeights && !kUseF16) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
    std::uint32_t peer_scale[kWaveRowTiles];
    std::uint32_t peer_high[kWaveRowTiles];
    if constexpr (kRegWeights && !kFP4) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        peer_scale[u] = XorLane(own_scale[u], 16);
        if constexpr (kQ5K)
          peer_high[u] = XorLane(own_high[u], 16);
      }
    }
    __half2 own_h[kWaveRowTiles][16];
    if constexpr (kRegWeights && kFP4 && !kPairF16) {
      const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const __half2 sb = __builtin_bit_cast(__half2, own_scale[u]);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        const uint4 codes = own_codes[u];
        const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
        if constexpr (kFP5) {
          const __half2 magic1024 = __floats2half2_rn(-1024.0F, -1024.0F);
          const std::uint32_t high = own_high[u];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const std::uint32_t lo_lv =
                superroc::core::Fp5Levels(words[i], high >> (4 * i));
            CodesToHalves(lo_lv, magic1024, scale2, bias2, own_h[u][2 * i],
                          own_h[u][2 * i + 1]);
            const std::uint32_t hi_lv =
                superroc::core::Fp5Levels(words[i] >> 4, high >> (16 + 4 * i));
            CodesToHalves(hi_lv, magic1024, scale2, bias2, own_h[u][8 + 2 * i],
                          own_h[u][8 + 2 * i + 1]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            std::uint32_t c0 = 0;
            std::uint32_t c1 = 0;
            fp4_f16::Fp4NibblesToCodes(words[i], c0, c1);
            own_h[u][2 * i] =
                __hfma2(__builtin_bit_cast(__half2, c0), scale2, zero2);
            own_h[u][2 * i + 1] =
                __hfma2(__builtin_bit_cast(__half2, c1), scale2, zero2);
            fp4_f16::Fp4NibblesToCodes(words[i] >> 4U, c0, c1);
            own_h[u][8 + 2 * i] =
                __hfma2(__builtin_bit_cast(__half2, c0), bias2, zero2);
            own_h[u][8 + 2 * i + 1] =
                __hfma2(__builtin_bit_cast(__half2, c1), bias2, zero2);
          }
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
      if constexpr (kRegWeights && !kPairF16) {
        // Decode each K16 fragment once, then duplicate its packed F16 bits
        // across the wave halves for WMMA. No weight data passes through LDS.
        using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          if constexpr (kFP4) {
            if (kb == 0) {
              __builtin_memcpy(&a_lo[u], &own_h[u][0], 32);
              __builtin_memcpy(&a_hi[u], &own_h[u][8], 32);
            } else {
              std::uint32_t peer[16];
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                peer[i] =
                    XorLane(__builtin_bit_cast(std::uint32_t, own_h[u][i]), 16);
              }
              __builtin_memcpy(&a_lo[u], &peer[0], 32);
              __builtin_memcpy(&a_hi[u], &peer[8], 32);
            }
          } else {
            const __half2 sb = __builtin_bit_cast(
                __half2, half_id == kb ? own_scale[u] : peer_scale[u]);
            const __half2 scale2 = __low2half2(sb);
            const __half2 bias2 = __high2half2(sb);
            const uint4 codes = own_codes[u];
            const std::uint32_t own_w[4] = {codes.x, codes.y, codes.z, codes.w};
            const std::uint32_t high =
                kQ5K ? ((half_id == kb ? own_high[u] : peer_high[u]) >>
                        (16U * half_id))
                     : 0U;
            __half2 h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              std::uint32_t nib = (own_w[i] >> (4U * kb)) & 0x0F0F0F0FU;
              if constexpr (kQ5K)
                nib |= SpreadHighBits((high >> (4 * i)) & 0xFU);
              CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            v16h own;
            __builtin_memcpy(&own, &h[0], 32);
            const v8u packed = __builtin_bit_cast(v8u, own);
            v8u peer;
#pragma unroll
            for (int i = 0; i < 8; ++i)
              peer[i] = XorLane(packed[i], 16);
            a_lo[u] = __builtin_bit_cast(v16h, half_id == 0 ? packed : peer);
            a_hi[u] = __builtin_bit_cast(v16h, half_id == 1 ? packed : peer);
          }
        }
      } else {
        if constexpr (kPairF16) {
          // F16 weights staged at commit, one plane per projection; each
          // lane reads its own row's fragment for K block kb (the register
          // path's XorLane(16) peer value lands in this same slot). The
          // 16-byte slots are row-swizzled, so load them piecewise.
          const int proj = (sub_lane & 8) != 0 ? 1 : 0;
#pragma unroll
          for (int u = 0; u < kWaveRowTiles; ++u) {
            const int rl = wave_id * 8 * kWaveRowTiles + u * 8 + (sub_lane % 8);
            const int idx = (proj * (BM / 2)) + rl;
            const uint4* row4 = reinterpret_cast<const uint4*>(s_f16) +
                                static_cast<std::size_t>(idx) * (BK * 4);
            const int sw = idx & 7;
            const uint4 p0 = row4[((kb * 4) + 0) ^ sw];
            const uint4 p1 = row4[((kb * 4) + 1) ^ sw];
            const uint4 p2 = row4[((kb * 4) + 2) ^ sw];
            const uint4 p3 = row4[((kb * 4) + 3) ^ sw];
            __builtin_memcpy(&a_lo[u], &p0, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&a_lo[u]) + 16, &p1, 16);
            __builtin_memcpy(&a_hi[u], &p2, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&a_hi[u]) + 16, &p3, 16);
          }
        } else if constexpr (kUseF16) {
          // F16 weights staged at commit; b128 loads straight to WMMA.
#pragma unroll
          for (int u = 0; u < kWaveRowTiles; ++u) {
            const int row = (wave_id * 16) + (u * 128) + sub_lane;
            const uint4* row4 = reinterpret_cast<const uint4*>(s_f16) +
                                static_cast<std::size_t>(row) * (BK * 4);
            const int sw = row & 7;
            const uint4 p0 = row4[((kb * 4) + 0) ^ sw];
            const uint4 p1 = row4[((kb * 4) + 1) ^ sw];
            const uint4 p2 = row4[((kb * 4) + 2) ^ sw];
            const uint4 p3 = row4[((kb * 4) + 3) ^ sw];
            __builtin_memcpy(&a_lo[u], &p0, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&a_lo[u]) + 16, &p1, 16);
            __builtin_memcpy(&a_hi[u], &p2, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&a_hi[u]) + 16, &p3, 16);
          }
        }
        if constexpr (!kUseF16 && !kPairF16) {
#pragma unroll
          for (int u = 0; u < kWaveRowTiles; ++u) {
            const int row = (wave_id * 16) + (u * 128) + sub_lane;
            // Q5_1 block kb of the row: d | m, the high-bit word, 16 codes.
            uint2 q5_head{};
            uint2 q5_lo{};
            uint2 q5_hi{};
            std::uint32_t scale_bias;
            if constexpr (kQ5) {
              const std::uint8_t* blk = lds + (row * kQ5Bytes) + (kb * 24);
              q5_head = *reinterpret_cast<const uint2*>(blk);
              q5_lo = *reinterpret_cast<const uint2*>(blk + 8);
              q5_hi = *reinterpret_cast<const uint2*>(blk + 16);
              scale_bias = r_block + row < m_i ? q5_head.x : 0U;
            } else {
              scale_bias = s_scale[(kb * BM) + row];
            }
            const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
            const __half2 scale2 = __low2half2(sb);
            const __half2 bias2 = __high2half2(sb);
            std::uint32_t nib[8];
            if constexpr (kFP4) {
              // FP4: chunk kb holds K block kb0 + kb's 32 nibbles directly:
              // elements 0-15 are the low nibbles, 16-31 the high. Each maps
              // to its signed code biased by +32 (the 1056 magic takes it out).
              const uint4 r = raw[u][kb];
              const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                nib[i] = words[i];
              }
            } else if constexpr (kQ8) {
              // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
              // flipping the sign bit carries q + 128, which the 1152 magic
              // takes back out.
              const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
              const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
              const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                              c1.x, c1.y, c1.z, c1.w};
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                nib[i] = words[i] ^ 0x80808080U;
              }
            } else if constexpr (kQ5) {
              // Q5_1: elements 0-15 take the low nibbles of the 16 code
              // bytes, 16-31 the high, plus bit j of the high-bit word.
              const std::uint32_t high = q5_head.y;
              const std::uint32_t words[4] = {q5_lo.x, q5_lo.y, q5_hi.x,
                                              q5_hi.y};
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                nib[i] = (words[i] & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (4 * i)) & 0xFU);
                nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                             SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
              }
            } else {
              // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
              // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
              // of chunk 1; Q5_K adds bit j of the staged high-bit word.
              const unsigned shift = 4U * static_cast<unsigned>(kb);
              const std::uint32_t words[8] = {
                  raw[u][0].x, raw[u][0].y, raw[u][0].z, raw[u][0].w,
                  raw[u][1].x, raw[u][1].y, raw[u][1].z, raw[u][1].w};
              const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
                if constexpr (kQ5K) {
                  nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
                }
              }
            }
            __half2 h[16];
            if constexpr (kFP4) {
              // Elements 0-15 take scale0, 16-31 scale1 (staged as scale/bias).
              const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                std::uint32_t c0 = 0;
                std::uint32_t c1 = 0;
                fp4_f16::Fp4NibblesToCodes(nib[i], c0, c1);
                h[2 * i] =
                    __hfma2(__builtin_bit_cast(__half2, c0), scale2, zero2);
                h[2 * i + 1] =
                    __hfma2(__builtin_bit_cast(__half2, c1), scale2, zero2);
                fp4_f16::Fp4NibblesToCodes(nib[i] >> 4U, c0, c1);
                h[8 + 2 * i] =
                    __hfma2(__builtin_bit_cast(__half2, c0), bias2, zero2);
                h[8 + 2 * i + 1] =
                    __hfma2(__builtin_bit_cast(__half2, c1), bias2, zero2);
              }
            } else {
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i],
                              h[2 * i + 1]);
              }
            }
            __builtin_memcpy(&a_lo[u], &h[0], 32);
            __builtin_memcpy(&a_hi[u], &h[8], 32);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kShort98 || kPair || ((kQ5 || kQ8 || kFP4) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kShort98 || kPair ||
                       ((kQ5 || kQ8 || kFP4) && BN >= 48)) &&
                      kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        uint4 b[4];
        if constexpr (kActSwz) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            b[q] = s_act[act_slot((kb * 4) + q, (j * 16) + sub_lane)];
          }
        } else {
          const uint4* frag =
              s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            b[q] = frag[q * kActStride];
          }
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
      }
    }
  };

  const int offset = expert_block_offset(num_kb, expert);
  const auto kb_of = [&](int kb) { return rotated_block(kb, offset, num_kb); };
  const auto run_stage = [&](int kb0, int next_group) {
    commit_stage.template operator()<0>();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage.template operator()<0>(kb_of(kb0 + BK), next_group);
    }
    compute_stage();
    __syncthreads();
  };
  if constexpr (kPipe89 != 0) {
    // All valid K dimensions are multiples of two entire BK stages.
    // In the two-slot path, a slot is consumed before reuse two stages later.
    // In the two-bank path the commit barrier for i+1 retires every read
    // of i before i+2 writes its bank. Drain before epilogue LDS reuse.
    auto* const base89 = s_act;
    fetch_stage.template operator()<0>(kb_of(0), 0);
    if constexpr (kSets == 2)
      fetch_stage.template operator()<1>(kb_of(BK), 0);
    const auto step89 = [&]<int Phase>(int kb0) {
      constexpr int slot = Phase % kSets;
      if constexpr (kBanks89)
        s_act = base89 + Phase * BK * 4 * BN;
      commit_stage.template operator()<slot>();
      if (kb0 + BK * kSets < num_kb)
        fetch_stage.template operator()<slot>(kb_of(kb0 + BK * kSets), 0);
      // Keep the independent next global fetch above this stage's WMMA.
      __builtin_amdgcn_sched_barrier(0);
      __syncthreads();
      compute_stage();
      if constexpr (!kBanks89)
        __syncthreads();
    };
#pragma unroll 1
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK * 2) {
      step89.template operator()<0>(kb0);
      step89.template operator()<1>(kb0 + BK);
    }
    if constexpr (kBanks89)
      __syncthreads();
  } else if constexpr (kPair) {
    fetch_stage.template operator()<0>(kb_of(0), 0);
    // K-quant launchers require complete 256-element blocks. Expose their
    // four stages so cached code selection and scale shifts are constant.
    for (int kb0 = 0; kb0 < num_kb; kb0 += 8) {
      run_stage(kb0, 1);
      run_stage(kb0 + 2, 2);
      run_stage(kb0 + 4, 3);
      run_stage(kb0 + 6, 0);
    }
  } else {
    fetch_stage.template operator()<0>(kb_of(0), 0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      run_stage(kb0, 0);
    }
  }

  if constexpr (kPair) {
    // A tile has eight gate rows followed by their matching up rows. Each
    // lane's two projections stay in registers through the epilogue. Stage
    // all F16 results once so stores cover the full 64-column output row;
    // two padding halves distribute the producer writes across LDS banks.
    // The compact layout reuses the 16 KiB activation slab without padding.
    // Permute whole half2 pairs by token, preserving each adjacent pair.
    constexpr int kPairStride = kRows + (kCompactPair ? 0 : 2);
    static_assert(!kCompactPair || kLdsBytes == 16384);
    const auto pair_offset = [](int t, int r) {
      if constexpr (kCompactPair)
        return t * kRows + (r ^ ((t & 15) << 1));
      return t * kPairStride + r;
    };
    static_assert(BN * kPairStride * sizeof(__half) <= kLdsBytes);
    __half* scratch =
        reinterpret_cast<__half*>(lds) + side97 * BN * kPairStride;
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if (j >= live_tok_tiles)
          continue;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          float value;
          if constexpr (kEpilogue == RoutedF16Epilogue::InkSitu) {
            // Inkling expert SITU, spelled exactly like SituMergedKernel
            // (same order): s = sigmoid(g), a = beta * tanh(g / beta),
            // v = lb * tanh(u / lb) (or u), h = a * s * v. acc[l] is the
            // gate row, acc[l + 4] its matching up row.
            const float g = acc[u][j][l];
            const float uu = acc[u][j][l + 4];
            const float s = 1.0f / (1.0f + expf(-g));
            const float a = situ_beta * tanhf(g / situ_beta);
            const float v =
                (situ_lb > 0.0f) ? situ_lb * tanhf(uu / situ_lb) : uu;
            float h32 = a * s * v;
            // Barrier: keep the F32 product from fusing with the half
            // conversion, like InkSituSlotF16Kernel does.
#if defined(__clang__)
            asm volatile("" : "+v"(h32));
#endif
            value = h32;
          } else if constexpr (kEpilogue == RoutedF16Epilogue::Gelu) {
            // 0.5 g (1 + tanh(c g (1 + a g^2))) u, as the one-row kernels
            // spell it. The sum with 1 stays a value of its own: spread over
            // the product it would leave a rest where g is far below zero.
            const float g = acc[u][j][l];
            const float c = 0.79788456080286535587989211986876F;
            const float a = 0.044715F;
            float share = 1.0F + tanhf(c * g * (1.0F + a * g * g));
            asm volatile("" : "+v"(share));
            value = 0.5F * g * share * acc[u][j][l + 4];
            asm volatile("" : "+v"(value));
          } else if constexpr (kEpilogue == RoutedF16Epilogue::SwiGLULimit) {
            // SwiGLU with a bound on both factors: silu(g) from above, the
            // up row on both sides. situ_beta carries the bound (infinity =
            // none). The product is kept inside the F16 range, where the
            // plain form would store an infinity.
            const float g = acc[u][j][l];
            const float s = fminf(g * SigmoidF(g), situ_beta);
            const float uu =
                fmaxf(-situ_beta, fminf(acc[u][j][l + 4], situ_beta));
            value = fmaxf(-65504.0f, fminf(s * uu, 65504.0f));
            asm volatile("" : "+v"(value));
          } else {
            float product = acc[u][j][l + 4] * acc[u][j][l];
            asm volatile("" : "+v"(product));
            value = product * SigmoidF(acc[u][j][l]);
            asm volatile("" : "+v"(value));
          }
          value *= 1.0F / static_cast<float>(1 << kPairShift);
          scratch[pair_offset(j * 16 + sub_lane, wave_id * 8 * kWaveRowTiles +
                                                     u * 8 + 2 * l + half_id)] =
              __float2half(value);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
      const int flat = (unit * 256 + tid) * 2;
      const int t = t_local + flat / kRows;
      const int r = r_block + flat % kRows;
      if (t < bucket_rows && r < m_i) {
        const std::int32_t dst = rows_out[bucket_begin + t];
        if (dst >= 0) {
          const auto offset = static_cast<std::size_t>(dst) * m + r;
          const int src = pair_offset(flat / kRows, flat % kRows);
          if (m % 2 == 0 && r + 1 < m_i) {
            *reinterpret_cast<__half2*>(out_half + offset) =
                *reinterpret_cast<const __half2*>(scratch + src);
          } else {
            out_half[offset] = scratch[src];
            if (r + 1 < m_i)
              out_half[offset + 1] = scratch[src + 1];
          }
        }
      }
    }
    return;
  }

  if constexpr (kSituRemap) {
    // exact SITU remap epilogue: acc holds 128 local rows per token row
    // (rows 0..63 gate, 64..127 up, for this block's weight base 64*x).
    // Stage the F32 results through LDS in chunks of at most 64 tokens, then
    // compute the SITU exactly as SituMergedKernel spells it and store F16 at
    // out_half[dst * m + 64 * x + j] (dst = rows_out of that token row;
    // rows past the bucket or with dst < 0 are skipped).
    constexpr int kChunkToks = (BN <= 64 ? BN : 64);
    constexpr int kChunkTiles = kChunkToks / 16;
    constexpr unsigned kRemapStride = 128;
    static_assert(BN % 16 == 0 && kChunkToks % 16 == 0);
    static_assert(kChunkToks * 128 * static_cast<int>(sizeof(float)) <=
                  kLdsBytes);
    float* remap_scratch = reinterpret_cast<float*>(lds);
    const int remap_x = static_cast<int>(blockIdx.x);
    for (int j0 = 0; j0 < kTokTiles; j0 += kChunkTiles) {
      const int j1 =
          (j0 + kChunkTiles < kTokTiles) ? j0 + kChunkTiles : kTokTiles;
      for (int j = j0; j < j1; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            remap_scratch[static_cast<unsigned>((j - j0) * 16 + sub_lane) *
                              kRemapStride +
                          static_cast<unsigned>(wave_id * 16 + u * 128 + 2 * l +
                                                half_id)] = acc[u][j][l];
          }
        }
      }
      __syncthreads();
      const int chunk_toks = (j1 - j0) * 16;
      for (int flat = tid; flat < chunk_toks * 64; flat += 256) {
        const int t = flat / 64;
        const int jj = flat - t * 64;
        const float g = remap_scratch[static_cast<unsigned>(t) * kRemapStride +
                                      static_cast<unsigned>(jj)];
        const float uu = remap_scratch[static_cast<unsigned>(t) * kRemapStride +
                                       static_cast<unsigned>(64 + jj)];
        float h32 = InkSituPrecise(g, uu, situ_beta, situ_lb);
// Barrier: keep the F32 product from fusing with the half conversion
// (v_fma_mixlo_f16), like InkSituSlotF16Kernel does.
#if defined(__clang__)
        asm volatile("" : "+v"(h32));
#endif
        const int c_row = t_local + j0 * 16 + t;
        if (c_row < bucket_rows) {
          const std::int32_t dst = rows_out[bucket_begin + c_row];
          if (dst >= 0) {
            out_half[static_cast<std::size_t>(dst) * m +
                     static_cast<std::size_t>(remap_x * 64 + jj)] =
                __float2half_rn(h32);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // Mapped FAST down has no gate or other math after WMMA. Round once,
  // exactly as in the output store below, pairing the same row of two
  // token tiles instead of adjacent rows. Each LDS word now serves both
  // tiles, with the same padded layout and one barrier pair per 32 tokens.
  if constexpr (kDownHalf2) {
    static_assert(kFP4Fast && kBlockMap && kRegDown && !kPair &&
                  (BM == 128 || kShare97 == 2) &&
                  (BN == 64 || (BN == 128 && !kStripe) || kShort98) && BK == 2);
    constexpr int stride = 128 + 2;
    static_assert(16 * stride * sizeof(__half2) <= kLdsBytes);
    auto* scratch = reinterpret_cast<__half2*>(lds) + side97 * 16 * stride;
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
      for (int j = 0; j < kTokTiles; j += 2) {
        // Uniform across the block. A missing second tile has zeroed
        // accumulators and never passes the per-token output guard.
        if (j >= live_tok_tiles)
          continue;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          scratch[sub_lane * stride + wave_id * 16 + 2 * l + half_id] =
              __floats2half2_rn(acc[u][j][l], acc[u][j + 1][l]);
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * 128 / (256 * 2); ++round) {
          const int flat = (round * 256 + tid) * 2;
          const int tr = flat / 128, row = flat % 128;
          const int r = r_block + u * 128 + row;
          const auto lo = scratch[tr * stride + row];
          const auto hi = scratch[tr * stride + row + 1];
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int t = t_local + (j + p) * 16 + tr;
            if (t < bucket_rows && r + 1 < m_i) {
              const int dst = rows_out[bucket_begin + t];
              if (dst >= 0) {
                // Keep each wave's 128-byte stores contiguous. Group the
                // eight selected rows within one 128-channel slab per token.
                const auto o = kStripe
                                   ? static_cast<std::size_t>(dst / 8) * 16384 +
                                         (r / 128 * 8 + dst % 8) * 128 + r % 128
                                   : static_cast<std::size_t>(dst) * m + r;
                *reinterpret_cast<__half2*>(out_half + o) =
                    p == 0 ? __lows2half2(lo, hi) : __highs2half2(lo, hi);
              }
            }
          }
        }
        __syncthreads();
      }
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    // The paired path returns through its own epilogue above and never
    // reaches this F32 scratch, so the small-BN pair LDS budget is fine.
    static_assert(kPair || kDownHalf2 ||
                  kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kLiveDownOnly) {
          // Every thread uses the same block map and padded bucket bounds.
          // Omit both barriers and the transpose only for whole 16-row
          // tiles skipped by WMMA. The final live tile keeps its row guards.
          if (j >= live_tok_tiles)
            continue;
        }
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Compacts the routed assignments by expert with 16-row padded buckets.
/// One block: exclusive scan of the padded counts into pad_bounds[0..E].
template<int TileRows>
__global__ void RoutedPadBoundsKernel(const std::uint32_t* __restrict__ counts,
                                      std::int32_t* __restrict__ pad_bounds,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ rows_token,
                                      std::int32_t* __restrict__ rows_slot,
                                      std::uint32_t n_experts,
                                      std::int32_t* __restrict__ tiles,
                                      std::uint32_t capacity) {
  __shared__ std::int32_t padded[1024];
  // The bucket starts, for the clear below. The barrier in this file orders
  // LDS only (no global store wait, no L0 invalidate), so the clear must not
  // read back the pad_bounds stores of thread 0: a wave can load before
  // those stores land, or (WGP mode) from the other compute unit's stale
  // cache, and see the previous call's bounds.
  __shared__ std::int32_t starts[1024];
  __shared__ unsigned tile_start[TileRows == 128 ? 1025 : 1];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    unsigned next = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      starts[e] = running;
      running += padded[e];
      if constexpr (TileRows == 128) {
        tile_start[e] = next;
        next += (padded[e] + TileRows - 1) / TileRows;
      }
    }
    pad_bounds[n_experts] = running;
    if constexpr (TileRows == 128)
      tile_start[n_experts] = next;
  }
  __syncthreads();
  if constexpr (TileRows != 0) {
    // The same exclusive scan gives each expert's first tile.
    // Use LDS for both offsets and counts. Never read this block's global
    // pad_bounds stores. Every position is overwritten, including the tail.
    for (unsigned e = threadIdx.x; e < n_experts; e += blockDim.x) {
      const unsigned first = TileRows == 128 ? tile_start[e] : starts[e] / 16;
      const unsigned count = (padded[e] + TileRows - 1) / TileRows;
      for (unsigned j = 0; j < count; ++j)
        tiles[first + j] = static_cast<std::int32_t>(e | (j << 16));
    }
    const unsigned last = n_experts - 1;
    const unsigned live = TileRows == 128 ? tile_start[n_experts]
                                          : (starts[last] + padded[last]) / 16;
    for (unsigned i = live + threadIdx.x; i < capacity; i += blockDim.x)
      tiles[i] = -1;
  }
  // Scatter overwrites every occupied row. Only the padding can retain a
  // previous batch's assignments; clear it while the bucket bounds are hot.
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    for (std::uint32_t row = counts[e];
         row < static_cast<std::uint32_t>(padded[e]); ++row) {
      const auto at = starts[e] + row;
      rows_token[at] = -1;
      rows_slot[at] = -1;
    }
  }
}

/// rows_token[c] / rows_slot[c] for every routed (token, slot); the order
/// inside a bucket is whatever the atomics produce, which changes nothing:
/// every output row is computed from its own inputs only.
__global__ void RoutedScatterKernel(const std::int32_t* __restrict__ ids,
                                    const std::int32_t* __restrict__ pad_bounds,
                                    std::int32_t* __restrict__ cursors,
                                    std::int32_t* __restrict__ rows_token,
                                    std::int32_t* __restrict__ rows_slot,
                                    std::uint32_t slots, std::uint32_t k) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots) {
    return;
  }
  const std::int32_t e = ids[slot];
  if (e < 0) {
    return;
  }
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}

/// Repacks FP4 expert rows into the kPacked plane layout: one thread per
/// (expert, K block, row) copies the 16 code bytes and stores the finished
/// (scale0, scale1) half2 bits the K loop would compute from the scale
/// byte(s), so the packed GEMM is bit-identical to the row-major one.
/// `dst` holds, per expert, the scale plane then the code plane, both with
/// `rows * num_kb` entries indexed ((kb / 2) * rows + row) * 2 + kb % 2.
__global__ void PackRoutedFp4Kernel(const std::uint8_t* __restrict__ src,
                                    std::uint8_t* __restrict__ dst,
                                    std::uint32_t rows, std::uint32_t num_kb,
                                    std::size_t row_bytes, int stride,
                                    int row_group, std::size_t src_expert_rows,
                                    std::size_t row_begin, std::size_t total,
                                    bool fast) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) {
    return;
  }
  const std::size_t per = static_cast<std::size_t>(rows) * num_kb;
  const std::size_t expert = i / per;
  const std::size_t rem = i - (expert * per);
  const std::uint32_t kb =
      static_cast<std::uint32_t>((rem / (2U * rows)) * 2U + (rem & 1U));
  const std::uint32_t row =
      static_cast<std::uint32_t>((rem % (2U * rows)) / 2U);
  const std::size_t r = row_begin + row;
  const std::uint8_t* blk =
      src +
      ((expert * src_expert_rows) +
       static_cast<std::size_t>(r & -static_cast<std::size_t>(row_group))) *
          row_bytes +
      (static_cast<std::size_t>(r & (row_group - 1)) +
       (static_cast<std::size_t>(kb) * row_group)) *
          static_cast<std::size_t>(stride);
  uint4 codes;
  __builtin_memcpy(&codes, blk, 16);
  std::uint32_t scl = 0;
  __builtin_memcpy(&scl, blk + (stride - 4), 4);
  const std::uint32_t s1 = scl >> 24;
  const std::uint32_t s0 = fast ? s1 : ((scl >> 16) & 0xFFU);
  const std::uint32_t sb =
      fp4_f16::Fp4ScaleHalfBits(s0) | (fp4_f16::Fp4ScaleHalfBits(s1) << 16);
  std::uint8_t* plane = dst + (expert * per * 20U);
  reinterpret_cast<std::uint32_t*>(plane)[rem] = sb;
  reinterpret_cast<uint4*>(plane + (per * 4U))[rem] = codes;
}

}  // namespace

void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(EmbedKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     table, type, tokens, res, hidden, streams);
}

void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream) {
  // Every (row, group) pair is one block; the kernel recovers the group
  // from the block index to pick its gamma slice.
  const std::uint32_t group_dim = dim / groups;
  // Hidden (2560) and HC (10240) rows: every load in flight before the sum.
  if (group_dim == 10 * kThreads) {
    hipLaunchKernelGGL(RmsNormCachedKernel<10>, dim3(n_rows * groups),
                       dim3(kThreads), 0, stream, x, gamma, out, group_dim,
                       groups, eps);
    return;
  }
  if (group_dim == 40 * kThreads) {
    hipLaunchKernelGGL(RmsNormCachedKernel<40>, dim3(n_rows * groups),
                       dim3(kThreads), 0, stream, x, gamma, out, group_dim,
                       groups, eps);
    return;
  }
  // The indexer's head rows.
  if (group_dim == 128 && std::size_t{n_rows} * groups >= 256) {
    const std::uint32_t rows = n_rows * groups;
    hipLaunchKernelGGL(RmsNormWaveKernel<4>,
                       dim3((rows + kThreads / 32 - 1) / (kThreads / 32)),
                       dim3(kThreads), 0, stream, x, gamma, out, group_dim,
                       groups, eps, rows);
    return;
  }
  hipLaunchKernelGGL(RmsNormKernel, dim3(n_rows * groups), dim3(kThreads), 0,
                     stream, x, gamma, out, group_dim, groups, eps);
}

std::uint32_t HcInjectParts(std::uint32_t hidden) {
  return Blocks(hidden);
}

std::uint32_t HcInjectPartsVec4(std::uint32_t hidden) {
  return Blocks((hidden + 3) / 4);
}

namespace {
__global__ void QuantizeFp4Q8RowsKernel(const float* x, std::size_t n,
                                        std::int8_t* qs, float* ds) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  // n % 32 == 0: whole 32-lane groups are live or not together.
  if (i < n) {
    QuantizeFp4Q8Lane(x[i], qs, ds, i);
  }
}
}  // namespace

void QuantizeFp4Q8Rows(const float* x, std::size_t n, std::int8_t* qs,
                       float* ds, hipStream_t stream) {
  if (n == 0 || n % 32 != 0) {
    return;
  }
  hipLaunchKernelGGL(
      QuantizeFp4Q8RowsKernel,
      dim3(static_cast<std::uint32_t>((n + kThreads - 1) / kThreads)),
      dim3(kThreads), 0, stream, x, n, qs, ds);
}

/// One launch reads `read` in other work groups than it writes `written`. In
/// shared memory the groups that start late would read the new values: right
/// on an idle GPU, wrong beside another program.
static void RequireApart(const float* read, std::size_t n_read,
                         const float* written, std::size_t n_written) {
  const std::less<const float*> before;
  if (read != nullptr && written != nullptr &&
      before(read, written + n_written) && before(written, read + n_read))
    throw std::logic_error("a kernel would overwrite its own input");
}

bool Hc267Down(const void* down, const void* inject_w, const std::int8_t* q,
               const float* d, float* lo, float* inject, unsigned rows,
               unsigned hidden, hipStream_t stream) {
  if (!down || !q || !d || !lo || (inject_w && !inject) || !rows || rows > 8 ||
      (hidden != 2048 && hidden != 2560))
    return false;
  const unsigned rank = hidden / 8;
  hipLaunchKernelGGL(Down267, dim3(rank + (inject_w ? 4 : 0), rows), dim3(32),
                     0, stream, static_cast<const std::uint8_t*>(down),
                     static_cast<const std::uint8_t*>(inject_w), q, d, lo,
                     inject, rank);
  return true;
}

bool Hc267Up(const void* up, const std::int8_t* q, const float* d,
             const float* xn, const float* inject_w, float* mixed,
             float* inject, void* mixed_q8, std::int8_t* mixed_fp4_q,
             float* mixed_fp4_d, unsigned rows, unsigned hidden,
             hipStream_t stream) {
  if (!up || !xn || !q || !d || !mixed || (inject_w && !inject) ||
      (!!mixed_fp4_q != !!mixed_fp4_d) || !rows || rows > 8 ||
      (hidden != 2048 && hidden != 2560))
    return false;
  const auto launch = [&]<unsigned H>() {
    const unsigned tiles = H / 32 + (inject_w ? H / kThreads : 0);
    hipLaunchKernelGGL(Up267<H>, dim3(rows, tiles), dim3(kThreads), 0, stream,
                       static_cast<const std::uint8_t*>(up), q, d, xn, inject_w,
                       mixed, inject, mixed_q8, mixed_fp4_q, mixed_fp4_d);
  };
  if (hidden == 2048)
    launch.template operator()<2048>();
  else
    launch.template operator()<2560>();
  return true;
}

void HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8, std::int8_t* mixed_fp4_q,
                   float* mixed_fp4_d) {
  const std::size_t rows = std::size_t{n_tokens} * streams;
  RequireApart(xn, rows * hidden, mixed, std::size_t{n_tokens} * hidden);
  if (inject_w != nullptr)
    RequireApart(xn, rows * hidden, inject, rows * HcInjectParts(hidden));
  if (hidden % 32 != 0) {
    mixed_q8 = nullptr;
    mixed_fp4_q = nullptr;
    mixed_fp4_d = nullptr;
  }
  if (streams == 4) {
    hipLaunchKernelGGL(HcMixEpilogueKernel<4>, dim3(n_tokens, Blocks(hidden)),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       inject, hidden, streams, mixed_q8, mixed_fp4_q,
                       mixed_fp4_d);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueKernel<0>, dim3(n_tokens, Blocks(hidden)),
                     dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                     inject, hidden, streams, mixed_q8, mixed_fp4_q,
                     mixed_fp4_d);
}

void HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream) {
  if (streams != 4 || hidden % 4 != 0) {
    HcMixEpilogue(xn, gate, inject_w, mixed, inject, n_tokens, hidden, streams,
                  stream);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<float>,
                     dim3(n_tokens, HcInjectPartsVec4(hidden)), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
}

void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream, std::size_t xn_pitch) {
  if (hidden % 32 == 0) {
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<>),
                       dim3(HcInjectPartsVec4(hidden), n_tokens),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       mixed_half, mixed_q8, inject, hidden,
                       xn_pitch != 0 ? xn_pitch : std::size_t{4} * hidden);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<__half>,
                     dim3(n_tokens, HcInjectPartsVec4(hidden)), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
  if (mixed_half != nullptr) {
    NarrowActivations(mixed, mixed_half, false,
                      static_cast<std::size_t>(n_tokens) * hidden, stream);
  }
  if (mixed_q8 != nullptr) {
    QuantizeQ8Tiled(mixed, mixed_q8, n_tokens, hidden, stream);
  }
}

void HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode) {
  const std::size_t rows = std::size_t{n_tokens} * streams;
  RequireApart(inject, rows * inject_parts, res, rows * hidden);
  if (gamma != nullptr) {
    RequireApart(inject, rows * inject_parts, xn, rows * hidden);
    RequireApart(block_out, std::size_t{n_tokens} * hidden, xn, rows * hidden);
  }
  // One block per token wants a batch: a decode step keeps the
  // one-block-per-stream kernel's parallelism.
  if (!decode && n_tokens >= 16 && streams == 4 && hidden % 128 == 0 &&
      hidden <= 2560) {
    hipLaunchKernelGGL(HcCombineVec4Kernel<float>, dim3(n_tokens),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, eps, nullptr);
    return;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     nullptr);
}

bool TryNorm60(float* res, const float* block, const float* inject,
               const float* gamma, float* xn, void* q8, float eps,
               const float* shared_out, const float* gate, bool moe, unsigned n,
               hipStream_t stream);

static bool Norm34Enabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("SUPERROC_FN_NORM34");
    return e && e[0] == '1' && !e[1];
  }();
  return enabled;
}

bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream) {
  if (gamma == nullptr || hidden % 32 != 0) {
    return false;
  }
  if (Norm34Enabled() && n_tokens >= 1 && n_tokens <= 8 && hidden == 2560 &&
      streams == 4 && inject_parts == 10 && gamma && xn_q8) {
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_FN_NORM34 base 2560x4\n");
      return true;
    }();
    (void)logged;
    if (TryNorm60(res, block_out, inject, gamma, xn, xn_q8, eps, nullptr,
                  nullptr, false, n_tokens, stream))
      return true;
    hipLaunchKernelGGL(Norm34Kernel<false>, dim3(n_tokens, 4), dim3(256), 0,
                       stream, res, block_out, inject, gamma, xn, xn_q8, eps,
                       nullptr, nullptr);
    return true;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     xn_q8);
  return true;
}

void HcCombineMoeQ8_1(float* res, const float* down_e, const float* shared_out,
                      const float* moe_gate, std::uint32_t gate_stride,
                      const float* inject, std::uint32_t inject_parts,
                      const float* gamma, float* xn, void* xn_q8,
                      std::uint32_t n_tokens, std::uint32_t hidden,
                      std::uint32_t streams, float eps, hipStream_t stream) {
  if (Norm34Enabled() && n_tokens >= 1 && n_tokens <= 8 && hidden == 2560 &&
      streams == 4 && inject_parts == 10 && gamma && xn_q8 &&
      gate_stride == 513) {
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_FN_NORM34 moe 2560x4\n");
      return true;
    }();
    (void)logged;
    if (TryNorm60(res, down_e, inject, gamma, xn, xn_q8, eps, shared_out,
                  moe_gate, true, n_tokens, stream))
      return;
    hipLaunchKernelGGL(Norm34Kernel<true>, dim3(n_tokens, 4), dim3(256), 0,
                       stream, res, down_e, inject, gamma, xn, xn_q8, eps,
                       shared_out, moe_gate);
    return;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, down_e, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     xn_q8, shared_out, moe_gate, gate_stride);
}

void HcCombineMoe8Q8_1(float* res, const float* down_e, const float* weights,
                       const float* shared_out, const float* moe_gate,
                       std::uint32_t gate_stride, const float* inject,
                       std::uint32_t inject_parts, const float* gamma,
                       float* xn, void* xn_q8, std::uint32_t n_tokens,
                       std::uint32_t hidden, std::uint32_t streams, float eps,
                       hipStream_t stream) {
  hipLaunchKernelGGL(HcCombineMoe8Kernel, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, down_e, weights,
                     shared_out, moe_gate, gate_stride, inject, inject_parts,
                     gamma, xn, xn_q8, hidden, streams, eps);
}

bool HcCombineMoeF16(float* res, const __half* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     std::uint32_t gate_stride, std::uint32_t used,
                     const float* inject, std::uint32_t inject_parts,
                     const float* gamma, __half* xn, void* xn_q8,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     const float* prior_out, const float* prior_w,
                     float* inject_out, const float* inject_w, bool striped,
                     std::size_t xn_pitch) {
  if (xn_pitch == 0)
    xn_pitch = std::size_t{streams} * hidden;
  if (xn_pitch < std::size_t{streams} * hidden || xn_pitch % 4 != 0)
    return false;
  // A rejected layout launches nothing. The executor then restores plain
  // slot order for the generic path, including the last unnormalized layer.
  if (striped && (hidden != 2048 || used != 8 || inject_w == nullptr))
    return false;
  if (streams != 4 || hidden % 128 != 0 || hidden > 3 * 4 * kThreads ||
      (gamma != nullptr && xn_q8 == nullptr) ||
      (inject_w != nullptr && (gamma == nullptr || prior_out == nullptr))) {
    return false;
  }
  static const bool early_expert = [] {
    const char* e = std::getenv("SUPERROC_FN_PF_EARLY_EXPERT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  const bool early =
      early_expert && inject_w != nullptr && n_tokens >= 128 &&
      ((used == 7 && hidden == 2560) || (used == 8 && hidden == 2048));
  static const bool load_res = [] {
    const char* v = std::getenv("SUPERROC_Q4_LOAD_RES");
    return v && v[0] == '1' && !v[1];
  }();
  const bool hoist = load_res && !early && inject_w != nullptr && used == 8 &&
                     hidden == 2048 && n_tokens >= 128;
  if (hoist) {
    static const bool logged = [] {
      std::fprintf(stderr, "Q4_LOAD_RES hidden=2048 slots=8\n");
      return true;
    }();
    (void)logged;
  }
  if (striped) {
    static const bool once = [] {
      std::fprintf(stderr, "Q4_STRIPE combine width=128\n");
      return true;
    }();
    (void)once;
  }
  const auto combine =
      striped ? HcCombineMoeF16Kernel<true, true, true, true, 0, false, true>
      : hoist ? HcCombineMoeF16Kernel<true, true, true, true, 0, true>
      : early && used == 7 ? HcCombineMoeF16Kernel<true, true, true, false, 7>
      : early              ? HcCombineMoeF16Kernel<true, true, true, false, 8>
      : inject_w != nullptr && used == 8
          ? HcCombineMoeF16Kernel<true, true, true, true>
      : inject_w != nullptr  ? HcCombineMoeF16Kernel<true, true, true>
      : prior_out != nullptr ? (gamma ? HcCombineMoeF16Kernel<true, true>
                                      : HcCombineMoeF16Kernel<false, true>)
                             : (gamma ? HcCombineMoeF16Kernel<true>
                                      : HcCombineMoeF16Kernel<false>);
  hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream, res,
                     expert_out, weights, shared_out, gate, gate_stride, used,
                     inject, inject_parts, gamma, xn, xn_q8, hidden, eps,
                     prior_out, prior_w, inject_w, inject_out, xn_pitch);
  if (early) {
    static const bool logged = [hidden, used, n_tokens] {
      std::fprintf(
          stderr, "SUPERROC_FN_PF_EARLY_EXPERT 1 (hidden=%u used=%u rows=%u)\n",
          hidden, used, n_tokens);
      return true;
    }();
    (void)logged;
  }
  return true;
}

__global__ void DFlashMixedRowsKernel(const float* mixed, float* out,
                                      std::uint32_t hidden,
                                      std::uint32_t taps) {
  const std::size_t row = blockIdx.x;
  mixed += row * hidden;
  out += row * taps * hidden;
  for (std::uint32_t i = threadIdx.x * 4; i < hidden; i += kThreads * 4)
    StoreRes4(out + i, LoadRes4(mixed + i));
}

void DFlashMixedRows(const float* mixed, float* out, std::uint32_t rows,
                     std::uint32_t hidden, std::uint32_t taps,
                     hipStream_t stream) {
  hipLaunchKernelGGL(DFlashMixedRowsKernel, dim3(rows), dim3(kThreads), 0,
                     stream, mixed, out, hidden, taps);
}

// Read the live representation directly. Capturing never settles or changes
// the residual, its grouped norm, or the next layer's staged projections.
template<typename ResT>
__global__ void DFlashStreamMeanKernel(const ResT* res, float* out,
                                       std::uint32_t hidden,
                                       std::uint32_t taps) {
  const std::size_t row = blockIdx.x;
  res += row * 4 * hidden;
  out += row * taps * hidden;
  for (std::uint32_t i = threadIdx.x * 4; i < hidden; i += kThreads * 4) {
    const auto a = LoadRes4(res + i);
    const auto b = LoadRes4(res + hidden + i);
    const auto c = LoadRes4(res + 2 * hidden + i);
    const auto d = LoadRes4(res + 3 * hidden + i);
    StoreRes4(out + i, float4{(a.x + b.x + c.x + d.x) * 0.25F,
                              (a.y + b.y + c.y + d.y) * 0.25F,
                              (a.z + b.z + c.z + d.z) * 0.25F,
                              (a.w + b.w + c.w + d.w) * 0.25F});
  }
}

void DFlashStreamMean(const float* res, const void* res16, float* out,
                      std::uint32_t rows, std::uint32_t hidden,
                      std::uint32_t taps, hipStream_t stream) {
  if (res16 != nullptr) {
    hipLaunchKernelGGL(DFlashStreamMeanKernel<Bf16Bits>, dim3(rows),
                       dim3(kThreads), 0, stream,
                       static_cast<const Bf16Bits*>(res16), out, hidden, taps);
  } else {
    hipLaunchKernelGGL(DFlashStreamMeanKernel<float>, dim3(rows),
                       dim3(kThreads), 0, stream, res, out, hidden, taps);
  }
}

/// res[t][s][i] += block_out[t][i] * w[t][s], the update a deferring
/// HcCombineVec4Kernel left out, in the same expression.
__global__ void HcApplyDeferredKernel(float* res, const float* block_out,
                                      const float* w, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t e = threadIdx.x * 4; e < hc_dim; e += kThreads * 4) {
    const std::uint32_t s = e / hidden;
    const std::uint32_t i = e - (s * hidden);
    const float ws = w[static_cast<std::size_t>(t) * kStreams + s];
    const float4 r = *reinterpret_cast<const float4*>(dst + e);
    const float4 b = *reinterpret_cast<const float4*>(src + i);
    *reinterpret_cast<float4*>(dst + e) =
        float4{__fmaf_rn(b.x, ws, r.x), __fmaf_rn(b.y, ws, r.y),
               __fmaf_rn(b.z, ws, r.z), __fmaf_rn(b.w, ws, r.w)};
  }
}

void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream) {
  hipLaunchKernelGGL(HcApplyDeferredKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, res, block_out, w, hidden);
}

/// HcApplyDeferredKernel over a residual stored as ResT (BF16 bits).
template<typename ResT>
__global__ void HcApplyDeferredResKernel(ResT* res, const float* block_out,
                                         const float* w, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t e = threadIdx.x * 4; e < hc_dim; e += kThreads * 4) {
    const std::uint32_t s = e / hidden;
    const std::uint32_t i = e - (s * hidden);
    const float ws = w[static_cast<std::size_t>(t) * kStreams + s];
    const float4 r = LoadRes4(dst + e);
    const float4 b = *reinterpret_cast<const float4*>(src + i);
    StoreRes4(dst + e,
              float4{__fmaf_rn(b.x, ws, r.x), __fmaf_rn(b.y, ws, r.y),
                     __fmaf_rn(b.z, ws, r.z), __fmaf_rn(b.w, ws, r.w)});
  }
}

void NarrowResidual(const float* src, void* dst, std::size_t count,
                    hipStream_t stream) {
  hipLaunchKernelGGL((ResidualCastKernel<Bf16Bits, true>),
                     dim3(std::max<std::size_t>(
                         1, std::min<std::size_t>(Blocks(count / 4), 4096))),
                     dim3(kThreads), 0, stream, src, dst, count);
}

void WidenResidual(const void* src, float* dst, std::size_t count,
                   hipStream_t stream) {
  hipLaunchKernelGGL((ResidualCastKernel<Bf16Bits, false>),
                     dim3(std::max<std::size_t>(
                         1, std::min<std::size_t>(Blocks(count / 4), 4096))),
                     dim3(kThreads), 0, stream, src, dst, count);
}

void WidenHalfRows(const __half* src, float* dst, std::size_t count,
                   hipStream_t stream) {
  hipLaunchKernelGGL((ResidualCastKernel<__half, false>),
                     dim3(std::max<std::size_t>(
                         1, std::min<std::size_t>(Blocks(count / 4), 4096))),
                     dim3(kThreads), 0, stream, src, dst, count);
}

void HcApplyDeferredRes(void* res, const float* block_out, const float* w,
                        std::uint32_t n_tokens, std::uint32_t hidden,
                        hipStream_t stream) {
  hipLaunchKernelGGL(HcApplyDeferredResKernel<Bf16Bits>, dim3(n_tokens),
                     dim3(kThreads), 0, stream, static_cast<Bf16Bits*>(res),
                     block_out, w, hidden);
}

bool HcCombineF16Res(void* res, const float* block_out, const float* inject,
                     std::uint32_t inject_parts, const float* gamma, __half* xn,
                     void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     float* defer_w, float* inject_out, const float* inject_w,
                     float* inv_rms, bool half_rows) {
  if (streams != 4 || hidden % 128 != 0 || hidden > 2560) {
    return false;
  }
  auto* const r = static_cast<Bf16Bits*>(res);
  // Two partials per logit, as HcInjectPart leaves them at this width.
  if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr &&
      xn_q8 != nullptr && hidden == 2048 && inject_parts == 2) {
    hipLaunchKernelGGL((half_rows ? HcCombineBf16Kernel<false, true>
                                  : HcCombineBf16Kernel<false, false>),
                       dim3(n_tokens), dim3(kThreads), 0, stream, r, nullptr,
                       nullptr, nullptr, nullptr, 0, block_out, defer_w, inject,
                       gamma, xn, xn_q8, eps, inject_w, inject_out, inv_rms);
    return true;
  }
  if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr &&
      xn_q8 != nullptr && hidden == 2560 && inject_parts == 3) {
    hipLaunchKernelGGL((half_rows ? HcCombineBf16Kernel<false, true, 2560>
                                  : HcCombineBf16Kernel<false, false, 2560>),
                       dim3(n_tokens), dim3(kThreads), 0, stream, r, nullptr,
                       nullptr, nullptr, nullptr, 0, block_out, defer_w, inject,
                       gamma, xn, xn_q8, eps, inject_w, inject_out, inv_rms);
    return true;
  }
  if (inv_rms != nullptr || half_rows)
    return false;
  if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr) {
    hipLaunchKernelGGL((HcCombineVec4ResKernel<Bf16Bits, true, true>),
                       dim3(n_tokens), dim3(kThreads), 0, stream, r, block_out,
                       inject, inject_parts, gamma, xn, xn_q8, hidden, eps,
                       defer_w, inject_w, inject_out);
    return true;
  }
  const auto combine = defer_w != nullptr
                           ? HcCombineVec4ResKernel<Bf16Bits, true, false>
                           : HcCombineVec4ResKernel<Bf16Bits, false, false>;
  hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream, r,
                     block_out, inject, inject_parts, gamma, xn, xn_q8, hidden,
                     eps, defer_w, nullptr, nullptr);
  return true;
}

bool HcCombineMoeF16Res(void* res, const __half* expert_out,
                        const float* weights, const float* shared_out,
                        const float* gate, std::uint32_t gate_stride,
                        std::uint32_t used, const float* inject,
                        std::uint32_t inject_parts, const float* gamma,
                        __half* xn, void* xn_q8, std::uint32_t n_tokens,
                        std::uint32_t hidden, std::uint32_t streams, float eps,
                        hipStream_t stream, const float* prior_out,
                        const float* prior_w, float* inject_out,
                        const float* inject_w, float* inv_rms, bool half_rows) {
  if (streams != 4 || hidden % 128 != 0 || hidden > 3 * 4 * kThreads ||
      (gamma != nullptr && xn_q8 == nullptr) ||
      (inject_w != nullptr && (gamma == nullptr || prior_out == nullptr))) {
    return false;
  }
  if (inject_w != nullptr && hidden == 2048 && used == 8 && inject_parts == 2) {
    hipLaunchKernelGGL((half_rows ? HcCombineBf16Kernel<true, true>
                                  : HcCombineBf16Kernel<true, false>),
                       dim3(n_tokens), dim3(kThreads), 0, stream,
                       static_cast<Bf16Bits*>(res), expert_out, weights,
                       shared_out, gate, gate_stride, prior_out,
                       const_cast<float*>(prior_w), inject, gamma, xn, xn_q8,
                       eps, inject_w, inject_out, inv_rms);
    return true;
  }
  if (inject_w != nullptr && hidden == 2560 && inject_parts == 3 &&
      (used == 7 || used == 8 || used == 10)) {
    const auto pick = [used]<bool kHalf>() {
      return used == 7   ? HcCombineBf16Kernel<true, kHalf, 2560, 7>
             : used == 8 ? HcCombineBf16Kernel<true, kHalf, 2560, 8>
                         : HcCombineBf16Kernel<true, kHalf, 2560, 10>;
    };
    const auto combine = half_rows ? pick.template operator()<true>()
                                   : pick.template operator()<false>();
    hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream,
                       static_cast<Bf16Bits*>(res), expert_out, weights,
                       shared_out, gate, gate_stride, prior_out,
                       const_cast<float*>(prior_w), inject, gamma, xn, xn_q8,
                       eps, inject_w, inject_out, inv_rms);
    return true;
  }
  if (inv_rms != nullptr || half_rows)
    return false;
  const auto combine =
      inject_w != nullptr ? HcCombineMoeF16ResKernel<Bf16Bits, true, true, true>
      : prior_out != nullptr
          ? (gamma ? HcCombineMoeF16ResKernel<Bf16Bits, true, true, false>
                   : HcCombineMoeF16ResKernel<Bf16Bits, false, true, false>)
          : (gamma ? HcCombineMoeF16ResKernel<Bf16Bits, true, false, false>
                   : HcCombineMoeF16ResKernel<Bf16Bits, false, false, false>);
  hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream,
                     static_cast<Bf16Bits*>(res), expert_out, weights,
                     shared_out, gate, gate_stride, used, inject, inject_parts,
                     gamma, xn, xn_q8, hidden, eps, prior_out, prior_w,
                     inject_w, inject_out);
  return true;
}

/// SUPERROC_FN_PF_COMBINE_2560 (default on): the prompt pass of the 2560-wide
/// profile runs its deferring combine as HcCombineVec2560Kernel. Same bytes.
static bool Combine2560On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FN_PF_COMBINE_2560");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

bool HcCombineVec2560(const float* res, const float* block_out,
                      const float* inject, std::uint32_t inject_parts,
                      const float* gamma, __half* xn, void* xn_q8,
                      std::uint32_t n_tokens, std::uint32_t hidden, float eps,
                      hipStream_t stream, float* defer_w, float* inject_out,
                      const float* inject_w, std::size_t xn_pitch) {
  if (xn_pitch == 0)
    xn_pitch = std::size_t{4} * hidden;
  if (hidden != 2560 || inject_parts != 3 || gamma == nullptr ||
      defer_w == nullptr || inject_w == nullptr || xn_q8 == nullptr ||
      reinterpret_cast<std::uintptr_t>(xn) % 8 != 0 ||
      xn_pitch < std::size_t{4} * hidden || xn_pitch % 4 != 0) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineVec2560Kernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, res, block_out, defer_w, inject, gamma, xn, xn_q8,
                     hidden, eps, inject_w, inject_out, xn_pitch);
  return true;
}

bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w, float* inject_out, const float* inject_w,
                  std::size_t xn_pitch) {
  if (streams == 4 && Combine2560On() &&
      HcCombineVec2560(res, block_out, inject, inject_parts, gamma, xn, xn_q8,
                       n_tokens, hidden, eps, stream, defer_w, inject_out,
                       inject_w, xn_pitch)) {
    return true;
  }
  // F16 prefill keeps the same reduction even for a one-token tail.
  if (streams == 4 && hidden % 128 == 0 && hidden <= 2560) {
    if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr) {
      // The inject partials may replace the logits this combine reads;
      // every thread reads them before its first barrier.
      hipLaunchKernelGGL((HcCombineVec4Kernel<__half, true, true>),
                         dim3(n_tokens), dim3(kThreads), 0, stream, res,
                         block_out, inject, inject_parts, gamma, xn, xn_q8,
                         hidden, eps, defer_w, inject_w, inject_out, xn_pitch);
      return true;
    }
    const auto combine = defer_w != nullptr ? HcCombineVec4Kernel<__half, true>
                                            : HcCombineVec4Kernel<__half>;
    hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream, res,
                       block_out, inject, inject_parts, gamma, xn, xn_q8,
                       hidden, eps, defer_w, nullptr, nullptr, xn_pitch);
    return defer_w != nullptr;
  }
  hipLaunchKernelGGL(HcCombineKernel<__half>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, xn_q8, hidden, streams, eps,
                     nullptr);
  return false;
}

void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SiluScaleKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count);
}

bool HcBf16DownGemv(const void* w, const float* xn, float* lo,
                    std::uint32_t tokens, std::uint32_t rows, std::uint32_t k,
                    hipStream_t stream) {
  if (w == nullptr || xn == nullptr || lo == nullptr || tokens == 0 ||
      tokens > 8 || rows == 0 || k == 0 || k % 8192 != 0 ||
      ((reinterpret_cast<std::uintptr_t>(w) |
        reinterpret_cast<std::uintptr_t>(xn)) %
       16) != 0) {
    return false;
  }
  const auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3(rows), dim3(128), 0, stream,
                       static_cast<const std::uint16_t*>(w), xn, lo, rows, k);
  };
  switch (tokens) {
    case 1:
      launch(HcBf16DownKernel<1>);
      break;
    case 2:
      launch(HcBf16DownKernel<2>);
      break;
    case 3:
      launch(HcBf16DownKernel<3>);
      break;
    case 4:
      launch(HcBf16DownKernel<4>);
      break;
    case 5:
      launch(HcBf16DownKernel<5>);
      break;
    case 6:
      launch(HcBf16DownKernel<6>);
      break;
    case 7:
      launch(HcBf16DownKernel<7>);
      break;
    default:
      launch(HcBf16DownKernel<8>);
      break;
  }
  return true;
}

bool HcBf16UpSiluGemv(const void* w, const float* lo, float scale, float* gate,
                      std::uint32_t tokens, std::uint32_t rows,
                      std::uint32_t rank, hipStream_t stream) {
  if (w == nullptr || lo == nullptr || gate == nullptr || tokens == 0 ||
      tokens > 8 || rows == 0 || rank != 256 ||
      ((reinterpret_cast<std::uintptr_t>(w) |
        reinterpret_cast<std::uintptr_t>(lo)) %
       16) != 0) {
    return false;
  }
  const auto launch = [&](auto kernel, std::uint32_t per_wave) {
    hipLaunchKernelGGL(
        kernel, dim3((rows + 4 * per_wave - 1) / (4 * per_wave)), dim3(128), 0,
        stream, static_cast<const std::uint16_t*>(w), lo, scale, gate, rows);
  };
  switch (tokens) {
    case 1:
      launch(HcBf16UpSiluKernel<1, 8>, 8);
      break;
    case 2:
      launch(HcBf16UpSiluKernel<2, 8>, 8);
      break;
    case 3:
      launch(HcBf16UpSiluKernel<3, 4>, 4);
      break;
    case 4:
      launch(HcBf16UpSiluKernel<4, 4>, 4);
      break;
    case 5:
      launch(HcBf16UpSiluKernel<5, 2>, 2);
      break;
    case 6:
      launch(HcBf16UpSiluKernel<6, 2>, 2);
      break;
    case 7:
      launch(HcBf16UpSiluKernel<7, 2>, 2);
      break;
    default:
      launch(HcBf16UpSiluKernel<8, 2>, 2);
      break;
  }
  return true;
}

bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream) {
  if (k == 0 || k % 32 != 0 || k_padded < k || k_padded % 32 != 0) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(rows) * k;
  hipLaunchKernelGGL(SiluScaleQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count, k, k_padded, x_q8);
  return true;
}

void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  hipLaunchKernelGGL(SwigluKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, gate, up, count);
}

bool SwigluFp4Q8(float* gate, const float* up, std::size_t count,
                 std::int8_t* qs, float* ds, hipStream_t stream) {
  if (count == 0 || count % 32 != 0 || qs == nullptr || ds == nullptr) {
    return false;
  }
  hipLaunchKernelGGL(SwigluFp4Q8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, gate, up, count, qs, ds);
  return true;
}

void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfKernel, dim3(Blocks((count + 3) / 4)),
                     dim3(kThreads), 0, stream, gate, up, out, count);
}

bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream) {
  if (k % 32 != 0) {
    return false;
  }
  const std::size_t chunks = n_rows * (k / 4);
  hipLaunchKernelGGL(SwigluQ8Kernel, dim3(Blocks(chunks)), dim3(kThreads), 0,
                     stream, gate, up, out_q8, n_rows, k);
  return true;
}

void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(SigmoidMulKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count);
}

bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream) {
  if (count == 0 || count % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(SigmoidMulQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count, x_q8);
  return true;
}

void NarrowRows(const float* x, void* out, bool bf16, std::uint32_t rows,
                std::uint32_t cols, std::uint32_t pitch, hipStream_t stream) {
  const dim3 grid(Blocks(cols / 4), rows);
  auto* half = static_cast<std::uint16_t*>(out);
  if (bf16)
    hipLaunchKernelGGL(NarrowRowsKernel<true>, grid, dim3(kThreads), 0, stream,
                       x, half, rows, cols, pitch);
  else
    hipLaunchKernelGGL(NarrowRowsKernel<false>, grid, dim3(kThreads), 0, stream,
                       x, half, rows, cols, pitch);
}

void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream) {
  if (bf16) {
    hipLaunchKernelGGL(NarrowKernel<hip_bfloat16>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x,
                       static_cast<hip_bfloat16*>(out), count);
  } else {
    hipLaunchKernelGGL(NarrowKernel<__half>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x, static_cast<__half*>(out),
                       count);
  }
}

std::size_t Q8TiledBytes(std::size_t batch, std::size_t k) {
  // The GEMM stages whole 128-token macro tiles, so the buffer is sized to
  // the batch rounded up to one (the padding tiles are never read as
  // results, only staged).
  constexpr std::size_t kMacroTokens = 128;
  const std::size_t padded =
      (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
  return (padded / kQ8ActTileTokens) * (k / 32) * kQ8ActTileBytes;
}

void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream) {
  const std::size_t blocks = batch * (k / 32);
  if (batch * k >= 4096) {
    const std::size_t per_block = kThreads / 8;
    hipLaunchKernelGGL(QuantizeQ8TiledVec4Kernel,
                       dim3((blocks + per_block - 1) / per_block),
                       dim3(kThreads), 0, stream, x, out, batch, k);
    return;
  }
  const std::size_t waves = kThreads / 32;
  hipLaunchKernelGGL(QuantizeQ8TiledKernel, dim3((blocks + waves - 1) / waves),
                     dim3(kThreads), 0, stream, x, out, batch, k);
}

/// Tokens [first, batch) of a W8A8 GEMM with W8A8BlockedWmmaGEMMKernel's
/// arithmetic, one wave per output: lanes form the exact integer dot and
/// dx * c of every 32-wide K block, then the K blocks' FMAs run in order
/// through lane reads. A few tokens past the last full 128-token tile
/// otherwise cost the tiled kernel a second wave of blocks.
template<bool kHcDown>
__launch_bounds__(256) __global__ void W8A8TailKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t first, std::size_t m, std::size_t k) {
  constexpr int kMaxSteps = kW8A8TailMaxK / 32 / 32;
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * 8) + (threadIdx.x >> 5u);
  const std::size_t tok = first + blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  if (row >= m) {
    return;
  }
  const int num_kb = static_cast<int>(k / 32);
  const auto* w_row = static_cast<const Q8_0Block*>(w) + (row * num_kb);
  const std::size_t tl = tok % kQ8ActTileTokens;
  float t[kMaxSteps];
  float dw[kMaxSteps];
#pragma unroll
  for (int s = 0; s < kMaxSteps; ++s) {
    const int kb = (s * 32) + lane;
    t[s] = 0.0F;
    dw[s] = 0.0F;
    if (kb < num_kb) {
      const Q8_0Block& blk = w_row[kb];
      int qs[8];
      __builtin_memcpy(qs, blk.qs, sizeof(qs));
      const auto* tile =
          static_cast<const std::int8_t*>(x_blocks) +
          ((((tok / kQ8ActTileTokens) * num_kb) + kb) * kQ8ActTileBytes);
      const auto lo = *reinterpret_cast<const int4*>(tile + (tl * 16));
      const auto hi = *reinterpret_cast<const int4*>(tile + 256 + (tl * 16));
      const int xs[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      int c = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        c = __builtin_amdgcn_sudot4(true, qs[q], true, xs[q], c, false);
      }
      const float dx = *reinterpret_cast<const float*>(
          tile + kQ8ActScaleOffset + (tl * sizeof(float)));
      t[s] = __fmul_rn(dx, static_cast<float>(c));
      dw[s] = __half2float(blk.d);
    }
  }
  float acc = Materialize(0.0F);
#pragma unroll
  for (int s = 0; s < kMaxSteps; ++s) {
#pragma unroll
    for (int l = 0; l < 32; ++l) {
      if ((s * 32) + l < num_kb) {
        const float ts = __builtin_bit_cast(
            float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, t[s]), l));
        const float ws = __builtin_bit_cast(
            float,
            __builtin_amdgcn_readlane(__builtin_bit_cast(int, dw[s]), l));
        acc = __fmaf_rn(ts, ws, acc);
      }
    }
  }
  if (lane == 0) {
    if constexpr (kHcDown) {
      y[(tok * m) + row] = __float2half_rn(HcScaledSilu(acc));
    } else {
      y[(tok * m) + row] = acc;
    }
  }
}

/// Splits a 128-token-tiled W8A8 launch: the tail past the last full tile
/// goes to W8A8TailKernel when it is short. Returns the tiled token count.
std::size_t W8A8TailSplit(std::size_t batch, std::size_t k) {
  const std::size_t tail = batch % 128;
  return batch > 128 && tail != 0 && tail <= kW8A8TailMaxTokens &&
                 k <= kW8A8TailMaxK
             ? batch - tail
             : batch;
}

template<bool kHcDown>
void LaunchW8A8Tail(const void* w, const void* x_tiled,
                    std::conditional_t<kHcDown, __half, float>* out,
                    std::size_t first, std::size_t batch, std::size_t m,
                    std::size_t k, hipStream_t stream) {
  if (first < batch) {
    hipLaunchKernelGGL(W8A8TailKernel<kHcDown>,
                       dim3(static_cast<unsigned>((m + 7) / 8),
                            static_cast<unsigned>(batch - first)),
                       dim3(kThreads), 0, stream, w, x_tiled, out, first, m, k);
  }
}

bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, hipStream_t stream,
                   std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t order) {
  // Written and tested for 320 rows over K = 10240 and 256 rows over K = 8192.
  const bool known =
      (rows == 320 && cols == 10240) || (rows == 256 && cols == 8192);
  if (n_tokens < 96 || w == nullptr || x_tiled == nullptr || out == nullptr ||
      !known)
    return false;
  const std::size_t tiled = W8A8TailSplit(n_tokens, cols);
  // Pairs of token tiles walk the row tiles by default (GridTile; 3.95 ->
  // 3.82 ms against the row-group order at 16,384 rows and 320 x 10240).
  if (order == kTokGroupDefault)
    order = 2;
  hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true>),
                     dim3((tiled + 127) / 128, rows / 64), dim3(kThreads), 0,
                     stream, w, x_tiled, out, tiled, rows, cols, order);
  LaunchW8A8Tail<true>(w, x_tiled, out, tiled, n_tokens, rows, cols, stream);
  return true;
}

// Batches from here on take the fused and row-grouped F16 shapes. Only the
// launch order and the fusion change, so the text does not.
constexpr std::size_t kF16WideRows = 128;

// Baseline for the short-row byte test.
void W8A8ShortReference(const void* w, const void* x, float* y, std::size_t n,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  const dim3 grid((n + 63) / 64, (m + 127) / 128);
  hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128, 64, 4, 4, 2>), grid,
                     dim3(kThreads), 0, stream, w, x, y, n, m, k);
}

bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream,
              std::uint32_t order) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  if (batch >= 2 && batch <= 64 && m <= 512) {
    static const bool small = [] {
      const char* e = std::getenv("SUPERROC_FN_W8A8_SMALL");
      return !e || std::strcmp(e, "0") != 0;
    }();
    if (small) {
      const dim3 grid((batch + 15) / 16, (m + 31) / 32);
      hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<32, 16, 4, 1, 1>), grid,
                         dim3(32), 0, stream, w, x_tiled, out, batch, m, k);
      return true;
    }
  }
  // Qwen's wave64 matrix kernel with four row groups improves the model's
  // large output projections while preserving every K32 accumulator update.
  if (batch >= kF16WideRows && m == 2560 && k == 6144) {
    W8A8GemmWave64(w, x_tiled, out, batch, m, k, stream);
    return true;
  }
  if (m > 512 && batch <= 64 &&
      TryPackedShortRows(w, x_tiled, out, batch, m, k, false, stream))
    return true;
  // A 128-token macro tile is the throughput configuration; short chunks
  // would leave most of it idle and take the 64-token variant. A narrow
  // projection (the 320-row mixer down over K = 10240) gets 64-row tiles so
  // it still fills the device.
  constexpr int kBM = 128;
  const std::uint32_t tg = order == kTokGroupDefault ? 1u : order;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const std::size_t tiled = W8A8TailSplit(batch, k);
    const dim3 grid(static_cast<unsigned int>((tiled + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kNarrowBM, kBN, 4, 2, 4>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, tiled,
                       m, k, tg);
    LaunchW8A8Tail<false>(w, x_tiled, out, tiled, batch, m, k, stream);
  } else if (batch >= 96) {
    constexpr int kBN = 128;
    const std::size_t tiled = W8A8TailSplit(batch, k);
    const dim3 grid(static_cast<unsigned int>((tiled + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, tiled, m, k,
                       tg);
    LaunchW8A8Tail<false>(w, x_tiled, out, tiled, batch, m, k, stream);
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  }
  return true;
}

bool W8A8SwigluHalfGemm(const void* w_gate, const void* w_up,
                        const void* x_tiled, __half* out, std::size_t batch,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        std::uint32_t order) {
  if (m == 0 || k == 0 || batch < 96 || k % 32 != 0 || m % 64 != 0) {
    return false;
  }
  // 64 rows of each tensor per block, four K blocks per stage: 0.54 ms
  // against 0.72 ms for the separate launches at 512 x 2048 and 4,096
  // tokens.
  constexpr int kBM = 128;
  const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                  static_cast<unsigned int>(m / (kBM / 2)));
  hipLaunchKernelGGL((W8A8SwigluWmmaGEMMKernel<kBM, 128, 4, 2, 4>), grid,
                     dim3(kThreads), 0, stream, w_gate, w_up, x_tiled, out,
                     batch, m, k, order == kTokGroupDefault ? 1u : order);
  return true;
}

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}

void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream,
                   std::int32_t* short_tiles, std::uint32_t tile_capacity,
                   std::uint32_t tile_rows) {
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  if (short_tiles && tile_rows == 128) {
    hipLaunchKernelGGL((RoutedPadBoundsKernel<128>), dim3(1), dim3(1024), 0,
                       stream, counts, pad_bounds, cursors, rows_token,
                       rows_slot, n_experts, short_tiles, tile_capacity);
  } else if (short_tiles) {
    hipLaunchKernelGGL((RoutedPadBoundsKernel<16>), dim3(1), dim3(1024), 0,
                       stream, counts, pad_bounds, cursors, rows_token,
                       rows_slot, n_experts, short_tiles, tile_capacity);
  } else {
    hipLaunchKernelGGL((RoutedPadBoundsKernel<0>), dim3(1), dim3(1024), 0,
                       stream, counts, pad_bounds, cursors, rows_token,
                       rows_slot, n_experts, nullptr, 0u);
  }
  hipLaunchKernelGGL(RoutedScatterKernel, dim3(Blocks(slots)), dim3(kThreads),
                     0, stream, ids, pad_bounds, cursors, rows_token, rows_slot,
                     static_cast<std::uint32_t>(slots), k);
}

bool RoutedF16DecodeCommitOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ROUTED_F16COMMIT");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

// four K blocks per stage in the FP4 non-pair routed GEMM (exact: the K
// order per output is unchanged, only the stage width doubles, halving the
// barrier pairs per 32 WMMA). Opt-in; default launches stay BK 2.
bool RoutedBk4On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ROUTED_BK4");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

// The paired gate/up wide-tile path stages decoded F16 weights in LDS and
// asks the compiler for two CTAs per CU. Opt-in; the default keeps the
// register pair path.
bool RoutedPairLdsF16On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ROUTED_PAIR_LDSF16");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

// The packed-layout routed FP4 path (RoutedF16PackFp4 +
// RoutedF16GemmPacked / RoutedGatedF16GemmPacked). Read once; the default
// keeps today's row-major launches.
bool RoutedF16V2On() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_ROUTED_F16_V2");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

template<int BN, int kBM = 128>
bool LaunchRoutedF16(const void* w, WeightType type, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     const float* swiglu_gate, float* out, __half* out_half,
                     std::size_t m, std::size_t k, hipStream_t stream,
                     int row_group) {
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  if constexpr (kBM != 128) {
    if (type != WeightType::kQ4_0_ROCMFP4 &&
        type != WeightType::kQ4_0_ROCMFP4_FAST &&
        type != WeightType::kQ4_0_ROCMFP4_FINE &&
        type != WeightType::kQ5_0_ROCMFP5) {
      return false;
    }
  }
  switch (type) {
    case WeightType::kQ4_K:
      if constexpr (kBM != 128 || BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
        return true;
      }
    case WeightType::kQ5_1:
      if constexpr (kBM != 128 || BN > 64) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_1, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
        return true;
      }
    case WeightType::kQ8_0:
      if constexpr (kBM != 128 || BN > 64) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
        return true;
      }
    case WeightType::kQ5_K:
      if constexpr (kBM != 128 || BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
        return true;
      }
    // FP4 takes every tile width (no superblock constraint).
    // SUPERROC_ROUTED_F16COMMIT=1 decodes FP4 to F16 at LDS commit.
    case WeightType::kQ4_0_ROCMFP4:
      if (RoutedF16DecodeCommitOn()) {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, kBM, BN, kBK, false,
                                 false, false, RoutedF16Epilogue::SwiGLU, false,
                                 true>),
            grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
        return true;
      }
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr, row_group, 0.0f, 0.0f, 0);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FINE:
      if (RoutedF16DecodeCommitOn()) {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FINE, kBM, BN, kBK,
                                 false, false, false, RoutedF16Epilogue::SwiGLU,
                                 false, true>),
            grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
        return true;
      }
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FINE, kBM, BN, kBK>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group, 0.0f,
          0.0f, 0);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      if (RoutedF16DecodeCommitOn()) {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, kBM, BN, kBK,
                                 false, false, false, RoutedF16Epilogue::SwiGLU,
                                 false, true>),
            grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
        return true;
      }
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, kBM, BN, kBK>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group, 0.0f,
          0.0f, 0);
      return true;
    case WeightType::kQ5_0_ROCMFP5:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_0_ROCMFP5, kBM,
                                              BN, kBK, false, false, true>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr, row_group, 0.0f, 0.0f, 0);
      return true;
    default:
      return false;
  }
}

template<int BN, int kBM>
bool LaunchRoutedF16RegDown(const void* w, WeightType type, const __half* x,
                            const std::int32_t* tiles, std::uint32_t n_tiles,
                            const std::int32_t* pad_bounds,
                            const std::int32_t* rows_in,
                            const std::int32_t* rows_out,
                            const float* swiglu_gate, float* out,
                            __half* out_half, std::size_t m, std::size_t k,
                            hipStream_t stream, int row_group) {
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ4_0_ROCMFP4:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, kBM,
                                              BN, kBK, false, false, true>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr, row_group, 0.0f, 0.0f, 0);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FINE:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FINE, kBM, BN, kBK,
                               false, false, true>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group, 0.0f,
          0.0f, 0);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
    case WeightType::kQ5_0_ROCMFP5: {
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, kBM, BN, kBK, false, false, true>),
            grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
            0.0f, 0.0f, 0);
      };
      if (type == WeightType::kQ5_0_ROCMFP5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      return true;
    }
    default:
      return false;
  }
}

// BK 4 launch for the FP4 non-pair SwiGLU path (BM 128 only). Exact by
// construction: same K order per output as the BK 2 launch. Callers check
// RoutedBk4On() and fall back to the BK 2 launch when this returns false.
template<int BN>
bool LaunchRoutedF16BK4(const void* w, WeightType type, const __half* x,
                        const std::int32_t* tiles, std::uint32_t n_tiles,
                        const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, const float* swiglu_gate,
                        float* out, __half* out_half, std::size_t m,
                        std::size_t k, hipStream_t stream, int row_group) {
  constexpr int kBM = 128;
  constexpr int kBK = 4;
  if (k % (kBK * 32) != 0)
    return false;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ4_0_ROCMFP4:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr, row_group, 0.0f, 0.0f, 0);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, kBM, BN, kBK>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group, 0.0f,
          0.0f, 0);
      return true;
    case WeightType::kQ5_0_ROCMFP5:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_0_ROCMFP5, kBM,
                                              BN, 2, false, false, true>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr, row_group, 0.0f, 0.0f, 0);
      return true;
    default:
      return false;
  }
}

// Dedicated short-route specialization keeps the sentinel check out of
// existing kernels, including the default host-planned path.
template<int BK>
void LaunchShortRoute124(const void* w, const __half* x,
                         const std::int32_t* tiles, std::uint32_t n_tiles,
                         const std::int32_t* pad_bounds,
                         const std::int32_t* rows_in,
                         const std::int32_t* rows_out, const float* swiglu_gate,
                         float* out, __half* out_half, std::size_t m,
                         std::size_t k, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((m + 127) / 128), n_tiles);
  hipLaunchKernelGGL(
      (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, 128, 16, BK, false,
                           false, false, RoutedF16Epilogue::SwiGLU, false,
                           false, false, 0, false, false, false, false, false,
                           false, 0, 0, false, true>),
      grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
      rows_out, swiglu_gate, out, out_half, m, k, nullptr, 2, 0.0f, 0.0f, 0);
}

bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   int row_group, int bm, bool reg_weights, bool short_tiles) {
  const std::size_t block_elems =
      (type == WeightType::kQ4_K || type == WeightType::kQ5_K) ? 256 : 64;
  if (m == 0 || k == 0 || k % block_elems != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  if (bm != 128 && bm != 256)
    return false;
  const bool fp4 = (type == WeightType::kQ4_0_ROCMFP4 ||
                    type == WeightType::kQ4_0_ROCMFP4_FAST ||
                    type == WeightType::kQ4_0_ROCMFP4_FINE ||
                    type == WeightType::kQ5_0_ROCMFP5);
  if (bm == 256 && !fp4)
    return false;
  if (reg_weights && (!fp4 || (tile_rows != 64 && tile_rows != 128))) {
    return false;
  }
  // BK 4 for the FP4 non-pair BM128 path when opted in (exact: same K
  // order per output). Falls back to the BK 2 launch when unavailable.
  const bool want_bk4 = fp4 && !reg_weights && bm == 128 && RoutedBk4On() &&
                        !RoutedF16DecodeCommitOn() && k % 128 == 0;
  if (short_tiles) {
    if ((type != WeightType::kQ4_0_ROCMFP4_FAST &&
         type != WeightType::kQ5_0_ROCMFP5) ||
        row_group != 2 || tile_rows != 16 || bm != 128 || reg_weights ||
        RoutedF16DecodeCommitOn())
      return false;
    if (type == WeightType::kQ5_0_ROCMFP5) {
      return LaunchRoutedF16RegDown<16, 128>(
          w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, stream, row_group);
    }
    const auto launch =
        want_bk4 ? LaunchShortRoute124<4> : LaunchShortRoute124<2>;
    launch(w, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, swiglu_gate,
           out, out_half, m, k, stream);
    return true;
  }
  switch (tile_rows) {
    case 16:
      if (reg_weights)
        return false;
      if (want_bk4 &&
          LaunchRoutedF16BK4<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, row_group))
        return true;
      if (bm == 256) {
        return LaunchRoutedF16<16, 256>(w, type, x, tiles, n_tiles, pad_bounds,
                                        rows_in, rows_out, swiglu_gate, out,
                                        out_half, m, k, stream, row_group);
      }
      return LaunchRoutedF16<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, row_group);
    case 48:
      if (reg_weights)
        return false;
      // BM=256 at BN=48 exceeds the kernel's LDS epilogue budget
      // (static_assert kLdsBytes >= 16*(BM+2)*4); unsupported -> false.
      if (bm == 256)
        return false;
      if (want_bk4 &&
          LaunchRoutedF16BK4<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, row_group))
        return true;
      return LaunchRoutedF16<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, row_group);
    case 64: {
      if (reg_weights) {
        // BM=256 + reg-down at BN=64 exceeds the LDS epilogue budget
        // (reg path stages no weights: kLdsBytes 8320 < 16*258*4); -> false.
        if (bm == 256)
          return false;
        return LaunchRoutedF16RegDown<64, 128>(
            w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out,
            swiglu_gate, out, out_half, m, k, stream, row_group);
      }
      if (bm == 256) {
        if (type == WeightType::kQ5_0_ROCMFP5)
          return false;
        return LaunchRoutedF16<64, 256>(w, type, x, tiles, n_tiles, pad_bounds,
                                        rows_in, rows_out, swiglu_gate, out,
                                        out_half, m, k, stream, row_group);
      }
      if (want_bk4 &&
          LaunchRoutedF16BK4<64>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, row_group))
        return true;
      if (type == WeightType::kQ4_0_ROCMFP4_FAST ||
          type == WeightType::kQ5_0_ROCMFP5) {
        const dim3 grid(static_cast<unsigned int>((m + 127) / 128), n_tiles);
        const auto launch = [&]<WeightType kType>() {
          hipLaunchKernelGGL(
              (RoutedF16GEMMKernel<kType, 128, 64, 2, false, false, true>),
              grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
              rows_out, swiglu_gate, out, out_half, m, k, nullptr, row_group,
              0.0f, 0.0f, 0);
        };
        if (type == WeightType::kQ5_0_ROCMFP5)
          launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
        else
          launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
        return true;
      }
      return LaunchRoutedF16<64>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream, row_group);
    }
    case 128:
      if (reg_weights) {
        if (bm == 256) {
          return LaunchRoutedF16RegDown<128, 256>(
              w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out,
              swiglu_gate, out, out_half, m, k, stream, row_group);
        }
        return LaunchRoutedF16RegDown<128, 128>(
            w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out,
            swiglu_gate, out, out_half, m, k, stream, row_group);
      }
      if (want_bk4 &&
          LaunchRoutedF16BK4<128>(w, type, x, tiles, n_tiles, pad_bounds,
                                  rows_in, rows_out, swiglu_gate, out, out_half,
                                  m, k, stream, row_group))
        return true;
      if (bm == 256) {
        return LaunchRoutedF16<128, 256>(w, type, x, tiles, n_tiles, pad_bounds,
                                         rows_in, rows_out, swiglu_gate, out,
                                         out_half, m, k, stream, row_group);
      }
      return LaunchRoutedF16<128>(w, type, x, tiles, n_tiles, pad_bounds,
                                  rows_in, rows_out, swiglu_gate, out, out_half,
                                  m, k, stream, row_group);
    default:
      return false;
  }
}

__global__ void UnstripeQ4Kernel(const uint4* src, uint4* dst) {
  const auto t = static_cast<std::size_t>(blockIdx.x);
  const auto k = blockIdx.y;
  const auto i = threadIdx.x;
  dst[(t * 8 + k) * 256 + i] = src[t * 2048 + (i / 16 * 8 + k) * 16 + i % 16];
}
void UnstripeQ4(const __half* src, __half* dst, std::uint32_t n_tokens,
                hipStream_t stream) {
  hipLaunchKernelGGL(UnstripeQ4Kernel, dim3(n_tokens, 8), dim3(256), 0, stream,
                     reinterpret_cast<const uint4*>(src),
                     reinterpret_cast<uint4*>(dst));
}

// One extra FAST view for the mapped prefill path. Keep the grouped
// decode layout intact. Reorder only bytes, following the WMMA lanes.
template<bool Pair>
__global__ void Q4Pack74Kernel(const std::uint8_t* w, const std::uint8_t* up,
                               std::uint8_t* out) {
  const unsigned tid = threadIdx.x;
  const auto* src =
      (Pair && (tid & 8u) ? up : w) + route74::Source<Pair>(blockIdx.x, tid);
  auto* stage = out + blockIdx.x * route74::kStage;
  uint4 codes;
  __builtin_memcpy(&codes, src, 16);
  reinterpret_cast<uint4*>(stage)[tid] = codes;
  stage[4096 + tid] = src[16];
}

bool Q4Pack74(const void* w, const void* up, void* packed, hipStream_t stream) {
  if (!w || !packed || reinterpret_cast<std::uintptr_t>(packed) % 16)
    return false;
  const auto* a = static_cast<const std::uint8_t*>(w);
  const auto* b = static_cast<const std::uint8_t*>(up);
  auto* dst = static_cast<std::uint8_t*>(packed);
  if (up) {
    hipLaunchKernelGGL((Q4Pack74Kernel<true>), dim3(256 * 8 * 32), dim3(256), 0,
                       stream, a, b, dst);
  } else {
    hipLaunchKernelGGL((Q4Pack74Kernel<false>), dim3(256 * 16 * 8), dim3(256),
                       0, stream, a, b, dst);
  }
  return hipGetLastError() == hipSuccess;
}

bool Q4Pipe89(const void* w, const void* up, const __half* x,
              const std::int32_t* blocks, std::uint32_t count,
              const std::int32_t* bounds, const std::int32_t* rows_in,
              const std::int32_t* rows_out, __half* out, hipStream_t stream,
              unsigned mode, WeightType type) {
  if (!w || !x || !blocks || !count || !bounds || !rows_in || !rows_out ||
      !out || !mode || mode > 4)
    return false;
  if (type != WeightType::kQ4_0_ROCMFP4_FAST &&
      type != WeightType::kQ5_0_ROCMFP5)
    return false;
  const auto launch = [&]<unsigned Mode, bool Pair, WeightType kType>() {
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel < kType, 128, Pair ? 128 : 64, 2, Pair, true,
         !Pair, RoutedF16Epilogue::SwiGLU, false, false, false, 0, false, false,
         !Pair, false, false, false, Mode >),
        dim3(count), dim3(kThreads), 0, stream, w, x, blocks, bounds, rows_in,
        rows_out, nullptr, nullptr, out, Pair ? 512u : 2048u,
        Pair ? 2048u : 512u, up, 2, 0.f, 0.f, 0);
    static const bool logged = [] {
      std::fprintf(stderr, "Q4_PIPE89 %s mode=%u\n", Pair ? "pair" : "down",
                   Mode);
      return true;
    }();
    (void)logged;
  };
  const auto select = [&]<unsigned Mode>() {
    const auto go = [&]<WeightType kType>() {
      if (up)
        launch.template operator()<Mode, true, kType>();
      else
        launch.template operator()<Mode, false, kType>();
    };
    if (type == WeightType::kQ5_0_ROCMFP5)
      go.template operator()<WeightType::kQ5_0_ROCMFP5>();
    else
      go.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
  };
  switch (mode) {
    case 1:
      select.template operator()<1>();
      break;
    case 2:
      select.template operator()<2>();
      break;
    case 3:
      select.template operator()<3>();
      break;
    case 4:
      select.template operator()<4>();
      break;
    default:
      return false;
  }
  return true;
}

bool Q4PF97(const void* w, const void* up, const __half* x,
            const std::int32_t* blocks, std::uint32_t count,
            const std::int32_t* bounds, const std::int32_t* rows_in,
            const std::int32_t* rows_out, __half* out, hipStream_t stream,
            unsigned mode, std::size_t x_pitch, WeightType type) {
  if (!w || !x || !blocks || !count || !bounds || !rows_in || !rows_out ||
      !out || count % (up ? 8 : 16) || !mode || mode > 4)
    return false;
  if (type != WeightType::kQ4_0_ROCMFP4_FAST &&
      type != WeightType::kQ5_0_ROCMFP5)
    return false;
  const auto launch = [&]<unsigned Mode, bool Pair, WeightType kType>() {
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel < kType, Mode == 2 ? 256 : 128, Pair ? 128 : 64, 2,
         Pair, true, !Pair, RoutedF16Epilogue::SwiGLU, false, false, false, 0,
         false, false, !Pair, false, false, false, 0, Mode >),
        dim3(Mode == 3 ? count : count / 2),
        dim3(Mode == 1 || Mode == 4 ? 512 : 256), 0, stream, w, x, blocks,
        bounds, rows_in, rows_out, nullptr, nullptr, out, Pair ? 512u : 2048u,
        Pair ? 2048u : 512u, up, 2, 0.f, 0.f, 0, x_pitch);
    static const bool logged = [] {
      std::fprintf(stderr, "Q4_PF97 %s mode=%u\n", Pair ? "pair" : "down",
                   Mode);
      return true;
    }();
    (void)logged;
  };
  const auto select = [&]<unsigned Mode>() {
    const auto go = [&]<WeightType kType>() {
      if (up)
        launch.template operator()<Mode, true, kType>();
      else
        launch.template operator()<Mode, false, kType>();
    };
    if (type == WeightType::kQ5_0_ROCMFP5)
      go.template operator()<WeightType::kQ5_0_ROCMFP5>();
    else
      go.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
  };
  switch (mode) {
    case 1:
      select.template operator()<1>();
      break;
    case 2:
      select.template operator()<2>();
      break;
    case 3:
      select.template operator()<3>();
      break;
    case 4:
      select.template operator()<4>();
      break;
    default:
      return false;
  }
  return true;
}

bool Q4PP98(const void* w, const void* up, const __half* x,
            const std::int32_t* blocks, std::uint32_t count,
            const std::int32_t* bounds, const std::int32_t* rows_in,
            const std::int32_t* rows_out, __half* out, hipStream_t stream,
            unsigned mode, unsigned small, std::size_t x_pitch,
            WeightType type) {
  const unsigned groups = up ? 8 : 16;
  if (!w || !x || !blocks || !count || !bounds || !rows_in || !rows_out ||
      !out || count % groups || small > count || small % groups || mode < 1 ||
      mode > 3)
    return false;
  if (type != WeightType::kQ4_0_ROCMFP4_FAST &&
      type != WeightType::kQ5_0_ROCMFP5)
    return false;
  const unsigned main = count - small;
  if (main && !Q4PF97(w, up, x, blocks, main, bounds, rows_in, rows_out, out,
                      stream, up ? 2 : 1, x_pitch, type))
    return false;
  if (!small)
    return true;
  const auto launch = [&]<bool Pair, unsigned Mode, WeightType kType>() {
    // 2 = two channel tiles per wave, 1 = two groups of waves.
    // Share 3 on DOWN98=2 leaves each block one channel group.
    constexpr int share = Mode == 3 ? 1 : (!Pair && Mode == 2 ? 3 : 2);
    constexpr int bn = Pair && Mode != 2 ? 64 : 32;
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel < kType, share == 2 ? 256 : 128, bn, 2, Pair, true,
         !Pair, RoutedF16Epilogue::SwiGLU, false, false, false, 0, false, false,
         !Pair, false, false, false, 0, share, true >),
        dim3(share == 3 ? small : small / 2), dim3(share == 1 ? 512 : 256), 0,
        stream, w, x, blocks + main, bounds, rows_in, rows_out, nullptr,
        nullptr, out, Pair ? 512u : 2048u, Pair ? 2048u : 512u, up, 2, 0.f, 0.f,
        0, x_pitch);
    static const bool logged = [] {
      std::fprintf(stderr, "Q4_PP98 %s mode=%u\n", Pair ? "pair" : "down",
                   Mode);
      return true;
    }();
    (void)logged;
  };
  const auto select = [&]<unsigned Mode>() {
    const auto go = [&]<WeightType kType>() {
      if (up)
        launch.template operator()<true, Mode, kType>();
      else
        launch.template operator()<false, Mode, kType>();
    };
    if (type == WeightType::kQ5_0_ROCMFP5)
      go.template operator()<WeightType::kQ5_0_ROCMFP5>();
    else
      go.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
  };
  if (mode == 1)
    select.template operator()<1>();
  if (mode == 2)
    select.template operator()<2>();
  if (mode == 3)
    select.template operator()<3>();
  return true;
}

bool Q4Mapped81(const void* w, const void* up, const __half* x,
                const std::int32_t* blocks, std::uint32_t n_blocks,
                std::uint32_t wide, const std::int32_t* bounds,
                const std::int32_t* rows_in, const std::int32_t* rows_out,
                __half* out, hipStream_t stream, int row_group,
                std::size_t x_pitch, WeightType type) {
  if (!w || !x || !blocks || !bounds || !rows_in || !rows_out || !out ||
      !wide || wide > n_blocks || (row_group != 1 && row_group != 2))
    return false;
  if (type != WeightType::kQ4_0_ROCMFP4_FAST &&
      type != WeightType::kQ5_0_ROCMFP5)
    return false;
  if (up) {
    // One gate/up weight decode now serves up to 16 live WMMA fragments.
    const auto launch = [&]<WeightType kType>() {
      hipLaunchKernelGGL((RoutedF16GEMMKernel<kType, 128, 256, 2, true, true>),
                         dim3(wide), dim3(kThreads), 0, stream, w, x, blocks,
                         bounds, rows_in, rows_out, nullptr, nullptr, out, 512u,
                         2048u, up, row_group, 0.0f, 0.0f, 0, x_pitch);
    };
    if (type == WeightType::kQ5_0_ROCMFP5)
      launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
    else
      launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
    static const bool marker = [] {
      std::fprintf(stderr, "Q4_GATE81 active width=256\n");
      return true;
    }();
    (void)marker;
    return n_blocks == wide ||
           RoutedMappedGatedF16Gemm(w, up, type, x, blocks + wide,
                                    n_blocks - wide, bounds, rows_in, rows_out,
                                    out, 512, 2048, stream, row_group, 0, 128,
                                    RoutedF16Epilogue::SwiGLU, 0, x_pitch);
  }
  const auto launch = [&]<WeightType kType>() {
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel<kType, 128, 128, 2, false, true, true,
                             RoutedF16Epilogue::SwiGLU, false, false, false, 0,
                             false, false, true>),
        dim3(wide), dim3(kThreads), 0, stream, w, x, blocks, bounds, rows_in,
        rows_out, nullptr, nullptr, out, 2048u, 512u, nullptr, row_group, 0.0f,
        0.0f, 0, x_pitch);
  };
  if (type == WeightType::kQ5_0_ROCMFP5)
    launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
  else
    launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
  static const bool marker = [] {
    std::fprintf(stderr, "Q4_DOWN81 active width=128\n");
    return true;
  }();
  (void)marker;
  return n_blocks == wide ||
         RoutedMappedF16Gemm(w, type, x, blocks + wide, n_blocks - wide, bounds,
                             rows_in, rows_out, out, 2048, 512, stream,
                             row_group, false);
}

bool Q4Mapped74(const void* packed, bool pair, const __half* x,
                const std::int32_t* blocks, std::uint32_t n_blocks,
                const std::int32_t* bounds, const std::int32_t* rows_in,
                const std::int32_t* rows_out, __half* out, hipStream_t stream,
                std::size_t x_pitch) {
  if (!packed || !x || !blocks || !n_blocks || !bounds || !rows_in ||
      !rows_out || !out || reinterpret_cast<std::uintptr_t>(packed) % 16)
    return false;
  if (pair) {
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, 128, 128, 2, true,
                             true, false, RoutedF16Epilogue::SwiGLU, false,
                             false, false, 0, false, false, false, false, false,
                             true>),
        dim3(n_blocks), dim3(kThreads), 0, stream, packed, x, blocks, bounds,
        rows_in, rows_out, nullptr, nullptr, out, 512, 2048, nullptr, 2, 0.0f,
        0.0f, 0, x_pitch);
    static const bool once = [] {
      std::fprintf(stderr, "SUPERROC_Q4_ROUTE74 gate pair 128x64\n");
      return true;
    }();
    (void)once;
  } else {
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, 128, 64, 2, false,
                             true, true, RoutedF16Epilogue::SwiGLU, false,
                             false, false, 0, false, false, true, false, false,
                             true>),
        dim3(n_blocks), dim3(kThreads), 0, stream, packed, x, blocks, bounds,
        rows_in, rows_out, nullptr, nullptr, out, 2048, 512, nullptr, 2, 0.0f,
        0.0f, 0, x_pitch);
    static const bool once = [] {
      std::fprintf(stderr, "SUPERROC_Q4_ROUTE74 down 64x128 half2\n");
      return true;
    }();
    (void)once;
  }
  return hipGetLastError() == hipSuccess;
}

bool RoutedMappedF16Gemm(const void* w, WeightType type, const __half* x,
                         const std::int32_t* blocks, std::uint32_t n_blocks,
                         const std::int32_t* pad_bounds,
                         const std::int32_t* rows_in,
                         const std::int32_t* rows_out, __half* out_half,
                         std::size_t m, std::size_t k, hipStream_t stream,
                         int row_group, bool striped) {
  if (n_blocks == 0) {
    return false;
  }
  if (striped) {
    if ((type != WeightType::kQ4_0_ROCMFP4_FAST &&
         type != WeightType::kQ5_0_ROCMFP5) ||
        m != 2048 || k != 512 || out_half == nullptr)
      return false;
    const auto launch = [&]<WeightType kType>() {
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<kType, 128, 64, 2, false, true, true,
                               RoutedF16Epilogue::SwiGLU, false, false, false,
                               0, false, false, true, false, true>),
          dim3(n_blocks), dim3(kThreads), 0, stream, w, x, blocks, pad_bounds,
          rows_in, rows_out, nullptr, nullptr, out_half, m, k, nullptr,
          row_group, 0.0f, 0.0f, 0);
    };
    if (type == WeightType::kQ5_0_ROCMFP5)
      launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
    else
      launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
    static const bool once = [] {
      std::fprintf(stderr, "Q4_STRIPE down width=128\n");
      return true;
    }();
    (void)once;
    return true;
  }
  if (type == WeightType::kQ4_0_ROCMFP4_FAST ||
      type == WeightType::kQ5_0_ROCMFP5) {
    const bool fp5 = type == WeightType::kQ5_0_ROCMFP5;
    // Qwen4 down: keep the mixed block map and ascending K order, but
    // stage four K32 blocks at once. Use LDS for weights here because
    // the register path only retains the first two blocks of a stage.
    static const bool mapped_bk4 = [] {
      const char* e = std::getenv("SUPERROC_FN_PF_MAPPED_BK4");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (mapped_bk4 && m == 2048 && k == 512) {
      if (fp5) {
        hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_0_ROCMFP5, 128,
                                                64, 2, false, true, true>),
                           dim3(n_blocks), dim3(kThreads), 0, stream, w, x,
                           blocks, pad_bounds, rows_in, rows_out, nullptr,
                           nullptr, out_half, m, k, nullptr, row_group, 0.0f,
                           0.0f, 0);
        return true;
      }
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST,
                                              128, 64, 4, false, true, false>),
                         dim3(n_blocks), dim3(kThreads), 0, stream, w, x,
                         blocks, pad_bounds, rows_in, rows_out, nullptr,
                         nullptr, out_half, m, k, nullptr, row_group, 0.0f,
                         0.0f, 0);
      static const bool logged = [] {
        std::fprintf(stderr,
                     "SUPERROC_FN_PF_MAPPED_BK4 1 (mapped FAST down "
                     "2048x512, BK4 LDS)\n");
        return true;
      }();
      (void)logged;
      return true;
    }
    static const bool down_half2 = [] {
      const char* e = std::getenv("SUPERROC_FN_PF_DOWN_HALF2");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (down_half2 && out_half != nullptr &&
        ((m == 2048 && k == 512) || (m == 2560 && k == 640))) {
      static const unsigned pipe89 = [] {
        const char* v = std::getenv("SUPERROC_Q4_DOWN89");
        return v && *v >= '1' && *v <= '4' && !v[1] ? unsigned(*v - '0') : 0u;
      }();
      if (pipe89 && m == 2048 && k == 512 && row_group == 2)
        return Q4Pipe89(w, nullptr, x, blocks, n_blocks, pad_bounds, rows_in,
                        rows_out, out_half, stream, pipe89, type);
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, 128, 64, 2, false, true, true,
                                 RoutedF16Epilogue::SwiGLU, false, false, false,
                                 0, false, false, true>),
            dim3(n_blocks), dim3(kThreads), 0, stream, w, x, blocks, pad_bounds,
            rows_in, rows_out, nullptr, nullptr, out_half, m, k, nullptr,
            row_group, 0.0f, 0.0f, 0);
      };
      if (fp5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      static const bool logged = [m, k] {
        std::fprintf(stderr,
                     "SUPERROC_FN_PF_DOWN_HALF2 1 (mapped FAST down "
                     "%zux%zu, BK2)\n",
                     m, k);
        return true;
      }();
      (void)logged;
      return true;
    }
    static const bool live_down = [] {
      const char* e = std::getenv("SUPERROC_FN_PF_LIVE_DOWN");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (live_down && ((m == 2048 && k == 512) || (m == 2560 && k == 640))) {
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, 128, 64, 2, false, true, true,
                                 RoutedF16Epilogue::SwiGLU, false, false, false,
                                 0, false, true>),
            dim3(n_blocks), dim3(kThreads), 0, stream, w, x, blocks, pad_bounds,
            rows_in, rows_out, nullptr, nullptr, out_half, m, k, nullptr,
            row_group, 0.0f, 0.0f, 0);
      };
      if (fp5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      static const bool logged = [m, k] {
        std::fprintf(stderr,
                     "SUPERROC_FN_PF_LIVE_DOWN 1 (mapped FAST down "
                     "%zux%zu, BK2)\n",
                     m, k);
        return true;
      }();
      (void)logged;
      return true;
    }
    const auto launch = [&]<WeightType kType>() {
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<kType, 128, 64, 2, false, true, true>),
          dim3(n_blocks), dim3(kThreads), 0, stream, w, x, blocks, pad_bounds,
          rows_in, rows_out, nullptr, nullptr, out_half, m, k, nullptr,
          row_group, 0.0f, 0.0f, 0);
    };
    if (fp5)
      launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
    else
      launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
    return true;
  }
  if (type == WeightType::kQ4_0_ROCMFP4) {
    hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 128, 64,
                                            2, false, true, true>),
                       dim3(n_blocks), dim3(kThreads), 0, stream, w, x, blocks,
                       pad_bounds, rows_in, rows_out, nullptr, nullptr,
                       out_half, m, k, nullptr, row_group, 0.0f, 0.0f, 0);
    return true;
  }
  return false;
}

namespace {

template<WeightType kType, int kShift>
bool LaunchMappedGelu(const void* gate, const void* up, const __half* x,
                      const std::int32_t* blocks, std::uint32_t n_blocks,
                      const std::int32_t* pad_bounds,
                      const std::int32_t* rows_in, const std::int32_t* rows_out,
                      __half* out, std::size_t m, std::size_t k,
                      hipStream_t stream, int row_group,
                      std::size_t w_expert_rows) {
  hipLaunchKernelGGL((RoutedF16GEMMKernel<kType, 128, 128, 2, true, true, false,
                                          RoutedF16Epilogue::Gelu, false, false,
                                          false, kShift>),
                     dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks,
                     pad_bounds, rows_in, rows_out, nullptr, nullptr, out, m, k,
                     up, row_group, 0.0f, 0.0f, w_expert_rows);
  return true;
}

template<WeightType kType, typename... Args>
bool LaunchMappedGeluAt(int pair_shift, Args... args) {
  switch (pair_shift) {
    case 0:
      return LaunchMappedGelu<kType, 0>(args...);
    case 4:
      return LaunchMappedGelu<kType, 4>(args...);
    case 6:
      return LaunchMappedGelu<kType, 6>(args...);
    case 8:
      return LaunchMappedGelu<kType, 8>(args...);
    default:
      return false;
  }
}

}  // namespace

bool RoutedMappedGatedF16Gemm(
    const void* gate, const void* up, WeightType type, const __half* x,
    const std::int32_t* blocks, std::uint32_t n_blocks,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    hipStream_t stream, int row_group, int pair_shift, std::uint32_t pair_rows,
    RoutedF16Epilogue act, std::size_t w_expert_rows, std::size_t x_pitch) {
  if (n_blocks == 0) {
    return false;
  }
  if (act == RoutedF16Epilogue::Gelu) {
    if (pair_rows != 128 || k % 256 != 0 || (x_pitch != 0 && x_pitch != k)) {
      return false;
    }
    if (type == WeightType::kQ4_0_ROCMFP4) {
      return LaunchMappedGeluAt<WeightType::kQ4_0_ROCMFP4>(
          pair_shift, gate, up, x, blocks, n_blocks, pad_bounds, rows_in,
          rows_out, out, m, k, stream, row_group, w_expert_rows);
    }
    if (type == WeightType::kQ4_0_ROCMFP4_FAST) {
      return LaunchMappedGeluAt<WeightType::kQ4_0_ROCMFP4_FAST>(
          pair_shift, gate, up, x, blocks, n_blocks, pad_bounds, rows_in,
          rows_out, out, m, k, stream, row_group, w_expert_rows);
    }
    if (type == WeightType::kQ5_0_ROCMFP5) {
      return LaunchMappedGeluAt<WeightType::kQ5_0_ROCMFP5>(
          pair_shift, gate, up, x, blocks, n_blocks, pad_bounds, rows_in,
          rows_out, out, m, k, stream, row_group, w_expert_rows);
    }
    return false;
  }
  if (act != RoutedF16Epilogue::SwiGLU || w_expert_rows != 0) {
    return false;
  }
  if (type != WeightType::kQ4_0_ROCMFP4_FAST &&
      type != WeightType::kQ4_0_ROCMFP4 && type != WeightType::kQ5_0_ROCMFP5) {
    return false;
  }
  if (pair_rows == 64 && pair_shift == 0 &&
      (type == WeightType::kQ4_0_ROCMFP4_FAST ||
       type == WeightType::kQ5_0_ROCMFP5) &&
      ((m == 512 && k == 2048) || (m == 640 && k == 2560))) {
    const auto launch = [&]<WeightType kType>() {
      hipLaunchKernelGGL((RoutedF16GEMMKernel<kType, 128, 64, 2, true, true>),
                         dim3(n_blocks), dim3(kThreads), 0, stream, gate, x,
                         blocks, pad_bounds, rows_in, rows_out, nullptr,
                         nullptr, out, m, k, up, row_group, 0.0f, 0.0f, 0,
                         x_pitch);
    };
    if (type == WeightType::kQ5_0_ROCMFP5)
      launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
    else
      launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
    static const bool logged = [m, k] {
      std::fprintf(stderr, "SUPERROC_FN_PF_PAIR64 1 (mapped %zux%zu)\n", m, k);
      return true;
    }();
    (void)logged;
    return true;
  }
  if (pair_rows != 128)
    return false;
  if (pair_shift == 0) {
    if (type == WeightType::kQ4_0_ROCMFP4_FAST ||
        type == WeightType::kQ5_0_ROCMFP5) {
      static const unsigned pipe89 = [] {
        const char* v = std::getenv("SUPERROC_Q4_GATE89");
        return v && *v >= '1' && *v <= '4' && !v[1] ? unsigned(*v - '0') : 0u;
      }();
      if (pipe89 && up && m == 512 && k == 2048 && row_group == 2 &&
          (x_pitch == 0 || x_pitch == k))
        return Q4Pipe89(gate, up, x, blocks, n_blocks, pad_bounds, rows_in,
                        rows_out, out, stream, pipe89, type);
      static const bool compact = [] {
        const char* v = std::getenv("SUPERROC_Q4_PF_COMPACT_PAIR");
        return v && v[0] == '1' && !v[1];
      }();
      if (compact && m == 512 && k == 2048) {
        const auto launch = [&]<WeightType kType>() {
          hipLaunchKernelGGL(
              (RoutedF16GEMMKernel<kType, 128, 128, 2, true, true, false,
                                   RoutedF16Epilogue::SwiGLU, false, false,
                                   false, 0, false, false, false, true>),
              dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks,
              pad_bounds, rows_in, rows_out, nullptr, nullptr, out, m, k, up,
              row_group, 0.0f, 0.0f, 0, x_pitch);
        };
        if (type == WeightType::kQ5_0_ROCMFP5)
          launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
        else
          launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
        static const bool logged = [] {
          std::fprintf(stderr,
                       "SUPERROC_Q4_PF_COMPACT_PAIR 1 (512x2048, 16 KiB)\n");
          return true;
        }();
        (void)logged;
        return true;
      }
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, 128, 128, 2, true, true>),
            dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks,
            pad_bounds, rows_in, rows_out, nullptr, nullptr, out, m, k, up,
            row_group, 0.0f, 0.0f, 0, x_pitch);
      };
      if (type == WeightType::kQ5_0_ROCMFP5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      return true;
    }
    hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 128, 128,
                                            2, true, true>),
                       dim3(n_blocks), dim3(kThreads), 0, stream, gate, x,
                       blocks, pad_bounds, rows_in, rows_out, nullptr, nullptr,
                       out, m, k, up, row_group, 0.0f, 0.0f, 0, x_pitch);
    return true;
  }
  if (pair_shift == 4) {
    if (type == WeightType::kQ4_0_ROCMFP4_FAST ||
        type == WeightType::kQ5_0_ROCMFP5) {
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, 128, 128, 2, true, true, false,
                                 RoutedF16Epilogue::SwiGLU, false, false, false,
                                 4>),
            dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks,
            pad_bounds, rows_in, rows_out, nullptr, nullptr, out, m, k, up,
            row_group, 0.0f, 0.0f, 0, x_pitch);
      };
      if (type == WeightType::kQ5_0_ROCMFP5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      return true;
    }
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 128, 128, 2, true, true,
                             false, RoutedF16Epilogue::SwiGLU, false, false,
                             false, 4>),
        dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks, pad_bounds,
        rows_in, rows_out, nullptr, nullptr, out, m, k, up, row_group, 0.0f,
        0.0f, 0, x_pitch);
    return true;
  }
  if (pair_shift == 6) {
    if (type == WeightType::kQ4_0_ROCMFP4_FAST ||
        type == WeightType::kQ5_0_ROCMFP5) {
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, 128, 128, 2, true, true, false,
                                 RoutedF16Epilogue::SwiGLU, false, false, false,
                                 6>),
            dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks,
            pad_bounds, rows_in, rows_out, nullptr, nullptr, out, m, k, up,
            row_group, 0.0f, 0.0f, 0, x_pitch);
      };
      if (type == WeightType::kQ5_0_ROCMFP5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      return true;
    }
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 128, 128, 2, true, true,
                             false, RoutedF16Epilogue::SwiGLU, false, false,
                             false, 6>),
        dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks, pad_bounds,
        rows_in, rows_out, nullptr, nullptr, out, m, k, up, row_group, 0.0f,
        0.0f, 0, x_pitch);
    return true;
  }
  if (pair_shift == 8) {
    if (type == WeightType::kQ4_0_ROCMFP4_FAST ||
        type == WeightType::kQ5_0_ROCMFP5) {
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, 128, 128, 2, true, true, false,
                                 RoutedF16Epilogue::SwiGLU, false, false, false,
                                 8>),
            dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks,
            pad_bounds, rows_in, rows_out, nullptr, nullptr, out, m, k, up,
            row_group, 0.0f, 0.0f, 0, x_pitch);
      };
      if (type == WeightType::kQ5_0_ROCMFP5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      return true;
    }
    hipLaunchKernelGGL(
        (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 128, 128, 2, true, true,
                             false, RoutedF16Epilogue::SwiGLU, false, false,
                             false, 8>),
        dim3(n_blocks), dim3(kThreads), 0, stream, gate, x, blocks, pad_bounds,
        rows_in, rows_out, nullptr, nullptr, out, m, k, up, row_group, 0.0f,
        0.0f, 0, x_pitch);
    return true;
  }
  return false;
}

template<int BN, RoutedF16Epilogue kEpilogue>
bool LaunchRoutedGatedF16(const void* gate, const void* up, WeightType type,
                          const __half* x, const std::int32_t* tiles,
                          std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out,
                          std::size_t m, std::size_t k, hipStream_t stream,
                          int row_group, float situ_beta, float situ_lb,
                          std::size_t w_expert_rows, std::size_t x_pitch = 0) {
  constexpr int kBK = 2;
  // kRows is 64 (BM = 128) on the paired path.
  const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      if constexpr (kEpilogue == RoutedF16Epilogue::SwiGLU) {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_K, 128, BN, kBK, true>), grid,
            dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
            rows_out, nullptr, nullptr, out, m, k, up, row_group, 0.0f, 0.0f, 0,
            x_pitch);
        return true;
      }
      return false;
    case WeightType::kQ5_K:
      if constexpr (kEpilogue == RoutedF16Epilogue::SwiGLU) {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_K, 128, BN, kBK, true>), grid,
            dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
            rows_out, nullptr, nullptr, out, m, k, up, row_group, 0.0f, 0.0f, 0,
            x_pitch);
        return true;
      }
      return false;
    // FP4 gate/up pair (SwiGLU, or the Inkling SITU, in the epilogue; F16 out).
    case WeightType::kQ4_0_ROCMFP4:
      if constexpr (kEpilogue == RoutedF16Epilogue::InkSitu && BN == 128) {
        if (RoutedPairLdsF16On()) {
          hipLaunchKernelGGL(
              (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 128, BN, kBK,
                                   true, false, false, kEpilogue, false, false,
                                   false, 0, true>),
              grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds,
              rows_in, rows_out, nullptr, nullptr, out, m, k, up, row_group,
              situ_beta, situ_lb, w_expert_rows);
          return true;
        }
      }
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 128, BN, kBK, true,
                               false, false, kEpilogue>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, row_group, situ_beta,
          situ_lb, w_expert_rows, x_pitch);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FINE:
      if constexpr (kEpilogue == RoutedF16Epilogue::InkSitu && BN == 128) {
        if (RoutedPairLdsF16On()) {
          hipLaunchKernelGGL(
              (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FINE, 128, BN, kBK,
                                   true, false, false, kEpilogue, false, false,
                                   false, 0, true>),
              grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds,
              rows_in, rows_out, nullptr, nullptr, out, m, k, up, row_group,
              situ_beta, situ_lb, w_expert_rows);
          return true;
        }
      }
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FINE, 128, BN, kBK,
                               true, false, false, kEpilogue>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, row_group, situ_beta,
          situ_lb, w_expert_rows, x_pitch);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      if constexpr (kEpilogue == RoutedF16Epilogue::InkSitu && BN == 128) {
        if (RoutedPairLdsF16On()) {
          hipLaunchKernelGGL(
              (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, 128, BN, kBK,
                                   true, false, false, kEpilogue, false, false,
                                   false, 0, true>),
              grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds,
              rows_in, rows_out, nullptr, nullptr, out, m, k, up, row_group,
              situ_beta, situ_lb, w_expert_rows);
          return true;
        }
      }
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, 128, BN, kBK,
                               true, false, false, kEpilogue>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, row_group, situ_beta,
          situ_lb, w_expert_rows, x_pitch);
      return true;
    case WeightType::kQ5_0_ROCMFP5:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ5_0_ROCMFP5, 128, BN, kBK, true,
                               false, false, kEpilogue>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, row_group, situ_beta,
          situ_lb, w_expert_rows, x_pitch);
      return true;
    default:
      return false;
  }
}

bool RoutedLimitedGatedF16Gemm(const void* gate, const void* up,
                               WeightType type, const __half* x,
                               const std::int32_t* tiles, std::uint32_t n_tiles,
                               const std::int32_t* pad_bounds,
                               const std::int32_t* rows_in,
                               const std::int32_t* rows_out, __half* out,
                               std::size_t m, std::size_t k, float limit,
                               hipStream_t stream) {
  if ((type != WeightType::kQ4_0_ROCMFP4 &&
       type != WeightType::kQ4_0_ROCMFP4_FAST &&
       type != WeightType::kQ5_0_ROCMFP5) ||
      m == 0 || m % 64 != 0 || k == 0 || k % 256 != 0 || n_tiles == 0 ||
      out == nullptr || !(limit > 0.0f)) {
    return false;
  }
  return LaunchRoutedGatedF16<128, RoutedF16Epilogue::SwiGLULimit>(
      gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out, m,
      k, stream, 1, limit, 0.0f, 0);
}

// The FP4 InkSitu pair at 256-row blocks (128 output rows per block):
// tiling only, the K order of every output is the BM 128 launch's.
template<int BN>
bool LaunchRoutedGatedF16InkSitu256(
    const void* gate, const void* up, WeightType type, const __half* x,
    const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    hipStream_t stream, int row_group, float situ_beta, float situ_lb,
    std::size_t w_expert_rows) {
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + 127) / 128), n_tiles);
  switch (type) {
    case WeightType::kQ4_0_ROCMFP4:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, 256, BN, kBK, true,
                               false, false, RoutedF16Epilogue::InkSitu>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, row_group, situ_beta,
          situ_lb, w_expert_rows);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FINE:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FINE, 256, BN, kBK,
                               true, false, false, RoutedF16Epilogue::InkSitu>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, row_group, situ_beta,
          situ_lb, w_expert_rows);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
    case WeightType::kQ5_0_ROCMFP5: {
      const auto launch = [&]<WeightType kType>() {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<kType, 256, BN, kBK, true, false, false,
                                 RoutedF16Epilogue::InkSitu>),
            grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds,
            rows_in, rows_out, nullptr, nullptr, out, m, k, up, row_group,
            situ_beta, situ_lb, w_expert_rows);
      };
      if (type == WeightType::kQ5_0_ROCMFP5)
        launch.template operator()<WeightType::kQ5_0_ROCMFP5>();
      else
        launch.template operator()<WeightType::kQ4_0_ROCMFP4_FAST>();
      return true;
    }
    default:
      return false;
  }
}

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        int row_group, int bn, bool ink_situ, float situ_beta,
                        float situ_lb, std::size_t w_expert_rows, int bm,
                        std::size_t x_pitch) {
  // Every launch here is the paired kernel. Its K loop runs four 2-block
  // stages per 8 K blocks (256 elements) with no tail, so k % 256 holds for
  // every type, FP4 included.
  if (m == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  // Padded token rows: the SwiGLU pairs only.
  if (x_pitch != 0 && x_pitch != k && ink_situ)
    return false;
  if (!ink_situ) {
    // SwiGLU epilogue: 128-token tiles, or 64 for the stock K-quant types.
    if (bn == 64 && (type == WeightType::kQ4_K || type == WeightType::kQ5_K))
      return LaunchRoutedGatedF16<64, RoutedF16Epilogue::SwiGLU>(
          gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out,
          m, k, stream, row_group, 0.0f, 0.0f, 0, x_pitch);
    if (bn != 128)
      return false;
    return LaunchRoutedGatedF16<128, RoutedF16Epilogue::SwiGLU>(
        gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out,
        m, k, stream, row_group, 0.0f, 0.0f, 0, x_pitch);
  }
  // The Inkling SITU epilogue runs at the caller's tile width; FP4 only.
  if (type != WeightType::kQ4_0_ROCMFP4 &&
      type != WeightType::kQ4_0_ROCMFP4_FAST &&
      type != WeightType::kQ4_0_ROCMFP4_FINE &&
      type != WeightType::kQ5_0_ROCMFP5) {
    return false;
  }
  // 256-row blocks only at 128-wide tiles over whole 128-row groups of
  // each projection; any other shape runs the 128-row form (same sums).
  if (bm == 256 && bn == 128 && m % 128 == 0) {
    return LaunchRoutedGatedF16InkSitu256<128>(
        gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out,
        m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
  }
  if (bm != 128 && bm != 256) {
    return false;
  }
  switch (bn) {
    case 16:
      return LaunchRoutedGatedF16<16, RoutedF16Epilogue::InkSitu>(
          gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    case 48:
      return LaunchRoutedGatedF16<48, RoutedF16Epilogue::InkSitu>(
          gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    case 64:
      return LaunchRoutedGatedF16<64, RoutedF16Epilogue::InkSitu>(
          gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    case 128:
      return LaunchRoutedGatedF16<128, RoutedF16Epilogue::InkSitu>(
          gate, up, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    default:
      return false;
  }
}

// the exact gate/up+SITU fusion. The non-paired kernel reads the merged
// gate/up stack (w_expert_rows per expert) with the gate/up row remap and
// folds SituMergedKernel + NarrowActivations(hs) into the epilogue, writing
// F16 h16 [position][m] directly. FP4 only, BM = 128, BN = tile_rows.
template<int BN>
bool LaunchRoutedF16SituRemap(const void* w, WeightType type, const __half* x,
                              const std::int32_t* tiles, std::uint32_t n_tiles,
                              const std::int32_t* pad_bounds,
                              const std::int32_t* rows_in,
                              const std::int32_t* rows_out, __half* out_half,
                              std::size_t m, std::size_t k, hipStream_t stream,
                              int row_group, float situ_beta, float situ_lb,
                              std::size_t w_expert_rows) {
  constexpr int kBK = 2;
  constexpr int kBM = 128;
  // One block covers 64 output rows (64 gate + 64 up fused to 64 SITU rows).
  const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
  switch (type) {
    case WeightType::kQ8_0:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK, false, false,
                               false, RoutedF16Epilogue::InkSitu, true>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out_half, m, k, nullptr, row_group,
          situ_beta, situ_lb, w_expert_rows);
      return true;
    case WeightType::kQ4_0_ROCMFP4:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, kBM, BN, kBK, false,
                               false, false, RoutedF16Epilogue::InkSitu, true>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out_half, m, k, nullptr, row_group,
          situ_beta, situ_lb, w_expert_rows);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, kBM, BN, kBK,
                               false, false, false, RoutedF16Epilogue::InkSitu,
                               true>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out_half, m, k, nullptr, row_group,
          situ_beta, situ_lb, w_expert_rows);
      return true;
    case WeightType::kQ5_0_ROCMFP5: {
      const dim3 reg_grid(static_cast<unsigned int>((m + 127) / 128), n_tiles);
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_0_ROCMFP5, kBM,
                                              BN, kBK, false, false, true>),
                         reg_grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, nullptr, nullptr,
                         out_half, m, k, nullptr, row_group, 0.0f, 0.0f, 0);
      return true;
    }
    default:
      return false;
  }
}

bool RoutedF16SituRemapGemm(const void* w, WeightType type, const __half* x,
                            const std::int32_t* tiles, std::uint32_t n_tiles,
                            std::uint32_t tile_rows,
                            const std::int32_t* pad_bounds,
                            const std::int32_t* rows_in,
                            const std::int32_t* rows_out, __half* out_half,
                            std::size_t m, std::size_t k, hipStream_t stream,
                            int row_group, float situ_beta, float situ_lb,
                            std::size_t w_expert_rows) {
  if (w == nullptr || x == nullptr || tiles == nullptr || n_tiles == 0 ||
      pad_bounds == nullptr || rows_in == nullptr || rows_out == nullptr ||
      out_half == nullptr || m == 0 || m % 64 != 0 || k == 0 || k % 64 != 0) {
    return false;
  }
  switch (tile_rows) {
    case 16:
      return LaunchRoutedF16SituRemap<16>(
          w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out_half,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    case 48:
      return LaunchRoutedF16SituRemap<48>(
          w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out_half,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    case 64:
      return LaunchRoutedF16SituRemap<64>(
          w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out_half,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    case 128:
      return LaunchRoutedF16SituRemap<128>(
          w, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out, out_half,
          m, k, stream, row_group, situ_beta, situ_lb, w_expert_rows);
    default:
      return false;
  }
}

std::size_t RoutedF16PackedFp4Bytes(std::uint32_t n_experts, std::size_t rows,
                                    std::size_t k) {
  return static_cast<std::size_t>(n_experts) * rows * (k / 32) * 20U;
}

void* RoutedF16PackFp4(const void* w, WeightType type, std::uint32_t n_experts,
                       std::size_t src_expert_rows, std::size_t row_begin,
                       std::size_t rows, std::size_t k, int row_group,
                       hipStream_t stream) {
  const bool fast = type == WeightType::kQ4_0_ROCMFP4_FAST;
  if (w == nullptr || (type != WeightType::kQ4_0_ROCMFP4 && !fast) ||
      n_experts == 0 || rows == 0 || rows > 0xFFFFFFFFU || k == 0 ||
      k % 64 != 0 || row_begin + rows > src_expert_rows || row_group < 1 ||
      (row_group & (row_group - 1)) != 0) {
    return nullptr;
  }
  const int stride = fast ? 17 : 18;
  const std::size_t row_bytes = (k / 32) * static_cast<std::size_t>(stride);
  const std::size_t bytes = RoutedF16PackedFp4Bytes(n_experts, rows, k);
  void* dst = nullptr;
  if (hipMalloc(&dst, bytes) != hipSuccess) {
    return nullptr;
  }
  const std::size_t total =
      static_cast<std::size_t>(n_experts) * rows * (k / 32);
  hipLaunchKernelGGL(
      PackRoutedFp4Kernel, dim3(Blocks(total)), dim3(kThreads), 0, stream,
      static_cast<const std::uint8_t*>(w), static_cast<std::uint8_t*>(dst),
      static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(k / 32),
      row_bytes, stride, row_group, src_expert_rows, row_begin, total, fast);
  if (hipGetLastError() != hipSuccess) {
    (void)hipFree(dst);
    return nullptr;
  }
  return dst;
}

template<int BN, int kBM>
bool LaunchRoutedF16Packed(const void* packed, WeightType type, const __half* x,
                           const std::int32_t* tiles, std::uint32_t n_tiles,
                           const std::int32_t* pad_bounds,
                           const std::int32_t* rows_in,
                           const std::int32_t* rows_out,
                           const float* swiglu_gate, float* out,
                           __half* out_half, std::size_t m, std::size_t k,
                           hipStream_t stream) {
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ4_0_ROCMFP4:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, kBM, BN, 2, false,
                               false, true, RoutedF16Epilogue::SwiGLU, false,
                               false, true>),
          grid, dim3(kThreads), 0, stream, packed, x, tiles, pad_bounds,
          rows_in, rows_out, swiglu_gate, out, out_half, m, k, nullptr, 1, 0.0f,
          0.0f, 0);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, kBM, BN, 2,
                               false, false, true, RoutedF16Epilogue::SwiGLU,
                               false, false, true>),
          grid, dim3(kThreads), 0, stream, packed, x, tiles, pad_bounds,
          rows_in, rows_out, swiglu_gate, out, out_half, m, k, nullptr, 1, 0.0f,
          0.0f, 0);
      return true;
    case WeightType::kQ5_0_ROCMFP5:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_0_ROCMFP5, kBM,
                                              BN, 2, false, false, true>),
                         grid, dim3(kThreads), 0, stream, packed, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr, 1, 0.0f, 0.0f, 0);
      return true;
    default:
      return false;
  }
}

bool RoutedF16GemmPacked(const void* packed, WeightType type, const __half* x,
                         const std::int32_t* tiles, std::uint32_t n_tiles,
                         std::uint32_t tile_rows,
                         const std::int32_t* pad_bounds,
                         const std::int32_t* rows_in,
                         const std::int32_t* rows_out, const float* swiglu_gate,
                         float* out, __half* out_half, std::size_t m,
                         std::size_t k, hipStream_t stream, int bm) {
  if (packed == nullptr || m == 0 || k == 0 || k % 64 != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr) || (bm != 128 && bm != 256)) {
    return false;
  }
  switch (tile_rows) {
    case 64:
      // BM 256 at BN 64 exceeds the register path's LDS epilogue budget,
      // exactly as on the row-major register launch.
      if (bm == 256)
        return false;
      return LaunchRoutedF16Packed<64, 128>(
          packed, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, stream);
    case 128:
      if (bm == 256) {
        return LaunchRoutedF16Packed<128, 256>(
            packed, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out,
            swiglu_gate, out, out_half, m, k, stream);
      }
      return LaunchRoutedF16Packed<128, 128>(
          packed, type, x, tiles, n_tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, stream);
    default:
      return false;
  }
}

template<int BN, RoutedF16Epilogue kEpilogue, int kBM>
bool LaunchRoutedGatedF16Packed(
    const void* packed_gate, const void* packed_up, WeightType type,
    const __half* x, const std::int32_t* tiles, std::uint32_t n_tiles,
    const std::int32_t* pad_bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out, std::size_t m, std::size_t k,
    hipStream_t stream, float situ_beta, float situ_lb) {
  const dim3 grid(static_cast<unsigned int>((m + (kBM / 2 - 1)) / (kBM / 2)),
                  n_tiles);
  switch (type) {
    case WeightType::kQ4_0_ROCMFP4:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4, kBM, BN, 2, true,
                               false, false, kEpilogue, false, false, true>),
          grid, dim3(kThreads), 0, stream, packed_gate, x, tiles, pad_bounds,
          rows_in, rows_out, nullptr, nullptr, out, m, k, packed_up, 1,
          situ_beta, situ_lb, m);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, kBM, BN, 2, true,
                               false, false, kEpilogue, false, false, true>),
          grid, dim3(kThreads), 0, stream, packed_gate, x, tiles, pad_bounds,
          rows_in, rows_out, nullptr, nullptr, out, m, k, packed_up, 1,
          situ_beta, situ_lb, m);
      return true;
    case WeightType::kQ5_0_ROCMFP5:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ5_0_ROCMFP5, kBM, BN, 2, true,
                               false, false, kEpilogue>),
          grid, dim3(kThreads), 0, stream, packed_gate, x, tiles, pad_bounds,
          rows_in, rows_out, nullptr, nullptr, out, m, k, packed_up, 1,
          situ_beta, situ_lb, m);
      return true;
    default:
      return false;
  }
}

bool RoutedGatedF16GemmPacked(const void* packed_gate, const void* packed_up,
                              WeightType type, const __half* x,
                              const std::int32_t* tiles, std::uint32_t n_tiles,
                              const std::int32_t* pad_bounds,
                              const std::int32_t* rows_in,
                              const std::int32_t* rows_out, __half* out,
                              std::size_t m, std::size_t k, hipStream_t stream,
                              int bn, bool ink_situ, float situ_beta,
                              float situ_lb, int bm) {
  // The paired K loop has no tail: k % 256 (see RoutedGatedF16Gemm).
  if (packed_gate == nullptr || packed_up == nullptr || m == 0 || k == 0 ||
      k % 256 != 0 || n_tiles == 0 || out == nullptr ||
      (bm != 128 && bm != 256)) {
    return false;
  }
  if (type != WeightType::kQ4_0_ROCMFP4 &&
      type != WeightType::kQ4_0_ROCMFP4_FAST &&
      type != WeightType::kQ5_0_ROCMFP5) {
    return false;
  }
#define SUPERROC_ROUTED_PACKED_PAIR(BN_, EPILOGUE_, BM_)                    \
  LaunchRoutedGatedF16Packed<BN_, RoutedF16Epilogue::EPILOGUE_, BM_>(       \
      packed_gate, packed_up, type, x, tiles, n_tiles, pad_bounds, rows_in, \
      rows_out, out, m, k, stream, situ_beta, situ_lb)
  switch (bn) {
    case 64:
      if (ink_situ)
        return bm == 256 ? SUPERROC_ROUTED_PACKED_PAIR(64, InkSitu, 256)
                         : SUPERROC_ROUTED_PACKED_PAIR(64, InkSitu, 128);
      return bm == 256 ? SUPERROC_ROUTED_PACKED_PAIR(64, SwiGLU, 256)
                       : SUPERROC_ROUTED_PACKED_PAIR(64, SwiGLU, 128);
    case 128:
      if (ink_situ)
        return bm == 256 ? SUPERROC_ROUTED_PACKED_PAIR(128, InkSitu, 256)
                         : SUPERROC_ROUTED_PACKED_PAIR(128, InkSitu, 128);
      return bm == 256 ? SUPERROC_ROUTED_PACKED_PAIR(128, SwiGLU, 256)
                       : SUPERROC_ROUTED_PACKED_PAIR(128, SwiGLU, 128);
    default:
      return false;
  }
#undef SUPERROC_ROUTED_PACKED_PAIR
}

// Keep the separate four-tap convolution's F32 rounding order when its
// inputs come from the projection's LDS tile.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}

constexpr unsigned kSsmProjectionTileTokens = 32;

// The fused projection leaves each 32-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS. A
// thread takes four channels of a tile's three boundary tokens.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride) {
  const std::uint32_t c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const std::uint32_t t0 = blockIdx.y * kSsmProjectionTileTokens;
  if (c >= channels) {
    return;
  }
  float4 taps[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    taps[j] = *reinterpret_cast<const float4*>(w + (c + j) * 4);
  // Input rows t0 - 3 .. t0 + 2.
  float4 v[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int src = static_cast<int>(t0) - 3 + j;
    v[j] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (src < 0)
      v[j] = *reinterpret_cast<const float4*>(
          history + static_cast<std::size_t>(src + 3) * channels + c);
    else if (src < static_cast<int>(n_tokens))
      v[j] = *reinterpret_cast<const float4*>(
          qkv + static_cast<std::size_t>(src) * stride + c);
  }
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const std::uint32_t t = t0 + z;
    if (t >= n_tokens)
      break;
    *reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * channels +
                               c) = float4{
        SsmConv4Value(taps[0], v[z].x, v[z + 1].x, v[z + 2].x, v[z + 3].x),
        SsmConv4Value(taps[1], v[z].y, v[z + 1].y, v[z + 2].y, v[z + 3].y),
        SsmConv4Value(taps[2], v[z].z, v[z + 1].z, v[z + 2].z, v[z + 3].z),
        SsmConv4Value(taps[3], v[z].w, v[z + 1].w, v[z + 2].w, v[z + 3].w)};
  }
}

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  float theta;
  float eps;
  const qwen::vision::DeviceRope* rope;
};

/// Dense F16 WMMA GEMM over Q8_0 or F16 weights: block = BM rows x BN tokens,
/// BK 32-element K blocks per LDS stage, waves = WM row groups x WN token
/// groups. The codes are dequantized to F16 once per stage as they are
/// committed to LDS (magic-number F16 construction, exact for a Q8_0 code),
/// and the activations are F16 rows [batch][k], so the matrix cores
/// accumulate in F32 with no per-block scaling. SSM waves retain their
/// decoded weight rows in registers instead of staging them in LDS. F16 weights
/// skip decoding and use the same ordered K16 products. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, bool kHcMix = false,
         unsigned kSsmConv = 0, bool kAttention = false,
         bool kHalfWeights = false, bool kBf16 = false, bool kStrided = false,
         bool kFixedOrder = false, bool kReg90 = false, bool kInvRms = false>
__launch_bounds__(256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    const __half* xn = nullptr, __half* mixed_half = nullptr,
    void* mixed_q8 = nullptr, const float* conv_w = nullptr,
    float* conv_out = nullptr, AttentionProjectionOutput attention = {},
    std::uint32_t checkpoint_tokens = 0, std::size_t input_stride = 0,
    std::uint32_t order = 0, const void* res16 = nullptr,
    const float* inv_rms = nullptr, const float* gamma = nullptr,
    const float* block = nullptr, const float* defer_w = nullptr,
    const __half* block_half = nullptr) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(!(kBf16 && kHalfWeights));
  // 16-bit weight rows staged as they are: F16, or BF16 with BF16
  // activations.
  constexpr bool kRawWeights = kHalfWeights || kBf16;
  constexpr bool kRegisterWeights = kSsmConv != 0 || kReg90;
  // The plain projections may store F16 rows, through `mixed_half`; the row
  // count is then a multiple of 32.
  constexpr bool kHalfRows = !kHcMix && kSsmConv == 0 && !kAttention && !kBf16;
  static_assert(!kRegisterWeights ||
                (BM == 256 && BK == 2 && WM == 8 && WN == 1));
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * ((kRegisterWeights ? 0 : BM) + BN) * 4;
  constexpr int kTransposeChunks = 8 *
                                   (kSsmConv ? kSsmProjectionTileTokens : 16) *
                                   36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(
      s_lds + (kRegisterWeights ? 0 : BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  // Rows at a power-of-two pitch meet in the same memory channel, so wide
  // inputs may be padded: input_stride is the pitch of x, or of mixed_half
  // when this projection also writes the mix. Zero means packed.
  const std::size_t x_pitch = !kHcMix && input_stride != 0 ? input_stride : k;
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);
  // The BF16 form has no checkpoint: that argument is its weight row pitch
  // in elements, zero for packed rows.
  const std::size_t weight_pitch =
      kBf16 && checkpoint_tokens != 0
          ? std::size_t{checkpoint_tokens} * 2
          : static_cast<std::size_t>(num_kb) * (kRawWeights ? 64 : 34);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  // Launch order (GridTile); every dot product keeps its K order. The
  // library's BF16 token map below reads blockIdx.x itself: grid order only.
  constexpr bool kLibraryTokens = kBf16 && !kFixedOrder;
  unsigned row_tile = 0;
  unsigned tok_tile = 0;
  GridTile(kLibraryTokens ? 0u : order, &row_tile, &tok_tile);
  const int r_block = static_cast<int>(row_tile) * BM;
  const int t_block = static_cast<int>(tok_tile) * BN;
  // BF16 replaces a library GEMM whose 32-token tile g starts its K loop
  // (g % 4) * 4 blocks in and wraps. A block takes the four tiles of one
  // rotation class, one per token wave, so every dot product keeps the
  // library's order.
  // The tiles are counted from the start of the text: `order` holds how many
  // tokens the first one lies before the pass. Those have no input and are not
  // stored, and a token's order stays its own in every pass that reads it.
  const int bf16_class = kLibraryTokens ? static_cast<int>(blockIdx.x % 4) : 0;
  const int before = kLibraryTokens ? static_cast<int>(order) : 0;
  // kFixedOrder: every token starts its K loop at block 0, so a token's
  // result does not depend on its place in the batch.
  const int k_rotation = kLibraryTokens ? (bf16_class * 4) % num_kb : 0;
  const auto token_of = [&](int local) {
    if constexpr (kLibraryTokens) {
      static_assert(BN == 128 && WN == 4);
      return (static_cast<int>(blockIdx.x / 4) * 512) + (bf16_class * 32) +
             ((local / 32) * 128) + (local % 32) - before;
    } else {
      return t_block + local;
    }
  };
  const auto rotate = [&](int kb) {
    const int r = kb + k_rotation;
    return r >= num_kb ? r - num_kb : r;
  };

  // SSM thread tid owns row tid and K block p of the stage. Other paths
  // use row (p*256+tid)/BK and K block (p*256+tid)%BK; rows past m read
  // the last row with a zero scale.
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (kRegisterWeights ? tid : idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] =
        w_bytes + static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                      weight_pitch;
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = token_of(idx / BK);
    const bool read = !kLibraryTokens || t >= 0;
    b_ptr[p] = idx < kBUnits && read && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) * x_pitch)
                   : nullptr;
  }
  uint4 a_codes[kAPer][2];
  uint4 a_half[kRawWeights ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  uint4 b_data[kBPer][4];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (kRegisterWeights ? p : (((p * 256) + tid) % BK));
      const bool live = a_live[p] && kb < num_kb;
      if constexpr (kRawWeights) {
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(rotate(kb)) * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          a_half[p][c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      } else {
        const std::uint8_t* blk =
            a_ptr[p] +
            (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * 34);
        a_d[p] = live ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&a_codes[p][0], blk + 2, 16);
        __builtin_memcpy(&a_codes[p][1], blk + 18, 16);
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src =
            reinterpret_cast<const uint4*>(b_ptr[p] + (rotate(kb) * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  // Preserve this stage's rounded fragments before prefetch overwrites
  // the raw Q8 codes. Each SSM wave owns both of its 16-row output tiles.
  v16h own_a_lo[BK];
  v16h own_a_hi[BK];
  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      if constexpr (kRawWeights) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = a_half[p][c];
      } else {
        // Q8_0 codes are signed; flipping the sign bit carries q + 128, which
        // the 1152 magic takes back out.
        const std::uint32_t words[8] = {
            a_codes[p][0].x, a_codes[p][0].y, a_codes[p][0].z, a_codes[p][0].w,
            a_codes[p][1].x, a_codes[p][1].y, a_codes[p][1].z, a_codes[p][1].w};
        const __half2 scale2 = __half2half2(
            __builtin_bit_cast(__half, static_cast<std::uint16_t>(a_d[p])));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
        if constexpr (kRegisterWeights) {
          __builtin_memcpy(&own_a_lo[p], &h[0], 32);
          __builtin_memcpy(&own_a_hi[p], &h[8], 32);
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint4 v;
            __builtin_memcpy(&v, &h[4 * c], 16);
            s_a[kk][row][swizzle(row, c)] = v;
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = b_data[p][c];
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
  // Separate K16 chains reduce FP32 accumulation error for the sensitive
  // unquantized router/gate projections, with the same order in every chunk.
  v8f acc_high[kHalfWeights ? kWaveRowTiles : 1]
              [kHalfWeights ? kWaveTokTiles : 1]{};
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  // Keep full tiles free of per-K bounds branches. The wide SSM paths can
  // omit whole 16-token subtiles in their final partial tile while retaining
  // the original WMMA order for every live output. One launch preserves
  // weight reuse between neighboring token tiles.
  const auto accumulate = [&]<bool partial>() {
    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      commit_stage();
      __syncthreads();
      if (kb0 + BK < num_kb) {
        fetch_stage(kb0 + BK);
      }
      // Keeps the next stage's loads ahead of the matrix work: scheduled
      // freely, the compiler sinks them below it and the commit waits on
      // the full memory latency.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int kb = 0; kb < BK; ++kb) {
        // The fixed-order tiles hold 8 or 16 result vectors, the 64-token
        // form with register weights 8 and its weight rows. Free to move the
        // fragment reads, the compiler gathers those of the next K block and
        // the next token tile above the products in flight, runs out of
        // vector registers and keeps results in memory. One step at a time
        // fits.
        constexpr bool kStepwise =
            (kBf16 && kFixedOrder) || (kReg90 && BN == 64 && !kInvRms);
        if constexpr (kStepwise) {
          if (kb != 0)
            __builtin_amdgcn_sched_barrier(0);
        }
        v16h a_lo[kWaveRowTiles];
        v16h a_hi[kWaveRowTiles];
        if constexpr (kRegisterWeights) {
          using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
          const v8u own_lo = __builtin_bit_cast(v8u, own_a_lo[kb]);
          const v8u own_hi = __builtin_bit_cast(v8u, own_a_hi[kb]);
          v8u peer_lo;
          v8u peer_hi;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            peer_lo[q] = XorLane(own_lo[q], 16);
            peer_hi[q] = XorLane(own_hi[q], 16);
          }
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            a_lo[i] = __builtin_bit_cast(v16h, half_id == i ? own_lo : peer_lo);
            a_hi[i] = __builtin_bit_cast(v16h, half_id == i ? own_hi : peer_hi);
          }
        } else {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
            uint4 c[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              c[q] = s_a[kb][row][swizzle(row, q)];
            }
            __builtin_memcpy(&a_lo[i], &c[0], 32);
            __builtin_memcpy(&a_hi[i], &c[2], 32);
          }
        }
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
          if constexpr (partial) {
            const int first = token_of(((wave_tok * kWaveTokTiles) + j) * 16);
            if (first >= static_cast<int>(batch) ||
                (kLibraryTokens && first + 16 <= 0))
              continue;
          }
          if constexpr (kStepwise) {
            if (j != 0)
              __builtin_amdgcn_sched_barrier(0);
          }
          const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            c[q] = s_b[kb][t][swizzle(t, q)];
          }
          v16h b_lo;
          v16h b_hi;
          __builtin_memcpy(&b_lo, &c[0], 32);
          __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            if constexpr (kBf16) {
              // One K16 chain in K order, as the library GEMM it replaces.
              acc[i][j] = WmmaBf16(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = WmmaBf16(a_hi[i], b_hi, acc[i][j]);
            } else if constexpr (kHalfWeights) {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc_high[i][j] = Wmma(a_hi[i], b_hi, acc_high[i][j]);
            } else {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
            }
          }
        }
      }
      __syncthreads();
    }
  };
  if constexpr (kSsmConv != 0 || kStrided) {
    if (t_block + BN <= batch)
      accumulate.template operator()<false>();
    else
      accumulate.template operator()<true>();
  } else {
    accumulate.template operator()<false>();
  }

  if constexpr (kHalfWeights) {
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j)
        acc[i][j] += acc_high[i][j];
    }
  }

  if constexpr (kAttention) {
    static_assert(BM == 256 && BN == 128 && WM == 8 && WN == 1);
    static_assert(!kHcMix && !kSsmConv);
    constexpr unsigned stride = 36, dim = 256, kvwidth = 512;
    // One tile per head: [query | gate] of every query head, then two key and
    // two value heads.
    const unsigned query_tiles = static_cast<unsigned>(m) / 256 - 4;
    const unsigned width = query_tiles / 2 * dim;
    float* scratch = reinterpret_cast<float*>(s_lds);
    float* tile = scratch + wave_id * 16 * stride;
    const unsigned projection_head = r_block / 256;
    const bool query =
        projection_head < query_tiles && (projection_head % 2) == 0;
    const bool key =
        projection_head >= query_tiles && projection_head < query_tiles + 2;
    const bool gate =
        projection_head < query_tiles && (projection_head % 2) == 1;
    const unsigned head = projection_head < query_tiles ? projection_head / 2
                                                        : projection_head % 2;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
        tile[sub_lane * stride + 16 + 2 * l + half_id] = acc[1][j][l];
      }
      __syncthreads();
#pragma unroll
      for (unsigned phase = 0; phase < 2; ++phase) {
        // One wave handles a token, emulating its original eight-wave norm.
        const unsigned tok_local = wave_id * 2 + phase;
        const std::size_t tok = t_block + j * 16 + tok_local;
        if (tok < batch) {
          float v[8];
#pragma unroll
          for (unsigned c = 0; c < 8; ++c)
            v[c] = scratch[(c * 16 + tok_local) * stride + lane_id];
          if (query || key) {
            float total = 0.0F;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              // Match the separate norm: round each square and each wave sum
              // before accumulating the eight partials in their original order.
              float sq = v[c] * v[c];
              asm volatile("" : "+v"(sq));
              float ss = WaveSum(sq);
              asm volatile("" : "+v"(ss));
              total += ss;
              asm volatile("" : "+v"(total));
            }
            const float scale = rsqrtf(total / 256.0F + attention.eps);
            const float* gamma = query ? attention.q_gamma : attention.k_gamma;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              v[c] = v[c] * scale;
              asm volatile("" : "+v"(v[c]));
              v[c] = v[c] * gamma[c * 32 + lane_id];
              asm volatile("" : "+v"(v[c]));
            }
            const float freq = powf(
                attention.theta, -2.0F * static_cast<float>(lane_id) / 64.0F);
            float sn = 0.0F, cs = 0.0F;
            sincosf(qwen::vision::RopePosition(
                        attention.rope, *attention.position + tok, lane_id) *
                        freq,
                    &sn, &cs);
            const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
            const float hi = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
            v[0] = lo;
            v[1] = hi;
          }
#pragma unroll
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned col = c * 32 + lane_id;
            if (query)
              attention.query[tok * width + head * dim + col] = v[c];
            else if (gate)
              attention.gate[tok * width + head * dim + col] = v[c];
            else if (key)
              attention.keys[std::size_t(*attention.position + tok) * kvwidth +
                             head * dim + col] = __float2half_rn(v[c]);
            else
              attention
                  .values[std::size_t(*attention.position + tok) * kvwidth +
                          head * dim + col] = __float2half_rn(v[c]);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  if constexpr (kHcMix) {
    static_assert(BM == 256 &&
                  ((BN == 128 && BK == 1 && WM == 4 && WN == 2) ||
                   ((BN == 128 || BN == 64) && BK == 2 && WM == 8 && WN == 1)));
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
    const std::size_t half_pitch = input_stride != 0 ? input_stride : hidden;
    // A half-wave writes all 64 hidden values of one token per step; the
    // norm rows of the next step are loaded while this step's gates cross
    // LDS, so each step does not wait on a full memory round trip.
    const unsigned token_in_tile = tid / (kHiddenTile / 4);
    const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
    const std::size_t h = r_block / 4 + h_local;
    const auto token_at = [&](int j, int token_group) {
      return t_block + (token_group * kWaveTokTiles + j) * 16 + token_in_tile;
    };
    float4 xn_rows[2][4];
    // The mixer has no checkpoint; this argument is the space between its
    // norm rows (one more argument would cost another form spills).
    const std::size_t norm_pitch = m + checkpoint_tokens;
    const auto load_xn = [&](int j, int token_group, float4(&rows)[4]) {
      const std::size_t token = token_at(j, token_group);
      if (token < batch) {
        if constexpr (kInvRms) {
          const auto* bits = static_cast<const Bf16Bits*>(res16);
          const bool deferred = defer_w != nullptr;
          float4 b{0.0F, 0.0F, 0.0F, 0.0F};
          if (deferred && block_half != nullptr)
            b = Load4(block_half + token * hidden + h);
          else if (deferred)
            b = *reinterpret_cast<const float4*>(block + token * hidden + h);
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            float4 r = LoadRes4(bits + token * m + stream * hidden + h);
            const float sc = inv_rms[token * 4 + stream];
            const float4 gm =
                *reinterpret_cast<const float4*>(gamma + stream * hidden + h);
            // A deferred combine normalized res + block * w and did not store
            // that sum. The stored residual uses the rounded value directly.
            if (deferred) {
              const float ws = defer_w[token * 4 + stream];
              r = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                         r.w + b.w * ws};
              rows[stream] = float4{r.x * sc * gm.x, r.y * sc * gm.y,
                                    r.z * sc * gm.z, r.w * sc * gm.w};
            } else {
              rows[stream] = float4{__fmul_rn(r.x, __fmul_rn(gm.x, sc)),
                                    __fmul_rn(r.y, __fmul_rn(gm.y, sc)),
                                    __fmul_rn(r.z, __fmul_rn(gm.z, sc)),
                                    __fmul_rn(r.w, __fmul_rn(gm.w, sc))};
            }
          }
        } else {
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream)
            rows[stream] = Load4(xn + token * norm_pitch + stream * hidden + h);
        }
      }
    };
    load_xn(0, 0, xn_rows[0]);
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        const int step = j * WN + token_group;
        if (step + 1 < kWaveTokTiles * WN) {
          const int next = step + 1;
          load_xn(next / WN, next % WN, xn_rows[next % 2]);
        }
        const float4(&rows)[4] = xn_rows[step % 2];
        if (wave_tok == token_group) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
              gates[(row % 4) * kPlane + sub_lane * kStreamStride + row / 4] =
                  acc[i][j][l];
            }
          }
        }
        __syncthreads();
        // The stream planes are padded to avoid the gate transpose's LDS
        // bank conflicts.
        const std::size_t token = token_at(j, token_group);
        if (token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
            const float4 v = rows[stream];
            // Preserve the separate mixer's F32 FMA rounding.
            value.x = __fmaf_rn(v.x, SigmoidF(g[0]), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g[1]), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g[2]), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g[3]), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
          if (y != nullptr)
            *reinterpret_cast<float4*>(y + token * hidden + h) = value;
          if (mixed_half != nullptr) {
            *reinterpret_cast<__half2*>(mixed_half + token * half_pitch + h) =
                __floats2half2_rn(value.x, value.y);
            *reinterpret_cast<__half2*>(mixed_half + token * half_pitch + h +
                                        2) =
                __floats2half2_rn(value.z, value.w);
          }
          if (mixed_q8 != nullptr) {
            float max_abs = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                                  fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
              max_abs = fmaxf(max_abs, XorLane(max_abs, off));
            }
            const float d = max_abs / 127.0F;
            const float id = d != 0.0F ? 1.0F / d : 0.0F;
            const auto q0 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.x * id))));
            const auto q1 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.y * id))));
            const auto q2 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.z * id))));
            const auto q3 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.w * id))));
            const unsigned pos = h % 32;
            auto* tile = Q8ActTile(mixed_q8, hidden / 32,
                                   token / kQ8ActTileTokens, h / 32);
            const std::size_t tl = token % kQ8ActTileTokens;
            *reinterpret_cast<unsigned*>(tile + (pos >> 4) * 256 + tl * 16 +
                                         (pos & 15)) =
                q0 | q1 << 8 | q2 << 16 | q3 << 24;
            if (pos == 0) {
              *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                        tl * sizeof(float)) = d;
            }
          }
        }
        __syncthreads();
      }
    }
    return;
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  // Pair token tiles for SSM: half as many convolutions cross a tile edge.
  // The larger transpose still fits the projection's existing LDS allocation.
  constexpr unsigned kOutputTokens = kSsmConv ? kSsmProjectionTileTokens : 16;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // scratch[token][row], with 32 output rows per token.
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + (2 * l) +
                       half_id] = acc[i][j + group][l];
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                       (2 * l) + half_id] = acc[i + 1][j + group][l];
        }
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 = static_cast<std::size_t>(
          token_of(((wave_tok * kWaveTokTiles) + j) * 16));
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
        const int tok_l = (lane_id >> 1) + group * 16;
        const int row_l = (lane_id & 1) * 16;
        const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
        const auto* src = reinterpret_cast<const float4*>(
            tile_scratch + (tok_l * kOutputStride) + row_l);
        if constexpr (kSsmConv != 0) {
          static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 &&
                        WN == 1);
          static_assert(!kHcMix);
          constexpr std::uint32_t channels = kSsmConv;
          if (tok < batch) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const unsigned row = r0 + row_l + v * 4;
              if (row >= m)
                continue;
              const float4 current = src[v];
              if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                  tok + 3 >= batch ||
                  (tok < checkpoint_tokens && tok + 3 >= checkpoint_tokens)) {
                *reinterpret_cast<float4*>(y + tok * m + row) = current;
              }
              if (row < channels && tok_l >= 3) {
                const float4 x0 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 3) * kOutputStride + row_l + v * 4);
                const float4 x1 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 2) * kOutputStride + row_l + v * 4);
                const float4 x2 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 1) * kOutputStride + row_l + v * 4);
                const float4 w0 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
                const float4 w1 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
                const float4 w2 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
                const float4 w3 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
                const float4 value{
                    SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                    SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                    SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                    SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
                *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                    value;
              }
            }
          }
        } else {
          if (kHalfRows && mixed_half != nullptr) {
            // F16 result rows: half the bytes for the one combine that reads
            // them. A value past F16's range is held at its largest number.
            if (tok < batch) {
              auto* const half = mixed_half + tok * m + r0 + row_l;
#pragma unroll
              for (int q = 0; q < 4; ++q)
                StoreHalf4(half + q * 4, src[q]);
            }
          } else if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
            auto* dst = reinterpret_cast<float4*>(
                y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              dst[q] = src[q];
            }
          } else if (tok < batch) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
              const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
              if (r < m) {
                y[(tok * m) + r] =
                    tile_scratch[(tok_l * kOutputStride) + row_l + q];
              }
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, std::uint32_t rows,
                      std::uint32_t cols, std::size_t input_stride) {
  // 24 query heads at hidden 2560 or 16 at hidden 2048, two key/value heads.
  const bool wide = rows == 13312 && cols == 2560;
  const bool narrow = rows == 9216 && cols == 2048;
  if (!(wide || narrow) || n_tokens < kF16WideRows || weights == nullptr ||
      input == nullptr || q_gamma == nullptr || k_gamma == nullptr ||
      query == nullptr || gate == nullptr || keys == nullptr ||
      values == nullptr || position == nullptr)
    return false;
  const AttentionProjectionOutput output{q_gamma, k_gamma,  query, gate, keys,
                                         values,  position, theta, eps,  rope};
  const dim3 grid((n_tokens + 127) / 128, rows / 256);
  if (narrow) {
    // Decoded weights stay in registers, two K blocks per LDS stage; the K
    // order is the same.
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, false, 0, true,
                                           false, false, false, false, true>),
                       grid, dim3(kThreads), 0, stream, weights, input, nullptr,
                       n_tokens, rows, cols, nullptr, nullptr, nullptr, nullptr,
                       nullptr, output, 0U, input_stride, 4U);
    return true;
  }
  // One 256-row tile per query, gate, key or value head (52), in token-group
  // launch order. One K block per LDS stage halves the stage to 24 KB, so
  // three blocks share a WGP instead of two (7.8 to 7.3 ms at 4,096 tokens);
  // the K order is unchanged.
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<256, 128, 1, 8, 1, false, false, true>), grid,
      dim3(kThreads), 0, stream, weights, input, nullptr, n_tokens, rows, cols,
      nullptr, nullptr, nullptr, nullptr, nullptr, output, 0U, input_stride,
      1U);
  return true;
}

// "1", "2" or "3". Bit 1 is the 2048 x 512 down; bit 2 is the mixer projection.
namespace {
unsigned Q4F16Bk2Mode() {
  static const unsigned mode = [] {
    const char* p = std::getenv("SUPERROC_Q4_F16BK2");
    const unsigned m = (p != nullptr && p[0] >= '1' && p[0] <= '3' && !p[1])
                           ? static_cast<unsigned>(p[0] - '0')
                           : 0U;
    if (m != 0)
      std::fprintf(stderr, "SUPERROC_Q4_F16BK2 mode=%u\n", m);
    return m;
  }();
  return mode;
}
}  // namespace

bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  std::uint32_t order, const void* res16, const float* inv_rms,
                  const float* gamma, const float* block, const float* defer_w,
                  std::size_t half_pitch, const __half* block_half,
                  std::size_t xn_pitch) {
  const bool rebuild =
      xn == nullptr && res16 != nullptr && inv_rms != nullptr &&
      gamma != nullptr &&
      (defer_w != nullptr) == (block != nullptr || block_half != nullptr);
  if (xn_pitch == 0)
    xn_pitch = std::size_t{4} * hidden;
  // Spaced norm rows: the 2560-wide profile only.
  if (xn_pitch != std::size_t{4} * hidden &&
      (hidden != 2560 || rebuild || xn_pitch < std::size_t{4} * hidden ||
       xn_pitch % 4 != 0)) {
    return false;
  }
  const auto norm_space =
      static_cast<std::uint32_t>(xn_pitch - std::size_t{4} * hidden);
  if (n_tokens < 96 ||
      !((hidden == 2560 && rank == 320) || (hidden == 2048 && rank == 256)) ||
      up == nullptr || low_rank == nullptr || (xn == nullptr && !rebuild) ||
      (rebuild && inject_w != nullptr) ||
      (mixed == nullptr && mixed_half == nullptr && mixed_q8 == nullptr) ||
      (inject_w != nullptr && inject == nullptr)) {
    return false;
  }
  const dim3 grid((n_tokens + 127) / 128, 4 * hidden / 256);
  // One token tile walks all row tiles upward by default, so each token's
  // norm rows are read, and its mixed rows written, as whole rows by
  // neighbouring blocks (the backward walk costs 6 % at 2048 wide).
  if (order == kTokGroupDefault)
    order = 1 | kTokGroupUpward;
  static const unsigned mode90 = [] {
    const auto* p = std::getenv("SUPERROC_Q4_HC90");
    return p && p[0] >= '1' && p[0] <= '3' && !p[1] ? unsigned(*p - '0') : 0U;
  }();
  if (mode90 && hidden == 2048 && rank == 256 && n_tokens >= 96) {
    static const bool noted = [] {
      std::fprintf(stderr, "Q4_HC90 mode=%u\n", mode90);
      return true;
    }();
    (void)noted;
    const dim3 alt(
        (n_tokens + (mode90 == 1 ? 127 : 63)) / (mode90 == 1 ? 128 : 64),
        4 * hidden / 256);
    if (mode90 == 1) {
      if (rebuild) {
        hipLaunchKernelGGL(
            (DenseF16GEMMKernel<256, 128, 2, 8, 1, true, false, false, false,
                                false, false, false, true, true>),
            alt, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
            4 * hidden, rank, nullptr, mixed_half, mixed_q8, nullptr, nullptr,
            AttentionProjectionOutput{}, 0U, half_pitch, order, res16, inv_rms,
            gamma, block, defer_w, block_half);
      } else {
        hipLaunchKernelGGL(
            (DenseF16GEMMKernel<256, 128, 2, 8, 1, true, false, false, false,
                                false, false, false, true>),
            alt, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
            4 * hidden, rank, xn, mixed_half, mixed_q8, nullptr, nullptr,
            AttentionProjectionOutput{}, 0U, half_pitch, order);
      }
    } else if (mode90 == 2) {
      if (rebuild) {
        hipLaunchKernelGGL(
            (DenseF16GEMMKernel<256, 64, 2, 8, 1, true, false, false, false,
                                false, false, false, true, true>),
            alt, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
            4 * hidden, rank, nullptr, mixed_half, mixed_q8, nullptr, nullptr,
            AttentionProjectionOutput{}, 0U, half_pitch, order, res16, inv_rms,
            gamma, block, defer_w, block_half);
      } else {
        hipLaunchKernelGGL(
            (DenseF16GEMMKernel<256, 64, 2, 8, 1, true, false, false, false,
                                false, false, false, true>),
            alt, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
            4 * hidden, rank, xn, mixed_half, mixed_q8, nullptr, nullptr,
            AttentionProjectionOutput{}, 0U, half_pitch, order);
      }
    } else if (mode90 == 3) {
      if (rebuild) {
        hipLaunchKernelGGL(
            (DenseF16GEMMKernel<256, 64, 2, 8, 1, true, false, false, false,
                                false, false, false, false, true>),
            alt, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
            4 * hidden, rank, nullptr, mixed_half, mixed_q8, nullptr, nullptr,
            AttentionProjectionOutput{}, 0U, half_pitch, order, res16, inv_rms,
            gamma, block, defer_w, block_half);
      } else {
        hipLaunchKernelGGL(
            (DenseF16GEMMKernel<256, 64, 2, 8, 1, true, false, false, false,
                                false, false, false, false>),
            alt, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
            4 * hidden, rank, xn, mixed_half, mixed_q8, nullptr, nullptr,
            AttentionProjectionOutput{}, 0U, half_pitch, order);
      }
    }
  } else if ((Q4F16Bk2Mode() & 2u) != 0) {
    // Two K blocks per stage, eight row waves. Each step still walks K in
    // order, so every mixed row keeps its accumulation.
    if (rebuild) {
      hipLaunchKernelGGL(
          (DenseF16GEMMKernel<256, 128, 2, 8, 1, true, false, false, false,
                              false, false, false, false, true>),
          grid, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
          4 * hidden, rank, nullptr, mixed_half, mixed_q8, nullptr, nullptr,
          AttentionProjectionOutput{}, 0U, half_pitch, order, res16, inv_rms,
          gamma, block, defer_w, block_half);
    } else {
      hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, true>), grid,
                         dim3(kThreads), 0, stream, up, low_rank, mixed,
                         n_tokens, 4 * hidden, rank, xn, mixed_half, mixed_q8,
                         nullptr, nullptr, AttentionProjectionOutput{},
                         norm_space, half_pitch, order);
    }
  } else if (rebuild) {
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<256, 128, 1, 4, 2, true, false, false, false, false,
                            false, false, false, true>),
        grid, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
        4 * hidden, rank, nullptr, mixed_half, mixed_q8, nullptr, nullptr,
        AttentionProjectionOutput{}, 0U, half_pitch, order, res16, inv_rms,
        gamma, block, defer_w, block_half);
  } else {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, true>), grid,
                       dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
                       4 * hidden, rank, xn, mixed_half, mixed_q8, nullptr,
                       nullptr, AttentionProjectionOutput{}, norm_space,
                       half_pitch, order);
  }
  if (inject_w != nullptr) {
    const dim3 inject_grid(HcInjectPartsVec4(hidden), n_tokens);
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<false>), inject_grid,
                       dim3(kThreads), 0, stream, xn, nullptr, inject_w,
                       nullptr, nullptr, nullptr, inject, hidden, xn_pitch);
  }
  return true;
}

bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, std::size_t input_stride) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  // Wide batches reuse each staged fragment across twice the rows and
  // tokens (router 0.61 to 0.52 ms, GDN alpha/beta 0.14 to 0.09 ms at 4,096
  // tokens). Every output keeps its two K16 chains in K order.
  if (batch >= kF16WideRows) {
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<128, 128, 2, 2, 4, false, false, false, true>),
        dim3((batch + 127) / 128, (m + 127) / 128), dim3(kThreads), 0, stream,
        w, x, out, batch, m, k, nullptr, nullptr, nullptr, nullptr, nullptr,
        AttentionProjectionOutput{}, 0, input_stride, 1u);
    return true;
  }
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<64, 64, 2, 2, 4, false, false, false, true>),
      dim3((batch + 63) / 64, (m + 63) / 64), dim3(kThreads), 0, stream, w, x,
      out, batch, m, k, nullptr, nullptr, nullptr, nullptr, nullptr,
      AttentionProjectionOutput{}, 0, input_stride);
  return true;
}

bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream,
                   bool fixed_order, std::size_t input_stride,
                   std::uint32_t weight_stride, std::uint64_t position) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0 ||
      (weight_stride != 0 && (!fixed_order || weight_stride < k)))
    return false;
  if (fixed_order) {
    // The tile only decides how often a fragment is staged; every output
    // keeps its one chain in K order. Larger tiles for more rows (8,192 x
    // 2,048 at 8,192 tokens: 43 ms with 64-row tiles).
#define SUPERROC_BF16_TILE(BM, BK, WM, WN)                                     \
  hipLaunchKernelGGL(                                                          \
      (DenseF16GEMMKernel<BM, 128, BK, WM, WN, false, 0U, false, false, true,  \
                          false, true>),                                       \
      dim3((batch + 127) / 128, (m + BM - 1) / BM), dim3(kThreads), 0, stream, \
      w, static_cast<const __half*>(x), out, batch, m, k, nullptr, nullptr,    \
      nullptr, nullptr, nullptr, AttentionProjectionOutput{}, weight_stride,   \
      input_stride, 2U)
    if (m >= 256)
      SUPERROC_BF16_TILE(256, 1, 4, 2);
    else if (m > 64)
      SUPERROC_BF16_TILE(128, 2, 2, 4);
    else
      SUPERROC_BF16_TILE(64, 2, 2, 4);
#undef SUPERROC_BF16_TILE
    return true;
  }
  // The library's token map reads packed rows.
  if (input_stride != 0 && input_stride != k)
    return false;
  // Four blocks, one per K rotation class, cover each 512 tokens. The classes
  // repeat every 128 tokens of the text.
  const auto before = static_cast<std::uint32_t>(position % 128);
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<64, 128, 2, 2, 4, false, false, false, false, true>),
      dim3(((before + batch + 511) / 512) * 4, (m + 63) / 64), dim3(kThreads),
      0, stream, w, static_cast<const __half*>(x), out, batch, m, k, nullptr,
      nullptr, nullptr, nullptr, nullptr, AttentionProjectionOutput{}, 0U, 0U,
      before);
  return true;
}

bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  std::size_t input_stride, std::uint32_t order,
                  __half* out_half) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  if (out_half != nullptr && m % 32 != 0)
    return false;
  // Pairs of token tiles walk the row tiles by default (GridTile; Qwen4's
  // shared-expert down 2048 x 512: 0.30 ms at 4,096 rows, as the row-group
  // order, against 0.32 ms for single tiles).
  if (order == kTokGroupDefault)
    order = 2;
  if (input_stride != 0 && (input_stride < k || input_stride % 8 != 0))
    return false;
  if (input_stride != 0 && input_stride != k && k != 2048 && k != 2560) {
    const bool ssm_out = (m == 2560 && k == 6144) || (m == 2048 && k == 4096);
    if (batch < kF16WideRows || !ssm_out)
      return false;
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, false, false,
                                           false, false, false, true>),
                       dim3((batch + 127) / 128, (m + 255) / 256),
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       nullptr, out_half, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, 0, input_stride, order);
    return true;
  }
  // The same tile plan as the W8A8 route: a 128-token macro tile for wide
  // batches, 64-row tiles for narrow projections, 64 tokens below 96.
  constexpr int kBM = 128;
  const auto launch = [&](auto kernel_fn, dim3 grid) {
    hipLaunchKernelGGL(kernel_fn, grid, dim3(kThreads), 0, stream, w, x, out,
                       batch, m, k, nullptr, out_half, nullptr, nullptr,
                       nullptr, AttentionProjectionOutput{}, 0U, input_stride,
                       order, nullptr, nullptr, nullptr, nullptr, nullptr,
                       nullptr);
  };
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    launch(DenseF16GEMMKernel<kNarrowBM, kBN, 2, 2, 4>,
           dim3(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM)));
  } else if (batch >= 96) {
    // 64 x 64 wave tiles: half the LDS fragment bytes per matrix product
    // of the 32 x 64 tile (the F16 fragments are twice the int8 ones).
    constexpr int kWideBM = 256;
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kWideBM - 1) / kWideBM));
    if (batch >= kF16WideRows && ((m == 2560 && k == 6144) ||
                                  ((m == 16384 || m == 13312) && k == 2560) ||
                                  ((m == 12288 || m == 9216) && k == 2048))) {
      // Eight row-wave groups reuse each weight fragment across the token
      // tile and keep fewer weight fragments live. K accumulation is
      // unchanged.
      launch(DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1>, grid);
    } else if ((Q4F16Bk2Mode() & 1u) != 0 && batch >= kF16WideRows &&
               m == 2048 && k == 512) {
      // Same eight-by-one tile: two K blocks per step, same K order.
      launch(DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1>, grid);
    } else {
      launch(DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2>, grid);
    }
  } else {
    constexpr int kBN = 64;
    launch(DenseF16GEMMKernel<kBM, kBN, 4, 4, 2>,
           dim3(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                static_cast<unsigned int>((m + kBM - 1) / kBM)));
  }
  return true;
}

bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, std::uint32_t checkpoint_tokens,
                     std::uint32_t order, std::size_t input_stride) {
  const bool wide = m == 16384 && k == 2560 && channels == 10240;
  const bool narrow = m == 12288 && k == 2048 && channels == 8192;
  if (n_tokens < kF16WideRows || !(wide || narrow) || kernel != kSsmConvTaps) {
    return false;
  }
  // Groups of four token tiles walk the row tiles by default (GridTile).
  if (order == kTokGroupDefault)
    order = 4;
  const auto launch = [&](auto kernel_fn) {
    hipLaunchKernelGGL(
        kernel_fn, dim3((n_tokens + 127) / 128, m / 256), dim3(kThreads), 0,
        stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr, nullptr, conv_w,
        convolved, AttentionProjectionOutput{}, checkpoint_tokens, input_stride,
        order, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  };
  if (wide)
    launch(DenseF16GEMMKernel<256, 128, 2, 8, 1, false, 10240>);
  else
    launch(DenseF16GEMMKernel<256, 128, 2, 8, 1, false, 8192>);
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels / 4), (n_tokens + kSsmProjectionTileTokens - 1) /
                                     kSsmProjectionTileTokens),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}

template<WeightType type, unsigned tokens>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream) {
  // The whole-pass vector loads are for the three dense float formats; FP4
  // keeps the RowElement kernel (int).
  if constexpr (type == WeightType::kF32 || type == WeightType::kF16 ||
                type == WeightType::kBF16) {
    // Rows of whole four-step passes (K 2560: router and GDN alpha/beta in
    // F16, indexer in BF16) take the unchecked vector loads, four steps at a
    // time at any width: the same products in the same order.
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                          reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0;
    if constexpr (type == WeightType::kBF16 || type == WeightType::kF16) {
      // Qwen4's half-precision projections over few rows (k 2048: router
      // F16 257 rows, indexer and beta|alpha BF16; k 8192: the BF16
      // hyper-connection down projections): four waves per row. Flash-Next's
      // half-precision rows are k 2560, which this split does not take.
      if (aligned && k >= 2048 && k % (4 * 32 * 4 * 4) == 0 && m <= 1024) {
        hipLaunchKernelGGL(
            (Bf16SplitGemvKernel<tokens, 4, type == WeightType::kF16>), dim3(m),
            dim3(4 * 32), 0, stream, static_cast<const std::uint16_t*>(w), x,
            out, m, k);
        return;
      }
    }
    if (aligned && k % (32 * 4 * 4) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
    if constexpr (type == WeightType::kBF16) {
      // Qwen4's BF16 up projections read k 256: whole two-step passes
      // instead of element loads (no Flash-Next tensor has this shape).
      if (aligned && k % (32 * 4 * 2) == 0) {
        hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true, 2>),
                           dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                           dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m,
                           k);
        return;
      }
    }
  }
  hipLaunchKernelGGL((SmallGemmKernel<type, tokens>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream) {
  if (tokens > 8) {
    const auto groups = tokens / 8;
    hipLaunchKernelGGL((SmallGemmKernel<type, 8, true>),
                       dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                       dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    const auto consumed = groups * 8;
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    // FLASHNEXT: ROCmFP4 float fallback. Slow (per-element decode in the
    // wave-per-row kernel) but numerically the oracle; the executor prefers
    // superroc_fp4_gemv_m for narrow decode and lands here for everything else.
    case WeightType::kQ4_0_ROCMFP4:
      return SmallGemmForType<WeightType::kQ4_0_ROCMFP4>(w, x, out, n_tokens, m,
                                                         k, stream);
    case WeightType::kQ4_0_ROCMFP4_FAST:
      return SmallGemmForType<WeightType::kQ4_0_ROCMFP4_FAST>(
          w, x, out, n_tokens, m, k, stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(PleGateKernel, dim3(n_tokens, streams), dim3(kThreads), 0,
                     stream, key_n, query_n, value, gated, hidden, streams);
}

void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream) {
  const std::uint32_t hist = (kernel - 1) * dilation;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  hipLaunchKernelGGL(PleConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, in, w, history, out, n_tokens, channels, kernel,
                     dilation, hist);
  if (snapshots.rows[0] != nullptr && n_tokens > 1) {
    const std::size_t saved = static_cast<std::size_t>(n_tokens - 1) * channels;
    hipLaunchKernelGGL(RollingSnapshotKernel, dim3(Blocks(saved * hist)),
                       dim3(kThreads), 0, stream, in, channels, history,
                       snapshots, n_tokens - 1, channels, hist);
  }
  // Device copies stay kernels: a copy engine transfer is not reliably
  // ordered behind the kernels on this stream.
  const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
  hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                     dim3(kThreads), 0, stream, in, channels, history,
                     history_scratch, n_tokens, channels, hist);
  hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                     stream, history_scratch, history, hist_count);
}

void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(PleInjectKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, res, gated, conv, count);
}

void RestoreGdnState(float* state, RollbackRows snapshots, std::uint32_t keep,
                     std::uint32_t k_heads, std::uint32_t v_heads,
                     hipStream_t stream) {
  const auto count = std::size_t{v_heads} * kGdnDim * kGdnDim;
  if ((State33Mode() == 1 || State33Mode() == 3) && keep && keep <= 7 &&
      k_heads == 16 && v_heads == 48 && State33Aligned(state)) {
    State33Rows rows{};
    bool aligned = true;
    for (unsigned t = 0; t < keep; ++t) {
      rows.rows[t] = snapshots.rows[t];
      aligned &= State33Aligned(rows.rows[t]);
    }
    if (aligned) {
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_FN_STATE33 vector replay\n");
        return true;
      }();
      (void)logged;
      Replay33Kernel<<<count / (4 * 128), 128, 0, stream>>>(state, rows, keep);
      return;
    }
  }
  RestoreGdnStateKernel<<<(count + 255) / 256, 256, 0, stream>>>(
      state, snapshots, keep, k_heads, v_heads);
}

bool Restore79(const GdnGroup79& group, unsigned keep, hipStream_t stream) {
  if (!group.count || group.count > 32 || !keep || keep > 7)
    return false;
  for (unsigned i = 0; i < group.count; ++i) {
    const auto& l = group.layers[i];
    if (!l.state || !l.conv || !l.saved_conv || !State33Aligned(l.state) ||
        !State33Aligned(l.conv) || !State33Aligned(l.saved_conv))
      return false;
    for (unsigned j = 0; j < keep; ++j)
      if (!l.rows[j] || !State33Aligned(l.rows[j]))
        return false;
  }
  constexpr unsigned total = 32 * 128 * 128 + 3 * 8192;
  static_assert(total % 512 == 0);
  Replay79Kernel<<<dim3(total / 512, group.count), 128, 0, stream>>>(group,
                                                                     keep);
  return true;
}

bool RestoreGdnGrouped(const GdnRestoreGroup& group, std::uint32_t keep,
                       std::uint32_t k_heads, std::uint32_t v_heads,
                       std::size_t conv_elems, hipStream_t stream) {
  if (keep < 1 || keep > 2 || group.count == 0 ||
      group.count > GdnRestoreGroup::kCapacity || k_heads != 16 ||
      (v_heads != 32 && v_heads != 48) ||
      conv_elems != 3 * (2 * k_heads + v_heads) * kGdnDim)
    return false;
  for (std::uint32_t i = 0; i < group.count; ++i) {
    const auto& layer = group.layers[i];
    if (!layer.state || !layer.rows[0] || (keep == 2 && !layer.rows[1]) ||
        !layer.conv || !layer.saved_conv)
      return false;
  }
  // Both supported state and history lengths are multiples of 256.
  const auto count = v_heads * kGdnDim * kGdnDim + conv_elems;
  if ((State33Mode() == 1 || State33Mode() == 3) && v_heads == 48) {
    bool aligned = true;
    for (unsigned i = 0; i < group.count; ++i) {
      const auto& l = group.layers[i];
      aligned &= State33Aligned(l.state) && State33Aligned(l.rows[0]) &&
                 (keep == 1 || State33Aligned(l.rows[1])) &&
                 State33Aligned(l.conv) && State33Aligned(l.saved_conv);
    }
    if (aligned) {
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_FN_STATE33 grouped vector replay\n");
        return true;
      }();
      (void)logged;
      const dim3 short_grid(static_cast<unsigned>(count / (4 * 128)),
                            group.count);
      ReplayGrouped33Kernel<<<short_grid, 128, 0, stream>>>(group, keep);
      return true;
    }
  }
  const dim3 grid(static_cast<unsigned>(count / 256), group.count);
  RestoreGdnGroupedKernel<<<grid, 256, 0, stream>>>(group, keep, v_heads);
  return true;
}

void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream) {
  hipLaunchKernelGGL(HistoryShiftKernel,
                     dim3(Blocks(std::size_t{history_rows} * channels)),
                     dim3(kThreads), 0, stream, in, stride, history,
                     destination, tokens, channels, history_rows);
}

bool GatedDeltaNetFusedDecode(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_scratch, float* qn, float* kn, float* raw, float* state,
    float* out, void* out_q8_1, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, float eps,
    hipStream_t stream, unsigned* arrivals, float* state_out) {
  if (qkv == nullptr || z == nullptr || alpha_beta == nullptr ||
      conv_w == nullptr || a == nullptr || dt == nullptr || norm_w == nullptr ||
      conv_state == nullptr || conv_scratch == nullptr || qn == nullptr ||
      kn == nullptr || raw == nullptr || state == nullptr || out == nullptr ||
      arrivals == nullptr || n_tokens == 0 || n_tokens > 8) {
    return false;
  }
  hipLaunchKernelGGL(GdnConvPrepFusedKernel, dim3(16), dim3(kThreads), 0,
                     stream, qkv, qkv_stride, conv_w, conv_state, conv_scratch,
                     qn, kn, conv_snapshots, n_tokens, eps);
  hipLaunchKernelGGL(GdnStateEpilogueFusedKernel, dim3(32, 4),
                     dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream,
                     conv_scratch, qn, kn, alpha_beta, a, dt, state, raw, z,
                     z_stride, norm_w, out, out_q8_1, state_snapshots, n_tokens,
                     eps, arrivals, state_out);
  return hipGetLastError() == hipSuccess;
}

bool GatedDeltaNetFusedDecodeOneLaunch(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* state, float* out, void* out_q8_1, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, float eps,
    hipStream_t stream, float* state_out) {
  if (qkv == nullptr || z == nullptr || alpha_beta == nullptr ||
      conv_w == nullptr || a == nullptr || dt == nullptr || norm_w == nullptr ||
      conv_state == nullptr || state == nullptr || out == nullptr ||
      n_tokens == 0 || n_tokens > 8) {
    return false;
  }
  hipLaunchKernelGGL(GdnFusedOneKernel, dim3(16), dim3(kThreads), 0, stream,
                     qkv, qkv_stride, z, z_stride, alpha_beta, conv_w, a, dt,
                     norm_w, conv_state, state, out, out_q8_1, state_snapshots,
                     conv_snapshots, n_tokens, eps, state_out);
  return hipGetLastError() == hipSuccess;
}

void GatedDeltaNet(const float* qkv, std::uint32_t qkv_stride, const float* z,
                   std::uint32_t z_stride, const float* alpha_beta,
                   const float* conv_w, const float* a, const float* dt,
                   const float* norm_w, float* conv_state, float* conv_scratch,
                   float* qn, float* kn, float* raw, float* state, float* out,
                   void* out_q8, RollbackRows state_snapshots,
                   RollbackRows conv_snapshots, std::uint32_t n_tokens,
                   std::uint32_t k_heads, std::uint32_t v_heads,
                   std::uint32_t d, std::uint32_t kernel, bool row_split,
                   bool convolved, float eps, hipStream_t stream,
                   __half* out_half, GdnCheckpoint checkpoint,
                   std::uint32_t out_half_stride, void* out_q8_1,
                   GdnCheckpoint checkpoint2, std::int8_t* out_fp4_q,
                   float* out_fp4_d, float* state_out,
                   const GdnCheckpoint* grid, std::uint32_t grid_count) {
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  const bool saved_history = !convolved && kernel == kSsmConvTaps &&
                             n_tokens <= kSsmConvTokensPerThread;
  for (std::uint32_t i = 0; i < grid_count; ++i)
    HistoryPrefix(qkv, qkv_stride, conv_state, grid[i].history, grid[i].tokens,
                  channels, kernel - 1, stream);
  if (checkpoint2.history != nullptr)
    HistoryPrefix(qkv, qkv_stride, conv_state, checkpoint2.history,
                  checkpoint2.tokens, channels, kernel - 1, stream);
  if (checkpoint.history != nullptr)
    HistoryPrefix(qkv, qkv_stride, conv_state, checkpoint.history,
                  checkpoint.tokens, channels, kernel - 1, stream);
  static const bool fuse30 = [] {
    const char* e = std::getenv("SUPERROC_FN_FUSE30");
    return e && e[0] == '1' && !e[1];
  }();
  const bool fused30 =
      fuse30 && saved_history && n_tokens >= 2 && n_tokens <= 8 &&
      k_heads == 16 && v_heads == 48 && d == 128 && !row_split &&
      state_snapshots.rows[0] && conv_snapshots.rows[0] && !checkpoint.state &&
      !checkpoint2.state && !checkpoint.history && !checkpoint2.history;
  static const unsigned mode82 = []() -> unsigned {
    const char* p = std::getenv("SUPERROC_Q4_SHORT82");
    return p && p[0] >= '1' && p[0] <= '3' && !p[1] ? p[0] - '0' : 0;
  }();
  const bool short82 =
      mode82 && saved_history && !row_split && n_tokens >= 1 && n_tokens <= 8 &&
      k_heads == 16 && v_heads == 32 && d == 128 && !checkpoint.state &&
      !checkpoint2.state && !checkpoint.history && !checkpoint2.history &&
      (n_tokens == 1 || (state_snapshots.rows[0] && conv_snapshots.rows[0]));
  const bool fuse82 = short82 && (mode82 & 2);
  const bool wave82 = short82 && (mode82 & 1) && State33Aligned(state) &&
                      State33Aligned(state_out);
  if (!convolved) {
    if (fuse82) {
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_Q4_SHORT82 conv and norm\n");
        return true;
      }();
      (void)logged;
      hipLaunchKernelGGL(Q4ConvPrep82Kernel, dim3(40), dim3(128), 0, stream,
                         qkv, qkv_stride, conv_w, conv_state, conv_scratch, qn,
                         kn, n_tokens, eps, conv_snapshots);
    } else if (fused30) {
      static const bool logged = [] {
        std::fprintf(stderr,
                     "SUPERROC_FN_FUSE30 1 ordered convolution and QK norm\n");
        return true;
      }();
      (void)logged;
      hipLaunchKernelGGL(FnConvPrep30Kernel, dim3(56), dim3(128), 0, stream,
                         qkv, qkv_stride, conv_w, conv_state, conv_scratch, qn,
                         kn, n_tokens, eps, conv_snapshots);
    } else if (saved_history) {
      hipLaunchKernelGGL((SsmConv4Kernel<true, false>), dim3(Blocks(channels)),
                         dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w,
                         conv_state, conv_scratch, n_tokens, channels,
                         conv_snapshots, nullptr, 0);
    } else if (kernel == kSsmConvTaps) {
      hipLaunchKernelGGL(
          (SsmConv4Kernel<false, false>),
          dim3(Blocks(channels), (n_tokens + kSsmConvTokensPerThread - 1) /
                                     kSsmConvTokensPerThread),
          dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w, conv_state,
          conv_scratch, n_tokens, channels, RollbackRows{}, nullptr, 0);
    } else {
      hipLaunchKernelGGL(SsmConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_w, conv_state,
                         conv_scratch, n_tokens, channels, kernel);
    }
  }
  if (!saved_history) {
    if (conv_snapshots.rows[0] != nullptr && n_tokens > 1) {
      const std::size_t saved =
          static_cast<std::size_t>(n_tokens - 1) * channels;
      hipLaunchKernelGGL(RollingSnapshotKernel,
                         dim3(Blocks(saved * (kernel - 1))), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_state, conv_snapshots,
                         n_tokens - 1, channels, kernel - 1);
    }
    // The rolling state is the last kernel-1 projections: [history ; qkv].
    const std::uint32_t hist = kernel - 1;
    const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
    hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                       dim3(kThreads), 0, stream, qkv, qkv_stride, conv_state,
                       conv_scratch + count, n_tokens, channels, hist);
    hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                       stream, conv_scratch + count, conv_state, hist_count);
  }
  const unsigned waves = kThreads / 32;
  static const unsigned mode76 = []() -> unsigned {
    const char* p = std::getenv("SUPERROC_Q4_GDN76");
    return p && p[0] >= '1' && p[0] <= '3' && !p[1] ? p[0] - '0' : 0;
  }();
  // The matrix form of the recurrence on wide prompt passes: 1 on, 0 off,
  // unset on for the 32-head profile. Not exact; quality gated.
  static const int wmma_env = [] {
    const char* p = std::getenv("SUPERROC_FN_GDN_WMMA");
    return p && (p[0] == '0' || p[0] == '1') && !p[1] ? p[0] - '0' : -1;
  }();
  const unsigned wmma_mode =
      wmma_env == 1 || (wmma_env < 0 && v_heads == 32 &&
                        !::superroc::core::CanonicalCacheOn())
          ? 1U
          : 0U;
  const bool split =
      row_split && d == kGdnDim && !state_snapshots.rows[0] && !state_out;
  const bool q476 = mode76 && split && n_tokens >= 128 && k_heads == 16 &&
                    v_heads == 32 && kernel == 4;
  if (grid_count != 0 && !split)
    throw std::logic_error("grid rows need the row-split recurrence");
  // Runs the row-split recurrence over the chunk, stopping at each grid row:
  // a span leaves its state in `state`, where the next one starts, and
  // writes the same rows to the grid view it ends at.
  const auto recur = [&](auto kernel_fn, const float* scales) {
    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i <= grid_count; ++i) {
      const std::uint32_t last = i < grid_count ? grid[i].tokens : n_tokens;
      const auto within = [&](GdnCheckpoint view) {
        if (view.state == nullptr || view.tokens <= first || view.tokens > last)
          return GdnCheckpoint{};
        view.tokens -= first;
        return view;
      };
      hipLaunchKernelGGL(
          kernel_fn, dim3(kGdnDim / kGdnRowSplitRowsPerBlock, v_heads),
          dim3(kGdnWaves * 32), 0, stream,
          conv_scratch + static_cast<std::size_t>(first) * channels,
          scales ? scales + static_cast<std::size_t>(first) * k_heads * 3
                 : nullptr,
          kn + static_cast<std::size_t>(first) * v_heads * 2, state,
          raw + static_cast<std::size_t>(first) * v_heads * d, last - first,
          k_heads, v_heads, within(i < grid_count ? grid[i] : checkpoint),
          within(i < grid_count ? GdnCheckpoint{} : checkpoint2), eps);
      first = last;
    }
  };
  const bool wmma = wmma_mode == 1 && split && convolved && d == kGdnDim &&
                    kernel == kSsmConvTaps && k_heads == 16 &&
                    (v_heads == 32 || v_heads == 48) && n_tokens >= 64;
  // F16 rows leave the matrix form finished: it does the epilogue as well.
  const bool gated = wmma && out_half != nullptr && out_q8 == nullptr;
  if (wmma) {
    const std::size_t half_stride =
        out_half_stride != 0 ? out_half_stride : std::size_t{v_heads} * d;
    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i <= grid_count; ++i) {
      const std::uint32_t last = i < grid_count ? grid[i].tokens : n_tokens;
      const auto within = [&](GdnCheckpoint view) {
        if (view.state == nullptr || view.tokens <= first || view.tokens > last)
          return GdnCheckpoint{};
        view.tokens -= first;
        return view;
      };
      if (!GdnWmmaRecurrence(
              conv_scratch + std::size_t{first} * channels,
              alpha_beta + std::size_t{first} * 2 * v_heads, a, dt, state,
              raw + std::size_t{first} * v_heads * d, last - first, k_heads,
              v_heads, d, eps, within(i < grid_count ? grid[i] : checkpoint),
              within(i < grid_count ? GdnCheckpoint{} : checkpoint2), wmma_mode,
              stream,
              gated
                  ? GdnWmmaEpilogue{z + std::size_t{first} * z_stride, z_stride,
                                    norm_w, out_half + first * half_stride,
                                    half_stride}
                  : GdnWmmaEpilogue{}))
        throw std::logic_error("GDN WMMA declined a checked shape");
      first = last;
    }
  } else if (split) {
    if (!q476 || !(mode76 & 1)) {
      hipLaunchKernelGGL(GdnPrepKqKernel, dim3(k_heads, n_tokens), dim3(32), 0,
                         stream, conv_scratch, qn, n_tokens, k_heads, channels,
                         eps);
    }
    hipLaunchKernelGGL(
        GdnPrepAbKernel,
        dim3(Blocks(static_cast<std::size_t>(n_tokens) * v_heads)),
        dim3(kThreads), 0, stream, alpha_beta, a, dt, kn,
        static_cast<std::size_t>(n_tokens) * v_heads, v_heads);
    if (q476 && (mode76 & 1)) {
      recur(GdnRowSplitKernel<true>, nullptr);
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_Q4_GDN76 fused qk\n");
        return true;
      }();
      (void)logged;
    } else {
      recur(GdnRowSplitKernel<false>, qn);
    }
  } else {
    if (!fused30 && !fuse82) {
      hipLaunchKernelGGL(
          GdnPrepKernel<false>, dim3((n_tokens * k_heads + waves - 1) / waves),
          dim3(kThreads), 0, stream, conv_scratch, qn, kn, n_tokens * k_heads,
          k_heads, channels, eps, nullptr, 0);
    }
    const bool wave33 = (State33Mode() == 1 || State33Mode() == 2) &&
                        n_tokens >= 1 && n_tokens <= 8 && k_heads == 16 &&
                        v_heads == 48 && d == 128 && !row_split &&
                        (n_tokens == 1 || state_snapshots.rows[0]) &&
                        !checkpoint.state && !checkpoint2.state &&
                        !checkpoint.history && !checkpoint2.history &&
                        State33Aligned(state) && State33Aligned(state_out);
    if (wave82 || wave33) {
      if (wave82) {
        static const bool logged = [] {
          std::fprintf(stderr, "SUPERROC_Q4_SHORT82 wave recurrence\n");
          return true;
        }();
        (void)logged;
      } else {
        static const bool logged = [] {
          std::fprintf(stderr, "SUPERROC_FN_STATE33 wave recurrence\n");
          return true;
        }();
        (void)logged;
      }
      State33Rows rows{};
      for (unsigned t = 0; t + 1 < n_tokens; ++t)
        rows.rows[t] = state_snapshots.rows[t];
      hipLaunchKernelGGL((GdnKernel<false, true>), dim3(v_heads, kGdnDim / 8),
                         dim3(32), 0, stream, conv_scratch, qn, kn, alpha_beta,
                         a, dt, state, raw, rows, n_tokens, k_heads, v_heads,
                         nullptr, 0, checkpoint, checkpoint2, state_out);
    } else {
      hipLaunchKernelGGL(
          GdnKernel<false>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock),
          dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, conv_scratch, qn, kn,
          alpha_beta, a, dt, state, raw, state_snapshots, n_tokens, k_heads,
          v_heads, nullptr, 0, checkpoint, checkpoint2, state_out);
    }
  }
  if (q476 && (mode76 & 2) && out_q8 && !(n_tokens & 15u)) {
    static_assert(waves == 8);
    hipLaunchKernelGGL((GdnEpilogueKernel<false, true>), dim3(n_tokens * 4),
                       dim3(kThreads), 0, stream, raw, z, z_stride, norm_w, out,
                       out_q8, nullptr, n_tokens * 32, 32, eps, nullptr, 0,
                       nullptr);
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_Q4_GDN76 tiled epilogue\n");
      return true;
    }();
    (void)logged;
    return;
  }
  if (gated)
    return;
  hipLaunchKernelGGL(
      GdnEpilogueKernel<false>, dim3((n_tokens * v_heads + waves - 1) / waves),
      dim3(kThreads), 0, stream, raw, z, z_stride, norm_w, out, out_q8,
      out_half, n_tokens * v_heads, v_heads, eps, nullptr, 0,
      out_q8 == nullptr && out_half == nullptr && d == kGdnDim ? out_q8_1
                                                               : nullptr,
      out_half_stride,
      out_q8 == nullptr && out_half == nullptr && d == kGdnDim ? out_fp4_q
                                                               : nullptr,
      out_q8 == nullptr && out_half == nullptr && d == kGdnDim ? out_fp4_d
                                                               : nullptr);
}

bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream) {
  if (items == nullptr || count == 0 || count > 8 || max_tokens == 0 ||
      max_tokens > kSsmConvTokensPerThread)
    return false;
  const auto channels = (2 * k_heads + v_heads) * kGdnDim;
  constexpr auto waves = kThreads / 32;
  hipLaunchKernelGGL((SsmConv4Kernel<true, true>),
                     dim3(Blocks(channels), 1, count), dim3(kThreads), 0,
                     stream, nullptr, qkv_stride, conv_w, nullptr, nullptr,
                     max_tokens, channels, RollbackRows{}, items, active);
  hipLaunchKernelGGL(GdnPrepKernel<true>,
                     dim3((max_tokens * k_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, nullptr,
                     max_tokens * k_heads, k_heads, channels, eps, items,
                     active);
  hipLaunchKernelGGL(
      GdnKernel<true>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock, count),
      dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, nullptr, nullptr, nullptr,
      nullptr, a, dt, nullptr, nullptr, RollbackRows{}, max_tokens, k_heads,
      v_heads, items, active, GdnCheckpoint{}, GdnCheckpoint{}, nullptr);
  hipLaunchKernelGGL(GdnEpilogueKernel<true>,
                     dim3((max_tokens * v_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, z_stride,
                     norm_w, nullptr, nullptr, nullptr, max_tokens * v_heads,
                     v_heads, eps, items, active, nullptr);
  return hipGetLastError() == hipSuccess;
}

void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream) {
  hipLaunchKernelGGL(UnpackQGateKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);
}

bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, bool prefill) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  if (!prefill && n_tokens < 32) {
    hipLaunchKernelGGL((PrepareAttentionKernel<1>),
                       dim3(n_tokens, heads + kv_heads), dim3(kThreads), 0,
                       stream, packed, stride, q_gamma, k_gamma, q, gate,
                       k_cache, v_cache, heads, kv_heads, d, rotary_dim,
                       start_pos, theta, eps, rope);
  } else {
    hipLaunchKernelGGL((PrepareAttentionKernel<4>),
                       dim3(n_tokens, (heads + kv_heads + 3) / 4),
                       dim3(kThreads), 0, stream, packed, stride, q_gamma,
                       k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                       rotary_dim, start_pos, theta, eps, rope);
  }
  return true;
}

bool Prepare92(const float* k_in, const float* v_in, const float* q_gamma,
               const float* k_gamma, float* q, __half* k_cache, __half* v_cache,
               std::uint32_t n_tokens, const std::uint32_t* start_pos,
               float theta, float eps, hipStream_t stream,
               const qwen::vision::DeviceRope* rope, unsigned group) {
  if (n_tokens < 96 || !q || !k_in || !v_in || !k_cache || !v_cache ||
      (group != 1 && group != 2 && group != 4))
    return false;
  const auto launch = [&](auto heads) {
    constexpr unsigned count = decltype(heads)::value;
    hipLaunchKernelGGL((PrepareAttentionKernel<count, true>),
                       dim3(n_tokens, (18 + count - 1) / count), dim3(kThreads),
                       0, stream, nullptr, 0U, q_gamma, k_gamma, q, nullptr,
                       k_cache, v_cache, 16U, 2U, 256U, 64U, start_pos, theta,
                       eps, rope, k_in, v_in);
  };
  if (group == 1)
    launch(std::integral_constant<unsigned, 1>{});
  if (group == 2)
    launch(std::integral_constant<unsigned, 2>{});
  if (group == 4)
    launch(std::integral_constant<unsigned, 4>{});
  return true;
}

bool PrepareAttentionSplit(
    const float* qg, std::uint32_t qg_stride, const float* k_in,
    const float* v_in, const float* q_gamma, const float* k_gamma, float* q,
    float* gate, __half* k_cache, __half* v_cache, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary_dim, const std::uint32_t* start_pos, float theta,
    float eps, hipStream_t stream, const qwen::vision::DeviceRope* rope) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      qg_stride < static_cast<std::size_t>(2) * heads * d) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  hipLaunchKernelGGL((PrepareAttentionKernel<1>),
                     dim3(n_tokens, heads + kv_heads), dim3(kThreads), 0,
                     stream, qg, qg_stride, q_gamma, k_gamma, q, gate, k_cache,
                     v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta,
                     eps, rope, k_in, v_in);
  return true;
}

void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope) {
  hipLaunchKernelGGL(RopeKernel<>, dim3(n_tokens), dim3(kThreads), 0, stream, x,
                     heads, d, rotary_dim, start_pos, theta, rope);
}

void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream) {
  hipLaunchKernelGGL(StoreKvKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, cache, row_dim, start_pos);
}

void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream) {
  hipLaunchKernelGGL(StoreRowsKernel<>, dim3(n_tokens), dim3(kThreads), 0,
                     stream, src, dst, row_dim, start_pos, capacity);
}

void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope) {
  if (grid_blocks == 0) {
    return;
  }
  hipLaunchKernelGGL(PoolBlocksKernel<>, dim3(grid_blocks), dim3(kThreads), 0,
                     stream, raw_keys, gamma, blocks, first_block, start_pos,
                     n_tokens, ratio, dim, rotary_dim, theta, eps, capacity,
                     rope);
}

bool IndexStep(float* q, const float* q_gamma, std::uint32_t heads,
               const float* keys, float* raw_keys, const float* k_gamma,
               __half* blocks, const std::uint32_t* first_block,
               const std::uint32_t* start_pos, std::uint32_t n_tokens,
               std::uint32_t pool_grid, std::uint32_t ratio, std::uint32_t dim,
               std::uint32_t rotary_dim, float theta, float eps,
               std::uint32_t capacity, hipStream_t stream,
               const qwen::vision::DeviceRope* rope) {
  if (!IndexStepTakes(n_tokens, heads, ratio, dim, rotary_dim)) {
    return false;
  }
  const std::uint32_t groups = n_tokens * heads + std::max(n_tokens, pool_grid);
  hipLaunchKernelGGL(IndexStepKernel, dim3(groups), dim3(kThreads), 0, stream,
                     q, q_gamma, heads, keys, raw_keys, k_gamma, blocks,
                     first_block, start_pos, n_tokens, pool_grid, ratio, dim,
                     rotary_dim, theta, eps, capacity, rope);
  return true;
}

void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks, std::uint32_t* lists,
                  std::uint32_t* counts, std::uint32_t list_capacity) {
  if (heads != kSelectHeads || dim != kSelectDim) {
    return;
  }
  // Graph grids are sized by max_blocks so a captured decode graph replays
  // at any position; blocks past the live range return at once. An eager
  // launch passes its live range, sparing the empty workgroups.
  const std::uint32_t grid_blocks =
      live_blocks != 0 ? std::min(live_blocks, max_blocks) : max_blocks;
  const std::uint32_t key_groups = (grid_blocks + kThreads - 1) / kThreads;
  if (live_blocks != 0 && n_tokens >= kSelectGroupTokens) {
    hipLaunchKernelGGL(
        SelectScoreGroupKernel,
        dim3((n_tokens + kSelectGroupTokens - 1) / kSelectGroupTokens,
             key_groups),
        dim3(kThreads), 0, stream, q, blocks, scores, n_tokens, start_pos,
        first_token, ratio, budget, max_blocks);
  } else {
    hipLaunchKernelGGL(SelectScoreKernel<>, dim3(n_tokens, key_groups),
                       dim3(kThreads), 0, stream, q, blocks, scores, n_tokens,
                       start_pos, first_token, ratio, budget, max_blocks);
  }
  constexpr std::uint32_t kNarrowMarkThreads = 1024;
  if (lists != nullptr) {
    const auto mark_list = n_tokens <= 4
                               ? SelectMarkListKernel<kNarrowMarkThreads>
                               : SelectMarkListKernel<kThreads>;
    hipLaunchKernelGGL(mark_list, dim3(n_tokens),
                       dim3(n_tokens <= 4 ? kNarrowMarkThreads : kThreads), 0,
                       stream, mask, scores, start_pos, ratio, budget,
                       mask_words, max_blocks, lists, counts, list_capacity);
    return;
  }
  const auto mark = n_tokens <= 4 ? SelectMarkKernel<kNarrowMarkThreads>
                                  : SelectMarkKernel<kThreads>;
  hipLaunchKernelGGL(mark, dim3(n_tokens),
                     dim3(n_tokens <= 4 ? kNarrowMarkThreads : kThreads), 0,
                     stream, mask, scores, start_pos, first_token, ratio,
                     budget, mask_words, max_blocks, AttentionBatch{});
}

void ShadowBlocks(const __half* blocks, std::int8_t* shadow, float* meta,
                  const std::uint32_t* first_block,
                  const std::uint32_t* start_pos, std::uint32_t n_tokens,
                  std::uint32_t ratio, std::uint32_t grid_blocks,
                  std::uint32_t host_first, std::uint32_t host_end,
                  hipStream_t stream) {
  if (grid_blocks == 0) {
    return;
  }
  hipLaunchKernelGGL(ShadowBlocksKernel, dim3(grid_blocks), dim3(kSelectDim), 0,
                     stream, blocks, shadow, meta, first_block, start_pos,
                     n_tokens, ratio, host_first, host_end);
}

bool SelectBlocksBounded(const float* q, const __half* blocks,
                         const std::int8_t* shadow, const float* meta,
                         std::uint32_t* mask, int* q8, float* q_meta,
                         __half* upper, std::uint32_t* hist, float* tau,
                         std::uint32_t* counts, uint2* list,
                         std::uint32_t* stats, std::uint32_t n_tokens,
                         const std::uint32_t* start_pos,
                         std::uint32_t first_token, std::uint32_t heads,
                         std::uint32_t dim, std::uint32_t ratio,
                         std::uint32_t budget, std::uint32_t mask_words,
                         std::uint32_t max_blocks, hipStream_t stream) {
  if (heads != kSelectHeads || dim != kSelectDim || n_tokens == 0 ||
      n_tokens > 4) {
    return false;
  }
  const std::uint32_t key_groups = (max_blocks + kThreads - 1) / kThreads;
  hipLaunchKernelGGL(ShadowQueryKernel, dim3(n_tokens), dim3(128), 0, stream, q,
                     q8, q_meta, n_tokens);
  hipLaunchKernelGGL(ShadowScoreKernel, dim3(n_tokens, key_groups),
                     dim3(kThreads), 0, stream, q8, q_meta, shadow, meta, upper,
                     hist, n_tokens, start_pos, first_token, ratio, budget,
                     max_blocks);
  hipLaunchKernelGGL(ShadowTauKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     hist, tau, start_pos, first_token, ratio, budget, stats);
  hipLaunchKernelGGL(ShadowCandidateKernel, dim3(n_tokens, key_groups),
                     dim3(kThreads), 0, stream, upper, tau, counts, list,
                     n_tokens, start_pos, first_token, ratio, budget,
                     max_blocks);
  hipLaunchKernelGGL(ShadowRescoreKernel, dim3(n_tokens, key_groups),
                     dim3(kThreads), 0, stream, q, blocks, counts, list, stats,
                     n_tokens, max_blocks);
  hipLaunchKernelGGL(ShadowMarkKernel, dim3(n_tokens), dim3(1024), 0, stream,
                     mask, counts, list, start_pos, first_token, ratio, budget,
                     mask_words, max_blocks);
  return true;
}

__global__ void MarkNewestBlockKernel(std::uint32_t* mask,
                                      const std::uint32_t* start_pos,
                                      std::uint32_t row, std::uint32_t ratio,
                                      std::uint32_t budget) {
  const std::uint32_t complete = (*start_pos + row + 1) / ratio;
  if (complete > budget) {
    const std::uint32_t b = complete - 1;
    mask[b / 32] |= 1u << (b % 32);
  }
}

void MarkNewestBlock(std::uint32_t* mask, const std::uint32_t* start_pos,
                     std::uint32_t row, std::uint32_t ratio,
                     std::uint32_t budget, hipStream_t stream) {
  hipLaunchKernelGGL(MarkNewestBlockKernel, dim3(1), dim3(1), 0, stream, mask,
                     start_pos, row, ratio, budget);
}

void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists, std::uint32_t* counts,
               std::uint32_t list_capacity, bool shared_rows,
               std::uint32_t first_row, std::uint32_t dense_below,
               bool lists_ready) {
  if (d != 256) {
    return;  // the kernel is written for the model's 256-wide heads
  }
  if (first_row != 0) {
    // Rows first_row .. first_row + n_tokens - 1 of a wide batch, one block
    // per (head group, row), as the full launch would run them.
    if (partials != nullptr || (heads / kv_heads) % 4 != 0) {
      return;
    }
    const auto launch_rows = [&](auto kernel, std::uint32_t group) {
      hipLaunchKernelGGL(kernel, dim3(heads / group, n_tokens, 1),
                         dim3(kThreads), 0, stream, q, k_cache, v_cache, mask,
                         mask_words, out, nullptr, start_pos, heads, kv_heads,
                         d, ratio, nullptr, nullptr, 0u, first_row, dense_below,
                         AttentionBatch{});
    };
    // The kernel choice follows the whole batch's width (first_row + rows).
    if (first_row + n_tokens <= 2) {
      launch_rows(AttentionKernel<2>, 2);
    } else {
      launch_rows(AttentionKernel<4>, 4);
    }
    return;
  }
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  if (ratio != 4 || mask == nullptr || lists == nullptr || counts == nullptr ||
      list_capacity == 0) {
    lists = nullptr;
    counts = nullptr;
    list_capacity = 0;
  }
  if (lists != nullptr && !lists_ready) {
    // Compact each row's selection once; the attention blocks of every head
    // and split then read the list. Both launches read *start_pos on device.
    hipLaunchKernelGGL(CompactSelectionKernel<>, dim3(n_tokens), dim3(kThreads),
                       0, stream, mask, mask_words, start_pos, ratio, lists,
                       counts, list_capacity);
  }
  // A narrow batch that sweeps the whole cache reads each K/V tile once for
  // every row with the shared-row kernel (LFN_VERIFY_ATTN_SHARED). Only the
  // dense sweep qualifies: the selected-block walk hands each row its own key
  // list, which one tile stream cannot serve without changing the arithmetic.
  // Rows and query heads split the register budget (kRows * kGroup <= 8 keeps
  // the per-pair accumulators near the per-row kernel's): two rows keep four
  // heads per block, three or four rows keep two, wider batches one. The
  // per-row guard below does not apply: this kernel sizes its own group.
  const std::uint32_t heads_per_block =
      n_tokens <= 2 ? 4u : (n_tokens <= 4 ? 2u : 1u);
  if (shared_rows && mask == nullptr && lists == nullptr && n_tokens >= 2 &&
      n_tokens <= 8 && kv_heads != 0 && heads % kv_heads == 0 && d == 256 &&
      heads_per_block <= heads / kv_heads &&
      (heads / kv_heads) % heads_per_block == 0 &&
      heads % heads_per_block == 0) {
    const auto launch_shared = [&](auto kernel) {
      hipLaunchKernelGGL(kernel, dim3(heads / heads_per_block, 1, z),
                         dim3(kThreads), 0, stream, q, k_cache, v_cache, out,
                         partials, start_pos, heads, kv_heads, d);
    };
    switch (n_tokens) {
      case 2:
        launch_shared(AttentionSharedRowsKernel<2, 4>);
        break;
      case 3:
        launch_shared(AttentionSharedRowsKernel<3, 2>);
        break;
      case 4:
        launch_shared(AttentionSharedRowsKernel<4, 2>);
        break;
      case 5:
        launch_shared(AttentionSharedRowsKernel<5, 1>);
        break;
      case 6:
        launch_shared(AttentionSharedRowsKernel<6, 1>);
        break;
      case 7:
        launch_shared(AttentionSharedRowsKernel<7, 1>);
        break;
      default:
        launch_shared(AttentionSharedRowsKernel<8, 1>);
        break;
    }
    if (z > 1) {
      hipLaunchKernelGGL(AttentionMergeKernel, dim3(heads, n_tokens),
                         dim3(kThreads), 0, stream, partials, out, heads, d, z);
    }
    return;
  }
  // Query heads sharing a KV head share each block's K/V loads. Two per
  // block keep enough blocks in flight for one or two rows; four suit wider
  // verification batches (measured at d32K/d128K).
  if ((heads / kv_heads) % 4 != 0) {
    return;
  }
  const auto launch = [&](auto kernel, std::uint32_t group) {
    hipLaunchKernelGGL(kernel, dim3(heads / group, n_tokens, z), dim3(kThreads),
                       0, stream, q, k_cache, v_cache, mask, mask_words, out,
                       partials, start_pos, heads, kv_heads, d, ratio, lists,
                       counts, list_capacity, 0u, dense_below,
                       AttentionBatch{});
  };
  if (n_tokens <= 2) {
    launch(AttentionKernel<2>, 2);
  } else {
    launch(AttentionKernel<4>, 4);
  }
  if (z > 1) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(heads, n_tokens),
                       dim3(kThreads), 0, stream, partials, out, heads, d, z);
  }
}

bool BatchedAttention(const BatchedAttentionPlan& p, hipStream_t stream) {
  if (p.batch.items == nullptr || p.rows == 0 || p.d != 256 || p.ratio != 4 ||
      p.kv_heads == 0 || p.heads % p.kv_heads != 0 ||
      (p.heads / p.kv_heads) % 4 != 0 || p.rotary_dim == 0 ||
      p.rotary_dim > p.d || p.rotary_dim % 2 != 0 || p.splits < 2 ||
      p.indexer_heads != kSelectHeads || p.indexer_dim != kSelectDim) {
    return false;
  }
  const std::size_t rows = p.rows;
  const std::size_t out = rows * p.heads * p.d;
  const std::size_t kv = rows * p.kv_heads * p.d;
  const std::size_t partials = rows * p.heads * p.splits * (p.d + 2);
  for (float* written : {p.q, p.gate}) {
    RequireApart(p.qg, rows * p.qg_stride, written, out);
    RequireApart(p.k_in, kv, written, out);
    RequireApart(p.v_in, kv, written, out);
  }
  RequireApart(p.q, out, p.partials, partials);
  RequireApart(p.partials, partials, p.out, out);
  RequireApart(p.gate, out, p.out, out);
  if (p.live_blocks != 0)
    RequireApart(p.index_queries, rows * p.indexer_heads * p.indexer_dim,
                 p.scores, rows * p.score_stride);
  // Rows of every request in one launch per step. Steps, kernels and their
  // order are Attention's for one request.
  hipLaunchKernelGGL((PrepareAttentionKernel<1, false, true>),
                     dim3(p.rows, p.heads + p.kv_heads), dim3(kThreads), 0,
                     stream, p.qg, p.qg_stride, p.q_gamma, p.k_gamma, p.q,
                     p.gate, nullptr, nullptr, p.heads, p.kv_heads, p.d,
                     p.rotary_dim, nullptr, p.theta, p.eps, nullptr, p.k_in,
                     p.v_in, p.batch);
  hipLaunchKernelGGL(StoreRowsKernel<true>, dim3(p.rows), dim3(kThreads), 0,
                     stream, p.index_rows, nullptr, p.indexer_dim, nullptr, 0U,
                     p.batch);
  const bool sparse = p.live_blocks != 0;
  if (sparse) {
    // A request alone has at most eight rows. From 256 head rows up
    // RmsNormRows takes another kernel, whose sums can round differently.
    const std::uint32_t part = 255 / p.indexer_heads;
    const std::size_t width = std::size_t{p.indexer_heads} * p.indexer_dim;
    for (std::uint32_t first = 0; first < p.rows; first += part) {
      float* queries = p.index_queries + first * width;
      RmsNormRows(queries, p.index_q_gamma, queries,
                  std::min(part, p.rows - first) * p.indexer_heads,
                  p.indexer_dim, 1, p.eps, stream);
    }
    hipLaunchKernelGGL(RopeKernel<true>, dim3(p.rows), dim3(kThreads), 0,
                       stream, p.index_queries, p.indexer_heads, p.indexer_dim,
                       p.rotary_dim, nullptr, p.theta, nullptr, p.batch);
    if (p.pool_blocks != 0)
      hipLaunchKernelGGL(PoolBlocksKernel<true>, dim3(p.pool_blocks),
                         dim3(kThreads), 0, stream, nullptr, p.index_k_gamma,
                         nullptr, nullptr, nullptr, 0U, p.ratio, p.indexer_dim,
                         p.rotary_dim, p.theta, p.eps, 0U, nullptr, p.batch);
    const std::uint32_t groups = (p.live_blocks + kThreads - 1) / kThreads;
    hipLaunchKernelGGL(SelectScoreKernel<true>, dim3(p.rows, groups),
                       dim3(kThreads), 0, stream, p.index_queries, nullptr,
                       p.scores, p.rows, nullptr, 0U, p.ratio, p.budget,
                       p.score_stride, p.batch);
    constexpr std::uint32_t kMarkThreads = 1024;
    hipLaunchKernelGGL((SelectMarkKernel<kMarkThreads, true>), dim3(p.rows),
                       dim3(kMarkThreads), 0, stream, p.mask, p.scores, nullptr,
                       0U, p.ratio, p.budget, p.mask_words, p.score_stride,
                       p.batch);
    hipLaunchKernelGGL(CompactSelectionKernel<true>, dim3(p.rows),
                       dim3(kThreads), 0, stream, p.mask, p.mask_words, nullptr,
                       p.ratio, p.lists, p.counts, p.budget, p.batch);
  }
  hipLaunchKernelGGL((AttentionKernel<4, true>),
                     dim3(p.heads / 4, p.rows, p.splits), dim3(kThreads), 0,
                     stream, p.q, nullptr, nullptr, sparse ? p.mask : nullptr,
                     p.mask_words, p.out, p.partials, nullptr, p.heads,
                     p.kv_heads, p.d, p.ratio, sparse ? p.lists : nullptr,
                     sparse ? p.counts : nullptr, sparse ? p.budget : 0U, 0U,
                     p.dense_below, p.batch);
  hipLaunchKernelGGL(AttentionMergeKernel, dim3(p.heads, p.rows),
                     dim3(kThreads), 0, stream, p.partials, p.out, p.heads, p.d,
                     p.splits);
  SigmoidMul(p.out, p.gate, std::size_t{p.rows} * p.heads * p.d, stream);
  return hipGetLastError() == hipSuccess;
}

bool WmmaCausalAttentionSupports(std::uint32_t heads, std::uint32_t kv_heads,
                                 std::uint32_t d, std::uint32_t ratio) {
  return (heads == kWmmaQueryHeads || heads == kWmmaQueryHeadsQwen4) &&
         kv_heads == kWmmaKvHeads && d == kWmmaHeadDim && ratio == kWmmaRatio;
}

bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only, std::uint32_t row_budget,
                         bool force_long_union, std::uint32_t row_blocks) {
  // The sparse tiles gather a union mask of at most kWmmaMaxMaskWords words
  // over the blocks visible to this pass; `mask_words` is only the row
  // stride (Qwen4's 1M-token metadata context makes it 8192 words while its
  // passes below 262,144 tokens stay inside the union capacity). Flash-Next's
  // stride is exactly the capacity, so this is its old condition.
  // Past that capacity the long-union kernel serves the pass when every
  // row selects at most `row_budget` blocks: four rows' selections plus the
  // always-visible tail then fit the compact list, so the union never needs
  // the per-word fallback (which is bounded by the list's LDS).
  constexpr std::uint32_t kLongListCapacity = 4 * 512 + 4;
  // The geometry check runs before the pass-block count divides by `ratio`,
  // so a caller outside the pinned geometry cannot divide by zero here.
  if (!WmmaCausalAttentionSupports(heads, kv_heads, d, ratio) ||
      n_tokens == 0) {
    return false;
  }
  const std::uint64_t pass_blocks =
      (static_cast<std::uint64_t>(start_pos) + n_tokens + ratio - 1) / ratio;
  const bool past_capacity =
      mask != nullptr &&
      pass_blocks > static_cast<std::uint64_t>(kWmmaMaxMaskWords) * 32;
  const bool long_union =
      mask != nullptr && row_budget != 0 &&
      4ULL * row_budget + 2 <= kLongListCapacity &&
      pass_blocks <= static_cast<std::uint64_t>(mask_words) * 32 &&
      (past_capacity || force_long_union);
  if (past_capacity && !long_union) {
    return false;
  }
  // The kernel that keeps each row in one wave (attention_rows.hip.cpp):
  // slower below 64 rows, other last bits. SUPERROC_FN_ATTN_ROWS=0 keeps the
  // one of this file. Read once.
  static const bool rows_on = [] {
    const char* e = std::getenv("SUPERROC_FN_ATTN_ROWS");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
  }();
  if (mask != nullptr && rows_on && !last_only && n_tokens >= 64 &&
      SparseRowsAttentionFits(heads, kv_heads, row_blocks) &&
      pass_blocks <= static_cast<std::uint64_t>(mask_words) * 32) {
    LaunchSparseRowsAttention(q, gate, k_cache, v_cache, mask, mask_words, out,
                              n_tokens, start_pos, heads, stream);
    return true;
  }
  const auto launch = [&](auto gqa) {
    constexpr std::uint32_t kGqa = decltype(gqa)::value;
    if (mask != nullptr) {
      constexpr std::uint32_t kPackedQueries = 4;
      const std::uint32_t first_group =
          last_only ? (n_tokens - 1) / kPackedQueries : 0;
      const dim3 grid(
          (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group,
          kWmmaKvHeads);
      if (long_union) {
        hipLaunchKernelGGL((WmmaCausalAttentionKernel<kGqa, kPackedQueries,
                                                      kWmmaKeys, true, true>),
                           grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                           v_cache, mask, mask_words, out, start_pos, n_tokens,
                           first_group);
        return;
      }
      hipLaunchKernelGGL(
          (WmmaCausalAttentionKernel<kGqa, kPackedQueries, kWmmaKeys, true>),
          grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
          mask_words, out, start_pos, n_tokens, first_group);
      return;
    }
    const std::uint32_t first_group =
        last_only ? (n_tokens - 1) / kWmmaQueryRows : 0;
    const dim3 grid(
        (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
        kWmmaKvHeads * (kGqa / kWmmaHeads));
    hipLaunchKernelGGL(
        (WmmaCausalAttentionKernel<kGqa, kWmmaQueryRows, kWmmaKeys, false>),
        grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
        mask_words, out, start_pos, n_tokens, first_group);
  };
  if (heads == kWmmaQueryHeads) {
    launch(std::integral_constant<std::uint32_t, kWmmaGqa>{});
  } else {
    launch(std::integral_constant<std::uint32_t,
                                  kWmmaQueryHeadsQwen4 / kWmmaKvHeads>{});
  }
  return true;
}

__global__ void ExpertCountsKernel(const std::int32_t* ids,
                                   std::uint32_t* counts, std::size_t slots) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < slots && ids[i] >= 0) {
    atomicAdd(counts + ids[i], 1u);
  }
}

float ExpertFloor() {
  static const float floor = [] {
    const char* v = std::getenv("SUPERROC_EXPERT_FLOOR");
    const float f = v != nullptr ? std::strtof(v, nullptr) : 0.0F;
    return f > 0.0F && f < 1.0F ? f : 0.0F;
  }();
  return floor;
}

std::uint32_t ExpertKeep() {
  static const std::uint32_t keep = [] {
    const char* v = std::getenv("SUPERROC_EXPERT_KEEP");
    const long n = v != nullptr ? std::strtol(v, nullptr, 10) : 0;
    return n > 0 && n < 32 ? static_cast<std::uint32_t>(n) : 32U;
  }();
  return keep;
}

float ExpertTail() {
  static const float tail = [] {
    const char* v = std::getenv("SUPERROC_EXPERT_TAIL");
    const float t = v != nullptr ? std::strtof(v, nullptr) : 0.0F;
    return t > 0.0F && t <= 0.5F ? t : 0.0F;
  }();
  return tail;
}

void RouterPack33(const float* logits, std::int32_t* ids, float* weights,
                  std::uint32_t rows, std::uint32_t k, std::uint32_t k_select,
                  const float* values, void* packed, unsigned padded,
                  hipStream_t stream, float floor, bool leave_out,
                  std::uint32_t keep, float tail) {
  static const bool router38 = [] {
    const char* v = std::getenv("SUPERROC_FN_ROUTER38");
    return v && v[0] == '1' && !v[1];
  }();
  if (router38 && rows >= 1 && rows <= 8 && k_select >= 7 && k_select <= 32) {
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_FN_ROUTER38 1 (PACK33 wave selection)\n");
      return true;
    }();
    (void)logged;
    hipLaunchKernelGGL(
        (RouterTopKKernel<512, true, true>), dim3(rows + Blocks(rows * padded)),
        dim3(kThreads), 0, stream, logits, 513, ids, weights, 512, k, k_select,
        rows, values, packed, padded, floor, leave_out, keep, tail);
    return;
  }
  hipLaunchKernelGGL((RouterTopKKernel<512, true>),
                     dim3(rows + Blocks(rows * padded)), dim3(kThreads), 0,
                     stream, logits, 513, ids, weights, 512, k, k_select, rows,
                     values, packed, padded, floor, leave_out, keep, tail);
}

void RouterPack20(const float* logits, std::int32_t* ids, float* weights,
                  std::uint32_t rows, std::uint32_t k, std::uint32_t k_select,
                  const float* values, void* packed, unsigned padded,
                  hipStream_t stream, float floor, bool leave_out,
                  std::uint32_t keep, float tail) {
  hipLaunchKernelGGL((RouterTopKKernel<256, true, false, 512>),
                     dim3(rows + Blocks(rows * padded)), dim3(kThreads), 0,
                     stream, logits, 257, ids, weights, 256, k, k_select, rows,
                     values, packed, padded, floor, leave_out, keep, tail);
}

void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, std::uint32_t k_select, hipStream_t stream,
                float floor, bool leave_out, std::uint32_t keep, float tail) {
  if (n_experts <= 512) {
    hipLaunchKernelGGL((RouterTopKKernel<512>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k,
                       k_select, 0, nullptr, nullptr, 0, floor, leave_out, keep,
                       tail);
  } else {
    hipLaunchKernelGGL((RouterTopKKernel<1024>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k,
                       k_select, 0, nullptr, nullptr, 0, floor, leave_out, keep,
                       tail);
  }
}

void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream) {
  (void)hipMemsetAsync(counts, 0, n_experts * sizeof(std::uint32_t), stream);
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(ExpertCountsKernel, dim3(Blocks(slots)), dim3(kThreads), 0,
                     stream, ids, counts, slots);
}

void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueKernel, dim3(n_tokens, Blocks(dim)),
                     dim3(kThreads), 0, stream, expert_out, weights, shared,
                     gate, gate_stride, out, k, dim);
}

void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream) {
  if (dim % 4 != 0) {
    MoeEpilogue(expert_out, weights, shared, gate, gate_stride, out, n_tokens,
                k, dim, stream);
    return;
  }
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<float>,
                     dim3(n_tokens, Blocks(dim / 4)), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<__half>,
                     dim3(n_tokens, Blocks(dim / 4)), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(base) |
                        reinterpret_cast<std::uintptr_t>(alt) |
                        reinterpret_cast<std::uintptr_t>(dst)) %
                           16 ==
                       0;
  if (aligned && width % 4 == 0) {
    hipLaunchKernelGGL(MtpHiddenVec4Kernel, dim3(n_tokens, Blocks(width / 4)),
                       dim3(kThreads), 0, stream,
                       reinterpret_cast<const float4*>(base),
                       reinterpret_cast<const float4*>(alt), row,
                       reinterpret_cast<float4*>(dst), width / 4);
    return;
  }
  hipLaunchKernelGGL(MtpHiddenKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     base, alt, row, dst, width);
}

void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(embedding) |
                        reinterpret_cast<std::uintptr_t>(residual)) %
                           16 ==
                       0;
  if (aligned && hidden % 4 == 0) {
    hipLaunchKernelGGL(
        MtpAddEmbeddingVec4Kernel, dim3(n_tokens, Blocks(streams * hidden / 4)),
        dim3(kThreads), 0, stream, reinterpret_cast<const float4*>(embedding),
        reinterpret_cast<float4*>(residual), hidden / 4, streams);
    return;
  }
  hipLaunchKernelGGL(MtpAddEmbeddingKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, embedding, residual, hidden, streams);
}

void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxPartialKernel, dim3(kArgmaxParts, n_tokens),
                     dim3(kThreads), 0, stream, logits, scratch, vocab);
  hipLaunchKernelGGL(ArgmaxFinishKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, logits, scratch, out, vocab);
}

void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream) {
  if (rows == 0 || rows > 7 || vocab == 0)
    throw std::invalid_argument("invalid penalty argmax shape");
  PenaltyArgmaxPartialKernel<<<dim3(kArgmaxParts, rows), kThreads, 0, stream>>>(
      logits, penalties, repeat, frequency, presence, partial, vocab);
  PenaltyArgmaxFinishKernel<<<rows, kThreads, 0, stream>>>(logits, partial, out,
                                                           vocab);
}

__global__ void MaskDraftLogitsKernel(float* logits, const std::int32_t* table,
                                      std::uint32_t n, std::int32_t prefix) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && table[i] < prefix)
    logits[i] = -INFINITY;
}

void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream, std::int32_t prefix) {
  hipLaunchKernelGGL(MaskDraftLogitsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, logits, table, n, prefix);
}

// This kernel loads from global memory that other threads of the block then
// overwrite, so it needs the full barrier. The light one of this file waits
// for LDS traffic only: a wave could pass it with its load still in flight,
// and that load could then return a value a neighbour had already stored
// (seen as wrong rows when other work kept the memory system busy).
#pragma push_macro("__syncthreads")
#undef __syncthreads
__global__ void GatherDraftLogitsKernel(float* logits,
                                        const std::int32_t* table,
                                        std::uint32_t prefix, std::uint32_t n) {
  // One block: every read finishes before any write, so the table rows can
  // overwrite the logits they are gathered from.
  const std::uint32_t i = threadIdx.x;
  float value = -INFINITY;
  if (i < n && table[i] >= 0)
    value = logits[table[i]];
  __syncthreads();
  if (i < n)
    logits[prefix + i] = value;
}
#pragma pop_macro("__syncthreads")

void GatherDraftLogits(float* logits, const std::int32_t* table,
                       std::uint32_t prefix, std::uint32_t n,
                       hipStream_t stream) {
  hipLaunchKernelGGL(GatherDraftLogitsKernel, dim3(1), dim3(n), 0, stream,
                     logits, table, prefix, n);
}

__global__ void RemapDraftIdsKernel(std::uint32_t* ids, std::uint32_t n,
                                    std::uint32_t prefix,
                                    const std::int32_t* table) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && ids[i] >= prefix)
    ids[i] = static_cast<std::uint32_t>(table[ids[i] - prefix]);
}

void RemapDraftIds(std::uint32_t* ids, std::uint32_t n, std::uint32_t prefix,
                   const std::int32_t* table, hipStream_t stream) {
  hipLaunchKernelGGL(RemapDraftIdsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, ids, n, prefix, table);
}

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(GatherArgmaxCandidatesKernel, dim3(Blocks(rows)),
                     dim3(kThreads), 0, stream, logits, ids, out, rows, vocab);
}

template<unsigned Keep>
void SelectMtpCandidates(const float* logits, std::uint32_t* ids,
                         std::uint32_t* scratch_ids, float* scores,
                         std::uint32_t vocab, hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || scratch_ids == nullptr ||
      vocab == 0) {
    throw std::invalid_argument("invalid MTP candidate selection");
  }
  const auto tiles = [](std::uint32_t n) {
    return 1U + (n - 1U) / kMtpCandidateTile;
  };
  unsigned passes = 1;
  for (auto size = vocab; size > kMtpCandidateTile; size = tiles(size) * Keep) {
    ++passes;
  }
  // Choose the first buffer so the final pass always lands in `ids`.
  auto* destination = passes % 2 != 0 ? ids : scratch_ids;
  const std::uint32_t* source = nullptr;
  auto size = vocab;
  for (;;) {
    const auto blocks = tiles(size);
    hipLaunchKernelGGL((MtpCandidateTileKernel<Keep>), dim3(blocks),
                       dim3(kThreads), 0, stream, logits, source, destination,
                       blocks == 1 ? scores : nullptr, size, vocab);
    if (blocks == 1) {
      break;
    }
    size = blocks * Keep;
    source = destination;
    destination = destination == ids ? scratch_ids : ids;
  }
}

std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab) {
  const auto tiles = (vocab + 1023) / 1024;
  return (tiles > 2 ? tiles : 2) * kMtpCandidates;
}

void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::uint32_t vocab, hipStream_t stream) {
  if (scores == nullptr)
    throw std::invalid_argument("invalid MTP candidate scores");
  SelectMtpCandidates<kMtpCandidates>(logits, ids, scratch_ids, scores, vocab,
                                      stream);
}

void MtpTopGateCandidates(const float* logits, std::uint32_t* ids,
                          std::uint32_t* scratch_ids, float* scores,
                          std::uint32_t vocab, hipStream_t stream) {
  if (scores == nullptr)
    throw std::invalid_argument("invalid MTP gate scores");
  // Keep only limits the stable sorted prefix exported per 1024-wide tile.
  // At 99,328 draft rows the 97 tiles now feed a single 970-element pass.
  SelectMtpCandidates<kMtpGateCandidates>(logits, ids, scratch_ids, scores,
                                          vocab, stream);
}

}  // namespace superroc::models::qwen38_flash_next::rocm
