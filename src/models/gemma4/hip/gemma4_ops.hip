// gemma4_ops.hip — implementations of gemma4_ops.hpp. Every operator follows
// the CPU reference's arithmetic order (reference.cpp): f32 multiplies in the
// written order, the square sum of the norm in a fixed tree.

#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>

#include "src/core/env.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/gemma4/hip/gemma4_ops.hpp"
#include "src/models/qwen/hip/kernels/gemv_head_row.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

constexpr int kThreads = 256;

__global__ void ScaleKernel(float* x, std::size_t n, float s) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] = x[i] * s;
  }
}

/// One block per row: the square sum in a fixed reduction tree.
__global__ void RouterInputKernel(const float* x, const float* vec, float s,
                                  float eps, std::size_t dim, float* out) {
  __shared__ float red[kThreads];
  const float* row = x + static_cast<std::size_t>(blockIdx.x) * dim;
  float* dst = out + static_cast<std::size_t>(blockIdx.x) * dim;
  float acc = 0.0F;
  for (std::size_t i = threadIdx.x; i < dim; i += kThreads) {
    acc += row[i] * row[i];
  }
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      red[threadIdx.x] += red[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = red[0] / static_cast<float>(dim);
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t i = threadIdx.x; i < dim; i += kThreads) {
    dst[i] = ((row[i] * scale) * s) * vec[i];
  }
}

__global__ void AddScaleKernel(const float* a, const float* b,
                               const float* scale, std::size_t n, float* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = (a[i] + b[i]) * scale[0];
  }
}

__global__ void SoftcapKernel(float* x, std::size_t n, float cap,
                              float inv_cap) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] = tanhf(x[i] * inv_cap) * cap;
  }
}

/// The shared norm's value, `(x * inv_rms) * w`. The multiply is spelled with
/// explicit round-to-nearest intrinsics so the compiler cannot contract it
/// into a following add; the unfused form stores this product rounded in one
/// kernel and adds it in the next, and the fused form must match that.
__device__ __forceinline__ float NormValue(float x, float inv_rms, float w) {
  return __fmul_rn(__fmul_rn(x, inv_rms), w);
}

/// The reduction of the shared norm kernels: one running square sum per
/// thread over its own strided indices, then the halving tree over all 256
/// partial sums. Copying it exactly is what keeps the fused tails
/// bit-identical to the unfused sequence.
template<typename T>
__device__ void SquareSumTree(const T* __restrict__ row, std::size_t dim,
                              float* red, float* out_sum) {
  const std::size_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float val = static_cast<float>(row[i]);
    sum_sq += val * val;
  }
  red[tid] = sum_sq;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(tid) < stride) {
      red[tid] += red[tid + stride];
    }
    __syncthreads();
  }
  *out_sum = red[0];
}

/// One block for one row: the attention tail of the decode block, the
/// arithmetic of the shared norm, residual add and router input kernels in
/// the same order. `red` is the caller's shared reduction array.
template<typename In, typename Out>
__device__ void AttnTailRow(
    const In* __restrict__ o, const float* __restrict__ x,
    const float* __restrict__ w_post_attn, const float* __restrict__ w_ffn_norm,
    const float* __restrict__ w_router_scale, float router_s,
    const float* __restrict__ w_pre_ffw2, float eps, std::size_t dim,
    float* __restrict__ attn_post_norm_out, float* __restrict__ attn_out,
    Out* __restrict__ m_out, float* __restrict__ router_in_out,
    Out* __restrict__ moe_in_out, float* red) {
  const std::size_t tid = threadIdx.x;

  float sum_sq = 0.0F;
  SquareSumTree(o, dim, red, &sum_sq);
  const float inv_rms_o = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float w = (w_post_attn != nullptr) ? w_post_attn[i] : 1.0F;
    const float normed = NormValue(static_cast<float>(o[i]), inv_rms_o, w);
    if (attn_post_norm_out != nullptr) {
      attn_post_norm_out[i] = normed;
    }
    attn_out[i] = normed + x[i];
  }
  __syncthreads();

  // One square sum of the residual serves the two norms and the router.
  SquareSumTree(attn_out, dim, red, &sum_sq);
  const float mean_sq = sum_sq / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  // The router kernel divides 1 / sqrtf, it does not use rsqrtf.
  const float router_scale = 1.0F / sqrtf(mean_sq + eps);
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float val = attn_out[i];
    const float w_norm = (w_ffn_norm != nullptr) ? w_ffn_norm[i] : 1.0F;
    const float w_moe = (w_pre_ffw2 != nullptr) ? w_pre_ffw2[i] : 1.0F;
    m_out[i] = static_cast<Out>((val * inv_rms) * w_norm);
    moe_in_out[i] = static_cast<Out>((val * inv_rms) * w_moe);
    router_in_out[i] = ((val * router_scale) * router_s) * w_router_scale[i];
  }
}

__global__ void AttnTailKernel(
    const float* __restrict__ o, const float* __restrict__ x,
    const float* __restrict__ w_post_attn, const float* __restrict__ w_ffn_norm,
    const float* __restrict__ w_router_scale, float router_s,
    const float* __restrict__ w_pre_ffw2, float eps, std::size_t dim,
    float* __restrict__ attn_post_norm_out, float* __restrict__ attn_out,
    float* __restrict__ m_out, float* __restrict__ router_in_out,
    float* __restrict__ moe_in_out) {
  __shared__ float red[kThreads];
  AttnTailRow<float, float>(o, x, w_post_attn, w_ffn_norm, w_router_scale,
                            router_s, w_pre_ffw2, eps, dim, attn_post_norm_out,
                            attn_out, m_out, router_in_out, moe_in_out, red);
}

__global__ void AttnTailRowsKernel(
    const float* __restrict__ o, const float* __restrict__ x,
    const float* __restrict__ w_post_attn, const float* __restrict__ w_ffn_norm,
    const float* __restrict__ w_router_scale, float router_s,
    const float* __restrict__ w_pre_ffw2, float eps, std::size_t dim,
    float* __restrict__ attn_post_norm_out, float* __restrict__ attn_out,
    float* __restrict__ m_out, float* __restrict__ router_in_out,
    float* __restrict__ moe_in_out) {
  __shared__ float red[kThreads];
  const std::size_t off = static_cast<std::size_t>(blockIdx.x) * dim;
  AttnTailRow<float, float>(
      o + off, x + off, w_post_attn, w_ffn_norm, w_router_scale, router_s,
      w_pre_ffw2, eps, dim,
      attn_post_norm_out != nullptr ? attn_post_norm_out + off : nullptr,
      attn_out + off, m_out + off, router_in_out + off, moe_in_out + off, red);
}

__global__ void AttnTailRowsHalfKernel(
    const __half* __restrict__ o, const float* __restrict__ x,
    const float* __restrict__ w_post_attn, const float* __restrict__ w_ffn_norm,
    const float* __restrict__ w_router_scale, float router_s,
    const float* __restrict__ w_pre_ffw2, float eps, std::size_t dim,
    float* __restrict__ attn_out, __half* __restrict__ m_out,
    float* __restrict__ router_in_out, __half* __restrict__ moe_in_out) {
  __shared__ float red[kThreads];
  const std::size_t off = static_cast<std::size_t>(blockIdx.x) * dim;
  AttnTailRow<__half, __half>(o + off, x + off, w_post_attn, w_ffn_norm,
                              w_router_scale, router_s, w_pre_ffw2, eps, dim,
                              nullptr, attn_out + off, m_out + off,
                              router_in_out + off, moe_in_out + off, red);
}

/// One block for one row: the feed-forward tail of the decode block. The
/// residual value is recomputed from its operands where it is needed again,
/// which is the same pair of multiplies and the same add. `red` is the
/// caller's shared reduction array.
template<typename M, bool kNormM>
__device__ void FfnTailRow(
    const float* __restrict__ moe, const M* __restrict__ m,
    const float* __restrict__ attn_out, const float* __restrict__ w_post_ffw1,
    const float* __restrict__ w_post_ffw2, const float* __restrict__ w_post_ffw,
    const float* __restrict__ layer_scale, float eps, std::size_t dim,
    float* __restrict__ ffn_moe_out, float* __restrict__ combined_out,
    float* __restrict__ post_norm_out, float* __restrict__ x_out, float* red) {
  const std::size_t tid = threadIdx.x;

  float sum_sq = 0.0F;
  float inv_rms_m = 0.0F;
  if constexpr (kNormM) {
    SquareSumTree(m, dim, red, &sum_sq);
    inv_rms_m = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
  }
  SquareSumTree(moe, dim, red, &sum_sq);
  const float inv_rms_moe = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float w = (w_post_ffw2 != nullptr) ? w_post_ffw2[i] : 1.0F;
    const float normed = NormValue(moe[i], inv_rms_moe, w);
    if (ffn_moe_out != nullptr) {
      ffn_moe_out[i] = normed;
    }
    float mv = static_cast<float>(m[i]);
    if constexpr (kNormM) {
      mv = NormValue(mv, inv_rms_m, w_post_ffw1[i]);
    }
    const float combined = mv + normed;
    if (combined_out != nullptr) {
      combined_out[i] = combined;
    }
    x_out[i] = combined;
  }
  __syncthreads();

  // The second norm's square sum reads the residual back from `x_out` (used
  // here as scratch) so its input comes from memory, exactly as the unfused
  // norm kernel reads its own stored residual: the same values through the
  // same SquareSumTree as the first norm above. The final loop overwrites
  // `x_out` with the block output.
  SquareSumTree(x_out, dim, red, &sum_sq);
  const float mean_sq = sum_sq / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  const float scale = layer_scale[0];
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float combined = x_out[i];
    const float w = (w_post_ffw != nullptr) ? w_post_ffw[i] : 1.0F;
    const float normed = NormValue(combined, inv_rms, w);
    if (post_norm_out != nullptr) {
      post_norm_out[i] = normed;
    }
    x_out[i] = (normed + attn_out[i]) * scale;
  }
}

__global__ void FfnTailKernel(
    const float* __restrict__ moe, const float* __restrict__ m,
    const float* __restrict__ attn_out, const float* __restrict__ w_post_ffw2,
    const float* __restrict__ w_post_ffw, const float* __restrict__ layer_scale,
    float eps, std::size_t dim, float* __restrict__ ffn_moe_out,
    float* __restrict__ combined_out, float* __restrict__ post_norm_out,
    float* __restrict__ x_out) {
  __shared__ float red[kThreads];
  FfnTailRow<float, false>(moe, m, attn_out, nullptr, w_post_ffw2, w_post_ffw,
                           layer_scale, eps, dim, ffn_moe_out, combined_out,
                           post_norm_out, x_out, red);
}

__global__ void FfnTailRowsKernel(
    const float* __restrict__ moe, const float* __restrict__ m,
    const float* __restrict__ attn_out, const float* __restrict__ w_post_ffw2,
    const float* __restrict__ w_post_ffw, const float* __restrict__ layer_scale,
    float eps, std::size_t dim, float* __restrict__ ffn_moe_out,
    float* __restrict__ combined_out, float* __restrict__ post_norm_out,
    float* __restrict__ x_out) {
  __shared__ float red[kThreads];
  const std::size_t off = static_cast<std::size_t>(blockIdx.x) * dim;
  FfnTailRow<float, false>(
      moe + off, m + off, attn_out + off, nullptr, w_post_ffw2, w_post_ffw,
      layer_scale, eps, dim,
      ffn_moe_out != nullptr ? ffn_moe_out + off : nullptr,
      combined_out != nullptr ? combined_out + off : nullptr,
      post_norm_out != nullptr ? post_norm_out + off : nullptr, x_out + off,
      red);
}

__global__ void FfnTailRowsHalfKernel(
    const float* __restrict__ moe, const __half* __restrict__ dense,
    const float* __restrict__ attn_out, const float* __restrict__ w_post_ffw1,
    const float* __restrict__ w_post_ffw2, const float* __restrict__ w_post_ffw,
    const float* __restrict__ layer_scale, float eps, std::size_t dim,
    float* __restrict__ x_out) {
  __shared__ float red[kThreads];
  const std::size_t off = static_cast<std::size_t>(blockIdx.x) * dim;
  FfnTailRow<__half, true>(moe + off, dense + off, attn_out + off, w_post_ffw1,
                           w_post_ffw2, w_post_ffw, layer_scale, eps, dim,
                           nullptr, nullptr, nullptr, x_out + off, red);
}

__global__ void NormRowsHalfKernel(const float* __restrict__ x,
                                   const float* __restrict__ w, float eps,
                                   std::size_t dim, __half* __restrict__ out) {
  __shared__ float red[kThreads];
  const std::size_t off = static_cast<std::size_t>(blockIdx.x) * dim;
  const float* row = x + off;
  __half* dst = out + off;
  float sum_sq = 0.0F;
  SquareSumTree(row, dim, red, &sum_sq);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
  for (std::size_t i = threadIdx.x; i < dim; i += kThreads) {
    const float ww = (w != nullptr) ? w[i] : 1.0F;
    dst[i] = static_cast<__half>(NormValue(row[i], inv_rms, ww));
  }
}

// Device helpers copied from the rows-verify GEMV so this file can run that
// per-pair body without changing the shared kernel. Names stay local. The
// arithmetic, the walk and the reduction order are the same.

struct G4qvBlk {
  int vx[4];
  int vy[4];
  float slo;
  float shi;
};

__device__ __forceinline__ int2 G4qvCodebook(int q4) {
  const uint32_t values0 = SUPERROC_FP4_STEPS.code[0];
  const uint32_t values1 = SUPERROC_FP4_STEPS.code[1];
  const uint32_t values2 = SUPERROC_FP4_STEPS.code[2];
  const uint32_t values3 = SUPERROC_FP4_STEPS.code[3];
  const uint32_t q_even = static_cast<uint32_t>(q4);
  const uint32_t q_odd = static_cast<uint32_t>(q4) >> 4;
  const uint32_t v_even_low =
      __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
  const uint32_t v_odd_low =
      __builtin_amdgcn_perm(values1, values0, q_odd & 0x07070707u);
  const uint32_t v_even_high =
      __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
  const uint32_t v_odd_high =
      __builtin_amdgcn_perm(values3, values2, q_odd & 0x07070707u);
  const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
  const uint32_t mask_odd = 0x03020100u | ((q_odd & 0x08080808u) >> 1);
  return make_int2(__builtin_amdgcn_perm(v_even_high, v_even_low, mask_even),
                   __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd));
}

__device__ __forceinline__ int G4qvLd32(const uint8_t* p) {
  return static_cast<int>(static_cast<uint32_t>(p[0]) |
                          (static_cast<uint32_t>(p[1]) << 8) |
                          (static_cast<uint32_t>(p[2]) << 16) |
                          (static_cast<uint32_t>(p[3]) << 24));
}

__device__ __forceinline__ G4qvBlk G4qvLoad(int qtype, const uint8_t* blk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  G4qvBlk c;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int2 v = G4qvCodebook(G4qvLd32(blk + 4 * l));
    c.vx[l] = v.x;
    c.vy[l] = v.y;
  }
  c.slo = superroc_fp4_ue4m3_half(blk[16]);
  c.shi = c.slo;
  if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4) {
    c.shi = superroc_fp4_ue4m3_half(blk[17]);
  }
  return c;
}

__device__ __forceinline__ float G4qvDot(const G4qvBlk& c, const int8_t* xq32,
                                        float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int* q8 = reinterpret_cast<const int*>(xq32);
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    sumi0 = static_cast<int>(__builtin_amdgcn_sudot4(true, c.vx[l], true,
                                                    q8[l + 0], sumi0, false));
    sumi1 = static_cast<int>(__builtin_amdgcn_sudot4(true, c.vy[l], true,
                                                    q8[l + 4], sumi1, false));
  }
  return xd * (c.slo * static_cast<float>(sumi0) +
               c.shi * static_cast<float>(sumi1));
}

__device__ __forceinline__ float G4qvLane0(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  union Bits {
    float f;
    unsigned u;
  };
  Bits a;
  Bits b;
  a.f = s;
  b.u = __builtin_amdgcn_permlanex16(0u, a.u, 0x76543210u, 0xfedcba98u, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false,
                                   false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false,
                                   false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false,
                                   false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false,
                                   false);
  a.f = a.f + b.f;
  return a.f;
}

template <int M>
__device__ __forceinline__ void G4qvDot2(int qtype, const uint8_t* w0,
                                        const uint8_t* w1, bool has1,
                                        const int8_t* xq, const float* xd,
                                        int k, int nblk, int tsz, int qb,
                                        float* s0, float* s1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  {
    const G4qvBlk c = G4qvLoad(qtype, w0 + static_cast<std::size_t>(qb) *
                                             static_cast<std::size_t>(tsz));
    const std::size_t xo = static_cast<std::size_t>(qb) * 32;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      s0[t] += G4qvDot(c, xq + static_cast<std::size_t>(t) *
                                   static_cast<std::size_t>(k) + xo,
                       xd[static_cast<std::size_t>(t) *
                              static_cast<std::size_t>(nblk) +
                          static_cast<std::size_t>(qb)]);
    }
  }
  if (has1) {
    const G4qvBlk c = G4qvLoad(qtype, w1 + static_cast<std::size_t>(qb) *
                                             static_cast<std::size_t>(tsz));
    const std::size_t xo = static_cast<std::size_t>(qb) * 32;
#pragma unroll
    for (int t = 0; t < M; ++t) {
      s1[t] += G4qvDot(c, xq + static_cast<std::size_t>(t) *
                                   static_cast<std::size_t>(k) + xo,
                       xd[static_cast<std::size_t>(t) *
                              static_cast<std::size_t>(nblk) +
                          static_cast<std::size_t>(qb)]);
    }
  }
}

template <int M>
__device__ __forceinline__ void G4qvWalk(int qtype, const uint8_t* w0,
                                        const uint8_t* w1, bool has1,
                                        const int8_t* xq, const float* xd,
                                        int k, int nblk, int tsz, int lane,
                                        float* even0, float* even1, float* odd0,
                                        float* odd1) {
  const int nsteps = nblk >> 5;
  const int tail = nblk & 31;
  int c = 0;
  for (; c + 1 < nsteps; c += 2) {
    G4qvDot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5),
               even0, even1);
    G4qvDot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz,
               lane + ((c + 1) << 5), odd0, odd1);
  }
  if (c < nsteps) {
    G4qvDot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5),
               even0, even1);
    ++c;
  }
  if (tail != 0 && lane < tail) {
    if ((c & 1) == 0) {
      G4qvDot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5),
                 even0, even1);
    } else {
      G4qvDot2<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane + (c << 5),
                 odd0, odd1);
    }
  }
}

// One pair, or the odd-row tail (write1 false). Same stores as the
// rows-verify kernel: token-major y[t * n + row], lane 0 only.
template <int M>
__device__ __forceinline__ void G4qvRows(int qtype, const uint8_t* w0,
                                        const uint8_t* w1, bool has1,
                                        const int8_t* xq, const float* xd,
                                        float* y, int k, int n, int row0,
                                        int row1, bool write1, int nblk,
                                        int tsz, int lane) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float even0[M];
  float even1[M];
  float odd0[M];
  float odd1[M];
#pragma unroll
  for (int t = 0; t < M; ++t) {
    even0[t] = 0.f;
    even1[t] = 0.f;
    odd0[t] = 0.f;
    odd1[t] = 0.f;
  }
  G4qvWalk<M>(qtype, w0, w1, has1, xq, xd, k, nblk, tsz, lane, even0, even1,
             odd0, odd1);
#pragma unroll
  for (int t = 0; t < M; ++t) {
    const float r0 = (0.f + G4qvLane0(even0[t])) + G4qvLane0(odd0[t]);
    if (lane == 0) {
      y[static_cast<std::size_t>(t) * static_cast<std::size_t>(n) +
        static_cast<std::size_t>(row0)] = r0;
    }
    if (write1) {
      const float r1 = (0.f + G4qvLane0(even1[t])) + G4qvLane0(odd1[t]);
      if (lane == 0) {
        y[static_cast<std::size_t>(t) * static_cast<std::size_t>(n) +
          static_cast<std::size_t>(row1)] = r1;
      }
    }
  }
}

__device__ __forceinline__ void G4qvPick(int global, int count,
                                        Gemma4QkvDesc d0, Gemma4QkvDesc d1,
                                        Gemma4QkvDesc d2, Gemma4QkvDesc* it,
                                        int* local) {
  int g = global;
  *it = d0;
  if (count > 1 && g >= ((d0.rows + 1) >> 1)) {
    g -= (d0.rows + 1) >> 1;
    *it = d1;
    if (count > 2 && g >= ((d1.rows + 1) >> 1)) {
      g -= (d1.rows + 1) >> 1;
      *it = d2;
    }
  }
  *local = g;
}

template <int M>
__device__ __forceinline__ void G4qvOnePair(int qtype, const Gemma4QkvDesc& it,
                                           int local, const int8_t* xq,
                                           const float* xd, int k, int lane) {
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k >> 5;
  const uint8_t* W = static_cast<const uint8_t*>(it.w);
  if constexpr (M <= 6) {
    const int npair = it.rows >> 1;
    if (local < npair) {
      const int row0 = local << 1;
      const uint8_t* w0 =
          W + static_cast<std::size_t>(row0) * it.row_bytes;
      G4qvRows<M>(qtype, w0, w0 + it.row_bytes, true, xq, xd, it.y, k, it.rows,
                 row0, row0 + 1, true, nblk, tsz, lane);
    } else if ((it.rows & 1) != 0) {
      const int row0 = npair << 1;
      const uint8_t* w0 =
          W + static_cast<std::size_t>(row0) * it.row_bytes;
      G4qvRows<M>(qtype, w0, w0, false, xq, xd, it.y, k, it.rows, row0, row0,
                 false, nblk, tsz, lane);
    }
  } else {
    const int row0 = local << 1;
    const int row1 = row0 + 1;
    const bool has1 = row1 < it.rows;
    const uint8_t* w0 = W + static_cast<std::size_t>(row0) * it.row_bytes;
    G4qvRows<M>(qtype, w0, has1 ? w0 + it.row_bytes : w0, has1, xq, xd, it.y, k,
               it.rows, row0, row1, has1, nblk, tsz, lane);
  }
}

// m = 2..8. One wave per concatenated row-pair. The body is the pair body
// of superroc_fp4_k_gemv_verify_mt<M>.
template <int M>
__global__ void G4qvGroupMt(int count, Gemma4QkvDesc d0, Gemma4QkvDesc d1,
                            Gemma4QkvDesc d2, int qtype, const int8_t* xq,
                            const float* xd, int k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  Gemma4QkvDesc it;
  int local = 0;
  G4qvPick(static_cast<int>(blockIdx.x), count, d0, d1, d2, &it, &local);
  if (local < 0 || local >= ((it.rows + 1) >> 1)) {
    return;
  }
  G4qvOnePair<M>(qtype, it, local, xq, xd, k, static_cast<int>(threadIdx.x));
}

// m = 9..16. Two waves, the same split the rows dispatch uses: wave 0
// owns activation rows 0..7, wave 1 owns the rest. Each wave runs the
// pair body of the verify kernel for its own width.
template <int MB>
__global__ void G4qvGroupWide(int count, Gemma4QkvDesc d0, Gemma4QkvDesc d1,
                              Gemma4QkvDesc d2, int qtype, const int8_t* xq,
                              const float* xd, int k) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  Gemma4QkvDesc it;
  int local = 0;
  G4qvPick(static_cast<int>(blockIdx.x), count, d0, d1, d2, &it, &local);
  if (local < 0 || local >= ((it.rows + 1) >> 1)) {
    return;
  }
  const int nblk = k >> 5;
  const int8_t* wxq = wave == 0 ? xq : xq + static_cast<std::size_t>(8) * k;
  const float* wxd =
      wave == 0 ? xd : xd + static_cast<std::size_t>(8) * nblk;
  float* base = it.y;
  if (wave != 0) {
    const std::size_t off =
        static_cast<std::size_t>(8) * static_cast<std::size_t>(it.rows);
    it.y = base + off;
  }
  if (wave == 0) {
    G4qvOnePair<8>(qtype, it, local, wxq, wxd, k, lane);
  } else {
    G4qvOnePair<MB>(qtype, it, local, wxq, wxd, k, lane);
  }
}

// Same quant the rows-verify entry launches: one thread per 32 values,
// the signed maximum, scale = max / 127, code = round(x / scale).
__global__ void G4qvQuant(const float* x, int8_t* qs, float* ds, int nb) {
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= nb) {
    return;
  }
  const float* xb = x + static_cast<std::size_t>(b) * 32;
  float amax = 0.f;
  float maxv = 0.f;
  for (int j = 0; j < 32; ++j) {
    const float v = xb[j];
    const float a = fabsf(v);
    if (a > amax) {
      amax = a;
      maxv = v;
    }
  }
  const float d = maxv / 127.f;
  const float id = d != 0.f ? 1.0f / d : 0.f;
  ds[b] = d;
  int8_t* qb = qs + static_cast<std::size_t>(b) * 32;
  for (int j = 0; j < 32; ++j) {
    qb[j] = static_cast<int8_t>(roundf(xb[j] * id));
  }
}

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + kThreads - 1) / kThreads);
}

Gemma4Status Launched() {
  return hipGetLastError() == hipSuccess ? Gemma4Status::kOk
                                         : Gemma4Status::kLaunchFailed;
}

}  // namespace

Gemma4Status Gemma4Scale(float* x, std::size_t n, float s, hipStream_t stream) {
  if (x == nullptr || n == 0) {
    return Gemma4Status::kBadArgument;
  }
  ScaleKernel<<<Blocks(n), kThreads, 0, stream>>>(x, n, s);
  return Launched();
}

Gemma4Status Gemma4RouterInput(const float* x, const float* vec, float s,
                               float eps, std::size_t dim, std::size_t rows,
                               float* out, hipStream_t stream) {
  if (x == nullptr || vec == nullptr || out == nullptr || dim == 0 ||
      rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  RouterInputKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      x, vec, s, eps, dim, out);
  return Launched();
}

Gemma4Status Gemma4AddScale(const float* a, const float* b, const float* scale,
                            std::size_t n, float* out, hipStream_t stream) {
  if (a == nullptr || b == nullptr || scale == nullptr || out == nullptr ||
      n == 0) {
    return Gemma4Status::kBadArgument;
  }
  AddScaleKernel<<<Blocks(n), kThreads, 0, stream>>>(a, b, scale, n, out);
  return Launched();
}

Gemma4Status Gemma4Softcap(float* x, std::size_t n, float cap,
                           hipStream_t stream) {
  if (x == nullptr || n == 0 || !(cap > 0.0F)) {
    return Gemma4Status::kBadArgument;
  }
  SoftcapKernel<<<Blocks(n), kThreads, 0, stream>>>(x, n, cap, 1.0F / cap);
  return Launched();
}

namespace {
/// SoftcapKernel's cap.
struct HeadCap : superroc::hip::split_head::CappedRow {
  float inv_cap;
  __device__ float Bend(float logit) const {
    return tanhf(logit * inv_cap) * cap;
  }
};
}  // namespace

std::unique_ptr<superroc::hip::split_head::Rows> Gemma4SplitHeadRows(
    const void* embd, superroc::core::GgmlType type, std::size_t vocab,
    std::size_t width, float cap) {
  if (embd == nullptr || !(cap > 0.0F)) {
    return nullptr;
  }
  return superroc::hip::GemvHeadRows(
      embd, type, width, HeadCap{{cap}, 1.0F / cap},
      [=](const float* x, float* logits, int n, hipStream_t stream) {
        if (n == 1) {
          superroc::hip::LaunchGEMV(embd, type, x, logits, vocab, width, stream);
        } else {
          superroc::hip::LaunchBatchedQuantGEMMFp32(
              type, embd, x, logits, static_cast<std::size_t>(n), vocab, width,
              stream);
        }
        return hipGetLastError() == hipSuccess &&
               Gemma4Softcap(logits, static_cast<std::size_t>(n) * vocab, cap,
                             stream) == Gemma4Status::kOk;
      });
}

Gemma4Status Gemma4AttnTail(const float* o, const float* x,
                            const float* w_post_attn, const float* w_ffn_norm,
                            const float* w_router_scale, float router_s,
                            const float* w_pre_ffw2, float eps, std::size_t dim,
                            float* attn_post_norm_out, float* attn_out,
                            float* m_out, float* router_in_out,
                            float* moe_in_out, hipStream_t stream) {
  if (o == nullptr || x == nullptr || w_router_scale == nullptr ||
      attn_out == nullptr || m_out == nullptr || router_in_out == nullptr ||
      moe_in_out == nullptr || dim == 0) {
    return Gemma4Status::kBadArgument;
  }
  AttnTailKernel<<<1, kThreads, 0, stream>>>(
      o, x, w_post_attn, w_ffn_norm, w_router_scale, router_s, w_pre_ffw2, eps,
      dim, attn_post_norm_out, attn_out, m_out, router_in_out, moe_in_out);
  return Launched();
}

Gemma4Status Gemma4FfnTail(const float* moe, const float* m,
                           const float* attn_out, const float* w_post_ffw2,
                           const float* w_post_ffw, const float* layer_scale,
                           float eps, std::size_t dim, float* ffn_moe_out,
                           float* combined_out, float* post_norm_out,
                           float* x_out, hipStream_t stream) {
  if (moe == nullptr || m == nullptr || attn_out == nullptr ||
      layer_scale == nullptr || x_out == nullptr || dim == 0) {
    return Gemma4Status::kBadArgument;
  }
  FfnTailKernel<<<1, kThreads, 0, stream>>>(
      moe, m, attn_out, w_post_ffw2, w_post_ffw, layer_scale, eps, dim,
      ffn_moe_out, combined_out, post_norm_out, x_out);
  return Launched();
}

Gemma4Status Gemma4AttnTailRows(
    const float* o, const float* x, const float* w_post_attn,
    const float* w_ffn_norm, const float* w_router_scale, float router_s,
    const float* w_pre_ffw2, float eps, std::size_t dim, std::uint32_t rows,
    float* attn_post_norm_out, float* attn_out, float* m_out,
    float* router_in_out, float* moe_in_out, hipStream_t stream) {
  if (o == nullptr || x == nullptr || w_router_scale == nullptr ||
      attn_out == nullptr || m_out == nullptr || router_in_out == nullptr ||
      moe_in_out == nullptr || dim == 0 || rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  AttnTailRowsKernel<<<rows, kThreads, 0, stream>>>(
      o, x, w_post_attn, w_ffn_norm, w_router_scale, router_s, w_pre_ffw2, eps,
      dim, attn_post_norm_out, attn_out, m_out, router_in_out, moe_in_out);
  return Launched();
}

Gemma4Status Gemma4FfnTailRows(const float* moe, const float* m,
                               const float* attn_out, const float* w_post_ffw2,
                               const float* w_post_ffw,
                               const float* layer_scale, float eps,
                               std::size_t dim, std::uint32_t rows,
                               float* ffn_moe_out, float* combined_out,
                               float* post_norm_out, float* x_out,
                               hipStream_t stream) {
  if (moe == nullptr || m == nullptr || attn_out == nullptr ||
      layer_scale == nullptr || x_out == nullptr || dim == 0 || rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  FfnTailRowsKernel<<<rows, kThreads, 0, stream>>>(
      moe, m, attn_out, w_post_ffw2, w_post_ffw, layer_scale, eps, dim,
      ffn_moe_out, combined_out, post_norm_out, x_out);
  return Launched();
}

Gemma4Status Gemma4AttnTailRowsHalf(
    const __half* o, const float* x, const float* w_post_attn,
    const float* w_ffn_norm, const float* w_router_scale, float router_s,
    const float* w_pre_ffw2, float eps, std::size_t dim, std::uint32_t rows,
    float* attn_out, __half* m_out, float* router_in_out, __half* moe_in_out,
    hipStream_t stream) {
  if (o == nullptr || x == nullptr || w_router_scale == nullptr ||
      attn_out == nullptr || m_out == nullptr || router_in_out == nullptr ||
      moe_in_out == nullptr || dim == 0 || rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  AttnTailRowsHalfKernel<<<rows, kThreads, 0, stream>>>(
      o, x, w_post_attn, w_ffn_norm, w_router_scale, router_s, w_pre_ffw2, eps,
      dim, attn_out, m_out, router_in_out, moe_in_out);
  return Launched();
}

Gemma4Status Gemma4FfnTailRowsHalf(
    const float* moe, const __half* dense, const float* attn_out,
    const float* w_post_ffw1, const float* w_post_ffw2, const float* w_post_ffw,
    const float* layer_scale, float eps, std::size_t dim, std::uint32_t rows,
    float* x_out, hipStream_t stream) {
  if (moe == nullptr || dense == nullptr || attn_out == nullptr ||
      w_post_ffw1 == nullptr || layer_scale == nullptr || x_out == nullptr ||
      dim == 0 || rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  FfnTailRowsHalfKernel<<<rows, kThreads, 0, stream>>>(
      moe, dense, attn_out, w_post_ffw1, w_post_ffw2, w_post_ffw, layer_scale,
      eps, dim, x_out);
  return Launched();
}

Gemma4Status Gemma4NormRowsHalf(const float* x, const float* w, float eps,
                                std::size_t dim, std::uint32_t rows,
                                __half* out, hipStream_t stream) {
  if (x == nullptr || w == nullptr || out == nullptr || dim == 0 || rows == 0) {
    return Gemma4Status::kBadArgument;
  }
  NormRowsHalfKernel<<<rows, kThreads, 0, stream>>>(x, w, eps, dim, out);
  return Launched();
}

Gemma4Status Gemma4QkvVerifyGroup(int qtype, const Gemma4QkvDesc* desc,
                                  int count, const float* x, std::int8_t* xq,
                                  float* xd, int k, int m,
                                  hipStream_t stream) {
  static const int force_refuse = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_FP4_FORCE_REFUSE");
    return (env != nullptr && env[0] == '1') ? 1 : 0;
  }();
  if (force_refuse != 0) {
    return Gemma4Status::kBadArgument;
  }
  if (desc == nullptr || x == nullptr || xq == nullptr || xd == nullptr ||
      count < 1 || count > 3 || k <= 0 || (k % 32) != 0 || m < 2 || m > 16) {
    return Gemma4Status::kBadArgument;
  }
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
      qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) {
    return Gemma4Status::kBadArgument;
  }
  const std::size_t rb = superroc_fp4_row_bytes(qtype, k);
  if (rb == 0) {
    return Gemma4Status::kBadArgument;
  }
  Gemma4QkvDesc d[3]{};
  int grid = 0;
  for (int i = 0; i < count; ++i) {
    if (desc[i].w == nullptr || desc[i].y == nullptr || desc[i].rows <= 0 ||
        desc[i].row_bytes != rb) {
      return Gemma4Status::kBadArgument;
    }
    const int pairs = (desc[i].rows + 1) >> 1;
    if (pairs <= 0 || grid > INT_MAX - pairs) {
      return Gemma4Status::kBadArgument;
    }
    d[i] = desc[i];
    grid += pairs;
  }
  const int nb = (m * k) / 32;
  constexpr int kQuantThreads = 256;
  G4qvQuant<<<(nb + kQuantThreads - 1) / kQuantThreads, kQuantThreads, 0,
              stream>>>(x, xq, xd, nb);
  if (Launched() != Gemma4Status::kOk) {
    return Gemma4Status::kLaunchFailed;
  }
  switch (m) {
    case 2:
      G4qvGroupMt<2><<<static_cast<unsigned>(grid), 32, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 3:
      G4qvGroupMt<3><<<static_cast<unsigned>(grid), 32, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 4:
      G4qvGroupMt<4><<<static_cast<unsigned>(grid), 32, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 5:
      G4qvGroupMt<5><<<static_cast<unsigned>(grid), 32, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 6:
      G4qvGroupMt<6><<<static_cast<unsigned>(grid), 32, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 7:
      G4qvGroupMt<7><<<static_cast<unsigned>(grid), 32, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 8:
      G4qvGroupMt<8><<<static_cast<unsigned>(grid), 32, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 9:
      G4qvGroupWide<1><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 10:
      G4qvGroupWide<2><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 11:
      G4qvGroupWide<3><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 12:
      G4qvGroupWide<4><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 13:
      G4qvGroupWide<5><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 14:
      G4qvGroupWide<6><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 15:
      G4qvGroupWide<7><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    case 16:
      G4qvGroupWide<8><<<static_cast<unsigned>(grid), 64, 0, stream>>>(
          count, d[0], d[1], d[2], qtype, xq, xd, k);
      break;
    default:
      return Gemma4Status::kBadArgument;
  }
  return Launched();
}

}  // namespace superroc::models::gemma4::gpu
