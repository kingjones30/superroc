// gemma4_ops.hip — implementations of gemma4_ops.hpp. Every operator follows
// the CPU reference's arithmetic order (reference.cpp): f32 multiplies in the
// written order, the square sum of the norm in a fixed tree.

#include <cmath>

#include "src/models/gemma4/hip/gemma4_ops.hpp"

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
__device__ void SquareSumTree(const float* __restrict__ row, std::size_t dim,
                              float* red, float* out_sum) {
  const std::size_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float val = row[i];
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
__device__ void AttnTailRow(
    const float* __restrict__ o, const float* __restrict__ x,
    const float* __restrict__ w_post_attn, const float* __restrict__ w_ffn_norm,
    const float* __restrict__ w_router_scale, float router_s,
    const float* __restrict__ w_pre_ffw2, float eps, std::size_t dim,
    float* __restrict__ attn_post_norm_out, float* __restrict__ attn_out,
    float* __restrict__ m_out, float* __restrict__ router_in_out,
    float* __restrict__ moe_in_out, float* red) {
  const std::size_t tid = threadIdx.x;

  float sum_sq = 0.0F;
  SquareSumTree(o, dim, red, &sum_sq);
  const float inv_rms_o = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float w = (w_post_attn != nullptr) ? w_post_attn[i] : 1.0F;
    const float normed = NormValue(o[i], inv_rms_o, w);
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
    m_out[i] = (val * inv_rms) * w_norm;
    moe_in_out[i] = (val * inv_rms) * w_moe;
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
  AttnTailRow(o, x, w_post_attn, w_ffn_norm, w_router_scale, router_s,
              w_pre_ffw2, eps, dim, attn_post_norm_out, attn_out, m_out,
              router_in_out, moe_in_out, red);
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
  AttnTailRow(
      o + off, x + off, w_post_attn, w_ffn_norm, w_router_scale, router_s,
      w_pre_ffw2, eps, dim,
      attn_post_norm_out != nullptr ? attn_post_norm_out + off : nullptr,
      attn_out + off, m_out + off, router_in_out + off, moe_in_out + off, red);
}

/// One block for one row: the feed-forward tail of the decode block. The
/// residual value is recomputed from its operands where it is needed again,
/// which is the same pair of multiplies and the same add. `red` is the
/// caller's shared reduction array.
__device__ void FfnTailRow(
    const float* __restrict__ moe, const float* __restrict__ m,
    const float* __restrict__ attn_out, const float* __restrict__ w_post_ffw2,
    const float* __restrict__ w_post_ffw, const float* __restrict__ layer_scale,
    float eps, std::size_t dim, float* __restrict__ ffn_moe_out,
    float* __restrict__ combined_out, float* __restrict__ post_norm_out,
    float* __restrict__ x_out, float* red) {
  const std::size_t tid = threadIdx.x;

  float sum_sq = 0.0F;
  SquareSumTree(moe, dim, red, &sum_sq);
  const float inv_rms_moe = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += kThreads) {
    const float w = (w_post_ffw2 != nullptr) ? w_post_ffw2[i] : 1.0F;
    const float normed = NormValue(moe[i], inv_rms_moe, w);
    if (ffn_moe_out != nullptr) {
      ffn_moe_out[i] = normed;
    }
    const float combined = m[i] + normed;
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
  FfnTailRow(moe, m, attn_out, w_post_ffw2, w_post_ffw, layer_scale, eps, dim,
             ffn_moe_out, combined_out, post_norm_out, x_out, red);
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
  FfnTailRow(moe + off, m + off, attn_out + off, w_post_ffw2, w_post_ffw,
             layer_scale, eps, dim,
             ffn_moe_out != nullptr ? ffn_moe_out + off : nullptr,
             combined_out != nullptr ? combined_out + off : nullptr,
             post_norm_out != nullptr ? post_norm_out + off : nullptr,
             x_out + off, red);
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

}  // namespace superroc::models::gemma4::gpu
