// Flint split-K "flash-decoding" attention (decode). Copied from
// Lfm2SplitKernelA (fp32 head-major) and Lfm2CombineKernelB; head_dim 128,
// windowed range, sinks in the combine.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/hip/rows_epilogue.hpp"
#include "src/core/amd/wmma.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/flint/hip/flint_matrix_attention.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "src/models/qwen/hip/detail/attention_prompt_rows.hpp"
#include "src/models/qwen/hip/kernels/small_batch_gemm.hpp"
#include "src/models/qwen/vision/rope.hpp"

namespace superroc::hip {
namespace {

constexpr std::uint32_t kCombineBlock = 128U;
// The fused QK-rope and router kernels keep the 256-thread block of the kernels
// they replace (PerHeadRMSNormKernel, Lfm2MoeDotF16Kernel, Lfm2MoePickKernel), so
// their reduction trees stay bit-identical.
constexpr std::uint32_t kFlintFuseThreads = 256U;
constexpr std::uint32_t kTeam = 32U;
constexpr std::uint32_t kTeams = 4U;
constexpr std::uint32_t kSplitThreads = kTeam * kTeams;
constexpr std::uint32_t kMaxGroup = 8U;
constexpr std::uint32_t kFixedHeadDim = 128U;
constexpr std::uint32_t kMaxSplits = 128U;

FlintLaunchStatus Ok() noexcept { return {true, nullptr}; }

FlintLaunchStatus Bad(const char* error) noexcept { return {false, error}; }

FlintLaunchStatus CheckLaunch(const char* what) noexcept {
  if (hipGetLastError() != hipSuccess) {
    return Bad(what);
  }
  return Ok();
}

__device__ __forceinline__ void FlintKvLoad8(const float* p, float* out) {
  const float4 lo = *reinterpret_cast<const float4*>(p);
  const float4 hi = *reinterpret_cast<const float4*>(p + 4);
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = lo.z;
  out[3] = lo.w;
  out[4] = hi.x;
  out[5] = hi.y;
  out[6] = hi.z;
  out[7] = hi.w;
}

__device__ __forceinline__ std::size_t FlintKvSlot(
    std::uint32_t pos, std::uint32_t max_context) {
  return max_context != 0U ? static_cast<std::size_t>(pos) % max_context
                           : static_cast<std::size_t>(pos);
}

__device__ __forceinline__ std::size_t FlintKvRow(std::uint32_t layer,
                                                  std::uint32_t kvh,
                                                  std::uint32_t pos,
                                                  std::uint32_t max_context,
                                                  std::uint32_t num_kv_heads) {
  return (static_cast<std::size_t>(layer) * num_kv_heads + kvh) * max_context +
         FlintKvSlot(pos, max_context);
}

template <std::uint32_t kGroup>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelA(const float* __restrict__ q,
                      const float* __restrict__ k_cache,
                      const float* __restrict__ v_cache,
                      float* __restrict__ partial, std::uint32_t layer,
                      const std::uint32_t* __restrict__ d_pos,
                      std::uint32_t window, std::uint32_t max_context,
                      std::uint32_t num_heads, std::uint32_t num_kv_heads,
                      std::uint32_t head_dim, std::uint32_t n_splits) {
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  if (kvh >= num_kv_heads || s >= n_splits) {
    return;
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t n = *d_pos + 1U;
  const std::uint32_t begin = (window != 0U && n > window) ? n - window : 0U;
  const std::uint32_t chunk = (n - begin + n_splits - 1U) / n_splits;
  const std::uint32_t start = begin + s * chunk;
  const std::uint32_t end = start + chunk < n ? start + chunk : n;

  __shared__ float qsm[kGroup][128];
  __shared__ float team_m[kTeams][kGroup];
  __shared__ float team_l[kTeams][kGroup];
  __shared__ float team_acc[kTeams][kGroup][128];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t team = tid / kTeam;
  const std::uint32_t lane = tid % kTeam;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const float* qh = q + static_cast<std::size_t>(kvh) * group * head_dim;
  for (std::uint32_t i = tid; i < group * 128U; i += blockDim.x) {
    qsm[i / 128U][i % 128U] = qh[i] * scale;
  }
  __syncthreads();

  float m[kGroup];
  float l[kGroup];
  float a[4][kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      a[k][g] = 0.0F;
    }
  }

  for (std::uint32_t tb = start + team * kTeam; tb < end;
       tb += kTeams * kTeam) {
    const std::uint32_t tn = end - tb < kTeam ? end - tb : kTeam;
    const bool live = lane < tn;
    float w[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      w[g] = 0.0F;
    }
    if (live) {
      const float* krow =
          k_cache + FlintKvRow(layer, kvh, tb + lane, max_context,
                               num_kv_heads) *
                        128U;
      for (std::uint32_t c = 0; c < 128U; c += 8U) {
        float k8[8];
        FlintKvLoad8(krow + c, k8);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          if (g < group) {
            float dot = w[g];
#pragma unroll
            for (std::uint32_t d = 0; d < 8U; ++d) {
              dot += qsm[g][c + d] * k8[d];
            }
            w[g] = dot;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      if (g < group) {
        const float score = live ? w[g] : -INFINITY;
        float tmax = score;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                        static_cast<int>(kTeam)));
        }
        const float m_new = fmaxf(m[g], tmax);
        const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
        const float resc = expf(m[g] - m_ref);
        const float p = live ? expf(score - m_ref) : 0.0F;
        float tsum = p;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tsum += __shfl_xor(tsum, static_cast<int>(off),
                             static_cast<int>(kTeam));
        }
        l[g] = l[g] * resc + tsum;
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] *= resc;
        }
        m[g] = m_new;
        w[g] = p;
      }
    }
    for (std::uint32_t j = 0; j < tn; ++j) {
      const std::size_t vbase =
          FlintKvRow(layer, kvh, tb + j, max_context, num_kv_heads) * 128U;
      float vk[4];
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        vk[k] = v_cache[vbase + lane + 32U * k];
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        if (g < group) {
          const float wj =
              __shfl(w[g], static_cast<int>(j), static_cast<int>(kTeam));
#pragma unroll
          for (std::uint32_t k = 0; k < 4U; ++k) {
            a[k][g] += wj * vk[k];
          }
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    if (g < group) {
      if (lane == 0U) {
        team_m[team][g] = m[g];
        team_l[team][g] = l[g];
      }
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        team_acc[team][g][lane + 32U * k] = a[k][g];
      }
    }
  }
  __syncthreads();
  const std::uint32_t row = head_dim + 2U;
  for (std::uint32_t i = tid; i < group * row; i += blockDim.x) {
    const std::uint32_t g = i / row;
    const std::uint32_t j = i % row;
    float big = -INFINITY;
    for (std::uint32_t t = 0; t < kTeams; ++t) {
      big = fmaxf(big, team_m[t][g]);
    }
    float val = 0.0F;
    if (big == -INFINITY) {
      val = j == 0U ? -INFINITY : 0.0F;
    } else if (j == 0U) {
      val = big;
    } else {
      for (std::uint32_t t = 0; t < kTeams; ++t) {
        const float e = expf(team_m[t][g] - big);
        val += e * (j == 1U ? team_l[t][g] : team_acc[t][g][j - 2U]);
      }
    }
    const std::uint32_t h = kvh * group + g;
    partial[(static_cast<std::size_t>(h) * n_splits + s) * row + j] = val;
  }
}

// Verification rows: FlintSplitKernelA for `rows` consecutive positions
// start_pos .. start_pos + rows - 1 in one launch (blockIdx.x = row,
// blockIdx.y = kv head, blockIdx.z = split, so the rows of one (kv head,
// split) tile are adjacent in launch order and share its K/V through cache).
// Each block runs the FlintSplitKernelA body unchanged on its own row's q,
// causal end and partial plane (row r at partial + r * num_heads * n_splits *
// (head_dim + 2)), so every row's partials are bit-identical to its own
// one-token launch. FlintCombineKernelBRows reads that layout.
template <std::uint32_t kGroup>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelRowsA(const float* __restrict__ q,
                      const float* __restrict__ k_cache,
                      const float* __restrict__ v_cache,
                      float* __restrict__ partial, std::uint32_t layer,
                      std::uint32_t start_pos, std::uint32_t window,
                      std::uint32_t max_context,
                      std::uint32_t num_heads, std::uint32_t num_kv_heads,
                      std::uint32_t head_dim, std::uint32_t n_splits) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t nsub =
      (group >= kGroup && (group % kGroup) == 0) ? group / kGroup : 1U;
  const std::uint32_t kvh = blockIdx.y / nsub;
  const std::uint32_t sub = blockIdx.y % nsub;
  const std::uint32_t s = blockIdx.z;
  if (kvh >= num_kv_heads || s >= n_splits) {
    return;
  }
  const std::uint32_t rem = group - sub * kGroup;
  const std::uint32_t heads_live = rem < kGroup ? rem : kGroup;
  const std::uint32_t n = start_pos + r + 1U;
  q += static_cast<std::size_t>(r) * num_heads * head_dim;
  partial += static_cast<std::size_t>(r) * num_heads * n_splits *
             (head_dim + 2U);
  const std::uint32_t begin = (window != 0U && n > window) ? n - window : 0U;
  const std::uint32_t chunk = (n - begin + n_splits - 1U) / n_splits;
  const std::uint32_t start = begin + s * chunk;
  const std::uint32_t end = start + chunk < n ? start + chunk : n;

  __shared__ float qsm[kGroup][128];
  __shared__ float team_m[kTeams][kGroup];
  __shared__ float team_l[kTeams][kGroup];
  __shared__ float team_acc[kTeams][kGroup][128];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t team = tid / kTeam;
  const std::uint32_t lane = tid % kTeam;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const float* qh = q + static_cast<std::size_t>(kvh * group + sub * kGroup) *
                             head_dim;
  for (std::uint32_t i = tid; i < heads_live * 128U; i += blockDim.x) {
    qsm[i / 128U][i % 128U] = qh[i] * scale;
  }
  __syncthreads();

  float m[kGroup];
  float l[kGroup];
  float a[4][kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      a[k][g] = 0.0F;
    }
  }

  for (std::uint32_t tb = start + team * kTeam; tb < end;
       tb += kTeams * kTeam) {
    const std::uint32_t tn = end - tb < kTeam ? end - tb : kTeam;
    const bool live = lane < tn;
    float w[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      w[g] = 0.0F;
    }
    if (live) {
      const float* krow =
          k_cache + FlintKvRow(layer, kvh, tb + lane, max_context,
                               num_kv_heads) *
                        128U;
      for (std::uint32_t c = 0; c < 128U; c += 8U) {
        float k8[8];
        FlintKvLoad8(krow + c, k8);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          if (g < heads_live) {
            float dot = w[g];
#pragma unroll
            for (std::uint32_t d = 0; d < 8U; ++d) {
              dot += qsm[g][c + d] * k8[d];
            }
            w[g] = dot;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      if (g < heads_live) {
        const float score = live ? w[g] : -INFINITY;
        float tmax = score;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                        static_cast<int>(kTeam)));
        }
        const float m_new = fmaxf(m[g], tmax);
        const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
        const float resc = expf(m[g] - m_ref);
        const float p = live ? expf(score - m_ref) : 0.0F;
        float tsum = p;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tsum += __shfl_xor(tsum, static_cast<int>(off),
                             static_cast<int>(kTeam));
        }
        l[g] = l[g] * resc + tsum;
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] *= resc;
        }
        m[g] = m_new;
        w[g] = p;
      }
    }
    for (std::uint32_t j = 0; j < tn; ++j) {
      const std::size_t vbase =
          FlintKvRow(layer, kvh, tb + j, max_context, num_kv_heads) * 128U;
      float vk[4];
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        vk[k] = v_cache[vbase + lane + 32U * k];
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        if (g < heads_live) {
          const float wj =
              __shfl(w[g], static_cast<int>(j), static_cast<int>(kTeam));
#pragma unroll
          for (std::uint32_t k = 0; k < 4U; ++k) {
            a[k][g] += wj * vk[k];
          }
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    if (g < heads_live) {
      if (lane == 0U) {
        team_m[team][g] = m[g];
        team_l[team][g] = l[g];
      }
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        team_acc[team][g][lane + 32U * k] = a[k][g];
      }
    }
  }
  __syncthreads();
  const std::uint32_t row = head_dim + 2U;
  for (std::uint32_t i = tid; i < heads_live * row; i += blockDim.x) {
    const std::uint32_t g = i / row;
    const std::uint32_t j = i % row;
    float big = -INFINITY;
    for (std::uint32_t t = 0; t < kTeams; ++t) {
      big = fmaxf(big, team_m[t][g]);
    }
    float val = 0.0F;
    if (big == -INFINITY) {
      val = j == 0U ? -INFINITY : 0.0F;
    } else if (j == 0U) {
      val = big;
    } else {
      for (std::uint32_t t = 0; t < kTeams; ++t) {
        const float e = expf(team_m[t][g] - big);
        val += e * (j == 1U ? team_l[t][g] : team_acc[t][g][j - 2U]);
      }
    }
    const std::uint32_t h = kvh * group + sub * kGroup + g;
    partial[(static_cast<std::size_t>(h) * n_splits + s) * row + j] = val;
  }
}

__device__ __forceinline__ void FlintCombineBodyB(
                                    const float* __restrict__ partial,
                                    float* __restrict__ out,
                                    const float* __restrict__ sinks,
                                    std::uint32_t num_heads,
                                    std::uint32_t head_dim,
                                    std::uint32_t n_splits) {
  const std::uint32_t h = blockIdx.x;
  if (h >= num_heads) {
    return;
  }
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) {
    return;
  }
  const float* p =
      partial + static_cast<std::size_t>(h) * n_splits * (head_dim + 2U);
  float gmax = sinks != nullptr ? sinks[h] : -INFINITY;
  for (std::uint32_t sp = 0; sp < n_splits; ++sp) {
    const float m = p[static_cast<std::size_t>(sp) * (head_dim + 2U)];
    if (m > gmax) {
      gmax = m;
    }
  }
  float num = 0.0F;
  float den = sinks != nullptr ? expf(sinks[h] - gmax) : 0.0F;
  for (std::uint32_t sp = 0; sp < n_splits; ++sp) {
    const std::size_t base = static_cast<std::size_t>(sp) * (head_dim + 2U);
    const float w = gmax == -INFINITY ? 0.0F : expf(p[base] - gmax);
    num += w * p[base + 2U + d];
    den += w * p[base + 1U];
  }
  out[static_cast<std::size_t>(h) * head_dim + d] =
      den == 0.0F ? 0.0F : num / den;
}

// Prefetching combine (SUPERROC_FLINT_COMBINE_PF=1). Same outputs as
// FlintCombineBodyB bit for bit: the same max over the splits in split order,
// the same per-split weight expression, the same `num += w * v` and
// `den += w * l` in split order. Only the loads change: the splits' m and l
// values are staged into LDS once per block (instead of every thread walking
// them serially), each split's weight is computed once and shared, and each
// thread issues its value loads sixteen splits at a time before it uses them,
// so a deep context (64 or 128 splits) no longer waits on one dependent
// global load per split.
constexpr std::uint32_t kCombinePfBatch = 16U;

__device__ __forceinline__ void FlintCombineBodyPf(
    const float* __restrict__ partial, float* __restrict__ out,
    const float* __restrict__ sinks, std::uint32_t num_heads,
    std::uint32_t head_dim, std::uint32_t n_splits, std::uint32_t h) {
  __shared__ float sm_m[kMaxSplits];
  __shared__ float sm_l[kMaxSplits];
  __shared__ float sm_w[kMaxSplits];
  if (h >= num_heads || n_splits > kMaxSplits) {
    return;  // uniform over the block
  }
  const std::uint32_t d = threadIdx.x;
  const std::size_t row = static_cast<std::size_t>(head_dim) + 2U;
  const float* p = partial + static_cast<std::size_t>(h) * n_splits * row;
  for (std::uint32_t sp = d; sp < n_splits; sp += blockDim.x) {
    sm_m[sp] = p[static_cast<std::size_t>(sp) * row];
    sm_l[sp] = p[static_cast<std::size_t>(sp) * row + 1U];
  }
  __syncthreads();
  float gmax = sinks != nullptr ? sinks[h] : -INFINITY;
  for (std::uint32_t sp = 0; sp < n_splits; ++sp) {
    const float m = sm_m[sp];
    if (m > gmax) {
      gmax = m;
    }
  }
  for (std::uint32_t sp = d; sp < n_splits; sp += blockDim.x) {
    sm_w[sp] = gmax == -INFINITY ? 0.0F : expf(sm_m[sp] - gmax);
  }
  __syncthreads();
  if (d >= head_dim) {
    return;
  }
  float num = 0.0F;
  float den = sinks != nullptr ? expf(sinks[h] - gmax) : 0.0F;
  for (std::uint32_t sp0 = 0; sp0 < n_splits; sp0 += kCombinePfBatch) {
    float v[kCombinePfBatch];
#pragma unroll
    for (std::uint32_t i = 0; i < kCombinePfBatch; ++i) {
      v[i] = sp0 + i < n_splits
                 ? p[static_cast<std::size_t>(sp0 + i) * row + 2U + d]
                 : 0.0F;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < kCombinePfBatch; ++i) {
      if (sp0 + i < n_splits) {
        const float w = sm_w[sp0 + i];
        num += w * v[i];
        den += w * sm_l[sp0 + i];
      }
    }
  }
  out[static_cast<std::size_t>(h) * head_dim + d] =
      den == 0.0F ? 0.0F : num / den;
}

__global__ void __launch_bounds__(kCombineBlock)
    FlintCombineKernelPf(const float* __restrict__ partial,
                         float* __restrict__ out,
                         const float* __restrict__ sinks,
                         std::uint32_t num_heads, std::uint32_t head_dim,
                         std::uint32_t n_splits) {
  FlintCombineBodyPf(partial, out, sinks, num_heads, head_dim, n_splits,
                     blockIdx.x);
}

// Rows form (blockIdx.z = row) of the prefetching combine.
__global__ void __launch_bounds__(kCombineBlock)
    FlintCombineKernelPfRows(const float* __restrict__ partial,
                             float* __restrict__ out,
                             const float* __restrict__ sinks,
                             std::uint32_t num_heads, std::uint32_t head_dim,
                             std::uint32_t n_splits) {
  const std::size_t r = blockIdx.z;
  FlintCombineBodyPf(partial + r * num_heads * n_splits * (head_dim + 2U),
                     out + r * num_heads * head_dim, sinks, num_heads, head_dim,
                     n_splits, blockIdx.x);
}

__global__ void FlintCombineKernelB(const float* __restrict__ partial,
                                    float* __restrict__ out,
                                    const float* __restrict__ sinks,
                                    std::uint32_t num_heads,
                                    std::uint32_t head_dim,
                                    std::uint32_t n_splits) {
  FlintCombineBodyB(partial, out, sinks, num_heads, head_dim, n_splits);
}

// Rows form (blockIdx.z = row) of the combine.
__global__ void FlintCombineKernelBRows(const float* __restrict__ partial,
                                    float* __restrict__ out,
                                    const float* __restrict__ sinks,
                                    std::uint32_t num_heads,
                                    std::uint32_t head_dim,
                                    std::uint32_t n_splits) {
  const std::size_t r = blockIdx.z;
  FlintCombineBodyB(
      partial + r * num_heads * n_splits * (head_dim + 2U),
      out + r * num_heads * head_dim, sinks, num_heads, head_dim, n_splits);
}

__device__ __forceinline__ std::uint32_t FlintMirrorSlot(std::uint32_t q,
                                                             std::uint32_t r) {
  return q < r ? q + r : q - r;
}

__global__ void FlintWriteKvDevPosKernel(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    std::uint32_t layer, const std::uint32_t* __restrict__ d_pos,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t ring_rows) {
  const std::uint32_t kv_h = blockIdx.x;
  const std::uint32_t pos = *d_pos;
  if (kv_h >= num_kv_heads || threadIdx.x >= head_dim ||
      pos >= max_context) {
    return;
  }
  const std::size_t dst =
      (((static_cast<std::size_t>(layer) * num_kv_heads + kv_h) * max_context +
        pos) *
       head_dim) +
      threadIdx.x;
  const std::size_t src =
      static_cast<std::size_t>(kv_h) * head_dim + threadIdx.x;
  k_cache[dst] = k[src];
  v_cache[dst] = v[src];
  if (ring_rows != 0U) {
    const std::uint32_t mirror = FlintMirrorSlot(pos, ring_rows);
    const std::size_t mdst =
        (((static_cast<std::size_t>(layer) * num_kv_heads + kv_h) *
              max_context +
          mirror) *
         head_dim) +
        threadIdx.x;
    k_cache[mdst] = k[src];
    v_cache[mdst] = v[src];
  }
}

__device__ __forceinline__ std::size_t FlintKvRowF16(std::uint32_t layer,
                                                     std::uint32_t kvh,
                                                     std::uint32_t pos,
                                                     std::uint32_t max_context,
                                                     std::uint32_t num_kv_heads) {
  return (static_cast<std::size_t>(layer) * max_context +
          FlintKvSlot(pos, max_context)) *
             num_kv_heads +
         kvh;
}

template <std::uint32_t kGroup>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelAF16(const float* __restrict__ q,
                         const __half* __restrict__ k_cache,
                         const __half* __restrict__ v_cache,
                         float* __restrict__ partial, std::uint32_t layer,
                         const std::uint32_t* __restrict__ d_pos,
                         std::uint32_t window, std::uint32_t max_context,
                         std::uint32_t num_heads, std::uint32_t num_kv_heads,
                         std::uint32_t head_dim, std::uint32_t n_splits) {
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  if (kvh >= num_kv_heads || s >= n_splits) {
    return;
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t n = *d_pos + 1U;
  const std::uint32_t begin = (window != 0U && n > window) ? n - window : 0U;
  const std::uint32_t chunk = (n - begin + n_splits - 1U) / n_splits;
  const std::uint32_t start = begin + s * chunk;
  const std::uint32_t end = start + chunk < n ? start + chunk : n;

  __shared__ float qsm[kGroup][128];
  __shared__ float team_m[kTeams][kGroup];
  __shared__ float team_l[kTeams][kGroup];
  __shared__ float team_acc[kTeams][kGroup][128];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t team = tid / kTeam;
  const std::uint32_t lane = tid % kTeam;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const float* qh = q + static_cast<std::size_t>(kvh) * group * head_dim;
  for (std::uint32_t i = tid; i < group * 128U; i += blockDim.x) {
    qsm[i / 128U][i % 128U] = qh[i] * scale;
  }
  __syncthreads();

  float m[kGroup];
  float l[kGroup];
  float a[4][kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      a[k][g] = 0.0F;
    }
  }

  for (std::uint32_t tb = start + team * kTeam; tb < end;
       tb += kTeams * kTeam) {
    const std::uint32_t tn = end - tb < kTeam ? end - tb : kTeam;
    const bool live = lane < tn;
    float w[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      w[g] = 0.0F;
    }
    if (live) {
      const __half* krow =
          k_cache + FlintKvRowF16(layer, kvh, tb + lane, max_context,
                                  num_kv_heads) *
                        128U;
      for (std::uint32_t c = 0; c < 128U; c += 8U) {
        float k8[8];
#pragma unroll
        for (std::uint32_t d = 0; d < 8U; ++d) {
          k8[d] = __half2float(krow[c + d]);
        }
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          if (g < group) {
            float dot = w[g];
#pragma unroll
            for (std::uint32_t d = 0; d < 8U; ++d) {
              dot += qsm[g][c + d] * k8[d];
            }
            w[g] = dot;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      if (g < group) {
        const float score = live ? w[g] : -INFINITY;
        float tmax = score;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                        static_cast<int>(kTeam)));
        }
        const float m_new = fmaxf(m[g], tmax);
        const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
        const float resc = expf(m[g] - m_ref);
        const float p = live ? expf(score - m_ref) : 0.0F;
        float tsum = p;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tsum += __shfl_xor(tsum, static_cast<int>(off),
                             static_cast<int>(kTeam));
        }
        l[g] = l[g] * resc + tsum;
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] *= resc;
        }
        m[g] = m_new;
        w[g] = p;
      }
    }
    for (std::uint32_t j = 0; j < tn; ++j) {
      const std::size_t vbase =
          FlintKvRowF16(layer, kvh, tb + j, max_context, num_kv_heads) * 128U;
      float vk[4];
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        vk[k] = __half2float(v_cache[vbase + lane + 32U * k]);
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        if (g < group) {
          const float wj =
              __shfl(w[g], static_cast<int>(j), static_cast<int>(kTeam));
#pragma unroll
          for (std::uint32_t k = 0; k < 4U; ++k) {
            a[k][g] += wj * vk[k];
          }
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    if (g < group) {
      if (lane == 0U) {
        team_m[team][g] = m[g];
        team_l[team][g] = l[g];
      }
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        team_acc[team][g][lane + 32U * k] = a[k][g];
      }
    }
  }
  __syncthreads();
  const std::uint32_t row = head_dim + 2U;
  for (std::uint32_t i = tid; i < group * row; i += blockDim.x) {
    const std::uint32_t g = i / row;
    const std::uint32_t j = i % row;
    float big = -INFINITY;
    for (std::uint32_t t = 0; t < kTeams; ++t) {
      big = fmaxf(big, team_m[t][g]);
    }
    float val = 0.0F;
    if (big == -INFINITY) {
      val = j == 0U ? -INFINITY : 0.0F;
    } else if (j == 0U) {
      val = big;
    } else {
      for (std::uint32_t t = 0; t < kTeams; ++t) {
        const float e = expf(team_m[t][g] - big);
        val += e * (j == 1U ? team_l[t][g] : team_acc[t][g][j - 2U]);
      }
    }
    const std::uint32_t h = kvh * group + g;
    partial[(static_cast<std::size_t>(h) * n_splits + s) * row + j] = val;
  }
}

// Wide-read F16 split pass (SUPERROC_FLINT_ATTN_WIDE=1), for a fixed group
// size G. Same block/split map, same 32-position tiles in the same order per
// team, same per-element arithmetic, team reduction and partial layout as
// FlintSplitKernelAF16, so `partial` is bit-identical. Only the reads change:
// for a full tile every lane issues its whole K row (sixteen 16-byte loads)
// before any of the math, V is read with one 8-byte load per tile row (lane
// j owns dims 4j .. 4j+3, so a tile row is one coalesced 256-byte read), and
// the V loop is unrolled so the shuffle source lane is a constant. The V
// update is an explicit fma of the shuffled weight, as in the reference
// kernel, so the unrolled loop cannot fold the rescale multiply into it
// instead. A partial tile (fewer than 32 positions) takes the same
// arithmetic with guarded loads.
// Row address for a ring layer whose rows [chunk_start, chunk_start +
// chunk_rows) were written before the attention pass: a key position p that
// is older than chunk_start and whose ring slot was overwritten by the batch
// ((p + ring_rows) in [chunk_start, chunk_start + chunk_rows)) reads the
// saved backup row instead of the live slot. `base` already includes the
// layer and KV head offsets; backup is the token-major fp16 backup plane.
__device__ __forceinline__ const __half* FlintWideF16RingRow(
    const __half* __restrict__ base, const __half* __restrict__ backup,
    std::uint32_t kvh, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::size_t pos_stride,
    std::uint32_t chunk_start, std::uint32_t chunk_rows) {
  if (backup != nullptr && chunk_rows != 0U && pos < chunk_start) {
    const std::uint64_t shifted = static_cast<std::uint64_t>(pos) + max_context;
    if (shifted >= static_cast<std::uint64_t>(chunk_start)) {
      const std::uint64_t r =
          shifted - static_cast<std::uint64_t>(chunk_start);
      if (r < static_cast<std::uint64_t>(chunk_rows)) {
        return backup +
               (static_cast<std::size_t>(r) * num_kv_heads + kvh) * 128U;
      }
    }
  }
  return base + FlintKvSlot(pos, max_context) * pos_stride;
}

// kSub serves one G-head sub-block of a wider query group: head0 is
// sub's offset inside the KV head's group (kvh * group + sub * G), and the
// partials land at the matching global query head. With kSub false the body
// is the one-token kernel's unchanged (head0 = kvh * G). kBackup redirects
// overwritten ring rows to the verification backup planes.
template <std::uint32_t G, bool kSub = false, bool kBackup = false>
__device__ __forceinline__ void FlintSplitBodyWideF16(
                            const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            float* __restrict__ partial, std::uint32_t layer,
                            const std::uint32_t* __restrict__ d_pos,
                            std::uint32_t window, std::uint32_t max_context,
                            std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, std::uint32_t n_splits,
    std::uint32_t kvh, std::uint32_t s,
    std::uint32_t num_heads = 0U, std::uint32_t sub = 0U,
    const __half* __restrict__ backup_k = nullptr,
    const __half* __restrict__ backup_v = nullptr,
    std::uint32_t chunk_start = 0U, std::uint32_t chunk_rows = 0U) {
  if constexpr (!kBackup) {
    static_cast<void>(backup_k);
    static_cast<void>(backup_v);
    static_cast<void>(chunk_start);
    static_cast<void>(chunk_rows);
  }
  if (kvh >= num_kv_heads || s >= n_splits) {
    return;
  }
  std::uint32_t head0 = kvh * G;
  if constexpr (kSub) {
    const std::uint32_t group = num_heads / num_kv_heads;
    head0 = kvh * group + sub * G;
  } else {
    static_cast<void>(num_heads);
    static_cast<void>(sub);
  }
  const std::uint32_t n = *d_pos + 1U;
  const std::uint32_t begin = (window != 0U && n > window) ? n - window : 0U;
  const std::uint32_t chunk = (n - begin + n_splits - 1U) / n_splits;
  const std::uint32_t start = begin + s * chunk;
  const std::uint32_t end = start + chunk < n ? start + chunk : n;

  __shared__ float qsm[G][128];
  __shared__ float team_m[kTeams][G];
  __shared__ float team_l[kTeams][G];
  __shared__ float team_acc[kTeams][G][128];

  const std::uint32_t tid = threadIdx.x;
  // A team is one wave: readfirstlane makes the team index (and so every
  // tile base) a scalar, so tile row addresses are scalar base + lane offset.
  const std::uint32_t team = static_cast<std::uint32_t>(
      __builtin_amdgcn_readfirstlane(static_cast<int>(tid / kTeam)));
  const std::uint32_t lane = tid % kTeam;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const float* qh = q + static_cast<std::size_t>(head0) * head_dim;
  for (std::uint32_t i = tid; i < G * 128U; i += blockDim.x) {
    qsm[i / 128U][i % 128U] = qh[i] * scale;
  }
  __syncthreads();

  // Row of position p for this kv head: base + p * pos_stride (elements).
  const std::size_t pos_stride = static_cast<std::size_t>(num_kv_heads) * 128U;
  const std::size_t head_base =
      (static_cast<std::size_t>(layer) * max_context * num_kv_heads + kvh) *
      128U;
  const __half* kb = k_cache + head_base;
  const __half* vb = v_cache + head_base;

  float m[G];
  float l[G];
  float a[4][G];
#pragma unroll
  for (std::uint32_t g = 0; g < G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      a[k][g] = 0.0F;
    }
  }

  for (std::uint32_t tb = start + team * kTeam; tb < end;
       tb += kTeams * kTeam) {
    const std::uint32_t tn = end - tb < kTeam ? end - tb : kTeam;
    const bool live = lane < tn;
    float w[G];
#pragma unroll
    for (std::uint32_t g = 0; g < G; ++g) {
      w[g] = 0.0F;
    }
    if (tn == kTeam) {
      // Compiler barrier: keeps the q reads from shared memory inside the
      // tile instead of holding all G*128 values in registers across tiles.
      asm volatile("" ::: "memory");
      uint4 kr[16];
      const __half* krow;
      if constexpr (kBackup) {
        krow = FlintWideF16RingRow(kb, backup_k, kvh, tb + lane,
                                   max_context, num_kv_heads, pos_stride,
                                   chunk_start, chunk_rows);
      } else {
        krow = kb + FlintKvSlot(tb + lane, max_context) * pos_stride;
      }
      const uint4* kp = reinterpret_cast<const uint4*>(krow);
#pragma unroll
      for (std::uint32_t c = 0; c < 16U; ++c) {
        kr[c] = kp[c];
      }
      // Scheduling barrier: every K load of the tile is issued before the
      // first arithmetic, so one wave has the tile's K rows in flight.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (std::uint32_t c = 0; c < 16U; ++c) {
        const __half* kh = reinterpret_cast<const __half*>(&kr[c]);
        float k8[8];
#pragma unroll
        for (std::uint32_t d = 0; d < 8U; ++d) {
          k8[d] = __half2float(kh[d]);
        }
#pragma unroll
        for (std::uint32_t g = 0; g < G; ++g) {
          float dot = w[g];
#pragma unroll
          for (std::uint32_t d = 0; d < 8U; ++d) {
            dot += qsm[g][c * 8U + d] * k8[d];
          }
          w[g] = dot;
        }
      }
#pragma unroll
      for (std::uint32_t g = 0; g < G; ++g) {
        const float score = w[g];
        float tmax = score;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                        static_cast<int>(kTeam)));
        }
        const float m_new = fmaxf(m[g], tmax);
        const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
        const float resc = expf(m[g] - m_ref);
        const float p = expf(score - m_ref);
        float tsum = p;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tsum += __shfl_xor(tsum, static_cast<int>(off),
                             static_cast<int>(kTeam));
        }
        l[g] = l[g] * resc + tsum;
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] *= resc;
        }
        m[g] = m_new;
        w[g] = p;
      }
#pragma unroll
      for (std::uint32_t j = 0; j < kTeam; ++j) {
        const __half* vrow;
        if constexpr (kBackup) {
          vrow = FlintWideF16RingRow(vb, backup_v, kvh, tb + j,
                                     max_context, num_kv_heads, pos_stride,
                                     chunk_start, chunk_rows);
        } else {
          vrow = vb + FlintKvSlot(tb + j, max_context) * pos_stride;
        }
        const uint2 vq =
            *reinterpret_cast<const uint2*>(vrow + 4U * lane);
        const __half* vh = reinterpret_cast<const __half*>(&vq);
        float vk[4];
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          vk[k] = __half2float(vh[k]);
        }
#pragma unroll
        for (std::uint32_t g = 0; g < G; ++g) {
          const float wj = __int_as_float(__builtin_amdgcn_readlane(
              __float_as_int(w[g]), static_cast<int>(j)));
#pragma unroll
          for (std::uint32_t k = 0; k < 4U; ++k) {
            a[k][g] = __builtin_fmaf(wj, vk[k], a[k][g]);
          }
        }
      }
      continue;
    }
    if (live) {
      const __half* krow;
      if constexpr (kBackup) {
        krow = FlintWideF16RingRow(kb, backup_k, kvh, tb + lane,
                                   max_context, num_kv_heads, pos_stride,
                                   chunk_start, chunk_rows);
      } else {
        krow = kb + FlintKvSlot(tb + lane, max_context) * pos_stride;
      }
      const uint4* kp = reinterpret_cast<const uint4*>(krow);
      for (std::uint32_t c = 0; c < 16U; ++c) {
        const uint4 raw = kp[c];
        const __half* kh = reinterpret_cast<const __half*>(&raw);
        float k8[8];
#pragma unroll
        for (std::uint32_t d = 0; d < 8U; ++d) {
          k8[d] = __half2float(kh[d]);
        }
#pragma unroll
        for (std::uint32_t g = 0; g < G; ++g) {
          float dot = w[g];
#pragma unroll
          for (std::uint32_t d = 0; d < 8U; ++d) {
            dot += qsm[g][c * 8U + d] * k8[d];
          }
          w[g] = dot;
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < G; ++g) {
      const float score = live ? w[g] : -INFINITY;
      float tmax = score;
      for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
        tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                      static_cast<int>(kTeam)));
      }
      const float m_new = fmaxf(m[g], tmax);
      const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
      const float resc = expf(m[g] - m_ref);
      const float p = live ? expf(score - m_ref) : 0.0F;
      float tsum = p;
      for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
        tsum += __shfl_xor(tsum, static_cast<int>(off),
                           static_cast<int>(kTeam));
      }
      l[g] = l[g] * resc + tsum;
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        a[k][g] *= resc;
      }
      m[g] = m_new;
      w[g] = p;
    }
    for (std::uint32_t j = 0; j < tn; ++j) {
      const __half* vrow;
      if constexpr (kBackup) {
        vrow = FlintWideF16RingRow(vb, backup_v, kvh, tb + j, max_context,
                                   num_kv_heads, pos_stride, chunk_start,
                                   chunk_rows);
      } else {
        vrow = vb + FlintKvSlot(tb + j, max_context) * pos_stride;
      }
      const uint2 quad =
          *reinterpret_cast<const uint2*>(vrow + 4U * lane);
      const __half* vh = reinterpret_cast<const __half*>(&quad);
      float vk[4];
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        vk[k] = __half2float(vh[k]);
      }
#pragma unroll
      for (std::uint32_t g = 0; g < G; ++g) {
        const float wj =
            __shfl(w[g], static_cast<int>(j), static_cast<int>(kTeam));
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] = __builtin_fmaf(wj, vk[k], a[k][g]);
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t g = 0; g < G; ++g) {
    if (lane == 0U) {
      team_m[team][g] = m[g];
      team_l[team][g] = l[g];
    }
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      team_acc[team][g][4U * lane + k] = a[k][g];
    }
  }
  __syncthreads();
  const std::uint32_t row = head_dim + 2U;
  for (std::uint32_t i = tid; i < G * row; i += blockDim.x) {
    const std::uint32_t g = i / row;
    const std::uint32_t j = i % row;
    float big = -INFINITY;
    for (std::uint32_t t = 0; t < kTeams; ++t) {
      big = fmaxf(big, team_m[t][g]);
    }
    float val = 0.0F;
    if (big == -INFINITY) {
      val = j == 0U ? -INFINITY : 0.0F;
    } else if (j == 0U) {
      val = big;
    } else {
      for (std::uint32_t t = 0; t < kTeams; ++t) {
        const float e = expf(team_m[t][g] - big);
        val += e * (j == 1U ? team_l[t][g] : team_acc[t][g][j - 2U]);
      }
    }
    const std::uint32_t h = head0 + g;
    partial[(static_cast<std::size_t>(h) * n_splits + s) * row + j] = val;
  }
}

template <std::uint32_t G>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelWideF16(const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            float* __restrict__ partial, std::uint32_t layer,
                            const std::uint32_t* __restrict__ d_pos,
                            std::uint32_t window, std::uint32_t max_context,
                            std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, std::uint32_t n_splits) {
  FlintSplitBodyWideF16<G>(q, k_cache, v_cache, partial, layer, d_pos, window,
                           max_context, num_kv_heads, head_dim, n_splits,
                           blockIdx.x, blockIdx.y);
}

// Rows form for verification: blockIdx.x is the row, (blockIdx.y, blockIdx.z)
// the one-token launch's (KV head, split), so the rows of one split tile run
// next to each other and read the same K/V lines. Row r reads its own query,
// position and partial block; every block runs the one-token body unchanged,
// so each row's partials are bit-identical to its own launch.
template <std::uint32_t G>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelWideF16Rows(const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            float* __restrict__ partial, std::uint32_t layer,
                            const std::uint32_t* __restrict__ d_pos,
                            std::uint32_t window, std::uint32_t max_context,
                            std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, std::uint32_t n_splits) {
  const std::size_t r = blockIdx.x;
  const std::size_t q_stride = static_cast<std::size_t>(num_kv_heads) * G *
                               head_dim;
  const std::size_t p_stride = static_cast<std::size_t>(num_kv_heads) * G *
                               n_splits * (head_dim + 2U);
  FlintSplitBodyWideF16<G>(q + r * q_stride, k_cache, v_cache,
                           partial + r * p_stride, layer, d_pos + r, window,
                           max_context, num_kv_heads, head_dim, n_splits,
                           blockIdx.y, blockIdx.z);
}

// Rows form for a wider query group (group 16): blockIdx.y is
// kv_head * nsub + sub, and each block handles G of the group's heads with
// the wide F16 body above. blockIdx.x is the row. Query and partial strides
// use num_heads, so every row's partials keep the rows-form layout
// FlintCombineKernelBRows reads.
template <std::uint32_t G>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelWideF16GroupRows(const float* __restrict__ q,
                                     const __half* __restrict__ k_cache,
                                     const __half* __restrict__ v_cache,
                                     float* __restrict__ partial,
                                     std::uint32_t layer,
                                     const std::uint32_t* __restrict__ d_pos,
                                     std::uint32_t window,
                                     std::uint32_t max_context,
                                     std::uint32_t num_heads,
                                     std::uint32_t num_kv_heads,
                                     std::uint32_t head_dim,
                                     std::uint32_t n_splits) {
  const std::uint32_t nsub = (num_heads / num_kv_heads) / G;
  const std::uint32_t kvh = blockIdx.y / nsub;
  const std::uint32_t sub = blockIdx.y % nsub;
  const std::size_t r = blockIdx.x;
  const std::size_t q_stride = static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t p_stride =
      static_cast<std::size_t>(num_heads) * n_splits * (head_dim + 2U);
  FlintSplitBodyWideF16<G, true>(
      q + r * q_stride, k_cache, v_cache, partial + r * p_stride, layer,
      d_pos + r, window, max_context, num_kv_heads, head_dim, n_splits, kvh,
      blockIdx.z, num_heads, sub);
}

// Ring-layer twin of FlintSplitKernelWideF16GroupRows: the same rows layout
// and wide F16 body, with overwritten ring rows read from the verification
// backup planes (see FlintWideF16RingRow).
template <std::uint32_t G>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelWideF16GroupRowsRing(const float* __restrict__ q,
                                         const __half* __restrict__ k_cache,
                                         const __half* __restrict__ v_cache,
                                         float* __restrict__ partial,
                                         std::uint32_t layer,
                                         const std::uint32_t* __restrict__ d_pos,
                                         std::uint32_t window,
                                         std::uint32_t max_context,
                                         std::uint32_t num_heads,
                                         std::uint32_t num_kv_heads,
                                         std::uint32_t head_dim,
                                         std::uint32_t n_splits,
                                         const __half* __restrict__ backup_k,
                                         const __half* __restrict__ backup_v,
                                         std::uint32_t chunk_start,
                                         std::uint32_t chunk_rows) {
  const std::uint32_t nsub = (num_heads / num_kv_heads) / G;
  const std::uint32_t kvh = blockIdx.y / nsub;
  const std::uint32_t sub = blockIdx.y % nsub;
  const std::size_t r = blockIdx.x;
  const std::size_t q_stride = static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t p_stride =
      static_cast<std::size_t>(num_heads) * n_splits * (head_dim + 2U);
  FlintSplitBodyWideF16<G, true, true>(
      q + r * q_stride, k_cache, v_cache, partial + r * p_stride, layer,
      d_pos + r, window, max_context, num_kv_heads, head_dim, n_splits, kvh,
      blockIdx.z, num_heads, sub, backup_k, backup_v, chunk_start,
      chunk_rows);
}

// Sliding-window-specialised F16 split-K partial
// (SUPERROC_FLINT_ATTN_SWAWIN=1). Identical block/split map (one block per KV
// head and split), identical per-team key assignment, ascending-key score
// order, online softmax, team reduction and partial layout to
// FlintSplitKernelAF16, so the partials are bit-identical. Only the global
// fetches of the split's K rows change: instead of the live lanes of team 0
// gathering one 16-byte chunk per key row in a dependent 16-step chain (the
// 513-key window puts only ~33 keys in a split, so 96 of 128 threads idle),
// all 128 threads stage the chunk into LDS once with coalesced 16-byte loads
// (16 threads per 256-byte row) and q is staged as float4. V uses one 64-bit
// quad per lane (dims 4*lane..4*lane+3), a load shape already verified bit-identical.
// The host selects this kernel only for window != 0, group == kMaxGroup and
// ceil(window / n_splits) <= kSwaLdsRows.
constexpr std::uint32_t kSwaLdsRows = 40U;

__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelAF16Swa(const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            float* __restrict__ partial, std::uint32_t layer,
                            const std::uint32_t* __restrict__ d_pos,
                            std::uint32_t window, std::uint32_t max_context,
                            std::uint32_t num_heads,
                            std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, std::uint32_t n_splits) {
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  if (kvh >= num_kv_heads || s >= n_splits) {
    return;
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t n = *d_pos + 1U;
  const std::uint32_t begin = (window != 0U && n > window) ? n - window : 0U;
  const std::uint32_t chunk = (n - begin + n_splits - 1U) / n_splits;
  const std::uint32_t start = begin + s * chunk;
  const std::uint32_t end = start + chunk < n ? start + chunk : n;
  const std::uint32_t rows = end > start ? end - start : 0U;
  if (group != kMaxGroup || rows > kSwaLdsRows) {
    return;
  }

  __shared__ float qsm[kMaxGroup][128];
  __shared__ __align__(16) __half klds[kSwaLdsRows][128];
  __shared__ float team_m[kTeams][kMaxGroup];
  __shared__ float team_l[kTeams][kMaxGroup];
  __shared__ float team_acc[kTeams][kMaxGroup][128];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t team = tid / kTeam;
  const std::uint32_t lane = tid % kTeam;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));

  // Stage this KV head's q group once with 128-bit loads. Each element is the
  // same q * scale the scalar staging produced.
  const float* qh = q + static_cast<std::size_t>(kvh) * kMaxGroup * 128U;
  for (std::uint32_t i = tid; i < (kMaxGroup * 128U) / 4U; i += kSplitThreads) {
    const float4 v = *reinterpret_cast<const float4*>(qh + 4U * i);
    const std::uint32_t flat = 4U * i;
    float* dst = &qsm[flat / 128U][flat % 128U];
    dst[0] = v.x * scale;
    dst[1] = v.y * scale;
    dst[2] = v.z * scale;
    dst[3] = v.w * scale;
  }
  // Stage the split's K rows into LDS with coalesced 16-byte loads: 16 threads
  // per row, one 128-thread pass covers 8 rows.
  for (std::uint32_t i = tid; i < rows * 16U; i += kSplitThreads) {
    const std::uint32_t r = i / 16U;
    const std::uint32_t c = (i % 16U) * 8U;
    const __half* src = k_cache + FlintKvRowF16(layer, kvh, start + r,
                                                max_context, num_kv_heads) *
                                        128U +
                                    c;
    *reinterpret_cast<uint4*>(&klds[r][c]) =
        *reinterpret_cast<const uint4*>(src);
  }
  __syncthreads();

  float m[kMaxGroup];
  float l[kMaxGroup];
  float a[4][kMaxGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      a[k][g] = 0.0F;
    }
  }

  for (std::uint32_t tb = start + team * kTeam; tb < end;
       tb += kTeams * kTeam) {
    const std::uint32_t tn = end - tb < kTeam ? end - tb : kTeam;
    const bool live = lane < tn;
    float w[kMaxGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
      w[g] = 0.0F;
    }
    if (live) {
      const __half* krow = &klds[tb + lane - start][0];
      for (std::uint32_t c = 0; c < 128U; c += 8U) {
        float k8[8];
#pragma unroll
        for (std::uint32_t d = 0; d < 8U; ++d) {
          k8[d] = __half2float(krow[c + d]);
        }
#pragma unroll
        for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
          float dot = w[g];
#pragma unroll
          for (std::uint32_t d = 0; d < 8U; ++d) {
            dot += qsm[g][c + d] * k8[d];
          }
          w[g] = dot;
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
      const float score = live ? w[g] : -INFINITY;
      float tmax = score;
      for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
        tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                      static_cast<int>(kTeam)));
      }
      const float m_new = fmaxf(m[g], tmax);
      const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
      const float resc = expf(m[g] - m_ref);
      const float p = live ? expf(score - m_ref) : 0.0F;
      float tsum = p;
      for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
        tsum += __shfl_xor(tsum, static_cast<int>(off),
                           static_cast<int>(kTeam));
      }
      l[g] = l[g] * resc + tsum;
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        a[k][g] *= resc;
      }
      m[g] = m_new;
      w[g] = p;
    }
    for (std::uint32_t j = 0; j < tn; ++j) {
      const std::size_t vbase =
          FlintKvRowF16(layer, kvh, tb + j, max_context, num_kv_heads) * 128U;
      const uint2 quad =
          *reinterpret_cast<const uint2*>(v_cache + vbase + 4U * lane);
      const __half* vh = reinterpret_cast<const __half*>(&quad);
      float vk[4];
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        vk[k] = __half2float(vh[k]);
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
        const float wj =
            __shfl(w[g], static_cast<int>(j), static_cast<int>(kTeam));
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] += wj * vk[k];
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
    if (lane == 0U) {
      team_m[team][g] = m[g];
      team_l[team][g] = l[g];
    }
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      team_acc[team][g][lane * 4U + k] = a[k][g];
    }
  }
  __syncthreads();
  const std::uint32_t row = head_dim + 2U;
  for (std::uint32_t i = tid; i < kMaxGroup * row; i += kSplitThreads) {
    const std::uint32_t g = i / row;
    const std::uint32_t j = i % row;
    float big = -INFINITY;
    for (std::uint32_t t = 0; t < kTeams; ++t) {
      big = fmaxf(big, team_m[t][g]);
    }
    float val = 0.0F;
    if (big == -INFINITY) {
      val = j == 0U ? -INFINITY : 0.0F;
    } else if (j == 0U) {
      val = big;
    } else {
      for (std::uint32_t t = 0; t < kTeams; ++t) {
        const float e = expf(team_m[t][g] - big);
        val += e * (j == 1U ? team_l[t][g] : team_acc[t][g][j - 2U]);
      }
    }
    const std::uint32_t h = kvh * kMaxGroup + g;
    partial[(static_cast<std::size_t>(h) * n_splits + s) * row + j] = val;
  }
}

// Window kernel with wide V reads (SUPERROC_FLINT_SWA_WIDEV=1): the kernel
// above with one change, for a full 32-position tile every lane loads all 32
// V quads before the first update and the update loop is unrolled (constant
// source lane, explicit fma as the reference compiles it). Same K staging,
// scores, online softmax, update order and partial layout, so the partials
// are bit-identical.
__device__ __forceinline__ void FlintSplitBodyAF16SwaWide(
                            const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            float* __restrict__ partial, std::uint32_t layer,
                            const std::uint32_t* __restrict__ d_pos,
                            std::uint32_t window, std::uint32_t max_context,
                            std::uint32_t num_heads,
                            std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, std::uint32_t n_splits,
    std::uint32_t kvh, std::uint32_t s) {
  if (kvh >= num_kv_heads || s >= n_splits) {
    return;
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t n = *d_pos + 1U;
  const std::uint32_t begin = (window != 0U && n > window) ? n - window : 0U;
  const std::uint32_t chunk = (n - begin + n_splits - 1U) / n_splits;
  const std::uint32_t start = begin + s * chunk;
  const std::uint32_t end = start + chunk < n ? start + chunk : n;
  const std::uint32_t rows = end > start ? end - start : 0U;
  if (group != kMaxGroup || rows > kSwaLdsRows) {
    return;
  }

  __shared__ float qsm[kMaxGroup][128];
  __shared__ __align__(16) __half klds[kSwaLdsRows][128];
  __shared__ float team_m[kTeams][kMaxGroup];
  __shared__ float team_l[kTeams][kMaxGroup];
  __shared__ float team_acc[kTeams][kMaxGroup][128];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t team = static_cast<std::uint32_t>(
      __builtin_amdgcn_readfirstlane(static_cast<int>(tid / kTeam)));
  const std::uint32_t lane = tid % kTeam;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));

  // Stage this KV head's q group once with 128-bit loads. Each element is the
  // same q * scale the scalar staging produced.
  const float* qh = q + static_cast<std::size_t>(kvh) * kMaxGroup * 128U;
  for (std::uint32_t i = tid; i < (kMaxGroup * 128U) / 4U; i += kSplitThreads) {
    const float4 v = *reinterpret_cast<const float4*>(qh + 4U * i);
    const std::uint32_t flat = 4U * i;
    float* dst = &qsm[flat / 128U][flat % 128U];
    dst[0] = v.x * scale;
    dst[1] = v.y * scale;
    dst[2] = v.z * scale;
    dst[3] = v.w * scale;
  }
  // Stage the split's K rows into LDS with coalesced 16-byte loads: 16 threads
  // per row, one 128-thread pass covers 8 rows.
  for (std::uint32_t i = tid; i < rows * 16U; i += kSplitThreads) {
    const std::uint32_t r = i / 16U;
    const std::uint32_t c = (i % 16U) * 8U;
    const __half* src = k_cache + FlintKvRowF16(layer, kvh, start + r,
                                                max_context, num_kv_heads) *
                                        128U +
                                    c;
    *reinterpret_cast<uint4*>(&klds[r][c]) =
        *reinterpret_cast<const uint4*>(src);
  }
  __syncthreads();

  float m[kMaxGroup];
  float l[kMaxGroup];
  float a[4][kMaxGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      a[k][g] = 0.0F;
    }
  }

  for (std::uint32_t tb = start + team * kTeam; tb < end;
       tb += kTeams * kTeam) {
    const std::uint32_t tn = end - tb < kTeam ? end - tb : kTeam;
    const bool live = lane < tn;
    float w[kMaxGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
      w[g] = 0.0F;
    }
    if (live) {
      const __half* krow = &klds[tb + lane - start][0];
      for (std::uint32_t c = 0; c < 128U; c += 8U) {
        float k8[8];
#pragma unroll
        for (std::uint32_t d = 0; d < 8U; ++d) {
          k8[d] = __half2float(krow[c + d]);
        }
#pragma unroll
        for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
          float dot = w[g];
#pragma unroll
          for (std::uint32_t d = 0; d < 8U; ++d) {
            dot += qsm[g][c + d] * k8[d];
          }
          w[g] = dot;
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
      const float score = live ? w[g] : -INFINITY;
      float tmax = score;
      for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
        tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                      static_cast<int>(kTeam)));
      }
      const float m_new = fmaxf(m[g], tmax);
      const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
      const float resc = expf(m[g] - m_ref);
      const float p = live ? expf(score - m_ref) : 0.0F;
      float tsum = p;
      for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
        tsum += __shfl_xor(tsum, static_cast<int>(off),
                           static_cast<int>(kTeam));
      }
      l[g] = l[g] * resc + tsum;
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        a[k][g] *= resc;
      }
      m[g] = m_new;
      w[g] = p;
    }
    if (tn == kTeam) {
      // Full tile: every V quad of the tile is loaded before the first
      // update, and the loop is unrolled so the source lane is a constant.
      uint2 vr[kTeam];
#pragma unroll
      for (std::uint32_t j = 0; j < kTeam; ++j) {
        const std::size_t vbase =
            FlintKvRowF16(layer, kvh, tb + j, max_context, num_kv_heads) *
            128U;
        vr[j] = *reinterpret_cast<const uint2*>(v_cache + vbase + 4U * lane);
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (std::uint32_t j = 0; j < kTeam; ++j) {
        const __half* vh = reinterpret_cast<const __half*>(&vr[j]);
        float vk[4];
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          vk[k] = __half2float(vh[k]);
        }
#pragma unroll
        for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
          const float wj = __int_as_float(__builtin_amdgcn_readlane(
              __float_as_int(w[g]), static_cast<int>(j)));
#pragma unroll
          for (std::uint32_t k = 0; k < 4U; ++k) {
            a[k][g] = __builtin_fmaf(wj, vk[k], a[k][g]);
          }
        }
      }
      continue;
    }
    for (std::uint32_t j = 0; j < tn; ++j) {
      const std::size_t vbase =
          FlintKvRowF16(layer, kvh, tb + j, max_context, num_kv_heads) * 128U;
      const uint2 quad =
          *reinterpret_cast<const uint2*>(v_cache + vbase + 4U * lane);
      const __half* vh = reinterpret_cast<const __half*>(&quad);
      float vk[4];
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        vk[k] = __half2float(vh[k]);
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
        const float wj =
            __shfl(w[g], static_cast<int>(j), static_cast<int>(kTeam));
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] = __builtin_fmaf(wj, vk[k], a[k][g]);
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t g = 0; g < kMaxGroup; ++g) {
    if (lane == 0U) {
      team_m[team][g] = m[g];
      team_l[team][g] = l[g];
    }
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      team_acc[team][g][lane * 4U + k] = a[k][g];
    }
  }
  __syncthreads();
  const std::uint32_t row = head_dim + 2U;
  for (std::uint32_t i = tid; i < kMaxGroup * row; i += kSplitThreads) {
    const std::uint32_t g = i / row;
    const std::uint32_t j = i % row;
    float big = -INFINITY;
    for (std::uint32_t t = 0; t < kTeams; ++t) {
      big = fmaxf(big, team_m[t][g]);
    }
    float val = 0.0F;
    if (big == -INFINITY) {
      val = j == 0U ? -INFINITY : 0.0F;
    } else if (j == 0U) {
      val = big;
    } else {
      for (std::uint32_t t = 0; t < kTeams; ++t) {
        const float e = expf(team_m[t][g] - big);
        val += e * (j == 1U ? team_l[t][g] : team_acc[t][g][j - 2U]);
      }
    }
    const std::uint32_t h = kvh * kMaxGroup + g;
    partial[(static_cast<std::size_t>(h) * n_splits + s) * row + j] = val;
  }
}

__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelAF16SwaWide(const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            float* __restrict__ partial, std::uint32_t layer,
                            const std::uint32_t* __restrict__ d_pos,
                            std::uint32_t window, std::uint32_t max_context,
                            std::uint32_t num_heads,
                            std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, std::uint32_t n_splits) {
  FlintSplitBodyAF16SwaWide(q, k_cache, v_cache, partial, layer, d_pos, window,
                            max_context, num_heads, num_kv_heads, head_dim,
                            n_splits, blockIdx.x, blockIdx.y);
}

// Rows form (blockIdx.x = row), as FlintSplitKernelWideF16Rows.
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelAF16SwaWideRows(const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            float* __restrict__ partial, std::uint32_t layer,
                            const std::uint32_t* __restrict__ d_pos,
                            std::uint32_t window, std::uint32_t max_context,
                            std::uint32_t num_heads,
                            std::uint32_t num_kv_heads,
                            std::uint32_t head_dim, std::uint32_t n_splits) {
  const std::size_t r = blockIdx.x;
  const std::size_t q_stride = static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t p_stride =
      static_cast<std::size_t>(num_heads) * n_splits * (head_dim + 2U);
  FlintSplitBodyAF16SwaWide(q + r * q_stride, k_cache, v_cache,
                            partial + r * p_stride, layer, d_pos + r, window,
                            max_context, num_heads, num_kv_heads, head_dim,
                            n_splits, blockIdx.y, blockIdx.z);
}

// K2 int8 split-K kernel: a copy of FlintSplitKernelAF16 whose K/V loads
// read int8 from the token-major int8 plane scaled by the per-row-head float
// scale. k_cache points at the K half, v_cache one full values-plane past K;
// k_scales/v_scales are the matching per-half scale planes. Same splits,
// same online softmax, same combine and sinks as the F16 kernel.
template <std::uint32_t kGroup>
__global__ void __launch_bounds__(kSplitThreads)
    FlintSplitKernelAI8(const float* __restrict__ q,
                        const std::int8_t* __restrict__ k_cache,
                        const float* __restrict__ k_scales,
                        const std::int8_t* __restrict__ v_cache,
                        const float* __restrict__ v_scales,
                        float* __restrict__ partial, std::uint32_t layer,
                        const std::uint32_t* __restrict__ d_pos,
                        std::uint32_t window, std::uint32_t max_context,
                        std::uint32_t num_heads, std::uint32_t num_kv_heads,
                        std::uint32_t head_dim, std::uint32_t n_splits) {
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  if (kvh >= num_kv_heads || s >= n_splits) {
    return;
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  const std::uint32_t n = *d_pos + 1U;
  const std::uint32_t begin = (window != 0U && n > window) ? n - window : 0U;
  const std::uint32_t chunk = (n - begin + n_splits - 1U) / n_splits;
  const std::uint32_t start = begin + s * chunk;
  const std::uint32_t end = start + chunk < n ? start + chunk : n;

  __shared__ float qsm[kGroup][128];
  __shared__ float team_m[kTeams][kGroup];
  __shared__ float team_l[kTeams][kGroup];
  __shared__ float team_acc[kTeams][kGroup][128];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t team = tid / kTeam;
  const std::uint32_t lane = tid % kTeam;
  const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
  const float* qh = q + static_cast<std::size_t>(kvh) * group * head_dim;
  for (std::uint32_t i = tid; i < group * 128U; i += blockDim.x) {
    qsm[i / 128U][i % 128U] = qh[i] * scale;
  }
  __syncthreads();

  float m[kGroup];
  float l[kGroup];
  float a[4][kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 4U; ++k) {
      a[k][g] = 0.0F;
    }
  }

  for (std::uint32_t tb = start + team * kTeam; tb < end;
       tb += kTeams * kTeam) {
    const std::uint32_t tn = end - tb < kTeam ? end - tb : kTeam;
    const bool live = lane < tn;
    float w[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      w[g] = 0.0F;
    }
    if (live) {
      const std::uint32_t pos = tb + lane;
      const std::int8_t* krow =
          k_cache + FlintKvRowF16(layer, kvh, pos, max_context,
                                  num_kv_heads) *
                        128U;
      const float ks = k_scales[(static_cast<std::size_t>(layer) *
                                 max_context +
                                 pos) *
                                    num_kv_heads +
                                kvh];
      for (std::uint32_t c = 0; c < 128U; c += 8U) {
        float k8[8];
#pragma unroll
        for (std::uint32_t d = 0; d < 8U; ++d) {
          k8[d] = static_cast<float>(krow[c + d]) * ks;
        }
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          if (g < group) {
            float dot = w[g];
#pragma unroll
            for (std::uint32_t d = 0; d < 8U; ++d) {
              dot += qsm[g][c + d] * k8[d];
            }
            w[g] = dot;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      if (g < group) {
        const float score = live ? w[g] : -INFINITY;
        float tmax = score;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tmax = fmaxf(tmax, __shfl_xor(tmax, static_cast<int>(off),
                                        static_cast<int>(kTeam)));
        }
        const float m_new = fmaxf(m[g], tmax);
        const float m_ref = m_new == -INFINITY ? 0.0F : m_new;
        const float resc = expf(m[g] - m_ref);
        const float p = live ? expf(score - m_ref) : 0.0F;
        float tsum = p;
        for (std::uint32_t off = kTeam / 2U; off > 0U; off >>= 1U) {
          tsum += __shfl_xor(tsum, static_cast<int>(off),
                             static_cast<int>(kTeam));
        }
        l[g] = l[g] * resc + tsum;
#pragma unroll
        for (std::uint32_t k = 0; k < 4U; ++k) {
          a[k][g] *= resc;
        }
        m[g] = m_new;
        w[g] = p;
      }
    }
    for (std::uint32_t j = 0; j < tn; ++j) {
      const std::uint32_t pos = tb + j;
      const std::int8_t* vrow =
          v_cache + FlintKvRowF16(layer, kvh, pos, max_context,
                                  num_kv_heads) *
                        128U;
      const float vs = v_scales[(static_cast<std::size_t>(layer) *
                                 max_context +
                                 pos) *
                                    num_kv_heads +
                                kvh];
      float vk[4];
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        vk[k] = static_cast<float>(vrow[lane + 32U * k]) * vs;
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g) {
        if (g < group) {
          const float wj =
              __shfl(w[g], static_cast<int>(j), static_cast<int>(kTeam));
#pragma unroll
          for (std::uint32_t k = 0; k < 4U; ++k) {
            a[k][g] += wj * vk[k];
          }
        }
      }
    }
  }

#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    if (g < group) {
      if (lane == 0U) {
        team_m[team][g] = m[g];
        team_l[team][g] = l[g];
      }
#pragma unroll
      for (std::uint32_t k = 0; k < 4U; ++k) {
        team_acc[team][g][lane + 32U * k] = a[k][g];
      }
    }
  }
  __syncthreads();
  const std::uint32_t row = head_dim + 2U;
  for (std::uint32_t i = tid; i < group * row; i += blockDim.x) {
    const std::uint32_t g = i / row;
    const std::uint32_t j = i % row;
    float big = -INFINITY;
    for (std::uint32_t t = 0; t < kTeams; ++t) {
      big = fmaxf(big, team_m[t][g]);
    }
    float val = 0.0F;
    if (big == -INFINITY) {
      val = j == 0U ? -INFINITY : 0.0F;
    } else if (j == 0U) {
      val = big;
    } else {
      for (std::uint32_t t = 0; t < kTeams; ++t) {
        const float e = expf(team_m[t][g] - big);
        val += e * (j == 1U ? team_l[t][g] : team_acc[t][g][j - 2U]);
      }
    }
    const std::uint32_t h = kvh * group + g;
    partial[(static_cast<std::size_t>(h) * n_splits + s) * row + j] = val;
  }
}

__global__ void FlintWriteKvF16DevPosKernel(
    const float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ kv_f16, std::uint32_t layer,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    std::uint32_t ring_rows) {
  const std::uint32_t kv_h = blockIdx.x;
  const std::uint32_t pos = *d_pos;
  if (kv_h >= num_kv_heads || threadIdx.x >= head_dim ||
      pos >= max_context) {
    return;
  }
  const std::size_t dst =
      static_cast<std::size_t>(layer) * max_context * num_kv_heads * head_dim +
      (static_cast<std::size_t>(pos) * num_kv_heads + kv_h) * head_dim +
      threadIdx.x;
  const std::size_t src =
      static_cast<std::size_t>(kv_h) * head_dim + threadIdx.x;
  kv_f16[dst] = __float2half_rn(k[src]);
  kv_f16[plane + dst] = __float2half_rn(v[src]);
  if (ring_rows != 0U) {
    const std::size_t mdst =
        static_cast<std::size_t>(layer) * max_context * num_kv_heads *
            head_dim +
        (static_cast<std::size_t>(FlintMirrorSlot(pos, ring_rows)) *
             num_kv_heads +
         kv_h) *
            head_dim +
        threadIdx.x;
    kv_f16[mdst] = __float2half_rn(k[src]);
    kv_f16[plane + mdst] = __float2half_rn(v[src]);
  }
}

__global__ void FlintWriteKvF16Kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ kv_f16, std::uint32_t layer, std::uint32_t pos,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t plane, std::uint32_t ring_rows) {
  const std::uint32_t kv_h = blockIdx.x;
  if (kv_h >= num_kv_heads || threadIdx.x >= head_dim ||
      pos >= max_context) {
    return;
  }
  const std::size_t dst =
      static_cast<std::size_t>(layer) * max_context * num_kv_heads * head_dim +
      (static_cast<std::size_t>(pos) * num_kv_heads + kv_h) * head_dim +
      threadIdx.x;
  const std::size_t src =
      static_cast<std::size_t>(kv_h) * head_dim + threadIdx.x;
  kv_f16[dst] = __float2half_rn(k[src]);
  kv_f16[plane + dst] = __float2half_rn(v[src]);
  if (ring_rows != 0U) {
    const std::size_t mdst =
        static_cast<std::size_t>(layer) * max_context * num_kv_heads *
            head_dim +
        (static_cast<std::size_t>(FlintMirrorSlot(pos, ring_rows)) *
             num_kv_heads +
         kv_h) *
            head_dim +
        threadIdx.x;
    kv_f16[mdst] = __float2half_rn(k[src]);
    kv_f16[plane + mdst] = __float2half_rn(v[src]);
  }
}

// K2 int8: quantize one 128-float row into the token-major int8 plane.
// 128 threads cooperate: max-abs reduction, then round(x / scale) clamped to
// [-127, 127]. Zero row -> scale 1, values 0.
__device__ __forceinline__ void FlintKv8QuantRow(
    const float* __restrict__ src, std::int8_t* __restrict__ dst_vals,
    float* __restrict__ dst_scale) {
  __shared__ float smax[kCombineBlock];
  const float x = src[threadIdx.x];
  smax[threadIdx.x] = x >= 0.0F ? x : -x;
  __syncthreads();
  for (std::uint32_t s = 64U; s > 0U; s >>= 1U) {
    if (threadIdx.x < s) {
      const float other = smax[threadIdx.x + s];
      if (other > smax[threadIdx.x]) {
        smax[threadIdx.x] = other;
      }
    }
    __syncthreads();
  }
  const float mx = smax[0];
  // The next row (the V row, the next position) starts with thread 0
  // storing into slot 0; every wave must have read this maximum first.
  __syncthreads();
  const float scale = mx == 0.0F ? 1.0F : mx / 127.0F;
  if (threadIdx.x == 0) {
    *dst_scale = scale;
  }
  const float inv = 1.0F / scale;
  int q = static_cast<int>(roundf(x * inv));
  q = q > 127 ? 127 : (q < -127 ? -127 : q);
  dst_vals[threadIdx.x] = static_cast<std::int8_t>(q);
}

__device__ __forceinline__ std::size_t FlintKvRowI8(
    std::uint32_t half, std::uint32_t layer, std::uint32_t pos,
    std::uint32_t kvh, std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t plane) {
  return half * plane + static_cast<std::size_t>(layer) * max_context *
                            num_kv_heads * head_dim +
         (static_cast<std::size_t>(pos) * num_kv_heads + kvh) * head_dim;
}

__device__ __forceinline__ std::size_t FlintKvScaleIdx(
    std::uint32_t half, std::uint32_t layer, std::uint32_t pos,
    std::uint32_t kvh, std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::size_t scale_plane) {
  return half * scale_plane + static_cast<std::size_t>(layer) * max_context *
                                  num_kv_heads +
         static_cast<std::size_t>(pos) * num_kv_heads + kvh;
}

__device__ __forceinline__ void FlintWriteKvI8Row(
    const float* __restrict__ k, const float* __restrict__ v,
    std::int8_t* __restrict__ kv_i8, float* __restrict__ kv_scales,
    std::uint32_t layer, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    std::size_t scale_plane, std::uint32_t kv_h) {
  const std::size_t k_dst = FlintKvRowI8(0U, layer, pos, kv_h, max_context,
                                         num_kv_heads, head_dim, plane);
  const std::size_t v_dst = FlintKvRowI8(1U, layer, pos, kv_h, max_context,
                                         num_kv_heads, head_dim, plane);
  const std::size_t k_src = static_cast<std::size_t>(kv_h) * head_dim;
  FlintKv8QuantRow(k + k_src, kv_i8 + k_dst,
                   kv_scales + FlintKvScaleIdx(0U, layer, pos, kv_h,
                                               max_context, num_kv_heads,
                                               scale_plane));
  FlintKv8QuantRow(v + k_src, kv_i8 + v_dst,
                   kv_scales + FlintKvScaleIdx(1U, layer, pos, kv_h,
                                               max_context, num_kv_heads,
                                               scale_plane));
}

__global__ void FlintWriteKvI8DevPosKernel(
    const float* __restrict__ k, const float* __restrict__ v,
    std::int8_t* __restrict__ kv_i8, float* __restrict__ kv_scales,
    std::uint32_t layer, const std::uint32_t* __restrict__ d_pos,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t plane, std::size_t scale_plane,
    std::uint32_t ring_rows) {
  const std::uint32_t kv_h = blockIdx.x;
  const std::uint32_t pos = *d_pos;
  if (kv_h >= num_kv_heads || threadIdx.x >= head_dim ||
      pos >= max_context) {
    return;
  }
  FlintWriteKvI8Row(k, v, kv_i8, kv_scales, layer, pos, max_context,
                    num_kv_heads, head_dim, plane, scale_plane, kv_h);
  if (ring_rows != 0U) {
    __syncthreads();
    FlintWriteKvI8Row(k, v, kv_i8, kv_scales, layer,
                      FlintMirrorSlot(pos, ring_rows), max_context,
                      num_kv_heads, head_dim, plane, scale_plane, kv_h);
  }
}

__global__ void FlintWriteKvI8Kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    std::int8_t* __restrict__ kv_i8, float* __restrict__ kv_scales,
    std::uint32_t layer, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    std::size_t scale_plane, std::uint32_t ring_rows) {
  const std::uint32_t kv_h = blockIdx.x;
  if (kv_h >= num_kv_heads || threadIdx.x >= head_dim ||
      pos >= max_context) {
    return;
  }
  FlintWriteKvI8Row(k, v, kv_i8, kv_scales, layer, pos, max_context,
                    num_kv_heads, head_dim, plane, scale_plane, kv_h);
  if (ring_rows != 0U) {
    __syncthreads();
    FlintWriteKvI8Row(k, v, kv_i8, kv_scales, layer,
                      FlintMirrorSlot(pos, ring_rows), max_context,
                      num_kv_heads, head_dim, plane, scale_plane, kv_h);
  }
}

// K2 int8 range requantize: one block per (half, layer, kv head) looping over
// [row_begin, valid_rows) of the fp32 head-major cache into the token-major
// int8 + scale planes. Prefill uses layers=1 for the fresh chunk; snapshot
// restore uses all layers for [0, valid_rows).
__global__ void FlintKv8QuantRangeKernel(
    const float* __restrict__ src, std::int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scales, std::uint32_t layers,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t row_begin, std::uint32_t valid_rows,
    std::uint32_t layer_base, std::size_t plane, std::size_t scale_plane,
    std::uint32_t ring_rows, std::uint32_t mirror_from) {
  // blockIdx.x enumerates half (2) x layers x kv_head, so the half stride is
  // the whole per-half grid (layers * num_kv_heads), exactly as
  // GlimmerCastKvKernel decomposes blockIdx.y. The former divisor was
  // num_kv_heads * 2, which sent `half` over 0..2*layers-1: the 49-layer
  // snapshot restore then wrote half*plane up to ~37 GiB past the 1.6 GiB
  // int8 allocation (a page fault at 32K positions), and the 1-layer prefill path
  // only ever wrote the K half (stale V int8 -> 0/12 texts).
  const std::uint32_t per_half = layers * num_kv_heads;
  const std::uint32_t half = blockIdx.x / per_half;
  const std::uint32_t rem = blockIdx.x % per_half;
  const std::uint32_t l = rem / num_kv_heads;
  const std::uint32_t kv_h = rem % num_kv_heads;
  const std::uint32_t layer = layer_base + l;
  if (threadIdx.x >= head_dim) {
    return;
  }
  for (std::uint32_t p = row_begin; p < valid_rows; ++p) {
    const std::size_t f32 =
        half * plane +
        (static_cast<std::size_t>(layer) * num_kv_heads + kv_h) * max_context *
            head_dim +
        static_cast<std::size_t>(p) * head_dim;
    FlintKv8QuantRow(
        src + f32,
        dst_i8 + FlintKvRowI8(half, layer, p, kv_h, max_context, num_kv_heads,
                              head_dim, plane),
        dst_scales + FlintKvScaleIdx(half, layer, p, kv_h, max_context,
                                     num_kv_heads, scale_plane));
    // Prompt passes mirror only rows at or past mirror_from (their last
    // window + 64); 0 mirrors every row as before.
    if (ring_rows != 0U && p >= mirror_from) {
      const std::uint32_t mirror = FlintMirrorSlot(p, ring_rows);
      FlintKv8QuantRow(
          src + f32,
          dst_i8 + FlintKvRowI8(half, layer, mirror, kv_h, max_context,
                                num_kv_heads, head_dim, plane),
          dst_scales + FlintKvScaleIdx(half, layer, mirror, kv_h, max_context,
                                       num_kv_heads, scale_plane));
    }
  }
}

// Local-source twin of FlintKv8QuantRangeKernel: the fp32 source is a
// single compact layer (head-major K/V plane, layer already removed), while
// the int8 destination remains in the shared token-major plane at `layer`.
__global__ void FlintKv8QuantLocalKernel(
    const float* __restrict__ k, const float* __restrict__ v,
    std::int8_t* __restrict__ dst_i8, float* __restrict__ dst_scales,
    std::uint32_t layer, std::uint32_t layer_rows,
    std::uint32_t row_begin, std::uint32_t valid_rows,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t plane, std::size_t scale_plane) {
  const std::uint32_t half = blockIdx.x / num_kv_heads;
  const std::uint32_t kv_h = blockIdx.x % num_kv_heads;
  if (kv_h >= num_kv_heads || threadIdx.x >= head_dim) {
    return;
  }
  const float* src = half == 0U ? k : v;
  for (std::uint32_t p = row_begin; p < valid_rows; ++p) {
    const std::size_t f32 =
        (static_cast<std::size_t>(kv_h) * layer_rows + p) * head_dim;
    FlintKv8QuantRow(
        src + f32,
        dst_i8 + FlintKvRowI8(half, layer, p, kv_h, max_context, num_kv_heads,
                              head_dim, plane),
        dst_scales + FlintKvScaleIdx(half, layer, p, kv_h, max_context,
                                     num_kv_heads, scale_plane));
  }
}

// ---- SUPERROC_FLINT_FUSE_QKROPE -------------------------------------------
// Per-head RMSNorm that is bit-identical to PerHeadRMSNormKernel: the same
// per-thread sum over i, i+blockDim, ... (blockDim = 256), the same halving
// tree in s_sum[256], the same rsqrtf and the same (x * inv_rms) * w. It runs
// in place on one head slice.
__device__ __forceinline__ void FlintFusedNormHead(float* xh,
                                                   const float* weight,
                                                   float* s_sum,
                                                   std::uint32_t head_dim,
                                                   float eps) {
  const std::uint32_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float val = xh[i];
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(head_dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (std::size_t i = tid; i < head_dim; i += blockDim.x) {
    const float w = (weight != nullptr) ? weight[i] : 1.0F;
    xh[i] = (xh[i] * inv_rms) * w;
  }
}

// One rope pair inside a head slice, identical to RoPEPtrKernel's body
// (exponent, powf, RopePosition * inv_freq, cosf/sinf, the same rotation).
__device__ __forceinline__ void FlintFusedRopePair(float* xh,
                                                   std::uint32_t pair,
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

__device__ __forceinline__ void FlintFusedQkRopeBody(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    __half* __restrict__ kv_f16, std::uint32_t layer,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    const std::uint32_t* __restrict__ d_slot, std::uint32_t ring_rows) {
  const std::uint32_t h = blockIdx.x;
  if (h >= num_heads) {
    return;
  }
  __shared__ float s_sum[256];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t pos = *d_pos;
  const std::uint32_t slot =
      d_slot != nullptr ? *d_slot : pos;
  const bool has_k = h < num_kv_heads;
  float* qh = q + static_cast<std::size_t>(h) * head_dim;
  float* kh = k + static_cast<std::size_t>(h) * head_dim;

  FlintFusedNormHead(qh, q_norm_w, s_sum, head_dim, eps);
  __syncthreads();
  if (has_k) {
    FlintFusedNormHead(kh, k_norm_w, s_sum, head_dim, eps);
    __syncthreads();
  }
  if (use_rope != 0U) {
    const std::uint32_t half_rot = rotary_dim / 2U;
    if (tid < half_rot) {
      FlintFusedRopePair(qh, tid, half_rot, rotary_dim, pos, rope_theta);
      if (has_k) {
        FlintFusedRopePair(kh, tid, half_rot, rotary_dim, pos, rope_theta);
      }
    }
  }
  __syncthreads();
  if (!has_k || tid >= head_dim || slot >= max_context) {
    return;
  }
  const std::size_t f32_dst =
      (((static_cast<std::size_t>(layer) * num_kv_heads + h) * max_context +
        slot) *
       head_dim) +
      tid;
  const std::size_t src = static_cast<std::size_t>(h) * head_dim + tid;
  k_cache[f32_dst] = k[src];
  v_cache[f32_dst] = v[src];
  if (kv_f16 != nullptr) {
    const std::size_t f16_dst =
        static_cast<std::size_t>(layer) * max_context * num_kv_heads *
            head_dim +
        (static_cast<std::size_t>(slot) * num_kv_heads + h) * head_dim + tid;
    kv_f16[f16_dst] = __float2half_rn(k[src]);
    kv_f16[plane + f16_dst] = __float2half_rn(v[src]);
  }
  if (ring_rows != 0U) {
    const std::uint32_t mirror = FlintMirrorSlot(slot, ring_rows);
    const std::size_t mf32_dst =
        (((static_cast<std::size_t>(layer) * num_kv_heads + h) * max_context +
          mirror) *
         head_dim) +
        tid;
    k_cache[mf32_dst] = k[src];
    v_cache[mf32_dst] = v[src];
    if (kv_f16 != nullptr) {
      const std::size_t mf16_dst =
          static_cast<std::size_t>(layer) * max_context * num_kv_heads *
              head_dim +
          (static_cast<std::size_t>(mirror) * num_kv_heads + h) * head_dim +
          tid;
      kv_f16[mf16_dst] = __float2half_rn(k[src]);
      kv_f16[plane + mf16_dst] = __float2half_rn(v[src]);
    }
  }
}

__global__ void FlintFusedQkRopeKernel(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    __half* __restrict__ kv_f16, std::uint32_t layer,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    const std::uint32_t* __restrict__ d_slot, std::uint32_t ring_rows) {
  FlintFusedQkRopeBody(
      q, k, v, q_norm_w, k_norm_w, k_cache, v_cache, kv_f16, layer, d_pos,
      use_rope, max_context, num_heads, num_kv_heads, head_dim, rotary_dim,
      rope_theta, eps, plane, d_slot, ring_rows);
}

// Verification rows: blockIdx.y is the row (q, k, v and d_pos of row r);
// every row runs the one-token body, so its norms, rope and KV writes are
// bit-identical to its own launch.
__global__ void FlintFusedQkRopeRowsKernel(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    __half* __restrict__ kv_f16, std::uint32_t layer,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    const std::uint32_t* __restrict__ d_slot, std::uint32_t ring_rows) {
  const std::size_t r = blockIdx.y;
  const std::size_t q_stride = static_cast<std::size_t>(num_heads) * head_dim;
  const std::size_t kv_stride =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  FlintFusedQkRopeBody(q + r * q_stride, k + r * kv_stride,
                       v + r * kv_stride, q_norm_w, k_norm_w, k_cache,
                       v_cache, kv_f16, layer, d_pos + r, use_rope,
                       max_context, num_heads, num_kv_heads, head_dim,
                       rotary_dim, rope_theta, eps, plane,
                       d_slot != nullptr ? d_slot + r : nullptr, ring_rows);
}

// ---- SUPERROC_FLINT_QKV_HEADS ----------------------------------------------
// The Q8_0 q, k and v projections and the per-head q/k norm, rope and cache
// writes behind them, in one launch: the block that completes a head finishes
// it. Nothing waits for the whole grid, so the head work runs beside the
// projections of the other heads. Values as in the two launches: the row bodies
// are theirs, and the norm's tree of 256 threads adds only zeros above the 128
// values of a head.
// Launches of it must not overlap (one reply stream per process).
constexpr std::uint32_t kQkvHeadCounters = 256U;
__device__ unsigned int flint_qkv_head_counter[kQkvHeadCounters];

struct FlintQkvHeads {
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

// Finishes head `h` of matrix `seg` for kRows rows: a group of 128 threads per
// row, one value per thread.
template <std::uint32_t kRows>
__device__ __forceinline__ void FlintFinishHead(const FlintQkvHeads& a,
                                                std::uint32_t seg,
                                                std::uint32_t h,
                                                float* values, float* sums) {
  constexpr std::uint32_t kDim = kFixedHeadDim;
  const std::uint32_t tid = threadIdx.x % kDim;
  const std::uint32_t r = threadIdx.x / kDim;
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
    const float mean_sq = sums[r * kDim] / static_cast<float>(kDim);
    const float inv_rms = rsqrtf(mean_sq + a.eps);
    const float w = a.norm_w[seg] != nullptr ? a.norm_w[seg][tid] : 1.0F;
    float* const head = values + r * kDim;
    head[tid] = (value * inv_rms) * w;
    __syncthreads();
    const std::uint32_t half_rot = a.rotary_dim / 2U;
    if (a.use_rope != 0U && mine && tid < half_rot) {
      FlintFusedRopePair(head, tid, half_rot, a.rotary_dim, a.d_pos[r],
                         a.rope_theta);
    }
    __syncthreads();
    value = head[tid];
    if (mine) {
      out[tid] = value;
    }
  }
  const std::uint32_t slot =
      a.d_slot != nullptr ? a.d_slot[r] : a.d_pos[r];
  if (!mine || seg == 0U || slot >= a.max_context) {
    return;
  }
  const std::size_t pos = slot;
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
    const std::size_t mpos = FlintMirrorSlot(slot, a.ring_rows);
    a.cache[seg - 1U][((static_cast<std::size_t>(a.layer) * a.num_kv_heads +
                        h) *
                           a.max_context +
                       mpos) *
                          kDim +
                      tid] = value;
    if (a.kv_f16 != nullptr) {
      a.kv_f16[(seg - 1U) * a.plane +
               static_cast<std::size_t>(a.layer) * a.max_context *
                   a.num_kv_heads * kDim +
               (mpos * a.num_kv_heads + h) * kDim + tid] =
          __float2half_rn(value);
    }
  }
}

// One row pair of a Q8_0 matrix per wave: the body of Q8_0GEMV3Kernel.
__device__ __forceinline__ void FlintQ8RowPair(const void* __restrict__ w,
                                               const float* __restrict__ x,
                                               float* __restrict__ y,
                                               std::size_t m0, std::size_t K) {
  const std::size_t lane = threadIdx.x & 31U;
  const std::size_t num_blocks = K / 32U;
  const auto* row0 = static_cast<const Q8_0Block*>(w) + m0 * num_blocks;
  const auto* row1 = row0 + num_blocks;
  float sum0 = 0.0F;
  float sum1 = 0.0F;
  for (std::size_t b = lane; b < num_blocks; b += 32U) {
    const float* xb = x + b * 32U;
    const float d0 = __half2float(row0[b].d);
    float dot0 = 0.0F;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      dot0 += static_cast<float>(row0[b].qs[i]) * xb[i];
    }
    sum0 += d0 * dot0;
    const float d1 = __half2float(row1[b].d);
    float dot1 = 0.0F;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      dot1 += static_cast<float>(row1[b].qs[i]) * xb[i];
    }
    sum1 += d1 * dot1;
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

// One row: 256 threads, 16 output values per block. Two to four rows: 512
// threads, 32 output values of every row per block.
template <std::uint32_t kRows>
__launch_bounds__(kRows == 1U ? 256U : 512U, 1) __global__
    void FlintQkvHeadsKernel(FlintQkvHeads a, const float* __restrict__ x,
                             std::size_t K) {
  constexpr std::uint32_t kWaves = kRows == 1U ? 8U : 16U;
  constexpr std::uint32_t kValues = kWaves * 2U;
  constexpr std::uint32_t kHeadBlocks = kFixedHeadDim / kValues;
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
    FlintQ8RowPair(a.w[seg], x, a.y[seg],
                   block * kValues + (threadIdx.x >> 5U) * 2U, K);
  } else {
    SmallBatchQ8_0RowsBody<kWaves, kRows>(
        a.w[seg], x, a.y[seg],
        static_cast<std::size_t>(seg == 0U ? a.num_heads : a.num_kv_heads) *
            kFixedHeadDim,
        K, block);
  }
  __threadfence();
  __shared__ int last;
  __shared__ float values[kWaves * 32U];
  __shared__ float sums[kWaves * 32U];
  const std::uint32_t h = block / kHeadBlocks;
  unsigned int* const counter =
      flint_qkv_head_counter +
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
  FlintFinishHead<kRows>(a, seg, h, values, sums);
}

// ---- SUPERROC_FLINT_FUSE_ROUTER ------------------------------------------
// One launch replaces Lfm2MoeDotF16Kernel (grid n_expert, one expert per
// block, logits[e] = block reduction) followed by Lfm2MoePickKernel. Every
// block writes its logit, threadfences and bumps the counter; the block that
// takes the count to n_expert is last, resets the counter in-kernel for the
// next layer and runs the verbatim pick over the logits with its 256 threads.
// The counter is device-global and the decode step is single-stream, so the
// reset-in-kernel covers graph replay and back-to-back layers.
// The counter is shared by every launch of this kernel in the process, so two
// launches of the same kernel must never overlap (one decode stream per
// process).
__device__ unsigned int flint_fuse_router_counter = 0U;

// kMaxPick sizes the pick array: 8 for every eight-expert model (the code
// is the same as the untemplated body), 16 for MiniCPM5's top-16 routing.
// kNoRenorm (cohere2moe only): selection is the sigmoid score itself (the
// file carries no router bias, so bias is never read) and the weights are
// the sigmoid scores, not renormalised over the top-k.
template <std::uint32_t kMaxPick, bool kNoRenorm = false>
__device__ __forceinline__ void FlintFusedRouterF16Body(
    const float* __restrict__ x, const __half* __restrict__ gate_inp,
    const float* __restrict__ bias, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float* __restrict__ logits,
    int* __restrict__ ids, float* __restrict__ weights,
    unsigned int* counter) {
  const std::uint32_t e = blockIdx.x;
  if (e >= n_expert) {
    return;
  }
  // Verbatim Lfm2MoeDotF16Kernel body: same uint4 gate loads, same k order,
  // same partial sum and the same halving tree, so logits[e] is bit-identical.
  const auto* gvec = reinterpret_cast<const uint4*>(
      gate_inp + static_cast<std::size_t>(e) * k);
  float partial = 0.0F;
  for (std::uint32_t c = threadIdx.x; c * 8U < k; c += blockDim.x) {
    const std::uint32_t base = c * 8U;
    const uint4 gv = gvec[c];
    const auto* hp = reinterpret_cast<const __half2*>(&gv);
    const float2 g0 = __half22float2(hp[0]);
    const float2 g1 = __half22float2(hp[1]);
    const float2 g2 = __half22float2(hp[2]);
    const float2 g3 = __half22float2(hp[3]);
    const float4 x0 = *reinterpret_cast<const float4*>(x + base);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + 4U);
    partial += (g0.x * x0.x) + (g0.y * x0.y) + (g1.x * x0.z) + (g1.y * x0.w) +
               (g2.x * x1.x) + (g2.y * x1.y) + (g3.x * x1.z) + (g3.y * x1.w);
  }
  __shared__ float red[256];
  red[threadIdx.x] = partial;
  __syncthreads();
  for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
    if (threadIdx.x < s) {
      red[threadIdx.x] += red[threadIdx.x + s];
    }
    __syncthreads();
  }
  __shared__ int is_last_sh;
  if (threadIdx.x == 0) {
    logits[e] = red[0];
    __threadfence();
    const unsigned int old = atomicAdd(counter, 1U);
    const bool is_last = old == (n_expert - 1U);
    is_last_sh = is_last ? 1 : 0;
    if (is_last) {
      *counter = 0U;
    }
  }
  __syncthreads();
  if (is_last_sh == 0) {
    return;
  }
  // The elected block fences again before it reads the other blocks' logits,
  // and reads them with device-scope atomic loads (not from a cached copy).
  __threadfence();
  // Verbatim Lfm2MoePickKernel body for a single token (t = 0): same sigmoid,
  // same bias add, the same n_used rounds of the block argmax (larger sel
  // wins, equal sel -> lower id, NaN sel never wins) and the same normalization.
  // The kNoRenorm instantiation skips the bias add and the normalisation.
  const std::uint32_t te = threadIdx.x;
  __shared__ float p_sh[kFlintFuseThreads];
  __shared__ float red_v[kFlintFuseThreads];
  __shared__ int red_i[kFlintFuseThreads];
  __shared__ int esel[kMaxPick];
  constexpr int kNoExpert = std::numeric_limits<int>::max();
  constexpr double kMoeWeightFloor = 6.103515625e-5;
  float sel = -INFINITY;
  if (te < n_expert) {
    const float logit = __hip_atomic_load(logits + te, __ATOMIC_RELAXED,
                                          __HIP_MEMORY_SCOPE_AGENT);
    const float p = 1.0F / (1.0F + expf(-logit));
    p_sh[te] = p;
    sel = kNoRenorm ? p : p + (bias != nullptr ? bias[te] : 0.0F);
    if (!(sel == sel)) {
      sel = -INFINITY;
    }
  }
  bool taken = te >= n_expert;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    red_v[te] = taken ? -INFINITY : sel;
    red_i[te] = taken ? kNoExpert : static_cast<int>(te);
    __syncthreads();
    for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
      if (te < s) {
        const float ov = red_v[te + s];
        const int oi = red_i[te + s];
        if (ov > red_v[te] || (ov == red_v[te] && oi < red_i[te])) {
          red_v[te] = ov;
          red_i[te] = oi;
        }
      }
      __syncthreads();
    }
    const int best = red_i[0];
    __syncthreads();
    if (static_cast<int>(te) == best) {
      taken = true;
    }
    if (te == 0) {
      esel[i] = best;
    }
  }
  if (te != 0) {
    return;
  }
  if (kNoRenorm) {
    for (std::uint32_t i = 0; i < n_used; ++i) {
      ids[i] = esel[i];
      weights[i] = p_sh[esel[i]];
    }
    return;
  }
  double sum = 0.0;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    sum += static_cast<double>(p_sh[esel[i]]);
  }
  const float denom =
      static_cast<float>(sum > kMoeWeightFloor ? sum : kMoeWeightFloor);
  for (std::uint32_t i = 0; i < n_used; ++i) {
    ids[i] = esel[i];
    weights[i] = p_sh[esel[i]] / denom;
  }
}

template <std::uint32_t kMaxPick, bool kNoRenorm = false>
__global__ void FlintFusedRouterF16Kernel(
    const float* __restrict__ x, const __half* __restrict__ gate_inp,
    const float* __restrict__ bias, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float* __restrict__ logits,
    int* __restrict__ ids, float* __restrict__ weights) {
  FlintFusedRouterF16Body<kMaxPick, kNoRenorm>(
      x, gate_inp, bias, k, n_expert, n_used, logits, ids, weights,
      &flint_fuse_router_counter);
}

// Verification rows: blockIdx.y is the row; each row has its own counter,
// logits, ids and weights, and runs the one-token body unchanged.
__device__ unsigned int flint_fuse_router_rows_counter[8] = {};

__global__ void FlintFusedRouterF16RowsKernel(
    const float* __restrict__ x, const __half* __restrict__ gate_inp,
    const float* __restrict__ bias, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float* __restrict__ logits,
    int* __restrict__ ids, float* __restrict__ weights) {
  const std::size_t r = blockIdx.y;
  FlintFusedRouterF16Body<8U>(x + r * k, gate_inp, bias, k, n_expert, n_used,
                              logits + r * n_expert, ids + r * n_used,
                              weights + r * n_used,
                              &flint_fuse_router_rows_counter[r]);
}

__global__ void Cohere2MoeRouterF16RowsKernel(
    const float* __restrict__ x, const __half* __restrict__ gate_inp,
    const float* __restrict__ bias, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float* __restrict__ logits,
    int* __restrict__ ids, float* __restrict__ weights) {
  const std::size_t r = blockIdx.y;
  FlintFusedRouterF16Body<8U, true>(x + r * k, gate_inp, bias, k, n_expert,
                                    n_used, logits + r * n_expert,
                                    ids + r * n_used, weights + r * n_used,
                                    &flint_fuse_router_rows_counter[r]);
}

// ---- SUPERROC_FLINT_FFN_HEAD -----------------------------------------------
// The router and the shared expert's gate/up read the same normed hidden and
// write independent outputs, so they share one launch. Blocks [0, n_expert)
// run FlintFusedRouterF16Kernel's body verbatim (own counter, same last-block
// pick); the remaining blocks run the Q8_0 branch of
// Wave32FusedQuantSwiGLUGEMVKernel_2Rows verbatim, one row pair per wave
// (pair = shexp block * 8 + wave), so every logit, id, weight and activation
// is bit-identical to the two launches.
// The counter is shared by every launch of this kernel in the process, so two
// launches of the same kernel must never overlap (one decode stream per
// process).
__device__ unsigned int flint_ffn_head_counter = 0U;

constexpr std::uint32_t kFfnHeadWaves = kFlintFuseThreads / 32U;

struct Q8_0BlockHead {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0BlockHead) == 34, "block_q8_0 must be 34 bytes");

__launch_bounds__(kFlintFuseThreads, 2) __global__ void FlintFfnHeadKernel(
    const float* __restrict__ x, const __half* __restrict__ gate_inp,
    const float* __restrict__ bias, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float* __restrict__ logits, int* __restrict__ ids,
    float* __restrict__ weights, const void* __restrict__ gate_w,
    const void* __restrict__ up_w, float* __restrict__ out, std::size_t M) {
  if (blockIdx.x >= n_expert) {
    // Shared expert gate/up + SwiGLU, Q8_0 x Q8_0, K = k.
    const std::size_t K = k;
    const std::size_t tid = threadIdx.x;
    const std::size_t lane_id = tid & 31u;
    const std::size_t warp_id = tid >> 5u;
    const std::size_t pair_idx =
        ((blockIdx.x - n_expert) * kFfnHeadWaves) + warp_id;
    const std::size_t m0 = pair_idx * 2;
    const std::size_t m1 = m0 + 1;
    if (m0 >= M) {
      return;
    }
    const std::size_t num_blocks = K / 32U;
    const auto* g0_blocks =
        static_cast<const Q8_0BlockHead*>(gate_w) + (m0 * num_blocks);
    const auto* u0_blocks =
        static_cast<const Q8_0BlockHead*>(up_w) + (m0 * num_blocks);
    const auto* g1_blocks =
        (m1 < M)
            ? (static_cast<const Q8_0BlockHead*>(gate_w) + (m1 * num_blocks))
            : nullptr;
    const auto* u1_blocks =
        (m1 < M) ? (static_cast<const Q8_0BlockHead*>(up_w) + (m1 * num_blocks))
                 : nullptr;

    float sum_g0 = 0.0F, sum_u0 = 0.0F;
    float sum_g1 = 0.0F, sum_u1 = 0.0F;

    for (std::size_t b = lane_id; b < num_blocks; b += 32) {
      const float* xb = x + (b * 32U);
      const Q8_0BlockHead& gb0 = g0_blocks[b];
      const Q8_0BlockHead& ub0 = u0_blocks[b];
      const float dg0 = __half2float(gb0.d);
      const float du0 = __half2float(ub0.d);

      float blk_g0 = 0.0F, blk_u0 = 0.0F;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        blk_g0 += static_cast<float>(gb0.qs[i]) * xb[i];
        blk_u0 += static_cast<float>(ub0.qs[i]) * xb[i];
      }
      sum_g0 += dg0 * blk_g0;
      sum_u0 += du0 * blk_u0;

      if (g1_blocks != nullptr && u1_blocks != nullptr) {
        const Q8_0BlockHead& gb1 = g1_blocks[b];
        const Q8_0BlockHead& ub1 = u1_blocks[b];
        const float dg1 = __half2float(gb1.d);
        const float du1 = __half2float(ub1.d);
        float blk_g1 = 0.0F, blk_u1 = 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          blk_g1 += static_cast<float>(gb1.qs[i]) * xb[i];
          blk_u1 += static_cast<float>(ub1.qs[i]) * xb[i];
        }
        sum_g1 += dg1 * blk_g1;
        sum_u1 += du1 * blk_u1;
      }
    }

    for (int off = 16; off > 0; off >>= 1) {
      sum_g0 += __shfl_xor(sum_g0, off);
      sum_u0 += __shfl_xor(sum_u0, off);
      sum_g1 += __shfl_xor(sum_g1, off);
      sum_u1 += __shfl_xor(sum_u1, off);
    }

    if (lane_id == 0) {
      const float sig_g0 = 1.0F / (1.0F + expf(-sum_g0));
      out[m0] = (sum_g0 * sig_g0) * sum_u0;
      if (m1 < M) {
        const float sig_g1 = 1.0F / (1.0F + expf(-sum_g1));
        out[m1] = (sum_g1 * sig_g1) * sum_u1;
      }
    }
    return;
  }
  // Router: FlintFusedRouterF16Kernel's body, block e = blockIdx.x.
  const std::uint32_t e = blockIdx.x;
  const auto* gvec = reinterpret_cast<const uint4*>(
      gate_inp + static_cast<std::size_t>(e) * k);
  float partial = 0.0F;
  for (std::uint32_t c = threadIdx.x; c * 8U < k; c += blockDim.x) {
    const std::uint32_t base = c * 8U;
    const uint4 gv = gvec[c];
    const auto* hp = reinterpret_cast<const __half2*>(&gv);
    const float2 g0 = __half22float2(hp[0]);
    const float2 g1 = __half22float2(hp[1]);
    const float2 g2 = __half22float2(hp[2]);
    const float2 g3 = __half22float2(hp[3]);
    const float4 x0 = *reinterpret_cast<const float4*>(x + base);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + 4U);
    partial += (g0.x * x0.x) + (g0.y * x0.y) + (g1.x * x0.z) + (g1.y * x0.w) +
               (g2.x * x1.x) + (g2.y * x1.y) + (g3.x * x1.z) + (g3.y * x1.w);
  }
  __shared__ float red[256];
  red[threadIdx.x] = partial;
  __syncthreads();
  for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
    if (threadIdx.x < s) {
      red[threadIdx.x] += red[threadIdx.x + s];
    }
    __syncthreads();
  }
  __shared__ int is_last_sh;
  if (threadIdx.x == 0) {
    logits[e] = red[0];
    __threadfence();
    const unsigned int old = atomicAdd(&flint_ffn_head_counter, 1U);
    const bool is_last = old == (n_expert - 1U);
    is_last_sh = is_last ? 1 : 0;
    if (is_last) {
      flint_ffn_head_counter = 0U;
    }
  }
  __syncthreads();
  if (is_last_sh == 0) {
    return;
  }
  __threadfence();
  const std::uint32_t te = threadIdx.x;
  __shared__ float p_sh[kFlintFuseThreads];
  __shared__ float red_v[kFlintFuseThreads];
  __shared__ int red_i[kFlintFuseThreads];
  __shared__ int esel[8];
  constexpr int kNoExpert = std::numeric_limits<int>::max();
  constexpr double kMoeWeightFloor = 6.103515625e-5;
  float sel = -INFINITY;
  if (te < n_expert) {
    const float logit = __hip_atomic_load(logits + te, __ATOMIC_RELAXED,
                                          __HIP_MEMORY_SCOPE_AGENT);
    const float p = 1.0F / (1.0F + expf(-logit));
    p_sh[te] = p;
    sel = p + (bias != nullptr ? bias[te] : 0.0F);
    if (!(sel == sel)) {
      sel = -INFINITY;
    }
  }
  bool taken = te >= n_expert;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    red_v[te] = taken ? -INFINITY : sel;
    red_i[te] = taken ? kNoExpert : static_cast<int>(te);
    __syncthreads();
    for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
      if (te < s) {
        const float ov = red_v[te + s];
        const int oi = red_i[te + s];
        if (ov > red_v[te] || (ov == red_v[te] && oi < red_i[te])) {
          red_v[te] = ov;
          red_i[te] = oi;
        }
      }
      __syncthreads();
    }
    const int best = red_i[0];
    __syncthreads();
    if (static_cast<int>(te) == best) {
      taken = true;
    }
    if (te == 0) {
      esel[i] = best;
    }
  }
  if (te != 0) {
    return;
  }
  double sum = 0.0;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    sum += static_cast<double>(p_sh[esel[i]]);
  }
  const float denom =
      static_cast<float>(sum > kMoeWeightFloor ? sum : kMoeWeightFloor);
  for (std::uint32_t i = 0; i < n_used; ++i) {
    ids[i] = esel[i];
    weights[i] = p_sh[esel[i]] / denom;
  }
}

// ---- SUPERROC_FLINT_ROWS_FUSED ---------------------------------------------
// FlintFfnHeadKernel for kRows consecutive rows of a check pass. Every weight
// row is read once for all rows of the pass, and the block that finishes the
// router picks the experts of all rows in the same barrier rounds. Per row the
// arithmetic is FlintFfnHeadKernel's: the same gate order, the same halving
// tree, the same rounds of the pick, the same block order of the shared gate
// and up. The shared matrices read the rows from workgroup memory.
// Launches of this kernel must not overlap (one reply stream per process).
__device__ unsigned int flint_ffn_head_rows_counter = 0U;

constexpr std::uint32_t kHeadTileBlocks = 32U;
constexpr std::uint32_t kHeadStride = 36U;  // 32 values and a gap of 4
constexpr std::uint32_t kHeadTile = kHeadTileBlocks * kHeadStride;
static_assert(kHeadTile >= 4U * kFlintFuseThreads);

template <std::uint32_t kRows>
__device__ __forceinline__ void FlintFfnHeadSharedRows(
    const float* __restrict__ x, std::uint32_t k, const void* __restrict__ gate_w,
    const void* __restrict__ up_w, float* __restrict__ out, std::size_t M,
    std::size_t block, float* staged) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::size_t m0 = ((block * kFfnHeadWaves) + (threadIdx.x >> 5U)) * 2U;
  const std::uint32_t num_blocks = k / 32U;
  // Rows m0 and m0 + 1 of the gate, then of the up matrix. M is even; waves
  // past the last pair read row 0 and store nothing.
  const bool valid = m0 < M;
  const std::size_t first = (valid ? m0 : 0U) * num_blocks;
  const Q8_0BlockHead* const mats[4] = {
      static_cast<const Q8_0BlockHead*>(gate_w) + first,
      static_cast<const Q8_0BlockHead*>(gate_w) + first + num_blocks,
      static_cast<const Q8_0BlockHead*>(up_w) + first,
      static_cast<const Q8_0BlockHead*>(up_w) + first + num_blocks};
  float sums[4][kRows] = {};
  for (std::uint32_t tile = 0; tile < num_blocks; tile += kHeadTileBlocks) {
    for (std::uint32_t v = threadIdx.x; v < kRows * kHeadTileBlocks * 8U;
         v += blockDim.x) {
      const std::uint32_t row = v / (kHeadTileBlocks * 8U);
      const std::uint32_t in = v % (kHeadTileBlocks * 8U);
      const std::uint32_t b = tile + in / 8U;
      float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
      if (b < num_blocks) {
        value = *reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(row) * k + b * 32U + (in % 8U) * 4U);
      }
      *reinterpret_cast<float4*>(staged + row * kHeadTile +
                                 (in / 8U) * kHeadStride + (in % 8U) * 4U) =
          value;
    }
    __syncthreads();
    const std::uint32_t b = tile + lane;
    if (b < num_blocks) {
      float dots[4][kRows] = {};
#pragma unroll
      for (std::uint32_t group = 0; group < 8U; ++group) {
        std::uint32_t q[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          __builtin_memcpy(&q[w], mats[w][b].qs + group * 4U, 4U);
        }
#pragma unroll
        for (std::uint32_t r = 0; r < kRows; ++r) {
          const float4 xv = *reinterpret_cast<const float4*>(
              staged + r * kHeadTile + lane * kHeadStride + group * 4U);
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            dots[w][r] +=
                static_cast<float>(static_cast<std::int8_t>(q[w] & 0xFFU)) *
                xv.x;
            dots[w][r] += static_cast<float>(static_cast<std::int8_t>(
                              (q[w] >> 8U) & 0xFFU)) *
                          xv.y;
            dots[w][r] += static_cast<float>(static_cast<std::int8_t>(
                              (q[w] >> 16U) & 0xFFU)) *
                          xv.z;
            dots[w][r] += static_cast<float>(static_cast<std::int8_t>(
                              (q[w] >> 24U) & 0xFFU)) *
                          xv.w;
          }
        }
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float d = __half2float(mats[w][b].d);
#pragma unroll
        for (std::uint32_t r = 0; r < kRows; ++r) {
          sums[w][r] += d * dots[w][r];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        sums[w][r] += __shfl_xor(sums[w][r], off);
      }
    }
  }
  if (lane != 0U || !valid) {
    return;
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kRows; ++r) {
    float* const o = out + r * M + m0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float gate = sums[i][r];
      const float sig = 1.0F / (1.0F + expf(-gate));
      o[i] = (gate * sig) * sums[2 + i][r];
    }
  }
}

template <std::uint32_t kRows>
__launch_bounds__(kFlintFuseThreads, 2) __global__ void FlintFfnHeadRowsKernel(
    const float* __restrict__ x, const __half* __restrict__ gate_inp,
    const float* __restrict__ bias, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float* __restrict__ logits, int* __restrict__ ids,
    float* __restrict__ weights, const void* __restrict__ gate_w,
    const void* __restrict__ up_w, float* __restrict__ out, std::size_t M) {
  __shared__ __align__(16) float lds[kRows * kHeadTile];
  if (blockIdx.x >= n_expert) {
    FlintFfnHeadSharedRows<kRows>(x, k, gate_w, up_w, out, M,
                                  blockIdx.x - n_expert, lds);
    return;
  }
  const std::uint32_t te = threadIdx.x;
  const std::uint32_t e = blockIdx.x;
  const auto* gvec = reinterpret_cast<const uint4*>(
      gate_inp + static_cast<std::size_t>(e) * k);
  float partial[kRows] = {};
  for (std::uint32_t c = te; c * 8U < k; c += blockDim.x) {
    const std::uint32_t base = c * 8U;
    const uint4 gv = gvec[c];
    const auto* hp = reinterpret_cast<const __half2*>(&gv);
    const float2 g0 = __half22float2(hp[0]);
    const float2 g1 = __half22float2(hp[1]);
    const float2 g2 = __half22float2(hp[2]);
    const float2 g3 = __half22float2(hp[3]);
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const float* const xr = x + static_cast<std::size_t>(r) * k + base;
      const float4 x0 = *reinterpret_cast<const float4*>(xr);
      const float4 x1 = *reinterpret_cast<const float4*>(xr + 4U);
      partial[r] += (g0.x * x0.x) + (g0.y * x0.y) + (g1.x * x0.z) +
                    (g1.y * x0.w) + (g2.x * x1.x) + (g2.y * x1.y) +
                    (g3.x * x1.z) + (g3.y * x1.w);
    }
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kRows; ++r) {
    lds[r * kFlintFuseThreads + te] = partial[r];
  }
  __syncthreads();
  for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
    if (te < s) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRows; ++r) {
        lds[r * kFlintFuseThreads + te] += lds[r * kFlintFuseThreads + te + s];
      }
    }
    __syncthreads();
  }
  if (te == 0U) {
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      logits[static_cast<std::size_t>(r) * n_expert + e] =
          lds[r * kFlintFuseThreads];
    }
    __threadfence();
  }
  if (!rows_epilogue::FinishedLast(&flint_ffn_head_rows_counter, n_expert)) {
    return;
  }
  // The pick of FlintFfnHeadKernel, all rows in the same rounds. Per row the
  // workgroup memory holds the probabilities, the best values and their ids.
  __shared__ int esel[kRows][8];
  constexpr int kNoExpert = std::numeric_limits<int>::max();
  constexpr double kMoeWeightFloor = 6.103515625e-5;
  const auto probs = [&](std::uint32_t r) {
    return lds + r * 3U * kFlintFuseThreads;
  };
  const auto values = [&](std::uint32_t r) {
    return lds + (r * 3U + 1U) * kFlintFuseThreads;
  };
  const auto best_ids = [&](std::uint32_t r) {
    return reinterpret_cast<int*>(lds + (r * 3U + 2U) * kFlintFuseThreads);
  };
  float sel[kRows];
  bool taken[kRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kRows; ++r) {
    sel[r] = -INFINITY;
    taken[r] = te >= n_expert;
    if (te < n_expert) {
      const float logit = rows_epilogue::ReadOther(
          logits + static_cast<std::size_t>(r) * n_expert + te);
      const float p = 1.0F / (1.0F + expf(-logit));
      probs(r)[te] = p;
      sel[r] = p + (bias != nullptr ? bias[te] : 0.0F);
      if (!(sel[r] == sel[r])) {
        sel[r] = -INFINITY;
      }
    }
  }
  for (std::uint32_t i = 0; i < n_used; ++i) {
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      values(r)[te] = taken[r] ? -INFINITY : sel[r];
      best_ids(r)[te] = taken[r] ? kNoExpert : static_cast<int>(te);
    }
    __syncthreads();
    for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
      if (te < s) {
#pragma unroll
        for (std::uint32_t r = 0; r < kRows; ++r) {
          const float ov = values(r)[te + s];
          const int oi = best_ids(r)[te + s];
          if (ov > values(r)[te] ||
              (ov == values(r)[te] && oi < best_ids(r)[te])) {
            values(r)[te] = ov;
            best_ids(r)[te] = oi;
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const int best = best_ids(r)[0];
      if (static_cast<int>(te) == best) {
        taken[r] = true;
      }
      if (te == 0U) {
        esel[r][i] = best;
      }
    }
    __syncthreads();
  }
  if (te >= kRows) {
    return;
  }
  double sum = 0.0;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    sum += static_cast<double>(probs(te)[esel[te][i]]);
  }
  const float denom =
      static_cast<float>(sum > kMoeWeightFloor ? sum : kMoeWeightFloor);
  for (std::uint32_t i = 0; i < n_used; ++i) {
    ids[te * n_used + i] = esel[te][i];
    weights[te * n_used + i] = probs(te)[esel[te][i]] / denom;
  }
}

// ---- SUPERROC_FLINT_OPROJ_NORM ---------------------------------------------
// The attention output projection (Q8_0) and the residual add + RMSNorm + Q8_1
// that consumes it, in one launch. Every wave runs the Q8_0 branch of
// Q8KBlockGEMVKernel_2Rows verbatim on one row pair (pair = block * 8 +
// wave) and its writing lane fences; the block that completes the grid resets
// the counter and runs Lfm2AddRMSNormQ8Kernel's body verbatim with its 256
// threads, reading the projection back at device scope. Same y, hidden, out,
// qs and ds as the two launches.
// The counter is shared by every launch of this kernel in the process, so two
// launches of the same kernel must never overlap (one decode stream per
// process).
__device__ unsigned int flint_oproj_norm_counter = 0U;

__launch_bounds__(kFlintFuseThreads, 2) __global__ void FlintOprojNormQ8Kernel(
    const void* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, std::size_t M, std::size_t K,
    float* __restrict__ hidden, const float* __restrict__ weight,
    float* __restrict__ out, std::int8_t* __restrict__ qs,
    float* __restrict__ ds, std::uint32_t dim, float eps) {
  {
    const std::size_t tid = threadIdx.x;
    const std::size_t lane_id = tid & 31u;
    const std::size_t warp_id = tid >> 5u;
    const std::size_t pair_idx = (blockIdx.x * kFfnHeadWaves) + warp_id;
    const std::size_t m0 = pair_idx * 2;
    const std::size_t m1 = m0 + 1;
    if (m0 < M) {
      const std::size_t num_blocks = K / 32U;
      const auto* row0_blocks =
          static_cast<const Q8_0BlockHead*>(A) + (m0 * num_blocks);
      const auto* row1_blocks =
          (m1 < M) ? (static_cast<const Q8_0BlockHead*>(A) + (m1 * num_blocks))
                   : nullptr;
      float sum0 = 0.0F;
      float sum1 = 0.0F;

      for (std::size_t b = lane_id; b < num_blocks; b += 32) {
        const float* xb = x + (b * 32U);
        const Q8_0BlockHead& wblk0 = row0_blocks[b];
        const float d0 = __half2float(wblk0.d);
        float blk_dot0 = 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          blk_dot0 += static_cast<float>(wblk0.qs[i]) * xb[i];
        }
        sum0 += d0 * blk_dot0;

        if (row1_blocks != nullptr) {
          const Q8_0BlockHead& wblk1 = row1_blocks[b];
          const float d1 = __half2float(wblk1.d);
          float blk_dot1 = 0.0F;
#pragma unroll
          for (int i = 0; i < 32; ++i) {
            blk_dot1 += static_cast<float>(wblk1.qs[i]) * xb[i];
          }
          sum1 += d1 * blk_dot1;
        }
      }

      for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_xor(sum0, off);
        sum1 += __shfl_xor(sum1, off);
      }

      if (lane_id == 0) {
        y[m0] = sum0;
        if (m1 < M) {
          y[m1] = sum1;
        }
        __threadfence();
      }
    }
  }
  __shared__ int is_last_sh;
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int old = atomicAdd(&flint_oproj_norm_counter, 1U);
    const bool is_last = old == (gridDim.x - 1U);
    is_last_sh = is_last ? 1 : 0;
    if (is_last) {
      flint_oproj_norm_counter = 0U;
    }
  }
  __syncthreads();
  if (is_last_sh == 0) {
    return;
  }
  __threadfence();
  // Lfm2AddRMSNormQ8Kernel's body, add = y.
  __shared__ float s_sum[kFlintFuseThreads];
  const std::uint32_t tid = threadIdx.x;
  float sum_sq = 0.0F;
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float val =
        hidden[i] + __hip_atomic_load(y + i, __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_AGENT);
    hidden[i] = val;
    sum_sq += val * val;
  }
  s_sum[tid] = sum_sq;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x / 2U; stride > 0U; stride /= 2U) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
    }
    __syncthreads();
  }
  const float mean_sq = s_sum[0] / static_cast<float>(dim);
  const float inv_rms = rsqrtf(mean_sq + eps);
  for (std::uint32_t i = tid; i < dim; i += blockDim.x) {
    const float w = weight != nullptr ? weight[i] : 1.0F;
    out[i] = (hidden[i] * inv_rms) * w;
  }
  __syncthreads();
  const std::uint32_t nb = dim / 32U;
  for (std::uint32_t b = tid; b < nb; b += blockDim.x) {
    const float* xb = out + static_cast<std::size_t>(b) * 32U;
    float amax = 0.0F;
    float max = 0.0F;
    for (std::uint32_t j = 0; j < 32U; ++j) {
      const float v = xb[j];
      const float a = fabsf(v);
      if (a > amax) {
        amax = a;
        max = v;
      }
    }
    const float d = max / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    ds[b] = d;
    std::int8_t* qb = qs + static_cast<std::size_t>(b) * 32U;
    for (std::uint32_t j = 0; j < 32U; ++j) {
      qb[j] = static_cast<std::int8_t>(roundf(xb[j] * id));
    }
  }
}

}  // namespace

FlintLaunchStatus LaunchFlintQkvHeads(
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
      v_cache == nullptr || d_pos == nullptr || rows == 0U || rows > 4U ||
      head_dim != kFixedHeadDim || num_heads == 0U || num_kv_heads == 0U ||
      num_heads * head_dim > 4096U || num_kv_heads > num_heads ||
      num_heads + 2U * num_kv_heads > kQkvHeadCounters || hidden == 0U ||
      hidden > 4096U || hidden % 32U != 0U || rotary_dim > head_dim ||
      rotary_dim % 2U != 0U || max_context == 0U) {
    return Bad("flint qkv heads refused by host audit");
  }
  const FlintQkvHeads args{{w[0], w[1], w[2]},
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
  const auto launch = [&]<std::uint32_t kRows>() {
    constexpr std::uint32_t kValues = kRows == 1U ? 16U : 32U;
    FlintQkvHeadsKernel<kRows>
        <<<(num_heads + 2U * num_kv_heads) * (kFixedHeadDim / kValues),
           kValues * 16U, 0, stream>>>(args, x, hidden);
  };
  switch (rows) {
    case 1U:
      launch.operator()<1U>();
      break;
    case 2U:
      launch.operator()<2U>();
      break;
    case 3U:
      launch.operator()<3U>();
      break;
    default:
      launch.operator()<4U>();
      break;
  }
  return CheckLaunch("flint qkv heads launch failed");
}

FlintLaunchStatus LaunchFlintFusedQkRope(
    float* q, float* k, const float* v, const float* q_norm_w,
    const float* k_norm_w, float* k_cache, float* v_cache, void* kv_f16,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t use_rope,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    hipStream_t stream, const std::uint32_t* d_slot,
    std::uint32_t ring_rows) {
  if (q == nullptr || k == nullptr || v == nullptr || q_norm_w == nullptr ||
      k_norm_w == nullptr || k_cache == nullptr || v_cache == nullptr ||
      d_pos == nullptr || num_heads == 0 || num_kv_heads == 0 ||
      (num_heads % num_kv_heads) != 0 || head_dim == 0 ||
      head_dim > kCombineBlock || max_context == 0) {
    return Bad("flint fused qkrope refused by host audit");
  }
  if (use_rope != 0U &&
      (rotary_dim == 0 || (rotary_dim % 2U) != 0 ||
       rotary_dim > head_dim)) {
    return Bad("flint fused qkrope refused: rotary_dim");
  }
  if (kv_f16 != nullptr && plane == 0) {
    return Bad("flint fused qkrope refused: plane");
  }
  FlintFusedQkRopeKernel<<<num_heads, kFlintFuseThreads, 0, stream>>>(
      q, k, v, q_norm_w, k_norm_w, k_cache, v_cache,
      static_cast<__half*>(kv_f16), layer, d_pos, use_rope, max_context,
      num_heads, num_kv_heads, head_dim, rotary_dim, rope_theta, eps, plane,
      d_slot, ring_rows);
  return CheckLaunch("flint fused qkrope launch failed");
}

FlintLaunchStatus LaunchFlintFusedQkRopeRows(
    float* q, float* k, const float* v, const float* q_norm_w,
    const float* k_norm_w, float* k_cache, float* v_cache, void* kv_f16,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t rows,
    std::uint32_t use_rope, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps, std::size_t plane,
    hipStream_t stream, const std::uint32_t* d_slot,
    std::uint32_t ring_rows) {
  if (q == nullptr || k == nullptr || v == nullptr || q_norm_w == nullptr ||
      k_norm_w == nullptr || k_cache == nullptr || v_cache == nullptr ||
      d_pos == nullptr || rows == 0 || rows > 8U || num_heads == 0 ||
      num_kv_heads == 0 || (num_heads % num_kv_heads) != 0 || head_dim == 0 ||
      head_dim > kCombineBlock || max_context == 0) {
    return Bad("flint fused qkrope rows refused by host audit");
  }
  if (use_rope != 0U &&
      (rotary_dim == 0 || (rotary_dim % 2U) != 0 ||
       rotary_dim > head_dim)) {
    return Bad("flint fused qkrope rows refused: rotary_dim");
  }
  if (kv_f16 != nullptr && plane == 0) {
    return Bad("flint fused qkrope rows refused: plane");
  }
  FlintFusedQkRopeRowsKernel<<<dim3(num_heads, rows), kFlintFuseThreads, 0,
                               stream>>>(
      q, k, v, q_norm_w, k_norm_w, k_cache, v_cache,
      static_cast<__half*>(kv_f16), layer, d_pos, use_rope, max_context,
      num_heads, num_kv_heads, head_dim, rotary_dim, rope_theta, eps, plane,
      d_slot, ring_rows);
  return CheckLaunch("flint fused qkrope rows launch failed");
}

FlintLaunchStatus LaunchFlintFusedRouterF16(
    const float* x, const void* gate_inp_f16, const float* bias, std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_used, float* logits, int* ids,
    float* weights, hipStream_t stream) {
  // A null bias is unbiased routing (a stock file may omit exp_probs_b.bias).
  if (x == nullptr || gate_inp_f16 == nullptr || logits == nullptr ||
      ids == nullptr || weights == nullptr || n_expert == 0 ||
      n_expert > kFlintFuseThreads || n_used == 0 || n_used > 16U ||
      n_used > n_expert) {
    return Bad("flint fused router refused by host audit");
  }
  if (k == 0 || (k % 8U) != 0U) {
    return Bad("flint fused router refused: k % 8");
  }
  const auto* gate = static_cast<const __half*>(gate_inp_f16);
  if (n_used > 8U) {
    FlintFusedRouterF16Kernel<16U>
        <<<n_expert, kFlintFuseThreads, 0, stream>>>(
            x, gate, bias, k, n_expert, n_used, logits, ids, weights);
  } else {
    FlintFusedRouterF16Kernel<8U>
        <<<n_expert, kFlintFuseThreads, 0, stream>>>(
            x, gate, bias, k, n_expert, n_used, logits, ids, weights);
  }
  return CheckLaunch("flint fused router launch failed");
}

FlintLaunchStatus LaunchFlintFfnHead(
    const float* x, const void* gate_inp_f16, const float* bias,
    std::uint32_t k, std::uint32_t n_expert, std::uint32_t n_used,
    float* logits, int* ids, float* weights, const void* shexp_gate_q8_0,
    const void* shexp_up_q8_0, float* shexp_out, std::size_t shexp_ff,
    hipStream_t stream) {
  if (x == nullptr || gate_inp_f16 == nullptr || logits == nullptr ||
      ids == nullptr || weights == nullptr || n_expert == 0 ||
      n_expert > kFlintFuseThreads || n_used == 0 || n_used > 8U ||
      n_used > n_expert || shexp_gate_q8_0 == nullptr ||
      shexp_up_q8_0 == nullptr || shexp_out == nullptr || shexp_ff < 2U ||
      (shexp_ff % 2U) != 0U) {
    return Bad("flint ffn head refused by host audit");
  }
  if (k == 0 || (k % 32U) != 0U) {
    return Bad("flint ffn head refused: k % 32");
  }
  const std::size_t pairs = shexp_ff / 2U;
  const std::size_t shexp_blocks =
      (pairs + kFfnHeadWaves - 1U) / kFfnHeadWaves;
  FlintFfnHeadKernel<<<static_cast<std::uint32_t>(n_expert + shexp_blocks),
                       kFlintFuseThreads, 0, stream>>>(
      x, static_cast<const __half*>(gate_inp_f16), bias, k, n_expert, n_used,
      logits, ids, weights, shexp_gate_q8_0, shexp_up_q8_0, shexp_out,
      shexp_ff);
  return CheckLaunch("flint ffn head launch failed");
}

FlintLaunchStatus LaunchFlintFfnHeadRows(
    const float* x, const void* gate_inp_f16, const float* bias,
    std::uint32_t k, std::uint32_t n_expert, std::uint32_t n_used,
    std::uint32_t rows, float* logits, int* ids, float* weights,
    const void* shexp_gate_q8_0, const void* shexp_up_q8_0, float* shexp_out,
    std::size_t shexp_ff, hipStream_t stream) {
  if (x == nullptr || gate_inp_f16 == nullptr || logits == nullptr ||
      ids == nullptr || weights == nullptr || n_expert == 0 ||
      n_expert > kFlintFuseThreads || n_used == 0 || n_used > 8U ||
      n_used > n_expert || rows < 2U || rows > 4U ||
      shexp_gate_q8_0 == nullptr || shexp_up_q8_0 == nullptr ||
      shexp_out == nullptr || shexp_ff < 2U || (shexp_ff % 2U) != 0U ||
      k == 0 || (k % 32U) != 0U) {
    return Bad("flint ffn head rows refused by host audit");
  }
  const std::size_t pairs = shexp_ff / 2U;
  const auto grid = static_cast<std::uint32_t>(
      n_expert + (pairs + kFfnHeadWaves - 1U) / kFfnHeadWaves);
  const auto* gate = static_cast<const __half*>(gate_inp_f16);
  const auto launch = [&]<std::uint32_t kRows>() {
    FlintFfnHeadRowsKernel<kRows><<<grid, kFlintFuseThreads, 0, stream>>>(
        x, gate, bias, k, n_expert, n_used, logits, ids, weights,
        shexp_gate_q8_0, shexp_up_q8_0, shexp_out, shexp_ff);
  };
  if (rows == 2U) {
    launch.operator()<2U>();
  } else if (rows == 3U) {
    launch.operator()<3U>();
  } else {
    launch.operator()<4U>();
  }
  return CheckLaunch("flint ffn head rows launch failed");
}

FlintLaunchStatus LaunchFlintOprojNormQ8(
    const void* a_q8_0, const float* x, float* y, std::size_t m, std::size_t k,
    float* hidden, const float* weight, float* out, std::int8_t* qs,
    float* ds, float eps, hipStream_t stream) {
  if (a_q8_0 == nullptr || x == nullptr || y == nullptr || hidden == nullptr ||
      out == nullptr || qs == nullptr || ds == nullptr || m < 2U ||
      (m % 2U) != 0U || (m % 32U) != 0U || k == 0U || (k % 32U) != 0U) {
    return Bad("flint oproj norm refused by host audit");
  }
  const std::size_t pairs = m / 2U;
  const std::size_t blocks = (pairs + kFfnHeadWaves - 1U) / kFfnHeadWaves;
  FlintOprojNormQ8Kernel<<<static_cast<std::uint32_t>(blocks),
                           kFlintFuseThreads, 0, stream>>>(
      a_q8_0, x, y, m, k, hidden, weight, out, qs, ds,
      static_cast<std::uint32_t>(m), eps);
  return CheckLaunch("flint oproj norm launch failed");
}

FlintLaunchStatus LaunchFlintFusedRouterF16Rows(
    const float* x, const void* gate_inp_f16, const float* bias,
    std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_used, std::uint32_t rows,
    float* logits, int* ids, float* weights, hipStream_t stream) {
  if (x == nullptr || gate_inp_f16 == nullptr || logits == nullptr ||
      ids == nullptr || weights == nullptr || n_expert == 0 ||
      n_expert > kFlintFuseThreads || n_used == 0 || n_used > 8U ||
      n_used > n_expert || rows == 0 || rows > 8U) {
    return Bad("flint fused router rows refused by host audit");
  }
  if (k == 0 || (k % 8U) != 0U) {
    return Bad("flint fused router rows refused: k % 8");
  }
  FlintFusedRouterF16RowsKernel<<<dim3(n_expert, rows), kFlintFuseThreads, 0,
                                  stream>>>(
      x, static_cast<const __half*>(gate_inp_f16), bias, k, n_expert, n_used,
      logits, ids, weights);
  return CheckLaunch("flint fused router rows launch failed");
}

FlintLaunchStatus LaunchCohere2MoeRouterF16(
    const float* x, const void* gate_inp_f16, std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_used, float* logits, int* ids,
    float* weights, hipStream_t stream) {
  if (x == nullptr || gate_inp_f16 == nullptr || logits == nullptr ||
      ids == nullptr || weights == nullptr || n_expert == 0 ||
      n_expert > kFlintFuseThreads || n_used == 0 || n_used > 8U ||
      n_used > n_expert) {
    return Bad("cohere2moe router refused by host audit");
  }
  if (k == 0 || (k % 8U) != 0U) {
    return Bad("cohere2moe router refused: k % 8");
  }
  FlintFusedRouterF16Kernel<8U, true>
      <<<n_expert, kFlintFuseThreads, 0, stream>>>(
          x, static_cast<const __half*>(gate_inp_f16), nullptr, k, n_expert,
          n_used, logits, ids, weights);
  return CheckLaunch("cohere2moe router launch failed");
}

FlintLaunchStatus LaunchCohere2MoeRouterF16Rows(
    const float* x, const void* gate_inp_f16, std::uint32_t k,
    std::uint32_t n_expert, std::uint32_t n_used, std::uint32_t rows,
    float* logits, int* ids, float* weights, hipStream_t stream) {
  if (x == nullptr || gate_inp_f16 == nullptr || logits == nullptr ||
      ids == nullptr || weights == nullptr || n_expert == 0 ||
      n_expert > kFlintFuseThreads || n_used == 0 || n_used > 8U ||
      n_used > n_expert || rows == 0 || rows > 8U) {
    return Bad("cohere2moe router rows refused by host audit");
  }
  if (k == 0 || (k % 8U) != 0U) {
    return Bad("cohere2moe router rows refused: k % 8");
  }
  Cohere2MoeRouterF16RowsKernel<<<dim3(n_expert, rows), kFlintFuseThreads, 0,
                                  stream>>>(
      x, static_cast<const __half*>(gate_inp_f16), nullptr, k, n_expert,
      n_used, logits, ids, weights);
  return CheckLaunch("cohere2moe router rows launch failed");
}

namespace {

// Batched pick for the family: one block per token over logits the caller
// computed with a GEMM. Same selection as the fused router's kNoRenorm
// pick: sigmoid scores, larger wins, equal -> lower id, NaN never wins;
// weights are the sigmoid scores themselves (no bias, no renormalisation).
__global__ void Cohere2MoePickBatchKernel(const float* __restrict__ logits,
                                          std::uint32_t n_expert,
                                          std::uint32_t n_tokens,
                                          std::uint32_t n_used,
                                          int* __restrict__ ids,
                                          float* __restrict__ weights) {
  const std::uint32_t t = blockIdx.x;
  if (t >= n_tokens) {
    return;
  }
  const std::uint32_t e = threadIdx.x;
  __shared__ float p_sh[kFlintFuseThreads];
  __shared__ float red_v[kFlintFuseThreads];
  __shared__ int red_i[kFlintFuseThreads];
  __shared__ int esel[8];
  constexpr int kNoExpert = std::numeric_limits<int>::max();
  float sel = -INFINITY;
  if (e < n_expert) {
    const float logit = logits[static_cast<std::size_t>(t) * n_expert + e];
    const float p = 1.0F / (1.0F + expf(-logit));
    p_sh[e] = p;
    sel = p;
    if (!(sel == sel)) {
      sel = -INFINITY;
    }
  }
  bool taken = e >= n_expert;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    red_v[e] = taken ? -INFINITY : sel;
    red_i[e] = taken ? kNoExpert : static_cast<int>(e);
    __syncthreads();
    for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
      if (e < s) {
        const float ov = red_v[e + s];
        const int oi = red_i[e + s];
        if (ov > red_v[e] || (ov == red_v[e] && oi < red_i[e])) {
          red_v[e] = ov;
          red_i[e] = oi;
        }
      }
      __syncthreads();
    }
    const int best = red_i[0];
    __syncthreads();
    if (static_cast<int>(e) == best) {
      taken = true;
    }
    if (e == 0) {
      esel[i] = best;
    }
  }
  if (e != 0) {
    return;
  }
  int* irow = ids + static_cast<std::size_t>(t) * n_used;
  float* wrow = weights + static_cast<std::size_t>(t) * n_used;
  for (std::uint32_t i = 0; i < n_used; ++i) {
    irow[i] = esel[i];
    wrow[i] = p_sh[esel[i]];
  }
}

}  // namespace

FlintLaunchStatus LaunchCohere2MoePickBatch(const float* logits,
                                            std::uint32_t n_expert,
                                            std::uint32_t n_tokens,
                                            std::uint32_t n_used, int* ids,
                                            float* weights,
                                            hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || weights == nullptr ||
      n_expert == 0 || n_expert > kFlintFuseThreads || n_tokens == 0 ||
      n_used == 0 || n_used > 8U || n_used > n_expert) {
    return Bad("cohere2moe pick batch refused by host audit");
  }
  Cohere2MoePickBatchKernel<<<n_tokens, kFlintFuseThreads, 0, stream>>>(
      logits, n_expert, n_tokens, n_used, ids, weights);
  return CheckLaunch("cohere2moe pick batch launch failed");
}

FlintLaunchStatus LaunchFlintWriteKvDevPos(
    const float* k, const float* v, float* k_cache, float* v_cache,
    std::uint32_t layer, const std::uint32_t* d_pos,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, hipStream_t stream, std::uint32_t ring_rows) {
  if (k == nullptr || v == nullptr || k_cache == nullptr ||
      v_cache == nullptr || d_pos == nullptr || num_kv_heads == 0 ||
      head_dim == 0 || head_dim > kCombineBlock || max_context == 0) {
    return Bad("flint kv write (device pos) refused by host audit");
  }
  FlintWriteKvDevPosKernel<<<num_kv_heads, kCombineBlock, 0, stream>>>(
      k, v, k_cache, v_cache, layer, d_pos, max_context, num_kv_heads,
      head_dim, ring_rows);
  return CheckLaunch("flint kv write (device pos) launch failed");
}

FlintLaunchStatus LaunchFlintDecodeAttention(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t window,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      out == nullptr || d_pos == nullptr || partial == nullptr) {
    return Bad("flint decode attention refused: null pointer");
  }
  if (head_dim != kFixedHeadDim) {
    return Bad("flint decode attention refused: head_dim");
  }
  if (num_kv_heads == 0 || num_heads == 0 ||
      (num_heads % num_kv_heads) != 0) {
    return Bad("flint decode attention refused: heads");
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  if (group != 16U && group > kMaxGroup) {
    return Bad("flint decode attention refused: group");
  }
  if (n_splits == 0 || n_splits > kMaxSplits) {
    return Bad("flint decode attention refused: n_splits");
  }
  if (max_context == 0) {
    return Bad("flint decode attention refused: max_ctx");
  }
  const dim3 grid(num_kv_heads, n_splits);
  if (group == 16U) {
    FlintSplitKernelA<16U><<<grid, kSplitThreads, 0, stream>>>(
        q, k_cache, v_cache, partial, layer, d_pos, window, max_context,
        num_heads, num_kv_heads, head_dim, n_splits);
  } else {
    FlintSplitKernelA<8U><<<grid, kSplitThreads, 0, stream>>>(
        q, k_cache, v_cache, partial, layer, d_pos, window, max_context,
        num_heads, num_kv_heads, head_dim, n_splits);
  }
  const FlintLaunchStatus split = CheckLaunch("flint split launch failed");
  if (!split.ok) {
    return split;
  }
  FlintCombineKernelB<<<num_heads, kCombineBlock, 0, stream>>>(
      partial, out, sinks, num_heads, head_dim, n_splits);
  return CheckLaunch("flint combine launch failed");
}

FlintLaunchStatus LaunchFlintDecodeAttentionRows(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t rows,
    std::uint32_t window, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      out == nullptr || partial == nullptr) {
    return Bad("flint decode attention rows refused: null pointer");
  }
  if (head_dim != kFixedHeadDim) {
    return Bad("flint decode attention rows refused: head_dim");
  }
  if (num_kv_heads == 0 || num_heads == 0 ||
      (num_heads % num_kv_heads) != 0) {
    return Bad("flint decode attention rows refused: heads");
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  if (group != 16U && group > kMaxGroup) {
    return Bad("flint decode attention rows refused: group");
  }
  if (n_splits == 0 || n_splits > kMaxSplits) {
    return Bad("flint decode attention rows refused: n_splits");
  }
  if (rows == 0 || rows > 8U ||
      static_cast<std::size_t>(rows) * n_splits > kFlintAttnPartialSplits) {
    return Bad("flint decode attention rows refused: rows");
  }
  if (max_context == 0 || start_pos > max_context ||
      rows > max_context - start_pos) {
    return Bad("flint decode attention rows refused: max_ctx");
  }
  const std::uint32_t heads_per_block =
      group == 16U ? FlintRowsHeads() : 8U;
  const std::uint32_t nsub = group == 16U ? group / heads_per_block : 1U;
  const dim3 grid(rows, num_kv_heads * nsub, n_splits);
  if (group == 16U && heads_per_block == 16U) {
    FlintSplitKernelRowsA<16U><<<grid, kSplitThreads, 0, stream>>>(
        q, k_cache, v_cache, partial, layer, start_pos, window, max_context,
        num_heads, num_kv_heads, head_dim, n_splits);
  } else if (group == 16U && heads_per_block == 8U) {
    FlintSplitKernelRowsA<8U><<<grid, kSplitThreads, 0, stream>>>(
        q, k_cache, v_cache, partial, layer, start_pos, window, max_context,
        num_heads, num_kv_heads, head_dim, n_splits);
  } else if (group == 16U) {
    FlintSplitKernelRowsA<4U><<<grid, kSplitThreads, 0, stream>>>(
        q, k_cache, v_cache, partial, layer, start_pos, window, max_context,
        num_heads, num_kv_heads, head_dim, n_splits);
  } else {
    FlintSplitKernelRowsA<8U><<<grid, kSplitThreads, 0, stream>>>(
        q, k_cache, v_cache, partial, layer, start_pos, window, max_context,
        num_heads, num_kv_heads, head_dim, n_splits);
  }
  const FlintLaunchStatus split = CheckLaunch("flint rows split launch failed");
  if (!split.ok) {
    return split;
  }
  FlintCombineKernelBRows<<<dim3(num_heads, 1, rows), kCombineBlock, 0,
                            stream>>>(partial, out, sinks, num_heads, head_dim,
                                      n_splits);
  return CheckLaunch("flint rows combine launch failed");
}

FlintLaunchStatus LaunchFlintWriteKvF16DevPos(
    const float* k, const float* v, void* kv_f16, std::uint32_t layer,
    const std::uint32_t* d_pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    hipStream_t stream, std::uint32_t ring_rows) {
  if (k == nullptr || v == nullptr || kv_f16 == nullptr || d_pos == nullptr ||
      num_kv_heads == 0 || head_dim == 0 || head_dim > kCombineBlock ||
      max_context == 0 || plane == 0) {
    return Bad("flint kv16 write (device pos) refused by host audit");
  }
  FlintWriteKvF16DevPosKernel<<<num_kv_heads, kCombineBlock, 0, stream>>>(
      k, v, static_cast<__half*>(kv_f16), layer, d_pos, max_context,
      num_kv_heads, head_dim, plane, ring_rows);
  return CheckLaunch("flint kv16 write (device pos) launch failed");
}

FlintLaunchStatus LaunchFlintWriteKvF16(
    const float* k, const float* v, void* kv_f16, std::uint32_t layer,
    std::uint32_t pos, std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t plane, hipStream_t stream,
    std::uint32_t ring_rows) {
  if (k == nullptr || v == nullptr || kv_f16 == nullptr ||
      num_kv_heads == 0 || head_dim == 0 || head_dim > kCombineBlock ||
      max_context == 0 || plane == 0 || pos >= max_context) {
    return Bad("flint kv16 write refused by host audit");
  }
  FlintWriteKvF16Kernel<<<num_kv_heads, kCombineBlock, 0, stream>>>(
      k, v, static_cast<__half*>(kv_f16), layer, pos, max_context,
      num_kv_heads, head_dim, plane, ring_rows);
  return CheckLaunch("flint kv16 write launch failed");
}

FlintLaunchStatus LaunchFlintDecodeAttentionF16(
    const float* q, const void* k_f16, const void* v_f16, float* out,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t window,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream) {
  if (q == nullptr || k_f16 == nullptr || v_f16 == nullptr ||
      out == nullptr || d_pos == nullptr || partial == nullptr) {
    return Bad("flint decode attention f16 refused: null pointer");
  }
  if (head_dim != kFixedHeadDim) {
    return Bad("flint decode attention f16 refused: head_dim");
  }
  if (num_kv_heads == 0 || num_heads == 0 ||
      (num_heads % num_kv_heads) != 0) {
    return Bad("flint decode attention f16 refused: heads");
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  if (group != 16U && group > kMaxGroup) {
    return Bad("flint decode attention f16 refused: group");
  }
  if (n_splits == 0 || n_splits > kMaxSplits) {
    return Bad("flint decode attention f16 refused: n_splits");
  }
  if (max_context == 0) {
    return Bad("flint decode attention f16 refused: max_ctx");
  }
  const __half* kh = static_cast<const __half*>(k_f16);
  const __half* vh = static_cast<const __half*>(v_f16);
  const std::size_t layer_at = static_cast<std::size_t>(layer) * max_context *
                               num_kv_heads * head_dim;
  FlintMatrixRows x;
  x.q = q;
  x.k = kh + layer_at;
  x.v = vh + layer_at;
  x.partial = partial;
  x.d_pos = d_pos;
  x.rows = 1U;
  x.splits = FlintMatrixRowsSplits(num_kv_heads, n_splits);
  x.window = window;
  x.context = max_context;
  x.heads = num_heads;
  x.kv_heads = num_kv_heads;
  x.head_dim = head_dim;
  const bool matrix = LaunchFlintMatrixRows(x, stream);
  if (matrix) {
    n_splits = x.splits;
  }
  const dim3 grid(num_kv_heads, n_splits);
  const std::uint32_t chunk_bound =
      window != 0U ? (window + n_splits - 1U) / n_splits : 0U;
  const bool swawin = FlintAttnSwaWinEnabled() && window != 0U &&
                      group == kMaxGroup && chunk_bound <= kSwaLdsRows;
  if (matrix) {
    // Launched above.
  } else if (swawin && FlintSwaWideVEnabled()) {
    FlintSplitKernelAF16SwaWide<<<grid, kSplitThreads, 0, stream>>>(
        q, kh, vh, partial, layer, d_pos, window, max_context, num_heads,
        num_kv_heads, head_dim, n_splits);
  } else if (swawin) {
    FlintSplitKernelAF16Swa<<<grid, kSplitThreads, 0, stream>>>(
        q, static_cast<const __half*>(k_f16),
        static_cast<const __half*>(v_f16), partial, layer, d_pos, window,
        max_context, num_heads, num_kv_heads, head_dim, n_splits);
  } else if (FlintAttnWideEnabled() && group == 8U) {
    FlintSplitKernelWideF16<8U><<<grid, kSplitThreads, 0, stream>>>(
        q, kh, vh, partial, layer, d_pos, window, max_context, num_kv_heads,
        head_dim, n_splits);
  } else if (FlintAttnWideEnabled() && group == 4U) {
    FlintSplitKernelWideF16<4U><<<grid, kSplitThreads, 0, stream>>>(
        q, kh, vh, partial, layer, d_pos, window, max_context, num_kv_heads,
        head_dim, n_splits);
  } else if (FlintAttnWideEnabled() && group == 2U) {
    FlintSplitKernelWideF16<2U><<<grid, kSplitThreads, 0, stream>>>(
        q, kh, vh, partial, layer, d_pos, window, max_context, num_kv_heads,
        head_dim, n_splits);
  } else if (FlintAttnWideEnabled() && group == 1U) {
    FlintSplitKernelWideF16<1U><<<grid, kSplitThreads, 0, stream>>>(
        q, kh, vh, partial, layer, d_pos, window, max_context, num_kv_heads,
        head_dim, n_splits);
  } else {
    if (group == 16U) {
      FlintSplitKernelAF16<16U><<<grid, kSplitThreads, 0, stream>>>(
          q, static_cast<const __half*>(k_f16),
          static_cast<const __half*>(v_f16), partial, layer, d_pos, window,
          max_context, num_heads, num_kv_heads, head_dim, n_splits);
    } else {
      FlintSplitKernelAF16<8U><<<grid, kSplitThreads, 0, stream>>>(
          q, static_cast<const __half*>(k_f16),
          static_cast<const __half*>(v_f16), partial, layer, d_pos, window,
          max_context, num_heads, num_kv_heads, head_dim, n_splits);
    }
  }
  const FlintLaunchStatus split = CheckLaunch("flint split f16 launch failed");
  if (!split.ok) {
    return split;
  }
  if (FlintCombinePfEnabled()) {
    FlintCombineKernelPf<<<num_heads, kCombineBlock, 0, stream>>>(
        partial, out, sinks, num_heads, head_dim, n_splits);
  } else {
    FlintCombineKernelB<<<num_heads, kCombineBlock, 0, stream>>>(
        partial, out, sinks, num_heads, head_dim, n_splits);
  }
  return CheckLaunch("flint combine launch failed");
}

FlintLaunchStatus LaunchFlintDecodeAttentionF16Rows(
    const float* q, const void* k_f16, const void* v_f16, float* out,
    std::uint32_t layer, const std::uint32_t* d_pos, std::uint32_t rows,
    std::uint32_t window, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream,
    const void* ring_backup_k_f16, const void* ring_backup_v_f16,
    std::uint32_t ring_chunk_start, std::uint32_t ring_chunk_rows) {
  if (q == nullptr || k_f16 == nullptr || v_f16 == nullptr ||
      out == nullptr || d_pos == nullptr || partial == nullptr) {
    return Bad("flint rows attention f16 refused: null pointer");
  }
  if (rows == 0 || head_dim != kFixedHeadDim || num_kv_heads == 0 ||
      num_heads == 0 || (num_heads % num_kv_heads) != 0 || n_splits == 0 ||
      n_splits > kMaxSplits || rows * n_splits > kFlintAttnPartialSplits ||
      max_context == 0) {
    return Bad("flint rows attention f16 refused by host audit");
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  if (group > kMaxGroup && group != 16U) {
    return Bad("flint rows attention f16 refused: group");
  }
  const bool ring_backup = ring_chunk_rows != 0U;
  if (ring_backup &&
      (group != 16U || ring_backup_k_f16 == nullptr ||
       ring_backup_v_f16 == nullptr || ring_chunk_rows != rows ||
       ring_chunk_start > static_cast<std::uint32_t>(-1) - (rows - 1U))) {
    return Bad("flint rows attention f16 refused: ring backup");
  }
  const __half* kh = static_cast<const __half*>(k_f16);
  const __half* vh = static_cast<const __half*>(v_f16);
  const std::size_t layer_at = static_cast<std::size_t>(layer) * max_context *
                               num_kv_heads * head_dim;
  FlintMatrixRows x;
  x.q = q;
  x.k = kh + layer_at;
  x.v = vh + layer_at;
  x.old_k = static_cast<const __half*>(ring_backup_k_f16);
  x.old_v = static_cast<const __half*>(ring_backup_v_f16);
  x.partial = partial;
  x.d_pos = d_pos;
  x.rows = rows;
  x.splits = FlintMatrixRowsSplits(num_kv_heads, n_splits);
  x.window = window;
  x.context = max_context;
  x.heads = num_heads;
  x.kv_heads = num_kv_heads;
  x.head_dim = head_dim;
  if ((window != 0U || !ring_backup) && LaunchFlintMatrixRows(x, stream)) {
    n_splits = x.splits;
  } else if (group == 16U) {
    // Wide group: split the 16-head group into sub-blocks of 8 or 4 heads so
    // each block stays within the register file (the 16-head block spills to
    // scratch) while reading the same token-major fp16 tile; each head's
    // arithmetic is unchanged (bit for bit).
    const std::uint32_t requested = FlintRowsHeads();
    const std::uint32_t heads_per_block = requested == 4U ? 4U : 8U;
    const dim3 grid16(rows, num_kv_heads * (group / heads_per_block),
                      n_splits);
    if (ring_backup) {
      const __half* const bk = static_cast<const __half*>(ring_backup_k_f16);
      const __half* const bv = static_cast<const __half*>(ring_backup_v_f16);
      if (heads_per_block == 8U) {
        FlintSplitKernelWideF16GroupRowsRing<8U>
            <<<grid16, kSplitThreads, 0, stream>>>(
                q, kh, vh, partial, layer, d_pos, window, max_context,
                num_heads, num_kv_heads, head_dim, n_splits, bk, bv,
                ring_chunk_start, ring_chunk_rows);
      } else {
        FlintSplitKernelWideF16GroupRowsRing<4U>
            <<<grid16, kSplitThreads, 0, stream>>>(
                q, kh, vh, partial, layer, d_pos, window, max_context,
                num_heads, num_kv_heads, head_dim, n_splits, bk, bv,
                ring_chunk_start, ring_chunk_rows);
      }
    } else if (heads_per_block == 8U) {
      FlintSplitKernelWideF16GroupRows<8U>
          <<<grid16, kSplitThreads, 0, stream>>>(
              q, kh, vh, partial, layer, d_pos, window, max_context,
              num_heads, num_kv_heads, head_dim, n_splits);
    } else {
      FlintSplitKernelWideF16GroupRows<4U>
          <<<grid16, kSplitThreads, 0, stream>>>(
              q, kh, vh, partial, layer, d_pos, window, max_context,
              num_heads, num_kv_heads, head_dim, n_splits);
    }
  } else {
    // The one-token launcher's kernel choice, per layer; a choice with no
    // rows form is refused so the caller launches row by row.
    const dim3 grid(rows, num_kv_heads, n_splits);
    const std::uint32_t chunk_bound =
        window != 0U ? (window + n_splits - 1U) / n_splits : 0U;
    const bool swawin = FlintAttnSwaWinEnabled() && window != 0U &&
                        group == kMaxGroup && chunk_bound <= kSwaLdsRows;
    if (swawin && FlintSwaWideVEnabled()) {
      FlintSplitKernelAF16SwaWideRows<<<grid, kSplitThreads, 0, stream>>>(
          q, kh, vh, partial, layer, d_pos, window, max_context, num_heads,
          num_kv_heads, head_dim, n_splits);
    } else if (swawin) {
      return Bad("flint rows attention f16 refused: no rows form");
    } else if (FlintAttnWideEnabled() && group == 8U) {
      FlintSplitKernelWideF16Rows<8U><<<grid, kSplitThreads, 0, stream>>>(
          q, kh, vh, partial, layer, d_pos, window, max_context, num_kv_heads,
          head_dim, n_splits);
    } else if (FlintAttnWideEnabled() && group == 4U) {
      FlintSplitKernelWideF16Rows<4U><<<grid, kSplitThreads, 0, stream>>>(
          q, kh, vh, partial, layer, d_pos, window, max_context, num_kv_heads,
          head_dim, n_splits);
    } else {
      return Bad("flint rows attention f16 refused: no rows form");
    }
  }
  const FlintLaunchStatus split =
      CheckLaunch("flint rows split f16 launch failed");
  if (!split.ok) {
    return split;
  }
  if (FlintCombinePfEnabled()) {
    FlintCombineKernelPfRows<<<dim3(num_heads, 1, rows), kCombineBlock, 0,
                               stream>>>(partial, out, sinks, num_heads,
                                         head_dim, n_splits);
  } else {
    FlintCombineKernelBRows<<<dim3(num_heads, 1, rows), kCombineBlock, 0,
                              stream>>>(partial, out, sinks, num_heads,
                                        head_dim, n_splits);
  }
  return CheckLaunch("flint rows combine launch failed");
}

FlintLaunchStatus LaunchFlintWriteKvI8DevPos(
    const float* k, const float* v, void* kv_i8, float* kv_scales,
    std::uint32_t layer, const std::uint32_t* d_pos,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t plane, std::size_t scale_plane,
    hipStream_t stream, std::uint32_t ring_rows) {
  if (k == nullptr || v == nullptr || kv_i8 == nullptr ||
      kv_scales == nullptr || d_pos == nullptr || num_kv_heads == 0 ||
      head_dim != kCombineBlock || max_context == 0 || plane == 0 ||
      scale_plane == 0) {
    return Bad("flint kv8 write (device pos) refused by host audit");
  }
  FlintWriteKvI8DevPosKernel<<<num_kv_heads, kCombineBlock, 0, stream>>>(
      k, v, static_cast<std::int8_t*>(kv_i8), kv_scales, layer, d_pos,
      max_context, num_kv_heads, head_dim, plane, scale_plane, ring_rows);
  return CheckLaunch("flint kv8 write (device pos) launch failed");
}

FlintLaunchStatus LaunchFlintWriteKvI8(
    const float* k, const float* v, void* kv_i8, float* kv_scales,
    std::uint32_t layer, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t plane,
    std::size_t scale_plane, hipStream_t stream, std::uint32_t ring_rows) {
  if (k == nullptr || v == nullptr || kv_i8 == nullptr ||
      kv_scales == nullptr || num_kv_heads == 0 ||
      head_dim != kCombineBlock || max_context == 0 || plane == 0 ||
      scale_plane == 0 || pos >= max_context) {
    return Bad("flint kv8 write refused by host audit");
  }
  FlintWriteKvI8Kernel<<<num_kv_heads, kCombineBlock, 0, stream>>>(
      k, v, static_cast<std::int8_t*>(kv_i8), kv_scales, layer, pos,
      max_context, num_kv_heads, head_dim, plane, scale_plane, ring_rows);
  return CheckLaunch("flint kv8 write launch failed");
}

FlintLaunchStatus LaunchFlintKv8QuantRange(
    const float* src, void* dst_i8, float* dst_scales, std::uint32_t layers,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::uint32_t row_begin, std::uint32_t valid_rows,
    hipStream_t stream, std::uint32_t layer_base, std::uint32_t plane_layers,
    std::uint32_t ring_rows, std::size_t plane_stride,
    std::size_t scale_stride, std::uint32_t mirror_from) {
  if (valid_rows == 0 || row_begin >= valid_rows) {
    return {true, nullptr};
  }
  if (src == nullptr || dst_i8 == nullptr || dst_scales == nullptr ||
      layers == 0 || max_context == 0 || num_kv_heads == 0 ||
      head_dim != kCombineBlock || row_begin > valid_rows ||
      valid_rows > max_context) {
    return Bad("flint kv8 quant range refused by host audit");
  }
  if (plane_layers != 0 &&
      static_cast<std::uint64_t>(layer_base) + layers > plane_layers) {
    return Bad("flint kv8 quant range layer range outside the plane");
  }
  const std::size_t plane =
      plane_stride != 0U
          ? plane_stride
          : static_cast<std::size_t>(plane_layers != 0U ? plane_layers
                                                        : layers) *
                max_context * num_kv_heads * head_dim;
  const std::size_t scale_plane =
      scale_stride != 0U
          ? scale_stride
          : static_cast<std::size_t>(plane_layers != 0U ? plane_layers
                                                        : layers) *
                max_context * num_kv_heads;
  if (plane == 0 || scale_plane == 0) {
    return Bad("flint kv8 quant range index out of range");
  }
  const std::uint32_t blocks = 2U * layers * num_kv_heads;
  FlintKv8QuantRangeKernel<<<blocks, kCombineBlock, 0, stream>>>(
      src, static_cast<std::int8_t*>(dst_i8), dst_scales, layers, max_context,
      num_kv_heads, head_dim, row_begin, valid_rows, layer_base, plane,
      scale_plane, ring_rows, mirror_from);
  return CheckLaunch("flint kv8 quant range launch failed");
}

FlintLaunchStatus LaunchFlintKv8QuantLocal(
    const float* k, const float* v, void* dst_i8, float* dst_scales,
    std::uint32_t layer, std::uint32_t layer_rows, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t row_begin, std::uint32_t valid_rows, std::size_t plane,
    std::size_t scale_plane, hipStream_t stream) {
  if (valid_rows == 0 || row_begin >= valid_rows) {
    return {true, nullptr};
  }
  if (k == nullptr || v == nullptr || dst_i8 == nullptr ||
      dst_scales == nullptr || max_context == 0 || layer_rows == 0 ||
      num_kv_heads == 0 || head_dim != kCombineBlock ||
      row_begin > valid_rows || valid_rows > layer_rows ||
      layer_rows > max_context || plane == 0 || scale_plane == 0 ||
      static_cast<std::uint64_t>(layer) >=
          static_cast<std::uint64_t>(scale_plane) /
              (static_cast<std::uint64_t>(max_context) * num_kv_heads) ) {
    return Bad("flint kv8 quant local refused by host audit");
  }
  const std::uint32_t blocks = 2U * num_kv_heads;
  FlintKv8QuantLocalKernel<<<blocks, kCombineBlock, 0, stream>>>(
      k, v, static_cast<std::int8_t*>(dst_i8), dst_scales, layer, layer_rows,
      row_begin, valid_rows, max_context, num_kv_heads, head_dim, plane,
      scale_plane);
  return CheckLaunch("flint kv8 quant local launch failed");
}

FlintLaunchStatus LaunchFlintDecodeAttentionI8(
    const float* q, const void* k_i8, const float* k_scales, const void* v_i8,
    const float* v_scales, float* out, std::uint32_t layer,
    const std::uint32_t* d_pos, std::uint32_t window,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t n_splits,
    float* partial, const float* sinks, hipStream_t stream) {
  if (q == nullptr || k_i8 == nullptr || k_scales == nullptr ||
      v_i8 == nullptr || v_scales == nullptr || out == nullptr ||
      d_pos == nullptr || partial == nullptr) {
    return Bad("flint decode attention i8 refused: null pointer");
  }
  if (head_dim != kFixedHeadDim) {
    return Bad("flint decode attention i8 refused: head_dim");
  }
  if (num_kv_heads == 0 || num_heads == 0 ||
      (num_heads % num_kv_heads) != 0) {
    return Bad("flint decode attention i8 refused: heads");
  }
  const std::uint32_t group = num_heads / num_kv_heads;
  if (group != 16U && group > kMaxGroup) {
    return Bad("flint decode attention i8 refused: group");
  }
  if (n_splits == 0 || n_splits > kMaxSplits) {
    return Bad("flint decode attention i8 refused: n_splits");
  }
  if (max_context == 0) {
    return Bad("flint decode attention i8 refused: max_ctx");
  }
  const dim3 grid(num_kv_heads, n_splits);
  if (group == 16U) {
    FlintSplitKernelAI8<16U><<<grid, kSplitThreads, 0, stream>>>(
        q, static_cast<const std::int8_t*>(k_i8), k_scales,
        static_cast<const std::int8_t*>(v_i8), v_scales, partial, layer, d_pos,
        window, max_context, num_heads, num_kv_heads, head_dim, n_splits);
  } else {
    FlintSplitKernelAI8<8U><<<grid, kSplitThreads, 0, stream>>>(
        q, static_cast<const std::int8_t*>(k_i8), k_scales,
        static_cast<const std::int8_t*>(v_i8), v_scales, partial, layer, d_pos,
        window, max_context, num_heads, num_kv_heads, head_dim, n_splits);
  }
  const FlintLaunchStatus split = CheckLaunch("flint split i8 launch failed");
  if (!split.ok) {
    return split;
  }
  FlintCombineKernelB<<<num_heads, kCombineBlock, 0, stream>>>(
      partial, out, sinks, num_heads, head_dim, n_splits);
  return CheckLaunch("flint combine launch failed");
}

// ---------------------------------------------------------------------------
// Prompt-pass attention (SUPERROC_FLINT_PF_ATTN=1 full layers,
// SUPERROC_FLINT_PF_SWA=1 window layers; both need SUPERROC_ATTN_FASTEDGE=1):
// the same arithmetic as the shared WMMA prefill kernel's instantiations for
// this model (WmmaCausalAttention, 32 query rows per block, 16-key tiles,
// head_dim 128, skip_tail = true, i.e. the straddling-tile recompute off, and
// win_interior = false), per output element and in the same order, so the
// output bytes are identical. If the shared kernel's fast-edge path ever does
// more than skip that recompute, this kernel must follow. Only the schedule
// changes:
//  - one wave owns 16 query rows of one head and the whole head dim. Its S
//    tile is the same two WMMA chains (dims 0..63 and 64..127, each from
//    zero) whose results are scaled by sqrt(2) separately and then added; its
//    softmax reproduces the shared kernel's four lanes per row (each sums its
//    four keys in key order from 0.0F, then (seg0 + seg1) + (seg2 + seg3))
//    with shuffles inside the wave; P is rounded to half, the accumulator is
//    scaled by the prior factor and then the PV WMMA runs per 16-dim tile.
//  - a block is 32 query rows x 4 heads of one KV head (8 waves); K and V^T
//    for 32 keys are staged into LDS once per two 16-key tiles (two barriers
//    per 32 keys instead of six to eight), each staged byte feeds four heads,
//    and the keys are read straight from the position-major F16 cache (no
//    repack).
//  - the key sweep of every block ends where the shared kernel's 32-row
//    block ends it (min(context end, first row position + 32)).
namespace {

using PfV16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using PfV8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

constexpr std::uint32_t kPfHq = 32U;
constexpr std::uint32_t kPfHkv = 4U;
constexpr std::uint32_t kPfHd = 128U;
constexpr std::uint32_t kPfRows =
    32U;  // query rows per block (as the shared kernel)
constexpr std::uint32_t kPfHeads = 4U;  // query heads per block
constexpr std::uint32_t kPfKeys = 32U;  // keys per LDS stage
constexpr std::uint32_t kPfKStride = kPfHd + 8U;
constexpr std::uint32_t kPfVtStride = kPfKeys + 8U;
constexpr std::uint32_t kPfPStride = 24U;
constexpr std::uint32_t kPfWaves = 8U;  // 2 row blocks x 4 heads
constexpr std::uint32_t kPfThreads = kPfWaves * 32U;
constexpr float kPfQScale = 0.0625F;
constexpr float kPfScoreScale = 1.4142135623730951F;

__device__ __forceinline__ PfV8f PfWmma(PfV16h a, PfV16h b, PfV8f c) {
  return SR_WMMA_F16(a, b, c);
}

__device__ __forceinline__ PfV16h PfLoadFrag(const __half* p) {
  union {
    PfV16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// kWin: a sliding-window layer (window > 0): the sweep starts at the first
// row's window begin aligned down to a 16-key tile and every row masks keys
// before its own window begin, as the shared kernel's windowed
// instantiation does (interior-tile shortcut off, edge recompute off).
// `Out`: float, or __half for the same values rounded once more.
template<bool kWin, typename Out>
__launch_bounds__(kPfThreads, 2) __global__
    void FlintFullAttnPrefillKernel(const float* __restrict__ q,
                                    const __half* __restrict__ k_layer,
                                    const __half* __restrict__ v_layer,
                                    Out* __restrict__ out,
                                    std::uint32_t start_pos,
                                    std::uint32_t batch, std::uint32_t window,
                                    const float* __restrict__ sinks) {
  constexpr std::uint32_t kAttnWidth = kPfHq * kPfHd;
  constexpr std::uint32_t kKvWidth = kPfHkv * kPfHd;
  __shared__ __align__(16) __half k_lds[kPfKeys * kPfKStride];
  __shared__ __align__(16) __half vt_lds[kPfHd * kPfVtStride];
  // Per wave: the S tile (16 x 16 floats) and, after the row phase has read
  // it, the P tile (16 rows x kPfPStride halves) in the same bytes.
  __shared__ __align__(16) float sp_lds[kPfWaves][16 * 16];
  __shared__ float sc_lds[kPfWaves][16];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t query_start = blockIdx.x * kPfRows;
  const std::uint32_t kv_head = blockIdx.y / 2U;
  const std::uint32_t head =
      kv_head * (kPfHq / kPfHkv) + (blockIdx.y % 2U) * kPfHeads + (wave % 4U);
  const std::uint32_t row_off = (wave / 4U) * 16U;
  static_assert(16U * kPfPStride * sizeof(__half) <= 16U * 16U * sizeof(float),
                "the P tile fits in the S tile's bytes");
  __half* pw = reinterpret_cast<__half*>(sp_lds[wave]);

  PfV16h q_frag[8];
  {
    const std::uint32_t local_query = query_start + row_off + sub;
    const bool live = local_query < batch;
    const float* q_row = q +
                         static_cast<std::size_t>(local_query) * kAttnWidth +
                         static_cast<std::size_t>(head) * kPfHd;
#pragma unroll
    for (std::uint32_t ks = 0; ks < 8U; ++ks) {
      const auto* qp = reinterpret_cast<const float4*>(q_row + ks * 16U);
#pragma unroll
      for (std::uint32_t v = 0; v < 4U; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4U) + 0U] = static_cast<_Float16>(f.x * kPfQScale);
        q_frag[ks][(v * 4U) + 1U] = static_cast<_Float16>(f.y * kPfQScale);
        q_frag[ks][(v * 4U) + 2U] = static_cast<_Float16>(f.z * kPfQScale);
        q_frag[ks][(v * 4U) + 3U] = static_cast<_Float16>(f.w * kPfQScale);
      }
      __builtin_amdgcn_sched_barrier(0);  // one 16-dim slice of q in flight
    }
  }

  PfV8f o_acc[8] = {};
  // Softmax state lives in row layout: lane l owns row l / 2 of the wave's
  // 16 rows and keys (l % 2) * 8 .. + 7 of each 16-key tile (the shared
  // kernel's four 4-key segments, two per lane).
  const std::uint32_t srow = lane / 2U;
  const std::uint32_t spart = lane % 2U;
  const std::uint32_t s_local = query_start + row_off + srow;
  const bool s_live = s_local < batch;
  const std::uint32_t s_abs = start_pos + s_local;
  float run_max = -INFINITY;
  float run_sum = 0.0F;
  float* sw = sp_lds[wave];
  float* scw = sc_lds[wave];
  const std::uint32_t context_end = start_pos + batch;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kPfRows);
  std::uint32_t loop_begin = 0U;
  std::uint32_t s_begin = 0U;  // this lane's row's window begin
  if constexpr (kWin) {
    const std::uint32_t rows_begin = start_pos + query_start;
    loop_begin = (rows_begin + 1U <= window) ? 0U : rows_begin + 1U - window;
    loop_begin &= ~15U;
    s_begin = (s_abs + 1U <= window) ? 0U : s_abs + 1U - window;
  } else {
    (void)window;
  }

  for (std::uint32_t kb0 = loop_begin; kb0 < max_visible; kb0 += kPfKeys) {
    __syncthreads();
    // K: 32 keys x 16 chunks of 8 dims, two 16-byte loads per thread.
#pragma unroll
    for (std::uint32_t n = 0; n < 2U; ++n) {
      const std::uint32_t idx = tid + n * kPfThreads;
      const std::uint32_t key = idx / 16U;
      const std::uint32_t d8 = (idx % 16U) * 8U;
      const std::uint32_t kp = kb0 + key;
      uint4 val = make_uint4(0U, 0U, 0U, 0U);
      if (kp < context_end) {
        val = *reinterpret_cast<const uint4*>(
            k_layer + static_cast<std::size_t>(kp) * kKvWidth +
            static_cast<std::size_t>(kv_head) * kPfHd + d8);
      }
      *reinterpret_cast<uint4*>(&k_lds[key * kPfKStride + d8]) = val;
      __builtin_amdgcn_sched_barrier(0);
    }
    // V^T: key = thread % 32, each thread a 16-dim slice (8 slices).
    {
      const std::uint32_t key = tid % kPfKeys;
      const std::uint32_t dslice = (tid / kPfKeys) * 16U;
      const std::uint32_t kp = kb0 + key;
      uint4 v0 = make_uint4(0U, 0U, 0U, 0U);
      uint4 v1 = make_uint4(0U, 0U, 0U, 0U);
      if (kp < context_end) {
        const __half* src = v_layer + static_cast<std::size_t>(kp) * kKvWidth +
                            static_cast<std::size_t>(kv_head) * kPfHd + dslice;
        v0 = *reinterpret_cast<const uint4*>(src);
        v1 = *reinterpret_cast<const uint4*>(src + 8);
      }
      const __half* h0 = reinterpret_cast<const __half*>(&v0);
      const __half* h1 = reinterpret_cast<const __half*>(&v1);
#pragma unroll
      for (std::uint32_t j = 0; j < 8U; ++j) {
        vt_lds[(dslice + j) * kPfVtStride + key] = h0[j];
        vt_lds[(dslice + 8U + j) * kPfVtStride + key] = h1[j];
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t st = 0; st < kPfKeys / 16U; ++st) {
      const std::uint32_t key_start = kb0 + st * 16U;
      if (key_start >= max_visible) {
        break;  // uniform over the block
      }
      // The two half-dimension chains, each in its own k-step order; their
      // steps interleave so only two K fragments are live at a time.
      PfV8f s0 = {};
      PfV8f s1 = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < 4U; ++ks) {
        const PfV16h k_lo =
            PfLoadFrag(&k_lds[(st * 16U + sub) * kPfKStride + ks * 16U]);
        s0 = PfWmma(q_frag[ks], k_lo, s0);
        __builtin_amdgcn_sched_barrier(0);
        const PfV16h k_hi =
            PfLoadFrag(&k_lds[(st * 16U + sub) * kPfKStride + (ks + 4U) * 16U]);
        s1 = PfWmma(q_frag[ks + 4U], k_hi, s1);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i) {
        // Each half is scaled on its own and rounded (the shared kernel
        // stores each to LDS), then the halves add: no fused multiply-add.
        float s_sum;
        {
#pragma clang fp contract(off)
          const float lo = s0[i] * kPfScoreScale;
          const float hi = s1[i] * kPfScoreScale;
          s_sum = lo + hi;
        }
        sw[(2U * i + half_id) * 16U + sub] = s_sum;
      }
      __builtin_amdgcn_wave_barrier();
      // Row phase: the shared kernel's softmax for one row, two lanes per
      // row, each with two of its four 4-key segments.
      float vals[8];
      {
        const float4 a =
            *reinterpret_cast<const float4*>(&sw[srow * 16U + spart * 8U]);
        const float4 b =
            *reinterpret_cast<const float4*>(&sw[srow * 16U + spart * 8U + 4U]);
        vals[0] = a.x;
        vals[1] = a.y;
        vals[2] = a.z;
        vals[3] = a.w;
        vals[4] = b.x;
        vals[5] = b.y;
        vals[6] = b.z;
        vals[7] = b.w;
      }
      float part_max = -INFINITY;
#pragma unroll
      for (std::uint32_t m = 0; m < 8U; ++m) {
        const std::uint32_t key_position = key_start + spart * 8U + m;
        bool valid =
            s_live && key_position <= s_abs && key_position < context_end;
        if constexpr (kWin) {
          valid = valid && key_position >= s_begin;
        }
        vals[m] = valid ? vals[m] : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
      part_max = fmaxf(part_max, __shfl_xor(part_max, 1, 32));
      const float prev_max = run_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float seg_a = 0.0F;
      float seg_b = 0.0F;
      union {
        uint4 u;
        __half h[8];
      } pk;
#pragma unroll
      for (std::uint32_t m = 0; m < 8U; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        if (m < 4U) {
          seg_a += w;
        } else {
          seg_b += w;
        }
        pk.h[m] = static_cast<__half>(w);
      }
      // (seg0 + seg1) on part 0 and (seg2 + seg3) on part 1, then their sum.
      float part_sum = seg_a + seg_b;
      part_sum += __shfl_xor(part_sum, 1, 32);
      run_max = next_max;
      run_sum = (run_sum * prior_scale) + part_sum;
      *reinterpret_cast<uint4*>(&pw[srow * kPfPStride + spart * 8U]) = pk.u;
      if (spart == 0U) {
        scw[srow] = prior_scale;
      }
      __builtin_amdgcn_wave_barrier();
      // Every accumulator row times its prior factor (one factor live at a
      // time), then the PV WMMA per 16-dim tile.
#pragma unroll
      for (std::uint32_t i = 0; i < 8U; ++i) {
        const float sc = scw[2U * i + half_id];
#pragma unroll
        for (std::uint32_t t = 0; t < 8U; ++t) {
          o_acc[t][i] *= sc;
        }
      }
      const PfV16h p_frag = PfLoadFrag(&pw[sub * kPfPStride]);
#pragma unroll
      for (std::uint32_t t = 0; t < 8U; ++t) {
        const PfV16h v_frag =
            PfLoadFrag(&vt_lds[(t * 16U + sub) * kPfVtStride + st * 16U]);
        o_acc[t] = PfWmma(p_frag, v_frag, o_acc[t]);
        __builtin_amdgcn_sched_barrier(0);  // one V fragment in flight
      }
      __builtin_amdgcn_wave_barrier();
    }
  }

  // Each row's final max and sum back to the accumulator layout.
  if (spart == 0U) {
    sw[srow] = run_max;
    sw[16U + srow] = run_sum;
  }
  __builtin_amdgcn_wave_barrier();
#pragma unroll
  for (std::uint32_t i = 0; i < 8U; ++i) {
    const std::uint32_t row = 2U * i + half_id;
    const std::uint32_t local_query = query_start + row_off + row;
    if (local_query >= batch) {
      continue;
    }
    const float rmax = sw[row];
    const float rsum = sw[16U + row];
    const float denominator = rsum + ((sinks != nullptr && isfinite(rmax))
                                          ? __expf(sinks[head] - rmax)
                                          : 0.0F);
#pragma unroll
    for (std::uint32_t t = 0; t < 8U; ++t) {
      const std::size_t offset =
          static_cast<std::size_t>(local_query) * kAttnWidth +
          static_cast<std::size_t>(head) * kPfHd + t * 16U + sub;
      const float value =
          (denominator > 0.0F) ? (o_acc[t][i] / denominator) : 0.0F;
      if constexpr (std::is_same_v<Out, float>) {
        out[offset] = value;
      } else {
        out[offset] = __float2half_rn(value);
      }
    }
  }
}

}  // namespace

FlintLaunchStatus LaunchFlintFullAttnPrefill(
    const float* q, const void* k_f16, const void* v_f16, void* out,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t batch,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t window,
    const float* sinks, hipStream_t stream, bool half_out) {
  if (q == nullptr || k_f16 == nullptr || v_f16 == nullptr || out == nullptr) {
    return Bad("flint prefill attention refused: null pointer");
  }
  if (num_heads != kPfHq || num_kv_heads != kPfHkv || head_dim != kPfHd) {
    return Bad("flint prefill attention refused: head geometry");
  }
  if (batch < 256U || max_context == 0U ||
      static_cast<std::size_t>(start_pos) + batch > max_context) {
    return Bad("flint prefill attention refused: shape");
  }
  const std::size_t layer_offset =
      static_cast<std::size_t>(layer) * max_context * num_kv_heads * head_dim;
  const auto* kh = static_cast<const __half*>(k_f16) + layer_offset;
  const auto* vh = static_cast<const __half*>(v_f16) + layer_offset;
  if (window == 0U && PromptRowsAttentionEnabled()) {
    // The same bits from larger blocks, which read each key and value once
    // for twice as many rows.
    return LaunchPromptRowsCacheAttention(q, kh, vh, out, sinks, start_pos,
                                          batch, stream, half_out)
               ? Ok()
               : Bad("flint prefill attention launch failed");
  }
  const dim3 grid((batch + kPfRows - 1U) / kPfRows,
                  kPfHkv * ((kPfHq / kPfHkv) / kPfHeads));
  const auto launch = [&]<typename Out>(Out* dst) {
    if (window != 0U) {
      FlintFullAttnPrefillKernel<true, Out><<<grid, kPfThreads, 0, stream>>>(
          q, kh, vh, dst, start_pos, batch, window, sinks);
    } else {
      FlintFullAttnPrefillKernel<false, Out><<<grid, kPfThreads, 0, stream>>>(
          q, kh, vh, dst, start_pos, batch, 0U, sinks);
    }
  };
  if (half_out) {
    launch(static_cast<__half*>(out));
  } else {
    launch(static_cast<float*>(out));
  }
  return CheckLaunch("flint prefill attention launch failed");
}

namespace {

constexpr std::uint32_t kQkDim = 128U;
constexpr std::uint32_t kQkWaves = 18U;  // two blocks per row of 32 + 4 heads
constexpr std::uint32_t kQkThreads = kQkWaves * 32U;

// Rounds before it narrows: the compiler would fold a multiply-add into the
// conversion and round once.
__device__ __forceinline__ __half QkHalf(float value) {
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}

// blockIdx.y is the prompt row, one wave a query or key head of it. A lane
// holds four neighbouring values; the other half of each rotated pair is in the
// lane 16 further on. The block computes the 64 angles of its row once.
template<bool kRope>
__global__ void FlintPromptQkKvKernel(
    float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, float* __restrict__ kv_f32,
    __half* __restrict__ kv_f16, std::size_t plane, std::uint32_t layer,
    std::uint32_t start_pos, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, float rope_theta,
    float eps, std::uint32_t start_slot, std::uint32_t ring_rows,
    std::uint32_t mirror_from) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = blockIdx.x * kQkWaves + (tid >> 5U);
  const std::size_t row = blockIdx.y;
  const std::uint32_t pos = start_pos + blockIdx.y;
  const std::uint32_t slot =
      ring_rows != 0U ? start_slot + blockIdx.y : pos;
  __shared__ __align__(16) float turn[2][kQkDim / 2U];
  if constexpr (kRope) {
    if (tid < kQkDim / 2U) {
      const std::size_t i = tid;
      const float freq =
          1.0F / powf(rope_theta,
                      static_cast<float>(2 * i) / static_cast<float>(kQkDim));
      const float angle =
          models::qwen::vision::RopePosition(nullptr, pos, tid) * freq;
      turn[0][tid] = cosf(angle);
      turn[1][tid] = sinf(angle);
    }
  }
  const bool is_q = warp < num_heads;
  const bool is_k = !is_q && warp < num_heads + num_kv_heads;
  const std::uint32_t head = is_q ? warp : warp - num_heads;
  float r[4] = {};
  if (is_q || is_k) {
    const std::size_t at =
        (row * (is_q ? num_heads : num_kv_heads) + head) * kQkDim + lane * 4U;
    const float4 x = *reinterpret_cast<const float4*>((is_q ? q : k) + at);
    float sum_sq = __fmaf_rn(x.x, x.x, 0.0F);
    sum_sq = __fmaf_rn(x.y, x.y, sum_sq);
    sum_sq = __fmaf_rn(x.z, x.z, sum_sq);
    sum_sq = __fmaf_rn(x.w, x.w, sum_sq);
#pragma unroll
    for (unsigned offset = 16; offset > 0; offset >>= 1) {
      sum_sq += __shfl_xor(sum_sq, offset);
    }
    const float inv_rms = rsqrtf(sum_sq * (1.0F / 128.0F) + eps);
    // Scalar loads: a norm weight in the file has no 16-byte alignment.
    const float* w = (is_q ? q_norm : k_norm) + lane * 4U;
    r[0] = (x.x * inv_rms) * w[0];
    r[1] = (x.y * inv_rms) * w[1];
    r[2] = (x.z * inv_rms) * w[2];
    r[3] = (x.w * inv_rms) * w[3];
  }
  if constexpr (kRope) {
    __syncthreads();
  }
  if (!is_q && !is_k) {
    return;
  }
  if constexpr (kRope) {
    const float4 c =
        *reinterpret_cast<const float4*>(&turn[0][(lane & 15U) * 4U]);
    const float4 s =
        *reinterpret_cast<const float4*>(&turn[1][(lane & 15U) * 4U]);
    const float cos_val[4] = {c.x, c.y, c.z, c.w};
    const float sin_val[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float mine = r[j];
      const float other = __shfl_xor(mine, 16);
      if (lane < 16U) {
        r[j] = (mine * cos_val[j]) - (other * sin_val[j]);
      } else {
        r[j] = (other * sin_val[j]) + (mine * cos_val[j]);
      }
    }
  }
  if (is_q) {
    *reinterpret_cast<float4*>(q + (row * num_heads + head) * kQkDim +
                               lane * 4U) = make_float4(r[0], r[1], r[2], r[3]);
    return;
  }
  const float4 value = *reinterpret_cast<const float4*>(
      v + (row * num_kv_heads + head) * kQkDim + lane * 4U);
  const std::size_t layer_rows =
      static_cast<std::size_t>(layer) * num_kv_heads * max_context;
  const std::size_t f32 =
      (layer_rows + static_cast<std::size_t>(head) * max_context + slot) *
          kQkDim +
      lane * 4U;
  *reinterpret_cast<float4*>(kv_f32 + f32) =
      make_float4(r[0], r[1], r[2], r[3]);
  *reinterpret_cast<float4*>(kv_f32 + plane + f32) = value;
  if (kv_f16 != nullptr) {
    const std::size_t f16 =
        (layer_rows + static_cast<std::size_t>(slot) * num_kv_heads + head) *
            kQkDim +
        lane * 4U;
    const __half key[4] = {QkHalf(r[0]), QkHalf(r[1]), QkHalf(r[2]),
                           QkHalf(r[3])};
    const __half val[4] = {QkHalf(value.x), QkHalf(value.y), QkHalf(value.z),
                           QkHalf(value.w)};
    *reinterpret_cast<uint2*>(kv_f16 + f16) = __builtin_bit_cast(uint2, key);
    *reinterpret_cast<uint2*>(kv_f16 + plane + f16) =
        __builtin_bit_cast(uint2, val);
  }
  // Prompt passes mirror only rows at or past mirror_from (their last
  // window + 64): older rows' mirrors no later pass reads. Everywhere else
  // mirror_from is 0, so every row mirrors as before.
  if (ring_rows != 0U && slot < 2U * ring_rows && slot >= mirror_from) {
    const std::uint32_t mirror = FlintMirrorSlot(slot, ring_rows);
    const std::size_t mf32 =
        (layer_rows + static_cast<std::size_t>(head) * max_context + mirror) *
            kQkDim +
        lane * 4U;
    *reinterpret_cast<float4*>(kv_f32 + mf32) =
        make_float4(r[0], r[1], r[2], r[3]);
    *reinterpret_cast<float4*>(kv_f32 + plane + mf32) = value;
    if (kv_f16 != nullptr) {
      const std::size_t mf16 =
          (layer_rows + static_cast<std::size_t>(mirror) * num_kv_heads +
           head) *
              kQkDim +
          lane * 4U;
      const __half key[4] = {QkHalf(r[0]), QkHalf(r[1]), QkHalf(r[2]),
                             QkHalf(r[3])};
      const __half val[4] = {QkHalf(value.x), QkHalf(value.y),
                             QkHalf(value.z), QkHalf(value.w)};
      *reinterpret_cast<uint2*>(kv_f16 + mf16) = __builtin_bit_cast(uint2, key);
      *reinterpret_cast<uint2*>(kv_f16 + plane + mf16) =
          __builtin_bit_cast(uint2, val);
    }
  }
}

}  // namespace

FlintLaunchStatus LaunchFlintPromptQkKv(
    float* q, const float* k, const float* v, const float* q_norm,
    const float* k_norm, float* kv_f32, void* kv_f16, std::size_t plane,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t batch,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, bool rope,
    float rope_theta, float eps, hipStream_t stream, std::uint32_t start_slot,
    std::uint32_t ring_rows, std::uint32_t mirror_from) {
  if (q == nullptr || k == nullptr || v == nullptr || q_norm == nullptr ||
      k_norm == nullptr || kv_f32 == nullptr) {
    return Bad("flint prompt q/k pass refused: null pointer");
  }
  const std::uint32_t store_start = ring_rows != 0U ? start_slot : start_pos;
  if (head_dim != kQkDim || num_heads == 0U || num_kv_heads == 0U ||
      batch == 0U || batch > 65535U || !(rope_theta > 0.0F) ||
      // With a ring only the slots must fit; the position only turns q and k.
      static_cast<std::size_t>(store_start) + batch > max_context ||
      (static_cast<std::size_t>(layer) + 1U) * num_kv_heads * max_context *
              head_dim >
          plane) {
    return Bad("flint prompt q/k pass refused: shape");
  }
  const dim3 grid((num_heads + num_kv_heads + kQkWaves - 1U) / kQkWaves, batch);
  const auto launch = [&]<bool kRope>() {
    FlintPromptQkKvKernel<kRope><<<grid, kQkThreads, 0, stream>>>(
        q, k, v, q_norm, k_norm, kv_f32, static_cast<__half*>(kv_f16), plane,
        layer, start_pos, max_context, num_heads, num_kv_heads, rope_theta,
        eps, start_slot, ring_rows, mirror_from);
  };
  if (rope) {
    launch.template operator()<true>();
  } else {
    launch.template operator()<false>();
  }
  return CheckLaunch("flint prompt q/k launch failed");
}

namespace {

// MiniCPM5 elementwise helpers (256-thread blocks, grid covers n).

__global__ void FlintSigmoidMulKernel(float* __restrict__ x,
                                      const float* __restrict__ g,
                                      std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float gv = g[i];
  x[i] *= 1.0F / (1.0F + expf(-gv));
}

__global__ void FlintScaleKernel(float* __restrict__ x, float s,
                                 std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  x[i] *= s;
}

}  // namespace

FlintLaunchStatus LaunchSigmoidMulInPlace(float* x, const float* g,
                                          std::size_t n, hipStream_t stream) {
  if (x == nullptr || g == nullptr || n == 0) {
    return Bad("flint sigmoid-mul refused by host audit");
  }
  constexpr std::uint32_t kBlock = 256U;
  const std::uint32_t grid =
      static_cast<std::uint32_t>((n + kBlock - 1U) / kBlock);
  FlintSigmoidMulKernel<<<grid, kBlock, 0, stream>>>(x, g, n);
  return CheckLaunch("flint sigmoid-mul launch failed");
}

FlintLaunchStatus LaunchScaleInPlace(float* x, float s, std::size_t n,
                                     hipStream_t stream) {
  if (x == nullptr || n == 0) {
    return Bad("flint scale refused by host audit");
  }
  constexpr std::uint32_t kBlock = 256U;
  const std::uint32_t grid =
      static_cast<std::uint32_t>((n + kBlock - 1U) / kBlock);
  FlintScaleKernel<<<grid, kBlock, 0, stream>>>(x, s, n);
  return CheckLaunch("flint scale launch failed");
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
