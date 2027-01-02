#include <cmath>
#include <cstdint>

#include "src/models/hy4_flash/kernels/rocm/kpool.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

namespace superroc::models::hy4_flash::rocm {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr float kRmsEps = 1e-5f;

__device__ __forceinline__ float WaveSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

__device__ __forceinline__ float BlockSum(float v, float* shared) {
  v = WaveSum(v);
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  const int waves = static_cast<int>(blockDim.x / warpSize);
  for (int w = 0; w < waves; ++w) {
    total += shared[w];
  }
  return total;
}

__device__ __forceinline__ float RopePos(const std::int32_t* pos, int pair) {
  if (pair >= 1 && pair <= 28 && (pair % 3) == 1) {
    return static_cast<float>(pos[1]);
  }
  if (pair >= 2 && pair <= 29 && (pair % 3) == 2) {
    return static_cast<float>(pos[2]);
  }
  return static_cast<float>(pos[0]);
}

__device__ __forceinline__ void RotatePair(float x0, float x1, float pos,
                                           float theta, int pair, float* y0,
                                           float* y1) {
  const float freq = powf(
      theta, -2.0f * static_cast<float>(pair) / static_cast<float>(kMlaRope));
  const float angle = pos * freq;
  float s = 0.0f;
  float c = 0.0f;
  sincosf(angle, &s, &c);
  *y0 = x0 * c - x1 * s;
  *y1 = x1 * c + x0 * s;
}

__device__ __forceinline__ std::uint32_t ScoreKey(float s) {
  const std::uint32_t u = __float_as_uint(s);
  return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

__global__ void KpoolTokenKeysKernel(const float* __restrict__ wk,
                                     const float* __restrict__ norm,
                                     float* __restrict__ keys) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const float* src = wk + static_cast<std::size_t>(t) * kKpoolDim;
  float ss = 0.0f;
  float v = 0.0f;
  if (threadIdx.x < kKpoolDim) {
    v = src[threadIdx.x];
    ss = v * v;
  }
  ss = BlockSum(ss, shared);
  if (threadIdx.x < kKpoolDim) {
    const float inv = rsqrtf(ss / static_cast<float>(kKpoolDim) + kRmsEps);
    keys[static_cast<std::size_t>(t) * kKpoolDim + threadIdx.x] =
        v * inv * norm[threadIdx.x];
  }
}

__global__ void KpoolGroupsKernel(
    const float* __restrict__ keys, const float* __restrict__ value,
    const float* __restrict__ gate, const float* __restrict__ ape,
    const float* __restrict__ norm, const std::int32_t* __restrict__ pos,
    float theta, __half* __restrict__ groups, std::uint32_t first_group) {
  __shared__ float shared[32];
  __shared__ float kval[kKpoolGroup][kKpoolDim];
  __shared__ float pooled[kKpoolDim];
  const std::uint32_t g = first_group + blockIdx.x;
  const float* gkeys =
      keys + static_cast<std::size_t>(blockIdx.x) * kKpoolGroup * kKpoolDim;
  for (std::uint32_t i = threadIdx.x; i < kKpoolGroup * kKpoolDim;
       i += blockDim.x) {
    kval[i / kKpoolDim][i % kKpoolDim] = gkeys[i];
  }
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < kKpoolDim; i += blockDim.x) {
    float val[kKpoolGroup];
    float gat[kKpoolGroup];
    float mx = -INFINITY;
    for (std::uint32_t c = 0; c < kKpoolGroup; ++c) {
      float vs = 0.0f;
      float gs = 0.0f;
      const float* key = kval[c];
      for (std::uint32_t j = 0; j < kKpoolDim; ++j) {
        vs += value[i * kKpoolDim + j] * key[j];
        gs += gate[i * kKpoolDim + j] * key[j];
      }
      val[c] = vs;
      gat[c] = gs + ape[c * kKpoolDim + i];
      mx = fmaxf(mx, gat[c]);
    }
    float den = 0.0f;
    float acc = 0.0f;
    for (std::uint32_t c = 0; c < kKpoolGroup; ++c) {
      const float w = expf(gat[c] - mx);
      den += w;
      acc += w * val[c];
    }
    pooled[i] = den > 0.0f ? acc / den : 0.0f;
  }
  __syncthreads();
  float ss = 0.0f;
  if (threadIdx.x < kKpoolDim) {
    ss = pooled[threadIdx.x] * pooled[threadIdx.x];
  }
  ss = BlockSum(ss, shared);
  const float inv = rsqrtf(ss / static_cast<float>(kKpoolDim) + kRmsEps);
  __half* dst = groups + static_cast<std::size_t>(g) * kKpoolDim;
  const std::int32_t* gp = pos + static_cast<std::size_t>(blockIdx.x) * 3;
  if (threadIdx.x < kKpoolDim) {
    float y = pooled[threadIdx.x] * inv * norm[threadIdx.x];
    if (threadIdx.x < kKpoolDim - kMlaRope) {
      dst[threadIdx.x] = __float2half_rn(y);
    }
  }
  if (threadIdx.x < kMlaRope / 2) {
    const int pair = static_cast<int>(threadIdx.x);
    const std::uint32_t i0 = kKpoolDim - kMlaRope + 2 * pair;
    const float x0 = pooled[i0] * inv * norm[i0];
    const float x1 = pooled[i0 + 1] * inv * norm[i0 + 1];
    float y0 = 0.0f;
    float y1 = 0.0f;
    RotatePair(x0, x1, RopePos(gp, pair), theta, pair, &y0, &y1);
    dst[i0] = __float2half_rn(y0);
    dst[i0 + 1] = __float2half_rn(y1);
  }
}

__global__ void KpoolQueryRowsKernel(float* __restrict__ q,
                                     const std::int32_t* __restrict__ pos,
                                     float theta) {
  const std::uint32_t t = blockIdx.x;
  float* row = q + static_cast<std::size_t>(t) * kKpoolHeads * kKpoolDim;
  const std::int32_t* tp = pos + static_cast<std::size_t>(t) * 3;
  const std::uint32_t n = kKpoolHeads * (kMlaRope / 2);
  for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const std::uint32_t h = i / (kMlaRope / 2);
    const int pair = static_cast<int>(i % (kMlaRope / 2));
    float* head = row + h * kKpoolDim;
    const std::uint32_t i0 = kKpoolDim - kMlaRope + 2 * pair;
    float y0 = 0.0f;
    float y1 = 0.0f;
    RotatePair(head[i0], head[i0 + 1], RopePos(tp, pair), theta, pair, &y0,
               &y1);
    head[i0] = y0;
    head[i0 + 1] = y1;
  }
}

__global__ void KpoolScoreKernel(const float* __restrict__ q,
                                 const float* __restrict__ weight,
                                 const __half* __restrict__ groups,
                                 std::uint32_t start, float* __restrict__ work,
                                 std::uint32_t stride) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = start + t;
  const std::uint32_t n_groups = pos / kKpoolGroup;
  const float* qt = q + static_cast<std::size_t>(t) * kKpoolHeads * kKpoolDim;
  const float* wt = weight + static_cast<std::size_t>(t) * kKpoolHeads;
  float* row = work + static_cast<std::size_t>(t) * stride;
  const float scale = 1.0f / sqrtf(static_cast<float>(kKpoolHeads * kKpoolDim));
  for (std::uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
    const __half* key = groups + static_cast<std::size_t>(g) * kKpoolDim;
    float score = 0.0f;
    for (std::uint32_t h = 0; h < kKpoolHeads; ++h) {
      float dot = 0.0f;
      const float* qh = qt + h * kKpoolDim;
      for (std::uint32_t d = 0; d < kKpoolDim; ++d) {
        dot += qh[d] * __half2float(key[d]);
      }
      score += wt[h] * fmaxf(dot, 0.0f);
    }
    row[g] = score * scale;
  }
}

__global__ void KpoolSelectKernel(const float* __restrict__ work,
                                  std::uint32_t start, std::uint32_t stride,
                                  std::int32_t* __restrict__ index,
                                  std::int32_t* __restrict__ counts) {
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t chosen;
  __shared__ std::uint32_t take_ties;
  __shared__ std::uint32_t thresh;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = start + t;
  const std::uint32_t n_groups = pos / kKpoolGroup;
  const std::uint32_t own = n_groups;
  const float* row = work + static_cast<std::size_t>(t) * stride;
  std::int32_t* dst = index + static_cast<std::size_t>(t) * kMlaListWidth;

  std::uint32_t n_prior = n_groups;
  if (n_prior > kKpoolBest) {
    if (threadIdx.x < 256) {
      hist[threadIdx.x] = 0;
    }
    __syncthreads();
    for (std::uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
      atomicAdd(&hist[ScoreKey(row[g]) >> 24], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t above = 0;
      std::uint32_t bin = 0;
      for (int b = 255; b >= 0; --b) {
        if (above + hist[b] >= kKpoolBest) {
          bin = static_cast<std::uint32_t>(b);
          break;
        }
        above += hist[b];
      }
      chosen = bin;
      take_ties = kKpoolBest - above;
    }
    __syncthreads();
    const std::uint32_t bin8 = chosen;
    if (threadIdx.x < 256) {
      hist[threadIdx.x] = 0;
    }
    __syncthreads();
    for (std::uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
      const std::uint32_t key = ScoreKey(row[g]);
      if ((key >> 24) == bin8) {
        atomicAdd(&hist[(key >> 16) & 255u], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t above = 0;
      std::uint32_t bin = 0;
      for (int b = 255; b >= 0; --b) {
        if (above + hist[b] >= take_ties) {
          bin = static_cast<std::uint32_t>(b);
          break;
        }
        above += hist[b];
      }
      chosen = (bin8 << 8) | bin;
      take_ties = take_ties - above;
    }
    __syncthreads();
    const std::uint32_t bin16 = chosen;
    if (threadIdx.x < 256) {
      hist[threadIdx.x] = 0;
    }
    __syncthreads();
    for (std::uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
      const std::uint32_t key = ScoreKey(row[g]);
      if ((key >> 16) == bin16) {
        atomicAdd(&hist[(key >> 8) & 255u], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t above = 0;
      std::uint32_t bin = 0;
      for (int b = 255; b >= 0; --b) {
        if (above + hist[b] >= take_ties) {
          bin = static_cast<std::uint32_t>(b);
          break;
        }
        above += hist[b];
      }
      chosen = (bin16 << 8) | bin;
      take_ties = take_ties - above;
    }
    __syncthreads();
    const std::uint32_t bin24 = chosen;
    if (threadIdx.x < 256) {
      hist[threadIdx.x] = 0;
    }
    __syncthreads();
    for (std::uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
      const std::uint32_t key = ScoreKey(row[g]);
      if ((key >> 8) == bin24) {
        atomicAdd(&hist[key & 255u], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t above = 0;
      std::uint32_t bin = 0;
      for (int b = 255; b >= 0; --b) {
        if (above + hist[b] >= take_ties) {
          bin = static_cast<std::uint32_t>(b);
          break;
        }
        above += hist[b];
      }
      thresh = (bin24 << 8) | bin;
      take_ties = take_ties - above;
    }
    __syncthreads();

    // Compact: every group strictly above the threshold, then the needed
    // ties with the smaller group index.
    __shared__ std::uint32_t cursor;
    __shared__ std::int32_t picked[kKpoolBest];
    if (threadIdx.x == 0) {
      cursor = 0;
    }
    __syncthreads();
    for (std::uint32_t g = threadIdx.x; g < n_groups; g += blockDim.x) {
      if (ScoreKey(row[g]) > thresh) {
        const std::uint32_t slot = atomicAdd(&cursor, 1u);
        if (slot < kKpoolBest) {
          picked[slot] = static_cast<std::int32_t>(g);
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      std::uint32_t slot = cursor;
      std::uint32_t left = take_ties;
      for (std::uint32_t g = 0; g < n_groups && left > 0 && slot < kKpoolBest;
           ++g) {
        if (ScoreKey(row[g]) == thresh) {
          picked[slot] = static_cast<std::int32_t>(g);
          ++slot;
          --left;
        }
      }
      cursor = slot;
    }
    __syncthreads();
    n_prior = cursor < kKpoolBest ? cursor : kKpoolBest;
    if (threadIdx.x == 0) {
      std::uint32_t w = 0;
      for (std::uint32_t s = 0; s < n_prior; ++s) {
        const std::uint32_t g = static_cast<std::uint32_t>(picked[s]);
        for (std::uint32_t c = 0; c < kKpoolGroup; ++c) {
          dst[w++] = static_cast<std::int32_t>(g * kKpoolGroup + c);
        }
      }
      for (std::uint32_t p = own * kKpoolGroup; p <= pos; ++p) {
        dst[w++] = static_cast<std::int32_t>(p);
      }
      counts[t] = static_cast<std::int32_t>(w);
    }
    return;
  }

  if (threadIdx.x == 0) {
    std::uint32_t w = 0;
    for (std::uint32_t g = 0; g < n_groups; ++g) {
      for (std::uint32_t c = 0; c < kKpoolGroup; ++c) {
        dst[w++] = static_cast<std::int32_t>(g * kKpoolGroup + c);
      }
    }
    for (std::uint32_t p = own * kKpoolGroup; p <= pos; ++p) {
      dst[w++] = static_cast<std::int32_t>(p);
    }
    counts[t] = static_cast<std::int32_t>(w);
  }
}

// One token per block. Every wave takes two heads and adds up 32 columns at a
// time; its lanes meet at the end.
__global__ void KpoolWeightRowsKernel(const float* __restrict__ proj,
                                      const float* __restrict__ a,
                                      float* __restrict__ out) {
  constexpr int kHeads = 16;
  constexpr int kColumns = 3072;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const float* row = a + static_cast<std::size_t>(blockIdx.x) * kColumns;
  for (int h = wave; h < kHeads; h += static_cast<int>(blockDim.x) / 32) {
    const float* w = proj + static_cast<std::size_t>(h) * kColumns;
    float sum = 0.0F;
    for (int c = lane; c < kColumns; c += 32) {
      sum = fmaf(w[c], row[c], sum);
    }
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
      sum += __shfl_xor(sum, step);
    }
    if (lane == 0) {
      out[static_cast<std::size_t>(blockIdx.x) * kHeads + h] = sum;
    }
  }
}

bool Launched(hipError_t error) {
  return error == hipSuccess;
}

}  // namespace

bool KpoolTokenKeys(const float* wk, const float* norm, float* keys,
                    std::uint32_t tokens, hipStream_t stream) {
  if (wk == nullptr || norm == nullptr || keys == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > 2048) {
    return false;
  }
  hipLaunchKernelGGL(KpoolTokenKeysKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, wk, norm, keys);
  return Launched(hipPeekAtLastError());
}

bool KpoolGroups(const float* keys, const KpoolWeights& weights,
                 const std::int32_t* pos, float theta, __half* groups,
                 std::uint32_t first_group, std::uint32_t count,
                 hipStream_t stream) {
  if (keys == nullptr || weights.value == nullptr || weights.gate == nullptr ||
      weights.ape == nullptr || weights.norm == nullptr || pos == nullptr ||
      groups == nullptr) {
    return false;
  }
  if (count == 0) {
    return true;
  }
  hipLaunchKernelGGL(KpoolGroupsKernel, dim3(count), dim3(kThreads), 0, stream,
                     keys, weights.value, weights.gate, weights.ape,
                     weights.norm, pos, theta, groups, first_group);
  return Launched(hipPeekAtLastError());
}

bool KpoolQueryRows(float* q, const std::int32_t* pos, float theta,
                    std::uint32_t tokens, hipStream_t stream) {
  if (q == nullptr || pos == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > 2048) {
    return false;
  }
  hipLaunchKernelGGL(KpoolQueryRowsKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, q, pos, theta);
  return Launched(hipPeekAtLastError());
}

bool KpoolWeightRows(const float* proj, const float* a, float* out,
                     std::uint32_t tokens, hipStream_t stream) {
  if (proj == nullptr || a == nullptr || out == nullptr || tokens > 2048) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  hipLaunchKernelGGL(KpoolWeightRowsKernel, dim3(tokens), dim3(kThreads), 0,
                     stream, proj, a, out);
  return Launched(hipPeekAtLastError());
}

bool KpoolSelect(const float* q, const float* weight, const __half* groups,
                 std::uint32_t start, std::uint32_t tokens, float* work,
                 std::int32_t* index, std::int32_t* counts,
                 hipStream_t stream) {
  if (q == nullptr || weight == nullptr || groups == nullptr ||
      work == nullptr || index == nullptr || counts == nullptr) {
    return false;
  }
  if (tokens == 0) {
    return true;
  }
  if (tokens > 2048 || start > 131072) {
    return false;
  }
  const std::uint32_t stride = (start + tokens) / 4 + 1;
  hipLaunchKernelGGL(KpoolScoreKernel, dim3(tokens), dim3(kThreads), 0, stream,
                     q, weight, groups, start, work, stride);
  if (!Launched(hipPeekAtLastError())) {
    return false;
  }
  hipLaunchKernelGGL(KpoolSelectKernel, dim3(tokens), dim3(kThreads), 0, stream,
                     work, start, stride, index, counts);
  return Launched(hipPeekAtLastError());
}

}  // namespace superroc::models::hy4_flash::rocm
