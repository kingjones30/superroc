// SPDX-License-Identifier: MIT
// Mirror the small-batch grouped residual path. No device functions in
// the original kernels translation unit are changed.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "lfn_launch.hpp"
#include "q4mix62.hpp"
#include "q4mix62_api.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {
#include "hc50_lane.hpp"

__device__ __forceinline__ __attribute__((convergent)) void NormBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  return v;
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

// Keep each 256-thread group on a contiguous subset of the eight
// original chunks. The first group retains all eight RMS wave sums.
template<bool Moe, unsigned Groups>
__global__ void Norm62Kernel(float* res, const float* block, const float* inject,
                             const float* gamma, float* xn, void* q8, float eps,
                             const float* shared_out, const float* gate) {
  static_assert(Groups == 2);
  constexpr unsigned D = 2048;
  constexpr unsigned prefix = 4;
  constexpr unsigned tail = 4;
  static_assert(prefix + (Groups - 1) * tail == 8);
  const unsigned group = threadIdx.x >> 8, lane = threadIdx.x & 255;
  const unsigned first = group ? prefix + (group - 1) * tail : 0;
  const unsigned count = group ? tail : prefix;
  const unsigned t = blockIdx.x, s = blockIdx.y;
  const unsigned row = t * 4 + s;
  const float* parts = inject + row * 8;
  float r[prefix], b[prefix], g[prefix], z[prefix];
  float sg = 0.0f;
  if constexpr (Moe) sg = SigmoidF(gate[t * 257]);
  const InjectParts logit(parts, 8);
#pragma unroll
  for (unsigned j=0; j<prefix; ++j) {
    if (j >= count) continue;
    const unsigned i = lane + (first + j) * 256;
    r[j] = res[row * D + i];
    b[j] = block[t * D + i];
    g[j] = gamma[s * D + i];
    if constexpr (Moe) z[j] = shared_out[t * D + i];
  }
  const float w = 2.0f * SigmoidF(logit.Sum() / 4.f);
  __shared__ float suffix[8 - prefix][256];
  __shared__ float partial[8];
  float ss = 0.f;
#pragma unroll
  for (unsigned j=0; j<prefix; ++j) {
    if (j >= count) continue;
    if constexpr (Moe) b[j] = MoeFusedBlockValue(b[j], z[j], sg);
    r[j] = r[j] + b[j] * w;
    res[row * D + lane + (first + j) * 256] = r[j];
    if (group) suffix[first + j - prefix][lane] = r[j];
    else ss = Materialize(ss + r[j] * r[j]);
  }
  NormBarrier();
  if (!group) {
#pragma unroll
    for (unsigned j=0; j<8-prefix; ++j) {
      const float next = suffix[j][lane];
      ss = Materialize(ss + next * next);
    }
    ss = WaveSum(ss);
    if (!(lane & 31)) partial[lane / 32] = ss;
  }
  NormBarrier();
  float total = 0.f;
#pragma unroll
  for (int j=0; j<8; ++j) total += partial[j];
  const float scale = rsqrtf(total / static_cast<float>(D) + eps);
#pragma unroll
  for (unsigned j=0; j<prefix; ++j) {
    if (j >= count) continue;
    const unsigned i = row * D + lane + (first + j) * 256;
    const float v = r[j] * scale * g[j];
    xn[i] = v;
    QuantizeQ8_1Lane(v, q8, i);
  }
}
/// MoeEpilogueKernel's eight-slot result for one element, in that
/// kernel's expression and Materialize points.
__device__ __forceinline__ float MoeFusedBlockValue8(const float* down,
                                                     const float* weights,
                                                     float shared, float sg,
                                                     unsigned t, unsigned i) {
  constexpr unsigned D = 2048;
  float w[8];
  float v[8];
#pragma unroll
  for (unsigned s = 0; s < 8; ++s) {
    w[s] = weights[t * 8 + s];
    v[s] = down[(static_cast<std::size_t>(t) * 8 + s) * D + i];
  }
  float acc = Materialize(0.0f);
#pragma unroll
  for (unsigned s = 0; s < 8; ++s) acc = Materialize(acc + w[s] * v[s]);
  return acc + sg * shared;
}

// Norm62Kernel with the eight-slot epilogue formed per element.
__global__ void Norm62Moe8Kernel(float* res, const float* down,
                                 const float* weights, const float* inject,
                                 const float* gamma, float* xn, void* q8,
                                 float eps, const float* shared_out,
                                 const float* gate,
                                 std::uint32_t gate_stride) {
  constexpr unsigned Groups = 2;
  constexpr unsigned D = 2048;
  constexpr unsigned prefix = 4;
  constexpr unsigned tail = 4;
  const unsigned group = threadIdx.x >> 8, lane = threadIdx.x & 255;
  const unsigned first = group ? prefix + (group - 1) * tail : 0;
  const unsigned count = group ? tail : prefix;
  const unsigned t = blockIdx.x, s = blockIdx.y;
  const unsigned row = t * 4 + s;
  const float* parts = inject + row * 8;
  float r[prefix], g[prefix], z[prefix];
  const float sg = SigmoidF(gate[t * gate_stride]);
  const InjectParts logit(parts, 8);
#pragma unroll
  for (unsigned j = 0; j < prefix; ++j) {
    if (j >= count) continue;
    const unsigned i = lane + (first + j) * 256;
    r[j] = res[row * D + i];
    g[j] = gamma[s * D + i];
    z[j] = shared_out[t * D + i];
  }
  const float w = 2.0f * SigmoidF(logit.Sum() / 4.f);
  __shared__ float suffix[8 - prefix][256];
  __shared__ float partial[8];
  float ss = 0.f;
#pragma unroll
  for (unsigned j = 0; j < prefix; ++j) {
    if (j >= count) continue;
    const unsigned i = lane + (first + j) * 256;
    const float b = MoeFusedBlockValue8(down, weights, z[j], sg, t, i);
    r[j] = r[j] + b * w;
    res[row * D + i] = r[j];
    if (group) suffix[first + j - prefix][lane] = r[j];
    else ss = Materialize(ss + r[j] * r[j]);
  }
  NormBarrier();
  if (!group) {
#pragma unroll
    for (unsigned j = 0; j < 8 - prefix; ++j) {
      const float next = suffix[j][lane];
      ss = Materialize(ss + next * next);
    }
    ss = WaveSum(ss);
    if (!(lane & 31)) partial[lane / 32] = ss;
  }
  NormBarrier();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += partial[j];
  const float scale = rsqrtf(total / static_cast<float>(D) + eps);
#pragma unroll
  for (unsigned j = 0; j < prefix; ++j) {
    if (j >= count) continue;
    const unsigned i = row * D + lane + (first + j) * 256;
    const float v = r[j] * scale * g[j];
    xn[i] = v;
    QuantizeQ8_1Lane(v, q8, i);
  }
}
}  // namespace

bool Q4Norm62Moe8(float* res, const float* down, const float* weights,
                  const float* inject, const float* gamma, float* xn,
                  void* q8, float eps, const float* shared_out,
                  const float* gate, std::uint32_t gate_stride, unsigned n,
                  hipStream_t stream) {
  if (n < 1 || n > 8 || !res || !down || !weights || !inject || !gamma ||
      !xn || !q8 || !shared_out || !gate)
    return false;
  LfnNoteLaunch();
  Norm62Moe8Kernel<<<dim3(n, 4), 512, 0, stream>>>(
      res, down, weights, inject, gamma, xn, q8, eps, shared_out, gate,
      gate_stride);
  return hipGetLastError() == hipSuccess;
}

bool Q4Norm62(float* res, const float* block, const float* inject,
               const float* gamma, float* xn, void* q8, float eps,
               const float* shared_out, const float* gate, bool moe,
               unsigned n, hipStream_t stream) {
  if (!q4mix62::Norm(n) || !res || !block || !inject || !gamma || !xn || !q8 ||
      (moe && (!shared_out || !gate))) return false;
  static thread_local unsigned seen = 0;
  const unsigned bit = 1u << (n + (moe ? 8 : 0));
  if (!(seen & bit)) {
    std::fprintf(stderr, "SUPERROC_Q4_MIX62 norm %s n=%u threads=%d\n",
                 moe ? "moe" : "base", n, 512);
    seen |= bit;
  }
  LfnNoteLaunch();
#define RUN62(M) Norm62Kernel<M,2><<<dim3(n,4),512,0,stream>>>(res,block,inject,gamma,xn,q8,eps,shared_out,gate)
  if (moe) RUN62(true);
  else RUN62(false);
#undef RUN62
  return true;
}
}  // namespace superroc::models::qwen38_flash_next::rocm
