#include "src/models/nemochonk/vision/fused_attention.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstring>

#include "src/core/amd/wmma.hpp"
#include "src/core/hip_launch_check.hpp"

namespace superroc::models::nemochonk::vision {
namespace {

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

constexpr float kScale = 0.08838834764831845F;

__device__ Fragment Load(const std::uint16_t* x) {
  union {
    Fragment b;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(x);
  value.u[1] = *reinterpret_cast<const uint4*>(x + 8);
  return value.b;
}

// Each wave combines 16 queries with all channels in the value product.
// Scores and the running softmax sums stay in float.
__global__ void FusedImageAttentionKernel(const std::uint16_t* queries,
                                      const std::uint16_t* keys,
                                      const std::uint16_t* values,
                                      float* output,
                                      int count, int query_begin,
                                      int query_count) {
  const int head = blockIdx.y;
  const int query_base = query_begin + 128 * blockIdx.x;
  const int query_end = query_begin + query_count;
  __shared__ float p[32][129], stats[128][3];
  __shared__ __align__(16) std::uint16_t ph[128][32 + 8], vh[128][32 + 8];
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  queries += static_cast<std::size_t>(head) * count * 128;
  keys += static_cast<std::size_t>(head) * count * 128;
  values += static_cast<std::size_t>(head) * count * 128;
  if (tid < 128) {
    stats[tid][0] = -INFINITY;
    stats[tid][1] = 0;
  }
  __syncthreads();
  Accumulator accum[8]{};
  // Store two adjacent value channels in each register.
  const auto* pairs = reinterpret_cast<const std::uint32_t*>(values);
  std::uint32_t prefetch_v[8];
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int i = tid + z * 256;
    const int row = i / 64;
    const int vr = row < count ? row : count - 1;
    prefetch_v[z] = pairs[static_cast<std::size_t>(vr) * 64 + i % 64];
  }

  for (int base = 0; base < count; base += 32) {
    // Clamp loads for the tail. Mask the scores below.
    const int k_row = base + (wave % 2) * 16 + lane % 16;
    const int kr = k_row < count ? k_row : count - 1;
    const std::uint16_t* const krow =
        keys + static_cast<std::size_t>(kr) * 128;
    const std::uint16_t* qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int q_row = query_base + half * 64 + (wave / 2) * 16 + lane % 16;
      const int qr = q_row < query_end ? q_row : query_end - 1;
      qrow[half] = queries + static_cast<std::size_t>(qr) * 128;
    }
    // Use each group of four key fragments for both halves of the queries.
    Accumulator dots[2]{};
#pragma unroll
    for (int c = 0; c < 128; c += 64) {
      const Fragment k0 = Load(krow + c);
      const Fragment k1 = Load(krow + c + 16);
      const Fragment k2 = Load(krow + c + 32);
      const Fragment k3 = Load(krow + c + 48);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        dots[half] = SR_WMMA_F16(Load(qrow[half] + c), k0, dots[half]);
        dots[half] = SR_WMMA_F16(Load(qrow[half] + c + 16), k1, dots[half]);
        dots[half] = SR_WMMA_F16(Load(qrow[half] + c + 32), k2, dots[half]);
        dots[half] = SR_WMMA_F16(Load(qrow[half] + c + 48), k3, dots[half]);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int qoff = half * 64;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = qoff + (wave / 2) * 16 + 2 * i + lane / 16;
        const int k = (wave % 2) * 16 + lane % 16;
        p[k][row] = base + k < count ? dots[half][i] * kScale : -INFINITY;
      }
    }
    __syncthreads();
    for (int qoff = 0; qoff < 128; qoff += 64) {
      const int q = qoff + tid / 4, l = tid % 4;
      float maximum = -INFINITY;
#pragma unroll
      for (int k = l; k < 32; k += 4)
        maximum = fmaxf(maximum, p[k][q]);
      maximum = fmaxf(maximum, __shfl_xor(maximum, 2, 4));
      maximum = fmaxf(maximum, __shfl_xor(maximum, 1, 4));
      const float previous = stats[q][0];
      maximum = fmaxf(maximum, previous);
      const float correction = expf(previous - maximum);
      float sum = 0;
#pragma unroll
      for (int k = l; k < 32; k += 4) {
        const float value = expf(p[k][q] - maximum);
        const __half probability = __float2half_rn(value);
        __builtin_memcpy(&ph[q][k], &probability, sizeof(probability));
        sum += value;
      }
      sum += __shfl_xor(sum, 2, 4);
      sum += __shfl_xor(sum, 1, 4);
      if (l == 0) {
        stats[q][0] = maximum;
        stats[q][1] = stats[q][1] * correction + sum;
        stats[q][2] = correction;
      }
    }
    std::uint32_t current_v[8];
#pragma unroll
    for (int z = 0; z < 8; z++)
      current_v[z] = prefetch_v[z];
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int i = tid + z * 256;
      const int row = base + 32 + i / 64;
      const int vr = row < count ? row : count - 1;
      prefetch_v[z] = pairs[static_cast<std::size_t>(vr) * 64 + i % 64];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float correction = stats[wave * 16 + 2 * i + lane / 16][2];
#pragma unroll
      for (int x = 0; x < 8; ++x)
        accum[x][i] *= correction;
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int i = tid + z * 256;
      const int channel = (i % 64) * 2;
      vh[channel][i / 64] = static_cast<std::uint16_t>(current_v[z]);
      vh[channel + 1][i / 64] = static_cast<std::uint16_t>(current_v[z] >> 16);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k += 16) {
      const Fragment prob = Load(ph[wave * 16 + lane % 16] + k);
#pragma unroll
      for (int x = 0; x < 8; ++x) {
        accum[x] = SR_WMMA_F16(prob, Load(vh[x * 16 + lane % 16] + k), accum[x]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = wave * 16 + 2 * i + lane / 16;
    const int query = query_base + row;
    if (query < query_end) {
#pragma unroll
      for (int x = 0; x < 8; ++x) {
        const int channel = x * 16 + lane % 16;
        output[(static_cast<std::size_t>(query) * 16 + head) * 128 + channel] =
            accum[x][i] / stats[row][1];
      }
    }
  }
}

}  // namespace

void FusedImageAttention(const std::uint16_t* q, const std::uint16_t* k,
                     const std::uint16_t* v, float* output,
                         unsigned count, unsigned query_begin,
                         unsigned query_count, hipStream_t stream) {
  if (query_count == 0)
    return;
  const dim3 grid((query_count + 127) / 128, 16);
  FusedImageAttentionKernel<<<grid, 256, 0, stream>>>(
      q, k, v, output, static_cast<int>(count), static_cast<int>(query_begin),
      static_cast<int>(query_count));
  SUPERROC_CHECK_LAUNCH("FusedImageAttention");
}

}  // namespace superroc::models::nemochonk::vision
