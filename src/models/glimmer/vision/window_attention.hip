#include "src/models/glimmer/vision/window_attention.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstring>

#include "src/core/amd/wmma.hpp"
#include "src/core/hip_launch_check.hpp"

namespace superroc::models::glimmer::vision {
namespace {

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

constexpr float kScale = 0.10206207261596577F;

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
__global__ void WindowAttentionKernel(const std::uint16_t* queries,
                                      const std::uint16_t* keys,
                                      const std::uint16_t* values,
                                      float* output,
                                      const AttentionTile* tiles,
                                      unsigned tile_count, int count) {
  if (blockIdx.x >= tile_count)
    return;
  const AttentionTile tile = tiles[blockIdx.x];
  const int head = blockIdx.y;
  const int query_base = tile.query;
  const int query_len = tile.queries;
  const int key_base = tile.key;
  const int key_len = tile.keys;
  const int query_end = query_base + query_len;
  const int key_end = key_base + key_len;
  __shared__ float p[32][129], stats[128][3];
  __shared__ __align__(16) std::uint16_t ph[128][32 + 8], vh[96][32 + 8];
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  queries += static_cast<std::size_t>(head) * count * 96;
  keys += static_cast<std::size_t>(head) * count * 96;
  values += static_cast<std::size_t>(head) * count * 96;
  if (tid < 128) {
    stats[tid][0] = -INFINITY;
    stats[tid][1] = 0;
  }
  __syncthreads();
  Accumulator accum[6]{};
  // Keep the next tile in registers.
  unsigned short prefetch_v[12];
#pragma unroll
  for (int z = 0; z < 12; ++z) {
    const int i = tid + z * 256;
    const int row = key_base + i / 96;
    prefetch_v[z] =
        row < key_end ? values[static_cast<std::size_t>(row) * 96 + i % 96]
                      : 0;
  }

  for (int base = key_base; base < key_end; base += 32) {
    // The keys are the same for both query halves: load each K fragment
    // once per 32-key tile and keep the six in registers.
    // Clamp loads for the tail. Mask the scores below.
    const int k_row = base + (wave % 2) * 16 + lane % 16;
    const int kr = k_row < key_end ? k_row : key_end - 1;
    const std::uint16_t* const krow =
        keys + static_cast<std::size_t>(kr) * 96;
    const Fragment staged_k0 = Load(krow);
    const Fragment staged_k1 = Load(krow + 16);
    const Fragment staged_k2 = Load(krow + 32);
    const Fragment staged_k3 = Load(krow + 48);
    const Fragment staged_k4 = Load(krow + 64);
    const Fragment staged_k5 = Load(krow + 80);
// Both halves are unrolled so the staged fragments keep constant indices.
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int qoff = half * 64;
      Accumulator dot{};
      const int q_row = query_base + qoff + (wave / 2) * 16 + lane % 16;
      const int qr = q_row < query_end ? q_row : query_end - 1;
      const std::uint16_t* const qrow =
          queries + static_cast<std::size_t>(qr) * 96;
      dot = SR_WMMA_F16(Load(qrow), staged_k0, dot);
      dot = SR_WMMA_F16(Load(qrow + 16), staged_k1, dot);
      dot = SR_WMMA_F16(Load(qrow + 32), staged_k2, dot);
      dot = SR_WMMA_F16(Load(qrow + 48), staged_k3, dot);
      dot = SR_WMMA_F16(Load(qrow + 64), staged_k4, dot);
      dot = SR_WMMA_F16(Load(qrow + 80), staged_k5, dot);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = qoff + (wave / 2) * 16 + 2 * i + lane / 16;
        const int k = (wave % 2) * 16 + lane % 16;
        p[k][row] = base + k < key_end ? dot[i] * kScale : -INFINITY;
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
    unsigned short current_v[12];
#pragma unroll
    for (int z = 0; z < 12; z++)
      current_v[z] = prefetch_v[z];
#pragma unroll
    for (int z = 0; z < 12; ++z) {
      const int i = tid + z * 256;
      const int row = base + 32 + i / 96;
      prefetch_v[z] =
          row < key_end
              ? values[static_cast<std::size_t>(row) * 96 + i % 96]
              : 0;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float correction = stats[wave * 16 + 2 * i + lane / 16][2];
#pragma unroll
      for (int x = 0; x < 6; ++x)
        accum[x][i] *= correction;
    }
#pragma unroll
    for (int z = 0; z < 12; ++z) {
      const int i = tid + z * 256;
      vh[i % 96][i / 96] = current_v[z];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k += 16) {
      const Fragment prob = Load(ph[wave * 16 + lane % 16] + k);
#pragma unroll
      for (int x = 0; x < 6; ++x) {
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
      for (int x = 0; x < 6; ++x) {
        const int channel = x * 16 + lane % 16;
        output[(static_cast<std::size_t>(query) * 16 + head) * 96 + channel] =
            accum[x][i] / stats[row][1];
      }
    }
  }
}

}  // namespace

std::vector<AttentionTile> WindowTiles(
    std::span<const std::uint32_t> windows) {
  std::vector<AttentionTile> tiles;
  int offset = 0;
  for (const std::uint32_t length : windows) {
    for (std::uint32_t qoff = 0; qoff < length; qoff += 128) {
      const int queries =
          static_cast<int>(length - qoff < 128 ? length - qoff : 128);
      tiles.push_back(AttentionTile{
          .query = offset + static_cast<int>(qoff),
          .queries = queries,
          .key = offset,
          .keys = static_cast<int>(length),
      });
    }
    offset += static_cast<int>(length);
  }
  return tiles;
}

std::vector<AttentionTile> GlobalTiles(std::uint32_t count) {
  std::vector<AttentionTile> tiles;
  for (std::uint32_t qoff = 0; qoff < count; qoff += 128) {
    const int queries =
        static_cast<int>(count - qoff < 128 ? count - qoff : 128);
    tiles.push_back(AttentionTile{
        .query = static_cast<int>(qoff),
        .queries = queries,
        .key = 0,
        .keys = static_cast<int>(count),
    });
  }
  return tiles;
}

void WindowAttention(const std::uint16_t* q, const std::uint16_t* k,
                     const std::uint16_t* v, float* output,
                     const AttentionTile* tiles, unsigned tile_count,
                     unsigned count, hipStream_t stream) {
  if (tile_count == 0)
    return;
  const dim3 grid(tile_count, 16);
  WindowAttentionKernel<<<grid, 256, 0, stream>>>(
      q, k, v, output, tiles, tile_count, static_cast<int>(count));
  SUPERROC_CHECK_LAUNCH("WindowAttention");
}

}  // namespace superroc::models::glimmer::vision
