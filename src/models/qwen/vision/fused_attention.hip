#include "src/core/amd/wmma.hpp"
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/models/qwen/vision/fused_attention.hpp"
#include "src/core/hip_launch_check.hpp"

namespace superroc::models::qwen::vision {
namespace {

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

__device__ Fragment Load(const std::uint16_t* x) {
  union {
    Fragment b;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(x);
  value.u[1] = *reinterpret_cast<const uint4*>(x + 8);
  return value.b;
}

// Eight values are real, the other eight are zero. Never reads past the row.
__device__ Fragment Load8(const std::uint16_t* x) {
  union {
    Fragment b;
    uint4 u[2];
  } value;
  value.b = Fragment{};
  value.u[0] = *reinterpret_cast<const uint4*>(x);
  return value.b;
}

// BF16 QK and FP16 value products both accumulate in float.
// No mask and no score outside the chip.
// Each block owns 128 queries by all 72 output channels, consuming 32 keys
// at a time. The QK product uses five width-16 fragments; the last covers
// only 8 real channels. Value staging holds the full 32-key tile.
__global__ void FusedVisionKernel(const std::uint16_t* queries,
                                  const std::uint16_t* keys,
                                  const std::uint16_t* values,
                                  hip_bfloat16* output, int count,
                                  int query_start, int query_count) {
  // Each lane keeps a partial sum and reference for its sixteen scores.
  // Only a new maximum well above the reference needs a group reduction.
  __shared__ float refs[128], tops[2][128];
  __shared__ int flag;
  __shared__ __align__(16) std::uint16_t ph[128][32 + 8], vh[80][32 + 8];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int col = blockIdx.x * 128, head = blockIdx.y;
  const int query_end = query_start + query_count;
  queries += static_cast<std::size_t>(head) * count * 72;
  keys += static_cast<std::size_t>(head) * count * 72;
  values += static_cast<std::size_t>(head) * count * 72;
  if (tid == 0) flag = 0;
  if (tid < 128) refs[tid] = -INFINITY;
  Accumulator ref[2], sum[2]{};
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < 8; ++i) ref[h][i] = -INFINITY;
  // Pad the last value fragment once for all key tiles.
  vh[72 + tid / 32][tid % 32] = 0;
  __syncthreads();
  Accumulator accum[5]{};
  // Keep the next tile in registers while this tile runs.
  unsigned short prefetch_v[9];
#pragma unroll
  for (int z = 0; z < 9; ++z) {
    const int i = tid + z * 256;
    prefetch_v[z] =
        i / 72 < count
            ? values[static_cast<std::size_t>(i / 72) * 72 + i % 72]
            : 0;
  }

  for (int base = 0; base < count; base += 32) {
    // Empty assembly keeps address calculations near their uses and limits
    // the number of fragments that must fit in registers at once.
    unsigned dot_tid = tid;
    asm volatile("" : "+v"(dot_tid));
    const unsigned dot_lane = dot_tid % 32, dot_wave = dot_tid / 32;
    // Consume each key fragment with both query halves before loading more.
    const int k_row = base + (dot_wave % 2) * 16 + dot_lane % 16;
    const int kr = k_row < count ? k_row : count - 1;
    const std::uint16_t* const krow = keys + static_cast<std::size_t>(kr) * 72;
    Accumulator scores[2]{};
#pragma unroll
    for (int d = 0; d < 72; d += 16) {
      const Fragment staged_k = d == 64 ? Load8(krow + d) : Load(krow + d);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int q_row = query_start + col + h * 64 + (dot_wave / 2) * 16 + dot_lane % 16;
        const int qr = q_row < query_end ? q_row : query_end - 1;
        const auto* qrow = queries + static_cast<std::size_t>(qr) * 72 + d;
        const Fragment q = d == 64 ? Load8(qrow) : Load(qrow);
        scores[h] = SR_WMMA_BF16(q, staged_k, scores[h]);
        asm volatile("" : : "v"(scores[h][0]) : "memory");
      }
    }
    bool need = false;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float s = k_row < count ? scores[h][i] * 0.1178511301977579F : -INFINITY;
        scores[h][i] = s;
        need |= s > ref[h][i] + 8.3F;
      }
    }
    // Every writer uses the same tile number. No reset is needed.
    if (need) flag = base + 1;
    // All waves have finished reading the previous value tile.
    __syncthreads();
    unsigned score_tid = tid;
    asm volatile("" : "+v"(score_tid));
    const unsigned score_lane = score_tid % 32, score_wave = score_tid / 32;
    if (flag == base + 1) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float top = scores[h][i];
          asm volatile("" : "+v"(top));
#pragma unroll
          for (int d = 1; d < 16; d *= 2)
            top = fmaxf(top, __shfl_xor(top, d, 16));
          const int row = h * 64 + (score_wave / 2) * 16 + 2 * i + score_lane / 16;
          asm volatile("" : : "v"(top));
          if (score_lane % 16 == 0) tops[score_wave % 2][row] = top;
        }
      }
      __syncthreads();
      // The value product assigns different rows to the same wave.
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = score_wave * 16 + 2 * i + score_lane / 16;
        const float old = refs[row];
        const float next = fmaxf(old, fmaxf(tops[0][row], tops[1][row]));
        const float scale = expf(old - next);
#pragma unroll
        for (int x = 0; x < 5; ++x) accum[x][i] *= scale;
        asm volatile("" : : "v"(accum[0][i]) : "memory");
      }
      // Keep the old references until all value rows have been rescaled.
      __syncthreads();
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int row = h * 64 + (score_wave / 2) * 16 + 2 * i + score_lane / 16;
          const float old = ref[h][i];
          const float next = fmaxf(old, fmaxf(tops[0][row], tops[1][row]));
          sum[h][i] *= expf(old - next);
          ref[h][i] = next;
          asm volatile("" : : "v"(sum[h][i]) : "memory");
          if (score_wave % 2 == 0 && score_lane % 16 == 0) refs[row] = next;
        }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = h * 64 + (score_wave / 2) * 16 + 2 * i + score_lane / 16;
        const int k = (score_wave % 2) * 16 + score_lane % 16;
        const float value = expf(scores[h][i] - ref[h][i]);
        sum[h][i] += value;
        const __half probability = __float2half_rn(value);
        __builtin_memcpy(&ph[row][k], &probability, sizeof(probability));
      }
    }
    // Keep the address arithmetic local to each value load.
#pragma unroll
    for (unsigned z = 0; z < 9; ++z) {
      unsigned local = tid;
      asm volatile("" : "+v"(local) : : "memory");
      const unsigned i = local + z * 256;
      const __half value = __float2half(__uint_as_float(unsigned(prefetch_v[z]) << 16));
      __builtin_memcpy(&vh[i % 72][i / 72], &value, sizeof(value));
      const std::size_t next = std::size_t(base + 32) * 72 + i;
      const std::size_t limit = std::size_t(count) * 72;
      // Probabilities for padded keys are zero.
      prefetch_v[z] = values[next < limit ? next : limit - 1];
    }
    unsigned value_tid = tid;
    asm volatile("" : "+v"(value_tid));
    const unsigned value_lane = value_tid % 32, value_wave = value_tid / 32;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k += 16) {
      const Fragment prob = Load(ph[value_wave * 16 + value_lane % 16] + k);
#pragma unroll
      for (int x = 0; x < 5; ++x) {
        accum[x] = SR_WMMA_F16(prob, Load(vh[x * 16 + value_lane % 16] + k), accum[x]);
        asm volatile("" : : "v"(accum[x][0]) : "memory");
      }
    }
  }
  // Combine the two sets of sixteen partial sums for each query.
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = h * 64 + (wave / 2) * 16 + 2 * i + lane / 16;
      float total = sum[h][i];
#pragma unroll
      for (int d = 1; d < 16; d *= 2) total += __shfl_xor(total, d, 16);
      if (lane % 16 == 0) tops[wave % 2][row] = total;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = wave * 16 + 2 * i + lane / 16;
    const int query = query_start + col + row;
#pragma unroll
    for (int x = 0; x < 5; ++x) {
      const int channel = x * 16 + lane % 16;
      if (query < query_end && channel < 72)
        output[(static_cast<std::size_t>(query) * 16 + head) * 72 + channel] =
            hip_bfloat16(accum[x][i] / (tops[0][row] + tops[1][row]));
    }
  }
}
}  // namespace

void FusedVisionAttention(const std::uint16_t* q, const std::uint16_t* k,
                          const std::uint16_t* v, hip_bfloat16* output,
                          unsigned count, unsigned query_begin,
                          unsigned query_count, hipStream_t stream) {
  const dim3 grid((query_count + 127) / 128, 16);
  FusedVisionKernel<<<grid, 256, 0, stream>>>(
      q, k, v, output, static_cast<int>(count),
      static_cast<int>(query_begin), static_cast<int>(query_count));
  SUPERROC_CHECK_LAUNCH("FusedVisionAttention");
}

}  // namespace superroc::models::qwen::vision
