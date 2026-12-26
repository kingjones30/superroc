// SPDX-License-Identifier: MIT
// HIP adapters for the llama.cpp-derived quantized kernels. See VENDOR.md.
#include "qfn_mmq_prelude.h"
namespace qfn_mmq {
#include "common.hpp"
#include "mmid.hpp"
#include "mmq.hpp"
#include "mmvq.hpp"
#include "qfn_mmq.h"
#include "quantize.hpp"

namespace fused_decode {
#include "../hc50_lane.hpp"

template<int tokens>
__launch_bounds__(128) __global__
    static void down_silu(const block_q8_0* __restrict__ weights,
                          const block_q8_1* __restrict__ input,
                          float* __restrict__ output, void* __restrict__ low_q8,
                          unsigned* __restrict__ arrivals) {
  constexpr int blocks = 8192 / QK8_0;
  static_assert(blocks == 256);
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  const int part = (lane & 3) * 2;
  float sum[tokens] = {};
  for (int first = lane / 4; first < blocks; first += 8 * 4) {
    int v[4][2], u[4][tokens][2];
    half dw[4], dx[4][tokens];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kb = first + 8 * j;
      const auto& w = weights[row * blocks + kb];
      dw[j] = w.d;
#pragma unroll
      for (int i = 0; i < 2; ++i)
        v[j][i] = get_int_b2(w.qs, part + i);
#pragma unroll
      for (int t = 0; t < tokens; ++t) {
        const auto& x = input[t * blocks + kb];
        dx[j][t] = __low2half(x.ds);
#pragma unroll
        for (int i = 0; i < 2; ++i)
          u[j][t][i] = get_int_b4(x.qs, part + i);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int t = 0; t < tokens; ++t) {
        int dot = ggml_hip_dp4a(v[j][0], u[j][t][0], 0);
        dot = ggml_hip_dp4a(v[j][1], u[j][t][1], dot);
        const float p =
            Materialize(__half2float(dw[j]) * static_cast<float>(dot));
        sum[t] = Materialize(__builtin_fmaf(p, __half2float(dx[j][t]), sum[t]));
      }
    }
  }
  if constexpr (tokens == 1) {
    const float value = warp_reduce_sum<32>(sum[0]);
    if (lane == 0)
      output[row] = value;
  } else if constexpr (tokens <= 3) {
    constexpr int shift = 5 - ScatterLevels(tokens);
    const float value = scatter_reduce_sum(sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < tokens)
      output[token * 256 + row] = value;
  } else {
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      const float value = warp_reduce_sum<32>(sum[t]);
      if (lane == 0)
        output[t * 256 + row] = value;
    }
  }

  __shared__ unsigned finish;
  const unsigned b = blockIdx.x / 8;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned old = __hip_atomic_fetch_add(
        arrivals + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    finish = (old & 7u) == 7u;
  }
  __syncthreads();
  if (!finish)
    return;
  __threadfence();

  const unsigned col = 32 * b + (threadIdx.x % 32);
#pragma unroll
  for (unsigned t = threadIdx.x / 32; t < static_cast<unsigned>(tokens);
       t += 4) {
    const unsigned i = 256 * t + col;
    const float x = __hip_atomic_load(output + i, __ATOMIC_RELAXED,
                                      __HIP_MEMORY_SCOPE_AGENT) *
                    0.25f;
    const float v = x * (1.0f / (1.0f + __expf(-x)));
    output[i] = v;
    QuantizeQ8_1Lane(v, low_q8, 512 * t + col);
  }
}

}  // namespace fused_decode

void launch_fuse_down(const block_q8_0* weights, const block_q8_1* input,
                      float* output, void* low_q8, unsigned* arrivals,
                      int tokens, hipStream_t stream) {
#define RUN_DOWN(N)          \
  fused_decode::down_silu<N> \
      <<<64, 128, 0, stream>>>(weights, input, output, low_q8, arrivals)
  switch (tokens) {
    case 1:
      RUN_DOWN(1);
      break;
    case 2:
      RUN_DOWN(2);
      break;
    case 3:
      RUN_DOWN(3);
      break;
    case 4:
      RUN_DOWN(4);
      break;
    case 5:
      RUN_DOWN(5);
      break;
    case 6:
      RUN_DOWN(6);
      break;
    case 7:
      RUN_DOWN(7);
      break;
    case 8:
      RUN_DOWN(8);
      break;
  }
#undef RUN_DOWN
}

}  // namespace qfn_mmq

extern "C" int qfn_mmq_fuse_down_preq(const void* weights, const void* input,
                                      float* output, void* low_q8,
                                      unsigned* arrivals, int N,
                                      hipStream_t stream) {
  if (!weights || !input || !output || !low_q8 || !arrivals || N < 1 || N > 8)
    return -1;
  qfn_mmq::launch_fuse_down(static_cast<const qfn_mmq::block_q8_0*>(weights),
                            static_cast<const qfn_mmq::block_q8_1*>(input),
                            output, low_q8, arrivals, N, stream);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
