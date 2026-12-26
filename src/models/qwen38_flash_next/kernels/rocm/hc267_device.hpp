// SPDX-License-Identifier: MIT
// Included in kernels.hip.cpp to share SiLU, sigmoid and both quantizers.
#pragma once
#include "fp4_block_bytes.hpp"

// The two half blocks have the same scale. The integer sum multiplied by
// its four-bit-significand scale is exact in float (32 * 127 * 20 * 15
// fits in 21 bits). Round the product with the activation scale before
// any reduction, including when this file is compiled with fast math.
__device__ __forceinline__ float Dot267(const std::uint8_t* w,
                                        const std::int8_t* x, float d) {
  const auto* q = reinterpret_cast<const int*>(x);
  int a = 0, b = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int2 v = xp_fp4_codebook16(xp_ld32(w + 4 * k));
    a = __builtin_amdgcn_sudot4(true, v.x, true, q[k], a, false);
    b = __builtin_amdgcn_sudot4(true, v.y, true, q[k + 4], b, false);
  }
  const float v = Materialize(RocmFp4ScaleHalf(w[16]) * float(a + b));
  return Materialize(d * v);
}

// Reproduce the two 32-lane partial sums of the generic 64-thread GEMV.
// A wave owns one output. Both sums have to stay separate until lane 0.
__global__ void Down267(const std::uint8_t* w, const std::uint8_t* iw,
                        const std::int8_t* q, const float* d, float* lo,
                        float* inj, unsigned rank) {
  const unsigned t = blockIdx.y;
  const unsigned r = blockIdx.x;
  const unsigned lane = threadIdx.x;
  // 4 * hidden / 32 = rank.
  w = (r < rank ? w + r * rank * 17 : iw + (r - rank) * rank * 17);
  q += t * rank * 32;
  d += t * rank;
  float a = 0, b = 0;
  for (unsigned k = lane; k < rank; k += 64) {
    a = Materialize(a + Dot267(w + 17 * k, q + 32 * k, d[k]));
    b = Materialize(b +
                    Dot267(w + 17 * (k + 32), q + 32 * (k + 32), d[k + 32]));
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) {
    a = Materialize(a + XorLane(a, i));
    b = Materialize(b + XorLane(b, i));
  }
  if (lane == 0) {
    const float v = Materialize(a + b);
    if (r < rank)
      lo[t * rank + r] = SiluF(v * 0.25f);
    else
      inj[t * 4 + r - rank] = v;
  }
}

// One eight-lane group per output index. For rank 320 the first two
// lanes also consume blocks 8 and 9 before offsets 4, 2, 1. The missing
// higher levels of the stock reduction contain only zeroes.
template<unsigned Hidden>
__global__ void Up267(const std::uint8_t* w, const std::int8_t* q,
                      const float* d, const float* xn, const float* iw,
                      float* mixed, float* inject, void* q8, std::int8_t* fq,
                      float* fd) {
  constexpr unsigned blocks = Hidden / 256;
  const unsigned t = blockIdx.x;
  const unsigned tile = blockIdx.y;
  const unsigned tid = threadIdx.x;
  const float* x = xn + t * (4 * Hidden);
  if (tile >= Hidden / 32) {
    constexpr unsigned parts = Hidden / kThreads;
    const unsigned part = tile - Hidden / 32;
    const unsigned i = part * kThreads + tid;
    float v[4], weights[4][4];
#pragma unroll
    for (unsigned s = 0; s < 4; ++s) {
      v[s] = x[s * Hidden + i];
#pragma unroll
      for (unsigned o = 0; o < 4; ++o)
        weights[o][s] = iw[(o * 4 + s) * Hidden + i];
    }
    Inject267<4>(v, weights, true, 4, inject, t, part, parts);
    return;
  }
  const unsigned lane = tid & 7;
  const unsigned i = tile * 32 + tid / 8;
  q += t * blocks * 32;
  d += t * blocks;
  float acc = 0;
#pragma unroll
  for (unsigned s = 0; s < 4; ++s) {
    const unsigned j = s * Hidden + i;
    const auto* row = w + (j * blocks + lane) * 17;
    float v = Dot267(row, q + lane * 32, d[lane]);
    if constexpr (blocks == 10) {
      if (lane < 2)
        v = Materialize(v +
                        Dot267(row + 8 * 17, q + (lane + 8) * 32, d[lane + 8]));
    }
#pragma unroll
    for (int k = 4; k; k >>= 1)
      v = Materialize(v + XorLane(v, k));
    if (!lane)
      acc = Materialize(acc + x[j] * SigmoidF(v));
  }
  __shared__ float out[32];
  if (!lane)
    out[tid / 8] = acc * 0.25f;
  __syncthreads();
  if (tid < 32) {
    const unsigned dest = t * Hidden + tile * 32 + tid;
    const float value = out[tid];
    mixed[dest] = value;
    if (q8)
      QuantizeQ8_1Lane(value, q8, dest);
    if (fq)
      QuantizeFp4Q8Lane(value, fq, fd, dest);
  }
}
