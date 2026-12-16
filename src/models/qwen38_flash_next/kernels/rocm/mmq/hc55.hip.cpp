// SPDX-License-Identifier: MIT
// Isolated Q8 mixer up projection and mixed row producer for gfx1151.
#include "qfn_mmq_prelude.h"
#include "../hc55.hpp"
namespace qfn_mmq {
#include "mmvq.hpp"
#include "vecdotq.hpp"

namespace hc55 {
#include "../hc50_lane.hpp"

// Same FP4 input quantizer as kernels.hip.cpp. Leave that TU unchanged.
/// a / b correctly rounded in a fast-math build: the scaled reciprocal,
/// Newton and fused-multiply-add correction steps the compiler emits for an
/// IEEE float division on gfx11, each kept opaque so that fast math cannot
/// rewrite it.
__device__ __forceinline__ float DivideRn(float a, float b) {
  bool den_flag = false;
  bool num_flag = false;
  const float den =
      Materialize(__builtin_amdgcn_div_scalef(a, b, false, &den_flag));
  const float num =
      Materialize(__builtin_amdgcn_div_scalef(a, b, true, &num_flag));
  float r = Materialize(__builtin_amdgcn_rcpf(den));
  const float e = Materialize(__builtin_fmaf(-den, r, 1.0f));
  r = Materialize(__builtin_fmaf(e, r, r));
  float q = Materialize(num * r);
  float rem = Materialize(__builtin_fmaf(-den, q, num));
  q = Materialize(__builtin_fmaf(rem, r, q));
  rem = Materialize(__builtin_fmaf(-den, q, num));
  const float fmas =
      Materialize(__builtin_amdgcn_div_fmasf(rem, r, q, num_flag));
  return Materialize(__builtin_amdgcn_div_fixupf(fmas, b, a));
}

/// superroc_fp4_k_q8_1_quant for element `i` of contiguous rows (row width
/// a multiple of 32): codes in qs[i], one float scale per 32 in ds[i / 32].
/// The scale is the block's signed maximum over 127, as in that kernel.
/// The shuffle keeps the larger magnitude and, on a magnitude tie, the
/// larger value, so every lane ends with the same winner; that winner can
/// differ in sign from the serial kernel's first maximum only on an exact
/// magnitude tie, which negates the scale and every code together and so
/// leaves each integer dot, and its product with the scale, unchanged.
/// All 32 lanes of an aligned group call this together, as with
/// QuantizeQ8_1Lane.
__device__ __forceinline__ void QuantizeFp4Q8Lane(float v, std::int8_t* qs,
                                                  float* ds, std::size_t i) {
  const float xi = Materialize(v);
  float best = xi;
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_amax = XorLane(amax, offset);
    const float other = XorLane(best, offset);
    if (other_amax > amax || (other_amax == amax && other > best)) {
      amax = other_amax;
      best = other;
    }
  }
  // The reference quantizer is built without fast math, so its two
  // divisions are correctly rounded; here they would be reciprocal
  // multiplies (also through __fdiv_rn), so DivideRn spells out the
  // compiler's correctly rounded sequence.
  const float d = DivideRn(best, 127.0f);
  const float id = d != 0.0f ? DivideRn(1.0f, d) : 0.0f;
  qs[i] = static_cast<std::int8_t>(roundf(Materialize(xi * id)));
  if (i % 32 == 0) {
    ds[i / 32] = d;
  }
}

template<int tokens>
__launch_bounds__(1024, 1) static __global__ void up_mix(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ low, const float* __restrict__ xn,
    const float* __restrict__ inject_w, float* __restrict__ mixed,
    float* __restrict__ inject, void* __restrict__ mixed_q8,
    int8_t* __restrict__ fp4_q, float* __restrict__ fp4_d,
    float* __restrict__ debug_gates) {
    static_assert(tokens >= 1 && tokens <= 3);
    constexpr int hidden = 2560;
    constexpr int width = 4 * hidden;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    // Ten independent inject chunks. Each 256-thread sub-group uses the
    // same 8-wave tree and the same per-stream order as HcMixEpilogue.
    if (blockIdx.x < 10) {
        __shared__ float parts[tokens][4][8];
        const int token = tid >> 8;
        const int i = blockIdx.x * 256 + (tid & 255);
        if (token < tokens) {
            float v[4];
#pragma unroll
            for (int s = 0; s < 4; ++s)
                v[s] = xn[token * width + s * hidden + i];
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                float dot = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    dot = Materialize(dot + inject_w[o * width + s * hidden + i] * v[s]);
                dot = warp_reduce_sum<32>(dot);
                if (lane == 0) parts[token][o][wave & 7] = dot;
            }
        }
        __syncthreads();
        if (token < tokens && (tid & 255) < 4) {
            float sum = 0.0f;
            for (int w = 0; w < 8; ++w) sum += parts[token][lane][w];
            inject[(token * 4 + lane) * 10 + blockIdx.x] = sum;
        }
        return;
    }

    // Each wave owns one hidden feature and its four stream gates. A
    // workgroup keeps all 32 features needed for a quantization block.
    __shared__ float gates[tokens][4][32];
    const int start = (blockIdx.x - 10) * 32;
    const int col = start + wave;
    constexpr int shift = 5 - ScatterLevels(tokens);
#pragma unroll 2
    for (int s = 0; s < 4; ++s) {
        const int row = s * hidden + col;
        float sum[tokens] = {};
#pragma unroll
        for (int kb = lane / 4; kb < 10; kb += 8) {
            const auto& w = weights[row * 10 + kb];
            const int part = (lane & 3) * 2;
            const int a = get_int_b2(w.qs, part);
            const int b = get_int_b2(w.qs, part + 1);
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const auto& x = low[t * 16 + kb];
                int dot = ggml_hip_dp4a(a, get_int_b4(x.qs, part), 0);
                dot = ggml_hip_dp4a(b, get_int_b4(x.qs, part + 1), dot);
                const float p = Materialize(__half2float(w.d) * float(dot));
                sum[t] = __builtin_fmaf(p, __half2float(__low2half(x.ds)), sum[t]);
            }
        }
        float res;
        if constexpr (tokens == 1) res = warp_reduce_sum<32>(sum[0]);
        else res = scatter_reduce_sum(sum, lane);
        const int t = lane >> shift;
        if ((lane & ((1 << shift) - 1)) == 0 && t < tokens) {
            gates[t][s][wave] = res;
            if (debug_gates) debug_gates[t * width + row] = res;
        }
    }
    __syncthreads();
    if (wave >= tokens) return;
    const int i = start + lane;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float gate = gates[wave][s][lane];
        const float v = xn[wave * width + s * hidden + i];
        const float sigmoid = 1.0f / (1.0f + __expf(-gate));
        acc = Materialize(acc + v * sigmoid);
    }
    const int j = wave * hidden + i;
    const float value = acc / 4.0f;
    mixed[j] = value;
    QuantizeQ8_1Lane(value, mixed_q8, j);
    QuantizeFp4Q8Lane(value, fp4_q, fp4_d, j);
}
}  // namespace hc55
}  // namespace qfn_mmq

extern "C" int qfn_hc55(const void* weights, const void* low,
                        const float* xn, const float* inject_w,
                        float* mixed, float* inject, void* mixed_q8,
                        int8_t* fp4_q, float* fp4_d, int tokens,
                        hipStream_t stream, float* debug_gates) {
    if (!weights || !low || !xn || !inject_w || !mixed || !inject ||
        !mixed_q8 || !fp4_q || !fp4_d || tokens < 1 || tokens > 3) return -1;
    static thread_local unsigned seen = 0;
    if (!(seen & (1u << tokens))) {
        fprintf(stderr, "SUPERROC_FN_FUSE55 n=%d\n", tokens);
        seen |= (1u << tokens);
    }
    const auto* w = static_cast<const qfn_mmq::block_q8_0*>(weights);
    const auto* x = static_cast<const qfn_mmq::block_q8_1*>(low);
#define FUSE55(N) qfn_mmq::hc55::up_mix<N><<<90,1024,0,stream>>>(w, x, xn, inject_w, mixed, inject, mixed_q8, fp4_q, fp4_d, debug_gates)
    if (tokens == 1) FUSE55(1);
    else if (tokens == 2) FUSE55(2);
    else FUSE55(3);
#undef FUSE55
    return hipGetLastError() == hipSuccess ? 0 : -3;
}
