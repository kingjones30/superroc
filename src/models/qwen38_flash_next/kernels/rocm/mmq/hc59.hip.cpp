// SPDX-License-Identifier: MIT
// Isolated Q8 mixer up projection and mixed row producer for gfx1151.
#include "qfn_mmq_prelude.h"
#include "../hc59_api.hpp"
namespace qfn_mmq {
#include "mmvq.hpp"
#include "vecdotq.hpp"

namespace hc59 {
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

template<int tokens, int span>
__launch_bounds__(span * 32, 1) static __global__ void up_mix(
    const int4* __restrict__ weights,
    const block_q8_1* __restrict__ low, const float* __restrict__ xn,
    const float* __restrict__ inject_w, float* __restrict__ mixed,
    float* __restrict__ inject, void* __restrict__ mixed_q8,
    int8_t* __restrict__ fp4_q, float* __restrict__ fp4_d,
    float* __restrict__ debug_gates) {
    static_assert(tokens >= 1 && tokens <= 4);
    static_assert(span == 16 || span == 8);
    constexpr int per = span / 8;
    constexpr int inject_groups = 10 * ((tokens + per - 1) / per);
    constexpr int hidden = 2560;
    constexpr int width = 4 * hidden;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    // One group per inject chunk per one or two tokens. The original epilogue
    // folds eight wave partials in ascending order.
    if (blockIdx.x < inject_groups) {
        __shared__ float parts[per][4][8];
        const int chunk = blockIdx.x % 10;
        const int local = tid >> 8;
        const int token = (blockIdx.x / 10) * per + local;
        const int i = chunk * 256 + (tid & 255);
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
                if (lane == 0) parts[local][o][wave & 7] = dot;
            }
        }
        __syncthreads();
        if (token < tokens && (tid & 255) < 4) {
            float sum = 0.0f;
            for (int w = 0; w < 8; ++w) sum = Materialize(sum + parts[local][lane][w]);
            inject[(token * 4 + lane) * 10 + chunk] = sum;
        }
        return;
    }

    // Each set of span lanes represents one complete reference wave.
    // Tile 32 hidden features to preserve the epilogue's quantization blocks.
    __shared__ float gates[tokens][4][32];
    const int start = (blockIdx.x - inject_groups) * 32;
    const int feature = tid / span;
    const int col = start + feature;
    const int sub = lane % span;
    const int k0 = sub / 4;
    struct alignas(8) Quartet { half2 first; half2 last; };
    static_assert(sizeof(Quartet) == 8);
    const auto* scales = reinterpret_cast<const Quartet*>(weights + 2560 * 80);
    float sums[4][tokens] = {};
#pragma unroll
    for (int g = 0; g < 16 / span; ++g) {
        // The virtual lanes are (sub + g*8) and its XOR-16 partner.
        // The first lane may own a second K block, eight blocks later.
        float part_sum[2][4][tokens] = {};
#pragma unroll
        for (int i = 0; i < (g == 0 ? 3 : 2); ++i) {
            const int kb = k0 + g * 2 + ((i == 1) ? 4 : (i == 2 ? 8 : 0));
            if (kb >= 10) continue;
            const int side = i == 1;
            const int k = col * 80 + kb * 4 + (lane & 3);
            const int4 a = weights[k];
            const int4 b = weights[k + 40];
            const Quartet sc = scales[col * 10 + kb];
            const int va[] = {a.x, a.z, b.x, b.z};
            const int vb[] = {a.y, a.w, b.y, b.w};
            const half d[] = {__low2half(sc.first), __high2half(sc.first),
                              __low2half(sc.last), __high2half(sc.last)};
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const auto& x = low[t * 16 + kb];
                const int part = (lane & 3) * 2;
                const int u = get_int_b4(x.qs, part);
                const int v = get_int_b4(x.qs, part + 1);
                const float dx = __half2float(__low2half(x.ds));
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int dot = ggml_hip_dp4a(va[s], u, 0);
                    dot = ggml_hip_dp4a(vb[s], v, dot);
                    const float p = Materialize(__half2float(d[s]) * float(dot));
                    part_sum[side][s][t] = __builtin_fmaf(p, dx, part_sum[side][s][t]);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const float pair = Materialize(Materialize(part_sum[0][s][t]) +
                                               Materialize(part_sum[1][s][t]));
                sums[s][t] = g ? Materialize(sums[s][t] + pair) : pair;
            }
        }
    }
    // The top one or two butterfly levels were local sums. Finish the
    // remaining pairs in exactly the same order, with token scatter.
    constexpr int levels = ScatterLevels(tokens);
    constexpr int group = span >> levels;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float tmp[1 << levels] = {};
#pragma unroll
        for (int t = 0; t < tokens; ++t) tmp[t] = sums[s][t];
        if constexpr (levels == 2) {
            scatter_level<span/2,4>(tmp, sub);
            scatter_level<span/4,2>(tmp, sub);
        } else if constexpr (levels == 1) {
            scatter_level<span/2,2>(tmp, sub);
        }
        const float res = warp_reduce_sum<group>(tmp[0]);
        const int t = sub / group;
        if (!(sub % group) && t < tokens) {
            gates[t][s][feature] = res;
            if (debug_gates) debug_gates[t * width + s * hidden + col] = res;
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
}  // namespace hc59
}  // namespace qfn_mmq

extern "C" int qfn_hc59(const void* weights, const void* low,
                        const float* xn, const float* inject_w,
                        float* mixed, float* inject, void* mixed_q8,
                        int8_t* fp4_q, float* fp4_d, int tokens,
                        hipStream_t stream, float* debug_gates) {
    const int mode = hc59::Mode(tokens);
    if (!mode || !weights || !low || !xn || !inject_w || !mixed || !inject ||
        !mixed_q8 || !fp4_q || !fp4_d || tokens < 1 || tokens > 8 || (reinterpret_cast<uintptr_t>(weights) & 15u)) return -1;
    static thread_local unsigned seen = 0;
    if (!(seen & (1u << tokens))) {
        fprintf(stderr, "SUPERROC_FN_FUSE59 n=%d lanes=%d\n", tokens, mode == 1 ? 16 : 8);
        seen |= (1u << tokens);
    }
    const auto* w = static_cast<const int4*>(weights);
    const auto* x = static_cast<const qfn_mmq::block_q8_1*>(low);
#define F59(N,S,G) qfn_mmq::hc59::up_mix<N,S><<<G,32*S,0,stream>>>(w, x, xn, inject_w, mixed, inject, mixed_q8, fp4_q, fp4_d, debug_gates)
    if (mode == 1) {
        if (tokens == 1) F59(1,16,90);
        else if (tokens == 2) F59(2,16,90);
        else if (tokens == 3) F59(3,16,100);
        else F59(4,16,100);
    } else {
        if (tokens == 1) F59(1,8,90);
        else if (tokens == 2) F59(2,8,100);
        else if (tokens == 3) F59(3,8,110);
        else F59(4,8,120);
    }
#undef F59
    return hipGetLastError() == hipSuccess ? 0 : -3;
}
