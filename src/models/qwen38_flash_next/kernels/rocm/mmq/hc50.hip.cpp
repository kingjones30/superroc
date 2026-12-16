// SPDX-License-Identifier: MIT
// HIP adapters for the llama.cpp-derived quantized kernels. See VENDOR.md.
#include "qfn_mmq_prelude.h"
#include "../hc48.hpp"
namespace qfn_mmq {
#include "qfn_mmq.h"
#include "common.hpp"
#include "mmq.hpp"
#include "mmvq.hpp"
#include "quantize.hpp"
#include "mmid.hpp"
// The 320-row HC down projection has too few waves to hide its long K
// loads. Fetch two iterations together, retaining the MMVQ sum order.
template<int tokens, bool grouped = false, int prefetch = 2, int waves = 1,
         bool aligned48 = false>
__device__ __forceinline__ static void hc_down_body(
        const block_q8_0* __restrict__ weights,
        const block_q8_1* __restrict__ input, float* __restrict__ output) {
    constexpr int blocks = 10240 / QK8_0;
    static_assert(40 % prefetch == 0);
    if constexpr (grouped) {
        input += size_t(blockIdx.y) * tokens * blocks;
        output += size_t(blockIdx.y) * tokens * 320;
    }
    // Keep one wave32 per row. Co-schedule adjacent rows so independent
    // waves can reuse the same activation cache lines on a WGP.
    static_assert(waves == 1 || waves == 2 || waves == 4);
    static_assert(!grouped || waves == 1);
    const int lane = waves == 1 ? threadIdx.x : threadIdx.x % 32;
    const int row = waves == 1 ? blockIdx.x : blockIdx.x * waves + threadIdx.x / 32;
    const int part = (lane & 3) * 2;
    float sum[tokens] = {};
    for (int first = lane / 4; first < blocks; first += 8 * prefetch) {
        int v[prefetch][2], u[prefetch][tokens][2];
        half dw[prefetch], dx[prefetch][tokens];
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            const int kb = first + 8 * j;
            if constexpr (aligned48) {
                const int b = row * blocks + kb;
                const auto* codes = reinterpret_cast<const int2*>(weights);
                const int2 pair = codes[b * 4 + (lane & 3)];
                v[j][0] = pair.x;
                v[j][1] = pair.y;
                const auto* raw = reinterpret_cast<const uint8_t*>(weights);
                dw[j] = reinterpret_cast<const half*>(raw + hc48::kCodes)[b];
            } else {
                const auto& w = weights[row * blocks + kb];
                dw[j] = w.d;
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    v[j][i] = get_int_b2(w.qs, part + i);
            }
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
        for (int j = 0; j < prefetch; ++j) {
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                int dot = ggml_hip_dp4a(v[j][0], u[j][t][0], 0);
                dot = ggml_hip_dp4a(v[j][1], u[j][t][1], dot);
                if constexpr (tokens == 1) {
                    // Match the compiled narrow path on gfx1151. It rounds
                    // weight * dot, then fuses the input scale into the sum.
                    // An opaque register prevents fast-math from moving dx
                    // into the first multiply when this helper is inlined.
                    float product =
                        __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
                    asm volatile("" : "+v"(product));
                    sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
                } else {
                    // Preserve the batched MMVQ weight-dot rounding and
                    // input-scale FMA; reassociating the scales changes logits.
                    const float product =
                        __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
                    sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        sum[t] = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) output[t * 320 + row] = sum[t];
    }
}

namespace hc50 {
#include "../hc50_lane.hpp"

template<int tokens, int prefetch>
__launch_bounds__(128) __global__ static void down_silu(
        const block_q8_0* __restrict__ weights,
        const block_q8_1* __restrict__ input, float* __restrict__ output,
        void* __restrict__ low_q8, unsigned* __restrict__ arrivals) {
    static_assert(GGML_PAD(320, MATRIX_ROW_PADDING) == 512);
    hc_down_body<tokens, false, prefetch, 4, false>(weights, input, output);

    // Eight four-row groups publish a full quantization block. Barrier 1
    // brings each group's four wave leaders' stores to its atomic issuer.
    // Device-scope acq_rel chains the eight groups. Barrier 2 broadcasts
    // the acquired stores to the finishing waves. No group spins or resets
    // state. Eight unsigned increments preserve the low three bits even
    // through wraparound. The next call is ordered on the same stream.
    __shared__ unsigned finish;
    const unsigned b = blockIdx.x / 8;
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned old = __hip_atomic_fetch_add(arrivals + b, 1u,
                                      __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        finish = (old & 7u) == 7u;
    }
    __syncthreads();
    if (!finish) return;

    const unsigned col = 32 * b + (threadIdx.x % 32);
#pragma unroll
    for (unsigned t = threadIdx.x / 32; t < tokens; t += 4) {
        const unsigned i = 320 * t + col;
        const float x = __hip_atomic_load(output + i, __ATOMIC_RELAXED,
                                          __HIP_MEMORY_SCOPE_AGENT) * 0.25f;
        const float v = x * (1.0f / (1.0f + __expf(-x)));
        output[i] = v;
        QuantizeQ8_1Lane(v, low_q8, 512 * t + col);
    }
}
}  // namespace hc50

void launch_fuse50(const block_q8_0* weights, const block_q8_1* input,
                   float* output, void* low_q8, unsigned* arrivals,
                   int tokens, int prefetch, hipStream_t stream) {
#define RUN_HC50(N, D) hc50::down_silu<N, D><<<80, 128, 0, stream>>>(weights, input, output, low_q8, arrivals)
    if (prefetch == 4 && tokens == 2) RUN_HC50(2,4);
    else if (prefetch == 4 && tokens == 3) RUN_HC50(3,4);
    else switch (tokens) {
        case 1: RUN_HC50(1,2); break;
        case 2: RUN_HC50(2,2); break;
        case 3: RUN_HC50(3,2); break;
        case 4: RUN_HC50(4,2); break;
        case 5: RUN_HC50(5,2); break;
        case 6: RUN_HC50(6,2); break;
        case 7: RUN_HC50(7,2); break;
        case 8: RUN_HC50(8,2); break;
    }
#undef RUN_HC50
}
}  // namespace qfn_mmq
