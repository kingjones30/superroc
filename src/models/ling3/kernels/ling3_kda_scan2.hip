// Prompt-pass delta-rule scan with the key axis spread over lanes.
//
// The reference scan_kernel runs one 128-thread block per (head, seq): every
// thread owns one value column of S and re-reads all 128 keys per token.
//
// This file spreads the key axis (128) over the lanes of each wave. One block
// = one head and 16 value columns (8 lanes x 16 rows) or 8 value columns
// (16 lanes x 8 rows): 4 waves; a wave holds 4 columns of 8 lanes (or 2 of
// 16); a lane holds 16 (or 8) CONSECUTIVE key rows of its column (S as
// float4s), so k, q and eg come as float4 vector loads, with no shared memory
// and no barrier. Per token: kv = sum over the lane's rows of eg * S * k,
// group sum by unconditional up-sweep shuffles plus one unconditional
// broadcast of lane 0's sum (every lane needs kv for its own S update;
// never a shuffle inside a ternary or a divergent if); delta = (v[col] -
// kv) * beta; S = eg * S + k * delta; acc = sum S * q, up-sweep only (only
// lane 0 consumes acc), lane 0 of the column writes out. The next token's
// k / q / eg are loaded before the arithmetic of the current one.
//
// eg = expf(g1) is computed once per (head, key, token) in gate_kernel's
// output (kda_gate_beta's exp_out flag), so this scan does no expf. The old
// scan keeps getting g1.

#include "ling3_kda.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

namespace ling3 {

namespace {

// Sum x over the lane's column group (kLanes consecutive lanes) by
// unconditional full-wave shuffles. Out-of-group lanes read into lanes whose
// partials are never consumed again (steps only narrow into lane 0's group),
// so no mask and no branch is needed, at wavefront 32 or 64.
template <int kLanes>
__device__ __forceinline__ float scan2_group_up(float x) {
#pragma unroll
    for (int off = kLanes / 2; off > 0; off >>= 1) {
        x += __shfl_down(x, off);
    }
    return x;
}

// Full group sum in EVERY lane: the up-sweep leaves the true sum in lane 0
// of the group only, but every lane needs kv for its own S update (delta).
// One unconditional broadcast of lane 0's value (no ternary, no divergent
// branch; the source is pure lane arithmetic). Width 32: every column group
// sits inside one 32-lane segment at wavefront 32 or 64.
template <int kLanes>
__device__ __forceinline__ float scan2_group_sum(float x, int lin) {
    x = scan2_group_up<kLanes>(x);
    const int base = (lin / kLanes) * kLanes;
    x = __shfl(x, base, 32);
    return x;
}

// kTile 0 = 8 lanes x 16 rows, kTile 1 = 16 lanes x 8 rows. A single int
// template parameter keeps hipLaunchKernelGGL's argument list comma-free;
// the width selection is compile-time (no runtime branch, no shuffle inside
// any conditional).
template <int kTile>
static __global__ void scan2_kernel(const float* __restrict__ q,
                                    const float* __restrict__ k,
                                    const float* __restrict__ eg,
                                    const float* __restrict__ v,
                                    const float* __restrict__ beta,
                                    float* __restrict__ out,
                                    float* __restrict__ ssm_state,
                                    int n_head, int n_tokens, int n_seqs,
                                    float scale, int64_t q_tok, int64_t q_seq,
                                    int64_t v_tok, int64_t v_seq,
                                    int64_t b_tok, int64_t b_seq,
                                    int64_t o_tok, int64_t o_seq) {
    constexpr int HD = 128;
    constexpr int kLanes = kTile == 0 ? 8 : 16;
    constexpr int kRows = kTile == 0 ? 16 : 8;
    static_assert(kLanes * kRows == HD, "one lane-group covers all 128 keys");
    static_assert(kRows % 4 == 0, "key rows come as float4");
    constexpr int kColsPerWave = 32 / kLanes;
    constexpr int kColsPerBlock = 4 * kColsPerWave;
    constexpr int kVecs = kRows / 4;

    const int h = (int)blockIdx.x;
    const int col_base = (int)blockIdx.y * kColsPerBlock;
    const int wave = (int)threadIdx.x >> 5;
    const int lin = (int)threadIdx.x & 31;
    const int col_in_wave = lin / kLanes;
    const int lane = lin % kLanes;
    const int col = wave * kColsPerWave + col_in_wave;
    const int j = col_base + col;  // value channel of this column
    const int64_t chan = (int64_t)h * HD;

    for (int s = 0; s < n_seqs; ++s) {
        float* srow = ssm_state + (((int64_t)s * n_head + h) * HD + j) * HD;
        float4 S[kVecs];
#pragma unroll
        for (int r = 0; r < kVecs; ++r) {
            S[r] = ((const float4*)(srow + (int64_t)lane * kRows))[r];
        }

        // Token 0's vectors before the loop; each iteration loads token
        // t + 1 first, then runs token t's arithmetic on the current set.
        float4 kc[kVecs], qc[kVecs], ec[kVecs];
        {
            const float* krow =
                k + chan + (int64_t)s * q_seq;
            const float* qrow =
                q + chan + (int64_t)s * q_seq;
            const float* grow =
                eg + chan + (int64_t)s * q_seq;
#pragma unroll
            for (int r = 0; r < kVecs; ++r) {
                kc[r] = ((const float4*)(krow + (int64_t)lane * kRows))[r];
                qc[r] = ((const float4*)(qrow + (int64_t)lane * kRows))[r];
                ec[r] = ((const float4*)(grow + (int64_t)lane * kRows))[r];
            }
        }

        for (int t = 0; t < n_tokens; ++t) {
            float4 kn[kVecs], qn[kVecs], en[kVecs];
            if (t + 1 < n_tokens) {
                const float* krow =
                    k + chan + (int64_t)(t + 1) * q_tok + (int64_t)s * q_seq;
                const float* qrow =
                    q + chan + (int64_t)(t + 1) * q_tok + (int64_t)s * q_seq;
                const float* grow =
                    eg + chan + (int64_t)(t + 1) * q_tok + (int64_t)s * q_seq;
#pragma unroll
                for (int r = 0; r < kVecs; ++r) {
                    kn[r] = ((const float4*)(krow + (int64_t)lane * kRows))[r];
                    qn[r] = ((const float4*)(qrow + (int64_t)lane * kRows))[r];
                    en[r] = ((const float4*)(grow + (int64_t)lane * kRows))[r];
                }
            }

            const float beta_val =
                beta[h + (int64_t)t * b_tok + (int64_t)s * b_seq];
            const float vv =
                v[chan + j + (int64_t)t * v_tok + (int64_t)s * v_seq];

            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < kVecs; ++r) {
                kv += ec[r].x * S[r].x * kc[r].x + ec[r].y * S[r].y * kc[r].y +
                      ec[r].z * S[r].z * kc[r].z + ec[r].w * S[r].w * kc[r].w;
            }
            kv = scan2_group_sum<kLanes>(kv, lin);

            const float delta = (vv - kv) * beta_val;

            float acc = 0.0f;
#pragma unroll
            for (int r = 0; r < kVecs; ++r) {
                S[r].x = ec[r].x * S[r].x + kc[r].x * delta;
                S[r].y = ec[r].y * S[r].y + kc[r].y * delta;
                S[r].z = ec[r].z * S[r].z + kc[r].z * delta;
                S[r].w = ec[r].w * S[r].w + kc[r].w * delta;
                acc += S[r].x * qc[r].x + S[r].y * qc[r].y +
                       S[r].z * qc[r].z + S[r].w * qc[r].w;
            }
            // Only lane 0 consumes acc (the out write below), so the
            // up-sweep alone suffices here.
            acc = scan2_group_up<kLanes>(acc);

            if (lane == 0) {
                out[chan + j + (int64_t)t * o_tok + (int64_t)s * o_seq] =
                    acc * scale;
            }

            if (t + 1 < n_tokens) {
#pragma unroll
                for (int r = 0; r < kVecs; ++r) {
                    kc[r] = kn[r];
                    qc[r] = qn[r];
                    ec[r] = en[r];
                }
            }
        }

#pragma unroll
        for (int r = 0; r < kVecs; ++r) {
            ((float4*)(srow + (int64_t)lane * kRows))[r] = S[r];
        }
    }
}

}  // namespace

// tile 0 = 8 lanes x 16 rows (grid y = 8 per head); tile 1 = 16 lanes x 8
// rows (grid y = 16 per head). Block is always 128 threads (4 waves).
// n_seqs loops inside so the grid matches the step text at batch 1.
void kda_scan2(int tile, const KdaShape& sh, const KdaScalars& sc,
               const ViewC& q, const ViewC& k, const ViewC& eg, const ViewC& v,
               const ViewC& beta, const View& out, float* ssm_state,
               int n_tokens, int n_seqs, hipStream_t stream) {
    if (sh.head_dim != 128) {
        std::fprintf(stderr, "ling3_kda_scan2: head_dim == 128 required, got %d\n",
                     sh.head_dim);
        abort();
    }
    const float scale =
        sc.qk_scale != 0.0f ? sc.qk_scale : 1.0f / sqrtf(128.0f);
    if (tile == 0) {
        const dim3 grid(sh.n_head, 8);
        hipLaunchKernelGGL(scan2_kernel<0>, grid, 128, 0, stream, q.p, k.p,
                           eg.p, v.p, beta.p, out.p, ssm_state, sh.n_head,
                           n_tokens, n_seqs, scale, q.s_tok, q.s_seq, v.s_tok,
                           v.s_seq, beta.s_tok, beta.s_seq, out.s_tok,
                           out.s_seq);
    } else {
        const dim3 grid(sh.n_head, 16);
        hipLaunchKernelGGL(scan2_kernel<1>, grid, 128, 0, stream, q.p, k.p,
                           eg.p, v.p, beta.p, out.p, ssm_state, sh.n_head,
                           n_tokens, n_seqs, scale, q.s_tok, q.s_seq, v.s_tok,
                           v.s_seq, beta.s_tok, beta.s_seq, out.s_tok,
                           out.s_seq);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "ling3_kda_scan2: launch failed: %s\n",
                     hipGetErrorString(err));
        abort();
    }
}

}  // namespace ling3
