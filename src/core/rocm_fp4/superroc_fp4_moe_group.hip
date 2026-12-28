// superroc_fp4_moe_group.hip — the MoE expert grouping ON THE DEVICE.
//
// WHY THIS EXISTS. In ForwardBatch (rocm_backend.cpp) every MoE layer, every 512-token
// chunk, did:
//
//     superroc_fp4_route_batch(...)                  // device
//     hipMemcpy D2H ids, wts, rc              // three blocking copies -> drains the GPU
//     a host counting sort by expert, the kMoeGroupCap sub-group split, the 16-aligned
//       tile prefix, and the slot->destination map               // all on the CPU
//     hipMemcpy H2D slot_tok, slot_w, token_slots, grp_e, grp_off, grp_cnt, grp_zp,
//       slot_dest                                                 // eight more copies
//     superroc_fp4_wmma_gemm_grp / superroc_fp4_gemm_grp
//
// Eleven transfers and one full drain, per MoE layer, per chunk. One profile
// has `route` at 145-163 ms per chunk; that is what this file is aimed at.
//
// WHAT THIS DOES. The whole sort is reproduced on the device, in the SAME order, by the SAME
// algorithm -- so the grouped GEMM computes bit-identical results. Not "an equivalent
// grouping": the counting sort's stability (token order inside an expert) is part of the
// contract, because superroc_fp4_slot_gather_sum folds a token's slots in slot order.
//
// The algorithm, copied from the host it replaces, one for one:
//
//     counts[e+1]++                    for every slot j, in slot order
//     counts[e+1] += counts[e]         prefix
//     fill[e] = counts[e]
//     for i, for s: j = i*kMaxExperts + s
//         p = fill[hid[j]]++
//         slot_tok[p] = i ; slot_w[p] = hw[j] ; token_slots[j] = p
//     for e: for o in 0..c_e step cap:  grp_e/off/cnt += (e, counts[e]+o, min(c_e-o, cap))
//     grp_zp[gi] = tile_acc ; tile_acc += (grp_cnt[gi] + 15) / 16 ; grp_zp[n_groups] = tile_acc
//     for gi, for c: slot_dest[goff+c] = ((zp[gi] + (c >> 4)) << 4) | (c & 15)
//
// The serial body below is the oracle: SUPERROC_FP4_MOE_GROUP_SERIAL=1
// launches it, and the parallel kernel calls it for rc / id / group-cap errors so
// those partial writes stay byte-identical. The default kernel is parallel. Rank
// is counts[e] + #{j' < j : ids[j'] == e}, which is the stable counting sort.
// Tile-count atomics only add 1s; their order does not change the sum. The lane
// scan that places each slot walks increasing j, so it does not use atomics.
//
// BOUNDS DISCIPLINE. Every size is
// derived from the same constants the caller sized the buffers with, and every index the
// kernel forms is checked against them on the host before the launch, in
// superroc_fp4_moe_group_batch. A slot id outside [0, n_expert) sets the status word instead of
// indexing, and the caller turns that into a loud failure -- exactly what the host loop it
// replaces did with `return fail("router id out of range...")`.

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <cstdlib>

#include "src/core/hip/prompt_router.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/env.hpp"
namespace superroc_fp4_ks {

// ---------------------------------------------------------------------------
// The ROUTER LOGITS kernel, tiled over tokens.
//
// Measured, both engines on the same 13.8K prompt: k_route_batch_logits costs
// 3.39 ms per call x 1,080 calls = 3.66 s -- 5.1 % of superroc's prefill, and 13.3x the fork's
// router (276 ms). That is ~136 ms of the ~155 ms `route` section per 512-token chunk.
//
// WHY IT IS SLOW, exactly. The old kernel is <<<n_expert, n_tokens>>>, 64 threads: one CTA
// per (expert, token) PAIR, and every CTA walks the whole k = 2048 of BOTH the activation row
// and the gate row. So a chunk reads n_expert x n_tokens x k floats where its inputs are only
// n_tokens x k + n_expert x k. 479 x 512 x 2048 x 4 B is about 2.0 GB of loads for
// 8 MB of input -- roughly 250x the minimum -- which is why one matvec costs 3.39 ms.
//
// WHAT THIS DOES. One CTA per (expert, tile of SUPERROC_FP4_LS1_ROUTE_TY tokens). The gate row is read
// ONCE per CTA instead of once per token, and each load it serves feeds SUPERROC_FP4_LS1_ROUTE_TY
// accumulators. x is still touched per (expert, token), but all of x for a chunk is 3.9 MB
// and stays resident in L2, so DRAM traffic falls by about two orders of magnitude and what
// remains is L2 traffic.
//
// BIT-IDENTICAL, as a design constraint rather than a hope. The old per-row order was:
// lane t accumulates row[t + 64j] * x[t + 64j] for increasing j, then a binary tree
// off = 32, 16, 8, 4, 2, 1 over 64 lanes. This keeps BOTH exactly -- blockDim.x is still
// the lane index, the strided accumulation is still in increasing j for the same lane, the
// tree is the same. Only the set of (expert, token) pairs one CTA serves changed, which
// touches no arithmetic. Ling has a router near-tie at block 2 that flips on a 1-ulp change,
// so "close enough" is not a standard worth shipping against.

// Tokens per CTA tile. 8 puts the reduction LDS at 2 KiB and gives the gate row eight uses
// per load; the measured spread was 4 / 8 / 16.
enum { SUPERROC_FP4_LS1_ROUTE_TY = 2 };

__global__ void superroc_fp4_k_route_logits_tiled(const float * __restrict__ x,
                                     const float * __restrict__ gate,
                                     int k, int n_expert, int n_tokens,
                                     int ty, float * __restrict__ logits) {
    const int e = blockIdx.x;
    const int t0 = blockIdx.y * ty;
    const int lane = (int) threadIdx.x;
    const float * row = gate + (size_t) e * (size_t) k;

    int nhere = n_tokens - t0;
    if (nhere > ty) {
        nhere = ty;
    }
    if (nhere <= 0) {
        return;
    }
    float acc[SUPERROC_FP4_LS1_ROUTE_TY];
    for (int u = 0; u < ty; ++u) {
        acc[u] = 0.f;
    }
    // The same lane -> element assignment as before (i = lane, lane + 64, ...), so each
    // lane's partials are bit-identical to the old kernel's; only ty of them at a time.
    for (int i = lane; i < k; i += 64) {
        const float g = row[i];
        for (int u = 0; u < nhere; ++u) {
            acc[u] += g * x[(size_t) (t0 + u) * (size_t) k + (size_t) i];
        }
    }

    // The same 64-lane tree, once per token in the tile.
    __shared__ float red[SUPERROC_FP4_LS1_ROUTE_TY][64];
    for (int u = 0; u < nhere; ++u) {
        red[u][lane] = acc[u];
    }
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (lane < off) {
            for (int u = 0; u < nhere; ++u) {
                red[u][lane] += red[u][lane + off];
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        for (int u = 0; u < nhere; ++u) {
            logits[(size_t) (t0 + u) * (size_t) n_expert + (size_t) e] = red[u][0];
        }
    }
}

// ---------------------------------------------------------------------------
// The router logits as a real 2D register-tiled GEMM.
//
// Measurement proved the bit-identical rewrites cannot win:
// k_route_batch_logits is LATENCY-bound, and keeping its per-row dot
// order is exactly what forbids the fix.
// The router's accumulation order MAY change -- superroc's order is arbitrary
// (the fork's differs) and the block-2 near-tie moving is a numerics change
// like any other, so the numerics gates decide, not byte-identity.
//
// THE PROBLEM. logits[t][e] = sum_i x[t][i] * gate[e][i] for t in [0,T), e in [0,E),
// i in [0,K). At Ling's shape that is 512 x 512 x 2048 = 1.07 GFLOP per MoE layer per chunk,
// ~0.2 ms even at 5 TFLOP/s. The old kernel spends 3.39 ms.
//
// WHY THE OLD ONE IS SLOW, restated because it drives the design: it was one CTA per
// (expert, token) PAIR with 64 threads and a 64-deep LDS tree, so it read n_expert x
// n_tokens x k floats where the inputs are n_tokens x k + n_expert x k -- about 2.0 GB of
// loads for 8 MB of input -- and cutting the CTA count to amortise the gate row
// made it worse, because the problem is latency and parallelism, not traffic.
//
// THE DESIGN. Each CTA owns a BM(experts) x BN(tokens) output tile and marches over K in
// BK-deep steps, staging an x tile and a gate tile in LDS and keeping a REG_T x REG_T register
// tile per thread. Every gate element loaded is reused across BN tokens and every activation
// element across BM experts, so the traffic is the GEMM's, not n_expert x n_tokens times it.
// That keeps the CTA count at ceil(E/BM) x ceil(T/BN) = 128 here -- high enough to hide
// latency, which is what the 1D tiling destroyed.
//
// DETERMINISTIC. One fixed order -- k ascending, tiles in ascending k -- no atomics, no
// cross-CTA reduction, and each output element is written by exactly one thread. Two runs on the
// same input give the same bits, which the unit test checks as well as comparing against the
// kernel it replaces.
//
// ACCUMULATE in fp32 on both operands: the gate matrix is stored F32 ([n_expert, k] as
// ggml {k, n_expert}), so there is no f16 decision to make. Doing the multiply in f16 to reach
// the WMMA path would change the numerics a second time for no measured gain yet.

enum {
    SUPERROC_FP4_LS1_RG_BM = 64,     // experts per CTA
    SUPERROC_FP4_LS1_RG_BN = 32,     // tokens per CTA
    SUPERROC_FP4_LS1_RG_BK = 32,     // K per step
    SUPERROC_FP4_LS1_RG_RT = 4,      // register tile per thread, RT x RT
    SUPERROC_FP4_LS1_RG_THREADS = (SUPERROC_FP4_LS1_RG_BM * SUPERROC_FP4_LS1_RG_BN) / (SUPERROC_FP4_LS1_RG_RT * SUPERROC_FP4_LS1_RG_RT)   // 128
};

__global__ void superroc_fp4_k_route_logits_gemm(const float * __restrict__ x,
                                   const float * __restrict__ gate,
                                   int K, int E, int T, float * __restrict__ logits) {
    // LDS: one x tile (BN x BK) and one gate tile (BM x BK).
    __shared__ float xs[SUPERROC_FP4_LS1_RG_BN][SUPERROC_FP4_LS1_RG_BK];
    __shared__ float gs[SUPERROC_FP4_LS1_RG_BM][SUPERROC_FP4_LS1_RG_BK];

    const int e0 = blockIdx.x * SUPERROC_FP4_LS1_RG_BM;   // expert tile
    const int t0 = blockIdx.y * SUPERROC_FP4_LS1_RG_BN;   // token tile
    const int tid = (int) threadIdx.x;

    // Which RT x RT sub-tile this thread owns. A simple 2D split, fixed and identical on
    // every launch -- no swizzle, no atomics, nothing that could make a run differ.
    float acc[SUPERROC_FP4_LS1_RG_RT][SUPERROC_FP4_LS1_RG_RT];
#pragma unroll
    for (int a = 0; a < SUPERROC_FP4_LS1_RG_RT; ++a) {
#pragma unroll
        for (int b = 0; b < SUPERROC_FP4_LS1_RG_RT; ++b) {
            acc[a][b] = 0.f;
        }
    }

    // Thread -> (expert row, token col) within the tile. 128 threads, 64 experts, 32 tokens:
    // thread `tid` covers expert rows tid/8 .. tid/8+3 and token cols (tid%8)*4 .. +3.
    const int e_loc = (tid / (SUPERROC_FP4_LS1_RG_BN / SUPERROC_FP4_LS1_RG_RT)) * SUPERROC_FP4_LS1_RG_RT;
    const int t_loc = (tid % (SUPERROC_FP4_LS1_RG_BN / SUPERROC_FP4_LS1_RG_RT)) * SUPERROC_FP4_LS1_RG_RT;

    for (int k0 = 0; k0 < K; k0 += SUPERROC_FP4_LS1_RG_BK) {
        __syncthreads();
        for (int idx = tid; idx < SUPERROC_FP4_LS1_RG_BN * SUPERROC_FP4_LS1_RG_BK; idx += SUPERROC_FP4_LS1_RG_THREADS) {
            const int r = idx / SUPERROC_FP4_LS1_RG_BK;
            const int c = idx - r * SUPERROC_FP4_LS1_RG_BK;
            const int t = t0 + r;
            xs[r][c] = (t < T) ? x[(size_t) t * K + (size_t) k0 + c] : 0.f;
        }
        for (int idx = tid; idx < SUPERROC_FP4_LS1_RG_BM * SUPERROC_FP4_LS1_RG_BK; idx += SUPERROC_FP4_LS1_RG_THREADS) {
            const int r = idx / SUPERROC_FP4_LS1_RG_BK;
            const int c = idx - r * SUPERROC_FP4_LS1_RG_BK;
            const int e = e0 + r;
            gs[r][c] = (e < E) ? gate[(size_t) e * K + (size_t) k0 + c] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < SUPERROC_FP4_LS1_RG_BK; ++c) {
            float gv[SUPERROC_FP4_LS1_RG_RT];
            float xv[SUPERROC_FP4_LS1_RG_RT];
#pragma unroll
            for (int a = 0; a < SUPERROC_FP4_LS1_RG_RT; ++a) {
                gv[a] = gs[e_loc + a][c];
            }
#pragma unroll
            for (int b = 0; b < SUPERROC_FP4_LS1_RG_RT; ++b) {
                xv[b] = xs[t_loc + b][c];
            }
#pragma unroll
            for (int a = 0; a < SUPERROC_FP4_LS1_RG_RT; ++a) {
#pragma unroll
                for (int b = 0; b < SUPERROC_FP4_LS1_RG_RT; ++b) {
                    acc[a][b] += gv[a] * xv[b];
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < SUPERROC_FP4_LS1_RG_RT; ++a) {
        const int e = e0 + e_loc + a;
        if (e >= E) {
            continue;
        }
#pragma unroll
        for (int b = 0; b < SUPERROC_FP4_LS1_RG_RT; ++b) {
            const int t = t0 + t_loc + b;
            if (t >= T) {
                continue;
            }
            logits[(size_t) t * E + e] = acc[a][b];
        }
    }
}


// The router logits GEMM that superroc_fp4_route_logits_gemm_launch runs.
// Tile: 64 experts x 64 tokens, K step 32, 128 threads, each thread an 8x4
// register tile, float4 along K. One LDS buffer, padded float4 stride (8+1)
// so a warp's token rows do not all hit one bank. No atomics, k ascending,
// each output written by exactly one thread.
//
// Measured (route_bench2, 20 CU, T=512 E=512 K=2560, narrow weights):
// median 440.8 us vs superroc_fp4_k_route_logits_gemm 1041.4 us (2.36x), nondet=0,
// top-8 picks moved 0/4096, max_abs 5.48e-6. rocBLAS on the same buffers was
// 505 us.
//
// Index audit. Host rejects K that is not a multiple of 32, and null/non-positive
// extents. Inside the kernel:
//   tid in [0, 128). te = tid/16 in [0, 8), tt = tid%16 in [0, 16).
//   e_loc = te*8 in [0, 64), t_loc = tt*4 in [0, 64).
//   a in [0, 8) and b in [0, 4), so e_loc+a < 64 and t_loc+b < 64. Those are
//   the only shared-memory rows this thread reads.
//   Load: p in [0, 4), i = tid + p*128 covers [0, 512) once.
//   Gate float4s in the tile: 64*8 = 512, so e = i/8 < 64 and k4 = i%8 < 8.
//   Token float4s: the same cover. k0 = kt*32 with kt < K/32, so
//   k0 + k4*4 + 3 <= k0 + 31 < k0 + 32 <= K. A global load happens only when
//   the expert (ee = e0+e) or token (tok = t0+t) is in range; otherwise the
//   float4 stored to LDS is zero. The store writes logits[t*E + e] only when
//   both t < T and e < E.
__global__ void superroc_fp4_k_route_logits_lv2(const float* __restrict__ x, const float* __restrict__ gate,
                                   int K, int E, int T, float* __restrict__ logits) {
    constexpr int BM = 64, BN = 64, BK = 32, TM = 8, TN = 4;
    constexpr int THREADS = (BM / TM) * (BN / TN);  // 128
    constexpr int K4 = BK / 4;                      // 8
    constexpr int K4P = K4 + 1;                     // 9, odd: avoids a 32-bank clash
    constexpr int NG = (BM * K4) / THREADS;         // 4
    constexpr int NX = (BN * K4) / THREADS;         // 4
    static_assert(THREADS == 128 && NG == 4 && NX == 4, "lv2 tile");

    union Sm {
        struct {
            float4 sG[BM][K4P];
            float4 sX[BN][K4P];
        } in;
        float sC[BN][BM];
    };
    __shared__ __align__(16) Sm sm;

    const int tid = (int)threadIdx.x;
    const int e0 = (int)blockIdx.x * BM;
    const int t0 = (int)blockIdx.y * BN;
    const int te = tid / (BN / TN);
    const int tt = tid % (BN / TN);
    const int e_loc = te * TM;
    const int t_loc = tt * TN;

    float acc[TM][TN];
#pragma unroll
    for (int a = 0; a < TM; ++a)
#pragma unroll
        for (int b = 0; b < TN; ++b) acc[a][b] = 0.f;

    auto load_regs = [&](float4 greg[NG], float4 xreg[NX], int k0) {
#pragma unroll
        for (int p = 0; p < NG; ++p) {
            const int i = tid + p * THREADS;
            const int e = i / K4;
            const int k4 = i - e * K4;
            const int ee = e0 + e;
            greg[p] = (ee < E) ? *reinterpret_cast<const float4*>(
                                     gate + ((size_t)ee * (size_t)K + (size_t)k0 + (size_t)k4 * 4))
                               : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int p = 0; p < NX; ++p) {
            const int i = tid + p * THREADS;
            const int t = i / K4;
            const int k4 = i - t * K4;
            const int tok = t0 + t;
            xreg[p] = (tok < T) ? *reinterpret_cast<const float4*>(
                                      x + ((size_t)tok * (size_t)K + (size_t)k0 + (size_t)k4 * 4))
                                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_smem = [&](float4 greg[NG], float4 xreg[NX]) {
#pragma unroll
        for (int p = 0; p < NG; ++p) {
            const int i = tid + p * THREADS;
            const int e = i / K4;
            const int k4 = i - e * K4;
            sm.in.sG[e][k4] = greg[p];
        }
#pragma unroll
        for (int p = 0; p < NX; ++p) {
            const int i = tid + p * THREADS;
            const int t = i / K4;
            const int k4 = i - t * K4;
            sm.in.sX[t][k4] = xreg[p];
        }
    };
    auto compute = [&]() {
#pragma unroll
        for (int k4 = 0; k4 < K4; ++k4) {
            float4 gv[TM];
            float4 xv[TN];
#pragma unroll
            for (int a = 0; a < TM; ++a) gv[a] = sm.in.sG[e_loc + a][k4];
#pragma unroll
            for (int b = 0; b < TN; ++b) xv[b] = sm.in.sX[t_loc + b][k4];
#pragma unroll
            for (int a = 0; a < TM; ++a)
#pragma unroll
                for (int b = 0; b < TN; ++b) {
                    acc[a][b] = fmaf(gv[a].x, xv[b].x, acc[a][b]);
                    acc[a][b] = fmaf(gv[a].y, xv[b].y, acc[a][b]);
                    acc[a][b] = fmaf(gv[a].z, xv[b].z, acc[a][b]);
                    acc[a][b] = fmaf(gv[a].w, xv[b].w, acc[a][b]);
                }
        }
    };

    const int ntiles = K / BK;
    for (int kt = 0; kt < ntiles; ++kt) {
        float4 greg[NG], xreg[NX];
        load_regs(greg, xreg, kt * BK);
        store_smem(greg, xreg);
        __syncthreads();
        compute();
        __syncthreads();
    }

#pragma unroll
    for (int a = 0; a < TM; ++a) {
        const int e = e0 + e_loc + a;
        if (e >= E) continue;
#pragma unroll
        for (int b = 0; b < TN; ++b) {
            const int t = t0 + t_loc + b;
            if (t >= T) continue;
            logits[(size_t)t * (size_t)E + e] = acc[a][b];
        }
    }
}

extern "C" {

// Header word layout, shared with the caller.
enum {
    SUPERROC_FP4_LS1_HDR_NGROUPS = 0,
    SUPERROC_FP4_LS1_HDR_MAXCNT = 1,
    SUPERROC_FP4_LS1_HDR_TILES = 2,
    SUPERROC_FP4_LS1_HDR_STATUS = 3,
    SUPERROC_FP4_LS1_HDR_WORDS = 4
};

// scratch_counts: n_expert + 1 ints (the counting-sort histogram and its prefix)
// scratch_fill:   n_expert ints
// Both grow on demand and are never freed until process exit, like the other kernels'
// scratch in this tree.
static int * g_scratch = nullptr;
static int g_scratch_words = 0;
static int g_counts_n = 0;

__device__ __noinline__ void moe_group_serial(const int * ids, const float * wts, const int * rc_in,
                            int n, int kMaxExperts, int n_used, int n_expert,
                            int group_cap, int grp_capacity, int slots,
                            int * slot_tok, float * slot_w, int * token_slots,
                            int * grp_e, int * grp_off, int * grp_cnt,
                            int * grp_zp, int * slot_dest,
                            int * counts, int * fill, int * hdr) {
    // STATUS starts OK and is only ever set, never cleared, so an error is sticky.
    hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_OK;

    // The router's own per-token status, exactly as the host loop re-read it per token.
    for (int i = 0; i < n; ++i) {
        if (rc_in != nullptr && rc_in[i] != SUPERROC_FP4_OK) {
            hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
            return;
        }
    }

    // Histogram, slot order.
    for (int e = 0; e <= n_expert; ++e) {
        counts[e] = 0;
    }
    for (int e = 0; e < n_expert; ++e) {
        fill[e] = 0;
    }
    for (int j = 0; j < slots; ++j) {
        const int e = ids[j];
        if (e < 0 || e >= n_expert) {
            // The host returned fail("router id out of range") here. Same outcome, no
            // out-of-bounds write, and the caller still fails loudly.
            hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
            return;
        }
        counts[e + 1]++;
    }
    // Exclusive prefix, then the fill cursors.
    for (int e = 0; e < n_expert; ++e) {
        counts[e + 1] += counts[e];
        fill[e] = counts[e];
    }
    // The stable scatter. j ascends, so inside one expert the slots keep token order --
    // that is the property superroc_fp4_slot_gather_sum depends on.
    for (int i = 0; i < n; ++i) {
        for (int s = 0; s < kMaxExperts; ++s) {
            const int j = i * kMaxExperts + s;
            if (j >= slots) {
                break;
            }
            const int p = fill[ids[j]]++;
            slot_tok[p] = i;
            slot_w[p] = wts[j];
            token_slots[j] = p;
        }
    }

    // Sub-group capping, then the 16-aligned tile prefix.
    int n_groups = 0;
    int max_cnt = 0;
    int tile_acc = 0;
    for (int e = 0; e < n_expert; ++e) {
        const int c = counts[e + 1] - counts[e];
        for (int o = 0; o < c; o += group_cap) {
            const int take = (c - o) < group_cap ? (c - o) : group_cap;
            if (n_groups >= grp_capacity) {
                hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
                return;
            }
            grp_e[n_groups] = e;
            grp_off[n_groups] = counts[e] + o;
            grp_cnt[n_groups] = take;
            grp_zp[n_groups] = tile_acc;
            tile_acc += (take + 15) / 16;
            if (take > max_cnt) {
                max_cnt = take;
            }
            ++n_groups;
        }
    }
    grp_zp[n_groups] = tile_acc;

    // Slot -> destination, group by group.
    for (int gi = 0; gi < n_groups; ++gi) {
        const int base = grp_zp[gi];
        const int goff = grp_off[gi];
        const int gcnt = grp_cnt[gi];
        for (int c = 0; c < gcnt; ++c) {
            const int d = goff + c;
            if (d >= 0 && d < slots) {
                slot_dest[d] = ((base + (c >> 4)) << 4) | (c & 15);
            }
        }
    }

    hdr[SUPERROC_FP4_LS1_HDR_NGROUPS] = n_groups;
    hdr[SUPERROC_FP4_LS1_HDR_MAXCNT] = max_cnt;
    hdr[SUPERROC_FP4_LS1_HDR_TILES] = tile_acc;
}

__global__ void superroc_fp4_k_moe_group_serial(const int * ids, const float * wts, const int * rc_in,
                                   int n, int kMaxExperts, int n_used, int n_expert,
                                   int group_cap, int grp_capacity, int slots,
                                   int * slot_tok, float * slot_w, int * token_slots,
                                   int * grp_e, int * grp_off, int * grp_cnt,
                                   int * grp_zp, int * slot_dest,
                                   int * counts, int * fill, int * hdr) {
    if ((int)threadIdx.x == 0) {
        moe_group_serial(ids, wts, rc_in, n, kMaxExperts, n_used, n_expert,
                         group_cap, grp_capacity, slots,
                         slot_tok, slot_w, token_slots,
                         grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
                         counts, fill, hdr);
    }
}


__global__ void superroc_fp4_k_moe_group_parallel(const int * ids, const float * wts, const int * rc_in,
                     int n, int kMaxExperts, int n_used, int n_expert,
                     int group_cap, int grp_capacity, int slots,
                     int * slot_tok, float * slot_w, int * token_slots,
                     int * grp_e, int * grp_off, int * grp_cnt,
                     int * grp_zp, int * slot_dest,
                     int * counts, int * fill, int * hdr) {
    const int tx = (int)threadIdx.x;
    const int NG = 8;
    const int LANES = 32;
    const int SPR = NG * LANES; // 256
    (void)n_used;

    extern __shared__ int sm[];
    int * ids_all = sm;
    int * tot = ids_all + slots;
    int * cursor = tot + n_expert;
    int * round_count = cursor + n_expert;          // [NG][n_expert]
    int * round_total = round_count + NG * n_expert;
    int * ids_tile = round_total + n_expert;        // SPR

    __shared__ int err;
    __shared__ int do_serial;
    __shared__ int n_groups_s;

    // blockDim is part of the rank mapping (8 groups of 32). Anything else
    // would be a silent wrong answer; the serial body is the oracle.
    if (blockDim.x != 256) {
        if (tx == 0) {
            moe_group_serial(ids, wts, rc_in, n, kMaxExperts, n_used, n_expert,
                             group_cap, grp_capacity, slots,
                             slot_tok, slot_w, token_slots,
                             grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
                             counts, fill, hdr);
        }
        return;
    }

    if (tx == 0) {
        err = 0;
        do_serial = 0;
        hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_OK;
    }
    __syncthreads();

    if (rc_in != nullptr) {
        for (int i = tx; i < n; i += blockDim.x) {
            if (rc_in[i] != SUPERROC_FP4_OK) {
                atomicExch(&err, 1);
            }
        }
    }
    __syncthreads();
    if (err) {
        if (tx == 0) {
            moe_group_serial(ids, wts, rc_in, n, kMaxExperts, n_used, n_expert,
                             group_cap, grp_capacity, slots,
                             slot_tok, slot_w, token_slots,
                             grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
                             counts, fill, hdr);
        }
        return;
    }

    for (int j = tx; j < slots; j += blockDim.x) {
        const int e = ids[j];
        if (e < 0 || e >= n_expert) {
            atomicExch(&err, 1);
        } else {
            ids_all[j] = e;
        }
    }
    __syncthreads();
    if (err) {
        if (tx == 0) {
            moe_group_serial(ids, wts, rc_in, n, kMaxExperts, n_used, n_expert,
                             group_cap, grp_capacity, slots,
                             slot_tok, slot_w, token_slots,
                             grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
                             counts, fill, hdr);
        }
        return;
    }

    // Zero first so a missed expert is a wrong count, not a garbage index
    // into the group loop (that would fault the GPU).
    for (int e = tx; e < n_expert; e += blockDim.x) {
        tot[e] = 0;
    }
    __syncthreads();

    // Hot shape (Ling): 512 experts, 256 threads, exactly two experts each.
    // An unrolled shared scan. The general path below covers E not 512 and
    // a slot count that is not a multiple of 8. Skew does not change the
    // trip count.
    if (n_expert == 512 && (slots & 7) == 0) {
        const int e0 = tx;
        const int e1 = tx + 256;
        int c0 = 0, c1 = 0;
        for (int t = 0; t < slots; t += 8) {
            const int i0 = ids_all[t];
            const int i1 = ids_all[t + 1];
            const int i2 = ids_all[t + 2];
            const int i3 = ids_all[t + 3];
            const int i4 = ids_all[t + 4];
            const int i5 = ids_all[t + 5];
            const int i6 = ids_all[t + 6];
            const int i7 = ids_all[t + 7];
            c0 += (i0 == e0) + (i1 == e0) + (i2 == e0) + (i3 == e0)
                + (i4 == e0) + (i5 == e0) + (i6 == e0) + (i7 == e0);
            c1 += (i0 == e1) + (i1 == e1) + (i2 == e1) + (i3 == e1)
                + (i4 == e1) + (i5 == e1) + (i6 == e1) + (i7 == e1);
        }
        tot[e0] = c0;
        tot[e1] = c1;
    } else {
        int mine0 = -1, mine1 = -1, mine2 = -1, mine3 = -1;
        int nm = 0;
        for (int e = tx; e < n_expert; e += blockDim.x) {
            if (nm == 0) mine0 = e;
            else if (nm == 1) mine1 = e;
            else if (nm == 2) mine2 = e;
            else if (nm == 3) mine3 = e;
            else atomicExch(&err, 1);
            ++nm;
        }
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int j = 0; j < slots; ++j) {
            const int id = ids_all[j];
            if (nm > 0 && id == mine0) ++c0;
            if (nm > 1 && id == mine1) ++c1;
            if (nm > 2 && id == mine2) ++c2;
            if (nm > 3 && id == mine3) ++c3;
        }
        if (nm > 0) tot[mine0] = c0;
        if (nm > 1) tot[mine1] = c1;
        if (nm > 2) tot[mine2] = c2;
        if (nm > 3) tot[mine3] = c3;
    }
    __syncthreads();
    if (err) {
        if (tx == 0) {
            moe_group_serial(ids, wts, rc_in, n, kMaxExperts, n_used, n_expert,
                             group_cap, grp_capacity, slots,
                             slot_tok, slot_w, token_slots,
                             grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
                             counts, fill, hdr);
        }
        return;
    }

    if (tx == 0) {
        int acc = 0;
        int needed = 0;
        for (int e = 0; e < n_expert; ++e) {
            const int c = tot[e];
            counts[e] = acc;
            fill[e] = acc + c;
            cursor[e] = acc;
            acc += c;
            if (c > 0) {
                needed += (c + group_cap - 1) / group_cap;
            }
        }
        counts[n_expert] = acc;
        // Strictly more groups than grp_capacity: the serial loop rejects
        // when it is about to write index grp_capacity. Equal fits.
        do_serial = needed > grp_capacity;
    }
    __syncthreads();
    if (do_serial) {
        if (tx == 0) {
            moe_group_serial(ids, wts, rc_in, n, kMaxExperts, n_used, n_expert,
                             group_cap, grp_capacity, slots,
                             slot_tok, slot_w, token_slots,
                             grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
                             counts, fill, hdr);
        }
        return;
    }

    const int group = tx >> 5;
    const int lane = tx & 31;
    (void)ids_tile;
    (void)LANES;
    (void)SPR;
    // 1024 slots per round (8 groups x 128) so a 4096-slot chunk is 4 rounds,
    // not 16. Each lane owns 4 slots in its group: j = group_base + k*32 + lane.
    const int PER = 1024;
    const int GSPAN = 128;
    const int n_rounds = (slots + PER - 1) / PER;
    for (int round = 0; round < n_rounds; ++round) {
        for (int i = tx; i < NG * n_expert; i += blockDim.x) {
            round_count[i] = 0;
        }
        __syncthreads();

        const int group_base = round * PER + group * GSPAN;
        if (group_base < slots) {
            for (int k = 0; k < 4; ++k) {
                const int j = group_base + k * 32 + lane;
                if (j < slots) {
                    atomicAdd(round_count + (group * n_expert + ids_all[j]), 1);
                }
            }
        }
        __syncthreads();

        for (int e = tx; e < n_expert; e += blockDim.x) {
            int run = 0;
            for (int g = 0; g < NG; ++g) {
                const int c = round_count[g * n_expert + e];
                round_count[g * n_expert + e] = run;
                run += c;
            }
            round_total[e] = run;
        }
        __syncthreads();

        if (group_base < slots) {
            for (int k = 0; k < 4; ++k) {
                const int j = group_base + k * 32 + lane;
                if (j >= slots) {
                    continue;
                }
                const int e = ids_all[j];
                int local = 0;
                for (int t = group_base; t < j; ++t) {
                    local += (ids_all[t] == e);
                }
                const int p = cursor[e] + round_count[group * n_expert + e] + local;
                if ((unsigned)p < (unsigned)slots) {
                    slot_tok[p] = j / kMaxExperts;
                    slot_w[p] = wts[j];
                    token_slots[j] = p;
                } else {
                    atomicExch(&err, 1);
                }
            }
        }
        __syncthreads();
        if (err) {
            if (tx == 0) {
                hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
            }
            return;
        }

        for (int e = tx; e < n_expert; e += blockDim.x) {
            cursor[e] += round_total[e];
        }
        __syncthreads();
    }

    if (tx == 0) {
        int n_groups = 0;
        int max_cnt = 0;
        int tile_acc = 0;
        int rejected = 0;
        for (int e = 0; e < n_expert && !rejected; ++e) {
            const int c = counts[e + 1] - counts[e];
            for (int o = 0; o < c; o += group_cap) {
                const int take = (c - o) < group_cap ? (c - o) : group_cap;
                if (n_groups >= grp_capacity) {
                    hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
                    rejected = 1;
                    break;
                }
                grp_e[n_groups] = e;
                grp_off[n_groups] = counts[e] + o;
                grp_cnt[n_groups] = take;
                grp_zp[n_groups] = tile_acc;
                tile_acc += (take + 15) / 16;
                if (take > max_cnt) {
                    max_cnt = take;
                }
                ++n_groups;
            }
        }
        if (!rejected) {
            grp_zp[n_groups] = tile_acc;
            hdr[SUPERROC_FP4_LS1_HDR_NGROUPS] = n_groups;
            hdr[SUPERROC_FP4_LS1_HDR_MAXCNT] = max_cnt;
            hdr[SUPERROC_FP4_LS1_HDR_TILES] = tile_acc;
            hdr[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_OK;
        }
        n_groups_s = rejected ? -1 : n_groups;
    }
    __syncthreads();
    if (n_groups_s < 0) {
        return;
    }
    for (int gi = tx; gi < n_groups_s; gi += blockDim.x) {
        const int base = grp_zp[gi];
        const int goff = grp_off[gi];
        const int gcnt = grp_cnt[gi];
        for (int c = 0; c < gcnt; ++c) {
            const int d = goff + c;
            if (d >= 0 && d < slots) {
                slot_dest[d] = ((base + (c >> 4)) << 4) | (c & 15);
            }
        }
    }
}



/// Launch the tiled router logits. `ty` is clamped to SUPERROC_FP4_LS1_ROUTE_TY on the HOST, so the
/// kernel can trust the LDS it indexes -- every extent the
/// device code touches is checked against the constant it was compiled with, before launch.
int superroc_fp4_route_logits_tiled(const float * x, const float * gate, int k, int n_expert,
                             int n_tokens, int ty, float * logits) {
    if (!x || !gate || !logits || k <= 0 || n_expert <= 0 || n_tokens <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (ty > SUPERROC_FP4_LS1_ROUTE_TY) {
        ty = SUPERROC_FP4_LS1_ROUTE_TY;
    }
    if (ty <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const int ty_blocks = (n_tokens + ty - 1) / ty;
    superroc_fp4_k_route_logits_tiled<<<dim3(n_expert, ty_blocks), 64>>>(
        x, gate, k, n_expert, n_tokens, ty, logits);
    return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : 3;
}

/// Launch the 2D register-tiled router logits. Behind SUPERROC_FP4_ROUTE_GEMM=1; unset keeps the
/// kernel that shipped. The extents are audited on the HOST before the launch
/// and every index the device forms is either
/// bounds-checked above or provably inside the tiles.
int superroc_fp4_route_logits_gemm_legacy_launch(const float * x, const float * gate, int K, int E, int T,
                                         float * logits, hipStream_t stream);

int superroc_fp4_route_logits_gemm_launch(const float * x, const float * gate, int K, int E, int T,
                                  float * logits, hipStream_t stream, long long position) {
    if (!x || !gate || !logits || K <= 0 || E <= 0 || T <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    // SUPERROC_FP4_ROUTE_LV2_OFF=1 sends the router GEMM back to the 28g tile kernel, for an A/B
    // of top-8 picks or a hot disable without a rebuild.
    static const bool lv2_off = [] {
        const char * e = ::superroc::core::GetEnv("SUPERROC_FP4_ROUTE_LV2_OFF");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (lv2_off) {
        return superroc_fp4_route_logits_gemm_legacy_launch(x, gate, K, E, T, logits, stream);
    }
    if (superroc::hip::TryLaunchPromptRouter(x, gate, K, E, T, logits, stream, position)) {
        return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : 3;
    }
    // superroc_fp4_k_route_logits_lv2 steps K by 32 and loads float4s, so a short row would
    // read off the end. The legacy tile has the same constraint.
    if ((K % 32) != 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    superroc_fp4_k_route_logits_lv2<<<dim3((E + 63) / 64, (T + 63) / 64), 128, 0, stream>>>(x, gate, K, E, T, logits);
    return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : 3;
}

int superroc_fp4_route_logits_gemm_legacy_launch(const float * x, const float * gate, int K, int E, int T,
                                         float * logits, hipStream_t stream) {
    if (!x || !gate || !logits || K <= 0 || E <= 0 || T <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if ((K % SUPERROC_FP4_LS1_RG_BK) != 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    const dim3 grid((E + SUPERROC_FP4_LS1_RG_BM - 1) / SUPERROC_FP4_LS1_RG_BM, (T + SUPERROC_FP4_LS1_RG_BN - 1) / SUPERROC_FP4_LS1_RG_BN);
    superroc_fp4_k_route_logits_gemm<<<grid, SUPERROC_FP4_LS1_RG_THREADS, 0, stream>>>(x, gate, K, E, T, logits);
    return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : 3;
}

int superroc_fp4_moe_group_batch(const int * ids, const float * wts, const int * rc_in,
                         int n, int kMaxExperts, int n_used, int n_expert,
                         int group_cap,
                         int * slot_tok, float * slot_w, int * token_slots,
                         int * grp_e, int * grp_off, int * grp_cnt, int * grp_zp,
                         int * slot_dest, int grp_capacity, int slots,
                         int * out_hdr_host) {
    if (!ids || !wts || !slot_tok || !slot_w || !token_slots || !grp_e || !grp_off ||
        !grp_cnt || !grp_zp || !slot_dest || !out_hdr_host) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (n <= 0 || n_expert <= 0 || n_expert > 1024 || kMaxExperts <= 0 || n_used <= 0 ||
        group_cap <= 0 || grp_capacity <= 0 || slots <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    // ---- host-side bounds audit, before anything is launched ----
    if ((long long) n * (long long) kMaxExperts > (long long) slots) {
        fprintf(stderr, "superroc_fp4_moe_group: n*kMaxExperts=%lld exceeds slots=%d\n",
                (long long) n * (long long) kMaxExperts, slots);
        return SUPERROC_FP4_ERR_ARG;
    }
    // Worst case groups: expert e contributes ceil(c_e / cap) <= c_e/cap + 1, and the
    // c_e sum to at most the slot count, so n_expert + slots/cap is a hard upper bound.
    // The first cut used slots + n_expert, which is valid but far looser than what the
    // host actually allocates (n_expert + slots/8 + 2), so the audit rejected
    // legitimate calls. grp_zp needs one entry more than the groups, hence the +1.
    const long long max_groups = (long long) n_expert + (long long) slots / group_cap + 1;
    // Test-only. Production never sets this. The in-kernel cap check is what the
    // overflow case compares; the host audit rejects that shape before launch.
    const char * skip_e = ::superroc::core::GetEnv("SUPERROC_FP4_MOE_GROUP_SKIP_AUDIT");
    const bool skip_audit = skip_e != nullptr && skip_e[0] == '1' && skip_e[1] == '\0';
    if (!skip_audit && max_groups > (long long) grp_capacity + 1) {
        fprintf(stderr, "superroc_fp4_moe_group: need grp_capacity >= %lld (+1), have %d\n",
                max_groups, grp_capacity);
        return SUPERROC_FP4_ERR_ARG;
    }

    // counts[n_expert+1] + fill[n_expert] + hdr[SUPERROC_FP4_LS1_HDR_WORDS]
    const int need = (n_expert + 1) + n_expert + SUPERROC_FP4_LS1_HDR_WORDS;
    if (need > g_scratch_words || g_scratch == nullptr) {
        if (g_scratch) { hipFree(g_scratch); }
        g_scratch = nullptr;
        g_scratch_words = 0;
        if (hipMalloc(&g_scratch, (std::size_t) need * sizeof(int)) != hipSuccess) {
            return 3 /* SUPERROC_FP4_ERR_HIP */;
        }
        g_scratch_words = need;
    }
    int * counts = g_scratch;
    int * fill = g_scratch + (n_expert + 1);
    int * hdr = g_scratch + (n_expert + 1) + n_expert;
    g_counts_n = n_expert + 1;

    // Layout must match superroc_fp4_k_moe_group_parallel: ids_all[slots], tot[E], cursor[E],
    // round_count[8*E], round_total[E], ids_tile[256].
    const int lk1_ng = 8;
    const int lk1_spr = 256;
    const long smem_ints = (long)slots + (long)n_expert * (3 + lk1_ng) + lk1_spr;
    const long smem_bytes = smem_ints * (long)sizeof(int);
    const char * serial_e = ::superroc::core::GetEnv("SUPERROC_FP4_MOE_GROUP_SERIAL");
    const bool force_serial = serial_e != nullptr && serial_e[0] == '1' && serial_e[1] == '\0';
    const bool shape_ok = slots == n * kMaxExperts && smem_bytes > 0 && smem_bytes <= 48 * 1024
                          && slots <= 8192;
    if (force_serial || !shape_ok) {
        superroc_fp4_k_moe_group_serial<<<1, 1>>>(ids, wts, rc_in, n, kMaxExperts, n_used, n_expert,
                                     group_cap, grp_capacity, slots,
                                     slot_tok, slot_w, token_slots,
                                     grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
                                     counts, fill, hdr);
    } else {
        superroc_fp4_k_moe_group_parallel<<<1, 256, (std::size_t)smem_bytes>>>(
            ids, wts, rc_in, n, kMaxExperts, n_used, n_expert, group_cap,
            grp_capacity, slots,
            slot_tok, slot_w, token_slots,
            grp_e, grp_off, grp_cnt, grp_zp, slot_dest,
            counts, fill, hdr);
    }
    if (hipGetLastError() != hipSuccess) {
        return 3;
    }
    // The ONE readback left in the path: four ints. It replaces three D2H and eight H2D.
    if (hipMemcpy(out_hdr_host, hdr, SUPERROC_FP4_LS1_HDR_WORDS * sizeof(int),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        return 3;
    }
    return SUPERROC_FP4_OK;
}



// Multi-block stable grouper for 0 < slots <= 32768.
// Bit-identical to the serial oracle (moe_group_serial above): the same
// counting sort (slot order inside an expert is the contract), the same
// kGroupCap sub-group split, the same 16-aligned tile prefix, the same
// slot -> destination map. Three kernels on one stream:
//
//   k_group_hist    : nblocks = ceil(slots/kChunk) blocks x 256 threads.
//     Block b histograms its kChunk slots into counts[b*256+e] (slot order
//     is irrelevant for counts). An rc or id-range error sets
//     hdr_dev[STATUS] with atomicExch: sticky, every writer stores the
//     same value, so block order cannot change the outcome.
//   k_group_scan    : ONE block x 256 threads. Thread e totals
//     counts[*][e]; thread 0 runs the oracle's exclusive prefix, group
//     split and tile prefix verbatim, writing grp_* and
//     hdr_dev[NGROUPS/MAXCNT/TILES]; thread e then writes every block's
//     base of its expert. Returns at once when STATUS != OK.
//   k_group_scatter : nblocks blocks; thread 0 of block b walks its kChunk
//     slots IN SLOT ORDER with cursor fill[e] starting at base[b*256+e],
//     which is exactly the oracle's fill[e] when its j reaches b*kChunk
//     (block order = slot order, so base + in-block rank == global rank).
//     The blocks share the groups of the oracle's slot_dest loop: a group's
//     destinations follow from the group alone.
// One thread walks a chunk, so the chunk is short: 256 slots cost it about as
// much as reading the 256 bases.
//
// Contract: hdr_dev is 4 device ints PRE-ZEROED by the caller
// (SUPERROC_FP4_OK is 0, so zeroed reads OK). The kernels write STATUS only
// on error and NGROUPS/MAXCNT/TILES in the scan, so a zeroed buffer on
// the success path reads exactly what the oracle writes. n_expert <= 256
// (the fixed stride), 0 < slots <= 32768 (128 blocks). A slot id outside
// [0, n_expert) or a bad rc sets STATUS exactly as the oracle does, and
// the host path later refuses the chunk.
constexpr int kGroup32Chunk = 256;
constexpr int kGroup32Blocks = 32768 / kGroup32Chunk;

__global__ void superroc_fp4_k_group_hist(const int * __restrict__ ids,
                                      const int * __restrict__ rc_in,
                                      int n, int kMaxExperts, int n_expert,
                                      int slots, int * __restrict__ counts,
                                      int * __restrict__ hdr_dev) {
    // Launched <<<nblocks, 256>>> always (see batch32k); 256 is the stride.
    const int B = (int) blockIdx.x * kGroup32Chunk;
    const int tx = (int) threadIdx.x;
    __shared__ int hist[256];
    hist[tx] = 0;
    __syncthreads();
    // This block's tokens: slot j belongs to token j / kMaxExperts.
    const int j1 = B + kGroup32Chunk < slots ? B + kGroup32Chunk : slots;
    const int t_lo = B / kMaxExperts;
    int t_hi = (j1 + kMaxExperts - 1) / kMaxExperts;
    if (t_hi > n) {
        t_hi = n;
    }
    if (rc_in != nullptr) {
        for (int i = t_lo + tx; i < t_hi; i += blockDim.x) {
            if (rc_in[i] != SUPERROC_FP4_OK) {
                atomicExch(&hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS], SUPERROC_FP4_ERR_ARG);
            }
        }
    }
    for (int j = B + tx; j < j1; j += blockDim.x) {
        const int e = ids[j];
        if (e < 0 || e >= n_expert) {
            atomicExch(&hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS], SUPERROC_FP4_ERR_ARG);
        } else {
            atomicAdd(&hist[e], 1);
        }
    }
    __syncthreads();
    counts[(int) blockIdx.x * 256 + tx] = hist[tx];
}

__global__ void superroc_fp4_k_group_scan(const int * __restrict__ counts,
                                      int * __restrict__ bases, int nblocks,
                                      int n_expert, int group_cap,
                                      int grp_capacity,
                                      int * __restrict__ grp_e,
                                      int * __restrict__ grp_off,
                                      int * __restrict__ grp_cnt,
                                      int * __restrict__ grp_zp,
                                      int * __restrict__ hdr_dev) {
    const int tx = (int) threadIdx.x;
    // blockDim is part of the contract (one thread per expert, stride 256).
    // Anything else would silently misplace totals; refuse loudly instead.
    if (blockDim.x != 256) {
        if (tx == 0) {
            hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
        }
        return;
    }
    __shared__ int tot[256];
    __shared__ int prefix[257];
    __shared__ int bad;
    if (tx == 0) {
        bad = (hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK);
    }
    __syncthreads();
    if (bad) {
        return;
    }
    int t = 0;
    if (tx < n_expert) {
        for (int b = 0; b < nblocks; ++b) {
            t += counts[b * 256 + tx];
        }
    }
    tot[tx] = (tx < n_expert) ? t : 0;
    __syncthreads();
    if (tx == 0) {
        // The oracle's exclusive prefix over experts in expert order.
        int acc = 0;
        for (int e = 0; e < n_expert; ++e) {
            prefix[e] = acc;
            acc += tot[e];
        }
        prefix[n_expert] = acc;
        // The oracle's group split and 16-aligned tile prefix, verbatim.
        int n_groups = 0;
        int max_cnt = 0;
        int tile_acc = 0;
        int rejected = 0;
        for (int e = 0; e < n_expert && !rejected; ++e) {
            const int c = tot[e];
            for (int o = 0; o < c; o += group_cap) {
                const int take = (c - o) < group_cap ? (c - o) : group_cap;
                if (n_groups >= grp_capacity) {
                    hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
                    rejected = 1;
                    break;
                }
                grp_e[n_groups] = e;
                grp_off[n_groups] = prefix[e] + o;
                grp_cnt[n_groups] = take;
                grp_zp[n_groups] = tile_acc;
                tile_acc += (take + 15) / 16;
                if (take > max_cnt) {
                    max_cnt = take;
                }
                ++n_groups;
            }
        }
        if (!rejected) {
            grp_zp[n_groups] = tile_acc;
            hdr_dev[SUPERROC_FP4_LS1_HDR_NGROUPS] = n_groups;
            hdr_dev[SUPERROC_FP4_LS1_HDR_MAXCNT] = max_cnt;
            hdr_dev[SUPERROC_FP4_LS1_HDR_TILES] = tile_acc;
        }
    }
    __syncthreads();
    // Per-(block, expert) base: expert_base + #{j' < b*kChunk : ids[j']==e}.
    // Blocks partition [0, slots) in order, so summing earlier blocks'
    // histograms is exactly the oracle's fill[e] at j = b*kChunk.
    if (tx < n_expert) {
        int next = prefix[tx];
        for (int b = 0; b < nblocks; ++b) {
            bases[b * 256 + tx] = next;
            next += counts[b * 256 + tx];
        }
    }
}

__global__ void superroc_fp4_k_group_scatter(const int * __restrict__ ids,
                                         const float * __restrict__ wts,
                                         int n, int kMaxExperts, int n_expert,
                                         int slots,
                                         const int * __restrict__ bases,
                                         int * __restrict__ slot_tok,
                                         float * __restrict__ slot_w,
                                         int * __restrict__ token_slots,
                                         const int * __restrict__ grp_off,
                                         const int * __restrict__ grp_cnt,
                                         const int * __restrict__ grp_zp,
                                         int * __restrict__ slot_dest,
                                         int * __restrict__ hdr_dev) {
    const int tx = (int) threadIdx.x;
    __shared__ int bad;
    __shared__ int fill[256];
    if (tx == 0) {
        bad = (hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK);
    }
    __syncthreads();
    if (bad) {
        return;
    }
    if (tx < n_expert) {
        fill[tx] = bases[(int) blockIdx.x * 256 + tx];
    }
    __syncthreads();
    // The oracle's slot -> destination loop: every d in [0, slots) belongs to
    // exactly one group, and every group to one block.
    const int n_groups = hdr_dev[SUPERROC_FP4_LS1_HDR_NGROUPS];
    for (int gi = (int) blockIdx.x; gi < n_groups; gi += (int) gridDim.x) {
        const int base = grp_zp[gi];
        const int goff = grp_off[gi];
        const int gcnt = grp_cnt[gi];
        for (int c = tx; c < gcnt; c += (int) blockDim.x) {
            const int d = goff + c;
            if (d >= 0 && d < slots) {
                slot_dest[d] = ((base + (c >> 4)) << 4) | (c & 15);
            }
        }
    }
    if (tx == 0) {
        // The oracle's stable scatter, restricted to this block's slots:
        // fill[e] starts at base[b][e] == oracle fill[e] at j = b*kChunk, and
        // j ascends, so p reproduces the oracle's rank exactly.
        const int B = (int) blockIdx.x * kGroup32Chunk;
        // The oracle places only j < n*kMaxExperts (its i,s loops); trailing
        // slots are counted by the histogram but never scattered. Bound the
        // walk the same way (host-audited: n*kMaxExperts <= slots).
        const int jcov = n * kMaxExperts;
        const int j1 = B + kGroup32Chunk < jcov ? B + kGroup32Chunk : jcov;
        for (int j = B; j < j1; ++j) {
            const int e = ids[j];
            // Validated by k_group_hist on the same buffers with no writer
            // in between; re-guarded so a torn value can never index OOB.
            // p < slots: p < prefix[e] + tot[e] = prefix[e+1] <= slots.
            if (e < 0 || e >= n_expert) {
                hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_ERR_ARG;
                return;
            }
            const int p = fill[e]++;
            slot_tok[p] = j / kMaxExperts;
            slot_w[p] = wts[j];
            token_slots[j] = p;
        }
    }
}

// counts + bases for the 32k path: 128 blocks x 256 experts each, the most
// 32768 slots need. Separate from g_scratch (different layout, and the two
// entries never share a call).
static int * g32_scratch = nullptr;
static int g32_scratch_words = 0;

/// Multi-block stable grouper for 0 < slots <= 32768. Same argument
/// list and output layout as superroc_fp4_moe_group_batch, but the 4 header
/// words go to the DEVICE buffer hdr_dev (PRE-ZEROED by the caller:
/// SUPERROC_FP4_OK is 0) instead of a host readback -- there is no D2H and no
/// host sync anywhere in this call. STATUS is sticky-ERR: the kernels set
/// it on error and never clear it, so one host read after the last call
/// of a chunk sees every call's status. Returns the launch check only.
int superroc_fp4_moe_group_batch32k(const int * ids, const float * wts, const int * rc_in,
                         int n, int kMaxExperts, int n_used, int n_expert,
                         int group_cap,
                         int * slot_tok, float * slot_w, int * token_slots,
                         int * grp_e, int * grp_off, int * grp_cnt, int * grp_zp,
                         int * slot_dest, int grp_capacity, int slots,
                         int * hdr_dev) {
    if (!ids || !wts || !slot_tok || !slot_w || !token_slots || !grp_e || !grp_off ||
        !grp_cnt || !grp_zp || !slot_dest || !hdr_dev) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (n <= 0 || n_expert <= 0 || n_expert > 256 || kMaxExperts <= 0 || n_used <= 0 ||
        group_cap <= 0 || grp_capacity <= 0 || slots <= 0 || slots > 32768) {
        return SUPERROC_FP4_ERR_ARG;
    }
    // ---- host-side bounds audit, before anything is launched ----
    if ((long long) n * (long long) kMaxExperts > (long long) slots) {
        fprintf(stderr, "superroc_fp4_moe_group32k: n*kMaxExperts=%lld exceeds slots=%d\n",
                (long long) n * (long long) kMaxExperts, slots);
        return SUPERROC_FP4_ERR_ARG;
    }
    // Same hard upper bound as superroc_fp4_moe_group_batch (grp_zp needs the +1).
    const long long max_groups = (long long) n_expert + (long long) slots / group_cap + 1;
    if (max_groups > (long long) grp_capacity + 1) {
        fprintf(stderr, "superroc_fp4_moe_group32k: need grp_capacity >= %lld (+1), have %d\n",
                max_groups, grp_capacity);
        return SUPERROC_FP4_ERR_ARG;
    }
    const int need = 2 * kGroup32Blocks * 256;
    if (need > g32_scratch_words || g32_scratch == nullptr) {
        if (g32_scratch) { hipFree(g32_scratch); }
        g32_scratch = nullptr;
        g32_scratch_words = 0;
        if (hipMalloc(&g32_scratch, (std::size_t) need * sizeof(int)) != hipSuccess) {
            return 3 /* SUPERROC_FP4_ERR_HIP */;
        }
        g32_scratch_words = need;
    }
    const int nblocks = (slots + kGroup32Chunk - 1) / kGroup32Chunk;
    int * counts = g32_scratch;
    int * bases = g32_scratch + kGroup32Blocks * 256;
    superroc_fp4_k_group_hist<<<nblocks, 256>>>(
        ids, rc_in, n, kMaxExperts, n_expert, slots, counts, hdr_dev);
    superroc_fp4_k_group_scan<<<1, 256>>>(
        counts, bases, nblocks, n_expert, group_cap, grp_capacity,
        grp_e, grp_off, grp_cnt, grp_zp, hdr_dev);
    superroc_fp4_k_group_scatter<<<nblocks, 256>>>(
        ids, wts, n, kMaxExperts, n_expert, slots, bases,
        slot_tok, slot_w, token_slots,
        grp_off, grp_cnt, grp_zp, slot_dest, hdr_dev);
    if (hipGetLastError() != hipSuccess) {
        return 3;
    }
    return SUPERROC_FP4_OK;
}


// Device-sized grp_zb block prefix. Same contract as
// superroc_fp4_moe_group_blocks, but n_groups comes from the 32k grouper's
// hdr_dev instead of the host. A non-OK STATUS leaves grp_zb untouched
// (the device-sized GEMM then exits at once on the same STATUS).
__global__ void superroc_fp4_k_moe_group_blocks_dev(const int * __restrict__ grp_cnt,
                                                const int * __restrict__ hdr_dev,
                                                int bn, int * __restrict__ grp_zb) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    if (hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK) {
        return;
    }
    const int n_groups = hdr_dev[SUPERROC_FP4_LS1_HDR_NGROUPS];
    if (n_groups <= 0) {
        grp_zb[0] = 0;
        return;
    }
    int acc = 0;
    for (int g = 0; g < n_groups; ++g) {
        grp_zb[g] = acc;
        acc += (grp_cnt[g] + bn - 1) / bn;
    }
    grp_zb[n_groups] = acc;
}

int superroc_fp4_moe_group_blocks_dev(const int * grp_cnt, const int * hdr_dev, int bn,
                                  int * grp_zb, hipStream_t stream) {
    if (grp_cnt == nullptr || hdr_dev == nullptr || grp_zb == nullptr ||
        (bn != 16 && bn != 32 && bn != 64)) {
        return SUPERROC_FP4_ERR_ARG;
    }
    superroc_fp4_k_moe_group_blocks_dev<<<1, 1, 0, stream>>>(grp_cnt, hdr_dev, bn, grp_zb);
    return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

// Partition the grouper output. cnt <= T -> small list (16-token zb);
// the rest -> large list (64-token zb). grp_zp is copied, not rebuilt.
__global__ void superroc_fp4_k_moe_group_split(
        const int * __restrict__ grp_e, const int * __restrict__ grp_off,
        const int * __restrict__ grp_cnt, const int * __restrict__ grp_zp,
        const int * __restrict__ hdr_dev, int T,
        int * __restrict__ se, int * __restrict__ soff, int * __restrict__ scnt,
        int * __restrict__ szp, int * __restrict__ szb, int * __restrict__ hdr_s,
        int * __restrict__ le, int * __restrict__ loff, int * __restrict__ lcnt,
        int * __restrict__ lzp, int * __restrict__ lzb, int * __restrict__ hdr_l) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    if (hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS] != SUPERROC_FP4_OK) {
        hdr_s[SUPERROC_FP4_LS1_HDR_STATUS] = hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS];
        hdr_l[SUPERROC_FP4_LS1_HDR_STATUS] = hdr_dev[SUPERROC_FP4_LS1_HDR_STATUS];
        hdr_s[SUPERROC_FP4_LS1_HDR_NGROUPS] = 0;
        hdr_l[SUPERROC_FP4_LS1_HDR_NGROUPS] = 0;
        hdr_s[SUPERROC_FP4_LS1_HDR_TILES] = 0;
        hdr_l[SUPERROC_FP4_LS1_HDR_TILES] = 0;
        return;
    }
    const int ng = hdr_dev[SUPERROC_FP4_LS1_HDR_NGROUPS];
    int ns = 0;
    int nl = 0;
    int ts = 0;
    int tl = 0;
    int maxs = 0;
    int maxl = 0;
    for (int g = 0; g < ng; ++g) {
        const int c = grp_cnt[g];
        if (c <= T) {
            se[ns] = grp_e[g];
            soff[ns] = grp_off[g];
            scnt[ns] = c;
            szp[ns] = grp_zp[g];
            szb[ns] = ts;
            ts += (c + 15) >> 4;
            if (c > maxs) {
                maxs = c;
            }
            ++ns;
        } else {
            le[nl] = grp_e[g];
            loff[nl] = grp_off[g];
            lcnt[nl] = c;
            lzp[nl] = grp_zp[g];
            lzb[nl] = tl;
            tl += (c + 63) >> 6;
            if (c > maxl) {
                maxl = c;
            }
            ++nl;
        }
    }
    szb[ns] = ts;
    lzb[nl] = tl;
    hdr_s[SUPERROC_FP4_LS1_HDR_NGROUPS] = ns;
    hdr_s[SUPERROC_FP4_LS1_HDR_MAXCNT] = maxs;
    hdr_s[SUPERROC_FP4_LS1_HDR_TILES] = ts;
    hdr_s[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_OK;
    hdr_l[SUPERROC_FP4_LS1_HDR_NGROUPS] = nl;
    hdr_l[SUPERROC_FP4_LS1_HDR_MAXCNT] = maxl;
    hdr_l[SUPERROC_FP4_LS1_HDR_TILES] = tl;
    hdr_l[SUPERROC_FP4_LS1_HDR_STATUS] = SUPERROC_FP4_OK;
}

int superroc_fp4_moe_group_split_dev(
        const int * grp_e, const int * grp_off, const int * grp_cnt, const int * grp_zp,
        const int * hdr_dev, int T, int * se, int * soff, int * scnt, int * szp,
        int * szb, int * hdr_s, int * le, int * loff, int * lcnt, int * lzp, int * lzb,
        int * hdr_l, hipStream_t stream) {
    if (grp_e == nullptr || grp_off == nullptr || grp_cnt == nullptr ||
        grp_zp == nullptr || hdr_dev == nullptr || se == nullptr || soff == nullptr ||
        scnt == nullptr || szp == nullptr || szb == nullptr || hdr_s == nullptr ||
        le == nullptr || loff == nullptr || lcnt == nullptr || lzp == nullptr ||
        lzb == nullptr || hdr_l == nullptr ||
        (T != 16 && T != 32 && T != 48)) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (hipMemsetAsync(hdr_s, 0, SUPERROC_FP4_LS1_HDR_WORDS * sizeof(int), stream) !=
            hipSuccess ||
        hipMemsetAsync(hdr_l, 0, SUPERROC_FP4_LS1_HDR_WORDS * sizeof(int), stream) !=
            hipSuccess) {
        return SUPERROC_FP4_ERR_HIP;
    }
    superroc_fp4_k_moe_group_split<<<1, 1, 0, stream>>>(
        grp_e, grp_off, grp_cnt, grp_zp, hdr_dev, T, se, soff, scnt, szp, szb,
        hdr_s, le, loff, lcnt, lzp, lzb, hdr_l);
    return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}


// BN-block prefix over the group counts for the 64-token grouped GEMM.
// One block, one thread: grp_zb[g] is group g's first BN-block, and
// grp_zb[n_groups] is the total block count (the grp64 grid may be larger).
__global__ void superroc_fp4_k_moe_group_blocks(const int * grp_cnt, int n_groups,
                                            int bn, int * grp_zb) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    int acc = 0;
    for (int g = 0; g < n_groups; ++g) {
        grp_zb[g] = acc;
        acc += (grp_cnt[g] + bn - 1) / bn;
    }
    grp_zb[n_groups] = acc;
}

int superroc_fp4_moe_group_blocks(const int * grp_cnt, int n_groups, int bn,
                              int * grp_zb, hipStream_t stream) {
    if (grp_cnt == nullptr || grp_zb == nullptr || n_groups <= 0 ||
        (bn != 16 && bn != 32 && bn != 64)) {
        return SUPERROC_FP4_ERR_ARG;
    }
    superroc_fp4_k_moe_group_blocks<<<1, 1, 0, stream>>>(grp_cnt, n_groups, bn,
                                                     grp_zb);
    return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK : SUPERROC_FP4_ERR_HIP;
}

int superroc_fp4_moe_group_debug_counts(int * host, int n_out) {
    if (!host || !g_scratch || n_out <= 0 || g_counts_n <= 0) {
        return SUPERROC_FP4_ERR_ARG;
    }
    if (n_out > g_counts_n) {
        n_out = g_counts_n;
    }
    if (hipMemcpy(host, g_scratch, (std::size_t)n_out * sizeof(int),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        return 3;
    }
    return SUPERROC_FP4_OK;
}

}  // extern "C"
}  // namespace superroc_fp4_ks
