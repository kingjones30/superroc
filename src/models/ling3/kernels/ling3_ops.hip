// ling3_ops.hip — the small ops around the attention blocks.
// Ling-on-superroc overnight build. Do not confuse with other drafts.
// See ling3_ops.hpp for scope. RMSNorm matches ggml-cuda rms_norm_f32 (float accumulation).

#include "ling3_ops.hpp"

#include "ling3_quant.hpp"   // Q6_K decoder, vendored; include dir per build

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define LING3_HIP_CHECK(expr)                                                        \
    do {                                                                             \
        hipError_t _err = (expr);                                                    \
        if (_err != hipSuccess) {                                                    \
            fprintf(stderr, "ling3_ops: %s failed at %s:%d: %s\n", #expr, __FILE__,  \
                    __LINE__, hipGetErrorString(_err));                              \
            abort();                                                                 \
        }                                                                            \
    } while (0)

namespace ling3 {

template <int BLOCK>
__device__ __forceinline__ float block_sum(float v, float * smem) {
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int off = BLOCK / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) {
            smem[threadIdx.x] += smem[threadIdx.x + off];
        }
        __syncthreads();
    }

    // Snapshot the result before returning. The caller may reuse this shared buffer for
    // the very next reduction; without this barrier the first thread back would write
    // smem[threadIdx.x] while the others are still reading smem[0].
    const float result = smem[0];
    __syncthreads();
    return result;
}


// ---------------------------------------------------------------------------
// RMSNorm: y = x * rsqrtf(mean(x*x) + eps) * w
// ---------------------------------------------------------------------------
static __global__ void rms_norm_kernel(const float * __restrict__ x,
                                       const float * __restrict__ w,
                                       float * __restrict__ y,
                                       int n, float eps,
                                       int64_t x_tok, int64_t y_tok) {
    __shared__ float s_sum[256];

    const int row = blockIdx.x;
    const float * xr = x + (int64_t) row * x_tok;
    float *       yr = y + (int64_t) row * y_tok;

    float tmp = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = xr[i];
        tmp += xi * xi;
    }
    tmp = block_sum<256>(tmp, s_sum);

    const float mean  = tmp / (float) n;
    const float scale = rsqrtf(mean + eps);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = xr[i];
        yr[i] = w ? (scale * xi) * w[i] : scale * xi;
    }
}

// Residual add fused with the RMSNorm that consumes it -- the shape every block has.
// As two kernels it cost an extra dispatch per layer (42/token) and a second trip to global
// memory for a value the first kernel already had in a register. xi is the same a[i]+b[i], the
// sum of squares accumulates in the same thread-strided order, and the output is the same
// (scale * xi) * w[i].
//
// `rsum` receives a[i] + b[i] as well: the block's SECOND residual add (ffn_in + ffn_out -> x)
// reads it, and the LING3_GPU_TRACE hook prints it as `ffn_inp`, one of the tensors the trace
// gate compares. May be null.
static __global__ void add_rms_norm_kernel(const float * __restrict__ a,
                                           const float * __restrict__ b,
                                           const float * __restrict__ w,
                                           float * __restrict__ y,
                                           float * __restrict__ rsum,
                                           int n, float eps,
                                           int64_t a_tok, int64_t b_tok, int64_t y_tok) {
    __shared__ float s_sum[256];
    const int row = blockIdx.x;
    const float * ar = a + (int64_t) row * a_tok;
    const float * br = b + (int64_t) row * b_tok;
    float *       yr = y + (int64_t) row * y_tok;

    float tmp = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = ar[i] + br[i];
        if (rsum) rsum[i] = xi;
        tmp += xi * xi;
    }
    tmp = block_sum<256>(tmp, s_sum);
    const float mean  = tmp / (float) n;
    const float scale = rsqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = ar[i] + br[i];
        yr[i] = w ? (scale * xi) * w[i] : scale * xi;
    }
}

// ---------------------------------------------------------------------------
// residual add
// ---------------------------------------------------------------------------
static __global__ void residual_add_kernel(const float * __restrict__ a,
                                           const float * __restrict__ b,
                                           float * __restrict__ y,
                                           int n,
                                           int64_t a_tok, int64_t b_tok, int64_t y_tok) {
    const int row = blockIdx.x;
    const float * ar = a + (int64_t) row * a_tok;
    const float * br = b + (int64_t) row * b_tok;
    float *       yr = y + (int64_t) row * y_tok;

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = ar[i] + br[i];
    }
}

// This ran ling3_dequant_row over a whole 2,560-wide Q6_K row on ONE thread: a
// fully serial 2,100-byte unpack, measured at 1,583 us for a single row. A quant block is
// self-contained (ling3_term_block reads only inside [blk, blk+type_size)), so the row now
// splits 32 elements per thread -- one eighth of a 256-element Q6_K block -- through the SAME
// ling3_term_block / ling3_term_f32 calls on the SAME arguments. Every output float is identical.
#define LING3_EMB_PER_THREAD 32
static __global__ void embedding_row_kernel(const void * __restrict__ table,
                                            int qtype, int n_embd,
                                            const int * __restrict__ ids,
                                            float * __restrict__ out,
                                            int n_tokens) {
    const int bsz = ling3_blck_size(qtype);
    const int tsz = ling3_type_size(qtype);
    const int t = blockIdx.x;                       // token
    if (t >= n_tokens) return;
    const size_t stride = ling3_row_bytes(qtype, n_embd);
    const unsigned char * row = (const unsigned char *) table + (size_t) ids[t] * stride;
    float * orow = out + (size_t) t * (size_t) n_embd;
    const int base = (int) (blockIdx.y * blockDim.x + threadIdx.x) * LING3_EMB_PER_THREAD;
    if (base >= n_embd) return;
    const unsigned char * blk = row + (size_t) (base / bsz) * (size_t) tsz;
    const int local0 = base % bsz;
    #pragma unroll
    for (int j = 0; j < LING3_EMB_PER_THREAD; ++j) {
        // Q5_K decodes as (d*sc)*q - (dmin*m) and Q4_1 as d*q + m, which
        // ling3_term cannot express.
        orow[base + j] = (qtype == LING3_Q5_K)   ? ling3_q5k_value(blk, local0 + j)
                         : (qtype == LING3_Q4_1) ? ling3_q4_1_value(blk, local0 + j)
                                                 : ling3_term_f32(ling3_term_block(qtype, blk, local0 + j));
    }
}

// ---------------------------------------------------------------------------
// argmax over `n` floats per row; ties resolve to the lowest index.
// ---------------------------------------------------------------------------
// Argmax + top-1 softmax probability in one
// launch. The reduction is the same one argmax_kernel does for the max; the
// probability is a second strided pass of exp(x - max) summed in shared memory.
// p = 1 / sum exp(x - max) is exact to fp32 and needs no logarithm.
static __global__ void argmax_prob_kernel(const float * __restrict__ logits,
                                          int n, int32_t * __restrict__ out_index,
                                          float * __restrict__ out_p,
                                          int64_t logits_tok) {
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];

    const int row  = blockIdx.x;
    const float * lr = logits + (int64_t) row * logits_tok;

    // pass 1: max (bit-identical reduction to argmax_kernel)
    float best_v = -INFINITY;
    int   best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = lr[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) {
            const float v = s_val[threadIdx.x + off];
            const int   i = s_idx[threadIdx.x + off];
            if (v > s_val[threadIdx.x] || (v == s_val[threadIdx.x] && i < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = v;
                s_idx[threadIdx.x] = i;
            }
        }
        __syncthreads();
    }
    // Broadcast the winner to every thread before s_val is reused as the
    // exponent accumulator.
    const float max_v = s_val[0];
    const int   max_i = s_idx[0];
    __syncthreads();

    // pass 2: sum exp(x - max)
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        acc += expf(lr[i] - max_v);
    }
    s_val[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) {
            s_val[threadIdx.x] += s_val[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_index[row] = max_i;
        // out_p may alias into the same allocation as out_index (see hpp).
        out_p[row] = (s_val[0] > 0.0f) ? (1.0f / s_val[0]) : 0.0f;
    }
}

// Two-phase argmax. The old kernel scanned all n floats with ONE 256-thread
// block, so a 157,184-logit row read the 629 KB at ~3.5 GB/s of a 244 GB/s box
// (~179 us). The answer -- max value, lowest index on a tie, NaN never wins, an
// all--INF row returns 0 -- is independent of reduction order, so the row is now
// split into ARGMAX_SLICES contiguous slices each reduced by its own block, then
// the S partials are combined by a tiny second kernel. Bit-identical by
// construction (both stages use the same (v, idx) compare; a tie and the
// all--INF case both fall through to the lowest index).
#define LING3_ARGMAX_SLICES 128

__global__ void argmax_slice_kernel(const float * __restrict__ logits,
                                    int n, int64_t logits_tok,
                                    float * __restrict__ pval,
                                    int * __restrict__ pidx,
                                    int slices) {
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];

    const int row   = (int) blockIdx.y;
    const int slice = (int) blockIdx.x;
    const float * lr = logits + (int64_t) row * logits_tok;

    // Contiguous, non-overlapping, exhaustive slices of [0, n). n may not divide
    // evenly; the arithmetic keeps every element in exactly one slice.
    const int start = (int) (((int64_t) slice * n) / slices);
    const int end   = (int) (((int64_t) (slice + 1) * n) / slices);

    float best_v = -INFINITY;
    int   best_i = start;          // default = first index; the all--INF slice keeps it
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        const float v = lr[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) {
            const float v = s_val[threadIdx.x + off];
            const int   i = s_idx[threadIdx.x + off];
            if (v > s_val[threadIdx.x] || (v == s_val[threadIdx.x] && i < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = v;
                s_idx[threadIdx.x] = i;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int o = row * slices + slice;
        pval[o] = s_val[0];
        pidx[o] = s_idx[0];
    }
}

__global__ void argmax_combine_kernel(const float * __restrict__ pval,
                                      const int * __restrict__ pidx,
                                      int slices, int32_t * __restrict__ out_index) {
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];

    const int row = (int) blockIdx.x;
    const float * pv = pval + (size_t) row * slices;
    const int   * pi = pidx + (size_t) row * slices;

    float best_v = -INFINITY;
    int   best_i = 0;
    for (int i = threadIdx.x; i < slices; i += blockDim.x) {
        const float v = pv[i];
        const int   idx = pi[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) {
            const float v = s_val[threadIdx.x + off];
            const int   i = s_idx[threadIdx.x + off];
            if (v > s_val[threadIdx.x] || (v == s_val[threadIdx.x] && i < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = v;
                s_idx[threadIdx.x] = i;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_index[row] = s_idx[0];
    }
}

// ---------------------------------------------------------------------------
// host launchers
// ---------------------------------------------------------------------------
void ops_rms_norm(const float * x, const float * w, float * y,
                  int n, int rows, float eps,
                  int64_t x_tok, int64_t y_tok, hipStream_t stream) {
    const int blocks = rows > 0 ? rows : 1;
    hipLaunchKernelGGL(rms_norm_kernel, dim3(blocks), 256, 0, stream,
                       x, w, y, n, eps, x_tok, y_tok);
    LING3_HIP_CHECK(hipGetLastError());
}

void ops_add_rms_norm(const float * a, const float * b, const float * w, float * y,
                      float * rsum, int n, int rows, float eps,
                      int64_t a_tok, int64_t b_tok, int64_t y_tok, hipStream_t stream) {
    const int blocks = rows > 0 ? rows : 1;
    hipLaunchKernelGGL(add_rms_norm_kernel, dim3(blocks), 256, 0, stream,
                       a, b, w, y, rsum, n, eps, a_tok, b_tok, y_tok);
    LING3_HIP_CHECK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// The one-row norm on more than one block, with an optional Q8_1 epilogue.
//
// add_rms_norm_kernel runs a 2,560-wide row on ONE 256-thread block: ten
// strided loads per thread in each of two passes around an eight-step LDS
// tree, every step exposed latency, 9.9 us a call in the decode profile.
// This form spreads the SAME arithmetic over 8 blocks of 256 threads and
// keeps every float bit:
//
//   * the one-block kernel's per-thread partial s_t (thread t adds
//     x[t + 256 j]^2 for j = 0..9, in that order) is computed here by lane i
//     of block m = t % 8, for the leaf t = m + 8 i: the same ten elements, in
//     index order inside the class, the same FMA chain (pinned), the ten
//     loads issued together;
//   * its tree is block_sum<256>: v1[t] = s[t] + s[t+128], v2[t] =
//     v1[t] + v1[t+64], ... down to one value. That recursive-halving sum R
//     satisfies R(S) = R(S_even) + R(S_odd) (S_even / S_odd: the even / odd
//     leaves in index order), so applied three times R(s[0..255]) =
//     R(C0..C7) with Cm = R over the leaves t = m (mod 8) in index order.
//     Each block reduces its 32 leaves with a shuffle butterfly (the same
//     pairs in the same order as block_sum<32>) into Cm; the eight Cm are
//     combined by the block_sum<8> tree over the first eight slots of one
//     shared array; mean and scale are the same two expressions on the same
//     sum;
//   * the outputs are the same per-element expressions on the same xi
//     (a[i] + b[i] recomputed from the same two loads, (scale * xi) * w[i]),
//     written by 8 blocks over contiguous 320-element chunks;
//   * the Q8_1 epilogue is k_q8_1_quant verbatim (signed amax with the
//     lowest-index tie-break, d = mv / 127, id = 1 / d, roundf(x * id)) on
//     the stored y value of each element, one warp per 32-value block: the
//     chunk of a block is 10 whole blocks, its warps hold one block each.
//
// The eight blocks exchange their partials through one device word and a
// counter: an arrival, a spin until all eight have arrived, and a second
// arrival whose last one resets the counter for the next launch. Eight
// 256-thread blocks are co-resident on any GPU this runs on, so the spin is
// bounded. One row only, n == 256 * C; anything else is refused on the host.
// ---------------------------------------------------------------------------
#define LING3_NORM_MB_BLOCKS 8
#define LING3_NORM_MB_THREADS 256

struct Ling3NormMbScratch {
    float part[LING3_NORM_MB_BLOCKS];
    int ctr;
    int pad;
};

template <int C, bool kAdd>
__global__ void __launch_bounds__(LING3_NORM_MB_THREADS) norm_mb_kernel(
        const float * __restrict__ a, const float * __restrict__ b,
        const float * __restrict__ w, float * __restrict__ y,
        float * __restrict__ rsum, int n, float eps,
        int8_t * __restrict__ qs, float * __restrict__ ds,
        Ling3NormMbScratch * __restrict__ sc) {
    constexpr int kB = LING3_NORM_MB_BLOCKS;
    constexpr int kLeaves = 256 / kB;
    __shared__ float s_part[kB];
    const int t = (int) threadIdx.x;
    const int blk = (int) blockIdx.x;

    // Phase 1: the 256 per-thread partials of the one-block kernel, 32 here.
    // Block m holds the leaves t = m (mod 8): the tree's first five halving
    // steps (distances 128..8, i.e. index bits 7..3) reduce each residue class
    // on its own, and its last three (distances 4, 2, 1) combine the classes.
    if (t < kLeaves) {
        const int leaf = blk + kB * t;
        float av[C];
        float bv[C];
#pragma unroll
        for (int j = 0; j < C; ++j) {
            av[j] = a[leaf + 256 * j];
            if constexpr (kAdd) bv[j] = b[leaf + 256 * j];
        }
        float tmp = 0.0f;
        // The one-block kernel's chain, in its order: each term is one
        // contracted multiply-add (its v_fmac: dst = dst + xi*xi, one rounding)
        // and the ten adds stay sequential, as they are in its
        // runtime-trip-count loop. fmaf names that instruction and, as a call
        // with fixed operand roles, denies the optimizer the one commutation
        // -ffast-math otherwise allows here: `0.0f + x0*x0 + x1*x1` fully
        // unrolled came out as x1*x1 first and then fma(x0, x0, .) -- the
        // other double rounding, so a different sum of squares (ISA-checked).
#pragma unroll
        for (int j = 0; j < C; ++j) {
            float xi;
            if constexpr (kAdd) xi = av[j] + bv[j];
            else                    xi = av[j];
            tmp = fmaf(xi, xi, tmp);
        }
        // block_sum<kLeaves> over this block's leaves, in leaf order.
#pragma unroll
        for (int off = kLeaves / 2; off > 0; off >>= 1) {
            tmp += __shfl_down(tmp, off);
        }
        if (t == 0) {
            sc->part[blk] = tmp;
        }
    }
    __syncthreads();
    if (t == 0) {
        __threadfence();
        (void) atomicAdd(&sc->ctr, 1);
        while (__atomic_load_n(&sc->ctr, __ATOMIC_ACQUIRE) < kB) {
        }
        __threadfence();
    }
    __syncthreads();

    // Phase 2: block_sum<kB> over the eight partials; the same mean / scale.
    if (t < kB) {
        const volatile float * p = sc->part;
        s_part[t] = p[t];
    }
    __syncthreads();
    for (int off = kB / 2; off > 0; off >>= 1) {
        if (t < off) {
            s_part[t] += s_part[t + off];
        }
        __syncthreads();
    }
    const float sum = s_part[0];
    __syncthreads();
    const float mean  = sum / (float) n;
    const float scale = rsqrtf(mean + eps);

    // Phase 3: the row, in contiguous chunks of n / kB elements per block.
    const int lane = t & 31;
    const int chunk = n / kB;
    for (int i = t; i < chunk; i += LING3_NORM_MB_THREADS) {
        const int e = blk * chunk + i;
        float xi;
        if constexpr (kAdd) xi = a[e] + b[e];
        else                    xi = a[e];
        if (rsum) rsum[e] = xi;
        volatile float yi = (scale * xi) * w[e];
        y[e] = yi;
        if (qs != nullptr) {
            // k_q8_1_quant on the stored value, one warp per 32-value block.
            const float v = yi;
            float ma = fabsf(v), mv = v;
            int   mi = lane;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float oa = __shfl_down(ma, off);
                const float ov = __shfl_down(mv, off);
                const int   oi = __shfl_down(mi, off);
                if (oa > ma || (oa == ma && oi < mi)) {
                    ma = oa; mv = ov; mi = oi;
                }
            }
            const float d  = mv / 127.f;
            const float id = d != 0.f ? 1.0f / d : 0.f;
            const int kb = e >> 5;
            if (lane == 0) {
                ds[kb] = d;
            }
            const float id_b = __shfl(id, 0);
            qs[(size_t) kb * 32 + lane] = (int8_t) roundf(v * id_b);
        }
    }
    // Phase 4: the second arrival; its last one resets the counter. Every
    // block has passed the first spin, so no later arrival can be missed.
    if (t == 0) {
        const int old = atomicAdd(&sc->ctr, 1);
        if (old == 2 * kB - 1) {
            (void) atomicExch(&sc->ctr, 0);
        }
    }
}

static Ling3NormMbScratch * g_norm_mb_scratch = nullptr;

static Ling3NormMbScratch * norm_mb_scratch() {
    if (g_norm_mb_scratch == nullptr) {
        if (hipMalloc(&g_norm_mb_scratch, sizeof(Ling3NormMbScratch)) != hipSuccess) {
            g_norm_mb_scratch = nullptr;
            return nullptr;
        }
        (void) hipMemset(g_norm_mb_scratch, 0, sizeof(Ling3NormMbScratch));
    }
    return g_norm_mb_scratch;
}

template <int C, bool kAdd>
static bool norm_mb_launch(const float * a, const float * b, const float * w,
                           float * y, float * rsum, int n, float eps,
                           int8_t * qs, float * ds, hipStream_t stream) {
    if (n != 256 * C || w == nullptr) {
        return false;
    }
    Ling3NormMbScratch * sc = norm_mb_scratch();
    if (sc == nullptr) {
        return false;
    }
    norm_mb_kernel<C, kAdd><<<dim3(LING3_NORM_MB_BLOCKS), LING3_NORM_MB_THREADS, 0, stream>>>(
        a, b, w, y, rsum, n, eps, qs, ds, sc);
    LING3_HIP_CHECK(hipGetLastError());
    return true;
}

// ---------------------------------------------------------------------------
// SUPERROC_LING3_NORM_CHECK=1: the eight-block norms' in-model verifier. Every
// ops_*_norm_mb call is repeated with the one-block kernel on the same input,
// into private buffers, and y / rsum are compared byte for byte on the host
// (one device sync per call, so it is a diagnostic, never a default). It prints
// the first differing element of each of the first eight bad calls and a tally
// every 64 calls, so a divergence names its call site and element; with the
// switch off nothing here runs. The exactness claim of these kernels is a claim
// about generated code under -ffast-math (see norm_mb_kernel), and this is how
// it is re-proven after a compiler or kernel change.
// ---------------------------------------------------------------------------
namespace {

struct NormMbCheck {
    float * ry = nullptr;
    float * rr = nullptr;
    float * hy = nullptr;
    float * hr = nullptr;
    float * hry = nullptr;
    float * hrr = nullptr;
    int     cap = 0;
    long    calls = 0;
    long    bad = 0;
};

NormMbCheck & norm_mb_check() {
    static NormMbCheck s;
    return s;
}

bool norm_mb_check_on() {
    static const bool on = [] {
        const char * e = std::getenv("SUPERROC_LING3_NORM_CHECK");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

void norm_mb_check_run(const char * which, const float * a, const float * b,
                       const float * w, const float * y, const float * rsum,
                       int n, float eps, bool add, hipStream_t stream) {
    NormMbCheck & s = norm_mb_check();
    if (s.cap != n) {
        if (s.ry != nullptr) return;   // one shape only; never realloc
        if (hipMalloc(&s.ry, (size_t) n * sizeof(float)) != hipSuccess) return;
        if (hipMalloc(&s.rr, (size_t) n * sizeof(float)) != hipSuccess) return;
        const size_t host = (size_t) n * 4 * sizeof(float);
        s.hy  = static_cast<float *>(std::malloc(host));
        s.hr  = static_cast<float *>(std::malloc(host));
        s.hry = static_cast<float *>(std::malloc(host));
        s.hrr = static_cast<float *>(std::malloc(host));
        if (s.hy == nullptr || s.hr == nullptr || s.hry == nullptr || s.hrr == nullptr) {
            return;
        }
        s.cap = n;
    }
    if (add) {
        hipLaunchKernelGGL(add_rms_norm_kernel, dim3(1), 256, 0, stream,
                           a, b, w, s.ry, s.rr, n, eps, 0, 0, 0);
    } else {
        hipLaunchKernelGGL(rms_norm_kernel, dim3(1), 256, 0, stream,
                           a, w, s.ry, n, eps, 0, 0);
    }
    if (hipDeviceSynchronize() != hipSuccess) return;
    ++s.calls;
    const size_t bytes = (size_t) n * sizeof(float);
    if (hipMemcpy(s.hy, y, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    if (hipMemcpy(s.hry, s.ry, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    if (rsum != nullptr) {
        if (hipMemcpy(s.hr, rsum, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
        if (hipMemcpy(s.hrr, s.rr, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    }
    long dy = -1, dr = -1;
    for (int i = 0; i < n; ++i) {
        if (s.hy[i] != s.hry[i] || std::memcmp(&s.hy[i], &s.hry[i], sizeof(float)) != 0) {
            dy = i;
            break;
        }
    }
    if (rsum != nullptr) {
        for (int i = 0; i < n; ++i) {
            if (s.hr[i] != s.hrr[i] || std::memcmp(&s.hr[i], &s.hrr[i], sizeof(float)) != 0) {
                dr = i;
                break;
            }
        }
    }
    if (dy >= 0 || dr >= 0) {
        ++s.bad;
        if (s.bad <= 8) {
            std::printf("NORM-CHECK %s call=%ld y_first=%ld rsum_first=%ld", which,
                        s.calls, dy, dr);
            if (dy >= 0) {
                std::printf(" y mb=%.9g ref=%.9g", (double) s.hy[dy], (double) s.hry[dy]);
            }
            if (dr >= 0) {
                std::printf(" rsum mb=%.9g ref=%.9g", (double) s.hr[dr],
                            (double) s.hrr[dr]);
            }
            std::printf(" n=%d eps=%.9g\n", n, (double) eps);
            std::fflush(stdout);
        }
    }
    if ((s.calls % 64) == 0) {
        std::printf("NORM-CHECK tally calls=%ld bad=%ld\n", s.calls, s.bad);
        std::fflush(stdout);
    }
}

}  // namespace

bool ops_add_rms_norm_mb(const float * a, const float * b, const float * w,
                         float * y, float * rsum, int n, float eps,
                         int8_t * qs, float * ds, hipStream_t stream) {
    const bool ok = norm_mb_launch<10, true>(a, b, w, y, rsum, n, eps, qs, ds, stream);
    if (ok && norm_mb_check_on()) {
        norm_mb_check_run("add", a, b, w, y, rsum, n, eps, true, stream);
    }
    return ok;
}

bool ops_rms_norm_mb(const float * x, const float * w, float * y, int n,
                     float eps, int8_t * qs, float * ds, hipStream_t stream) {
    const bool ok = norm_mb_launch<10, false>(x, x, w, y, nullptr, n, eps, qs, ds,
                                              stream);
    if (ok && norm_mb_check_on()) {
        norm_mb_check_run("plain", x, x, w, y, nullptr, n, eps, false, stream);
    }
    return ok;
}

void ops_final_norm(const float * hidden, const float * output_norm_w, float * y,
                    int n_embd, int rows, hipStream_t stream) {
    ops_rms_norm(hidden, output_norm_w, y, n_embd, rows, LING3_RMS_EPS, stream);
}

void ops_residual_add(const float * a, const float * b, float * y,
                      int n, int rows,
                      int64_t a_tok, int64_t b_tok, int64_t y_tok, hipStream_t stream) {
    const int blocks = rows > 0 ? rows : 1;
    hipLaunchKernelGGL(residual_add_kernel, dim3(blocks), 256, 0, stream,
                       a, b, y, n, a_tok, b_tok, y_tok);
    LING3_HIP_CHECK(hipGetLastError());
}

void ops_embedding_row(int token_embd_type, const void * token_embd, int n_embd,
                       int n_vocab, const int * token_ids, int n_tokens,
                       float * out, hipStream_t stream) {
    (void) n_vocab;
    const int bsz = ling3_blck_size(token_embd_type);
    if (bsz <= 0 || n_embd % bsz != 0) {
        fprintf(stderr,
                "ling3_ops: token_embd type %d has block size %d, which does not divide n_embd %d\n",
                token_embd_type, bsz, n_embd);
        abort();
    }
    const int block = 128;
    const int chunks = (n_embd + LING3_EMB_PER_THREAD - 1) / LING3_EMB_PER_THREAD;
    const dim3 grid(n_tokens > 0 ? n_tokens : 1, (chunks + block - 1) / block);
    hipLaunchKernelGGL(embedding_row_kernel, grid, block, 0, stream,
                       token_embd, token_embd_type, n_embd, token_ids, out, n_tokens);
    LING3_HIP_CHECK(hipGetLastError());
}

// Persistent scratch for the two-phase argmax: LING3_ARGMAX_SLICES (val, idx)
// partials per row. Lazy growth, like the other per-call scratch buffers; argmax
// runs once per decode token, so a per-call av_malloc would cost us launches.
static float * g_ama_pval = nullptr;
static int   * g_ama_pidx = nullptr;
static int     g_ama_pairs = 0;   // capacity, in partials (one (val,idx) pair)

void ops_argmax(const float * logits, int n, int rows, int32_t * out_index,
                int64_t logits_tok, hipStream_t stream) {
    const int blocks = rows > 0 ? rows : 1;
    const int need = blocks * LING3_ARGMAX_SLICES;
    if (need > g_ama_pairs || g_ama_pval == nullptr || g_ama_pidx == nullptr) {
        if (g_ama_pval) { hipFree(g_ama_pval); g_ama_pval = nullptr; }
        if (g_ama_pidx) { hipFree(g_ama_pidx); g_ama_pidx = nullptr; }
        g_ama_pairs = 0;
        hipError_t e = hipMalloc(&g_ama_pval, (size_t) need * sizeof(float));
        if (e == hipSuccess) e = hipMalloc(&g_ama_pidx, (size_t) need * sizeof(int));
        if (e != hipSuccess) {
            if (g_ama_pval) { hipFree(g_ama_pval); g_ama_pval = nullptr; }
            if (g_ama_pidx) { hipFree(g_ama_pidx); g_ama_pidx = nullptr; }
            fprintf(stderr, "ling3_ops: argmax scratch alloc (%d partials) failed: %s\n",
                    need, hipGetErrorString(e));
            abort();
        }
        g_ama_pairs = need;
    }
    const dim3 grid(LING3_ARGMAX_SLICES, blocks);
    hipLaunchKernelGGL(argmax_slice_kernel, grid, 256, 0, stream,
                       logits, n, logits_tok, g_ama_pval, g_ama_pidx,
                       LING3_ARGMAX_SLICES);
    LING3_HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(argmax_combine_kernel, dim3(blocks), 256, 0, stream,
                       g_ama_pval, g_ama_pidx, LING3_ARGMAX_SLICES, out_index);
    LING3_HIP_CHECK(hipGetLastError());
}

// See the hpp note. `out_p` may alias out_index + 1 so both
// results land in one 8-byte device word for a single memcpy.
void ops_argmax_prob(const float * logits, int n, int rows, int32_t * out_index,
                     float * out_p, int64_t logits_tok, hipStream_t stream) {
    const int blocks = rows > 0 ? rows : 1;
    hipLaunchKernelGGL(argmax_prob_kernel, dim3(blocks), 256, 0, stream,
                       logits, n, out_index, out_p, logits_tok);
    LING3_HIP_CHECK(hipGetLastError());
}

const char * ops_version() { return "ling3-ops/1.0"; }

} // namespace ling3
