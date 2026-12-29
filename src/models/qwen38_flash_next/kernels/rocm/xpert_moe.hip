// Routed-expert FFN for small verify batches; see xpert_moe.hpp.
//
// Built in its own library with the same flags as the FP4 kernels it must
// match (no fast-math: SwiGLU's expf, the quantiser's division and the
// accumulation order would otherwise be free to change).

#include "src/models/qwen38_flash_next/kernels/rocm/xpert_moe.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdlib>
#include <cstdio>

#include "src/core/rocm_fp4/superroc_fp4_q8_row.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

// xpert_moe_fp5.hip compiles this file a second time for 5.25-bit blocks. Most
// kernels here learn the block format when they run: a decoder that also knows
// the 5.25-bit form takes more registers, and fewer waves of the 4-bit kernels
// would fit on a compute unit.
#ifndef SUPERROC_XPERT_FP5
#define SUPERROC_XPERT_FP5 0
#define SUPERROC_XPERT_SPACE  // unnamed
extern "C" int superroc_xpert_moe_ffn48_fp5(
    int qtype, const void* gate, const void* up, const void* down,
    const int8_t* xq, const float* xd, const int* ids_d, const float* weights_d,
    int n_tokens, int n_used, int n_expert, int k, int n_ff, float limit,
    float* y, int8_t* hq, float* hd, int* rc, int group, int gu_rows,
    hipStream_t stream, const void* gu48);
extern "C" unsigned superroc_xpert_narrow93_rows_fp5(void);
extern "C" int superroc_xpert_placed_gu_fp5(
    const void* gate, const void* up, const int8_t* xq, const float* xd,
    const int* ids, const int* place, int8_t* hq, float* hd, float limit,
    int n_tokens, int n_expert, int* rc, hipStream_t stream);
extern "C" int superroc_xpert_placed_down_fp5(
    const void* down, const int* ids, const int* place, const float* weights,
    const int8_t* hq, const float* hd, float* y, int n_tokens, int* rc,
    int add, hipStream_t stream);
extern "C" int superroc_xpert_placed_both_fp5(
    const void* gate_low, const void* up_low, const int* place_low,
    const void* gate_high, const void* up_high, const int* place_high,
    const void* down_low, const void* down_high, const int8_t* xq,
    const float* xd, const int* ids, const float* weights, int n_tokens,
    int n_expert, float limit, float* y, int8_t* hq, float* hd, int* rc,
    hipStream_t stream);
#endif

namespace SUPERROC_XPERT_SPACE {

// ---- Copies of the FP4 device helpers the separate kernels use. Kept
// identical so the arithmetic is the same instruction for instruction.

#include "fp4_block_bytes.hpp"

struct xp_blk32 {
  int vx[4], vy[4];
  float slo, shi;
};

__device__ __forceinline__ xp_blk32 xp_load_blk32(int qtype,
                                                  const uint8_t* blk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  xp_blk32 c;
#if SUPERROC_XPERT_FP5
  if (qtype == SUPERROC_FP4_Q5_0_ROCMFP5) {
    const uint32_t high = (uint32_t)xp_ld32(blk + 16);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int2 v =
          xp_fp5_codes((uint32_t)xp_ld32(blk + 4 * l), high, l);
      c.vx[l] = v.x;
      c.vy[l] = v.y;
    }
    c.slo = c.shi = ::superroc::core::Fp5ScaleOf(blk[20]);
    return c;
  }
#endif
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int2 v = xp_fp4_codebook16(xp_ld32(blk + 4 * l));
    c.vx[l] = v.x;
    c.vy[l] = v.y;
  }
  c.slo = superroc_fp4_ue4m3_half(blk[16]);
  c.shi = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
              ? superroc_fp4_ue4m3_half(blk[17])
              : c.slo;
  return c;
}

template<bool Int35 = false>
__device__ __forceinline__ float xp_dot_blk32(const xp_blk32& c,
                                              const int8_t* xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int* q8 = (const int*)xq32;
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    sumi0 = (int)__builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0], sumi0,
                                         false);
    sumi1 = (int)__builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4], sumi1,
                                         false);
  }
  if constexpr (Int35) return xd * superroc_fp4_scaled35(c.slo, sumi0, sumi1);
  return xd * (c.slo * (float)sumi0 + c.shi * (float)sumi1);
}

__device__ __forceinline__ size_t xp_grouped_row(int id, int n_rows, int j,
                                                 size_t rb, int tsz,
                                                 int group) {
  return ((size_t)id * (size_t)n_rows + (size_t)(j & -group)) * rb +
         (size_t)(j & (group - 1)) * (size_t)tsz;
}

// One K-block of one or two rows against one activation column.
__device__ __forceinline__ void xp_dot2(int qtype, const uint8_t* w0,
                                        const uint8_t* w1, bool has1,
                                        const int8_t* xq, const float* xd,
                                        int tsz, int qb, float* s0,
                                        float* s1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  {
    const xp_blk32 c = xp_load_blk32(qtype, w0 + (size_t)qb * (size_t)tsz);
    s0[0] += xp_dot_blk32(c, xq + (size_t)qb * 32, xd[qb]);
  }
  if (has1) {
    const xp_blk32 c = xp_load_blk32(qtype, w1 + (size_t)qb * (size_t)tsz);
    s1[0] += xp_dot_blk32(c, xq + (size_t)qb * 32, xd[qb]);
  }
}

// One K-block of one or two rows, the dot values alone (p1 only when has1).
template<bool Int35 = false>
__device__ __forceinline__ void xp_dot2_parts(int qtype, const uint8_t* w0,
                                              const uint8_t* w1, bool has1,
                                              const int8_t* xq, const float* xd,
                                              int tsz, int qb, float& p0,
                                              float& p1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  {
    const xp_blk32 c = xp_load_blk32(qtype, w0 + (size_t)qb * (size_t)tsz);
    p0 = xp_dot_blk32<Int35>(c, xq + (size_t)qb * 32, xd[qb]);
  }
  if (has1) {
    const xp_blk32 c = xp_load_blk32(qtype, w1 + (size_t)qb * (size_t)tsz);
    p1 = xp_dot_blk32<Int35>(c, xq + (size_t)qb * 32, xd[qb]);
  }
}

// The 64-thread walk of one pair of rows, played by one wave: even steps
// hold thread `lane`'s blocks, odd steps thread `lane + 32`'s. The
// accumulators are scalars and the tail picks one by value, not by
// address: a pointer chosen at run time kept them in scratch memory.
template<bool Int35 = false>
__device__ __forceinline__ void xp_wave_walk2(int qtype, const uint8_t* w0,
                                              const uint8_t* w1, bool has1,
                                              const int8_t* xq, const float* xd,
                                              int nblk, int tsz, int lane,
                                              float& even0, float& even1,
                                              float& odd0, float& odd1) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int nsteps = nblk >> 5;
  const int tail = nblk & 31;
  float p0 = 0.f;
  float p1 = 0.f;
  int c = 0;
  for (; c + 1 < nsteps; c += 2) {
    xp_dot2_parts<Int35>(qtype, w0, w1, has1, xq, xd, tsz, lane + (c << 5), p0, p1);
    even0 += p0;
    if (has1) {
      even1 += p1;
    }
    xp_dot2_parts<Int35>(qtype, w0, w1, has1, xq, xd, tsz, lane + ((c + 1) << 5), p0,
                  p1);
    odd0 += p0;
    if (has1) {
      odd1 += p1;
    }
  }
  if (c < nsteps) {
    xp_dot2_parts<Int35>(qtype, w0, w1, has1, xq, xd, tsz, lane + (c << 5), p0, p1);
    even0 += p0;
    if (has1) {
      even1 += p1;
    }
    ++c;
  }
  if (tail != 0 && lane < tail) {
    xp_dot2_parts<Int35>(qtype, w0, w1, has1, xq, xd, tsz, lane + (c << 5), p0, p1);
    const bool even = (c & 1) == 0;
    const float se0 = even0 + p0;
    const float so0 = odd0 + p0;
    even0 = even ? se0 : even0;
    odd0 = even ? odd0 : so0;
    if (has1) {
      const float se1 = even1 + p1;
      const float so1 = odd1 + p1;
      even1 = even ? se1 : even1;
      odd1 = even ? odd1 : so1;
    }
  }
}

union xp_bits {
  float f;
  unsigned u;
};

// Steps 2..5 of the 32-lane tree: the four in-row permutes. Each 16-lane
// row reduces its own values with the same selects.
__device__ __forceinline__ float xp_row16_sum(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  xp_bits a;
  xp_bits b;
  a.f = s;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xfedcba98u, 0x76543210u, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0xba987654u, 0x3210fedcu, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x98765432u, 0x10fedcbau, false,
                                    false);
  a.f = a.f + b.f;
  b.u = __builtin_amdgcn_permlane16(0u, a.u, 0x87654321u, 0x0fedcba9u, false,
                                    false);
  a.f = a.f + b.f;
  return a.f;
}

// The full 32-lane tree (cross-row add first); only lane 0 is meaningful.
__device__ __forceinline__ float xp_lane0_sum(float s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  xp_bits a;
  xp_bits b;
  a.f = s;
  b.u = __builtin_amdgcn_permlanex16(0u, a.u, 0x76543210u, 0xfedcba98u, false,
                                     false);
  a.f = a.f + b.f;
  return xp_row16_sum(a.f);
}

__device__ __forceinline__ float xp_row_sum(float even, float odd, int nblk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float r = 0.f + xp_lane0_sum(even);
  if (nblk > 32) {
    r = r + xp_lane0_sum(odd);
  }
  return r;
}

// ---- 1. gate + up + SwiGLU + Q8_1 of one 32-row block of one slot.
// grid (n_ff / 32, n_slots); 32 / R waves, wave w owns rows w*R .. w*R+R-1
// and walks them side by side: at every step each of its rows takes the same
// block it takes alone, into its own accumulators, so each row's sums are the
// one-row walk's. Rows of a row group sit next to each other in memory, so
// walking them together reads whole lines.
template <int R, bool Int35 = false>
__device__ __forceinline__ void xp_gu_step(int qtype, const uint8_t* gate,
                                           const uint8_t* up,
                                           const size_t* base,
                                           const int8_t* xq, const float* xd,
                                           int tsz, int qb, float* g,
                                           float* u) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const size_t bo = (size_t)qb * (size_t)tsz;
  xp_blk32 cg[R];
  xp_blk32 cu[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    cg[r] = xp_load_blk32(qtype, gate + base[r] + bo);
    cu[r] = xp_load_blk32(qtype, up + base[r] + bo);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    g[r] += xp_dot_blk32<Int35>(cg[r], xq + (size_t)qb * 32, xd[qb]);
    u[r] += xp_dot_blk32<Int35>(cu[r], xq + (size_t)qb * 32, xd[qb]);
  }
}

template <int R, bool ParallelPack = false, bool WaveMax = false,
          bool Thin = false, bool Short27 = false, bool Rank31 = false, bool Int35 = false>
__global__ void __launch_bounds__(32 * (32 / R))
    xp_k_moe_gu_q(int qtype, const uint8_t* __restrict__ gate,
                  const uint8_t* __restrict__ up, size_t rb_k,
                  const int8_t* __restrict__ xq, const float* __restrict__ xd,
                  const int* __restrict__ ids, int8_t* __restrict__ hq,
                  float* __restrict__ hd, float limit, int n_used,
                  int n_expert, int k, int n_ff, int* rc, int group) {
  // Flash Next's 80 blocks have exactly two complete steps and one
  // 16-lane tail. Keep the ordinary dot products and ordered reductions.
  if constexpr (Thin) {
    qtype = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    k = 2560;
    n_ff = 640;
    n_used = 7;
    rb_k = 80 * 17;
  }
  if constexpr (Short27) {
    static_assert(Thin && R == 2 && ParallelPack && !WaveMax);
    group = 2;
  }
  __shared__ float vals[32];
  const int lane = (int)threadIdx.x & 31;
  const int w = (int)threadIdx.x >> 5;
  // A rank-major launch groups the same 32-row weight fragment across
  // tokens before advancing to the next rank. Results stay token-major.
  const int s = Rank31 ? (int)blockIdx.x * 7 + (int)blockIdx.y : (int)blockIdx.y;
  const int jb = (int)(Rank31 ? blockIdx.z : blockIdx.x) << 5;
  static_assert(!Rank31 || (Thin && R == 2 && ParallelPack && !WaveMax));
  const int t = s / n_used;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const bool ok = (id >= 0 && id < n_expert);
  if (!ok && threadIdx.x == 0) {
    *rc = SUPERROC_FP4_ERR_ARG;
  }
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k >> 5;
  const int stride = tsz * group;
  const int8_t* xqt = xq + (size_t)t * (size_t)k;
  const float* xdt = xd + (size_t)t * (size_t)nblk;
  size_t base[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    base[r] = ok ? xp_grouped_row(id, n_ff, jb + w * R + r, rb_k, tsz, group)
                 : 0;
  }
  float eg[R], eu[R], og[R], ou[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    eg[r] = eu[r] = og[r] = ou[r] = 0.f;
  }
  const int nsteps = nblk >> 5;
  const int tail = nblk & 31;
  int c = 0;
  for (; c + 1 < nsteps; c += 2) {
    xp_gu_step<R, Int35>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
                  eg, eu);
    xp_gu_step<R, Int35>(qtype, gate, up, base, xqt, xdt, stride,
                  lane + ((c + 1) << 5), og, ou);
  }
  if (c < nsteps) {
    xp_gu_step<R, Int35>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
                  eg, eu);
    ++c;
  }
  if (tail != 0 && lane < tail) {
    if ((c & 1) == 0) {
      xp_gu_step<R, Int35>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
                    eg, eu);
    } else {
      xp_gu_step<R, Int35>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
                    og, ou);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float g = xp_row_sum(eg[r], og[r], nblk);
    const float u = xp_row_sum(eu[r], ou[r], nblk);
    if (lane == 0) {
      vals[w * R + r] = superroc_fp4_swiglu_elem(g, u, limit);
    }
  }
  __syncthreads();
  {
    // One wave packs the 32 outputs. The pre-barrier vals writes come from
    // every wave of the block, so the __syncthreads() above stays. What the
    // wave path removes is the replicated serial work: without it every
    // participating lane re-runs the full ordered 32-step maximum (32 lanes
    // x 32 reads). With SUPERROC_FN_PACK_WAVE=1 the first wave instead does
    // one narrow read per lane plus a 5-step width-32 butterfly that keeps
    // the larger magnitude and the smaller index on exact ties -- the same
    // earliest-winner the serial scan picks for finite inputs. amax == 0
    // forces +0, matching the serial loop, which never replaces its +0
    // initial max on zeros (so a lone -0 input still yields +0 scale).
    // Only the final 32 independent quantizations and stores are distributed.
    if constexpr (ParallelPack || WaveMax) {
      if (threadIdx.x >= 32) return;
    }
    const float* xb = vals;
    float amax = 0.f;
    float max = 0.f;
    if constexpr (Short27) {
      // One magnitude per lane, then recover the first *signed* winner.
      // The scalar scan ignores NaNs and never replaces +0 with -0.
      const float v = xb[lane];
      const float mag = v == v ? fabsf(v) : 0.f;
      float peak = mag;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        peak = fmaxf(peak, __shfl(peak, lane ^ off, 32));
      // Every lane now holds a magnitude from the same 32-lane wave.
      const unsigned ties = (unsigned)__ballot(mag == peak);
      const int first = __ffs((int)ties) - 1;
      const float signed_peak = __shfl(v, first, 32);
      max = peak > 0.f ? signed_peak : 0.f;
    } else if constexpr (WaveMax) {
      float bv = xb[lane];
      // Like the ordered scan, ignore NaNs when selecting the scale.
      float ba = bv == bv ? fabsf(bv) : 0.f;
      int bi = lane;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float oa = __shfl(ba, lane ^ off, 32);
        const float ov = __shfl(bv, lane ^ off, 32);
        const int oi = __shfl(bi, lane ^ off, 32);
        if (oa > ba || (oa == ba && oi < bi)) {
          ba = oa;
          bv = ov;
          bi = oi;
        }
      }
      max = (ba == 0.f) ? 0.f : bv;
    } else {
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float v = xb[j];
        const float a = fabsf(v);
        if (a > amax) {
          amax = a;
          max = v;
        }
      }
    }
    const float d = max / 127.f;
    const float id = d != 0.f ? 1.0f / d : 0.f;
    const size_t o = (size_t)s * (size_t)n_ff + (size_t)jb;
    if constexpr (ParallelPack || WaveMax) {
      if (lane == 0) hd[o >> 5] = d;
      hq[o + lane] = (int8_t)roundf(vals[lane] * id);
    } else if (threadIdx.x == 0) {
      hd[o >> 5] = d;
      for (int j = 0; j < 32; ++j) hq[o + j] = (int8_t)roundf(vals[j] * id);
    }
  }
}

// Keep the same 32-row tile and Q8 scale while admitting smaller groups.
// Reuse a wave's registers for successive row pairs. A single workgroup
// barrier protects the original signed-maximum scan after all 32 rows.
template<int Waves, bool Int35 = false>
__global__ void __launch_bounds__(32 * Waves)
    xp_k_moe_gate35(const uint8_t* __restrict__ gate,
                    const uint8_t* __restrict__ up,
                    const int8_t* __restrict__ xq, const float* __restrict__ xd,
                    const int* __restrict__ ids, int8_t* __restrict__ hq,
                    float* __restrict__ hd, float limit, int n_expert, int* rc) {
  static_assert(Waves == 4 || Waves == 8);
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int ff = 640, nb = 80, tsz = 17, stride = tsz * 2;
  const int t = (int)blockIdx.x, s = t * 7 + (int)blockIdx.y;
  const int tile = (int)blockIdx.z * 32;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const bool ok = id >= 0 && id < n_expert;
  if (!ok && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int8_t* xqt = xq + t * (nb * 32);
  const float* xdt = xd + t * nb;
  __shared__ float vals[32];
#pragma unroll 1
  for (int p = wave; p < 16; p += Waves) {
    const size_t off = xp_grouped_row(ok ? id : 0, ff, tile + p * 2,
                                      nb * tsz, tsz, 2);
    const size_t base[2] = {ok ? off : 0, ok ? off + tsz : 0};
    float eg[2] = {}, eu[2] = {}, og[2] = {}, ou[2] = {};
    xp_gu_step<2, Int35>(type, gate, up, base, xqt, xdt, stride, lane, eg, eu);
    xp_gu_step<2, Int35>(type, gate, up, base, xqt, xdt, stride, lane + 32, og, ou);
    if (lane < 16)
      xp_gu_step<2, Int35>(type, gate, up, base, xqt, xdt, stride, lane + 64, eg, eu);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float g = xp_row_sum(eg[r], og[r], nb);
      const float u = xp_row_sum(eu[r], ou[r], nb);
      if (lane == 0) vals[2 * p + r] = superroc_fp4_swiglu_elem(g, u, limit);
    }
  }
  __syncthreads();
  if (wave != 0) return;
  float amax = 0.f, peak = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = vals[j], a = fabsf(v);
    if (a > amax) {
      amax = a;
      peak = v;
    }
  }
  const float d = peak / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  const int dst = s * ff + tile;
  if (lane == 0) hd[dst >> 5] = d;
  hq[dst + lane] = (int8_t)roundf(vals[lane] * inv);
}

template<int Waves, int Finish40 = 0, int Used = 7>
__global__ void __launch_bounds__(32 * Waves)
    xp_k_moe_half37(const uint8_t* __restrict__ gate,
                    const uint8_t* __restrict__ up,
                    const int8_t* __restrict__ xq, const float* __restrict__ xd,
                    const int* __restrict__ ids, int8_t* __restrict__ hq,
                    float* __restrict__ hd, float limit, int n_expert, int* rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static_assert(Waves == 2 || Waves == 4 || Waves == 8 || Waves == 16);
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int ff = 640, nb = 80, tsz = 17, stride = tsz * 2;
  const int t = (int)blockIdx.x, s = t * Used + (int)blockIdx.y;
  const int tile = (int)blockIdx.z * 32;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const bool ok = id >= 0 && id < n_expert;
  if (!ok && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int8_t* xqt = xq + t * (nb * 32);
  const float* xdt = xd + t * nb;
  __shared__ float vals[32];
#pragma unroll 1
  for (int p = wave; p < 16; p += Waves) {
    const size_t off = xp_grouped_row(ok ? id : 0, ff, tile + p * 2,
                                      nb * tsz, tsz, 2);
    // Each 16-lane half owns one grouped row. Fold the former lane+16
    // term locally after the lane+64 addition, then use the same tree.
    const int l = lane & 15, r = lane >> 4;
    const size_t base[1] = {ok ? off + r * tsz : 0};
    float g0[1]={}, u0[1]={}, g1[1]={}, u1[1]={};
    float g2[1]={}, u2[1]={}, g3[1]={}, u3[1]={};
    if constexpr (Finish40 == 2) {
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l,    g0,u0);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+64, g0,u0);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+16, g1,u1);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+32, g2,u2);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+48, g3,u3);
    } else {
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l,    g0,u0);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+16, g1,u1);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+32, g2,u2);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+48, g3,u3);
      xp_gu_step<1>(type,gate,up,base,xqt,xdt,stride,l+64, g0,u0);
    }
    const float g = (0.f + xp_row16_sum(g0[0]+g1[0])) + xp_row16_sum(g2[0]+g3[0]);
    const float u = (0.f + xp_row16_sum(u0[0]+u1[0])) + xp_row16_sum(u2[0]+u3[0]);
    if (!l) vals[2*p+r] = superroc_fp4_swiglu_elem(g,u,limit);
  }
  __syncthreads();
  if (wave != 0) return;
  float peak = 0.f;
  if constexpr (Finish40) {
    const float v = vals[lane];
    const float mag = v == v ? fabsf(v) : 0.f;
    float best = mag;
#pragma unroll
    for (int d = 16; d; d >>= 1)
      best = fmaxf(best, __shfl(best,lane^d,32));
    const unsigned ties = (unsigned)__ballot(best == mag);
    const float first = __shfl(v, __ffs((int)ties) - 1,32);
    peak = best > 0.f ? first : 0.f;
  } else {
    float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = vals[j], a = fabsf(v);
    if (a > amax) {
      amax = a;
      peak = v;
    }
  }
  }
  const float d = peak / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  const int dst = s * ff + tile;
  if (lane == 0) hd[dst >> 5] = d;
  hq[dst + lane] = (int8_t)roundf(vals[lane] * inv);
}

// EXPERT48. Each 32-row tile has 80 stripes, five per row pair.
// One stripe serves one wave. Codes occupy 2 * 512 contiguous bytes,
// followed in the tile's scale plane by 32 pairs of adjacent scale bytes.
__device__ __forceinline__ void xp_pack48_lane(
    const uint8_t* gate, const uint8_t* up, uint8_t* panel, int i) {
  const int stripe = i >> 5, lane = i & 31;
  const int src = (stripe * 32 + (lane & 15) * 2 + (lane >> 4)) * 17;
  auto* dst = reinterpret_cast<int4*>(panel) + stripe * 64 + lane;
  int4 g, u;
  __builtin_memcpy(&g, gate + src, 16);
  __builtin_memcpy(&u, up + src, 16);
  dst[0] = g;
  dst[32] = u;
  reinterpret_cast<uint16_t*>(panel + 81920)[i] =
      uint16_t(gate[src + 16]) | (uint16_t(up[src + 16]) << 8);
}

__global__ void xp_pack48_kernel(const uint8_t* gate, const uint8_t* up,
                                 uint8_t* dst) {
  const size_t tile = blockIdx.x;
  for (int i = threadIdx.x; i < 2560; i += 256)
    xp_pack48_lane(gate + tile * 43520, up + tile * 43520,
                   dst + tile * 87040, i);
}

__device__ __forceinline__ xp_blk32 xp_decode48(int4 packed, uint8_t scale) {
  const int w[4] = {packed.x, packed.y, packed.z, packed.w};
  xp_blk32 c;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int2 v = xp_fp4_codebook16(w[j]);
    c.vx[j] = v.x;
    c.vy[j] = v.y;
  }
  c.slo = c.shi = superroc_fp4_ue4m3_half(scale);
  return c;
}

__global__ void __launch_bounds__(128)
    xp_k_moe_expert48(const uint8_t* __restrict__ packed,
                    const int8_t* __restrict__ xq, const float* __restrict__ xd,
                    const int* __restrict__ ids, int8_t* __restrict__ hq,
                    float* __restrict__ hd, float limit, int n_expert, int* rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int Waves = 4, ff = 640, nb = 80;
  const int t = (int)blockIdx.x, s = t * 7 + (int)blockIdx.y;
  const int tile = (int)blockIdx.z * 32;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const bool ok = id >= 0 && id < n_expert;
  if (!ok && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int8_t* xqt = xq + t * (nb * 32);
  const float* xdt = xd + t * nb;
  const size_t tn = size_t(ok ? id : 0) * 20 + blockIdx.z;
  const uint8_t* panel = packed + tn * 87040;
  const int4* codes = reinterpret_cast<const int4*>(panel);
  const uint16_t* scales = reinterpret_cast<const uint16_t*>(panel + 81920);
  const int l = lane & 15, r = lane >> 4;
  __shared__ float vals[32];
#pragma unroll 1
  for (int p = wave; p < 16; p += Waves) {
    float g[4] = {}, u[4] = {};
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int stripe = p * 5 + j;
      const int qb = j * 16 + l;
      const int4 gc = codes[stripe * 64 + lane];
      const int4 uc = codes[stripe * 64 + lane + 32];
      const uint16_t gu = scales[stripe * 32 + lane];
      const xp_blk32 cg = xp_decode48(gc, uint8_t(gu));
      const xp_blk32 cu = xp_decode48(uc, uint8_t(gu >> 8));
      g[j & 3] += xp_dot_blk32(cg, xqt + qb * 32, xdt[qb]);
      u[j & 3] += xp_dot_blk32(cu, xqt + qb * 32, xdt[qb]);
    }
    const float a = (0.f + xp_row16_sum(g[0]+g[1])) + xp_row16_sum(g[2]+g[3]);
    const float b = (0.f + xp_row16_sum(u[0]+u[1])) + xp_row16_sum(u[2]+u[3]);
    if (!l) vals[2*p+r] = superroc_fp4_swiglu_elem(a,b,limit);
  }
  __syncthreads();
  if (wave != 0) return;
  float peak = 0.f;
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = vals[j], a = fabsf(v);
    if (a > amax) {
      amax = a;
      peak = v;
    }
  }
  const float d = peak / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  const int dst = s * ff + tile;
  if (lane == 0) hd[dst >> 5] = d;
  hq[dst + lane] = (int8_t)roundf(vals[lane] * inv);
}

// Four waves share one token of Q8 activations across 32 rows and both
// weight matrices. A nine-word stride gives distinct LDS banks to each
// of the 16 different block indices. The upper half reads identical words.
struct xp_act43_block {
  int q[8];
  float d;
};
static_assert(sizeof(xp_act43_block) == 36);

__device__ __forceinline__ void xp_act43_step(
    const uint8_t* gate, const uint8_t* up, int b,
    const xp_act43_block& x, float& g, float& u) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  const xp_blk32 cg = xp_load_blk32(type, gate + b * 34);
  const xp_blk32 cu = xp_load_blk32(type, up + b * 34);
  const auto* q = reinterpret_cast<const int8_t*>(x.q);
  g += xp_dot_blk32(cg, q, x.d);
  u += xp_dot_blk32(cu, q, x.d);
}

template<int Mode>
__global__ void __launch_bounds__(128)
    xp_k_moe_act43(const uint8_t* __restrict__ gate,
                   const uint8_t* __restrict__ up,
                   const int8_t* __restrict__ xq, const float* __restrict__ xd,
                   const int* __restrict__ ids, int8_t* __restrict__ hq,
                   float* __restrict__ hd, float limit, int n_expert, int* rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static_assert(Mode == 1 || Mode == 2);
  constexpr int ff = 640, nb = 80, tsz = 17;
  const int t = (int)blockIdx.x, s = t * 7 + (int)blockIdx.y;
  const int tile = (int)blockIdx.z * 32;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const bool ok = id >= 0 && id < n_expert;
  if (!ok && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int l = lane & 15, r = lane >> 4;
  const auto* q = reinterpret_cast<const int*>(xq + t * (nb * 32));
  const float* drow = xd + t * nb;
  __shared__ xp_act43_block bank[Mode == 1 ? nb : 1];
  xp_act43_block local[Mode == 2 ? 5 : 1];
  if constexpr (Mode == 1) {
    // Exactly five consecutive 128-word stripes. No over-read.
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int k = tid + 128 * i;
      bank[k / 8].q[k % 8] = q[k];
    }
    if (tid < nb) bank[tid].d = drow[tid];
    __syncthreads();
  } else {
    // Keep only this half-lane's five blocks live across four row pairs.
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int b = l + i * 16;
#pragma unroll
      for (int j = 0; j < 8; ++j) local[i].q[j] = q[b * 8 + j];
      local[i].d = drow[b];
    }
  }
  __shared__ float vals[32];
#pragma unroll 1
  for (int p = wave; p < 16; p += 4) {
    const size_t off = ok ? xp_grouped_row(id, ff, tile + p * 2 + r,
                                            nb * tsz, tsz, 2) : 0;
    float g[4] = {}, u[4] = {};
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int b = l + i * 16;
      const int k = i & 3;
      if constexpr (Mode == 1)
        xp_act43_step(gate + off, up + off, b, bank[b], g[k], u[k]);
      else
        xp_act43_step(gate + off, up + off, b, local[i], g[k], u[k]);
    }
    const float gate_sum = (0.f + xp_row16_sum(g[0]+g[1])) + xp_row16_sum(g[2]+g[3]);
    const float up_sum = (0.f + xp_row16_sum(u[0]+u[1])) + xp_row16_sum(u[2]+u[3]);
    if (!l) vals[2*p+r] = superroc_fp4_swiglu_elem(gate_sum,up_sum,limit);
  }
  __syncthreads();
  if (wave != 0) return;
  float amax = 0.f, peak = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = vals[j], a = fabsf(v);
    if (a > amax) {
      amax = a;
      peak = v;
    }
  }
  const float d = peak / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  const int dst = s * ff + tile;
  if (lane == 0) hd[dst >> 5] = d;
  hq[dst + lane] = (int8_t)roundf(vals[lane] * inv);
}

// Load and decode a grouped FAST fragment once for the one or two slots
// using this expert. Keep separate activation scales and FP32 accumulators.
template<int Fans>
__device__ __forceinline__ void xp_reuse40_step(
    const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
    int qb, int first, int second, float (&g)[Fans], float (&u)[Fans]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  const xp_blk32 cg = xp_load_blk32(type, gate + qb * 34);
  const xp_blk32 cu = xp_load_blk32(type, up + qb * 34);
#pragma unroll
  for (int h = 0; h < Fans; ++h) {
    const int a = (h ? second : first) * 80 + qb;
    g[h] += xp_dot_blk32(cg, xq + 32 * a, xd[a]);
    u[h] += xp_dot_blk32(cu, xq + 32 * a, xd[a]);
  }
}

template<int Waves, int Fans>
__device__ __forceinline__ void xp_reuse40_rows(
    const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
    int id, int tile, int first, int second, float limit, float* vals,
    int lane, int wave) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int l = lane & 15, r = lane >> 4;
#pragma unroll 1
  for (int p = wave; p < 16; p += Waves) {
    const size_t b = id < 0 ? 0 : xp_grouped_row(id, 640, tile + p * 2 + r, 1360, 17, 2);
    const auto* g = gate + b;
    const auto* u = up + b;
    float g0[Fans]={}, u0[Fans]={}, g1[Fans]={}, u1[Fans]={};
    float g2[Fans]={}, u2[Fans]={}, g3[Fans]={}, u3[Fans]={};
    // Match HALF37's local tail addition before the first row permute.
    xp_reuse40_step<Fans>(g,u,xq,xd,l,    first,second,g0,u0);
    xp_reuse40_step<Fans>(g,u,xq,xd,l+16, first,second,g1,u1);
    xp_reuse40_step<Fans>(g,u,xq,xd,l+32, first,second,g2,u2);
    xp_reuse40_step<Fans>(g,u,xq,xd,l+48, first,second,g3,u3);
    xp_reuse40_step<Fans>(g,u,xq,xd,l+64, first,second,g0,u0);
#pragma unroll
    for (int h = 0; h < Fans; ++h) {
      const float a = (0.f + xp_row16_sum(g0[h]+g1[h])) + xp_row16_sum(g2[h]+g3[h]);
      const float bup = (0.f + xp_row16_sum(u0[h]+u1[h])) + xp_row16_sum(u2[h]+u3[h]);
      if (!l) vals[32*h+2*p+r] = superroc_fp4_swiglu_elem(a,bup,limit);
    }
  }
}

template<int Waves>
__global__ void __launch_bounds__(32 * Waves)
    xp_k_moe_reuse40(const uint8_t* __restrict__ gate,
                     const uint8_t* __restrict__ up,
                     const int8_t* __restrict__ xq, const float* __restrict__ xd,
                     const int* __restrict__ ids, int8_t* __restrict__ hq,
                     float* __restrict__ hd, float limit, int n_expert, int* rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static_assert(Waves == 4 || Waves == 8);
  const int t = (int)blockIdx.x, s = t * 7 + (int)blockIdx.y;
  const int tile = (int)blockIdx.z * 32;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const bool ok = id >= 0 && id < n_expert;
  if (!ok && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  // Consecutive occurrences pair in slot order, even across rank changes.
  // Every wave ballots the same IDs, so followers exit as an entire block.
  const unsigned matches = (unsigned)__ballot(
      lane < 7 * (int)gridDim.x && ids[lane] == id);
  if (__builtin_popcount(matches & ((1u << s) - 1u)) & 1) return;
  const unsigned later = matches & ~((2u << s) - 1u);
  const int partner = later ? __builtin_ctz(later) : -1;
  __shared__ float vals[64];
  if (partner < 0)
    xp_reuse40_rows<Waves,1>(gate,up,xq,xd,ok ? id : -1,tile,t,0,
                              limit,vals,lane,wave);
  else
    xp_reuse40_rows<Waves,2>(gate,up,xq,xd,ok ? id : -1,tile,t,partner/7,
                              limit,vals,lane,wave);
  __syncthreads();
  if (wave > 1 || (wave && partner < 0)) return;
  const float* v = vals + 32 * wave;
  float amax = 0.f, peak = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float a = fabsf(v[j]);
    if (a > amax) {
      amax = a;
      peak = v[j];
    }
  }
  const float d = peak / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  const int dst = (wave ? partner : s) * 640 + tile;
  if (lane == 0) hd[dst >> 5] = d;
  hq[dst + lane] = (int8_t)roundf(v[lane] * inv);
}

// A single rank-major tile owns up to three matching slots. Decode
// each FAST fragment once, reusing it for the active fan count only.
template<int Fans>
__device__ __forceinline__ void xp_narrow34_step(
    const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
    int qb, const int* token, float (&g)[Fans][2], float (&u)[Fans][2]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int offset = (2 * qb + r) * 17;
    const xp_blk32 cg = xp_load_blk32(type, gate + offset);
    const xp_blk32 cu = xp_load_blk32(type, up + offset);
#pragma unroll
    for (int h = 0; h < Fans; ++h) {
      const int a = token[h] * 80 + qb;
      g[h][r] += xp_dot_blk32(cg, xq + 32 * a, xd[a]);
      u[h][r] += xp_dot_blk32(cu, xq + 32 * a, xd[a]);
    }
  }
}

template<int Fans>
__device__ __forceinline__ void xp_narrow34_body(
    const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
    unsigned mask, float limit, float* vals, int lane, int wave) {
  int token[Fans];
#pragma unroll
  for (int h = 0; h < Fans; ++h) {
    token[h] = __builtin_ctz(mask) / 7;
    mask &= mask - 1;
  }
  float eg[Fans][2] = {}, eu[Fans][2] = {}, og[Fans][2] = {}, ou[Fans][2] = {};
  xp_narrow34_step<Fans>(gate, up, xq, xd, lane, token, eg, eu);
  xp_narrow34_step<Fans>(gate, up, xq, xd, lane + 32, token, og, ou);
  if (lane < 16)
    xp_narrow34_step<Fans>(gate, up, xq, xd, lane + 64, token, eg, eu);
#pragma unroll
  for (int h = 0; h < Fans; ++h) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float g = xp_row_sum(eg[h][r], og[h][r], 80);
      const float u = xp_row_sum(eu[h][r], ou[h][r], 80);
      if (lane == 0)
        vals[32 * h + 2 * wave + r] = superroc_fp4_swiglu_elem(g, u, limit);
    }
  }
}

__global__ void __launch_bounds__(512)
    xp_k_moe_narrow34(const uint8_t* gate, const uint8_t* up,
                      const int8_t* xq, const float* xd, const int* ids,
                      int8_t* hq, float* hd, float limit, int n_expert, int* rc) {
  const int s = (int)blockIdx.x * 7 + (int)blockIdx.y;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
  const int tile = (int)blockIdx.z * 32;
  const bool valid = id >= 0 && id < n_expert;
  if (!valid && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  // All waves see the same mask. Followers leave as a whole block.
  // Reopen at each third match for synthetic IDs repeated within a row.
  const unsigned matches = (unsigned)__ballot(
      lane < 7 * (int)gridDim.x && ids[lane] == id);
  const unsigned previous = (1u << s) - 1u;
  if (__builtin_popcount(matches & previous) % 3) return;
  const unsigned own = matches & ~previous;
  const int remaining = __builtin_popcount(own);
  const int fans = remaining < 3 ? remaining : 3;
  const size_t off = xp_grouped_row(valid ? id : 0, 640, tile + wave * 2,
                                    1360, 17, 2);
  __shared__ float vals[3 * 32];
  if (fans == 1)
    xp_narrow34_body<1>(gate + off, up + off, xq, xd, own, limit, vals, lane, wave);
  else if (fans == 2)
    xp_narrow34_body<2>(gate + off, up + off, xq, xd, own, limit, vals, lane, wave);
  else
    xp_narrow34_body<3>(gate + off, up + off, xq, xd, own, limit, vals, lane, wave);
  __syncthreads();
  if (wave >= fans) return;
  unsigned pending = own;
  if (wave > 0) pending &= pending - 1;
  if (wave > 1) pending &= pending - 1;
  const int dst = __builtin_ctz(pending) * 640 + tile;
  const float* x = vals + 32 * wave;
  float amax = 0.f, peak = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float a = fabsf(x[j]);
    if (a > amax) {
      amax = a;
      peak = x[j];
    }
  }
  const float d = peak / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  if (lane == 0) hd[dst >> 5] = d;
  hq[dst + lane] = (int8_t)roundf(x[lane] * inv);
}

// Paired Flash Next verification. Adjacent occurrences of an expert in
// slot order share one decode, even when the router changed its top-k order.
// The owner writes each token's independent Q8 block in its original slot.
// No host routing, staging kernel or cross-workgroup synchronization.
__device__ __forceinline__ void xp_pair_step(
    const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
    int qb, int first, int second, float (&g)[2][2], float (&u)[2][2]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int offset = (2 * qb + r) * 17;
    const xp_blk32 cg = xp_load_blk32(type, gate + offset);
    const xp_blk32 cu = xp_load_blk32(type, up + offset);
    const int a = first * 80 + qb;
    g[0][r] += xp_dot_blk32(cg, xq + 32 * a, xd[a]);
    u[0][r] += xp_dot_blk32(cu, xq + 32 * a, xd[a]);
    if (second >= 0) {
      const int b = second * 80 + qb;
      g[1][r] += xp_dot_blk32(cg, xq + 32 * b, xd[b]);
      u[1][r] += xp_dot_blk32(cu, xq + 32 * b, xd[b]);
    }
  }
}

__global__ void __launch_bounds__(512)
    xp_k_moe_gu_pair(const uint8_t* __restrict__ gate,
                     const uint8_t* __restrict__ up,
                     const int8_t* __restrict__ xq, const float* __restrict__ xd,
                     const int* __restrict__ ids, int8_t* __restrict__ hq,
                     float* __restrict__ hd, float limit, int n_expert, int* rc) {
  constexpr int k = 2560, ff = 640, used = 7;
  const int s = (int)blockIdx.y;
  const int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const int lane = (int)threadIdx.x & 31;
  const int w = (int)threadIdx.x >> 5;
  const int jb = (int)blockIdx.x * 32;
  const bool ok = id >= 0 && id < n_expert;
  if (!ok && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  // Each wave sees the same mask of at most 21 slots. An odd rank
  // belongs to the previous matching slot. A third match is a new owner.
  const unsigned matches = (unsigned)__ballot(
      lane < (int)gridDim.y && ids[lane] == id);
  const unsigned lower = (1u << s) - 1;
  if (__popc(matches & lower) & 1) return;
  const unsigned later = matches & ~((2u << s) - 1);
  const int partner = later ? __builtin_ctz(later) : -1;
  const int t = s / used;
  const int other = partner < 0 ? -1 : partner / used;
  const size_t base = xp_grouped_row(ok ? id : 0, ff, jb + w * 2,
                                     (k / 32) * 17, 17, 2);
  float eg[2][2] = {}, eu[2][2] = {}, og[2][2] = {}, ou[2][2] = {};
  xp_pair_step(gate + base, up + base, xq, xd, lane, t, other, eg, eu);
  xp_pair_step(gate + base, up + base, xq, xd, lane + 32, t, other, og, ou);
  if (lane < 16)
    xp_pair_step(gate + base, up + base, xq, xd, lane + 64, t, other, eg, eu);
  __shared__ float vals[2][32];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (j && partner < 0) break;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float g = xp_row_sum(eg[j][r], og[j][r], 80);
      const float u = xp_row_sum(eu[j][r], ou[j][r], 80);
      if (!lane) vals[j][2 * w + r] = superroc_fp4_swiglu_elem(g, u, limit);
    }
  }
  __syncthreads();
  if (w >= (partner < 0 ? 1 : 2)) return;
  float amax = 0.f, max = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = vals[w][j];
    if (fabsf(v) > amax) {
      amax = fabsf(v);
      max = v;
    }
  }
  const float d = max / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  const int o = (w ? partner : s) * ff + jb;
  if (!lane) hd[o >> 5] = d;
  hq[o + lane] = (int8_t)roundf(vals[w][lane] * inv);
}

// ---- 2a. down + weighted slot sum, two slots per wave (row of <= 16
// blocks, n_used even). One wave per pair of output rows.
__global__ void __launch_bounds__(32)
    xp_k_moe_down2(int qtype, const uint8_t* __restrict__ down, size_t rb_ff,
                   const int* __restrict__ ids,
                   const float* __restrict__ weights,
                   const int8_t* __restrict__ hq,
                   const float* __restrict__ hd, float* __restrict__ y,
                   int n_used, int n_expert, int k, int n_ff, int m, int* rc,
                   int group) {
  const int lane = (int)threadIdx.x;
  const int half = lane >> 4;
  const int hl = lane & 15;
  const int tsz = superroc_fp4_type_size(qtype);
  const int stride = tsz * group;
  const int nb = n_ff >> 5;
  const int npair = (k + 1) >> 1;
  const int pairs = n_used >> 1;
  for (int pair = (int)blockIdx.x; pair < npair; pair += (int)gridDim.x) {
    const int j0 = pair << 1;
    const int j1 = j0 + 1;
    const bool has1 = j1 < k;
    for (int t = 0; t < m; ++t) {
      float a0 = 0.f;
      float a1 = 0.f;
      const int s_tok = t * n_used;
#pragma unroll 4
      for (int sp = 0; sp < pairs; ++sp) {
        const int s = s_tok + (sp << 1) + half;
        const int id = ids[s];
        const bool none = id == SUPERROC_FP4_NO_EXPERT;
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && !none && hl == 0) {
          *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base0 =
            ok ? xp_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
        const size_t base1 = (has1 && ok)
                                 ? xp_grouped_row(id, k, j1, rb_ff, tsz, group)
                                 : base0;
        float e0[1] = {0.f};
        float e1[1] = {0.f};
        if (hl < nb && !none) {
          xp_dot2(qtype, down + base0, down + base1, has1,
                  hq + (size_t)s * (size_t)n_ff, hd + (size_t)s * (size_t)nb,
                  stride, hl, e0, e1);
        }
        // Lanes past the row's blocks hold +0, as in the one-slot walk, whose
        // first (cross-row) add is therefore exact and is skipped here.
        const float r0 = xp_row16_sum(e0[0]);
        const float r1 = xp_row16_sum(e1[0]);
        const float p0 = 0.f + r0;
        const float p1 = has1 ? 0.f + r1 : 0.f;
        const float q0 = __shfl(p0, 16, 32);
        const float q1 = __shfl(p1, 16, 32);
        if (lane == 0) {
          const float wa = weights[s];
          const float wb = weights[s + 1];
          a0 += wa * p0;
          a1 += wa * p1;
          a0 += wb * q0;
          a1 += wb * q1;
        }
      }
      if (lane == 0) {
        y[(size_t)t * (size_t)k + (size_t)j0] = a0;
        if (has1) {
          y[(size_t)t * (size_t)k + (size_t)j1] = a1;
        }
      }
    }
  }
}

// ---- 2c. down + weighted slot sum, two rows per block, odd slot count.
//
// down2 pairs the slots two at a time and can only do that when the count is
// even. This arm takes the odd counts: the pairs cover slots 0..n_used-2 and
// one tail slot (n_used-1) is walked the way down1 walks a slot. The paired
// part is down2's own arithmetic, so an even count never changes behaviour --
// down2 still handles those; the tail is down1's arithmetic, so the last slot
// of an odd count is summed exactly as down1 would have summed it.
__global__ void __launch_bounds__(32)
    xp_k_moe_down2_odd(int qtype, const uint8_t* __restrict__ down,
                       size_t rb_ff, const int* __restrict__ ids,
                       const float* __restrict__ weights,
                       const int8_t* __restrict__ hq,
                       const float* __restrict__ hd, float* __restrict__ y,
                       int n_used, int n_expert, int k, int n_ff, int m,
                       int* rc, int group) {
  const int lane = (int)threadIdx.x;
  const int half = lane >> 4;
  const int hl = lane & 15;
  const int tsz = superroc_fp4_type_size(qtype);
  const int nb = n_ff >> 5;
  const int npair = (k + 1) >> 1;
  const int pairs = n_used >> 1;
  const bool has_tail = (n_used & 1) != 0;
  for (int pair = (int)blockIdx.x; pair < npair; pair += (int)gridDim.x) {
    const int j0 = pair << 1;
    const int j1 = j0 + 1;
    const bool has1 = j1 < k;
    int s = 0;
    for (int t = 0; t < m; ++t) {
      float a0 = 0.f;
      float a1 = 0.f;
      const int s_tok = t * n_used;
#pragma unroll 4
      for (int sp = 0; sp < pairs; ++sp) {
        const int s = s_tok + (sp << 1) + half;
        const int id = ids[s];
        const bool none = id == SUPERROC_FP4_NO_EXPERT;
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && !none && hl == 0) {
          *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base0 =
            ok ? xp_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
        const size_t base1 = (has1 && ok)
                                 ? xp_grouped_row(id, k, j1, rb_ff, tsz, group)
                                 : base0;
        float e0[1] = {0.f};
        float e1[1] = {0.f};
        if (hl < nb && !none) {
          xp_dot2(qtype, down + base0, down + base1, has1,
                  hq + (size_t)s * (size_t)n_ff, hd + (size_t)s * (size_t)nb,
                  tsz * group, hl, e0, e1);
        }
        const float r0 = xp_row16_sum(e0[0]);
        const float r1 = xp_row16_sum(e1[0]);
        const float p0 = 0.f + r0;
        const float p1 = has1 ? 0.f + r1 : 0.f;
        const float q0 = __shfl(p0, 16, 32);
        const float q1 = __shfl(p1, 16, 32);
        if (lane == 0) {
          const float wa = weights[s];
          const float wb = weights[s + 1];
          a0 += wa * p0;
          a1 += wa * p1;
          a0 += wb * q0;
          a1 += wb * q1;
        }
      }
      if (has_tail) {
        // One slot left: the walk, one row of blocks per wave.
        const int s = s_tok + (n_used - 1);
        const int id = ids[s];
        const bool none = id == SUPERROC_FP4_NO_EXPERT;
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && !none && lane == 0) {
          *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base0 =
            ok ? xp_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
        const size_t base1 = (has1 && ok)
                                 ? xp_grouped_row(id, k, j1, rb_ff, tsz, group)
                                 : base0;
        float e0 = 0.f;
        float e1 = 0.f;
        float o0 = 0.f;
        float o1 = 0.f;
        if (!none)
          xp_wave_walk2(qtype, down + base0, down + base1, has1,
                      hq + (size_t)s * (size_t)n_ff,
                      hd + (size_t)s * (size_t)nb, nb, tsz * group, lane, e0,
                      e1, o0, o1);
        const float p0 = xp_row_sum(e0, o0, nb);
        const float p1 = has1 ? xp_row_sum(e1, o1, nb) : 0.f;
        if (lane == 0) {
          a0 += weights[s] * p0;
          a1 += weights[s] * p1;
        }
      }
      if (lane == 0) {
        y[(size_t)t * (size_t)k + (size_t)j0] = a0;
        if (has1) {
          y[(size_t)t * (size_t)k + (size_t)j1] = a1;
        }
      }
    }
  }
}

// ---- 2b. down + weighted slot sum, one slot per step (any row length).
__global__ void __launch_bounds__(32)
    xp_k_moe_down1(int qtype, const uint8_t* __restrict__ down, size_t rb_ff,
                   const int* __restrict__ ids,
                   const float* __restrict__ weights,
                   const int8_t* __restrict__ hq,
                   const float* __restrict__ hd, float* __restrict__ y,
                   int n_used, int n_expert, int k, int n_ff, int m, int* rc,
                   int group) {
  const int lane = (int)threadIdx.x;
  const int tsz = superroc_fp4_type_size(qtype);
  const int nb = n_ff >> 5;
  const int npair = (k + 1) >> 1;
  for (int pair = (int)blockIdx.x; pair < npair; pair += (int)gridDim.x) {
    const int j0 = pair << 1;
    const int j1 = j0 + 1;
    const bool has1 = j1 < k;
    int s = 0;
    for (int t = 0; t < m; ++t) {
      float a0 = 0.f;
      float a1 = 0.f;
      for (int slot = 0; slot < n_used; ++slot, ++s) {
        const int id = ids[s];
        const bool none = id == SUPERROC_FP4_NO_EXPERT;
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && !none && lane == 0) {
          *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base0 =
            ok ? xp_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
        const size_t base1 = (has1 && ok)
                                 ? xp_grouped_row(id, k, j1, rb_ff, tsz, group)
                                 : base0;
        float e0 = 0.f;
        float e1 = 0.f;
        float o0 = 0.f;
        float o1 = 0.f;
        if (!none)
          xp_wave_walk2(qtype, down + base0, down + base1, has1,
                      hq + (size_t)s * (size_t)n_ff,
                      hd + (size_t)s * (size_t)nb, nb, tsz * group, lane, e0,
                      e1, o0, o1);
        const float p0 = xp_row_sum(e0, o0, nb);
        const float p1 = has1 ? xp_row_sum(e1, o1, nb) : 0.f;
        if (lane == 0) {
          a0 += weights[s] * p0;
          a1 += weights[s] * p1;
        }
      }
      if (lane == 0) {
        y[(size_t)t * (size_t)k + (size_t)j0] = a0;
        if (has1) {
          y[(size_t)t * (size_t)k + (size_t)j1] = a1;
        }
      }
    }
  }
}

// One wave per (token, pair) instead of serializing the whole verify
// batch on each output pair. Keep all seven weighted adds on the same
// lane and in slot order, with the original zero-padded reduction tree.
// TokenWaves > 1 places all token waves for one output pair in a CTA.
template<int TokenWaves>
__global__ void __launch_bounds__(32 * TokenWaves)
    xp_k_moe_down_thin(const uint8_t* __restrict__ down,
                       const int* __restrict__ ids,
                       const float* __restrict__ weights,
                       const int8_t* __restrict__ hq,
                       const float* __restrict__ hd, float* __restrict__ y,
                       int n_expert, int* rc, int group) {
  constexpr int k = 2560, n_ff = 640, nb = n_ff / 32, used = 7;
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST, tsz = 17;
  const int lane = (int)threadIdx.x & 31;
  const int j = (int)blockIdx.x * 2;
  const int t = TokenWaves == 1 ? (int)blockIdx.y : (int)threadIdx.x >> 5;
  float a0 = 0.f, a1 = 0.f;
#pragma unroll 2
  for (int i = 0; i < used; ++i) {
    const int s = t * used + i;
    const int id = ids[s];
    const bool none = id == SUPERROC_FP4_NO_EXPERT;
    const bool ok = id >= 0 && id < n_expert;
    if (!ok && !none && lane == 0) *rc = SUPERROC_FP4_ERR_ARG;
    const size_t b0 =
        ok ? xp_grouped_row(id, k, j, nb * tsz, tsz, group) : 0;
    const size_t b1 =
        ok ? xp_grouped_row(id, k, j + 1, nb * tsz, tsz, group) : 0;
    float e0 = 0.f, e1 = 0.f, o0 = 0.f, o1 = 0.f;
    if (!none)
      xp_wave_walk2(type, down + b0, down + b1, true, hq + s * n_ff,
                  hd + s * nb, nb, tsz * group, lane, e0, e1, o0, o1);
    const float p0 = xp_row_sum(e0, o0, nb);
    const float p1 = xp_row_sum(e1, o1, nb);
    if (lane == 0) {
      a0 += weights[s] * p0;
      a1 += weights[s] * p1;
    }
  }
  if (lane == 0) {
    y[t * k + j] = a0;
    y[t * k + j + 1] = a1;
  }
}

// For the 20-block FAST down row, pack four or eight independent rows in
// a wave. Preserve all nodes on the original 32-lane path to lane zero.
template<int Lanes>
__device__ __forceinline__ float xp_quarter45_dot(
    const uint8_t* w, const int8_t* hq, const float* hd, int l) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static_assert(Lanes == 4 || Lanes == 8);
  constexpr int count = 16 / Lanes;
  float v[count + 1] = {};
#pragma unroll
  for (int i = 0; i <= count; ++i) {
    const int b = l + i * Lanes;
    if (b < 20) {
      const xp_blk32 c = xp_load_blk32(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w + 34*b);
      v[i] += xp_dot_blk32(c, hq + 32*b, hd[b]);
    }
  }
  // The +16 tail contributes only to blocks 0..3. The remaining
  // cross-half partners were all positive zero in xp_wave_walk2.
  v[0] += v[count];
#pragma unroll
  for (int i = 1; i < count; ++i) v[i] += 0.f;
  if constexpr (Lanes == 4) {
    v[0] += v[2];
    v[1] += v[3];
  }
  float x = v[0] + v[1];
#pragma unroll
  for (int step = Lanes / 2; step; step >>= 1)
    x += __shfl_xor(x, step, 32);
  return 0.f + x;
}

template<int Rows, int Lanes>
__global__ void __launch_bounds__(224) xp_k_moe_quarter45(
    const uint8_t* __restrict__ down, const int* __restrict__ ids,
    const float* __restrict__ weights, const int8_t* __restrict__ hq,
    const float* __restrict__ hd, float* __restrict__ y, int n_expert, int* rc) {
  constexpr int k = 2560, cols = 32 / Lanes, slots = Rows * 7;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int j = int(blockIdx.x) * cols;
  const int col = lane / Lanes, l = lane % Lanes;
  __shared__ float parts[cols][slots];
#pragma unroll 1
  for (int i = wave; i < slots; i += 7) {
    const int s = (i % Rows) * 7 + i / Rows;
    const int id = ids[s];
    const bool none = id == SUPERROC_FP4_NO_EXPERT;
    const bool ok = id >= 0 && id < n_expert;
    if (!ok && !none && lane == 0) *rc = SUPERROC_FP4_ERR_ARG;
    const size_t b = xp_grouped_row(ok ? id : 0, k, j + col, 340, 17, 2);
    const float z = none ? 0.f : xp_quarter45_dot<Lanes>(down + b, hq + s*640, hd + s*20, l);
    if (!l) parts[col][s] = z;
  }
  __syncthreads();
  if (tid < Rows * (cols / 2)) {
    const int t = tid / (cols / 2);
    const int first = (tid % (cols / 2)) * 2;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int s = t * 7 + i;
      a0 += weights[s] * parts[first][s];
      a1 += weights[s] * parts[first + 1][s];
    }
    y[t * k + j + first] = a0;
    y[t * k + j + first + 1] = a1;
  }
}


// Separate workgroups in the same down launch. PACK33 data is final before
// gate/up starts. Neither arm consumes the other arm's results.
struct xp_shared50 {
  const uint8_t* w;
  const uint8_t* x;
  float* y;
  int stride;
};

template<int Rows>
__device__ __forceinline__ void xp_shared50_row(xp_shared50 a, int row, int lane) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  // Match MMVQ's four lanes per Q8 block. Each lane reduces 8 signed
  // products, rounds weight_scale * dot to F32, then uses a single FMA.
  float sum[Rows] = {};
  const int part = (lane & 3) * 8;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int b = i * 8 + lane / 4;
    if (b < 20) {
      const uint8_t* w = a.w + (row * 20 + b) * 34;
      int2 v;
      __builtin_memcpy(&v, w + 2 + part, 8);
      const float dw = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(w)));
#pragma unroll
      for (int t = 0; t < Rows; ++t) {
        const uint8_t* x = a.x + (t * a.stride + b) * 36;
        int2 u;
        __builtin_memcpy(&u, x + 4 + part, 8);
        const float dx = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(x)));
        int d = __builtin_amdgcn_sudot4(true, v.x, true, u.x, 0, false);
        d = __builtin_amdgcn_sudot4(true, v.y, true, u.y, d, false);
        const float p = dw * static_cast<float>(d);
        sum[t] = __builtin_fmaf(p, dx, sum[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < Rows; ++t) {
    // The lane-zero 16/8/4/2/1 tree has the same pairs as MMVQ scatter.
    const float v = xp_lane0_sum(sum[t]);
    if (lane == 0) a.y[t * 2560 + row] = v;
  }
}

// One CTA per output pair. Distribute the Used * Rows slots across
// waves in rank order. Only the two unweighted sums per slot pass
// through LDS, then one lane per token folds all Used in order.
template<int Rows, bool Int35 = false, bool Shared50 = false, int Used = 7>
__global__ void xp_k_moe_slots34(
    const uint8_t* __restrict__ down, const int* __restrict__ ids,
    const float* __restrict__ weights, const int8_t* __restrict__ hq,
    const float* __restrict__ hd, float* __restrict__ y, int n_expert, int* rc,
    xp_shared50 shared) {
  if constexpr (Shared50) {
    // 1,280 routed pairs followed by ceil(2,560 / 7) shared groups.
    // This branch is CTA-uniform, before the routed arm's barrier.
    if (blockIdx.x >= 1280) {
      const int row = (int(blockIdx.x) - 1280) * 7 + (threadIdx.x >> 5);
      if (row < 2560) xp_shared50_row<Rows>(shared, row, threadIdx.x & 31);
      return;
    }
  }
  constexpr int k = 2560, ff = 640, nb = 20, used = Used, tsz = 17;
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int slots = Rows * used;
  __shared__ float parts[2 * slots];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int waves = blockDim.x >> 5;
  const int j = (int)blockIdx.x * 2;
  for (int i = wave; i < slots; i += waves) {
    const int s = (i % Rows) * used + i / Rows;
    const int id = ids[s];
    const bool none = id == SUPERROC_FP4_NO_EXPERT;
    const bool ok = id >= 0 && id < n_expert;
    if (!ok && !none && lane == 0) *rc = SUPERROC_FP4_ERR_ARG;
    const size_t base = xp_grouped_row(ok ? id : 0, k, j, nb * tsz, tsz, 2);
    float e0 = 0.f, e1 = 0.f, o0 = 0.f, o1 = 0.f;
    if (!none)
      xp_wave_walk2<Int35>(type, down + base, down + base + tsz, true,
                  hq + s * ff, hd + s * nb, nb, 2 * tsz, lane, e0, e1, o0, o1);
    const float p0 = xp_row_sum(e0, o0, nb);
    const float p1 = xp_row_sum(e1, o1, nb);
    if (lane == 0) {
      parts[s] = p0;
      parts[slots + s] = p1;
    }
  }
  // Only local partials cross waves. The CTA never reuses this tile.
    __syncthreads();
  if ((int)threadIdx.x < Rows) {
    const int t = (int)threadIdx.x;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < used; ++i) {
      const int s = t * used + i;
      a0 += weights[s] * parts[s];
      a1 += weights[s] * parts[slots + s];
    }
    y[t * k + j] = a0;
    y[t * k + j + 1] = a1;
  }
}

// Qwen4 native verification, 64 blocks per gate/up row. Each half-wave
// owns one row of a group and folds the first cross-row add locally.
// kPlace reads the stack index of the model's expert id; the slot, the
// bounds check and the output row stay on that model id.
template<int Waves, int Type, bool kPlace>
__device__ __forceinline__ void xp_gu93_run(
    const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const int* __restrict__ ids, const int* __restrict__ place,
    int8_t* __restrict__ hq, float* __restrict__ hd, float limit, int n_expert,
    int* rc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static_assert(Waves == 2 || Waves == 4 || Waves == 8 || Waves == 16);
  static_assert(Type == SUPERROC_FP4_Q4_0_ROCMFP4_FAST ||
                Type == SUPERROC_FP4_Q5_0_ROCMFP5);
  constexpr int ff = 512, nb = 64;
  constexpr int tsz = Type == SUPERROC_FP4_Q5_0_ROCMFP5
                          ? ::superroc::core::kFp5BlockBytes
                          : 17;
  constexpr int stride = tsz * 2;
  const int t = (int)blockIdx.x, s = t * 8 + (int)blockIdx.y;
  const int tile = (int)blockIdx.z * 32;
  int id = ids[s];
  if (id == SUPERROC_FP4_NO_EXPERT) return;
  const int model = id;
  if constexpr (kPlace) {
    if (id >= 0 && id < n_expert)
      id = place[id];
    if (id == SUPERROC_FP4_NO_EXPERT) return;
  }
  const bool ok = model >= 0 && model < n_expert;
  if (!ok && threadIdx.x == 0) *rc = SUPERROC_FP4_ERR_ARG;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int8_t* xqt = xq + t * (nb * 32);
  const float* xdt = xd + t * nb;
  __shared__ float vals[32];
#pragma unroll 1
  for (int p = wave; p < 16; p += Waves) {
    const size_t off = xp_grouped_row(ok ? id : 0, ff, tile + p * 2,
                                      nb * tsz, tsz, 2);
    const int l = lane & 15, r = lane >> 4;
    const size_t base[1] = {ok ? off + r * tsz : 0};
    float g0[1]={}, u0[1]={}, g1[1]={}, u1[1]={};
    float g2[1]={}, u2[1]={}, g3[1]={}, u3[1]={};
    xp_gu_step<1>(Type,gate,up,base,xqt,xdt,stride,l,    g0,u0);
    xp_gu_step<1>(Type,gate,up,base,xqt,xdt,stride,l+16, g1,u1);
    xp_gu_step<1>(Type,gate,up,base,xqt,xdt,stride,l+32, g2,u2);
    xp_gu_step<1>(Type,gate,up,base,xqt,xdt,stride,l+48, g3,u3);
    const float g = (0.f + xp_row16_sum(g0[0]+g1[0])) + xp_row16_sum(g2[0]+g3[0]);
    const float u = (0.f + xp_row16_sum(u0[0]+u1[0])) + xp_row16_sum(u2[0]+u3[0]);
    if (!l) vals[2*p+r] = superroc_fp4_swiglu_elem(g,u,limit);
  }
  __syncthreads();
  if (wave != 0) return;
  float peak = 0.f;
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = vals[j], a = fabsf(v);
    if (a > amax) {
      amax = a;
      peak = v;
    }
  }
  const float d = peak / 127.f;
  const float inv = d != 0.f ? 1.0f / d : 0.f;
  const int dst = s * ff + tile;
  if (lane == 0) hd[dst >> 5] = d;
  hq[dst + lane] = (int8_t)roundf(vals[lane] * inv);
}

template<int Waves, int Type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST>
__global__ void __launch_bounds__(32 * Waves)
    xp_gu93(const uint8_t* __restrict__ gate,
                    const uint8_t* __restrict__ up,
                    const int8_t* __restrict__ xq, const float* __restrict__ xd,
                    const int* __restrict__ ids, int8_t* __restrict__ hq,
                    float* __restrict__ hd, float limit, int n_expert, int* rc) {
  xp_gu93_run<Waves, Type, false>(gate, up, xq, xd, ids, nullptr, hq, hd, limit,
                                  n_expert, rc);
}

template<int Waves, int Type>
__global__ void __launch_bounds__(32 * Waves)
    xp_gu93_placed(const uint8_t* __restrict__ gate,
                   const uint8_t* __restrict__ up,
                   const int8_t* __restrict__ xq, const float* __restrict__ xd,
                   const int* __restrict__ ids, const int* __restrict__ place,
                   int8_t* __restrict__ hq, float* __restrict__ hd, float limit,
                   int n_expert, int* rc) {
  xp_gu93_run<Waves, Type, true>(gate, up, xq, xd, ids, place, hq, hd, limit,
                                 n_expert, rc);
}

// A workgroup owns one token and two output channels. Each half-wave
// reduces exactly one slot. Preserve the ordered weight update in lane 0.
// With kPlace, an expert of the other stack counts as an empty slot. Add
// writes the second stack onto the first stack's sum.
template<int Waves, int Type, bool kPlace, bool Add>
__device__ __forceinline__ void xp_down93_run(
    const uint8_t* __restrict__ d, const int* __restrict__ ids,
    const int* __restrict__ place, const float* __restrict__ weights,
    const int8_t* __restrict__ hq, const float* __restrict__ hd,
    float* __restrict__ y, int* rc) {
  static_assert(Waves == 1 || Waves == 4);
  static_assert(Type == SUPERROC_FP4_Q4_0_ROCMFP4_FAST ||
                Type == SUPERROC_FP4_Q5_0_ROCMFP5);
  constexpr int tsz = Type == SUPERROC_FP4_Q5_0_ROCMFP5
                          ? ::superroc::core::kFp5BlockBytes
                          : 17;
  const int t = blockIdx.y, j = blockIdx.x * 2;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int hl = lane & 15;
  __shared__ float p[2][8];
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int z = wave; z < 4; z += Waves) {
    const int slot = z * 2 + (lane >> 4);
    const int s = t * 8 + slot;
    int id = ids[s];
    bool none = id == SUPERROC_FP4_NO_EXPERT;
    const int model = id;
    if constexpr (kPlace) {
      if (!none && (unsigned)id < 256) {
        id = place[id];
        if (id == SUPERROC_FP4_NO_EXPERT)
          none = true;
      }
    }
    const bool ok = (unsigned)model < 256;
    if (!ok && !none && !hl) *rc = SUPERROC_FP4_ERR_ARG;
    const size_t b =
        ok && !none ? xp_grouped_row(id, 2048, j, 16 * tsz, tsz, 2) : 0;
    float x = 0.f, u = 0.f;
    if (!none)
      xp_dot2(Type, d + b, d + b + (ok ? tsz : 0), true, hq + s * 512,
              hd + s * 16, 2 * tsz, hl, &x, &u);
    const float f0 = 0.f + xp_row16_sum(x);
    const float f1 = 0.f + xp_row16_sum(u);
    if constexpr (Waves == 1) {
      const float g0 = __shfl(f0,16,32), g1 = __shfl(f1,16,32);
      if (!lane) {
        a0 += weights[s] * f0;
        a1 += weights[s] * f1;
        a0 += weights[s+1] * g0;
        a1 += weights[s+1] * g1;
      }
    } else if (!hl) {
      p[0][slot] = f0;
      p[1][slot] = f1;
    }
  }
  if constexpr (Waves == 4) {
    __syncthreads();
    if (threadIdx.x) return;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
      const float w = weights[t*8+slot];
      a0 += w * p[0][slot];
      a1 += w * p[1][slot];
    }
  }
  if (!threadIdx.x) {
    if constexpr (Add) {
      y[t*2048+j] += a0;
      y[t*2048+j+1] += a1;
    } else {
      y[t*2048+j] = a0;
      y[t*2048+j+1] = a1;
    }
  }
}

template<int Waves, int Type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST>
__global__ void __launch_bounds__(32 * Waves)
xp_down93(const uint8_t* __restrict__ d, const int* __restrict__ ids,
          const float* __restrict__ weights, const int8_t* __restrict__ hq,
          const float* __restrict__ hd, float* __restrict__ y, int* rc) {
  xp_down93_run<Waves, Type, false, false>(d, ids, nullptr, weights, hq, hd, y,
                                           rc);
}

template<int Waves, int Type, bool Add>
__global__ void __launch_bounds__(32 * Waves)
xp_down93_placed(const uint8_t* __restrict__ d, const int* __restrict__ ids,
                 const int* __restrict__ place,
                 const float* __restrict__ weights, const int8_t* __restrict__ hq,
                 const float* __restrict__ hd, float* __restrict__ y, int* rc) {
  xp_down93_run<Waves, Type, true, Add>(d, ids, place, weights, hq, hd, y, rc);
}

// One stage of the placed narrow path. Waves stay 4, the default of the
// type-141 launch in superroc_xpert_moe_ffn48.
int xp_placed_gu_stage(const uint8_t* gate, const uint8_t* up, const int8_t* xq,
                       const float* xd, const int* ids, const int* place,
                       int8_t* hq, float* hd, float limit, int n_tokens,
                       int n_expert, int* rc, hipStream_t stream) {
  const dim3 rank((unsigned)n_tokens, 8, 16);
#if SUPERROC_XPERT_FP5
  xp_gu93_placed<4, SUPERROC_FP4_Q5_0_ROCMFP5><<<rank, 128, 0, stream>>>(
      gate, up, xq, xd, ids, place, hq, hd, limit, n_expert, rc);
#else
  xp_gu93_placed<4, SUPERROC_FP4_Q4_0_ROCMFP4_FAST>
      <<<rank, 128, 0, stream>>>(gate, up, xq, xd, ids, place, hq, hd, limit,
                                 n_expert, rc);
#endif
  return hipPeekAtLastError() == hipSuccess ? 0 : 1;
}

int xp_placed_down_stage(const uint8_t* down, const int* ids, const int* place,
                         const float* weights, const int8_t* hq,
                         const float* hd, float* y, int n_tokens, int* rc,
                         int add, hipStream_t stream) {
  const dim3 rows(1024, (unsigned)n_tokens);
#if SUPERROC_XPERT_FP5
  if (add)
    xp_down93_placed<4, SUPERROC_FP4_Q5_0_ROCMFP5, true>
        <<<rows, 128, 0, stream>>>(down, ids, place, weights, hq, hd, y, rc);
  else
    xp_down93_placed<4, SUPERROC_FP4_Q5_0_ROCMFP5, false>
        <<<rows, 128, 0, stream>>>(down, ids, place, weights, hq, hd, y, rc);
#else
  if (add)
    xp_down93_placed<4, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, true>
        <<<rows, 128, 0, stream>>>(down, ids, place, weights, hq, hd, y, rc);
  else
    xp_down93_placed<4, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, false>
        <<<rows, 128, 0, stream>>>(down, ids, place, weights, hq, hd, y, rc);
#endif
  return hipPeekAtLastError() == hipSuccess ? 0 : 1;
}

// Row counts this thread launched the narrow kernels for, one bit each.
thread_local unsigned xp_seen93 = 0;

#if SUPERROC_XPERT_FP5
// One launch for gate/up across both widths: each block serves one slot,
// so the width is uniform per block. High wins when the model expert lives
// there, else low. Grids and lanes match xp_placed_gu_stage.
template<int Waves>
__global__ void __launch_bounds__(32 * Waves)
xp_gu93_both(const uint8_t* __restrict__ gate_low,
             const uint8_t* __restrict__ up_low,
             const int* __restrict__ place_low,
             const uint8_t* __restrict__ gate_high,
             const uint8_t* __restrict__ up_high,
             const int* __restrict__ place_high,
             const int8_t* __restrict__ xq, const float* __restrict__ xd,
             const int* __restrict__ ids, int8_t* __restrict__ hq,
             float* __restrict__ hd, float limit, int n_expert, int* rc) {
  const int t = (int)blockIdx.x;
  const int s = t * 8 + (int)blockIdx.y;
  const int model = ids[s];
  int h = SUPERROC_FP4_NO_EXPERT;
  if (model != SUPERROC_FP4_NO_EXPERT && model >= 0 && model < n_expert)
    h = place_high[model];
  if (h != SUPERROC_FP4_NO_EXPERT) {
    xp_gu93_run<Waves, SUPERROC_FP4_Q5_0_ROCMFP5, true>(
        gate_high, up_high, xq, xd, ids, place_high, hq, hd, limit, n_expert,
        rc);
  } else {
    xp_gu93_run<Waves, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, true>(
        gate_low, up_low, xq, xd, ids, place_low, hq, hd, limit, n_expert,
        rc);
  }
}

// One launch for down across both widths: each block sums one token's eight
// slots, choosing the width per slot. Assigns y (never adds). Grids and
// lanes match xp_placed_down_stage.
template<int Waves>
__global__ void __launch_bounds__(32 * Waves)
xp_down93_both(const uint8_t* __restrict__ down_low,
               const int* __restrict__ place_low,
               const uint8_t* __restrict__ down_high,
               const int* __restrict__ place_high,
               const int* __restrict__ ids,
               const float* __restrict__ weights,
               const int8_t* __restrict__ hq, const float* __restrict__ hd,
               float* __restrict__ y, int* rc) {
  static_assert(Waves == 4);
  const int t = blockIdx.y, j = blockIdx.x * 2;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int hl = lane & 15;
  __shared__ float p[2][8];
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int z = wave; z < 4; z += Waves) {
    const int slot = z * 2 + (lane >> 4);
    const int s = t * 8 + slot;
    const int model = ids[s];
    bool none = model == SUPERROC_FP4_NO_EXPERT;
    const bool ok = (unsigned)model < 256;
    const uint8_t* d = down_low;
    int id = SUPERROC_FP4_NO_EXPERT;
    int tsz = 17;
    int qtype = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    if (!none && ok) {
      const int h = place_high[model];
      if (h != SUPERROC_FP4_NO_EXPERT) {
        id = h;
        d = down_high;
        tsz = ::superroc::core::kFp5BlockBytes;
        qtype = SUPERROC_FP4_Q5_0_ROCMFP5;
      } else {
        const int l = place_low[model];
        if (l != SUPERROC_FP4_NO_EXPERT) {
          id = l;
        } else {
          none = true;
        }
      }
    } else if (!none) {
      if (!hl) *rc = SUPERROC_FP4_ERR_ARG;
      none = true;
    }
    const size_t b =
        ok && !none ? xp_grouped_row(id, 2048, j, 16 * tsz, tsz, 2) : 0;
    float x = 0.f, u = 0.f;
    if (!none)
      xp_dot2(qtype, d + b, d + b + (ok ? tsz : 0), true, hq + s * 512,
              hd + s * 16, 2 * tsz, hl, &x, &u);
    const float f0 = 0.f + xp_row16_sum(x);
    const float f1 = 0.f + xp_row16_sum(u);
    if (!hl) {
      p[0][slot] = f0;
      p[1][slot] = f1;
    }
  }
  __syncthreads();
  if (threadIdx.x) return;
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const float w = weights[t * 8 + slot];
    a0 += w * p[0][slot];
    a1 += w * p[1][slot];
  }
  y[t * 2048 + j] = a0;
  y[t * 2048 + j + 1] = a1;
}
#endif

}  // namespace SUPERROC_XPERT_SPACE
#if SUPERROC_XPERT_FP5
using namespace SUPERROC_XPERT_SPACE;
#endif

// Test only: bit m is set once this thread launched the narrow kernels
// (SUPERROC_Q4_NARROW93) for m rows.
extern "C" unsigned superroc_xpert_narrow93_rows(void) {
#if SUPERROC_XPERT_FP5
  return xp_seen93;
#else
  return xp_seen93 | superroc_xpert_narrow93_rows_fp5();
#endif
}

// Test-only launch of the same two kernels and grids as PACK32 + GU4.
// Allows alternating a captured native graph and the opt-in graph.
extern "C" int superroc_xpert_control93(
    const uint8_t* g, const uint8_t* u, const uint8_t* d,
    const int8_t* xq, const float* xd, const int* ids, const float* weights,
    int rows, float limit, float* y, int8_t* hq, float* hd, int* rc, hipStream_t stream) {
  if (rows < 1 || rows > 3) return 1;
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  xp_k_moe_gu_q<4,true><<<dim3(16,rows*8),256,0,stream>>>(
      type,g,u,1088,xq,xd,ids,hq,hd,limit,8,256,2048,512,rc,2);
  xp_k_moe_down2<<<1024,32,0,stream>>>(
      type,d,272,ids,weights,hq,hd,y,8,256,2048,512,rows,rc,2);
  return hipPeekAtLastError() == hipSuccess ? 0 : 1;
}

#if SUPERROC_XPERT_FP5
extern "C" int superroc_xpert_placed_gu(
    const void* gate, const void* up, const int8_t* xq, const float* xd,
    const int* ids, const int* place, int8_t* hq, float* hd, float limit,
    int n_tokens, int n_expert, int* rc, hipStream_t stream) {
  return xp_placed_gu_stage(static_cast<const uint8_t*>(gate),
                            static_cast<const uint8_t*>(up), xq, xd, ids, place,
                            hq, hd, limit, n_tokens, n_expert, rc, stream);
}

extern "C" int superroc_xpert_placed_down(
    const void* down, const int* ids, const int* place, const float* weights,
    const int8_t* hq, const float* hd, float* y, int n_tokens, int* rc,
    int add, hipStream_t stream) {
  return xp_placed_down_stage(static_cast<const uint8_t*>(down), ids, place,
                              weights, hq, hd, y, n_tokens, rc, add, stream);
}

extern "C" int superroc_xpert_placed_both(
    const void* gate_low, const void* up_low, const int* place_low,
    const void* gate_high, const void* up_high, const int* place_high,
    const void* down_low, const void* down_high, const int8_t* xq,
    const float* xd, const int* ids, const float* weights, int n_tokens,
    int n_expert, float limit, float* y, int8_t* hq, float* hd, int* rc,
    hipStream_t stream) {
  const dim3 rank((unsigned)n_tokens, 8, 16);
  xp_gu93_both<4><<<rank, 128, 0, stream>>>(
      static_cast<const uint8_t*>(gate_low),
      static_cast<const uint8_t*>(up_low), place_low,
      static_cast<const uint8_t*>(gate_high),
      static_cast<const uint8_t*>(up_high), place_high, xq, xd, ids, hq, hd,
      limit, n_expert, rc);
  if (hipPeekAtLastError() != hipSuccess) return 1;
  const dim3 rows(1024, (unsigned)n_tokens);
  xp_down93_both<4><<<rows, 128, 0, stream>>>(
      static_cast<const uint8_t*>(down_low), place_low,
      static_cast<const uint8_t*>(down_high), place_high, ids, weights, hq, hd,
      y, rc);
  return hipPeekAtLastError() == hipSuccess ? 0 : 1;
}
#else
extern "C" int superroc_xpert_moe_placed(
    int low_type, const void* gate_low, const void* up_low,
    const void* down_low, const int* place_low, int high_type,
    const void* gate_high, const void* up_high, const void* down_high,
    const int* place_high, const int8_t* xq, const float* xd, const int* ids_d,
    const float* weights_d, int n_tokens, int n_used, int n_expert, int k,
    int n_ff, float limit, float* y, int8_t* hq, float* hd, int* rc, int group,
    int fused, hipStream_t stream) {
  if (low_type != SUPERROC_FP4_Q4_0_ROCMFP4_FAST ||
      high_type != SUPERROC_FP4_Q5_0_ROCMFP5) {
    return 1;
  }
  if (k != 2048 || n_ff != 512 || n_used != 8 || n_expert != 256 ||
      group != 2 || n_tokens < 1 || n_tokens > 3) {
    return 1;
  }
  if (gate_low == nullptr || up_low == nullptr || down_low == nullptr ||
      place_low == nullptr || gate_high == nullptr || up_high == nullptr ||
      down_high == nullptr || place_high == nullptr || xq == nullptr ||
      xd == nullptr || ids_d == nullptr || weights_d == nullptr ||
      y == nullptr || hq == nullptr || hd == nullptr || rc == nullptr) {
    return 1;
  }
  if (fused) {
    return superroc_xpert_placed_both_fp5(
        gate_low, up_low, place_low, gate_high, up_high, place_high, down_low,
        down_high, xq, xd, ids_d, weights_d, n_tokens, n_expert, limit, y, hq,
        hd, rc, stream);
  }
  if (xp_placed_gu_stage(static_cast<const uint8_t*>(gate_low),
                         static_cast<const uint8_t*>(up_low), xq, xd, ids_d,
                         place_low, hq, hd, limit, n_tokens, n_expert, rc,
                         stream) != 0) {
    return 1;
  }
  if (superroc_xpert_placed_gu_fp5(gate_high, up_high, xq, xd, ids_d,
                                   place_high, hq, hd, limit, n_tokens,
                                   n_expert, rc, stream) != 0) {
    return 1;
  }
  if (xp_placed_down_stage(static_cast<const uint8_t*>(down_low), ids_d,
                           place_low, weights_d, hq, hd, y, n_tokens, rc, 0,
                           stream) != 0) {
    return 1;
  }
  if (superroc_xpert_placed_down_fp5(down_high, ids_d, place_high, weights_d,
                                     hq, hd, y, n_tokens, rc, 1, stream) != 0) {
    return 1;
  }
  return 0;
}
#endif

extern "C" int superroc_xpert_moe_supported(int qtype, int n_tokens,
                                            int n_used, int k, int n_ff,
                                            int group) {
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
      qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
      qtype != SUPERROC_FP4_Q5_0_ROCMFP5) {
    return 0;
  }
  if (n_tokens < 1 || n_tokens > 8 || n_used < 1 || n_used > 64) {
    return 0;
  }
  if (k <= 0 || n_ff <= 0 || (k % 32) != 0 || (n_ff % 32) != 0) {
    return 0;
  }
  if (group < 1 || (group & (group - 1)) != 0) {
    return 0;
  }
  return 1;
}

extern "C" int superroc_xpert_moe_ffn(int qtype, const void* gate,
                                      const void* up, const void* down,
                                      const int8_t* xq, const float* xd,
                                      const int* ids_d,
                                      const float* weights_d, int n_tokens,
                                      int n_used, int n_expert, int k,
                                      int n_ff, float limit, float* y,
                                      int8_t* hq, float* hd, int* rc,
                                      int group, int gu_rows,
                                      hipStream_t stream) {
  return superroc_xpert_moe_ffn48(qtype, gate, up, down, xq, xd, ids_d,
      weights_d, n_tokens, n_used, n_expert, k, n_ff, limit, y, hq, hd,
      rc, group, gu_rows, stream, nullptr);
}

extern "C" int superroc_xpert_pack48(const void* gate, const void* up, void* dst,
                                      int experts, hipStream_t stream) {
  if (!gate || !up || !dst || reinterpret_cast<uintptr_t>(dst) % 16 ||
      experts < 1 || experts > 512) return SUPERROC_FP4_ERR_ARG;
  xp_pack48_kernel<<<20 * experts, 256, 0, stream>>>(
      static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
      static_cast<uint8_t*>(dst));
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" int superroc_xpert_moe_ffn48(int qtype, const void* gate,
                                      const void* up, const void* down,
                                      const int8_t* xq, const float* xd,
                                      const int* ids_d,
                                      const float* weights_d, int n_tokens,
                                      int n_used, int n_expert, int k,
                                      int n_ff, float limit, float* y,
                                      int8_t* hq, float* hd, int* rc,
                                      int group, int gu_rows,
                                      hipStream_t stream, const void* gu48) {
  if (!superroc_xpert_moe_supported(qtype, n_tokens, n_used, k, n_ff, group) ||
      gate == nullptr || up == nullptr || down == nullptr || xq == nullptr ||
      xd == nullptr || ids_d == nullptr || weights_d == nullptr ||
      y == nullptr || hq == nullptr || hd == nullptr || rc == nullptr) {
    return 1;
  }
#if !SUPERROC_XPERT_FP5
  if (qtype == SUPERROC_FP4_Q5_0_ROCMFP5) {
    return superroc_xpert_moe_ffn48_fp5(
        qtype, gate, up, down, xq, xd, ids_d, weights_d, n_tokens, n_used,
        n_expert, k, n_ff, limit, y, hq, hd, rc, group, gu_rows, stream, gu48);
  }
#endif
  const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
  const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
  const int n_slots = n_tokens * n_used;
  const dim3 gu_grid((unsigned)(n_ff >> 5), (unsigned)n_slots);
  const auto* g = static_cast<const uint8_t*>(gate);
  const auto* u = static_cast<const uint8_t*>(up);
  static const bool pack = [] {
    const char* e = std::getenv("SUPERROC_FN_PACK32");
    const bool on = e && e[0] == '1' && e[1] == '\0';
    if (on) std::fprintf(stderr, "SUPERROC_FN_PACK32 1\n");
    return on;
  }();
  static const bool wave = [] {
    const char* e = std::getenv("SUPERROC_FN_PACK_WAVE");
    const bool on = e && e[0] == '1' && e[1] == '\0';
    if (on) std::fprintf(stderr, "SUPERROC_FN_PACK_WAVE 1\n");
    return on;
  }();
  static const int thin = [] {
    const char* e = std::getenv("SUPERROC_FN_XPERT_THIN");
    return e && e[0] >= '1' && e[0] <= '3' && e[1] == 0 ? e[0] - '0' : 0;
  }();
  const bool eligible = thin && qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
                        k == 2560 && n_ff == 640 && n_used == 7 && n_tokens <= 3;
  const bool thin_gu = eligible && (thin & 1) && pack && !wave && gu_rows == 2;
  const bool thin_down = eligible && (thin & 2);
  // SUPERROC_FN_XPERT_SLOTS: 6, 8 or 10 slots at 1-3 rows without the shared
  // overlay take the slot-parallel kernels the MOE50 route uses (same
  // bytes). 1 = gate/up and down, 2 = gate/up only, 3 = down only.
  static const int xslots = [] {
    const char* e = std::getenv("SUPERROC_FN_XPERT_SLOTS");
    const int v = e && e[0] >= '1' && e[0] <= '3' && !e[1] ? e[0] - '0' : 0;
    if (v) std::fprintf(stderr, "SUPERROC_FN_XPERT_SLOTS %d\n", v);
    return v;
  }();
  const bool slots_route = xslots && gu48 == nullptr &&
                           qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST &&
                           k == 2560 && n_ff == 640 && group == 2 &&
                           n_tokens >= 1 && n_tokens <= 3 &&
                           (n_used == 6 || n_used == 8 || n_used == 10);
  const bool slots_gu = slots_route && xslots != 3;
  const bool slots_down = slots_route && xslots != 2;
  static const bool pair = [] {
    const char* e = std::getenv("SUPERROC_FN_XPERT_PAIR");
    return e && e[0] == '1' && !e[1];
  }();
  const bool pair_gu = pair &&
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && thin_gu && group == 2 &&
      n_tokens >= 2;
  static const bool short27 = [] {
    const char* e = std::getenv("SUPERROC_FN_SHORT27");
    return e && e[0] == '1' && !e[1];
  }();
  const bool short_gu = short27 &&
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && thin_gu && thin == 1 &&
      group == 2 && !pair;
  // Preserve the fused slot walk and its output layout. 1 tests both
  // scheduling changes, 2 only gate/up and 3 only down.
  static const int routed31 = [] {
    const char* e = std::getenv("SUPERROC_FN_ROUTED31");
    return e && e[0] >= '1' && e[0] <= '3' && !e[1] ? e[0] - '0' : 0;
  }();
  const bool rank31 = routed31 &&
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && thin_gu && thin == 1 &&
      group == 2 && !pair && !short27 && n_tokens >= 2 && n_tokens <= 3;
  const bool gu31 = rank31 && routed31 != 3;
  const bool down31 = rank31 && routed31 != 2;
  static const bool enable34 = [] {
    const char* e = std::getenv("SUPERROC_FN_NARROW34");
    return e && e[0] == '1' && !e[1];
  }();
  const bool narrow34 = enable34 &&
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && gu31 && down31;
  static const int gate35 = [] {
    const char* e = std::getenv("SUPERROC_FN_GATE35");
    return e && (e[0] == '4' || e[0] == '8') && !e[1] ? e[0] - '0' : 0;
  }();
  static const bool int35 = [] {
    const char* e = std::getenv("SUPERROC_FN_INT35");
    return e && (e[0] == '1' || e[0] == '3') && !e[1];
  }();
  const bool use_gate35 = gate35 && !enable34 && routed31 == 1 &&
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && thin_gu && thin == 1 &&
      group == 2 && !pair && !short27;
  static const int half37 = [] {
    const char* e = std::getenv("SUPERROC_FN_HALF37");
    return e && e[0] >= '1' && e[0] <= '4' && !e[1] ? e[0]-'0' : 0;
  }();
  if (rank31) {
    const auto log31 = [=] {
      std::fprintf(stderr, "SUPERROC_FN_ROUTED31 rows=%d gu=%d down=%d\n",
                   n_tokens, int(gu31), int(down31));
      return true;
    };
    if (n_tokens == 2) {
      static const bool once2 = log31();
      (void)once2;
    } else {
      static const bool once3 = log31();
      (void)once3;
    }
  }
  if ((thin_gu && !pair_gu) || thin_down) {
    static const bool logged = [=] {
      std::fprintf(stderr, "SUPERROC_FN_XPERT_THIN gu=%d down=%d group=%d rows=%d\n",
                   int(thin_gu && !pair_gu), int(thin_down), group, n_tokens);
      return true;
    }();
    (void)logged;
  }
  static const int request93 = [] {
    const char* v = std::getenv("SUPERROC_Q4_NARROW93");
    return v && *v >= '1' && *v <= '8' && !v[1] ? *v-'0' : 0;
  }();
  const int tsz93 = superroc_fp4_type_size(qtype);
  const int mode93 = request93 && n_tokens >= 1 && n_tokens <= 3 &&
      (qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST ||
       qtype == SUPERROC_FP4_Q5_0_ROCMFP5) &&
      k == 2048 && n_ff == 512 && n_expert == 256 && n_used == 8 &&
      group == 2 && gu_rows == 4 &&
      rb_k == (size_t)64 * (size_t)tsz93 &&
      rb_ff == (size_t)16 * (size_t)tsz93 && pack && !wave && !gu48
      ? request93
      : 0;
  // 1/2 gate only, 3/4 down only, 5..8 cross both schedules.
  const int gu93 = mode93 == 3 || mode93 == 4 ? 0 : mode93;
  const int down93 = mode93 == 3 || mode93 == 5 || mode93 == 6 ? 4 :
                     mode93 == 4 || mode93 >= 7 ? 1 : 0;
  if (mode93) {
    if (!(xp_seen93 & (1u << n_tokens))) {
      std::fprintf(stderr, "SUPERROC_Q4_NARROW93 rows=%d mode=%d gu=%d down=%d\n",
                   n_tokens, mode93, gu93 ? (gu93 & 1 ? 4 : 8) : 0, down93);
      xp_seen93 |= 1u << n_tokens;
    }
  }
  if (slots_gu) {
    const dim3 by_rank((unsigned)n_tokens, (unsigned)n_used, 20);
    if (n_used == 10)
      xp_k_moe_half37<4, 0, 10><<<by_rank, 128, 0, stream>>>(
          g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    else if (n_used == 8)
      xp_k_moe_half37<4, 0, 8><<<by_rank, 128, 0, stream>>>(
          g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    else
      xp_k_moe_half37<4, 0, 6><<<by_rank, 128, 0, stream>>>(
          g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
  } else if (gu93) {
    const dim3 rank((unsigned)n_tokens, 8, 16);
#if SUPERROC_XPERT_FP5
    if (qtype == SUPERROC_FP4_Q5_0_ROCMFP5) {
      if (gu93 & 1)
        xp_gu93<4, SUPERROC_FP4_Q5_0_ROCMFP5><<<rank, 128, 0, stream>>>(
            g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
      else
        xp_gu93<8, SUPERROC_FP4_Q5_0_ROCMFP5><<<rank, 256, 0, stream>>>(
            g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    } else
#endif
    if (gu93 & 1) {
      xp_gu93<4><<<rank,128,0,stream>>>(g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
    } else {
      xp_gu93<8><<<rank,256,0,stream>>>(g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
    }
  } else if (pair_gu) {
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_FN_XPERT_PAIR group=2\n");
      return true;
    }();
    (void)logged;
    xp_k_moe_gu_pair<<<gu_grid, 512, 0, stream>>>(
        g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
  } else if (short_gu) {
    static const bool logged = [] {
      std::fprintf(stderr, "SUPERROC_FN_SHORT27 1 group=2 ballot pack\n");
      return true;
    }();
    (void)logged;
    xp_k_moe_gu_q<2, true, false, true, true><<<gu_grid, 512, 0, stream>>>(
        qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
        n_ff, rc, group);
  } else if (narrow34) {
    const dim3 by_rank((unsigned)n_tokens, 7, 20);
    xp_k_moe_narrow34<<<by_rank, 512, 0, stream>>>(
        g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    static thread_local unsigned logged = 0;
    if (!(logged & (1u << n_tokens))) {
      std::fprintf(stderr, "SUPERROC_FN_NARROW34 rows=%d fanout=3\n", n_tokens);
      logged |= 1u << n_tokens;
    }
  } else if (int35 && qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && thin_gu &&
             thin == 1 && group == 2 && !pair && !short27 && routed31 == 1 &&
             n_tokens >= 1 && n_tokens <= 3) {
    const dim3 by_rank((unsigned)n_tokens, 7, 20);
    if (use_gate35 && gate35 == 8)
      xp_k_moe_gate35<8, true><<<by_rank, 256, 0, stream>>>(
          g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    else if (use_gate35)
      xp_k_moe_gate35<4, true><<<by_rank, 128, 0, stream>>>(
          g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    else if (gu31)
      xp_k_moe_gu_q<2, true, false, true, false, true, true><<<by_rank, 512, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    else
      xp_k_moe_gu_q<2, true, false, true, false, false, true><<<gu_grid, 512, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    static thread_local unsigned seen = 0;
    if (!(seen & (1u << n_tokens))) {
      std::fprintf(stderr, "SUPERROC_FN_INT35 narrow gate rows=%d gate35=%d\n",
                   n_tokens, use_gate35 ? gate35 : 0);
      seen |= 1u << n_tokens;
    }
  } else if (half37 && !gate35 && !enable34 && !int35 &&
             qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST && thin_gu && thin == 1 &&
             group == 2 && !pair && !short27 && routed31 == 1) {
    const dim3 by_rank((unsigned)n_tokens, 7, 20);
    static const int reuse40 = [] {
      const char* e = std::getenv("SUPERROC_FN_REUSE40");
      return e && (*e == '1' || *e == '2') && !e[1] ? *e - '0' : 0;
    }();
    static const int finish40 = [] {
      const char* e = std::getenv("SUPERROC_FN_FINISH40");
      return e && (*e=='1' || *e=='2') && !e[1] ? *e-'0' : 0;
    }();
    static const int act43 = [] {
      const char* e = std::getenv("SUPERROC_FN_ACT43");
      return e && (*e == '1' || *e == '2') && !e[1] ? *e - '0' : 0;
    }();
    if (gu48 && half37 == 3 && !act43 && !reuse40 && !finish40 &&
        n_expert > 0 && n_expert <= 512 && reinterpret_cast<uintptr_t>(gu48) % 16 == 0) {
      xp_k_moe_expert48<<<by_rank,128,0,stream>>>(
          static_cast<const uint8_t*>(gu48),xq,xd,ids_d,hq,hd,limit,n_expert,rc);
      static thread_local unsigned seen48 = 0;
      if (!(seen48 & (1u << n_tokens))) {
        std::fprintf(stderr, "SUPERROC_FN_EXPERT48 rows=%d experts=%d\n", n_tokens, n_expert);
        seen48 |= 1u << n_tokens;
      }
    } else if (act43 && half37 == 3 && !reuse40 && !finish40) {
      if (act43 == 1)
        xp_k_moe_act43<1><<<by_rank,128,0,stream>>>(
            g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
      else
        xp_k_moe_act43<2><<<by_rank,128,0,stream>>>(
            g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
      static thread_local unsigned seen43 = 0;
      if (!(seen43 & (1u << n_tokens))) {
        std::fprintf(stderr, "SUPERROC_FN_ACT43 rows=%d mode=%d\n", n_tokens, act43);
        seen43 |= 1u << n_tokens;
      }
    } else if (finish40 && half37 == 3 && !reuse40) {
      if (finish40==1)
        xp_k_moe_half37<4,1><<<by_rank,128,0,stream>>>(
            g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
      else
        xp_k_moe_half37<4,2><<<by_rank,128,0,stream>>>(
            g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
      static thread_local unsigned done40 = 0;
      if (!(done40 & (1u << n_tokens))) {
        std::fprintf(stderr, "SUPERROC_FN_FINISH40 rows=%d mode=%d\n", n_tokens, finish40);
        done40 |= 1u << n_tokens;
      }
    } else if (reuse40 && half37 == 3 && rank31) {
      if (reuse40 == 1)
        xp_k_moe_reuse40<4><<<by_rank,128,0,stream>>>(
            g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
      else
        xp_k_moe_reuse40<8><<<by_rank,256,0,stream>>>(
            g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
      static thread_local unsigned seen40 = 0;
      if (!(seen40 & (1u << n_tokens))) {
        std::fprintf(stderr, "SUPERROC_FN_REUSE40 rows=%d waves=%d\n",
                     n_tokens, 4 * reuse40);
        seen40 |= 1u << n_tokens;
      }
    } else if (half37==1)
      xp_k_moe_half37<16><<<by_rank,512,0,stream>>>(
          g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
    else if (half37==2)
      xp_k_moe_half37<8><<<by_rank,256,0,stream>>>(
          g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
    else if (half37==3)
      xp_k_moe_half37<4><<<by_rank,128,0,stream>>>(
          g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
    else
      xp_k_moe_half37<2><<<by_rank,64,0,stream>>>(
          g,u,xq,xd,ids_d,hq,hd,limit,n_expert,rc);
    static thread_local unsigned seen37 = 0;
    if (!(seen37 & (1u << n_tokens))) {
      std::fprintf(stderr, "SUPERROC_FN_HALF37 rows=%d mode=%d\n", n_tokens, half37);
      seen37 |= 1u << n_tokens;
    }
  } else if (use_gate35) {
    const dim3 by_rank((unsigned)n_tokens, 7, 20);
    if (gate35 == 8)
      xp_k_moe_gate35<8><<<by_rank, 256, 0, stream>>>(
          g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    else
      xp_k_moe_gate35<4><<<by_rank, 128, 0, stream>>>(
          g, u, xq, xd, ids_d, hq, hd, limit, n_expert, rc);
    static thread_local unsigned logged = 0;
    if (!(logged & (1u << n_tokens))) {
      std::fprintf(stderr, "SUPERROC_FN_GATE35 rows=%d waves=%d\n", n_tokens, gate35);
      logged |= 1u << n_tokens;
    }
  } else if (gu31) {
    const dim3 by_rank((unsigned)n_tokens, 7, 20);
    xp_k_moe_gu_q<2, true, false, true, false, true><<<by_rank, 512, 0, stream>>>(
        qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
        n_ff, rc, group);
  } else if (thin_gu) {
    xp_k_moe_gu_q<2, true, false, true><<<gu_grid, 512, 0, stream>>>(
        qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
        n_ff, rc, group);
  } else if (wave) {
    if (gu_rows == 1) {
      xp_k_moe_gu_q<1, true, true><<<gu_grid, 1024, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    } else if (gu_rows == 2) {
      xp_k_moe_gu_q<2, true, true><<<gu_grid, 512, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    } else {
      xp_k_moe_gu_q<4, true, true><<<gu_grid, 256, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    }
  } else if (pack) {
    if (gu_rows == 1) {
      xp_k_moe_gu_q<1, true><<<gu_grid, 1024, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    } else if (gu_rows == 2) {
      xp_k_moe_gu_q<2, true><<<gu_grid, 512, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    } else {
      xp_k_moe_gu_q<4, true><<<gu_grid, 256, 0, stream>>>(
          qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
          n_ff, rc, group);
    }
  } else if (gu_rows == 1) {
    xp_k_moe_gu_q<1><<<gu_grid, 1024, 0, stream>>>(
        qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
        n_ff, rc, group);
  } else if (gu_rows == 2) {
    xp_k_moe_gu_q<2><<<gu_grid, 512, 0, stream>>>(
        qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
        n_ff, rc, group);
  } else {
    xp_k_moe_gu_q<4><<<gu_grid, 256, 0, stream>>>(
        qtype, g, u, rb_k, xq, xd, ids_d, hq, hd, limit, n_used, n_expert, k,
        n_ff, rc, group);
  }
  const auto* d = static_cast<const uint8_t*>(down);
  const unsigned grid = (unsigned)((k + 1) >> 1);
  static const int slots34 = [] {
    const char* v = std::getenv("SUPERROC_FN_SLOTS34");
    return v && (v[0] == '4' || v[0] == '7') && !v[1] ? v[0]-'0' : 0;
  }();
  if (slots_down) {
    const unsigned threads = 32u * (unsigned)n_used;
    if (n_used == 10) {
      switch (n_tokens) {
        case 1: xp_k_moe_slots34<1, false, false, 10><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 2: xp_k_moe_slots34<2, false, false, 10><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 3: xp_k_moe_slots34<3, false, false, 10><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
      }
    } else if (n_used == 8) {
      switch (n_tokens) {
        case 1: xp_k_moe_slots34<1, false, false, 8><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 2: xp_k_moe_slots34<2, false, false, 8><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 3: xp_k_moe_slots34<3, false, false, 8><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
      }
    } else {
      switch (n_tokens) {
        case 1: xp_k_moe_slots34<1, false, false, 6><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 2: xp_k_moe_slots34<2, false, false, 6><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 3: xp_k_moe_slots34<3, false, false, 6><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
      }
    }
  } else if (down93) {
    const dim3 rows(1024, (unsigned)n_tokens);
#if SUPERROC_XPERT_FP5
    if (qtype == SUPERROC_FP4_Q5_0_ROCMFP5) {
      if (down93 == 4)
        xp_down93<4, SUPERROC_FP4_Q5_0_ROCMFP5><<<rows, 128, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, rc);
      else
        xp_down93<1, SUPERROC_FP4_Q5_0_ROCMFP5><<<rows, 32, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, rc);
    } else
#endif
    if (down93 == 4) {
      xp_down93<4><<<rows,128,0,stream>>>(d,ids_d,weights_d,hq,hd,y,rc);
    } else {
      xp_down93<1><<<rows,32,0,stream>>>(d,ids_d,weights_d,hq,hd,y,rc);
    }
  } else if (slots34 && thin_gu && thin == 1 && group == 2 && !pair && !short27 &&
      routed31 == 1 && n_tokens >= 1 && n_tokens <= 3) {
    const unsigned threads = 32u * slots34;
    static const int quarter45 = [] {
      const char* e = std::getenv("SUPERROC_FN_QUARTER45");
      return e && (*e == '1' || *e == '2') && !e[1] ? *e - '0' : 0;
    }();
    if (quarter45 && slots34 == 7 && !int35) {
      if (quarter45 == 1) {
        switch (n_tokens) {
          case 1: xp_k_moe_quarter45<1,8><<<640,224,0,stream>>>(
              d, ids_d, weights_d, hq, hd, y, n_expert, rc); break;
          case 2: xp_k_moe_quarter45<2,8><<<640,224,0,stream>>>(
              d, ids_d, weights_d, hq, hd, y, n_expert, rc); break;
          case 3: xp_k_moe_quarter45<3,8><<<640,224,0,stream>>>(
              d, ids_d, weights_d, hq, hd, y, n_expert, rc); break;
        }
      }
      else {
        switch (n_tokens) {
          case 1: xp_k_moe_quarter45<1,4><<<320,224,0,stream>>>(
              d, ids_d, weights_d, hq, hd, y, n_expert, rc); break;
          case 2: xp_k_moe_quarter45<2,4><<<320,224,0,stream>>>(
              d, ids_d, weights_d, hq, hd, y, n_expert, rc); break;
          case 3: xp_k_moe_quarter45<3,4><<<320,224,0,stream>>>(
              d, ids_d, weights_d, hq, hd, y, n_expert, rc); break;
        }
      }
      static thread_local unsigned seen45 = 0;
      if (!(seen45 & (1u << n_tokens))) {
        std::fprintf(stderr, "SUPERROC_FN_QUARTER45 rows=%d mode=%d\n", n_tokens, quarter45);
        seen45 |= 1u << n_tokens;
      }
    } else if (int35) {
      switch (n_tokens) {
        case 1: xp_k_moe_slots34<1, true><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 2: xp_k_moe_slots34<2, true><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 3: xp_k_moe_slots34<3, true><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
      }
    } else {
      switch (n_tokens) {
        case 1: xp_k_moe_slots34<1><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 2: xp_k_moe_slots34<2><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
        case 3: xp_k_moe_slots34<3><<<grid, threads, 0, stream>>>(
            d, ids_d, weights_d, hq, hd, y, n_expert, rc, xp_shared50{}); break;
      }
    }
    static thread_local unsigned logged = 0;
    if (!(logged & (1u << n_tokens))) {
      if (int35) std::fprintf(stderr, "SUPERROC_FN_INT35 narrow down rows=%d\n", n_tokens);
      std::fprintf(stderr, "SUPERROC_FN_SLOTS34 rows=%d waves=%d\n", n_tokens, slots34);
      logged |= 1u << n_tokens;
    }
  } else if (down31 && n_tokens == 2) {
    xp_k_moe_down_thin<2><<<grid, 64, 0, stream>>>(
        d, ids_d, weights_d, hq, hd, y, n_expert, rc, group);
  } else if (down31) {
    xp_k_moe_down_thin<3><<<grid, 96, 0, stream>>>(
        d, ids_d, weights_d, hq, hd, y, n_expert, rc, group);
  } else if (thin_down) {
    const dim3 thin_grid(grid, (unsigned)n_tokens);
    xp_k_moe_down_thin<1><<<thin_grid, 32, 0, stream>>>(
        d, ids_d, weights_d, hq, hd, y, n_expert, rc, group);
  } else if ((n_ff >> 5) <= 16) {
    if ((n_used & 1) == 0) {
      xp_k_moe_down2<<<grid, 32, 0, stream>>>(
          qtype, d, rb_ff, ids_d, weights_d, hq, hd, y, n_used, n_expert, k,
          n_ff, n_tokens, rc, group);
    } else {
      xp_k_moe_down2_odd<<<grid, 32, 0, stream>>>(
          qtype, d, rb_ff, ids_d, weights_d, hq, hd, y, n_used, n_expert, k,
          n_ff, n_tokens, rc, group);
    }
  } else {
    xp_k_moe_down1<<<grid, 32, 0, stream>>>(qtype, d, rb_ff, ids_d, weights_d,
                                            hq, hd, y, n_used, n_expert, k,
                                            n_ff, n_tokens, rc, group);
  }
  return hipPeekAtLastError() == hipSuccess ? 0 : 1;
}


extern "C" int superroc_xpert_moe50(const void* gate, const void* up, const void* down,
                         const int8_t* xq, const float* xd, const int* ids,
                         const float* weights, int rows, int experts, float* y,
                         int8_t* hq, float* hd, int* rc, const void* shared_w,
                         const void* shared_q, int stride, float* shared_out,
                         int used, hipStream_t stream) {
  if (!gate || !up || !down || !xq || !xd || !ids || !weights || !y ||
      !hq || !hd || !rc || !shared_w || !shared_q || !shared_out ||
      shared_out == y || rows < 1 || rows > 3 || stride < 20 ||
      (used != 6 && used != 7 && used != 8 && used != 10) ||
      experts < 1 || experts > 512 ||
      ((reinterpret_cast<uintptr_t>(shared_w) |
        reinterpret_cast<uintptr_t>(shared_q)) & 1u)) return SUPERROC_FP4_ERR_ARG;
  const xp_shared50 shared{static_cast<const uint8_t*>(shared_w),
                           static_cast<const uint8_t*>(shared_q), shared_out, stride};
  const auto* d = static_cast<const uint8_t*>(down);
  const dim3 by_rank(static_cast<unsigned>(rows), static_cast<unsigned>(used), 20);
  if (used == 10) {
    xp_k_moe_half37<4, 0, 10><<<by_rank,128,0,stream>>>(
        static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
        xq, xd, ids, hq, hd, 0.0f, experts, rc);
  } else if (used == 8) {
    xp_k_moe_half37<4, 0, 8><<<by_rank,128,0,stream>>>(
        static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
        xq, xd, ids, hq, hd, 0.0f, experts, rc);
  } else if (used == 6) {
    xp_k_moe_half37<4, 0, 6><<<by_rank,128,0,stream>>>(
        static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
        xq, xd, ids, hq, hd, 0.0f, experts, rc);
  } else {
    xp_k_moe_half37<4><<<by_rank,128,0,stream>>>(
        static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up),
        xq, xd, ids, hq, hd, 0.0f, experts, rc);
  }
  switch (rows) {
    case 1:
      if (used == 10)
        xp_k_moe_slots34<1, false, true, 10><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else if (used == 8)
        xp_k_moe_slots34<1, false, true, 8><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else if (used == 6)
        xp_k_moe_slots34<1, false, true, 6><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else
        xp_k_moe_slots34<1, false, true><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      break;
    case 2:
      if (used == 10)
        xp_k_moe_slots34<2, false, true, 10><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else if (used == 8)
        xp_k_moe_slots34<2, false, true, 8><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else if (used == 6)
        xp_k_moe_slots34<2, false, true, 6><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else
        xp_k_moe_slots34<2, false, true><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      break;
    case 3:
      if (used == 10)
        xp_k_moe_slots34<3, false, true, 10><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else if (used == 8)
        xp_k_moe_slots34<3, false, true, 8><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else if (used == 6)
        xp_k_moe_slots34<3, false, true, 6><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      else
        xp_k_moe_slots34<3, false, true><<<1646, 224, 0, stream>>>(
            d, ids, weights, hq, hd, y, experts, rc, shared);
      break;
  }
  if (hipPeekAtLastError() != hipSuccess) return 1;
  static thread_local unsigned seen = 0;
  if (!(seen & (1u << rows))) {
    std::fprintf(stderr, "SUPERROC_FN_MOE50 rows=%d shared=2560 slots=%d stride=%d\n",
                 rows, used, stride);
    seen |= 1u << rows;
  }
  return 0;
}
