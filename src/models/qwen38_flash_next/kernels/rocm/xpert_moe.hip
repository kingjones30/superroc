// Routed-expert FFN for small verify batches; see xpert_moe.hpp.
//
// Built in its own library with the same flags as the FP4 kernels it must
// match (no fast-math: SwiGLU's expf, the quantiser's division and the
// accumulation order would otherwise be free to change).

#include "src/models/qwen38_flash_next/kernels/rocm/xpert_moe.hpp"

#include <hip/hip_runtime.h>

#include "src/core/rocm_fp4/superroc_fp4_q8_row.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"

namespace {

// ---- Copies of the FP4 device helpers the separate kernels use. Kept
// identical so the arithmetic is the same instruction for instruction.

__device__ __forceinline__ int2 xp_fp4_codebook16(int q4) {
  constexpr uint32_t values0 = 0x03020100u;
  constexpr uint32_t values1 = 0x0a080604u;
  constexpr uint32_t values2 = 0xfdfeff00u;
  constexpr uint32_t values3 = 0xf6f8fafcu;

  const uint32_t q_even = (uint32_t)q4;
  const uint32_t q_odd = (uint32_t)q4 >> 4;

  const uint32_t v_even_low =
      __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
  const uint32_t v_odd_low =
      __builtin_amdgcn_perm(values1, values0, q_odd & 0x07070707u);
  const uint32_t v_even_high =
      __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
  const uint32_t v_odd_high =
      __builtin_amdgcn_perm(values3, values2, q_odd & 0x07070707u);

  const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
  const uint32_t mask_odd = 0x03020100u | ((q_odd & 0x08080808u) >> 1);

  return make_int2(__builtin_amdgcn_perm(v_even_high, v_even_low, mask_even),
                   __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd));
}

__device__ __forceinline__ int xp_ld32(const uint8_t* p) {
  return (int)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
               ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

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
    p0 = xp_dot_blk32(c, xq + (size_t)qb * 32, xd[qb]);
  }
  if (has1) {
    const xp_blk32 c = xp_load_blk32(qtype, w1 + (size_t)qb * (size_t)tsz);
    p1 = xp_dot_blk32(c, xq + (size_t)qb * 32, xd[qb]);
  }
}

// The 64-thread walk of one pair of rows, played by one wave: even steps
// hold thread `lane`'s blocks, odd steps thread `lane + 32`'s. The
// accumulators are scalars and the tail picks one by value, not by
// address: a pointer chosen at run time kept them in scratch memory.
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
    xp_dot2_parts(qtype, w0, w1, has1, xq, xd, tsz, lane + (c << 5), p0, p1);
    even0 += p0;
    if (has1) {
      even1 += p1;
    }
    xp_dot2_parts(qtype, w0, w1, has1, xq, xd, tsz, lane + ((c + 1) << 5), p0,
                  p1);
    odd0 += p0;
    if (has1) {
      odd1 += p1;
    }
  }
  if (c < nsteps) {
    xp_dot2_parts(qtype, w0, w1, has1, xq, xd, tsz, lane + (c << 5), p0, p1);
    even0 += p0;
    if (has1) {
      even1 += p1;
    }
    ++c;
  }
  if (tail != 0 && lane < tail) {
    xp_dot2_parts(qtype, w0, w1, has1, xq, xd, tsz, lane + (c << 5), p0, p1);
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
template <int R>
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
    g[r] += xp_dot_blk32(cg[r], xq + (size_t)qb * 32, xd[qb]);
    u[r] += xp_dot_blk32(cu[r], xq + (size_t)qb * 32, xd[qb]);
  }
}

template <int R>
__global__ void __launch_bounds__(32 * (32 / R))
    xp_k_moe_gu_q(int qtype, const uint8_t* __restrict__ gate,
                  const uint8_t* __restrict__ up, size_t rb_k,
                  const int8_t* __restrict__ xq, const float* __restrict__ xd,
                  const int* __restrict__ ids, int8_t* __restrict__ hq,
                  float* __restrict__ hd, float limit, int n_used,
                  int n_expert, int k, int n_ff, int* rc, int group) {
  __shared__ float vals[32];
  const int lane = (int)threadIdx.x & 31;
  const int w = (int)threadIdx.x >> 5;
  const int s = (int)blockIdx.y;
  const int jb = (int)blockIdx.x << 5;
  const int t = s / n_used;
  const int id = ids[s];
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
    xp_gu_step<R>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
                  eg, eu);
    xp_gu_step<R>(qtype, gate, up, base, xqt, xdt, stride,
                  lane + ((c + 1) << 5), og, ou);
  }
  if (c < nsteps) {
    xp_gu_step<R>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
                  eg, eu);
    ++c;
  }
  if (tail != 0 && lane < tail) {
    if ((c & 1) == 0) {
      xp_gu_step<R>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
                    eg, eu);
    } else {
      xp_gu_step<R>(qtype, gate, up, base, xqt, xdt, stride, lane + (c << 5),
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
    // Q8_1 over the tile, split across the block's lanes instead of lane 0
    // alone. The 32 rows of vals[] are already written (one per lane of the
    // owning warps) and synced above. Every lane now scans the 32 rows in
    // index order with the serial scan's own strict `a > amax` (a tie keeps
    // the first index), so all lanes compute the identical winner -- byte for
    // byte the same as superroc_fp4_q8_1_quant_block -- while the 32-lane
    // block does the scan in parallel instead of one thread alone.
    const float* xb = vals;
    float amax = 0.f;
    float max = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const float v = xb[j];
      const float a = fabsf(v);
      if (a > amax) {
        amax = a;
        max = v;
      }
    }
    const float d = max / 127.f;
    const float id = d != 0.f ? 1.0f / d : 0.f;
    if (threadIdx.x == 0) {
      const size_t o = (size_t)s * (size_t)n_ff + (size_t)jb;
      hd[(o >> 5)] = d;
      for (int j = 0; j < 32; ++j) hq[o + j] = (int8_t)roundf(vals[j] * id);
    }
  }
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
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && hl == 0) {
          *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base0 =
            ok ? xp_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
        const size_t base1 = (has1 && ok)
                                 ? xp_grouped_row(id, k, j1, rb_ff, tsz, group)
                                 : base0;
        float e0[1] = {0.f};
        float e1[1] = {0.f};
        if (hl < nb) {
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
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && hl == 0) {
          *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base0 =
            ok ? xp_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
        const size_t base1 = (has1 && ok)
                                 ? xp_grouped_row(id, k, j1, rb_ff, tsz, group)
                                 : base0;
        float e0[1] = {0.f};
        float e1[1] = {0.f};
        if (hl < nb) {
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
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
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
        const bool ok = (id >= 0 && id < n_expert);
        if (!ok && lane == 0) {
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

}  // namespace

extern "C" int superroc_xpert_moe_supported(int qtype, int n_tokens,
                                            int n_used, int k, int n_ff,
                                            int group) {
  if (qtype != SUPERROC_FP4_Q4_0_ROCMFP4 &&
      qtype != SUPERROC_FP4_Q4_0_ROCMFP4_FAST) {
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
  if (!superroc_xpert_moe_supported(qtype, n_tokens, n_used, k, n_ff, group) ||
      gate == nullptr || up == nullptr || down == nullptr || xq == nullptr ||
      xd == nullptr || ids_d == nullptr || weights_d == nullptr ||
      y == nullptr || hq == nullptr || hd == nullptr || rc == nullptr) {
    return 1;
  }
  const size_t rb_k = superroc_fp4_row_bytes(qtype, k);
  const size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
  const int n_slots = n_tokens * n_used;
  const dim3 gu_grid((unsigned)(n_ff >> 5), (unsigned)n_slots);
  const auto* g = static_cast<const uint8_t*>(gate);
  const auto* u = static_cast<const uint8_t*>(up);
  if (gu_rows == 1) {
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
  if ((n_ff >> 5) <= 16) {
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
