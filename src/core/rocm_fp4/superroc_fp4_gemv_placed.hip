// Place-table copies of the grouped expert FFN kernels. Compiled apart from
// superroc_fp4_gemv_q8.hip so today's kernels keep their machine code.
#include "src/core/rocm_fp4/superroc_fp4_moe_device.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"

namespace superroc_fp4_ks {

template<bool kPlace>
__device__ __forceinline__ void superroc_fp4_k_moe_gu_m_run(
    int qtype, const uint8_t* gate, const uint8_t* up, size_t rb_k,
    const int8_t* xq, const float* xd, const int* ids_d, const int* place,
    float* hs, float limit, int n_used, int n_expert, int k, int n_ff,
    int n_slots, int* rc, int group) {
  const int r = (int)blockIdx.x;
  const int s = r / n_ff;      // flat (token, slot)
  const int j = r - s * n_ff;  // output row inside that expert
  const int t = s / n_used;    // which token
  __shared__ float red[32];

  const int e = ids_d[s];
  if (e == SUPERROC_FP4_NO_EXPERT)
    return;
  int id = e;
  if constexpr (kPlace) {
    if (e >= 0 && e < n_expert)
      id = place[e];
    if (id == SUPERROC_FP4_NO_EXPERT)
      return;
  }
  const bool ok = (e >= 0 && e < n_expert);
  if (!ok && threadIdx.x == 0) {
    *rc = SUPERROC_FP4_ERR_ARG;
  }
  const int tsz = superroc_fp4_type_size(qtype);
  const size_t base =
      (ok && id >= 0) ? ls1_grouped_row(id, n_ff, j, rb_k, tsz, group) : 0;
  const int8_t* xqt = xq + (size_t)t * (size_t)k;
  const float* xdt = xd + (size_t)t * (size_t)(k / 32);

  const float g = ls1_block_sum(
      ls1_dot_row_q8_stride(qtype, gate + base, xqt, xdt, k, tsz * group), red);
  const float u = ls1_block_sum(
      ls1_dot_row_q8_stride(qtype, up + base, xqt, xdt, k, tsz * group), red);
  if (threadIdx.x == 0) {
    hs[(size_t)s * (size_t)n_ff + (size_t)j] =
        superroc_fp4_swiglu_elem(g, u, limit);
  }
}

__global__ void superroc_fp4_k_moe_gu_m_placed(
    int qtype, const uint8_t* gate, const uint8_t* up, size_t rb_k,
    const int8_t* xq, const float* xd, const int* ids_d, const int* place,
    float* hs, float limit, int n_used, int n_expert, int k, int n_ff,
    int n_slots, int* rc, int group) {
  superroc_fp4_k_moe_gu_m_run<true>(qtype, gate, up, rb_k, xq, xd, ids_d, place,
                                    hs, limit, n_used, n_expert, k, n_ff,
                                    n_slots, rc, group);
}

template<bool kPlace, bool Add>
__device__ __forceinline__ void superroc_fp4_k_moe_down_m_run(
    int qtype, const uint8_t* down, size_t rb_ff, const int* ids_d,
    const int* place, const float* weights_d, const int8_t* hq, const float* hd,
    float* y, int n_used, int n_expert, int k, int n_ff, int m, int* rc,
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
        const int e = ids_d[s];
        if (e == SUPERROC_FP4_NO_EXPERT)
          continue;
        int id = e;
        if constexpr (kPlace) {
          if (e >= 0 && e < n_expert)
            id = place[e];
          if (id == SUPERROC_FP4_NO_EXPERT)
            continue;
        }
        const bool ok = (e >= 0 && e < n_expert);
        if (!ok && lane == 0) {
          *rc = SUPERROC_FP4_ERR_ARG;
        }
        const size_t base0 =
            (ok && id >= 0) ? ls1_grouped_row(id, k, j0, rb_ff, tsz, group) : 0;
        const size_t base1 = (has1 && ok && id >= 0)
                                 ? ls1_grouped_row(id, k, j1, rb_ff, tsz, group)
                                 : base0;
        float e0[1] = {0.f};
        float e1[1] = {0.f};
        float o0[1] = {0.f};
        float o1[1] = {0.f};
        ls1_wave_walk2<1>(qtype, down + base0, down + base1, has1,
                          hq + (size_t)s * (size_t)n_ff,
                          hd + (size_t)s * (size_t)nb, n_ff, nb, tsz * group,
                          lane, e0, e1, o0, o1, true);
        const float p0 = ls1_row_sum(e0[0], o0[0], nb);
        const float p1 = has1 ? ls1_row_sum(e1[0], o1[0], nb) : 0.f;
        if (lane == 0) {
          a0 += weights_d[s] * p0;
          a1 += weights_d[s] * p1;
        }
      }
      if (lane == 0) {
        if constexpr (Add) {
          y[(size_t)t * (size_t)k + (size_t)j0] += a0;
          if (has1) {
            y[(size_t)t * (size_t)k + (size_t)j1] += a1;
          }
        } else {
          y[(size_t)t * (size_t)k + (size_t)j0] = a0;
          if (has1) {
            y[(size_t)t * (size_t)k + (size_t)j1] = a1;
          }
        }
      }
    }
  }
}

template<bool Add>
__global__ void superroc_fp4_k_moe_down_m_placed(
    int qtype, const uint8_t* down, size_t rb_ff, const int* ids_d,
    const int* place, const float* weights_d, const int8_t* hq, const float* hd,
    float* y, int n_used, int n_expert, int k, int n_ff, int m, int* rc,
    int group) {
  superroc_fp4_k_moe_down_m_run<true, Add>(qtype, down, rb_ff, ids_d, place,
                                           weights_d, hq, hd, y, n_used,
                                           n_expert, k, n_ff, m, rc, group);
}

template<bool Flash, bool Tail35 = false, bool Int35 = false,
         bool kPlace = false>
__device__ __forceinline__ void superroc_fp4_k_moe_gu_once_run(
    int qtype, const uint8_t* gate, const uint8_t* up, size_t rb_k,
    const unsigned long long* recs, const int* place, const int8_t* xq,
    const float* xd, float* hs, float limit, int n_used, int recip, int n_ff,
    int k, int group) {
  // Specialize only the Flash Next seven-expert verification layout.
  if constexpr (Flash) {
    qtype = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
    rb_k = 1360;
    n_used = 7;
    recip = (65536 + 6) / 7;
    n_ff = 640;
    k = 2560;
    group = 2;
  }
  unsigned lo, hi;
  ls1_once_rec(recs, lo, hi);
  const int g = (int)blockIdx.y;
  if (g >= (int)lo) {
    return;
  }
  ls1_once_rec(recs + g + 1, lo, hi);
  int id = (int)(lo & 0xffffu);
  if constexpr (kPlace) {
    id = place[id];
    if (id == SUPERROC_FP4_NO_EXPERT)
      return;
  }
  const int cnt = (int)((lo >> 16) & 0xffu);
  int f[4];
  ls1_once_fans(lo, hi, f);
  static_assert((!Tail35 && !Int35) || Flash);
  const int lane = Tail35 ? int(threadIdx.x) & 31 : int(threadIdx.x);
  const int j0 = Tail35 ? (int(blockIdx.x) * (int(blockDim.x) >> 5) +
                           (int(threadIdx.x) >> 5)) *
                              2
                        : int(blockIdx.x) * 2;
  if (cnt == 1) {
    ls1_once_gu_body<1, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd,
                                              hs, limit, n_used, recip, n_ff, k,
                                              j0, f, lane, group);
  } else if (cnt == 2) {
    ls1_once_gu_body<2, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd,
                                              hs, limit, n_used, recip, n_ff, k,
                                              j0, f, lane, group);
  } else if (cnt == 3) {
    ls1_once_gu_body<3, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd,
                                              hs, limit, n_used, recip, n_ff, k,
                                              j0, f, lane, group);
  } else {
    ls1_once_gu_body<4, false, Tail35, Int35>(qtype, gate, up, rb_k, id, xq, xd,
                                              hs, limit, n_used, recip, n_ff, k,
                                              j0, f, lane, group);
  }
}

__global__ void superroc_fp4_k_moe_gu_once_placed(
    int qtype, const uint8_t* gate, const uint8_t* up, size_t rb_k,
    const unsigned long long* recs, const int* place, const int8_t* xq,
    const float* xd, float* hs, float limit, int n_used, int recip, int n_ff,
    int k, int group) {
  superroc_fp4_k_moe_gu_once_run<false, false, false, true>(
      qtype, gate, up, rb_k, recs, place, xq, xd, hs, limit, n_used, recip,
      n_ff, k, group);
}

template<bool TokenLanes, bool kPlace = false, bool Add = false>
__device__ __forceinline__ void superroc_fp4_k_moe_down_once_run(
    int qtype, const uint8_t* down, size_t rb_ff,
    const unsigned long long* recs, const int* ids_d, const int* place,
    const float* weights_d, const int8_t* hq, const float* hd, float* y,
    int n_used, int k, int n_ff, int m, int group) {
  __shared__ float parts[2 * SUPERROC_FP4_ONCE_MAX_SLOTS];
  const int lane = (int)threadIdx.x;
  const int tsz = superroc_fp4_type_size(qtype);
  const int stride = tsz * group;
  const int nb = n_ff >> 5;
  const int npair = (k + 1) >> 1;
  unsigned lo, hi;
  ls1_once_rec(recs, lo, hi);
  const int ngroups = (int)lo;
  for (int pair = (int)blockIdx.x; pair < npair; pair += (int)gridDim.x) {
    const int j0 = pair << 1;
    const int j1 = j0 + 1;
    const bool has1 = j1 < k;
    for (int g = 0; g < ngroups; ++g) {
      ls1_once_rec(recs + g + 1, lo, hi);
      int id = (int)(lo & 0xffffu);
      if constexpr (kPlace) {
        id = place[id];
        if (id == SUPERROC_FP4_NO_EXPERT)
          continue;
      }
      const uint8_t* w0 = down + ls1_grouped_row(id, k, j0, rb_ff, tsz, group);
      const uint8_t* w1 = down + ls1_grouped_row(id, k, j1, rb_ff, tsz, group);
      const int cnt = (int)((lo >> 16) & 0xffu);
      int f[4];
      ls1_once_fans(lo, hi, f);
      if (cnt == 1) {
        ls1_once_down_rec<1>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride,
                             lane, f, parts);
      } else if (cnt == 2) {
        ls1_once_down_rec<2>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride,
                             lane, f, parts);
      } else if (cnt == 3) {
        ls1_once_down_rec<3>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride,
                             lane, f, parts);
      } else {
        ls1_once_down_rec<4>(qtype, w0, w1, has1, hq, hd, n_ff, nb, stride,
                             lane, f, parts);
      }
    }
    // Lane 0 wrote every routed contribution. Make them visible before
    // assigning one token to each of the first m lanes. Keep the original
    // slot order and independent accumulators for both output columns.
    if constexpr (TokenLanes)
      __syncthreads();
    if (TokenLanes || lane == 0) {
      const int first = TokenLanes ? lane : 0;
      const int step = TokenLanes ? (int)blockDim.x : 1;
      for (int t = first; t < m; t += step) {
        int s = t * n_used;
        float a0 = 0.f;
        float a1 = 0.f;
        for (int slot = 0; slot < n_used; ++slot, ++s) {
          const float wv = weights_d[s];
          if (wv == 0.f)
            continue;  // an empty slot has no part
          if constexpr (kPlace) {
            const int e = ids_d[s];
            if (e == SUPERROC_FP4_NO_EXPERT)
              continue;
            if (e >= 0 && place[e] == SUPERROC_FP4_NO_EXPERT)
              continue;
          }
          a0 += wv * parts[s];
          a1 += wv * parts[SUPERROC_FP4_ONCE_MAX_SLOTS + s];
        }
        if constexpr (Add) {
          y[(size_t)t * (size_t)k + (size_t)j0] += a0;
          if (has1) {
            y[(size_t)t * (size_t)k + (size_t)j1] += a1;
          }
        } else {
          y[(size_t)t * (size_t)k + (size_t)j0] = a0;
          if (has1) {
            y[(size_t)t * (size_t)k + (size_t)j1] = a1;
          }
        }
      }
    }
    // An underfilled grid can reuse parts for another output pair.
    if constexpr (TokenLanes)
      __syncthreads();
  }
}

template<bool Add>
__global__ void superroc_fp4_k_moe_down_once_placed(
    int qtype, const uint8_t* down, size_t rb_ff,
    const unsigned long long* recs, const int* ids_d, const int* place,
    const float* weights_d, const int8_t* hq, const float* hd, float* y,
    int n_used, int k, int n_ff, int m, int group) {
  superroc_fp4_k_moe_down_once_run<false, true, Add>(
      qtype, down, rb_ff, recs, ids_d, place, weights_d, hq, hd, y, n_used, k,
      n_ff, m, group);
}

template<int Cap, bool Aligned83, bool Panel, bool Five>
__device__ __forceinline__ void q4_once_gu65_rec(
    const uint8_t* gate, const uint8_t* up, int id, int cnt, const int* f,
    const int8_t* xq, const float* xd, float* hs, float limit) {
  const int l = int(threadIdx.x) & 15;
  const int j =
      int(blockIdx.x) * (int(blockDim.x) >> 4) + (int(threadIdx.x) >> 4);
  static_assert(!Five || (!Aligned83 && !Panel));
  const size_t off = Panel ? 0
                           : ls1_grouped_row(id, 512, j, Five ? 1344 : 1088,
                                             Five ? 21 : 17, 2);
  const int first = Panel ? (id * 512 + j) * 64 : 0;
  gate += off;
  up += off;
  static_assert(Cap == 2 || Cap == 4);
  if constexpr (Cap == 2) {
    // Avoid dynamic private array indexing and compiling any larger fan
    // case into this kernel, even when an expert is reused four times.
#pragma unroll 1
    for (int base = 0; base < cnt; base += 2) {
      const int pair[2] = {base ? f[2] : f[0], base ? f[3] : f[1]};
      if (cnt - base == 1)
        q4_gu_body65<1, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit,
                                                pair, j, l, first);
      else
        q4_gu_body65<2, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit,
                                                pair, j, l, first);
    }
  } else if (cnt == 1) {
    q4_gu_body65<1, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j,
                                            l, first);
  } else if (cnt == 2) {
    q4_gu_body65<2, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j,
                                            l, first);
  } else if (cnt == 3) {
    q4_gu_body65<3, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j,
                                            l, first);
  } else {
    q4_gu_body65<4, Aligned83, Panel, Five>(gate, up, xq, xd, hs, limit, f, j,
                                            l, first);
  }
}

template<int Cap, bool Aligned83 = false, bool Panel = false, bool Five = false,
         bool kPlace = false>
__device__ __forceinline__ void q4_once_gu65_run(
    const uint8_t* gate, const uint8_t* up, const unsigned long long* recs,
    const int* place, const int8_t* xq, const float* xd, float* hs,
    float limit) {
  unsigned lo, hi;
  ls1_once_rec(recs, lo, hi);
  if (blockIdx.y >= lo)
    return;
  ls1_once_rec(recs + blockIdx.y + 1, lo, hi);
  int id = int(lo & 0xffffu);
  if constexpr (kPlace) {
    id = place[id];
    if (id == SUPERROC_FP4_NO_EXPERT)
      return;
  }
  const int cnt = int((lo >> 16) & 0xffu);
  int f[4];
  ls1_once_fans(lo, hi, f);
  q4_once_gu65_rec<Cap, Aligned83, Panel, Five>(gate, up, id, cnt, f, xq, xd,
                                               hs, limit);
}

template<int Cap, bool Five>
__global__ void q4_once_gu65_placed(const uint8_t* gate, const uint8_t* up,
                                    const unsigned long long* recs,
                                    const int* place, const int8_t* xq,
                                    const float* xd, float* hs, float limit) {
  q4_once_gu65_run<Cap, false, false, Five, true>(gate, up, recs, place, xq, xd,
                                                  hs, limit);
}

template<int Cap>
__global__ void q4_once_gu65_both(
    const uint8_t* gate_low, const uint8_t* up_low, const int* place_low,
    const uint8_t* gate_high, const uint8_t* up_high, const int* place_high,
    const unsigned long long* recs, const int8_t* xq, const float* xd,
    float* hs, float limit) {
  unsigned lo, hi;
  ls1_once_rec(recs, lo, hi);
  if (blockIdx.y >= lo)
    return;
  ls1_once_rec(recs + blockIdx.y + 1, lo, hi);
  const int e = int(lo & 0xffffu);
  const int cnt = int((lo >> 16) & 0xffu);
  int f[4];
  ls1_once_fans(lo, hi, f);
  const int h = place_high[e];
  if (h != SUPERROC_FP4_NO_EXPERT) {
    q4_once_gu65_rec<2, false, false, true>(gate_high, up_high, h, cnt, f, xq,
                                            xd, hs, limit);
    return;
  }
  const int id = place_low[e];
  if (id == SUPERROC_FP4_NO_EXPERT)
    return;
  q4_once_gu65_rec<Cap, false, false, false>(gate_low, up_low, id, cnt, f, xq,
                                             xd, hs, limit);
}

template<bool Aligned83, bool Five = false, bool kPlace = false,
         bool Add = false>
__device__ __forceinline__ void q4_wide65_down_run(
    const uint8_t* down, const unsigned long long* recs, const int* ids_d,
    const int* place, const float* weights_d, const int8_t* hq, const float* hd,
    float* y, int m) {
  static_assert(!Five || !Aligned83);
  constexpr int k = 2048, nb = 16, tsz = Five ? 21 : 17, group = 2;
  constexpr int rb = tsz * nb;
  __shared__ float parts[2 * SUPERROC_FP4_ONCE_MAX_SLOTS];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int waves = blockDim.x >> 5;
  const int j0 = int(blockIdx.x) * 2;
  unsigned lo, hi;
  ls1_once_rec(recs, lo, hi);
  const int ngroups = int(lo);
  for (int g = wave; g < ngroups; g += waves) {
    ls1_once_rec(recs + g + 1, lo, hi);
    int id = int(lo & 0xffffu);
    if constexpr (kPlace) {
      id = place[id];
      if (id == SUPERROC_FP4_NO_EXPERT)
        continue;
    }
    const int cnt = int((lo >> 16) & 0xffu);
    const uint8_t* w0 = down + ls1_grouped_row(id, k, j0, rb, tsz, group);
    int f[4];
    ls1_once_fans(lo, hi, f);
    if (cnt == 1) {
      q4_down_rec65<1, Aligned83, Five>(w0, hq, hd, lane, f, parts);
    } else if (cnt == 2) {
      q4_down_rec65<2, Aligned83, Five>(w0, hq, hd, lane, f, parts);
    } else if (cnt == 3) {
      q4_down_rec65<3, Aligned83, Five>(w0, hq, hd, lane, f, parts);
    } else {
      q4_down_rec65<4, Aligned83, Five>(w0, hq, hd, lane, f, parts);
    }
  }
  // Only LDS crosses waves. No CTA reuses parts, so no trailing barrier.
  __syncthreads();
  if (int(threadIdx.x) < m) {
    const int t = int(threadIdx.x);
    int s = t * 8;
    float a0 = 0.f;
    float a1 = 0.f;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot, ++s) {
      const float wv = weights_d[s];
      // A slot without an expert left its parts unwritten.
      bool in = wv != 0.f;
      if constexpr (kPlace) {
        const int e = ids_d[s];
        if (e == SUPERROC_FP4_NO_EXPERT ||
            (e >= 0 && place[e] == SUPERROC_FP4_NO_EXPERT))
          in = false;
      }
      a0 += wv * (in ? parts[s] : 0.f);
      a1 += wv * (in ? parts[SUPERROC_FP4_ONCE_MAX_SLOTS + s] : 0.f);
    }
    if constexpr (Add) {
      y[(size_t)t * k + j0] += a0;
      y[(size_t)t * k + j0 + 1] += a1;
    } else {
      y[(size_t)t * k + j0] = a0;
      y[(size_t)t * k + j0 + 1] = a1;
    }
  }
}

template<bool Five, bool Add>
__global__ void q4_wide65_down_placed(const uint8_t* down,
                                      const unsigned long long* recs,
                                      const int* ids_d, const int* place,
                                      const float* weights_d, const int8_t* hq,
                                      const float* hd, float* y, int m) {
  q4_wide65_down_run<false, Five, true, Add>(down, recs, ids_d, place,
                                             weights_d, hq, hd, y, m);
}

__global__ void q4_wide65_down_both(
    const uint8_t* down_low, const int* place_low, const uint8_t* down_high,
    const int* place_high, const unsigned long long* recs, const int* ids_d,
    const float* weights_d, const int8_t* hq, const float* hd, float* y,
    int m) {
  constexpr int k = 2048, group = 2;
  __shared__ float parts[2 * SUPERROC_FP4_ONCE_MAX_SLOTS];
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int waves = blockDim.x >> 5;
  const int j0 = int(blockIdx.x) * 2;
  unsigned lo, hi;
  ls1_once_rec(recs, lo, hi);
  const int ngroups = int(lo);
  for (int g = wave; g < ngroups; g += waves) {
    ls1_once_rec(recs + g + 1, lo, hi);
    const int e = int(lo & 0xffffu);
    const int cnt = int((lo >> 16) & 0xffu);
    int f[4];
    ls1_once_fans(lo, hi, f);
    const int h = place_high[e];
    const uint8_t* w0 = nullptr;
    bool high = false;
    if (h != SUPERROC_FP4_NO_EXPERT) {
      high = true;
      w0 = down_high + ls1_grouped_row(h, k, j0, 21 * 16, 21, group);
    } else {
      const int id = place_low[e];
      if (id == SUPERROC_FP4_NO_EXPERT)
        continue;
      w0 = down_low + ls1_grouped_row(id, k, j0, 17 * 16, 17, group);
    }
    if (cnt == 1) {
      if (high)
        q4_down_rec65<1, false, true>(w0, hq, hd, lane, f, parts);
      else
        q4_down_rec65<1, false, false>(w0, hq, hd, lane, f, parts);
    } else if (cnt == 2) {
      if (high)
        q4_down_rec65<2, false, true>(w0, hq, hd, lane, f, parts);
      else
        q4_down_rec65<2, false, false>(w0, hq, hd, lane, f, parts);
    } else if (cnt == 3) {
      if (high)
        q4_down_rec65<3, false, true>(w0, hq, hd, lane, f, parts);
      else
        q4_down_rec65<3, false, false>(w0, hq, hd, lane, f, parts);
    } else {
      if (high)
        q4_down_rec65<4, false, true>(w0, hq, hd, lane, f, parts);
      else
        q4_down_rec65<4, false, false>(w0, hq, hd, lane, f, parts);
    }
  }
  // Only LDS crosses waves. No CTA reuses parts, so no trailing barrier.
  __syncthreads();
  if (int(threadIdx.x) < m) {
    const int t = int(threadIdx.x);
    int s = t * 8;
    float a0 = 0.f;
    float a1 = 0.f;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot, ++s) {
      const float wv = weights_d[s];
      bool in = wv != 0.f && ids_d[s] != SUPERROC_FP4_NO_EXPERT;
      a0 += wv * (in ? parts[s] : 0.f);
      a1 += wv * (in ? parts[SUPERROC_FP4_ONCE_MAX_SLOTS + s] : 0.f);
    }
    y[(size_t)t * k + j0] = a0;
    y[(size_t)t * k + j0 + 1] = a1;
  }
}

// The launches live in the other translation unit, so these templates must be
// emitted here.
template __global__ void superroc_fp4_k_moe_down_m_placed<false>(
    int, const uint8_t*, size_t, const int*, const int*, const float*,
    const int8_t*, const float*, float*, int, int, int, int, int, int*, int);
template __global__ void superroc_fp4_k_moe_down_m_placed<true>(
    int, const uint8_t*, size_t, const int*, const int*, const float*,
    const int8_t*, const float*, float*, int, int, int, int, int, int*, int);
template __global__ void superroc_fp4_k_moe_down_once_placed<false>(
    int, const uint8_t*, size_t, const unsigned long long*, const int*,
    const int*, const float*, const int8_t*, const float*, float*, int, int,
    int, int, int);
template __global__ void superroc_fp4_k_moe_down_once_placed<true>(
    int, const uint8_t*, size_t, const unsigned long long*, const int*,
    const int*, const float*, const int8_t*, const float*, float*, int, int,
    int, int, int);
template __global__ void q4_once_gu65_placed<2, false>(
    const uint8_t*, const uint8_t*, const unsigned long long*, const int*,
    const int8_t*, const float*, float*, float);
template __global__ void q4_once_gu65_placed<2, true>(
    const uint8_t*, const uint8_t*, const unsigned long long*, const int*,
    const int8_t*, const float*, float*, float);
template __global__ void q4_once_gu65_placed<4, false>(
    const uint8_t*, const uint8_t*, const unsigned long long*, const int*,
    const int8_t*, const float*, float*, float);
template __global__ void q4_once_gu65_both<2>(
    const uint8_t*, const uint8_t*, const int*, const uint8_t*,
    const uint8_t*, const int*, const unsigned long long*, const int8_t*,
    const float*, float*, float);
template __global__ void q4_once_gu65_both<4>(
    const uint8_t*, const uint8_t*, const int*, const uint8_t*,
    const uint8_t*, const int*, const unsigned long long*, const int8_t*,
    const float*, float*, float);
template __global__ void q4_wide65_down_placed<false, false>(
    const uint8_t*, const unsigned long long*, const int*, const int*,
    const float*, const int8_t*, const float*, float*, int);
template __global__ void q4_wide65_down_placed<false, true>(
    const uint8_t*, const unsigned long long*, const int*, const int*,
    const float*, const int8_t*, const float*, float*, int);
template __global__ void q4_wide65_down_placed<true, false>(
    const uint8_t*, const unsigned long long*, const int*, const int*,
    const float*, const int8_t*, const float*, float*, int);
template __global__ void q4_wide65_down_placed<true, true>(
    const uint8_t*, const unsigned long long*, const int*, const int*,
    const float*, const int8_t*, const float*, float*, int);

}  // namespace superroc_fp4_ks
