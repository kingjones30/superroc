// Both stacks of the 2560 -> 640 -> 2560 shape in one launch each. Compiled
// apart from superroc_fp4_gemv_placed.hip so the kernels there keep their
// machine code.
#include "src/core/rocm_fp4/superroc_fp4_moe_device.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"

namespace superroc_fp4_ks {

// fn_gu_step38 for either width: 17-byte FAST blocks or 21-byte 5-bit blocks,
// two interleaved rows.
template<int F, bool Five, bool AddUpper = false>
__device__ __forceinline__ void fn_gu_step38_both(const uint8_t* w,
                                                  const int8_t* xq,
                                                  const float* xd, int qb,
                                                  const int* token,
                                                  float* acc) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  ls1_blk32 c;
  if constexpr (Five) {
    c = q4_load5(w + qb * 42);
  } else {
    c = ls1_load_blk32(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w + qb * 34);
  }
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const int b = token[m] * 80 + qb;
    const int* q = reinterpret_cast<const int*>(xq + b * 32);
    const float d = ls1_once_dot<false>(c, q, xd[b]);
    // The upper 16 lanes of each original wave had their own zero seed.
    acc[m] += AddUpper ? (0.f + d) : d;
    // With more than two inputs the registers can run out when every
    // block is loaded first, see early_sums of ls1_verify_dot2.
    if constexpr (F > 2)
      asm volatile("" : "+v"(acc[m]));
  }
}

// fn_gu_body38 with the same order of sums for both widths.
template<int F, int Used, bool Five>
__device__ __forceinline__ void fn_gu_body38_both(
    const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd,
    float* hs, float limit, const int* f, int j, int l) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static_assert(F >= 1 && F <= 4);
  static_assert(Used == 6 || Used == 7 || Used == 8 || Used == 10,
                "slots per token");
  int token[F];
#pragma unroll
  for (int m = 0; m < F; ++m)
    token[m] = (f[m] * ((65536 + Used - 1) / Used)) >> 16;

  // Keep only the reduced gate across projections. Trade a second read of
  // the small Q8 input for shorter live ranges of the unpacked weight data.
  float g[F]{};
#pragma unroll 1
  for (int proj = 0; proj < 2; ++proj) {
    const uint8_t* w = proj ? up : gate;
    float even[F]{}, odd[F]{};
    fn_gu_step38_both<F, Five>(w, xq, xd, l, token, even);
    fn_gu_step38_both<F, Five>(w, xq, xd, l + 64, token, even);
    fn_gu_step38_both<F, Five, true>(w, xq, xd, l + 16, token, even);
    fn_gu_step38_both<F, Five>(w, xq, xd, l + 32, token, odd);
    fn_gu_step38_both<F, Five, true>(w, xq, xd, l + 48, token, odd);
#pragma unroll
    for (int m = 0; m < F; ++m) {
      const float v = (0.f + fn_gu_sum16_38(even[m])) + fn_gu_sum16_38(odd[m]);
      if (!proj)
        g[m] = v;
      else if (!l)
        hs[f[m] * 640 + j] = superroc_fp4_swiglu_elem(g[m], v, limit);
    }
  }
}

template<int Cap, int Used, bool Five>
__device__ __forceinline__ void fn_once_gu38_rec(
    const uint8_t* gate, const uint8_t* up, int id, int cnt, const int* f,
    const int8_t* xq, const float* xd, float* hs, float limit) {
  const int l = int(threadIdx.x) & 15;
  const int j =
      int(blockIdx.x) * (int(blockDim.x) >> 4) + (int(threadIdx.x) >> 4);
  const size_t off =
      ls1_grouped_row(id, 640, j, Five ? 1680 : 1360, Five ? 21 : 17, 2);
  gate += off;
  up += off;
  static_assert(Cap == 2);
  // Avoid dynamic private array indexing and compiling any larger fan
  // case into this kernel, even when an expert is reused four times.
#pragma unroll 1
  for (int base = 0; base < cnt; base += 2) {
    const int pair[2] = {base ? f[2] : f[0], base ? f[3] : f[1]};
    if (cnt - base == 1)
      fn_gu_body38_both<1, Used, Five>(gate, up, xq, xd, hs, limit, pair, j, l);
    else
      fn_gu_body38_both<2, Used, Five>(gate, up, xq, xd, hs, limit, pair, j, l);
  }
}

// fn_once_gu38 across both stacks: the record's expert picks its stack.
template<int Cap, int Used>
__global__ void fn_once_gu38_both(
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
    fn_once_gu38_rec<Cap, Used, true>(gate_high, up_high, h, cnt, f, xq, xd,
                                      hs, limit);
    return;
  }
  const int id = place_low[e];
  if (id == SUPERROC_FP4_NO_EXPERT)
    return;
  fn_once_gu38_rec<Cap, Used, false>(gate_low, up_low, id, cnt, f, xq, xd, hs,
                                     limit);
}

// ls1_once_down_rec for 20 blocks of 5-bit weights a row, two interleaved
// rows: the same seed and the same 32-lane tree.
template<int F>
__device__ __forceinline__ void fn_down_rec34_five(const uint8_t* w,
                                                   const int8_t* hq,
                                                   const float* hd, int lane,
                                                   const int* f, float* parts) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int ff = 640, nb = 20, tsz = 21, stride = tsz * 2;
  float e0[F], e1[F];
#pragma unroll
  for (int m = 0; m < F; ++m) {
    e0[m] = e1[m] = 0.f;
  }
  if (lane < nb) {
    const ls1_blk32 c0 = q4_load5(w + lane * stride);
    const ls1_blk32 c1 = q4_load5(w + lane * stride + tsz);
#pragma unroll
    for (int m = 0; m < F; ++m) {
      const int* q8 =
          (const int*)(hq + (size_t)f[m] * (size_t)ff + (size_t)lane * 32);
      int q[8];
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        q[l] = q8[l];
      }
      const float d = hd[(size_t)f[m] * (size_t)nb + (size_t)lane];
      e0[m] += ls1_once_dot<false>(c0, q, d);
      e1[m] += ls1_once_dot<false>(c1, q, d);
    }
  }
#pragma unroll
  for (int m = 0; m < F; ++m) {
    const float p0 = ls1_row_sum(e0[m], 0.f, nb);
    const float p1 = ls1_row_sum(e1[m], 0.f, nb);
    if (lane == 0) {
      parts[f[m]] = p0;
      parts[SUPERROC_FP4_ONCE_MAX_SLOTS + f[m]] = p1;
    }
  }
}

template<int F>
__device__ __forceinline__ void fn_down_rec34_both(bool high, const uint8_t* w0,
                                                   const int8_t* hq,
                                                   const float* hd, int lane,
                                                   const int* f, float* parts) {
  if (high)
    fn_down_rec34_five<F>(w0, hq, hd, lane, f, parts);
  else
    ls1_once_down_rec<F, false>(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w0, w0 + 17,
                                true, hq, hd, 640, 20, 34, lane, f, parts);
}

// fn_wide34_down across both stacks. Each record picks its stack; the final
// accumulation keeps the original slot order.
template<int Used>
__global__ void fn_wide34_down_both(
    const uint8_t* down_low, const int* place_low, const uint8_t* down_high,
    const int* place_high, const unsigned long long* recs, const int* ids_d,
    const float* weights_d, const int8_t* hq, const float* hd, float* y,
    int m) {
  static_assert(Used == 6 || Used == 7 || Used == 8 || Used == 10,
                "slots per token");
  constexpr int k = 2560, nb = 20, group = 2;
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
      w0 = down_high + ls1_grouped_row(h, k, j0, 21 * nb, 21, group);
    } else {
      const int id = place_low[e];
      if (id == SUPERROC_FP4_NO_EXPERT)
        continue;
      w0 = down_low + ls1_grouped_row(id, k, j0, 17 * nb, 17, group);
    }
    if (cnt == 1) {
      fn_down_rec34_both<1>(high, w0, hq, hd, lane, f, parts);
    } else if (cnt == 2) {
      fn_down_rec34_both<2>(high, w0, hq, hd, lane, f, parts);
    } else if (cnt == 3) {
      fn_down_rec34_both<3>(high, w0, hq, hd, lane, f, parts);
    } else {
      fn_down_rec34_both<4>(high, w0, hq, hd, lane, f, parts);
    }
  }
  // Only LDS crosses waves. No CTA reuses parts, so no trailing barrier.
  __syncthreads();
  if (int(threadIdx.x) < m) {
    const int t = int(threadIdx.x);
    int s = t * Used;
    float a0 = 0.f;
    float a1 = 0.f;
#pragma unroll
    for (int slot = 0; slot < Used; ++slot, ++s) {
      const float wv = weights_d[s];
      // A slot without an expert left its parts unwritten.
      const bool in = wv != 0.f && ids_d[s] != SUPERROC_FP4_NO_EXPERT;
      a0 += wv * (in ? parts[s] : 0.f);
      a1 += wv * (in ? parts[SUPERROC_FP4_ONCE_MAX_SLOTS + s] : 0.f);
    }
    y[(size_t)t * k + j0] = a0;
    y[(size_t)t * k + j0 + 1] = a1;
  }
}

// The launches live in the other translation unit, so these templates must be
// emitted here.
template __global__ void fn_once_gu38_both<2, 6>(
    const uint8_t*, const uint8_t*, const int*, const uint8_t*,
    const uint8_t*, const int*, const unsigned long long*, const int8_t*,
    const float*, float*, float);
template __global__ void fn_wide34_down_both<6>(
    const uint8_t*, const int*, const uint8_t*, const int*,
    const unsigned long long*, const int*, const float*, const int8_t*,
    const float*, float*, int);
template __global__ void fn_once_gu38_both<2, 7>(
    const uint8_t*, const uint8_t*, const int*, const uint8_t*,
    const uint8_t*, const int*, const unsigned long long*, const int8_t*,
    const float*, float*, float);
template __global__ void fn_wide34_down_both<7>(
    const uint8_t*, const int*, const uint8_t*, const int*,
    const unsigned long long*, const int*, const float*, const int8_t*,
    const float*, float*, int);
template __global__ void fn_once_gu38_both<2, 8>(
    const uint8_t*, const uint8_t*, const int*, const uint8_t*,
    const uint8_t*, const int*, const unsigned long long*, const int8_t*,
    const float*, float*, float);
template __global__ void fn_wide34_down_both<8>(
    const uint8_t*, const int*, const uint8_t*, const int*,
    const unsigned long long*, const int*, const float*, const int8_t*,
    const float*, float*, int);
template __global__ void fn_once_gu38_both<2, 10>(
    const uint8_t*, const uint8_t*, const int*, const uint8_t*,
    const uint8_t*, const int*, const unsigned long long*, const int8_t*,
    const float*, float*, float);
template __global__ void fn_wide34_down_both<10>(
    const uint8_t*, const int*, const uint8_t*, const int*,
    const unsigned long long*, const int*, const float*, const int8_t*,
    const float*, float*, int);

}  // namespace superroc_fp4_ks
