// Routed-expert kernels of the decode step and the verify pass: one launch for
// gate + up, one for down, for 1..8 rows, reading each distinct expert's
// weights once.
//
// A ROCmFP4 weight row is a run of 18-byte blocks (16 bytes of codes, two
// 8-bit scales). 72 blocks (a gate or up row) are 1,296 bytes = 81 aligned
// 16-byte quads; a down row is 648 bytes, so two rows are 81 quads. Nine lanes
// take nine quads each, so every lane reads only aligned quads, cuts its 8
// blocks out of registers and no weight byte is read twice. A block covers 192
// outputs of one distinct expert (gate + up: 6 blocks per expert, down: 12).
// Activations are staged in shared memory once per block; weights never are.
//
// The sums are formed per row with the same operations at any row count, so a
// row's result does not depend on the other rows of the pass.
//
// Q8_0 experts ride the same shapes below as InkMoeWideGatePlanQ8 (gate +
// up) and InkMoeWideDownQ8 (down): a gate or up row is 72 34-byte blocks
// (2,448 bytes = 153 quads), a down row 36 blocks (1,224 bytes). See the Q8
// note above those kernels.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"

namespace {

// Streamed weight reads that bypass last-level-cache (MALL) allocation:
// buffer loads with the DLC (no-allocate) policy. They run at the same rate
// as plain loads, but the expert weights — read once per token because the
// router's set changes every step — stop evicting the tensors the rest of
// the step reuses (the window K/V, the norms, the router, the shared
// expert). The resource is wave-uniform (a matrix's or an expert's base);
// offsets stay below 2^31.
//
// Kept only up to four rows by default (the plain step and the common verify
// widths). From six rows on the pass streams up to eight times the expert
// weights, the allocation the plain loads give pays more than the evictions
// cost, and the no-allocate loads measured slower. SUPERROC_INK_DLC=1
// (with SUPERROC_INK_DLC_MOE58 not "0") extends the policy to the rows 5-8
// path anyway: at depth the expert streams are what evicts the small re-read
// weights (attn_output, router, controllers), so the trade is re-measured,
// off by default and gated on the verify bench.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t ink_wide_rsrc(
    const void* base) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), (short)0,
                                           0x7FFFFFFF, 0x31004000);
}
constexpr int kInkWideDlc = 4;  // cache policy: DLC (no MALL allocation)
__device__ __forceinline__ uint4 ink_wide_dlc_load16(
    __amdgpu_buffer_rsrc_t r, int off) {
  return __builtin_bit_cast(
      uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, kInkWideDlc));
}

// SUPERROC_INK_DLC=1 extends the no-allocate loads to the rows 5-8 expert
// path (see the note above). SUPERROC_INK_DLC_MOE58=0 turns this lever off
// alone for A/B attribution. Read once per process; default off.
static bool ink_wide_dlc_rows58() {
  static const bool on = [] {
    const char* master = std::getenv("SUPERROC_INK_DLC");
    if (master == nullptr || master[0] != '1' || master[1] != '\0') {
      return false;
    }
    const char* lever = std::getenv("SUPERROC_INK_DLC_MOE58");
    return !(lever != nullptr && lever[0] == '0' && lever[1] == '\0');
  }();
  return on;
}

// Says so once per process, so a bench log proves the extended (rows 5-8 /
// wide-union) lever engaged, not just the rows <= 4 default policy.
static void ink_wide_dlc_note() {
  static bool printed = false;
  if (!printed) {
    printed = true;
    std::fprintf(stderr,
                 "SUPERROC_INK_DLC: MOE58 wide expert reads on DLC "
                 "(no-allocate) loads\n");
  }
}

// The distinct experts of a pass, in the same order as the union plan kernel:
// distinct ids first seen first, each expert's pairs in ascending pair index.
// Builds from ids[0 .. R*n_used): distinct[0..D), counts[d], and
// pairs[d*64 + c]. Returns D (<= R*n_used <= 64), or -1 on an invalid id.
// Caller provides the storage (distinct/counts 64 ints, pairs 64*64 ints;
// ids are 64..512 bytes, resident in L2 after the first block's read).
__device__ __forceinline__ int
InkMoeBuildDistinct(const int* ids, int R, int n_used, int n_expert,
                    int* distinct, int* counts, int* pairs) {
  int D = 0;
  const int npairs = R * n_used;
  for (int f = 0; f < npairs; ++f) {
    const int id = ids[f];
    if (id < 0 || id >= n_expert) {
      return -1;
    }
    int d = -1;
    for (int i = 0; i < D; ++i) {
      if (distinct[i] == id) {
        d = i;
        break;
      }
    }
    if (d < 0) {
      d = D++;
      distinct[d] = id;
      counts[d] = 0;
    }
    const int c = counts[d];
    pairs[d * 64 + c] = f;
    counts[d] = c + 1;
  }
  return D;
}

// Cut 8 consecutive 18-byte blocks out of 9 aligned quads. Byte i of the
// row starts at bit (18 * i); even i is quad-aligned, odd i straddles.
__device__ __forceinline__ void cut8(const uint4* q, int i, uint32_t& a,
                                     uint32_t& b, uint32_t& c, uint32_t& d,
                                     uint32_t& s) {
  const uint32_t* w = (const uint32_t*)q;
  const int k = (18 * i) >> 2;
  if (i & 1) {
    a = __builtin_amdgcn_alignbyte(w[k + 1], w[k], 2);
    b = __builtin_amdgcn_alignbyte(w[k + 2], w[k + 1], 2);
    c = __builtin_amdgcn_alignbyte(w[k + 3], w[k + 2], 2);
    d = __builtin_amdgcn_alignbyte(w[k + 4], w[k + 3], 2);
    s = w[k + 4] >> 16;
  } else {
    a = w[k];
    b = w[k + 1];
    c = w[k + 2];
    d = w[k + 3];
    s = w[k + 4] & 0xffff;
  }
}

// FP4 nibble bytes to int8 codes (same codebook as the seated kernels).
__device__ __forceinline__ int2 cb16(uint32_t q4) {
  const uint32_t v0 = SUPERROC_FP4_STEPS.code[0], v1 = SUPERROC_FP4_STEPS.code[1], v2 = SUPERROC_FP4_STEPS.code[2],
                 v3 = SUPERROC_FP4_STEPS.code[3];
  uint32_t e = q4, o = q4 >> 4;
  uint32_t el = __builtin_amdgcn_perm(v1, v0, e & 0x07070707u),
           ol = __builtin_amdgcn_perm(v1, v0, o & 0x07070707u),
           eh = __builtin_amdgcn_perm(v3, v2, e & 0x07070707u),
           oh = __builtin_amdgcn_perm(v3, v2, o & 0x07070707u);
  uint32_t me = 0x03020100u | ((e & 0x08080808u) >> 1),
           mo = 0x03020100u | ((o & 0x08080808u) >> 1);
  return make_int2(__builtin_amdgcn_perm(eh, el, me),
                   __builtin_amdgcn_perm(oh, ol, mo));
}

// The gated activation with the model's beta and linear beta.
__device__ __forceinline__ float wide_situ(float g, float u, float beta,
                                           float lb) {
  const float s = 1.0f / (1.0f + expf(-g));
  const float a = beta * tanhf(g / beta);
  const float v = (lb > 0.0f) ? lb * tanhf(u / lb) : u;
  return a * s * v;
}

// Branch-free UE4M3 scale decode, bit-equal to superroc_fp4_ue4m3_half on all
// 256 codes: mantissa and exponent through ldexp, codes above 0x7e map to 0.
__device__ __forceinline__ float sc_half(uint8_t b) {
  const int ex = (b >> 3) & 15, m = b & 7;
  const int mant = ex ? (8 | m) : m;
  const float f = __builtin_amdgcn_ldexpf((float)mant, (ex ? ex : 1) + (int)SUPERROC_FP4_STEPS.float_exponent - 130);
  return b > 0x7e ? 0.f : f;
}

// Fine scale sister: 3 exponent bits, 5 fraction bits, every byte valid.
// Byte 1 is 2^-16, the largest 63 * 2^-10.
__device__ __forceinline__ float sc_half_fine(uint8_t b) {
  const int x = b >> 5, f = b & 31;
  const int mant = x ? (32 | f) : f;
  return __builtin_amdgcn_ldexpf((float)mant, (x ? x : 1) - 17);
}

// The ROCmFP5 scale byte (file type 141): 4 exponent bits and 3 fraction
// bits, byte 1 is 2^-14, bytes above 126 are zero. The formula of
// fp5_block.hpp, so the device and the host reference agree bit for bit.
__device__ __forceinline__ float sc_five(uint8_t b) {
  return ::superroc::core::Fp5ScaleOf(static_cast<uint32_t>(b));
}

// The codes of one ROCmFP5 block: its four nibble words and its fifth-bit
// word. Weight i has the low nibble of byte i (byte i + 16 for the high
// half) and the fifth bit of bit i of the word at byte 16, so a nibble word
// and the fifth-bit word give the codes of the block's low half and of its
// high half -- the same pair cb16 gives for an 18-byte block.
__device__ __forceinline__ int2 cb16_five(uint32_t n, uint32_t hi, int l) {
  return make_int2(
      (int)::superroc::core::Fp5Codes(
          ::superroc::core::Fp5Levels(n, hi >> (4 * l))),
      (int)::superroc::core::Fp5Codes(
          ::superroc::core::Fp5Levels(n >> 4, hi >> (16 + 4 * l))));
}

// Cut one 21-byte block out of a lane's share of a ROCmFP5 row. The block
// does not lie on a 4-byte grid: the block m of the share starts at byte
// 21m, which is word 5m + (m >> 2) plus byte offset m & 3, and it spans six
// words. The six words are read as three (or four) eight-byte units of the
// share -- the units are eight-byte aligned, the words are not -- so the
// share is neither held in registers (a local array indexed by a runtime
// number would live in private memory) nor cut out of the weight buffer one
// word at a time.
//
// The fifth-bit word is the block's bytes 16 to 19 and the scale byte is its
// byte 20.
__device__ __forceinline__ void cut8_five(const uint32_t* w, int k, int o,
                                           uint32_t& a, uint32_t& b,
                                           uint32_t& c, uint32_t& d,
                                           uint32_t& h, uint32_t& s) {
  const uint2* u = (const uint2*)w;
  const int j = k >> 1;
  const int e = k & 1;
  const uint2 p0 = u[j];
  const uint2 p1 = u[j + 1];
  const uint2 p2 = u[j + 2];
  // The fourth unit is only read when the block starts at an odd word; the
  // index is clamped so that the load stays inside the share.
  const uint2 p3 = u[e ? j + 3 : j];
  const uint32_t w0 = e ? p0.y : p0.x;
  const uint32_t w1 = e ? p1.x : p0.y;
  const uint32_t w2 = e ? p1.y : p1.x;
  const uint32_t w3 = e ? p2.x : p1.y;
  const uint32_t w4 = e ? p2.y : p2.x;
  const uint32_t w5 = e ? p3.x : p2.y;
  a = __builtin_amdgcn_alignbyte(w1, w0, o);
  b = __builtin_amdgcn_alignbyte(w2, w1, o);
  c = __builtin_amdgcn_alignbyte(w3, w2, o);
  d = __builtin_amdgcn_alignbyte(w4, w3, o);
  h = __builtin_amdgcn_alignbyte(w5, w4, o);
  s = (w5 >> (8 * o)) & 0xffu;
}

// The codes and the scale of one 21-byte block: the four code words (the
// low and the high half of each quarter of the block) and the block's one
// scale.
__device__ __forceinline__ void block_five(const uint32_t* w, int k, int o,
                                           int2& v0, int2& v1, int2& v2,
                                           int2& v3, float& lo, float& hi) {
  uint32_t a, b, c, d, h, s;
  cut8_five(w, k, o, a, b, c, d, h, s);
  v0 = cb16_five(a, h, 0);
  v1 = cb16_five(b, h, 1);
  v2 = cb16_five(c, h, 2);
  v3 = cb16_five(d, h, 3);
  lo = hi = sc_five((uint8_t)s);
}

// Dot one decoded block against ONE activation row. The four int2 codes
// cover 32 activation bytes each half; the row's int8 words and scale come
// straight from shared memory.
__device__ __forceinline__ void dotb_row(int2 v0, int2 v1, int2 v2, int2 v3,
                                        float lo, float hi,
                                        const int8_t* sx_row,
                                        const float* sd_row, int qb,
                                        float& acc) {
  const int* x = (const int*)&sx_row[(size_t)qb * 32u];
  const float xdp = sd_row[qb];
  int s0 = 0, s1 = 0;
  s0 = (int)__builtin_amdgcn_sudot4(true, v0.x, true, x[0], s0, false);
  s0 = (int)__builtin_amdgcn_sudot4(true, v1.x, true, x[1], s0, false);
  s0 = (int)__builtin_amdgcn_sudot4(true, v2.x, true, x[2], s0, false);
  s0 = (int)__builtin_amdgcn_sudot4(true, v3.x, true, x[3], s0, false);
  s1 = (int)__builtin_amdgcn_sudot4(true, v0.y, true, x[4], s1, false);
  s1 = (int)__builtin_amdgcn_sudot4(true, v1.y, true, x[5], s1, false);
  s1 = (int)__builtin_amdgcn_sudot4(true, v2.y, true, x[6], s1, false);
  s1 = (int)__builtin_amdgcn_sudot4(true, v3.y, true, x[7], s1, false);
  acc += xdp * (lo * (float)s0 + hi * (float)s1);
}

// Gate + up. Template R = rows of the pass (1..8); MASKED skips the dots of
// rows that do not use the block's expert (worth it from 3 rows on). Every
// block reads the pass's R * n_used expert ids and builds the distinct list
// itself; the grid is R * 8 * 6 and blocks beyond the distinct count return at
// once. 4 waves x 16 steps x 3 outputs = 192 outputs per block.
template <int R, bool MASKED, bool LEAN = false>
__global__ void InkMoeWideGate(const uint8_t* gate_up, size_t rb_k,
                               const int* ids_d, const int8_t* xq,
                               const float* xd, int8_t* hq, float* hd, int n_ff,
                               int n_used, int n_expert, int* rc, float beta,
                               float lb) {
  constexpr int W = 4, UN = 16;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int t = lane / 9;
  const int g = lane - t * 9;
  const bool row_lane = (lane < 27);
  constexpr int OUT = W * UN * 3;
  constexpr int BPE = 1152 / OUT;
  const int e_idx = (int)blockIdx.x / BPE;
  const int jb = (int)blockIdx.x - e_idx * BPE;

  // LEAN keeps no pair table: thread 0 lists the block's own expert's pairs
  // by one ascending scan of the ids, which is the table's row for that
  // expert (pairs ascending), so s_f and every sum are the same; the block
  // drops 16 KB of LDS (more blocks per WGP from 4 rows on).
  __shared__ int s_distinct[64];
  __shared__ int s_counts[64];
  __shared__ int s_pairs[LEAN ? 1 : 64 * 64];
  __shared__ int s_D;
  __shared__ int s_f[64];
  if (tid == 0) {
    if (LEAN) {
      int D = 0;
      const int npairs = R * n_used;
      for (int f = 0; f < npairs; ++f) {
        const int id = ids_d[f];
        if (id < 0 || id >= n_expert) {
          D = -1;
          break;
        }
        int d = -1;
        for (int i = 0; i < D; ++i) {
          if (s_distinct[i] == id) {
            d = i;
            break;
          }
        }
        if (d < 0) {
          d = D++;
          s_distinct[d] = id;
          s_counts[d] = 0;
        }
        if (d == e_idx) {
          s_f[s_counts[d]] = f;
        }
        s_counts[d] += 1;
      }
      s_D = D;
    } else {
      s_D = InkMoeBuildDistinct(ids_d, R, n_used, n_expert, s_distinct,
                                s_counts, s_pairs);
    }
    if (s_D < 0) {
      *rc = -1;
    }
  }
  __syncthreads();
  const int D = s_D;
  if (D <= 0 || e_idx >= D) {
    return;
  }
  const int e = s_distinct[e_idx];
  const int P = s_counts[e_idx];
  const int j_base = jb * OUT;

  __shared__ int8_t sx[R][2304];
  __shared__ float sd[R][72];
  __shared__ float sh[R][W * UN * 3];

  if (!LEAN) {
    for (int i = tid; i < P; i += 32 * W) {
      s_f[i] = s_pairs[e_idx * 64 + i];
    }
  }
  for (int i = tid; i < R * 576; i += 32 * W) {
    ((int*)sx)[i] = ((const int*)xq)[i];
  }
  for (int i = tid; i < R * 72; i += 32 * W) {
    ((float*)sd)[i] = xd[i];
  }
  __syncthreads();

  int used_mask = 0;
  for (int i = 0; i < P; ++i) {
    const int prow = s_f[i] / n_used;
    if (prow >= 0 && prow < R) {
      used_mask |= (1 << prow);
    }
  }

  for (int c = 0; c < UN; ++c) {
    const int j = j_base + w * (UN * 3) + c * 3 + t;
    const bool live = row_lane && (j < n_ff);
    float da[R] = {};
    float db[R] = {};
    if (live) {
      const size_t gb =
          ((size_t)e * (size_t)(2 * n_ff) + (size_t)j) * rb_k;
      const size_t ub =
          ((size_t)e * (size_t)(2 * n_ff) + (size_t)(n_ff + j)) * rb_k;
      const uint4* rg = (const uint4*)(gate_up + gb) + 9 * g;
      const uint4* ru = (const uint4*)(gate_up + ub) + 9 * g;
      uint4 qa[9], qu[9];
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        qa[i] = rg[i];
      }
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        qu[i] = ru[i];
      }
      asm volatile("" ::: "memory");
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int qb = 8 * g + i;
        uint32_t a, b, cc, dd, s;
        cut8(qa, i, a, b, cc, dd, s);
        const int2 v0 = cb16(a), v1 = cb16(b), v2 = cb16(cc), v3 = cb16(dd);
        const float glo = sc_half((uint8_t)(s & 0xffu));
        const float ghi = sc_half((uint8_t)((s >> 8) & 0xffu));
#pragma unroll
        for (int r = 0; r < R; ++r) {
          if (!MASKED || (used_mask & (1 << r))) {
            dotb_row(v0, v1, v2, v3, glo, ghi, sx[r], sd[r], qb, da[r]);
          }
        }
        uint32_t e2, f2, g2, h2, s2;
        cut8(qu, i, e2, f2, g2, h2, s2);
        const int2 w0 = cb16(e2), w1 = cb16(f2), w2 = cb16(g2), w3 = cb16(h2);
        const float ulo = sc_half((uint8_t)(s2 & 0xffu));
        const float uhi = sc_half((uint8_t)((s2 >> 8) & 0xffu));
#pragma unroll
        for (int r = 0; r < R; ++r) {
          if (!MASKED || (used_mask & (1 << r))) {
            dotb_row(w0, w1, w2, w3, ulo, uhi, sx[r], sd[r], qb, db[r]);
          }
        }
      }
    }
    const int lj = w * (UN * 3) + c * 3 + t;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (MASKED && !(used_mask & (1 << r))) {
        continue;
      }
      const float x8 = __shfl_down_sync(~0ull, da[r], 8);
      const float y8 = __shfl_down_sync(~0ull, db[r], 8);
      float p = g < 8 ? da[r] : 0.f;
      float q = g < 8 ? db[r] : 0.f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        p += __shfl_down_sync(~0ull, p, (unsigned)off);
        q += __shfl_down_sync(~0ull, q, (unsigned)off);
      }
      if (g == 0 && live) {
        sh[r][lj] = wide_situ(p + x8, q + y8, beta, lb);
      }
    }
  }
  __syncthreads();

  // Q8_1 of each pair's outputs, one wave per 32.
  constexpr int QB = OUT / 32;
  const int nq = P * QB;
  for (int b0 = 0; b0 < nq; b0 += W) {
    const int b = b0 + w;
    const bool active = b < nq;
    int q = 0, f = 0, bo = 0;
    float v = 0.f;
    if (active) {
      const int pi = b / QB;
      q = b - pi * QB;
      f = s_f[pi];
      v = sh[f / n_used][q * 32 + lane];
    }
    // The value with the largest magnitude of the wave, lowest lane first on a
    // tie, as in the standalone Q8_1 quantizer.
    float m = active ? fabsf(v) : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(~0ull, m, off));
    }
    const unsigned long long bits = __ballot_sync(
        ~0ull, active && m > 0.f && fabsf(v) == m);
    float maxv = 0.f;
    if (m > 0.f) {
      const int jmin = (int)__ffsll((long long)bits) - 1;
      maxv = __shfl_sync(~0ull, v, (unsigned)jmin);
    }
    if (active) {
      const float dd = (m > 0.f) ? maxv / 127.f : 0.f;
      const float id = (dd != 0.f) ? 1.0f / dd : 0.f;
      bo = (j_base + q * 32) >> 5;
      if (lane == 0) {
        hd[(size_t)f * (size_t)(n_ff >> 5) + (size_t)bo] = dd;
      }
      hq[(size_t)f * (size_t)n_ff + (size_t)(j_base + q * 32 + lane)] =
          (int8_t)roundf(v * id);
    }
  }
}

// One chunk of C pairs of one distinct expert's down rows. Nine lanes take one
// row pair (81 quads): lanes 0-3 hold blocks 0-31 of the first row, lane 4
// holds its blocks 32-35 and blocks 0-3 of the second row, lanes 5-8 the rest
// of the second. Each lane keeps one sum per row of the pair; the split is a
// select, so every register index is constant. W waves take UN steps each.
// Four words lie between the shares of the lanes in shared memory (one share
// is four blocks, 32 words): without them the nine lanes read the same banks
// at the same time and wait for each other.
template <int C, bool DLC, int W, int UN, bool FINE = false, bool FIVE = false>
__device__ __forceinline__ void DownBody(const uint8_t* dn, size_t ebase,
                                         const int8_t* hq, const float* hd,
                                         float* partial, const int* plan,
                                         int di, int c0, int j0) {
  __shared__ int sx[C][324];
  __shared__ float sd[C][36];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t = lane / 9,
            g = lane - 9 * t;
  int fl[C];
#pragma unroll
  for (int i = 0; i < C; ++i) {
    fl[i] = plan[129 + di * 64 + c0 + i];
  }
#pragma unroll
  for (int p = 0; p < C; ++p) {
    const int* sw = (const int*)(hq + (size_t)fl[p] * 1152u);
    for (int i = tid; i < 288; i += 32 * W) {
      sx[p][i + 4 * (i >> 5)] = sw[i];
    }
    const float* sf = hd + (size_t)fl[p] * 36u;
    for (int i = tid; i < 36; i += 32 * W) {
      sd[p][i] = sf[i];
    }
  }
  __syncthreads();
  for (int c = 0; c < UN; ++c) {
    const int r0 = j0 + ((w * UN + c) * 3 + t) * 2;
    const bool live = lane < 27;
    float a0[C], a1[C];
#pragma unroll
    for (int p = 0; p < C; ++p) {
      a0[p] = 0.f;
      a1[p] = 0.f;
    }
    if (live) {
      if constexpr (FIVE) {
        // The 21-byte blocks (ROCmFP5, file type 141): a down row is 756
        // bytes and a row pair 1,512, so the lane's share is 168 bytes at
        // word 42 * g of the pair -- eight-byte aligned, not 16-byte
        // aligned. r0 is even (the kernel walks row pairs), so the pair's
        // base is eight-byte aligned.
        const uint32_t* base =
            (const uint32_t*)(dn + ebase + (size_t)(r0 >> 1) * 1512u) + 42 * g;
        // One block at a time: a 21-byte block needs six words cut out of
        // the share and its codes eight, so eight decoded blocks at once
        // do not fit in the register file.
#pragma unroll 1
        for (int m = 0; m < 8; ++m) {
          int2 v0, v1, v2, v3;
          float lo, hi;
          block_five(base, 5 * m + (m >> 2), m & 3, v0, v1, v2, v3, lo, hi);
          const int bw = 8 * g + m;
          const bool second = bw >= 36;
          const int qb = second ? bw - 36 : bw;
#pragma unroll
          for (int p = 0; p < C; ++p) {
            const int* x = &sx[p][qb * 8 + 4 * (qb >> 2)];
            int s0 = 0, s1 = 0;
            s0 = __builtin_amdgcn_sudot4(true, v0.x, true, x[0], s0, false);
            s0 = __builtin_amdgcn_sudot4(true, v1.x, true, x[1], s0, false);
            s0 = __builtin_amdgcn_sudot4(true, v2.x, true, x[2], s0, false);
            s0 = __builtin_amdgcn_sudot4(true, v3.x, true, x[3], s0, false);
            s1 = __builtin_amdgcn_sudot4(true, v0.y, true, x[4], s1, false);
            s1 = __builtin_amdgcn_sudot4(true, v1.y, true, x[5], s1, false);
            s1 = __builtin_amdgcn_sudot4(true, v2.y, true, x[6], s1, false);
            s1 = __builtin_amdgcn_sudot4(true, v3.y, true, x[7], s1, false);
            const float z = sd[p][qb] * (lo * (float)s0 + hi * (float)s1);
            a0[p] += second ? 0.f : z;
            a1[p] += second ? z : 0.f;
          }
        }
      } else {
      uint4 quads[9];
      if (DLC) {
        const __amdgpu_buffer_rsrc_t wr = ink_wide_rsrc(dn);
        const int off0 = (int)(ebase + (size_t)r0 * 648u) + 9 * 16 * g;
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          quads[i] = ink_wide_dlc_load16(wr, off0 + 16 * i);
        }
      } else {
        const uint4* base =
            (const uint4*)(dn + ebase + (size_t)r0 * 648u) + 9 * g;
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          quads[i] = base[i];
        }
      }
      asm volatile("" ::: "memory");
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        uint32_t a, b, cc, d, sc;
        cut8(quads, m, a, b, cc, d, sc);
        const int2 v0 = cb16(a), v1 = cb16(b), v2 = cb16(cc), v3 = cb16(d);
        const float lo =
            FINE ? sc_half_fine((uint8_t)(sc & 0xffu)) : sc_half((uint8_t)(sc & 0xffu));
        const float hi = FINE ? sc_half_fine((uint8_t)((sc >> 8) & 0xffu))
                              : sc_half((uint8_t)((sc >> 8) & 0xffu));
        const int bw = 8 * g + m;
        const bool second = bw >= 36;
        const int qb = second ? bw - 36 : bw;
#pragma unroll
        for (int p = 0; p < C; ++p) {
          const int* x = &sx[p][qb * 8 + 4 * (qb >> 2)];
          int s0 = 0, s1 = 0;
          s0 = __builtin_amdgcn_sudot4(true, v0.x, true, x[0], s0, false);
          s0 = __builtin_amdgcn_sudot4(true, v1.x, true, x[1], s0, false);
          s0 = __builtin_amdgcn_sudot4(true, v2.x, true, x[2], s0, false);
          s0 = __builtin_amdgcn_sudot4(true, v3.x, true, x[3], s0, false);
          s1 = __builtin_amdgcn_sudot4(true, v0.y, true, x[4], s1, false);
          s1 = __builtin_amdgcn_sudot4(true, v1.y, true, x[5], s1, false);
          s1 = __builtin_amdgcn_sudot4(true, v2.y, true, x[6], s1, false);
          s1 = __builtin_amdgcn_sudot4(true, v3.y, true, x[7], s1, false);
          const float z = sd[p][qb] * (lo * (float)s0 + hi * (float)s1);
          a0[p] += second ? 0.f : z;
          a1[p] += second ? z : 0.f;
        }
      }
      }
    }
#pragma unroll
    for (int p = 0; p < C; ++p) {
      const float x8 = __shfl_down_sync(~0ull, a0[p], 8),
                  y8 = __shfl_down_sync(~0ull, a1[p], 8);
      float u = g < 8 ? a0[p] : 0.f, v = g < 8 ? a1[p] : 0.f;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        u += __shfl_down_sync(~0ull, u, (unsigned)o);
        v += __shfl_down_sync(~0ull, v, (unsigned)o);
      }
      if (g == 0 && live) {
        float* dst = partial + (size_t)fl[p] * 2304u + (size_t)r0;
        dst[0] = u + x8;
        dst[1] = v + y8;
      }
    }
  }
}

// Down. W waves x 4 steps x 3 row pairs per block: 12 blocks per distinct
// expert with eight waves, 24 with four. The plan holds each expert's pairs;
// up to four of them share one read of the weights, the groups run behind a
// barrier. The sums of a pair do not depend on its group.
template <bool DLC, int W, bool FINE = false, bool FIVE = false>
__global__ void __launch_bounds__(32 * W)
    InkMoeWideDown(const uint8_t* dn, const int8_t* hq,
                               const float* hd, float* partial,
                               const int* plan) {
  constexpr int UN = 4, kOut = W * UN * 6, kBlocks = 2304 / kOut;
  // A down row: 36 blocks of 18 bytes (the ROCmFP4 types) or of 21 bytes
  // (ROCmFP5, file type 141).
  constexpr size_t kRowBytes = FIVE ? 756u : 648u;
  const int di = (int)blockIdx.x / kBlocks;
  const int cb = (int)blockIdx.x - di * kBlocks;
  if (di >= plan[0]) {
    return;
  }
  const int e = plan[1 + di];
  const int pairs = plan[65 + di];
  const size_t eb = (size_t)e * 2304u * kRowBytes;
  const int j0 = cb * kOut;
  int c0 = 0;
  for (; c0 + 4 <= pairs; c0 += 4) {
    DownBody<4, DLC, W, UN, FINE, FIVE>(dn, eb, hq, hd, partial, plan, di, c0, j0);
    __syncthreads();
  }
  const int left = pairs - c0;
  if (left == 3) {
    DownBody<3, DLC, W, UN, FINE, FIVE>(dn, eb, hq, hd, partial, plan, di, c0, j0);
  } else if (left == 2) {
    DownBody<2, DLC, W, UN, FINE, FIVE>(dn, eb, hq, hd, partial, plan, di, c0, j0);
  } else if (left == 1) {
    DownBody<1, DLC, W, UN, FINE, FIVE>(dn, eb, hq, hd, partial, plan, di, c0, j0);
  }
}

// Plan-fed gate + up (SUPERROC_INK_MOE_PLAN=1). The distinct list comes from
// the union plan, built before the launch, so no block builds it, and every
// lane issues its first weight loads before the activations are staged. The
// arithmetic of every output is the one of InkMoeWideGate, in the same order.
// Four words lie between the shares of the nine lanes in shared memory (one
// share is eight blocks, 256 bytes), so that the lanes read different banks.
constexpr int kGateRowBytes = 2304 + 9 * 16;
template <int R, bool FINE = false>
__device__ __forceinline__ void GateStep(const uint4 (&qa)[9],
                                         const uint4 (&qu)[9], int g,
                                         int used_mask, bool masked,
                                         int8_t (*sx)[kGateRowBytes],
                                         float (*sd)[72],
                                         float (&da)[R], float (&db)[R]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int qb = 8 * g + i;
    uint32_t a, b, cc, dd, s;
    cut8(qa, i, a, b, cc, dd, s);
    const int2 v0 = cb16(a), v1 = cb16(b), v2 = cb16(cc), v3 = cb16(dd);
    const float glo =
        FINE ? sc_half_fine((uint8_t)(s & 0xffu)) : sc_half((uint8_t)(s & 0xffu));
    const float ghi = FINE ? sc_half_fine((uint8_t)((s >> 8) & 0xffu))
                           : sc_half((uint8_t)((s >> 8) & 0xffu));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (!masked || (used_mask & (1 << r))) {
        dotb_row(v0, v1, v2, v3, glo, ghi, sx[r] + 16 * g, sd[r], qb, da[r]);
      }
    }
    uint32_t e2, f2, g2, h2, s2;
    cut8(qu, i, e2, f2, g2, h2, s2);
    const int2 w0 = cb16(e2), w1 = cb16(f2), w2 = cb16(g2), w3 = cb16(h2);
    const float ulo = FINE ? sc_half_fine((uint8_t)(s2 & 0xffu))
                           : sc_half((uint8_t)(s2 & 0xffu));
    const float uhi = FINE ? sc_half_fine((uint8_t)((s2 >> 8) & 0xffu))
                           : sc_half((uint8_t)((s2 >> 8) & 0xffu));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (!masked || (used_mask & (1 << r))) {
        dotb_row(w0, w1, w2, w3, ulo, uhi, sx[r] + 16 * g, sd[r], qb, db[r]);
      }
    }
  }
}

// The ROCmFP5 sister of GateStep: a lane's share of a row is 168 bytes at
// word 42 * g (the 21-byte blocks do not lie on a 4-byte grid), and one
// block is decoded at a time out of the weight buffer, so neither the share
// nor the decoded blocks crowd the register file.
template <int R>
__device__ __forceinline__ void GateStepFive(const uint32_t* qa,
                                              const uint32_t* qu, int g,
                                              int used_mask, bool masked,
                                              int8_t (*sx)[kGateRowBytes],
                                              float (*sd)[72],
                                              float (&da)[R], float (&db)[R]) {
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    const int qb = 8 * g + i;
    const int k = 5 * i + (i >> 2);
    const int o = i & 3;
    int2 v0, v1, v2, v3;
    float glo, ghi;
    block_five(qa, k, o, v0, v1, v2, v3, glo, ghi);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (!masked || (used_mask & (1 << r))) {
        dotb_row(v0, v1, v2, v3, glo, ghi, sx[r] + 16 * g, sd[r], qb, da[r]);
      }
    }
    int2 w0, w1, w2, w3;
    float ulo, uhi;
    block_five(qu, k, o, w0, w1, w2, w3, ulo, uhi);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (!masked || (used_mask & (1 << r))) {
        dotb_row(w0, w1, w2, w3, ulo, uhi, sx[r] + 16 * g, sd[r], qb, db[r]);
      }
    }
  }
}

template <int R, bool MASKED, int W, int UN, bool DLC, bool FINE = false,
          bool FIVE = false>
__global__ void __launch_bounds__(32 * W)
    InkMoeWideGatePlan(const uint8_t* gate_up, size_t rb_k, const int* plan,
                       const int8_t* xq, const float* xd, int8_t* hq,
                       float* hd, int n_ff, int n_used, float beta, float lb) {
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int t = lane / 9, g = lane - t * 9;
  const bool row_lane = (lane < 27);
  constexpr int OUT = W * UN * 3;
  constexpr int BPE = 1152 / OUT;
  const int e_idx = (int)blockIdx.x / BPE;
  const int jb = (int)blockIdx.x - e_idx * BPE;
  if (e_idx >= plan[0]) {
    return;
  }
  const int e = plan[1 + e_idx];
  // The plan format allows 64 pairs per expert (plan[129 + d * 64 + c]);
  // router ids give at most `rows`, but a bad id is planned as expert 0, so
  // the list below is sized for the format and P is held to it.
  const int P = min(plan[65 + e_idx], 64);
  const int j_base = jb * OUT;
  __shared__ int8_t sx[R][kGateRowBytes];
  __shared__ float sd[R][72];
  __shared__ float sh[R][OUT];
  __shared__ int s_f[64];
  const uint8_t* ebase = gate_up + (size_t)e * (size_t)(2 * n_ff) * rb_k;
  const __amdgpu_buffer_rsrc_t wr = ink_wide_rsrc(ebase);
  const auto load = [&](int c, uint4(&qa)[9], uint4(&qu)[9]) {
    const int j = j_base + w * (UN * 3) + c * 3 + t;
    if (DLC) {
      const int og = 9 * 16 * g;
      const int offg = (int)((size_t)j * rb_k) + og;
      const int offu = (int)((size_t)(n_ff + j) * rb_k) + og;
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        qa[i] = ink_wide_dlc_load16(wr, offg + 16 * i);
      }
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        qu[i] = ink_wide_dlc_load16(wr, offu + 16 * i);
      }
    } else {
      const uint4* rg = (const uint4*)(ebase + (size_t)j * rb_k) + 9 * g;
      const uint4* ru =
          (const uint4*)(ebase + (size_t)(n_ff + j) * rb_k) + 9 * g;
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        qa[i] = rg[i];
      }
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        qu[i] = ru[i];
      }
    }
  };
  // The ROCmFP5 load: a lane's share of a 21-byte row is 168 bytes at word
  // 42 * g of the row, eight-byte aligned but not 16-byte aligned, and the
  // blocks are cut out of the weight buffer where they lie, so there is no
  // no-allocate path for it.
  const auto load_five = [&](int c, const uint32_t*& qa, const uint32_t*& qu) {
    const int j = j_base + w * (UN * 3) + c * 3 + t;
    qa = (const uint32_t*)(ebase + (size_t)j * rb_k) + 42 * g;
    qu = (const uint32_t*)(ebase + (size_t)(n_ff + j) * rb_k) + 42 * g;
  };
  uint4 qa0[9], qu0[9];
  const uint32_t* wa0 = nullptr;
  const uint32_t* wu0 = nullptr;
  if (row_lane) {
    if constexpr (FIVE) {
      load_five(0, wa0, wu0);
    } else {
      load(0, qa0, qu0);
    }
  }
  for (int i = tid; i < P; i += 32 * W) {
    s_f[i] = plan[129 + e_idx * 64 + i];
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    for (int i = tid; i < 576; i += 32 * W) {
      ((int*)sx[r])[i + 4 * (i >> 6)] = ((const int*)xq)[r * 576 + i];
    }
  }
  for (int i = tid; i < R * 72; i += 32 * W) {
    ((float*)sd)[i] = xd[i];
  }
  __syncthreads();
  int used_mask = 0;
  for (int i = 0; i < P; ++i) {
    const int prow = s_f[i] / n_used;
    if (prow >= 0 && prow < R) {
      used_mask |= (1 << prow);
    }
  }
  const auto finish = [&](int c, float(&da)[R], float(&db)[R]) {
    const int lj = w * (UN * 3) + c * 3 + t;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (MASKED && !(used_mask & (1 << r))) {
        continue;
      }
      const float x8 = __shfl_down_sync(~0ull, da[r], 8);
      const float y8 = __shfl_down_sync(~0ull, db[r], 8);
      float p = g < 8 ? da[r] : 0.f;
      float q = g < 8 ? db[r] : 0.f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        p += __shfl_down_sync(~0ull, p, (unsigned)off);
        q += __shfl_down_sync(~0ull, q, (unsigned)off);
      }
      if (g == 0 && row_lane) {
        sh[r][lj] = wide_situ(p + x8, q + y8, beta, lb);
      }
    }
  };
#pragma unroll 1
  for (int c = 0; c < UN; ++c) {
    if (c > 0 && row_lane) {
      if constexpr (FIVE) {
        load_five(c, wa0, wu0);
      } else {
        load(c, qa0, qu0);
      }
    }
    asm volatile("" ::: "memory");
    float da[R] = {};
    float db[R] = {};
    if (row_lane) {
      if constexpr (FIVE) {
        GateStepFive<R>(wa0, wu0, g, used_mask, MASKED, sx, sd, da, db);
      } else {
        GateStep<R, FINE>(qa0, qu0, g, used_mask, MASKED, sx, sd, da, db);
      }
    }
    finish(c, da, db);
  }
  __syncthreads();
  constexpr int QB = OUT / 32;
  const int nq = P * QB;
  for (int b0 = 0; b0 < nq; b0 += W) {
    const int b = b0 + w;
    const bool active = b < nq;
    int q = 0, f = 0;
    float v = 0.f;
    if (active) {
      const int pi = b / QB;
      q = b - pi * QB;
      f = s_f[pi];
      v = sh[f / n_used][q * 32 + lane];
    }
    float m = active ? fabsf(v) : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(~0ull, m, off));
    }
    const unsigned long long bits = __ballot_sync(
        ~0ull, active && m > 0.f && fabsf(v) == m);
    float maxv = 0.f;
    if (m > 0.f) {
      const int jmin = (int)__ffsll((long long)bits) - 1;
      maxv = __shfl_sync(~0ull, v, (unsigned)jmin);
    }
    if (active) {
      const float dd = (m > 0.f) ? maxv / 127.f : 0.f;
      const float id = (dd != 0.f) ? 1.0f / dd : 0.f;
      const int bo = (j_base + q * 32) >> 5;
      if (lane == 0) {
        hd[(size_t)f * (size_t)(n_ff >> 5) + (size_t)bo] = dd;
      }
      hq[(size_t)f * (size_t)n_ff + (size_t)(j_base + q * 32 + lane)] =
          (int8_t)roundf(v * id);
    }
  }
}

// Q8_0 forms of the plan-fed gate + up and the down kernels: the same plan
// format, the same outputs (Q8_1 hq + hd, float partials) and the same
// summation order per row for any row count as the 18-byte forms above.
//
// A gate or up row is 72 blocks of 34 bytes (half scale, 32 int8) = 2,448
// bytes = 153 aligned 16-byte quads; a down row is 36 blocks = 1,224 bytes
// = 76.5 quads, so two rows are 153 quads. Nine lane groups take 17 quads
// each (8 blocks), cutting the blocks out of registers; no weight byte is
// read twice. The dots use the int8 x int8 instruction as dotb_row does;
// the activations stay int8 with one scale per 32, staged exactly as above.

// Half bits to float, bit-identical to __half2float (this file uses no half
// types): normals are an 11-bit mantissa times a power of two, exactly
// representable in float.
__device__ __forceinline__ float q8_half_to_float(uint32_t h) {
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  float f;
  if (exp == 0) {
    f = ldexpf((float)mant, -24);
  } else if (exp == 31) {
    f = mant ? __builtin_nanf("") : __builtin_inff();
  } else {
    f = ldexpf((float)(0x400u | mant), (int)exp - 25);
  }
  return sign ? -f : f;
}

// Cut 8 consecutive 34-byte Q8_0 blocks out of 17 aligned quads. Block i
// starts at byte 34*i: even i is word-aligned, odd i straddles by 2 bytes.
__device__ __forceinline__ void cut8q(const uint4* q, int i, uint32_t& d,
                                     uint32_t* w) {
  const uint32_t* v = (const uint32_t*)q;
  if (i & 1) {
    const int k = 17 * (i >> 1) + 8;
    uint32_t a[9];
#pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) {
      a[k2] = __builtin_amdgcn_alignbyte(v[k + k2 + 1], v[k + k2], 2);
    }
    // Only the low half of the last word lies inside the 17 quads; the
    // block's final two code bytes live there.
    a[8] = v[k + 8] >> 16;
    d = a[0] & 0xffffu;
#pragma unroll
    for (int k2 = 0; k2 < 7; ++k2) {
      w[k2] = (a[k2] >> 16) | (a[k2 + 1] << 16);
    }
    w[7] = (a[7] >> 16) | ((a[8] & 0xffffu) << 16);
  } else {
    const int k = 17 * (i >> 1);
    d = v[k] & 0xffffu;
#pragma unroll
    for (int k2 = 0; k2 < 7; ++k2) {
      w[k2] = (v[k + k2] >> 16) | (v[k + k2 + 1] << 16);
    }
    w[7] = (v[k + 7] >> 16) | ((v[k + 8] & 0xffffu) << 16);
  }
}

// Dot one decoded Q8_0 block against ONE activation row: the 8 int words
// hold the block's 32 int8 codes, the half scale and the row's int8 words
// and scale come straight from shared memory.
__device__ __forceinline__ void dotq_row(const uint32_t* qw, float ds,
                                        const int8_t* sx_row,
                                        const float* sd_row, int qb,
                                        float& acc) {
  const int* x = (const int*)&sx_row[(size_t)qb * 32u];
  const float xdp = sd_row[qb];
  int s = 0;
#pragma unroll
  for (int k2 = 0; k2 < 8; ++k2) {
    s = (int)__builtin_amdgcn_sudot4(true, (int)qw[k2], true, x[k2], s, false);
  }
  acc += (xdp * ds) * (float)s;
}

template <int R>
__device__ __forceinline__ void GateQ8Step(const uint4 (&qa)[17],
                                          const uint4 (&qu)[17], int g,
                                          int used_mask, bool masked,
                                          int8_t (*sx)[kGateRowBytes],
                                          float (*sd)[72],
                                          float (&da)[R], float (&db)[R]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int qb = 8 * g + i;
    uint32_t d;
    uint32_t w[8];
    cut8q(qa, i, d, w);
    const float ds = q8_half_to_float(d);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (!masked || (used_mask & (1 << r))) {
        dotq_row(w, ds, sx[r] + 16 * g, sd[r], qb, da[r]);
      }
    }
    uint32_t d2;
    uint32_t w2[8];
    cut8q(qu, i, d2, w2);
    const float ds2 = q8_half_to_float(d2);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (!masked || (used_mask & (1 << r))) {
        dotq_row(w2, ds2, sx[r] + 16 * g, sd[r], qb, db[r]);
      }
    }
  }
}

template <int R, bool MASKED, int W, int UN, bool DLC>
__global__ void __launch_bounds__(32 * W)
    InkMoeWideGatePlanQ8(const uint8_t* gate_up, size_t rb_k, const int* plan,
                         const int8_t* xq, const float* xd, int8_t* hq,
                         float* hd, int n_ff, int n_used, float beta,
                         float lb) {
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int t = lane / 9, g = lane - t * 9;
  const bool row_lane = (lane < 27);
  constexpr int OUT = W * UN * 3;
  constexpr int BPE = 1152 / OUT;
  const int e_idx = (int)blockIdx.x / BPE;
  const int jb = (int)blockIdx.x - e_idx * BPE;
  if (e_idx >= plan[0]) {
    return;
  }
  const int e = plan[1 + e_idx];
  // The plan format allows 64 pairs per expert (plan[129 + d * 64 + c]);
  // router ids give at most `rows`, but a bad id is planned as expert 0, so
  // the list below is sized for the format and P is held to it.
  const int P = min(plan[65 + e_idx], 64);
  const int j_base = jb * OUT;
  __shared__ int8_t sx[R][kGateRowBytes];
  __shared__ float sd[R][72];
  __shared__ float sh[R][OUT];
  __shared__ int s_f[64];
  const uint8_t* ebase = gate_up + (size_t)e * (size_t)(2 * n_ff) * rb_k;
  const __amdgpu_buffer_rsrc_t wr = ink_wide_rsrc(ebase);
  const auto load = [&](int c, uint4(&qa)[17], uint4(&qu)[17]) {
    const int j = j_base + w * (UN * 3) + c * 3 + t;
    if (DLC) {
      const int og = 17 * 16 * g;
      const int offg = (int)((size_t)j * rb_k) + og;
      const int offu = (int)((size_t)(n_ff + j) * rb_k) + og;
#pragma unroll
      for (int i = 0; i < 17; ++i) {
        qa[i] = ink_wide_dlc_load16(wr, offg + 16 * i);
      }
#pragma unroll
      for (int i = 0; i < 17; ++i) {
        qu[i] = ink_wide_dlc_load16(wr, offu + 16 * i);
      }
    } else {
      const uint4* rg = (const uint4*)(ebase + (size_t)j * rb_k) + 17 * g;
      const uint4* ru =
          (const uint4*)(ebase + (size_t)(n_ff + j) * rb_k) + 17 * g;
#pragma unroll
      for (int i = 0; i < 17; ++i) {
        qa[i] = rg[i];
      }
#pragma unroll
      for (int i = 0; i < 17; ++i) {
        qu[i] = ru[i];
      }
    }
  };
  uint4 qa0[17], qu0[17];
  if (row_lane) {
    load(0, qa0, qu0);
  }
  for (int i = tid; i < P; i += 32 * W) {
    s_f[i] = plan[129 + e_idx * 64 + i];
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    for (int i = tid; i < 576; i += 32 * W) {
      ((int*)sx[r])[i + 4 * (i >> 6)] = ((const int*)xq)[r * 576 + i];
    }
  }
  for (int i = tid; i < R * 72; i += 32 * W) {
    ((float*)sd)[i] = xd[i];
  }
  __syncthreads();
  int used_mask = 0;
  for (int i = 0; i < P; ++i) {
    const int prow = s_f[i] / n_used;
    if (prow >= 0 && prow < R) {
      used_mask |= (1 << prow);
    }
  }
  const auto finish = [&](int c, float(&da)[R], float(&db)[R]) {
    const int lj = w * (UN * 3) + c * 3 + t;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (MASKED && !(used_mask & (1 << r))) {
        continue;
      }
      const float x8 = __shfl_down_sync(~0ull, da[r], 8);
      const float y8 = __shfl_down_sync(~0ull, db[r], 8);
      float p = g < 8 ? da[r] : 0.f;
      float q = g < 8 ? db[r] : 0.f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        p += __shfl_down_sync(~0ull, p, (unsigned)off);
        q += __shfl_down_sync(~0ull, q, (unsigned)off);
      }
      if (g == 0 && row_lane) {
        sh[r][lj] = wide_situ(p + x8, q + y8, beta, lb);
      }
    }
  };
#pragma unroll 1
  for (int c = 0; c < UN; ++c) {
    if (c > 0 && row_lane) {
      load(c, qa0, qu0);
    }
    asm volatile("" ::: "memory");
    float da[R] = {};
    float db[R] = {};
    if (row_lane) {
      GateQ8Step<R>(qa0, qu0, g, used_mask, MASKED, sx, sd, da, db);
    }
    finish(c, da, db);
  }
  __syncthreads();
  constexpr int QB = OUT / 32;
  const int nq = P * QB;
  for (int b0 = 0; b0 < nq; b0 += W) {
    const int b = b0 + w;
    const bool active = b < nq;
    int q = 0, f = 0;
    float v = 0.f;
    if (active) {
      const int pi = b / QB;
      q = b - pi * QB;
      f = s_f[pi];
      v = sh[f / n_used][q * 32 + lane];
    }
    float m = active ? fabsf(v) : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(~0ull, m, off));
    }
    const unsigned long long bits = __ballot_sync(
        ~0ull, active && m > 0.f && fabsf(v) == m);
    float maxv = 0.f;
    if (m > 0.f) {
      const int jmin = (int)__ffsll((long long)bits) - 1;
      maxv = __shfl_sync(~0ull, v, (unsigned)jmin);
    }
    if (active) {
      const float dd = (m > 0.f) ? maxv / 127.f : 0.f;
      const float id = (dd != 0.f) ? 1.0f / dd : 0.f;
      const int bo = (j_base + q * 32) >> 5;
      if (lane == 0) {
        hd[(size_t)f * (size_t)(n_ff >> 5) + (size_t)bo] = dd;
      }
      hq[(size_t)f * (size_t)n_ff + (size_t)(j_base + q * 32 + lane)] =
          (int8_t)roundf(v * id);
    }
  }
}

// One chunk of C pairs of one distinct expert's Q8_0 down rows. Nine lane
// groups take one row pair (153 quads): groups 0-3 hold blocks 0-31 of the
// first row, group 4 holds its blocks 32-35 and blocks 0-3 of the second
// row, groups 5-8 the rest of the second. Each group keeps one sum per row
// of the pair; the split is a select, so every register index is constant.
// W waves take UN steps each.
template <int C, bool DLC, int W, int UN>
__device__ __forceinline__ void DownBodyQ8(const uint8_t* dn, size_t ebase,
                                          const int8_t* hq, const float* hd,
                                          float* partial, const int* plan,
                                          int di, int c0, int j0) {
  __shared__ int sx[C][324];
  __shared__ float sd[C][36];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t = lane / 9,
            g = lane - 9 * t;
  int fl[C];
#pragma unroll
  for (int i = 0; i < C; ++i) {
    fl[i] = plan[129 + di * 64 + c0 + i];
  }
#pragma unroll
  for (int p = 0; p < C; ++p) {
    const int* sw = (const int*)(hq + (size_t)fl[p] * 1152u);
    for (int i = tid; i < 288; i += 32 * W) {
      sx[p][i + 4 * (i >> 5)] = sw[i];
    }
    const float* sf = hd + (size_t)fl[p] * 36u;
    for (int i = tid; i < 36; i += 32 * W) {
      sd[p][i] = sf[i];
    }
  }
  __syncthreads();
  for (int c = 0; c < UN; ++c) {
    const int r0 = j0 + ((w * UN + c) * 3 + t) * 2;
    const bool live = lane < 27;
    float a0[C], a1[C];
#pragma unroll
    for (int p = 0; p < C; ++p) {
      a0[p] = 0.f;
      a1[p] = 0.f;
    }
    if (live) {
      uint4 quads[17];
      if (DLC) {
        const __amdgpu_buffer_rsrc_t wr = ink_wide_rsrc(dn);
        const int off0 = (int)(ebase + (size_t)r0 * 1224u) + 17 * 16 * g;
#pragma unroll
        for (int i = 0; i < 17; ++i) {
          quads[i] = ink_wide_dlc_load16(wr, off0 + 16 * i);
        }
      } else {
        const uint4* base =
            (const uint4*)(dn + ebase + (size_t)r0 * 1224u) + 17 * g;
#pragma unroll
        for (int i = 0; i < 17; ++i) {
          quads[i] = base[i];
        }
      }
      asm volatile("" ::: "memory");
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        uint32_t d;
        uint32_t qw[8];
        cut8q(quads, m, d, qw);
        const float ds = q8_half_to_float(d);
        const int bw = 8 * g + m;
        const bool second = bw >= 36;
        const int qb = second ? bw - 36 : bw;
#pragma unroll
        for (int p = 0; p < C; ++p) {
          const int* x = &sx[p][qb * 8 + 4 * (qb >> 2)];
          int s = 0;
#pragma unroll
          for (int k2 = 0; k2 < 8; ++k2) {
            s = (int)__builtin_amdgcn_sudot4(true, (int)qw[k2], true, x[k2], s,
                                            false);
          }
          const float z = sd[p][qb] * (ds * (float)s);
          a0[p] += second ? 0.f : z;
          a1[p] += second ? z : 0.f;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < C; ++p) {
      const float x8 = __shfl_down_sync(~0ull, a0[p], 8),
                  y8 = __shfl_down_sync(~0ull, a1[p], 8);
      float u = g < 8 ? a0[p] : 0.f, v = g < 8 ? a1[p] : 0.f;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        u += __shfl_down_sync(~0ull, u, (unsigned)o);
        v += __shfl_down_sync(~0ull, v, (unsigned)o);
      }
      if (g == 0 && live) {
        float* dst = partial + (size_t)fl[p] * 2304u + (size_t)r0;
        dst[0] = u + x8;
        dst[1] = v + y8;
      }
    }
  }
}

// Down for Q8_0 weights. W waves x 4 steps x 3 row pairs per block: 12
// blocks per distinct expert with eight waves, 24 with four. The plan holds
// each expert's pairs; up to four of them share one read of the weights,
// the groups run behind a barrier. The sums of a pair do not depend on its
// group.
template <bool DLC, int W>
__global__ void __launch_bounds__(32 * W)
    InkMoeWideDownQ8(const uint8_t* dn, const int8_t* hq, const float* hd,
                     float* partial, const int* plan) {
  constexpr int UN = 4, kOut = W * UN * 6, kBlocks = 2304 / kOut;
  const int di = (int)blockIdx.x / kBlocks;
  const int cb = (int)blockIdx.x - di * kBlocks;
  if (di >= plan[0]) {
    return;
  }
  const int e = plan[1 + di];
  const int pairs = plan[65 + di];
  const size_t eb = (size_t)e * 2304u * 1224u;
  const int j0 = cb * kOut;
  int c0 = 0;
  for (; c0 + 4 <= pairs; c0 += 4) {
    DownBodyQ8<4, DLC, W, UN>(dn, eb, hq, hd, partial, plan, di, c0, j0);
    __syncthreads();
  }
  const int left = pairs - c0;
  if (left == 3) {
    DownBodyQ8<3, DLC, W, UN>(dn, eb, hq, hd, partial, plan, di, c0, j0);
  } else if (left == 2) {
    DownBodyQ8<2, DLC, W, UN>(dn, eb, hq, hd, partial, plan, di, c0, j0);
  } else if (left == 1) {
    DownBodyQ8<1, DLC, W, UN>(dn, eb, hq, hd, partial, plan, di, c0, j0);
  }
}

// The union plan of a pass built by one thread per pair: the same layout and
// order as superroc_fp4_moe_union_plan (distinct ids first seen first, each
// expert's pairs ascending): plan[0] = D, plan[1+d] = id, plan[65+d] = pair
// count, plan[129+d*64+c] = pair. A bad id sets *rc and counts as expert 0.
__global__ void __launch_bounds__(64)
    InkMoeWidePlanFast(const int* ids, int npairs, int n_expert, int* plan,
                       int* rc) {
  __shared__ int s_ids[64];
  __shared__ int s_first[64];
  const int f = (int)threadIdx.x;
  int id = 0;
  if (f < npairs) {
    id = ids[f];
    if (id < 0 || id >= n_expert) {
      *rc = SUPERROC_FP4_ERR_ARG;
      id = 0;
    }
    s_ids[f] = id;
  }
  __syncthreads();
  int lead = f, c = 0;
  if (f < npairs) {
    for (int g = f - 1; g >= 0; --g) {
      if (s_ids[g] == id) {
        lead = g;
        ++c;
      }
    }
    s_first[f] = (lead == f) ? 1 : 0;
  }
  __syncthreads();
  if (f < npairs) {
    int d = 0;
    for (int g = 0; g < lead; ++g) {
      d += s_first[g];
    }
    plan[129 + d * 64 + c] = f;
    if (lead == f) {
      int count = 1;
      for (int g = f + 1; g < npairs; ++g) {
        count += (s_ids[g] == id) ? 1 : 0;
      }
      plan[1 + d] = id;
      plan[65 + d] = count;
    }
  }
  if (f == 0) {
    int D = 0;
    for (int g = 0; g < npairs; ++g) {
      D += s_first[g];
    }
    plan[0] = D;
  }
}

}  // namespace

// SUPERROC_INK_Q8_FUSED=0 restores the old Q8_0 expert routes (the unfused
// F16 GEMM on prompts, the non-wide decode path on replies). Default on.
// Separate TU from inkling2_prefill.hip, so a local copy.
static bool InkQ8FusedOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_INK_Q8_FUSED");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return on;
}

extern "C" {

int superroc_ink_moe_wide_gate(const void* gate_up, size_t rb_k,
                               const int* ids_d, int rows, const int8_t* xq,
                               const float* xd, int8_t* hq, float* hd, int n_ff,
                               int n_used, int n_expert, int k, float beta,
                               float lb, int* rc_d, hipStream_t stream) {
  if (gate_up == nullptr || ids_d == nullptr || xq == nullptr ||
      xd == nullptr || hq == nullptr || hd == nullptr || rc_d == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (k != 2304 || n_ff != 1152 || rb_k != 1296 || rows < 1 || rows > 8 ||
      n_used <= 0 || n_used > 8) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const int grid = rows * 8 * 6;
  static const bool lean = [] {
    const char* e = std::getenv("SUPERROC_INK_MOE_GATE_LEAN");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
#define INK_WIDE_GATE(RR)                                                    \
  case RR:                                                                   \
    if (lean) {                                                              \
      InkMoeWideGate<RR, (RR > 2), true><<<grid, 128, 0, stream>>>(          \
          (const uint8_t*)gate_up, rb_k, ids_d, xq, xd, hq, hd, n_ff,        \
          n_used, n_expert, rc_d, beta, lb);                                 \
    } else {                                                                 \
      InkMoeWideGate<RR, (RR > 2)><<<grid, 128, 0, stream>>>(                \
          (const uint8_t*)gate_up, rb_k, ids_d, xq, xd, hq, hd, n_ff,        \
          n_used, n_expert, rc_d, beta, lb);                                 \
    }                                                                        \
    break
  switch (rows) {
    INK_WIDE_GATE(1);
    INK_WIDE_GATE(2);
    INK_WIDE_GATE(3);
    INK_WIDE_GATE(4);
    INK_WIDE_GATE(5);
    INK_WIDE_GATE(6);
    INK_WIDE_GATE(7);
    INK_WIDE_GATE(8);
    default:
      return SUPERROC_FP4_ERR_ARG;
  }
#undef INK_WIDE_GATE
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
}

int superroc_ink_moe_wide_down(int qtype, const void* down, size_t rb_ff,
                               const int8_t* hq, const float* hd,
                               float* partial, const int* plan_d,
                               int max_distinct, hipStream_t stream) {
  const bool q8 = qtype == SUPERROC_FP4_Q8_0 && rb_ff == 1224;
  const bool fine =
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FINE && rb_ff == 648;
  // ROCmFP5 (file type 141): a down row is 36 blocks of 21 bytes, 756 bytes.
  const bool five = qtype == SUPERROC_FP4_Q5_0_ROCMFP5 && rb_ff == 756;
  if (down == nullptr || hq == nullptr || hd == nullptr ||
      partial == nullptr || plan_d == nullptr || max_distinct < 1 ||
      max_distinct > 64 ||
      !(q8 || fine || five ||
        (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 && rb_ff == 648))) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (q8 && !InkQ8FusedOn()) {
    return SUPERROC_FP4_ERR_ARG;
  }
  // The no-allocate loads are kept only up to four rows by default (the
  // plain step and the common verify widths; see the note at ink_wide_rsrc);
  // SUPERROC_INK_DLC extends them to the wider unions.
  const bool dlc58 = ink_wide_dlc_rows58();
  if (max_distinct <= 32 || dlc58) {
    if (dlc58 && max_distinct > 32) {
      ink_wide_dlc_note();
    }
    if (max_distinct <= 8) {
      if (q8) {
        InkMoeWideDownQ8<true, 8><<<max_distinct * 12, 256, 0, stream>>>(
            (const uint8_t*)down, hq, hd, partial, plan_d);
      } else if (fine) {
        InkMoeWideDown<true, 8, true><<<max_distinct * 12, 256, 0, stream>>>(
            (const uint8_t*)down, hq, hd, partial, plan_d);
      } else if (five) {
        // The 21-byte blocks have no no-allocate path, so the five kernel is
        // the plain one.
        InkMoeWideDown<false, 8, false, true>
            <<<max_distinct * 12, 256, 0, stream>>>(
                (const uint8_t*)down, hq, hd, partial, plan_d);
      } else {
        InkMoeWideDown<true, 8><<<max_distinct * 12, 256, 0, stream>>>(
            (const uint8_t*)down, hq, hd, partial, plan_d);
      }
    } else {
      if (q8) {
        InkMoeWideDownQ8<true, 4><<<max_distinct * 24, 128, 0, stream>>>(
            (const uint8_t*)down, hq, hd, partial, plan_d);
      } else if (fine) {
        InkMoeWideDown<true, 4, true><<<max_distinct * 24, 128, 0, stream>>>(
            (const uint8_t*)down, hq, hd, partial, plan_d);
      } else if (five) {
        InkMoeWideDown<false, 4, false, true>
            <<<max_distinct * 24, 128, 0, stream>>>(
                (const uint8_t*)down, hq, hd, partial, plan_d);
      } else {
        InkMoeWideDown<true, 4><<<max_distinct * 24, 128, 0, stream>>>(
            (const uint8_t*)down, hq, hd, partial, plan_d);
      }
    }
  } else {
    if (q8) {
      InkMoeWideDownQ8<false, 4><<<max_distinct * 24, 128, 0, stream>>>(
          (const uint8_t*)down, hq, hd, partial, plan_d);
    } else if (fine) {
      InkMoeWideDown<false, 4, true><<<max_distinct * 24, 128, 0, stream>>>(
          (const uint8_t*)down, hq, hd, partial, plan_d);
    } else if (five) {
      InkMoeWideDown<false, 4, false, true>
          <<<max_distinct * 24, 128, 0, stream>>>(
              (const uint8_t*)down, hq, hd, partial, plan_d);
    } else {
      InkMoeWideDown<false, 4><<<max_distinct * 24, 128, 0, stream>>>(
          (const uint8_t*)down, hq, hd, partial, plan_d);
    }
  }
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
}

int superroc_ink_moe_wide_gate_plan(const void* gate_up, size_t rb_k,
                                    const int* plan_d, int rows,
                                    const int8_t* xq, const float* xd,
                                    int8_t* hq, float* hd, int n_ff,
                                    int n_used, int k, float beta, float lb,
                                    int qtype, hipStream_t stream) {
  if (gate_up == nullptr || plan_d == nullptr || xq == nullptr ||
      xd == nullptr || hq == nullptr || hd == nullptr) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const bool q8 = qtype == SUPERROC_FP4_Q8_0 && rb_k == 2448;
  const bool fine =
      qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FINE && rb_k == 1296;
  // ROCmFP5 (file type 141): a gate or up row is 72 blocks of 21 bytes.
  const bool five = qtype == SUPERROC_FP4_Q5_0_ROCMFP5 && rb_k == 1512;
  if (k != 2304 || n_ff != 1152 || !(rb_k == 1296 || q8 || five) || rows < 1 ||
      rows > 8 || n_used <= 0 || n_used > 8) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (!(q8 || fine || five ||
        (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 && rb_k == 1296))) {
    return SUPERROC_FP4_ERR_ARG;
  }
  if (q8 && !InkQ8FusedOn()) {
    return SUPERROC_FP4_ERR_ARG;
  }
  constexpr int W = 4;
  // The no-allocate loads are kept only up to four rows by default (see the
  // note at ink_wide_rsrc); SUPERROC_INK_DLC extends them to rows 5-8.
  const bool dlc58 = ink_wide_dlc_rows58();
#define INK_WIDE_GATE_PLAN(RR)                                             \
  case RR: {                                                               \
    constexpr int UN = RR >= 4 ? 8 : 16;                                   \
    const int grid = rows * n_used * (1152 / (W * UN * 3));                \
    if (rows <= 4 || dlc58) {                                              \
      if (dlc58 && rows > 4) {                                             \
        ink_wide_dlc_note();                                               \
      }                                                                    \
      if (q8) {                                                            \
        InkMoeWideGatePlanQ8<RR, (RR > 2), W, UN, true>                   \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      } else if (fine) {                                                   \
        InkMoeWideGatePlan<RR, (RR > 2), W, UN, true, true>               \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      } else if (five) {                                                   \
        InkMoeWideGatePlan<RR, (RR > 2), W, UN, false, false, true>       \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      } else {                                                             \
        InkMoeWideGatePlan<RR, (RR > 2), W, UN, true>                     \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      }                                                                    \
    } else {                                                              \
      if (q8) {                                                            \
        InkMoeWideGatePlanQ8<RR, (RR > 2), W, UN, false>                  \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      } else if (fine) {                                                   \
        InkMoeWideGatePlan<RR, (RR > 2), W, UN, false, true>              \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      } else if (five) {                                                   \
        InkMoeWideGatePlan<RR, (RR > 2), W, UN, false, false, true>       \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      } else {                                                             \
        InkMoeWideGatePlan<RR, (RR > 2), W, UN, false>                    \
            <<<grid, 32 * W, 0, stream>>>(                                \
                (const uint8_t*)gate_up, rb_k, plan_d, xq, xd, hq, hd,    \
                n_ff, n_used, beta, lb);                                  \
      }                                                                    \
    }                                                                     \
    break;                                                                \
  }
  switch (rows) {
    INK_WIDE_GATE_PLAN(1);
    INK_WIDE_GATE_PLAN(2);
    INK_WIDE_GATE_PLAN(3);
    INK_WIDE_GATE_PLAN(4);
    INK_WIDE_GATE_PLAN(5);
    INK_WIDE_GATE_PLAN(6);
    INK_WIDE_GATE_PLAN(7);
    INK_WIDE_GATE_PLAN(8);
    default:
      return SUPERROC_FP4_ERR_ARG;
  }
#undef INK_WIDE_GATE_PLAN
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
}

int superroc_ink_moe_wide_plan(const int* ids_d, int rows, int n_used,
                               int n_expert, int* plan_d, int* rc_d,
                               hipStream_t stream) {
  if (ids_d == nullptr || plan_d == nullptr || rc_d == nullptr ||
      rows < 1 || rows > 8 || n_used <= 0 || n_used > 8) {
    return SUPERROC_FP4_ERR_ARG;
  }
  InkMoeWidePlanFast<<<1, 64, 0, stream>>>(ids_d, rows * n_used, n_expert,
                                           plan_d, rc_d);
  return hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
}
}  // extern "C"
