// Standalone microbench for the Inkling 2 prompt-attention kernels at the
// production shapes: 24 query heads, 8 KV heads, head_dim 128, rel 16,
// extent 1024, one 2048-token chunk at context offsets 0 / 8192 / 30720,
// full (ring 0) and window-1024 (ring 1, plane 3072) slots.
//
// The production translation unit is included so every kernel variant in
// it (today's WMMA kernel and its probe/band/edge instantiations, the two
// flash variants) can be launched directly with identical inputs.
//
// Usage: ink_attn_bench [modes_csv] [shapes_csv] [c]
//   modes:  ref today noband nopv bandmma fa1 fa2 v3 v3s v4 v4e v4b
//           v4be v5 v5b v6 v6n v6s v7 v7s (default: all)
//   shapes: f0 f8k f30k w0 w8k w30k (default: all)
//   third arg containing 'c' adds a cache-cold pass (768 MiB memset
//   between launches, kernel time only).
// Prints one line per mode/shape: us/call, useful TFLOP/s (exact visible
// pairs at 512 FLOP per pair), max_abs vs the ref kernel output.
#ifndef ENGINE_ENABLE_HIP
#define ENGINE_ENABLE_HIP 1
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_prefill_attention.hip"

namespace {

using superroc::hip::Inkling2BiasF16ConvertKernel;
using superroc::hip::Inkling2WmmaPrefillFa2Kernel;
using superroc::hip::Inkling2WmmaPrefillFaKernel;
using superroc::hip::Inkling2WmmaPrefillKernel;
using superroc::hip::InkAttnV6Kernel;

constexpr std::uint32_t kT = 2048;
constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kExtent = 1024;
constexpr std::uint32_t kWindow = 1024;

bool g_fail = false;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "FAIL hip %s: %s\n", what, hipGetErrorString(e));
    g_fail = true;
  }
}

struct Buffers {
  float* q = nullptr;
  float* r = nullptr;
  float* bias = nullptr;
  float* sinks = nullptr;
  float* out = nullptr;
  float* ref = nullptr;
  __half* kh = nullptr;
  __half* vh = nullptr;
  __half* bias16 = nullptr;
  void* flush = nullptr;
};

struct Shape {
  const char* id;
  std::uint32_t pos0;
  std::uint32_t window;
  std::uint32_t ring;
  std::uint32_t plane_rows;
  std::uint32_t T = kT;
};

double UsefulTflop(const Shape& s) {
  double pairs = 0.0;
  for (std::uint32_t t = 0; t < s.T; ++t) {
    const std::uint32_t p = s.pos0 + t;
    const std::uint32_t n =
        s.window != 0 ? (p + 1 < s.window ? p + 1 : s.window) : p + 1;
    pairs += static_cast<double>(n);
  }
  return pairs * kHeads * 512.0 / 1e12;
}

bool Want(const std::string& csv, const char* name) {
  if (csv.empty() || csv == "all" || csv == "-") return true;
  const std::string needle = name;
  std::size_t at = 0;
  while (at <= csv.size()) {
    const std::size_t comma = csv.find(',', at);
    const std::string part =
        csv.substr(at, comma == std::string::npos ? comma : comma - at);
    if (part == needle) return true;
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  return false;
}

// ---- V3 prototype: 128 rows per block, wave-owned rows, 32-key tiles ----
// 256 threads; wave w owns rows 16w..16w+15 (flattened hig*T+t as today)
// for all 128 dims. Q fragments (8 x v16h) and the running softmax state
// live in registers; one K tile [32][136] and one transposed V tile
// [128][40] in LDS, staged from registers prefetched one tile ahead; two
// block barriers per 32-key tile. The band term runs on the matrix units:
// G = R * Bias^T over the 47 reachable cells (3 WMMAs), gathered by
// width-16 shuffles; non-consecutive wave row groups fall back to a scalar
// dot. Masked keys take the plain P = 0 path.
using superroc::hip::Inkling2LoadFrag;
using superroc::hip::Inkling2Wmma;
using v16h = superroc::hip::inkling2_wmma_v16h;
using v8f = superroc::hip::inkling2_wmma_v8f;

template <bool kMmaBand>
__launch_bounds__(256, 1) __global__ void InkAttnV3Kernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const float* __restrict__ bias, const __half* __restrict__ bias16,
    const float* __restrict__ sinks, float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch_size,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t extent) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4u;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t row_base = blockIdx.x * 128u;
  if (row_base >= 3u * batch_size) {
    return;
  }

  __shared__ __half k_lds[32][136];
  __shared__ __half v_lds[128][40];
  __shared__ __half p_lds[8][16][40];
  __shared__ __half r_lds[128][16];
  __shared__ float g_lds[8][16][33];
  __shared__ std::uint32_t phys_lds[2][32];

  // This lane's Q row and its 8 accumulator rows (R = 2i + half).
  const std::uint32_t my_row = wave * 16 + sub;
  const std::uint32_t my_gr = row_base + my_row;
  const std::uint32_t my_hig = my_gr / batch_size;
  const std::uint32_t my_t = my_gr % batch_size;
  const bool my_live = my_hig < 3u;
  const float* q_row = q;
  if (my_live) {
    q_row += (static_cast<std::size_t>(my_t) * 24 + kv_head * 3 + my_hig) *
             128;
  }
  v16h q_frag[8];
  {
    constexpr float kQScale = 0.0625F;
#pragma unroll
    for (std::uint32_t ks = 0; ks < 8; ++ks) {
      const auto* qp = reinterpret_cast<const float4*>(q_row + ks * 16);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = my_live ? qp[v] : make_float4(0, 0, 0, 0);
        q_frag[ks][v * 4 + 0] = static_cast<_Float16>(f.x * kQScale);
        q_frag[ks][v * 4 + 1] = static_cast<_Float16>(f.y * kQScale);
        q_frag[ks][v * 4 + 2] = static_cast<_Float16>(f.z * kQScale);
        q_frag[ks][v * 4 + 3] = static_cast<_Float16>(f.w * kQScale);
      }
    }
  }
  std::uint32_t row_p[8];
  std::uint32_t live_mask = 0;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const std::uint32_t gr = row_base + wave * 16 + 2 * i + half;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    if (hig < 3u) {
      live_mask |= 1u << i;
    }
    row_p[i] = start_pos + t;
  }
  const auto row_live = [&](std::uint32_t i) {
    return (live_mask >> i) & 1u;
  };
  const auto row_wb = [&](std::uint32_t i) {
    const std::uint32_t p = row_p[i];
    return (window == 0 || p + 1 <= window) ? 0u : p + 1 - window;
  };
  const bool wave_consec = (row_base + wave * 16) / batch_size ==
                           (row_base + wave * 16 + 15) / batch_size;
  const std::uint32_t wave_p0 =
      start_pos + (row_base + wave * 16) % batch_size;

  // Stage r rows (F16) once.
  for (std::uint32_t i = tid; i < 128 * 16; i += 256) {
    const std::uint32_t rr = i >> 4;
    const std::uint32_t d = i & 15;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    __half v = static_cast<__half>(0.0F);
    if (hig < 3u) {
      v = __float2half(r[(static_cast<std::size_t>(t) * 24 +
                          kv_head * 3 + hig) *
                             16 +
                         d]);
    }
    r_lds[rr][d] = v;
  }

  const std::uint32_t context_end = start_pos + batch_size;
  const std::uint32_t first_head = row_base / batch_size;
  const std::uint32_t last_head = (row_base + 127) / batch_size;
  const std::uint32_t t_min =
      last_head != first_head ? 0 : row_base % batch_size;
  const std::uint32_t t_max =
      last_head != first_head ? batch_size - 1 : (row_base + 127) % batch_size;
  const std::uint32_t p_lo = start_pos + t_min;
  const std::uint32_t p_hi = start_pos + t_max;
  const std::uint32_t loop_end =
      p_hi + 1u < context_end ? p_hi + 1u : context_end;
  std::uint32_t loop_begin = 0;
  if (window != 0) {
    const std::uint32_t wbegin = p_lo + 1 <= window ? 0 : p_lo + 1 - window;
    loop_begin = wbegin & ~31u;
  }

  const std::uint32_t k_key = tid >> 3;
  const std::uint32_t k_d0 = (tid & 7) * 16;
  const std::uint32_t v_key = tid & 31;
  const std::uint32_t v_d0 = (tid >> 5) * 16;
  const auto load_k = [&](std::uint32_t key_start, int bank, uint4* dst) {
    const std::uint32_t phys = phys_lds[bank][k_key];
    const bool ok = key_start + k_key < context_end;
    const auto* src = k_planes + (static_cast<std::size_t>(kv_head) *
                                      plane_rows +
                                  phys) *
                                     128 +
                      k_d0;
    dst[0] = ok ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0u, 0u, 0u, 0u);
    dst[1] = ok ? *reinterpret_cast<const uint4*>(src + 8)
                : make_uint4(0u, 0u, 0u, 0u);
  };
  const auto load_v = [&](std::uint32_t key_start, int bank, uint4* dst) {
    const std::uint32_t phys = phys_lds[bank][v_key];
    const bool ok = key_start + v_key < context_end;
    const auto* src = v_planes + (static_cast<std::size_t>(kv_head) *
                                      plane_rows +
                                  phys) *
                                     128 +
                      v_d0;
    dst[0] = ok ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0u, 0u, 0u, 0u);
    dst[1] = ok ? *reinterpret_cast<const uint4*>(src + 8)
                : make_uint4(0u, 0u, 0u, 0u);
  };

  if (tid < 32) {
    phys_lds[0][tid] =
        ring != 0 ? (loop_begin + tid) % plane_rows : loop_begin + tid;
  }
  __syncthreads();
  uint4 k_cur[2], v_cur[2];
  uint4 k_pre[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  uint4 v_pre[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  load_k(loop_begin, 0, k_cur);
  load_v(loop_begin, 0, v_cur);

  v8f o_acc[8] = {};
  float rm[8], rs[8];
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    rm[i] = -INFINITY;
    rs[i] = 0.0F;
  }
  int bank = 0;
  constexpr float kScoreScale = 1.4142135623730951F;

  for (std::uint32_t key_start = loop_begin; key_start < loop_end;
       key_start += 32) {
    const std::uint32_t next_start = key_start + 32;
    const bool has_next = next_start < loop_end;
    const int nbank = bank ^ 1;
    if (has_next && tid < 32) {
      phys_lds[nbank][tid] =
          ring != 0 ? (next_start + tid) % plane_rows : next_start + tid;
    }
    __syncthreads();
    // Stage K and the transposed V from the prefetched registers.
    *reinterpret_cast<uint4*>(&k_lds[k_key][k_d0]) = k_cur[0];
    *reinterpret_cast<uint4*>(&k_lds[k_key][k_d0 + 8]) = k_cur[1];
    {
      const __half* hp0 = reinterpret_cast<const __half*>(&v_cur[0]);
      const __half* hp1 = reinterpret_cast<const __half*>(&v_cur[1]);
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        v_lds[v_d0 + e][v_key] = hp0[e];
        v_lds[v_d0 + 8 + e][v_key] = hp1[e];
      }
    }
    __syncthreads();
    if (has_next) {
      load_k(next_start, nbank, k_pre);
      load_v(next_start, nbank, v_pre);
    }

    // S = Q K^T for both 16-key halves.
    v8f acc0 = {};
    v8f acc1 = {};
#pragma unroll
    for (std::uint32_t ks = 0; ks < 8; ++ks) {
      acc0 = Inkling2Wmma(q_frag[ks],
                          Inkling2LoadFrag(&k_lds[sub][ks * 16]), acc0);
      acc1 = Inkling2Wmma(q_frag[ks],
                          Inkling2LoadFrag(&k_lds[16 + sub][ks * 16]), acc1);
    }

    // Scale, then add the band term.
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      acc0[i] *= kScoreScale;
      acc1[i] *= kScoreScale;
    }
    bool mma_band = false;
    std::int64_t band_c0 = 0;
    if constexpr (kMmaBand) {
      if (wave_consec) {
        band_c0 = static_cast<std::int64_t>(wave_p0) -
                  static_cast<std::int64_t>(key_start);
        mma_band = band_c0 + 15 >= 0 &&
                   band_c0 - 31 < static_cast<std::int64_t>(extent);
      }
    }
    if (mma_band) {
      // G = R * Bias^T over the reachable cells, one 16-key half at a
      // time: two WMMAs into the wave-private g_lds, then a diagonal
      // gather B[row][key] = G[row][row - key + 31].
      const v16h rf = Inkling2LoadFrag(&r_lds[wave * 16 + sub][0]);
#pragma unroll
      for (std::uint32_t hh = 0; hh < 2; ++hh) {
        // hh 0 serves keys 16..31 (acc1, delta in [0,30]); hh 1 serves
        // keys 0..15 (acc0, delta in [16,46], stored at delta-16).
        const std::int64_t base = hh == 0 ? band_c0 - 31 : band_c0 - 15;
#pragma unroll
        for (std::uint32_t qq = 0; qq < 2; ++qq) {
          v16h bf = {};
          const std::int64_t cell =
              base + static_cast<std::int64_t>(qq * 16 + sub);
          if (cell >= 0 && cell < static_cast<std::int64_t>(extent)) {
            bf = Inkling2LoadFrag(bias16 +
                                  static_cast<std::size_t>(cell) * 16);
          }
          v8f z = {};
          const v8f g = Inkling2Wmma(rf, bf, z);
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            g_lds[wave][2 * i + half][sub + qq * 16] = g[i];
          }
        }
        __syncwarp();
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t R = 2 * i + half;
          const std::uint32_t col = hh == 0 ? (R - sub + 15) : (R - sub + 15);
          const float gv = g_lds[wave][R][col];
          if (hh == 0) {
            acc1[i] += gv;
          } else {
            acc0[i] += gv;
          }
        }
        __syncwarp();
      }
    } else if (!(kMmaBand && wave_consec)) {
      // Scalar band (all rows when the scalar variant is compiled, else
      // only head-spanning wave row groups reach here).
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        if (!row_live(i)) continue;
        const std::uint32_t R = wave * 16 + 2 * i + half;
        const std::uint32_t p = row_p[i];
        const std::uint32_t wb = row_wb(i);
#pragma unroll
        for (std::uint32_t h2 = 0; h2 < 2; ++h2) {
          const std::uint32_t kp = key_start + h2 * 16 + sub;
          if (kp > p || kp >= context_end || kp < wb) continue;
          const std::uint32_t cell = p - kp;
          if (cell >= extent) continue;
          float dot = 0.0F;
          const float* bcol = bias + static_cast<std::size_t>(cell) * 16;
#pragma unroll
          for (std::uint32_t d = 0; d < 16; ++d) {
            dot = fmaf(bcol[d], __half2float(r_lds[R][d]), dot);
          }
          if (h2 == 0) {
            acc0[i] += dot;
          } else {
            acc1[i] += dot;
          }
        }
      }
    }

    // Online softmax in registers; P to the wave-private LDS area.
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t R = 2 * i + half;
      const std::uint32_t p = row_p[i];
      const std::uint32_t wb = row_wb(i);
      const bool live = row_live(i) != 0;
      const std::uint32_t k0p = key_start + sub;
      const std::uint32_t k1p = key_start + 16 + sub;
      const float s0 =
          (live && k0p <= p && k0p < context_end && k0p >= wb) ? acc0[i]
                                                               : -INFINITY;
      const float s1 =
          (live && k1p <= p && k1p < context_end && k1p >= wb) ? acc1[i]
                                                               : -INFINITY;
      float m = s0 > s1 ? s0 : s1;
#pragma unroll
      for (std::uint32_t off = 1; off < 16; off <<= 1) {
        m = fmaxf(m, __shfl_xor(m, static_cast<int>(off), 16));
      }
      const float prev = rm[i];
      const float nm = prev > m ? prev : m;
      const float ps = isfinite(prev) ? expf(prev - nm) : 0.0F;
#pragma unroll
      for (std::uint32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt][i] *= ps;
      }
      const float w0 = isfinite(s0) ? expf(s0 - nm) : 0.0F;
      const float w1 = isfinite(s1) ? expf(s1 - nm) : 0.0F;
      float psum = w0 + w1;
#pragma unroll
      for (std::uint32_t off = 1; off < 16; off <<= 1) {
        psum += __shfl_xor(psum, static_cast<int>(off), 16);
      }
      rm[i] = nm;
      rs[i] = rs[i] * ps + psum;
      p_lds[wave][R][sub] = static_cast<__half>(w0);
      p_lds[wave][R][16 + sub] = static_cast<__half>(w1);
    }
    __syncwarp();

    // O += P V.
    {
      const v16h a0 = Inkling2LoadFrag(&p_lds[wave][sub][0]);
      const v16h a1 = Inkling2LoadFrag(&p_lds[wave][sub][16]);
#pragma unroll
      for (std::uint32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt] = Inkling2Wmma(
            a0, Inkling2LoadFrag(&v_lds[dt * 16 + sub][0]), o_acc[dt]);
        o_acc[dt] = Inkling2Wmma(
            a1, Inkling2LoadFrag(&v_lds[dt * 16 + sub][16]), o_acc[dt]);
      }
    }
    k_cur[0] = k_pre[0];
    k_cur[1] = k_pre[1];
    v_cur[0] = v_pre[0];
    v_cur[1] = v_pre[1];
    bank = nbank;
  }

  // Epilogue: the folded sink joins the denominator.
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    if (!row_live(i)) {
      continue;
    }
    const std::uint32_t gr = row_base + wave * 16 + 2 * i + half;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const std::uint32_t h = kv_head * 3 + hig;
    const float sink = sinks[static_cast<std::size_t>(t) * 24 + h];
    const float denominator =
        rs[i] + (isfinite(rm[i]) ? expf(sink - rm[i]) : 0.0F);
    float* dst = out + (static_cast<std::size_t>(t) * 24 + h) * 128;
#pragma unroll
    for (std::uint32_t dt = 0; dt < 8; ++dt) {
      dst[dt * 16 + sub] =
          denominator > 0.0F ? o_acc[dt][i] / denominator : 0.0F;
    }
  }
}

// ---- V4 prototype: today's decomposition, 32-key tiles, split K/V ----
// 64 rows per block as in Inkling2WmmaPrefillKernel (S split by dim half
// over wave pairs, q_frag[4]; PV split by dim tile, o_acc[4]), but K and
// transposed V live in separate LDS tiles staged in one phase, 32-key
// tiles with 4 block barriers, and one accumulator rescale per tile.
// kFastExp folds log2(e) into the score scale so softmax uses exp2f.
// kMmaBand forms G = R * Bias^T (48 cells) on the kh==0 waves during the
// S phase; softmax then gathers one LDS value per band pair. Masked keys
// take the plain P = 0 path.
template <bool kMmaBand, bool kFastExp>
__launch_bounds__(256, 1) __global__ void InkAttnV4Kernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const float* __restrict__ bias, const __half* __restrict__ bias16,
    const float* __restrict__ sinks, float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch_size,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t extent) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4u;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t row_base = blockIdx.x * 64u;
  if (row_base >= 3u * batch_size) {
    return;
  }

  __shared__ __half k_lds[32][136];
  __shared__ __half vt_lds[128][40];
  __shared__ float s_lds[2][4][16][33];
  __shared__ __half p_lds[64][40];
  __shared__ float row_max[64];
  __shared__ float row_sum[64];
  __shared__ float row_scale[64];
  __shared__ float r_lds[64][16];
  __shared__ float g_lds[4][16][48];
  __shared__ int g_cmin[4];
  __shared__ int g_on[4];
  __shared__ std::uint32_t w_row_hig[64];
  __shared__ std::uint32_t w_row_t[64];
  __shared__ std::uint32_t w_row_p[64];
  __shared__ std::uint32_t w_row_wb[64];
  __shared__ std::uint32_t w_phys[2][32];

  const std::uint32_t s_rb = wave & 3u;
  const std::uint32_t s_kh = wave >> 2u;

  v16h q_frag[4];
  {
    const std::uint32_t gr = row_base + s_rb * 16 + sub;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const bool live = hig < 3u;
    const float* q_row = q;
    if (live) {
      q_row += (static_cast<std::size_t>(t) * 24 + kv_head * 3 + hig) * 128;
    }
    constexpr float kQScale = 0.0625F;
#pragma unroll
    for (std::uint32_t ks = 0; ks < 4; ++ks) {
      const auto* qp =
          reinterpret_cast<const float4*>(q_row + (s_kh * 4 + ks) * 16);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0, 0, 0, 0);
        q_frag[ks][v * 4 + 0] = static_cast<_Float16>(f.x * kQScale);
        q_frag[ks][v * 4 + 1] = static_cast<_Float16>(f.y * kQScale);
        q_frag[ks][v * 4 + 2] = static_cast<_Float16>(f.z * kQScale);
        q_frag[ks][v * 4 + 3] = static_cast<_Float16>(f.w * kQScale);
      }
    }
  }
  for (std::uint32_t i = tid; i < 64 * 16; i += 256) {
    const std::uint32_t rr = i >> 4;
    const std::uint32_t d = i & 15;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    float v = 0.0F;
    if (hig < 3u) {
      v = r[(static_cast<std::size_t>(t) * 24 + kv_head * 3 + hig) * 16 + d];
    }
    r_lds[rr][d] = v;
  }
  for (std::uint32_t rr = tid; rr < 64; rr += 256) {
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const std::uint32_t p = start_pos + t;
    w_row_hig[rr] = hig;
    w_row_t[rr] = t;
    w_row_p[rr] = p;
    w_row_wb[rr] = (window == 0 || p + 1 <= window) ? 0 : p + 1 - window;
  }
  const bool rb_consec =
      (row_base + s_rb * 16) / batch_size ==
      (row_base + s_rb * 16 + 15) / batch_size;

  const std::uint32_t context_end = start_pos + batch_size;
  const std::uint32_t first_head = row_base / batch_size;
  const std::uint32_t last_head = (row_base + 63) / batch_size;
  const std::uint32_t t_min =
      last_head != first_head ? 0 : row_base % batch_size;
  const std::uint32_t t_max =
      last_head != first_head ? batch_size - 1 : (row_base + 63) % batch_size;
  const std::uint32_t p_lo = start_pos + t_min;
  const std::uint32_t p_hi = start_pos + t_max;
  const std::uint32_t loop_end =
      p_hi + 1u < context_end ? p_hi + 1u : context_end;
  std::uint32_t loop_begin = 0;
  if (window != 0) {
    const std::uint32_t wbegin = p_lo + 1 <= window ? 0 : p_lo + 1 - window;
    loop_begin = wbegin & ~31u;
  }

  const std::uint32_t k_key = tid >> 3;
  const std::uint32_t k_d0 = (tid & 7) * 16;
  const std::uint32_t v_key = tid & 31;
  const std::uint32_t v_d0 = (tid >> 5) * 16;
  const auto load_k = [&](std::uint32_t key_start, int bank, uint4* dst) {
    const std::uint32_t phys = w_phys[bank][k_key];
    const bool ok = key_start + k_key < context_end;
    const auto* src = k_planes + (static_cast<std::size_t>(kv_head) *
                                      plane_rows +
                                  phys) *
                                     128 +
                      k_d0;
    dst[0] = ok ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0u, 0u, 0u, 0u);
    dst[1] = ok ? *reinterpret_cast<const uint4*>(src + 8)
                : make_uint4(0u, 0u, 0u, 0u);
  };
  const auto load_v = [&](std::uint32_t key_start, int bank, uint4* dst) {
    const std::uint32_t phys = w_phys[bank][v_key];
    const bool ok = key_start + v_key < context_end;
    const auto* src = v_planes + (static_cast<std::size_t>(kv_head) *
                                      plane_rows +
                                  phys) *
                                     128 +
                      v_d0;
    dst[0] = ok ? *reinterpret_cast<const uint4*>(src)
                : make_uint4(0u, 0u, 0u, 0u);
    dst[1] = ok ? *reinterpret_cast<const uint4*>(src + 8)
                : make_uint4(0u, 0u, 0u, 0u);
  };

  if (tid < 32) {
    w_phys[0][tid] =
        ring != 0 ? (loop_begin + tid) % plane_rows : loop_begin + tid;
  }
  __syncthreads();
  uint4 k_cur[2], v_cur[2];
  uint4 k_pre[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  uint4 v_pre[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  load_k(loop_begin, 0, k_cur);
  load_v(loop_begin, 0, v_cur);

  v8f o_acc[4] = {};
  float running_max = -INFINITY;
  float running_sum = 0.0F;
  int bank = 0;
  constexpr float kLog2e = 1.4426950408889634F;
  constexpr float kScoreScale =
      kFastExp ? 1.4142135623730951F * kLog2e : 1.4142135623730951F;
  constexpr float kBandScale = kFastExp ? kLog2e : 1.0F;
  const auto exp_fn = [](float x) {
    return kFastExp ? exp2f(x) : expf(x);
  };

  for (std::uint32_t key_start = loop_begin; key_start < loop_end;
       key_start += 32) {
    const std::uint32_t next_start = key_start + 32;
    const bool has_next = next_start < loop_end;
    const int nbank = bank ^ 1;
    if (has_next && tid < 32) {
      w_phys[nbank][tid] =
          ring != 0 ? (next_start + tid) % plane_rows : next_start + tid;
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(&k_lds[k_key][k_d0]) = k_cur[0];
    *reinterpret_cast<uint4*>(&k_lds[k_key][k_d0 + 8]) = k_cur[1];
    {
      const __half* hp0 = reinterpret_cast<const __half*>(&v_cur[0]);
      const __half* hp1 = reinterpret_cast<const __half*>(&v_cur[1]);
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        vt_lds[v_d0 + e][v_key] = hp0[e];
        vt_lds[v_d0 + 8 + e][v_key] = hp1[e];
      }
    }
    __syncthreads();
    if (has_next) {
      load_k(next_start, nbank, k_pre);
      load_v(next_start, nbank, v_pre);
    }

    if constexpr (kMmaBand) {
      if (s_kh == 0) {
        const int cmin = static_cast<int>(w_row_p[s_rb * 16]) -
                         static_cast<int>(key_start) - 31;
        const bool on = rb_consec && cmin < static_cast<int>(extent) &&
                        cmin + 47 >= 0;
        if (lane == 0) {
          g_on[s_rb] = on ? 1 : 0;
          g_cmin[s_rb] = cmin;
        }
        if (on) {
          v16h rf;
          const auto* rp =
              reinterpret_cast<const float4*>(&r_lds[s_rb * 16 + sub][0]);
#pragma unroll
          for (std::uint32_t v = 0; v < 4; ++v) {
            const float4 f = rp[v];
            rf[v * 4 + 0] = static_cast<_Float16>(f.x);
            rf[v * 4 + 1] = static_cast<_Float16>(f.y);
            rf[v * 4 + 2] = static_cast<_Float16>(f.z);
            rf[v * 4 + 3] = static_cast<_Float16>(f.w);
          }
#pragma unroll
          for (std::uint32_t qq = 0; qq < 3; ++qq) {
            v16h bf = {};
            const int cell = cmin + static_cast<int>(qq * 16 + sub);
            if (cell >= 0 && cell < static_cast<int>(extent)) {
              bf = Inkling2LoadFrag(bias16 +
                                    static_cast<std::size_t>(cell) * 16);
            }
            v8f z = {};
            const v8f g = Inkling2Wmma(rf, bf, z);
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              g_lds[s_rb][2 * i + half][qq * 16 + sub] = g[i];
            }
          }
        }
      }
    }

#pragma unroll
    for (std::uint32_t hh = 0; hh < 2; ++hh) {
      v8f acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < 4; ++ks) {
        acc = Inkling2Wmma(
            q_frag[ks],
            Inkling2LoadFrag(&k_lds[hh * 16 + sub][(s_kh * 4 + ks) * 16]),
            acc);
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_rb][2 * i + half][hh * 16 + sub] =
            acc[i] * kScoreScale;
      }
    }
    __syncthreads();

    {
      const std::uint32_t rg = tid >> 2;
      const std::uint32_t seg = tid & 3;
      const std::uint32_t rb = rg >> 4;
      const std::uint32_t row = rg & 15;
      const bool live = w_row_hig[rg] < 3u;
      const std::uint32_t p = w_row_p[rg];
      const std::uint32_t wb = w_row_wb[rg];
      const bool use_g = kMmaBand && g_on[rb] != 0;
      const int cmin = kMmaBand ? g_cmin[rb] : 0;
      float vals[8];
      float part_max = -INFINITY;
#pragma unroll
      for (std::uint32_t m = 0; m < 8; ++m) {
        const std::uint32_t col = seg * 8 + m;
        const std::uint32_t kp = key_start + col;
        const bool valid =
            live && kp <= p && kp < context_end && kp >= wb;
        float s = -INFINITY;
        if (valid) {
          s = s_lds[0][rb][row][col] + s_lds[1][rb][row][col];
          const std::uint32_t cell = p - kp;
          if (cell < extent) {
            if (use_g) {
              s += g_lds[rb][row][static_cast<int>(cell) - cmin] *
                   kBandScale;
            } else {
              float dot = 0.0F;
              const float* bcol = bias + static_cast<std::size_t>(cell) * 16;
#pragma unroll
              for (std::uint32_t d = 0; d < 16; ++d) {
                dot = fmaf(bcol[d], r_lds[rg][d], dot);
              }
              s += dot * kBandScale;
            }
          }
        }
        vals[m] = s;
        part_max = fmaxf(part_max, s);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < 4; off <<= 1) {
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      }
      const float prev = running_max;
      const float nm = fmaxf(prev, part_max);
      const float prior = isfinite(prev) ? exp_fn(prev - nm) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < 8; ++m) {
        const float w = isfinite(vals[m]) ? exp_fn(vals[m] - nm) : 0.0F;
        part_sum += w;
        p_lds[rg][seg * 8 + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < 4; off <<= 1) {
        part_sum += __shfl_xor(part_sum, off);
      }
      running_max = nm;
      running_sum = running_sum * prior + part_sum;
      if (seg == 0) {
        row_scale[rg] = prior;
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t rb = 0; rb < 4; ++rb) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        o_acc[rb][i] *= row_scale[rb * 16 + 2 * i + half];
      }
    }
    {
      const v16h vf0 = Inkling2LoadFrag(&vt_lds[wave * 16 + sub][0]);
      const v16h vf1 = Inkling2LoadFrag(&vt_lds[wave * 16 + sub][16]);
#pragma unroll
      for (std::uint32_t rb = 0; rb < 4; ++rb) {
        o_acc[rb] = Inkling2Wmma(
            Inkling2LoadFrag(&p_lds[rb * 16 + sub][0]), vf0, o_acc[rb]);
        o_acc[rb] = Inkling2Wmma(
            Inkling2LoadFrag(&p_lds[rb * 16 + sub][16]), vf1, o_acc[rb]);
      }
    }
    k_cur[0] = k_pre[0];
    k_cur[1] = k_pre[1];
    v_cur[0] = v_pre[0];
    v_cur[1] = v_pre[1];
    bank = nbank;
  }

  if ((tid & 3) == 0) {
    row_max[tid >> 2] = running_max;
    row_sum[tid >> 2] = running_sum;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t rb = 0; rb < 4; ++rb) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t grb = rb * 16 + 2 * i + half;
      const std::uint32_t hig = w_row_hig[grb];
      if (hig >= 3u) {
        continue;
      }
      const std::uint32_t t = w_row_t[grb];
      const std::uint32_t h = kv_head * 3 + hig;
      const float sink = sinks[static_cast<std::size_t>(t) * 24 + h];
      const float denom =
          row_sum[grb] +
          (isfinite(row_max[grb])
               ? exp_fn((kFastExp ? sink * kLog2e : sink) - row_max[grb])
               : 0.0F);
      out[(static_cast<std::size_t>(t) * 24 + h) * 128 + wave * 16 + sub] =
          denom > 0.0F ? o_acc[rb][i] / denom : 0.0F;
    }
  }
}

// ---- V5 prototype: wave-owned rows, register softmax, Q from LDS ----
// 128 rows per block; wave w owns rows 16w..16w+15 for S, softmax and PV.
// S never leaves fragment registers; P handoff is wave-private LDS with a
// syncwarp. Q is staged once as f16 in LDS and streamed one 16-dim step
// at a time (no persistent Q fragments); o_acc[8] and the softmax state
// live in registers. 16-key tiles, separate K / transposed-V LDS tiles,
// 2 block barriers per tile. Softmax uses exp2f with log2(e) folded into
// the score and band scales. kMmaBand forms G = R * Bias^T (32 cells)
// per wave into f16 LDS; the gather is one LDS read per pair. Masked
// keys take the plain P = 0 path.
template <bool kMmaBand>
__launch_bounds__(256, 1) __global__ void InkAttnV5Kernel(
    const float* __restrict__ q, const __half* __restrict__ k_planes,
    const __half* __restrict__ v_planes, const float* __restrict__ r,
    const float* __restrict__ bias, const __half* __restrict__ bias16,
    const float* __restrict__ sinks, float* __restrict__ out,
    std::uint32_t start_pos, std::uint32_t batch_size,
    std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
    std::uint32_t extent) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4u;
  const std::uint32_t kv_head = blockIdx.y;
  const std::uint32_t row_base = blockIdx.x * 128u;
  if (row_base >= 3u * batch_size) {
    return;
  }

  __shared__ __half q_lds[128][136];
  __shared__ __half k_lds[16][136];
  __shared__ __half vt_lds[128][24];
  __shared__ __half p_lds[8][16][24];
  __shared__ __half r_lds[128][16];
  __shared__ __half g_lds[8][16][32];
  __shared__ std::uint32_t w_phys[2][16];
  __shared__ std::uint32_t w_row_p[128];
  __shared__ std::uint32_t w_row_wb[128];

  // Stage Q (f16, scaled) and R (f16) once.
  for (std::uint32_t u = tid; u < 128 * 32; u += 256) {
    const std::uint32_t rr = u >> 5;
    const std::uint32_t d = (u & 31) * 4;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    float4 f = make_float4(0, 0, 0, 0);
    if (hig < 3u) {
      f = *reinterpret_cast<const float4*>(
          q + (static_cast<std::size_t>(t) * 24 + kv_head * 3 + hig) * 128 +
          d);
    }
    __half h4[4] = {static_cast<__half>(f.x * 0.0625F),
                    static_cast<__half>(f.y * 0.0625F),
                    static_cast<__half>(f.z * 0.0625F),
                    static_cast<__half>(f.w * 0.0625F)};
    *reinterpret_cast<uint2*>(&q_lds[rr][d]) =
        *reinterpret_cast<const uint2*>(h4);
  }
  for (std::uint32_t i = tid; i < 128 * 16; i += 256) {
    const std::uint32_t rr = i >> 4;
    const std::uint32_t d = i & 15;
    const std::uint32_t gr = row_base + rr;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    float v = 0.0F;
    if (hig < 3u) {
      v = r[(static_cast<std::size_t>(t) * 24 + kv_head * 3 + hig) * 16 + d];
    }
    r_lds[rr][d] = static_cast<__half>(v);
  }

  for (std::uint32_t rr = tid; rr < 128; rr += 256) {
    const std::uint32_t p = start_pos + (row_base + rr) % batch_size;
    w_row_p[rr] = p;
    w_row_wb[rr] = (window == 0 || p + 1 <= window) ? 0 : p + 1 - window;
  }
  std::uint32_t live_mask = 0;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    if (row_base + wave * 16 + 2 * i + half < 3u * batch_size) {
      live_mask |= 1u << i;
    }
  }
  const bool wave_consec = (row_base + wave * 16) / batch_size ==
                           (row_base + wave * 16 + 15) / batch_size;
  const std::int64_t wave_p0 =
      start_pos + (row_base + wave * 16) % batch_size;

  const std::uint32_t context_end = start_pos + batch_size;
  const std::uint32_t first_head = row_base / batch_size;
  const std::uint32_t last_head = (row_base + 127) / batch_size;
  const std::uint32_t t_min =
      last_head != first_head ? 0 : row_base % batch_size;
  const std::uint32_t t_max =
      last_head != first_head ? batch_size - 1 : (row_base + 127) % batch_size;
  const std::uint32_t p_lo = start_pos + t_min;
  const std::uint32_t p_hi = start_pos + t_max;
  const std::uint32_t loop_end =
      p_hi + 1u < context_end ? p_hi + 1u : context_end;
  std::uint32_t loop_begin = 0;
  if (window != 0) {
    const std::uint32_t wbegin = p_lo + 1 <= window ? 0 : p_lo + 1 - window;
    loop_begin = wbegin & ~15u;
  }

  const std::uint32_t k_key = tid >> 4;
  const std::uint32_t k_d0 = (tid & 15) * 8;
  const std::uint32_t v_key = tid & 15;
  const std::uint32_t v_d0 = (tid >> 4) * 8;
  const auto load_kv = [&](std::uint32_t key_start, int bank, uint4& kd,
                           uint4& vd) {
    const bool kok = key_start + k_key < context_end;
    const auto* ksrc = k_planes + (static_cast<std::size_t>(kv_head) *
                                       plane_rows +
                                   w_phys[bank][k_key]) *
                                      128 +
                       k_d0;
    kd = kok ? *reinterpret_cast<const uint4*>(ksrc)
             : make_uint4(0u, 0u, 0u, 0u);
    const bool vok = key_start + v_key < context_end;
    const auto* vsrc = v_planes + (static_cast<std::size_t>(kv_head) *
                                       plane_rows +
                                   w_phys[bank][v_key]) *
                                      128 +
                       v_d0;
    vd = vok ? *reinterpret_cast<const uint4*>(vsrc)
             : make_uint4(0u, 0u, 0u, 0u);
  };

  if (tid < 16) {
    w_phys[0][tid] =
        ring != 0 ? (loop_begin + tid) % plane_rows : loop_begin + tid;
  }
  __syncthreads();
  uint4 k_cur, v_cur;
  uint4 k_pre = make_uint4(0u, 0u, 0u, 0u);
  uint4 v_pre = make_uint4(0u, 0u, 0u, 0u);
  load_kv(loop_begin, 0, k_cur, v_cur);

  v8f o_acc[8] = {};
  float rm[8], rs[8];
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    rm[i] = -INFINITY;
    rs[i] = 0.0F;
  }
  int bank = 0;
  constexpr float kLog2e = 1.4426950408889634F;
  constexpr float kScale2 = 1.4142135623730951F * kLog2e;

  for (std::uint32_t key_start = loop_begin; key_start < loop_end;
       key_start += 16) {
    const std::uint32_t next_start = key_start + 16;
    const bool has_next = next_start < loop_end;
    const int nbank = bank ^ 1;
    if (has_next && tid < 16) {
      w_phys[nbank][tid] =
          ring != 0 ? (next_start + tid) % plane_rows : next_start + tid;
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(&k_lds[k_key][k_d0]) = k_cur;
    {
      const __half* hp = reinterpret_cast<const __half*>(&v_cur);
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        vt_lds[v_d0 + e][v_key] = hp[e];
      }
    }
    __syncthreads();
    if (has_next) {
      load_kv(next_start, nbank, k_pre, v_pre);
    }

    bool use_g = false;
    if constexpr (kMmaBand) {
      if (wave_consec) {
        const std::int64_t cmin =
            wave_p0 - static_cast<std::int64_t>(key_start) - 15;
        use_g = cmin < static_cast<std::int64_t>(extent) && cmin + 31 >= 0;
        if (use_g) {
          const v16h rf = Inkling2LoadFrag(&r_lds[wave * 16 + sub][0]);
#pragma unroll
          for (std::uint32_t qq = 0; qq < 2; ++qq) {
            v16h bf = {};
            const std::int64_t cell = cmin + qq * 16 + sub;
            if (cell >= 0 && cell < static_cast<std::int64_t>(extent)) {
              bf = Inkling2LoadFrag(bias16 +
                                    static_cast<std::size_t>(cell) * 16);
            }
            v8f z = {};
            const v8f g = Inkling2Wmma(rf, bf, z);
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              g_lds[wave][2 * i + half][qq * 16 + sub] =
                  static_cast<__half>(g[i]);
            }
          }
          __syncwarp();
        }
      }
    }

    v8f acc = {};
#pragma unroll
    for (std::uint32_t ks = 0; ks < 8; ++ks) {
      const v16h qf = Inkling2LoadFrag(&q_lds[wave * 16 + sub][ks * 16]);
      const v16h kf = Inkling2LoadFrag(&k_lds[sub][ks * 16]);
      acc = Inkling2Wmma(qf, kf, acc);
      __builtin_amdgcn_sched_barrier(0);
    }

    const std::uint32_t kp = key_start + sub;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t R = 2 * i + half;
      const std::uint32_t p = w_row_p[wave * 16 + R];
      const std::uint32_t wb = w_row_wb[wave * 16 + R];
      const bool valid = ((live_mask >> i) & 1u) && kp <= p &&
                         kp < context_end && kp >= wb;
      float s = -INFINITY;
      if (valid) {
        s = acc[i] * kScale2;
        const std::uint32_t cell = p - kp;
        if (cell < extent) {
          if (use_g) {
            s += __half2float(g_lds[wave][R][R - sub + 15]) * kLog2e;
          } else {
            float dot = 0.0F;
            const float* bcol = bias + static_cast<std::size_t>(cell) * 16;
#pragma unroll
            for (std::uint32_t d = 0; d < 16; ++d) {
              dot = fmaf(bcol[d],
                         __half2float(r_lds[wave * 16 + R][d]), dot);
            }
            s += dot * kLog2e;
          }
        }
      }
      float m = s;
#pragma unroll
      for (std::uint32_t off = 1; off < 16; off <<= 1) {
        m = fmaxf(m, __shfl_xor(m, static_cast<int>(off), 16));
      }
      const float prev = rm[i];
      const float nm = prev > m ? prev : m;
      const float ps = isfinite(prev) ? exp2f(prev - nm) : 0.0F;
#pragma unroll
      for (std::uint32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt][i] *= ps;
      }
      const float w = isfinite(s) ? exp2f(s - nm) : 0.0F;
      float psum = w;
#pragma unroll
      for (std::uint32_t off = 1; off < 16; off <<= 1) {
        psum += __shfl_xor(psum, static_cast<int>(off), 16);
      }
      rm[i] = nm;
      rs[i] = rs[i] * ps + psum;
      p_lds[wave][R][sub] = static_cast<__half>(w);
    }
    __syncwarp();

    {
      const v16h pf = Inkling2LoadFrag(&p_lds[wave][sub][0]);
#pragma unroll
      for (std::uint32_t dt = 0; dt < 8; ++dt) {
        o_acc[dt] = Inkling2Wmma(
            pf, Inkling2LoadFrag(&vt_lds[dt * 16 + sub][0]), o_acc[dt]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    k_cur = k_pre;
    v_cur = v_pre;
    bank = nbank;
  }

#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    if (!((live_mask >> i) & 1u)) {
      continue;
    }
    const std::uint32_t gr = row_base + wave * 16 + 2 * i + half;
    const std::uint32_t hig = gr / batch_size;
    const std::uint32_t t = gr % batch_size;
    const std::uint32_t h = kv_head * 3 + hig;
    const float sink = sinks[static_cast<std::size_t>(t) * 24 + h];
    const float denom =
        rs[i] + (isfinite(rm[i]) ? exp2f(sink * kLog2e - rm[i]) : 0.0F);
    float* dst = out + (static_cast<std::size_t>(t) * 24 + h) * 128;
#pragma unroll
    for (std::uint32_t dt = 0; dt < 8; ++dt) {
      dst[dt * 16 + sub] = denom > 0.0F ? o_acc[dt][i] / denom : 0.0F;
    }
  }
}

// Launch one mode by name. Returns false for an unknown mode.
bool LaunchMode(const char* mode, const Buffers& b, const Shape& s,
                float* out, hipStream_t stream) {
  const std::uint32_t row_tiles = (3 * s.T + 63) / 64;
  const dim3 grid(row_tiles, kKvHeads);
  const dim3 block256(256);
  const dim3 block128(128);
  const std::string m = mode;
  if (m == "ref") {
    Inkling2WmmaPrefillKernel<true, 0, 0, 0><<<grid, block256, 0, stream>>>(
        b.q, b.kh, b.vh, b.r, b.bias, nullptr, b.sinks, out, s.pos0, s.T,
        s.plane_rows, s.ring, s.window, kExtent);
  } else if (m == "today") {  // candidate env: FASTEDGE rides kProbe 3
    Inkling2WmmaPrefillKernel<true, 3, 0, 0><<<grid, block256, 0, stream>>>(
        b.q, b.kh, b.vh, b.r, b.bias, nullptr, b.sinks, out, s.pos0, s.T,
        s.plane_rows, s.ring, s.window, kExtent);
  } else if (m == "noband") {
    Inkling2WmmaPrefillKernel<true, 1, 0, 0><<<grid, block256, 0, stream>>>(
        b.q, b.kh, b.vh, b.r, b.bias, nullptr, b.sinks, out, s.pos0, s.T,
        s.plane_rows, s.ring, s.window, kExtent);
  } else if (m == "nopv") {
    Inkling2WmmaPrefillKernel<true, 2, 0, 0><<<grid, block256, 0, stream>>>(
        b.q, b.kh, b.vh, b.r, b.bias, nullptr, b.sinks, out, s.pos0, s.T,
        s.plane_rows, s.ring, s.window, kExtent);
  } else if (m == "bandmma") {
    Inkling2WmmaPrefillKernel<true, 3, 1, 0><<<grid, block256, 0, stream>>>(
        b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
        s.plane_rows, s.ring, s.window, kExtent);
  } else if (m == "fa1") {
    Inkling2WmmaPrefillFaKernel<true><<<grid, block128, 0, stream>>>(
        b.q, b.kh, b.vh, b.r, b.bias, b.sinks, out, s.pos0, s.T, s.plane_rows,
        s.ring, s.window, kExtent);
  } else if (m == "fa2") {
    Inkling2WmmaPrefillFa2Kernel<true><<<grid, block128, 0, stream>>>(
        b.q, b.kh, b.vh, b.r, b.bias, b.sinks, out, s.pos0, s.T, s.plane_rows,
        s.ring, s.window, kExtent);
  } else if (m == "v3" || m == "v3s") {
    const dim3 grid128((3 * s.T + 127) / 128, kKvHeads);
    if (m == "v3") {
      InkAttnV3Kernel<true><<<grid128, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else {
      InkAttnV3Kernel<false><<<grid128, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    }
  } else if (m == "v4" || m == "v4e" || m == "v4b" || m == "v4be") {
    if (m == "v4") {
      InkAttnV4Kernel<false, false><<<grid, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else if (m == "v4e") {
      InkAttnV4Kernel<false, true><<<grid, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else if (m == "v4b") {
      InkAttnV4Kernel<true, false><<<grid, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else {
      InkAttnV4Kernel<true, true><<<grid, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    }
  } else if (m == "v5" || m == "v5b") {
    const dim3 grid128((3 * s.T + 127) / 128, kKvHeads);
    if (m == "v5") {
      InkAttnV5Kernel<false><<<grid128, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else {
      InkAttnV5Kernel<true><<<grid128, block256, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    }
  } else if (m == "v6" || m == "v6n" || m == "v6s" || m == "v7" ||
             m == "v7s") {
    const dim3 grid32((3 * s.T + 31) / 32, kKvHeads);
    if (m == "v6") {
      InkAttnV6Kernel<true, 4><<<grid32, block128, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else if (m == "v6n") {
      InkAttnV6Kernel<true, 1><<<grid32, block128, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else if (m == "v6s") {
      InkAttnV6Kernel<false, 4><<<grid32, block128, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else if (m == "v7") {
      InkAttnV6Kernel<true, 5><<<grid32, block128, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    } else {
      InkAttnV6Kernel<false, 5><<<grid32, block128, 0, stream>>>(
          b.q, b.kh, b.vh, b.r, b.bias, b.bias16, b.sinks, out, s.pos0, s.T,
          s.plane_rows, s.ring, s.window, kExtent);
    }
  } else {
    return false;
  }
  Check(hipGetLastError(), mode);
  return true;
}

double TimeMode(const char* mode, const Buffers& b, const Shape& s,
                bool cold, hipStream_t stream) {
  hipEvent_t e0 = nullptr, e1 = nullptr;
  Check(hipEventCreate(&e0), "ev0");
  Check(hipEventCreate(&e1), "ev1");
  double us = 0.0;
  if (cold) {
    constexpr int kReps = 7;
    double total_ms = 0.0;
    for (int i = 0; i < kReps; ++i) {
      Check(hipMemsetAsync(b.flush, 0x5A, 768ull << 20, stream), "flush");
      Check(hipEventRecord(e0, stream), "rec0");
      LaunchMode(mode, b, s, b.out, stream);
      Check(hipEventRecord(e1, stream), "rec1");
      Check(hipEventSynchronize(e1), "sync1");
      float ms = 0.0F;
      Check(hipEventElapsedTime(&ms, e0, e1), "elapsed");
      total_ms += ms;
    }
    us = total_ms * 1000.0 / kReps;
  } else {
    for (int i = 0; i < 3; ++i) LaunchMode(mode, b, s, b.out, stream);
    Check(hipStreamSynchronize(stream), "warm sync");
    constexpr int kReps = 20;
    Check(hipEventRecord(e0, stream), "rec0");
    for (int i = 0; i < kReps; ++i) LaunchMode(mode, b, s, b.out, stream);
    Check(hipEventRecord(e1, stream), "rec1");
    Check(hipEventSynchronize(e1), "sync1");
    float ms = 0.0F;
    Check(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    us = static_cast<double>(ms) * 1000.0 / kReps;
  }
  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
  return us;
}

void PrintOcc(const char* mode, const void* fn, int block) {
  hipFuncAttributes attr{};
  int blocks = -1;
  if (hipFuncGetAttributes(&attr, fn) == hipSuccess &&
      hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, block, 0) ==
          hipSuccess) {
    std::printf(
        "OCC mode=%-8s regs=%d local=%zu shared=%zu blocks_per_cu=%d "
        "block=%d\n",
        mode, attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes,
        blocks, block);
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string modes_csv = argc > 1 ? argv[1] : "";
  const std::string shapes_csv = argc > 2 ? argv[2] : "";
  const bool cold = argc > 3 && std::strchr(argv[3], 'c') != nullptr;

  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0) {
    std::fprintf(stderr, "FAIL no HIP device\n");
    return 1;
  }
  {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
      std::printf("DEVICE %s cus=%d lds_block=%zu warp=%d\n", prop.name,
                  prop.multiProcessorCount, prop.sharedMemPerBlock,
                  prop.warpSize);
    }
  }
  hipStream_t stream = nullptr;

  const Shape shapes[] = {
      {"f0", 0, 0, 0, kT},
      {"f8k", 8192, 0, 0, 8192 + kT},
      {"f30k", 30720, 0, 0, 30720 + kT},
      {"w0", 0, kWindow, 1, kWindow + kT},
      {"w8k", 8192, kWindow, 1, kWindow + kT},
      {"w30k", 30720, kWindow, 1, kWindow + kT},
      // Cache-resident-K/V probes: ring with a tiny plane and a window
      // wider than the context sweeps the same keys as the matching full
      // shape, but every K/V row aliases into 1024 plane rows.
      {"r8k", 8192, 20000, 1, 1024},
      {"r30k", 30720, 40000, 1, 1024},
      {"r30k4k", 30720, 40000, 1, 4096},
      {"t512f30k", 30720, 0, 0, 30720 + kT, 512},
      {"t1024f30k", 30720, 0, 0, 30720 + kT, 1024},
  };
  const char* modes[] = {"ref",  "today", "noband", "nopv", "bandmma",
                         "fa1",  "fa2",   "v3",     "v3s",  "v4",
                         "v4e",  "v4b",   "v4be",   "v5",   "v5b",
                         "v6",   "v6n",   "v6s",    "v7",    "v7s"};

  if (Want(modes_csv, "today")) {
    PrintOcc("today",
             reinterpret_cast<const void*>(
                 Inkling2WmmaPrefillKernel<true, 3, 0, 0>),
             256);
  }
  if (Want(modes_csv, "v6")) {
    PrintOcc("v6",
             reinterpret_cast<const void*>(InkAttnV6Kernel<true, 4>), 128);
  }
  if (Want(modes_csv, "v6n")) {
    PrintOcc("v6n",
             reinterpret_cast<const void*>(InkAttnV6Kernel<true, 1>), 128);
  }
  if (Want(modes_csv, "v6s")) {
    PrintOcc("v6s",
             reinterpret_cast<const void*>(InkAttnV6Kernel<false, 4>),
             128);
  }
  if (Want(modes_csv, "v7")) {
    PrintOcc("v7",
             reinterpret_cast<const void*>(InkAttnV6Kernel<true, 5>), 128);
  }
  if (Want(modes_csv, "v7s")) {
    PrintOcc("v7s",
             reinterpret_cast<const void*>(InkAttnV6Kernel<false, 5>),
             128);
  }

  std::mt19937 rng(0x1A2B3Cu);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  const std::size_t q_elems =
      static_cast<std::size_t>(kT) * kHeads * kDim;
  const std::size_t r_elems = static_cast<std::size_t>(kT) * kHeads * 16;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * 16;
  const std::size_t sink_elems = static_cast<std::size_t>(kT) * kHeads;

  Buffers b;
  Check(hipMalloc(&b.q, q_elems * 4), "q");
  Check(hipMalloc(&b.r, r_elems * 4), "r");
  Check(hipMalloc(&b.bias, bias_elems * 4), "bias");
  Check(hipMalloc(&b.sinks, sink_elems * 4), "sinks");
  Check(hipMalloc(&b.out, q_elems * 4), "out");
  Check(hipMalloc(&b.ref, q_elems * 4), "ref");
  Check(hipMalloc(&b.bias16, bias_elems * 2), "bias16");
  Check(hipMalloc(&b.flush, 768ull << 20), "flushbuf");
  {
    std::vector<float> h(q_elems);
    for (float& v : h) v = dist(rng);
    Check(hipMemcpy(b.q, h.data(), q_elems * 4, hipMemcpyHostToDevice), "cq");
    h.assign(r_elems, 0.0F);
    for (float& v : h) v = dist(rng);
    Check(hipMemcpy(b.r, h.data(), r_elems * 4, hipMemcpyHostToDevice), "cr");
    h.assign(bias_elems, 0.0F);
    for (float& v : h) v = dist(rng);
    Check(hipMemcpy(b.bias, h.data(), bias_elems * 4, hipMemcpyHostToDevice),
          "cb");
    h.assign(sink_elems, 0.0F);
    for (float& v : h) v = dist(rng);
    Check(hipMemcpy(b.sinks, h.data(), sink_elems * 4, hipMemcpyHostToDevice),
          "cs");
  }
  Inkling2BiasF16ConvertKernel<<<64, 256, 0, stream>>>(b.bias, b.bias16);
  Check(hipGetLastError(), "bias16 convert");

  for (const Shape& s : shapes) {
    if (!Want(shapes_csv, s.id)) continue;
    const std::size_t plane_elems =
        static_cast<std::size_t>(kKvHeads) * s.plane_rows * kDim;
    Check(hipMalloc(&b.kh, plane_elems * 2), "kh");
    Check(hipMalloc(&b.vh, plane_elems * 2), "vh");
    {
      std::vector<__half> h(plane_elems);
      for (__half& v : h) v = __float2half(dist(rng));
      Check(hipMemcpy(b.kh, h.data(), plane_elems * 2,
                      hipMemcpyHostToDevice), "ckh");
      for (__half& v : h) v = __float2half(dist(rng));
      Check(hipMemcpy(b.vh, h.data(), plane_elems * 2,
                      hipMemcpyHostToDevice), "cvh");
    }
    // Reference output for this shape.
    LaunchMode("ref", b, s, b.ref, stream);
    Check(hipStreamSynchronize(stream), "ref sync");
    std::vector<float> ref_h(q_elems);
    Check(hipMemcpy(ref_h.data(), b.ref, q_elems * 4,
                    hipMemcpyDeviceToHost), "copy ref");
    const double tflop = UsefulTflop(s);

    for (const char* mode : modes) {
      if (!Want(modes_csv, mode)) continue;
      if (!LaunchMode(mode, b, s, b.out, stream)) continue;
      Check(hipStreamSynchronize(stream), "mode sync");
      std::vector<float> got_h(q_elems);
      Check(hipMemcpy(got_h.data(), b.out, q_elems * 4,
                      hipMemcpyDeviceToHost), "copy got");
      double max_abs = 0.0;
      std::size_t n_nan = 0;
      const std::size_t cmp_elems =
          static_cast<std::size_t>(s.T) * kHeads * kDim;
      for (std::size_t i = 0; i < cmp_elems; ++i) {
        if (std::isnan(got_h[i])) ++n_nan;
        const double d = std::fabs(static_cast<double>(got_h[i]) -
                                   static_cast<double>(ref_h[i]));
        if (d > max_abs) max_abs = d;
      }
      const double hot_us = TimeMode(mode, b, s, false, stream);
      double cold_us = -1.0;
      if (cold) cold_us = TimeMode(mode, b, s, true, stream);
      std::printf(
          "BENCH mode=%-8s shape=%-5s hot_us=%9.1f cold_us=%9.1f "
          "tflops=%6.2f max_abs=%.3g nan=%zu\n",
          mode, s.id, hot_us, cold_us, tflop / (hot_us * 1e-6), max_abs,
          n_nan);
      std::fflush(stdout);
      if (g_fail) return 1;
    }
    (void)hipFree(b.kh);
    (void)hipFree(b.vh);
    b.kh = b.vh = nullptr;
  }
  return g_fail ? 1 : 0;
}
