// Chunked gated delta-net prompt recurrence. Chunks of 16 rows, F16
// matrix products, F32 state carried in accumulators across chunks.
// Phase timers. Off while the kernel is being brought to zero spills.
#define GDN_WMMA_PROF 0
#include "src/core/amd/wmma.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace superroc::models::qwen38_flash_next::rocm {
namespace {

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.f / (1.f + __expf(-x));
}

__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.f ? x : log1pf(__expf(x));
}

// Pin the argument in a register so each decay site emits the same exp.
__device__ __forceinline__ float ExpOpaque(float x) {
  asm volatile("" : "+v"(x));
  return __expf(x);
}

using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
using v4f = float __attribute__((ext_vector_type(4)));
using v4u = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

// An empty volatile asm that reads and writes v. Volatile asm keeps its
// place relative to the barrier asm, so the producers of v run before
// the barrier and are not sunk below it or into a later block, where
// their LDS operands (loaded above the barrier) would stay live.
__device__ __forceinline__ void Pin(v8f& v) { asm volatile("" : "+v"(v)); }

__device__ __forceinline__ v8f Zero8() {
  return v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

__device__ __forceinline__ __half HalfZero() {
  return __builtin_bit_cast(__half, static_cast<std::uint16_t>(0));
}

// Workgroup barrier for LDS only. Global rows are not read back by
// another wave, so the cache is left alone.
__device__ __forceinline__ void LdsSync() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// A fragment of a row-major F16 matrix: lane l holds row (r0 + l%16),
// 16 halves from column c0. A B fragment of M^T is the same load on M.
__device__ __forceinline__ v16h LoadA(const __half* base, int r0, int c0,
                                      int pitch) {
  const int row = r0 + (static_cast<int>(threadIdx.x) & 15);
  const __half* p = base + row * pitch + c0;
  v16h frag;
  __builtin_memcpy(&frag, p, sizeof(frag));
  return frag;
}

// Accumulator D (element e is row 2e + l/16, column l%16) to a B
// fragment of the same matrix, k along the row. Lane l takes lane
// l^16's packed halves, then interleaves the two parities.
__device__ __forceinline__ unsigned Pack2(float a, float b) {
  const unsigned lo = static_cast<unsigned>(
      __builtin_bit_cast(std::uint16_t, __float2half(a)));
  const unsigned hi = static_cast<unsigned>(
      __builtin_bit_cast(std::uint16_t, __float2half(b)));
  return lo | (hi << 16);
}

__device__ __forceinline__ unsigned PermHalf(unsigned v) {
  return static_cast<unsigned>(__builtin_amdgcn_permlanex16(
      static_cast<int>(v), static_cast<int>(v), 0x76543210,
      static_cast<int>(0xfedcba98u), false, false));
}

__device__ __forceinline__ _Float16 HalfAt(unsigned dw, int hi) {
  const unsigned bits = hi ? (dw >> 16) : (dw & 0xffffu);
  return __builtin_bit_cast(_Float16, static_cast<unsigned short>(bits));
}

__device__ __forceinline__ v16h ToB(v8f d) {
  const int upper = (static_cast<int>(threadIdx.x) >> 4) & 1;
  const unsigned o0 = Pack2(d[0], d[1]);
  const unsigned o1 = Pack2(d[2], d[3]);
  const unsigned o2 = Pack2(d[4], d[5]);
  const unsigned o3 = Pack2(d[6], d[7]);
  const unsigned p0 = PermHalf(o0);
  const unsigned p1 = PermHalf(o1);
  const unsigned p2 = PermHalf(o2);
  const unsigned p3 = PermHalf(o3);
  v16h b;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const unsigned od = e < 2 ? o0 : e < 4 ? o1 : e < 6 ? o2 : o3;
    const unsigned pd = e < 2 ? p0 : e < 4 ? p1 : e < 6 ? p2 : p3;
    const _Float16 o = HalfAt(od, e & 1);
    const _Float16 p = HalfAt(pd, e & 1);
    b[2 * e] = upper ? p : o;
    b[2 * e + 1] = upper ? o : p;
  }
  return b;
}

__device__ __forceinline__ float XorSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor(v, off, 32);
  return v;
}

__device__ __forceinline__ float Lane4(float4 v, int m) {
  return m == 0 ? v.x : m == 1 ? v.y : m == 2 ? v.z : v.w;
}

// Forward substitution keeps one F32 column in named fields so the
// 16 values stay in registers.
struct Col16 {
  float v0, v1, v2, v3, v4, v5, v6, v7;
  float v8, v9, v10, v11, v12, v13, v14, v15;
};

#define COL_SET(C, R, V)                                                   \
  do {                                                                     \
    switch (R) {                                                           \
      case 0:                                                              \
        (C).v0 = (V);                                                      \
        break;                                                             \
      case 1:                                                              \
        (C).v1 = (V);                                                      \
        break;                                                             \
      case 2:                                                              \
        (C).v2 = (V);                                                      \
        break;                                                             \
      case 3:                                                              \
        (C).v3 = (V);                                                      \
        break;                                                             \
      case 4:                                                              \
        (C).v4 = (V);                                                      \
        break;                                                             \
      case 5:                                                              \
        (C).v5 = (V);                                                      \
        break;                                                             \
      case 6:                                                              \
        (C).v6 = (V);                                                      \
        break;                                                             \
      case 7:                                                              \
        (C).v7 = (V);                                                      \
        break;                                                             \
      case 8:                                                              \
        (C).v8 = (V);                                                      \
        break;                                                             \
      case 9:                                                              \
        (C).v9 = (V);                                                      \
        break;                                                             \
      case 10:                                                             \
        (C).v10 = (V);                                                     \
        break;                                                             \
      case 11:                                                             \
        (C).v11 = (V);                                                     \
        break;                                                             \
      case 12:                                                             \
        (C).v12 = (V);                                                     \
        break;                                                             \
      case 13:                                                             \
        (C).v13 = (V);                                                     \
        break;                                                             \
      case 14:                                                             \
        (C).v14 = (V);                                                     \
        break;                                                             \
      default:                                                             \
        (C).v15 = (V);                                                     \
        break;                                                             \
    }                                                                      \
  } while (0)

// 16-byte LDS load. Alignment lets the compiler emit ds_read_b128.
__device__ __forceinline__ v4f DsRead4(const float* p) {
  const float4 v =
      *reinterpret_cast<const float4*>(__builtin_assume_aligned(p, 16));
  return v4f{v.x, v.y, v.z, v.w};
}

__device__ __forceinline__ unsigned PackH(__half a, __half b) {
  const unsigned lo =
      static_cast<unsigned>(__builtin_bit_cast(std::uint16_t, a));
  const unsigned hi =
      static_cast<unsigned>(__builtin_bit_cast(std::uint16_t, b));
  return lo | (hi << 16);
}

// Eight halves as one 16-byte store. The first half is the low bytes.
__device__ __forceinline__ void DsWrite8(__half* dst, __half h0,
                                        __half h1, __half h2, __half h3,
                                        __half h4, __half h5, __half h6,
                                        __half h7) {
  v4u v;
  v[0] = PackH(h0, h1);
  v[1] = PackH(h2, h3);
  v[2] = PackH(h4, h5);
  v[3] = PackH(h6, h7);
  *reinterpret_cast<v4u*>(__builtin_assume_aligned(dst, 16)) = v;
}

// T = (I + A)^-1, one 16x16 unit lower triangle. Lane c owns column c.
// Each A row is loaded (four float4s) before its subtraction chain.
// kAfPitch is 20: 16 live columns plus padding so the next row is
// 16-byte aligned. A stride of 17 is not.
constexpr int kAfPitch = 20;

__device__ __forceinline__ void Solve16(const float* af, __half* tm,
                                        int c) {
  // c is opaque here, so the 16 one-hot starts are not hoisted out of
  // the chunk loop and kept live (or spilled) across it.
  asm volatile("" : "+v"(c));
  Col16 col{};
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float* ap = af + r * kAfPitch;
    const v4f a0 = DsRead4(ap + 0);
    const v4f a1 = DsRead4(ap + 4);
    const v4f a2 = DsRead4(ap + 8);
    const v4f a3 = DsRead4(ap + 12);
    float acc = (r == c) ? 1.f : 0.f;
    if (0 < r) acc -= a0[0] * col.v0;
    if (1 < r) acc -= a0[1] * col.v1;
    if (2 < r) acc -= a0[2] * col.v2;
    if (3 < r) acc -= a0[3] * col.v3;
    if (4 < r) acc -= a1[0] * col.v4;
    if (5 < r) acc -= a1[1] * col.v5;
    if (6 < r) acc -= a1[2] * col.v6;
    if (7 < r) acc -= a1[3] * col.v7;
    if (8 < r) acc -= a2[0] * col.v8;
    if (9 < r) acc -= a2[1] * col.v9;
    if (10 < r) acc -= a2[2] * col.v10;
    if (11 < r) acc -= a2[3] * col.v11;
    if (12 < r) acc -= a3[0] * col.v12;
    if (13 < r) acc -= a3[1] * col.v13;
    if (14 < r) acc -= a3[2] * col.v14;
    COL_SET(col, r, acc);
    tm[r * 24 + c] = __float2half(acc);
  }
}

// s = scale * tile + K^T * b, one 16-key block and one chunk tile.
__device__ __forceinline__ v8f StepTile(v8f tile, int jb, v16h b,
                                        float scale, const __half* kt) {
  v8f s;
#pragma unroll
  for (int e = 0; e < 8; ++e)
    s[e] = tile[e] * scale;
  return Wmma(LoadA(kt, 16 * jb, 0, 24), b, s);
}

// (w o U)[e] = w[2e + l/16] * U[e], then the B fragment.
__device__ __forceinline__ v16h WeightB(const float* w, v8f u) {
  const int half = (static_cast<int>(threadIdx.x) >> 4) & 1;
  v8f p;
#pragma unroll
  for (int e = 0; e < 8; ++e)
    p[e] = w[2 * e + half] * u[e];
  return ToB(p);
}

__device__ __forceinline__ void StoreState(float* dest, int h, int wave,
                                           int lane, int jb, v8f tile) {
  const int val = 16 * wave + (lane & 15);
  const int half = lane >> 4;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int key = 16 * jb + 2 * e + half;
    const std::size_t idx =
        (static_cast<std::size_t>(h) * 128 + val) * 128 + key;
    dest[idx] = tile[e];
  }
}

// One shared buffer. K^/Q~ pitch 136. K^T, T and P pitch 24 (48 B,
// rows 16-byte aligned). A holds 16 live columns; stride 20 keeps
// each row 16-byte aligned for the solve's float4 loads.
struct alignas(16) GdnWmmaLds {
  __half kh16[16][136];
  __half qh16[16][136];
  __half kt16[128][24];
  __half tm16[16][24];
  __half pm16[16][24];
  float af32[16][20];
  float lsum[16];
  float gam[16];
  float wgt[16];
  float bet[16];
  float out[16][128];
};

static_assert(sizeof(GdnWmmaLds) <= 48 * 1024, "lds budget");
static_assert(offsetof(GdnWmmaLds, af32) % 16 == 0, "af align");
static_assert(offsetof(GdnWmmaLds, kt16) % 16 == 0, "kt align");
static_assert(sizeof(GdnWmmaLds::af32[0]) % 16 == 0, "af row");

#if GDN_WMMA_PROF
__device__ int gdn_prof_done[8];

// 100 MHz, 64-bit, shared by every wave. One tick is 10 ns.
__device__ __forceinline__ long long Cyc() {
  return static_cast<long long>(__builtin_amdgcn_s_memrealtime());
}

// WORK is arrival minus the previous leave. WAIT is the barrier.
#define GDN_MARK(WORK, WAIT)                                               \
  do {                                                                     \
    const long long _arrive = Cyc();                                       \
    LdsSync();                                                             \
    const long long _leave = Cyc();                                        \
    if (h == 0) {                                                          \
      (WORK) += _arrive - _mark;                                           \
      (WAIT) += _leave - _arrive;                                          \
    }                                                                      \
    _mark = _leave;                                                        \
  } while (0)
#else
#define GDN_MARK(WORK, WAIT) LdsSync()
#endif

#define GDN_TILES(M)                                                       \
  M(0, st0)                                                                \
  M(1, st1)                                                                \
  M(2, st2)                                                                \
  M(3, st3)                                                                \
  M(4, st4)                                                                \
  M(5, st5)                                                                \
  M(6, st6)                                                                \
  M(7, st7)

__launch_bounds__(256) __global__ void GdnWmmaKernel(
    const float* __restrict__ conv_out, const float* __restrict__ alpha_beta,
    const float* __restrict__ a, const float* __restrict__ dt,
    float* __restrict__ state, float* __restrict__ raw,
    std::uint32_t n_tokens, std::uint32_t k_heads, std::uint32_t v_heads,
    float eps, GdnWmmaEpilogue epilogue) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int half = lane >> 4;
  const int h = static_cast<int>(blockIdx.x);
  const int kh = h % static_cast<int>(k_heads);
  const int channels =
      (2 * static_cast<int>(k_heads) + static_cast<int>(v_heads)) * 128;
  const int val = 16 * wave + (lane & 15);
  const int n_chunks = static_cast<int>((n_tokens + 15u) / 16u);
  const int ntok = static_cast<int>(n_tokens);

  __shared__ GdnWmmaLds lds;
  const __half* kh_p = &lds.kh16[0][0];
  const __half* qh_p = &lds.qh16[0][0];
  const __half* kt_p = &lds.kt16[0][0];
  const __half* tm_p = &lds.tm16[0][0];
  const __half* pm_p = &lds.pm16[0][0];

  v8f st0, st1, st2, st3, st4, st5, st6, st7;
#define GDN_LOAD(JB, ST)                                                   \
  _Pragma("unroll")                                                        \
  for (int e = 0; e < 8; ++e) {                                            \
    const int key = 16 * (JB) + 2 * e + half;                              \
    const std::size_t idx =                                                \
        (static_cast<std::size_t>(h) * 128 + val) * 128 + key;             \
    (ST)[e] = state[idx];                                                  \
  }
  GDN_TILES(GDN_LOAD)
#undef GDN_LOAD

  // A chunk's q, k, v and gates are loaded in phase 4 of the chunk before
  // it, so that phase 1 does not wait on memory. v stays until Y~ in phase
  // 4; the next chunk reuses that register.
  const float* vrow =
      conv_out + (2 * static_cast<std::size_t>(k_heads) + h) * 128 + val;
  float4 q0, q1, k0, k1;
  float pref_a = 0.f;
  float pref_b = 0.f;
  v8f vv;
#define LOAD_QK_ROW(DSTQ, DSTK, BASE, ROW)                                 \
  do {                                                                     \
    const int _tok = (BASE) + 2 * wave + (ROW);                           \
    float4 _q = {0.f, 0.f, 0.f, 0.f};                                      \
    float4 _k = {0.f, 0.f, 0.f, 0.f};                                      \
    if (_tok < ntok) {                                                     \
      const float* _rp =                                                   \
          conv_out + static_cast<std::size_t>(_tok) * channels;            \
      _q = *reinterpret_cast<const float4*>(                               \
          _rp + static_cast<std::size_t>(kh) * 128 + 4 * lane);            \
      _k = *reinterpret_cast<const float4*>(                               \
          _rp + static_cast<std::size_t>(k_heads + kh) * 128 + 4 * lane);  \
    }                                                                      \
    (DSTQ) = _q;                                                           \
    (DSTK) = _k;                                                           \
  } while (0)
#define LOAD_QK(BASE)                                                      \
  do {                                                                     \
    LOAD_QK_ROW(q0, k0, (BASE), 0);                                        \
    LOAD_QK_ROW(q1, k1, (BASE), 1);                                        \
  } while (0)
#define LOAD_GATE(BASE)                                                    \
  do {                                                                     \
    if (wave == 0 && lane < 16) {                                          \
      const int _gr = (BASE) + lane;                                       \
      if (_gr < ntok) {                                                    \
        const std::size_t _ab =                                            \
            static_cast<std::size_t>(_gr) * 2u * v_heads;                  \
        pref_a = alpha_beta[_ab + h];                                      \
        pref_b = alpha_beta[_ab + v_heads + h];                            \
      } else {                                                             \
        pref_a = 0.f;                                                      \
        pref_b = 0.f;                                                      \
      }                                                                    \
    }                                                                      \
  } while (0)
#define LOAD_V(BASE)                                                       \
  do {                                                                     \
    _Pragma("unroll")                                                      \
    for (int e = 0; e < 8; ++e) {                                          \
      const int t = 2 * e + half;                                          \
      const int r = (BASE) + t;                                            \
      vv[e] = r < ntok ? vrow[static_cast<std::size_t>(r) * channels]      \
                       : 0.f;                                              \
    }                                                                      \
  } while (0)
#define WRITE_NORM()                                                       \
  do {                                                                     \
    _Pragma("unroll")                                                      \
    for (int row = 0; row < 2; ++row) {                                    \
      const int t = 2 * wave + row;                                        \
      const float4 q4 = row == 0 ? q0 : q1;                                \
      const float4 k4 = row == 0 ? k0 : k1;                                \
      float qs = q4.x * q4.x;                                              \
      qs += q4.y * q4.y;                                                   \
      qs += q4.z * q4.z;                                                   \
      qs += q4.w * q4.w;                                                   \
      float ks = k4.x * k4.x;                                              \
      ks += k4.y * k4.y;                                                   \
      ks += k4.z * k4.z;                                                   \
      ks += k4.w * k4.w;                                                   \
      qs = XorSum(qs);                                                     \
      ks = XorSum(ks);                                                     \
      const float inv_k = rsqrtf(ks + eps);                                \
      const float qsc = rsqrtf(qs + eps) * rsqrtf(128.f);                  \
      _Pragma("unroll")                                                    \
      for (int m = 0; m < 4; ++m) {                                        \
        const int col = 4 * lane + m;                                      \
        lds.kh16[t][col] = __float2half(Lane4(k4, m) * inv_k);             \
        lds.qh16[t][col] = __float2half(Lane4(q4, m) * qsc);               \
      }                                                                    \
    }                                                                      \
  } while (0)
  // The fused epilogue of a finished chunk runs at the head of the next one,
  // behind the barrier that ends every chunk; phase 4 is the only writer of
  // its rows. A wave normalizes and gates two tokens, as GdnEpilogueKernel.
  const bool gated = epilogue.out != nullptr;
  float4 z0 = {0.f, 0.f, 0.f, 0.f};
  float4 z1 = z0;
  const float4 norm_w =
      gated ? *reinterpret_cast<const float4*>(epilogue.norm + 4 * lane) : z0;
  const auto load_z = [&](int base) {
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const int tok = base + 2 * wave + row;
      if (tok < ntok) {
        (row == 0 ? z0 : z1) = *reinterpret_cast<const float4*>(
            epilogue.z + static_cast<std::size_t>(tok) * epilogue.z_stride +
            static_cast<std::size_t>(h) * 128 + 4 * lane);
      }
    }
  };
  const auto gate_rows = [&](int base) {
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const int t = 2 * wave + row;
      if (base + t >= ntok)
        continue;
      float ss = 0.f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float x = lds.out[t][r * 32 + lane];
        ss += x * x;
      }
      const float scale = rsqrtf(XorSum(ss) / 128.f + eps);
      const float4 x4 =
          *reinterpret_cast<const float4*>(&lds.out[t][4 * lane]);
      const float4 z4 = row == 0 ? z0 : z1;
      auto* const dst = reinterpret_cast<__half2*>(
          epilogue.out +
          static_cast<std::size_t>(base + t) * epilogue.out_stride +
          static_cast<std::size_t>(h) * 128 + 4 * lane);
      dst[0] = __floats2half2_rn(x4.x * scale * norm_w.x * SigmoidF(z4.x),
                                 x4.y * scale * norm_w.y * SigmoidF(z4.y));
      dst[1] = __floats2half2_rn(x4.z * scale * norm_w.z * SigmoidF(z4.z),
                                 x4.w * scale * norm_w.w * SigmoidF(z4.w));
    }
  };
  LOAD_QK(0);
  LOAD_GATE(0);
  LOAD_V(0);

#if GDN_WMMA_PROF
  long long pw1 = 0, pw2 = 0, pw3 = 0, pw4 = 0;
  long long wt1 = 0, wt2 = 0, wt3 = 0, wt4 = 0;
#endif
  for (int c = 0; c < n_chunks; ++c) {
    const int base = c * 16;
#if GDN_WMMA_PROF
    long long _mark = Cyc();
#endif
    if (gated) {
      if (c != 0)
        gate_rows(base - 16);
      load_z(base);
    }
    // Inclusive prefix of x over lanes 0..15. Lanes 16..31 hold 0
    // and are not stored; shifts stop at 8, so they are not read.
    if (wave == 0) {
      float prefix = 0.f;
      float b = 0.f;
      if (lane < 16) {
        const int r = base + lane;
        if (r < ntok) {
          prefix = a[h] * SoftplusF(pref_a + dt[h]);
          b = SigmoidF(pref_b);
        }
      }
#pragma unroll
      for (int s = 1; s <= 8; s <<= 1) {
        const float y = __shfl_up(prefix, s, 32);
        if (lane >= s)
          prefix += y;
      }
      const float last = __shfl(prefix, 15, 32);
      if (lane < 16) {
        lds.lsum[lane] = prefix;
        lds.gam[lane] = ExpOpaque(prefix);
        lds.bet[lane] = b;
        lds.wgt[lane] = ExpOpaque(last - prefix);
      }
    }
    WRITE_NORM();

    {
      float* af = &lds.af32[0][0];
      __half* tm = &lds.tm16[0][0];
      __half* pm = &lds.pm16[0][0];
      for (int i = tid; i < 16 * kAfPitch; i += 256)
        af[i] = 0.f;
      for (int i = tid; i < 16 * 24; i += 256) {
        tm[i] = HalfZero();
        pm[i] = HalfZero();
      }
    }
    LdsSync();

    // kt16[j][t] = kh16[t][j]. Thread j = tid % 128, eight rows.
    {
      const int j = tid & 127;
      const int t0 = 8 * (tid >> 7);
      DsWrite8(&lds.kt16[j][t0], lds.kh16[t0][j], lds.kh16[t0 + 1][j],
               lds.kh16[t0 + 2][j], lds.kh16[t0 + 3][j],
               lds.kh16[t0 + 4][j], lds.kh16[t0 + 5][j],
               lds.kh16[t0 + 6][j], lds.kh16[t0 + 7][j]);
    }
    GDN_MARK(pw1, wt1);

    if (wave == 0) {
      v8f g = Zero8();
#pragma unroll
      for (int jb = 0; jb < 8; ++jb) {
        const v16h fa = LoadA(kh_p, 0, 16 * jb, 136);
        const v16h fb = LoadA(kh_p, 0, 16 * jb, 136);
        g = Wmma(fa, fb, g);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = 2 * e + half;
        const int s = lane & 15;
        const float f = ExpOpaque(lds.lsum[t] - lds.lsum[s]);
        lds.af32[t][s] = (s < t) ? lds.bet[t] * f * g[e] : 0.f;
      }
    } else if (wave == 1) {
      v8f hacc = Zero8();
#pragma unroll
      for (int jb = 0; jb < 8; ++jb) {
        const v16h fa = LoadA(qh_p, 0, 16 * jb, 136);
        const v16h fb = LoadA(kh_p, 0, 16 * jb, 136);
        hacc = Wmma(fa, fb, hacc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = 2 * e + half;
        const int s = lane & 15;
        const float f = ExpOpaque(lds.lsum[t] - lds.lsum[s]);
        lds.pm16[t][s] =
            (s <= t) ? __float2half(f * hacc[e]) : HalfZero();
      }
    }
    GDN_MARK(pw2, wt2);

    if (wave == 0 && lane < 16)
      Solve16(&lds.af32[0][0], &lds.tm16[0][0], lane);

    v8f y;
    v8f yt;
    {
      v8f x = Zero8();
      y = Zero8();
#define GDN_ACC(JB, ST)                                                    \
  do {                                                                     \
    const v16h bfrag = ToB(ST);                                            \
    x = Wmma(LoadA(kh_p, 0, 16 * (JB), 136), bfrag, x);                    \
    y = Wmma(LoadA(qh_p, 0, 16 * (JB), 136), bfrag, y);                    \
  } while (0);
      GDN_TILES(GDN_ACC)
#undef GDN_ACC
      Pin(x);
      Pin(y);
      GDN_MARK(pw3, wt3);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = 2 * e + half;
        yt[e] = lds.bet[t] * fmaf(-lds.gam[t], x[e], vv[e]);
      }
      Pin(yt);
    }

    // Both arms define the gates and v, so this chunk's copies are
    // not carried into phase 4 of the next chunk.
    const bool more = c + 1 < n_chunks;
    if (more) {
      LOAD_QK(base + 16);
      LOAD_GATE(base + 16);
      LOAD_V(base + 16);
    } else {
      q0 = q1 = k0 = k1 = float4{0.f, 0.f, 0.f, 0.f};
      pref_a = 0.f;
      pref_b = 0.f;
      vv = Zero8();
    }

    v8f u = Wmma(LoadA(tm_p, 0, 0, 24), ToB(yt), Zero8());
    v8f o;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int t = 2 * e + half;
      o[e] = lds.gam[t] * y[e];
    }
    o = Wmma(LoadA(pm_p, 0, 0, 24), ToB(u), o);
    if (gated) {
#pragma unroll
      for (int e = 0; e < 8; ++e)
        lds.out[2 * e + half][val] = o[e];
    } else if (raw != nullptr) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = 2 * e + half;
        const int r = base + t;
        if (r < ntok) {
          raw[(static_cast<std::size_t>(r) * v_heads + h) * 128 + val] =
              o[e];
        }
      }
    }

    {
      const v16h bw = WeightB(lds.wgt, u);
      const float scale = lds.gam[15];
#define GDN_STEP(JB, ST)                                                   \
  do {                                                                     \
    (ST) = StepTile((ST), (JB), bw, scale, kt_p);                         \
  } while (0);
      GDN_TILES(GDN_STEP)
#undef GDN_STEP
    }
    GDN_MARK(pw4, wt4);
  }
#if GDN_WMMA_PROF
  if (h == 0 && lane == 0 && v_heads == 32 && n_tokens == 8192 &&
      atomicCAS(&gdn_prof_done[wave], 0, 1) == 0) {
    const long long chunks = n_chunks;
    printf(
        "GDN-PROF wave=%d p1=%lld w1=%lld p2=%lld w2=%lld "
        "p3=%lld w3=%lld p4=%lld w4=%lld\n",
        wave, pw1 / chunks * 10, wt1 / chunks * 10,
        pw2 / chunks * 10, wt2 / chunks * 10,
        pw3 / chunks * 10, wt3 / chunks * 10,
        pw4 / chunks * 10, wt4 / chunks * 10);
  }
#endif

  if (gated)
    gate_rows((n_chunks - 1) * 16);

#define GDN_STORE(JB, ST)                                                  \
  StoreState(state, h, wave, lane, (JB), (ST));
  GDN_TILES(GDN_STORE)
#undef GDN_STORE
}

#undef GDN_TILES
#undef COL_SET
#undef LOAD_QK_ROW
#undef LOAD_QK
#undef LOAD_GATE
#undef LOAD_V
#undef WRITE_NORM

}  // namespace

bool GdnWmmaRecurrence(const float* conv_out, const float* alpha_beta,
                       const float* a, const float* dt, float* state,
                       float* raw, std::uint32_t n_tokens,
                       std::uint32_t k_heads, std::uint32_t v_heads,
                       std::uint32_t d, float eps, GdnCheckpoint checkpoint,
                       GdnCheckpoint checkpoint2, unsigned mode,
                       hipStream_t stream, const GdnWmmaEpilogue& epilogue) {
  if (d != 128 || k_heads != 16 || (v_heads != 32 && v_heads != 48) ||
      n_tokens == 0 || mode != 1)
    return false;

  // A checkpoint at row `tokens` is the state after a span that ends on a
  // chunk boundary, plus a short launch for the rows inside that chunk.
  struct Cap {
    float* state;
    std::uint32_t tokens;
    std::uint32_t chunk;
  };
  Cap caps[2];
  int n_caps = 0;
  const GdnCheckpoint incoming[2] = {checkpoint, checkpoint2};
  for (int i = 0; i < 2; ++i) {
    const GdnCheckpoint cp = incoming[i];
    if (cp.state == nullptr || cp.tokens < 1 || cp.tokens > n_tokens)
      continue;
    caps[n_caps].state = cp.state;
    caps[n_caps].tokens = cp.tokens;
    caps[n_caps].chunk = 16u * ((cp.tokens - 1u) / 16u);
    ++n_caps;
  }
  if (n_caps == 2 && caps[1].chunk < caps[0].chunk) {
    const Cap tmp = caps[0];
    caps[0] = caps[1];
    caps[1] = tmp;
  }
  std::uint32_t bounds[2];
  int n_bounds = 0;
  for (int i = 0; i < n_caps; ++i) {
    if (n_bounds == 0 || bounds[n_bounds - 1] != caps[i].chunk) {
      bounds[n_bounds] = caps[i].chunk;
      ++n_bounds;
    }
  }

  const int channels =
      (2 * static_cast<int>(k_heads) + static_cast<int>(v_heads)) * 128;
  const std::size_t state_bytes =
      static_cast<std::size_t>(v_heads) * 128u * 128u * sizeof(float);
  auto launch = [&](std::uint32_t first, std::uint32_t last, float* st,
                    bool rows) {
    if (last <= first)
      return;
    const std::size_t base = first;
    GdnWmmaEpilogue span = rows ? epilogue : GdnWmmaEpilogue{};
    if (span.out != nullptr) {
      span.z += base * span.z_stride;
      span.out += base * span.out_stride;
    }
    float* raw_span =
        !rows || raw == nullptr || span.out != nullptr
            ? nullptr
            : raw + base * static_cast<std::size_t>(v_heads) * 128u;
    hipLaunchKernelGGL(GdnWmmaKernel, dim3(v_heads), dim3(256), 0, stream,
                       conv_out + base * channels,
                       alpha_beta + base * 2u * v_heads, a, dt, st, raw_span,
                       last - first, k_heads, v_heads, eps, span);
  };

  std::uint32_t cursor = 0;
  for (int b = 0; b < n_bounds; ++b) {
    const std::uint32_t at = bounds[b];
    launch(cursor, at, state, true);
    for (int i = 0; i < n_caps; ++i) {
      if (caps[i].chunk != at)
        continue;
      if (hipMemcpyAsync(caps[i].state, state, state_bytes,
                         hipMemcpyDeviceToDevice, stream) != hipSuccess)
        return false;
      if (caps[i].tokens > at)
        launch(at, caps[i].tokens, caps[i].state, false);
    }
    cursor = at;
  }
  launch(cursor, n_tokens, state, true);
  return hipGetLastError() == hipSuccess;
}

}  // namespace superroc::models::qwen38_flash_next::rocm
