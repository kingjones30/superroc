// The delta-rule recurrence of a prompt pass in chunks of 16 tokens.
//
// One block per head. Its eight waves hold the head's state (128 keys by 128
// values, F32) in registers for the whole pass; inside a chunk everything
// that mixes keys and tokens is a matrix product.
//
// Notation for one head and one chunk, tokens s, t = 0..15, key channel i,
// value channel j, D_t[i] the decay of token t:
//   C_t[i]    = D_0[i] * ... * D_t[i]
//   E_ts[i]   = D_(s+1)[i] * ... * D_t[i]          (1 for s = t)
//   X[t][j]   = sum_i k_t[i] C_t[i] S[j][i]
//   d_t[j]    = beta_t * (v_t[j] - X[t][j] - sum_(s<t) T[t][s] d_s[j])
//   T[t][s]   = sum_i k_t[i] E_ts[i] k_s[i]
//   o_t[j]    = sum_i q_t[i] C_t[i] S[j][i] + sum_(s<=t) U[t][s] d_s[j]
//   U[t][s]   = sum_i q_t[i] E_ts[i] k_s[i]
//   S'[j][i]  = C_15[i] S[j][i] + sum_s k_s[i] E_15,s[i] d_s[j]
// which is the token-by-token rule
//   d_t = beta_t (v_t - (D_t S) k_t),  S = D_t S + k_t d_t^T,  o_t = S q_t
// written out over the chunk. The products with S, U and the update run on
// the matrix cores with F16 inputs and F32 sums; T, the solve for d and the
// state stay F32.
//
// The short convolutions of q, k and v, the norms, the decay gate and the
// gated output norm are part of the same launch, so a pass reads each
// projection once and writes one F16 result.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "ling3_kda.hpp"
#include "src/core/amd/wmma.hpp"

namespace ling3 {
namespace {

constexpr int kDim = 128;
constexpr int kSpan = 16;       // tokens per chunk
constexpr int kRowPitch = 136;  // halves; spreads a fragment over the banks

using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
using v4u = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float ChunkSigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float ChunkSilu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ v8f Zero8() {
  return v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

// Keeps v's producers before the next barrier.
__device__ __forceinline__ void Pin(v8f& v) {
  asm volatile("" : "+v"(v));
}

// Keeps the loads of later steps below: one step's operands alive at a time.
__device__ __forceinline__ void Fence() {
  __builtin_amdgcn_sched_barrier(0);
}

// Barrier for shared memory alone.
__device__ __forceinline__ void LdsSync() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

__device__ __forceinline__ float XorShuffle(float v, int off) {
  return __shfl_xor(v, off, 32);
}

// Sixteen halves of row r0 + lane % 16 from column c0.
__device__ __forceinline__ v16h Rows16(const __half* base, int r0, int c0,
                                       int pitch) {
  const __half* p =
      base + (r0 + (static_cast<int>(threadIdx.x) & 15)) * pitch + c0;
  v16h f;
  __builtin_memcpy(&f, __builtin_assume_aligned(p, 16), sizeof(f));
  return f;
}

__device__ __forceinline__ unsigned Pack2(float a, float b) {
  const unsigned lo =
      static_cast<unsigned>(__builtin_bit_cast(std::uint16_t, __float2half(a)));
  const unsigned hi =
      static_cast<unsigned>(__builtin_bit_cast(std::uint16_t, __float2half(b)));
  return lo | (hi << 16);
}

__device__ __forceinline__ unsigned OtherHalf(unsigned v) {
  return static_cast<unsigned>(__builtin_amdgcn_permlanex16(
      static_cast<int>(v), static_cast<int>(v), 0x76543210,
      static_cast<int>(0xfedcba98u), false, false));
}

__device__ __forceinline__ float OtherHalfF(float v) {
  return __builtin_bit_cast(float, OtherHalf(__builtin_bit_cast(unsigned, v)));
}

// An accumulator tile (element e is row 2e + lane / 16, column lane % 16) as
// the second factor of a product over its rows.
__device__ __forceinline__ v16h AsFactor(v8f d) {
  const bool upper = ((threadIdx.x >> 4) & 1u) != 0;
  v4u own;
#pragma unroll
  for (int e = 0; e < 4; ++e)
    own[e] = Pack2(d[2 * e], d[2 * e + 1]);
  v16h b;
  unsigned* const out = reinterpret_cast<unsigned*>(&b);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const unsigned other = OtherHalf(own[e]);
    const unsigned even = upper ? other : own[e];
    const unsigned odd = upper ? own[e] : other;
    out[2 * e] = (even & 0xffffu) | (odd << 16);
    out[2 * e + 1] = (even >> 16) | (odd & 0xffff0000u);
  }
  return b;
}

// Reduces N (a power of two) values over the 32 lanes with N - 1 + log2(32/N)
// shuffles instead of 5 N. On return v[0] is the sum of value `index` over the
// wave, with index = the lane's top log2(N) bits, highest bit first.
template<int N>
__device__ __forceinline__ void SumAcross(float (&v)[N]) {
  const unsigned lane = threadIdx.x & 31u;
  int count = N;
  int off = 16;
#pragma unroll
  for (int step = 0; step < 5; ++step) {
    if (count > 1) {
      const bool second = (lane & static_cast<unsigned>(off)) != 0;
      count /= 2;
#pragma unroll
      for (int i = 0; i < N / 2; ++i) {
        if (i < count) {
          const float a = v[i];
          const float b = v[i + count];
          const float keep = second ? b : a;
          const float send = second ? a : b;
          v[i] = keep + XorShuffle(send, off);
        }
      }
    } else {
      v[0] += XorShuffle(v[0], off);
    }
    off /= 2;
  }
}

__device__ __forceinline__ float Wide(float v) {
  return v;
}
__device__ __forceinline__ float Wide(__half v) {
  return __half2float(v);
}
__device__ __forceinline__ float4 Wide4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 Wide4(const __half* p) {
  const auto* two = reinterpret_cast<const __half2*>(p);
  const float2 a = __half22float2(two[0]);
  const float2 b = __half22float2(two[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

// base[at] with the base in scalar registers.
template<typename T>
__device__ __forceinline__ T At(const T* base, std::size_t at) {
  __asm__("" : "+s"(base));
  return base[at];
}

struct alignas(16) ChunkLds {
  __half ck[kSpan][kRowPitch];  // k_t C_t
  __half cq[kSpan][kRowPitch];  // q_t C_t
  __half k[kSpan][kRowPitch];   // k_t
  __half q[kSpan][kRowPitch];   // q_t, output scale included
  __half ke[kDim][24];          // k_s E_15,s as [key][s]
  __half u[kSpan][24];          // U as [t][s]
  float d[kSpan][kDim];         // D
  float t[kSpan][2][8];         // beta_t T as [s][t % 2][t / 2]
  float c15[2][kDim / 2];       // C_15 as [i % 2][i / 2]
  float sums[2][4][kSpan];      // squares of q and k: per stream and wave
  float beta[kSpan];
  float out[kSpan][kDim];
};
static_assert(sizeof(ChunkLds) <= 56 * 1024);
static_assert(offsetof(ChunkLds, t) % 16 == 0);
static_assert(offsetof(ChunkLds, c15) % 16 == 0);
static_assert(offsetof(ChunkLds, sums) % 16 == 0);
static_assert(offsetof(ChunkLds, out) % 16 == 0);

#define KDA_TILES(M) \
  M(0, st0)          \
  M(1, st1)          \
  M(2, st2)          \
  M(3, st3)          \
  M(4, st4)          \
  M(5, st5)          \
  M(6, st6)          \
  M(7, st7)

// T: the projections' element, float or __half.
template<typename T>
__launch_bounds__(256) __global__ void KdaChunkKernel(
    const T* __restrict__ xq, const T* __restrict__ xk,
    const T* __restrict__ xv, const T* __restrict__ xf,
    const T* __restrict__ xg, const float* __restrict__ xbeta,
    const float* __restrict__ wq, const float* __restrict__ wk,
    const float* __restrict__ wv, const float* __restrict__ a_exp,
    const float* __restrict__ dt_bias, const float* __restrict__ o_norm,
    float* __restrict__ conv_state, float* __restrict__ ssm_state,
    __half* __restrict__ out, int n_tokens, int n_head, float lower_bound,
    float l2_eps, float rms_eps, float scale) {
  __shared__ ChunkLds lds;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = static_cast<int>(
      __builtin_amdgcn_readfirstlane(static_cast<unsigned>(tid >> 5)));
  const int half = lane >> 4;
  const int h = static_cast<int>(blockIdx.x);
  const int inner = n_head * kDim;
  const int base_c = h * kDim;
  const int val = 16 * wave + (lane & 15);
  const int chunks = (n_tokens + kSpan - 1) / kSpan;

  // q lives in the threads 0..127, k in 128..255, one key channel each.
  const bool is_k = wave >= 4;
  const int c = tid & (kDim - 1);
  const T* const x_own = (is_k ? xk : xq) + base_c;
  const float4 w_own =
      reinterpret_cast<const float4*>(is_k ? wk : wq)[base_c + c];
  const float4 w_val = reinterpret_cast<const float4*>(wv)[base_c + val];
  const float dt_c = dt_bias[base_c + c];
  const float a_h = a_exp[h];

  // The last three raw samples before the pass, oldest first.
  float h0, h1, h2;
  {
    const float* st = conv_state +
                      static_cast<std::size_t>(is_k ? 1 : 0) * 3 * inner +
                      static_cast<std::size_t>(base_c + c) * 3;
    h0 = st[0];
    h1 = st[1];
    h2 = st[2];
  }
  // The same for v. A lane reads the tokens of its own parity; the other lane
  // of the pair has the rest. own1: this lane's sample before the chunk,
  // oth1 / oth2 the other lane's last two.
  float own1, oth1, oth2;
  {
    const float* st = conv_state + static_cast<std::size_t>(2) * 3 * inner +
                      static_cast<std::size_t>(base_c + val) * 3;
    own1 = half != 0 ? st[2] : st[1];
    oth1 = half != 0 ? st[1] : st[2];
    oth2 = half != 0 ? 0.f : st[0];
  }

  v8f st0, st1, st2, st3, st4, st5, st6, st7;
#define KDA_LOAD(JB, ST)                                                    \
  _Pragma("unroll") for (int e = 0; e < 8; ++e) {                           \
    (ST)[e] = ssm_state[(static_cast<std::size_t>(h) * kDim + val) * kDim + \
                        16 * (JB) + 2 * e + half];                          \
  }
  KDA_TILES(KDA_LOAD)
#undef KDA_LOAD

  float raw[kSpan];
  float gate[kSpan];
  float rv[8];
  float raw_beta = 0.f;
  // The memory reads of one chunk, issued while the chunk before it runs.
  const std::size_t v_at = static_cast<unsigned>(half * inner + val);
  const auto fetch = [&](int base) {
    if (base + kSpan <= n_tokens) {
#pragma unroll
      for (int t = 0; t < kSpan; ++t) {
        const std::size_t row = static_cast<std::size_t>(base + t) * inner;
        raw[t] = Wide(At(x_own + row, static_cast<unsigned>(c)));
        if (!is_k)
          gate[t] = Wide(At(xf + row + base_c, static_cast<unsigned>(c)));
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        rv[e] = Wide(
            At(xv + static_cast<std::size_t>(base + 2 * e) * inner + base_c,
               v_at));
      }
    } else {
#pragma unroll
      for (int t = 0; t < kSpan; ++t) {
        raw[t] = 0.f;
        gate[t] = 0.f;
        if (base + t < n_tokens) {
          const std::size_t row = static_cast<std::size_t>(base + t) * inner;
          raw[t] = Wide(At(x_own + row, static_cast<unsigned>(c)));
          if (!is_k)
            gate[t] = Wide(At(xf + row + base_c, static_cast<unsigned>(c)));
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        rv[e] = 0.f;
        if (base + 2 * e + half < n_tokens) {
          rv[e] = Wide(
              At(xv + static_cast<std::size_t>(base + 2 * e) * inner + base_c,
                 v_at));
        }
      }
    }
    raw_beta = is_k && c < kSpan && base + c < n_tokens
                   ? xbeta[static_cast<std::size_t>(base + c) * n_head + h]
                   : 0.f;
  };
  // A finished chunk's rows, normalized and gated: two tokens per wave.
  const float4 norm_w = reinterpret_cast<const float4*>(o_norm)[lane];
  const auto finish = [&](int base) {
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const int t = 2 * wave + row;
      if (base + t >= n_tokens)
        continue;
      const float4 o = reinterpret_cast<const float4*>(lds.out[t])[lane];
      const std::size_t at =
          static_cast<std::size_t>(base + t) * inner + base_c + 4 * lane;
      const float4 g = Wide4(xg + at);
      float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        ss += XorShuffle(ss, off);
      const float r = rsqrtf(ss / static_cast<float>(kDim) + rms_eps);
      auto* const dst = reinterpret_cast<__half2*>(out + at);
      dst[0] = __floats2half2_rn(o.x * r * norm_w.x * ChunkSigmoid(g.x),
                                 o.y * r * norm_w.y * ChunkSigmoid(g.y));
      dst[1] = __floats2half2_rn(o.z * r * norm_w.z * ChunkSigmoid(g.z),
                                 o.w * r * norm_w.w * ChunkSigmoid(g.w));
    }
  };

  // The upper triangles of U and T stay zero: no phase writes them.
  for (int i = tid; i < kSpan * 24; i += 256)
    lds.u[i / 24][i % 24] = __float2half(0.f);
  for (int i = tid; i < kSpan * 16; i += 256)
    lds.t[i / 16][(i >> 3) & 1][i & 7] = 0.f;
  fetch(0);
  for (int n = 0; n < chunks; ++n) {
    const int base = n * kSpan;
    if (n != 0)
      finish(base - kSpan);

    // 1. Convolutions, decay, betas; squares of q and k per token.
    float y[kSpan];
    float squares[kSpan];
#pragma unroll
    for (int t = 0; t < kSpan; ++t) {
      const bool live = base + t < n_tokens;
      const float s =
          w_own.x * h0 + w_own.y * h1 + w_own.z * h2 + w_own.w * raw[t];
      y[t] = live ? ChunkSilu(s) : 0.f;
      squares[t] = y[t] * y[t];
      h0 = h1;
      h1 = h2;
      h2 = raw[t];
      if (!is_k) {
        lds.d[t][c] =
            live ? expf(lower_bound * ChunkSigmoid((gate[t] + dt_c) * a_h))
                 : 1.f;
      }
    }
    if (is_k && c < kSpan)
      lds.beta[c] = base + c < n_tokens ? ChunkSigmoid(raw_beta) : 0.f;
    v8f v;
    {
      float ro[8];
#pragma unroll
      for (int e = 0; e < 8; ++e)
        ro[e] = OtherHalfF(rv[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float x3 = rv[e];
        const float x1 = e > 0 ? rv[e - 1] : own1;
        const float before1 = e > 0 ? ro[e - 1] : oth1;
        const float before2 = e > 1 ? ro[e - 2] : e == 1 ? oth1 : oth2;
        const float x2 = half != 0 ? ro[e] : before1;
        const float x0 = half != 0 ? before1 : before2;
        const float s =
            w_val.x * x0 + w_val.y * x1 + w_val.z * x2 + w_val.w * x3;
        v[e] = base + 2 * e + half < n_tokens ? ChunkSilu(s) : 0.f;
      }
      own1 = rv[7];
      oth1 = ro[7];
      oth2 = ro[6];
    }
    SumAcross<kSpan>(squares);
    if ((lane & 1) == 0) {
      // Bit 4 of the lane chose the upper half of the sixteen, and so on.
      lds.sums[is_k ? 1 : 0][wave & 3][lane >> 1] = squares[0];
    }
    LdsSync();

    // 2. Normalized rows, with the decays the products below need.
    {
      float decay[kSpan];
      float c_t = 1.f;
#pragma unroll
      for (int t = 0; t < kSpan; ++t) {
        const float* s = &lds.sums[is_k ? 1 : 0][0][t];
        const float total = s[0] + s[kSpan] + s[2 * kSpan] + s[3 * kSpan];
        y[t] *= rsqrtf(fmaxf(total, l2_eps * l2_eps)) * (is_k ? 1.f : scale);
        decay[t] = lds.d[t][c];
        c_t *= decay[t];
        const __half plain = __float2half(y[t]);
        const __half faded = __float2half(y[t] * c_t);
        if (is_k) {
          lds.k[t][c] = plain;
          lds.ck[t][c] = faded;
        } else {
          lds.q[t][c] = plain;
          lds.cq[t][c] = faded;
        }
      }
      if (is_k) {
        lds.c15[c & 1][c >> 1] = c_t;
        float e_s = 1.f;
#pragma unroll
        for (int t = kSpan - 1; t >= 0; --t) {
          lds.ke[c][t] = __float2half(y[t] * e_s);
          e_s *= decay[t];
        }
      }
    }
    LdsSync();

    // 3. T and U: the pairs s < t of the tokens `wave` and 15 - `wave`, 15 in
    // all, and U's two diagonal terms are 32 sums over the keys. Then the
    // rows times the state.
    {
      const int t_lo = wave;
      const int t_hi = kSpan - 1 - wave;
      const auto row = [&](const __half* p) {
        const __half2* r = reinterpret_cast<const __half2*>(p + 4 * lane);
        const float2 a = __half22float2(r[0]);
        const float2 b = __half22float2(r[1]);
        return make_float4(a.x, a.y, b.x, b.y);
      };
      const auto dot = [](float4 a, float4 b) {
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
      };
      const float4 q_hi = row(lds.q[t_hi]);
      const float4 k_hi = row(lds.k[t_hi]);
      float4 q_t = row(lds.q[t_lo]);
      float4 k_t = row(lds.k[t_lo]);
      float part[32];
      part[30] = dot(q_t, k_t);
      part[31] = dot(q_hi, k_hi);
      float4 e = make_float4(1.f, 1.f, 1.f, 1.f);
#pragma unroll
      for (int i = 0; i < kSpan - 1; ++i) {
        // Selects, no branch: the fences below only hold inside one block.
        const auto pick = [turn = i == t_lo](float4 a, float4 b) {
          return make_float4(turn ? a.x : b.x, turn ? a.y : b.y,
                             turn ? a.z : b.z, turn ? a.w : b.w);
        };
        q_t = pick(q_hi, q_t);
        k_t = pick(k_hi, k_t);
        e = pick(make_float4(1.f, 1.f, 1.f, 1.f), e);
        const int s = i < t_lo ? t_lo - 1 - i : kSpan - 2 - i;
        const float4 d = reinterpret_cast<const float4*>(lds.d[s + 1])[lane];
        e.x *= d.x;
        e.y *= d.y;
        e.z *= d.z;
        e.w *= d.w;
        float4 k_s = row(lds.k[s]);
        k_s.x *= e.x;
        k_s.y *= e.y;
        k_s.z *= e.z;
        k_s.w *= e.w;
        part[2 * i] = dot(q_t, k_s);
        part[2 * i + 1] = dot(k_t, k_s);
        Fence();
      }
      SumAcross<32>(part);
      // The lane number is the index of the sum it holds.
      if (lane >= 30) {
        const int t = lane == 30 ? t_lo : t_hi;
        lds.u[t][t] = __float2half(part[0]);
      } else {
        const int i = lane >> 1;
        const int t = i < t_lo ? t_lo : t_hi;
        const int s = i < t_lo ? t_lo - 1 - i : kSpan - 2 - i;
        if ((lane & 1) == 0)
          lds.u[t][s] = __float2half(part[0]);
        else
          lds.t[s][t & 1][t >> 1] = lds.beta[t] * part[0];
      }
    }
    v8f x = Zero8();
    v8f o = Zero8();
#define KDA_READ(JB, ST)                                                       \
  {                                                                            \
    const v16h state = AsFactor(ST);                                           \
    x = SR_WMMA_F16(Rows16(&lds.ck[0][0], 0, 16 * (JB), kRowPitch), state, x); \
    o = SR_WMMA_F16(Rows16(&lds.cq[0][0], 0, 16 * (JB), kRowPitch), state, o); \
    Fence();                                                                   \
  }
    KDA_TILES(KDA_READ)
#undef KDA_READ
    Pin(x);
    Pin(o);
    LdsSync();

    // 4. The corrections d, the outputs, the new state.
    v8f d;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      d[e] = lds.beta[2 * e + half] * (v[e] - x[e]);
    fetch(base + kSpan);
#pragma unroll
    for (int s = 0; s < kSpan - 1; ++s) {
      const float mine = d[s >> 1];
      const float other = OtherHalfF(mine);
      const float d_s = (s & 1) == half ? mine : other;
      const float4* t = reinterpret_cast<const float4*>(lds.t[s][half]);
      const float4 a = t[0];
      const float4 b = t[1];
      const float t8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int e = s >> 1; e < 8; ++e)
        d[e] -= t8[e] * d_s;
    }
    const v16h step = AsFactor(d);
    o = SR_WMMA_F16(Rows16(&lds.u[0][0], 0, 0, 24), step, o);
#pragma unroll
    for (int e = 0; e < 8; ++e)
      lds.out[2 * e + half][val] = o[e];
#define KDA_STEP(JB, ST)                                                     \
  {                                                                          \
    const float4* f =                                                        \
        reinterpret_cast<const float4*>(&lds.c15[half][8 * (JB)]);           \
    const float4 a = f[0];                                                   \
    const float4 b = f[1];                                                   \
    v8f kept = (ST);                                                         \
    kept[0] *= a.x;                                                          \
    kept[1] *= a.y;                                                          \
    kept[2] *= a.z;                                                          \
    kept[3] *= a.w;                                                          \
    kept[4] *= b.x;                                                          \
    kept[5] *= b.y;                                                          \
    kept[6] *= b.z;                                                          \
    kept[7] *= b.w;                                                          \
    (ST) = SR_WMMA_F16(Rows16(&lds.ke[0][0], 16 * (JB), 0, 24), step, kept); \
    Fence();                                                                 \
  }
    KDA_TILES(KDA_STEP)
#undef KDA_STEP
    LdsSync();
  }
  finish((chunks - 1) * kSpan);

#define KDA_STORE(JB, ST)                                                     \
  _Pragma("unroll") for (int e = 0; e < 8; ++e) {                             \
    ssm_state[(static_cast<std::size_t>(h) * kDim + val) * kDim + 16 * (JB) + \
              2 * e + half] = (ST)[e];                                        \
  }
  KDA_TILES(KDA_STORE)
#undef KDA_STORE
  // The last three raw samples of each stream.
#pragma unroll
  for (int tap = 0; tap < 3; ++tap) {
    const std::size_t row =
        static_cast<std::size_t>(n_tokens - 3 + tap) * inner;
    conv_state[static_cast<std::size_t>(is_k ? 1 : 0) * 3 * inner +
               static_cast<std::size_t>(base_c + c) * 3 + tap] =
        Wide(x_own[row + c]);
    if (!is_k) {
      conv_state[static_cast<std::size_t>(2) * 3 * inner +
                 static_cast<std::size_t>(base_c + c) * 3 + tap] =
          Wide(xv[row + base_c + c]);
    }
  }
}
#undef KDA_TILES

}  // namespace

namespace {

template<typename T>
bool Launch(const KdaShape& sh, const KdaScalars& sc, const KdaWeights& w,
            const T* q, const T* k, const T* v, const T* f, const T* g2,
            const float* beta, int n_tokens, const KdaState& st, __half* out,
            hipStream_t stream) {
  if (sh.head_dim != kDim || sh.d_conv != 4 || st.n_seqs != 1 || n_tokens < 3 ||
      sc.gate_negate != 0 || out == nullptr || q == nullptr || k == nullptr ||
      v == nullptr || f == nullptr || g2 == nullptr || beta == nullptr) {
    return false;
  }
  const float scale = sc.qk_scale == 0.0f
                          ? 1.0f / sqrtf(static_cast<float>(kDim))
                          : sc.qk_scale;
  (void)hipGetLastError();
  KdaChunkKernel<<<static_cast<unsigned>(sh.n_head), 256, 0, stream>>>(
      q, k, v, f, g2, beta, w.conv_wq, w.conv_wk, w.conv_wv, w.a_exp, w.dt_bias,
      w.o_norm, st.conv_state, st.ssm_state, out, n_tokens, sh.n_head,
      sc.gate_lower_bound, sc.l2_eps, sc.rms_eps, scale);
  return hipGetLastError() == hipSuccess;
}

}  // namespace

bool kda_forward_chunked(const KdaShape& sh, const KdaScalars& sc,
                         const KdaWeights& w, const KdaInputs& in,
                         const KdaState& st, __half* out, hipStream_t stream) {
  const int inner = sh.d_inner();
  for (const ViewC* view : {&in.q, &in.k, &in.v, &in.f, &in.g2}) {
    if (view->s_tok != inner)
      return false;
  }
  return in.n_seqs == 1 && in.beta.s_tok == sh.n_head &&
         Launch(sh, sc, w, in.q.p, in.k.p, in.v.p, in.f.p, in.g2.p, in.beta.p,
                in.n_tokens, st, out, stream);
}

bool kda_forward_chunked(const KdaShape& sh, const KdaScalars& sc,
                         const KdaWeights& w, const KdaHalfInputs& in,
                         const KdaState& st, __half* out, hipStream_t stream) {
  return Launch(sh, sc, w, in.q, in.k, in.v, in.f, in.g2, in.beta, in.n_tokens,
                st, out, stream);
}

}  // namespace ling3
