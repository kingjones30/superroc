#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "ling3_mla_wide.hpp"
#include "src/core/amd/wmma.hpp"

namespace ling3 {
namespace {

constexpr int kThreads = 256;
constexpr int kLatent = 512;
constexpr int kRope = 64;
constexpr int kRow = kLatent + kRope;  // one cache row
constexpr int kPlainKey = 128;
constexpr int kKey = kPlainKey + kRope;
constexpr int kValue = 128;
constexpr int kStep = 32;          // positions per step of the sweep
constexpr int kBlockTokens = 128;  // 16 per wave
constexpr int kBlockRows = 128;    // cache rows one block expands
constexpr int kValueStep = kValue * kStep;

using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
using v4u = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v8f Zero8() {
  return v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}

// Keeps the loads of later steps below: one step's operands alive at a time.
__device__ __forceinline__ void Fence() {
  __builtin_amdgcn_sched_barrier(0);
}

// The value of v made here and not where it is first used, so that what it is
// made of ends here.
__device__ __forceinline__ unsigned Settled(unsigned v) {
  asm volatile("" : "+v"(v));
  return v;
}

__device__ __forceinline__ void LdsSync() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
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
  v16h b;
  unsigned* const out = reinterpret_cast<unsigned*>(&b);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const unsigned own = Pack2(d[2 * e], d[2 * e + 1]);
    const unsigned other = OtherHalf(own);
    const unsigned even = upper ? other : own;
    const unsigned odd = upper ? own : other;
    out[2 * e] = (even & 0xffffu) | (odd << 16);
    out[2 * e + 1] = (even >> 16) | (odd & 0xffff0000u);
  }
  return b;
}

// base[at] with the base in scalar registers.
template<typename T>
__device__ __forceinline__ T At(const T* base, std::size_t at) {
  __asm__("" : "+s"(base));
  return base[at];
}

// Sixteen halves of row r0 + lane % 16 from column c0.
template<int PITCH>
__device__ __forceinline__ v16h Rows16(const __half (*rows)[PITCH], int r0,
                                       int c0) {
  const __half* p = &rows[r0 + static_cast<int>(threadIdx.x & 15u)][c0];
  v16h f;
  __builtin_memcpy(&f, __builtin_assume_aligned(p, 16), sizeof(f));
  return f;
}

// ---- expansion ------------------------------------------------------------

constexpr int kFold = 32;  // latent columns per step
struct alignas(16) ExpandLds {
  __half c[kBlockRows][kFold + 8];
  __half k[kPlainKey][kFold + 8];
  __half v[kValue][kFold + 8];
};

// One head, 128 rows of the window: a wave turns 16 rows into keys and
// values.
__launch_bounds__(kThreads) __global__
    void ExpandKernel(const __half* __restrict__ rows,
                      const float* __restrict__ wk_b,
                      const float* __restrict__ wv_b, __half* __restrict__ keys,
                      __half* __restrict__ values, int live, int window) {
  __shared__ ExpandLds lds;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = static_cast<int>(
      __builtin_amdgcn_readfirstlane(static_cast<unsigned>(tid >> 5)));
  const int half = lane >> 4;
  const int col = lane & 15;
  const int first = static_cast<int>(blockIdx.x) * kBlockRows;
  const int h = static_cast<int>(blockIdx.y);
  const float* const wk =
      wk_b + static_cast<std::size_t>(h) * kLatent * kPlainKey;
  const float* const wv = wv_b + static_cast<std::size_t>(h) * kValue * kLatent;

  v8f k_acc[8];
  v8f v_acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    k_acc[i] = Zero8();
    v_acc[i] = Zero8();
  }
  for (int r = 0; r < kLatent; r += kFold) {
    // Two eight-value pieces of the cache rows per thread, four quads of
    // each weight.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int at = tid + kThreads * i;
      const int row = at >> 2;
      const int c0 = (at & 3) * 8;
      const uint4 x =
          first + row < live
              ? *reinterpret_cast<const uint4*>(
                    rows + static_cast<std::size_t>(first + row) * kRow + r +
                    c0)
              : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&lds.c[row][c0]) = x;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int at = tid + kThreads * i;
      const int out4 = (at & 31) * 4;
      const int in = at >> 5;
      const float4 a = *reinterpret_cast<const float4*>(
          wk + static_cast<std::size_t>(r + in) * kPlainKey + out4);
      lds.k[out4][in] = __float2half(a.x);
      lds.k[out4 + 1][in] = __float2half(a.y);
      lds.k[out4 + 2][in] = __float2half(a.z);
      lds.k[out4 + 3][in] = __float2half(a.w);
      const int in4 = (at & 7) * 4;
      const int row = at >> 3;
      const float4 b = *reinterpret_cast<const float4*>(
          wv + static_cast<std::size_t>(row) * kLatent + r + in4);
      __half2* const dst = reinterpret_cast<__half2*>(&lds.v[row][in4]);
      dst[0] = __floats2half2_rn(b.x, b.y);
      dst[1] = __floats2half2_rn(b.z, b.w);
    }
    LdsSync();
#pragma unroll
    for (int c0 = 0; c0 < kFold; c0 += 16) {
      const v16h c = Rows16(lds.c, 16 * wave, c0);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        k_acc[i] = SR_WMMA_F16(c, Rows16(lds.k, 16 * i, c0), k_acc[i]);
        v_acc[i] = SR_WMMA_F16(Rows16(lds.v, 16 * i, c0), c, v_acc[i]);
      }
    }
    LdsSync();
  }
  __half* const key_rows =
      keys + (static_cast<std::size_t>(h) * window + first + 16 * wave) * kKey;
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      key_rows[static_cast<std::size_t>(2 * e + half) * kKey + 16 * i + col] =
          __float2half(k_acc[i][e]);
  const int p = first + 16 * wave + col;
  __half* const value_rows =
      values +
      (static_cast<std::size_t>(h) * (window / kStep) + p / kStep) * kValueStep;
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      value_rows[(16 * i + 2 * e + half) * kStep + p % kStep] =
          __float2half(v_acc[i][e]);
  // The rotated part of the key is the same for every head.
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int at = tid + kThreads * i;
    const int row = at >> 3;
    const int c0 = (at & 7) * 8;
    const uint4 x =
        first + row < live
            ? *reinterpret_cast<const uint4*>(
                  rows + static_cast<std::size_t>(first + row) * kRow +
                  kLatent + c0)
            : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(
        keys + (static_cast<std::size_t>(h) * window + first + row) * kKey +
        kPlainKey + c0) = x;
  }
}

// ---- attention ------------------------------------------------------------

struct alignas(16) AttendLds {
  __half k[kStep][kKey + 8];
  __half v[kValue][kStep + 8];
};

// One head, 128 tokens. Lane % 16 is the token; a wave keeps its 16 queries
// and its 16 results in registers. Scores and weights are powers of two.
__launch_bounds__(kThreads) __global__ void AttendKernel(
    const float* __restrict__ query, const float* __restrict__ gate,
    const __half* __restrict__ keys, const __half* __restrict__ values,
    float* __restrict__ sums, float* __restrict__ state,
    __half* __restrict__ out, int n, int n_head, int pos0, int begin, int end,
    int window, float scale, int resume, int last) {
  __shared__ AttendLds lds;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = static_cast<int>(
      __builtin_amdgcn_readfirstlane(static_cast<unsigned>(tid >> 5)));
  const int half = lane >> 4;
  const int h = static_cast<int>(blockIdx.y);
  const int first = static_cast<int>(blockIdx.x) * kBlockTokens;
  const int t = first + 16 * wave + (lane & 15);
  const bool live = t < n;
  const int limit = live ? pos0 + t : -1;  // the last position it may see
  const int stop = min(end, pos0 + min(n, first + kBlockTokens));
  const float none = -std::numeric_limits<float>::infinity();
  const std::size_t cell = static_cast<std::size_t>(t) * n_head + h;

  v16h q[kKey / 16];
  {
    // A lane past the last token takes that token's row and sees no position.
    const float* const row =
        query + (static_cast<std::size_t>(min(t, n - 1)) * n_head + h) * kKey;
#pragma unroll
    for (int d = 0; d < kKey / 16; ++d) {
      unsigned* const dst = reinterpret_cast<unsigned*>(&q[d]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 x = reinterpret_cast<const float4*>(row)[4 * d + i];
        dst[2 * i] = Settled(Pack2(x.x * scale, x.y * scale));
        dst[2 * i + 1] = Settled(Pack2(x.z * scale, x.w * scale));
      }
      Fence();
    }
  }
  v8f y[kValue / 16];
  float top = none;
  float sum = 0.f;
  if (resume != 0 && live) {
    top = state[2 * cell];
    sum = state[2 * cell + 1];
#pragma unroll
    for (int i = 0; i < kValue / 16; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        y[i][e] = sums[cell * kValue + 16 * i + 2 * e + half];
  } else {
#pragma unroll
    for (int i = 0; i < kValue / 16; ++i)
      y[i] = Zero8();
  }

  const __half* const head_keys =
      keys + static_cast<std::size_t>(h) * window * kKey;
  const __half* const head_values =
      values + static_cast<std::size_t>(h) * (window / kStep) * kValueStep;
  constexpr int kKeyLoads = kStep * kKey / 8 / kThreads;
  constexpr int kValueLoads = kValueStep / 8 / kThreads;
  uint4 raw[kKeyLoads + kValueLoads];
  // The rows of the step at `base`, read while the step before it runs.
  const auto fetch = [&](int base) {
    const std::size_t at = static_cast<std::size_t>(base - begin);
    const auto* k = reinterpret_cast<const uint4*>(head_keys + at * kKey);
    const auto* v = reinterpret_cast<const uint4*>(head_values +
                                                   at / kStep * kValueStep);
#pragma unroll
    for (int i = 0; i < kKeyLoads; ++i)
      raw[i] = At(k + kThreads * i, static_cast<unsigned>(tid));
#pragma unroll
    for (int i = 0; i < kValueLoads; ++i)
      raw[kKeyLoads + i] = At(v + kThreads * i, static_cast<unsigned>(tid));
  };
  if (begin < stop)
    fetch(begin);
  for (int base = begin; base < stop; base += kStep) {
#pragma unroll
    for (int i = 0; i < kKeyLoads; ++i) {
      const int at = tid + kThreads * i;
      *reinterpret_cast<uint4*>(&lds.k[at / (kKey / 8)][at % (kKey / 8) * 8]) =
          raw[i];
    }
#pragma unroll
    for (int i = 0; i < kValueLoads; ++i) {
      const int at = tid + kThreads * i;
      *reinterpret_cast<uint4*>(
          &lds.v[at / (kStep / 8)][at % (kStep / 8) * 8]) = raw[kKeyLoads + i];
    }
    LdsSync();
    if (base + kStep < stop)
      fetch(base + kStep);

    v8f s[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      s[i] = Zero8();
#pragma unroll
      for (int d = 0; d < kKey / 16; ++d) {
        s[i] = SR_WMMA_F16(Rows16(lds.k, 16 * i, 16 * d), q[d], s[i]);
        if ((d & 1) != 0)
          Fence();
      }
    }
    float most = none;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        s[i][e] = base + 16 * i + 2 * e + half <= limit ? s[i][e] : none;
        most = fmaxf(most, s[i][e]);
      }
    most = fmaxf(most, OtherHalfF(most));
    const bool higher = most > top;
    if (__builtin_amdgcn_ballot_w32(higher) != 0) {
      const float f = higher ? exp2f(top - most) : 1.f;
      top = higher ? most : top;
      sum *= f;
#pragma unroll
      for (int i = 0; i < kValue / 16; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          y[i][e] *= f;
    }
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        s[i][e] = s[i][e] > none ? exp2f(s[i][e] - top) : 0.f;
        part += s[i][e];
      }
    sum += part + OtherHalfF(part);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const v16h p = AsFactor(s[i]);
#pragma unroll
      for (int j = 0; j < kValue / 16; ++j) {
        y[j] = SR_WMMA_F16(Rows16(lds.v, 16 * j, 16 * i), p, y[j]);
        if ((j & 1) != 0)
          Fence();
      }
    }
    LdsSync();
  }
  if (!live)
    return;
  if (last == 0) {
    if (half == 0) {
      state[2 * cell] = top;
      state[2 * cell + 1] = sum;
    }
#pragma unroll
    for (int i = 0; i < kValue / 16; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        sums[cell * kValue + 16 * i + 2 * e + half] = y[i][e];
    return;
  }
  const float f = 1.f / (1.f + expf(-gate[cell])) / sum;
#pragma unroll
  for (int i = 0; i < kValue / 16; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      out[cell * kValue + 16 * i + 2 * e + half] = __float2half(y[i][e] * f);
}

// The cache rows of a window in F16.
__global__ void NarrowRowsKernel(const float* __restrict__ rows,
                                 __half* __restrict__ out, std::size_t pitch,
                                 int n) {
  const int i =
      static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int row = i / (kRow / 4);
  if (row >= n)
    return;
  const int c = i % (kRow / 4);
  const float4 x = reinterpret_cast<const float4*>(
      rows + static_cast<std::size_t>(row) * pitch)[c];
  __half2* const dst = reinterpret_cast<__half2*>(
      out + static_cast<std::size_t>(row) * kRow + 4 * c);
  dst[0] = __floats2half2_rn(x.x, x.y);
  dst[1] = __floats2half2_rn(x.z, x.w);
}

bool Covers(const MlaShape& sh) {
  return sh.nope == kPlainKey && sh.rot == kRope && sh.kv == kLatent &&
         sh.head_k == kKey && sh.head_v == kValue && sh.n_head > 0;
}

struct Counts {
  std::size_t rows, keys, values, sums, scale;
};
Counts CountsOf(int cap, int window, const MlaShape& sh) {
  const std::size_t w = static_cast<std::size_t>(window);
  const std::size_t heads = static_cast<std::size_t>(sh.n_head);
  const std::size_t cells = static_cast<std::size_t>(cap) * heads;
  return {w * kRow, heads * w * kKey, heads * w * kValue, cells * kValue,
          2 * cells};
}

}  // namespace

std::size_t mla_wide_bytes(int cap, int window, const MlaShape& sh) {
  const Counts c = CountsOf(cap, window, sh);
  return (c.rows + c.keys + c.values) * sizeof(__half) +
         (c.sums + c.scale) * sizeof(float);
}

MlaWide* mla_wide_new(int cap, int window, const MlaShape& sh) {
  if (cap <= 0 || window <= 0 || window % kBlockRows != 0 || !Covers(sh))
    return nullptr;
  const Counts c = CountsOf(cap, window, sh);
  auto* s = new MlaWide();
  s->cap = cap;
  s->window = window;
  s->n_head = sh.n_head;
  if (hipMalloc(&s->rows, c.rows * sizeof(__half)) != hipSuccess ||
      hipMalloc(&s->keys, c.keys * sizeof(__half)) != hipSuccess ||
      hipMalloc(&s->values, c.values * sizeof(__half)) != hipSuccess ||
      hipMalloc(&s->sums, c.sums * sizeof(float)) != hipSuccess ||
      hipMalloc(&s->scale, c.scale * sizeof(float)) != hipSuccess) {
    mla_wide_free(s);
    return nullptr;
  }
  return s;
}

void mla_wide_free(MlaWide* s) noexcept {
  if (s == nullptr)
    return;
  for (void* p : {static_cast<void*>(s->rows), static_cast<void*>(s->keys),
                  static_cast<void*>(s->values), static_cast<void*>(s->sums),
                  static_cast<void*>(s->scale)}) {
    if (p != nullptr)
      (void)hipFree(p);
  }
  delete s;
}

bool mla_wide_attn(const MlaShape& sh, const MlaScalars& sc,
                   const MlaWeights& w, const MlaCache& cache, int n_pos,
                   const MlaInputs& in, MlaWide* s, __half* out,
                   hipStream_t stream) {
  const int n = in.n_tokens;
  if (s == nullptr || out == nullptr || !Covers(sh) || s->n_head != sh.n_head ||
      n <= 0 || n > s->cap || n_pos < n || n_pos > cache.max_pos ||
      in.n_seqs != 1 || in.q.p == nullptr || in.q.s_tok != sh.q_dim() ||
      in.gate.p == nullptr || in.gate.s_tok != sh.n_head ||
      cache.kv == nullptr || cache.s_pos < kRow || w.wk_b == nullptr ||
      w.wv_b == nullptr) {
    return false;
  }
  // Scores are exponents of two.
  constexpr double kLog2E = 1.4426950408889634;
  const double kq = sc.kq_scale != 0.0f
                        ? static_cast<double>(sc.kq_scale)
                        : 1.0 / std::sqrt(static_cast<double>(sh.head_k));
  const auto scale = static_cast<float>(kq * kLog2E);
  const auto heads = static_cast<unsigned>(sh.n_head);
  (void)hipGetLastError();
  for (int begin = 0; begin < n_pos; begin += s->window) {
    const int end = std::min(begin + s->window, n_pos);
    const int live = end - begin;
    NarrowRowsKernel<<<static_cast<unsigned>(
                           (live * (kRow / 4) + kThreads - 1) / kThreads),
                       kThreads, 0, stream>>>(
        cache.kv + static_cast<std::size_t>(begin) *
                       static_cast<std::size_t>(cache.s_pos),
        s->rows, static_cast<std::size_t>(cache.s_pos), live);
    ExpandKernel<<<dim3(static_cast<unsigned>((live + kBlockRows - 1) /
                                              kBlockRows),
                        heads),
                   kThreads, 0, stream>>>(s->rows, w.wk_b, w.wv_b, s->keys,
                                          s->values, live, s->window);
    AttendKernel<<<dim3(static_cast<unsigned>((n + kBlockTokens - 1) /
                                              kBlockTokens),
                        heads),
                   kThreads, 0, stream>>>(
        in.q.p, in.gate.p, s->keys, s->values, s->sums, s->scale, out, n,
        sh.n_head, n_pos - n, begin, end, s->window, scale, begin > 0 ? 1 : 0,
        end == n_pos ? 1 : 0);
  }
  return hipGetLastError() == hipSuccess;
}

}  // namespace ling3
