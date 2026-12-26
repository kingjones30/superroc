#include <cmath>
#include <cstdio>
#include <limits>

#include "ling3_moe.hpp"
#include "ling3_prefill16.hpp"
#include "ling3_quant.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace ling3 {
namespace {

namespace f16 = ::superroc::models::qwen38_flash_next::rocm;

constexpr int kThreads = 256;
constexpr int kTileRows = 128;

// Slots per expert, and in counts[n_expert] whether any row was refused.
__global__ void CountKernel(const int* __restrict__ ids,
                            const int* __restrict__ rc,
                            std::uint32_t* __restrict__ counts, int n,
                            int n_used, int n_expert) {
  const int i =
      static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  if (i >= n * n_used) {
    return;
  }
  const int e = ids[i];
  const bool bad = e < 0 || e >= n_expert ||
                   (i % n_used == 0 && rc != nullptr && rc[i / n_used] != 0);
  if (bad) {
    atomicAdd(counts + n_expert, 1u);
  } else {
    atomicAdd(counts + e, 1u);
  }
}

// The glue between the products. One wave per token holds the whole row, so
// each step reads its inputs once: residual sum, norm and the F16 copy the
// next products read.
constexpr int kRowQuads = 20;  // float4 per lane: 2,560 values a row
constexpr int kRowDim = kRowQuads * 4 * 32;

template<typename T>
__device__ __forceinline__ T At(const T* base, std::size_t at) {
  __asm__("" : "+s"(base));
  return base[at];
}

// Four halves in two words.
__device__ __forceinline__ float4 Wide4(uint2 v) {
  const auto* two = reinterpret_cast<const __half2*>(&v);
  const float2 lo = __half22float2(two[0]);
  const float2 hi = __half22float2(two[1]);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 Narrow4(float4 v) {
  uint2 out;
  auto* two = reinterpret_cast<__half2*>(&out);
  two[0] = __floats2half2_rn(v.x, v.y);
  two[1] = __floats2half2_rn(v.z, v.w);
  return out;
}

// out = v / rms(v) * gamma, the row over the wave's lanes.
__device__ __forceinline__ void StoreNormed(const float4 (&v)[kRowQuads],
                                            const float* gamma, float eps,
                                            __half* out) {
  const unsigned lane = threadIdx.x & 31u;
  float square = 0.f;
#pragma unroll
  for (int i = 0; i < kRowQuads; ++i)
    square +=
        v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    square += __shfl_xor(square, off, 32);
  const float scale = rsqrtf(square / static_cast<float>(kRowDim) + eps);
#pragma unroll
  for (int i = 0; i < kRowQuads; ++i) {
    const float4 g = At(reinterpret_cast<const float4*>(gamma) + 32 * i, lane);
    reinterpret_cast<uint2*>(out)[32 * i + static_cast<int>(lane)] =
        Narrow4(make_float4(scale * v[i].x * g.x, scale * v[i].y * g.y,
                            scale * v[i].z * g.z, scale * v[i].w * g.w));
  }
}

// sum = x + add (sum may be null), norm = its RMS norm times gamma in F16.
__global__ void NormKernel(const float* __restrict__ x,
                           const __half* __restrict__ add,
                           const float* __restrict__ gamma,
                           float* __restrict__ sum, __half* __restrict__ norm,
                           int n, float eps) {
  const int t =
      static_cast<int>(blockIdx.x) * 8 +
      static_cast<int>(__builtin_amdgcn_readfirstlane(threadIdx.x >> 5));
  if (t >= n)
    return;
  const unsigned lane = threadIdx.x & 31u;
  const std::size_t row = static_cast<std::size_t>(t) * kRowDim;
  float4 v[kRowQuads];
#pragma unroll
  for (int i = 0; i < kRowQuads; ++i)
    v[i] = At(reinterpret_cast<const float4*>(x + row) + 32 * i, lane);
  if (add != nullptr) {
#pragma unroll
    for (int i = 0; i < kRowQuads; ++i) {
      const float4 a =
          Wide4(At(reinterpret_cast<const uint2*>(add + row) + 32 * i, lane));
      v[i] =
          make_float4(v[i].x + a.x, v[i].y + a.y, v[i].z + a.z, v[i].w + a.w);
    }
  }
  if (sum != nullptr) {
#pragma unroll
    for (int i = 0; i < kRowQuads; ++i)
      reinterpret_cast<float4*>(sum + row)[32 * i + static_cast<int>(lane)] =
          v[i];
  }
  StoreNormed(v, gamma, eps, norm + row);
}

// y = residual + the slots in slot order + the plain layer; with gamma also
// norm = its RMS norm times gamma in F16.
__global__ void SumKernel(const __half* __restrict__ parts,
                          const __half* __restrict__ plain,
                          const float* __restrict__ weights,
                          const float* __restrict__ residual,
                          const float* __restrict__ gamma,
                          float* __restrict__ y, __half* __restrict__ norm,
                          int n, int n_used, float eps) {
  const int t =
      static_cast<int>(blockIdx.x) * 8 +
      static_cast<int>(__builtin_amdgcn_readfirstlane(threadIdx.x >> 5));
  if (t >= n)
    return;
  const unsigned lane = threadIdx.x & 31u;
  const std::size_t row = static_cast<std::size_t>(t) * kRowDim;
  float4 v[kRowQuads];
#pragma unroll
  for (int i = 0; i < kRowQuads; ++i)
    v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  const auto add = [&](const __half* from, float w) {
#pragma unroll
    for (int i = 0; i < kRowQuads; ++i) {
      const float4 a =
          Wide4(At(reinterpret_cast<const uint2*>(from) + 32 * i, lane));
      v[i] = make_float4(v[i].x + w * a.x, v[i].y + w * a.y, v[i].z + w * a.z,
                         v[i].w + w * a.w);
    }
  };
  for (int s = 0; s < n_used; ++s) {
    add(parts + (static_cast<std::size_t>(t) * n_used + s) * kRowDim,
        weights[t * n_used + s]);
  }
  if (plain != nullptr)
    add(plain + row, 1.f);
  if (residual != nullptr) {
#pragma unroll
    for (int i = 0; i < kRowQuads; ++i) {
      const float4 a =
          At(reinterpret_cast<const float4*>(residual + row) + 32 * i, lane);
      v[i] =
          make_float4(a.x + v[i].x, a.y + v[i].y, a.z + v[i].z, a.w + v[i].w);
    }
  }
#pragma unroll
  for (int i = 0; i < kRowQuads; ++i)
    reinterpret_cast<float4*>(y + row)[32 * i + static_cast<int>(lane)] = v[i];
  if (gamma != nullptr)
    StoreNormed(v, gamma, eps, norm + row);
}

__device__ __forceinline__ float Probability(float logit) {
  return 1.0f / (1.0f + expf(-logit));
}

// The status PickKernel leaves on a row it cannot settle.
constexpr int kTied = 16;
// Scores this close count as equal: both kernels compute a score from the same
// logit, but may round its last bits differently.
constexpr float kTieGap = 2e-6f;

// The n_used best experts of a token by probability + bias, best first; the
// weights are the probabilities without the bias, over their sum when `norm`,
// times `scale`. With more than one group only the experts of the n_group_used
// best groups take part; a group counts as much as its two best experts
// together. The model's order among equal scores is the one its sorting network
// leaves, which no rule on the numbers reproduces: a row in which such a pair
// touches the kept experts or the last kept group gets the status kTied, and
// ling3_route_fast_marked picks it again. One wave per token; a lane holds
// every 32nd four logits.
__global__ void PickKernel(const float* __restrict__ logits,
                           const float* __restrict__ bias,
                           int* __restrict__ ids, float* __restrict__ weights,
                           int* __restrict__ rc, int n, int n_expert,
                           int n_used, int n_groups, int n_group_used,
                           float scale, int norm) {
  constexpr int kQuads = 4;
  const int t =
      static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
  if (t >= n) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const float* row = logits + static_cast<std::size_t>(t) * n_expert;
  const float none = -std::numeric_limits<float>::infinity();
  float score[kQuads * 4];
#pragma unroll
  for (int g = 0; g < kQuads; ++g) {
    const int at = lane + 32 * g;
    const bool live = 4 * at < n_expert;
    const float4 x = live ? reinterpret_cast<const float4*>(row)[at]
                          : make_float4(none, none, none, none);
    const float4 b = live && bias != nullptr
                         ? reinterpret_cast<const float4*>(bias)[at]
                         : make_float4(0.f, 0.f, 0.f, 0.f);
    score[4 * g] = live ? Probability(x.x) + b.x : none;
    score[4 * g + 1] = live ? Probability(x.y) + b.y : none;
    score[4 * g + 2] = live ? Probability(x.z) + b.z : none;
    score[4 * g + 3] = live ? Probability(x.w) + b.w : none;
  }
  bool tied = false;
  if (n_groups > 1) {
    // Lane g holds what group g's two best experts score together.
    const int size = n_expert / n_groups;
    float total = none;
    for (int g = 0; g < n_groups; ++g) {
      float first = none, second = none;
#pragma unroll
      for (int i = 0; i < kQuads * 4; ++i) {
        if (4 * (lane + 32 * (i >> 2)) / size != g)
          continue;
        if (score[i] > first) {
          second = first;
          first = score[i];
        } else if (score[i] > second) {
          second = score[i];
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float a = __shfl_xor(first, off, 32);
        const float b = __shfl_xor(second, off, 32);
        if (a > first) {
          second = first > b ? first : b;
          first = a;
        } else if (a > second) {
          second = a;
        }
      }
      if (lane == g)
        total = first + second;
    }
    int ahead = 0;  // groups in front of this lane's
    int level = 0;  // groups that score the same
    for (int g = 0; g < n_groups; ++g) {
      const float other = __shfl(total, g, 32);
      ahead += other > total || (other == total && g < lane) ? 1 : 0;
      level += g != lane && fabsf(other - total) <= kTieGap ? 1 : 0;
    }
    const int kept = ahead < n_group_used ? 1 : 0;
    // The last kept group and the first one left out score the same.
    int above = 0;
    for (int g = 0; g < n_groups; ++g)
      above += __shfl(total, g, 32) > total + kTieGap ? 1 : 0;
    const int edge =
        lane < n_groups && above < n_group_used && above + level >= n_group_used
            ? 1
            : 0;
    for (int g = 0; g < n_groups; ++g)
      tied = tied || __shfl(edge, g, 32) != 0;
#pragma unroll
    for (int q = 0; q < kQuads; ++q) {
      const int g = 4 * (lane + 32 * q) / size;
      if (g >= n_groups || __shfl(kept, g < 32 ? g : 0, 32) == 0) {
        score[4 * q] = score[4 * q + 1] = none;
        score[4 * q + 2] = score[4 * q + 3] = none;
      }
    }
  }
  bool bad = false;
  float mine = 0.f;
  float last = none;
  // One round more than there are picks: the first expert left out may score
  // the same as the last one kept.
  for (int s = 0; s <= n_used; ++s) {
    float best = none;
    int slot = -1;
#pragma unroll
    for (int i = 0; i < kQuads * 4; ++i) {
      if (score[i] > best) {
        best = score[i];
        slot = i;
      }
    }
    const int own =
        slot < 0 ? n_expert : 4 * (lane + 32 * (slot >> 2)) + (slot & 3);
    float top = best;
    int id = own;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float other = __shfl_xor(top, off, 32);
      const int other_id = __shfl_xor(id, off, 32);
      if (other > top || (other == top && other_id < id)) {
        top = other;
        id = other_id;
      }
    }
    tied = tied || (s > 0 && top >= last - kTieGap);
    last = top;
    if (s == n_used)
      break;
    bad = bad || id >= n_expert;
#pragma unroll
    for (int i = 0; i < kQuads * 4; ++i) {
      if (id == own && i == slot) {
        score[i] = none;
      }
    }
    if (lane == s) {
      ids[static_cast<std::size_t>(t) * n_used + s] = bad ? 0 : id;
      mine = bad ? 0.f : Probability(row[id]);
    }
  }
  float sum = 0.f;
  for (int s = 0; s < n_used; ++s) {
    sum += __shfl(mine, s, 32);
  }
  if (lane < n_used) {
    float w = mine;
    if (norm != 0) {
      w /= sum < LING3_WEIGHT_SUM_MIN ? LING3_WEIGHT_SUM_MIN : sum;
    }
    if (scale != 0.f && scale != 1.f) {
      w *= scale;
    }
    weights[static_cast<std::size_t>(t) * n_used + lane] = w;
  }
  if (lane == 0) {
    rc[t] = bad ? 1 : tied ? kTied : 0;
  }
}

f16::WeightType WeightTypeOf(int type) {
  return type == LING3_Q4_0_ROCMFP4_FAST ? f16::WeightType::kQ4_0_ROCMFP4_FAST
                                         : f16::WeightType::kQ4_0_ROCMFP4;
}

// No bound on a layer without one, as ling3_swiglu_elem reads it.
float Limit(float limit) {
  return limit > LING3_CLAMP_EPS ? limit
                                 : std::numeric_limits<float>::infinity();
}

bool Alloc(Prefill16* s, void** p, std::size_t bytes) {
  if (hipMalloc(p, bytes + 256) != hipSuccess) {
    *p = nullptr;
    return false;
  }
  s->allocs.push_back(*p);
  return true;
}

struct Sizes {
  std::size_t x, inner, h, down, router, logits, words, rows, tiles, cap;
};

Sizes SizesOf(int cap, int n_used, int n_expert, int hidden, int inner,
              int n_ff, int n_ff_dense) {
  Sizes z{};
  const std::size_t c = static_cast<std::size_t>(cap);
  const std::size_t slots = c * static_cast<std::size_t>(n_used);
  const std::size_t routed = slots * static_cast<std::size_t>(n_ff);
  const std::size_t plain = c * static_cast<std::size_t>(n_ff_dense);
  z.cap = c;
  z.x = c * static_cast<std::size_t>(hidden);
  z.inner = c * static_cast<std::size_t>(inner);
  z.h = routed > plain ? routed : plain;
  z.down = (slots + c) * static_cast<std::size_t>(hidden);
  z.router =
      static_cast<std::size_t>(n_expert) * static_cast<std::size_t>(hidden);
  z.logits = c * static_cast<std::size_t>(n_expert);
  z.words = static_cast<std::size_t>(n_expert) + 1;
  z.rows = f16::RoutedCompactRows(slots, static_cast<std::size_t>(n_expert));
  z.tiles = slots / kTileRows + static_cast<std::size_t>(n_expert) + 1;
  return z;
}

}  // namespace

std::size_t prefill16_bytes(int cap, int n_used, int n_expert, int hidden,
                            int inner, int n_ff, int n_ff_dense) {
  const Sizes z =
      SizesOf(cap, n_used, n_expert, hidden, inner, n_ff, n_ff_dense);
  return (z.x + z.inner + z.h + z.down + z.router) * sizeof(__half) +
         (z.logits + 3 * z.words + 2 * z.rows + 2 * z.tiles + z.cap + 2) *
             sizeof(std::int32_t);
}

Prefill16* prefill16_new(int cap, int n_used, int n_expert, int hidden,
                         int inner, int n_ff, int n_ff_dense) {
  if (cap <= 0 || n_used <= 0 || n_expert <= 0 || hidden <= 0 ||
      hidden != kRowDim || inner <= 0 || n_ff <= 0 || n_ff % 64 != 0) {
    return nullptr;
  }
  const Sizes z =
      SizesOf(cap, n_used, n_expert, hidden, inner, n_ff, n_ff_dense);
  auto* s = new Prefill16();
  s->cap = cap;
  s->n_used = n_used;
  s->n_expert = n_expert;
  s->hidden = hidden;
  s->n_ff_max = n_ff > n_ff_dense ? n_ff : n_ff_dense;
  const auto half = [&](__half** p, std::size_t n) {
    return Alloc(s, reinterpret_cast<void**>(p), n * sizeof(__half));
  };
  const auto word = [&](void* p, std::size_t n) {
    return Alloc(s, static_cast<void**>(p), n * sizeof(std::int32_t));
  };
  bool ok = half(&s->x, z.x) && half(&s->inner, z.inner) && half(&s->h, z.h) &&
            half(&s->down, z.down) && half(&s->router, z.router) &&
            word(&s->logits, z.logits) && word(&s->counts, z.words) &&
            word(&s->bounds, z.words) && word(&s->cursors, z.words) &&
            word(&s->rows_token, z.rows) && word(&s->rows_slot, z.rows) &&
            word(&s->tiles, z.tiles) && word(&s->one_rows, z.cap) &&
            word(&s->one_tiles, z.tiles) && word(&s->one_bounds, 2);
  if (ok) {
    std::vector<std::int32_t> rows(z.cap);
    for (std::size_t i = 0; i < z.cap; ++i) {
      rows[i] = static_cast<std::int32_t>(i);
    }
    std::vector<std::int32_t> tiles((z.cap + kTileRows - 1) / kTileRows);
    for (std::size_t i = 0; i < tiles.size(); ++i) {
      tiles[i] = static_cast<std::int32_t>(i << 16);
    }
    ok = hipMemcpy(s->one_rows, rows.data(), rows.size() * sizeof(rows[0]),
                   hipMemcpyHostToDevice) == hipSuccess &&
         hipMemcpy(s->one_tiles, tiles.data(), tiles.size() * sizeof(tiles[0]),
                   hipMemcpyHostToDevice) == hipSuccess;
  }
  if (!ok) {
    prefill16_free(s);
    return nullptr;
  }
  s->host_counts.resize(z.words);
  s->host_tiles.reserve(z.tiles);
  return s;
}

void prefill16_free(Prefill16* s) noexcept {
  if (s == nullptr) {
    return;
  }
  for (void* p : s->allocs) {
    (void)hipFree(p);
  }
  delete s;
}

bool prefill16_type(int type) {
  return type == LING3_Q4_0_ROCMFP4 || type == LING3_Q4_0_ROCMFP4_FAST;
}

void prefill16_narrow(const float* x, __half* out, std::size_t count,
                      hipStream_t stream) {
  f16::NarrowActivations(x, out, false, count, stream);
}

bool prefill16_dense(int type, const void* w, const __half* x, float* y, int n,
                     int rows, int k, hipStream_t stream) {
  return prefill16_type(type) &&
         f16::Fp4DenseF16Gemm(w, x, y, static_cast<std::size_t>(n),
                              static_cast<std::size_t>(rows),
                              static_cast<std::size_t>(k),
                              type == LING3_Q4_0_ROCMFP4_FAST, stream);
}

bool prefill16_dense_f32(Prefill16* s, const float* w, float* y, int n,
                         int rows, hipStream_t stream) {
  if (w == nullptr || n <= 0 || n > s->cap || rows <= 0 || rows > s->n_expert) {
    return false;
  }
  const std::size_t m = static_cast<std::size_t>(rows);
  const std::size_t k = static_cast<std::size_t>(s->hidden);
  prefill16_narrow(w, s->router, m * k, stream);
  return f16::UnquantizedF16Gemm(s->router, s->x, y,
                                 static_cast<std::size_t>(n), m, k, stream);
}

bool prefill16_dense_half(int type, const void* w, const __half* x, __half* y,
                          int n, int rows, int k, hipStream_t stream) {
  return prefill16_type(type) &&
         f16::Fp4DenseHalfGemm(w, x, y, static_cast<std::size_t>(n),
                               static_cast<std::size_t>(rows),
                               static_cast<std::size_t>(k),
                               type == LING3_Q4_0_ROCMFP4_FAST, stream);
}

bool prefill16_groups(int n_expert, int n_used, int n_groups,
                      int n_group_used) {
  if (n_groups < 1 || n_groups > 32 || n_group_used < 1 ||
      n_group_used > n_groups || n_expert % n_groups != 0) {
    return false;
  }
  const int size = n_expert / n_groups;
  return size % 4 == 0 && n_used <= n_group_used * size;
}

bool prefill16_route(Prefill16* s, const float* w, const float* bias, int n,
                     int n_groups, int n_group_used, float scale, bool norm,
                     int* ids, float* weights, int* rc, hipStream_t stream) {
  if (w == nullptr || n <= 0 || n > s->cap || s->n_used > 32 ||
      s->n_expert > 512 || s->n_expert % 4 != 0 ||
      !prefill16_groups(s->n_expert, s->n_used, n_groups, n_group_used)) {
    return false;
  }
  if (!prefill16_dense_f32(s, w, s->logits, n, s->n_expert, stream))
    return false;
  PickKernel<<<static_cast<unsigned>((n + 7) / 8), kThreads, 0, stream>>>(
      s->logits, bias, ids, weights, rc, n, s->n_expert, s->n_used, n_groups,
      n_group_used, scale, norm ? 1 : 0);
  return ling3_route_fast_marked(bias, n, s->n_expert, s->n_used, n_groups,
                                 n_group_used, scale, norm ? 1 : 0, ids,
                                 weights, s->logits, rc, kTied,
                                 stream) == LING3_OK;
}

bool prefill16_gated(Prefill16* s, int type, const void* gate, const void* up,
                     int down_type, const void* down, int n, int n_ff,
                     float limit, hipStream_t stream) {
  if (!prefill16_type(type) || !prefill16_type(down_type) || n <= 0 ||
      n > s->cap || n_ff > s->n_ff_max) {
    return false;
  }
  if (s->one_n != n) {
    const std::int32_t b[2] = {0, n};
    if (hipMemcpy(s->one_bounds, b, sizeof(b), hipMemcpyHostToDevice) !=
        hipSuccess) {
      return false;
    }
    s->one_n = n;
  }
  const auto tiles =
      static_cast<std::uint32_t>((n + kTileRows - 1) / kTileRows);
  const std::size_t m = static_cast<std::size_t>(n_ff);
  const std::size_t k = static_cast<std::size_t>(s->hidden);
  __half* out = s->down + static_cast<std::size_t>(s->cap) *
                              static_cast<std::size_t>(s->n_used) * k;
  return f16::RoutedLimitedGatedF16Gemm(gate, up, WeightTypeOf(type), s->x,
                                        s->one_tiles, tiles, s->one_bounds,
                                        s->one_rows, s->one_rows, s->h, m, k,
                                        Limit(limit), stream) &&
         f16::RoutedF16Gemm(down, WeightTypeOf(down_type), s->h, s->one_tiles,
                            tiles, kTileRows, s->one_bounds, s->one_rows,
                            s->one_rows, nullptr, nullptr, out, k, m, stream, 1,
                            256, true);
}

bool prefill16_experts(Prefill16* s, int type, const void* gate, const void* up,
                       int down_type, const void* down, const int* ids,
                       const int* rc, int n, int n_ff, float limit, bool* fault,
                       hipStream_t stream) {
  if (!prefill16_type(type) || !prefill16_type(down_type) || n <= 0 ||
      n > s->cap || n_ff > s->n_ff_max) {
    return false;
  }
  const std::size_t words = static_cast<std::size_t>(s->n_expert) + 1;
  const int slots = n * s->n_used;
  if (hipMemsetAsync(s->counts, 0, words * sizeof(std::uint32_t), stream) !=
      hipSuccess) {
    return false;
  }
  CountKernel<<<static_cast<unsigned>((slots + kThreads - 1) / kThreads),
                kThreads, 0, stream>>>(ids, rc, s->counts, n, s->n_used,
                                       s->n_expert);
  if (hipMemcpyAsync(s->host_counts.data(), s->counts,
                     words * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                     stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    return false;
  }
  if (s->host_counts[words - 1] != 0) {
    *fault = true;
    return false;
  }
  s->host_tiles.clear();
  for (int e = 0; e < s->n_expert; ++e) {
    const std::uint32_t c = s->host_counts[static_cast<std::size_t>(e)];
    for (std::uint32_t j = 0; j * kTileRows < c; ++j) {
      s->host_tiles.push_back(e | static_cast<std::int32_t>(j << 16));
    }
  }
  const auto tiles = static_cast<std::uint32_t>(s->host_tiles.size());
  if (hipMemcpyAsync(s->tiles, s->host_tiles.data(),
                     tiles * sizeof(std::int32_t), hipMemcpyHostToDevice,
                     stream) != hipSuccess) {
    return false;
  }
  f16::RoutedCompact(ids, s->counts, s->bounds, s->cursors, s->rows_token,
                     s->rows_slot, static_cast<std::uint32_t>(n),
                     static_cast<std::uint32_t>(s->n_used),
                     static_cast<std::uint32_t>(s->n_expert), stream);
  const std::size_t m = static_cast<std::size_t>(n_ff);
  const std::size_t k = static_cast<std::size_t>(s->hidden);
  return f16::RoutedLimitedGatedF16Gemm(
             gate, up, WeightTypeOf(type), s->x, s->tiles, tiles, s->bounds,
             s->rows_token, s->rows_slot, s->h, m, k, Limit(limit), stream) &&
         f16::RoutedF16Gemm(down, WeightTypeOf(down_type), s->h, s->tiles,
                            tiles, kTileRows, s->bounds, s->rows_slot,
                            s->rows_slot, nullptr, nullptr, s->down, k, m,
                            stream, 1, 256, true);
}

void prefill16_norm(const float* x, const __half* add, const float* gamma,
                    float eps, float* sum, __half* norm, int n,
                    hipStream_t stream) {
  NormKernel<<<static_cast<unsigned>((n + 7) / 8), kThreads, 0, stream>>>(
      x, add, gamma, sum, norm, n, eps);
}

void prefill16_sum(const Prefill16* s, const float* weights, bool routed,
                   bool plain, const float* residual, const float* gamma,
                   float eps, float* y, __half* norm, int n,
                   hipStream_t stream) {
  const std::size_t base = static_cast<std::size_t>(s->cap) *
                           static_cast<std::size_t>(s->n_used) *
                           static_cast<std::size_t>(s->hidden);
  SumKernel<<<static_cast<unsigned>((n + 7) / 8), kThreads, 0, stream>>>(
      s->down, plain ? s->down + base : nullptr, weights, residual, gamma, y,
      norm, n, routed ? s->n_used : 0, eps);
}

}  // namespace ling3
