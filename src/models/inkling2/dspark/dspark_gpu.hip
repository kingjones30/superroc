#if defined(ENGINE_ENABLE_HIP)

#include "src/models/inkling2/dspark/dspark_gpu.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <hip/hip_cooperative_groups.h>

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace superroc::models {
namespace {

// SUPERROC_DSPARK_OLD_DRAFT_KERNELS=1 (read once) selects the previous
// single-block norm and single-warp attention kernels; the default is the
// row-parallel norm and the block-parallel attention below. Draft rounding
// may differ between them; every draft token is still verified by the target.
bool OldDraftKernels() {
  static const bool old = [] {
    const char* e = std::getenv("SUPERROC_DSPARK_OLD_DRAFT_KERNELS");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return old;
}

// SUPERROC_INK_DSPARK_SHORTLIST=1 (read once): the head and the per-token
// update work on a shortlist of head rows instead of the full vocabulary.
// The list is the 64K text tokens with the largest
// markov_w1 row norms, computed at load from the drafter file's own data
// (sorted ascending). A token outside the shortlist is simply never drafted.
// Unset keeps today's full-vocabulary path exactly.
bool ShortlistEnabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("SUPERROC_INK_DSPARK_SHORTLIST");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return enabled;
}

// Shortlist width in head rows.
constexpr std::uint32_t kShortRows = 65536;

// Device-drafter-round switch (SUPERROC_INK_ROWS2 bit 8, read fresh like the
// rows switches): the verify taps arrive on the device and the inject/draft
// calls skip their host waits. Unset keeps every wait exactly.
inline bool Rows2DrafterRound() {
  return (superroc::models::inkling2::Inkling2Rows2Mask() & 8u) != 0u;
}

float Bf16ToFloatHost(std::uint16_t h) {
  std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
  float f = 0.0F;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// SUPERROC_DSPARK_RING (read once): rolling drafter cache past 1024
// positions. Unset (or not exactly "1") keeps today's code path exactly:
// Inject and SkipTo throw at kMaxPos and every cache row lives at its
// absolute position. When "1", position p writes slot p % kMaxPos, Inject
// and SkipTo accept any position, and every draft attention row reads only
// the last kMaxPos - kBlock committed positions (a window: for p >= kMaxPos
// the oldest slots are overwritten), using the stored absolute position for
// the masks (SkipKey and the local-window test) instead of the slot index.
bool RingCacheEnabled() {
  static const bool ring = [] {
    const char* e = std::getenv("SUPERROC_DSPARK_RING");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return ring;
}

// SUPERROC_DSPARK_PRIME_BATCH (read once): how the batched prefill prime
// computes a chunk. "1" is the mix + fused K/V kernel; "2" is the GEMM
// path (mix, one Q8_0 K and V GEMM per layer, then the norm/RoPE tail).
// Unset, empty or any other value keeps the per-row Inject path.
int PrimeBatchMode() {
  static const int mode = [] {
    const char* e = std::getenv("SUPERROC_DSPARK_PRIME_BATCH");
    if (e == nullptr) {
      return 0;
    }
    if (e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    if (e[0] == '2' && e[1] == '\0') {
      return 2;
    }
    return 0;
  }();
  return mode;
}

// SUPERROC_DSPARK_P_MIN (read once): confidence gate for the draft block.
// Unset or empty selects today's code path exactly (no pmax kernel, no extra
// copy). When set, DraftBlock also returns one float per block row: the
// argmax-token probability p_max[r] = 1 / sum_v exp(l[r][v] - l_max[r]).
struct PminConfig {
  bool enabled = false;
  float value = 0.0F;
};

const PminConfig& GetPminConfig() {
  static const PminConfig config = [] {
    PminConfig c;
    const char* e = std::getenv("SUPERROC_DSPARK_P_MIN");
    if (e == nullptr || e[0] == '\0') {
      return c;
    }
    c.enabled = true;
    c.value = std::strtof(e, nullptr);
    return c;
  }();
  return config;
}

// One workgroup per block row. Each block reads its row's argmax id for
// l_max, then sums exp(l - l_max) over the full vocab with a block-wide
// reduction and writes p_max[row] = 1 / sum.
__global__ void PmaxKernel(const float* __restrict__ logits,
                           const std::uint32_t* __restrict__ ids,
                           float* __restrict__ pmax, int n_rows, int vocab) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= n_rows) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);
  __shared__ float partial[256];
  const std::uint32_t id = ids[row];
  const float* lrow =
      logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab);
  const float lmax = lrow[id];
  float sum = 0.0F;
  for (int i = tid; i < vocab; i += nthreads) {
    sum += expf(lrow[i] - lmax);
  }
  partial[tid] = sum;
  __syncthreads();
  for (int stride = nthreads >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial[tid] += partial[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    pmax[row] = 1.0F / partial[0];
  }
}

// Pinned by the sidecar loader. Kernels use these so the host dot order is
// the same loop the CPU forward writes.
constexpr int kHidden = 2304;
constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kDim = 128;
constexpr int kQ = kHeads * kDim;
constexpr int kKvDim = kKvHeads * kDim;
constexpr int kFf = 9216;
constexpr int kRank = 256;
constexpr int kBlock = 8;
constexpr int kJoint = 5120;
constexpr int kY = 768;
constexpr int kPairs = kDim / 2;
constexpr int kMaxPos = 1024;
constexpr int kArgmaxThreads = 256;
constexpr int kArgmaxBlocks = 128;
constexpr unsigned kVocab = 200058;
constexpr int kQkv = kQ + 2 * kKvDim;

// Values that change every block. The graph is captured once; each replay
// reads this struct, so position and the anchor row are not kernel arguments.
struct DraftVary {
  unsigned token;
  unsigned pos0;
  unsigned hist_end;
  unsigned hist_start[3];
  const float* ctx;
  // 1 when the ring cache is on (SUPERROC_DSPARK_RING=1): history rows are
  // read from slot pos % kMaxPos with pos as the mask position. 0 is today's
  // absolute indexing exactly.
  unsigned ring;
};

struct InkQ8Block {
  std::uint16_t d;
  std::int8_t qs[32];
};
static_assert(sizeof(InkQ8Block) == 34, "Q8_0 block is 34 bytes");

struct Scored {
  float logit;
  std::uint32_t id;
  float sum;
};

__device__ float U32ToF(std::uint32_t u) {
  union {
    std::uint32_t u;
    float f;
  } bits;
  bits.u = u;
  return bits.f;
}

// Same bit path as quant::Fp16ToFloat, including the subnormal scale.
__device__ float Fp16ToFloatDev(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1F;
  const std::uint32_t mant = h & 0x3FF;
  if (exp == 0) {
    if (mant == 0) {
      return U32ToF(sign);
    }
    const float f = (static_cast<float>(mant) / 1024.0F) * ldexpf(1.0F, -14);
    return (h & 0x8000) ? -f : f;
  }
  if (exp == 31) {
    return U32ToF(sign | 0x7F800000U | (mant << 13));
  }
  return U32ToF(sign | ((exp + 112) << 23) | (mant << 13));
}

__device__ float Bf16ToFloatDev(std::uint16_t h) {
  return U32ToF(static_cast<std::uint32_t>(h) << 16);
}

__device__ float SigmoidDev(float x) {
  if (x >= 0.0F) {
    const float z = expf(-x);
    return 1.0F / (1.0F + z);
  }
  const float z = expf(x);
  return z / (1.0F + z);
}

__device__ float SiluDev(float g) {
  if (g > 80.0F) {
    return g;
  }
  if (g < -80.0F) {
    return 0.0F;
  }
  return g / (1.0F + expf(-g));
}

__device__ void Consider(float& best_logit, std::uint32_t& best_id, float logit,
                         std::uint32_t id) {
  const bool a_ok = isfinite(best_logit);
  const bool b_ok = isfinite(logit);
  if (a_ok != b_ok) {
    if (b_ok) {
      best_logit = logit;
      best_id = id;
    }
    return;
  }
  if (!a_ok) {
    if (id < best_id) {
      best_logit = logit;
      best_id = id;
    }
    return;
  }
  if (logit > best_logit || (logit == best_logit && id < best_id)) {
    best_logit = logit;
    best_id = id;
  }
}

__global__ void MixTapsKernel(const float* __restrict__ w,
                              const float* __restrict__ taps,
                              float* __restrict__ mixed) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= kHidden) {
    return;
  }
  mixed[i] = w[0] * taps[i] + w[1] * taps[kHidden + i] +
             w[2] * taps[2 * kHidden + i] + w[3] * taps[3 * kHidden + i];
}

__global__ void RmsRowsKernel(float* __restrict__ dst, const float* __restrict__ src,
                              const float* __restrict__ weight, int rows, int n,
                              float eps) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= rows) {
    return;
  }
  const float* x = src + static_cast<std::size_t>(row) * n;
  float* y = dst + static_cast<std::size_t>(row) * n;
  float sum = 0.0F;
  for (int i = 0; i < n; ++i) {
    sum += x[i] * x[i];
  }
  const float inv = 1.0F / sqrtf(sum / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) {
    y[i] = x[i] * inv * weight[i];
  }
}

// one 256-thread block per row. Thread 0 runs the same serial sum loop
// as RmsRowsKernel (same order, same bytes), then all threads share the
// elementwise scale. Byte-identical to RmsRowsKernel by construction.
__global__ void RmsRowsFastKernel(float* __restrict__ dst,
                                  const float* __restrict__ src,
                                  const float* __restrict__ weight, int rows,
                                  int n, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const float* x = src + static_cast<std::size_t>(row) * n;
  float* y = dst + static_cast<std::size_t>(row) * n;
  __shared__ float s_inv;
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (int i = 0; i < n; ++i) {
      sum += x[i] * x[i];
    }
    s_inv = 1.0F / sqrtf(sum / static_cast<float>(n) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const unsigned stride = blockDim.x;
  for (int i = static_cast<int>(threadIdx.x); i < n;
       i += static_cast<int>(stride)) {
    y[i] = x[i] * inv * weight[i];
  }
}

__global__ void FillMaskKernel(float* __restrict__ hidden,
                               const float* __restrict__ mask) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  constexpr int n = (kBlock - 1) * kHidden;
  if (i < n) {
    hidden[kHidden + i] = mask[i % kHidden];
  }
}

// NEOX pairs (i, i+half). Matches llama.cpp LLM_ARCH_DFLASH / GGML_ROPE_TYPE_NEOX.
__global__ void RopePairsKernel(float* __restrict__ heads, int n_rows,
                                int n_heads, const DraftVary* __restrict__ vary,
                                const float* __restrict__ inv_freq) {
  const int total = n_rows * n_heads * kPairs;
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int pair = idx % kPairs;
  const int head = (idx / kPairs) % n_heads;
  const int row = idx / (kPairs * n_heads);
  float* x = heads + (static_cast<std::size_t>(row) * n_heads + head) * kDim;
  const float angle =
      static_cast<float>(vary->pos0 + static_cast<unsigned>(row)) * inv_freq[pair];
  const float c = cosf(angle);
  const float s = sinf(angle);
  const float x0 = x[pair];
  const float x1 = x[pair + kPairs];
  x[pair] = x0 * c - x1 * s;
  x[pair + kPairs] = x0 * s + x1 * c;
}

__global__ void AddKernel(float* __restrict__ a, const float* __restrict__ b,
                          int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    a[i] += b[i];
  }
}

__global__ void AddBiasKernel(float* __restrict__ y, const float* __restrict__ bias,
                              int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    y[i] += bias[i];
  }
}

__global__ void SwiGluKernel(float* __restrict__ gate, const float* __restrict__ up,
                             int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    gate[i] = SiluDev(gate[i]) * up[i];
  }
}

// One Q8 product wrote [Q | K | V] along each row. RMS and RoPE still see
// the three matrices as separate row-major buffers.
__global__ void SplitQkvKernel(const float* __restrict__ packed,
                               float* __restrict__ query, float* __restrict__ key,
                               float* __restrict__ value) {
  constexpr int kStride = kQkv;
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= kBlock * kStride) {
    return;
  }
  const int row = i / kStride;
  const int col = i - row * kStride;
  const float x = packed[i];
  if (col < kQ) {
    query[row * kQ + col] = x;
  } else if (col < kQ + kKvDim) {
    key[row * kKvDim + (col - kQ)] = x;
  } else {
    value[row * kKvDim + (col - kQ - kKvDim)] = x;
  }
}

// Gate and up are the two halves of one [8, 18432] product. The down GEMM
// reads a packed [8, 9216] activation.
__global__ void SwiGluPackedKernel(const float* __restrict__ packed,
                                   float* __restrict__ gate_out) {
  constexpr int n = kBlock * kFf;
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) {
    return;
  }
  const int row = i / kFf;
  const int col = i - row * kFf;
  const float* src = packed + static_cast<std::size_t>(row) * (2 * kFf);
  gate_out[i] = SiluDev(src[col]) * src[kFf + col];
}

// One warp per output row. Each lane owns a strided slice of K, then a
// butterfly sums the warp. The chassis small-batch GEMM covered these 768
// rows with 24 blocks and stayed near 65 GB/s.
__device__ float WarpSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off);
  }
  return v;
}

__global__ void JointGemvKernel(const std::uint16_t* __restrict__ weight,
                                const float* __restrict__ x,
                                const float* __restrict__ bias,
                                float* __restrict__ y,
                                const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  const std::uint16_t* wrow =
      weight + static_cast<std::size_t>(row) * kJoint;
  float sum = 0.0F;
  for (int i = lane; i < kJoint; i += 32) {
    sum += Bf16ToFloatDev(wrow[i]) * x[i];
  }
  sum = WarpSum(sum);
  if (lane == 0) {
    y[row] = sum + bias[row];
  }
}

// Split, per-head RMS, and NEOX RoPE in one launch. V is copied. The Q
// and K RMS sums are warp reductions over the 128-wide head.
__global__ void PostQkvKernel(const float* __restrict__ packed,
                              float* __restrict__ query, float* __restrict__ key,
                              float* __restrict__ value,
                              const float* __restrict__ q_norm,
                              const float* __restrict__ k_norm,
                              const float* __restrict__ inv_freq,
                              const DraftVary* __restrict__ vary, float eps,
                              int layer_i, float* __restrict__ q0_sum) {
  constexpr int kQHeads = kBlock * kHeads;
  constexpr int kKHeads = kBlock * kKvHeads;
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= kQHeads + kKHeads || static_cast<int>(threadIdx.x) >= 32) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const bool is_q = idx < kQHeads;
  const int local = is_q ? idx : idx - kQHeads;
  const int n_heads = is_q ? kHeads : kKvHeads;
  const int row = local / n_heads;
  const int head = local - row * n_heads;
  const float* src = packed + static_cast<std::size_t>(row) * kQkv;
  const int col0 = (is_q ? 0 : kQ) + head * kDim;
  const float* norm_w = is_q ? q_norm : k_norm;
  float xreg[4];
  float ss = 0.0F;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int i = lane + t * 32;
    const float v = src[col0 + i];
    xreg[t] = v;
    ss += v * v;
  }
  if (layer_i == 0 && is_q && row == 0 && q0_sum != nullptr) {
    float raw = xreg[0] + xreg[1] + xreg[2] + xreg[3];
    raw = WarpSum(raw);
    if (lane == 0) {
      atomicAdd(q0_sum, raw);
    }
  }
  ss = WarpSum(ss);
  const float inv = rsqrtf(ss / static_cast<float>(kDim) + eps);
  float yreg[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    yreg[t] = xreg[t] * inv * norm_w[lane + t * 32];
  }
  float* dst = (is_q ? query : key) + static_cast<std::size_t>(local) * kDim;
  const float angle_base =
      static_cast<float>(vary->pos0 + static_cast<unsigned>(row));
  // NEOX: this lane holds dims (lane, lane+32, lane+64, lane+96).
  {
    const float a0 = yreg[0];
    const float a1 = yreg[1];
    const float b0 = yreg[2];
    const float b1 = yreg[3];
    const float ang0 = angle_base * inv_freq[lane];
    const float ang1 = angle_base * inv_freq[lane + 32];
    const float c0 = cosf(ang0);
    const float s0 = sinf(ang0);
    const float c1 = cosf(ang1);
    const float s1 = sinf(ang1);
    dst[lane] = a0 * c0 - b0 * s0;
    dst[lane + 64] = a0 * s0 + b0 * c0;
    dst[lane + 32] = a1 * c1 - b1 * s1;
    dst[lane + 96] = a1 * s1 + b1 * c1;
  }
  if (!is_q) {
    const int vcol = kQ + kKvDim + head * kDim;
    float* vdst = value + static_cast<std::size_t>(local) * kDim;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int i = lane + t * 32;
      vdst[i] = src[vcol + i];
    }
  }
}

__global__ void SeedPrevKernel(const DraftVary* __restrict__ vary,
                               std::uint32_t* __restrict__ prev) {
  if (threadIdx.x == 0) {
    *prev = vary->token;
  }
}

__global__ void SumRowKernel(const float* __restrict__ row, int n,
                             float* __restrict__ out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  float sum = 0.0F;
  for (int i = 0; i < n; ++i) {
    sum += row[i];
  }
  *out = sum;
}

// One thread per (row, head). The dot, the exp sum, and the value mix run in
// the same key order as the host block: context positions, then the 8 rows.
__device__ float DotDim(const float* a, const float* b) {
  float d = 0.0F;
  for (int i = 0; i < kDim; i += 4) {
    const float4 av = *reinterpret_cast<const float4*>(a + i);
    const float4 bv = *reinterpret_cast<const float4*>(b + i);
    d += av.x * bv.x;
    d += av.y * bv.y;
    d += av.z * bv.z;
    d += av.w * bv.w;
  }
  return d;
}

__device__ bool SkipKey(int local, std::uint32_t pos0, std::uint32_t pos,
                        std::uint32_t window) {
  return local != 0 && pos0 - pos >= window;
}

// Ring slot for a committed history position. The masks keep using the
// absolute position; only the cache row address wraps. With ring off this is
// the position itself (today's code path exactly).
__device__ inline std::uint32_t CacheSlot(const DraftVary* vary,
                                          std::uint32_t pos) {
  return vary->ring ? pos % static_cast<std::uint32_t>(kMaxPos) : pos;
}

// Launch is <<<kBlock * kHeads, 32>>>: one warp per (row, head), not one
// workgroup for the whole block. Keys stay in host order. The 128-wide dot
// is a warp sum so every lane issues loads.
__device__ float WarpDot(const float* a, const float* b) {
  float d = 0.0F;
#pragma unroll
  for (int i = static_cast<int>(threadIdx.x); i < kDim; i += 32) {
    d += a[i] * b[i];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    d += __shfl_xor(d, off);
  }
  return d;
}

__global__ void AttnKernel(const float* __restrict__ query,
                           const float* __restrict__ key,
                           const float* __restrict__ value,
                           const float* __restrict__ cache_k,
                           const float* __restrict__ cache_v,
                           float* __restrict__ out, const DraftVary* __restrict__ vary,
                           int layer_i, std::uint32_t window, int local,
                           float scale) {
  constexpr int kTotal = kBlock * kHeads;
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= kTotal) {
    return;
  }
  const std::uint32_t hist_start = vary->hist_start[layer_i];
  const std::uint32_t hist_end = vary->hist_end;
  const std::uint32_t pos0 = vary->pos0;
  const int lane = static_cast<int>(threadIdx.x);
  const int tok = idx / kHeads;
  const int head = idx % kHeads;
  const int kv_head = head / (kHeads / kKvHeads);
  const float* q = query + (static_cast<std::size_t>(tok) * kHeads + head) * kDim;
  float* dst = out + (static_cast<std::size_t>(tok) * kHeads + head) * kDim;

  float max_s = 0.0F;
  bool any = false;
  for (std::uint32_t pos = hist_start; pos < hist_end; ++pos) {
    if (SkipKey(local, pos0, pos, window)) {
      continue;
    }
    const float s =
        WarpDot(q, cache_k + static_cast<std::size_t>(CacheSlot(vary, pos)) *
                               kKvDim +
                           static_cast<std::size_t>(kv_head) * kDim) *
        scale;
    max_s = any ? fmaxf(max_s, s) : s;
    any = true;
  }
  for (int p = 0; p < kBlock; ++p) {
    if (local && static_cast<std::uint32_t>(p) >= window) {
      continue;
    }
    const float s = WarpDot(q, key + static_cast<std::size_t>(p) * kKvDim +
                                   static_cast<std::size_t>(kv_head) * kDim) *
                    scale;
    max_s = any ? fmaxf(max_s, s) : s;
    any = true;
  }
  if (!any) {
    for (int i = lane; i < kDim; i += 32) {
      dst[i] = 0.0F;
    }
    return;
  }

  float denom = 0.0F;
  for (std::uint32_t pos = hist_start; pos < hist_end; ++pos) {
    if (SkipKey(local, pos0, pos, window)) {
      continue;
    }
    const float s =
        WarpDot(q, cache_k + static_cast<std::size_t>(CacheSlot(vary, pos)) *
                               kKvDim +
                           static_cast<std::size_t>(kv_head) * kDim) *
        scale;
    denom += expf(s - max_s);
  }
  for (int p = 0; p < kBlock; ++p) {
    if (local && static_cast<std::uint32_t>(p) >= window) {
      continue;
    }
    const float s = WarpDot(q, key + static_cast<std::size_t>(p) * kKvDim +
                                   static_cast<std::size_t>(kv_head) * kDim) *
                    scale;
    denom += expf(s - max_s);
  }
  const float inv = 1.0F / (denom + 1.0e-9F);
  float acc0 = 0.0F;
  float acc1 = 0.0F;
  float acc2 = 0.0F;
  float acc3 = 0.0F;
  for (std::uint32_t pos = hist_start; pos < hist_end; ++pos) {
    if (SkipKey(local, pos0, pos, window)) {
      continue;
    }
    const std::size_t crow =
        static_cast<std::size_t>(CacheSlot(vary, pos)) * kKvDim;
    const float* krow = cache_k + crow + static_cast<std::size_t>(kv_head) * kDim;
    const float* vrow = cache_v + crow + static_cast<std::size_t>(kv_head) * kDim;
    const float weight = expf(WarpDot(q, krow) * scale - max_s) * inv;
    acc0 += weight * vrow[lane];
    acc1 += weight * vrow[lane + 32];
    acc2 += weight * vrow[lane + 64];
    acc3 += weight * vrow[lane + 96];
  }
  for (int p = 0; p < kBlock; ++p) {
    if (local && static_cast<std::uint32_t>(p) >= window) {
      continue;
    }
    const float* krow = key + static_cast<std::size_t>(p) * kKvDim +
                        static_cast<std::size_t>(kv_head) * kDim;
    const float* vrow = value + static_cast<std::size_t>(p) * kKvDim +
                        static_cast<std::size_t>(kv_head) * kDim;
    const float weight = expf(WarpDot(q, krow) * scale - max_s) * inv;
    acc0 += weight * vrow[lane];
    acc1 += weight * vrow[lane + 32];
    acc2 += weight * vrow[lane + 64];
    acc3 += weight * vrow[lane + 96];
  }
  dst[lane] = acc0;
  dst[lane + 32] = acc1;
  dst[lane + 64] = acc2;
  dst[lane + 96] = acc3;
}

// one 256-thread block per (token, head); each of the 8 warps takes a
// contiguous range of the candidate cells and keeps a running max / sum /
// weighted V (online softmax); the 8 partials merge in LDS. Same masking
// (SkipKey for history, local && p >= window for the block) and scale as
// AttnKernel. Draft-side reduction order may differ (allowed: the verifier
// fixes the text); masking and scale are exact.
__device__ float WarpDotLane(const float* __restrict__ a,
                             const float* __restrict__ b, int lane) {
  float d = 0.0F;
  for (int i = lane; i < kDim; i += 32) {
    d += a[i] * b[i];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    d += __shfl_xor(d, off);
  }
  return d;
}

__global__ void AttnOnlineKernel(
    const float* __restrict__ query, const float* __restrict__ key,
    const float* __restrict__ value, const float* __restrict__ cache_k,
    const float* __restrict__ cache_v, float* __restrict__ out,
    const DraftVary* __restrict__ vary, int layer_i, std::uint32_t window,
    int local, float scale) {
  constexpr int kTotal = kBlock * kHeads;
  constexpr int kWarps = 8;
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= kTotal) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const std::uint32_t hist_start = vary->hist_start[layer_i];
  const std::uint32_t hist_end = vary->hist_end;
  const std::uint32_t pos0 = vary->pos0;
  const int tok = idx / kHeads;
  const int head = idx % kHeads;
  const int kv_head = head / (kHeads / kKvHeads);
  const float* q = query + (static_cast<std::size_t>(tok) * kHeads + head) * kDim;
  float* dst = out + (static_cast<std::size_t>(tok) * kHeads + head) * kDim;

  const std::uint32_t hist_n = hist_end - hist_start;
  const std::uint32_t total = hist_n + static_cast<std::uint32_t>(kBlock);
  const std::uint32_t chunk = (total + kWarps - 1) / kWarps;
  const std::uint32_t c0 =
      static_cast<std::uint32_t>(warp) * chunk < total
          ? static_cast<std::uint32_t>(warp) * chunk
          : total;
  const std::uint32_t c1 =
      c0 + chunk < total ? c0 + chunk : total;

  float m_w = 0.0F;
  float l_w = 0.0F;
  bool any_w = false;
  float acc0 = 0.0F;
  float acc1 = 0.0F;
  float acc2 = 0.0F;
  float acc3 = 0.0F;
  for (std::uint32_t c = c0; c < c1; ++c) {
    const float* krow = nullptr;
    const float* vrow = nullptr;
    if (c < hist_n) {
      const std::uint32_t pos = hist_start + c;
      if (SkipKey(local, pos0, pos, window)) {
        continue;
      }
      const std::size_t cslot =
          static_cast<std::size_t>(CacheSlot(vary, pos)) * kKvDim;
      krow = cache_k + cslot + static_cast<std::size_t>(kv_head) * kDim;
      vrow = cache_v + cslot + static_cast<std::size_t>(kv_head) * kDim;
    } else {
      const std::uint32_t p = c - hist_n;
      if (local && p >= window) {
        continue;
      }
      krow = key + static_cast<std::size_t>(p) * kKvDim +
             static_cast<std::size_t>(kv_head) * kDim;
      vrow = value + static_cast<std::size_t>(p) * kKvDim +
             static_cast<std::size_t>(kv_head) * kDim;
    }
    const float s = WarpDotLane(q, krow, lane) * scale;
    const float v0 = vrow[lane];
    const float v1 = vrow[lane + 32];
    const float v2 = vrow[lane + 64];
    const float v3 = vrow[lane + 96];
    if (!any_w) {
      m_w = s;
      l_w = 1.0F;
      acc0 = v0;
      acc1 = v1;
      acc2 = v2;
      acc3 = v3;
      any_w = true;
    } else {
      const float m_new = fmaxf(m_w, s);
      const float a_old = expf(m_w - m_new);
      const float a_new = expf(s - m_new);
      acc0 = acc0 * a_old + v0 * a_new;
      acc1 = acc1 * a_old + v1 * a_new;
      acc2 = acc2 * a_old + v2 * a_new;
      acc3 = acc3 * a_old + v3 * a_new;
      l_w = l_w * a_old + a_new;
      m_w = m_new;
    }
  }

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_acc[kWarps * kDim];
  __shared__ float s_gm;
  __shared__ float s_den;
  if (lane == 0) {
    s_m[warp] = m_w;
    s_l[warp] = any_w ? l_w : 0.0F;
  }
  s_acc[warp * kDim + lane] = acc0;
  s_acc[warp * kDim + lane + 32] = acc1;
  s_acc[warp * kDim + lane + 64] = acc2;
  s_acc[warp * kDim + lane + 96] = acc3;
  __syncthreads();
  if (tid == 0) {
    float gm = s_m[0];
    float any = s_l[0];
    for (int w = 1; w < kWarps; ++w) {
      gm = fmaxf(gm, s_m[w]);
      any += s_l[w];
    }
    s_gm = gm;
    float den = 0.0F;
    if (any > 0.0F) {
      for (int w = 0; w < kWarps; ++w) {
        den += s_l[w] * expf(s_m[w] - gm);
      }
    }
    s_den = den;
  }
  __syncthreads();
  if (s_den == 0.0F) {
    if (tid < kDim) {
      dst[tid] = 0.0F;
    }
    return;
  }
  const float inv = 1.0F / (s_den + 1.0e-9F);
  if (tid < kDim) {
    const int d = tid;
    float o = 0.0F;
    for (int w = 0; w < kWarps; ++w) {
      o += s_acc[w * kDim + d] * expf(s_m[w] - s_gm);
    }
    dst[d] = o * inv;
  }
}

__global__ void PackJointKernel(float* __restrict__ joint,
                                const float* __restrict__ state,
                                const float* __restrict__ prev,
                                const float* __restrict__ hidden,
                                const DraftVary* __restrict__ vary,
                                const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  const float* ctx = vary->ctx;
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < kRank) {
    joint[i] = state[i];
  } else if (i < 2 * kRank) {
    joint[i] = prev[i - kRank];
  } else if (i < 2 * kRank + kHidden) {
    joint[i] = hidden[i - 2 * kRank];
  } else if (i < kJoint) {
    joint[i] = ctx[i - 2 * kRank - kHidden];
  }
}

__global__ void HeadStateKernel(const float* __restrict__ y,
                                float* __restrict__ state,
                                float* __restrict__ latent,
                                const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  const int i = static_cast<int>(threadIdx.x);
  if (i >= kRank) {
    return;
  }
  const float gate = SigmoidDev(y[i]);
  const float cand = tanhf(y[kRank + i]);
  state[i] = cand + gate * (state[i] - cand);
  latent[i] = tanhf(y[2 * kRank + i]);
}

__global__ void AddSoftcapKernel(const float* __restrict__ hidden_logit,
                                 const float* __restrict__ corr_logit,
                                 float* __restrict__ out, int n, float cap,
                                 const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    const float raw = hidden_logit[i] + corr_logit[i];
    out[i] = cap * tanhf(raw / cap);
  }
}

// hidden_out is BF16 [hidden, rank], ne0 = rank. Column j becomes row j of
// `cols` so a batched output product can build one logit basis per column.
__global__ void GatherHiddenColumnsKernel(const std::uint16_t* __restrict__ w,
                                          float* __restrict__ cols) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int n = kHidden * kRank;
  if (idx >= n) {
    return;
  }
  const int row = idx / kRank;
  const int col = idx - row * kRank;
  cols[static_cast<std::size_t>(col) * kHidden + row] = Bf16ToFloatDev(w[idx]);
}

// Markov-context sidecar: basis[j][s] = markov_w2[token(s)][j] and
// bias_logit[s] = markov_w2_bias[token(s)], token(s) = id_map ? id_map[s] : s.
// One workgroup per head row s reads its kRank BF16 row coalesced and
// scatters the column. `basis` is [kRank][rows], the layout the folded head
// reads.
__global__ void MarkovW2BasisKernel(const std::uint16_t* __restrict__ w2,
                                    const float* __restrict__ w2_bias,
                                    const std::uint32_t* __restrict__ id_map,
                                    float* __restrict__ basis,
                                    float* __restrict__ bias_logit,
                                    int rows) {
  const int s = static_cast<int>(blockIdx.x);
  if (s >= rows) {
    return;
  }
  const std::uint32_t id =
      id_map != nullptr ? id_map[s] : static_cast<std::uint32_t>(s);
  const std::uint16_t* row = w2 + static_cast<std::size_t>(id) * kRank;
  const int j = static_cast<int>(threadIdx.x);
  if (j < kRank) {
    basis[static_cast<std::size_t>(j) * static_cast<std::size_t>(rows) + s] =
        Bf16ToFloatDev(row[j]);
  }
  if (j == 0) {
    bias_logit[s] = w2_bias[id];
  }
}

// logits = softcap(Out(hidden) + Out(bias) + sum_j latent[j] * Out(column_j)).
// `basis` is [rank, vocab], the layout LaunchBatchedQuantGEMMFp32 writes.
// The quant dot is linear in the activation, so this is the same map as a
// second product with the summed correction. The fp32 add order differs.
// Pairs keep the 8-byte loads aligned: vocab is even, and each row starts
// on an even float because the row stride is vocab.
__global__ void BasisSoftcapKernel(const float* __restrict__ hidden_logit,
                                   const float* __restrict__ basis,
                                   const float* __restrict__ bias_logit,
                                   const float* __restrict__ latent,
                                   float* __restrict__ out, int vocab,
                                   float cap, const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  __shared__ float lat[kRank];
  if (threadIdx.x < kRank) {
    lat[threadIdx.x] = latent[threadIdx.x];
  }
  __syncthreads();
  const int n2 = vocab >> 1;
  const int pair = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pair < n2) {
    const int v = pair * 2;
    const float2 bias = *reinterpret_cast<const float2*>(bias_logit + v);
    float acc0 = bias.x;
    float acc1 = bias.y;
#pragma unroll 8
    for (int j = 0; j < kRank; ++j) {
      const float2 w = *reinterpret_cast<const float2*>(
          basis + static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab) +
          v);
      const float scale = lat[j];
      acc0 += scale * w.x;
      acc1 += scale * w.y;
    }
    const float2 hidden = *reinterpret_cast<const float2*>(hidden_logit + v);
    float2 y;
    y.x = cap * tanhf((hidden.x + acc0) / cap);
    y.y = cap * tanhf((hidden.y + acc1) / cap);
    *reinterpret_cast<float2*>(out + v) = y;
  }
  if ((vocab & 1) != 0 && pair == 0) {
    const int v = vocab - 1;
    float acc = bias_logit[v];
    for (int j = 0; j < kRank; ++j) {
      acc += lat[j] * basis[static_cast<std::size_t>(j) * vocab + v];
    }
    out[v] = cap * tanhf((hidden_logit[v] + acc) / cap);
  }
}

// Same sum as BasisSoftcapKernel, reading a BF16 copy of the basis so each
// link moves half as many bytes. The convert is round-to-nearest at load.
__global__ void BasisSoftcapBf16Kernel(const float* __restrict__ hidden_logit,
                                       const std::uint16_t* __restrict__ basis,
                                       const float* __restrict__ bias_logit,
                                       const float* __restrict__ latent,
                                       float* __restrict__ out, int vocab,
                                       float cap,
                                       const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  __shared__ float lat[kRank];
  if (threadIdx.x < kRank) {
    lat[threadIdx.x] = latent[threadIdx.x];
  }
  __syncthreads();
  const int n2 = vocab >> 1;
  const int pair = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pair >= n2) {
    return;
  }
  const int v = pair * 2;
  const float2 bias = *reinterpret_cast<const float2*>(bias_logit + v);
  float acc0 = bias.x;
  float acc1 = bias.y;
#pragma unroll 8
  for (int j = 0; j < kRank; ++j) {
    const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
        basis + static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab) +
        v);
    const float scale = lat[j];
    acc0 += scale * Bf16ToFloatDev(static_cast<std::uint16_t>(packed));
    acc1 += scale * Bf16ToFloatDev(static_cast<std::uint16_t>(packed >> 16));
  }
  const float2 hidden = *reinterpret_cast<const float2*>(hidden_logit + v);
  float2 y;
  y.x = cap * tanhf((hidden.x + acc0) / cap);
  y.y = cap * tanhf((hidden.y + acc1) / cap);
  *reinterpret_cast<float2*>(out + v) = y;
}

__global__ void FloatToBf16Kernel(const float* __restrict__ in,
                                  std::uint16_t* __restrict__ out, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) {
    return;
  }
  union {
    float f;
    std::uint32_t u;
  } bits;
  bits.f = in[i];
  const std::uint32_t lsb = (bits.u >> 16) & 1U;
  bits.u += 0x7FFFU + lsb;
  out[i] = static_cast<std::uint16_t>(bits.u >> 16);
}

// Round-to-nearest, then clamp to the finite F16 range. A logit past 65504
// would become Inf and poison the softcap; the clamp keeps the stored row finite.
__global__ void FloatToFp16Kernel(const float* __restrict__ in,
                                  std::uint16_t* __restrict__ out, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) {
    return;
  }
  float z = in[i];
  if (z > 65504.0F) {
    z = 65504.0F;
  } else if (z < -65504.0F) {
    z = -65504.0F;
  }
  const __half h = __float2half(z);
  out[i] = *reinterpret_cast<const std::uint16_t*>(&h);
}

__device__ float HalfBitsToFloat(std::uint16_t h) {
  __half x;
  *reinterpret_cast<std::uint16_t*>(&x) = h;
  return __half2float(x);
}

// Same sum as BasisSoftcapBf16Kernel, reading the F16 copy of the basis.
__global__ void BasisSoftcapF16Kernel(const float* __restrict__ hidden_logit,
                                      const std::uint16_t* __restrict__ basis,
                                      const float* __restrict__ bias_logit,
                                      const float* __restrict__ latent,
                                      float* __restrict__ out, int vocab,
                                      float cap,
                                      const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  __shared__ float lat[kRank];
  if (threadIdx.x < kRank) {
    lat[threadIdx.x] = latent[threadIdx.x];
  }
  __syncthreads();
  const int n2 = vocab >> 1;
  const int pair = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pair >= n2) {
    return;
  }
  const int v = pair * 2;
  const float2 bias = *reinterpret_cast<const float2*>(bias_logit + v);
  float acc0 = bias.x;
  float acc1 = bias.y;
#pragma unroll 8
  for (int j = 0; j < kRank; ++j) {
    const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
        basis + static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab) +
        v);
    const float scale = lat[j];
    acc0 += scale * HalfBitsToFloat(static_cast<std::uint16_t>(packed));
    acc1 += scale * HalfBitsToFloat(static_cast<std::uint16_t>(packed >> 16));
  }
  const float2 hidden = *reinterpret_cast<const float2*>(hidden_logit + v);
  float2 y;
  y.x = cap * tanhf((hidden.x + acc0) / cap);
  y.y = cap * tanhf((hidden.y + acc1) / cap);
  *reinterpret_cast<float2*>(out + v) = y;
}

// One ggml Q8_0 block per 32 vocab ids, scale from that block only. The last
// block of a 200058-long row holds 26 values; the unused lanes stay zero.
__global__ void QuantizeBasisQ8Kernel(const float* __restrict__ in,
                                      InkQ8Block* __restrict__ out, int vocab,
                                      int rows) {
  const int nblocks = (vocab + 31) >> 5;
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int total = rows * nblocks;
  if (idx >= total) {
    return;
  }
  const int row = idx / nblocks;
  const int blk = idx - row * nblocks;
  const int base = blk << 5;
  const int n = vocab - base < 32 ? vocab - base : 32;
  const float* src = in + static_cast<std::size_t>(row) * vocab + base;
  float amax = 0.0F;
  for (int i = 0; i < n; ++i) {
    amax = fmaxf(amax, fabsf(src[i]));
  }
  const float d = amax / 127.0F;
  const float id = d == 0.0F ? 0.0F : 1.0F / d;
  InkQ8Block b;
  const __half hd = __float2half(d);
  b.d = *reinterpret_cast<const std::uint16_t*>(&hd);
  for (int i = 0; i < 32; ++i) {
    int q = 0;
    if (i < n) {
      q = static_cast<int>(rintf(src[i] * id));
      if (q > 127) {
        q = 127;
      } else if (q < -127) {
        q = -127;
      }
    }
    b.qs[i] = static_cast<std::int8_t>(q);
  }
  out[idx] = b;
}

// One scale for a whole basis row, int8 payload. The ruling's quarter-byte
// store. Rows are padded to an even stride so a pair load stays aligned.
__global__ void QuantizeBasisRowKernel(const float* __restrict__ in,
                                       std::int8_t* __restrict__ qs,
                                       float* __restrict__ scales, int vocab,
                                       int stride) {
  const int row = static_cast<int>(blockIdx.x);
  const float* src = in + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab);
  float amax = 0.0F;
  for (int i = static_cast<int>(threadIdx.x); i < vocab;
       i += static_cast<int>(blockDim.x)) {
    amax = fmaxf(amax, fabsf(src[i]));
  }
  __shared__ float red[256];
  red[threadIdx.x] = amax;
  __syncthreads();
  for (int step = 128; step > 0; step >>= 1) {
    if (static_cast<int>(threadIdx.x) < step) {
      red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + step]);
    }
    __syncthreads();
  }
  float scale = red[0] / 127.0F;
  if (!(scale > 0.0F)) {
    scale = 1.0F;
  }
  if (threadIdx.x == 0) {
    scales[row] = scale;
  }
  const float inv = 1.0F / scale;
  std::int8_t* dst = qs + static_cast<std::size_t>(row) * static_cast<std::size_t>(stride);
  for (int i = static_cast<int>(threadIdx.x); i < vocab;
       i += static_cast<int>(blockDim.x)) {
    float q = rintf(src[i] * inv);
    if (q > 127.0F) {
      q = 127.0F;
    } else if (q < -127.0F) {
      q = -127.0F;
    }
    dst[i] = static_cast<std::int8_t>(q);
  }
  for (int i = vocab + static_cast<int>(threadIdx.x); i < stride;
       i += static_cast<int>(blockDim.x)) {
    dst[i] = 0;
  }
}

// Resident cooperative grid is capped so partials[] can hold one score per
// workgroup. The kernel strides across the vocab; a one-thread-per-id grid
// cannot stay resident for grid.sync().
constexpr int kFusedSlots = 2048;
constexpr int kFusedThreads = 256;

struct InjLayerDev {
  const float* dflare;
  const float* k_norm;
  const InkQ8Block* k_w;
  const InkQ8Block* v_w;
  float* cache_k;
  float* cache_v;
};

// Above this many surviving vocab ids, a link reads the basis densely and
// writes its logits. Fewer than this, the link only dots the survivors and
// the logits are filled by one later pass over all seven latents.
constexpr int kDenseCut = 8192;

struct FusedHeadArgs {
  const float* normed;
  const float* context;
  const float* hidden_logit;
  const float* basis_f;
  const std::uint16_t* basis_h;
  const InkQ8Block* basis_q;
  const std::int8_t* basis_i8;
  const float* basis_row_scale;
  int q8_blocks;
  int row_stride;
  const float* bias_logit;
  const float* col_norm;
  float* logits;
  float* latents;
  float* state;
  float* prev_embd;
  float* joint_row;
  float* y;
  const std::uint16_t* joint_w;
  const float* joint_bias;
  const std::uint16_t* markov;
  std::uint32_t* d_prev;
  std::uint32_t* d_ids;
  std::uint32_t* cands;
  float* d_win;
  float* d_best;
  float* d_ln;
  int* d_count;
  int* d_done;
  unsigned long long* clocks;
  Scored* partials;
  int n_new;
  int vocab;
  float cap;
};

__device__ float DotQ8(const InkQ8Block* row, const float* x) {
  float sum = 0.0F;
  constexpr int kBlocks = kHidden / 32;
  for (int b = 0; b < kBlocks; ++b) {
    const float d = Fp16ToFloatDev(row[b].d);
    const float* v = x + b * 32;
    for (int i = 0; i < 32; ++i) {
      sum += d * static_cast<float>(row[b].qs[i]) * v[i];
    }
  }
  return sum;
}

// Sequential sum matches RmsRowsKernel. `mixed` is the unnormalized mix on
// entry and the normalized row on exit. Every lane of the workgroup must call.
__device__ void MixRms(const float* taps, const float* w, const float* norm,
                       float eps, float* mixed, float* inv_out) {
  for (int i = static_cast<int>(threadIdx.x); i < kHidden;
       i += static_cast<int>(blockDim.x)) {
    mixed[i] = w[0] * taps[i] + w[1] * taps[kHidden + i] +
               w[2] * taps[2 * kHidden + i] + w[3] * taps[3 * kHidden + i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (int i = 0; i < kHidden; ++i) {
      sum += mixed[i] * mixed[i];
    }
    *inv_out = 1.0F / sqrtf(sum / static_cast<float>(kHidden) + eps);
  }
  __syncthreads();
  const float inv = *inv_out;
  for (int i = static_cast<int>(threadIdx.x); i < kHidden;
       i += static_cast<int>(blockDim.x)) {
    mixed[i] = mixed[i] * inv * norm[i];
  }
  __syncthreads();
}

// One context row (one 4-tap group): mix the taps, optionally write the
// anchor feature, and fill this row's layer K/V cache slot. Block-uniform
// arguments: every thread of the workgroup calls with the same values.
// Shared by the one-row and batched inject kernels so both run identical math.
__device__ __forceinline__ void InjectBlockFused(
    const float* __restrict__ taps, const float* __restrict__ mix_w,
    const float* __restrict__ dspark_norm,
    const float* __restrict__ inv_freq, const InjLayerDev* __restrict__ layers,
    float* __restrict__ anchor, float* __restrict__ anchor_sum,
    unsigned position, float eps, unsigned cache_slot) {
  __shared__ float mixed[kHidden];
  __shared__ float hv[kDim];
  __shared__ float inv_box;
  const int work = static_cast<int>(blockIdx.x);
  const bool is_k = work < 24;
  const int slot = is_k ? work : work - 24;
  const int layer_i = slot >> 3;
  const int head = slot & 7;

  if (work == 0 && anchor != nullptr) {
    MixRms(taps, mix_w + 12, dspark_norm, eps, mixed, &inv_box);
    for (int i = static_cast<int>(threadIdx.x); i < kHidden;
         i += static_cast<int>(blockDim.x)) {
      anchor[i] = mixed[i];
    }
    __syncthreads();
    if (threadIdx.x == 0 && anchor_sum != nullptr) {
      float sum = 0.0F;
      for (int i = 0; i < kHidden; ++i) {
        sum += anchor[i];
      }
      *anchor_sum = sum;
    }
    __syncthreads();
  }

  const InjLayerDev layer = layers[layer_i];
  MixRms(taps, mix_w + layer_i * 4, layer.dflare, eps, mixed, &inv_box);
  const int dim = head * kDim + static_cast<int>(threadIdx.x);
  const InkQ8Block* row =
      (is_k ? layer.k_w : layer.v_w) +
      static_cast<std::size_t>(dim) * (kHidden / 32);
  hv[threadIdx.x] = DotQ8(row, mixed);
  __syncthreads();
  if (!is_k) {
    layer.cache_v[static_cast<std::size_t>(cache_slot) * kKvDim + dim] =
        hv[threadIdx.x];
    return;
  }
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (int i = 0; i < kDim; ++i) {
      sum += hv[i] * hv[i];
    }
    inv_box = 1.0F / sqrtf(sum / static_cast<float>(kDim) + eps);
  }
  __syncthreads();
  hv[threadIdx.x] = hv[threadIdx.x] * inv_box * layer.k_norm[threadIdx.x];
  __syncthreads();
  if (threadIdx.x < kPairs) {
    const int pair = static_cast<int>(threadIdx.x);
    const float angle = static_cast<float>(position) * inv_freq[pair];
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float x0 = hv[pair];
    const float x1 = hv[pair + kPairs];
    hv[pair] = x0 * c - x1 * s;
    hv[pair + kPairs] = x0 * s + x1 * c;
  }
  __syncthreads();
  layer.cache_k[static_cast<std::size_t>(cache_slot) * kKvDim + dim] =
      hv[threadIdx.x];
}

// One launch for every context K/V row and the anchor feature. Each workgroup
// owns one head of one layer. The mix is recomputed into shared memory so the
// launch does not wait on a second kernel.
__global__ void InjectFusedKernel(const float* __restrict__ taps,
                                  const float* __restrict__ mix_w,
                                  const float* __restrict__ dspark_norm,
                                  const float* __restrict__ inv_freq,
                                  const InjLayerDev* __restrict__ layers,
                                  float* __restrict__ anchor,
                                  float* __restrict__ anchor_sum,
                                  unsigned position, float eps,
                                  unsigned cache_slot) {
  InjectBlockFused(taps, mix_w, dspark_norm, inv_freq, layers, anchor,
                   anchor_sum, position, eps, cache_slot);
}

// Batched prefill prime, mix pass: one workgroup per (row, mix slot). Slot 0
// is the anchor mix (mix_w + 12, normalized by dspark_norm), slots 1..3 the
// three layer mixes (mix_w + layer * 4, normalized by that layer's dflare --
// exactly the norms InjectBlockFused passes). Each slot's normalized mix is
// written once per row to mix_out as [row][slot][kHidden]; the K/V pass below
// reads it instead of recomputing the same 4 x kHidden mix in every head's
// workgroup.
__global__ void InjectRowsMixKernel(const float* __restrict__ taps,
                                    const float* __restrict__ mix_w,
                                    const float* __restrict__ dspark_norm,
                                    const InjLayerDev* __restrict__ layers,
                                    float* __restrict__ mix_out, unsigned rows,
                                    float eps) {
  const unsigned slot = blockIdx.x;
  const unsigned row = blockIdx.y;
  if (row >= rows || slot >= 4U) {
    return;
  }
  __shared__ float mixed[kHidden];
  __shared__ float inv_box;
  const float* w = slot == 0U ? mix_w + 12 : mix_w + (slot - 1U) * 4U;
  const float* norm = slot == 0U ? dspark_norm : layers[slot - 1U].dflare;
  MixRms(taps + static_cast<std::size_t>(row) * 4U * kHidden, w, norm,
         eps, mixed, &inv_box);
  float* out = mix_out + (static_cast<std::size_t>(row) * 4U + slot) * kHidden;
  for (int i = static_cast<int>(threadIdx.x); i < kHidden;
       i += static_cast<int>(blockDim.x)) {
    out[i] = mixed[i];
  }
}

// The one-row inject's K/V math with the mixes already normalized: the
// anchor (slot 0) and this workgroup's layer mix come from the buffer the
// mix kernel wrote. Each workgroup stages its layer mix into shared memory
// once; DotQ8 then reads it there, the same access InjectBlockFused's
// recomputed mix gave it. Block-uniform arguments, as InjectBlockFused.
__device__ __forceinline__ void InjectKvFromMix(
    const float* __restrict__ layer_mix, const float* __restrict__ anchor_mix,
    const float* __restrict__ inv_freq, const InjLayerDev* __restrict__ layers,
    float* __restrict__ anchor, float* __restrict__ anchor_sum,
    unsigned position, float eps, unsigned cache_slot) {
  __shared__ float mixed[kHidden];
  __shared__ float hv[kDim];
  __shared__ float inv_box;
  const int work = static_cast<int>(blockIdx.x);
  const bool is_k = work < 24;
  const int slot = is_k ? work : work - 24;
  const int layer_i = slot >> 3;
  const int head = slot & 7;

  for (int i = static_cast<int>(threadIdx.x); i < kHidden;
       i += static_cast<int>(blockDim.x)) {
    mixed[i] = layer_mix[i];
  }
  __syncthreads();

  if (work == 0 && anchor != nullptr) {
    for (int i = static_cast<int>(threadIdx.x); i < kHidden;
         i += static_cast<int>(blockDim.x)) {
      anchor[i] = anchor_mix[i];
    }
    __syncthreads();
    if (threadIdx.x == 0 && anchor_sum != nullptr) {
      float sum = 0.0F;
      for (int i = 0; i < kHidden; ++i) {
        sum += anchor[i];
      }
      *anchor_sum = sum;
    }
    __syncthreads();
  }

  const InjLayerDev layer = layers[layer_i];
  const int dim = head * kDim + static_cast<int>(threadIdx.x);
  const InkQ8Block* row =
      (is_k ? layer.k_w : layer.v_w) +
      static_cast<std::size_t>(dim) * (kHidden / 32);
  hv[threadIdx.x] = DotQ8(row, mixed);
  __syncthreads();
  if (!is_k) {
    layer.cache_v[static_cast<std::size_t>(cache_slot) * kKvDim + dim] =
        hv[threadIdx.x];
    return;
  }
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (int i = 0; i < kDim; ++i) {
      sum += hv[i] * hv[i];
    }
    inv_box = 1.0F / sqrtf(sum / static_cast<float>(kDim) + eps);
  }
  __syncthreads();
  hv[threadIdx.x] = hv[threadIdx.x] * inv_box * layer.k_norm[threadIdx.x];
  __syncthreads();
  if (threadIdx.x < kPairs) {
    const int pair = static_cast<int>(threadIdx.x);
    const float angle = static_cast<float>(position) * inv_freq[pair];
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float x0 = hv[pair];
    const float x1 = hv[pair + kPairs];
    hv[pair] = x0 * c - x1 * s;
    hv[pair + kPairs] = x0 * s + x1 * c;
  }
  __syncthreads();
  layer.cache_k[static_cast<std::size_t>(cache_slot) * kKvDim + dim] =
      hv[threadIdx.x];
}

// Batched prefill prime, K/V pass: one workgroup per (head, row). Row `r` is
// at `first + r` and reads its mixes at `mix + r * 4 * kHidden`. The anchor
// feature is written only for the last `tag_count` rows: the earlier rows'
// ring slots are overwritten by later rows anyway, so the final cache state
// matches one per-row Inject per row. `ring` is 1 for the rolling cache.
__global__ void InjectRowsKvKernel(const float* __restrict__ mix,
                                   const float* __restrict__ inv_freq,
                                   const InjLayerDev* __restrict__ layers,
                                   float* __restrict__ anchor, unsigned first,
                                   unsigned rows, unsigned tag_count, float eps,
                                   unsigned ring) {
  const unsigned row = blockIdx.y;
  if (row >= rows) {
    return;
  }
  const unsigned position = first + row;
  float* anchor_row = nullptr;
  if (row + tag_count >= rows) {
    const std::size_t slot = static_cast<std::size_t>(position) % tag_count;
    anchor_row = anchor + slot * kHidden;
  }
  const unsigned cache_slot =
      ring != 0U ? position % static_cast<unsigned>(kMaxPos) : position;
  const float* row_mix = mix + static_cast<std::size_t>(row) * 4U * kHidden;
  const int work = static_cast<int>(blockIdx.x);
  const int layer_i = (work < 24 ? work : work - 24) >> 3;
  InjectKvFromMix(row_mix + static_cast<std::size_t>(layer_i + 1) * kHidden,
                  row_mix, inv_freq, layers, anchor_row, nullptr, position,
                  eps, cache_slot);
}

// Batched prime (SUPERROC_DSPARK_PRIME_BATCH=2), mix pass in slot-major
// layout: mix_out[(slot * slot_cap + row) * kHidden]. Slot 0 is the anchor
// mix (mix_w + 12, dspark_norm); slots 1..3 the three layer mixes
// (mix_w + layer * 4, that layer's dflare), exactly the norms the batched mix
// kernel applies. Slot-major makes one layer's rows a contiguous
// [rows x kHidden] block, so each layer's K/V projection below is one GEMM.
__global__ void InjectRowsMixSlotMajorKernel(
    const float* __restrict__ taps, const float* __restrict__ mix_w,
    const float* __restrict__ dspark_norm,
    const InjLayerDev* __restrict__ layers, float* __restrict__ mix_out,
    unsigned rows, unsigned slot_cap, float eps) {
  const unsigned slot = blockIdx.x;
  const unsigned row = blockIdx.y;
  if (row >= rows || slot >= 4U) {
    return;
  }
  __shared__ float mixed[kHidden];
  __shared__ float inv_box;
  const float* w = slot == 0U ? mix_w + 12 : mix_w + (slot - 1U) * 4U;
  const float* norm = slot == 0U ? dspark_norm : layers[slot - 1U].dflare;
  MixRms(taps + static_cast<std::size_t>(row) * 4U * kHidden, w, norm, eps,
         mixed, &inv_box);
  float* out =
      mix_out + (static_cast<std::size_t>(slot) * slot_cap + row) * kHidden;
  for (int i = static_cast<int>(threadIdx.x); i < kHidden;
       i += static_cast<int>(blockDim.x)) {
    out[i] = mixed[i];
  }
}

// Batched prime (=2), per-layer tail after the K/V GEMMs: the layer's K and V
// projections arrive as GEMM output rows [rows x kKvDim], one row per context
// row. One workgroup per (head, row) finishes InjectBlockFused's tail once
// hv[] is known -- V straight to its cache slot; K through the per-head box
// RMS norm, RoPE at the absolute position, then the cache write. The anchor
// feature (mix slot 0) is copied once per row from the same last
// tag_count rows path 1 writes. `mix_row_stride` is the host layout
// distance between slot-0 rows (kHidden for the slot-major buffer).
__global__ void InjectRowsKvTailKernel(
    const float* __restrict__ k_proj, const float* __restrict__ v_proj,
    const float* __restrict__ anchor_mix, const float* __restrict__ inv_freq,
    const InjLayerDev* __restrict__ layers, float* __restrict__ anchor,
    unsigned first, unsigned rows, unsigned tag_count, float eps,
    unsigned ring, unsigned layer_i, unsigned mix_row_stride) {
  const unsigned row = blockIdx.y;
  if (row >= rows) {
    return;
  }
  const unsigned head = blockIdx.x;
  const unsigned position = first + row;
  const unsigned cache_slot =
      ring != 0U ? position % static_cast<unsigned>(kMaxPos) : position;
  const InjLayerDev layer = layers[layer_i];
  const int tid = static_cast<int>(threadIdx.x);
  const int dim = static_cast<int>(head) * kDim + tid;
  const std::size_t off = static_cast<std::size_t>(row) * kKvDim + dim;
  if (layer_i == 0U && head == 0U && anchor != nullptr &&
      row + tag_count >= rows) {
    const std::size_t slot = static_cast<std::size_t>(position) % tag_count;
    const float* src =
        anchor_mix + static_cast<std::size_t>(row) * mix_row_stride;
    for (int i = tid; i < kHidden; i += kDim) {
      anchor[slot * kHidden + i] = src[i];
    }
  }
  __shared__ float hv[kDim];
  __shared__ float inv_box;
  layer.cache_v[static_cast<std::size_t>(cache_slot) * kKvDim + dim] =
      v_proj[off];
  hv[tid] = k_proj[off];
  __syncthreads();
  if (tid == 0) {
    float sum = 0.0F;
    for (int i = 0; i < kDim; ++i) {
      sum += hv[i] * hv[i];
    }
    inv_box = 1.0F / sqrtf(sum / static_cast<float>(kDim) + eps);
  }
  __syncthreads();
  hv[tid] = hv[tid] * inv_box * layer.k_norm[tid];
  __syncthreads();
  if (tid < kPairs) {
    const int pair = tid;
    const float angle = static_cast<float>(position) * inv_freq[pair];
    const float c = cosf(angle);
    const float s = sinf(angle);
    const float x0 = hv[pair];
    const float x1 = hv[pair + kPairs];
    hv[pair] = x0 * c - x1 * s;
    hv[pair + kPairs] = x0 * s + x1 * c;
  }
  __syncthreads();
  layer.cache_k[static_cast<std::size_t>(cache_slot) * kKvDim + dim] =
      hv[tid];
}

__device__ void PrepareLink(const FusedHeadArgs& a, int link) {
  const int tx = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const std::uint32_t id = *a.d_prev;
  const std::uint16_t* mrow =
      a.markov + static_cast<std::size_t>(id) * kRank;
  for (int i = tx; i < kRank; i += nt) {
    a.prev_embd[i] = Bf16ToFloatDev(mrow[i]);
  }
  __syncthreads();
  const float* hidden = a.normed + static_cast<std::size_t>(link + 1) * kHidden;
  for (int i = tx; i < kJoint; i += nt) {
    float v = 0.0F;
    if (i < kRank) {
      v = a.state[i];
    } else if (i < 2 * kRank) {
      v = a.prev_embd[i - kRank];
    } else if (i < 2 * kRank + kHidden) {
      v = hidden[i - 2 * kRank];
    } else {
      v = a.context[i - 2 * kRank - kHidden];
    }
    a.joint_row[i] = v;
  }
  __syncthreads();
}

__device__ void FinishLink(FusedHeadArgs& a) {
  if (threadIdx.x != 0) {
    return;
  }
  for (int i = 0; i < kRank; ++i) {
    const float gate = SigmoidDev(a.y[i]);
    const float cand = tanhf(a.y[kRank + i]);
    a.state[i] = cand + gate * (a.state[i] - cand);
  }
  for (int i = 0; i < kRank; ++i) {
    a.prev_embd[i] = tanhf(a.y[2 * kRank + i]);
  }
}

// Seven correction links in one launch. Link i+1's latent is the GRU update
// of link i's argmax, so the links cannot be one GEMM. Each link reads the
// basis once. FP32 is 256 * 200058 * 4 = 204859392 bytes. BF16 and F16 are
// half of that. Q8_0 is one 34-byte block per 32 vocab ids.
// kBasis: 0 FP32, 1 BF16, 2 F16, 3 Q8_0 blocks, 4 one int8 scale per row.
// The stride is the vocab chunk a resident grid needs; the host does not loop.
template <int kBasis>
__global__ void FusedRecurrentKernel(FusedHeadArgs a) {
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  const int pair0 =
      static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(blockDim.x * gridDim.x);
  const int n2 = a.vocab >> 1;
  __shared__ float lat[kRank];
  __shared__ float sl[kFusedThreads];
  __shared__ std::uint32_t si[kFusedThreads];
  // One 32-wide product tile per warp. The joint weight row is 5120 BF16s.
  __shared__ float jprod[kFusedThreads / 32][32];

  for (int link = 0; link < a.n_new; ++link) {
    if (blockIdx.x == 0) {
      PrepareLink(a, link);
    }
    grid.sync();
    // One warp per output row. Consecutive lanes load consecutive weights, so
    // the 10 KiB row is one stream instead of a 10 KiB stride per thread.
    // Lane 0 adds the 32 products in K order, matching the scalar loop.
    {
      const int lane = static_cast<int>(threadIdx.x) & 31;
      const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
      const int warp =
          static_cast<int>(blockIdx.x) * (kFusedThreads / 32) + warp_in_block;
      const int nwarps =
          static_cast<int>(gridDim.x) * (kFusedThreads / 32);
      for (int row = warp; row < kY; row += nwarps) {
        const std::uint16_t* wrow =
            a.joint_w + static_cast<std::size_t>(row) * kJoint;
        float sum = 0.0F;
        for (int base = 0; base < kJoint; base += 32) {
          jprod[warp_in_block][lane] =
              Bf16ToFloatDev(wrow[base + lane]) * a.joint_row[base + lane];
          __builtin_amdgcn_wave_barrier();
          if (lane == 0) {
#pragma unroll
            for (int t = 0; t < 32; ++t) {
              sum += jprod[warp_in_block][t];
            }
          }
          __builtin_amdgcn_wave_barrier();
        }
        if (lane == 0) {
          a.y[row] = sum + a.joint_bias[row];
        }
      }
    }
    grid.sync();
    if (blockIdx.x == 0) {
      FinishLink(a);
    }
    grid.sync();
    if (threadIdx.x < kRank) {
      float s = a.prev_embd[threadIdx.x];
      if constexpr (kBasis == 4) {
        s *= a.basis_row_scale[threadIdx.x];
      }
      lat[threadIdx.x] = s;
    }
    __syncthreads();

    float best_l = -1.0e30F;
    std::uint32_t best_id = 0;
    const float* hidden = a.hidden_logit + static_cast<std::size_t>(link) * a.vocab;
    float* out = a.logits + static_cast<std::size_t>(link) * a.vocab;
    for (int pair = pair0; pair < n2; pair += stride) {
      const int v = pair * 2;
      const float2 bias = *reinterpret_cast<const float2*>(a.bias_logit + v);
      float acc0 = bias.x;
      float acc1 = bias.y;
#pragma unroll 8
      for (int j = 0; j < kRank; ++j) {
        float w0 = 0.0F;
        float w1 = 0.0F;
        if constexpr (kBasis == 0) {
          const float2 w = *reinterpret_cast<const float2*>(
              a.basis_f + static_cast<std::size_t>(j) * a.vocab + v);
          w0 = w.x;
          w1 = w.y;
        } else if constexpr (kBasis == 1) {
          const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
              a.basis_h + static_cast<std::size_t>(j) * a.vocab + v);
          w0 = Bf16ToFloatDev(static_cast<std::uint16_t>(packed));
          w1 = Bf16ToFloatDev(static_cast<std::uint16_t>(packed >> 16));
        } else if constexpr (kBasis == 2) {
          const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(
              a.basis_h + static_cast<std::size_t>(j) * a.vocab + v);
          w0 = HalfBitsToFloat(static_cast<std::uint16_t>(packed));
          w1 = HalfBitsToFloat(static_cast<std::uint16_t>(packed >> 16));
        } else if constexpr (kBasis == 3) {
          const int blk = v >> 5;
          const int lane = v & 31;
          const std::uint8_t* raw =
              reinterpret_cast<const std::uint8_t*>(a.basis_q) +
              (static_cast<std::size_t>(j) * a.q8_blocks + blk) * 34;
          std::uint16_t d_bits = 0;
          std::int8_t q0 = 0;
          std::int8_t q1 = 0;
          __builtin_memcpy(&d_bits, raw, 2);
          __builtin_memcpy(&q0, raw + 2 + lane, 1);
          __builtin_memcpy(&q1, raw + 3 + lane, 1);
          const float d = Fp16ToFloatDev(d_bits);
          w0 = d * static_cast<float>(q0);
          w1 = d * static_cast<float>(q1);
        } else if constexpr (kBasis == 4) {
          const std::uint16_t packed = *reinterpret_cast<const std::uint16_t*>(
              a.basis_i8 + static_cast<std::size_t>(j) * a.row_stride + v);
          const int q0 = static_cast<int>(packed & 0xFF);
          const int q1 = static_cast<int>(packed >> 8);
          w0 = static_cast<float>(q0 < 128 ? q0 : q0 - 256);
          w1 = static_cast<float>(q1 < 128 ? q1 : q1 - 256);
        }
        const float scale = lat[j];
        acc0 += scale * w0;
        acc1 += scale * w1;
      }
      const float2 h = *reinterpret_cast<const float2*>(hidden + v);
      float2 y;
      y.x = a.cap * tanhf((h.x + acc0) / a.cap);
      y.y = a.cap * tanhf((h.y + acc1) / a.cap);
      *reinterpret_cast<float2*>(out + v) = y;
      Consider(best_l, best_id, y.x, static_cast<std::uint32_t>(v));
      Consider(best_l, best_id, y.y, static_cast<std::uint32_t>(v + 1));
    }
    sl[threadIdx.x] = best_l;
    si[threadIdx.x] = best_id;
    __syncthreads();
    for (int step = kFusedThreads / 2; step > 0; step >>= 1) {
      if (static_cast<int>(threadIdx.x) < step) {
        Consider(sl[threadIdx.x], si[threadIdx.x], sl[threadIdx.x + step],
                 si[threadIdx.x + step]);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      a.partials[blockIdx.x].logit = sl[0];
      a.partials[blockIdx.x].id = si[0];
    }
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      float win_l = -1.0e30F;
      std::uint32_t win_id = 0;
      const int npart = static_cast<int>(gridDim.x);
      for (int i = 0; i < npart; ++i) {
        Consider(win_l, win_id, a.partials[i].logit, a.partials[i].id);
      }
      a.d_ids[link] = win_id;
      *a.d_prev = win_id;
      a.d_win[link] = win_l;
    }
    grid.sync();
  }
}

__device__ float Q8Elem(const InkQ8Block* row, int i) {
  const InkQ8Block& blk = row[i >> 5];
  return Fp16ToFloatDev(blk.d) * static_cast<float>(blk.qs[i & 31]);
}

// Token row, RMSNorm, and the seven mask rows. One launch, one workgroup.
__global__ void EmbedMaskKernel(const InkQ8Block* __restrict__ table,
                                const float* __restrict__ norm_w,
                                const float* __restrict__ mask,
                                float* __restrict__ hidden,
                                const DraftVary* __restrict__ vary, float eps) {
  __shared__ float inv_box;
  const unsigned token = vary->token;
  const InkQ8Block* row =
      table + static_cast<std::size_t>(token) * (kHidden / 32);
  for (int i = static_cast<int>(threadIdx.x); i < kHidden; i += 256) {
    hidden[i] = Q8Elem(row, i);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (int i = 0; i < kHidden; ++i) {
      sum += hidden[i] * hidden[i];
    }
    inv_box = 1.0F / sqrtf(sum / static_cast<float>(kHidden) + eps);
  }
  __syncthreads();
  const float inv = inv_box;
  for (int i = static_cast<int>(threadIdx.x); i < kHidden; i += 256) {
    hidden[i] = hidden[i] * inv * norm_w[i];
  }
  for (int i = static_cast<int>(threadIdx.x); i < (kBlock - 1) * kHidden;
       i += 256) {
    hidden[kHidden + i] = mask[i % kHidden];
  }
}

__global__ void ArgmaxPartialKernel(const float* __restrict__ logits, int n,
                                    Scored* __restrict__ out,
                                    const int* __restrict__ stop) {
  if (stop != nullptr && *stop != 0) {
    return;
  }
  float best_logit = -1.0e30F;
  std::uint32_t best_id = 0;
  float run_m = -1.0e30F;
  float run_s = 0.0F;
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n;
       i += static_cast<int>(blockDim.x * gridDim.x)) {
    const float x = logits[i];
    Consider(best_logit, best_id, x, static_cast<std::uint32_t>(i));
    if (x > run_m) {
      run_s = run_s * expf(run_m - x) + 1.0F;
      run_m = x;
    } else {
      run_s += expf(x - run_m);
    }
  }
  __shared__ float sl[kArgmaxThreads];
  __shared__ std::uint32_t si[kArgmaxThreads];
  __shared__ float sm[kArgmaxThreads];
  sl[threadIdx.x] = best_logit;
  si[threadIdx.x] = best_id;
  sm[threadIdx.x] = run_s;
  __syncthreads();
  for (int stride = kArgmaxThreads / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      const float ma = sl[threadIdx.x];
      const float mb = sl[threadIdx.x + stride];
      const float sa = sm[threadIdx.x];
      const float sb = sm[threadIdx.x + stride];
      Consider(sl[threadIdx.x], si[threadIdx.x], mb, si[threadIdx.x + stride]);
      const float m = ma > mb ? ma : mb;
      sm[threadIdx.x] = sa * expf(ma - m) + sb * expf(mb - m);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[blockIdx.x].logit = sl[0];
    out[blockIdx.x].id = si[0];
    out[blockIdx.x].sum = sm[0];
  }
}

__global__ void ArgmaxFinalKernel(const Scored* __restrict__ in, int n,
                                  std::uint32_t* __restrict__ id,
                                  std::uint32_t* __restrict__ prev,
                                  float* __restrict__ win,
                                  const std::uint32_t* __restrict__ id_map,
                                  float* __restrict__ pmax_out,
                                  int* __restrict__ stop_out, float floor) {
  if (stop_out != nullptr && *stop_out != 0) {
    return;
  }
  float best_logit = -1.0e30F;
  std::uint32_t best_id = 0;
  float run_s = 0.0F;
  if (static_cast<int>(threadIdx.x) < n) {
    best_logit = in[threadIdx.x].logit;
    best_id = in[threadIdx.x].id;
    run_s = in[threadIdx.x].sum;
  }
  __shared__ float sl[kArgmaxThreads];
  __shared__ std::uint32_t si[kArgmaxThreads];
  __shared__ float sm[kArgmaxThreads];
  sl[threadIdx.x] = best_logit;
  si[threadIdx.x] = best_id;
  sm[threadIdx.x] = run_s;
  __syncthreads();
  for (int stride = kArgmaxThreads / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      const float ma = sl[threadIdx.x];
      const float mb = sl[threadIdx.x + stride];
      const float sa = sm[threadIdx.x];
      const float sb = sm[threadIdx.x + stride];
      Consider(sl[threadIdx.x], si[threadIdx.x], mb, si[threadIdx.x + stride]);
      const float m = ma > mb ? ma : mb;
      sm[threadIdx.x] = sa * expf(ma - m) + sb * expf(mb - m);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    // Shortlist: d_ids keeps the short index (the PmaxKernel reads the
    // shortlist-width row with it); d_prev takes the real token id for the
    // next link's markov lookup. Unset map keeps today's behavior exactly.
    const std::uint32_t s = si[0];
    *id = s;
    *prev = id_map != nullptr ? id_map[s] : s;
    *win = sl[0];
    // The link's own argmax probability from the same scan: 1 / sum. A null
    // pmax_out leaves the values path (PmaxKernel) untouched. The stop flag
    // fires one-sided: only when clearly below the floor, so a kept link is
    // never dropped on a rounding straddle.
    const float pmax = 1.0F / sm[0];
    if (pmax_out != nullptr) {
      *pmax_out = pmax;
    }
    if (stop_out != nullptr && pmax < floor * 0.999F) {
      *stop_out = 1;
    }
  }
}

// Sequential Q8_0 dot, one output row per thread. The inner sum is
// `d * q * x` in block order, matching quant::DotProductQ8_0.
__global__ void ExactQ8Kernel(const InkQ8Block* __restrict__ w,
                              const float* __restrict__ x, float* __restrict__ y,
                              int batch, int m, int k) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= m) {
    return;
  }
  const int nb = k / 32;
  const InkQ8Block* blocks = w + static_cast<std::size_t>(row) * nb;
  float sum[kBlock];
  for (int t = 0; t < batch; ++t) {
    sum[t] = 0.0F;
  }
  for (int bi = 0; bi < nb; ++bi) {
    const float d = Fp16ToFloatDev(blocks[bi].d);
    for (int i = 0; i < 32; ++i) {
      const float q = static_cast<float>(blocks[bi].qs[i]);
      for (int t = 0; t < batch; ++t) {
        sum[t] += d * q * x[static_cast<std::size_t>(t) * k + bi * 32 + i];
      }
    }
  }
  for (int t = 0; t < batch; ++t) {
    y[static_cast<std::size_t>(t) * m + row] = sum[t];
  }
}

__global__ void ExactBf16Kernel(const std::uint16_t* __restrict__ w,
                                const float* __restrict__ x, float* __restrict__ y,
                                int batch, int m, int k) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= m) {
    return;
  }
  const std::uint16_t* row_w = w + static_cast<std::size_t>(row) * k;
  for (int t = 0; t < batch; ++t) {
    const float* xv = x + static_cast<std::size_t>(t) * k;
    float sum = 0.0F;
    for (int i = 0; i < k; ++i) {
      sum += Bf16ToFloatDev(row_w[i]) * xv[i];
    }
    y[static_cast<std::size_t>(t) * m + row] = sum;
  }
}

void LaunchGrid(int n, int* blocks, int* threads) {
  *threads = 256;
  *blocks = (n + *threads - 1) / *threads;
}

void Softmax4Host(const float* x, float* y) {
  float m = x[0];
  for (int i = 1; i < 4; ++i) {
    m = std::max(m, x[i]);
  }
  float sum = 0.0F;
  for (int i = 0; i < 4; ++i) {
    y[i] = std::exp(x[i] - m);
    sum += y[i];
  }
  const float inv = 1.0F / sum;
  for (int i = 0; i < 4; ++i) {
    y[i] *= inv;
  }
}

constexpr int kSampleMaxK = 64;
constexpr int kSampleBlocks = 32;
constexpr int kSampleThreads = 256;

__device__ __forceinline__ void SampleInsert(float score, std::uint32_t id,
                                             float* scores, std::uint32_t* ids,
                                             std::uint32_t top_k) {
  if (!(score > scores[top_k - 1U])) {
    return;
  }
  std::uint32_t slot = top_k - 1U;
  while (slot > 0U && score > scores[slot - 1U]) {
    scores[slot] = scores[slot - 1U];
    ids[slot] = ids[slot - 1U];
    --slot;
  }
  scores[slot] = score;
  ids[slot] = id;
}

__global__ void SamplePartialKernel(const float* __restrict__ row, int vocab,
                                    float* __restrict__ part_scores,
                                    std::uint32_t* __restrict__ part_ids,
                                    std::uint32_t top_k) {
  float local_scores[kSampleMaxK];
  std::uint32_t local_ids[kSampleMaxK];
  for (std::uint32_t i = 0; i < top_k; ++i) {
    local_scores[i] = -1.0e30F;
    local_ids[i] = 0;
  }
  const int nthreads = static_cast<int>(blockDim.x * gridDim.x);
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  for (int i = tid; i < vocab; i += nthreads) {
    const float v = row[i];
    if (!isfinite(v)) {
      continue;
    }
    SampleInsert(v, static_cast<std::uint32_t>(i), local_scores, local_ids,
                 top_k);
  }
  __shared__ float shared_scores[kSampleMaxK];
  __shared__ std::uint32_t shared_ids[kSampleMaxK];
  if (threadIdx.x == 0) {
    for (std::uint32_t i = 0; i < top_k; ++i) {
      shared_scores[i] = -1.0e30F;
      shared_ids[i] = 0;
    }
  }
  __syncthreads();
  for (int t = 0; t < static_cast<int>(blockDim.x); ++t) {
    __syncthreads();
    if (static_cast<int>(threadIdx.x) == t) {
      for (std::uint32_t i = 0; i < top_k; ++i) {
        if (local_scores[i] > -0.9e30F) {
          SampleInsert(local_scores[i], local_ids[i], shared_scores,
                       shared_ids, top_k);
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < top_k) {
    const std::uint32_t out =
        static_cast<std::uint32_t>(blockIdx.x) * top_k + threadIdx.x;
    part_scores[out] = shared_scores[threadIdx.x];
    part_ids[out] = shared_ids[threadIdx.x];
  }
}

__global__ void SampleFinalizeKernel(
    const float* __restrict__ part_scores,
    const std::uint32_t* __restrict__ part_ids, std::uint32_t n_part,
    float* __restrict__ out_scores, std::uint32_t* __restrict__ out_ids,
    float temperature, float uniform, std::uint32_t top_k,
    std::uint32_t* __restrict__ out_token,
    std::uint32_t* __restrict__ d_prev, float* __restrict__ out_probs,
    const std::uint32_t* __restrict__ id_map) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  float scores[kSampleMaxK];
  std::uint32_t ids[kSampleMaxK];
  for (std::uint32_t i = 0; i < top_k; ++i) {
    scores[i] = -1.0e30F;
    ids[i] = 0;
  }
  for (std::uint32_t i = 0; i < n_part; ++i) {
    const float v = part_scores[i];
    if (!isfinite(v)) {
      continue;
    }
    SampleInsert(v, part_ids[i], scores, ids, top_k);
  }
  const float best = scores[0];
  const float divisor = fmaxf(temperature, 1e-30F);
  float weights[kSampleMaxK];
  float total = 0.0F;
  for (std::uint32_t i = 0; i < top_k; ++i) {
    weights[i] = expf((scores[i] - best) / divisor);
    total += weights[i];
  }
  const float inv = 1.0F / fmaxf(total, 1e-30F);
  float threshold =
      fminf(fmaxf(uniform, 0.0F), 0.99999994F) * total;
  std::uint32_t chosen = top_k - 1U;
  for (std::uint32_t i = 0; i < top_k; ++i) {
    // Shortlist: report real token ids; the draw itself runs on the
    // shortlist-width row. Unset map keeps today's behavior exactly.
    out_ids[i] = id_map != nullptr ? id_map[ids[i]] : ids[i];
    out_scores[i] = scores[i];
    out_probs[i] = weights[i] * inv;
    threshold -= weights[i];
    if (threshold < 0.0F && chosen == top_k - 1U) {
      chosen = i;
    }
  }
  if (top_k == 1) {
    chosen = 0;
  }
  const std::uint32_t tok = ids[chosen];
  const std::uint32_t real = id_map != nullptr ? id_map[tok] : tok;
  *out_token = real;
  *d_prev = real;
}

/// Everything a session reads and never writes: the drafter's weights, the
/// folded head built from them, and the target's vocabulary matrices.
struct InkDsparkTables {
  struct Layer {
    float* attn_norm = nullptr;
    void* attn_q = nullptr;
    void* attn_k = nullptr;
    void* attn_v = nullptr;
    void* qkv = nullptr;
    void* attn_output = nullptr;
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    float* ffn_norm = nullptr;
    void* ffn_gate = nullptr;
    void* ffn_up = nullptr;
    void* gate_up = nullptr;
    void* ffn_down = nullptr;
    void* attn_k_ctx = nullptr;
    void* attn_v_ctx = nullptr;
    float* attn_k_ctx_norm = nullptr;
    float* dflare_norm = nullptr;
    float* cache_k = nullptr;
    float* cache_v = nullptr;
    int local = 0;
  };
  Layer layers[3]{};

  float* mix_w = nullptr;
  float* inv_freq = nullptr;
  float* dspark_norm = nullptr;
  void* hidden_out = nullptr;
  float* hidden_out_bias = nullptr;
  // Markov-context sidecar: markov_w2 BF16 [markov_rows][kRank] as stored
  // (one row per token) and its F32 bias; the folded basis is their transpose.
  void* markov_w2 = nullptr;
  float* markov_w2_bias = nullptr;
  void* joint = nullptr;
  float* joint_bias = nullptr;
  void* markov = nullptr;
  float* mask = nullptr;
  float* output_norm = nullptr;
  const void* token_embd = nullptr;
  float* token_norm = nullptr;
  const void* output = nullptr;
  // Shortlist head (SUPERROC_INK_DSPARK_SHORTLIST=1): the gathered Q8 rows
  // of the shortlisted tokens, the ascending shortlist itself on host and
  // device (short index -> real token id), and its width.
  bool shortlist = false;
  std::uint32_t short_n = 0;
  std::vector<std::uint32_t> short_host_;
  std::uint32_t* d_short_ids_ = nullptr;
  void* output_short_ = nullptr;

  // The folded head: Out(column j) for the kRank columns, in the one precision
  // the links read, and Out(bias).
  float* basis = nullptr;
  float* bias_logit = nullptr;
  std::uint16_t* basis_bf = nullptr;
  InkQ8Block* basis_q8 = nullptr;
  std::int8_t* basis_i8 = nullptr;
  float* basis_row_scale = nullptr;
  int row_stride = 0;
  int q8_blocks = 0;
  double basis_seconds = 0;
};

/// One set of tables for all sessions of a drafter. The first session builds
/// it, the last one frees it.
struct SharedInkDsparkTables {
  SharedInkDsparkTables() = default;
  SharedInkDsparkTables(const SharedInkDsparkTables&) = delete;
  SharedInkDsparkTables& operator=(const SharedInkDsparkTables&) = delete;
  ~SharedInkDsparkTables() {
    for (void* p : owned)
      (void)hipFree(p);
  }

  InkDsparkTables tables;
  std::vector<void*> owned;
};

/// The files and the settings the tables depend on. The files stay mapped as
/// long as a session of theirs lives, so their addresses name them.
struct InkDsparkTablesKey {
  const void* drafter = nullptr;
  const void* target = nullptr;
  const void* target_on_gpu = nullptr;
  bool fold = false;
  bool exact = false;
  int basis_kind = 0;
  int gemm_mode = 0;

  bool operator==(const InkDsparkTablesKey&) const = default;
};

struct InkDsparkTablesRegistry {
  std::mutex mutex;
  std::vector<
      std::pair<InkDsparkTablesKey, std::weak_ptr<SharedInkDsparkTables>>>
      known;

  /// The live tables for `key`, or null. Forgets the freed ones.
  std::shared_ptr<SharedInkDsparkTables> Find(const InkDsparkTablesKey& key) {
    std::erase_if(known,
                  [](const auto& entry) { return entry.second.expired(); });
    for (const auto& [name, tables] : known)
      if (name == key)
        return tables.lock();
    return nullptr;
  }
};

InkDsparkTablesRegistry& TablesRegistry() {
  static InkDsparkTablesRegistry registry;
  return registry;
}

}  // namespace

struct InkDsparkGpuSession::Device : InkDsparkTables {
  bool exact = false;
  float rms_eps = 0;
  float head_eps = 0;
  float softcap = 0;
  float scale = 0;
  std::uint32_t window = 0;
  std::uint32_t vocab = 0;
  std::uint32_t vocab_padded = 0;
  // Rows of markov_w1 (and markov_w2): every previous token is below this.
  std::uint32_t markov_rows = 0;
  // Markov-context sidecar: the head tables come from markov_w2 (+ bias)
  // instead of dspark_hidden_out, and the mix rows are stored softmaxed.
  bool markov_context = false;
  std::uint32_t n_pos = 0;
  std::vector<std::uint32_t> tags;
  std::vector<void*> owned;
  std::shared_ptr<SharedInkDsparkTables> shared;
  bool building_tables = false;  // Keep() hands allocations to `shared`

  [[nodiscard]] std::uint32_t HeadVocab() const {
    return shortlist ? short_n : vocab;
  }
  [[nodiscard]] const void* HeadWeight() const {
    return shortlist ? output_short_ : output;
  }
  [[nodiscard]] const std::uint32_t* ShortMap() const {
    return shortlist ? d_short_ids_ : nullptr;
  }

  float* taps = nullptr;
  // Lazily allocated 512-row staging block for the batched inject path.
  float* inject_staging = nullptr;
  // Lazily allocated 512-row mix block. path 1: [row][4 mixes][kHidden];
  // path 2: [slot][512 rows][kHidden].
  float* inject_mix = nullptr;
  // Lazily allocated 512-row GEMM outputs [rows][kKvDim] for path 2.
  float* inject_kproj = nullptr;
  float* inject_vproj = nullptr;
  float* mix = nullptr;
  float* hidden = nullptr;
  float* normed = nullptr;
  float* query = nullptr;
  float* key = nullptr;
  float* value = nullptr;
  float* attn = nullptr;
  float* proj = nullptr;
  float* packed_qkv = nullptr;
  float* packed_ffn = nullptr;
  float* gate = nullptr;
  float* up = nullptr;
  DraftVary* d_vary = nullptr;
  DraftVary host_vary{};
  hipGraph_t graph = nullptr;
  hipGraphExec_t graph_exec = nullptr;
  bool want_graph = true;
  bool graph_fallback = false;
  // ROCm rejects hipEventElapsedTime on events recorded while the stream is
  // capturing (invalid resource handle). The captured block has no events.
  // The replay times the whole launch from events recorded outside it.
  bool stamp_events = true;
  float* anchor = nullptr;
  float* state = nullptr;
  float* prev_embd = nullptr;
  float* joint_row = nullptr;
  float* y = nullptr;
  float* corr = nullptr;
  float* raw_h = nullptr;
  float* raw_c = nullptr;
  float* logits = nullptr;
  float* d_q0 = nullptr;
  float* d_h1 = nullptr;
  float* d_win = nullptr;
  std::uint32_t* d_ids = nullptr;
  std::uint32_t* d_prev = nullptr;
  float* d_pmax = nullptr;
  // Device early-stop of the recurrent links: d_stop is set to 1 by the
  // first link whose argmax probability falls clearly below stop_floor_,
  // and every later link kernel returns at once. stop_on_ is false unless
  // a positive floor arrives; null pointers keep every path exact.
  int* d_stop = nullptr;
  bool stop_on_ = false;
  float stop_floor_ = 0.0F;
  Scored* partials = nullptr;
  float* sample_partial_scores = nullptr;
  std::uint32_t* sample_partial_ids = nullptr;
  std::uint32_t* sample_tokens = nullptr;
  std::uint32_t* sample_ids = nullptr;
  float* sample_scores = nullptr;
  float* sample_probs = nullptr;
  float* sample_uniforms = nullptr;

  bool fold = true;
  bool fuse = true;
  bool use_bf16_basis = false;
  // 0 FP32, 1 BF16, 2 F16, 3 Q8_0. SUPERROC_INK_GPU_BASIS.
  int basis_kind = 0;
  // 0 exact FP32 launcher, 1 prequantized WMMA (:259), 2 BF16 wrap (:182).
  int gemm_mode = 0;
  bool announced = false;
  int fused_grid = 0;
  InjLayerDev* d_inj = nullptr;
  void* act_q8 = nullptr;
  std::size_t act_q8_cap = 0;
  void* act_bf = nullptr;
  // Per-link sampled path: link 0 prepares the block (the same prefix the
  // full block uses), later links continue it in order. Any Inject,
  // SkipTo, Reset, or Draft drops the prepared block.
  bool link_prepared_ = false;
  std::uint32_t link_pos_ = 0;
  std::uint32_t link_next_ = 0;
  struct GemmAcc {
    char name[24];
    int m = 0;
    int n = 0;
    int k = 0;
    double bytes = 0;
    double ms = 0;
    int calls = 0;
  };
  GemmAcc gemm_acc[24] = {};
  int n_gemm_acc = 0;
  int gemm_ids[32] = {};
  static constexpr int kGemmEv = 64;
  hipEvent_t gev[kGemmEv] = {};
  int gmark = 0;
  double sum_embed = 0;
  double sum_proj[3] = {};
  double sum_attn[3] = {};
  double sum_oproj[3] = {};
  double sum_ffn[3] = {};
  double sum_norm = 0;
  double sum_head = 0;
  double sum_markov = 0;
  double sum_corr = 0;
  double sum_top = 0;
  double sum_block = 0;
  double sum_tap = 0;
  std::uint32_t n_timed = 0;
  std::uint32_t n_inject = 0;

  hipStream_t stream = nullptr;
  hipEvent_t ev0 = nullptr;
  hipEvent_t ev1 = nullptr;
  hipEvent_t tap0 = nullptr;
  hipEvent_t tap1 = nullptr;
  static constexpr int kProf = 40;
  hipEvent_t prof[kProf] = {};
  int nprof = 0;

  explicit Device(const InkDsparkWeights& draft, const InkDsparkTargetHead& head) {
    try {
      Build(draft, head);
    } catch (...) {
      Release();
      throw;
    }
  }

  ~Device() { Release(); }

  void Release() {
    for (void* p : owned) {
      if (p != nullptr) {
        (void)hipFree(p);
      }
    }
    owned.clear();
    if (ev0 != nullptr) {
      (void)hipEventDestroy(ev0);
      ev0 = nullptr;
    }
    if (ev1 != nullptr) {
      (void)hipEventDestroy(ev1);
      ev1 = nullptr;
    }
    if (tap0 != nullptr) {
      (void)hipEventDestroy(tap0);
      tap0 = nullptr;
    }
    if (tap1 != nullptr) {
      (void)hipEventDestroy(tap1);
      tap1 = nullptr;
    }
    for (int i = 0; i < kProf; ++i) {
      if (prof[i] != nullptr) {
        (void)hipEventDestroy(prof[i]);
        prof[i] = nullptr;
      }
    }
    for (int i = 0; i < kGemmEv; ++i) {
      if (gev[i] != nullptr) {
        (void)hipEventDestroy(gev[i]);
        gev[i] = nullptr;
      }
    }
    if (graph_exec != nullptr) {
      (void)hipGraphExecDestroy(graph_exec);
      graph_exec = nullptr;
    }
    if (graph != nullptr) {
      (void)hipGraphDestroy(graph);
      graph = nullptr;
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
      stream = nullptr;
    }
  }

  void* ConcatUpload(const QwenTensorRef& first, const QwenTensorRef& second,
                     const QwenTensorRef* third) {
    const std::size_t n0 = first.EncodedSizeBytes();
    const std::size_t n1 = second.EncodedSizeBytes();
    const std::size_t n2 = third == nullptr ? 0 : third->EncodedSizeBytes();
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, n0 + n1 + n2));
    Keep(p);
    HIP_CHECK(hipMemcpy(p, first.data, n0, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(static_cast<char*>(p) + n0, second.data, n1,
                        hipMemcpyHostToDevice));
    if (third != nullptr) {
      HIP_CHECK(hipMemcpy(static_cast<char*>(p) + n0 + n1, third->data, n2,
                          hipMemcpyHostToDevice));
    }
    return p;
  }

  void Mark() {
    if (!stamp_events) {
      return;
    }
    if (nprof >= kProf) {
      throw std::runtime_error("gpu drafter profile ran out of events");
    }
    HIP_CHECK(hipEventRecord(prof[nprof], stream));
    ++nprof;
  }

  float Gap(int begin, int end) {
    float ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ms, prof[begin], prof[end]));
    return ms;
  }

  void* Keep(void* p) {
    (building_tables ? shared->owned : owned).push_back(p);
    return p;
  }

  /// Frees an allocation of the tables before their build ends.
  void Drop(void* p) {
    std::erase(shared->owned, p);
    HIP_CHECK(hipFree(p));
  }

  void* Upload(const void* src, std::size_t bytes) {
    if (src == nullptr || bytes == 0) {
      throw std::runtime_error("gpu drafter tensor is empty");
    }
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, bytes));
    Keep(p);
    HIP_CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice));
    return p;
  }

  void* UploadRef(const QwenTensorRef& tensor) {
    return Upload(tensor.data, tensor.EncodedSizeBytes());
  }

  float* UploadF(const QwenTensorRef& tensor) {
    return static_cast<float*>(UploadRef(tensor));
  }

  float* AllocF(std::size_t n) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, n * sizeof(float)));
    Keep(p);
    return static_cast<float*>(p);
  }

  void Build(const InkDsparkWeights& draft, const InkDsparkTargetHead& head) {
    const InkDsparkConfig& cfg = draft.config;
    if (cfg.n_layer != 3 || cfg.hidden != kHidden || cfg.n_ff != kFf ||
        cfg.n_head != kHeads || cfg.n_kv != kKvHeads || cfg.head_dim != kDim ||
        cfg.rotary_dim != kDim || cfg.block_size != kBlock ||
        cfg.markov_rank != kRank || cfg.vocab_unpadded != kVocab ||
        cfg.runtime_window == 0 || cfg.markov_rows == 0 ||
        cfg.markov_rows < cfg.vocab_unpadded) {
      throw std::runtime_error("gpu drafter shape is not the Inkling sidecar");
    }
    if (const char* env = std::getenv("SUPERROC_INK_GPU_EXACT");
        env != nullptr && env[0] == '1') {
      exact = true;
    }
    if (const char* env = std::getenv("SUPERROC_INK_GPU_FOLD");
        env != nullptr && env[0] == '0' && env[1] == '\0') {
      fold = false;
    }
    markov_context = cfg.has_markov_context;
    markov_rows = cfg.markov_rows;
    if (markov_context && !fold) {
      // The variant's head is markov_w2 itself: there is no hidden_out to
      // apply per link, so only the folded form exists.
      throw std::runtime_error(
          "gpu drafter markov-context head needs SUPERROC_INK_GPU_FOLD=1");
    }
    if (const char* env = std::getenv("SUPERROC_INK_GPU_BASIS");
        env != nullptr && env[0] != '\0') {
      if (std::strcmp(env, "bf16") == 0) {
        basis_kind = 1;
      } else if (std::strcmp(env, "f16") == 0) {
        basis_kind = 2;
      } else if (std::strcmp(env, "q8") == 0) {
        basis_kind = 3;
      } else if (std::strcmp(env, "q8row") == 0) {
        basis_kind = 4;
      } else if (std::strcmp(env, "fp32") == 0) {
        basis_kind = 0;
      } else {
        throw std::runtime_error(
            "SUPERROC_INK_GPU_BASIS must be fp32, bf16, f16, q8, or q8row");
      }
    }
    use_bf16_basis = basis_kind == 1;
    if (const char* env = std::getenv("SUPERROC_INK_GPU_GEMM");
        env != nullptr && env[0] != '\0') {
      if (std::strcmp(env, "wmma") == 0) {
        gemm_mode = 1;
      } else if (std::strcmp(env, "wrap") == 0) {
        gemm_mode = 2;
      } else if (std::strcmp(env, "ffn") == 0) {
        // WMMA for gate, up, and down only. Those are the large slow products.
        gemm_mode = 3;
      } else if (std::strcmp(env, "tile") == 0) {
        // gemm.hpp:190. Eight rows share each Q8_0 weight row. The activation
        // stays BF16, so this is not the Q8_1 path at :182 and :259.
        gemm_mode = 4;
      } else if (std::strcmp(env, "tileffn") == 0) {
        gemm_mode = 5;
      } else if (std::strcmp(env, "fp32") == 0) {
        gemm_mode = 0;
      } else {
        throw std::runtime_error(
            "SUPERROC_INK_GPU_GEMM must be fp32, wmma, wrap, ffn, tile, or tileffn");
      }
    }
    if (const char* env = std::getenv("SUPERROC_INK_GPU_FUSE");
        env != nullptr && env[0] == '0' && env[1] == '\0') {
      fuse = false;
    }
    if (const char* env = std::getenv("SUPERROC_INK_GPU_GRAPH");
        env != nullptr && env[0] != '\0') {
      if (env[0] == '0' && env[1] == '\0') {
        want_graph = false;
      } else if (env[0] == '1' && env[1] == '\0') {
        want_graph = true;
      } else {
        throw std::runtime_error("SUPERROC_INK_GPU_GRAPH must be 0 or 1");
      }
    }
    rms_eps = cfg.rms_eps;
    head_eps = head.rms_eps;
    softcap = cfg.softcap;
    window = cfg.runtime_window;
    vocab = cfg.vocab_unpadded;
    vocab_padded = cfg.vocab_padded;
    scale = 1.0F / std::sqrt(static_cast<float>(kDim));
    tags.assign(static_cast<std::size_t>(kBlock) + 1U,
                std::numeric_limits<std::uint32_t>::max());

    // Sessions are built one at a time: the first one makes the tables.
    auto& registry = TablesRegistry();
    const std::lock_guard<std::mutex> lock(registry.mutex);
    const InkDsparkTablesKey tables_key{.drafter = draft.markov_w1.data,
                                        .target = head.output.data,
                                        .target_on_gpu = head.gpu_output,
                                        .fold = fold,
                                        .exact = exact,
                                        .basis_kind = basis_kind,
                                        .gemm_mode = gemm_mode};
    shared = registry.Find(tables_key);
    const bool first = shared == nullptr;

    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventCreate(&tap0));
    HIP_CHECK(hipEventCreate(&tap1));
    for (int i = 0; i < kProf; ++i) {
      HIP_CHECK(hipEventCreate(&prof[i]));
    }
    for (int i = 0; i < kGemmEv; ++i) {
      HIP_CHECK(hipEventCreate(&gev[i]));
    }

    if (first) {
      shared = std::make_shared<SharedInkDsparkTables>();
      building_tables = true;
      BuildTables(draft, head);
      building_tables = false;
    } else {
      static_cast<InkDsparkTables&>(*this) = shared->tables;
    }
    for (Layer& layer : layers) {
      layer.cache_k = AllocF(static_cast<std::size_t>(kMaxPos) * kKvDim);
      layer.cache_v = AllocF(static_cast<std::size_t>(kMaxPos) * kKvDim);
    }

    taps = AllocF(4U * kHidden);
    mix = AllocF(kHidden);
    hidden = AllocF(static_cast<std::size_t>(kBlock) * kHidden);
    normed = AllocF(static_cast<std::size_t>(kBlock) * kHidden);
    query = AllocF(static_cast<std::size_t>(kBlock) * kQ);
    key = AllocF(static_cast<std::size_t>(kBlock) * kKvDim);
    value = AllocF(static_cast<std::size_t>(kBlock) * kKvDim);
    attn = AllocF(static_cast<std::size_t>(kBlock) * kQ);
    proj = AllocF(static_cast<std::size_t>(kBlock) * kHidden);
    packed_qkv = AllocF(static_cast<std::size_t>(kBlock) * kQkv);
    packed_ffn = AllocF(static_cast<std::size_t>(kBlock) * (2 * kFf));
    gate = AllocF(static_cast<std::size_t>(kBlock) * kFf);
    up = AllocF(static_cast<std::size_t>(kBlock) * kFf);
    anchor = AllocF(static_cast<std::size_t>(kBlock + 1) * kHidden);
    state = AllocF(kRank);
    prev_embd = AllocF(kRank);
    joint_row = AllocF(kJoint);
    y = AllocF(kY);
    corr = AllocF(kHidden);
    raw_h = AllocF(static_cast<std::size_t>(kBlock - 1) * vocab);
    raw_c = AllocF(vocab);
    logits = AllocF(static_cast<std::size_t>(kBlock - 1) * vocab);
    d_q0 = AllocF(1);
    d_h1 = AllocF(1);
    d_win = AllocF(kBlock);
    void* ids = nullptr;
    HIP_CHECK(hipMalloc(&ids, sizeof(std::uint32_t) * kBlock));
    Keep(ids);
    d_ids = static_cast<std::uint32_t*>(ids);
    // one argmax-probability float per block row, read back with the ids.
    d_pmax = AllocF(kBlock);
    void* prev = nullptr;
    HIP_CHECK(hipMalloc(&prev, sizeof(std::uint32_t)));
    Keep(prev);
    d_prev = static_cast<std::uint32_t*>(prev);
    void* vary_raw = nullptr;
    HIP_CHECK(hipMalloc(&vary_raw, sizeof(DraftVary)));
    Keep(vary_raw);
    d_vary = static_cast<DraftVary*>(vary_raw);
    void* part = nullptr;
    HIP_CHECK(hipMalloc(&part, sizeof(Scored) * kFusedSlots));
    Keep(part);
    partials = static_cast<Scored*>(part);
    {
      InjLayerDev host_inj[3];
      for (int i = 0; i < 3; ++i) {
        host_inj[i].dflare = layers[i].dflare_norm;
        host_inj[i].k_norm = layers[i].attn_k_ctx_norm;
        host_inj[i].k_w = static_cast<const InkQ8Block*>(layers[i].attn_k_ctx);
        host_inj[i].v_w = static_cast<const InkQ8Block*>(layers[i].attn_v_ctx);
        host_inj[i].cache_k = layers[i].cache_k;
        host_inj[i].cache_v = layers[i].cache_v;
      }
      void* raw = nullptr;
      HIP_CHECK(hipMalloc(&raw, sizeof(host_inj)));
      Keep(raw);
      HIP_CHECK(hipMemcpy(raw, host_inj, sizeof(host_inj), hipMemcpyHostToDevice));
      d_inj = static_cast<InjLayerDev*>(raw);
    }
    if (fuse) {
      int coop = 0;
      HIP_CHECK(hipDeviceGetAttribute(
          &coop, hipDeviceAttributeCooperativeLaunch, 0));
      if (coop == 0) {
        throw std::runtime_error(
            "gpu drafter cooperative launch is not available");
      }
      int nb = 0;
      const void* fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<0>);
      if (basis_kind == 1) {
        fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<1>);
      } else if (basis_kind == 2) {
        fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<2>);
      } else if (basis_kind == 3) {
        fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<3>);
      } else if (basis_kind == 4) {
        fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<4>);
      }
      HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &nb, fused_fn, kFusedThreads, 0));
      int cu = 0;
      HIP_CHECK(hipDeviceGetAttribute(
          &cu, hipDeviceAttributeMultiprocessorCount, 0));
      fused_grid = nb * cu;
      if (fused_grid > kFusedSlots) {
        fused_grid = kFusedSlots;
      }
      if (fused_grid < 1) {
        throw std::runtime_error(
            "gpu drafter fused head has no resident blocks");
      }
    }
    if (gemm_mode == 1 || gemm_mode == 2 || gemm_mode == 3 || gemm_mode == 4 ||
        gemm_mode == 5) {
      act_q8_cap = superroc::hip::QuantizedActivationBytes(
          static_cast<std::size_t>(kBlock), static_cast<std::size_t>(kFf));
      void* q = nullptr;
      HIP_CHECK(hipMalloc(&q, act_q8_cap));
      Keep(q);
      act_q8 = q;
      void* b = nullptr;
      HIP_CHECK(hipMalloc(
          &b, sizeof(std::uint16_t) * static_cast<std::size_t>(kBlock) * kFf));
      Keep(b);
      act_bf = b;
    }
    if (first) {
      if (fold) {
        building_tables = true;
        BuildBasis();
        building_tables = false;
      }
      shared->tables = *this;
      for (Layer& layer : shared->tables.layers)
        layer.cache_k = layer.cache_v = nullptr;
      registry.known.emplace_back(tables_key, shared);
    }
  }

  /// Uploads what no session writes. `shared` owns it.
  void BuildTables(const InkDsparkWeights& draft,
                   const InkDsparkTargetHead& head) {
    const InkDsparkConfig& cfg = draft.config;
    float host_w[16];
    for (int row = 0; row < 4; ++row) {
      const float* src = static_cast<const float*>(draft.mix_row[row].data);
      if (markov_context) {
        // The variant stores each mix row already softmaxed.
        for (int i = 0; i < 4; ++i) {
          host_w[row * 4 + i] = src[i];
        }
      } else {
        Softmax4Host(src, host_w + row * 4);
      }
    }
    mix_w = static_cast<float*>(Upload(host_w, sizeof(host_w)));
    float host_inv[kPairs];
    for (int pair = 0; pair < kPairs; ++pair) {
      const float exponent =
          static_cast<float>(2 * pair) / static_cast<float>(kDim);
      host_inv[pair] = 1.0F / std::pow(cfg.rope_theta, exponent);
    }
    inv_freq = static_cast<float*>(Upload(host_inv, sizeof(host_inv)));

    dspark_norm = UploadF(draft.dspark_norm);
    if (markov_context) {
      markov_w2 = UploadRef(draft.markov_w2);
      markov_w2_bias = UploadF(draft.markov_w2_bias);
    } else {
      hidden_out = UploadRef(draft.hidden_out);
      hidden_out_bias = UploadF(draft.hidden_out_bias);
    }
    joint = UploadRef(draft.joint_proj);
    joint_bias = UploadF(draft.joint_proj_bias);
    markov = UploadRef(draft.markov_w1);
    mask = UploadF(draft.mask_embd);
    output_norm = UploadF(draft.output_norm);
    token_embd = head.gpu_token_embd != nullptr ? head.gpu_token_embd
                                                : UploadRef(head.token_embd);
    token_norm = UploadF(head.token_embd_norm);
    output = head.gpu_output != nullptr ? head.gpu_output
                                        : UploadRef(head.output);
    if (ShortlistEnabled()) {
      BuildShortlist(draft, head);
    }

    for (int i = 0; i < 3; ++i) {
      const InkDsparkLayer& src = draft.layers[i];
      Layer& dst = layers[i];
      dst.local = cfg.local_layer[i] != 0 ? 1 : 0;
      dst.attn_norm = UploadF(src.attn_norm);
      // Q, K, V are separate rows of one [5120, 2304] matrix. Gate and up
      // are the two halves of one [18432, 2304] matrix. One GEMM each.
      dst.qkv = ConcatUpload(src.attn_q, src.attn_k, &src.attn_v);
      dst.attn_output = UploadRef(src.attn_output);
      dst.attn_q_norm = UploadF(src.attn_q_norm);
      dst.attn_k_norm = UploadF(src.attn_k_norm);
      dst.ffn_norm = UploadF(src.ffn_norm);
      dst.gate_up = ConcatUpload(src.ffn_gate, src.ffn_up, nullptr);
      dst.ffn_down = UploadRef(src.ffn_down);
      dst.attn_k_ctx = UploadRef(src.attn_k_ctx);
      dst.attn_v_ctx = UploadRef(src.attn_v_ctx);
      dst.attn_k_ctx_norm = UploadF(src.attn_k_ctx_norm);
      dst.dflare_norm = UploadF(src.dflare_norm);
    }
  }

  // Shortlist (SUPERROC_INK_DSPARK_SHORTLIST=1).
  // The kShortRows text tokens with the largest markov_w1 row norms (sum of
  // squares over the 256 BF16 entries, ties broken by lower token id, kept
  // sorted ascending), computed at load from the drafter file's own data.
  // The Q8 head rows of those tokens are
  // gathered into one contiguous device matrix so the block reads 64K rows
  // instead of the full vocabulary.
  void BuildShortlist(const InkDsparkWeights& draft,
                      const InkDsparkTargetHead& head) {
    if (draft.markov_w1.data == nullptr ||
        draft.markov_w1.type != core::GgmlType::kBF16 ||
        draft.markov_w1.num_elements !=
            static_cast<std::size_t>(markov_rows) * kRank) {
      throw std::runtime_error("shortlist needs the BF16 markov_w1 matrix");
    }
    if (head.output.data == nullptr ||
        head.output.type != core::GgmlType::kQ8_0) {
      throw std::runtime_error("shortlist needs the Q8_0 output matrix");
    }
    shortlist = true;
    short_n = std::min(kShortRows, vocab);
    const std::uint16_t* w1 =
        static_cast<const std::uint16_t*>(draft.markov_w1.data);
    std::vector<std::pair<float, std::uint32_t>> norms;
    norms.reserve(vocab);
    for (std::uint32_t t = 0; t < vocab; ++t) {
      float s = 0.0F;
      const std::uint16_t* row = w1 + static_cast<std::size_t>(t) * kRank;
      for (int c = 0; c < kRank; ++c) {
        const float f = Bf16ToFloatHost(row[c]);
        s += f * f;
      }
      norms.emplace_back(s, t);
    }
    std::partial_sort(norms.begin(), norms.begin() + short_n, norms.end(),
                      [](const auto& a, const auto& b) {
                        return a.first > b.first ||
                               (a.first == b.first && a.second < b.second);
                      });
    short_host_.resize(short_n);
    for (std::uint32_t i = 0; i < short_n; ++i) {
      short_host_[i] = norms[i].second;
    }
    std::sort(short_host_.begin(), short_host_.end());
    void* map_raw = nullptr;
    HIP_CHECK(hipMalloc(&map_raw, sizeof(std::uint32_t) * short_n));
    Keep(map_raw);
    d_short_ids_ = static_cast<std::uint32_t*>(map_raw);
    HIP_CHECK(hipMemcpy(d_short_ids_, short_host_.data(),
                        sizeof(std::uint32_t) * short_n,
                        hipMemcpyHostToDevice));
    const std::size_t row_bytes =
        static_cast<std::size_t>(kHidden / 32) * sizeof(InkQ8Block);
    std::vector<std::uint8_t> gathered(
        static_cast<std::size_t>(short_n) * row_bytes);
    const std::uint8_t* src =
        static_cast<const std::uint8_t*>(head.output.data);
    for (std::uint32_t s = 0; s < short_n; ++s) {
      std::memcpy(gathered.data() + static_cast<std::size_t>(s) * row_bytes,
                  src + static_cast<std::size_t>(short_host_[s]) * row_bytes,
                  row_bytes);
    }
    void* head_raw = nullptr;
    HIP_CHECK(hipMalloc(&head_raw, gathered.size()));
    Keep(head_raw);
    output_short_ = head_raw;
    HIP_CHECK(hipMemcpy(output_short_, gathered.data(), gathered.size(),
                        hipMemcpyHostToDevice));
  }

  // Out(W * latent + bias) = sum_j latent[j] * Out(column_j) + Out(bias),
  // because the Q8_0 dot is linear in the activation. Building the 256
  // columns once means a block reads the output matrix a single time, for
  // the seven hidden rows together, instead of once more per link.
  void BuildBasis() {
    // Shortlist: the basis and bias cover the shortlisted rows only, built
    // from the gathered head, so the per-call update reads 64K rows.
    const std::uint32_t hv = HeadVocab();
    const void* hw = HeadWeight();
    basis = AllocF(static_cast<std::size_t>(kRank) * hv);
    bias_logit = AllocF(hv);
    void* staging = nullptr;
    HIP_CHECK(hipEventRecord(ev0, stream));
    if (markov_context) {
      // The variant's head tables are the file's own: the basis is markov_w2
      // transposed over the head rows, the bias is markov_w2.bias.
      MarkovW2BasisKernel<<<static_cast<unsigned>(hv), 256, 0, stream>>>(
          static_cast<const std::uint16_t*>(markov_w2), markov_w2_bias,
          ShortMap(), basis, bias_logit, static_cast<int>(hv));
      SUPERROC_CHECK_LAUNCH("MarkovW2BasisKernel");
    } else {
      HIP_CHECK(hipMalloc(&staging, sizeof(float) * static_cast<std::size_t>(kRank) *
                                        kHidden));
      float* cols = static_cast<float*>(staging);
      int blocks = 0;
      int threads = 0;
      LaunchGrid(kHidden * kRank, &blocks, &threads);
      GatherHiddenColumnsKernel<<<blocks, threads, 0, stream>>>(
          static_cast<const std::uint16_t*>(hidden_out), cols);
      SUPERROC_CHECK_LAUNCH("GatherHiddenColumnsKernel");
      for (int base = 0; base < kRank; base += kBlock) {
        GemmQ8(hw, cols + static_cast<std::size_t>(base) * kHidden,
               basis + static_cast<std::size_t>(base) * hv, kBlock,
               static_cast<int>(hv), kHidden);
      }
      GemmQ8(hw, hidden_out_bias, bias_logit, 1, static_cast<int>(hv),
             kHidden);
    }
    if (basis_kind == 1 || basis_kind == 2) {
      void* packed = nullptr;
      const std::size_t n =
          static_cast<std::size_t>(kRank) * static_cast<std::size_t>(hv);
      HIP_CHECK(hipMalloc(&packed, sizeof(std::uint16_t) * n));
      Keep(packed);
      basis_bf = static_cast<std::uint16_t*>(packed);
      int conv_blocks = 0;
      int conv_threads = 0;
      LaunchGrid(static_cast<int>(n), &conv_blocks, &conv_threads);
      if (basis_kind == 1) {
        FloatToBf16Kernel<<<conv_blocks, conv_threads, 0, stream>>>(
            basis, basis_bf, static_cast<int>(n));
        SUPERROC_CHECK_LAUNCH("FloatToBf16Kernel");
      } else {
        FloatToFp16Kernel<<<conv_blocks, conv_threads, 0, stream>>>(
            basis, basis_bf, static_cast<int>(n));
        SUPERROC_CHECK_LAUNCH("FloatToFp16Kernel");
      }
    } else if (basis_kind == 3) {
      q8_blocks = (static_cast<int>(hv) + 31) >> 5;
      void* packed = nullptr;
      const std::size_t n =
          static_cast<std::size_t>(kRank) * static_cast<std::size_t>(q8_blocks);
      HIP_CHECK(hipMalloc(&packed, sizeof(InkQ8Block) * n));
      Keep(packed);
      basis_q8 = static_cast<InkQ8Block*>(packed);
      int conv_blocks = 0;
      int conv_threads = 0;
      LaunchGrid(static_cast<int>(n), &conv_blocks, &conv_threads);
      QuantizeBasisQ8Kernel<<<conv_blocks, conv_threads, 0, stream>>>(
          basis, basis_q8, static_cast<int>(hv), kRank);
      SUPERROC_CHECK_LAUNCH("QuantizeBasisQ8Kernel");
    } else if (basis_kind == 4) {
      row_stride = (static_cast<int>(hv) + 15) & ~15;
      void* packed = nullptr;
      HIP_CHECK(hipMalloc(&packed, static_cast<std::size_t>(kRank) *
                                       static_cast<std::size_t>(row_stride)));
      Keep(packed);
      basis_i8 = static_cast<std::int8_t*>(packed);
      basis_row_scale = AllocF(kRank);
      QuantizeBasisRowKernel<<<kRank, 256, 0, stream>>>(
          basis, basis_i8, basis_row_scale, static_cast<int>(hv), row_stride);
      SUPERROC_CHECK_LAUNCH("QuantizeBasisRowKernel");
    }
    HIP_CHECK(hipEventRecord(ev1, stream));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    basis_seconds = static_cast<double>(ms) / 1000.0;
    if (staging != nullptr) {
      HIP_CHECK(hipFree(staging));
    }
    if (basis_kind != 0) {
      // The links read the packed copy only.
      Drop(basis);
      basis = nullptr;
    }
  }

  int NoteGemm(const char* name, int m, int n, int k) {
    for (int i = 0; i < n_gemm_acc; ++i) {
      if (std::strcmp(gemm_acc[i].name, name) == 0) {
        return i;
      }
    }
    if (n_gemm_acc >= 24) {
      throw std::runtime_error("gpu drafter gemm table is full");
    }
    GemmAcc& row = gemm_acc[n_gemm_acc];
    std::snprintf(row.name, sizeof(row.name), "%s", name);
    row.m = m;
    row.n = n;
    row.k = k;
    row.bytes = static_cast<double>(m) * (static_cast<double>(k) / 32.0) * 34.0;
    return n_gemm_acc++;
  }

  void GemmQ8(const void* weight, const float* x, float* out, int batch, int m,
              int k, const char* name = nullptr, bool allow_fast = false) {
    if (batch < 1 || batch > kBlock || m < 1 || k < 32 || (k % 32) != 0) {
      throw std::runtime_error("gpu drafter Q8 shape is not supported");
    }
    const bool time_it = stamp_events && name != nullptr;
    if (time_it) {
      if (gmark + 2 > kGemmEv) {
        throw std::runtime_error("gpu drafter gemm events ran out");
      }
      gemm_ids[gmark / 2] = NoteGemm(name, m, batch, k);
      HIP_CHECK(hipEventRecord(gev[gmark], stream));
      ++gmark;
    }
    if (exact) {
      int blocks = 0;
      int threads = 0;
      LaunchGrid(m, &blocks, &threads);
      ExactQ8Kernel<<<blocks, threads, 0, stream>>>(
          static_cast<const InkQ8Block*>(weight), x, out, batch, m, k);
      SUPERROC_CHECK_LAUNCH("ExactQ8Kernel");
    } else if (allow_fast && (gemm_mode == 1 || gemm_mode == 3) &&
               (gemm_mode == 1 || (name != nullptr && (std::strstr(name, "gate") != nullptr ||
                                                      std::strstr(name, "_up") != nullptr ||
                                                      std::strstr(name, "down") != nullptr)))) {
      // gemm.hpp:259. Eight rows, one WMMA launch. The activation is quantized
      // from FP32 so the chassis kernel is not handed a BF16 copy.
      const std::size_t bytes = superroc::hip::QuantizedActivationBytes(
          static_cast<std::size_t>(batch), static_cast<std::size_t>(k));
      if (bytes > act_q8_cap) {
        throw std::runtime_error("gpu drafter Q8 activation scratch is short");
      }
      superroc::hip::LaunchQuantizeActivationQ8_1FromFp32(
          x, act_q8, static_cast<std::size_t>(batch), static_cast<std::size_t>(k),
          stream);
      superroc::hip::LaunchBatchedQuantGEMMPreQuantized(
          core::GgmlType::kQ8_0, weight, act_q8, out,
          static_cast<std::size_t>(batch), static_cast<std::size_t>(m),
          static_cast<std::size_t>(k), stream);
    } else if (allow_fast && gemm_mode == 2) {
      // gemm.hpp:182. It quantizes a BF16 activation and calls the same WMMA
      // kernel. The head and the basis build stay on the FP32 launcher.
      superroc::hip::LaunchFloatToBfloat16(
          x, act_bf, static_cast<std::size_t>(batch) * static_cast<std::size_t>(k),
          stream);
      superroc::hip::LaunchBatchedQuantGEMM(
          core::GgmlType::kQ8_0, weight, act_bf, out,
          static_cast<std::size_t>(batch), static_cast<std::size_t>(m),
          static_cast<std::size_t>(k), stream);
    } else if (allow_fast &&
               (gemm_mode == 4 ||
                (gemm_mode == 5 && name != nullptr &&
                 (std::strstr(name, "gate") != nullptr ||
                  std::strstr(name, "_up") != nullptr ||
                  std::strstr(name, "down") != nullptr)))) {
      // gemm.hpp:190. One launch for all eight rows. Q8_0 weights, BF16
      // activation, no Q8_1 quantize. :182 and :259 miss rel L2 1e-3.
      superroc::hip::LaunchFloatToBfloat16(
          x, act_bf, static_cast<std::size_t>(batch) * static_cast<std::size_t>(k),
          stream);
      superroc::hip::LaunchBatchedQuantGEMMBf16(
          core::GgmlType::kQ8_0, weight, act_bf, out,
          static_cast<std::size_t>(batch), static_cast<std::size_t>(m),
          static_cast<std::size_t>(k), stream);
    } else {
      // The host dots are FP32. This launcher keeps that product for the head
      // and for the load-time basis.
      superroc::hip::LaunchBatchedQuantGEMMFp32(
          core::GgmlType::kQ8_0, weight, x, out, static_cast<std::size_t>(batch),
          static_cast<std::size_t>(m), static_cast<std::size_t>(k), stream);
    }
    if (time_it) {
      HIP_CHECK(hipEventRecord(gev[gmark], stream));
      ++gmark;
    }
  }

  void GemmBf16(const void* weight, const float* x, float* out, int batch, int m,
                int k) {
    if (batch < 1 || batch > kBlock || m < 1 || k < 1) {
      throw std::runtime_error("gpu drafter BF16 shape is not supported");
    }
    if (exact) {
      int blocks = 0;
      int threads = 0;
      LaunchGrid(m, &blocks, &threads);
      ExactBf16Kernel<<<blocks, threads, 0, stream>>>(
          static_cast<const std::uint16_t*>(weight), x, out, batch, m, k);
      SUPERROC_CHECK_LAUNCH("ExactBf16Kernel");
      return;
    }
    superroc::hip::LaunchExactBf16GEMMFp32SmallBatch(
        weight, x, out, static_cast<std::size_t>(batch),
        static_cast<std::size_t>(m), static_cast<std::size_t>(k), stream);
  }

  void Rms(float* dst, const float* src, const float* weight, int rows, int n,
           float eps) {
    if (OldDraftKernels()) {
      int blocks = 0;
      int threads = 0;
      LaunchGrid(rows, &blocks, &threads);
      RmsRowsKernel<<<blocks, threads, 0, stream>>>(dst, src, weight, rows, n,
                                                    eps);
      SUPERROC_CHECK_LAUNCH("RmsRowsKernel");
      return;
    }
    RmsRowsFastKernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        dst, src, weight, rows, n, eps);
    SUPERROC_CHECK_LAUNCH("RmsRowsFastKernel");
  }

  void Rope(float* heads, int n_rows, int n_heads) {
    const int n = n_rows * n_heads * kPairs;
    int blocks = 0;
    int threads = 0;
    LaunchGrid(n, &blocks, &threads);
    RopePairsKernel<<<blocks, threads, 0, stream>>>(heads, n_rows, n_heads,
                                                    d_vary, inv_freq);
    SUPERROC_CHECK_LAUNCH("RopePairsKernel");
  }

  void LaunchAdd(float* a, const float* b, int n) {
    int blocks = 0;
    int threads = 0;
    LaunchGrid(n, &blocks, &threads);
    AddKernel<<<blocks, threads, 0, stream>>>(a, b, n);
    SUPERROC_CHECK_LAUNCH("AddKernel");
  }

  void LaunchBias(float* y_row, const float* bias, int n) {
    int blocks = 0;
    int threads = 0;
    LaunchGrid(n, &blocks, &threads);
    AddBiasKernel<<<blocks, threads, 0, stream>>>(y_row, bias, n);
    SUPERROC_CHECK_LAUNCH("AddBiasKernel");
  }

  void LaunchSwi(float* gate_row, const float* up_row, int n) {
    int blocks = 0;
    int threads = 0;
    LaunchGrid(n, &blocks, &threads);
    SwiGluKernel<<<blocks, threads, 0, stream>>>(gate_row, up_row, n);
    SUPERROC_CHECK_LAUNCH("SwiGluKernel");
  }

  void RewindTo(std::uint32_t position) {
    if (position > n_pos) {
      throw std::runtime_error("rewind position is past the injected count");
    }
    for (auto& tag : tags) {
      if (tag != std::numeric_limits<std::uint32_t>::max() &&
          tag > position) {
        tag = std::numeric_limits<std::uint32_t>::max();
      }
    }
    link_prepared_ = false;
    n_pos = position;
  }

  void SkipTo(std::uint32_t position) {
    if (position < n_pos) {
      throw std::runtime_error("skip position is behind the injected count");
    }
    if (!RingCacheEnabled() &&
        position > static_cast<std::uint32_t>(kMaxPos)) {
      throw std::runtime_error("skip position exceeds the gpu drafter cache");
    }
    if (position == n_pos) {
      return;
    }
    link_prepared_ = false;
    if (RingCacheEnabled()) {
      // Zero the skipped slots, wrapping at the cache capacity. A span at or
      // past the capacity zeroes every slot (each residue is covered).
      const std::uint64_t span =
          static_cast<std::uint64_t>(position) - n_pos;
      const std::uint32_t cap = static_cast<std::uint32_t>(kMaxPos);
      for (int i = 0; i < 3; ++i) {
        if (span >= cap) {
          HIP_CHECK(hipMemsetAsync(layers[i].cache_k, 0,
                                  static_cast<std::size_t>(cap) * kKvDim *
                                      sizeof(float),
                                  stream));
          HIP_CHECK(hipMemsetAsync(layers[i].cache_v, 0,
                                  static_cast<std::size_t>(cap) * kKvDim *
                                      sizeof(float),
                                  stream));
          continue;
        }
        const std::uint32_t start = n_pos % cap;
        const std::uint32_t n = static_cast<std::uint32_t>(span);
        const std::uint32_t first_n = std::min(n, cap - start);
        HIP_CHECK(hipMemsetAsync(
            layers[i].cache_k + static_cast<std::size_t>(start) * kKvDim, 0,
            static_cast<std::size_t>(first_n) * kKvDim * sizeof(float),
            stream));
        HIP_CHECK(hipMemsetAsync(
            layers[i].cache_v + static_cast<std::size_t>(start) * kKvDim, 0,
            static_cast<std::size_t>(first_n) * kKvDim * sizeof(float),
            stream));
        if (first_n < n) {
          const std::size_t rest = static_cast<std::size_t>(n - first_n) *
                                   kKvDim * sizeof(float);
          HIP_CHECK(hipMemsetAsync(layers[i].cache_k, 0, rest, stream));
          HIP_CHECK(hipMemsetAsync(layers[i].cache_v, 0, rest, stream));
        }
      }
    } else {
      const std::size_t rows =
          static_cast<std::size_t>(position - n_pos) * kKvDim;
      for (int i = 0; i < 3; ++i) {
        HIP_CHECK(hipMemsetAsync(
            layers[i].cache_k + static_cast<std::size_t>(n_pos) * kKvDim, 0,
            rows * sizeof(float), stream));
        HIP_CHECK(hipMemsetAsync(
            layers[i].cache_v + static_cast<std::size_t>(n_pos) * kKvDim, 0,
            rows * sizeof(float), stream));
      }
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    n_pos = position;
  }

  void Inject(std::uint32_t position, const float* host_taps, float* anchor_sum) {
    if (host_taps == nullptr) {
      throw std::runtime_error("inject taps are null");
    }
    if (position != n_pos) {
      throw std::runtime_error("inject position is not the next committed token");
    }
    if (!RingCacheEnabled() && position >= kMaxPos) {
      throw std::runtime_error("inject position exceeds the gpu drafter cache");
    }
    link_prepared_ = false;
    HIP_CHECK(hipMemcpy(taps, host_taps, sizeof(float) * 4U * kHidden,
                       hipMemcpyHostToDevice));
    HIP_CHECK(hipEventRecord(tap0, stream));
    const std::size_t slot = static_cast<std::size_t>(position) % tags.size();
    // Ring: the cache row is slot position % kMaxPos; RoPE keeps the absolute
    // position. Today's path passes position (identical when < kMaxPos).
    const unsigned cache_slot = RingCacheEnabled()
                                    ? position % static_cast<unsigned>(kMaxPos)
                                    : position;
    // 3 layers * 8 heads * (K and V). One workgroup per head.
    InjectFusedKernel<<<48, kDim, 0, stream>>>(
        taps, mix_w, dspark_norm, inv_freq, d_inj, anchor + slot * kHidden,
        anchor_sum != nullptr ? d_q0 : nullptr, position, rms_eps, cache_slot);
    SUPERROC_CHECK_LAUNCH("InjectFusedKernel");
    tags[slot] = position;
    HIP_CHECK(hipEventRecord(tap1, stream));
    // Device drafter round: no host wait between rounds; the launch orders on the stream.
    // The anchor-sum readback below still syncs when a caller asks for it.
    if (!Rows2DrafterRound()) {
      HIP_CHECK(hipStreamSynchronize(stream));
      float tap_ms = 0.0F;
      HIP_CHECK(hipEventElapsedTime(&tap_ms, tap0, tap1));
      sum_tap += static_cast<double>(tap_ms);
    }
    ++n_inject;
    if (anchor_sum != nullptr) {
      HIP_CHECK(hipMemcpy(anchor_sum, d_q0, sizeof(float), hipMemcpyDeviceToHost));
    }
    ++n_pos;
  }

  // Batched inject: rows [first, first + n) arrive as one host block of
  // n * 4 * kHidden floats. Chunks of 512 rows share one H2D copy and one
  // launch; the result equals n calls to Inject (same per-row math, and the
  // anchor ring holds the same last tags.size() rows).
  void InjectRows(std::uint32_t first, std::uint32_t n,
                  const float* host_rows) {
    if (n == 0) {
      if (first != n_pos) {
        throw std::runtime_error(
            "inject position is not the next committed token");
      }
      return;
    }
    if (host_rows == nullptr) {
      throw std::runtime_error("inject taps are null");
    }
    if (first != n_pos) {
      throw std::runtime_error("inject position is not the next committed token");
    }
    if (!RingCacheEnabled() &&
        static_cast<std::uint64_t>(first) + n >
            static_cast<std::uint64_t>(kMaxPos)) {
      throw std::runtime_error("inject position exceeds the gpu drafter cache");
    }
    link_prepared_ = false;
    constexpr std::uint32_t kChunk = 512;
    const std::size_t row_floats = 4U * kHidden;
    if (inject_staging == nullptr) {
      inject_staging =
          AllocF(static_cast<std::size_t>(kChunk) * row_floats);
    }
    if (inject_mix == nullptr) {
      inject_mix = AllocF(static_cast<std::size_t>(kChunk) * row_floats);
    }
    const int prime_mode = PrimeBatchMode();
    if (prime_mode >= 2) {
      if (inject_kproj == nullptr) {
        inject_kproj = AllocF(static_cast<std::size_t>(kChunk) * kKvDim);
      }
      if (inject_vproj == nullptr) {
        inject_vproj = AllocF(static_cast<std::size_t>(kChunk) * kKvDim);
      }
    }
    const unsigned ring = RingCacheEnabled() ? 1U : 0U;
    HIP_CHECK(hipEventRecord(tap0, stream));
    for (std::uint32_t done = 0; done < n; done += kChunk) {
      const std::uint32_t rows = std::min(kChunk, n - done);
      const float* src = host_rows + static_cast<std::size_t>(done) * row_floats;
      HIP_CHECK(hipMemcpy(inject_staging, src,
                          sizeof(float) * row_floats * rows,
                          hipMemcpyHostToDevice));
      if (prime_mode >= 2) {
        // Path 2: the mix pass writes slot-major so each layer's rows are one
        // contiguous [rows x kHidden] GEMM activation; K and V are then one
        // Q8_0 GEMM per layer over every row (the chassis small-batch
        // launcher DraftBlock uses), and the tail kernel finishes the head
        // norm/RoPE/cache writes. Not bit-identical (GEMM reduction order).
        InjectRowsMixSlotMajorKernel<<<dim3(4, rows), kDim, 0, stream>>>(
            inject_staging, mix_w, dspark_norm, d_inj, inject_mix, rows, kChunk,
            rms_eps);
        SUPERROC_CHECK_LAUNCH("InjectRowsMixSlotMajorKernel");
        for (unsigned layer_i = 0; layer_i < 3U; ++layer_i) {
          const float* layer_x =
              inject_mix + static_cast<std::size_t>(layer_i + 1U) * kChunk *
                               kHidden;
          superroc::hip::LaunchBatchedQuantGEMMFp32(
              core::GgmlType::kQ8_0, layers[layer_i].attn_k_ctx, layer_x,
              inject_kproj, rows, kKvDim, kHidden, stream);
          SUPERROC_CHECK_LAUNCH("LaunchBatchedQuantGEMMFp32(k_ctx)");
          superroc::hip::LaunchBatchedQuantGEMMFp32(
              core::GgmlType::kQ8_0, layers[layer_i].attn_v_ctx, layer_x,
              inject_vproj, rows, kKvDim, kHidden, stream);
          SUPERROC_CHECK_LAUNCH("LaunchBatchedQuantGEMMFp32(v_ctx)");
          InjectRowsKvTailKernel<<<dim3(kKvHeads, rows), kDim, 0, stream>>>(
              inject_kproj, inject_vproj, inject_mix, inv_freq, d_inj, anchor,
              first + done, rows, static_cast<unsigned>(tags.size()), rms_eps,
              ring, layer_i, kHidden);
          SUPERROC_CHECK_LAUNCH("InjectRowsKvTailKernel");
        }
      } else {
        // Path 1: one mix pass writes every row's four normalized mixes once;
        // the K/V pass then reads them instead of repeating the mix per head.
        InjectRowsMixKernel<<<dim3(4, rows), kDim, 0, stream>>>(
            inject_staging, mix_w, dspark_norm, d_inj, inject_mix, rows,
            rms_eps);
        SUPERROC_CHECK_LAUNCH("InjectRowsMixKernel");
        InjectRowsKvKernel<<<dim3(48, rows), kDim, 0, stream>>>(
            inject_mix, inv_freq, d_inj, anchor, first + done, rows,
            static_cast<unsigned>(tags.size()), rms_eps, ring);
        SUPERROC_CHECK_LAUNCH("InjectRowsKvKernel");
      }
    }
    // Per-row Inject leaves exactly the last tags.size() positions in the
    // anchor/tag ring; write just those.
    const std::uint32_t keep =
        std::min(n, static_cast<std::uint32_t>(tags.size()));
    for (std::uint32_t i = n - keep; i < n; ++i) {
      const std::uint32_t position = first + i;
      tags[static_cast<std::size_t>(position) % tags.size()] = position;
    }
    HIP_CHECK(hipEventRecord(tap1, stream));
    // Device drafter round: no host wait between rounds; the launches order on the stream.
    // CopyTimes reports no tap ms on this path (the timed path syncs instead).
    if (!Rows2DrafterRound()) {
      HIP_CHECK(hipStreamSynchronize(stream));
      float tap_ms = 0.0F;
      HIP_CHECK(hipEventElapsedTime(&tap_ms, tap0, tap1));
      sum_tap += static_cast<double>(tap_ms);
    }
    n_inject += n;
    n_pos += n;
  }

  // Device-drafter-round batched inject of device rows [first, first + n). Same committed-
  // position contract and the same kernels as InjectRows; the per-chunk copy
  // is a D2D from the verifier's tap buffer (already complete: the verify
  // pass's readback synced its stream before upkeep ran). No host wait.
  void InjectDeviceRows(std::uint32_t first, std::uint32_t n,
                        const float* dev_rows) {
    if (n == 0) {
      if (first != n_pos) {
        throw std::runtime_error(
            "inject position is not the next committed token");
      }
      return;
    }
    if (dev_rows == nullptr) {
      throw std::runtime_error("inject taps are null");
    }
    if (first != n_pos) {
      throw std::runtime_error("inject position is not the next committed token");
    }
    if (!RingCacheEnabled() &&
        static_cast<std::uint64_t>(first) + n >
            static_cast<std::uint64_t>(kMaxPos)) {
      throw std::runtime_error("inject position exceeds the gpu drafter cache");
    }
    link_prepared_ = false;
    constexpr std::uint32_t kChunk = 512;
    const std::size_t row_floats = 4U * kHidden;
    if (inject_staging == nullptr) {
      inject_staging =
          AllocF(static_cast<std::size_t>(kChunk) * row_floats);
    }
    if (inject_mix == nullptr) {
      inject_mix = AllocF(static_cast<std::size_t>(kChunk) * row_floats);
    }
    const int prime_mode = PrimeBatchMode();
    if (prime_mode >= 2) {
      if (inject_kproj == nullptr) {
        inject_kproj = AllocF(static_cast<std::size_t>(kChunk) * kKvDim);
      }
      if (inject_vproj == nullptr) {
        inject_vproj = AllocF(static_cast<std::size_t>(kChunk) * kKvDim);
      }
    }
    const unsigned ring = RingCacheEnabled() ? 1U : 0U;
    HIP_CHECK(hipEventRecord(tap0, stream));
    for (std::uint32_t done = 0; done < n; done += kChunk) {
      const std::uint32_t rows = std::min(kChunk, n - done);
      const float* src = dev_rows + static_cast<std::size_t>(done) * row_floats;
      HIP_CHECK(hipMemcpyAsync(inject_staging, src,
                               sizeof(float) * row_floats * rows,
                               hipMemcpyDeviceToDevice, stream));
      if (prime_mode >= 2) {
        InjectRowsMixSlotMajorKernel<<<dim3(4, rows), kDim, 0, stream>>>(
            inject_staging, mix_w, dspark_norm, d_inj, inject_mix, rows, kChunk,
            rms_eps);
        SUPERROC_CHECK_LAUNCH("InjectRowsMixSlotMajorKernel");
        for (unsigned layer_i = 0; layer_i < 3U; ++layer_i) {
          const float* layer_x =
              inject_mix + static_cast<std::size_t>(layer_i + 1U) * kChunk *
                             kHidden;
          superroc::hip::LaunchBatchedQuantGEMMFp32(
              core::GgmlType::kQ8_0, layers[layer_i].attn_k_ctx, layer_x,
              inject_kproj, rows, kKvDim, kHidden, stream);
          SUPERROC_CHECK_LAUNCH("LaunchBatchedQuantGEMMFp32(k_ctx)");
          superroc::hip::LaunchBatchedQuantGEMMFp32(
              core::GgmlType::kQ8_0, layers[layer_i].attn_v_ctx, layer_x,
              inject_vproj, rows, kKvDim, kHidden, stream);
          SUPERROC_CHECK_LAUNCH("LaunchBatchedQuantGEMMFp32(v_ctx)");
          InjectRowsKvTailKernel<<<dim3(kKvHeads, rows), kDim, 0, stream>>>(
              inject_kproj, inject_vproj, inject_mix, inv_freq, d_inj, anchor,
              first + done, rows, static_cast<unsigned>(tags.size()), rms_eps,
              ring, layer_i, kHidden);
          SUPERROC_CHECK_LAUNCH("InjectRowsKvTailKernel");
        }
      } else {
        InjectRowsMixKernel<<<dim3(4, rows), kDim, 0, stream>>>(
            inject_staging, mix_w, dspark_norm, d_inj, inject_mix, rows,
            rms_eps);
        SUPERROC_CHECK_LAUNCH("InjectRowsMixKernel");
        InjectRowsKvKernel<<<dim3(48, rows), kDim, 0, stream>>>(
            inject_mix, inv_freq, d_inj, anchor, first + done, rows,
            static_cast<unsigned>(tags.size()), rms_eps, ring);
        SUPERROC_CHECK_LAUNCH("InjectRowsKvKernel");
      }
    }
    // Same ring update as InjectRows: the last tags.size() positions.
    const std::uint32_t keep =
        std::min(n, static_cast<std::uint32_t>(tags.size()));
    for (std::uint32_t i = n - keep; i < n; ++i) {
      const std::uint32_t position = first + i;
      tags[static_cast<std::size_t>(position) % tags.size()] = position;
    }
    HIP_CHECK(hipEventRecord(tap1, stream));
    n_inject += n;
    n_pos += n;
  }

  // One 8-row block. `d_vary` already holds this call's token, position, and
  // anchor row. Event 0 brackets the block. The mark count is what CopyTimes
  // indexes, so a new kernel has to stay inside an existing gap.
  void EnqueueBlock(std::uint32_t n_new, bool fused, bool with_stats) {
    gmark = 0;
    nprof = 0;
    if (stamp_events) {
      HIP_CHECK(hipEventRecord(ev0, stream));
    }
    Mark();
    EmbedMaskKernel<<<1, 256, 0, stream>>>(
        static_cast<const InkQ8Block*>(token_embd), token_norm, mask, hidden,
        d_vary, head_eps);
    SUPERROC_CHECK_LAUNCH("EmbedMaskKernel");
    Mark();

    static const char* kQkvName[3] = {"layer0_qkv", "layer1_qkv", "layer2_qkv"};
    static const char* kOName[3] = {"layer0_o", "layer1_o", "layer2_o"};
    static const char* kGuName[3] = {"layer0_gateup", "layer1_gateup",
                                    "layer2_gateup"};
    static const char* kDName[3] = {"layer0_down", "layer1_down", "layer2_down"};
    for (int layer_i = 0; layer_i < 3; ++layer_i) {
      Layer& layer = layers[layer_i];
      Rms(normed, hidden, layer.attn_norm, kBlock, kHidden, rms_eps);
      // Q, K, and V are one product. Layer 0 has the same three matrices as
      // the later layers; the old per-call launches were what the idle GPU
      // waited on after the one-workgroup embed.
      GemmQ8(layer.qkv, normed, packed_qkv, kBlock, kQkv, kHidden,
             kQkvName[layer_i], true);
      if (layer_i == 0 && with_stats) {
        HIP_CHECK(hipMemsetAsync(d_q0, 0, sizeof(float), stream));
      }
      // One launch for the split, both head RMS norms, RoPE, and the V copy.
      // Layer 0's extra work is the raw-Q sum, folded into this kernel.
      PostQkvKernel<<<kBlock * (kHeads + kKvHeads), 32, 0, stream>>>(
          packed_qkv, query, key, value, layer.attn_q_norm, layer.attn_k_norm,
          inv_freq, d_vary, rms_eps, layer_i,
          layer_i == 0 && with_stats ? d_q0 : nullptr);
      SUPERROC_CHECK_LAUNCH("PostQkvKernel");
      Mark();

      if (OldDraftKernels()) {
        AttnKernel<<<kBlock * kHeads, 32, 0, stream>>>(
            query, key, value, layer.cache_k, layer.cache_v, attn, d_vary,
            layer_i, window, layer.local, scale);
        SUPERROC_CHECK_LAUNCH("AttnKernel");
      } else {
        AttnOnlineKernel<<<kBlock * kHeads, 256, 0, stream>>>(
            query, key, value, layer.cache_k, layer.cache_v, attn, d_vary,
            layer_i, window, layer.local, scale);
        SUPERROC_CHECK_LAUNCH("AttnOnlineKernel");
      }
      Mark();
      GemmQ8(layer.attn_output, attn, proj, kBlock, kHidden, kQ, kOName[layer_i],
             true);
      LaunchAdd(hidden, proj, kBlock * kHidden);
      Mark();
      Rms(normed, hidden, layer.ffn_norm, kBlock, kHidden, rms_eps);
      GemmQ8(layer.gate_up, normed, packed_ffn, kBlock, 2 * kFf, kHidden,
             kGuName[layer_i], true);
      {
        int blocks = 0;
        int threads = 0;
        LaunchGrid(kBlock * kFf, &blocks, &threads);
        SwiGluPackedKernel<<<blocks, threads, 0, stream>>>(packed_ffn, gate);
        SUPERROC_CHECK_LAUNCH("SwiGluPackedKernel");
      }
      GemmQ8(layer.ffn_down, gate, proj, kBlock, kHidden, kFf, kDName[layer_i],
             true);
      LaunchAdd(hidden, proj, kBlock * kHidden);
      Mark();
    }

    Rms(normed, hidden, output_norm, kBlock, kHidden, rms_eps);
    if (with_stats) {
      SumRowKernel<<<1, 1, 0, stream>>>(normed + kHidden, kHidden, d_h1);
      SUPERROC_CHECK_LAUNCH("SumRowKernel");
    }
    Mark();
    GemmQ8(HeadWeight(), normed + kHidden, raw_h, static_cast<int>(n_new),
           static_cast<int>(HeadVocab()), kHidden, "head", false);
    Mark();
    HIP_CHECK(hipMemsetAsync(state, 0, sizeof(float) * kRank, stream));
    SeedPrevKernel<<<1, 1, 0, stream>>>(d_vary, d_prev);
    SUPERROC_CHECK_LAUNCH("SeedPrevKernel");
    const float* context = host_vary.ctx;
    if (fused) {
      FusedHeadArgs args;
      args.normed = normed;
      args.context = context;
      args.hidden_logit = raw_h;
      args.basis_f = basis;
      args.basis_h = basis_bf;
      args.basis_q = basis_q8;
      args.basis_i8 = basis_i8;
      args.basis_row_scale = basis_row_scale;
      args.q8_blocks = q8_blocks;
      args.row_stride = row_stride;
      args.bias_logit = bias_logit;
      args.logits = logits;
      args.state = state;
      args.prev_embd = prev_embd;
      args.joint_row = joint_row;
      args.y = y;
      args.joint_w = static_cast<const std::uint16_t*>(joint);
      args.joint_bias = joint_bias;
      args.markov = static_cast<const std::uint16_t*>(markov);
      args.d_prev = d_prev;
      args.d_ids = d_ids;
      args.d_win = d_win;
      args.partials = partials;
      args.n_new = static_cast<int>(n_new);
      args.vocab = static_cast<int>(vocab);
      args.cap = softcap;
      for (std::uint32_t link = 0; link < n_new; ++link) {
        Mark();
        if (link == 0) {
          void* kargs[] = {&args};
          const void* fused_fn =
              reinterpret_cast<const void*>(FusedRecurrentKernel<0>);
          if (basis_kind == 1) {
            fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<1>);
          } else if (basis_kind == 2) {
            fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<2>);
          } else if (basis_kind == 3) {
            fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<3>);
          } else if (basis_kind == 4) {
            fused_fn = reinterpret_cast<const void*>(FusedRecurrentKernel<4>);
          }
          HIP_CHECK(hipLaunchCooperativeKernel(
              const_cast<void*>(fused_fn), dim3(static_cast<unsigned>(fused_grid)),
              dim3(kFusedThreads), kargs, 0, stream));
        }
        Mark();
        Mark();
      }
    } else {
      for (std::uint32_t link = 0; link < n_new; ++link) {
        superroc::hip::LaunchEmbeddingLookup(markov, core::GgmlType::kBF16, d_prev,
                                             prev_embd, kRank, stream);
        const float* row = normed + static_cast<std::size_t>(link + 1U) * kHidden;
        {
          int blocks = 0;
          int threads = 0;
          LaunchGrid(kJoint, &blocks, &threads);
          PackJointKernel<<<blocks, threads, 0, stream>>>(
              joint_row, state, prev_embd, row, d_vary,
              stop_on_ ? d_stop : nullptr);
          SUPERROC_CHECK_LAUNCH("PackJointKernel");
        }
        if (exact) {
          GemmBf16(joint, joint_row, y, 1, kY, kJoint);
          LaunchBias(y, joint_bias, kY);
        } else {
          // 768 warps, one per output row. The chassis small-batch GEMM
          // covers this M with 24 blocks and measured 65 GB/s.
          JointGemvKernel<<<kY / 8, 256, 0, stream>>>(
              static_cast<const std::uint16_t*>(joint), joint_row, joint_bias,
              y, stop_on_ ? d_stop : nullptr);
          SUPERROC_CHECK_LAUNCH("JointGemvKernel");
        }
        HeadStateKernel<<<1, kRank, 0, stream>>>(
            y, state, prev_embd, stop_on_ ? d_stop : nullptr);
        SUPERROC_CHECK_LAUNCH("HeadStateKernel");
        Mark();
        // Shortlist: the per-link update covers the shortlisted rows only
        // (HeadVocab), with the gathered head and short basis/bias.
        const std::uint32_t hv = HeadVocab();
        if (fold) {
          int blocks = 0;
          int threads = 0;
          LaunchGrid(static_cast<int>(hv >> 1), &blocks, &threads);
          if (basis_kind == 2) {
            BasisSoftcapF16Kernel<<<blocks, threads, 0, stream>>>(
                raw_h + static_cast<std::size_t>(link) * hv, basis_bf,
                bias_logit, prev_embd,
                logits + static_cast<std::size_t>(link) * hv,
                static_cast<int>(hv), softcap, stop_on_ ? d_stop : nullptr);
            SUPERROC_CHECK_LAUNCH("BasisSoftcapF16Kernel");
          } else if (use_bf16_basis) {
            BasisSoftcapBf16Kernel<<<blocks, threads, 0, stream>>>(
                raw_h + static_cast<std::size_t>(link) * hv, basis_bf,
                bias_logit, prev_embd,
                logits + static_cast<std::size_t>(link) * hv,
                static_cast<int>(hv), softcap, stop_on_ ? d_stop : nullptr);
            SUPERROC_CHECK_LAUNCH("BasisSoftcapBf16Kernel");
          } else {
            BasisSoftcapKernel<<<blocks, threads, 0, stream>>>(
                raw_h + static_cast<std::size_t>(link) * hv, basis, bias_logit,
                prev_embd, logits + static_cast<std::size_t>(link) * hv,
                static_cast<int>(hv), softcap, stop_on_ ? d_stop : nullptr);
            SUPERROC_CHECK_LAUNCH("BasisSoftcapKernel");
          }
        } else {
          GemmBf16(hidden_out, prev_embd, corr, 1, kHidden, kRank);
          LaunchBias(corr, hidden_out_bias, kHidden);
          GemmQ8(HeadWeight(), corr, raw_c, 1, static_cast<int>(hv), kHidden);
          int blocks = 0;
          int threads = 0;
          LaunchGrid(static_cast<int>(hv), &blocks, &threads);
          AddSoftcapKernel<<<blocks, threads, 0, stream>>>(
              raw_h + static_cast<std::size_t>(link) * hv, raw_c,
              logits + static_cast<std::size_t>(link) * hv,
              static_cast<int>(hv), softcap, stop_on_ ? d_stop : nullptr);
          SUPERROC_CHECK_LAUNCH("AddSoftcapKernel");
        }
        Mark();
        ArgmaxPartialKernel<<<kArgmaxBlocks, kArgmaxThreads, 0, stream>>>(
            logits + static_cast<std::size_t>(link) * hv, static_cast<int>(hv),
            partials, stop_on_ ? d_stop : nullptr);
        SUPERROC_CHECK_LAUNCH("ArgmaxPartialKernel");
        ArgmaxFinalKernel<<<1, kArgmaxThreads, 0, stream>>>(
            partials, kArgmaxBlocks, d_ids + link, d_prev, d_win + link,
            ShortMap(), stop_on_ ? d_pmax + link : nullptr,
            stop_on_ ? d_stop : nullptr, stop_floor_);
        SUPERROC_CHECK_LAUNCH("ArgmaxFinalKernel");
        Mark();
      }
    }
    if (stamp_events) {
      HIP_CHECK(hipEventRecord(ev1, stream));
    }
  }

  void LaunchGraph() {
    HIP_CHECK(hipEventRecord(ev0, stream));
    HIP_CHECK(hipGraphLaunch(graph_exec, stream));
    HIP_CHECK(hipEventRecord(ev1, stream));
  }

  // Block prefix for the per-link path: the launches EnqueueBlock runs
  // before the recurrent links, always for the full 7-row block, with
  // `id_prev` as the anchor token. No profiling marks and no event records:
  // this path leaves the group-time counters alone.
  void DraftLinkBegin(std::uint32_t pos0, std::uint32_t id_prev) {
    host_vary.token = id_prev;
    host_vary.pos0 = pos0;
    host_vary.hist_end = pos0;
    for (int layer_i = 0; layer_i < 3; ++layer_i) {
      const std::uint32_t hist_end = pos0;
      host_vary.hist_start[layer_i] =
          layers[layer_i].local && hist_end + 1U > window
              ? hist_end + 1U - window
              : 0U;
    }
    if (RingCacheEnabled() &&
        pos0 > static_cast<std::uint32_t>(kMaxPos)) {
      const std::uint32_t floor =
          pos0 - static_cast<std::uint32_t>(kMaxPos - kBlock);
      for (int layer_i = 0; layer_i < 3; ++layer_i) {
        if (host_vary.hist_start[layer_i] < floor) {
          host_vary.hist_start[layer_i] = floor;
        }
      }
    }
    host_vary.ring = RingCacheEnabled() ? 1U : 0U;
    const std::size_t slot = static_cast<std::size_t>(pos0 - 1U) % tags.size();
    host_vary.ctx = anchor + slot * kHidden;
    HIP_CHECK(hipMemcpyAsync(d_vary, &host_vary, sizeof(host_vary),
                             hipMemcpyHostToDevice, stream));
    EmbedMaskKernel<<<1, 256, 0, stream>>>(
        static_cast<const InkQ8Block*>(token_embd), token_norm, mask, hidden,
        d_vary, head_eps);
    SUPERROC_CHECK_LAUNCH("EmbedMaskKernel");

    static const char* kLinkQkvName[3] = {"layer0_qkv", "layer1_qkv",
                                          "layer2_qkv"};
    static const char* kLinkOName[3] = {"layer0_o", "layer1_o", "layer2_o"};
    static const char* kLinkGuName[3] = {"layer0_gateup", "layer1_gateup",
                                         "layer2_gateup"};
    static const char* kLinkDName[3] = {"layer0_down", "layer1_down",
                                        "layer2_down"};
    for (int layer_i = 0; layer_i < 3; ++layer_i) {
      Layer& layer = layers[layer_i];
      Rms(normed, hidden, layer.attn_norm, kBlock, kHidden, rms_eps);
      GemmQ8(layer.qkv, normed, packed_qkv, kBlock, kQkv, kHidden,
             kLinkQkvName[layer_i], true);
      PostQkvKernel<<<kBlock * (kHeads + kKvHeads), 32, 0, stream>>>(
          packed_qkv, query, key, value, layer.attn_q_norm, layer.attn_k_norm,
          inv_freq, d_vary, rms_eps, layer_i, nullptr);
      SUPERROC_CHECK_LAUNCH("PostQkvKernel");

      if (OldDraftKernels()) {
        AttnKernel<<<kBlock * kHeads, 32, 0, stream>>>(
            query, key, value, layer.cache_k, layer.cache_v, attn, d_vary,
            layer_i, window, layer.local, scale);
        SUPERROC_CHECK_LAUNCH("AttnKernel");
      } else {
        AttnOnlineKernel<<<kBlock * kHeads, 256, 0, stream>>>(
            query, key, value, layer.cache_k, layer.cache_v, attn, d_vary,
            layer_i, window, layer.local, scale);
        SUPERROC_CHECK_LAUNCH("AttnOnlineKernel");
      }
      GemmQ8(layer.attn_output, attn, proj, kBlock, kHidden, kQ,
             kLinkOName[layer_i], true);
      LaunchAdd(hidden, proj, kBlock * kHidden);
      Rms(normed, hidden, layer.ffn_norm, kBlock, kHidden, rms_eps);
      GemmQ8(layer.gate_up, normed, packed_ffn, kBlock, 2 * kFf, kHidden,
             kLinkGuName[layer_i], true);
      {
        int blocks = 0;
        int threads = 0;
        LaunchGrid(kBlock * kFf, &blocks, &threads);
        SwiGluPackedKernel<<<blocks, threads, 0, stream>>>(packed_ffn, gate);
        SUPERROC_CHECK_LAUNCH("SwiGluPackedKernel");
      }
      GemmQ8(layer.ffn_down, gate, proj, kBlock, kHidden, kFf,
             kLinkDName[layer_i], true);
      LaunchAdd(hidden, proj, kBlock * kHidden);
    }

    Rms(normed, hidden, output_norm, kBlock, kHidden, rms_eps);
    GemmQ8(HeadWeight(), normed + kHidden, raw_h, kBlock - 1,
           static_cast<int>(HeadVocab()), kHidden, "head", false);
    HIP_CHECK(hipMemsetAsync(state, 0, sizeof(float) * kRank, stream));
    SeedPrevKernel<<<1, 1, 0, stream>>>(d_vary, d_prev);
    SUPERROC_CHECK_LAUNCH("SeedPrevKernel");
  }

  void EnsureSampleBuffers() {
    // The last one made: a request that found no memory for it must not leave
    // the others to be taken for all of them.
    if (sample_ids != nullptr) {
      return;
    }
    sample_partial_scores =
        AllocF(static_cast<std::size_t>(kSampleBlocks) * kSampleMaxK);
    sample_scores = AllocF(static_cast<std::size_t>(7) * kSampleMaxK);
    sample_probs = AllocF(static_cast<std::size_t>(7) * kSampleMaxK);
    void* pids = nullptr;
    HIP_CHECK(hipMalloc(
        &pids, sizeof(std::uint32_t) *
                   static_cast<std::size_t>(kSampleBlocks) * kSampleMaxK));
    Keep(pids);
    sample_partial_ids = static_cast<std::uint32_t*>(pids);
    void* ptok = nullptr;
    HIP_CHECK(hipMalloc(&ptok, sizeof(std::uint32_t) * 7));
    Keep(ptok);
    sample_tokens = static_cast<std::uint32_t*>(ptok);
    void* pout = nullptr;
    HIP_CHECK(hipMalloc(
        &pout,
        sizeof(std::uint32_t) * static_cast<std::size_t>(7) * kSampleMaxK));
    Keep(pout);
    sample_ids = static_cast<std::uint32_t*>(pout);
  }

  void DraftLinkCompute(std::uint32_t link) {
    // Shortlist: this link's row covers the shortlisted rows only.
    const std::uint32_t hv = HeadVocab();
    superroc::hip::LaunchEmbeddingLookup(markov, core::GgmlType::kBF16, d_prev,
                                         prev_embd, kRank, stream);
    const float* row = normed + static_cast<std::size_t>(link + 1U) * kHidden;
    {
      int blocks = 0;
      int threads = 0;
      LaunchGrid(kJoint, &blocks, &threads);
      PackJointKernel<<<blocks, threads, 0, stream>>>(
          joint_row, state, prev_embd, row, d_vary, nullptr);
      SUPERROC_CHECK_LAUNCH("PackJointKernel");
    }
    if (exact) {
      GemmBf16(joint, joint_row, y, 1, kY, kJoint);
      LaunchBias(y, joint_bias, kY);
    } else {
      // 768 warps, one per output row. The chassis small-batch GEMM
      // covers this M with 24 blocks and measured 65 GB/s.
      JointGemvKernel<<<kY / 8, 256, 0, stream>>>(
          static_cast<const std::uint16_t*>(joint), joint_row, joint_bias, y,
          nullptr);
      SUPERROC_CHECK_LAUNCH("JointGemvKernel");
    }
    HeadStateKernel<<<1, kRank, 0, stream>>>(y, state, prev_embd, nullptr);
    SUPERROC_CHECK_LAUNCH("HeadStateKernel");
    if (fold) {
      int blocks = 0;
      int threads = 0;
      LaunchGrid(static_cast<int>(hv >> 1), &blocks, &threads);
      if (basis_kind == 2) {
        BasisSoftcapF16Kernel<<<blocks, threads, 0, stream>>>(
            raw_h + static_cast<std::size_t>(link) * hv, basis_bf,
            bias_logit, prev_embd,
            logits + static_cast<std::size_t>(link) * hv,
            static_cast<int>(hv), softcap, nullptr);
        SUPERROC_CHECK_LAUNCH("BasisSoftcapF16Kernel");
      } else if (use_bf16_basis) {
        BasisSoftcapBf16Kernel<<<blocks, threads, 0, stream>>>(
            raw_h + static_cast<std::size_t>(link) * hv, basis_bf,
            bias_logit, prev_embd,
            logits + static_cast<std::size_t>(link) * hv,
            static_cast<int>(hv), softcap, nullptr);
        SUPERROC_CHECK_LAUNCH("BasisSoftcapBf16Kernel");
      } else {
        BasisSoftcapKernel<<<blocks, threads, 0, stream>>>(
            raw_h + static_cast<std::size_t>(link) * hv, basis, bias_logit,
            prev_embd, logits + static_cast<std::size_t>(link) * hv,
            static_cast<int>(hv), softcap, nullptr);
        SUPERROC_CHECK_LAUNCH("BasisSoftcapKernel");
      }
    } else {
      GemmBf16(hidden_out, prev_embd, corr, 1, kHidden, kRank);
      LaunchBias(corr, hidden_out_bias, kHidden);
      GemmQ8(HeadWeight(), corr, raw_c, 1, static_cast<int>(hv), kHidden);
      int blocks = 0;
      int threads = 0;
      LaunchGrid(static_cast<int>(hv), &blocks, &threads);
      AddSoftcapKernel<<<blocks, threads, 0, stream>>>(
          raw_h + static_cast<std::size_t>(link) * hv, raw_c,
          logits + static_cast<std::size_t>(link) * hv,
          static_cast<int>(hv), softcap, nullptr);
      SUPERROC_CHECK_LAUNCH("AddSoftcapKernel");
    }
  }

  void DraftLinkStep(std::uint32_t link, float* row_host_out) {
    DraftLinkCompute(link);
    HIP_CHECK(hipStreamSynchronize(stream));
    const std::uint32_t hv = HeadVocab();
    HIP_CHECK(hipMemcpy(row_host_out,
                        logits + static_cast<std::size_t>(link) * hv,
                        sizeof(float) * hv, hipMemcpyDeviceToHost));
  }

  void DraftSampledDevice(std::uint32_t pos, std::uint32_t id_prev,
                          std::uint32_t count, float temperature,
                          const float* uniforms_host, std::uint32_t top_k,
                          std::uint32_t* tokens_out, std::uint32_t* ids_out,
                          float* probs_out) {
    if (tokens_out == nullptr || ids_out == nullptr || probs_out == nullptr ||
        uniforms_host == nullptr) {
      throw std::runtime_error("sampled device output is null");
    }
    if (count < 1 || count >= static_cast<std::uint32_t>(kBlock)) {
      throw std::runtime_error("sampled device count is outside the block");
    }
    if (top_k < 1 || top_k > static_cast<std::uint32_t>(kSampleMaxK)) {
      throw std::runtime_error("sampled device width is outside 1..64");
    }
    if (!std::isfinite(temperature) || temperature <= 0.0F) {
      throw std::runtime_error("sampled device temperature is not positive");
    }
    if (pos == 0 || pos != n_pos) {
      throw std::runtime_error("draft position is not the next token after inject");
    }
    if (id_prev >= markov_rows) {
      throw std::runtime_error("anchor token id is outside the padded vocab");
    }
    const std::size_t slot = static_cast<std::size_t>(pos - 1U) % tags.size();
    if (tags[slot] != pos - 1U) {
      throw std::runtime_error("anchor feature for pos-1 is not in the ring");
    }
    const bool kept_stamp = stamp_events;
    stamp_events = false;
    try {
      EnsureSampleBuffers();
      DraftLinkBegin(pos, id_prev);
      // Shortlist: the draw runs on the shortlist-width row; the finalize
      // maps the reported ids back to real token ids on the device.
      const std::uint32_t hv = HeadVocab();
      const std::uint32_t n_part =
          static_cast<std::uint32_t>(kSampleBlocks) * top_k;
      for (std::uint32_t link = 0; link < count; ++link) {
        DraftLinkCompute(link);
        SamplePartialKernel<<<kSampleBlocks, kSampleThreads, 0, stream>>>(
            logits + static_cast<std::size_t>(link) * hv,
            static_cast<int>(hv), sample_partial_scores,
            sample_partial_ids, top_k);
        SUPERROC_CHECK_LAUNCH("SamplePartialKernel");
        SampleFinalizeKernel<<<1, 1, 0, stream>>>(
            sample_partial_scores, sample_partial_ids, n_part,
            sample_scores + static_cast<std::size_t>(link) * top_k,
            sample_ids + static_cast<std::size_t>(link) * top_k,
            temperature, uniforms_host[link], top_k,
            sample_tokens + link, d_prev,
            sample_probs + static_cast<std::size_t>(link) * top_k, ShortMap());
        SUPERROC_CHECK_LAUNCH("SampleFinalizeKernel");
      }
      HIP_CHECK(hipStreamSynchronize(stream));
      HIP_CHECK(hipMemcpy(tokens_out, sample_tokens,
                          sizeof(std::uint32_t) * count,
                          hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(ids_out, sample_ids,
                          sizeof(std::uint32_t) *
                              static_cast<std::size_t>(count) * top_k,
                          hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(probs_out, sample_probs,
                          sizeof(float) * static_cast<std::size_t>(count) *
                              top_k,
                          hipMemcpyDeviceToHost));
    } catch (...) {
      stamp_events = kept_stamp;
      link_prepared_ = false;
      throw;
    }
    stamp_events = kept_stamp;
    link_prepared_ = false;
  }

  void DraftLink(std::uint32_t pos, std::uint32_t id_prev, std::uint32_t link,
                 float* row_host_out) {
    if (row_host_out == nullptr) {
      throw std::runtime_error("draft link row output is null");
    }
    if (link >= static_cast<std::uint32_t>(kBlock) - 1U) {
      throw std::runtime_error("draft link is past the block");
    }
    if (pos == 0 || pos != n_pos) {
      throw std::runtime_error("draft position is not the next token after inject");
    }
    if (id_prev >= markov_rows) {
      throw std::runtime_error("anchor token id is outside the padded vocab");
    }
    const std::size_t slot = static_cast<std::size_t>(pos - 1U) % tags.size();
    if (tags[slot] != pos - 1U) {
      throw std::runtime_error("anchor feature for pos-1 is not in the ring");
    }
    // The per-link calls leave the group counters alone.
    const bool kept_stamp = stamp_events;
    stamp_events = false;
    try {
      if (link == 0) {
        DraftLinkBegin(pos, id_prev);
        link_prepared_ = true;
        link_pos_ = pos;
        link_next_ = 1;
      } else {
        if (!link_prepared_ || pos != link_pos_ || link != link_next_) {
          throw std::runtime_error("draft link arrived without its prepared block");
        }
        HIP_CHECK(hipMemcpy(d_prev, &id_prev, sizeof(std::uint32_t),
                            hipMemcpyHostToDevice));
        ++link_next_;
      }
      DraftLinkStep(link, row_host_out);
    } catch (...) {
      stamp_events = kept_stamp;
      throw;
    }
    stamp_events = kept_stamp;
    for (std::uint32_t v = 0; v < vocab; ++v) {
      if (!std::isfinite(row_host_out[v])) {
        throw std::runtime_error("draft logit is not finite");
      }
    }
  }

  void Draft(std::uint32_t pos0, std::uint32_t id_last, std::uint32_t n_new,
             std::uint32_t* ids, InkDsparkBlockStats* stats, float* host_logits,
             double* gpu_seconds, float* pmax_host_or_null = nullptr,
             float pmin_floor = 0.0F) {
    link_prepared_ = false;
    stop_on_ = pmin_floor > 0.0F;
    stop_floor_ = pmin_floor;
    if (stop_on_ && d_stop == nullptr) {
      void* flag = nullptr;
      HIP_CHECK(hipMalloc(&flag, sizeof(int)));
      Keep(flag);
      d_stop = static_cast<int*>(flag);
    }
    if (stop_on_) {
      HIP_CHECK(hipMemsetAsync(d_stop, 0, sizeof(int), stream));
    }
    if (ids == nullptr) {
      throw std::runtime_error("draft id output is null");
    }
    if (n_new < 1 || n_new >= kBlock) {
      throw std::runtime_error("draft length must be 1..7");
    }
    if (pos0 == 0 || pos0 != n_pos) {
      throw std::runtime_error("draft position is not the next token after inject");
    }
    if (id_last >= markov_rows) {
      throw std::runtime_error("anchor token id is outside the padded vocab");
    }
    const std::size_t slot = static_cast<std::size_t>(pos0 - 1U) % tags.size();
    if (tags[slot] != pos0 - 1U) {
      throw std::runtime_error("anchor feature for pos0-1 is not in the ring");
    }

    // Shortlist forces the serial tail: the fused kernel's argmax reports
    // full-vocabulary ids, while shortlist rows need the short-to-real map.
    const bool fused =
        fuse && fold && !exact && fused_grid > 0 && !shortlist;
    if (basis_kind >= 3 && !fused) {
      throw std::runtime_error("q8 basis stores need the fused head");
    }
    if (!announced) {
      const char* basis_label = "fp32";
      if (basis_kind == 1) {
        basis_label = "bf16";
      } else if (basis_kind == 2) {
        basis_label = "f16";
      } else if (basis_kind == 3) {
        basis_label = "q8";
      } else if (basis_kind == 4) {
        basis_label = "q8row";
      }
      const char* gemm_label = "fp32";
      if (gemm_mode == 1) {
        gemm_label = "wmma";
      } else if (gemm_mode == 2) {
        gemm_label = "wrap";
      } else if (gemm_mode == 3) {
        gemm_label = "ffn";
      } else if (gemm_mode == 4) {
        gemm_label = "tile";
      } else if (gemm_mode == 5) {
        gemm_label = "tileffn";
      }
      std::printf(
          "INKDSP fused=%d attn_grid=%d attn_block=32 inject=1 embed=1\n",
          fused ? 1 : 0, kBlock * kHeads);
      std::printf(
          "INKDSP basis=%s gemm=%s attn_grid=%d attn_block=32 fused_grid=%d basis_bytes=%llu\n",
          basis_label, gemm_label, kBlock * kHeads, fused_grid,
          static_cast<unsigned long long>(BasisBytes()));
      std::printf("INKDSP graph=%d qkv_m=%d gateup_m=%d joint=warp\n",
                  (want_graph && !fused && !exact && n_new + 1U == kBlock) ? 1 : 0,
                  kQkv, 2 * kFf);
      std::fflush(stdout);
      announced = true;
    }
    host_vary.token = id_last;
    host_vary.pos0 = pos0;
    host_vary.hist_end = pos0;
    for (int layer_i = 0; layer_i < 3; ++layer_i) {
      const std::uint32_t hist_end = pos0;
      host_vary.hist_start[layer_i] =
          layers[layer_i].local && hist_end + 1U > window ? hist_end + 1U - window
                                                         : 0U;
    }
    // Ring: keep only the last kMaxPos - kBlock committed positions so every
    // history row read is still resident. At or below the capacity nothing is
    // overwritten, so short sessions keep today's history exactly.
    if (RingCacheEnabled() &&
        pos0 > static_cast<std::uint32_t>(kMaxPos)) {
      const std::uint32_t floor =
          pos0 - static_cast<std::uint32_t>(kMaxPos - kBlock);
      for (int layer_i = 0; layer_i < 3; ++layer_i) {
        if (host_vary.hist_start[layer_i] < floor) {
          host_vary.hist_start[layer_i] = floor;
        }
      }
    }
    host_vary.ring = RingCacheEnabled() ? 1U : 0U;
    host_vary.ctx = anchor + slot * kHidden;
    HIP_CHECK(hipMemcpyAsync(d_vary, &host_vary, sizeof(host_vary),
                             hipMemcpyHostToDevice, stream));
    const bool use_graph =
        want_graph && !fused && !exact && n_new + 1U == static_cast<unsigned>(kBlock);
    bool launched = false;
    // The prof/gev event rows below describe only a direct EnqueueBlock of
    // THIS call. A graph replay records none, and nprof/gmark still hold a
    // previous direct block's counts (possibly for a smaller n_new, whose
    // high prof events were never recorded).
    bool direct_timed = false;
    if (use_graph && graph_exec == nullptr && !graph_fallback) {
      HIP_CHECK(hipStreamSynchronize(stream));
      const hipError_t begin =
          hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
      if (begin != hipSuccess) {
        graph_fallback = true;
        std::printf("INKDSP graph_begin=%s\n", hipGetErrorString(begin));
        std::fflush(stdout);
        (void)hipGetLastError();
      } else {
        bool captured_ok = false;
        stamp_events = false;
        try {
          EnqueueBlock(n_new, fused, stats != nullptr);
          captured_ok = true;
        } catch (const std::exception& ex) {
          hipGraph_t junk = nullptr;
          (void)hipStreamEndCapture(stream, &junk);
          if (junk != nullptr) {
            (void)hipGraphDestroy(junk);
          }
          graph_fallback = true;
          std::printf("INKDSP graph_throw=%s\n", ex.what());
          std::fflush(stdout);
          (void)hipGetLastError();
          stamp_events = true;
          EnqueueBlock(n_new, fused, stats != nullptr);
          launched = true;
          direct_timed = true;
        }
        stamp_events = true;
        if (captured_ok) {
          hipGraph_t captured = nullptr;
          const hipError_t end = hipStreamEndCapture(stream, &captured);
          hipGraphExec_t exec = nullptr;
          hipError_t inst = hipSuccess;
          if (end == hipSuccess) {
            inst = hipGraphInstantiateWithFlags(&exec, captured, 0);
          }
          if (end != hipSuccess || inst != hipSuccess) {
            if (captured != nullptr) {
              (void)hipGraphDestroy(captured);
            }
            graph_fallback = true;
            std::printf("INKDSP graph_end=%s inst=%s\n",
                        hipGetErrorString(end), hipGetErrorString(inst));
            std::fflush(stdout);
            (void)hipGetLastError();
            EnqueueBlock(n_new, fused, stats != nullptr);
            launched = true;
            direct_timed = true;
          } else {
            graph = captured;
            graph_exec = exec;
            LaunchGraph();
            launched = true;
          }
        }
      }
    }
    if (!launched && use_graph && graph_exec != nullptr && !graph_fallback) {
      LaunchGraph();
      launched = true;
    }
    if (!launched) {
      EnqueueBlock(n_new, fused, stats != nullptr);
      direct_timed = stamp_events;
    }
    // one workgroup per block row over the finished logits. Same
    // stream as the block; the stream sync below covers this kernel too, so
    // the floats copy back at the same sync point as the ids. When the env
    // is unset or empty this launch is skipped exactly (no behaviour change).
    // Shortlist: d_ids holds short indexes here, and the PmaxKernel reads
    // the shortlist-width rows with them; the host copy below maps to real
    // ids afterwards.
    if (pmax_host_or_null != nullptr) {
      PmaxKernel<<<n_new, 256, 0, stream>>>(
          logits, d_ids, d_pmax, static_cast<int>(n_new),
          static_cast<int>(HeadVocab()));
      SUPERROC_CHECK_LAUNCH("PmaxKernel");
      HIP_CHECK(hipStreamSynchronize(stream));
    }
    // Device drafter round: the ids copy below already waits for the stream; this sync and
    // the group timer only served CopyTimes (which reports 0 block ms here).
    float ms = 0.0F;
    const bool rows2_timed = !Rows2DrafterRound();
    if (rows2_timed) {
      HIP_CHECK(hipEventSynchronize(ev1));
    }
    HIP_CHECK(hipGetLastError());
    if (rows2_timed) {
      HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
    }
    // A captured block records no hipEvents. Group rows stay on the direct path.
    if (rows2_timed && direct_timed && nprof > 0) {
      for (int i = 0; i + 1 < gmark; i += 2) {
        float gap = 0.0F;
        HIP_CHECK(hipEventElapsedTime(&gap, gev[i], gev[i + 1]));
        GemmAcc& row = gemm_acc[gemm_ids[i / 2]];
        row.ms += static_cast<double>(gap);
        row.calls += 1;
      }
      sum_embed += Gap(0, 1);
      for (int layer_i = 0; layer_i < 3; ++layer_i) {
        const int base = 1 + layer_i * 4;
        sum_proj[layer_i] += Gap(base, base + 1);
        sum_attn[layer_i] += Gap(base + 1, base + 2);
        sum_oproj[layer_i] += Gap(base + 2, base + 3);
        sum_ffn[layer_i] += Gap(base + 3, base + 4);
      }
      sum_norm += Gap(13, 14);
      sum_head += Gap(14, 15);
      for (std::uint32_t link = 0; link < n_new; ++link) {
        const int base = 15 + static_cast<int>(link) * 3;
        sum_markov += Gap(base, base + 1);
        sum_corr += Gap(base + 1, base + 2);
        sum_top += Gap(base + 2, base + 3);
      }
    }
    if (rows2_timed) {
      sum_block += static_cast<double>(ms);
      ++n_timed;
    }
    if (gpu_seconds != nullptr) {
      *gpu_seconds = static_cast<double>(ms) / 1000.0;
    }
    HIP_CHECK(hipMemcpy(ids, d_ids, sizeof(std::uint32_t) * n_new,
                        hipMemcpyDeviceToHost));
    // Shortlist: map the short indexes the kernels reported back to real
    // token ids before the backend or a test reads them.
    if (shortlist) {
      for (std::uint32_t link = 0; link < n_new; ++link) {
        ids[link] = short_host_[ids[link]];
      }
    }
    if (pmax_host_or_null != nullptr) {
      HIP_CHECK(hipMemcpy(pmax_host_or_null, d_pmax,
                          sizeof(float) * n_new, hipMemcpyDeviceToHost));
    }
    if (host_logits != nullptr) {
      // Shortlist: rows are shortlist-width; callers size their buffer for
      // at least n_new * HeadVocab floats.
      HIP_CHECK(hipMemcpy(host_logits, logits,
                          sizeof(float) * static_cast<std::size_t>(n_new) *
                              HeadVocab(),
                          hipMemcpyDeviceToHost));
    }
    float q0 = 0.0F;
    float h1 = 0.0F;
    float win0 = 0.0F;
    if (stats != nullptr) {
      HIP_CHECK(hipMemcpy(&q0, d_q0, sizeof(float), hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(&h1, d_h1, sizeof(float), hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(&win0, d_win, sizeof(float), hipMemcpyDeviceToHost));
      stats->q0_sum = q0;
      stats->hidden_row1_sum = h1;
      stats->first_logit = win0;
      stats->first_id = ids[0];
    }
    for (std::uint32_t link = 0; link < n_new; ++link) {
      if (ids[link] >= vocab) {
        throw std::runtime_error("draft logit is not finite");
      }
    }
    if (stats != nullptr && !std::isfinite(stats->first_logit)) {
      throw std::runtime_error("draft logit is not finite");
    }
  }

  void CopyTimes(InkDsparkGpuTimes* out) const {
    if (out == nullptr) {
      return;
    }
    const double inv =
        n_timed == 0 ? 0.0 : 1.0 / static_cast<double>(n_timed);
    const double inv_i =
        n_inject == 0 ? 0.0 : 1.0 / static_cast<double>(n_inject);
    out->embed_mask_ms = sum_embed * inv;
    for (int i = 0; i < 3; ++i) {
      out->proj_ms[i] = sum_proj[i] * inv;
      out->attn_ms[i] = sum_attn[i] * inv;
      out->oproj_ms[i] = sum_oproj[i] * inv;
      out->ffn_ms[i] = sum_ffn[i] * inv;
    }
    out->out_norm_ms = sum_norm * inv;
    out->head_ms = sum_head * inv;
    out->markov_ms = sum_markov * inv;
    out->corr_ms = sum_corr * inv;
    out->top_ms = sum_top * inv;
    out->block_ms = sum_block * inv;
    out->tap_fusion_ms = sum_tap * inv_i;
    out->blocks = n_timed;
    out->injects = n_inject;
  }

  [[nodiscard]] std::uint64_t BasisBytes() const {
    // Shortlist: the basis covers the shortlisted rows only.
    const std::uint64_t hv = HeadVocab();
    if (basis_kind == 1 || basis_kind == 2) {
      return static_cast<std::uint64_t>(kRank) * hv * 2ULL;
    }
    if (basis_kind == 3) {
      const int blocks = (static_cast<int>(hv) + 31) >> 5;
      return static_cast<std::uint64_t>(kRank) * static_cast<std::uint64_t>(blocks) *
             34ULL;
    }
    if (basis_kind == 4) {
      const int stride = (static_cast<int>(hv) + 15) & ~15;
      return static_cast<std::uint64_t>(kRank) * static_cast<std::uint64_t>(stride) +
             static_cast<std::uint64_t>(kRank) * sizeof(float);
    }
    return static_cast<std::uint64_t>(kRank) * hv * 4ULL;
  }

  void CopyGemmStats(InkDsparkGemmStat* rows, int* count) const {
    if (count == nullptr) {
      return;
    }
    const int n = n_gemm_acc;
    *count = n;
    if (rows == nullptr) {
      return;
    }
    const double inv = n_timed == 0 ? 0.0 : 1.0 / static_cast<double>(n_timed);
    for (int i = 0; i < n; ++i) {
      InkDsparkGemmStat& dst = rows[i];
      std::snprintf(dst.name, sizeof(dst.name), "%s", gemm_acc[i].name);
      dst.m = gemm_acc[i].m;
      dst.n = gemm_acc[i].n;
      dst.k = gemm_acc[i].k;
      dst.bytes = gemm_acc[i].bytes;
      dst.ms = gemm_acc[i].ms * inv;
      dst.gbps = dst.ms > 0.0 ? (dst.bytes / (dst.ms * 1.0e6)) : 0.0;
    }
  }
};

InkDsparkGpuSession::InkDsparkGpuSession(const InkDsparkWeights& draft,
                                         const InkDsparkTargetHead& head) {
  dev_.reset(new Device(draft, head));
}

InkDsparkGpuSession::~InkDsparkGpuSession() = default;

void InkDsparkGpuSession::Reset() {
  dev_->n_pos = 0;
  std::fill(dev_->tags.begin(), dev_->tags.end(),
            std::numeric_limits<std::uint32_t>::max());
  dev_->link_prepared_ = false;
}

bool InkDsparkGpuSession::SkipTo(std::uint32_t position,
                                 std::string* error_msg) {
  try {
    dev_->SkipTo(position);
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool InkDsparkGpuSession::RewindTo(std::uint32_t position,
                                   std::string* error_msg) {
  try {
    dev_->RewindTo(position);
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

std::uint32_t InkDsparkGpuSession::injected() const noexcept {
  return dev_->n_pos;
}

std::uint32_t InkDsparkGpuSession::max_positions() const noexcept {
  return static_cast<std::uint32_t>(kMaxPos);
}

bool InkDsparkGpuSession::exact_dot() const noexcept { return dev_->exact; }

void InkDsparkGpuSession::CopyTimes(InkDsparkGpuTimes* out) const {
  dev_->CopyTimes(out);
}

bool InkDsparkGpuSession::folded_head() const noexcept { return dev_->fold; }

bool InkDsparkGpuSession::basis_bf16() const noexcept {
  return dev_->use_bf16_basis;
}

const char* InkDsparkGpuSession::basis_name() const noexcept {
  switch (dev_->basis_kind) {
    case 1:
      return "bf16";
    case 2:
      return "f16";
    case 3:
      return "q8";
    case 4:
      return "q8row";
    default:
      return "fp32";
  }
}

std::uint64_t InkDsparkGpuSession::basis_bytes() const noexcept {
  return dev_->BasisBytes();
}

const char* InkDsparkGpuSession::gemm_name() const noexcept {
  if (dev_->gemm_mode == 1) {
    return "wmma";
  }
  if (dev_->gemm_mode == 2) {
    return "wrap";
  }
  if (dev_->gemm_mode == 3) {
    return "ffn";
  }
  if (dev_->gemm_mode == 4) {
    return "tile";
  }
  if (dev_->gemm_mode == 5) {
    return "tileffn";
  }
  return "fp32";
}

void InkDsparkGpuSession::CopyGemmStats(InkDsparkGemmStat* rows, int* count) const {
  dev_->CopyGemmStats(rows, count);
}

bool InkDsparkGpuSession::fused_head() const noexcept {
  return dev_->fuse && dev_->fold && !dev_->exact && dev_->fused_grid > 0;
}

double InkDsparkGpuSession::basis_seconds() const noexcept {
  return dev_->basis_seconds;
}

bool InkDsparkGpuSession::Inject(std::uint32_t position, const float* taps,
                                 float* anchor_sum, std::string* error_msg) {
  try {
    dev_->Inject(position, taps, anchor_sum);
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool InkDsparkGpuSession::InjectRows(std::uint32_t first, std::uint32_t n,
                                     const float* host_rows,
                                     std::string* error_msg) {
  try {
    dev_->InjectRows(first, n, host_rows);
    return true;
  } catch (const std::exception& ex) {
    // A batch that fails mid-call may already have stored some chunks while
    // neither the tag ring nor n_pos advanced. Drop every position so no
    // caller can draft over the partial cache; the next prime rebuilds it.
    Reset();
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool InkDsparkGpuSession::InjectDeviceRows(std::uint32_t first, std::uint32_t n,
                                            const float* dev_rows,
                                            std::string* error_msg) {
  try {
    dev_->InjectDeviceRows(first, n, dev_rows);
    return true;
  } catch (const std::exception& ex) {
    // Same partial-failure contract as InjectRows: drop every position.
    Reset();
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

hipStream_t InkDsparkGpuSession::DraftStream() const noexcept {
  return dev_->stream;
}

bool InkDsparkGpuSession::CopyKvCacheForTest(std::uint32_t layer,
                                             std::vector<float>* k_host,
                                             std::vector<float>* v_host,
                                             std::string* error_msg) const {
  if (layer >= 3U || k_host == nullptr || v_host == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "cache copy needs layer 0..2 and both outputs";
    }
    return false;
  }
  try {
    const std::size_t n = static_cast<std::size_t>(kMaxPos) * kKvDim;
    k_host->resize(n);
    v_host->resize(n);
    HIP_CHECK(hipMemcpy(k_host->data(), dev_->layers[layer].cache_k,
                        n * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(v_host->data(), dev_->layers[layer].cache_v,
                        n * sizeof(float), hipMemcpyDeviceToHost));
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool DsparkArgmaxPmaxForTest(const float* logits_host, int n_rows, int vocab,
                              float floor, std::uint32_t* ids_host_out,
                              float* pmax_host_out, int* stop_host_out,
                              std::string* error_msg) {
  try {
    if (logits_host == nullptr || ids_host_out == nullptr ||
        pmax_host_out == nullptr || stop_host_out == nullptr) {
      throw std::runtime_error("dspark argmax pmax test buffers are null");
    }
    if (n_rows < 1 || n_rows > kBlock || vocab < 1) {
      throw std::runtime_error("dspark argmax pmax test shape is invalid");
    }
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    float* d_logits = nullptr;
    Scored* d_part = nullptr;
    std::uint32_t* d_id = nullptr;
    std::uint32_t* d_prev = nullptr;
    float* d_win = nullptr;
    float* d_pmax = nullptr;
    int* d_stop = nullptr;
    HIP_CHECK(hipMalloc(&d_logits,
                        sizeof(float) * static_cast<std::size_t>(n_rows) *
                            static_cast<std::size_t>(vocab)));
    HIP_CHECK(hipMalloc(&d_part, sizeof(Scored) * kArgmaxBlocks * n_rows));
    HIP_CHECK(hipMalloc(&d_id, sizeof(std::uint32_t)));
    HIP_CHECK(hipMalloc(&d_prev, sizeof(std::uint32_t)));
    HIP_CHECK(hipMalloc(&d_win, sizeof(float)));
    HIP_CHECK(hipMalloc(&d_pmax, sizeof(float)));
    HIP_CHECK(hipMalloc(&d_stop, sizeof(int)));
    HIP_CHECK(hipMemcpy(d_logits, logits_host,
                        sizeof(float) * static_cast<std::size_t>(n_rows) *
                            static_cast<std::size_t>(vocab),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_stop, 0, sizeof(int)));
    for (int r = 0; r < n_rows; ++r) {
      const float* row =
          d_logits + static_cast<std::size_t>(r) * vocab;
      Scored* part = d_part + static_cast<std::size_t>(r) * kArgmaxBlocks;
      ArgmaxPartialKernel<<<kArgmaxBlocks, kArgmaxThreads, 0, stream>>>(
          row, vocab, part, nullptr);
      SUPERROC_CHECK_LAUNCH("ArgmaxPartialKernel");
      ArgmaxFinalKernel<<<1, kArgmaxThreads, 0, stream>>>(
          part, kArgmaxBlocks, d_id, d_prev, d_win, nullptr, d_pmax, d_stop,
          floor);
      SUPERROC_CHECK_LAUNCH("ArgmaxFinalKernel");
      HIP_CHECK(hipMemcpy(ids_host_out + r, d_id, sizeof(std::uint32_t),
                          hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(pmax_host_out + r, d_pmax, sizeof(float),
                          hipMemcpyDeviceToHost));
    }
    HIP_CHECK(hipMemcpy(stop_host_out, d_stop, sizeof(int),
                        hipMemcpyDeviceToHost));
    (void)hipFree(d_logits);
    (void)hipFree(d_part);
    (void)hipFree(d_id);
    (void)hipFree(d_prev);
    (void)hipFree(d_win);
    (void)hipFree(d_pmax);
    (void)hipFree(d_stop);
    HIP_CHECK(hipStreamDestroy(stream));
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool DsparkPmaxForTest(const float* logits_host, const std::uint32_t* ids_host,
                        float* pmax_host_out, int n_rows, int vocab,
                        std::string* error_msg) {
  try {
    if (logits_host == nullptr || ids_host == nullptr ||
        pmax_host_out == nullptr) {
      throw std::runtime_error("dspark pmax test buffers are null");
    }
    if (n_rows < 1 || n_rows > kBlock || vocab < 1) {
      throw std::runtime_error("dspark pmax test shape is invalid");
    }
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    float* d_logits = nullptr;
    std::uint32_t* d_ids = nullptr;
    float* d_pmax = nullptr;
    HIP_CHECK(hipMalloc(&d_logits,
                        sizeof(float) * static_cast<std::size_t>(n_rows) *
                            static_cast<std::size_t>(vocab)));
    HIP_CHECK(hipMalloc(&d_ids, sizeof(std::uint32_t) * n_rows));
    HIP_CHECK(hipMalloc(&d_pmax, sizeof(float) * n_rows));
    HIP_CHECK(hipMemcpy(d_logits, logits_host,
                        sizeof(float) * static_cast<std::size_t>(n_rows) *
                            static_cast<std::size_t>(vocab),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ids, ids_host, sizeof(std::uint32_t) * n_rows,
                        hipMemcpyHostToDevice));
    PmaxKernel<<<n_rows, 256, 0, stream>>>(d_logits, d_ids, d_pmax, n_rows,
                                           vocab);
    SUPERROC_CHECK_LAUNCH("PmaxKernel");
    HIP_CHECK(hipMemcpy(pmax_host_out, d_pmax, sizeof(float) * n_rows,
                        hipMemcpyDeviceToHost));
    (void)hipFree(d_logits);
    (void)hipFree(d_ids);
    (void)hipFree(d_pmax);
    HIP_CHECK(hipStreamDestroy(stream));
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool InkDsparkGpuSession::DraftBlock(std::uint32_t pos0, std::uint32_t id_last,
                                     std::uint32_t n_new, std::uint32_t* ids,
                                     InkDsparkBlockStats* stats, float* logits,
                                     double* gpu_seconds, std::string* error_msg,
                                     float* pmax_host_or_null,
                                     float pmin_floor) {
  try {
    dev_->Draft(pos0, id_last, n_new, ids, stats, logits, gpu_seconds,
                pmax_host_or_null, pmin_floor);
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool InkDsparkGpuSession::DraftLink(std::uint32_t pos, std::uint32_t id_prev,
                                    std::uint32_t link, float* logits_out,
                                    std::string* error_msg) {
  try {
    dev_->DraftLink(pos, id_prev, link, logits_out);
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

bool InkDsparkGpuSession::shortlist() const noexcept {
  return dev_->shortlist;
}

std::uint32_t InkDsparkGpuSession::logit_row_width() const noexcept {
  return dev_->HeadVocab();
}

const std::uint32_t* InkDsparkGpuSession::shortlist_host() const noexcept {
  return dev_->shortlist ? dev_->short_host_.data() : nullptr;
}

bool InkDsparkGpuSession::DraftSampledDevice(
    std::uint32_t pos, std::uint32_t id_prev, std::uint32_t count,
    float temperature, const float* uniforms_host, std::uint32_t top_k,
    std::uint32_t* tokens_out, std::uint32_t* ids_out, float* probs_out,
    std::string* error_msg) {
  try {
    dev_->DraftSampledDevice(pos, id_prev, count, temperature, uniforms_host,
                             top_k, tokens_out, ids_out, probs_out);
    return true;
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return false;
  }
}

}  // namespace superroc::models

#endif  // defined(ENGINE_ENABLE_HIP)
