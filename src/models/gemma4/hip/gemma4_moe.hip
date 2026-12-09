// gemma4_moe.hip — implementations of gemma4_moe.hpp.
//
// Router (3.2): one 32-lane wave per row picks the n_used largest logits in
// rank order (bigger logit first, equal logits -> lower expert id, NaN read
// as -inf). exp is monotone, so this is the order of the softmax
// probabilities. The weights are computed in double from the picked logits:
// e_r = exp(l_r - l_0), w_r = e_r / sum_r e_r * scale[id_r], rounded once to
// f32. The full softmax denominator cancels in p_r / sum p_sel, and the
// clamp max(sum p_sel, 6.103515625e-5) cannot act: the n_used largest of
// n_expert <= 256 probabilities sum to at least n_used / n_expert >= 1/256.
//
// Expert and dense feed-forward (3.3) call the GELU entries of the shared
// rocm_fp4 kernels (decode: superroc_fp4_gemv_q8, prompt pass:
// superroc_fp4_moe_prefill_situ).
//
// Allocation and ordering: the decode entries grow their scratch (the
// rocm_fp4 slot set of the stream, the dense id/weight constants) on first
// use, so the executor calls each once before it captures a decode graph.
// The prompt-pass entries run their GEMMs on the null stream: they wait for
// the caller's stream on the host, and the caller's stream waits for them
// through an event (the contract of the shared expert prompt pass).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_wmma.hpp"
#include "src/models/gemma4/hip/gemma4_moe.hpp"

namespace superroc::models::gemma4::gpu {
namespace {

constexpr std::uint32_t kRouteLanes = 32;
constexpr std::uint32_t kRouteMaxExpert = 256;
constexpr std::uint32_t kRouteSlots = kRouteMaxExpert / kRouteLanes;
constexpr std::uint32_t kRouteMaxUsed = 8;
constexpr std::uint32_t kRouteThreads = 256;
constexpr std::uint32_t kRouteRowsPerBlock = kRouteThreads / kRouteLanes;

// Strict total order on (logit, expert id): bigger logit first, equal
// logits -> lower id. Every lane applies it to the same operands, so the
// butterfly leaves the same winner in every lane.
__device__ __forceinline__ bool RouteBetter(float va, int ea, float vb,
                                            int eb) {
  return va > vb || (va == vb && ea < eb);
}

// One wave per row: lane l holds experts l, l + 32, ...; n_used rounds of
// "lane-local best unpicked, then a 5-step xor butterfly". Lane r < n_used
// keeps the rank-r pick. The return is wave-uniform and there is no barrier.
__global__ void Gemma4RouteRowsKernel(const float* __restrict__ logits,
                                      const float* __restrict__ scale,
                                      int n_rows, int n_expert, int n_used,
                                      std::int32_t* __restrict__ ids,
                                      float* __restrict__ weights) {
  const int lane = static_cast<int>(threadIdx.x % kRouteLanes);
  const int row = static_cast<int>(blockIdx.x * kRouteRowsPerBlock +
                                   threadIdx.x / kRouteLanes);
  if (row >= n_rows) {
    return;
  }
  const float* lg = logits + static_cast<std::size_t>(row) *
                                 static_cast<std::size_t>(n_expert);
  const float neg_inf = -__builtin_huge_valf();
  float v[kRouteSlots];
#pragma unroll
  for (int s = 0; s < static_cast<int>(kRouteSlots); ++s) {
    const int e = lane + s * static_cast<int>(kRouteLanes);
    const float x = e < n_expert ? lg[e] : neg_inf;
    v[s] = x == x ? x : neg_inf;  // NaN -> -inf
  }
  unsigned taken = 0U;
  float my_l = neg_inf;
  int my_id = 0;
  float top = neg_inf;
  for (int r = 0; r < n_used; ++r) {
    float bv = neg_inf;
    int be = static_cast<int>(kRouteMaxExpert);  // loses to every expert
#pragma unroll
    for (int s = 0; s < static_cast<int>(kRouteSlots); ++s) {
      const int e = lane + s * static_cast<int>(kRouteLanes);
      if (e < n_expert && ((taken >> s) & 1U) == 0U &&
          RouteBetter(v[s], e, bv, be)) {
        bv = v[s];
        be = e;
      }
    }
#pragma unroll
    for (int off = static_cast<int>(kRouteLanes) / 2; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, static_cast<int>(kRouteLanes));
      const int oe = __shfl_xor(be, off, static_cast<int>(kRouteLanes));
      if (RouteBetter(ov, oe, bv, be)) {
        bv = ov;
        be = oe;
      }
    }
    if ((be % static_cast<int>(kRouteLanes)) == lane) {
      taken |= 1U << (be / static_cast<int>(kRouteLanes));
    }
    if (r == 0) {
      top = bv;
    }
    if (lane == r) {
      my_l = bv;
      my_id = be;
    }
  }
  // e_r in double. An infinite top logit (+inf, or -inf when every logit
  // is -inf or NaN) gives the picks equal to it equal shares.
  double my_e = 0.0;
  if (lane < n_used) {
    if (__builtin_isinf(top)) {
      my_e = my_l == top ? 1.0 : 0.0;
    } else {
      my_e = exp(static_cast<double>(my_l) - static_cast<double>(top));
    }
  }
  // Every lane sums the picks in rank order (the CPU reference's order).
  double sum = 0.0;
  for (int r = 0; r < n_used; ++r) {
    sum += __shfl(my_e, r, static_cast<int>(kRouteLanes));
  }
  if (lane < n_used) {
    double w = my_e / sum;
    if (scale != nullptr) {
      w *= static_cast<double>(scale[my_id]);
    }
    const std::size_t o =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(n_used) +
        static_cast<std::size_t>(lane);
    ids[o] = my_id;
    weights[o] = static_cast<float>(w);
  }
}

}  // namespace

Gemma4Status Gemma4RouteRows(const float* logits, const float* expert_scale,
                             std::uint32_t n_rows, std::uint32_t n_expert,
                             std::uint32_t n_used, std::int32_t* ids,
                             float* weights, hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || weights == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0 || n_rows > (1U << 24) || n_expert == 0 ||
      n_expert > kRouteMaxExpert || n_used == 0 || n_used > kRouteMaxUsed ||
      n_used > n_expert) {
    return Gemma4Status::kBadArgument;
  }
  const std::uint32_t blocks =
      (n_rows + kRouteRowsPerBlock - 1) / kRouteRowsPerBlock;
  Gemma4RouteRowsKernel<<<blocks, kRouteThreads, 0, stream>>>(
      logits, expert_scale, static_cast<int>(n_rows),
      static_cast<int>(n_expert), static_cast<int>(n_used), ids, weights);
  return hipGetLastError() == hipSuccess ? Gemma4Status::kOk
                                         : Gemma4Status::kLaunchFailed;
}

namespace {

constexpr std::uint32_t kMaxPromptRows = 2048;
constexpr std::uint32_t kMaxDenseFf = 8192;
constexpr int kDenseTokTile = 64;   // the dense GEMM's tokens per block
constexpr int kActTileBytes = 576;  // one 16-token Q8_1 tile of 32 values
constexpr int kElemThreads = 256;

bool TypeOk(Gemma4WeightType type) {
  return type == Gemma4WeightType::kQ8_0 ||
         type == Gemma4WeightType::kQ4_0Rocmfp4 ||
         type == Gemma4WeightType::kQ4_0Rocmfp4Fast;
}

Gemma4Status FromFp4(int rc) {
  if (rc == SUPERROC_FP4_OK) {
    return Gemma4Status::kOk;
  }
  return rc == SUPERROC_FP4_ERR_ARG ? Gemma4Status::kBadArgument
                                    : Gemma4Status::kLaunchFailed;
}

// id 0 and weight 1.0f for the dense feed-forward as a one-expert FFN: the
// down kernel's acc = 0 + 1.0f * part is part exactly.
struct DenseRoute {
  std::mutex mu;
  int* id = nullptr;
  float* w = nullptr;
};

DenseRoute& Route1() {
  static DenseRoute r;
  return r;
}

Gemma4Status EnsureRoute1() {
  DenseRoute& r = Route1();
  const std::lock_guard<std::mutex> lock(r.mu);
  if (r.id != nullptr) {
    return Gemma4Status::kOk;
  }
  int* id = nullptr;
  float* w = nullptr;
  const int zero = 0;
  const float one = 1.0F;
  if (hipMalloc(reinterpret_cast<void**>(&id), sizeof(int)) != hipSuccess) {
    return Gemma4Status::kLaunchFailed;
  }
  if (hipMalloc(reinterpret_cast<void**>(&w), sizeof(float)) != hipSuccess ||
      hipMemcpy(id, &zero, sizeof(int), hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(w, &one, sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
    (void)hipFree(id);
    (void)hipFree(w);
    return Gemma4Status::kLaunchFailed;
  }
  r.w = w;
  r.id = id;
  return Gemma4Status::kOk;
}

// Dense prompt-pass scratch, grown to the largest call and kept for the life
// of the process. Q8_1 buffers hold whole 64-token blocks (the dense GEMM
// reads four 16-token tiles per block; columns past n_rows are never
// written to y).
struct DenseScratch {
  std::mutex mu;
  hipEvent_t order = nullptr;
  void* q8x = nullptr;
  std::size_t q8x_bytes = 0;
  void* q8h = nullptr;
  std::size_t q8h_bytes = 0;
  float* gate = nullptr;
  float* up = nullptr;
  float* h = nullptr;
  std::size_t act_floats = 0;
};

DenseScratch& Dense() {
  static DenseScratch d;
  return d;
}

std::size_t Q8Bytes(std::uint32_t rows, std::uint32_t k) {
  const std::size_t blocks =
      (static_cast<std::size_t>(rows) + kDenseTokTile - 1) / kDenseTokTile;
  return blocks * (kDenseTokTile / 16) * (static_cast<std::size_t>(k) / 32) *
         kActTileBytes;
}

bool Grow(void** p, std::size_t* have, std::size_t want) {
  if (*have >= want) {
    return true;
  }
  (void)hipFree(*p);
  *p = nullptr;
  *have = 0;
  if (hipMalloc(p, want) != hipSuccess) {
    *p = nullptr;
    return false;
  }
  if (hipMemset(*p, 0, want) != hipSuccess) {
    return false;
  }
  *have = want;
  return true;
}

bool EnsureDense(DenseScratch& d, std::uint32_t rows, std::uint32_t k,
                 std::uint32_t n_ff) {
  if (d.order == nullptr) {
    if (hipEventCreateWithFlags(&d.order, hipEventDisableTiming) !=
        hipSuccess) {
      d.order = nullptr;
      return false;
    }
  } else if (hipEventSynchronize(d.order) != hipSuccess) {
    // The previous call's null-stream work still reads these buffers.
    return false;
  }
  if (!Grow(&d.q8x, &d.q8x_bytes, Q8Bytes(rows, k)) ||
      !Grow(&d.q8h, &d.q8h_bytes, Q8Bytes(rows, n_ff))) {
    return false;
  }
  const std::size_t want = static_cast<std::size_t>(rows) * n_ff;
  if (d.act_floats < want) {
    (void)hipFree(d.gate);
    (void)hipFree(d.up);
    (void)hipFree(d.h);
    d.gate = nullptr;
    d.up = nullptr;
    d.h = nullptr;
    d.act_floats = 0;
    if (hipMalloc(reinterpret_cast<void**>(&d.gate), want * sizeof(float)) !=
            hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d.up), want * sizeof(float)) !=
            hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&d.h), want * sizeof(float)) !=
            hipSuccess) {
      return false;
    }
    d.act_floats = want;
  }
  return true;
}

// h = gelu_tanh(gate) * up elementwise, the formula and order of the shared
// kernels' GELU element.
__global__ void Gemma4GeluSplitKernel(const float* __restrict__ gate,
                                      const float* __restrict__ up,
                                      float* __restrict__ h, std::size_t n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    const float c = 0.79788456080286535587989211986876F;
    const float a = 0.044715F;
    const float t = tanhf(c * g * (1.0F + a * g * g));
    h[i] = 0.5F * g * (1.0F + t) * up[i];
  }
}

// GEMMA4_DENSE_PATH=gemv selects gate GEMV + up GEMV (one shared activation
// slot) + GELU + down GEMV. Unset, or any other value, keeps the split
// expert entry.
bool DensePathGemv() {
  const char* e = std::getenv("GEMMA4_DENSE_PATH");
  return e != nullptr && e[0] == 'g' && e[1] == 'e' && e[2] == 'm' &&
         e[3] == 'v' && e[4] == '\0';
}

// One-row gate, up and GELU scratch for the plain GEMV path. Grown on first
// use and kept for the life of the process.
struct GemvFfScratch {
  std::mutex mu;
  float* gate = nullptr;
  float* up = nullptr;
  float* h = nullptr;
  std::uint32_t cap = 0;
};

GemvFfScratch& GemvFf() {
  static GemvFfScratch s;
  return s;
}

bool EnsureGemvFf(GemvFfScratch& s, std::uint32_t n_ff, hipStream_t stream) {
  if (s.cap >= n_ff && s.gate != nullptr && s.up != nullptr && s.h != nullptr) {
    return true;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return false;
  }
  (void)hipFree(s.gate);
  (void)hipFree(s.up);
  (void)hipFree(s.h);
  s.gate = nullptr;
  s.up = nullptr;
  s.h = nullptr;
  s.cap = 0;
  const std::size_t bytes = static_cast<std::size_t>(n_ff) * sizeof(float);
  if (hipMalloc(reinterpret_cast<void**>(&s.gate), bytes) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&s.up), bytes) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&s.h), bytes) != hipSuccess) {
    return false;
  }
  s.cap = n_ff;
  return true;
}

// Plain FP4 GEMV feed-forward of one row. The caller has already checked
// the arguments. Types 100 and 101 only.
Gemma4Status DenseGeluGemv(Gemma4WeightType type, const void* gate,
                           const void* up, const void* down, const float* x,
                           std::uint32_t k, std::uint32_t n_ff, float* y,
                           hipStream_t stream) {
  GemvFfScratch& s = GemvFf();
  const std::lock_guard<std::mutex> lock(s.mu);
  if (!EnsureGemvFf(s, n_ff, stream)) {
    return Gemma4Status::kLaunchFailed;
  }
  const int qt = static_cast<int>(type);
  const int ki = static_cast<int>(k);
  const int fi = static_cast<int>(n_ff);
  if (superroc_fp4_act_prepare(x, ki, SUPERROC_FP4_Q8_SLOT_FFN_X, stream) !=
      SUPERROC_FP4_OK) {
    return Gemma4Status::kLaunchFailed;
  }
  if (superroc_fp4_gemv_fp4_q8(qt, gate, SUPERROC_FP4_Q8_SLOT_FFN_X, s.gate, ki,
                               fi, stream) != SUPERROC_FP4_OK ||
      superroc_fp4_gemv_fp4_q8(qt, up, SUPERROC_FP4_Q8_SLOT_FFN_X, s.up, ki, fi,
                               stream) != SUPERROC_FP4_OK) {
    return Gemma4Status::kLaunchFailed;
  }
  const std::size_t n = n_ff;
  const std::size_t blocks = (n + kElemThreads - 1) / kElemThreads;
  Gemma4GeluSplitKernel<<<static_cast<unsigned>(blocks), kElemThreads, 0,
                          stream>>>(s.gate, s.up, s.h, n);
  if (hipGetLastError() != hipSuccess) {
    return Gemma4Status::kLaunchFailed;
  }
  if (superroc_fp4_act_prepare(s.h, fi, SUPERROC_FP4_Q8_SLOT_FFN_H, stream) !=
          SUPERROC_FP4_OK ||
      superroc_fp4_gemv_fp4_q8(qt, down, SUPERROC_FP4_Q8_SLOT_FFN_H, y, fi, ki,
                               stream) != SUPERROC_FP4_OK) {
    return Gemma4Status::kLaunchFailed;
  }
  return Gemma4Status::kOk;
}

}  // namespace

Gemma4Status Gemma4ExpertGeluDecode(Gemma4WeightType type, const void* gate_up,
                                    const void* down, const float* x,
                                    const std::int32_t* ids,
                                    const float* weights, std::uint32_t n_used,
                                    std::uint32_t n_expert, std::uint32_t k,
                                    std::uint32_t n_ff, float* y,
                                    hipStream_t stream) {
  if (!TypeOk(type) || gate_up == nullptr || down == nullptr || x == nullptr ||
      ids == nullptr || weights == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_used == 0 || n_used > kRouteMaxUsed || n_expert == 0 ||
      n_expert > kRouteMaxExpert || n_used > n_expert || k == 0 || k > 16384 ||
      (k % 32) != 0 || n_ff == 0 || n_ff > kMaxDenseFf || (n_ff % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  return FromFp4(superroc_fp4_expert_ffn_dev_gelu(
      static_cast<int>(type), gate_up, down, x, ids, weights,
      static_cast<int>(n_used), static_cast<int>(n_expert), static_cast<int>(k),
      static_cast<int>(n_ff), y, stream));
}

Gemma4Status Gemma4ExpertGeluPrefill(
    Gemma4WeightType type, const void* gate_up, const void* down,
    const float* x, const std::int32_t* ids, const float* weights,
    std::uint32_t n_rows, std::uint32_t n_used, std::uint32_t n_expert,
    std::uint32_t k, std::uint32_t n_ff, float* y, hipStream_t stream) {
  if (!TypeOk(type) || gate_up == nullptr || down == nullptr || x == nullptr ||
      ids == nullptr || weights == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0 || n_rows > kMaxPromptRows || n_used == 0 ||
      n_used > kRouteMaxUsed || n_expert == 0 || n_expert > kRouteMaxExpert ||
      n_used > n_expert || k == 0 || k > 16384 || (k % 32) != 0 || n_ff == 0 ||
      n_ff > kMaxDenseFf || (n_ff % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  return FromFp4(superroc_fp4_moe_prefill_gelu(
      static_cast<int>(type), gate_up, down, x, ids, weights,
      static_cast<int>(n_rows), static_cast<int>(n_used),
      static_cast<int>(n_expert), static_cast<int>(k), static_cast<int>(n_ff),
      y, stream));
}

Gemma4Status Gemma4DenseGeluDecode(Gemma4WeightType type, const void* gate,
                                   const void* up, const void* down,
                                   const float* x, std::uint32_t k,
                                   std::uint32_t n_ff, float* y,
                                   hipStream_t stream) {
  if (!TypeOk(type) || gate == nullptr || up == nullptr || down == nullptr ||
      x == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (k == 0 || k > 16384 || (k % 32) != 0 || n_ff == 0 || n_ff > kMaxDenseFf ||
      (n_ff % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  if (DensePathGemv() && (type == Gemma4WeightType::kQ4_0Rocmfp4 ||
                          type == Gemma4WeightType::kQ4_0Rocmfp4Fast)) {
    return DenseGeluGemv(type, gate, up, down, x, k, n_ff, y, stream);
  }
  const Gemma4Status st = EnsureRoute1();
  if (st != Gemma4Status::kOk) {
    return st;
  }
  return FromFp4(superroc_fp4_expert_ffn_dev_gelu_split(
      static_cast<int>(type), gate, up, down, x, Route1().id, Route1().w, 1, 1,
      static_cast<int>(k), static_cast<int>(n_ff), y, stream));
}

Gemma4Status Gemma4DenseGeluPrefill(Gemma4WeightType type, const void* gate,
                                    const void* up, const void* down,
                                    const float* x, std::uint32_t n_rows,
                                    std::uint32_t k, std::uint32_t n_ff,
                                    float* y, hipStream_t stream) {
  if (!TypeOk(type) || gate == nullptr || up == nullptr || down == nullptr ||
      x == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0 || n_rows > kMaxPromptRows || k == 0 || k > 16384 ||
      (k % 32) != 0 || n_ff == 0 || n_ff > kMaxDenseFf || (n_ff % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  DenseScratch& d = Dense();
  const std::lock_guard<std::mutex> lock(d.mu);
  if (!EnsureDense(d, n_rows, k, n_ff)) {
    return Gemma4Status::kLaunchFailed;
  }
  // The rocm_fp4 quantiser and dense GEMM launch on the null stream: drain
  // the caller's stream first, and make it wait for the null stream after.
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return Gemma4Status::kLaunchFailed;
  }
  const int t = static_cast<int>(type);
  const int m = static_cast<int>(n_rows);
  const int ki = static_cast<int>(k);
  const int fi = static_cast<int>(n_ff);
  const std::size_t n = static_cast<std::size_t>(n_rows) * n_ff;
  int rc = superroc_fp4_wmma_quant(x, nullptr, nullptr, d.q8x, m, ki);
  if (rc == SUPERROC_FP4_OK) {
    rc = superroc_fp4_wmma_gemm_dense(t, gate, d.q8x, d.gate, ki, fi, m);
  }
  if (rc == SUPERROC_FP4_OK) {
    rc = superroc_fp4_wmma_gemm_dense(t, up, d.q8x, d.up, ki, fi, m);
  }
  if (rc == SUPERROC_FP4_OK) {
    const std::size_t blocks = (n + kElemThreads - 1) / kElemThreads;
    Gemma4GeluSplitKernel<<<static_cast<unsigned>(blocks), kElemThreads>>>(
        d.gate, d.up, d.h, n);
    rc = hipGetLastError() == hipSuccess ? SUPERROC_FP4_OK
                                         : SUPERROC_FP4_ERR_HIP;
  }
  if (rc == SUPERROC_FP4_OK) {
    rc = superroc_fp4_wmma_quant(d.h, nullptr, nullptr, d.q8h, m, fi);
  }
  if (rc == SUPERROC_FP4_OK) {
    rc = superroc_fp4_wmma_gemm_dense(t, down, d.q8h, y, fi, ki, m);
  }
  // Also after a failed stage: the caller's stream must not run ahead of
  // stages that were already queued.
  if (hipEventRecord(d.order, nullptr) != hipSuccess ||
      hipStreamWaitEvent(stream, d.order, 0) != hipSuccess) {
    return Gemma4Status::kLaunchFailed;
  }
  return FromFp4(rc);
}

}  // namespace superroc::models::gemma4::gpu
