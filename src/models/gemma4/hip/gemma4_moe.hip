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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_wmma.hpp"
#include "src/models/gemma4/hip/gemma4_moe.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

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

// The F32 body of FastGEMVBlockKernel (src/models/qwen/hip/kernels/gemv.hip)
// for one (weight row, input row) pair of the verify pass: the same
// per-thread strided float4 loop, the same warp shuffle tree and shared
// block reduction, the same store. blockIdx.y picks the input row, so one
// launch covers every row the per-row LaunchGEMV loop served.
__global__ void Gemma4RouterVerifyRowsKernel(const float* __restrict__ w,
                                             const float* __restrict__ x,
                                             std::uint32_t k,
                                             std::uint32_t m,
                                             float* __restrict__ y) {
  const std::size_t row = blockIdx.x;
  if (row >= m) {
    return;
  }
  const std::size_t r = blockIdx.y;
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t block_threads = blockDim.x;

  float dot = 0.0F;

  const float* w_row = w + (row * k);
  const float* x_row = x + (r * k);
  const std::size_t k_vec = k / 4;
  const auto* row_vec = reinterpret_cast<const float4*>(w_row);

  for (std::size_t vi = tid; vi < k_vec; vi += block_threads) {
    const float4 v = row_vec[vi];
    const std::size_t kk = vi * 4;
    const float4 xv = *reinterpret_cast<const float4*>(&x_row[kk]);
    dot += (v.x * xv.x) + (v.y * xv.y) + (v.z * xv.z) + (v.w * xv.w);
  }
  for (std::size_t kk = (k_vec * 4) + tid; kk < k; kk += block_threads) {
    dot += w_row[kk] * x_row[kk];
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    dot += __shfl_xor(dot, offset);
  }

  __shared__ float s_warp_sums[16];
  if (lane_id == 0) {
    s_warp_sums[warp_id] = dot;
  }
  __syncthreads();

  if (warp_id == 0) {
    const std::size_t num_warps = block_threads >> 5u;
    float block_sum = (lane_id < num_warps) ? s_warp_sums[lane_id] : 0.0F;
    for (int offset = static_cast<int>(num_warps / 2); offset > 0;
         offset >>= 1) {
      block_sum += __shfl_xor(block_sum, offset);
    }
    if (lane_id == 0) {
      const float r0 = 0.0F;
      y[(r * m) + row] = block_sum + r0;
    }
  }
}

}  // namespace

Gemma4Status Gemma4RouterVerifyRows(const float* w, const float* x,
                                    std::uint32_t k, std::uint32_t m,
                                    std::uint32_t n, float* y,
                                    hipStream_t stream) {
  if (w == nullptr || x == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (k == 0 || m == 0 || n == 0 || m > 2147483647U || n > 65535U) {
    return Gemma4Status::kBadArgument;
  }
  // The block size the qwen decode baseline route picks for this k
  // (gemm_route.hpp: kHipF32Baseline512 at k >= 16384, else 256).
  const std::uint32_t block_threads = k >= 16384U ? 512U : 256U;
  const dim3 grid(m, n);
  Gemma4RouterVerifyRowsKernel<<<grid, block_threads, 0, stream>>>(w, x, k, m,
                                                                   y);
  return hipGetLastError() == hipSuccess ? Gemma4Status::kOk
                                         : Gemma4Status::kLaunchFailed;
}

namespace {

constexpr std::uint32_t kMaxPromptRows = 16384;
constexpr std::uint32_t kMaxDenseFf = 65536;
constexpr int kDenseTokTile = 64;   // the dense GEMM's tokens per block
constexpr int kActTileBytes = 576;  // one 16-token Q8_1 tile of 32 values
constexpr int kElemThreads = 256;

bool TypeOk(Gemma4WeightType type) {
  return type == Gemma4WeightType::kQ8_0 ||
         type == Gemma4WeightType::kQ4_0Rocmfp4 ||
         type == Gemma4WeightType::kQ4_0Rocmfp4Fast;
}

// The routed experts take the 5.25-bit type (file type 141) as well; the
// dense feed-forwards of this file keep refusing it, the dense 5.25-bit path
// of the engine stands beside them.
bool TypeOkExpert(Gemma4WeightType type) {
  return TypeOk(type) || type == Gemma4WeightType::kQ5_0Rocmfp5;
}

// The union rows of one expert pass (defined below, with the union kernels).
Gemma4Status GeluVerifyImpl(Gemma4WeightType type, const void* gate,
                            const void* up, const void* down, const float* x,
                            const int* ids, const float* weights, int rows,
                            int n_used, int n_expert, int k, int n_ff,
                            int expert_rows, float* y, hipStream_t stream);

// The rows whose F16 products overflow: the union kernels of this file, at
// most 8 rows a launch. The caller has gathered the rows and the ids and
// weights that go with them.
int GvMarkedRows(int qtype, const void* gate_up, const void* down,
                 const float* x, const int* ids, const float* weights,
                 int rows, int n_used, int n_expert, int hidden, int n_ff,
                 float* y, hipStream_t stream) {
  const std::size_t rb_k = superroc_fp4_row_bytes(qtype, hidden);
  if (rb_k == 0) {
    return SUPERROC_FP4_ERR_ARG;
  }
  const auto* up = static_cast<const std::uint8_t*>(gate_up) +
                   static_cast<std::size_t>(n_ff) * rb_k;
  for (int at = 0; at < rows; at += 8) {
    const int chunk = (rows - at < 8) ? (rows - at) : 8;
    const Gemma4Status st = GeluVerifyImpl(
        static_cast<Gemma4WeightType>(qtype), gate_up, up, down,
        x + static_cast<std::size_t>(at) * static_cast<std::size_t>(hidden),
        ids + static_cast<std::size_t>(at) * static_cast<std::size_t>(n_used),
        weights +
            static_cast<std::size_t>(at) * static_cast<std::size_t>(n_used),
        chunk, n_used, n_expert, hidden, n_ff, 2 * n_ff,
        y + static_cast<std::size_t>(at) * static_cast<std::size_t>(hidden),
        stream);
    if (st != Gemma4Status::kOk) {
      return SUPERROC_FP4_ERR_HIP;
    }
  }
  return SUPERROC_FP4_OK;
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
template<typename Out = float>
__global__ void Gemma4GeluSplitKernel(const float* __restrict__ gate,
                                      const float* __restrict__ up,
                                      Out* __restrict__ h, std::size_t n) {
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
    h[i] = static_cast<Out>(0.5F * g * (1.0F + t) * up[i]);
  }
}

// The dense feed-forward runs as three matrix products and an activation, for
// one row and for the rows of a check alike, so a row has the same bits in
// both. GEMMA4_DENSE_PATH=expert brings the expert kernels back for all of
// them: they add in another order. The expert kernels also keep 8-bit weights.
bool DensePathGemv(Gemma4WeightType type) {
  if (type != Gemma4WeightType::kQ4_0Rocmfp4 &&
      type != Gemma4WeightType::kQ4_0Rocmfp4Fast) {
    return false;
  }
  const char* e = std::getenv("GEMMA4_DENSE_PATH");
  return e == nullptr || std::strcmp(e, "expert") != 0;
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

// The same feed-forward for several rows: each of the three matrices is read
// once for all of them, and a row gets the bits it gets alone.
Gemma4Status DenseGeluRows(int qtype, const void* gate, const void* up,
                           const void* down, const float* x, int rows, int k,
                           int n_ff, float* y, hipStream_t stream) {
  constexpr std::uint32_t kMostRows = 16;
  GemvFfScratch& s = GemvFf();
  const std::lock_guard<std::mutex> lock(s.mu);
  if (!EnsureGemvFf(s, kMostRows * static_cast<std::uint32_t>(n_ff), stream)) {
    return Gemma4Status::kLaunchFailed;
  }
  if (superroc_fp4_gemv_verify_m(qtype, gate, x, s.gate, k, n_ff, rows,
                                 stream) != SUPERROC_FP4_OK ||
      superroc_fp4_gemv_verify_m_xq(qtype, up, x, s.up, k, n_ff, rows,
                                    stream) != SUPERROC_FP4_OK) {
    return Gemma4Status::kBadArgument;
  }
  const std::size_t n =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_ff);
  Gemma4GeluSplitKernel<<<static_cast<unsigned>((n + kElemThreads - 1) /
                                                kElemThreads),
                          kElemThreads, 0, stream>>>(s.gate, s.up, s.h, n);
  if (hipGetLastError() != hipSuccess) {
    return Gemma4Status::kLaunchFailed;
  }
  return superroc_fp4_gemv_verify_m(qtype, down, s.h, y, n_ff, k, rows,
                                    stream) == SUPERROC_FP4_OK
             ? Gemma4Status::kOk
             : Gemma4Status::kBadArgument;
}

}  // namespace

Gemma4Status Gemma4ExpertGeluDecode(Gemma4WeightType type, const void* gate_up,
                                    const void* down, const float* x,
                                    const std::int32_t* ids,
                                    const float* weights, std::uint32_t n_used,
                                    std::uint32_t n_expert, std::uint32_t k,
                                    std::uint32_t n_ff, float* y,
                                    hipStream_t stream) {
  if (!TypeOkExpert(type) || gate_up == nullptr || down == nullptr ||
      x == nullptr || ids == nullptr || weights == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_used == 0 || n_used > kRouteMaxUsed || n_expert == 0 ||
      n_expert > kRouteMaxExpert || n_used > n_expert || k == 0 || k > 16384 ||
      (k % 32) != 0 || n_ff == 0 || n_ff > kMaxDenseFf || (n_ff % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  if (type == Gemma4WeightType::kQ5_0Rocmfp5) {
    // The 5.25-bit type has no single-row core kernel: the row runs as a
    // union of one row through the same kernels a pass of many rows uses,
    // so one row and many rows give the same bits.
    const std::size_t rb_k = superroc_fp4_row_bytes(
        static_cast<int>(type), static_cast<int>(k));
    if (rb_k == 0) {
      return Gemma4Status::kBadArgument;
    }
    const auto* up = static_cast<const std::uint8_t*>(gate_up) +
                     static_cast<std::size_t>(n_ff) * rb_k;
    return GeluVerifyImpl(
        type, gate_up, up, down, x, reinterpret_cast<const int*>(ids), weights,
        1, static_cast<int>(n_used), static_cast<int>(n_expert),
        static_cast<int>(k), static_cast<int>(n_ff),
        2 * static_cast<int>(n_ff), y, stream);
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
    std::uint32_t k, std::uint32_t n_ff, float* y, hipStream_t stream, bool f16,
    const __half* x_half) {
  if (!TypeOkExpert(type) || gate_up == nullptr || down == nullptr ||
      (x == nullptr && x_half == nullptr) || ids == nullptr ||
      weights == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0 || n_rows > kMaxPromptRows || n_used == 0 ||
      n_used > kRouteMaxUsed || n_expert == 0 || n_expert > kRouteMaxExpert ||
      n_used > n_expert || k == 0 || k > 16384 || (k % 32) != 0 || n_ff == 0 ||
      n_ff > kMaxDenseFf || (n_ff % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  if (type == Gemma4WeightType::kQ5_0Rocmfp5) {
    // The 5.25-bit type (file type 141): the F16 route with the GELU experts
    // takes it, and the rows that overflow there go to the union kernels of
    // this file. Without that route the union kernels take the whole pass,
    // at most 8 rows a launch.
    if (f16) {
      const int rc = LaunchGeluMoeRoutedF16(
          static_cast<int>(type), gate_up, down, x, ids, weights,
          static_cast<int>(n_rows), static_cast<int>(n_used),
          static_cast<int>(n_expert), static_cast<int>(k),
          static_cast<int>(n_ff), y, stream, x_half, &GvMarkedRows);
      if (rc != 1) {
        return FromFp4(rc);
      }
      // The route was not taken: the union path below needs float rows.
      if (x_half != nullptr) {
        return Gemma4Status::kBadArgument;
      }
    } else if (x_half != nullptr) {
      return Gemma4Status::kBadArgument;
    }
    if (x == nullptr) {
      return Gemma4Status::kBadArgument;
    }
    return FromFp4(GvMarkedRows(
        static_cast<int>(type), gate_up, down, x, reinterpret_cast<const int*>(ids),
        weights, static_cast<int>(n_rows), static_cast<int>(n_used),
        static_cast<int>(n_expert), static_cast<int>(k), static_cast<int>(n_ff),
        y, stream));
  }
  if (f16) {
    // 1 = a shape or a row count that route does not take, nothing launched.
    const int rc = LaunchGeluMoeRoutedF16(
        static_cast<int>(type), gate_up, down, x, ids, weights,
        static_cast<int>(n_rows), static_cast<int>(n_used),
        static_cast<int>(n_expert), static_cast<int>(k), static_cast<int>(n_ff),
        y, stream, x_half);
    if (rc != 1) {
      return FromFp4(rc);
    }
    if (x_half != nullptr) {
      return Gemma4Status::kBadArgument;
    }
  } else if (x_half != nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (x == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  // This route takes at most kFp4MoePrefillMaxTokens rows a call; a wide pass
  // goes through it in parts.
  constexpr auto kMost = static_cast<std::uint32_t>(kFp4MoePrefillMaxTokens);
  int rc = SUPERROC_FP4_OK;
  for (std::uint32_t at = 0; at < n_rows && rc == SUPERROC_FP4_OK;
       at += kMost) {
    const std::uint32_t rows =
        std::min(static_cast<std::uint32_t>(n_rows) - at, kMost);
    const std::size_t slot = static_cast<std::size_t>(at) * n_used;
    const std::size_t cell = static_cast<std::size_t>(at) * k;
    rc = superroc_fp4_moe_prefill_gelu(
        static_cast<int>(type), gate_up, down, x + cell, ids + slot,
        weights + slot, static_cast<int>(rows), static_cast<int>(n_used),
        static_cast<int>(n_expert), static_cast<int>(k), static_cast<int>(n_ff),
        y + cell, stream);
  }
  return FromFp4(rc);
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
  // A refused launch (no shared activation slot) leaves the row to the expert
  // kernels, which write y again.
  if (DensePathGemv(type) && DenseGeluGemv(type, gate, up, down, x, k, n_ff, y,
                                           stream) == Gemma4Status::kOk) {
    return Gemma4Status::kOk;
  }
  const Gemma4Status st = EnsureRoute1();
  if (st != Gemma4Status::kOk) {
    return st;
  }
  return FromFp4(superroc_fp4_expert_ffn_dev_gelu_split(
      static_cast<int>(type), gate, up, down, x, Route1().id, Route1().w, 1, 1,
      static_cast<int>(k), static_cast<int>(n_ff), y, stream));
}

bool Gemma4ReserveDensePrefill(Gemma4WeightType type, std::uint32_t n_rows,
                               std::uint32_t k, std::uint32_t n_ff) {
  if (!TypeOk(type)) {
    return true;
  }
  DenseScratch& d = Dense();
  const std::lock_guard<std::mutex> lock(d.mu);
  if (EnsureDense(d, n_rows, k, n_ff)) {
    return true;
  }
  (void)hipGetLastError();  // answered here, not an error of a launch
  return false;
}

Gemma4Status Gemma4DenseGeluPrefill(Gemma4WeightType type, const void* gate,
                                    const void* up, const void* down,
                                    const float* x, std::uint32_t n_rows,
                                    std::uint32_t k, std::uint32_t n_ff,
                                    float* y, hipStream_t stream,
                                    __half* f16, std::size_t f16_row,
                                    int kernel_mode,
                                    std::uint32_t down_order) {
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
    (void)hipGetLastError();  // answered here, not an error of a launch
    return Gemma4Status::kNoMemory;
  }
  // F16-activation route (SUPERROC_G4_F16_PROMPT=2): the input and the
  // GELU output are cast once each (both into f16, in stream order: the
  // gate/up GEMMs have consumed the input cast before the GELU output is
  // cast over it) and the three projections run as F16 dense GEMMs on the
  // caller's stream, so no q8_quant and no null-stream drains here; the
  // GELU itself moves to the caller's stream with the same kernel. A
  // declined shape or a failed cast falls back to the int8 path below,
  // whose first hipStreamSynchronize drains the casts already queued and
  // whose writes cover every buffer the F16 stages touched.
  if (f16 != nullptr && f16_row >= std::max<std::size_t>(k, n_ff)) {
    const bool fast = type == Gemma4WeightType::kQ4_0Rocmfp4Fast;
    // kernel_mode 1 (split) or 2 (split2, the non-plain instantiation whose
    // epilogue is the split q|gate store, not a dense output — dropped at
    // quality): the register-weight tile over the same F16 activations when
    // every dimension is a whole tile multiple; any other value, shape or
    // launch keeps today's Fp4DenseF16Gemm.
    const auto f16_gemm = [&](const void* w, float* out, std::uint32_t m,
                              std::uint32_t kk) {
      namespace qfn = ::superroc::models::qwen38_flash_next::rocm;
      if (type == Gemma4WeightType::kQ8_0) {
        return qfn::DenseF16Gemm(w, f16, out, n_rows, m, kk, stream);
      }
      const bool down_type = down_order != qfn::kTokGroupDefault && kk > m;
      if (kernel_mode != 0 && (n_rows % 128) == 0 && (m % 256) == 0 &&
          (kk % 256) == 0) {
        // The register tile takes the same GridTile order (its trailing
        // kernel argument) the dense kernel takes below: the explicit
        // down-type order when one is set, else 1 (the order every launch
        // used before the parameter existed).
        return qfn::Fp4DenseRegF16Gemm(w, f16, out, n_rows, m, kk, fast, stream,
                                       kernel_mode == 1,
                                       down_type ? down_order : 1u);
      }
      // down_order (SUPERROC_G4_DOWN_ORDER via the engine): the down-type
      // projection (k > m) takes an explicit GridTile order; every order
      // returns the same bits.
      return qfn::Fp4DenseF16Gemm(
          w, f16, out, n_rows, m, kk, fast, stream,
          down_type ? down_order : qfn::kTokGroupDefault);
    };
    bool ok = false;
    try {
      superroc::hip::LaunchFloatToFp16(x, f16,
                                       static_cast<std::size_t>(n_rows) * k,
                                       stream);
      ok = f16_gemm(gate, d.gate, n_ff, k) && f16_gemm(up, d.up, n_ff, k);
      if (ok) {
        const std::size_t n = static_cast<std::size_t>(n_rows) * n_ff;
        const std::size_t blocks = (n + kElemThreads - 1) / kElemThreads;
        Gemma4GeluSplitKernel<<<static_cast<unsigned>(blocks), kElemThreads, 0,
                                stream>>>(d.gate, d.up, d.h, n);
        ok = hipGetLastError() == hipSuccess;
        if (ok) {
          superroc::hip::LaunchFloatToFp16(
              d.h, f16, static_cast<std::size_t>(n_rows) * n_ff, stream);
          ok = f16_gemm(down, y, k, n_ff);
        }
      }
    } catch (const std::exception&) {
      ok = false;
    }
    if (ok) {
      // No stage above touches the null stream, so nothing waits behind
      // d.order and the next EnsureDense's event wait stays trivial.
      return Gemma4Status::kOk;
    }
  }
  // The rocm_fp4 quantiser and dense GEMM launch on the null stream: drain
  // the caller's stream first, and make it wait for the null stream after.
  // A caller on the null stream is in order with them already.
  if (stream != nullptr && hipStreamSynchronize(stream) != hipSuccess) {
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
  if (stream != nullptr &&
      (hipEventRecord(d.order, nullptr) != hipSuccess ||
       hipStreamWaitEvent(stream, d.order, 0) != hipSuccess)) {
    return Gemma4Status::kLaunchFailed;
  }
  return FromFp4(rc);
}

bool Gemma4HalfGemm(const void* w, const __half* x, __half* y, float* wide,
                    std::uint32_t n_rows, std::uint32_t m, std::uint32_t k,
                    bool fast, hipStream_t stream) {
  namespace qfn = ::superroc::models::qwen38_flash_next::rocm;
  if (qfn::Fp4DenseHalfGemm(w, x, y, n_rows, m, k, fast, stream)) {
    return true;
  }
  if (!qfn::Fp4DenseF16Gemm(w, x, wide, n_rows, m, k, fast, stream)) {
    return false;
  }
  superroc::hip::LaunchFloatToFp16(wide, y,
                                   static_cast<std::size_t>(n_rows) * m,
                                   stream);
  return true;
}

Gemma4Status Gemma4DenseGeluPrefillHalf(Gemma4WeightType type, const void* gate,
                                        const void* up, const void* down,
                                        const __half* x, std::uint32_t n_rows,
                                        std::uint32_t k, std::uint32_t n_ff,
                                        __half* h, __half* y, float* wide,
                                        hipStream_t stream) {
  if ((type != Gemma4WeightType::kQ4_0Rocmfp4 &&
       type != Gemma4WeightType::kQ4_0Rocmfp4Fast) ||
      gate == nullptr || up == nullptr || down == nullptr || x == nullptr ||
      h == nullptr || y == nullptr || wide == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows == 0 || n_rows > kMaxPromptRows || k == 0 || k > 16384 ||
      (k % 32) != 0 || n_ff == 0 || n_ff > kMaxDenseFf || (n_ff % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  DenseScratch& d = Dense();
  const std::lock_guard<std::mutex> lock(d.mu);
  if (!EnsureDense(d, n_rows, k, n_ff)) {
    (void)hipGetLastError();
    return Gemma4Status::kNoMemory;
  }
  namespace qfn = ::superroc::models::qwen38_flash_next::rocm;
  const bool fast = type == Gemma4WeightType::kQ4_0Rocmfp4Fast;
  bool ok = false;
  try {
    ok = qfn::Fp4DenseF16Gemm(gate, x, d.gate, n_rows, n_ff, k, fast, stream) &&
         qfn::Fp4DenseF16Gemm(up, x, d.up, n_rows, n_ff, k, fast, stream);
    if (ok) {
      const std::size_t n = static_cast<std::size_t>(n_rows) * n_ff;
      const std::size_t blocks = (n + kElemThreads - 1) / kElemThreads;
      Gemma4GeluSplitKernel<<<static_cast<unsigned>(blocks), kElemThreads, 0,
                              stream>>>(d.gate, d.up, h, n);
      ok = hipGetLastError() == hipSuccess;
      if (ok) {
        ok = Gemma4HalfGemm(down, h, y, wide, n_rows, k, n_ff, fast, stream);
      }
    }
  } catch (const std::exception&) {
    ok = false;
  }
  return ok ? Gemma4Status::kOk : Gemma4Status::kLaunchFailed;
}

namespace {

// Multi-row GELU verify (the union form). The per-block dot, codebook, warp
// sum and GELU element below are exact copies of the single-row GELU path
// in src/core/rocm_fp4 (ls1_fp4_codebook16, ls1_load_blk32, ls1_dot_blk32,
// ls1_dot_fp4_blk32_q8, ls1_warp_sum, superroc_fp4_gelu_tanh_elem and
// superroc_fp4_k_moe_gate_up_gelu_rows' walk): lane l adds blocks
// l, l + 32, ... into one accumulator, then the 16..1 shuffle tree. The
// union kernels keep that order per (row, slot); only the weight-block
// load is shared by the pairs of one distinct expert.

__device__ __forceinline__ int2 GvCodebook16(int q4) {
  const std::uint32_t values0 = SUPERROC_FP4_STEPS.code[0];
  const std::uint32_t values1 = SUPERROC_FP4_STEPS.code[1];
  const std::uint32_t values2 = SUPERROC_FP4_STEPS.code[2];
  const std::uint32_t values3 = SUPERROC_FP4_STEPS.code[3];
  const std::uint32_t q_even = static_cast<std::uint32_t>(q4);
  const std::uint32_t q_odd = static_cast<std::uint32_t>(q4) >> 4;
  const std::uint32_t v_even_low =
      __builtin_amdgcn_perm(values1, values0, q_even & 0x07070707u);
  const std::uint32_t v_odd_low =
      __builtin_amdgcn_perm(values1, values0, q_odd & 0x07070707u);
  const std::uint32_t v_even_high =
      __builtin_amdgcn_perm(values3, values2, q_even & 0x07070707u);
  const std::uint32_t v_odd_high =
      __builtin_amdgcn_perm(values3, values2, q_odd & 0x07070707u);
  const std::uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
  const std::uint32_t mask_odd = 0x03020100u | ((q_odd & 0x08080808u) >> 1);
  return make_int2(__builtin_amdgcn_perm(v_even_high, v_even_low, mask_even),
                   __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd));
}

__device__ __forceinline__ int GvLd32(const std::uint8_t* p) {
  return static_cast<int>(static_cast<std::uint32_t>(p[0]) |
                          (static_cast<std::uint32_t>(p[1]) << 8) |
                          (static_cast<std::uint32_t>(p[2]) << 16) |
                          (static_cast<std::uint32_t>(p[3]) << 24));
}

struct GvBlk32 {
  int vx[4], vy[4];
  float slo, shi;
};

__device__ __forceinline__ GvBlk32 GvLoadBlk32(int qtype,
                                               const std::uint8_t* blk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  GvBlk32 c;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int2 v = GvCodebook16(GvLd32(blk + 4 * l));
    c.vx[l] = v.x;
    c.vy[l] = v.y;
  }
  c.slo = superroc_fp4_ue4m3_half(blk[16]);
  c.shi = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
              ? superroc_fp4_ue4m3_half(blk[17])
              : c.slo;
  return c;
}

// The 5.25-bit block (file type 141): 32 weights in 21 bytes. The low four
// bits are in the low halves of the first 16 bytes, the fifth bits in the
// four bytes after them and one scale serves the whole block. The decode is
// the one of src/core/rocm_fp4/fp5_block.hpp, the same the NemoChonk gemv
// uses: the codes are 2u - 31 and the weight is the code times the scale.
__device__ __forceinline__ GvBlk32 GvLoadBlk32Five(const std::uint8_t* blk) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  GvBlk32 c;
  const std::uint32_t high = static_cast<std::uint32_t>(GvLd32(blk + 16));
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const std::uint32_t w = static_cast<std::uint32_t>(GvLd32(blk + 4 * l));
    c.vx[l] = static_cast<int>(superroc::core::Fp5Codes(
        superroc::core::Fp5Levels(w & 0x0F0F0F0FU, high >> (4 * l))));
    c.vy[l] = static_cast<int>(superroc::core::Fp5Codes(
        superroc::core::Fp5Levels(w >> 4, high >> (16 + 4 * l))));
  }
  const float s = superroc::core::Fp5ScaleOf(blk[20]);
  c.slo = s;
  c.shi = s;
  return c;
}

__device__ __forceinline__ float GvDotBlk32(const GvBlk32& c,
                                            const std::int8_t* xq32, float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int* q8 = reinterpret_cast<const int*>(xq32);
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    sumi0 = static_cast<int>(
        __builtin_amdgcn_sudot4(true, c.vx[l], true, q8[l + 0], sumi0, false));
    sumi1 = static_cast<int>(
        __builtin_amdgcn_sudot4(true, c.vy[l], true, q8[l + 4], sumi1, false));
  }
  return xd * (c.slo * static_cast<float>(sumi0) +
               c.shi * static_cast<float>(sumi1));
}

__device__ __forceinline__ float GvDotBlk32Q8(int qtype,
                                              const std::uint8_t* blk,
                                              const std::int8_t* xq32,
                                              float xd) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int* q8 = reinterpret_cast<const int*>(xq32);
  if (qtype == SUPERROC_FP4_Q8_0) {
    const float dw = superroc_fp4_fp16_to_fp32(superroc_fp4_ld16(blk));
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      sumi = static_cast<int>(__builtin_amdgcn_sudot4(
          true, GvLd32(blk + 2 + 4 * l), true, q8[l], sumi, false));
    }
    return xd * (dw * static_cast<float>(sumi));
  }
  int sumi0 = 0;
  int sumi1 = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const int2 v = GvCodebook16(GvLd32(blk + 4 * l));
    sumi0 = static_cast<int>(
        __builtin_amdgcn_sudot4(true, v.x, true, q8[l + 0], sumi0, false));
    sumi1 = static_cast<int>(
        __builtin_amdgcn_sudot4(true, v.y, true, q8[l + 4], sumi1, false));
  }
  const float slo = superroc_fp4_ue4m3_half(blk[16]);
  const float shi = (qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
                        ? superroc_fp4_ue4m3_half(blk[17])
                        : slo;
  return xd *
         (slo * static_cast<float>(sumi0) + shi * static_cast<float>(sumi1));
}

__device__ __forceinline__ float GvWarpSum(float s) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_down(s, off);
  }
  return s;
}

__device__ __forceinline__ float GvGeluElem(float g, float u) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float c = 0.79788456080286535587989211986876f;
  const float a = 0.044715f;
  const float t = tanhf(c * g * (1.0f + a * g * g));
  return 0.5f * g * (1.0f + t) * u;
}

constexpr int kGvChunk = 8;
constexpr int kGvPlanHead = 129;
constexpr int kGvPlanStride = 64;
constexpr int kGvPlanInts = 129 + 64 * 64;

// Gate/up over the union plan: wave (d, j) owns row j of distinct expert d
// and replays the single GELU kernel per pair, the pair loop inside the
// block walk so each weight block is loaded once per chunk of pairs.
// Five is the 5.25-bit type (file type 141); the false form is the code of
// today, byte for byte.
template <bool Five>
__global__ void GvGateUpGeluUnionKernel(int qtype, const std::uint8_t* gate,
                                        const std::uint8_t* up,
                                        std::size_t rb_k, const std::int8_t* xq,
                                        const float* xd, float* hs, int n_ff,
                                        int expert_rows, int n_used, int k,
                                        int npairs, const int* plan) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sub = static_cast<int>(threadIdx.x >> 5);
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  const int distinct = plan[0];
  const int maxwaves = npairs * n_ff;
  const int stride = static_cast<int>(gridDim.x) * nwarps;
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k >> 5;
  [[maybe_unused]] const bool fp4 =
      (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
       qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
  for (int w = static_cast<int>(blockIdx.x) * nwarps + sub; w < maxwaves;
       w += stride) {
    const int d = w / n_ff;
    const int j = w - d * n_ff;
    if (d >= distinct) {
      continue;
    }
    const int e = plan[1 + d];
    const int pairs = plan[65 + d];
    const std::size_t row =
        static_cast<std::size_t>(e) * static_cast<std::size_t>(expert_rows) +
        static_cast<std::size_t>(j);
    const std::uint8_t* gw = gate + row * rb_k;
    const std::uint8_t* uw = up + row * rb_k;
    for (int c0 = 0; c0 < pairs; c0 += kGvChunk) {
      const int count = (pairs - c0 < kGvChunk) ? (pairs - c0) : kGvChunk;
      int prow[kGvChunk];
      int pslot[kGvChunk];
      float g[kGvChunk];
      float u[kGvChunk];
      for (int i = 0; i < count; ++i) {
        const int f = plan[kGvPlanHead + d * kGvPlanStride + c0 + i];
        prow[i] = f / n_used;
        pslot[i] = f - prow[i] * n_used;
        g[i] = 0.f;
        u[i] = 0.f;
      }
      for (int qb = lane; qb < nblk; qb += 32) {
        const std::size_t off =
            static_cast<std::size_t>(qb) * static_cast<std::size_t>(tsz);
        if constexpr (Five) {
          const GvBlk32 cg = GvLoadBlk32Five(gw + off);
          const GvBlk32 cu = GvLoadBlk32Five(uw + off);
          for (int i = 0; i < count; ++i) {
            const std::int8_t* xqp = xq +
                                     static_cast<std::size_t>(prow[i]) *
                                         static_cast<std::size_t>(k) +
                                     static_cast<std::size_t>(qb) * 32;
            const float xdp = xd[static_cast<std::size_t>(prow[i]) *
                                     static_cast<std::size_t>(nblk) +
                                 static_cast<std::size_t>(qb)];
            g[i] += GvDotBlk32(cg, xqp, xdp);
            u[i] += GvDotBlk32(cu, xqp, xdp);
          }
        } else if (fp4) {
          const GvBlk32 cg = GvLoadBlk32(qtype, gw + off);
          const GvBlk32 cu = GvLoadBlk32(qtype, uw + off);
          for (int i = 0; i < count; ++i) {
            const std::int8_t* xqp = xq +
                                     static_cast<std::size_t>(prow[i]) *
                                         static_cast<std::size_t>(k) +
                                     static_cast<std::size_t>(qb) * 32;
            const float xdp = xd[static_cast<std::size_t>(prow[i]) *
                                     static_cast<std::size_t>(nblk) +
                                 static_cast<std::size_t>(qb)];
            g[i] += GvDotBlk32(cg, xqp, xdp);
            u[i] += GvDotBlk32(cu, xqp, xdp);
          }
        } else {
          for (int i = 0; i < count; ++i) {
            const std::int8_t* xqp = xq +
                                     static_cast<std::size_t>(prow[i]) *
                                         static_cast<std::size_t>(k) +
                                     static_cast<std::size_t>(qb) * 32;
            const float xdp = xd[static_cast<std::size_t>(prow[i]) *
                                     static_cast<std::size_t>(nblk) +
                                 static_cast<std::size_t>(qb)];
            g[i] += GvDotBlk32Q8(qtype, gw + off, xqp, xdp);
            u[i] += GvDotBlk32Q8(qtype, uw + off, xqp, xdp);
          }
        }
      }
      for (int i = 0; i < count; ++i) {
        const float gg = GvWarpSum(g[i]);
        const float uu = GvWarpSum(u[i]);
        if (lane == 0) {
          hs[(static_cast<std::size_t>(prow[i]) *
                  static_cast<std::size_t>(n_used) +
              static_cast<std::size_t>(pslot[i])) *
                 static_cast<std::size_t>(n_ff) +
             static_cast<std::size_t>(j)] = GvGeluElem(gg, uu);
        }
      }
    }
  }
}

// Gate/up over the union plan, one wave per (distinct expert, output row),
// every pair of the expert in one pass. pairs <= rows <= P, so the pair loop
// unrolls against the template bound and prow / pslot / g / u stay in
// registers; the chunked form above indexes them with a run-time i, which
// puts them in scratch. The block walk (qb = lane, lane + 32, ..., one
// accumulator per pair) and the 16..1 warp sum are the chunked form's, so
// every hs element is bit-identical.
template <int P, bool Five>
__global__ void GvGateUpGeluUnionRowsKernel(
    int qtype, const std::uint8_t* gate, const std::uint8_t* up,
    std::size_t rb_k, const std::int8_t* xq, const float* xd, float* hs,
    int n_ff, int expert_rows, int n_used, int k, int npairs,
    const int* plan) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sub = static_cast<int>(threadIdx.x >> 5);
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  const int distinct = plan[0];
  const int maxwaves = npairs * n_ff;
  const int stride = static_cast<int>(gridDim.x) * nwarps;
  const int tsz = superroc_fp4_type_size(qtype);
  const int nblk = k >> 5;
  [[maybe_unused]] const bool fp4 =
      (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
       qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
  for (int w = static_cast<int>(blockIdx.x) * nwarps + sub; w < maxwaves;
       w += stride) {
    const int d = w / n_ff;
    const int j = w - d * n_ff;
    if (d >= distinct) {
      continue;
    }
    const int e = plan[1 + d];
    const int pairs = plan[65 + d];
    const int count = pairs < P ? pairs : P;
    const std::size_t row =
        static_cast<std::size_t>(e) * static_cast<std::size_t>(expert_rows) +
        static_cast<std::size_t>(j);
    const std::uint8_t* gw = gate + row * rb_k;
    const std::uint8_t* uw = up + row * rb_k;
    int prow[P];
    int pslot[P];
    float g[P];
    float u[P];
#pragma unroll
    for (int i = 0; i < P; ++i) {
      prow[i] = 0;
      pslot[i] = 0;
      g[i] = 0.f;
      u[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < P; ++i) {
      if (i < count) {
        const int f = plan[kGvPlanHead + d * kGvPlanStride + i];
        prow[i] = f / n_used;
        pslot[i] = f - prow[i] * n_used;
      }
    }
    for (int qb = lane; qb < nblk; qb += 32) {
      const std::size_t off =
          static_cast<std::size_t>(qb) * static_cast<std::size_t>(tsz);
      if constexpr (Five) {
        const GvBlk32 cg = GvLoadBlk32Five(gw + off);
        const GvBlk32 cu = GvLoadBlk32Five(uw + off);
#pragma unroll
        for (int i = 0; i < P; ++i) {
          if (i < count) {
            const std::int8_t* xqp =
                xq + static_cast<std::size_t>(prow[i]) *
                         static_cast<std::size_t>(k) +
                static_cast<std::size_t>(qb) * 32;
            const float xdp = xd[static_cast<std::size_t>(prow[i]) *
                                     static_cast<std::size_t>(nblk) +
                                 static_cast<std::size_t>(qb)];
            g[i] += GvDotBlk32(cg, xqp, xdp);
            u[i] += GvDotBlk32(cu, xqp, xdp);
          }
        }
      } else if (fp4) {
        const GvBlk32 cg = GvLoadBlk32(qtype, gw + off);
        const GvBlk32 cu = GvLoadBlk32(qtype, uw + off);
#pragma unroll
        for (int i = 0; i < P; ++i) {
          if (i < count) {
            const std::int8_t* xqp =
                xq + static_cast<std::size_t>(prow[i]) *
                         static_cast<std::size_t>(k) +
                static_cast<std::size_t>(qb) * 32;
            const float xdp = xd[static_cast<std::size_t>(prow[i]) *
                                     static_cast<std::size_t>(nblk) +
                                 static_cast<std::size_t>(qb)];
            g[i] += GvDotBlk32(cg, xqp, xdp);
            u[i] += GvDotBlk32(cu, xqp, xdp);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < P; ++i) {
          if (i < count) {
            const std::int8_t* xqp =
                xq + static_cast<std::size_t>(prow[i]) *
                         static_cast<std::size_t>(k) +
                static_cast<std::size_t>(qb) * 32;
            const float xdp = xd[static_cast<std::size_t>(prow[i]) *
                                     static_cast<std::size_t>(nblk) +
                                 static_cast<std::size_t>(qb)];
            g[i] += GvDotBlk32Q8(qtype, gw + off, xqp, xdp);
            u[i] += GvDotBlk32Q8(qtype, uw + off, xqp, xdp);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < P; ++i) {
      if (i < count) {
        const float gg = GvWarpSum(g[i]);
        const float uu = GvWarpSum(u[i]);
        if (lane == 0) {
          hs[(static_cast<std::size_t>(prow[i]) *
                  static_cast<std::size_t>(n_used) +
              static_cast<std::size_t>(pslot[i])) *
                 static_cast<std::size_t>(n_ff) +
             static_cast<std::size_t>(j)] = GvGeluElem(gg, uu);
        }
      }
    }
  }
}

// Down over the plan: wave (d, c) loads down row c of distinct expert d
// once per chunk and writes the unweighted per-pair partials with the
// single down kernel's walk. No fp-contract pragma, like the down kernels.
// Five is the 5.25-bit type (file type 141); the false form is the code of
// today, byte for byte.
template <bool Five>
__global__ void GvDownUnionRowsKernel(int qtype, const std::uint8_t* down,
                                      std::size_t rb_ff, const std::int8_t* hq,
                                      const float* hd, float* partial, int n_ff,
                                      int k, int npairs, const int* plan) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sub = static_cast<int>(threadIdx.x >> 5);
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  const int distinct = plan[0];
  const int maxwaves = npairs * k;
  const int stride = static_cast<int>(gridDim.x) * nwarps;
  const int tsz = superroc_fp4_type_size(qtype);
  const int nb = n_ff >> 5;
  [[maybe_unused]] const bool fp4 =
      (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
       qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
  for (int w = static_cast<int>(blockIdx.x) * nwarps + sub; w < maxwaves;
       w += stride) {
    const int d = w / k;
    const int c = w - d * k;
    if (d >= distinct) {
      continue;
    }
    const int e = plan[1 + d];
    const int pairs = plan[65 + d];
    const std::uint8_t* drow =
        down + (static_cast<std::size_t>(e) * static_cast<std::size_t>(k) +
                static_cast<std::size_t>(c)) *
                   rb_ff;
    for (int c0 = 0; c0 < pairs; c0 += kGvChunk) {
      const int count = (pairs - c0 < kGvChunk) ? (pairs - c0) : kGvChunk;
      int pf[kGvChunk];
      float part[kGvChunk];
      for (int i = 0; i < count; ++i) {
        pf[i] = plan[kGvPlanHead + d * kGvPlanStride + c0 + i];
        part[i] = 0.f;
      }
      for (int qb = lane; qb < nb; qb += 32) {
        const std::size_t off =
            static_cast<std::size_t>(qb) * static_cast<std::size_t>(tsz);
        if constexpr (Five) {
          const GvBlk32 cb = GvLoadBlk32Five(drow + off);
          for (int i = 0; i < count; ++i) {
            const std::size_t hss = static_cast<std::size_t>(pf[i]);
            part[i] += GvDotBlk32(cb,
                                  hq + hss * static_cast<std::size_t>(n_ff) +
                                      static_cast<std::size_t>(qb) * 32,
                                  hd[hss * static_cast<std::size_t>(nb) +
                                     static_cast<std::size_t>(qb)]);
          }
        } else if (fp4) {
          const GvBlk32 cb = GvLoadBlk32(qtype, drow + off);
          for (int i = 0; i < count; ++i) {
            const std::size_t hss = static_cast<std::size_t>(pf[i]);
            part[i] += GvDotBlk32(cb,
                                  hq + hss * static_cast<std::size_t>(n_ff) +
                                      static_cast<std::size_t>(qb) * 32,
                                  hd[hss * static_cast<std::size_t>(nb) +
                                     static_cast<std::size_t>(qb)]);
          }
        } else {
          for (int i = 0; i < count; ++i) {
            const std::size_t hss = static_cast<std::size_t>(pf[i]);
            part[i] += GvDotBlk32Q8(qtype, drow + off,
                                    hq + hss * static_cast<std::size_t>(n_ff) +
                                        static_cast<std::size_t>(qb) * 32,
                                    hd[hss * static_cast<std::size_t>(nb) +
                                       static_cast<std::size_t>(qb)]);
          }
        }
      }
      for (int i = 0; i < count; ++i) {
        const float p = GvWarpSum(part[i]);
        if (lane == 0) {
          partial[static_cast<std::size_t>(pf[i]) *
                      static_cast<std::size_t>(k) +
                  static_cast<std::size_t>(c)] = p;
        }
      }
    }
  }
}

// Down over the plan, 704-thread form (the map704 bench arm, n_ff == 704
// only): one block owns 32 output rows of one distinct expert. Thread t
// owns block t / 22 of that slab (local row t / 22, block t % 22). The
// weight block loads once, dots with every pair, then the 22-lane warp sum
// runs (lanes 22..31 add +0). The old kernel's qb = lane walk holds exactly
// one block per lane too (22 blocks < 32 lanes), so the same summands reach
// the same shuffle tree in the same order: every row stays bit-identical.
// P is the chunk rows (pairs[d] <= rows: one row holds each expert at most
// once). No fp-contract pragma, like the down kernels.
template <int P, bool Five>
__global__ void GvDownUnion704Kernel(int qtype, const std::uint8_t* down,
                                     std::size_t rb_ff, const std::int8_t* hq,
                                     const float* hd, float* partial, int k,
                                     const int* plan) {
  __shared__ float part[P][32][22];
  const int d = static_cast<int>(blockIdx.y);
  if (d >= plan[0]) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int local = tid / 22;
  const int qb = tid - local * 22;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int c0 = static_cast<int>(blockIdx.x) * 32;
  const int col = c0 + local;
  const int e = plan[1 + d];
  const int pairs = plan[65 + d];
  const int count = pairs < P ? pairs : P;
  const int tsz = superroc_fp4_type_size(qtype);
  [[maybe_unused]] const bool fp4 =
      (qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ||
       qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
  int pf[P];
  for (int i = 0; i < count; ++i) {
    pf[i] = plan[kGvPlanHead + d * kGvPlanStride + i];
  }
  const std::size_t base = (static_cast<std::size_t>(e) *
                                static_cast<std::size_t>(k) +
                            static_cast<std::size_t>(col)) *
                           rb_ff;
  const std::size_t boff =
      static_cast<std::size_t>(qb) * static_cast<std::size_t>(tsz);
  if constexpr (Five) {
    const GvBlk32 cb = GvLoadBlk32Five(down + base + boff);
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const std::size_t hss = static_cast<std::size_t>(pf[i]);
      part[i][local][qb] = GvDotBlk32(
          cb, hq + hss * 704 + static_cast<std::size_t>(qb) * 32,
          hd[hss * 22 + static_cast<std::size_t>(qb)]);
    }
  } else if (fp4) {
    const GvBlk32 cb = GvLoadBlk32(qtype, down + base + boff);
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const std::size_t hss = static_cast<std::size_t>(pf[i]);
      part[i][local][qb] = GvDotBlk32(
          cb, hq + hss * 704 + static_cast<std::size_t>(qb) * 32,
          hd[hss * 22 + static_cast<std::size_t>(qb)]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const std::size_t hss = static_cast<std::size_t>(pf[i]);
      part[i][local][qb] = GvDotBlk32Q8(
          qtype, down + base + boff,
          hq + hss * 704 + static_cast<std::size_t>(qb) * 32,
          hd[hss * 22 + static_cast<std::size_t>(qb)]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const float s0 = GvWarpSum((lane < 22) ? part[i][warp][lane] : 0.f);
    if (lane == 0) {
      partial[static_cast<std::size_t>(pf[i]) * static_cast<std::size_t>(k) +
              static_cast<std::size_t>(c0 + warp)] = s0;
    }
  }
  if (warp < 10) {
    const int row = 22 + warp;
#pragma unroll
    for (int i = 0; i < count; ++i) {
      const float s1 = GvWarpSum((lane < 22) ? part[i][row][lane] : 0.f);
      if (lane == 0) {
        partial[static_cast<std::size_t>(pf[i]) *
                    static_cast<std::size_t>(k) +
                static_cast<std::size_t>(c0 + row)] = s1;
      }
    }
  }
}

// Union gate/up form: the unrolled rows kernel above, unless
// GEMMA4_UNION_GATEUP=old keeps the chunked walk for A/B.
bool GvUseGateUpRows() {
  static const bool old = [] {
    const char* v = std::getenv("GEMMA4_UNION_GATEUP");
    return v != nullptr && v[0] == 'o' && v[1] == 'l' && v[2] == 'd' &&
           v[3] == '\0';
  }();
  return !old;
}

// Union down form: the 704-thread map above, unless GEMMA4_UNION_DOWN=old
// keeps today's walk for A/B.
bool GvUseDown704() {
  static const bool old = [] {
    const char* v = std::getenv("GEMMA4_UNION_DOWN");
    return v != nullptr && v[0] == 'o' && v[1] == 'l' && v[2] == 'd' &&
           v[3] == '\0';
  }();
  return !old;
}

// Dense fast form: the union chunk with the plan and combine launches
// removed (the identity plan of GvEnsureFixed, the down kernel writing y
// directly), unless GEMMA4_DENSE_FAST=old keeps the union chunk (plan +
// combine) for A/B.
bool GvUseDenseFast() {
  static const bool old = [] {
    const char* v = std::getenv("GEMMA4_DENSE_FAST");
    return v != nullptr && v[0] == 'o' && v[1] == 'l' && v[2] == 'd' &&
           v[3] == '\0';
  }();
  return !old;
}

bool GvDownVariantOn() {
  static const bool on = [] {
    const char* down = std::getenv("SUPERROC_FP4_GEMV_DOWN");
    bool v = !(down != nullptr && down[0] != '\0' && down[0] != '1');
    if (!v) {
      const char* variant = std::getenv("SUPERROC_FP4_GEMV_VARIANT");
      v = variant != nullptr && variant[0] == '1';
    }
    return v;
  }();
  return on;
}

// Verify GELU scratch, grown to the largest chunk and kept for the life of
// the process (the single-stream contract of the other scratch here).
struct GvScratch {
  std::mutex mu;
  std::int8_t* xq = nullptr;
  float* xd = nullptr;
  int x_cap = 0;
  std::int8_t* hq = nullptr;
  float* hd = nullptr;
  int h_cap = 0;
  float* hs = nullptr;
  std::size_t hs_cap = 0;
  float* partial = nullptr;
  std::size_t partial_cap = 0;
  int* plan = nullptr;
  int* rc = nullptr;
  int* dense_id = nullptr;
  float* dense_w = nullptr;
  // Eight precomputed identity plans for the dense pass's one pseudo-expert,
  // one per chunk size 1..8: dense_plan[(rows - 1) * kGvPlanInts]. Byte-equal
  // to what superroc_fp4_k_moe_union_plan produces for ids == 0, n_used == 1,
  // n_expert == 1, so the per-chunk plan launch can be skipped.
  int* dense_plan = nullptr;
};

GvScratch& Gv() {
  static GvScratch s;
  return s;
}

bool GvGrowQ8(std::int8_t** q, float** d, int* cap, int total,
              hipStream_t stream) {
  if (total <= *cap && *q != nullptr && *d != nullptr) {
    return true;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return false;
  }
  (void)hipFree(*q);
  (void)hipFree(*d);
  *q = nullptr;
  *d = nullptr;
  *cap = 0;
  if (hipMalloc(reinterpret_cast<void**>(q),
                static_cast<std::size_t>(total) + SUPERROC_FP4_TAIL_PAD) !=
          hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(d),
                static_cast<std::size_t>(total / 32) * sizeof(float) +
                    SUPERROC_FP4_TAIL_PAD) != hipSuccess) {
    return false;
  }
  *cap = total;
  return true;
}

bool GvGrowFloats(float** p, std::size_t* cap, std::size_t want,
                  hipStream_t stream) {
  if (*cap >= want && *p != nullptr) {
    return true;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return false;
  }
  (void)hipFree(*p);
  *p = nullptr;
  *cap = 0;
  if (hipMalloc(reinterpret_cast<void**>(p),
                want * sizeof(float) + SUPERROC_FP4_TAIL_PAD) != hipSuccess) {
    return false;
  }
  *cap = want;
  return true;
}

bool GvEnsureFixed(GvScratch& s, hipStream_t stream) {
  if (s.plan != nullptr && s.rc != nullptr && s.dense_id != nullptr &&
      s.dense_w != nullptr && s.dense_plan != nullptr) {
    return true;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return false;
  }
  int* plan = nullptr;
  int* rc = nullptr;
  int* dense_id = nullptr;
  float* dense_w = nullptr;
  int* dense_plan = nullptr;
  const int zeros[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const float ones[8] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
  // The identity plan of one pseudo-expert for chunk size `rows`: what
  // superroc_fp4_k_moe_union_plan writes for ids == 0, n_used == 1,
  // n_expert == 1 (single-thread first-seen scan: D = 1, expert 0, its pairs
  // 0 .. rows-1 ascending). Every other entry is never read by the kernels.
  for (int rows = 1; rows <= 8; ++rows) {
    int hp[kGvPlanInts];
    for (int i = 0; i < kGvPlanInts; ++i) {
      hp[i] = 0;
    }
    hp[0] = 1;
    hp[1] = 0;
    hp[65] = rows;
    for (int i = 0; i < rows; ++i) {
      hp[kGvPlanHead + i] = i;
    }
    if (rows == 1) {
      if (hipMalloc(reinterpret_cast<void**>(&dense_plan),
                    static_cast<std::size_t>(8) *
                            static_cast<std::size_t>(kGvPlanInts) *
                            sizeof(int) +
                        SUPERROC_FP4_TAIL_PAD) != hipSuccess) {
        (void)hipFree(dense_plan);
        return false;
      }
    }
    if (hipMemcpy(dense_plan +
                      static_cast<std::size_t>(rows - 1) *
                          static_cast<std::size_t>(kGvPlanInts),
                  hp, sizeof(hp), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(plan);
      (void)hipFree(rc);
      (void)hipFree(dense_id);
      (void)hipFree(dense_w);
      (void)hipFree(dense_plan);
      return false;
    }
  }
  if (hipMalloc(reinterpret_cast<void**>(&plan),
                static_cast<std::size_t>(kGvPlanInts) * sizeof(int) +
                    SUPERROC_FP4_TAIL_PAD) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&rc), sizeof(int)) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&dense_id), sizeof(zeros)) !=
          hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&dense_w), sizeof(ones)) !=
          hipSuccess ||
      hipMemset(rc, 0, sizeof(int)) != hipSuccess ||
      hipMemcpy(dense_id, zeros, sizeof(zeros), hipMemcpyHostToDevice) !=
          hipSuccess ||
      hipMemcpy(dense_w, ones, sizeof(ones), hipMemcpyHostToDevice) !=
          hipSuccess) {
    (void)hipFree(plan);
    (void)hipFree(rc);
    (void)hipFree(dense_id);
    (void)hipFree(dense_w);
    (void)hipFree(dense_plan);
    return false;
  }
  s.plan = plan;
  s.rc = rc;
  s.dense_id = dense_id;
  s.dense_w = dense_w;
  s.dense_plan = dense_plan;
  return true;
}

int GvBlocks(int n, int nwarps) {
  const int want = (n + nwarps - 1) / nwarps;
  return want < 1 ? 1 : want;
}

// Stage clock of one routed-expert chunk, off unless GEMMA4_GV_STAGE_TIME=1.
// Seven events sit on the caller's stream around quant x, plan, gate/up,
// quant h, down and combine; the chunk's last event is waited on once, so
// the mode is a diagnostic and never a default. Only chunks with n_used > 1
// (the routed experts) are counted, so one pass over the blocks prints one
// line.
constexpr int kGvStageEvents = 7;
constexpr int kGvStageCalls = 30;

struct GvStageClock {
  std::mutex mu;
  bool ready = false;
  hipEvent_t ev[kGvStageEvents] = {};
  double ms[kGvStageEvents - 1] = {};
  int calls = 0;
};

GvStageClock& GvClock() {
  static GvStageClock c;
  return c;
}

bool GvStageOn() {
  static const bool on = [] {
    const char* v = std::getenv("GEMMA4_GV_STAGE_TIME");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

void GvStageMark(int slot, hipStream_t stream) {
  GvStageClock& c = GvClock();
  const std::lock_guard<std::mutex> lock(c.mu);
  if (!c.ready) {
    for (int i = 0; i < kGvStageEvents; ++i) {
      if (hipEventCreate(&c.ev[i]) != hipSuccess) {
        return;
      }
    }
    c.ready = true;
  }
  (void)hipEventRecord(c.ev[slot], stream);
}

void GvStageCollect() {
  GvStageClock& c = GvClock();
  const std::lock_guard<std::mutex> lock(c.mu);
  if (!c.ready ||
      hipEventSynchronize(c.ev[kGvStageEvents - 1]) != hipSuccess) {
    return;
  }
  for (int i = 0; i + 1 < kGvStageEvents; ++i) {
    float ms = 0.0F;
    if (hipEventElapsedTime(&ms, c.ev[i], c.ev[i + 1]) == hipSuccess) {
      c.ms[i] += static_cast<double>(ms);
    }
  }
  if (++c.calls < kGvStageCalls) {
    return;
  }
  const double n = static_cast<double>(c.calls);
  std::fprintf(stderr,
               "GV-STAGE calls %d: quant_x %.4f plan %.4f gate_up %.4f "
               "quant_h %.4f down %.4f combine %.4f total %.4f ms\n",
               c.calls, c.ms[0] / n, c.ms[1] / n, c.ms[2] / n, c.ms[3] / n,
               c.ms[4] / n, c.ms[5] / n,
               (c.ms[0] + c.ms[1] + c.ms[2] + c.ms[3] + c.ms[4] + c.ms[5]) / n);
  for (double& v : c.ms) {
    v = 0.0;
  }
  c.calls = 0;
}

template <int P, bool Five>
void GvLaunchGateUpRows(int qtype, const std::uint8_t* gate,
                        const std::uint8_t* up, std::size_t rb_k,
                        const std::int8_t* xq, const float* xd, float* hs,
                        int n_ff, int expert_rows, int n_used, int k,
                        int npairs, const int* plan, hipStream_t stream) {
  constexpr int nwarps = 8;
  GvGateUpGeluUnionRowsKernel<P, Five><<<static_cast<unsigned>(
                                            GvBlocks(npairs * n_ff, nwarps)),
                                        nwarps * 32, 0, stream>>>(
      qtype, gate, up, rb_k, xq, xd, hs, n_ff, expert_rows, n_used, k, npairs,
      plan);
}

template <bool Five>
void GvLaunchGateUp(int qtype, const std::uint8_t* gate,
                    const std::uint8_t* up, std::size_t rb_k,
                    const std::int8_t* xq, const float* xd, float* hs,
                    int n_ff, int expert_rows, int n_used, int k, int npairs,
                    int rows, const int* plan, hipStream_t stream) {
  switch (rows) {
    case 1:
      GvLaunchGateUpRows<1, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
    case 2:
      GvLaunchGateUpRows<2, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
    case 3:
      GvLaunchGateUpRows<3, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
    case 4:
      GvLaunchGateUpRows<4, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
    case 5:
      GvLaunchGateUpRows<5, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
    case 6:
      GvLaunchGateUpRows<6, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
    case 7:
      GvLaunchGateUpRows<7, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
    default:
      GvLaunchGateUpRows<8, Five>(qtype, gate, up, rb_k, xq, xd, hs, n_ff,
                                  expert_rows, n_used, k, npairs, plan, stream);
      break;
  }
}

// One chunk of up to 8 rows. The caller has validated the geometry; a core
// refusal before the gate launch still queues nothing the fallback reads
// (the fallback writes every y row again). Five is the 5.25-bit type (file
// type 141); the false form is the code of today, byte for byte.
template <bool Five>
Gemma4Status GeluVerifyChunk(int qtype, const std::uint8_t* gate,
                             const std::uint8_t* up, const void* down,
                             const float* x, const int* ids,
                             const float* weights, int rows, int n_used,
                             int n_expert, int k, int n_ff, int expert_rows,
                             float* y, hipStream_t stream) {
  GvScratch& s = Gv();
  const std::lock_guard<std::mutex> lock(s.mu);
  const int npairs = rows * n_used;
  const std::size_t nn =
      static_cast<std::size_t>(npairs) * static_cast<std::size_t>(n_ff);
  if (!GvEnsureFixed(s, stream) ||
      !GvGrowQ8(&s.xq, &s.xd, &s.x_cap, rows * k, stream) ||
      !GvGrowQ8(&s.hq, &s.hd, &s.h_cap, static_cast<int>(nn), stream) ||
      !GvGrowFloats(&s.hs, &s.hs_cap, nn, stream) ||
      !GvGrowFloats(
          &s.partial, &s.partial_cap,
          static_cast<std::size_t>(npairs) * static_cast<std::size_t>(k),
          stream)) {
    return Gemma4Status::kLaunchFailed;
  }
  const std::size_t rb_k = superroc_fp4_row_bytes(qtype, k);
  const std::size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
  const bool timed = GvStageOn() && n_used > 1;
  if (timed) {
    GvStageMark(0, stream);
  }
  Gemma4Status st =
      FromFp4(superroc_fp4_quant_to(x, rows, k, s.xq, s.xd, stream));
  if (st != Gemma4Status::kOk) {
    return st;
  }
  if (timed) {
    GvStageMark(1, stream);
  }
  st = FromFp4(superroc_fp4_moe_union_plan_planes(ids, rows, n_used, n_expert,
                                                  s.plan, s.rc, stream));
  if (st != Gemma4Status::kOk) {
    return st;
  }
  if (timed) {
    GvStageMark(2, stream);
  }
  if (GvUseGateUpRows()) {
    GvLaunchGateUp<Five>(qtype, gate, up, rb_k, s.xq, s.xd, s.hs, n_ff,
                         expert_rows, n_used, k, npairs, rows, s.plan, stream);
  } else {
    constexpr int nwarps = 8;
    GvGateUpGeluUnionKernel<Five><<<static_cast<unsigned>(
                                       GvBlocks(npairs * n_ff, nwarps)),
                                   nwarps * 32, 0, stream>>>(
        qtype, gate, up, rb_k, s.xq, s.xd, s.hs, n_ff, expert_rows, n_used, k,
        npairs, s.plan);
  }
  if (hipGetLastError() != hipSuccess) {
    return Gemma4Status::kLaunchFailed;
  }
  if (timed) {
    GvStageMark(3, stream);
  }
  st = FromFp4(
      superroc_fp4_quant_to(s.hs, 1, static_cast<int>(nn), s.hq, s.hd, stream));
  if (st != Gemma4Status::kOk) {
    return st;
  }
  if (timed) {
    GvStageMark(4, stream);
  }
  if (GvUseDown704() && n_ff == 704 && rows >= 1 && rows <= 8) {
    // pairs[d] <= rows: one row holds each expert at most once.
    const dim3 grid(static_cast<unsigned>(k >> 5),
                    static_cast<unsigned>(npairs));
    switch (rows) {
      case 1:
        GvDownUnion704Kernel<1, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
      case 2:
        GvDownUnion704Kernel<2, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
      case 3:
        GvDownUnion704Kernel<3, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
      case 4:
        GvDownUnion704Kernel<4, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
      case 5:
        GvDownUnion704Kernel<5, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
      case 6:
        GvDownUnion704Kernel<6, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
      case 7:
        GvDownUnion704Kernel<7, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
      default:
        GvDownUnion704Kernel<8, Five><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            s.partial, k, s.plan);
        break;
    }
    if (hipGetLastError() != hipSuccess) {
      return Gemma4Status::kLaunchFailed;
    }
  } else {
    constexpr int nwarps = 16;
    GvDownUnionRowsKernel<Five><<<static_cast<unsigned>(
                                      GvBlocks(npairs * k, nwarps)),
                                  nwarps * 32, 0, stream>>>(
        qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
        s.partial, n_ff, k, npairs, s.plan);
    if (hipGetLastError() != hipSuccess) {
      return Gemma4Status::kLaunchFailed;
    }
  }
  if (timed) {
    GvStageMark(5, stream);
  }
  st = FromFp4(superroc_fp4_moe_union_combine_only(s.partial, weights, y, rows,
                                                   n_used, k, stream));
  if (timed) {
    GvStageMark(6, stream);
    GvStageCollect();
  }
  return st;
}

// Dense chunk: the union chunk above of the one pseudo-expert (id 0, weight
// 1 in s.dense_w), with the plan and combine launches removed. The plan is
// the constant identity map GvEnsureFixed wrote for this chunk size,
// byte-equal to what superroc_fp4_moe_union_plan_only produces for
// ids == 0, n_used == 1, n_expert == 1, so the gate/up and down kernels see
// the same plan values and hs is bit-identical. The down kernel writes y
// directly: with n_used == 1 the partial index pf * k + c IS the y index
// (pf = the row), and the combine writes y[t * k + c] =
// 0.f + weights[t] * partial[t * k + c] = 0.f + 1.0F * partial, the same
// float — x * 1.0F and 0.f + x are exact for every finite x, and the down
// partials are finite (dequantised products, no overflow) and never -0.0
// (every accumulator starts at +0.f, and +0.f + -0.f = +0.f). Each element
// is written exactly once in both forms (no atomics), so the copy order
// does not matter. Bit-identical to GeluVerifyChunk of the same arguments.
Gemma4Status GeluVerifyDenseChunk(int qtype, const std::uint8_t* gate,
                                  const std::uint8_t* up, const void* down,
                                  const float* x, int rows, int k, int n_ff,
                                  int expert_rows, float* y,
                                  hipStream_t stream) {
  GvScratch& s = Gv();
  const std::lock_guard<std::mutex> lock(s.mu);
  const int npairs = rows;
  const std::size_t nn =
      static_cast<std::size_t>(npairs) * static_cast<std::size_t>(n_ff);
  if (!GvEnsureFixed(s, stream) ||
      !GvGrowQ8(&s.xq, &s.xd, &s.x_cap, rows * k, stream) ||
      !GvGrowQ8(&s.hq, &s.hd, &s.h_cap, static_cast<int>(nn), stream) ||
      !GvGrowFloats(&s.hs, &s.hs_cap, nn, stream)) {
    return Gemma4Status::kLaunchFailed;
  }
  const std::size_t rb_k = superroc_fp4_row_bytes(qtype, k);
  const std::size_t rb_ff = superroc_fp4_row_bytes(qtype, n_ff);
  const int* plan = s.dense_plan +
                    static_cast<std::size_t>(rows - 1) *
                        static_cast<std::size_t>(kGvPlanInts);
  Gemma4Status st =
      FromFp4(superroc_fp4_quant_to(x, rows, k, s.xq, s.xd, stream));
  if (st != Gemma4Status::kOk) {
    return st;
  }
  if (GvUseGateUpRows()) {
    GvLaunchGateUp<false>(qtype, gate, up, rb_k, s.xq, s.xd, s.hs, n_ff,
                          expert_rows, 1, k, npairs, rows, plan, stream);
  } else {
    constexpr int nwarps = 8;
    GvGateUpGeluUnionKernel<false><<<static_cast<unsigned>(
                                         GvBlocks(npairs * n_ff, nwarps)),
                                     nwarps * 32, 0, stream>>>(
        qtype, gate, up, rb_k, s.xq, s.xd, s.hs, n_ff, expert_rows, 1, k,
        npairs, plan);
  }
  if (hipGetLastError() != hipSuccess) {
    return Gemma4Status::kLaunchFailed;
  }
  st = FromFp4(
      superroc_fp4_quant_to(s.hs, 1, static_cast<int>(nn), s.hq, s.hd, stream));
  if (st != Gemma4Status::kOk) {
    return st;
  }
  if (GvUseDown704() && n_ff == 704 && rows >= 1 && rows <= 8) {
    // pairs[d] <= rows: one row holds each expert at most once.
    const dim3 grid(static_cast<unsigned>(k >> 5),
                    static_cast<unsigned>(npairs));
    switch (rows) {
      case 1:
        GvDownUnion704Kernel<1, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
      case 2:
        GvDownUnion704Kernel<2, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
      case 3:
        GvDownUnion704Kernel<3, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
      case 4:
        GvDownUnion704Kernel<4, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
      case 5:
        GvDownUnion704Kernel<5, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
      case 6:
        GvDownUnion704Kernel<6, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
      case 7:
        GvDownUnion704Kernel<7, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
      default:
        GvDownUnion704Kernel<8, false><<<grid, 704, 0, stream>>>(
            qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd,
            y, k, plan);
        break;
    }
    if (hipGetLastError() != hipSuccess) {
      return Gemma4Status::kLaunchFailed;
    }
  } else {
    constexpr int nwarps = 16;
    GvDownUnionRowsKernel<false><<<static_cast<unsigned>(
                                      GvBlocks(npairs * k, nwarps)),
                                  nwarps * 32, 0, stream>>>(
        qtype, static_cast<const std::uint8_t*>(down), rb_ff, s.hq, s.hd, y,
        n_ff, k, npairs, plan);
    if (hipGetLastError() != hipSuccess) {
      return Gemma4Status::kLaunchFailed;
    }
  }
  return Gemma4Status::kOk;
}

// The rows of one expert pass, up to 8 rows a launch. Five is the 5.25-bit
// type (file type 141); the false form is the code of today, byte for byte.
template <bool Five>
Gemma4Status GeluVerifyRows(int qtype, const std::uint8_t* gate,
                             const std::uint8_t* up, const void* down,
                             const float* x, const int* ids,
                             const float* weights, int rows, int n_used,
                             int n_expert, int k, int n_ff, int expert_rows,
                             float* y, hipStream_t stream) {
  for (int base = 0; base < rows; base += 8) {
    const int chunk = (rows - base < 8) ? (rows - base) : 8;
    const Gemma4Status st = GeluVerifyChunk<Five>(
        qtype, gate, up, down,
        x + static_cast<std::size_t>(base) * static_cast<std::size_t>(k),
        ids + static_cast<std::size_t>(base) * static_cast<std::size_t>(n_used),
        weights +
            static_cast<std::size_t>(base) * static_cast<std::size_t>(n_used),
        chunk, n_used, n_expert, k, n_ff, expert_rows,
        y + static_cast<std::size_t>(base) * static_cast<std::size_t>(k),
        stream);
    if (st != Gemma4Status::kOk) {
      return st;
    }
  }
  return Gemma4Status::kOk;
}

Gemma4Status GeluVerifyImpl(Gemma4WeightType type, const void* gate,
                            const void* up, const void* down, const float* x,
                            const int* ids, const float* weights, int rows,
                            int n_used, int n_expert, int k, int n_ff,
                            int expert_rows, float* y, hipStream_t stream) {
  if (!TypeOkExpert(type) || gate == nullptr || up == nullptr ||
      down == nullptr || x == nullptr || ids == nullptr || weights == nullptr ||
      y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (rows < 1 || rows > 16 || n_used < 1 || n_used > 8 || n_expert < 1 ||
      n_expert > 256 || n_used > n_expert || k < 32 || k > 16384 ||
      (k % 32) != 0 || n_ff < 32 || n_ff > 32768 || (n_ff % 32) != 0 ||
      (expert_rows != n_ff && expert_rows != 2 * n_ff) || !GvDownVariantOn()) {
    return Gemma4Status::kBadArgument;
  }
  const int qtype = static_cast<int>(type);
  if (superroc_fp4_row_bytes(qtype, k) == 0 ||
      superroc_fp4_row_bytes(qtype, n_ff) == 0) {
    return Gemma4Status::kBadArgument;
  }
  if (type == Gemma4WeightType::kQ5_0Rocmfp5) {
    return GeluVerifyRows<true>(
        qtype, static_cast<const std::uint8_t*>(gate),
        static_cast<const std::uint8_t*>(up), down, x, ids, weights, rows,
        n_used, n_expert, k, n_ff, expert_rows, y, stream);
  }
  return GeluVerifyRows<false>(
      qtype, static_cast<const std::uint8_t*>(gate),
      static_cast<const std::uint8_t*>(up), down, x, ids, weights, rows,
      n_used, n_expert, k, n_ff, expert_rows, y, stream);
}

}  // namespace

Gemma4Status Gemma4ExpertGeluVerify(
    Gemma4WeightType type, const void* gate_up, const void* down,
    const float* x, const std::int32_t* ids, const float* weights,
    std::uint32_t n_rows, std::uint32_t n_used, std::uint32_t n_expert,
    std::uint32_t k, std::uint32_t n_ff, float* y, hipStream_t stream) {
  if (gate_up == nullptr || n_ff == 0 || k == 0 || (k % 32) != 0) {
    return Gemma4Status::kBadArgument;
  }
  const std::size_t rb_k =
      superroc_fp4_row_bytes(static_cast<int>(type), static_cast<int>(k));
  if (rb_k == 0) {
    return Gemma4Status::kBadArgument;
  }
  const auto* up = static_cast<const std::uint8_t*>(gate_up) +
                   static_cast<std::size_t>(n_ff) * rb_k;
  return GeluVerifyImpl(
      type, gate_up, up, down, x, ids, weights, static_cast<int>(n_rows),
      static_cast<int>(n_used), static_cast<int>(n_expert), static_cast<int>(k),
      static_cast<int>(n_ff), 2 * static_cast<int>(n_ff), y, stream);
}

Gemma4Status Gemma4DenseGeluVerify(Gemma4WeightType type, const void* gate,
                                   const void* up, const void* down,
                                   const float* x, std::uint32_t n_rows,
                                   std::uint32_t k, std::uint32_t n_ff,
                                   float* y, hipStream_t stream) {
  // The dense feed-forwards keep refusing the 5.25-bit type (file type 141):
  // only the routed experts take it.
  if (!TypeOk(type)) {
    return Gemma4Status::kBadArgument;
  }
  // The plan and combine read n_rows ids and weights (id 0, weight 1 in
  // chunk order); the fixed scratch holds 8 of each for one chunk, and
  // GeluVerifyImpl advances its ids/weights pointers per chunk, so pass
  // per-chunk calls through the chunk loop there with stride 1.
  if (n_rows < 1 || n_rows > 16) {
    return Gemma4Status::kBadArgument;
  }
  GvScratch& s = Gv();
  {
    const std::lock_guard<std::mutex> lock(s.mu);
    if (!GvEnsureFixed(s, stream)) {
      return Gemma4Status::kLaunchFailed;
    }
  }
  for (std::uint32_t base = 0; base < n_rows; base += 8) {
    const std::uint32_t chunk = (n_rows - base < 8) ? (n_rows - base) : 8;
    const Gemma4Status st = GeluVerifyImpl(
        type, gate, up, down,
        x + static_cast<std::size_t>(base) * static_cast<std::size_t>(k),
        s.dense_id, s.dense_w, static_cast<int>(chunk), 1, 1,
        static_cast<int>(k), static_cast<int>(n_ff), static_cast<int>(n_ff),
        y + static_cast<std::size_t>(base) * static_cast<std::size_t>(k),
        stream);
    if (st != Gemma4Status::kOk) {
      return st;
    }
  }
  return Gemma4Status::kOk;
}

Gemma4Status Gemma4DenseGeluVerifyFast(Gemma4WeightType type, const void* gate,
                                       const void* up, const void* down,
                                       const float* x, std::uint32_t n_rows,
                                       std::uint32_t k, std::uint32_t n_ff,
                                       float* y, hipStream_t stream) {
  if (!GvUseDenseFast()) {
    return Gemma4DenseGeluVerify(type, gate, up, down, x, n_rows, k, n_ff, y,
                                 stream);
  }
  if (!TypeOk(type) || gate == nullptr || up == nullptr || down == nullptr ||
      x == nullptr || y == nullptr) {
    return Gemma4Status::kBadArgument;
  }
  if (n_rows < 1 || n_rows > 16 || k < 32 || k > 16384 || (k % 32) != 0 ||
      n_ff < 32 || n_ff > 32768 || (n_ff % 32) != 0 || !GvDownVariantOn()) {
    return Gemma4Status::kBadArgument;
  }
  const int qtype = static_cast<int>(type);
  if (superroc_fp4_row_bytes(qtype, static_cast<int>(k)) == 0 ||
      superroc_fp4_row_bytes(qtype, static_cast<int>(n_ff)) == 0) {
    return Gemma4Status::kBadArgument;
  }
  if (DensePathGemv(type)) {
    // A refusal leaves the rows to the caller's single steps.
    return n_rows < 2 ? Gemma4DenseGeluDecode(type, gate, up, down, x, k, n_ff,
                                              y, stream)
                      : DenseGeluRows(qtype, gate, up, down, x,
                                      static_cast<int>(n_rows),
                                      static_cast<int>(k),
                                      static_cast<int>(n_ff), y, stream);
  }
  GvScratch& s = Gv();
  {
    const std::lock_guard<std::mutex> lock(s.mu);
    if (!GvEnsureFixed(s, stream)) {
      return Gemma4Status::kLaunchFailed;
    }
  }
  for (std::uint32_t base = 0; base < n_rows; base += 8) {
    const std::uint32_t chunk = (n_rows - base < 8) ? (n_rows - base) : 8;
    const Gemma4Status st = GeluVerifyDenseChunk(
        qtype, static_cast<const std::uint8_t*>(gate),
        static_cast<const std::uint8_t*>(up), down,
        x + static_cast<std::size_t>(base) * static_cast<std::size_t>(k),
        static_cast<int>(chunk), static_cast<int>(k), static_cast<int>(n_ff),
        static_cast<int>(n_ff),
        y + static_cast<std::size_t>(base) * static_cast<std::size_t>(k),
        stream);
    if (st != Gemma4Status::kOk) {
      return st;
    }
  }
  return Gemma4Status::kOk;
}

}  // namespace superroc::models::gemma4::gpu
