// One fused route per slot. The score dot is four contiguous chunks. Inside
// a chunk each group of 32 is a warp sum and those groups add in order
// (ids identical, weights rel <= 1e-5, speed first).
// K that is not a multiple of 128 uses the left-to-right chain. Top-k for
// 128 experts and 8 used is one wave: lane L holds experts L, L+32, L+64
// and L+96. Every other shape stays one wave per 32 experts. Score tables
// are 256 floats. The launch throws before either kernel when n_expert is
// outside 1..256. The GEMV grid is n_expert.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling2/hip/inkling2_router_fused.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/inkling2_bf16_shadow.hpp"
#include "src/models/inkling2/hip/inkling2_kfast.hpp"

namespace superroc::hip {
namespace {

constexpr int kCaptureUsed = 8;
constexpr int kBenchSlots = 48;

void CheckLaunch(const char* name) {
  HIP_CHECK(hipGetLastError());
  (void)name;
}

struct ScoreScratch {
  float* prob = nullptr;
  float* sel = nullptr;
  int* flag = nullptr;
  // Floats per table. Single-row use is kInkling2RouterMaxExperts; the rows
  // launcher needs rows * n_expert (grow-only).
  std::size_t cap = 0;
};

ScoreScratch& Scores() {
  static ScoreScratch scratch;
  return scratch;
}

// Grow-only: ensures both score tables hold at least `need` floats.
void EnsureScoresRows(hipStream_t stream, std::size_t need) {
  ScoreScratch& scratch = Scores();
  if (scratch.cap >= need) {
    return;
  }
  if (scratch.flag == nullptr) {
    HIP_CHECK(hipMalloc(&scratch.flag, sizeof(int)));
    HIP_CHECK(hipMemsetAsync(scratch.flag, 0, sizeof(int), stream));
  } else {
    HIP_CHECK(hipStreamSynchronize(stream));
  }
  // No capacity while a table is missing: a request that finds no memory ends
  // here, and the next one must not take the tables for present.
  scratch.cap = 0;
  HIP_CHECK(hipFree(std::exchange(scratch.prob, nullptr)));
  HIP_CHECK(hipFree(std::exchange(scratch.sel, nullptr)));
  // Room for the checks of eight sessions from the start.
  need = std::max<std::size_t>(need, 64 * kInkling2RouterMaxExperts);
  HIP_CHECK(hipMalloc(&scratch.prob, need * sizeof(float)));
  HIP_CHECK(hipMalloc(&scratch.sel, need * sizeof(float)));
  scratch.cap = need;
}

void EnsureScores(hipStream_t stream) {
  EnsureScoresRows(stream, kInkling2RouterMaxExperts);
}



// K2, k % 128 == 0. Products for every chunk and group land in registers
// first (lane L holds element origin + g*32 + L, same map as the serial
// chain). The 5 xor steps then run across all of those products, and lane 0
// adds group sums in g order and chunk sums in c order. The register tile is
// the 4 x 18 shape (k = 2304). Any other multiple of 128 keeps the serial
// chain below, which is the same adds. K that is not a multiple of 128 stays
// on the left-to-right chain so the small synthetic shapes stay exact.
constexpr int kRouterGemvChunks = 4;
constexpr int kRouterGemvK2Groups = 18;

// SUPERROC_INK_DLC=1 (with SUPERROC_INK_DLC_G4 not "0"): the gate (router
// weight) reads of the two production router GEMV kernels run on DLC
// (no-MALL-allocate) buffer loads -- the same policy the wide expert path
// and the F3 attn_output form use -- so the streamed expert weights stop
// being the only class that decides what MALL holds at depth. Values are
// unchanged (a cache policy never changes a load's result), so every
// output is bit-identical; the default (env off) launches the plain
// kernels. Read once per process.
bool InkRouterDlcOn() {
  static const bool on = [] {
    const char* master = std::getenv("SUPERROC_INK_DLC");
    if (master == nullptr || master[0] != '1' || master[1] != '\0') {
      return false;
    }
    const char* lever = std::getenv("SUPERROC_INK_DLC_G4");
    return !(lever != nullptr && lever[0] == '0' && lever[1] == '\0');
  }();
  return on;
}

// Says so once per process, so a bench log proves the lever engaged.
void InkRouterDlcNote() {
  static bool printed = false;
  if (!printed) {
    printed = true;
    std::fprintf(stderr,
                 "SUPERROC_INK_DLC: G4 router gate reads on DLC (no-allocate) "
                 "loads\n");
  }
}

constexpr int kInkRouterDlcPolicy = 4;  // cache policy: DLC (no MALL alloc)

__device__ __forceinline__ __amdgpu_buffer_rsrc_t InkRouterDlcRsrc(
    const void* base) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), (short)0,
                                           0x7FFFFFFF, 0x31004000);
}

__device__ __forceinline__ float InkRouterDlcLoadF32(
    __amdgpu_buffer_rsrc_t r, int off) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_raw_buffer_load_b32(r, off, 0,
                                                  kInkRouterDlcPolicy));
}

// Widen one BF16 weight (element 0 = low half) back to the same F32 value.
// kBf16 only runs on exact-BF16 weights, so this equals the F32 weight bit
// for bit.
__device__ __forceinline__ float InkRouterWiden(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}

template <bool kBf16, int kGroups, bool kDlc>
__device__ __forceinline__ float Inkling2RouterGemvProductsFirst(
    const float* __restrict__ row, const std::uint16_t* __restrict__ row16,
    const float* __restrict__ x, int lane) {
  float v[kRouterGemvChunks][kGroups];
  // Built unconditionally; when kDlc is false the load below is folded to
  // the plain read and this is dead code the compiler drops.
  const __amdgpu_buffer_rsrc_t r = InkRouterDlcRsrc(row);
#pragma unroll
  for (int c = 0; c < kRouterGemvChunks; ++c) {
    const int origin = c * (kGroups * 32);
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int src = origin + g * 32 + lane;
      const float w = kBf16  ? InkRouterWiden(row16[src])
                      : kDlc ? InkRouterDlcLoadF32(r, src * 4)
                             : row[src];
      v[c][g] = w * x[src];
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int c = 0; c < kRouterGemvChunks; ++c) {
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        v[c][g] += __shfl_xor(v[c][g], off);
      }
    }
  }
  float acc = 0.0F;
#pragma unroll
  for (int c = 0; c < kRouterGemvChunks; ++c) {
    float part = 0.0F;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      part += v[c][g];
    }
    if (lane == 0) {
      acc += part;
    }
  }
  return acc;
}

template <bool kBf16, bool kDlc>
__global__ void Inkling2RouterFusedGemv(const float* __restrict__ x,
                                        const float* __restrict__ gate,
                                        const std::uint16_t* __restrict__ gate16,
                                        const float* __restrict__ bias,
                                        float* prob, float* sel,
                                        std::uint32_t k,
                                        std::uint32_t n_expert) {
  const int lane = static_cast<int>(threadIdx.x);
  const unsigned expert = static_cast<unsigned>(blockIdx.x);
  const bool in_range = expert < n_expert;
  const float* row =
      in_range ? gate + static_cast<std::size_t>(expert) * k : x;
  const std::uint16_t* row16 = (in_range && gate16 != nullptr)
      ? gate16 + static_cast<std::size_t>(expert) * k
      : nullptr;
  const __amdgpu_buffer_rsrc_t r = InkRouterDlcRsrc(row);
  const int k_i = static_cast<int>(k);
  float acc = 0.0F;
  // Four contiguous chunks. Inside a chunk, each group of 32 is a warp sum
  // and those group sums add in address order. Eight strided chunks missed
  // 1e-5 (max_rel=1.04146e-05).
  if (in_range && k_i >= 128 && (k_i % 128) == 0) {
    constexpr int kChunks = 4;
    const int chunk = k_i / kChunks;
    const int groups = chunk / 32;
    // 4 x 18 is k = 2304 (the model and the K1 bench). A runtime group
    // count is not a register array, so every other multiple of 128 keeps
    // today's serial chain (same operations, same order).
    if (groups == kRouterGemvK2Groups) {
      acc = Inkling2RouterGemvProductsFirst<kBf16, kRouterGemvK2Groups, kDlc>(
          row, row16, x, lane);
    } else {
      for (int c = 0; c < kChunks; ++c) {
        const int origin = c * chunk;
        float part = 0.0F;
        for (int base = 0; base < chunk; base += 32) {
          const int src = origin + base + lane;
          const float w = kBf16  ? InkRouterWiden(row16[src])
                          : kDlc ? InkRouterDlcLoadF32(r, src * 4)
                                 : row[src];
          float v = w * x[src];
          for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor(v, off);
          }
          part += v;
        }
        if (lane == 0) {
          acc += part;
        }
      }
    }
  } else if (in_range && lane == 0) {
    for (int i = 0; i < k_i; ++i) {
      const float w = kBf16  ? InkRouterWiden(row16[i])
                      : kDlc ? InkRouterDlcLoadF32(r, i * 4)
                             : row[i];
      acc += w * x[i];
    }
  }
  if (in_range && lane == 0) {
    const float p = 1.0F / (1.0F + expf(-acc));
    prob[expert] = p;
    sel[expert] = p + (bias != nullptr ? bias[expert] : 0.0F);
  }
}

// One GEMV launch with the BF16 shadow when the gate is exact BF16, else the
// F32 kernel. All three GEMV launch sites go through here. The F32 leg takes
// the DLC load form when SUPERROC_INK_DLC is on (values unchanged); the
// BF16 shadow path keeps its plain loads.
void InkLaunchRouterGemv(const float* x, const float* gate, const float* bias,
                         float* prob, float* sel, std::uint32_t k,
                         std::uint32_t n_expert, hipStream_t stream) {
  const std::uint16_t* gate16 = Inkling2Bf16Shadow(
      gate, static_cast<std::size_t>(n_expert) * k, stream);
  if (gate16 != nullptr) {
    Inkling2RouterFusedGemv<true, false><<<n_expert, 32, 0, stream>>>(
        x, gate, gate16, bias, prob, sel, k, n_expert);
  } else {
    const bool dlc = InkRouterDlcOn();
    if (dlc) {
      InkRouterDlcNote();
      Inkling2RouterFusedGemv<false, true>
          <<<n_expert, 32, 0, stream>>>(x, gate, nullptr, bias, prob, sel, k,
                                       n_expert);
    } else {
      Inkling2RouterFusedGemv<false, false>
          <<<n_expert, 32, 0, stream>>>(x, gate, nullptr, bias, prob, sel, k,
                                       n_expert);
    }
  }
}

// Rows GEMV: the single-row kernel with blockIdx.y = row. Grid
// (n_expert, rows); block (e, r) owns expert e of row r, with the same
// lane -> element map, the same products and the same reduction order. The
// gate and bias are shared across rows; x advances by x_stride floats per
// row and each row's scores land at row * n_expert.
template <bool kBf16, bool kDlc>
__global__ void Inkling2RouterFusedGemvRows(
    const float* __restrict__ x, const float* __restrict__ gate,
    const std::uint16_t* __restrict__ gate16, const float* __restrict__ bias,
    float* prob, float* sel, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t x_stride) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  x += row * x_stride;
  prob += row * n_expert;
  sel += row * n_expert;
  const int lane = static_cast<int>(threadIdx.x);
  const unsigned expert = static_cast<unsigned>(blockIdx.x);
  const bool in_range = expert < n_expert;
  const float* prow =
      in_range ? gate + static_cast<std::size_t>(expert) * k : x;
  const std::uint16_t* row16 = (in_range && gate16 != nullptr)
      ? gate16 + static_cast<std::size_t>(expert) * k
      : nullptr;
  const __amdgpu_buffer_rsrc_t r = InkRouterDlcRsrc(prow);
  const int k_i = static_cast<int>(k);
  float acc = 0.0F;
  // Four contiguous chunks. Inside a chunk, each group of 32 is a warp sum
  // and those group sums add in address order. Eight strided chunks missed
  // 1e-5 (max_rel=1.04146e-05).
  if (in_range && k_i >= 128 && (k_i % 128) == 0) {
    constexpr int kChunks = 4;
    const int chunk = k_i / kChunks;
    const int groups = chunk / 32;
    // 4 x 18 is k = 2304 (the model and the K1 bench). A runtime group
    // count is not a register array, so every other multiple of 128 keeps
    // today's serial chain (same operations, same order).
    if (groups == kRouterGemvK2Groups) {
      acc = Inkling2RouterGemvProductsFirst<kBf16, kRouterGemvK2Groups, kDlc>(
          prow, row16, x, lane);
    } else {
      for (int c = 0; c < kChunks; ++c) {
        const int origin = c * chunk;
        float part = 0.0F;
        for (int base = 0; base < chunk; base += 32) {
          const int src = origin + base + lane;
          const float w = kBf16  ? InkRouterWiden(row16[src])
                          : kDlc ? InkRouterDlcLoadF32(r, src * 4)
                                 : prow[src];
          float v = w * x[src];
          for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor(v, off);
          }
          part += v;
        }
        if (lane == 0) {
          acc += part;
        }
      }
    }
  } else if (in_range && lane == 0) {
    for (int i = 0; i < k_i; ++i) {
      const float w = kBf16  ? InkRouterWiden(row16[i])
                      : kDlc ? InkRouterDlcLoadF32(r, i * 4)
                             : prow[i];
      acc += w * x[i];
    }
  }
  if (in_range && lane == 0) {
    const float p = 1.0F / (1.0F + expf(-acc));
    prob[expert] = p;
    sel[expert] = p + (bias != nullptr ? bias[expert] : 0.0F);
  }
}

void InkLaunchRouterGemvRows(const float* x, const float* gate,
                             const float* bias, float* prob, float* sel,
                             std::uint32_t k, std::uint32_t n_expert,
                             std::uint32_t rows, std::uint32_t x_stride,
                             hipStream_t stream) {
  const std::uint16_t* gate16 = Inkling2Bf16Shadow(
      gate, static_cast<std::size_t>(n_expert) * k, stream);
  const dim3 grid(n_expert, rows, 1);
  if (gate16 != nullptr) {
    Inkling2RouterFusedGemvRows<true, false><<<grid, 32, 0, stream>>>(
        x, gate, gate16, bias, prob, sel, k, n_expert, x_stride);
  } else {
    const bool dlc = InkRouterDlcOn();
    if (dlc) {
      InkRouterDlcNote();
      Inkling2RouterFusedGemvRows<false, true><<<grid, 32, 0, stream>>>(
          x, gate, nullptr, bias, prob, sel, k, n_expert, x_stride);
    } else {
      Inkling2RouterFusedGemvRows<false, false><<<grid, 32, 0, stream>>>(
          x, gate, nullptr, bias, prob, sel, k, n_expert, x_stride);
    }
  }
}

// One block, one wave per 32 experts. 128 experts and 8 used take the one-wave
// kernel below instead. Scores live in shared memory. Each pick is a warp max
// (strict greater, lower id on a tie) then a taken-bit so the next pass skips
// that expert. Thread 0 writes ids and normalized weights.
__global__ void Inkling2RouterFusedTopK(const float* prob, const float* sel,
                                        int* ids, float* weights,
                                        std::uint32_t n_expert,
                                        std::uint32_t n_used, float w_scale,
                                        float norm_eps) {
  __shared__ float s_prob[256];
  __shared__ float s_sel[256];
  const int e = static_cast<int>(threadIdx.x);
  if (e < static_cast<int>(n_expert)) {
    s_prob[e] = prob[e];
    s_sel[e] = sel[e];
  }
  __shared__ int chosen[256];
  __shared__ float wave_sel[8];
  __shared__ int wave_id[8];
  __shared__ unsigned taken_bits[8];
  const int lane = e & 31;
  const int wave = e >> 5;
  const int experts = static_cast<int>(n_expert);
  const int used = static_cast<int>(n_used);
  const int n_waves = (experts + 31) >> 5;
  if (e < n_waves) {
    taken_bits[e] = 0;
  }
  __syncthreads();
  for (int u = 0; u < used; ++u) {
    float my_sel = -3.402823466e+38F;
    int my_id = -1;
    if (e < experts &&
        (taken_bits[e >> 5] & (1u << (e & 31))) == 0u) {
      my_sel = s_sel[e];
      my_id = e;
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float other_sel = __shfl_xor(my_sel, off);
      const int other_id = __shfl_xor(my_id, off);
      const bool other_better =
          other_id >= 0 &&
          (my_id < 0 || other_sel > my_sel ||
           (other_sel == my_sel && other_id < my_id));
      if (other_better) {
        my_sel = other_sel;
        my_id = other_id;
      }
    }
    if (lane == 0) {
      wave_sel[wave] = my_sel;
      wave_id[wave] = my_id;
    }
    __syncthreads();
    if (e == 0) {
      float best_sel = -3.402823466e+38F;
      int best = -1;
      for (int w = 0; w < n_waves; ++w) {
        const int id = wave_id[w];
        const float sel = wave_sel[w];
        if (id >= 0 &&
            (best < 0 || sel > best_sel || (sel == best_sel && id < best))) {
          best_sel = sel;
          best = id;
        }
      }
      chosen[u] = best;
      if (best >= 0) {
        taken_bits[best >> 5] |= 1u << (best & 31);
      }
    }
    __syncthreads();
  }
  if (e == 0) {
    float sum = 0.0F;
    for (int u = 0; u < used; ++u) {
      const float p = s_prob[chosen[u]];
      weights[u] = p;
      ids[u] = chosen[u];
      sum += p;
    }
    const float scale = w_scale / (sum + norm_eps);
    for (int u = 0; u < used; ++u) {
      weights[u] *= scale;
    }
  }
}

// 128 experts, 8 used: one wave of 32 lanes. Lane L holds experts L,
// L+32, L+64 and L+96 in registers. Eight rounds use the same argmax as
// Inkling2RouterFusedTopK (strict greater on sel, lower id on a tie, taken
// experts skipped). Lane 0 then writes ids and weights with that kernel's
// thread-0 formula and order. blockIdx.x is a row; a one-block launch is row 0.
__global__ void Inkling2RouterFusedTopKWave(const float* prob, const float* sel,
                                            int* ids, float* weights,
                                            std::uint32_t n_expert,
                                            std::uint32_t n_used, float w_scale,
                                            float norm_eps) {
  const int lane = static_cast<int>(threadIdx.x);
  if (n_expert != 128u || n_used != 8u || lane >= 32) {
    return;
  }
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  prob += row * 128u;
  sel += row * 128u;
  ids += row * 8u;
  weights += row * 8u;

  const float s0 = sel[lane];
  const float s1 = sel[lane + 32];
  const float s2 = sel[lane + 64];
  const float s3 = sel[lane + 96];
  unsigned taken = 0u;
  int chosen[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    chosen[u] = -1;
  }

#pragma unroll
  for (int u = 0; u < 8; ++u) {
    float my_sel = -3.402823466e+38F;
    int my_id = -1;
    if ((taken & 1u) == 0u) {
      my_sel = s0;
      my_id = lane;
    }
    if ((taken & 2u) == 0u) {
      const int id = lane + 32;
      if (my_id < 0 || s1 > my_sel || (s1 == my_sel && id < my_id)) {
        my_sel = s1;
        my_id = id;
      }
    }
    if ((taken & 4u) == 0u) {
      const int id = lane + 64;
      if (my_id < 0 || s2 > my_sel || (s2 == my_sel && id < my_id)) {
        my_sel = s2;
        my_id = id;
      }
    }
    if ((taken & 8u) == 0u) {
      const int id = lane + 96;
      if (my_id < 0 || s3 > my_sel || (s3 == my_sel && id < my_id)) {
        my_sel = s3;
        my_id = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float other_sel = __shfl_xor(my_sel, off);
      const int other_id = __shfl_xor(my_id, off);
      const bool other_better =
          other_id >= 0 &&
          (my_id < 0 || other_sel > my_sel ||
           (other_sel == my_sel && other_id < my_id));
      if (other_better) {
        my_sel = other_sel;
        my_id = other_id;
      }
    }
    if (my_id >= 0 && (my_id & 31) == lane) {
      taken |= 1u << (my_id >> 5);
    }
    if (lane == 0) {
      chosen[u] = my_id;
    }
  }
  if (lane == 0) {
    float sum = 0.0F;
    for (int u = 0; u < 8; ++u) {
      const float p = prob[chosen[u]];
      weights[u] = p;
      ids[u] = chosen[u];
      sum += p;
    }
    const float scale = w_scale / (sum + norm_eps);
    for (int u = 0; u < 8; ++u) {
      weights[u] *= scale;
    }
  }
}

// SUPERROC_INK_DECODE_KFAST bit 5: the same one-wave 128x8 selection, but every
// lane loads the four probabilities it owns up front, and lane 0 reads
// prob[chosen] from the owning lane's register with __shfl_sync instead of
// eight dependent global loads. Selection, the u-ascending sum of the chosen
// probabilities, the ids and the final scale are unchanged, so ids and
// weights are bit-identical.
__global__ void Inkling2RouterFusedTopKWaveKF(
    const float* prob, const float* sel, int* ids, float* weights,
    std::uint32_t n_expert, std::uint32_t n_used, float w_scale,
    float norm_eps) {
  const int lane = static_cast<int>(threadIdx.x);
  if (n_expert != 128u || n_used != 8u || lane >= 32) {
    return;
  }
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  prob += row * 128u;
  sel += row * 128u;
  ids += row * 8u;
  weights += row * 8u;

  const float s0 = sel[lane];
  const float s1 = sel[lane + 32];
  const float s2 = sel[lane + 64];
  const float s3 = sel[lane + 96];
  const float p0 = prob[lane];
  const float p1 = prob[lane + 32];
  const float p2 = prob[lane + 64];
  const float p3 = prob[lane + 96];
  unsigned taken = 0u;
  int chosen[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    chosen[u] = -1;
  }

#pragma unroll
  for (int u = 0; u < 8; ++u) {
    float my_sel = -3.402823466e+38F;
    int my_id = -1;
    if ((taken & 1u) == 0u) {
      my_sel = s0;
      my_id = lane;
    }
    if ((taken & 2u) == 0u) {
      const int id = lane + 32;
      if (my_id < 0 || s1 > my_sel || (s1 == my_sel && id < my_id)) {
        my_sel = s1;
        my_id = id;
      }
    }
    if ((taken & 4u) == 0u) {
      const int id = lane + 64;
      if (my_id < 0 || s2 > my_sel || (s2 == my_sel && id < my_id)) {
        my_sel = s2;
        my_id = id;
      }
    }
    if ((taken & 8u) == 0u) {
      const int id = lane + 96;
      if (my_id < 0 || s3 > my_sel || (s3 == my_sel && id < my_id)) {
        my_sel = s3;
        my_id = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float other_sel = __shfl_xor(my_sel, off);
      const int other_id = __shfl_xor(my_id, off);
      const bool other_better =
          other_id >= 0 &&
          (my_id < 0 || other_sel > my_sel ||
           (other_sel == my_sel && other_id < my_id));
      if (other_better) {
        my_sel = other_sel;
        my_id = other_id;
      }
    }
    if (my_id >= 0 && (my_id & 31) == lane) {
      taken |= 1u << (my_id >> 5);
    }
    // my_id is uniform across the warp after the reduction; keep it on every
    // lane so the chosen-expert probability can be shuffled from its owner.
    chosen[u] = my_id;
  }
  float sum = 0.0F;
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int group = chosen[u] >> 5;
    float pv = group == 0 ? p0 : (group == 1 ? p1 : (group == 2 ? p2 : p3));
    pv = __shfl_sync(0xffffffffffffffffULL, pv, chosen[u] & 31);
    if (lane == 0) {
      weights[u] = pv;
      ids[u] = chosen[u];
      sum += pv;
    }
  }
  if (lane == 0) {
    const float scale = w_scale / (sum + norm_eps);
    for (int u = 0; u < 8; ++u) {
      weights[u] *= scale;
    }
  }
}

int DeviceWave() {
  static const int wave = [] {
    int value = 0;
    if (hipDeviceGetAttribute(&value, hipDeviceAttributeWarpSize, 0) !=
            hipSuccess ||
        (value != 32 && value != 64)) {
      return 0;
    }
    return value;
  }();
  return wave;
}

struct CaptureState {
  bool active = false;
  int tag = 0;
  int capacity = 0;
  int count = 0;
  int overflow = 0;
  int shape_mismatch = 0;
  int bench_n = 0;
  std::uint32_t k = 0;
  std::uint32_t n_expert = 0;
  std::uint32_t n_used = 0;
  float w_scale = 0.0F;
  float norm_eps = 0.0F;
  InkRouterCapturedCall* calls = nullptr;
  int* d_ids = nullptr;
  float* d_w = nullptr;
  float* bench_x = nullptr;
  const float* bench_gate[kBenchSlots]{};
  const float* bench_bias[kBenchSlots]{};
  hipStream_t stream = nullptr;
};

CaptureState& Capture() {
  static CaptureState state;
  return state;
}

void FreeCapture(CaptureState& state) {
  if (state.calls != nullptr) {
    HIP_CHECK(hipHostFree(state.calls));
    state.calls = nullptr;
  }
  if (state.d_ids != nullptr) {
    HIP_CHECK(hipFree(state.d_ids));
    state.d_ids = nullptr;
  }
  if (state.d_w != nullptr) {
    HIP_CHECK(hipFree(state.d_w));
    state.d_w = nullptr;
  }
  if (state.bench_x != nullptr) {
    HIP_CHECK(hipFree(state.bench_x));
    state.bench_x = nullptr;
  }
  state = CaptureState{};
}

int TopKThreads(std::uint32_t n_expert) {
  const unsigned waves = (n_expert + 31u) >> 5;
  const unsigned threads = waves << 5;
  return static_cast<int>(threads > 256u ? 256u : threads);
}

// Production path. 128 x 8 is one wave. The bit check launches the wide
// kernel itself so it still has today's thread-0 code to compare against.
void LaunchInkling2RouterTopK(const float* prob, const float* sel, int* ids,
                              float* weights, std::uint32_t n_expert,
                              std::uint32_t n_used, float w_scale,
                              float norm_eps, hipStream_t stream) {
  if (n_expert == 128u && n_used == 8u) {
    if (Inkling2DecodeKfast(5)) {
      Inkling2RouterFusedTopKWaveKF<<<1, 32, 0, stream>>>(
          prob, sel, ids, weights, n_expert, n_used, w_scale, norm_eps);
    } else {
      Inkling2RouterFusedTopKWave<<<1, 32, 0, stream>>>(
          prob, sel, ids, weights, n_expert, n_used, w_scale, norm_eps);
    }
  } else {
    Inkling2RouterFusedTopK<<<1, TopKThreads(n_expert), 0, stream>>>(
        prob, sel, ids, weights, n_expert, n_used, w_scale, norm_eps);
  }
}

// Rows top-k, 128 experts and 8 used: the one-wave kernel with
// blockIdx.y = row. Grid (1, rows); block (0, r) is row r, with the same
// lane -> expert map, the same argmax and the same thread-0 write order.
// Score tables advance by 128 floats per row; ids/weights by out_stride
// elements per row.
__global__ void Inkling2RouterFusedTopKWaveRows(
    const float* prob, const float* sel, int* ids, float* weights,
    std::uint32_t n_expert, std::uint32_t n_used, float w_scale,
    float norm_eps, std::uint32_t out_stride) {
  const int lane = static_cast<int>(threadIdx.x);
  if (n_expert != 128u || n_used != 8u || lane >= 32) {
    return;
  }
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  prob += row * 128u;
  sel += row * 128u;
  ids += row * out_stride;
  weights += row * out_stride;

  const float s0 = sel[lane];
  const float s1 = sel[lane + 32];
  const float s2 = sel[lane + 64];
  const float s3 = sel[lane + 96];
  unsigned taken = 0u;
  int chosen[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    chosen[u] = -1;
  }

#pragma unroll
  for (int u = 0; u < 8; ++u) {
    float my_sel = -3.402823466e+38F;
    int my_id = -1;
    if ((taken & 1u) == 0u) {
      my_sel = s0;
      my_id = lane;
    }
    if ((taken & 2u) == 0u) {
      const int id = lane + 32;
      if (my_id < 0 || s1 > my_sel || (s1 == my_sel && id < my_id)) {
        my_sel = s1;
        my_id = id;
      }
    }
    if ((taken & 4u) == 0u) {
      const int id = lane + 64;
      if (my_id < 0 || s2 > my_sel || (s2 == my_sel && id < my_id)) {
        my_sel = s2;
        my_id = id;
      }
    }
    if ((taken & 8u) == 0u) {
      const int id = lane + 96;
      if (my_id < 0 || s3 > my_sel || (s3 == my_sel && id < my_id)) {
        my_sel = s3;
        my_id = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float other_sel = __shfl_xor(my_sel, off);
      const int other_id = __shfl_xor(my_id, off);
      const bool other_better =
          other_id >= 0 &&
          (my_id < 0 || other_sel > my_sel ||
           (other_sel == my_sel && other_id < my_id));
      if (other_better) {
        my_sel = other_sel;
        my_id = other_id;
      }
    }
    if (my_id >= 0 && (my_id & 31) == lane) {
      taken |= 1u << (my_id >> 5);
    }
    if (lane == 0) {
      chosen[u] = my_id;
    }
  }
  if (lane == 0) {
    float sum = 0.0F;
    for (int u = 0; u < 8; ++u) {
      const float p = prob[chosen[u]];
      weights[u] = p;
      ids[u] = chosen[u];
      sum += p;
    }
    const float scale = w_scale / (sum + norm_eps);
    for (int u = 0; u < 8; ++u) {
      weights[u] *= scale;
    }
  }
}

// Rows top-k, every other shape: the wide kernel with blockIdx.y = row.
// Grid (1, rows) with per-block shared score tables; block (0, r) is row r,
// with the same per-lane map, the same warp max plus taken-bit passes and
// the same thread-0 write order. Score tables advance by n_expert floats
// per row; ids/weights by out_stride elements per row.
__global__ void Inkling2RouterFusedTopKRows(
    const float* prob, const float* sel, int* ids, float* weights,
    std::uint32_t n_expert, std::uint32_t n_used, float w_scale,
    float norm_eps, std::uint32_t out_stride) {
  __shared__ float s_prob[256];
  __shared__ float s_sel[256];
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  prob += row * n_expert;
  sel += row * n_expert;
  ids += row * out_stride;
  weights += row * out_stride;
  const int e = static_cast<int>(threadIdx.x);
  if (e < static_cast<int>(n_expert)) {
    s_prob[e] = prob[e];
    s_sel[e] = sel[e];
  }
  __shared__ int chosen[256];
  __shared__ float wave_sel[8];
  __shared__ int wave_id[8];
  __shared__ unsigned taken_bits[8];
  const int lane = e & 31;
  const int wave = e >> 5;
  const int experts = static_cast<int>(n_expert);
  const int used = static_cast<int>(n_used);
  const int n_waves = (experts + 31) >> 5;
  if (e < n_waves) {
    taken_bits[e] = 0;
  }
  __syncthreads();
  for (int u = 0; u < used; ++u) {
    float my_sel = -3.402823466e+38F;
    int my_id = -1;
    if (e < experts &&
        (taken_bits[e >> 5] & (1u << (e & 31))) == 0u) {
      my_sel = s_sel[e];
      my_id = e;
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float other_sel = __shfl_xor(my_sel, off);
      const int other_id = __shfl_xor(my_id, off);
      const bool other_better =
          other_id >= 0 &&
          (my_id < 0 || other_sel > my_sel ||
           (other_sel == my_sel && other_id < my_id));
      if (other_better) {
        my_sel = other_sel;
        my_id = other_id;
      }
    }
    if (lane == 0) {
      wave_sel[wave] = my_sel;
      wave_id[wave] = my_id;
    }
    __syncthreads();
    if (e == 0) {
      float best_sel = -3.402823466e+38F;
      int best = -1;
      for (int w = 0; w < n_waves; ++w) {
        const int id = wave_id[w];
        const float sel = wave_sel[w];
        if (id >= 0 &&
            (best < 0 || sel > best_sel || (sel == best_sel && id < best))) {
          best_sel = sel;
          best = id;
        }
      }
      chosen[u] = best;
      if (best >= 0) {
        taken_bits[best >> 5] |= 1u << (best & 31);
      }
    }
    __syncthreads();
  }
  if (e == 0) {
    float sum = 0.0F;
    for (int u = 0; u < used; ++u) {
      const float p = s_prob[chosen[u]];
      weights[u] = p;
      ids[u] = chosen[u];
      sum += p;
    }
    const float scale = w_scale / (sum + norm_eps);
    for (int u = 0; u < used; ++u) {
      weights[u] *= scale;
    }
  }
}

void LaunchInkling2RouterTopKRows(const float* prob, const float* sel,
                                  int* ids, float* weights,
                                  std::uint32_t n_expert, std::uint32_t n_used,
                                  float w_scale, float norm_eps,
                                  std::uint32_t rows,
                                  std::uint32_t out_stride,
                                  hipStream_t stream) {
  const dim3 grid(1, rows, 1);
  if (n_expert == 128u && n_used == 8u) {
    Inkling2RouterFusedTopKWaveRows<<<grid, 32, 0, stream>>>(
        prob, sel, ids, weights, n_expert, n_used, w_scale, norm_eps,
        out_stride);
  } else {
    Inkling2RouterFusedTopKRows<<<grid, TopKThreads(n_expert), 0, stream>>>(
        prob, sel, ids, weights, n_expert, n_used, w_scale, norm_eps,
        out_stride);
  }
}

}  // namespace

void LaunchInkling2MoeRouteFused(const float* x, const float* gate_inp,
                                 const float* bias, int* ids, float* weights,
                                 std::uint32_t k, std::uint32_t n_expert,
                                 std::uint32_t n_used, float w_scale,
                                 float norm_eps, hipStream_t stream) {
  Inkling2RouterCheckShape(n_expert, n_used);
  const int wave = DeviceWave();
  if (wave == 0) {
    throw std::runtime_error(
        "inkling2 router: device wave size is not 32 or 64");
  }
  // gfx1151 is wave 32. A 64-wide shuffle is a different kernel; this box
  // never takes that path. Refuse it instead of launching a partial wave.
  if (wave != 32) {
    throw std::runtime_error(
        "inkling2 router: fused kernel is built for wave 32");
  }
  EnsureScores(stream);
  ScoreScratch& scratch = Scores();
  // Two kernels, one stream: the second starts only after the GEMV writes
  // are visible. One thread-fence per expert was most of the previous cost.
  InkLaunchRouterGemv(x, gate_inp, bias, scratch.prob, scratch.sel, k,
                      n_expert, stream);
  // 128 experts and 8 used: one wave. Every other shape stays wide.
  LaunchInkling2RouterTopK(scratch.prob, scratch.sel, ids, weights, n_expert,
                           n_used, w_scale, norm_eps, stream);
  CheckLaunch("Inkling2RouterFusedGemv");
}

void LaunchInkling2RouterFusedRows(const float* x, const float* gate_inp,
                                   const float* bias, int* ids, float* weights,
                                   std::uint32_t k, std::uint32_t n_expert,
                                   std::uint32_t n_used, float w_scale,
                                   float norm_eps, std::uint32_t rows,
                                   std::uint32_t x_stride,
                                   std::uint32_t out_stride,
                                   hipStream_t stream) {
  Inkling2RouterCheckShape(n_expert, n_used);
  if (rows == 0 || rows > 8) {
    throw std::runtime_error(
        "inkling2 router rows: rows " + std::to_string(rows) +
        " outside 1..8");
  }
  const int wave = DeviceWave();
  if (wave == 0) {
    throw std::runtime_error(
        "inkling2 router: device wave size is not 32 or 64");
  }
  // gfx1151 is wave 32. A 64-wide shuffle is a different kernel; this box
  // never takes that path. Refuse it instead of launching a partial wave.
  if (wave != 32) {
    throw std::runtime_error(
        "inkling2 router: fused kernel is built for wave 32");
  }
  EnsureScoresRows(stream, static_cast<std::size_t>(rows) * n_expert);
  ScoreScratch& scratch = Scores();
  // Two kernels, one stream: the second starts only after the GEMV writes
  // are visible. Row r reads x[r * x_stride] and writes scores, ids and
  // weights for row r.
  InkLaunchRouterGemvRows(x, gate_inp, bias, scratch.prob, scratch.sel, k,
                          n_expert, rows, x_stride, stream);
  // 128 experts and 8 used: one wave per row. Every other shape stays wide.
  LaunchInkling2RouterTopKRows(scratch.prob, scratch.sel, ids, weights,
                               n_expert, n_used, w_scale, norm_eps, rows,
                               out_stride, stream);
  CheckLaunch("Inkling2RouterFusedGemvRows");
}

void Inkling2RouterFusedScorePtrs(const float** prob, const float** sel) {
  ScoreScratch& scratch = Scores();
  if (prob != nullptr) {
    *prob = scratch.prob;
  }
  if (sel != nullptr) {
    *sel = scratch.sel;
  }
}

void Inkling2RouterCaptureBegin(int capacity) {
  if (capacity < 1) {
    throw std::runtime_error("inkling2 router capture: capacity < 1");
  }
  CaptureState& state = Capture();
  if (state.calls != nullptr || state.d_ids != nullptr) {
    FreeCapture(state);
  }
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&state.calls),
                          static_cast<std::size_t>(capacity) *
                              sizeof(InkRouterCapturedCall)));
  HIP_CHECK(hipMalloc(&state.d_ids, kCaptureUsed * sizeof(int)));
  HIP_CHECK(hipMalloc(&state.d_w, kCaptureUsed * sizeof(float)));
  std::memset(state.calls, 0,
              static_cast<std::size_t>(capacity) * sizeof(InkRouterCapturedCall));
  state.capacity = capacity;
  state.active = true;
  state.count = 0;
  state.overflow = 0;
  state.shape_mismatch = 0;
  state.bench_n = 0;
  state.tag = 0;
}

void Inkling2RouterCaptureSetTag(int tag) { Capture().tag = tag; }

bool Inkling2RouterCaptureActive() { return Capture().active; }

void Inkling2RouterCaptureRecord(const float* x, const float* gate_inp,
                                 const float* bias, const int* ids,
                                 const float* weights, std::uint32_t k,
                                 std::uint32_t n_expert, std::uint32_t n_used,
                                 float w_scale, float norm_eps, int slot,
                                 hipStream_t stream) {
  CaptureState& state = Capture();
  if (!state.active) {
    return;
  }
  if (Inkling2RouterFusedEnabled()) {
    throw std::runtime_error(
        "inkling2 router capture requires SUPERROC_INK_ROUTER_FUSED=0");
  }
  if (n_used > static_cast<std::uint32_t>(kCaptureUsed)) {
    throw std::runtime_error(
        "inkling2 router capture: n_used exceeds 8");
  }
  state.stream = stream;
  if (state.count == 0 && state.bench_n == 0 && state.shape_mismatch == 0 &&
      state.k == 0) {
    state.k = k;
    state.n_expert = n_expert;
    state.n_used = n_used;
    state.w_scale = w_scale;
    state.norm_eps = norm_eps;
    HIP_CHECK(hipMalloc(&state.bench_x, static_cast<std::size_t>(kBenchSlots) *
                                            k * sizeof(float)));
  } else if (k != state.k || n_expert != state.n_expert ||
             n_used != state.n_used || w_scale != state.w_scale ||
             norm_eps != state.norm_eps) {
    state.shape_mismatch += 1;
    return;
  }
  if (state.bench_n < kBenchSlots) {
    HIP_CHECK(hipMemcpyAsync(
        state.bench_x + static_cast<std::size_t>(state.bench_n) * k, x,
        static_cast<std::size_t>(k) * sizeof(float), hipMemcpyDeviceToDevice,
        stream));
    state.bench_gate[state.bench_n] = gate_inp;
    state.bench_bias[state.bench_n] = bias;
    state.bench_n += 1;
  }
  if (state.count >= state.capacity) {
    state.overflow = 1;
    return;
  }
  const int index = state.count;
  state.count += 1;
  state.calls[index].tag = state.tag;
  state.calls[index].slot = slot;
  HIP_CHECK(hipMemcpyAsync(state.calls[index].ids_ref, ids,
                           static_cast<std::size_t>(n_used) * sizeof(int),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(state.calls[index].w_ref, weights,
                           static_cast<std::size_t>(n_used) * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
  LaunchInkling2MoeRouteFused(x, gate_inp, bias, state.d_ids, state.d_w, k,
                              n_expert, n_used, w_scale, norm_eps, stream);
  HIP_CHECK(hipMemcpyAsync(state.calls[index].ids_fused, state.d_ids,
                           static_cast<std::size_t>(n_used) * sizeof(int),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipMemcpyAsync(state.calls[index].w_fused, state.d_w,
                           static_cast<std::size_t>(n_used) * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
}

void Inkling2RouterCaptureEnd(hipStream_t stream) {
  (void)stream;
  CaptureState& state = Capture();
  if (state.count > 0 || state.bench_n > 0) {
    // The decode stream is not public. Device sync covers it.
    HIP_CHECK(hipDeviceSynchronize());
  }
  state.active = false;
}

InkRouterCaptureView Inkling2RouterCaptureView() {
  const CaptureState& state = Capture();
  InkRouterCaptureView view;
  view.count = state.count;
  view.overflow = state.overflow;
  view.shape_mismatch = state.shape_mismatch;
  view.bench_n = state.bench_n;
  view.k = state.k;
  view.n_expert = state.n_expert;
  view.n_used = state.n_used;
  view.w_scale = state.w_scale;
  view.norm_eps = state.norm_eps;
  view.calls = state.calls;
  return view;
}

bool Inkling2RouterBench(int n, int trials, InkRouterBenchResult* out,
                         hipStream_t stream) {
  CaptureState& state = Capture();
  if (out == nullptr || n < 1 || n > state.bench_n || n > kBenchSlots ||
      trials < 1 || trials > 8) {
    return false;
  }
  int* ids = nullptr;
  float* weights = nullptr;
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  HIP_CHECK(hipMalloc(&ids, kCaptureUsed * sizeof(int)));
  HIP_CHECK(hipMalloc(&weights, kCaptureUsed * sizeof(float)));
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  out->n = n;
  out->trials = trials;
  auto launch_fused = [&] {
    for (int i = 0; i < n; ++i) {
      LaunchInkling2MoeRouteFused(
          state.bench_x + static_cast<std::size_t>(i) * state.k,
          state.bench_gate[i], state.bench_bias[i], ids, weights, state.k,
          state.n_expert, state.n_used, state.w_scale, state.norm_eps, stream);
    }
  };
  auto launch_ref = [&] {
    for (int i = 0; i < n; ++i) {
      LaunchInkling2MoeRoute(
          state.bench_x + static_cast<std::size_t>(i) * state.k,
          state.bench_gate[i], state.bench_bias[i], ids, weights, state.k,
          state.n_expert, state.n_used, state.w_scale, state.norm_eps, stream);
    }
  };
  for (int warm = 0; warm < 2; ++warm) {
    launch_fused();
    launch_ref();
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  {
    ScoreScratch& scratch = Scores();
    auto elapsed = [&](auto&& body) {
      HIP_CHECK(hipEventRecord(start, stream));
      body();
      HIP_CHECK(hipEventRecord(stop, stream));
      HIP_CHECK(hipEventSynchronize(stop));
      float ms = 0.0F;
      HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
      return static_cast<double>(ms);
    };
    const double gemv_ms = elapsed([&] {
      for (int i = 0; i < n; ++i) {
        InkLaunchRouterGemv(
            state.bench_x + static_cast<std::size_t>(i) * state.k,
            state.bench_gate[i], state.bench_bias[i], scratch.prob, scratch.sel,
            state.k, state.n_expert, stream);
      }
    });
    const double topk_ms = elapsed([&] {
      for (int i = 0; i < n; ++i) {
        LaunchInkling2RouterTopK(scratch.prob, scratch.sel, ids, weights,
                                 state.n_expert, state.n_used, state.w_scale,
                                 state.norm_eps, stream);
      }
    });
    std::printf("INKFUSE_U2A SPLIT n=%d gemv_ms=%.4f topk_ms=%.4f\n", n,
                gemv_ms, topk_ms);
    std::fflush(stdout);
  }
  for (int trial = 0; trial < trials; ++trial) {
    HIP_CHECK(hipEventRecord(start, stream));
    launch_fused();
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    out->fused_ms[trial] = static_cast<double>(ms);
    HIP_CHECK(hipEventRecord(start, stream));
    launch_ref();
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    out->ref_ms[trial] = static_cast<double>(ms);
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(ids));
  HIP_CHECK(hipFree(weights));
  return true;
}

namespace {

double MedianPair(double* samples, int n, double* lo, double* hi, double* min_v,
                  double* max_v) {
  std::sort(samples, samples + n);
  *min_v = samples[0];
  *max_v = samples[n - 1];
  *lo = samples[n / 2 - 1];
  *hi = samples[n / 2];
  return 0.5 * (*lo + *hi);
}

}  // namespace

bool Inkling2RouterKernelBench(hipStream_t stream,
                               InkRouterKernelBenchResult* out) {
  if (out == nullptr) {
    return false;
  }
  const int wave = DeviceWave();
  if (wave != 32) {
    throw std::runtime_error(
        "inkling2 router: fused kernel is built for wave 32");
  }
  constexpr std::uint32_t k = 2304;
  constexpr std::uint32_t n_expert = 128;
  constexpr std::uint32_t n_used = 8;
  constexpr float w_scale = 8.0F;
  constexpr float norm_eps = 1.0e-20F;
  constexpr int kLaunches = 200;
  constexpr int kWarmup = 10;
  constexpr double kGemvBytes = 1179648.0;
  static_assert(static_cast<unsigned>(n_expert) * static_cast<unsigned>(k) *
                        static_cast<unsigned>(sizeof(float)) ==
                    1179648u,
                "K1 gemv byte count");

  float* x = nullptr;
  float* gate = nullptr;
  float* bias = nullptr;
  float* prob = nullptr;
  float* sel = nullptr;
  int* ids = nullptr;
  float* weights = nullptr;
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  HIP_CHECK(hipMalloc(&x, static_cast<std::size_t>(k) * sizeof(float)));
  HIP_CHECK(hipMalloc(&gate, static_cast<std::size_t>(n_expert) * k * sizeof(float)));
  HIP_CHECK(hipMalloc(&bias, static_cast<std::size_t>(n_expert) * sizeof(float)));
  HIP_CHECK(hipMalloc(&prob, static_cast<std::size_t>(n_expert) * sizeof(float)));
  HIP_CHECK(hipMalloc(&sel, static_cast<std::size_t>(n_expert) * sizeof(float)));
  HIP_CHECK(hipMalloc(&ids, static_cast<std::size_t>(n_used) * sizeof(int)));
  HIP_CHECK(hipMalloc(&weights, static_cast<std::size_t>(n_used) * sizeof(float)));
  HIP_CHECK(hipMemset(x, 0, static_cast<std::size_t>(k) * sizeof(float)));
  HIP_CHECK(hipMemset(gate, 0, static_cast<std::size_t>(n_expert) * k * sizeof(float)));
  HIP_CHECK(hipMemset(bias, 0, static_cast<std::size_t>(n_expert) * sizeof(float)));
  HIP_CHECK(hipMemset(prob, 0, static_cast<std::size_t>(n_expert) * sizeof(float)));
  HIP_CHECK(hipMemset(sel, 0, static_cast<std::size_t>(n_expert) * sizeof(float)));
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));

  auto time_one = [&](auto&& launch) {
    HIP_CHECK(hipEventRecord(start, stream));
    launch();
    HIP_CHECK(hipEventRecord(stop, stream));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    return static_cast<double>(ms) * 1000.0;
  };
  auto launch_gemv = [&] {
    InkLaunchRouterGemv(x, gate, bias, prob, sel, k, n_expert, stream);
  };
  auto launch_topk = [&] {
    LaunchInkling2RouterTopK(prob, sel, ids, weights, n_expert, n_used, w_scale,
                             norm_eps, stream);
  };
  for (int i = 0; i < kWarmup; ++i) {
    launch_gemv();
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  CheckLaunch("Inkling2RouterKernelBenchGemv");
  double gemv_samples[kLaunches];
  for (int i = 0; i < kLaunches; ++i) {
    gemv_samples[i] = time_one(launch_gemv);
  }
  for (int i = 0; i < kWarmup; ++i) {
    launch_topk();
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  CheckLaunch("Inkling2RouterKernelBenchTopK");
  double topk_samples[kLaunches];
  for (int i = 0; i < kLaunches; ++i) {
    topk_samples[i] = time_one(launch_topk);
  }

  *out = InkRouterKernelBenchResult{};
  out->launches = kLaunches;
  out->gemv_us = MedianPair(gemv_samples, kLaunches, &out->gemv_us_lo,
                            &out->gemv_us_hi, &out->gemv_us_min,
                            &out->gemv_us_max);
  out->topk_us = MedianPair(topk_samples, kLaunches, &out->topk_us_lo,
                            &out->topk_us_hi, &out->topk_us_min,
                            &out->topk_us_max);
  if (out->gemv_us > 0.0) {
    out->gemv_gbps = kGemvBytes / out->gemv_us / 1000.0;
  }
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(weights));
  HIP_CHECK(hipFree(ids));
  HIP_CHECK(hipFree(sel));
  HIP_CHECK(hipFree(prob));
  HIP_CHECK(hipFree(bias));
  HIP_CHECK(hipFree(gate));
  HIP_CHECK(hipFree(x));
  return out->gemv_us > 0.0 && out->topk_us > 0.0;
}

bool Inkling2RouterTopKSameBits(hipStream_t stream,
                                InkRouterTopKBitsResult* out) {
  if (out == nullptr) {
    return false;
  }
  *out = InkRouterTopKBitsResult{};
  constexpr int kRows = 10000;
  constexpr int kExperts = 128;
  constexpr int kUsed = 8;
  constexpr float kScale = 8.0F;
  constexpr float kEps = 1.0e-20F;
  std::vector<float> h_prob(static_cast<std::size_t>(kRows) * kExperts);
  std::vector<float> h_sel(h_prob.size());
  std::mt19937 rng(20261122u);
  std::uniform_real_distribution<float> sel_dist(-4.0F, 4.0F);
  std::uniform_real_distribution<float> prob_dist(1.0e-3F, 1.0F);
  for (float& value : h_sel) {
    value = sel_dist(rng);
  }
  for (float& value : h_prob) {
    value = prob_dist(rng);
  }
  // Row 0: every sel equal, so each round takes the lowest remaining id.
  // Row 1: sel = e % 4, so the eight lowest ids with sel 3 win.
  // Row 2: experts 5 and 100 tie above the rest, so 5 wins and then 100.
  // Rows 3..9999 stay uniform. Pure uniform floats almost never compare equal.
  for (int e = 0; e < kExperts; ++e) {
    h_sel[static_cast<std::size_t>(e)] = 0.5F;
    h_prob[static_cast<std::size_t>(e)] =
        static_cast<float>(e + 1) * 1.0e-3F;
  }
  {
    float* sel = h_sel.data() + kExperts;
    float* prob = h_prob.data() + kExperts;
    for (int e = 0; e < kExperts; ++e) {
      sel[e] = static_cast<float>(e % 4);
      prob[e] = 0.01F + static_cast<float>((e * 17) % 113) * 1.0e-3F;
    }
  }
  {
    float* sel = h_sel.data() + 2 * kExperts;
    float* prob = h_prob.data() + 2 * kExperts;
    for (int e = 0; e < kExperts; ++e) {
      sel[e] = 0.0F;
      prob[e] = 0.1F + static_cast<float>(e) * 1.0e-4F;
    }
    sel[5] = 10.0F;
    sel[100] = 10.0F;
  }

  struct GpuFree {
    void* p = nullptr;
    ~GpuFree() {
      if (p != nullptr) {
        (void)hipFree(p);
      }
    }
  };
  const std::size_t score_bytes = h_prob.size() * sizeof(float);
  const std::size_t id_bytes =
      static_cast<std::size_t>(kRows) * kUsed * sizeof(int);
  const std::size_t w_bytes =
      static_cast<std::size_t>(kRows) * kUsed * sizeof(float);
  GpuFree d_prob, d_sel, d_ids_wide, d_ids_wave, d_w_wide, d_w_wave;
  HIP_CHECK(hipMalloc(&d_prob.p, score_bytes));
  HIP_CHECK(hipMalloc(&d_sel.p, score_bytes));
  HIP_CHECK(hipMalloc(&d_ids_wide.p, id_bytes));
  HIP_CHECK(hipMalloc(&d_ids_wave.p, id_bytes));
  HIP_CHECK(hipMalloc(&d_w_wide.p, w_bytes));
  HIP_CHECK(hipMalloc(&d_w_wave.p, w_bytes));
  HIP_CHECK(hipMemcpy(d_prob.p, h_prob.data(), score_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_sel.p, h_sel.data(), score_bytes, hipMemcpyHostToDevice));

  float* prob = static_cast<float*>(d_prob.p);
  float* sel = static_cast<float*>(d_sel.p);
  int* ids_wide = static_cast<int*>(d_ids_wide.p);
  int* ids_wave = static_cast<int*>(d_ids_wave.p);
  float* w_wide = static_cast<float*>(d_w_wide.p);
  float* w_wave = static_cast<float*>(d_w_wave.p);
  // Direct launch of today's kernel. The production helper would take the
  // one-wave path at this shape, which is the kernel under test.
  for (int row = 0; row < kRows; ++row) {
    const std::size_t off_e = static_cast<std::size_t>(row) * kExperts;
    const std::size_t off_u = static_cast<std::size_t>(row) * kUsed;
    Inkling2RouterFusedTopK<<<1, TopKThreads(kExperts), 0, stream>>>(
        prob + off_e, sel + off_e, ids_wide + off_u, w_wide + off_u, kExperts,
        kUsed, kScale, kEps);
  }
  Inkling2RouterFusedTopKWave<<<kRows, 32, 0, stream>>>(
      prob, sel, ids_wave, w_wave, kExperts, kUsed, kScale, kEps);
  HIP_CHECK(hipStreamSynchronize(stream));
  CheckLaunch("Inkling2RouterTopKSameBits");

  std::vector<int> h_ids_wide(static_cast<std::size_t>(kRows) * kUsed);
  std::vector<int> h_ids_wave(h_ids_wide.size());
  std::vector<float> h_w_wide(static_cast<std::size_t>(kRows) * kUsed);
  std::vector<float> h_w_wave(h_w_wide.size());
  HIP_CHECK(hipMemcpy(h_ids_wide.data(), ids_wide, id_bytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(h_ids_wave.data(), ids_wave, id_bytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(h_w_wide.data(), w_wide, w_bytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(h_w_wave.data(), w_wave, w_bytes, hipMemcpyDeviceToHost));

  auto bits_of = [](float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  };
  int first_row = -1;
  for (int row = 0; row < kRows; ++row) {
    const std::size_t base = static_cast<std::size_t>(row) * kUsed;
    for (int u = 0; u < kUsed; ++u) {
      const std::size_t i = base + static_cast<std::size_t>(u);
      const bool id_diff = h_ids_wide[i] != h_ids_wave[i];
      const std::uint32_t w_old = bits_of(h_w_wide[i]);
      const std::uint32_t w_new = bits_of(h_w_wave[i]);
      const bool bit_diff = w_old != w_new;
      if (id_diff) {
        out->id_mismatch += 1;
      }
      if (bit_diff) {
        out->bit_mismatch += 1;
      }
      if (first_row < 0 && (id_diff || bit_diff)) {
        first_row = row;
        std::printf(
            "INKPROJ_K4 FIRST row=%d u=%d id_old=%d id_new=%d w_old=%08x "
            "w_new=%08x\n",
            row, u, h_ids_wide[i], h_ids_wave[i], w_old, w_new);
        std::printf("INKPROJ_K4 FIRST ids_old=");
        for (int t = 0; t < kUsed; ++t) {
          std::printf("%s%d", t == 0 ? "" : ",", h_ids_wide[base + static_cast<std::size_t>(t)]);
        }
        std::printf(" ids_new=");
        for (int t = 0; t < kUsed; ++t) {
          std::printf("%s%d", t == 0 ? "" : ",", h_ids_wave[base + static_cast<std::size_t>(t)]);
        }
        std::printf("\n");
      }
    }
  }
  out->rows = kRows;
  std::printf("INKPROJ_K4 rows=%d id_mismatch=%d bit_mismatch=%d\n", out->rows,
              out->id_mismatch, out->bit_mismatch);
  std::fflush(stdout);
  return out->id_mismatch == 0 && out->bit_mismatch == 0;
}

void Inkling2RouterCaptureShutdown() {
  CaptureState& state = Capture();
  FreeCapture(state);
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
