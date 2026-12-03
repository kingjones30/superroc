// raon1_router_batch.hip — the prompt pass's router as one launch per MoE
// block and prompt chunk (SUPERROC_RAON1_PF_ROUTER_BATCH=1). Declared in
// raon1_router_batch.hpp; the engine's only change is the router call site.
//
// One 256-thread workgroup (eight waves) per token row. Phase 1, the scores:
// wave w takes the experts w, w + 8, w + 16, ... and gives every one the
// body of inkling2's Inkling2RouterFusedGemv (inkling2_router_fused.hip
// :141-200) — lane L holds element origin + g * 32 + L, four chunks of
// k / 4 elements, inside a chunk each group of 32 is a five-step xor warp
// sum and the group sums add to `part` in address order, the chunk sums to
// `acc` in chunk order. kGroupsPerStep groups are in flight at once; every
// group keeps its own chain and the `part +=` sequence is the serial chain's,
// so the bits are the serial chain's (instruction overlap, not another
// arithmetic). The sigmoid and the selection bias are the same two
// statements, into shared score tables instead of the global scratch. The
// BF16 shadow of the rows launcher is used the same way: it exists only for
// exact-BF16 weights (Raon's router matrix is), which widen to the same F32
// bits, so the kBf16 body reads half the bytes for the same sums.
// Phase 2, the top-k: inkling2's wide kernel body
// (Inkling2RouterFusedTopKRows, :776-862) on the shared tables — a warp
// argmax per 32 experts, a serial pick over the waves by thread 0, strict
// greater on the biased score and the lower id on a tie, then thread 0's
// u-ascending sum of the chosen probabilities, scale = w_scale / (sum +
// norm_eps) and weights *= scale. Waves past the experts find nothing and
// their table entries are never read. No sum crosses rows.
//
// The k = 2304 register-tile path of the rows GEMV (18 groups per chunk)
// is "the same adds" as the serial chain, so kGroupsPerStep = 2 there
// reproduces it too (the unit test checks it).

#include "src/models/raon1/raon1_router_batch.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/hip_launch_check.hpp"
#include "src/models/inkling2/hip/inkling2_bf16_shadow.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"

namespace superroc::models::raon1::gpu {
namespace {

constexpr int kMaxExperts =
    static_cast<int>(::superroc::hip::kInkling2RouterMaxExperts);
/// Threads per row: eight waves of 32.
constexpr int kWaves = 8;
/// taken_bits / wave entries: one per 32 experts.
constexpr int kMaxWaveGroups = kMaxExperts / 32;
constexpr std::uint32_t kDumpMagic = 0x52544b52u;  // "RTKR"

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

// Widen one BF16 weight (element 0 = low half) back to the same F32 value:
// the shadow only exists for exact-BF16 weights, so this is the F32 bit
// pattern of the weight (inkling2's InkRouterWiden).
__device__ __forceinline__ float RouterWiden(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}

// The score chain of one expert row: inkling2's Inkling2RouterFusedGemv body
// (inkling2_router_fused.hip:161-194), F32 or BF16-shadow weights as the
// rows launcher picks them. `acc += part` runs on every lane here (the xor
// butterfly leaves the same `part` bits on all of them; the original adds on
// lane 0 only and reads it there), so nothing diverges.
template <bool kBf16, int kGroupsPerStep>
__device__ __forceinline__ float RouterExpertScore(
    const float* __restrict__ row, const std::uint16_t* __restrict__ row16,
    const float* __restrict__ x, int k_i, int lane) {
  float acc = 0.0F;
  if (k_i >= 128 && (k_i % 128) == 0) {
    constexpr int kChunks = 4;
    const int chunk = k_i / kChunks;
    for (int c = 0; c < kChunks; ++c) {
      const int origin = c * chunk;
      float part = 0.0F;
      for (int base = 0; base < chunk; base += 32 * kGroupsPerStep) {
        float v[kGroupsPerStep];
#pragma unroll
        for (int g = 0; g < kGroupsPerStep; ++g) {
          const int src = origin + base + g * 32 + lane;
          const float w = kBf16 ? RouterWiden(row16[src]) : row[src];
          v[g] = w * x[src];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
          for (int g = 0; g < kGroupsPerStep; ++g) {
            v[g] += __shfl_xor(v[g], off);
          }
        }
#pragma unroll
        for (int g = 0; g < kGroupsPerStep; ++g) {
          part += v[g];
        }
      }
      acc += part;
    }
  } else if (lane == 0) {
    for (int i = 0; i < k_i; ++i) {
      const float w = kBf16 ? RouterWiden(row16[i]) : row[i];
      acc += w * x[i];
    }
  }
  return acc;
}

// The wide kernel's body on the shared tables (inkling2_router_fused.hip
// :787-861), every thread of the block inside the barriers.
__device__ __forceinline__ void RouterTopKRow(
    const float* s_prob, const float* s_sel, int* ids, float* weights,
    int experts, int used, float w_scale, float norm_eps, int* chosen,
    float* wave_sel, int* wave_id, unsigned* taken_bits) {
  const int e = static_cast<int>(threadIdx.x);
  const int lane = e & 31;
  const int wave = e >> 5;
  const int n_waves = (experts + 31) >> 5;
  if (e < kMaxWaveGroups) {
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

template <bool kBf16, int kGroupsPerStep>
__global__ void raon1_router_batch_kernel(
    const float* __restrict__ x, const float* __restrict__ gate,
    const std::uint16_t* __restrict__ gate16,
    const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float w_scale, float norm_eps,
    std::uint32_t x_stride, std::uint32_t out_stride, int per_wave) {
  __shared__ float s_prob[kMaxExperts];
  __shared__ float s_sel[kMaxExperts];
  __shared__ int chosen[kMaxExperts];
  __shared__ float wave_sel[kMaxWaveGroups];
  __shared__ int wave_id[kMaxWaveGroups];
  __shared__ unsigned taken_bits[kMaxWaveGroups];
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int wave = static_cast<int>(threadIdx.x >> 5);
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const float* xrow = x + row * x_stride;
  const int k_i = static_cast<int>(k);
  const int experts = static_cast<int>(n_expert);

  for (int j = 0; j < per_wave; ++j) {
    const int e = wave + j * kWaves;
    if (e < experts) {
      const float acc = RouterExpertScore<kBf16, kGroupsPerStep>(
          gate + static_cast<std::size_t>(e) * k,
          (gate16 != nullptr ? gate16 + static_cast<std::size_t>(e) * k
                             : nullptr),
          xrow, k_i, lane);
      if (lane == 0) {
        const float p = 1.0F / (1.0F + expf(-acc));
        s_prob[e] = p;
        s_sel[e] = p + (bias != nullptr ? bias[e] : 0.0F);
      }
    }
  }
  __syncthreads();
  RouterTopKRow(s_prob, s_sel, ids + row * out_stride,
                weights + row * out_stride, experts,
                static_cast<int>(n_used), w_scale, norm_eps, chosen, wave_sel,
                wave_id, taken_bits);
}

template <bool kBf16, int kGroupsPerStep>
void LaunchRouterBatch(const float* x, const float* gate,
                       const std::uint16_t* gate16, const float* bias,
                       int* ids, float* weights, std::uint32_t k,
                       std::uint32_t n_expert, std::uint32_t n_used,
                       float w_scale, float norm_eps, std::uint32_t rows,
                       std::uint32_t x_stride, std::uint32_t out_stride,
                       hipStream_t stream) {
  const int per_wave =
      (static_cast<int>(n_expert) + kWaves - 1) / kWaves;
  const dim3 grid(rows, 1, 1);
  const dim3 block(kWaves * 32, 1, 1);
  raon1_router_batch_kernel<kBf16, kGroupsPerStep>
      <<<grid, block, 0, stream>>>(x, gate, gate16, bias, ids, weights, k,
                                   n_expert, n_used, w_scale, norm_eps,
                                   x_stride, out_stride, per_wave);
  SUPERROC_CHECK_LAUNCH("raon1_router_batch_kernel");
}

template <bool kBf16, int kGroupsPerStep>
__global__ void raon1_router_scores_kernel(
    const float* __restrict__ x, const float* __restrict__ gate,
    const std::uint16_t* __restrict__ gate16, float* __restrict__ scores,
    std::uint32_t k, std::uint32_t n_expert, std::uint32_t x_stride,
    std::uint32_t out_stride, int per_wave) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int wave = static_cast<int>(threadIdx.x >> 5);
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const float* xrow = x + row * x_stride;
  const int k_i = static_cast<int>(k);
  const int experts = static_cast<int>(n_expert);

  for (int j = 0; j < per_wave; ++j) {
    const int e = wave + j * kWaves;
    if (e < experts) {
      const float acc = RouterExpertScore<kBf16, kGroupsPerStep>(
          gate + static_cast<std::size_t>(e) * k,
          (gate16 != nullptr ? gate16 + static_cast<std::size_t>(e) * k
                             : nullptr),
          xrow, k_i, lane);
      if (lane == 0) {
        scores[row * out_stride + e] = acc;
      }
    }
  }
}

template <bool kBf16, int kGroupsPerStep>
void LaunchRouterScores(const float* x, const float* gate,
                        const std::uint16_t* gate16, float* scores,
                        std::uint32_t k, std::uint32_t n_expert,
                        std::uint32_t rows, std::uint32_t x_stride,
                        std::uint32_t out_stride, hipStream_t stream) {
  const int per_wave =
      (static_cast<int>(n_expert) + kWaves - 1) / kWaves;
  const dim3 grid(rows, 1, 1);
  const dim3 block(kWaves * 32, 1, 1);
  raon1_router_scores_kernel<kBf16, kGroupsPerStep>
      <<<grid, block, 0, stream>>>(x, gate, gate16, scores, k, n_expert,
                                   x_stride, out_stride, per_wave);
  SUPERROC_CHECK_LAUNCH("raon1_router_scores_kernel");
}

template <bool kBf16>
void LaunchRouterScoresStep(const float* x, const float* gate,
                            const std::uint16_t* gate16, float* scores,
                            std::uint32_t k, std::uint32_t n_expert,
                            std::uint32_t rows, std::uint32_t x_stride,
                            std::uint32_t out_stride, int step,
                            hipStream_t stream) {
  switch (step) {
    case 4:
      LaunchRouterScores<kBf16, 4>(x, gate, gate16, scores, k, n_expert, rows,
                                  x_stride, out_stride, stream);
      break;
    case 2:
      LaunchRouterScores<kBf16, 2>(x, gate, gate16, scores, k, n_expert, rows,
                                  x_stride, out_stride, stream);
      break;
    default:
      LaunchRouterScores<kBf16, 1>(x, gate, gate16, scores, k, n_expert, rows,
                                  x_stride, out_stride, stream);
      break;
  }
}

template <bool kBf16>
void LaunchRouterBatchStep(const float* x, const float* gate,
                           const std::uint16_t* gate16, const float* bias,
                           int* ids, float* weights, std::uint32_t k,
                           std::uint32_t n_expert, std::uint32_t n_used,
                           float w_scale, float norm_eps, std::uint32_t rows,
                           std::uint32_t x_stride, std::uint32_t out_stride,
                           int step, hipStream_t stream) {
  switch (step) {
    case 4:
      LaunchRouterBatch<kBf16, 4>(x, gate, gate16, bias, ids, weights, k,
                                  n_expert, n_used, w_scale, norm_eps, rows,
                                  x_stride, out_stride, stream);
      break;
    case 2:
      LaunchRouterBatch<kBf16, 2>(x, gate, gate16, bias, ids, weights, k,
                                  n_expert, n_used, w_scale, norm_eps, rows,
                                  x_stride, out_stride, stream);
      break;
    default:
      LaunchRouterBatch<kBf16, 1>(x, gate, gate16, bias, ids, weights, k,
                                  n_expert, n_used, w_scale, norm_eps, rows,
                                  x_stride, out_stride, stream);
      break;
  }
}

}  // namespace

bool RouterBatchEnabled() {
  static const bool on = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_ROUTER_BATCH");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return on;
}

void router_batch(const float* x, const float* gate, const float* bias,
                  int* ids, float* weights, std::uint32_t k,
                  std::uint32_t n_expert, std::uint32_t n_used, float w_scale,
                  float norm_eps, std::uint32_t rows, std::uint32_t x_stride,
                  std::uint32_t out_stride, hipStream_t stream) {
  ::superroc::hip::Inkling2RouterCheckShape(n_expert, n_used);
  if (rows == 0) {
    throw std::runtime_error("raon1 router_batch: rows is 0");
  }
  const int wave = DeviceWave();
  if (wave == 0) {
    throw std::runtime_error(
        "raon1 router_batch: device wave size is not 32 or 64");
  }
  // The xor chains are 32 lanes wide (gfx1151 is wave 32).
  if (wave != 32) {
    throw std::runtime_error("raon1 router_batch: built for wave 32");
  }
  // Groups in flight at once: the largest of 4 / 2 that divides the chunk's
  // group count, so every iteration is full; 1 is the serial chain itself.
  const int k_i = static_cast<int>(k);
  int step = 1;
  if (k_i >= 128 && (k_i % 128) == 0) {
    const int groups = (k_i / 4) / 32;
    if (groups % 4 == 0) {
      step = 4;
    } else if (groups % 2 == 0) {
      step = 2;
    }
  }
  // The BF16 shadow of the gate, when every weight is exact BF16 (Raon's
  // router matrix is): half the bytes per row, the same floats.
  const std::uint16_t* gate16 =
      ::superroc::hip::Inkling2Bf16Shadow(gate,
                                          static_cast<std::size_t>(n_expert) *
                                              k,
                                          stream);
  if (gate16 != nullptr) {
    LaunchRouterBatchStep<true>(x, gate, gate16, bias, ids, weights, k,
                                n_expert, n_used, w_scale, norm_eps, rows,
                                x_stride, out_stride, step, stream);
  } else {
    LaunchRouterBatchStep<false>(x, gate, nullptr, bias, ids, weights, k,
                                 n_expert, n_used, w_scale, norm_eps, rows,
                                 x_stride, out_stride, step, stream);
  }
}

void router_scores_today(const float* x, const float* gate, float* scores,
                         std::uint32_t k, std::uint32_t n_expert,
                         std::uint32_t rows, std::uint32_t x_stride,
                         std::uint32_t out_stride, hipStream_t stream) {
  ::superroc::hip::Inkling2RouterCheckShape(n_expert, 1);
  if (rows == 0) {
    throw std::runtime_error("raon1 router_scores_today: rows is 0");
  }
  const int wave = DeviceWave();
  if (wave == 0) {
    throw std::runtime_error(
        "raon1 router_scores_today: device wave size is not 32 or 64");
  }
  if (wave != 32) {
    throw std::runtime_error("raon1 router_scores_today: built for wave 32");
  }
  // The same group-in-flight choice as router_batch, so the dots are the
  // same adds in the same order.
  const int k_i = static_cast<int>(k);
  int step = 1;
  if (k_i >= 128 && (k_i % 128) == 0) {
    const int groups = (k_i / 4) / 32;
    if (groups % 4 == 0) {
      step = 4;
    } else if (groups % 2 == 0) {
      step = 2;
    }
  }
  const std::uint16_t* gate16 =
      ::superroc::hip::Inkling2Bf16Shadow(gate,
                                          static_cast<std::size_t>(n_expert) *
                                              k,
                                          stream);
  if (gate16 != nullptr) {
    LaunchRouterScoresStep<true>(x, gate, gate16, scores, k, n_expert, rows,
                                 x_stride, out_stride, step, stream);
  } else {
    LaunchRouterScoresStep<false>(x, gate, nullptr, scores, k, n_expert, rows,
                                  x_stride, out_stride, step, stream);
  }
}

const char* RouterDumpPath() {
  static const char* path = [] {
    const char* env = std::getenv("SUPERROC_RAON1_ROUTER_DUMP");
    return (env != nullptr && env[0] != '\0') ? env : nullptr;
  }();
  return path;
}

bool RouterDumpAppend(const char* path, std::uint32_t layer,
                      std::uint32_t pos0, const int* ids, const float* weights,
                      std::uint32_t rows, std::uint32_t n_used) {
  if (path == nullptr || ids == nullptr || weights == nullptr || rows == 0 ||
      n_used == 0) {
    return false;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(rows) * n_used;
  std::vector<int> h_ids(count);
  std::vector<float> h_w(count);
  if (hipMemcpy(h_ids.data(), ids, count * sizeof(int),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(h_w.data(), weights, count * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return false;
  }
  FILE* f = std::fopen(path, "ab");
  if (f == nullptr) {
    return false;
  }
  const std::uint32_t head[5] = {kDumpMagic, layer, pos0, rows, n_used};
  bool ok = std::fwrite(head, sizeof(head), 1, f) == 1;
  if (ok) {
    ok = std::fwrite(h_ids.data(), count * sizeof(int), 1, f) == 1;
  }
  if (ok) {
    ok = std::fwrite(h_w.data(), count * sizeof(float), 1, f) == 1;
  }
  ok = (std::fclose(f) == 0) && ok;
  return ok;
}

}  // namespace superroc::models::raon1::gpu
