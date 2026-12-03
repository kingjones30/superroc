// raon1_router_gemm.hip — the prompt pass's router as one GEMM plus one
// top-k launch per MoE block and prompt chunk
// (SUPERROC_RAON1_PF_ROUTER_BATCH=2). Declared in raon1_router_gemm.hpp.
//
// Scores: tokens x 2560 times the gate transposed, as ONE call of the
// prompt pass's pipelined F32 kernel (f32_gemm_s128 with its 32-token tile:
// 128 columns per K stage, staged loads issued before the current dots,
// per-output k-ascending accumulation). Mode 1 instead chains 32-wide warp
// sums per expert row, so the two agree to float noise, not bit-equal.
//
// Top-k: one wave (32 threads, no shared memory) per token row. Lane L owns
// experts L, L + 32, ... and holds their sigmoid probabilities in registers.
// Each pick round takes the lane-local best (strict greater, lowest id on a
// tie), then a wave-wide xor butterfly whose shuffles sit at straight-line
// positions (never inside a ternary or a divergent branch) leaves the global
// best in every lane; lane 0 records it. The weight epilogue is mode 1's
// (RouterTopKRow in raon1_router_batch.hip): the u-ascending sum of the
// chosen probabilities recomputed from the scores, scale = w_scale /
// (sum + norm_eps), weights multiplied by it.

#include "src/models/raon1/raon1_router_gemm.hpp"

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "src/core/hip_launch_check.hpp"
#include "src/models/raon1/raon1_kernels.hpp"

namespace superroc::models::raon1::gpu {
namespace {

/// One wave (32 threads) per token row. `lane` owns experts lane, lane + 32,
// ...; at most 8 per lane (n_expert <= 256, checked by the launcher).
__global__ void router_gemm_topk_kernel(
    const float* __restrict__ scores, const float* __restrict__ bias,
    int* __restrict__ ids, float* __restrict__ weights, std::uint32_t n_expert,
    std::uint32_t n_used, float w_scale, float norm_eps,
    std::uint32_t score_stride, std::uint32_t out_stride) {
  const int lane = static_cast<int>(threadIdx.x);
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  const float* srow = scores + row * score_stride;
  int* orow = ids + row * out_stride;
  float* wrow = weights + row * out_stride;
  const int experts = static_cast<int>(n_expert);
  const int used = static_cast<int>(n_used);

  // The lane's probabilities, indexed by j (expert lane + j * 32).
  float prob[8];
  int owned = 0;
  for (int e = lane; e < experts; e += 32) {
    const float p = 1.0F / (1.0F + expf(-srow[e]));
    prob[owned++] = p;
  }

  int chosen[32];
  for (int u = 0; u < used; ++u) {
    float my_sel = -FLT_MAX;
    int my_id = -1;
    for (int j = 0; j < owned; ++j) {
      const int e = lane + j * 32;
      bool taken = false;
      for (int v = 0; v < u; ++v) {
        if (chosen[v] == e) {
          taken = true;
        }
      }
      if (!taken) {
        const float sel = prob[j] + (bias != nullptr ? bias[e] : 0.0F);
        const bool better = my_id < 0 || sel > my_sel ||
                            (sel == my_sel && e < my_id);
        if (better) {
          my_sel = sel;
          my_id = e;
        }
      }
    }
    // Wave-wide argmax: strict greater, lowest id on a tie. Both shuffles
    // run unconditionally on every lane; only the result update branches.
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
    chosen[u] = my_id;
  }

  // Mode 1's thread-0 epilogue on the same inputs: u-ascending probability
  // sum, then the scale. Recomputed from the scores so the order matches.
  if (lane == 0) {
    float sum = 0.0F;
    for (int u = 0; u < used; ++u) {
      const float p = 1.0F / (1.0F + expf(-srow[chosen[u]]));
      orow[u] = chosen[u];
      wrow[u] = p;
      sum += p;
    }
    const float scale = w_scale / (sum + norm_eps);
    for (int u = 0; u < used; ++u) {
      wrow[u] *= scale;
    }
  }
}

}  // namespace

int RouterBatchMode() {
  static const int mode = [] {
    const char* env = std::getenv("SUPERROC_RAON1_PF_ROUTER_BATCH");
    if (env == nullptr) {
      return 0;
    }
    if (std::strcmp(env, "2") == 0) {
      return 2;
    }
    if (std::strcmp(env, "1") == 0) {
      return 1;
    }
    return 0;
  }();
  return mode;
}

void router_gemm_scores(const float* x, const float* gate, float* scores,
                        std::uint32_t rows, std::uint32_t n_expert,
                        std::uint32_t k, hipStream_t stream) {
  if (rows == 0 || n_expert == 0 || k == 0) {
    throw std::runtime_error("raon1 router_gemm_scores: empty shape");
  }
  if (n_expert > 256) {
    throw std::runtime_error("raon1 router_gemm_scores: n_expert > 256");
  }
  // The pipelined 128-column stage kernel (tile 32); it rejects a K that is
  // not a multiple of 128.
  if (!f32_gemm_s128(x, gate, scores, static_cast<int>(rows),
                     static_cast<int>(n_expert), static_cast<int>(k), 32,
                     stream)) {
    throw std::runtime_error("raon1 router_gemm_scores: f32_gemm_s128 refused");
  }
}

void router_gemm_topk(const float* scores, const float* bias, int* ids,
                      float* weights, std::uint32_t n_expert,
                      std::uint32_t n_used, float w_scale, float norm_eps,
                      std::uint32_t rows, std::uint32_t score_stride,
                      std::uint32_t out_stride, hipStream_t stream) {
  if (rows == 0 || n_expert == 0 || n_used == 0) {
    throw std::runtime_error("raon1 router_gemm_topk: empty shape");
  }
  if (n_expert > 256) {
    throw std::runtime_error("raon1 router_gemm_topk: n_expert > 256");
  }
  if (n_used > 32 || n_used > n_expert) {
    throw std::runtime_error("raon1 router_gemm_topk: bad n_used");
  }
  int wave = 0;
  if (hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, 0) !=
          hipSuccess ||
      wave != 32) {
    throw std::runtime_error("raon1 router_gemm_topk: built for wave 32");
  }
  const dim3 grid(rows, 1, 1);
  const dim3 block(32, 1, 1);
  router_gemm_topk_kernel<<<grid, block, 0, stream>>>(
      scores, bias, ids, weights, n_expert, n_used, w_scale, norm_eps,
      score_stride, out_stride);
  SUPERROC_CHECK_LAUNCH("raon1 router_gemm_topk_kernel");
}

void router_gemm_topk_pass(const float* x, const float* gate,
                           const float* bias, float* scores, int* ids,
                           float* weights, std::uint32_t k,
                           std::uint32_t n_expert, std::uint32_t n_used,
                           float w_scale, float norm_eps, std::uint32_t rows,
                           std::uint32_t x_stride, std::uint32_t out_stride,
                           hipStream_t stream) {
  if (rows == 0) {
    throw std::runtime_error("raon1 router_gemm_topk_pass: rows is 0");
  }
  if (x_stride != k) {
    // The GEMM reads dense rows of k floats; a padded stride would need a
    // gather first.
    throw std::runtime_error("raon1 router_gemm_topk_pass: x_stride != k");
  }
  router_gemm_scores(x, gate, scores, rows, n_expert, k, stream);
  router_gemm_topk(scores, bias, ids, weights, n_expert, n_used, w_scale,
                   norm_eps, rows, n_expert, out_stride, stream);
}

}  // namespace superroc::models::raon1::gpu
