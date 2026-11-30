// Fused Inkling 2 sigmoid router: one kernel per slot does the scores GEMV,
// sigmoid, bias, top-k, normalize and route-scale. Default on.
// SUPERROC_INK_ROUTER_FUSED=0 selects the old kernels. The score buffer is
// kInkling2RouterMaxExperts (256) floats; the launch throws before the kernel
// when n_expert is outside 1..256 or n_used exceeds n_expert, so nothing
// indexes past that buffer.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_ROUTER_FUSED_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_ROUTER_FUSED_HPP_

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "src/models/inkling2/hip/inkling2_kernels.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// Default on. SUPERROC_INK_ROUTER_FUSED=0 selects the old kernels. Read on
/// each call so a test can turn it off before the first decode.
inline bool Inkling2RouterFusedEnabled() {
  const char* env = std::getenv("SUPERROC_INK_ROUTER_FUSED");
  if (env == nullptr || env[0] == '\0') {
    return true;
  }
  return std::strcmp(env, "0") != 0;
}

/// Drop-in for LaunchInkling2MoeRoute. Same sums, same tie-break (lower expert
/// id). Throws the same shape error, and throws if the device wave is not 32
/// or 64.
void LaunchInkling2MoeRouteFused(const float* x, const float* gate_inp,
                                 const float* bias, int* ids, float* weights,
                                 std::uint32_t k, std::uint32_t n_expert,
                                 std::uint32_t n_used, float w_scale,
                                 float norm_eps, hipStream_t stream);

/// R-row (1..8) drop-in for LaunchInkling2MoeRouteFused: one GEMV launch
/// with grid y = row and one top-k launch with grid y = row over the same
/// shared gate/bias. Row r reads x[r * x_stride] and writes ids/weights at
/// row r * out_stride; each row's output is bit-identical to one
/// LaunchInkling2MoeRouteFused call on row r. Throws the same shape and
/// wave errors, plus when rows is outside 1..8.
void LaunchInkling2RouterFusedRows(
    const float* x, const float* gate_inp, const float* bias, int* ids,
    float* weights, std::uint32_t k, std::uint32_t n_expert,
    std::uint32_t n_used, float w_scale, float norm_eps, std::uint32_t rows,
    std::uint32_t x_stride, std::uint32_t out_stride, hipStream_t stream);

/// Test hook: device pointers of the process-global score scratch (row r's
/// scores live at row * n_expert). The rows launcher grows the tables to
/// rows * n_expert; fetch after launching, before any reallocation.
void Inkling2RouterFusedScorePtrs(const float** prob, const float** sel);

/// Host-side record of one route call. ids/weights are length 8; only the
/// first n_used entries are meaningful. Capture supports n_used <= 8.
struct InkRouterCapturedCall {
  std::int32_t tag = 0;
  std::int32_t slot = 0;
  std::int32_t ids_ref[8]{};
  std::int32_t ids_fused[8]{};
  float w_ref[8]{};
  float w_fused[8]{};
};

struct InkRouterCaptureView {
  int count = 0;
  int overflow = 0;
  int shape_mismatch = 0;
  int bench_n = 0;
  std::uint32_t k = 0;
  std::uint32_t n_expert = 0;
  std::uint32_t n_used = 0;
  float w_scale = 0.0F;
  float norm_eps = 0.0F;
  const InkRouterCapturedCall* calls = nullptr;
};

struct InkRouterBenchResult {
  int n = 0;
  int trials = 0;
  double fused_ms[8]{};
  double ref_ms[8]{};
};

/// Arms capture. The decode step, with SUPERROC_INK_ROUTER_FUSED=0, copies
/// each live route and runs the fused kernel beside it. `capacity` is the
/// maximum number of calls kept.
void Inkling2RouterCaptureBegin(int capacity);

void Inkling2RouterCaptureSetTag(int tag);

[[nodiscard]] bool Inkling2RouterCaptureActive();

/// Queues the fused kernel and the copies on `stream`. The live `ids` and
/// `weights` must already have been produced by LaunchInkling2MoeRoute on
/// that stream.
void Inkling2RouterCaptureRecord(const float* x, const float* gate_inp,
                                 const float* bias, const int* ids,
                                 const float* weights, std::uint32_t k,
                                 std::uint32_t n_expert, std::uint32_t n_used,
                                 float w_scale, float norm_eps, int slot,
                                 hipStream_t stream);

/// Syncs `stream` and stops recording. The view stays valid until Shutdown.
void Inkling2RouterCaptureEnd(hipStream_t stream);

[[nodiscard]] InkRouterCaptureView Inkling2RouterCaptureView();

/// Times `n` back-to-back launches (n <= bench_n, n <= 48) on the first
/// recorded slot inputs. `trials` is 1..8. Warmup is two passes, not timed.
bool Inkling2RouterBench(int n, int trials, InkRouterBenchResult* out,
                         hipStream_t stream);

/// One kernel per timed launch, real shape (128 experts, k 2304, 8 used).
/// Median is the mean of the two central samples of 200. gemv_gbps uses
/// 1,179,648 bytes (the gate matrix only). Ten untimed launches warm up.
struct InkRouterKernelBenchResult {
  int launches = 0;
  double gemv_us = 0.0;
  double topk_us = 0.0;
  double gemv_gbps = 0.0;
  double gemv_us_lo = 0.0;
  double gemv_us_hi = 0.0;
  double topk_us_lo = 0.0;
  double topk_us_hi = 0.0;
  double gemv_us_min = 0.0;
  double gemv_us_max = 0.0;
  double topk_us_min = 0.0;
  double topk_us_max = 0.0;
};

bool Inkling2RouterKernelBench(hipStream_t stream,
                               InkRouterKernelBenchResult* out);

/// 10,000 score rows at 128 experts and 8 used. The one-wave top-k must match
/// today's wide top-k on every id and every weight bit. Rows 0..2 are ties;
/// the rest are uniform floats from a fixed seed.
struct InkRouterTopKBitsResult {
  int rows = 0;
  int id_mismatch = 0;
  int bit_mismatch = 0;
};

bool Inkling2RouterTopKSameBits(hipStream_t stream,
                                InkRouterTopKBitsResult* out);

void Inkling2RouterCaptureShutdown();

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_ROUTER_FUSED_HPP_
