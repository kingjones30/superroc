// raon1_router_batch.hpp — the prompt pass's router as ONE launch per MoE
// block and prompt chunk (SUPERROC_RAON1_PF_ROUTER_BATCH=1).
//
// Today the batched prompt pass dispatches inkling2's rows launcher eight
// rows at a time (its bound): two kernels per eight rows, 122,832 launches
// and 2.8 s per 20K-token pass, almost all of it launch overhead. The
// launcher below runs every row of the chunk in one launch, one workgroup
// (256 threads, eight waves) per row, and keeps inkling2's per-row arithmetic
// and add order exactly: each expert's score is the same four-chunk chain of
// 32-wide warp sums in address order (inkling2_router_fused.hip:141-200), and
// the top-k is the wide kernel's warp argmax with the lower id on a tie and
// its thread-0 u-ascending weight sum and scale (inkling2_router_fused.hip
// :776-862). No sum crosses rows. Unset, the dispatch is today's.
//
// The implementation is raon1_router_batch.hip; the engine calls it only from
// the router step of the prompt pass.

#ifndef SUPERROC_MODELS_RAON1_ROUTER_BATCH_HPP_
#define SUPERROC_MODELS_RAON1_ROUTER_BATCH_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::raon1::gpu {

/// Read once. SUPERROC_RAON1_PF_ROUTER_BATCH=1 routes the prompt pass's
/// router through router_batch; unset keeps the eight-row dispatch.
bool RouterBatchEnabled();

/// Every row of a chunk in one launch: a 256-thread workgroup per row. Row
/// r reads x[r * x_stride] and writes ids[r * out_stride + u] and
/// weights[r * out_stride + u] for u < n_used, the same bytes as one
/// LaunchInkling2RouterFusedRows call per row on the same inputs. `gate` is
/// n_expert rows of k floats, `bias` n_expert floats or null. Throws the
/// inkling2 shape errors (n_expert in 1..256, n_used <= n_expert, wave 32)
/// and when rows is 0.
void router_batch(const float* x, const float* gate, const float* bias,
                  int* ids, float* weights, std::uint32_t k,
                  std::uint32_t n_expert, std::uint32_t n_used, float w_scale,
                  float norm_eps, std::uint32_t rows, std::uint32_t x_stride,
                  std::uint32_t out_stride, hipStream_t stream);

/// Test hook for the GEMM-scores comparison: mode 1's phase 1 only, the same
/// per-expert arithmetic (RouterExpertScore with the same kBf16 / step
/// dispatch as router_batch) writing the raw dots (pre-sigmoid) to
/// scores[row * out_stride + e]. Lets the bench compare the GEMM's dots
/// against today's dots and a float64 CPU run.
void router_scores_today(const float* x, const float* gate, float* scores,
                         std::uint32_t k, std::uint32_t n_expert,
                         std::uint32_t rows, std::uint32_t x_stride,
                         std::uint32_t out_stride, hipStream_t stream);

/// SUPERROC_RAON1_ROUTER_DUMP=<path> (read once; unset writes nothing): the
/// prompt pass appends one record per MoE block and chunk of its router
/// output, for the off/on byte comparison. Returns nullptr when unset.
const char* RouterDumpPath();

/// Appends one record to `path`: uint32 magic 0x52544b52 ("RTKR"), layer,
/// pos0, rows, n_used, then rows * n_used int32 ids and rows * n_used float32
/// weights, row-major. Synchronizes the device first.
bool RouterDumpAppend(const char* path, std::uint32_t layer, std::uint32_t pos0,
                      const int* ids, const float* weights, std::uint32_t rows,
                      std::uint32_t n_used);

}  // namespace superroc::models::raon1::gpu

#endif  // SUPERROC_MODELS_RAON1_ROUTER_BATCH_HPP_
