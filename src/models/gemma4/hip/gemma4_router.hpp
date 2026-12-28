// gemma4_router.hpp — the batched router logits of the gemma4 prompt pass.
//
// The router product is logits[t][e] = sum_i x[t][i] * gate[e][i] with x
// [n_rows][k] and gate [n_expert][k] row-major f32. The prompt pass used to
// compute it with one F32 GEMV launch per row; the function below computes
// every row with one launch of the shared register-tiled F32 router GEMM
// (src/core/rocm_fp4). Each logit is written once, fp32 accumulated, by the
// thread that owns it.
//
// Real extents: k = 2816, n_expert = 128, n_rows up to 16384 (the prompt
// chunk); k must be a multiple of 32 because the kernel steps K by float4.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ROUTER_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ROUTER_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/models/gemma4/hip/gemma4_kernels.hpp"

namespace superroc::models::gemma4::gpu {

/// logits [n_rows][n_expert] = the router product of x [n_rows][k] through
/// gate [n_expert][k], all rows in one launch. WRITES every logit.
///
/// Null pointers, a zero extent, k not a multiple of 32, or an extent beyond
/// the kernel's int arguments are refused with kBadArgument and nothing is
/// queued. `position` is the first row's place in its text, which keeps a row's
/// logits the same bits in every pass (superroc::hip::TryLaunchPromptRouter).
Gemma4Status Gemma4RouterLogitsRows(const float* x, const float* gate,
                                    std::uint32_t k, std::uint32_t n_expert,
                                    std::uint32_t n_rows, float* logits,
                                    hipStream_t stream,
                                    std::int64_t position = -1);

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_ROUTER_HPP_
