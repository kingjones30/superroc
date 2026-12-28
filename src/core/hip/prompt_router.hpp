#ifndef SUPERROC_CORE_HIP_PROMPT_ROUTER_HPP_
#define SUPERROC_CORE_HIP_PROMPT_ROUTER_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::hip {

/// The router of a mixture of experts for the rows of a prompt, on the matrix
/// unit: logits[t][e] = sum of x[t][i] * gate[e][i]. Both factors are rounded
/// to halves on their way in, the products are exact and the sums are floats.
/// Returns false without a launch when the shape is not covered (64, 128 or a
/// multiple of 256 experts and a multiple of 128 columns) or the rows are too
/// few to gain; SUPERROC_ROUTE_MATRIX=0 turns it off.
/// `position` is the place of the first row in its text. A row's sums start at
/// columns that this place names, so that they are the same bits in every pass
/// that reads the row. Without it (-1) all rows start at column 0, which gives
/// the same promise and takes longer.
bool TryLaunchPromptRouter(const float* x, const float* gate, int columns,
                           int experts, int rows, float* logits,
                           hipStream_t stream, std::int64_t position = -1);

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_CORE_HIP_PROMPT_ROUTER_HPP_
