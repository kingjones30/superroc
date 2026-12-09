// gemma4_ops.hpp — the small elementwise operators of the gemma4 step that no
// shared kernel provides: the embedding scale, the router input scaling, the
// residual + per-block output scale and the final logit soft cap.

#ifndef SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_OPS_HPP_
#define SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_OPS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/models/gemma4/hip/gemma4_kernels.hpp"

namespace superroc::models::gemma4::gpu {

/// x[i] = x[i] * s for n elements.
Gemma4Status Gemma4Scale(float* x, std::size_t n, float s, hipStream_t stream);

/// Router input of `rows` rows of width `dim`: out = (rms(x) * s) * vec,
/// the norm without a weight, eps from the config.
Gemma4Status Gemma4RouterInput(const float* x, const float* vec, float s,
                               float eps, std::size_t dim, std::size_t rows,
                               float* out, hipStream_t stream);

/// out[i] = (a[i] + b[i]) * (*scale) for n elements (`scale` is a device
/// pointer to one float: the block's layer_output_scale).
Gemma4Status Gemma4AddScale(const float* a, const float* b, const float* scale,
                            std::size_t n, float* out, hipStream_t stream);

/// x[i] = tanhf(x[i] * (1 / cap)) * cap for n elements.
Gemma4Status Gemma4Softcap(float* x, std::size_t n, float cap,
                           hipStream_t stream);

}  // namespace superroc::models::gemma4::gpu

#endif  // SUPERROC_MODELS_GEMMA4_HIP_GEMMA4_OPS_HPP_
