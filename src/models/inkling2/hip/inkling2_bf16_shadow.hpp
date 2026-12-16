// BF16 shadows for decode: F32 weights that are exactly representable in
// BF16 get a cached device-side BF16 copy (half the bytes); widening it back
// gives the same floats bit for bit. Weights with any non-BF16 element keep
// the F32 path (nullptr). Default on. SUPERROC_INK_BF16=0 selects F32.
#ifndef SUPERROC_MODELS_INKLING2_HIP_INKLING2_BF16_SHADOW_HPP_
#define SUPERROC_MODELS_INKLING2_HIP_INKLING2_BF16_SHADOW_HPP_

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::hip {

/// Returns the cached BF16 shadow of the `n`-element F32 device buffer, or
/// nullptr when shadows are disabled, an argument is null/empty, or any
/// element's low 16 bits are nonzero. The first call per `f32_dev` pointer
/// allocates and converts; later calls hit the process-wide cache.
const std::uint16_t* Inkling2Bf16Shadow(const void* f32_dev, std::size_t n,
                                        hipStream_t stream);

/// Lossy variant for the loop-controller weights: when the F32 tensor is
/// not exactly BF16-representable, rounds every element to nearest-even
/// BF16 instead of returning nullptr, so the controller GEMVs read half
/// the bytes at a small weight rounding cost (the control class is a
/// depth-flat cost). Opt-in, exactly
/// SUPERROC_INK_CTRL_BF16_LOSSY=1; SUPERROC_INK_BF16=0 still selects F32.
/// The rounded tensor is cached per device pointer in its own cache, so
/// exact shadows and this variant never alias each other's entries.
const std::uint16_t* Inkling2Bf16ShadowLossy(const void* f32_dev, std::size_t n,
                                             hipStream_t stream);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_BF16_SHADOW_HPP_
