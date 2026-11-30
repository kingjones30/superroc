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

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_HIP_INKLING2_BF16_SHADOW_HPP_
