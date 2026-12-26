#ifndef SUPERROC_MODELS_QWEN_HIP_KERNELS_Q8_LANE_GEMM_HPP_
#define SUPERROC_MODELS_QWEN_HIP_KERNELS_Q8_LANE_GEMM_HPP_
#include <cstddef>

#include "src/core/gguf_reader.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
namespace superroc::hip {

// Register-resident Q8_0 prompt GEMM: 256 rows by 128 tokens a group, the
// weights decoded in registers and exchanged between paired lanes, in the
// manner of the 4-bit lane kernel. Writes y[token * m + row]; with half_out
// y points to halves rounded as the plain half store rounds them. Returns
// false (nothing launched) unless the type is Q8_0, the device is gfx1151,
// m % 256 == 0, k % 64 == 0 and the batch fills the tile (batch >= 128, or
// >= 1024 when m < 1536). SUPERROC_Q8_LANE=0 disables it.
bool TryQ8LaneGemm(core::GgmlType type, const void* w, const void* x, float* y,
                   bool half_out, std::size_t batch, std::size_t m,
                   std::size_t k, hipStream_t stream);

// The same product with the residual epilogue: y[token * m + row] += value,
// y float. Same taking conditions as TryQ8LaneGemm.
bool TryQ8LaneGemmResidual(core::GgmlType type, const void* w, const void* x,
                           float* y, std::size_t batch, std::size_t m,
                           std::size_t k, hipStream_t stream);

}  // namespace superroc::hip
#endif
#endif
