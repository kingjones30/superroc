#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_HEADS_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_HEADS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace superroc::models::hy4_flash::rocm {

// Per-head matrices of Hy4.1 Flash in half precision. Q8_0 matrices only
// (34 bytes for 32 weights), 9..2048 tokens, else return false. Every
// pointer is a device pointer; launches are asynchronous on `stream`.
//
// query[t][h][576] halves from q[t][h][256] floats: 512 values
// k_b[h] . q[0..192), then q[192..256) turned by the position (RotatePair
// of mla.hip).
bool MlaHeadQueries(const void* k_b, const float* q, const std::int32_t* pos,
                    float theta, std::uint32_t heads, __half* query,
                    std::uint32_t tokens, hipStream_t stream);

// out[t][h * 256 + v] floats = sigmoid(gate) * (v_b[h][v] . lat[t][h])
// from halves lat[t][h][512].
bool MlaHeadValues(const void* v_b, const __half* lat, const float* gate,
                   std::uint32_t heads, float* out, std::uint32_t tokens,
                   hipStream_t stream);

// Halves to floats, one element a thread. The queries run in halves while
// the old attention still reads floats.
bool MlaHalvesToFloat(const __half* in, float* out, std::uint32_t n,
                      hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_HEADS_HPP_
