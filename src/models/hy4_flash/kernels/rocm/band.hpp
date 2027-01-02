#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_BAND_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_BAND_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace superroc::models::hy4_flash::rocm {

std::size_t MlaBandWorkBytes(std::uint32_t tokens, std::uint32_t heads);

// Prompt attention of 9..2048 tokens. window != 0: rows
// max(0, start + t - 511) .. start + t (cache row r = position first + r, as
// in MlaAttendWindow). window == 0: rows 0 .. start + t, start + tokens <=
// 2048. query [tokens][heads][576] and lat [tokens][heads][512] are halves.
bool MlaBandAttend(const __half* query, const __half* cache, const float* sinks,
                   std::uint32_t heads, std::uint32_t start,
                   std::uint32_t tokens, int window, void* work, __half* lat,
                   hipStream_t stream);

// 0 none; 1 live rule off by one row; 2 second token tile uses the first
// tile's row_begin; 3 sink left out of the sum. Used by the unit test.
void MlaBandSetFault(int fault);

bool MlaBandLaunchScore(const __half* query, const __half* cache,
                        std::uint32_t heads, std::uint32_t start,
                        std::uint32_t tokens, int window, void* work,
                        hipStream_t stream);
bool MlaBandLaunchStats(const float* sinks, std::uint32_t heads,
                        std::uint32_t start, std::uint32_t tokens, int window,
                        void* work, hipStream_t stream);
bool MlaBandLaunchValue(const __half* cache, std::uint32_t heads,
                        std::uint32_t start, std::uint32_t tokens, int window,
                        void* work, __half* lat, hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_BAND_HPP_
