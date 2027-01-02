#ifndef SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_DFLY_HPP_
#define SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_DFLY_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// Drafter attention and row helpers for the DFly2.1 drafter of Hy4.1 Flash.
//
// DflyAttend is the MlaAttendTileKernel<true> form without the window part,
// fixed at 32 heads and 1..8 tokens. There is one row list for all rows:
// slot s of row t is list[s] when s < n and start + (s - n) otherwise, with
// n = *count (0..2048); without a list the slot is the row number. Row t
// attends n + t + 1 slots with a list, start + t + 1 without one.
//
// DflyPair concatenates two RMS norms into one 6144 row. DflyFuse applies the
// three fusion gates to the slot rows. DflyPick adds the base and scaled
// correction rows, takes the lowest largest index, and works out the sigmoid
// confidence from the concatenated hidden and correction rows.
//
// Every pointer is a device pointer; launches are asynchronous on `stream`.
// A launcher returns false, launching nothing, on an unusable argument, and
// false after a launch error.
namespace superroc::models::hy4_flash::rocm {

inline constexpr std::uint32_t kDflyHeads = 32;
inline constexpr std::uint32_t kDflyMaxTokens = 8;
inline constexpr std::uint32_t kDflySlots = 7;
inline constexpr std::uint32_t kDflyMaxList = 2048;
inline constexpr std::uint32_t kDflyHidden = 3072;
inline constexpr std::uint32_t kDflyPairWidth = 6144;
inline constexpr std::uint32_t kDflyVocab = 120832;
inline constexpr std::uint32_t kDflyPickBlocks = 128;
inline constexpr std::uint32_t kDflyPickPart = 944;  // 128 * 944 = 120832
inline constexpr std::size_t kDflyPickScratchBytes =
    1024;  // 128 int + 128 float

bool DflyAttend(const float* query, const __half* cache, const float* sinks,
                const std::int32_t* list, const std::int32_t* count,
                std::uint32_t start, std::uint32_t tokens, float* lat,
                hipStream_t stream);

bool DflyPair(const float* a, const float* wa, const float* b, const float* wb,
              float* out, hipStream_t stream);

bool DflyFuse(const float* x, const float* f, const float* gate,
              const float* gate1, const float* gate2, std::uint32_t slots,
              float* out, hipStream_t stream);

bool DflyPick(const float* base_row, const float* correction_row, float scale,
              const float* h_row, const float* d, const float* conf_weight,
              const float* conf_bias, std::int32_t* out_id, float* out_conf,
              void* scratch, hipStream_t stream);

}  // namespace superroc::models::hy4_flash::rocm

#endif  // SUPERROC_MODELS_HY4_FLASH_KERNELS_ROCM_DFLY_HPP_
