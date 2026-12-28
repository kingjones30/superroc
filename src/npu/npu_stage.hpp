// The GPU's side of a run on the NPU: writing its input and reading its result,
// both in the program's number format and tile order (qwen_codecs.hpp). The
// host never touches a value.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::npu {

// Encodes `rows` rows of `k` F16 values, `pitch` apart (0: close together),
// into the input buffer of a run over `tokens` rows; the rows after them become
// zeros. The bytes are the ones that
// EncodeActivations writes. False, and nothing queued, for a shape that is not
// whole tiles.
bool LaunchNpuActivationGroups(const void* input, std::uint8_t* groups,
                               std::size_t rows, std::size_t tokens,
                               std::size_t k, hipStream_t stream,
                               std::size_t pitch = 0);

// Decodes 1024 columns into the columns from `col0` on of the float rows `y`,
// `ldy` values apart.
bool LaunchNpuLandF32(const std::uint8_t* groups, std::uint32_t rows, float* y,
                      std::size_t ldy, std::uint32_t col0, hipStream_t stream);

// The same into F16 rows, every value rounded once.
bool LaunchNpuLandF16(const std::uint8_t* groups, std::uint32_t rows, void* y,
                      std::size_t ldy, std::uint32_t col0, hipStream_t stream);

// The same with NemoChonk's activation: the square of
// max(0, limit * tanh(value / limit)), rounded once to F16.
bool LaunchNpuLandSquaredReluF16(const std::uint8_t* groups, std::uint32_t rows,
                                 void* y, std::size_t ldy, std::uint32_t col0,
                                 float limit, hipStream_t stream);

// Decodes 1024 columns of gate and of up and writes gate * sigmoid(gate) * up,
// rounded once to F16, into the columns from `col0` on of the F16 rows `y`,
// `ldy` values apart. Nothing else of `y` is written.
bool LaunchNpuLandSwiGLUF16(const std::uint8_t* gate_groups,
                            const std::uint8_t* up_groups, std::uint32_t rows,
                            void* y, std::size_t ldy, std::uint32_t col0,
                            hipStream_t stream);

// The input of a run with 4-bit weights (level_stream.hpp) from `rows` rows of
// `k` F16 values; the rows up to `tokens` become zeros.
bool LaunchNpuLevelInput(const void* input, std::uint8_t* tiles,
                         std::size_t rows, std::size_t tokens, std::size_t k,
                         hipStream_t stream);

// Adds such a run's result, rows of `columns` values, to the floats `y`.
bool LaunchNpuAddResult(const void* result, float* y, std::size_t rows,
                        std::size_t columns, hipStream_t stream);

}  // namespace superroc::npu
#endif
