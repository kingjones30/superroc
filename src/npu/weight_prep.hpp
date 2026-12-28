// The weights in the NPU's format, eight columns at a time: a slice needs
// scratch memory for 9 * k values, not for the 1024 * k of a whole slice.
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/npu/qwen_codecs.hpp"

namespace superroc::npu {

inline constexpr std::size_t kWeightSliceColumns = 1024;

// Whole groups, so that the order of the work does not change the bytes.
inline constexpr std::size_t kWeightPrepColumns = 8;

// Bytes of one slice with `k` input values.
inline std::size_t PreparedSliceBytes(std::size_t k) {
  return kWeightSliceColumns * k / kCodecGroupValues * kCodecGroupBytes;
}

// Encodes the matrix rows (output columns) first_row to first_row + 1023, each
// `row_bytes` long and of the type `type_id`, into `out`. `row_scratch` holds k
// values, `values` kWeightPrepColumns * k. False for a type that cannot be
// read.
bool PrepareWeightSliceInto(int type_id, const void* weights,
                            std::size_t first_row, std::size_t row_bytes,
                            std::size_t k, float* row_scratch, float* values,
                            std::uint8_t* out);

// One slice; `out` holds PreparedSliceBytes(k) bytes.
struct WeightSliceJob {
  int type_id = 0;
  const void* weights = nullptr;
  std::size_t first_row = 0;
  std::size_t row_bytes = 0;
  std::uint8_t* out = nullptr;
};

// The machine's threads, 16 at most.
unsigned WeightPrepThreads() noexcept;

// The jobs on WeightPrepThreads() threads. False when one of them failed.
bool PrepareWeightSlicesParallel(const WeightSliceJob* jobs, std::size_t count,
                                 std::size_t k);

}  // namespace superroc::npu
