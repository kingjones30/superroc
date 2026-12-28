#include "src/npu/weight_prep.hpp"

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "src/npu/weight_rows.hpp"

namespace superroc::npu {

bool PrepareWeightSliceInto(int type_id, const void* weights,
                            std::size_t first_row, std::size_t row_bytes,
                            std::size_t k, float* row_scratch, float* values,
                            std::uint8_t* out) {
  if (weights == nullptr || row_scratch == nullptr || values == nullptr ||
      out == nullptr) {
    return false;
  }
  if (!WeightLayoutValid(k)) {
    return false;
  }
  const auto* rows = static_cast<const std::uint8_t*>(weights);
  for (std::size_t chunk = 0; chunk < kWeightSliceColumns;
       chunk += kWeightPrepColumns) {
    // Eight rows, each dequantised once and copied into the chunk-local
    // column-major layout the encoder reads: column j of the chunk at
    // values[j * k], its k values stride one. Eight consecutive values of a
    // column are one group, so k % 8 == 0 fills every group from this chunk.
    for (std::size_t j = 0; j < kWeightPrepColumns; ++j) {
      const std::size_t row = first_row + chunk + j;
      if (!DequantizeWeightRow(type_id, rows + row * row_bytes, row_scratch,
                               k)) {
        return false;
      }
      float* column = values + j * k;
      for (std::size_t i = 0; i < k; ++i) {
        column[i] = row_scratch[i];
      }
    }
    // The chunk is `kWeightPrepColumns` whole output columns (a group is
    // eight consecutive k of one column, so no group straddles the chunk).
    // Their groups are scattered through the B tiles, so the writer places
    // each one through the codec's map rather than advancing a linear base.
    // The map's column is the column WITHIN the 1024-wide slice (the B
    // stream is per slice); `first_row` is the slice's first row of the
    // weight tensor, which is its column 0.
    if (!EncodeWeightColumnsInto(values, k, chunk, kWeightPrepColumns, out,
                                 PreparedSliceBytes(k))) {
      return false;
    }
  }
  return true;
}

unsigned WeightPrepThreads() noexcept {
  const unsigned hw = std::thread::hardware_concurrency();
  return std::min(16U, std::max(1U, hw));
}

bool PrepareWeightSlicesParallel(const WeightSliceJob* jobs, std::size_t count,
                                 std::size_t k) {
  if (count == 0) {
    return true;
  }
  if (jobs == nullptr) {
    return false;
  }
  const std::size_t workers = std::min<std::size_t>(WeightPrepThreads(), count);
  if (workers <= 1) {
    for (std::size_t i = 0; i < count; ++i) {
      const WeightSliceJob& job = jobs[i];
      std::vector<float> row_scratch(k);
      std::vector<float> values(k * kWeightPrepColumns);
      if (!PrepareWeightSliceInto(job.type_id, job.weights, job.first_row,
                                  job.row_bytes, k, row_scratch.data(),
                                  values.data(), job.out)) {
        return false;
      }
    }
    return true;
  }

  std::atomic<std::size_t> next{0};
  std::atomic<bool> ok{true};
  std::vector<std::thread> pool;
  pool.reserve(workers);
  for (std::size_t t = 0; t < workers; ++t) {
    pool.emplace_back([&jobs, count, k, &next, &ok]() {
      // Per-worker scratch, allocated once: a job needs a k-float row and an
      // eight-column chunk buffer, nothing proportional to the whole slice.
      std::vector<float> row_scratch(k);
      std::vector<float> values(k * kWeightPrepColumns);
      while (ok.load(std::memory_order_relaxed)) {
        const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= count) {
          return;
        }
        const WeightSliceJob& job = jobs[i];
        if (!PrepareWeightSliceInto(job.type_id, job.weights, job.first_row,
                                    job.row_bytes, k, row_scratch.data(),
                                    values.data(), job.out)) {
          ok.store(false, std::memory_order_relaxed);
          return;
        }
      }
    });
  }
  for (std::thread& worker : pool) {
    worker.join();
  }
  return ok.load();
}

}  // namespace superroc::npu
