#pragma once

// Helpers for tests that compare a kernel with a CPU reference.
//
// The references are long loops of independent dot products. ParallelRanges
// spreads such a loop over threads; DotRows computes several rows side by
// side. Each dot product adds its terms in the same order as a plain loop, so
// it has the same bits. Statistics whose value depends on the order (sums,
// "first mismatch") belong in a plain loop over the stored references.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <thread>
#include <vector>

namespace superroc::test {

/// Threads for a reference loop: every processor up to 16, or the number in
/// SUPERROC_TEST_THREADS (1 runs the loop on the calling thread).
inline std::size_t ReferenceThreads() {
  if (const char* text = std::getenv("SUPERROC_TEST_THREADS")) {
    const long wanted = std::strtol(text, nullptr, 10);
    if (wanted >= 1 && wanted <= 256)
      return static_cast<std::size_t>(wanted);
  }
  return std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
}

/// Calls work(begin, end) on ranges that cover [0, count) exactly once. The
/// ranges run at the same time and in any order: work may only write to
/// elements of its own range. When ranges throw, the exception of the lowest
/// one is passed on, as a plain loop would do.
template<typename Work>
void ParallelRanges(std::size_t count, const Work& work,
                    std::size_t threads = ReferenceThreads()) {
  threads = std::min(threads, count);
  if (threads <= 1) {
    if (count > 0)
      work(std::size_t{0}, count);
    return;
  }
  // Four ranges per thread, so that a slow processor does not hold the rest.
  const std::size_t ranges = std::min(count, threads * 4);
  std::vector<std::exception_ptr> errors(ranges);
  std::atomic<std::size_t> next{0};
  const auto run = [&] {
    for (std::size_t r = next++; r < ranges; r = next++) {
      try {
        work(count * r / ranges, count * (r + 1) / ranges);
      } catch (...) {
        errors[r] = std::current_exception();
      }
    }
  };
  std::vector<std::thread> workers;
  workers.reserve(threads - 1);
  for (std::size_t t = 1; t < threads; ++t)
    workers.emplace_back(run);
  run();
  for (std::thread& worker : workers)
    worker.join();
  for (const std::exception_ptr& error : errors) {
    if (error)
      std::rethrow_exception(error);
  }
}

/// out[r] = sum over i of weights[r * k + i] * x[i], in F64 and in ascending
/// i. The product of two F32 values is exact in F64, so only the order of the
/// additions matters, and that is the order of a plain loop.
inline void DotRows(const float* weights, std::size_t rows, std::size_t k,
                    const float* x, double* out) {
  constexpr std::size_t kLanes = 8;
  std::size_t row = 0;
  for (; row + kLanes <= rows; row += kLanes) {
    const float* w = weights + row * k;
    double sum[kLanes] = {};
    for (std::size_t i = 0; i < k; ++i) {
      const double value = x[i];
      for (std::size_t lane = 0; lane < kLanes; ++lane)
        sum[lane] += static_cast<double>(w[lane * k + i]) * value;
    }
    std::copy(sum, sum + kLanes, out + row);
  }
  for (; row < rows; ++row) {
    const float* w = weights + row * k;
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i)
      sum += static_cast<double>(w[i]) * x[i];
    out[row] = sum;
  }
}

/// The references of routed experts: slot s multiplies the m x k matrix of
/// expert ids[s] (matrices lie one after another in weights) with row
/// s / used of x. Returns slots x m values.
template<typename Id>
std::vector<double> RoutedReferences(const float* weights,
                                     const std::vector<Id>& ids,
                                     std::size_t used, std::size_t m,
                                     std::size_t k, const float* x) {
  std::vector<double> out(ids.size() * m);
  ParallelRanges(ids.size(), [&](std::size_t begin, std::size_t end) {
    for (std::size_t s = begin; s < end; ++s) {
      DotRows(weights + static_cast<std::size_t>(ids[s]) * m * k, m, k,
              x + s / used * k, out.data() + s * m);
    }
  });
  return out;
}

}  // namespace superroc::test
