// The BF16 matrix multiply of the image encoders and prompt passes returns the
// product, whatever the row count. The library offers several routines for one
// shape and the engine picks one by a rule of its own, so every shape the
// families use is multiplied here and sampled rows are compared with the CPU.
// Arguments ROWS M K check one shape only.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {
constexpr std::size_t kMaxRows = 3072;
constexpr std::size_t kMaxWeight = std::size_t{17408} * 5120;
constexpr std::size_t kMaxInner = 17408;

std::vector<std::uint16_t> RandomBf16(std::size_t count, unsigned seed) {
  std::mt19937 random(seed);
  std::normal_distribution<float> normal(0.0F, 0.25F);
  std::vector<std::uint16_t> values(count);
  // A long period instead of one draw per value keeps the test quick.
  std::vector<std::uint16_t> period(1048573);
  for (auto& value : period) {
    value = static_cast<std::uint16_t>(
        std::bit_cast<std::uint32_t>(normal(random)) >> 16);
  }
  for (std::size_t i = 0; i < count; ++i)
    values[i] = period[i % period.size()];
  return values;
}

float FromBf16(std::uint16_t value) {
  return std::bit_cast<float>(std::uint32_t{value} << 16);
}

struct Shape {
  std::size_t m;
  std::size_t k;
};
}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no GPU\n";
    return 77;
  }
  // Output and input widths: the image encoder with its five merger widths,
  // then the projections of the dense, shared-expert and draft models.
  std::vector<Shape> shapes{
      {1152, 1536},  {3456, 1152},  {1152, 1152},  {4304, 1152}, {1152, 4304},
      {4608, 4608},  {2048, 4608},  {2560, 4608},  {3072, 4608}, {4096, 4608},
      {5120, 4608},  {4096, 4096},  {8192, 4096},  {1024, 4096}, {12288, 4096},
      {4096, 12288}, {2048, 2048},  {4096, 2048},  {512, 2048},  {2048, 4096},
      {5120, 5120},  {17408, 5120}, {5120, 17408}, {2560, 2560}, {2816, 2560}};
  std::vector<std::size_t> rows{4,   16,  64,  128,  192,  256,  300,  512,
                                640, 768, 900, 1023, 1024, 1536, 2048, 3072};
  if (argc == 4) {
    rows = {std::strtoull(argv[1], nullptr, 10)};
    shapes = {{std::strtoull(argv[2], nullptr, 10),
               std::strtoull(argv[3], nullptr, 10)}};
  }
  const auto weight = RandomBf16(kMaxWeight, 1);
  const auto input = RandomBf16(kMaxRows * kMaxInner, 2);
  void* d_weight = nullptr;
  void* d_input = nullptr;
  void* d_output = nullptr;
  if (hipMalloc(&d_weight, weight.size() * 2) != hipSuccess ||
      hipMalloc(&d_input, input.size() * 2) != hipSuccess ||
      hipMalloc(&d_output, kMaxRows * kMaxInner * sizeof(float)) !=
          hipSuccess ||
      hipMemcpy(d_weight, weight.data(), weight.size() * 2,
                hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(d_input, input.data(), input.size() * 2,
                hipMemcpyHostToDevice) != hipSuccess) {
    std::cerr << "FAIL cannot set up the matrices\n";
    return 1;
  }
  superroc::hip::HipblasLtGemm gemm(
      superroc::hip::HipblasLtGemmOptions{.ignore_environment = true});
  int failures = 0;
  int checked = 0;
  int skipped = 0;
  std::vector<float> output;
  for (const auto& shape : shapes) {
    for (const std::size_t count : rows) {
      const std::size_t values = count * shape.m;
      output.assign(values, 0.0F);
      if (hipMemset(d_output, 0x7F, values * sizeof(float)) != hipSuccess)
        return 1;
      superroc::hip::HipblasLtDispatchInfo info;
      if (!gemm.RunBf16(d_weight, d_input, static_cast<float*>(d_output), count,
                        shape.m, shape.k, nullptr, &info)) {
        std::cout << "none rows " << count << " m " << shape.m << " k "
                  << shape.k << "\n";
        ++skipped;
        continue;
      }
      if (hipDeviceSynchronize() != hipSuccess ||
          hipMemcpy(output.data(), d_output, values * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return 1;
      double worst = 0;
      std::size_t worst_row = 0;
      std::vector<float> x(shape.k);
      for (const std::size_t row :
           {std::size_t{0}, count / 3, count / 2, count - 2, count - 1}) {
        for (std::size_t j = 0; j < shape.k; ++j)
          x[j] = FromBf16(input[row * shape.k + j]);
        double error = 0;
        double total = 0;
        for (std::size_t i = 0; i < shape.m; i += 61) {
          double sum = 0;
          for (std::size_t j = 0; j < shape.k; ++j)
            sum += double{FromBf16(weight[i * shape.k + j])} * x[j];
          const double got = output[row * shape.m + i];
          error += (got - sum) * (got - sum);
          total += sum * sum;
        }
        const double relative = std::sqrt(error / total);
        if (!std::isfinite(relative)) {
          // Nothing compares with NaN, so a later row would replace it.
          worst = relative;
          worst_row = row;
          break;
        }
        if (OrInf(relative) > worst) {
          worst = OrInf(relative);
          worst_row = row;
        }
      }
      ++checked;
      if (!(worst < 1e-3)) {
        ++failures;
        std::cout << "FAIL rows " << count << " m " << shape.m << " k "
                  << shape.k << ": relative error " << worst << " at row "
                  << worst_row << ", routine " << info.algorithm_id << " "
                  << info.solution_name << "\n";
      }
    }
  }
  // No shape compared is no result: the library served none of them.
  const bool passed = failures == 0 && checked > 0;
  std::cout << (passed ? "PASS " : "FAILURES ") << (passed ? checked : failures)
            << " of " << checked << " shapes, " << skipped
            << " without a routine\n";
  return passed ? 0 : 1;
}
