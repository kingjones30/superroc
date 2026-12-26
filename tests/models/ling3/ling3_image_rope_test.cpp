// Ling picture rotation on the GPU: with a table of three positions per token
// the rotation kernel turns every pair by the position the published model
// code picks for it (image_positions.inc), and without a table by the token's
// own index. The expected values are computed here in double precision.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "src/models/ling3/kernels/ling3_mla.hpp"
#include "tests/models/ling3/image_position_cases.hpp"

namespace {

using superroc::testing::ling3_image::Case;
using superroc::testing::ling3_image::kPairAxis;

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  if (hipMalloc(&device, host.size() * sizeof(T)) != hipSuccess ||
      hipMemcpy(device, host.data(), host.size() * sizeof(T),
                hipMemcpyHostToDevice) != hipSuccess) {
    std::printf("FAIL device memory\n");
    std::exit(1);
  }
  return device;
}

// Largest difference between the kernel and the double-precision rotation.
double Worst(const Case& c, bool table) {
  constexpr int kHeads = 4;
  constexpr int kPairs = 32;
  const ling3::MlaShape shape;
  const int tokens = static_cast<int>(c.tokens.size());
  const int stride = shape.rot * kHeads;
  std::vector<float> x(static_cast<std::size_t>(stride * tokens));
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(std::sin(0.37 * static_cast<double>(i) + 0.2));
  }
  std::vector<int> index(static_cast<std::size_t>(tokens));
  for (int t = 0; t < tokens; ++t)
    index[static_cast<std::size_t>(t)] = t;

  float* device = Upload(x);
  int* pos = Upload(index);
  int* triples = table ? Upload(c.positions) : nullptr;
  ling3::mla_set_mrope(triples);
  ling3::mla_rope(shape, device, shape.rot, kHeads, tokens, stride,
                  static_cast<int64_t>(stride) * tokens, 1, pos, nullptr);
  std::vector<float> got(x.size());
  const bool ok = hipMemcpy(got.data(), device, got.size() * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess;
  ling3::mla_set_mrope(nullptr);
  hipFree(device);
  hipFree(pos);
  if (triples != nullptr)
    hipFree(triples);
  if (!ok)
    return INFINITY;

  double worst = 0.0;
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < kHeads; ++h) {
      for (int p = 0; p < kPairs; ++p) {
        const int position =
            table ? c.positions[static_cast<std::size_t>(3 * t + kPairAxis[p])]
                  : t;
        const double angle =
            position / std::pow(static_cast<double>(shape.rope_theta),
                                2.0 * p / shape.rot);
        const std::size_t at =
            static_cast<std::size_t>(t * stride + h * shape.rot + 2 * p);
        const double a = x[at];
        const double b = x[at + 1];
        const double want0 = a * std::cos(angle) - b * std::sin(angle);
        const double want1 = a * std::sin(angle) + b * std::cos(angle);
        worst = std::max({worst, std::fabs(got[at] - want0),
                          std::fabs(got[at + 1] - want1)});
      }
    }
  }
  return worst;
}

}  // namespace

int main() {
  int failures = 0;
  for (const Case& c : superroc::testing::ling3_image::kCases) {
    for (const bool table : {false, true}) {
      const double worst = Worst(c, table);
      const bool ok = worst < 1e-5;
      failures += !ok;
      std::printf("%s %s, %s: largest difference %.3g\n", ok ? "PASS" : "FAIL",
                  c.name.c_str(), table ? "three positions" : "own index",
                  worst);
    }
  }
  return failures == 0 ? 0 : 1;
}
