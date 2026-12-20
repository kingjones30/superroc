// Microseconds per hyper-connection call at decode width (one token, the
// model's 3,072-wide rows): HcRead, HcRead2 and HcWrite.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/hc.hpp"

namespace nc = superroc::models::nemochonk::rocm;
namespace {

constexpr float kEps = 1e-5f;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

template <typename Fn>
double TimeUs(Fn&& launch, int iterations) {
  for (int i = 0; i < 10; ++i) {
    launch();
  }
  CheckHip(hipDeviceSynchronize(), "warmup sync");
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  CheckHip(hipEventCreate(&start), "event create");
  CheckHip(hipEventCreate(&stop), "event create");
  CheckHip(hipEventRecord(start), "event record");
  for (int i = 0; i < iterations; ++i) {
    launch();
  }
  CheckHip(hipEventRecord(stop), "event record");
  CheckHip(hipEventSynchronize(stop), "event sync");
  float ms = 0.0f;
  CheckHip(hipEventElapsedTime(&ms, start, stop), "event elapsed");
  CheckHip(hipEventDestroy(start), "event destroy");
  CheckHip(hipEventDestroy(stop), "event destroy");
  return static_cast<double>(ms) * 1000.0 / iterations;
}

}  // namespace

int main() {
  constexpr std::uint32_t kTokens = 1;
  constexpr std::uint32_t kHidden = nc::kHcHidden;
  std::uint32_t state = 0x13579bdfu;
  auto fill = [&state](std::size_t n) {
    std::vector<float> v(n);
    for (float& f : v) {
      f = static_cast<float>(static_cast<int>(NextRandom(&state) & 0xFFFFU) -
                             32768) /
          32768.0f;
    }
    return v;
  };
  const std::vector<float> x = fill(std::size_t{kTokens} * 3 * kHidden);
  const std::vector<float> w0 = fill(3);
  const std::vector<float> w1 = fill(3);
  const std::vector<float> g0 = fill(kHidden);
  const std::vector<float> g1 = fill(kHidden);
  const std::vector<float> u = fill(std::size_t{kTokens} * kHidden);
  const std::vector<float> mix = fill(9);

  float* dx = nullptr;
  float* dw0 = nullptr;
  float* dw1 = nullptr;
  float* dg0 = nullptr;
  float* dg1 = nullptr;
  float* du = nullptr;
  float* dmix = nullptr;
  float* dout0 = nullptr;
  float* dout1 = nullptr;
  CheckHip(hipMalloc(&dx, x.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dw0, 3 * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dw1, 3 * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dg0, kHidden * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dg1, kHidden * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&du, u.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dmix, 9 * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dout0, std::size_t{kTokens} * kHidden * sizeof(float)),
           "malloc");
  CheckHip(hipMalloc(&dout1, std::size_t{kTokens} * kHidden * sizeof(float)),
           "malloc");
  CheckHip(hipMemcpy(dx, x.data(), x.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dw0, w0.data(), 3 * sizeof(float), hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dw1, w1.data(), 3 * sizeof(float), hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dg0, g0.data(), kHidden * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dg1, g1.data(), kHidden * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(du, u.data(), u.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dmix, mix.data(), 9 * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");

  const double read_us = TimeUs(
      [&] {
        (void)nc::HcRead(dx, dw0, dg0, dout0, kTokens, kHidden, kEps, nullptr);
      },
      2000);
  const double read2_us = TimeUs(
      [&] {
        (void)nc::HcRead2(dx, dw0, dg0, dout0, dw1, dg1, dout1, kTokens,
                          kHidden, kEps, nullptr);
      },
      2000);
  const double write_us = TimeUs(
      [&] {
        (void)nc::HcWrite(dx, dmix, dw0, du, kTokens, kHidden, nullptr);
      },
      2000);
  std::printf("hc T=1 H=3072: HcRead %.1f us, HcRead2 %.1f us, HcWrite %.1f us\n",
              read_us, read2_us, write_us);
  (void)hipFree(dx);
  (void)hipFree(dw0);
  (void)hipFree(dw1);
  (void)hipFree(dg0);
  (void)hipFree(dg1);
  (void)hipFree(du);
  (void)hipFree(dmix);
  (void)hipFree(dout0);
  (void)hipFree(dout1);
  return 0;
}
