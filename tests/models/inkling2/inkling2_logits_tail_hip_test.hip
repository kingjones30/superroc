// FillLogitsTail writes minus infinity over the padded tail of every row
// and leaves the real prefix untouched. Three rows of stride 64 with real
// width 50 check each tail value is -inf and each real value is unchanged.
// Empty and full-width calls change nothing. Exit 0 pass, 1 fail, 77 when
// no gfx1151 device is present.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/qwen/hip/ops/token.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_logits_tail_hip_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

constexpr std::size_t kRows = 3;
constexpr std::uint32_t kStride = 64;
constexpr std::uint32_t kReal = 50;

void Report(const std::string& cas, bool pass) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
            << " (" << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

bool Gfx1151Present() {
  int device = 0;
  hipDeviceProp_t properties{};
  if (hipGetDevice(&device) != hipSuccess ||
      hipGetDeviceProperties(&properties, device) != hipSuccess) {
    return false;
  }
  return std::string(properties.gcnArchName).starts_with("gfx1151");
}

// The host image this test stages: 0.0 outside the real width, row * 100
// plus column inside it, so any move of a value is visible.
std::vector<float> StagedHost() {
  std::vector<float> host(kRows * kStride, 0.0F);
  for (std::size_t row = 0; row < kRows; ++row) {
    for (std::uint32_t col = 0; col < kReal; ++col) {
      host[row * kStride + col] =
          static_cast<float>(row * 100 + col);
    }
  }
  return host;
}

bool ReadBack(const float* device, std::vector<float>& host) {
  return HipOk(
      hipMemcpy(host.data(), device, host.size() * sizeof(float),
                hipMemcpyDeviceToHost),
      "device to host");
}

// Every real value matches the staged image and every tail value is
// minus infinity.
bool ExpectFilled(const std::vector<float>& host) {
  for (std::size_t row = 0; row < kRows; ++row) {
    for (std::uint32_t col = 0; col < kStride; ++col) {
      const float value = host[row * kStride + col];
      if (col < kReal) {
        const float want = static_cast<float>(row * 100 + col);
        if (value != want) {
          std::cerr << "FAIL real value moved at row=" << row
                    << " col=" << col << "\n";
          return false;
        }
      } else if (!std::isinf(value) || value > 0.0F) {
        std::cerr << "FAIL tail not minus infinity at row=" << row
                  << " col=" << col << "\n";
        return false;
      }
    }
  }
  return true;
}

void RunTailCase() {
  float* device = nullptr;
  const std::size_t bytes = kRows * kStride * sizeof(float);
  if (!HipOk(hipMalloc(&device, bytes), "malloc")) {
    return;
  }
  const std::vector<float> staged = StagedHost();
  bool ok = HipOk(hipMemcpy(device, staged.data(), bytes,
                            hipMemcpyHostToDevice),
                  "host to device");
  if (ok) {
    superroc::hip::FillLogitsTail(device, kRows, kReal, kStride, nullptr);
    ok = HipOk(hipDeviceSynchronize(), "sync");
  }
  std::vector<float> host(staged.size(), 0.0F);
  if (ok) {
    ok = ReadBack(device, host) && ExpectFilled(host);
  }
  Report("tail is minus infinity, real prefix unchanged", ok);
  HipOk(hipFree(device), "free");
}

void RunNoOpCases() {
  float* device = nullptr;
  const std::size_t bytes = kRows * kStride * sizeof(float);
  if (!HipOk(hipMalloc(&device, bytes), "malloc")) {
    return;
  }
  const std::vector<float> staged = StagedHost();
  bool ok = HipOk(hipMemcpy(device, staged.data(), bytes,
                            hipMemcpyHostToDevice),
                  "host to device");
  if (ok) {
    // No rows and no padding: both calls return without touching memory.
    superroc::hip::FillLogitsTail(device, 0, kReal, kStride, nullptr);
    superroc::hip::FillLogitsTail(device, kRows, kStride, kStride,
                                  nullptr);
    ok = HipOk(hipDeviceSynchronize(), "sync");
  }
  std::vector<float> host(staged.size(), 0.0F);
  if (ok) {
    ok = ReadBack(device, host) && host == staged;
  }
  Report("empty and full-width calls change nothing", ok);
  HipOk(hipFree(device), "free");
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_logits_tail_hip_test: no HIP device; skipping\n";
    return 77;
  }
  if (!Gfx1151Present()) {
    std::cout << "inkling2_logits_tail_hip_test: needs gfx1151; skipping\n";
    return 77;
  }
  RunTailCase();
  RunNoOpCases();
  return g_fail;
}
#endif
