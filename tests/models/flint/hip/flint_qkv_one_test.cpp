// Flint q/k/v projections in one launch (SUPERROC_FLINT_QKV_ONE):
// TryLaunchQ8_0Gemv3 must write the same output bytes as three LaunchGEMV
// calls on the same Q8_0 matrices and input. Shapes: Flint 1.1's attention
// projections (4096 / 512 / 512 rows over 2048 inputs) and two others,
// including a 2-row matrix and inputs of one 32-element block. A non-Q8_0
// type or an odd row count must be refused with nothing launched.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_qkv_one_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

struct Shape {
  std::size_t m[3];
  std::size_t k;
};

constexpr Shape kShapes[] = {
    {{4096, 512, 512}, 2048},
    {{1024, 256, 128}, 4096},
    {{2, 4, 6}, 32},
};
constexpr std::size_t kBlockBytes = 34;  // fp16 scale + 32 int8

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

}  // namespace

int main() {
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional, "flint_qkv_one_test");
  if (gate != 0) {
    return gate;
  }
  using superroc::core::GgmlType;
  std::mt19937 rng(20261206);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::uniform_int_distribution<int> qdist(-127, 127);
  int fail = 0;
  for (const Shape& sh : kShapes) {
    const std::size_t blocks = sh.k / 32;
    void* d_a[3] = {nullptr, nullptr, nullptr};
    float* d_ref[3] = {nullptr, nullptr, nullptr};
    float* d_one[3] = {nullptr, nullptr, nullptr};
    float* d_x = nullptr;
    std::vector<float> h_x(sh.k);
    for (float& v : h_x) {
      v = dist(rng);
    }
    if (!HipOk(hipMalloc(&d_x, sh.k * 4), "malloc x") ||
        !HipOk(hipMemcpy(d_x, h_x.data(), sh.k * 4, hipMemcpyHostToDevice),
               "copy x")) {
      return 1;
    }
    for (int i = 0; i < 3; ++i) {
      std::vector<unsigned char> h_a(sh.m[i] * blocks * kBlockBytes);
      for (std::size_t b = 0; b < sh.m[i] * blocks; ++b) {
        unsigned char* blk = h_a.data() + b * kBlockBytes;
        const __half d = __float2half(0.01F + 0.02F * std::fabs(dist(rng)));
        std::memcpy(blk, &d, 2);
        for (int j = 0; j < 32; ++j) {
          blk[2 + j] =
              static_cast<unsigned char>(static_cast<std::int8_t>(qdist(rng)));
        }
      }
      if (!HipOk(hipMalloc(&d_a[i], h_a.size()), "malloc a") ||
          !HipOk(
              hipMemcpy(d_a[i], h_a.data(), h_a.size(), hipMemcpyHostToDevice),
              "copy a") ||
          !HipOk(hipMalloc(&d_ref[i], sh.m[i] * 4), "malloc ref") ||
          !HipOk(hipMalloc(&d_one[i], sh.m[i] * 4), "malloc one") ||
          !HipOk(hipMemset(d_ref[i], 0xFF, sh.m[i] * 4), "clear ref") ||
          !HipOk(hipMemset(d_one[i], 0xFF, sh.m[i] * 4), "clear one")) {
        return 1;
      }
    }
    for (int i = 0; i < 3; ++i) {
      superroc::hip::LaunchGEMV(d_a[i], GgmlType::kQ8_0, d_x, d_ref[i], sh.m[i],
                                sh.k, nullptr);
    }
    const GgmlType types[3] = {GgmlType::kQ8_0, GgmlType::kQ8_0,
                               GgmlType::kQ8_0};
    const bool launched = superroc::hip::TryLaunchQ8_0Gemv3(
        d_a, types, d_one, sh.m, d_x, sh.k, nullptr);
    if (!launched || !HipOk(hipDeviceSynchronize(), "sync")) {
      std::cout << "FAIL launch m0=" << sh.m[0] << "\n";
      return 1;
    }
    for (int i = 0; i < 3; ++i) {
      std::vector<float> ref(sh.m[i]);
      std::vector<float> one(sh.m[i]);
      if (!HipOk(hipMemcpy(ref.data(), d_ref[i], sh.m[i] * 4,
                           hipMemcpyDeviceToHost),
                 "read ref") ||
          !HipOk(hipMemcpy(one.data(), d_one[i], sh.m[i] * 4,
                           hipMemcpyDeviceToHost),
                 "read one")) {
        return 1;
      }
      std::size_t diff = 0;
      for (std::size_t r = 0; r < sh.m[i]; ++r) {
        diff += std::memcmp(&ref[r], &one[r], 4) != 0 ? 1U : 0U;
      }
      std::cout << (diff == 0 ? "PASS" : "FAIL") << " matrix=" << i
                << " m=" << sh.m[i] << " k=" << sh.k
                << " differing_outputs=" << diff << "\n";
      fail |= diff != 0 ? 1 : 0;
    }
    // Refusals: a non-Q8_0 type and an odd row count launch nothing.
    const GgmlType bad_types[3] = {GgmlType::kQ8_0, GgmlType::kQ4_K,
                                   GgmlType::kQ8_0};
    const std::size_t odd_m[3] = {sh.m[0], sh.m[1] + 1U, sh.m[2]};
    const bool refused = !superroc::hip::TryLaunchQ8_0Gemv3(
                             d_a, bad_types, d_one, sh.m, d_x, sh.k, nullptr) &&
                         !superroc::hip::TryLaunchQ8_0Gemv3(
                             d_a, types, d_one, odd_m, d_x, sh.k, nullptr);
    std::cout << (refused ? "PASS" : "FAIL") << " refusals m0=" << sh.m[0]
              << "\n";
    fail |= refused ? 0 : 1;
    for (int i = 0; i < 3; ++i) {
      (void)hipFree(d_a[i]);
      (void)hipFree(d_ref[i]);
      (void)hipFree(d_one[i]);
    }
    (void)hipFree(d_x);
  }
  std::cout << (fail == 0 ? "ALL FLINT_QKV_ONE OK" : "FLINT_QKV_ONE FAILED")
            << "\n";
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
