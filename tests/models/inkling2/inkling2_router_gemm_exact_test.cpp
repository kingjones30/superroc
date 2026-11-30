// InkRouterTiledF32 vs LaunchBatchedGEMM(F32), bit for bit.
// Fixed-seed random W[128][2304] and X[n][2304] in [-2, 2];
// n in {1, 3, 37, 512, 2048}; tiles {default, 16x16, 16x32, 32x16}.
// memcmp of the outputs: 0 differing bytes.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_prefill.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_router_gemm_exact_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

constexpr std::uint32_t kM = 128;
constexpr std::uint32_t kK = 2304;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << " ("
            << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

void RunCase(std::mt19937& rng, std::uint32_t n) {
  const std::size_t w_elems = static_cast<std::size_t>(kM) * kK;
  const std::size_t x_elems = static_cast<std::size_t>(n) * kK;
  const std::size_t y_elems = static_cast<std::size_t>(n) * kM;

  std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
  std::vector<float> w(w_elems), x(x_elems);
  for (float& v : w)
    v = dist(rng);
  for (float& v : x)
    v = dist(rng);

  float *d_w = nullptr, *d_x = nullptr, *d_ref = nullptr, *d_new = nullptr;
  bool ok = HipOk(hipMalloc(&d_w, w_elems * sizeof(float)), "malloc w") &&
            HipOk(hipMalloc(&d_x, x_elems * sizeof(float)), "malloc x") &&
            HipOk(hipMalloc(&d_ref, y_elems * sizeof(float)), "malloc ref") &&
            HipOk(hipMalloc(&d_new, y_elems * sizeof(float)), "malloc new");
  if (ok) {
    ok = HipOk(hipMemcpy(d_w, w.data(), w_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy w") &&
         HipOk(hipMemcpy(d_x, x.data(), x_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy x");
  }
  std::vector<float> ref(y_elems), got(y_elems);
  hipStream_t stream = nullptr;
  if (ok) {
    try {
      superroc::hip::LaunchBatchedGEMM(d_w, false, d_x, d_ref, n, kM, kK,
                                       stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL n=" << n << " ref threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync ref") &&
         HipOk(hipMemcpy(ref.data(), d_ref, y_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ref");
  }
  const char* tiles[] = {nullptr, "16x16", "16x32", "32x16"};
  for (const char* tile : tiles) {
    if (!ok) {
      break;
    }
    if (tile == nullptr) {
      (void)::unsetenv("SUPERROC_INK_ROUTER_TILE");
    } else if (::setenv("SUPERROC_INK_ROUTER_TILE", tile, 1) != 0) {
      std::cerr << "FAIL n=" << n << " setenv failed\n";
      g_fail = 1;
      ok = false;
      break;
    }
    try {
      superroc::hip::LaunchInkRouterTiledF32(d_w, d_x, d_new, n, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL n=" << n << " tile=" << (tile ? tile : "default")
                << " threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
      break;
    }
    if (!(HipOk(hipDeviceSynchronize(), "sync new") &&
          HipOk(hipMemcpy(got.data(), d_new, y_elems * sizeof(float),
                          hipMemcpyDeviceToHost),
                "copy new"))) {
      ok = false;
      break;
    }
    std::size_t diff = 0;
    std::size_t first = 0;
    for (std::size_t i = 0; i < y_elems; ++i) {
      if (std::memcmp(&ref[i], &got[i], sizeof(float)) != 0) {
        if (diff == 0) {
          first = i;
        }
        ++diff;
      }
    }
    char nums[160];
    std::snprintf(nums, sizeof(nums), "diffbytes=%zu/%zu%s",
                  diff * sizeof(float), y_elems * sizeof(float),
                  diff == 0 ? ""
                            : (std::string(" first=") + std::to_string(first) +
                               " ref=" + std::to_string(ref[first]) +
                               " new=" + std::to_string(got[first]))
                                  .c_str());
    Report("m6router n=" + std::to_string(n) +
               " tile=" + (tile ? tile : "default"),
           diff == 0, nums);
  }
  (void)::unsetenv("SUPERROC_INK_ROUTER_TILE");
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_ref);
  (void)hipFree(d_new);
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_router_gemm_exact_test: no HIP device; skipping\n";
    return 77;
  }
  std::mt19937 rng(20261125);
  for (std::uint32_t n : {1U, 3U, 37U, 512U, 2048U}) {
    RunCase(rng, n);
  }
  if (g_fail == 0) {
    std::cout << "inkling2_router_gemm_exact_test ALL PASS\n";
  }
  return g_fail;
}
#endif
