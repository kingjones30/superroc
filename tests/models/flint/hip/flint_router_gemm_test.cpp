// Flint prompt router product: the engine F16 GEMM against the library
// call on random [256][2048] half weights and [rows][2048] half rows.
// Each score stays within 1e-3 of that row's largest library score, and
// the same row keeps the same bits in passes of 64, 100 and 1,024 rows.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/or_inf.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_router_gemm_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

namespace {

namespace qfn = superroc::models::qwen38_flash_next::rocm;

constexpr std::size_t kM = 256;
constexpr std::size_t kK = 2048;
constexpr float kTol = 1.0e-3F;

int g_fail = 0;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  g_fail = 1;
  return false;
}

bool BlasOk(hipblasStatus_t st, const char* what) {
  if (st == HIPBLAS_STATUS_SUCCESS) {
    return true;
  }
  std::cerr << "FAIL blas " << what << " code=" << static_cast<int>(st) << "\n";
  g_fail = 1;
  return false;
}

bool LibraryGemm(hipblasHandle_t handle, const void* w, const void* x, float* y,
                 std::size_t rows) {
  const float one = 1.0F;
  const float zero = 0.0F;
  return BlasOk(hipblasSetStream(handle, nullptr), "stream") &&
         BlasOk(hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                              static_cast<int>(kM), static_cast<int>(rows),
                              static_cast<int>(kK), &one, w, HIP_R_16F,
                              static_cast<int>(kK), x, HIP_R_16F,
                              static_cast<int>(kK), &zero, y, HIP_R_32F,
                              static_cast<int>(kM), HIPBLAS_COMPUTE_32F,
                              HIPBLAS_GEMM_DEFAULT),
                "gemm");
}

bool OwnGemm(const void* w, const __half* x, float* y, std::size_t rows) {
  if (!qfn::UnquantizedF16Gemm(w, x, y, rows, kM, kK, nullptr)) {
    std::cerr << "FAIL UnquantizedF16Gemm declined rows=" << rows << "\n";
    g_fail = 1;
    return false;
  }
  return true;
}

}  // namespace

int main() {
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "flint_router_gemm_test");
  if (gate != 0) {
    return gate;
  }

  std::mt19937 rng(20261226);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<__half> h_w(kM * kK);
  for (__half& v : h_w) {
    v = __float2half(dist(rng) * 0.05F);
  }

  void* d_w = nullptr;
  __half* d_x = nullptr;
  float* d_lib = nullptr;
  float* d_own = nullptr;
  hipblasHandle_t blas = nullptr;
  constexpr std::size_t kMaxRows = 4096;
  if (!HipOk(hipMalloc(&d_w, h_w.size() * sizeof(__half)), "w") ||
      !HipOk(hipMalloc(&d_x, kMaxRows * kK * sizeof(__half)), "x") ||
      !HipOk(hipMalloc(&d_lib, kMaxRows * kM * sizeof(float)), "lib") ||
      !HipOk(hipMalloc(&d_own, kMaxRows * kM * sizeof(float)), "own") ||
      !HipOk(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy w") ||
      !BlasOk(hipblasCreate(&blas), "create")) {
    return 1;
  }

  const std::size_t shapes[] = {64, 100, 1024, 4096};
  for (const std::size_t rows : shapes) {
    std::vector<__half> h_x(rows * kK);
    for (__half& v : h_x) {
      v = __float2half(dist(rng));
    }
    if (!HipOk(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "copy x") ||
        !LibraryGemm(blas, d_w, d_x, d_lib, rows) ||
        !OwnGemm(d_w, d_x, d_own, rows) ||
        !HipOk(hipDeviceSynchronize(), "sync")) {
      hipblasDestroy(blas);
      return 1;
    }
    std::vector<float> lib(rows * kM);
    std::vector<float> own(rows * kM);
    if (!HipOk(hipMemcpy(lib.data(), d_lib, lib.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "lib") ||
        !HipOk(hipMemcpy(own.data(), d_own, own.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "own")) {
      hipblasDestroy(blas);
      return 1;
    }
    float worst = 0.0F;
    for (std::size_t r = 0; r < rows; ++r) {
      float peak = 0.0F;
      for (std::size_t e = 0; e < kM; ++e) {
        peak = std::max(peak, std::fabs(lib[r * kM + e]));
      }
      const float lim = kTol * (peak > 0.0F ? peak : 1.0F);
      for (std::size_t e = 0; e < kM; ++e) {
        const float gap = std::fabs(own[r * kM + e] - lib[r * kM + e]);
        worst = std::max(worst, superroc::test::OrInf(gap));
        if (!(gap <= lim)) {
          std::cerr << "FAIL rows=" << rows << " row=" << r << " expert=" << e
                    << " gap=" << gap << " lim=" << lim << "\n";
          g_fail = 1;
        }
      }
    }
    std::cout << (g_fail ? "FAIL " : "PASS ") << "rows=" << rows
              << " max_abs=" << worst << "\n";
  }

  const auto same_prefix = [&](const std::vector<float>& a,
                               const std::vector<float>& b, std::size_t rows,
                               const char* what) {
    if (a.size() < rows * kM || b.size() < rows * kM ||
        std::memcmp(a.data(), b.data(), rows * kM * sizeof(float)) != 0) {
      std::cerr << "FAIL bits " << what << "\n";
      g_fail = 1;
    } else {
      std::cout << "PASS bits " << what << "\n";
    }
  };
  // Same prefix rows: a 64-row pass is the first 64 of the longer ones
  // only if the longer inputs reuse those rows. Rebuild matching prefixes.
  {
    std::mt19937 rng2(20261226);
    std::normal_distribution<float> dist2(0.0F, 1.0F);
    for (__half& v : h_w) {
      v = __float2half(dist2(rng2) * 0.05F);
    }
    std::vector<__half> x1024(1024 * kK);
    for (__half& v : x1024) {
      v = __float2half(dist2(rng2));
    }
    if (!HipOk(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "copy w2")) {
      hipblasDestroy(blas);
      return 1;
    }
    const auto run_prefix = [&](std::size_t rows, std::vector<float>* out) {
      if (!HipOk(hipMemcpy(d_x, x1024.data(), rows * kK * sizeof(__half),
                           hipMemcpyHostToDevice),
                 "copy prefix") ||
          !OwnGemm(d_w, d_x, d_own, rows) ||
          !HipOk(hipDeviceSynchronize(), "sync prefix")) {
        return false;
      }
      out->assign(rows * kM, 0.0F);
      return HipOk(hipMemcpy(out->data(), d_own, out->size() * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "prefix");
    };
    std::vector<float> p64, p100, p1024;
    if (!run_prefix(64, &p64) || !run_prefix(100, &p100) ||
        !run_prefix(1024, &p1024)) {
      hipblasDestroy(blas);
      return 1;
    }
    same_prefix(p64, p100, 64, "64 vs 100");
    same_prefix(p64, p1024, 64, "64 vs 1024");
    same_prefix(p100, p1024, 100, "100 vs 1024");
  }

  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_lib);
  hipFree(d_own);
  hipblasDestroy(blas);
  return g_fail ? 1 : 0;
}
#endif
