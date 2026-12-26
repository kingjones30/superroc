// DFlash2 layers: fused attention-output
// dynamic conv (side 1) + residual add + RMSNorm vs the three separate
// launches on synthetic rows. The fusion keeps the conv tap order and the
// generic RMSNorm reduction order, so both routes must agree bitwise.
// No model file needed. Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dflash_conv_resnorm_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::cout << "FAIL hip " << what << ": " << hipGetErrorString(err) << "\n";
    g_fail = 1;
    return false;
  }
  return true;
}

bool Up(void* dst, const void* src, std::size_t bytes) {
  return HipOk(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "H2D") &&
         HipOk(hipDeviceSynchronize(), "sync");
}

bool Down(void* dst, const void* src, std::size_t bytes) {
  return HipOk(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "D2H");
}

void RunCase(std::uint32_t tokens, std::uint32_t hidden,
             std::uint32_t kernel_size, std::uint32_t group_size,
             std::uint32_t side, std::mt19937& rng) {
  std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
  const std::size_t row = hidden;
  const std::size_t total = static_cast<std::size_t>(tokens) * row;
  const std::uint32_t groups = hidden / group_size;
  const std::size_t coeff_total =
      static_cast<std::size_t>(tokens) * 2U * kernel_size * groups;
  const std::size_t base_total =
      static_cast<std::size_t>(2U) * kernel_size * hidden;
  std::vector<float> conv_in(total), coeff(coeff_total), base(base_total),
      resid(total), weight(hidden);
  for (float& v : conv_in)
    v = uni(rng);
  for (float& v : coeff)
    v = 0.1F * uni(rng);
  for (float& v : base)
    v = 0.1F * uni(rng);
  for (float& v : resid)
    v = uni(rng);
  for (float& v : weight)
    v = 0.5F + 0.5F * uni(rng);
  const float eps = 1e-6F;

  float *d_in = nullptr, *d_coeff = nullptr, *d_base = nullptr,
        *d_res = nullptr, *d_tmp = nullptr, *d_res2 = nullptr, *d_w = nullptr,
        *d_out = nullptr, *d_out2 = nullptr;
  bool ok =
      HipOk(hipMalloc(&d_in, total * sizeof(float)), "malloc in") &&
      HipOk(hipMalloc(&d_coeff, coeff_total * sizeof(float)), "malloc coeff") &&
      HipOk(hipMalloc(&d_base, base_total * sizeof(float)), "malloc base") &&
      HipOk(hipMalloc(&d_res, total * sizeof(float)), "malloc res") &&
      HipOk(hipMalloc(&d_tmp, total * sizeof(float)), "malloc tmp") &&
      HipOk(hipMalloc(&d_res2, total * sizeof(float)), "malloc res2") &&
      HipOk(hipMalloc(&d_w, hidden * sizeof(float)), "malloc w") &&
      HipOk(hipMalloc(&d_out, total * sizeof(float)), "malloc out") &&
      HipOk(hipMalloc(&d_out2, total * sizeof(float)), "malloc out2");
  if (!ok) {
    return;
  }
  ok = Up(d_in, conv_in.data(), total * sizeof(float)) &&
       Up(d_coeff, coeff.data(), coeff_total * sizeof(float)) &&
       Up(d_base, base.data(), base_total * sizeof(float)) &&
       Up(d_res, resid.data(), total * sizeof(float)) &&
       Up(d_res2, resid.data(), total * sizeof(float)) &&
       Up(d_w, weight.data(), hidden * sizeof(float));
  if (!ok) {
    return;
  }
  // Unfused route: conv -> add -> norm.
  superroc::hip::kernels::LaunchDFlashGroupedDynamicConv(
      d_in, d_coeff, d_base, d_tmp, tokens, hidden, kernel_size, group_size,
      side, nullptr);
  superroc::hip::LaunchBatchedResidualAdd(d_res, d_tmp, d_res, tokens, hidden,
                                          nullptr);
  superroc::hip::LaunchBatchedRMSNorm(d_res, d_w, d_out, nullptr, tokens,
                                      hidden, eps, nullptr);
  // Fused route.
  superroc::hip::kernels::LaunchDFlashConvResidualRMSNorm(
      d_in, d_coeff, d_base, d_res2, d_res2, d_w, d_out2, tokens, hidden,
      kernel_size, group_size, side, eps, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "route sync")) {
    return;
  }
  std::vector<float> res_a(total), res_b(total), out_a(total), out_b(total);
  if (!Down(res_a.data(), d_res, total * sizeof(float)) ||
      !Down(res_b.data(), d_res2, total * sizeof(float)) ||
      !Down(out_a.data(), d_out, total * sizeof(float)) ||
      !Down(out_b.data(), d_out2, total * sizeof(float))) {
    return;
  }
  float worst_res = 0.0F, worst_out = 0.0F;
  for (std::size_t i = 0; i < total; ++i) {
    worst_res = std::max(worst_res, OrInf(std::fabs(res_a[i] - res_b[i])));
    worst_out = std::max(worst_out, OrInf(std::fabs(out_a[i] - out_b[i])));
  }
  char nums[256];
  std::snprintf(nums, sizeof(nums),
                "tokens=%u hidden=%u side=%u worst_res=%.8f worst_out=%.8f",
                tokens, hidden, side, worst_res, worst_out);
  const bool pass = worst_res == 0.0F && worst_out == 0.0F;
  Report("conv-resnorm-equals-unfused", pass, nums);
  hipFree(d_in);
  hipFree(d_coeff);
  hipFree(d_base);
  hipFree(d_res);
  hipFree(d_tmp);
  hipFree(d_res2);
  hipFree(d_w);
  hipFree(d_out);
  hipFree(d_out2);
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP no HIP device\n";
    return 77;
  }
  std::mt19937 rng(20261215);
  // Serving shape (hidden 2304, group 16, kernel 2) plus a narrow shape,
  // both conv sides, at draft widths 1..8.
  for (std::uint32_t t = 1; t <= 8; ++t) {
    RunCase(t, 2304, 2, 16, 1, rng);
  }
  RunCase(8, 256, 2, 16, 1, rng);
  RunCase(8, 256, 2, 16, 0, rng);
  RunCase(1, 2304, 2, 16, 1, rng);
  std::cout << (g_fail ? "FAIL inkling2_dflash_conv_resnorm_test\n"
                       : "PASS inkling2_dflash_conv_resnorm_test\n");
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
