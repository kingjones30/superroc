// Checks the draft argmax-probability kernel vs a host softmax-max
// reference, plus the confidence-keep rule (first below-floor index, at
// least 1). No model file needed. Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/dspark/dspark_gpu.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dspark_pmax_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;
int g_cases = 0;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  ++g_cases;
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

void CheckKeep() {
  struct Case {
    std::vector<float> p;
    float thr;
    std::uint32_t want;
  };
  const std::vector<Case> cases = {
      {{0.9F, 0.8F, 0.7F}, 0.3F, 3},  // none below: keep all
      {{0.9F, 0.8F, 0.2F}, 0.3F, 2},  // first below at 2
      {{0.1F, 0.8F, 0.7F}, 0.3F, 1},  // below at 0: at least 1
      {{0.3F, 0.3F, 0.3F}, 0.3F, 3},  // equal is not below
      {{}, 0.3F, 0},                  // empty block
      {{0.2F}, 0.3F, 1},              // single row below: at least 1
      {{0.9F, 0.9F, 0.9F, 0.9F, 0.9F, 0.9F, 0.1F}, 0.5F, 6},
      {{0.9F, 0.4F, 0.1F, 0.8F}, 0.5F, 1},  // stops at first below
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const Case& c = cases[i];
    const std::uint32_t got = superroc::models::InkDsparkPminKeepCount(
        c.p.data(), static_cast<std::uint32_t>(c.p.size()), c.thr);
    char nums[128];
    std::snprintf(nums, sizeof(nums), "got=%u want=%u", got, c.want);
    Report("pmax-keep case" + std::to_string(i), got == c.want, nums);
  }
}

void CheckKernel() {
  constexpr int kVocab = 1024;
  constexpr int kRows = 4;
  std::vector<float> logits(static_cast<std::size_t>(kRows) * kVocab, 0.0F);
  std::vector<std::uint32_t> ids(kRows, 0);
  // Row 0: uniform zeros -> argmax 0, p = 1/vocab.
  ids[0] = 0;
  // Row 1: one peaked logit.
  logits[static_cast<std::size_t>(1) * kVocab + 5] = 10.0F;
  ids[1] = 5;
  // Row 2: fixed-seed random logits in [-2, 2].
  {
    std::mt19937 rng(20261127);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    float* row = logits.data() + static_cast<std::size_t>(2) * kVocab;
    for (int i = 0; i < kVocab; ++i) {
      row[i] = dist(rng);
    }
    std::uint32_t best = 0;
    for (int i = 1; i < kVocab; ++i) {
      if (row[i] > row[best]) {
        best = static_cast<std::uint32_t>(i);
      }
    }
    ids[2] = best;
  }
  // Row 3: strictly decreasing ramp -> argmax 0.
  for (int i = 0; i < kVocab; ++i) {
    logits[static_cast<std::size_t>(3) * kVocab + i] =
        -0.01F * static_cast<float>(i);
  }
  ids[3] = 0;
  std::vector<float> got(kRows, 0.0F);
  std::string error;
  if (!superroc::models::DsparkPmaxForTest(logits.data(), ids.data(),
                                           got.data(), kRows, kVocab, &error)) {
    Report("pmax-kernel launch", false, error);
    return;
  }
  for (int r = 0; r < kRows; ++r) {
    const float* row = logits.data() + static_cast<std::size_t>(r) * kVocab;
    const double lmax = row[ids[r]];
    double sum = 0.0;
    for (int i = 0; i < kVocab; ++i) {
      sum += std::exp(static_cast<double>(row[i]) - lmax);
    }
    const double want = 1.0 / sum;
    const double diff = std::fabs(static_cast<double>(got[r]) - want);
    const bool pass = diff <= 1.0e-5 * (want > 1.0 ? want : 1.0);
    char nums[160];
    std::snprintf(nums, sizeof(nums), "got=%.9g want=%.9g diff=%.3g",
                  static_cast<double>(got[r]), want, diff);
    Report("pmax-kernel row" + std::to_string(r), pass, nums);
  }
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_dspark_pmax_test: no HIP device; skipping\n";
    return 77;
  }
  CheckKeep();
  CheckKernel();
  if (g_fail == 0) {
    std::cout << "DSPARK-PMAX-OK exact-cases=" << g_cases << "\n";
  }
  return g_fail;
}
#endif
