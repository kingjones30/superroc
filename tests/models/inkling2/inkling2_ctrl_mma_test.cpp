// PrefillControlDownMmaKernel (norm folded in) vs (a) + DownOld.
// PrefillControlGainForgetMmaKernel (+ combine) vs (a) + DownOld +
// GainForget<true> on a copy of cur, comparing the final cur.
// Fixed-seed random cur/msg [n][2304], down [64][4608] and gain/forget
// [2304][64] at the real shapes; n in {1, 37, 2048}. Reports max abs and
// max relative error of gate_ranked [n][64] (c1mma) and of the final cur
// [n][2304] (c2mma). PASS when max |new - ref| <= 2e-3 * max(1, |ref|)
// for every element of both, else FAIL. Exit 0 pass, 1 fail, 77 no device.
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
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_ctrl_mma_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

constexpr std::uint32_t kHidden = 2304;
constexpr std::uint32_t kRank = 64;
constexpr std::uint32_t kK2 = 2 * kHidden;
constexpr double kTol = 2.0e-3;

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

// Every device buffer is allocated up front and lives until main returns:
// the F16 builder caches by device pointer, so freeing a weight buffer and
// reallocating the same address mid-run would alias a stale entry.
struct KeepAlive {
  std::vector<void*> ptrs;
  ~KeepAlive() {
    for (void* p : ptrs) {
      (void)hipFree(p);
    }
  }
};

void* DevAlloc(KeepAlive& keep, std::size_t bytes, const char* what) {
  void* p = nullptr;
  if (!HipOk(hipMalloc(&p, bytes == 0 ? 16 : bytes), what)) {
    return nullptr;
  }
  keep.ptrs.push_back(p);
  return p;
}

bool DevCopyTo(void* dst, const void* src, std::size_t bytes,
               const char* what) {
  return HipOk(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), what);
}

bool DevCopyFrom(void* dst, const void* src, std::size_t bytes,
                 const char* what) {
  return HipOk(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), what);
}

void CheckVec(const std::string& cas, const std::vector<float>& ref,
              const std::vector<float>& got) {
  double max_abs = 0.0;
  double max_rel = 0.0;
  bool pass = true;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double abs = std::fabs(static_cast<double>(got[i]) - ref[i]);
    const double rel =
        abs / std::max(1.0, std::fabs(static_cast<double>(ref[i])));
    max_abs = std::max(max_abs, abs);
    max_rel = std::max(max_rel, OrInf(rel));
    if (abs > kTol * std::max(1.0, std::fabs(static_cast<double>(ref[i])))) {
      pass = false;
    }
  }
  char nums[192];
  std::snprintf(nums, sizeof(nums), "max_abs=%.6g max_rel=%.6g tol=%.4g",
                max_abs, max_rel, kTol);
  Report(cas, pass, nums);
}

void RunCase(KeepAlive& keep, std::mt19937& rng, std::uint32_t n) {
  const std::size_t cur_elems = static_cast<std::size_t>(n) * kHidden;
  const std::size_t pair_elems = static_cast<std::size_t>(n) * kK2;
  const std::size_t down_elems = static_cast<std::size_t>(kRank) * kK2;
  const std::size_t gate_elems = static_cast<std::size_t>(n) * kRank;
  const std::size_t gf_elems = static_cast<std::size_t>(kHidden) * kRank;

  // Magnitudes are real-scale: cur/msg are normalized by the kernel so only
  // their shape matters (+/-2 like the router exact test); down and
  // gain/forget match the measured file RMS 0.0147 (uniform +/-0.025 has RMS
  // 0.0144). O(1) weights would drown the 2e-3 gate in F16 quantization noise,
  // which is benign in production (PPL/texts gate that).
  std::uniform_real_distribution<float> act(-2.0F, 2.0F);
  std::uniform_real_distribution<float> wgt(-0.025F, 0.025F);
  std::vector<float> cur(cur_elems), msg(cur_elems), down(down_elems);
  std::vector<float> gain_w(gf_elems), forget_w(gf_elems);
  for (float& v : cur)
    v = act(rng);
  for (float& v : msg)
    v = act(rng);
  for (float& v : down)
    v = wgt(rng);
  for (float& v : gain_w)
    v = wgt(rng);
  for (float& v : forget_w)
    v = wgt(rng);

  float* d_cur = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc cur"));
  float* d_msg = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc msg"));
  float* d_down = static_cast<float*>(
      DevAlloc(keep, down_elems * sizeof(float), "malloc down"));
  float* d_gain_w = static_cast<float*>(
      DevAlloc(keep, gf_elems * sizeof(float), "malloc gain"));
  float* d_forget_w = static_cast<float*>(
      DevAlloc(keep, gf_elems * sizeof(float), "malloc forget"));
  float* d_pair = static_cast<float*>(
      DevAlloc(keep, pair_elems * sizeof(float), "malloc pair"));
  float* d_ref = static_cast<float*>(
      DevAlloc(keep, gate_elems * sizeof(float), "malloc ref"));
  float* d_new = static_cast<float*>(
      DevAlloc(keep, gate_elems * sizeof(float), "malloc new"));
  float* d_cur_ref = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc cur_ref"));
  float* d_cur_new = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc cur_new"));
  float* d_gain = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc gbuf"));
  float* d_forget = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc fbuf"));
  if (d_cur == nullptr || d_msg == nullptr || d_down == nullptr ||
      d_gain_w == nullptr || d_forget_w == nullptr || d_pair == nullptr ||
      d_ref == nullptr || d_new == nullptr || d_cur_ref == nullptr ||
      d_cur_new == nullptr || d_gain == nullptr || d_forget == nullptr) {
    return;
  }
  if (!DevCopyTo(d_cur, cur.data(), cur_elems * sizeof(float), "copy cur") ||
      !DevCopyTo(d_msg, msg.data(), cur_elems * sizeof(float), "copy msg") ||
      !DevCopyTo(d_down, down.data(), down_elems * sizeof(float),
                 "copy down") ||
      !DevCopyTo(d_gain_w, gain_w.data(), gf_elems * sizeof(float),
                 "copy gain") ||
      !DevCopyTo(d_forget_w, forget_w.data(), gf_elems * sizeof(float),
                 "copy forget") ||
      !DevCopyTo(d_cur_ref, cur.data(), cur_elems * sizeof(float),
                 "copy cur_ref") ||
      !DevCopyTo(d_cur_new, cur.data(), cur_elems * sizeof(float),
                 "copy cur_new")) {
    return;
  }

  hipStream_t stream = nullptr;
  bool ok = true;
  try {
    // Reference: (a) the row norms, then the old (b) down kernel, then
    // GainForget<true> (fused combine) on the copy of cur.
    superroc::hip::LaunchPrefillControlNorm(d_cur, d_msg, d_pair, kHidden, n,
                                            stream);
    superroc::hip::LaunchPrefillControlDownOld(d_pair, d_down, d_ref, n, kK2,
                                               stream);
    superroc::hip::LaunchPrefillControlGainForgetCombineRef(
        d_ref, d_gain_w, d_forget_w, d_gain, d_forget, n, kHidden, d_cur_ref,
        d_cur_ref, d_msg, stream);
  } catch (const std::exception& e) {
    std::cerr << "FAIL n=" << n << " ref threw: " << e.what() << "\n";
    g_fail = 1;
    ok = false;
  }
  const void* down16 = nullptr;
  const void* gain16 = nullptr;
  const void* forget16 = nullptr;
  if (ok) {
    try {
      // New path: the F16 copies the loader builds, then the MMA kernels.
      down16 = superroc::hip::Inkling2CtrlWeightF16(d_down, down_elems, stream);
      gain16 = superroc::hip::Inkling2CtrlWeightF16(d_gain_w, gf_elems, stream);
      forget16 =
          superroc::hip::Inkling2CtrlWeightF16(d_forget_w, gf_elems, stream);
      superroc::hip::LaunchPrefillControlDownMma(d_cur, d_msg, down16, d_new, n,
                                                 kHidden, stream);
      superroc::hip::LaunchPrefillControlGainForgetMma(
          d_new, gain16, forget16, d_cur_new, d_cur_new, d_msg, n, kHidden,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL n=" << n << " new threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> ref(gate_elems), got(gate_elems);
  std::vector<float> ref_cur(cur_elems), got_cur(cur_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         DevCopyFrom(ref.data(), d_ref, gate_elems * sizeof(float),
                     "copy ref") &&
         DevCopyFrom(got.data(), d_new, gate_elems * sizeof(float),
                     "copy new") &&
         DevCopyFrom(ref_cur.data(), d_cur_ref, cur_elems * sizeof(float),
                     "copy cur_ref") &&
         DevCopyFrom(got_cur.data(), d_cur_new, cur_elems * sizeof(float),
                     "copy cur_new");
  }
  if (!ok) {
    return;
  }
  CheckVec("c1mma n=" + std::to_string(n), ref, got);
  CheckVec("c2mma n=" + std::to_string(n), ref_cur, got_cur);
}

// One process, many launches of the (a) row norms. The kernel reduces the
// cur row's sum of squares into shared slot 0, every thread reads that total,
// then thread 0 stores the msg row's partial sum into the same slot. A wave
// that read the slot late would normalize its cur columns with 900 (thread
// 0's nine msg squares of 10 * 10) instead of 2304 (all cur squares of 1),
// so those gate_pair values would be 1.6 instead of 1. Every launch is
// compared with the exact answer. Returns the number of wrong launches.
long RepeatControlNorm(KeepAlive& keep, int launches) {
  constexpr std::uint32_t kRows = 64;
  constexpr float kEps = 1.0e-6F;
  const std::size_t cur_elems = static_cast<std::size_t>(kRows) * kHidden;
  const std::size_t pair_elems = static_cast<std::size_t>(kRows) * kK2;
  const std::vector<float> cur(cur_elems, 1.0F);
  const std::vector<float> msg(cur_elems, 10.0F);
  float* d_cur = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc repeat cur"));
  float* d_msg = static_cast<float*>(
      DevAlloc(keep, cur_elems * sizeof(float), "malloc repeat msg"));
  float* d_pair = static_cast<float*>(
      DevAlloc(keep, pair_elems * sizeof(float), "malloc repeat pair"));
  if (d_cur == nullptr || d_msg == nullptr || d_pair == nullptr ||
      !DevCopyTo(d_cur, cur.data(), cur_elems * sizeof(float),
                 "copy repeat cur") ||
      !DevCopyTo(d_msg, msg.data(), cur_elems * sizeof(float),
                 "copy repeat msg")) {
    return 1;
  }
  const float want_cur = 1.0F / std::sqrt(1.0F + kEps);
  const float want_msg = 10.0F / std::sqrt(100.0F + kEps);
  std::vector<float> pair(pair_elems);
  long wrong = 0;
  for (int launch = 0; launch < launches; ++launch) {
    try {
      superroc::hip::LaunchPrefillControlNorm(d_cur, d_msg, d_pair, kHidden,
                                              kRows, nullptr);
    } catch (const std::exception& e) {
      std::cerr << "FAIL repeat norm threw: " << e.what() << "\n";
      return 1;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync repeat") ||
        !DevCopyFrom(pair.data(), d_pair, pair_elems * sizeof(float),
                     "copy repeat pair")) {
      return 1;
    }
    bool ok = true;
    for (std::size_t i = 0; i < pair_elems && ok; ++i) {
      const float want = (i % kK2) < kHidden ? want_cur : want_msg;
      ok = std::fabs(pair[i] - want) <= 1.0e-4F;
    }
    wrong += ok ? 0 : 1;
  }
  Report("ctrl-norm-repeat", wrong == 0,
         "launches=" + std::to_string(launches) +
             " wrong=" + std::to_string(wrong));
  return wrong;
}

}  // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_ctrl_mma_test: no HIP device; skipping\n";
    return 77;
  }
  KeepAlive keep;
  std::mt19937 rng(20261127);
  for (std::uint32_t n : {1U, 37U, 2048U}) {
    RunCase(keep, rng, n);
  }
  // Optional argument: the number of launches of the norm repeat check.
  const int launches = argc > 1 ? std::atoi(argv[1]) : 200;
  if (launches <= 0) {
    std::cerr << "usage: " << argv[0] << " [launches]\n";
    return 1;
  }
  RepeatControlNorm(keep, launches);
  if (g_fail == 0) {
    std::cout << "inkling2_ctrl_mma_test ALL PASS\n";
  }
  return g_fail;
}
#endif
