// Router vote test for the two Flint kernels that finish with a last-block
// election (LaunchFlintFusedRouterF16, LaunchFlintFfnHead). Two inputs with
// different, unambiguous winners are launched alternately 4000 times through
// ONE logits buffer and ONE output buffer; after every launch the ids, the
// weights and every logit are checked against a host reference. A stale
// cross-block read shows up as the other input's ids or logits.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_router_vote_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr int kLaunches = 4000;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

template<typename T>
T* Upload(const std::vector<T>& h) {
  T* d = nullptr;
  if (!HipOk(hipMalloc(&d, h.size() * sizeof(T) + 16), "malloc") ||
      !HipOk(
          hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
          "upload")) {
    return nullptr;
  }
  return d;
}

struct Shape {
  std::uint32_t k;
  std::uint32_t n_expert;
  std::uint32_t n_used;
  std::size_t shexp_ff;  // 0: router only
};

// Host reference for one input: logits, then the pick (larger sigmoid + bias
// wins, equal -> lower id), weights = p / sum(p of the picked ones).
struct Expect {
  std::vector<double> logits;
  std::vector<int> ids;
  std::vector<double> weights;
};

std::string Ids(const std::vector<int>& v) {
  std::string s = "{";
  for (std::size_t i = 0; i < v.size(); ++i) {
    s += (i != 0 ? "," : "") + std::to_string(v[i]);
  }
  return s + "}";
}

Expect Reference(const std::vector<__half>& gate, const std::vector<float>& x,
                 const std::vector<float>& bias, const Shape& sh) {
  Expect ex;
  std::vector<double> p(sh.n_expert);
  std::vector<double> sel(sh.n_expert);
  for (std::uint32_t e = 0; e < sh.n_expert; ++e) {
    double dot = 0.0;
    for (std::uint32_t i = 0; i < sh.k; ++i) {
      dot += static_cast<double>(__half2float(gate[e * sh.k + i])) * x[i];
    }
    ex.logits.push_back(dot);
    p[e] = 1.0 / (1.0 + std::exp(-dot));
    sel[e] = p[e] + bias[e];
  }
  std::vector<bool> taken(sh.n_expert, false);
  double sum = 0.0;
  for (std::uint32_t i = 0; i < sh.n_used; ++i) {
    int best = -1;
    for (std::uint32_t e = 0; e < sh.n_expert; ++e) {
      if (!taken[e] && (best < 0 || sel[e] > sel[best])) {
        best = static_cast<int>(e);
      }
    }
    taken[best] = true;
    ex.ids.push_back(best);
    sum += p[best];
  }
  for (int id : ex.ids) {
    ex.weights.push_back(p[id] / sum);
  }
  return ex;
}

int Run(const Shape& sh, bool head) {
  const std::uint32_t half_k = sh.k / 2U;
  // Gate row e: u_e on the first half of k, v_e on the second. Input A is 1
  // on the first half, input B is 1 on the second, so logit_e(A) = u_e *
  // half_k and logit_e(B) = v_e * half_k (all exact in fp16 / fp32).
  // A's picks are experts 0..used-1 with the top one at 3.5 and the rest at
  // -1; B's picks are the last `used` experts, top one the last. Unpicked
  // experts sit at -3, so the top leads the next by 4.5 (> 4).
  std::vector<__half> gate(static_cast<std::size_t>(sh.n_expert) * sh.k);
  for (std::uint32_t e = 0; e < sh.n_expert; ++e) {
    const bool pick_a = e < sh.n_used;
    const bool pick_b = e >= sh.n_expert - sh.n_used;
    const float la = e == 0 ? 3.5F : (pick_a ? -1.0F : -3.0F);
    const float lb = e == sh.n_expert - 1U ? 3.5F : (pick_b ? -1.0F : -3.0F);
    for (std::uint32_t i = 0; i < sh.k; ++i) {
      const float v = (i < half_k ? la : lb) / static_cast<float>(half_k);
      gate[static_cast<std::size_t>(e) * sh.k + i] = __float2half(v);
    }
  }
  std::vector<float> xa(sh.k, 0.0F);
  std::vector<float> xb(sh.k, 0.0F);
  for (std::uint32_t i = 0; i < sh.k; ++i) {
    (i < half_k ? xa : xb)[i] = 1.0F;
  }
  const std::vector<float> bias(sh.n_expert, 0.0F);
  const Expect ea = Reference(gate, xa, bias, sh);
  const Expect eb = Reference(gate, xb, bias, sh);
  if (std::set<int>(ea.ids.begin(), ea.ids.end()) ==
      std::set<int>(eb.ids.begin(), eb.ids.end())) {
    std::cout << "FAIL inputs share the same picks\n";
    return 1;
  }
  float* d_x[2] = {Upload(xa), Upload(xb)};
  __half* d_g = Upload(gate);
  float* d_bias = Upload(bias);
  const std::size_t wbytes =
      sh.shexp_ff * (sh.k / 32U) * 34U;  // Q8_0 rows, all zero
  unsigned char* d_w = nullptr;
  float* d_act = nullptr;
  float* d_logits = nullptr;
  int* d_ids = nullptr;
  float* d_w_out = nullptr;
  if (!HipOk(hipMalloc(&d_logits, sh.n_expert * sizeof(float) + 16), "m1") ||
      !HipOk(hipMalloc(&d_ids, 8 * sizeof(int) + 16), "m2") ||
      !HipOk(hipMalloc(&d_w_out, 8 * sizeof(float) + 16), "m3") ||
      !HipOk(hipMemset(d_logits, 0, sh.n_expert * sizeof(float)), "z1") ||
      !HipOk(hipMemset(d_ids, 0, 8 * sizeof(int)), "z2") ||
      !HipOk(hipMemset(d_w_out, 0, 8 * sizeof(float)), "z3")) {
    return 1;
  }
  if (head) {
    if (!HipOk(hipMalloc(&d_w, wbytes + 16), "m4") ||
        !HipOk(hipMemset(d_w, 0, wbytes + 16), "z4") ||
        !HipOk(hipMalloc(&d_act, sh.shexp_ff * sizeof(float) + 16), "m5")) {
      return 1;
    }
  }
  if (d_x[0] == nullptr || d_x[1] == nullptr || d_g == nullptr ||
      d_bias == nullptr) {
    return 1;
  }
  const char* name = head ? "head" : "router";
  int fail = 0;
  for (int n = 0; n < kLaunches && fail == 0; ++n) {
    const int w = n & 1;
    const Expect& ex = w == 0 ? ea : eb;
    const auto st =
        head ? superroc::hip::LaunchFlintFfnHead(
                   d_x[w], d_g, d_bias, sh.k, sh.n_expert, sh.n_used, d_logits,
                   d_ids, d_w_out, d_w, d_w, d_act, sh.shexp_ff, nullptr)
             : superroc::hip::LaunchFlintFusedRouterF16(
                   d_x[w], d_g, d_bias, sh.k, sh.n_expert, sh.n_used, d_logits,
                   d_ids, d_w_out, nullptr);
    if (!st.ok || !HipOk(hipDeviceSynchronize(), "sync")) {
      std::cout << "FAIL " << name << " launch " << n << " failed\n";
      return 1;
    }
    std::vector<float> logits(sh.n_expert);
    std::vector<int> ids(8);
    std::vector<float> wts(8);
    if (!HipOk(hipMemcpy(logits.data(), d_logits, logits.size() * 4,
                         hipMemcpyDeviceToHost),
               "r1") ||
        !HipOk(hipMemcpy(ids.data(), d_ids, 32, hipMemcpyDeviceToHost), "r2") ||
        !HipOk(hipMemcpy(wts.data(), d_w_out, 32, hipMemcpyDeviceToHost),
               "r3")) {
      return 1;
    }
    ids.resize(sh.n_used);
    double wsum = 0.0;
    bool wok = true;
    for (std::uint32_t i = 0; i < sh.n_used; ++i) {
      wok = wok && std::isfinite(wts[i]) &&
            std::fabs(wts[i] - ex.weights[i]) < 1e-4;
      wsum += wts[i];
    }
    bool lok = true;
    for (std::uint32_t e = 0; e < sh.n_expert; ++e) {
      lok = lok && std::fabs(logits[e] - ex.logits[e]) < 1e-3;
    }
    const bool ids_ok = std::set<int>(ids.begin(), ids.end()) ==
                        std::set<int>(ex.ids.begin(), ex.ids.end());
    if (!ids_ok || !wok || !lok || std::fabs(wsum - 1.0) > 1e-4) {
      std::cout << "FAIL " << name << " k=" << sh.k
                << " n_expert=" << sh.n_expert << " n_used=" << sh.n_used
                << " launch " << n << " input " << (w == 0 ? 'A' : 'B')
                << " got ids " << Ids(ids) << " expected " << Ids(ex.ids)
                << " weights_ok=" << wok << " logits_ok=" << lok
                << " wsum=" << wsum << "\n";
      fail = 1;
    }
  }
  // n_used > n_expert must be refused (n_used <= 8 keeps the old check from
  // doing the refusing).
  const std::uint32_t re = sh.n_expert < 8U ? sh.n_expert : 4U;
  const std::uint32_t ru = re + 1U;
  const bool refused =
      head ? !superroc::hip::LaunchFlintFfnHead(
                  d_x[0], d_g, d_bias, sh.k, re, ru, d_logits, d_ids, d_w_out,
                  d_w, d_w, d_act, sh.shexp_ff, nullptr)
                  .ok
           : !superroc::hip::LaunchFlintFusedRouterF16(d_x[0], d_g, d_bias,
                                                       sh.k, re, ru, d_logits,
                                                       d_ids, d_w_out, nullptr)
                  .ok;
  if (!refused) {
    std::cout << "FAIL " << name << " n_used > n_expert not refused\n";
    fail = 1;
  }
  if (fail == 0) {
    std::cout << "PASS " << name << " k=" << sh.k << " n_expert=" << sh.n_expert
              << " n_used=" << sh.n_used << " shexp_ff=" << sh.shexp_ff
              << " launches=" << kLaunches << " refusal ok\n";
  }
  for (void* p : {static_cast<void*>(d_x[0]), static_cast<void*>(d_x[1]),
                  static_cast<void*>(d_g), static_cast<void*>(d_bias),
                  static_cast<void*>(d_w), static_cast<void*>(d_act),
                  static_cast<void*>(d_logits), static_cast<void*>(d_ids),
                  static_cast<void*>(d_w_out)}) {
    (void)hipFree(p);
  }
  return fail;
}

}  // namespace

int main() {
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "flint_router_vote_test");
  if (gate != 0) {
    return gate;
  }
  int fail = 0;
  const Shape routers[] = {{32, 2, 1, 0}, {64, 33, 4, 0}};
  for (const Shape& sh : routers) {
    fail |= Run(sh, false);
  }
  const Shape heads[] = {{32, 2, 1, 2}, {64, 33, 4, 2}, {64, 33, 4, 6}};
  for (const Shape& sh : heads) {
    fail |= Run(sh, true);
  }
  std::cout << (fail == 0 ? "ROUTER_VOTE PASS" : "ROUTER_VOTE FAIL") << "\n";
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
