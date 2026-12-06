// Flint verify rows, small kernels: LaunchFlintFusedRouterF16Rows,
// LaunchFlintFusedQkRopeRows and LaunchLfm2AddRMSNormRows over R rows must
// write the same bytes as R one-token launches. Router: logits, expert ids
// and weights. Shapes of Flint: k 2048, 256 experts,
// 6 used; R = 1 .. 8; random inputs, and near ties (rows whose inputs differ
// in one element only, a bias that makes several experts score alike).
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_rows_router_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kK = 2048;
constexpr std::uint32_t kExperts = 256;
constexpr std::uint32_t kUsed = 6;
constexpr std::uint32_t kMaxRows = 8;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

}  // namespace

int main() {
  if (const int gate = superroc::test::GateHipDevice(
          superroc::test::HipDeviceRequirement::kOptional,
          "flint_rows_router_test");
      gate != superroc::test::kHipTestSuccess) {
    return gate;
  }
  std::mt19937 rng(20261206);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<std::uint16_t> h_gate(static_cast<std::size_t>(kExperts) * kK);
  for (auto& g : h_gate) {
    g = std::bit_cast<std::uint16_t>(static_cast<_Float16>(dist(rng) * 0.05F));
  }
  float* d_x = nullptr;
  void* d_gate = nullptr;
  float* d_bias = nullptr;
  float* d_logits = nullptr;
  int* d_ids = nullptr;
  float* d_w = nullptr;
  if (!HipOk(hipMalloc(&d_x, kMaxRows * kK * 4), "x") ||
      !HipOk(hipMalloc(&d_gate, h_gate.size() * 2), "gate") ||
      !HipOk(hipMalloc(&d_bias, kExperts * 4), "bias") ||
      !HipOk(hipMalloc(&d_logits, kMaxRows * kExperts * 4), "logits") ||
      !HipOk(hipMalloc(&d_ids, kMaxRows * kUsed * 4), "ids") ||
      !HipOk(hipMalloc(&d_w, kMaxRows * kUsed * 4), "w") ||
      !HipOk(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 2,
                       hipMemcpyHostToDevice),
             "copy gate")) {
    return 1;
  }
  int cases = 0;
  int failures = 0;
  for (int form = 0; form < 3; ++form) {
    for (std::uint32_t rows = 1; rows <= kMaxRows; ++rows) {
      std::vector<float> x(rows * kK);
      for (float& v : x) {
        v = dist(rng);
      }
      if (form == 1) {  // rows differ in one element only
        for (std::uint32_t r = 1; r < rows; ++r) {
          std::memcpy(x.data() + r * kK, x.data(), kK * 4);
          x[r * kK + r] += 1e-3F * static_cast<float>(r);
        }
      }
      std::vector<float> bias(kExperts);
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        bias[e] = form == 2 ? (e % 7U == 0U ? 0.5F : 0.0F) : dist(rng) * 0.1F;
      }
      if (!HipOk(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
                 "x") ||
          !HipOk(hipMemcpy(d_bias, bias.data(), kExperts * 4,
                           hipMemcpyHostToDevice),
                 "bias")) {
        return 1;
      }
      std::vector<float> ref_l(rows * kExperts), got_l(rows * kExperts);
      std::vector<int> ref_i(rows * kUsed), got_i(rows * kUsed);
      std::vector<float> ref_w(rows * kUsed), got_w(rows * kUsed);
      bool ok = true;
      for (std::uint32_t r = 0; r < rows && ok; ++r) {
        ok = superroc::hip::LaunchFlintFusedRouterF16(
                 d_x + r * kK, d_gate, d_bias, kK, kExperts, kUsed,
                 d_logits + r * kExperts, d_ids + r * kUsed, d_w + r * kUsed,
                 nullptr)
                 .ok;
      }
      ok = ok &&
           HipOk(hipMemcpy(ref_l.data(), d_logits, ref_l.size() * 4,
                           hipMemcpyDeviceToHost),
                 "l") &&
           HipOk(hipMemcpy(ref_i.data(), d_ids, ref_i.size() * 4,
                           hipMemcpyDeviceToHost),
                 "i") &&
           HipOk(hipMemcpy(ref_w.data(), d_w, ref_w.size() * 4,
                           hipMemcpyDeviceToHost),
                 "w") &&
           HipOk(hipMemset(d_logits, 0xFF, rows * kExperts * 4), "clear") &&
           HipOk(hipMemset(d_ids, 0xFF, rows * kUsed * 4), "clear") &&
           HipOk(hipMemset(d_w, 0xFF, rows * kUsed * 4), "clear") &&
           superroc::hip::LaunchFlintFusedRouterF16Rows(
               d_x, d_gate, d_bias, kK, kExperts, kUsed, rows, d_logits, d_ids,
               d_w, nullptr)
               .ok &&
           HipOk(hipMemcpy(got_l.data(), d_logits, got_l.size() * 4,
                           hipMemcpyDeviceToHost),
                 "l") &&
           HipOk(hipMemcpy(got_i.data(), d_ids, got_i.size() * 4,
                           hipMemcpyDeviceToHost),
                 "i") &&
           HipOk(hipMemcpy(got_w.data(), d_w, got_w.size() * 4,
                           hipMemcpyDeviceToHost),
                 "w");
      ++cases;
      if (!ok || std::memcmp(ref_l.data(), got_l.data(), ref_l.size() * 4) ||
          std::memcmp(ref_i.data(), got_i.data(), ref_i.size() * 4) ||
          std::memcmp(ref_w.data(), got_w.data(), ref_w.size() * 4)) {
        ++failures;
        std::cout << "DIFF form=" << form << " rows=" << rows
                  << " launch_ok=" << ok << "\n";
      }
    }
  }
  // Election stress: one reused output buffer, two inputs with different
  // picks alternating for 4,000 launches of the rows router, every launch
  // checked against that input's reference from a fresh-buffer launch.
  {
    const std::uint32_t rows = 8;
    std::vector<float> xa(rows * kK), xb(rows * kK), bias(kExperts, 0.0F);
    for (float& v : xa) {
      v = dist(rng);
    }
    for (float& v : xb) {
      v = -dist(rng);
    }
    float *d_xa = nullptr, *d_xb = nullptr;
    int* d_ref_ids = nullptr;
    if (!HipOk(hipMalloc(&d_xa, xa.size() * 4), "xa") ||
        !HipOk(hipMalloc(&d_xb, xb.size() * 4), "xb") ||
        !HipOk(hipMalloc(&d_ref_ids, 2 * rows * kUsed * 4), "ref") ||
        !HipOk(hipMemcpy(d_xa, xa.data(), xa.size() * 4, hipMemcpyHostToDevice),
               "xa") ||
        !HipOk(hipMemcpy(d_xb, xb.data(), xb.size() * 4, hipMemcpyHostToDevice),
               "xb") ||
        !HipOk(
            hipMemcpy(d_bias, bias.data(), kExperts * 4, hipMemcpyHostToDevice),
            "bias")) {
      return 1;
    }
    std::vector<int> ref[2];
    std::vector<float> refw[2];
    for (int k = 0; k < 2; ++k) {
      ref[k].resize(rows * kUsed);
      refw[k].resize(rows * kUsed);
      const bool ok = superroc::hip::LaunchFlintFusedRouterF16Rows(
                          k == 0 ? d_xa : d_xb, d_gate, d_bias, kK, kExperts,
                          kUsed, rows, d_logits, d_ids, d_w, nullptr)
                          .ok &&
                      HipOk(hipDeviceSynchronize(), "sync") &&
                      HipOk(hipMemcpy(ref[k].data(), d_ids, rows * kUsed * 4,
                                      hipMemcpyDeviceToHost),
                            "ref ids") &&
                      HipOk(hipMemcpy(refw[k].data(), d_w, rows * kUsed * 4,
                                      hipMemcpyDeviceToHost),
                            "ref w");
      if (!ok) {
        return 1;
      }
    }
    if (ref[0] == ref[1]) {
      std::cout << "DIFF stress inputs pick the same experts\n";
      ++failures;
    }
    int bad = 0;
    std::vector<int> got(rows * kUsed);
    std::vector<float> gotw(rows * kUsed);
    for (int i = 0; i < 4000 && bad == 0; ++i) {
      const int k = i & 1;
      const bool ok = superroc::hip::LaunchFlintFusedRouterF16Rows(
                          k == 0 ? d_xa : d_xb, d_gate, d_bias, kK, kExperts,
                          kUsed, rows, d_logits, d_ids, d_w, nullptr)
                          .ok &&
                      HipOk(hipMemcpy(got.data(), d_ids, rows * kUsed * 4,
                                      hipMemcpyDeviceToHost),
                            "ids") &&
                      HipOk(hipMemcpy(gotw.data(), d_w, rows * kUsed * 4,
                                      hipMemcpyDeviceToHost),
                            "w");
      if (!ok || got != ref[k] ||
          std::memcmp(gotw.data(), refw[k].data(), gotw.size() * 4) != 0) {
        ++bad;
        std::cout << "DIFF stress launch=" << i << " input=" << k << "\n";
      }
    }
    ++cases;
    failures += bad;
    (void)hipFree(d_xa);
    (void)hipFree(d_xb);
    (void)hipFree(d_ref_ids);
  }
  // q/k norm + rope + fp32/f16 KV writes: 32 q heads, 4 KV heads of 128,
  // rope on and off, positions across a cache of 4,096 x 2 layers.
  {
    constexpr std::uint32_t kHeads = 32, kKv = 4, kHd = 128, kCtx = 4096;
    const std::size_t plane = 2ULL * kCtx * kKv * kHd;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qn = nullptr,
          *d_kn = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    void* d_f16 = nullptr;
    std::uint32_t* d_pos = nullptr;
    const std::size_t qn = kMaxRows * kHeads * kHd, kn = kMaxRows * kKv * kHd;
    if (!HipOk(hipMalloc(&d_q, qn * 4), "q") ||
        !HipOk(hipMalloc(&d_k, kn * 4), "k") ||
        !HipOk(hipMalloc(&d_v, kn * 4), "v") ||
        !HipOk(hipMalloc(&d_qn, kHd * 4), "qn") ||
        !HipOk(hipMalloc(&d_kn, kHd * 4), "kn") ||
        !HipOk(hipMalloc(&d_kc, plane * 4), "kc") ||
        !HipOk(hipMalloc(&d_vc, plane * 4), "vc") ||
        !HipOk(hipMalloc(&d_f16, 2 * plane * 2), "f16") ||
        !HipOk(hipMalloc(&d_pos, kMaxRows * 4), "pos")) {
      return 1;
    }
    std::vector<float> hq(qn), hk(kn), hv(kn), hqn(kHd), hkn(kHd);
    for (auto* vec : {&hq, &hk, &hv, &hqn, &hkn}) {
      for (float& x : *vec) {
        x = dist(rng);
      }
    }
    (void)hipMemcpy(d_qn, hqn.data(), kHd * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_kn, hkn.data(), kHd * 4, hipMemcpyHostToDevice);
    for (std::uint32_t rope = 0; rope < 4; ++rope) {
      // rope bit 1: no F16 plane (the fp32-only KV write).
      void* f16 = (rope & 2U) != 0U ? nullptr : d_f16;
      for (std::uint32_t rows : {2U, 5U, 8U}) {
        std::vector<std::uint32_t> pos(rows);
        for (std::uint32_t r = 0; r < rows; ++r) {
          pos[r] = 4000U + r;
        }
        std::vector<float> ref_q(qn), ref_k(kn), got_q(qn), got_k(kn);
        std::vector<float> ref_kc(plane), got_kc(plane);
        std::vector<std::uint16_t> ref_h(2 * plane), got_h(2 * plane);
        bool ok = true;
        for (int form = 0; form < 2 && ok; ++form) {
          ok = HipOk(hipMemcpy(d_q, hq.data(), qn * 4, hipMemcpyHostToDevice),
                     "q") &&
               HipOk(hipMemcpy(d_k, hk.data(), kn * 4, hipMemcpyHostToDevice),
                     "k") &&
               HipOk(hipMemcpy(d_v, hv.data(), kn * 4, hipMemcpyHostToDevice),
                     "v") &&
               HipOk(hipMemcpy(d_pos, pos.data(), rows * 4,
                               hipMemcpyHostToDevice),
                     "pos") &&
               HipOk(hipMemset(d_kc, 0, plane * 4), "kc") &&
               HipOk(hipMemset(d_vc, 0, plane * 4), "vc") &&
               HipOk(hipMemset(d_f16, 0, 2 * plane * 2), "f16");
          if (form == 0) {
            for (std::uint32_t r = 0; r < rows && ok; ++r) {
              ok = superroc::hip::LaunchFlintFusedQkRope(
                       d_q + r * kHeads * kHd, d_k + r * kKv * kHd,
                       d_v + r * kKv * kHd, d_qn, d_kn, d_kc, d_vc, f16, 1,
                       d_pos + r, rope & 1U, kCtx, kHeads, kKv, kHd, kHd,
                       10000.0F, 1e-6F, plane, nullptr)
                       .ok;
            }
          } else {
            ok = ok && superroc::hip::LaunchFlintFusedQkRopeRows(
                           d_q, d_k, d_v, d_qn, d_kn, d_kc, d_vc, f16, 1, d_pos,
                           rows, rope & 1U, kCtx, kHeads, kKv, kHd, kHd,
                           10000.0F, 1e-6F, plane, nullptr)
                           .ok;
          }
          auto& oq = form == 0 ? ref_q : got_q;
          auto& ok_ = form == 0 ? ref_k : got_k;
          auto& oc = form == 0 ? ref_kc : got_kc;
          auto& oh = form == 0 ? ref_h : got_h;
          ok = ok &&
               HipOk(hipMemcpy(oq.data(), d_q, qn * 4, hipMemcpyDeviceToHost),
                     "rq") &&
               HipOk(hipMemcpy(ok_.data(), d_k, kn * 4, hipMemcpyDeviceToHost),
                     "rk") &&
               HipOk(
                   hipMemcpy(oc.data(), d_kc, plane * 4, hipMemcpyDeviceToHost),
                   "rkc") &&
               HipOk(hipMemcpy(oh.data(), d_f16, 2 * plane * 2,
                               hipMemcpyDeviceToHost),
                     "rh");
        }
        ++cases;
        if (!ok || std::memcmp(ref_q.data(), got_q.data(), qn * 4) ||
            std::memcmp(ref_k.data(), got_k.data(), kn * 4) ||
            std::memcmp(ref_kc.data(), got_kc.data(), plane * 4) ||
            std::memcmp(ref_h.data(), got_h.data(), 4 * plane)) {
          ++failures;
          std::cout << "DIFF qkrope rope=" << rope << " rows=" << rows
                    << " launch_ok=" << ok << "\n";
        }
      }
    }
    for (void* ptr :
         {static_cast<void*>(d_q), static_cast<void*>(d_k),
          static_cast<void*>(d_v), static_cast<void*>(d_qn),
          static_cast<void*>(d_kn), static_cast<void*>(d_kc),
          static_cast<void*>(d_vc), d_f16, static_cast<void*>(d_pos)}) {
      (void)hipFree(ptr);
    }
  }
  // Residual add + RMSNorm over rows of 2,048.
  {
    float *d_h = nullptr, *d_a = nullptr, *d_wn = nullptr, *d_o = nullptr;
    const std::size_t n = kMaxRows * kK;
    if (!HipOk(hipMalloc(&d_h, n * 4), "h") ||
        !HipOk(hipMalloc(&d_a, n * 4), "a") ||
        !HipOk(hipMalloc(&d_wn, kK * 4), "wn") ||
        !HipOk(hipMalloc(&d_o, n * 4), "o")) {
      return 1;
    }
    std::vector<float> hh(n), ha(n), hw(kK);
    for (auto* vec : {&hh, &ha, &hw}) {
      for (float& x : *vec) {
        x = dist(rng);
      }
    }
    (void)hipMemcpy(d_a, ha.data(), n * 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_wn, hw.data(), kK * 4, hipMemcpyHostToDevice);
    for (std::uint32_t rows : {1U, 3U, 8U}) {
      std::vector<float> ref_h(n), ref_o(n), got_h(n), got_o(n);
      bool ok = true;
      for (int form = 0; form < 2 && ok; ++form) {
        ok = HipOk(hipMemcpy(d_h, hh.data(), n * 4, hipMemcpyHostToDevice),
                   "h") &&
             HipOk(hipMemset(d_o, 0, n * 4), "o");
        if (form == 0) {
          for (std::uint32_t r = 0; r < rows && ok; ++r) {
            ok = superroc::hip::LaunchLfm2AddRMSNorm(d_h + r * kK, d_a + r * kK,
                                                     d_wn, d_o + r * kK, kK,
                                                     1e-6F, nullptr)
                     .ok;
          }
        } else {
          ok = ok && superroc::hip::LaunchLfm2AddRMSNormRows(
                         d_h, d_a, d_wn, d_o, rows, kK, 1e-6F, nullptr)
                         .ok;
        }
        ok = ok &&
             HipOk(hipMemcpy(form == 0 ? ref_h.data() : got_h.data(), d_h,
                             n * 4, hipMemcpyDeviceToHost),
                   "rh") &&
             HipOk(hipMemcpy(form == 0 ? ref_o.data() : got_o.data(), d_o,
                             n * 4, hipMemcpyDeviceToHost),
                   "ro");
      }
      ++cases;
      if (!ok || std::memcmp(ref_h.data(), got_h.data(), n * 4) ||
          std::memcmp(ref_o.data(), got_o.data(), n * 4)) {
        ++failures;
        std::cout << "DIFF addnorm rows=" << rows << " launch_ok=" << ok
                  << "\n";
      }
    }
    (void)hipFree(d_h);
    (void)hipFree(d_a);
    (void)hipFree(d_wn);
    (void)hipFree(d_o);
  }
  (void)hipFree(d_x);
  (void)hipFree(d_gate);
  (void)hipFree(d_bias);
  (void)hipFree(d_logits);
  (void)hipFree(d_ids);
  (void)hipFree(d_w);
  std::cout << "flint_rows_router_test cases=" << cases
            << " failures=" << failures << "\n";
  std::cout << (failures == 0 ? "PASS\n" : "FAIL\n");
  return failures == 0 ? 0 : 1;
}
#endif  // defined(ENGINE_ENABLE_HIP)
