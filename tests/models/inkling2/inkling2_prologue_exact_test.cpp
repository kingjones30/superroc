// Fused attention prologue vs the six separate launches, bit for bit.
// Fixed-seed random q/k/v/rel/scales/taus at the real shapes (heads 24,
// kv_heads 8, head_dim 128, rel_dims 16, qk_clip 22.627, rel_clip 8.0,
// eps 1e-6); n in {1, 37, 2048}, with and without taus. memcmp of q, k, v,
// rel after the six old launches vs after the fused launch: 0 differing
// bytes. The wave form (LaunchPrefillAttnPrologueWave) is compared with the
// fused launch the same way, n in {1, 3, 37, 2048, 2049}, with and without
// taus and kv_in_conv. Exit 0 pass, 1 fail, 77 no HIP device.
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

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_prologue_exact_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kRelDims = 16;
constexpr float kQkClip = 22.627F;
constexpr float kRelClip = 8.0F;
constexpr float kEps = 1e-6F;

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

struct DevBuf {
  float* p = nullptr;
  bool ok = false;
};

DevBuf Alloc(std::size_t elems) {
  DevBuf b;
  b.ok = HipOk(hipMalloc(&b.p, elems * sizeof(float)), "malloc");
  return b;
}

bool Put(const std::vector<float>& h, DevBuf& d) {
  return HipOk(
      hipMemcpy(d.p, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice),
      "h2d");
}

bool Get(DevBuf& d, std::vector<float>& h) {
  return HipOk(
      hipMemcpy(h.data(), d.p, h.size() * sizeof(float), hipMemcpyDeviceToHost),
      "d2h");
}

void RunCase(std::mt19937& rng, std::uint32_t n, bool use_taus) {
  const std::size_t q_elems = static_cast<std::size_t>(n) * kHeads * kHeadDim;
  const std::size_t kv_elems =
      static_cast<std::size_t>(n) * kKvHeads * kHeadDim;
  const std::size_t rel_elems = static_cast<std::size_t>(n) * kHeads * kRelDims;
  const std::size_t qs_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t rs_elems = static_cast<std::size_t>(kHeads) * kRelDims;

  std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
  std::uniform_real_distribution<float> tdist(1.0F, 2.0F);
  std::vector<float> q(q_elems), k(kv_elems), v(kv_elems), rel(rel_elems);
  std::vector<float> q_scale(qs_elems), rel_scale(rs_elems);
  std::vector<float> taus(n);
  for (float& x : q)
    x = dist(rng);
  for (float& x : k)
    x = dist(rng);
  for (float& x : v)
    x = dist(rng);
  for (float& x : rel)
    x = dist(rng);
  for (float& x : q_scale)
    x = dist(rng);
  for (float& x : rel_scale)
    x = dist(rng);
  for (float& x : taus)
    x = tdist(rng);

  DevBuf dq = Alloc(q_elems), dk = Alloc(kv_elems), dv = Alloc(kv_elems),
         dr = Alloc(rel_elems);
  DevBuf dq2 = Alloc(q_elems), dk2 = Alloc(kv_elems), dv2 = Alloc(kv_elems),
         dr2 = Alloc(rel_elems);
  DevBuf dqs = Alloc(qs_elems), drs = Alloc(rs_elems), dt = Alloc(n);
  bool ok = dq.ok && dk.ok && dv.ok && dr.ok && dq2.ok && dk2.ok && dv2.ok &&
            dr2.ok && dqs.ok && drs.ok && dt.ok;
  if (ok) {
    ok = Put(q, dq) && Put(k, dk) && Put(v, dv) && Put(rel, dr) &&
         Put(q, dq2) && Put(k, dk2) && Put(v, dv2) && Put(rel, dr2) &&
         Put(q_scale, dqs) && Put(rel_scale, drs) && Put(taus, dt);
  }
  hipStream_t stream = nullptr;
  if (ok) {
    // The six old launches.
    superroc::hip::LaunchPrefillL2Clip(dq.p, dqs.p, dq.p, kHeads, kHeadDim, n,
                                       kQkClip, stream);
    superroc::hip::LaunchPrefillL2Clip(dk.p, nullptr, dk.p, kKvHeads, kHeadDim,
                                       n, kQkClip, stream);
    superroc::hip::LaunchPrefillPerHeadRmsNorm(dv.p, dv.p, kKvHeads, kHeadDim,
                                               n, kEps, stream);
    superroc::hip::LaunchPrefillL2Clip(dr.p, drs.p, dr.p, kHeads, kRelDims, n,
                                       kRelClip, stream);
    if (use_taus) {
      superroc::hip::LaunchPrefillScaleByTau(dq.p, dt.p, kHeads * kHeadDim, n,
                                             stream);
      superroc::hip::LaunchPrefillScaleByTau(dr.p, dt.p, kHeads * kRelDims, n,
                                             stream);
    }
    // The one fused launch.
    superroc::hip::LaunchPrefillAttnPrologue(
        dq2.p, dqs.p, dk2.p, dv2.p, dr2.p, drs.p, use_taus ? dt.p : nullptr, n,
        kHeads, kKvHeads, kHeadDim, kRelDims, kQkClip, kRelClip, kEps, stream);
    ok = HipOk(hipDeviceSynchronize(), "sync");
  }
  std::vector<float> oq(q_elems), okk(kv_elems), ov(kv_elems), orel(rel_elems);
  std::vector<float> nq(q_elems), nk(kv_elems), nv(kv_elems), nrel(rel_elems);
  if (ok) {
    ok = Get(dq, oq) && Get(dk, okk) && Get(dv, ov) && Get(dr, orel) &&
         Get(dq2, nq) && Get(dk2, nk) && Get(dv2, nv) && Get(dr2, nrel);
  }
  const std::vector<float>* olds[4] = {&oq, &okk, &ov, &orel};
  const std::vector<float>* news[4] = {&nq, &nk, &nv, &nrel};
  const char* names[4] = {"q", "k", "v", "rel"};
  for (int t = 0; t < 4; ++t) {
    std::size_t diff = 0;
    std::size_t first = 0;
    if (ok) {
      const std::size_t nb = olds[t]->size() * sizeof(float);
      const auto* a = reinterpret_cast<const unsigned char*>(olds[t]->data());
      const auto* b = reinterpret_cast<const unsigned char*>(news[t]->data());
      for (std::size_t i = 0; i < nb; ++i) {
        if (a[i] != b[i]) {
          if (diff == 0) {
            first = i;
          }
          ++diff;
        }
      }
    } else {
      diff = 1;
    }
    char nums[192];
    std::snprintf(nums, sizeof(nums), "diffbytes=%zu/%zu%s", diff,
                  olds[t]->size() * sizeof(float),
                  diff == 0
                      ? ""
                      : (std::string(" firstbyte=") + std::to_string(first) +
                         " old=" + std::to_string((*olds[t])[first / 4]) +
                         " new=" + std::to_string((*news[t])[first / 4]))
                            .c_str());
    Report("prologue n=" + std::to_string(n) +
               " taus=" + (use_taus ? "on" : "off") + " " + names[t],
           diff == 0, nums);
  }
  (void)hipFree(dq.p);
  (void)hipFree(dk.p);
  (void)hipFree(dv.p);
  (void)hipFree(dr.p);
  (void)hipFree(dq2.p);
  (void)hipFree(dk2.p);
  (void)hipFree(dv2.p);
  (void)hipFree(dr2.p);
  (void)hipFree(dqs.p);
  (void)hipFree(drs.p);
  (void)hipFree(dt.p);
}

// Wave form vs fused launch, bit for bit (q, k, v, rel).
void RunWaveCase(std::mt19937& rng, std::uint32_t n, bool use_taus,
                 bool kv_in_conv) {
  const std::size_t sizes[4] = {
      static_cast<std::size_t>(n) * kHeads * kHeadDim,
      static_cast<std::size_t>(n) * kKvHeads * kHeadDim,
      static_cast<std::size_t>(n) * kKvHeads * kHeadDim,
      static_cast<std::size_t>(n) * kHeads * kRelDims};
  // Wide enough that most rows exceed the clip thresholds, so the sums
  // reach the clipped q, k and rel outputs too.
  std::uniform_real_distribution<float> dist(-4.0F, 4.0F);
  std::uniform_real_distribution<float> tdist(1.0F, 2.0F);
  std::vector<float> host[4];
  for (int t = 0; t < 4; ++t) {
    host[t].resize(sizes[t]);
    for (float& x : host[t])
      x = dist(rng);
  }
  std::vector<float> q_scale(static_cast<std::size_t>(kHeads) * kHeadDim);
  std::vector<float> rel_scale(static_cast<std::size_t>(kHeads) * kRelDims);
  std::vector<float> taus(n);
  for (float& x : q_scale)
    x = dist(rng);
  for (float& x : rel_scale)
    x = dist(rng);
  for (float& x : taus)
    x = tdist(rng);
  DevBuf a[4], b[4];
  bool ok = true;
  for (int t = 0; t < 4; ++t) {
    a[t] = Alloc(sizes[t]);
    b[t] = Alloc(sizes[t]);
    ok = ok && a[t].ok && b[t].ok && Put(host[t], a[t]) && Put(host[t], b[t]);
  }
  DevBuf dqs = Alloc(q_scale.size()), drs = Alloc(rel_scale.size()),
         dt = Alloc(n);
  ok = ok && dqs.ok && drs.ok && dt.ok && Put(q_scale, dqs) &&
       Put(rel_scale, drs) && Put(taus, dt);
  bool launched = false;
  if (ok) {
    superroc::hip::LaunchPrefillAttnPrologue(
        a[0].p, dqs.p, a[1].p, a[2].p, a[3].p, drs.p, use_taus ? dt.p : nullptr,
        n, kHeads, kKvHeads, kHeadDim, kRelDims, kQkClip, kRelClip, kEps,
        nullptr, kv_in_conv);
    launched = superroc::hip::LaunchPrefillAttnPrologueWave(
        b[0].p, dqs.p, b[1].p, b[2].p, b[3].p, drs.p, use_taus ? dt.p : nullptr,
        n, kHeads, kKvHeads, kHeadDim, kRelDims, kQkClip, kRelClip, kEps,
        nullptr, kv_in_conv);
    ok = HipOk(hipDeviceSynchronize(), "sync");
  }
  const char* names[4] = {"q", "k", "v", "rel"};
  for (int t = 0; t < 4; ++t) {
    std::vector<float> ha(sizes[t]), hb(sizes[t]);
    std::size_t diff = 1;
    std::string first;
    if (ok && launched && Get(a[t], ha) && Get(b[t], hb)) {
      diff = 0;
      for (std::size_t i = 0; i < sizes[t]; ++i) {
        if (std::memcmp(&ha[i], &hb[i], sizeof(float)) != 0) {
          if (diff == 0) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " first=%zu old=%a new=%a", i,
                          static_cast<double>(ha[i]),
                          static_cast<double>(hb[i]));
            first = buf;
          }
          ++diff;
        }
      }
    }
    Report("wave n=" + std::to_string(n) +
               " taus=" + (use_taus ? "on" : "off") +
               " kv_in_conv=" + (kv_in_conv ? "on" : "off") + " " + names[t],
           diff == 0, "diff elements=" + std::to_string(diff) + first);
    (void)hipFree(a[t].p);
    (void)hipFree(b[t].p);
  }
  (void)hipFree(dqs.p);
  (void)hipFree(drs.p);
  (void)hipFree(dt.p);
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_prologue_exact_test: no HIP device; skipping\n";
    return 77;
  }
  std::mt19937 rng(20261127);
  for (std::uint32_t n : {1u, 37u, 2048u}) {
    RunCase(rng, n, false);
    RunCase(rng, n, true);
  }
  for (std::uint32_t n : {1u, 3u, 37u, 2048u, 2049u}) {
    for (int m = 0; m < 4; ++m) {
      RunWaveCase(rng, n, (m & 1) != 0, (m & 2) != 0);
    }
  }
  std::cout << (g_fail == 0 ? "PASS" : "FAIL")
            << " inkling2-prologue-exact-test\n";
  return g_fail == 0 ? 0 : 1;
}
#endif
