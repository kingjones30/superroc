// DFlash2 device-position kernels: the wave
// attention and the QK-norm+RoPE that read the block position from device
// memory must reproduce the host-position routes the executor runs today,
// at several positions (below, at and past the sliding window), so one
// captured proposal graph can replay at every position. No model file
// needed. Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dflash_graph_test built without HIP\n";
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
  if (err == hipSuccess) {
    return true;
  }
  std::cout << "FAIL hip " << what << ": " << hipGetErrorString(err) << "\n";
  g_fail = 1;
  return false;
}

float* AllocFloats(std::size_t count) {
  void* p = nullptr;
  if (!HipOk(hipMalloc(&p, count * sizeof(float)), "hipMalloc")) {
    return nullptr;
  }
  return static_cast<float*>(p);
}

bool Upload(float* dst, const std::vector<float>& src) {
  return HipOk(hipMemcpy(dst, src.data(), src.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "hipMemcpy H2D");
}

bool Download(std::vector<float>& dst, const float* src) {
  return HipOk(hipMemcpy(dst.data(), src, dst.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "hipMemcpy D2H");
}

float MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = 0.0F;
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    worst = std::max(worst, OrInf(std::fabs(a[i] - b[i])));
  }
  return worst;
}

bool TestQKNormRoPE(std::mt19937& rng, std::uint32_t rows,
                    std::uint32_t rotary_dim, std::uint32_t pos,
                    float* worst_out) {
  constexpr std::uint32_t kHeads = 32;
  constexpr std::uint32_t kKvHeads = 8;
  constexpr std::uint32_t kHeadDim = 128;
  constexpr float kTheta = 500000.0F;
  constexpr float kEps = 1e-6F;
  std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
  std::vector<float> q0(static_cast<std::size_t>(rows) * kHeads * kHeadDim);
  std::vector<float> k0(static_cast<std::size_t>(rows) * kKvHeads * kHeadDim);
  std::vector<float> qw(kHeadDim), kw(kHeadDim);
  for (float& v : q0)
    v = uni(rng);
  for (float& v : k0)
    v = uni(rng);
  for (float& v : qw)
    v = 0.5F + 0.5F * uni(rng);
  for (float& v : kw)
    v = 0.5F + 0.5F * uni(rng);

  float* d_qa = AllocFloats(q0.size());
  float* d_ka = AllocFloats(k0.size());
  float* d_qb = AllocFloats(q0.size());
  float* d_kb = AllocFloats(k0.size());
  float* d_qw = AllocFloats(qw.size());
  float* d_kw = AllocFloats(kw.size());
  std::uint32_t* d_pos = nullptr;
  bool ok = d_qa && d_ka && d_qb && d_kb && d_qw && d_kw &&
            HipOk(hipMalloc(&d_pos, sizeof(std::uint32_t)), "hipMalloc pos");
  ok = ok && Upload(d_qa, q0) && Upload(d_ka, k0) && Upload(d_qb, q0) &&
       Upload(d_kb, k0) && Upload(d_qw, qw) && Upload(d_kw, kw) &&
       HipOk(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice),
             "hipMemcpy pos");
  if (!ok) {
    return false;
  }
  // Host-position oracle: the executor's fused launcher, in place, no caches.
  superroc::hip::LaunchBatchedFusedQKNormRoPEKvWrite(
      d_qa, d_ka, d_ka, d_qw, d_kw, d_qa, d_ka, nullptr, nullptr, nullptr,
      nullptr, 0, pos, rows, 0, kHeads, kKvHeads, kHeadDim, rotary_dim, kTheta,
      kEps, nullptr);
  superroc::hip::kernels::LaunchDFlashQKNormRoPEDevicePos(
      d_qb, d_kb, d_qw, d_kw, d_pos, rows, kHeads, kKvHeads, kHeadDim,
      rotary_dim, kTheta, kEps, nullptr);
  if (!HipOk(hipDeviceSynchronize(), "qk sync")) {
    return false;
  }
  std::vector<float> qa(q0.size()), qb(q0.size()), ka(k0.size()), kb(k0.size());
  ok = Download(qa, d_qa) && Download(qb, d_qb) && Download(ka, d_ka) &&
       Download(kb, d_kb);
  *worst_out = std::max(MaxDiff(qa, qb), MaxDiff(ka, kb));
  (void)hipFree(d_qa);
  (void)hipFree(d_ka);
  (void)hipFree(d_qb);
  (void)hipFree(d_kb);
  (void)hipFree(d_qw);
  (void)hipFree(d_kw);
  (void)hipFree(d_pos);
  return ok;
}

bool TestAttention(std::mt19937& rng, std::uint32_t block_count,
                   std::uint32_t num_q_heads, std::uint32_t num_kv_heads,
                   std::uint32_t head_dim, std::uint32_t window,
                   std::uint32_t capacity, std::uint32_t pos,
                   float* worst_out) {
  const std::uint32_t q_dim = num_q_heads * head_dim;
  const std::uint32_t kv_dim = num_kv_heads * head_dim;
  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  std::uniform_real_distribution<float> uni(-0.3F, 0.3F);
  std::vector<float> q(static_cast<std::size_t>(block_count) * q_dim);
  std::vector<float> hk(static_cast<std::size_t>(capacity) * kv_dim);
  std::vector<float> hv(hk.size());
  std::vector<float> bk(static_cast<std::size_t>(block_count) * kv_dim);
  std::vector<float> bv(bk.size());
  for (float& v : q)
    v = uni(rng);
  for (float& v : hk)
    v = uni(rng);
  for (float& v : hv)
    v = uni(rng);
  for (float& v : bk)
    v = uni(rng);
  for (float& v : bv)
    v = uni(rng);

  float* d_q = AllocFloats(q.size());
  float* d_hk = AllocFloats(hk.size());
  float* d_hv = AllocFloats(hv.size());
  float* d_bk = AllocFloats(bk.size());
  float* d_bv = AllocFloats(bv.size());
  float* d_oa = AllocFloats(q.size());
  float* d_ob = AllocFloats(q.size());
  std::uint32_t* d_pos = nullptr;
  bool ok = d_q && d_hk && d_hv && d_bk && d_bv && d_oa && d_ob &&
            HipOk(hipMalloc(&d_pos, sizeof(std::uint32_t)), "hipMalloc pos");
  ok = ok && Upload(d_q, q) && Upload(d_hk, hk) && Upload(d_hv, hv) &&
       Upload(d_bk, bk) && Upload(d_bv, bv) &&
       HipOk(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice),
             "hipMemcpy pos");
  if (!ok) {
    return false;
  }
  superroc::hip::kernels::LaunchDFlashNonCausalAttentionWave(
      d_q, d_hk, d_hv, d_bk, d_bv, d_oa, pos, pos, block_count, window,
      num_q_heads, num_kv_heads, head_dim, scale, nullptr, capacity);
  superroc::hip::kernels::LaunchDFlashNonCausalAttentionDevicePos(
      d_q, d_hk, d_hv, d_bk, d_bv, d_ob, d_pos, block_count, window,
      num_q_heads, num_kv_heads, head_dim, scale, nullptr, capacity);
  if (!HipOk(hipDeviceSynchronize(), "attn sync")) {
    return false;
  }
  std::vector<float> oa(q.size()), ob(q.size());
  ok = Download(oa, d_oa) && Download(ob, d_ob);
  *worst_out = MaxDiff(oa, ob);
  (void)hipFree(d_q);
  (void)hipFree(d_hk);
  (void)hipFree(d_hv);
  (void)hipFree(d_bk);
  (void)hipFree(d_bv);
  (void)hipFree(d_oa);
  (void)hipFree(d_ob);
  (void)hipFree(d_pos);
  return ok;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP no HIP device\n";
    return 77;
  }
  std::mt19937 rng(20261215);
  char nums[192];

  // 1. Device-position QK-norm+RoPE matches the executor's fused kernel.
  float worst = 0.0F;
  bool ok = TestQKNormRoPE(rng, 8, 128, 1234, &worst);
  std::snprintf(nums, sizeof(nums), "rows=8 rotary=128 pos=1234 maxdiff=%.3g",
                worst);
  Report("qknorm-rope-device-pos", ok && worst <= 1e-5F, nums);
  worst = 0.0F;
  ok = TestQKNormRoPE(rng, 8, 128, 7, &worst);
  std::snprintf(nums, sizeof(nums), "rows=8 rotary=128 pos=7 maxdiff=%.3g",
                worst);
  Report("qknorm-rope-device-pos-replay", ok && worst <= 1e-5F, nums);
  worst = 0.0F;
  ok = TestQKNormRoPE(rng, 3, 64, 999, &worst);
  std::snprintf(nums, sizeof(nums), "rows=3 rotary=64 pos=999 maxdiff=%.3g",
                worst);
  Report("qknorm-rope-partial-rotary", ok && worst <= 1e-5F, nums);

  // 2. Device-position wave attention matches the host-position wave route
  //    below, at and past the window (ring wrap at pos 3000).
  for (const std::uint32_t pos : {37U, 2047U, 3000U}) {
    worst = 0.0F;
    ok = TestAttention(rng, 8, 32, 8, 128, 2048, 2048, pos, &worst);
    std::snprintf(nums, sizeof(nums), "block=8 heads=32/8 pos=%u maxdiff=%.3g",
                  pos, worst);
    Report("attention-device-pos-seat", ok && worst <= 1e-6F, nums);
  }
  worst = 0.0F;
  ok = TestAttention(rng, 2, 4, 1, 64, 512, 512, 100, &worst);
  std::snprintf(nums, sizeof(nums), "block=2 heads=4/1 pos=100 maxdiff=%.3g",
                worst);
  Report("attention-device-pos-narrow", ok && worst <= 1e-6F, nums);

  // 3. The graph route's shape gate.
  const bool fits_seat =
      superroc::hip::kernels::DFlashAttentionDevicePosFits(8, 2048, 32, 8, 128);
  const bool fits_huge = superroc::hip::kernels::DFlashAttentionDevicePosFits(
      8, 1U << 20U, 32, 8, 128);
  const bool fits_odd =
      superroc::hip::kernels::DFlashAttentionDevicePosFits(8, 2048, 32, 8, 126);
  const bool fits_zero =
      superroc::hip::kernels::DFlashAttentionDevicePosFits(8, 0, 32, 8, 128);
  std::snprintf(nums, sizeof(nums), "seat=%d huge=%d odd_dim=%d zero=%d",
                fits_seat ? 1 : 0, fits_huge ? 1 : 0, fits_odd ? 1 : 0,
                fits_zero ? 1 : 0);
  Report("attention-device-pos-fits",
         fits_seat && !fits_huge && !fits_odd && !fits_zero, nums);

  // 4. Bench (informational): host-position vs device-position kernel time
  //    when served shape, so a graph A/B can be read against kernel cost.
  {
    constexpr std::uint32_t kBlock = 8, kHeads = 32, kKvHeads = 8,
                            kHeadDim = 128, kWindow = 2048, kCap = 2048;
    constexpr int kIters = 200;
    const std::uint32_t q_dim = kHeads * kHeadDim, kv_dim = kKvHeads * kHeadDim;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    std::vector<float> q(static_cast<std::size_t>(kBlock) * q_dim, 0.05F);
    std::vector<float> hk(static_cast<std::size_t>(kCap) * kv_dim, 0.05F);
    std::vector<float> bk(static_cast<std::size_t>(kBlock) * kv_dim, 0.05F);
    float* d_q = AllocFloats(q.size());
    float* d_hk = AllocFloats(hk.size());
    float* d_bk = AllocFloats(bk.size());
    float* d_o = AllocFloats(q.size());
    std::uint32_t* d_pos = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    bool bench_ok = d_q && d_hk && d_bk && d_o &&
                    HipOk(hipMalloc(&d_pos, sizeof(std::uint32_t)), "bench") &&
                    HipOk(hipEventCreate(&ev0), "bench") &&
                    HipOk(hipEventCreate(&ev1), "bench") && Upload(d_q, q) &&
                    Upload(d_hk, hk) && Upload(d_bk, bk);
    const auto bench = [&](const char* name, std::uint32_t pos, bool device) {
      if (!bench_ok) {
        return;
      }
      (void)hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice);
      const auto launch = [&] {
        if (device) {
          superroc::hip::kernels::LaunchDFlashNonCausalAttentionDevicePos(
              d_q, d_hk, d_hk, d_bk, d_bk, d_o, d_pos, kBlock, kWindow, kHeads,
              kKvHeads, kHeadDim, scale, nullptr, kCap);
        } else {
          superroc::hip::kernels::LaunchDFlashNonCausalAttentionWave(
              d_q, d_hk, d_hk, d_bk, d_bk, d_o, pos, pos, kBlock, kWindow,
              kHeads, kKvHeads, kHeadDim, scale, nullptr, kCap);
        }
      };
      launch();
      (void)hipDeviceSynchronize();
      (void)hipEventRecord(ev0, nullptr);
      for (int i = 0; i < kIters; ++i) {
        launch();
      }
      (void)hipEventRecord(ev1, nullptr);
      (void)hipEventSynchronize(ev1);
      float ms = 0.0F;
      (void)hipEventElapsedTime(&ms, ev0, ev1);
      std::cout << "BENCH attn-" << name << " pos=" << pos
                << " us_per=" << (ms * 1000.0F / static_cast<float>(kIters))
                << "\n";
    };
    bench("host", 1615, false);
    bench("device", 1615, true);
    bench("host", 3000, false);
    bench("device", 3000, true);
    if (bench_ok) {
      for (const std::uint32_t tile : {512U, 1024U, 2048U}) {
        const auto launch = [&] {
          superroc::hip::kernels::LaunchDFlashNonCausalAttentionTiled(
              d_q, d_hk, d_hk, d_bk, d_bk, d_o, 1615, 1615, kBlock, kWindow,
              kHeads, kKvHeads, kHeadDim, scale, nullptr, kCap, tile);
        };
        launch();
        (void)hipDeviceSynchronize();
        (void)hipEventRecord(ev0, nullptr);
        for (int i = 0; i < kIters; ++i) {
          launch();
        }
        (void)hipEventRecord(ev1, nullptr);
        (void)hipEventSynchronize(ev1);
        float ms = 0.0F;
        (void)hipEventElapsedTime(&ms, ev0, ev1);
        std::cout << "BENCH attn-tiled tile=" << tile << " pos=1615 us_per="
                  << (ms * 1000.0F / static_cast<float>(kIters)) << "\n";
      }
    }
    // QK norm+RoPE bench, same shapes.
    float* d_kw = AllocFloats(kHeadDim);
    if (bench_ok && d_kw && Upload(d_kw, std::vector<float>(kHeadDim, 1.0F))) {
      const std::uint32_t pos = 1615;
      (void)hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice);
      const auto bench_qk = [&](const char* name, bool device) {
        const auto launch = [&] {
          if (device) {
            superroc::hip::kernels::LaunchDFlashQKNormRoPEDevicePos(
                d_q, d_bk, d_kw, d_kw, d_pos, kBlock, kHeads, kKvHeads,
                kHeadDim, kHeadDim, 500000.0F, 1e-6F, nullptr);
          } else {
            superroc::hip::LaunchBatchedFusedQKNormRoPEKvWrite(
                d_q, d_bk, d_bk, d_kw, d_kw, d_q, d_bk, nullptr, nullptr,
                nullptr, nullptr, 0, pos, kBlock, 0, kHeads, kKvHeads, kHeadDim,
                kHeadDim, 500000.0F, 1e-6F, nullptr);
          }
        };
        launch();
        (void)hipDeviceSynchronize();
        (void)hipEventRecord(ev0, nullptr);
        for (int i = 0; i < kIters; ++i) {
          launch();
        }
        (void)hipEventRecord(ev1, nullptr);
        (void)hipEventSynchronize(ev1);
        float ms = 0.0F;
        (void)hipEventElapsedTime(&ms, ev0, ev1);
        std::cout << "BENCH qk-" << name
                  << " us_per=" << (ms * 1000.0F / static_cast<float>(kIters))
                  << "\n";
      };
      bench_qk("host", false);
      bench_qk("device", true);
    }
    (void)hipFree(d_q);
    (void)hipFree(d_hk);
    (void)hipFree(d_bk);
    (void)hipFree(d_o);
    (void)hipFree(d_pos);
    (void)hipFree(d_kw);
  }

  std::cout << (g_fail ? "FAIL inkling2_dflash_graph_test\n"
                       : "PASS inkling2_dflash_graph_test\n");
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
