// Flint int8 KV decode attention: contract + accuracy vs the fp32 reference.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_kv8_attention_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKv = 4;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kMaxCtx = 4096;
constexpr std::uint32_t kLayer = 0;
constexpr std::uint32_t kSplits = 32;
constexpr float kTol = 0.05F;

int g_fail = 0;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  g_fail = 1;
  return false;
}

float MaxAbs(const float* got, const float* ref, std::size_t n) {
  float gap = 0.0F;
  for (std::size_t i = 0; i < n; ++i) {
    gap = std::max(gap, std::fabs(got[i] - ref[i]));
  }
  return gap;
}

void Report(const std::string& cas, float gap) {
  const bool pass = gap <= kTol;
  std::cout << (pass ? "PASS " : "FAIL ") << cas << " max_abs=" << gap << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

}  // namespace

int main() {
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "flint_kv8_attention_test");
  if (gate != 0) {
    return gate;
  }

  std::mt19937 rng(20261127);
  std::uniform_real_distribution<float> qkv_dist(-2.0F, 2.0F);
  std::uniform_real_distribution<float> sink_dist(-2.0F, 2.0F);

  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t cache_elems =
      static_cast<std::size_t>(kKv) * kMaxCtx * kHeadDim;
  const std::size_t plane = cache_elems;
  const std::size_t scale_plane = static_cast<std::size_t>(kKv) * kMaxCtx;
  const std::size_t partial_elems =
      static_cast<std::size_t>(kHeads) * kSplits * (kHeadDim + 2U);
  std::vector<float> h_q(q_elems);
  std::vector<float> h_kv(2 * cache_elems);
  std::vector<float> h_sinks(kHeads);
  for (float& x : h_q) {
    x = qkv_dist(rng);
  }
  for (float& x : h_kv) {
    x = qkv_dist(rng);
  }
  // Row contracts: K head 0 row 7 is all zeros (-> scale 1, values 0);
  // K head 1 row 9 peaks at 1000.0 (-> scale 1000/127, peak value 127).
  std::fill(h_kv.begin() + (0 * kMaxCtx + 7) * kHeadDim,
            h_kv.begin() + (0 * kMaxCtx + 8) * kHeadDim, 0.0F);
  std::fill(h_kv.begin() + (1 * kMaxCtx + 9) * kHeadDim,
            h_kv.begin() + (1 * kMaxCtx + 10) * kHeadDim, 1.0F);
  h_kv[(1 * kMaxCtx + 9) * kHeadDim + 3] = 1000.0F;
  for (float& x : h_sinks) {
    x = sink_dist(rng);
  }

  float *d_q = nullptr, *d_kv = nullptr, *d_out = nullptr, *d_ref = nullptr,
        *d_sinks = nullptr, *d_partial = nullptr, *d_scales = nullptr;
  std::int8_t* d_i8 = nullptr;
  std::uint32_t* d_pos = nullptr;
  if (!HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") ||
      !HipOk(hipMalloc(&d_kv, 2 * cache_elems * sizeof(float)), "malloc kv") ||
      !HipOk(hipMalloc(&d_i8, 2 * cache_elems * sizeof(std::int8_t)),
             "malloc i8") ||
      !HipOk(hipMalloc(&d_scales, 2 * scale_plane * sizeof(float)),
             "malloc scales") ||
      !HipOk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc out") ||
      !HipOk(hipMalloc(&d_ref, q_elems * sizeof(float)), "malloc ref") ||
      !HipOk(hipMalloc(&d_sinks, kHeads * sizeof(float)), "malloc sinks") ||
      !HipOk(hipMalloc(&d_partial, partial_elems * sizeof(float)),
             "malloc partial") ||
      !HipOk(hipMalloc(&d_pos, sizeof(std::uint32_t)), "malloc pos") ||
      !HipOk(hipMemcpy(d_q, h_q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") ||
      !HipOk(hipMemcpy(d_kv, h_kv.data(), 2 * cache_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy kv") ||
      !HipOk(hipMemcpy(d_sinks, h_sinks.data(), kHeads * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy sinks")) {
    return 1;
  }
  const float* d_k = d_kv;
  const float* d_v = d_kv + plane;

  const auto qr = superroc::hip::LaunchFlintKv8QuantRange(
      d_kv, d_i8, d_scales, /*layers=*/1, kMaxCtx, kKv, kHeadDim,
      /*row_begin=*/0, /*valid_rows=*/kMaxCtx, nullptr);
  if (!qr.ok || !HipOk(hipDeviceSynchronize(), "sync quant")) {
    std::cerr << "FAIL quant range "
              << (qr.error != nullptr ? qr.error : "sync") << "\n";
    return 1;
  }

  // Contract: zero row -> scale 1, values 0.
  {
    std::vector<float> sc(1);
    std::vector<std::int8_t> vals(kHeadDim);
    const float* d_sc = d_scales + (0 * kMaxCtx + 7) * kKv + 0;
    const std::int8_t* d_vv = d_i8 + ((0 * kMaxCtx + 7) * kKv + 0) * kHeadDim;
    if (!HipOk(hipMemcpy(sc.data(), d_sc, sizeof(float), hipMemcpyDeviceToHost),
               "copy zero scale") ||
        !HipOk(hipMemcpy(vals.data(), d_vv, kHeadDim, hipMemcpyDeviceToHost),
               "copy zero vals")) {
      return 1;
    }
    bool vals_zero = true;
    for (std::int8_t v : vals) {
      vals_zero = vals_zero && (v == 0);
    }
    const bool pass = (sc[0] == 1.0F) && vals_zero;
    std::cout << (pass ? "PASS " : "FAIL ") << "zero-row scale=" << sc[0]
              << " allzero=" << vals_zero << "\n";
    if (!pass) {
      g_fail = 1;
    }
  }
  // Contract: peak row -> scale max/127, peak value 127.
  {
    std::vector<float> sc(1);
    std::vector<std::int8_t> vals(kHeadDim);
    const float* d_sc = d_scales + (0 * kMaxCtx + 9) * kKv + 1;
    const std::int8_t* d_vv = d_i8 + ((0 * kMaxCtx + 9) * kKv + 1) * kHeadDim;
    if (!HipOk(hipMemcpy(sc.data(), d_sc, sizeof(float), hipMemcpyDeviceToHost),
               "copy peak scale") ||
        !HipOk(hipMemcpy(vals.data(), d_vv, kHeadDim, hipMemcpyDeviceToHost),
               "copy peak vals")) {
      return 1;
    }
    int mx = -128;
    for (std::int8_t v : vals) {
      mx = std::max(mx, static_cast<int>(v));
    }
    const bool pass = std::fabs(sc[0] - 1000.0F / 127.0F) < 1e-4F && mx == 127;
    std::cout << (pass ? "PASS " : "FAIL ") << "peak-row scale=" << sc[0]
              << " maxval=" << mx << "\n";
    if (!pass) {
      g_fail = 1;
    }
  }

  const std::uint32_t kPos[] = {7, 100, 600, 1500};
  const std::uint32_t kWin[] = {0, 513};
  std::vector<float> got(q_elems);
  std::vector<float> ref(q_elems);
  for (std::uint32_t pos : kPos) {
    if (!HipOk(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice),
               "copy pos")) {
      return 1;
    }
    for (std::uint32_t window : kWin) {
      for (int with_sinks = 0; with_sinks < 2; ++with_sinks) {
        const float* sinks = with_sinks ? d_sinks : nullptr;
        const auto i8 = superroc::hip::LaunchFlintDecodeAttentionI8(
            d_q, d_i8, d_scales, d_i8 + plane, d_scales + scale_plane, d_out,
            kLayer, d_pos, window, kMaxCtx, kHeads, kKv, kHeadDim, kSplits,
            d_partial, sinks, nullptr);
        const auto fp32 = superroc::hip::LaunchFlintDecodeAttention(
            d_q, d_k, d_v, d_ref, kLayer, d_pos, window, kMaxCtx, kHeads, kKv,
            kHeadDim, kSplits, d_partial, sinks, nullptr);
        if (!i8.ok || !fp32.ok || !HipOk(hipDeviceSynchronize(), "sync") ||
            !HipOk(hipMemcpy(got.data(), d_out, q_elems * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "copy got") ||
            !HipOk(hipMemcpy(ref.data(), d_ref, q_elems * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "copy ref")) {
          std::cerr << "FAIL pos=" << pos << " window=" << window
                    << " sinks=" << with_sinks << " "
                    << (!i8.ok && i8.error != nullptr       ? i8.error
                        : !fp32.ok && fp32.error != nullptr ? fp32.error
                                                            : "copy")
                    << "\n";
          g_fail = 1;
          continue;
        }
        Report("pos=" + std::to_string(pos) + " window=" +
                   std::to_string(window) + (with_sinks ? " sinks" : " nosink"),
               MaxAbs(got.data(), ref.data(), q_elems));
      }
    }
  }

  hipFree(d_q);
  hipFree(d_kv);
  hipFree(d_i8);
  hipFree(d_scales);
  hipFree(d_out);
  hipFree(d_ref);
  hipFree(d_sinks);
  hipFree(d_partial);
  hipFree(d_pos);
  return g_fail;
}
#endif
