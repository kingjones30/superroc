// Flint full-attention prompt pass: LaunchFlintFullAttnPrefill must write the
// same output bytes as LaunchQwenWmmaAttention (the shared WMMA kernel, with
// SUPERROC_ATTN_FASTEDGE=1, which this process sets before its first launch)
// for full-attention and 513-position window layers: 32 query heads, 4 KV
// heads, head_dim 128, the position-major F16 cache (two layers; most cases on
// layer 0, two on layer 1). Cases: chunk starts 0 .. 36,000,
// chunk lengths 256 .. 4,096 (whole and partial 32-row blocks), with and
// without per-head sinks, and the shared kernel's packed (head-major
// workspace) and unpacked (no workspace) forms. The F16 output of the first
// must be its F32 output through LaunchFloatToFp16.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_pf_attn_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKv = 4;
constexpr std::uint32_t kHd = 128;
constexpr std::uint32_t kMaxCtx = 40960;
constexpr std::uint32_t kMaxBatch = 4096;
constexpr std::uint32_t kLayers = 2;

struct Case {
  std::uint32_t start;
  std::uint32_t batch;
  bool sinks;
  bool packed;
  std::uint32_t window;
  std::uint32_t layer;
};

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

}  // namespace

int main() {
  setenv("SUPERROC_ATTN_FASTEDGE", "1", 1);
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional, "flint_pf_attn_test");
  if (gate != 0) {
    return gate;
  }
  std::vector<Case> cases = {
      {0, 256, true, true},      {0, 300, false, true},
      {0, 4096, true, true},     {1000, 4000, true, true},
      {2048, 2048, false, true}, {4096, 4096, true, true},
      {6000, 333, true, true},   {12288, 4096, true, true},
      {30000, 2533, true, true}, {36000, 4096, true, true},
      {512, 1500, true, false},  {20000, 4096, false, false},
  };
  // The same chunks on a 513-position window layer.
  const std::size_t full_cases = cases.size();
  for (std::size_t i = 0; i < full_cases; ++i) {
    Case w = cases[i];
    w.window = 513;
    cases.push_back(w);
  }
  // Layer 1 of the two-layer planes (the per-layer offset), full and window.
  cases.push_back({12288, 4096, true, true, 0, 1});
  cases.push_back({30000, 2533, true, true, 513, 1});
  for (const Case& c : cases) {
    if (c.batch > kMaxBatch || c.start + c.batch > kMaxCtx || c.batch < 256 ||
        c.layer >= kLayers) {
      std::cout << "FAIL case outside the test buffers\n";
      return 1;
    }
  }
  std::mt19937 rng(20261207);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  // Two layers per plane ([layer][position][kv_head][128]).
  const std::size_t plane =
      static_cast<std::size_t>(kLayers) * kMaxCtx * kKv * kHd;
  std::vector<std::uint16_t> h_kv(2U * plane);
  for (std::size_t i = 0; i < plane; ++i) {
    h_kv[i] =
        std::bit_cast<std::uint16_t>(static_cast<_Float16>(dist(rng) * 2.0F));
    h_kv[plane + i] =
        std::bit_cast<std::uint16_t>(static_cast<_Float16>(dist(rng)));
  }
  const std::size_t q_floats =
      static_cast<std::size_t>(kMaxBatch) * kHeads * kHd;
  std::vector<float> h_q(q_floats);
  for (float& x : h_q) {
    x = dist(rng) * 3.0F;
  }
  std::vector<float> h_sinks(kHeads);
  for (float& x : h_sinks) {
    x = dist(rng) * 2.0F;
  }
  std::uint16_t* d_kv = nullptr;
  float* d_q = nullptr;
  float* d_sinks = nullptr;
  float* d_out_a = nullptr;
  float* d_out_b = nullptr;
  float* d_ws_k = nullptr;
  float* d_ws_v = nullptr;
  // Packed workspace: all four KV heads at the longest length (padded to 16).
  const std::size_t ws_floats =
      static_cast<std::size_t>(kKv) * (kMaxCtx + 16U) * kHd / 2U;
  if (!HipOk(hipMalloc(&d_kv, 2U * plane * 2U), "malloc kv") ||
      !HipOk(hipMalloc(&d_q, q_floats * 4U), "malloc q") ||
      !HipOk(hipMalloc(&d_sinks, kHeads * 4U), "malloc sinks") ||
      !HipOk(hipMalloc(&d_out_a, q_floats * 4U), "malloc out a") ||
      !HipOk(hipMalloc(&d_out_b, q_floats * 4U), "malloc out b") ||
      !HipOk(hipMalloc(&d_ws_k, ws_floats * 4U), "malloc ws k") ||
      !HipOk(hipMalloc(&d_ws_v, ws_floats * 4U), "malloc ws v") ||
      !HipOk(
          hipMemcpy(d_kv, h_kv.data(), 2U * plane * 2U, hipMemcpyHostToDevice),
          "copy kv") ||
      !HipOk(hipMemcpy(d_q, h_q.data(), q_floats * 4U, hipMemcpyHostToDevice),
             "copy q") ||
      !HipOk(hipMemcpy(d_sinks, h_sinks.data(), kHeads * 4U,
                       hipMemcpyHostToDevice),
             "copy sinks")) {
    return 1;
  }
  const std::span<float> ws_k(d_ws_k, ws_floats);
  const std::span<float> ws_v(d_ws_v, ws_floats);
  const std::span<float> none;
  // Two narrower workspaces: one head at the longest chunk, and one head at
  // a 256-row chunk. The shared launcher's grouped path sizes each launch
  // from the workspace, so these split the four KV heads into groups and
  // every launch after the first must read its own heads' sinks. With
  // per-head sinks these chunks are the byte-equivalence cases the
  // all-heads workspace above cannot see.
  float* d_ws_k1 = nullptr;
  float* d_ws_v1 = nullptr;
  float* d_ws_k2 = nullptr;
  float* d_ws_v2 = nullptr;
  float* d_sinks_head = nullptr;
  const std::size_t ws1_floats =
      static_cast<std::size_t>(kMaxCtx + 16U) * kHd / 2U;
  const std::size_t ws2_floats =
      static_cast<std::size_t>(256U + 16U) * kHd / 2U;
  std::vector<float> h_sinks_head(kHeads);
  for (std::uint32_t h = 0; h < kHeads; ++h) {
    h_sinks_head[h] = 0.5F * static_cast<float>(h);
  }
  if (!HipOk(hipMalloc(&d_ws_k1, ws1_floats * 4U), "malloc ws k one head") ||
      !HipOk(hipMalloc(&d_ws_v1, ws1_floats * 4U), "malloc ws v one head") ||
      !HipOk(hipMalloc(&d_ws_k2, ws2_floats * 4U), "malloc ws k short") ||
      !HipOk(hipMalloc(&d_ws_v2, ws2_floats * 4U), "malloc ws v short") ||
      !HipOk(hipMalloc(&d_sinks_head, kHeads * 4U), "malloc sinks one head") ||
      !HipOk(hipMemcpy(d_sinks_head, h_sinks_head.data(), kHeads * 4U,
                       hipMemcpyHostToDevice),
             "copy sinks one head")) {
    return 1;
  }
  const std::span<float> ws_k1(d_ws_k1, ws1_floats);
  const std::span<float> ws_v1(d_ws_v1, ws1_floats);
  const std::span<float> ws_k2(d_ws_k2, ws2_floats);
  const std::span<float> ws_v2(d_ws_v2, ws2_floats);
  int fail = 0;
  std::vector<float> a(q_floats);
  std::vector<float> b(q_floats);
  const auto run_case = [&](const Case& c, std::span<float> wk,
                            std::span<float> wv, const float* sinks) {
    const std::size_t n = static_cast<std::size_t>(c.batch) * kHeads * kHd;
    if (!HipOk(hipMemset(d_out_a, 0xFF, n * 4U), "clear a") ||
        !HipOk(hipMemset(d_out_b, 0xAB, n * 4U), "clear b")) {
      return 1;
    }
    const bool shared = superroc::hip::LaunchQwenWmmaAttention(
        d_q, nullptr, nullptr, nullptr, nullptr, nullptr, d_kv, d_kv + plane,
        d_out_a, c.layer, c.start, c.batch, kMaxCtx, kHeads, kKv, kHd, nullptr,
        nullptr, 0, /*skip_kv_write=*/true, c.packed ? wk : none,
        c.packed ? wv : none, c.window, sinks);
    const auto st = superroc::hip::LaunchFlintFullAttnPrefill(
        d_q, d_kv, d_kv + plane, d_out_b, c.layer, c.start, c.batch, kMaxCtx,
        kHeads, kKv, kHd, c.window, sinks, nullptr);
    if (!shared || !st.ok || !HipOk(hipDeviceSynchronize(), "sync")) {
      std::cout << "FAIL launch start=" << c.start << " batch=" << c.batch
                << " shared=" << shared << " "
                << (st.error != nullptr ? st.error : "") << "\n";
      return 1;
    }
    if (!HipOk(hipMemcpy(a.data(), d_out_a, n * 4U, hipMemcpyDeviceToHost),
               "read a") ||
        !HipOk(hipMemcpy(b.data(), d_out_b, n * 4U, hipMemcpyDeviceToHost),
               "read b")) {
      return 1;
    }
    std::size_t diff = 0;
    std::size_t first = n;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::memcmp(&a[i], &b[i], 4) != 0) {
        if (first == n) {
          first = i;
        }
        ++diff;
      }
    }
    std::cout << (diff == 0 ? "PASS" : "FAIL") << " start=" << c.start
              << " batch=" << c.batch << " sinks=" << c.sinks
              << " packed=" << c.packed << " window=" << c.window
              << " layer=" << c.layer << " floats=" << n
              << " differing=" << diff;
    if (diff != 0) {
      std::cout << " first=" << first << " shared=" << a[first]
                << " flint=" << b[first];
    }
    std::cout << "\n";
    // The same rows as F16: the cast of the F32 rows into `a`'s buffer, the
    // direct ones into `b`'s.
    superroc::hip::LaunchFloatToFp16(d_out_b, d_out_a, n, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync cast") ||
        !HipOk(hipMemset(d_out_b, 0xAB, n * 4U), "clear b")) {
      return 1;
    }
    const auto half = superroc::hip::LaunchFlintFullAttnPrefill(
        d_q, d_kv, d_kv + plane, d_out_b, c.layer, c.start, c.batch, kMaxCtx,
        kHeads, kKv, kHd, c.window, sinks, nullptr, /*half_out=*/true);
    if (!half.ok || !HipOk(hipDeviceSynchronize(), "sync half") ||
        !HipOk(hipMemcpy(a.data(), d_out_a, n * 2U, hipMemcpyDeviceToHost),
               "read a") ||
        !HipOk(hipMemcpy(b.data(), d_out_b, n * 4U, hipMemcpyDeviceToHost),
               "read b")) {
      return 1;
    }
    const auto* bytes = reinterpret_cast<const unsigned char*>(b.data());
    const bool same = std::memcmp(a.data(), b.data(), n * 2U) == 0;
    const bool inside = std::all_of(bytes + n * 2U, bytes + n * 4U,
                                    [](unsigned char v) { return v == 0xAB; });
    if (!same || !inside) {
      std::cout << "FAIL F16 rows start=" << c.start << " batch=" << c.batch
                << " window=" << c.window << " same=" << same
                << " inside=" << inside << "\n";
    }
    return diff != 0 || !same || !inside ? 1 : 0;
  };
  for (const Case& c : cases) {
    fail |= run_case(c, c.packed ? ws_k : none, c.packed ? ws_v : none,
                     c.sinks ? d_sinks : nullptr);
  }
  // The grouped path: split workspaces keep the same chunks byte-equal
  // between the two prompt passes when every head's sink is its own. The
  // 256-row chunk splits into four one-head launches, the two long chunks
  // into two-head and one-head launches, full and window layers.
  fail |= run_case({0, 256, true, true}, ws_k2, ws_v2, d_sinks_head);
  fail |= run_case({12288, 4096, true, true}, ws_k1, ws_v1, d_sinks_head);
  fail |=
      run_case({30000, 2533, true, true, 513, 1}, ws_k1, ws_v1, d_sinks_head);
  std::cout << (fail == 0 ? "ALL FLINT_PF_ATTN OK" : "FLINT_PF_ATTN FAILED")
            << " cases=" << cases.size() << "\n";
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
