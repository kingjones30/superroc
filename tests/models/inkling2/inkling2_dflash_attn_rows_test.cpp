// DFlash2 rows-shared split attention): one K/V
// load shared by the block rows must reproduce the wave route when served
// shape (32 Q / 8 KV heads, head_dim 128, window 2048, block 8), below and
// past the sliding window, and match the existing split route bitwise where
// both run. No model file needed. Exit 0 pass, 1 fail, 77 no HIP device.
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
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dflash_attn_rows_test built without HIP\n";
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

// Serving-shape attention case: full block of 8 rows over a ring history.
bool TestRows(std::mt19937& rng, std::uint32_t history_length,
              std::uint32_t current_pos, float* worst_wave,
              float* worst_split) {
  constexpr std::uint32_t kQHeads = 32;
  constexpr std::uint32_t kKvHeads = 8;
  constexpr std::uint32_t kHeadDim = 128;
  constexpr std::uint32_t kWindow = 2048;
  constexpr std::uint32_t kBlock = 8;
  constexpr std::uint32_t kCapacity = 4096;
  constexpr float kScale = 0.08838835F;  // 1/sqrt(128)
  std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
  const std::size_t q_dim = kQHeads * kHeadDim;
  const std::size_t kv_dim = kKvHeads * kHeadDim;
  std::vector<float> q(kBlock * q_dim);
  std::vector<float> ik(kCapacity * kv_dim), iv(kCapacity * kv_dim);
  std::vector<float> bk(kBlock * kv_dim), bv(kBlock * kv_dim);
  for (float& v : q)
    v = uni(rng);
  for (float& v : ik)
    v = uni(rng);
  for (float& v : iv)
    v = uni(rng);
  for (float& v : bk)
    v = uni(rng);
  for (float& v : bv)
    v = uni(rng);

  float* d_q = AllocFloats(q.size());
  float* d_ik = AllocFloats(ik.size());
  float* d_iv = AllocFloats(iv.size());
  float* d_bk = AllocFloats(bk.size());
  float* d_bv = AllocFloats(bv.size());
  float* d_wave = AllocFloats(kBlock * q_dim);
  float* d_rows = AllocFloats(kBlock * q_dim);
  float* d_split = AllocFloats(kBlock * q_dim);
  const std::size_t scratch_elems =
      superroc::hip::kernels::DFlashAttentionSplitScratchElements(
          kBlock, kQHeads, kHeadDim);
  float* d_scratch = AllocFloats(scratch_elems);
  if (!d_q || !d_ik || !d_iv || !d_bk || !d_bv || !d_wave || !d_rows ||
      !d_split || !d_scratch) {
    return false;
  }
  bool ok = Upload(d_q, q) && Upload(d_ik, ik) && Upload(d_iv, iv) &&
            Upload(d_bk, bk) && Upload(d_bv, bv);
  if (!ok) {
    return false;
  }
  superroc::hip::kernels::LaunchDFlashNonCausalAttentionWave(
      d_q, d_ik, d_iv, d_bk, d_bv, d_wave, current_pos, history_length, kBlock,
      kWindow, kQHeads, kKvHeads, kHeadDim, kScale, nullptr, kCapacity);
  superroc::hip::kernels::LaunchDFlashNonCausalAttentionSplitRows(
      d_q, d_ik, d_iv, d_bk, d_bv, d_rows, current_pos, history_length, kBlock,
      kWindow, kQHeads, kKvHeads, kHeadDim, kScale, nullptr, kCapacity,
      d_scratch, scratch_elems, 0);
  // Forced small-range split route at the same shape: identical key order
  // per row, so the partials must match bitwise.
  superroc::hip::kernels::LaunchDFlashNonCausalAttentionSplit(
      d_q, d_ik, d_iv, d_bk, d_bv, d_split, current_pos, history_length, kBlock,
      kWindow, kQHeads, kKvHeads, kHeadDim, kScale, nullptr, kCapacity,
      d_scratch, scratch_elems, 64);
  if (!HipOk(hipDeviceSynchronize(), "attn sync")) {
    return false;
  }
  std::vector<float> wave(kBlock * q_dim), rows(kBlock * q_dim),
      split(kBlock * q_dim);
  ok = Download(wave, d_wave) && Download(rows, d_rows) &&
       Download(split, d_split);
  for (float* p :
       {d_q, d_ik, d_iv, d_bk, d_bv, d_wave, d_rows, d_split, d_scratch}) {
    (void)hipFree(p);
  }
  if (!ok) {
    return false;
  }
  *worst_wave = MaxDiff(wave, rows);
  *worst_split = MaxDiff(split, rows);
  // Per-row breakdown for diagnosis (kept: shows which rows diverge).
  for (std::uint32_t t = 0; t < kBlock; ++t) {
    float rw = 0.0F, rs = 0.0F, sw = 0.0F;
    for (std::uint32_t i = 0; i < q_dim; ++i) {
      rw = std::max(
          rw, OrInf(std::fabs(wave[t * q_dim + i] - rows[t * q_dim + i])));
      rs = std::max(
          rs, OrInf(std::fabs(split[t * q_dim + i] - rows[t * q_dim + i])));
      sw = std::max(
          sw, OrInf(std::fabs(split[t * q_dim + i] - wave[t * q_dim + i])));
    }
    if (rw > 1e-6F || rs > 0.0F) {
      std::printf(
          "  row %u: rows-vs-wave %.8f rows-vs-split %.8f split-vs-wave "
          "%.8f\n",
          t, rw, rs, sw);
    }
  }
  return true;
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cout << "SKIP inkling2_dflash_attn_rows_test: no HIP device\n";
    return 77;
  }
  if (!superroc::hip::kernels::DFlashAttentionSplitRowsFits(8, 32, 8, 128)) {
    std::cout << "FAIL seat shape must fit the rows route\n";
    return 1;
  }
  if (superroc::hip::kernels::DFlashAttentionSplitRowsFits(9, 32, 8, 128)) {
    std::cout << "FAIL block 9 must refuse the rows route\n";
    return 1;
  }
  std::mt19937 rng(1234);
  float worst_wave = 0.0F, worst_split = 0.0F, w = 0.0F, s = 0.0F;
  // Stress repetitions: the rows route failed about one run in three on
  // gfx1151 (single-row, run-varying), so repeat the pair of shapes and
  // report every iteration.
  for (int iter = 0; iter < 8; ++iter) {
    // Below the window: the served setup's 1.6K shape.
    if (!TestRows(rng, 1615, 1615, &w, &s)) {
      return 1;
    }
    std::printf("iter %d p1k: worst rows-vs-wave %.8f rows-vs-split %.8f\n",
                iter, w, s);
    worst_wave = std::max(worst_wave, w);
    worst_split = std::max(worst_split, OrInf(s));
    // Past the window: ring-truncated history like a 29K prompt.
    if (!TestRows(rng, 3000, 3000, &w, &s)) {
      return 1;
    }
    std::printf("iter %d p3k: worst rows-vs-wave %.8f rows-vs-split %.8f\n",
                iter, w, s);
    worst_wave = std::max(worst_wave, w);
    worst_split = std::max(worst_split, OrInf(s));
  }
  char numbers[256];
  (void)std::snprintf(numbers, sizeof(numbers),
                      "worst diff vs wave %.8f (limit 5e-4), vs split %.8f "
                      "(limit 0.0)",
                      worst_wave, worst_split);
  Report("attn-rows-seat", worst_wave <= 5e-4F && worst_split == 0.0F, numbers);
  return g_fail;
}
#endif
