// Inkling 2 prefill attention band-on-MMA test: the default WMMA
// prefill kernel vs SUPERROC_INK_ATTN_BAND=mma on random q/k/v/r/bias/sinks
// at the real shapes (24 q heads, 8 kv heads, head_dim 128, rel 16,
// extent 1024). T in {37, 2048}, pos0 in {0, 1000}, ring 0 (window 0) and
// ring 1 (window 1024). F16 K/V planes are written by
// LaunchInkling2KvWriteF16, exactly as production. Gate: max|new - ref| <=
// 2e-3 * max(1, max|ref|), one line per case. Exit 0 pass, 1 fail,
// 77 no HIP device.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_attn_band_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;
double g_max_abs = 0.0;

constexpr std::uint32_t kHeads = 24U;
constexpr std::uint32_t kKvHeads = 8U;
constexpr std::uint32_t kHeadDim = 128U;
constexpr std::uint32_t kRelDims = 16U;
constexpr std::uint32_t kExtent = 1024U;
constexpr std::uint32_t kWindow = 1024U;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << " ("
            << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

std::string F(double v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.6g", v);
  return b;
}

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

// One (T, pos0, ring) case: same random inputs through the default kernel
// (env unset) and the mma path (SUPERROC_INK_ATTN_BAND=mma); the launcher
// reads the band switch per call so both modes run in this process.
void RunCase(std::mt19937& rng, const std::string& name, std::uint32_t T,
             std::uint32_t pos0, std::uint32_t window, std::uint32_t ring,
             std::uint32_t plane_rows) {
  const std::size_t q_elems = static_cast<std::size_t>(T) * kHeads * kHeadDim;
  const std::size_t kv_tok_elems =
      static_cast<std::size_t>(T) * kKvHeads * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t r_elems = static_cast<std::size_t>(T) * kHeads * kRelDims;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * kRelDims;
  const std::size_t sink_elems = static_cast<std::size_t>(T) * kHeads;

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), kt(kv_tok_elems), vt(kv_tok_elems), r(r_elems),
      bias(bias_elems), sinks(sink_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : kt)
    v = __half2float(__float2half(dist(rng)));
  for (float& v : vt)
    v = __half2float(__float2half(dist(rng)));
  for (float& v : r)
    v = dist(rng);
  for (float& v : bias)
    v = dist(rng);
  for (float& v : sinks)
    v = dist(rng);

  float *d_q = nullptr, *d_kt = nullptr, *d_vt = nullptr, *d_r = nullptr,
        *d_bias = nullptr, *d_sinks = nullptr, *d_ref = nullptr,
        *d_new = nullptr;
  __half *d_kh = nullptr, *d_vh = nullptr;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      HipOk(hipMalloc(&d_kt, kv_tok_elems * sizeof(float)), "malloc kt") &&
      HipOk(hipMalloc(&d_vt, kv_tok_elems * sizeof(float)), "malloc vt") &&
      HipOk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      HipOk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh") &&
      HipOk(hipMalloc(&d_r, r_elems * sizeof(float)), "malloc r") &&
      HipOk(hipMalloc(&d_bias, bias_elems * sizeof(float)), "malloc bias") &&
      HipOk(hipMalloc(&d_sinks, sink_elems * sizeof(float)), "malloc sinks") &&
      HipOk(hipMalloc(&d_ref, q_elems * sizeof(float)), "malloc ref") &&
      HipOk(hipMalloc(&d_new, q_elems * sizeof(float)), "malloc new");
  if (!ok) {
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") &&
       HipOk(hipMemcpy(d_kt, kt.data(), kv_tok_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy kt") &&
       HipOk(hipMemcpy(d_vt, vt.data(), kv_tok_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy vt") &&
       HipOk(hipMemcpy(d_r, r.data(), r_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy r") &&
       HipOk(hipMemcpy(d_bias, bias.data(), bias_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy bias") &&
       HipOk(hipMemcpy(d_sinks, sinks.data(), sink_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy sinks") &&
       HipOk(hipMemset(d_kh, 0, plane_elems * sizeof(__half)), "zero kh") &&
       HipOk(hipMemset(d_vh, 0, plane_elems * sizeof(__half)), "zero vh");
  if (!ok) {
    return;
  }

  hipStream_t stream = nullptr;
  for (std::uint32_t t = 0; t < T && ok; ++t) {
    const std::uint32_t row = ring != 0 ? (pos0 + t) % plane_rows : pos0 + t;
    const std::size_t off = static_cast<std::size_t>(t) * kKvHeads * kHeadDim;
    try {
      superroc::hip::LaunchInkling2KvWriteF16(d_kt + off, d_vt + off, d_kh,
                                              d_vh, kKvHeads, kHeadDim,
                                              plane_rows, row, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " kvwrite threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    try {
      unsetenv("SUPERROC_INK_ATTN_BAND");
      superroc::hip::Inkling2WmmaPrefillAttention(
          d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_ref, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
          stream);
      setenv("SUPERROC_INK_ATTN_BAND", "mma", 1);
      superroc::hip::Inkling2WmmaPrefillAttention(
          d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_new, kHeads, kKvHeads,
          kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
          stream);
      unsetenv("SUPERROC_INK_ATTN_BAND");
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " prefill threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> ref(q_elems), got(q_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(ref.data(), d_ref, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ref") &&
         HipOk(hipMemcpy(got.data(), d_new, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy new");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_kt);
  (void)hipFree(d_vt);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  (void)hipFree(d_r);
  (void)hipFree(d_bias);
  (void)hipFree(d_sinks);
  (void)hipFree(d_ref);
  (void)hipFree(d_new);
  if (!ok) {
    return;
  }
  double max_abs = 0.0, max_ref = 0.0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    const double d =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    if (d > max_abs)
      max_abs = d;
    const double a = std::fabs(static_cast<double>(ref[i]));
    if (a > max_ref)
      max_ref = a;
  }
  if (max_abs > g_max_abs)
    g_max_abs = max_abs;
  const double tol = 2e-3 * (max_ref > 1.0 ? max_ref : 1.0);
  Report("attn-band " + name, max_abs <= tol,
         "max_abs=" + F(max_abs) + " max_ref=" + F(max_ref) + " tol=" + F(tol));
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_attn_band_test: no HIP device; skipping\n";
    return 77;
  }
  // The band switch is read per launcher call; pin the probe off and save
  // the outer band value so both modes run cleanly in this process.
  const char* outer_band = std::getenv("SUPERROC_INK_ATTN_BAND");
  const std::string saved_band =
      outer_band != nullptr ? std::string(outer_band) : std::string();
  const bool had_band = outer_band != nullptr;
  const char* outer_probe = std::getenv("SUPERROC_INK_ATTN_PROBE");
  const std::string saved_probe =
      outer_probe != nullptr ? std::string(outer_probe) : std::string();
  const bool had_probe = outer_probe != nullptr;
  unsetenv("SUPERROC_INK_ATTN_BAND");
  unsetenv("SUPERROC_INK_ATTN_PROBE");

  std::mt19937 rng(0xA77A2u);
  int cases = 0;
  for (std::uint32_t T : {37U, 2048U}) {
    for (std::uint32_t pos0 : {0U, 1000U}) {
      for (std::uint32_t ring : {0U, 1U}) {
        const std::uint32_t window = ring != 0 ? kWindow : 0U;
        const std::uint32_t plane_rows = ring != 0 ? window + T : pos0 + T;
        RunCase(rng,
                "T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) +
                    " ring=" + std::to_string(ring),
                T, pos0, window, ring, plane_rows);
        ++cases;
      }
    }
  }
  if (had_band) {
    setenv("SUPERROC_INK_ATTN_BAND", saved_band.c_str(), 1);
  }
  if (had_probe) {
    setenv("SUPERROC_INK_ATTN_PROBE", saved_probe.c_str(), 1);
  }
  if (g_fail == 0) {
    std::cout << "ATTN-BAND-OK exact-cases=" << cases
              << " max_abs=" << F(g_max_abs) << "\n";
  }
  return g_fail;
}
#endif
