// Inkling 2 split-K decode attention (V2) test: LaunchInkling2DecodeAttentionV2
// against the V1 oracle (LaunchInkling2DecodeAttentionF16) on fixed-seed
// random F16 planes, full and local slots. Gate: out rel L2 <= 1e-5 (F32
// accumulation, only the summation order changes), one line per case; the
// 65536-cell case SKIPs (still exit 0) when the planes do not fit in device
// memory. V4 vs V3 (forced entries) at deep positions: scores must
// be bitwise equal (max abs diff exactly 0), out rel L2 <= 1e-5.
// V5 vs V4 (forced entries): scores AND out rel L2 <= 2e-4 (half-Q rounding
// + pair order change the values; the ~9e-5
// half-Q floor is noise-class for the unit test only).
// the router-vs-V1-oracle RunCase lines use
// tol 1e-5/1e-6 (out/scores) where the routed kernel is exact (S2,
// n <= 1024) and 3e-4 on both components where it is V6 (n > 1024): V6
// stages Q in half (the pre-existing half-Q floor, ~1e-4 in scores) and
// quantizes P to f16 (~2e-4 in out).
// `--bench` runs the per-call microbench instead (hipEvent,
// 3 warmups + 10 timed, V1 vs V2 at pos 512/4096/32768/65536, plus the
// A-B-A-B V3 vs V4 at 16384/32768/65536 with GB/s, plus the A-B-A-B
// V4 vs V4-nodot / V4-noO (needs SUPERROC_INK_I15A=1), the A-B-A-B
// V4 vs V5, the A-B-A-B V5 vs V6s and the A-B-A-B V5 vs V6 at
// 16384/32768. Exit 0 pass, 1 fail, 77 no HIP. V6s vs V5 (forced
// entries, gate out rel L2 <= 1e-5 + finite) and V6 vs the fp32 V1
// oracle (gate out rel L2 <= 3e-4 + finite) at n = 4609/8192/16384/32768,
// full and ring planes.

#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_decode_attention_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

constexpr std::uint32_t kHeads = 24U;
constexpr std::uint32_t kKvHeads = 8U;
constexpr std::uint32_t kHeadDim = 128U;
constexpr std::uint32_t kExtent = 1024U;
constexpr std::uint32_t kTolOut = 0;  // compared as rel L2 below
constexpr double kTolRelL2 = 1e-5;
constexpr double kTolScores = 1e-6;
// V5-vs-V4 tolerance only. Every other case
// keeps kTolRelL2 / kTolScores.
constexpr double kTolV5 = 2e-4;
// V6-vs-V5 gate: out rel L2 <= 1e-5, finite.
// (the V6-vs-V5 slot is repurposed for V6s; the V6-vs-V1 gate below
// uses kTolV6V1.)
constexpr double kTolV6 = 1e-5;
// V6-vs-V1 gate: out rel L2 <= 3e-4, finite
// (the f16 P x V quantization floor; precedent: V5-vs-V4 within 2e-4).
constexpr double kTolV6V1 = 3e-4;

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

std::string F(double v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.6g", v);
  return b;
}

// One decode position: random q/table over fixed-seed random F16 planes, V1
// oracle vs V2. `ring` selects the local ring (plane_rows = 1024) or full
// planes. Scores use stride == n_cells (both kernels write the same cells).
// `soft` (the 65536-cell case) turns allocation/copy failures into a SKIP
// instead of a FAIL, by design ("if the plane fits").
void RunCase(std::mt19937& rng, const std::string& name, std::uint32_t pos,
             std::uint32_t ring, std::uint32_t plane_rows, bool soft = false) {
  const std::uint32_t n_cells =
      ring != 0 ? (pos + 1 < 1024 ? pos + 1 : 1024) : pos + 1;
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems = static_cast<std::size_t>(kHeads) * n_cells;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim, n_cells);

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), table(table_elems);
  std::vector<__half> kh(plane_elems), vh(plane_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : table)
    v = dist(rng);
  for (__half& v : kh)
    v = __float2half(dist(rng));
  for (__half& v : vh)
    v = __float2half(dist(rng));

  float *d_q = nullptr, *d_table = nullptr, *d_scores = nullptr,
        *d_scores_ref = nullptr, *d_out = nullptr, *d_ref = nullptr,
        *d_partials = nullptr;
  __half* d_kh = nullptr;
  __half* d_vh = nullptr;
  // Soft allocations report success/failure without touching g_fail.
  const auto chk = [&](hipError_t err, const char* what) {
    if (err == hipSuccess) {
      return true;
    }
    if (!soft) {
      std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
                << " (" << hipGetErrorString(err) << ")\n";
      g_fail = 1;
    }
    return false;
  };
  bool ok =
      chk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      chk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      chk(hipMalloc(&d_scores, scores_elems * sizeof(float)),
          "malloc scores") &&
      chk(hipMalloc(&d_scores_ref, scores_elems * sizeof(float)),
          "malloc scores_ref") &&
      chk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc out") &&
      chk(hipMalloc(&d_ref, q_elems * sizeof(float)), "malloc ref") &&
      chk(hipMalloc(&d_partials, partials_elems * sizeof(float)),
          "malloc partials") &&
      chk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      chk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh");
  if (!ok) {
    (void)hipFree(d_q);
    (void)hipFree(d_table);
    (void)hipFree(d_scores);
    (void)hipFree(d_scores_ref);
    (void)hipFree(d_out);
    (void)hipFree(d_ref);
    (void)hipFree(d_partials);
    (void)hipFree(d_kh);
    (void)hipFree(d_vh);
    if (soft) {
      std::cout << "SKIP " << name
                << ": device memory for the planes unavailable\n";
      return;
    }
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") &&
       HipOk(hipMemcpy(d_table, table.data(), table_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy table") &&
       HipOk(hipMemcpy(d_kh, kh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy kh") &&
       HipOk(hipMemcpy(d_vh, vh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy vh");
  if (!ok) {
    return;
  }
  hipStream_t stream = nullptr;
  try {
    superroc::hip::LaunchInkling2DecodeAttentionF16(
        d_q, d_kh, d_vh, d_table, d_scores_ref, n_cells, d_ref, kHeads,
        kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent, stream);
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << " V1 oracle threw: " << e.what() << "\n";
    g_fail = 1;
    ok = false;
  }
  if (ok) {
    try {
      superroc::hip::LaunchInkling2DecodeAttentionV2(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " V2 threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> got(q_elems), ref(q_elems);
  std::vector<float> got_scores(scores_elems), ref_scores(scores_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(got.data(), d_out, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out") &&
         HipOk(hipMemcpy(ref.data(), d_ref, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ref") &&
         HipOk(hipMemcpy(got_scores.data(), d_scores,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy scores") &&
         HipOk(hipMemcpy(ref_scores.data(), d_scores_ref,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy scores_ref");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_table);
  (void)hipFree(d_scores);
  (void)hipFree(d_scores_ref);
  (void)hipFree(d_out);
  (void)hipFree(d_ref);
  (void)hipFree(d_partials);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  if (!ok) {
    return;
  }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    num += d * d;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  const double rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-6);
  double s_diff = 0.0, s_ref = 0.0;
  for (std::size_t i = 0; i < scores_elems; ++i) {
    const double d = std::fabs(static_cast<double>(got_scores[i]) -
                               static_cast<double>(ref_scores[i]));
    if (OrInf(d) > s_diff) {
      s_diff = OrInf(d);
    }
    const double a = std::fabs(static_cast<double>(ref_scores[i]));
    if (a > s_ref) {
      s_ref = a;
    }
  }
  const double s_rel = s_diff / (s_ref + 1e-6);
  (void)kTolOut;
  // the default router no longer serves an
  // exact kernel everywhere. n <= 1024 routes S2 (exact); n > 1024 routes V6
  // (accepted ~2e-4 WMMA floor, gate 3e-4 by default). The tol follows the
  // routed kernel on both components: V6 stages Q in half (the pre-existing
  // half-Q floor, ~1e-4 in scores) and quantizes P to f16 (~2e-4 in out),
  // so both use 3e-4 there; exact S2 keeps 1e-5/1e-6.
  const bool exact = n_cells <= 1024;
  const double tol = exact ? kTolRelL2 : kTolV6V1;
  const double stol = exact ? kTolScores : kTolV6V1;
  Report(name, rel_l2 <= tol && s_rel <= stol,
         "rel_l2=" + F(rel_l2) + " (tol " + F(tol) + ") scores_rel=" +
             F(s_rel) + " (stol " + F(stol) + ") n=" + std::to_string(n_cells));
}

// V4 vs V3 (forced entries) at deep positions, full and local planes.
// Scores must be bitwise equal (V4 keeps V3's dot order, staging and
// combine: same values in the same order), out rel L2 <= 1e-5 (only the
// max/sum/out summation order changes). The local cases run both kernels on
// the same ring problem (n_cells <= 1024) via the forced entries, so the
// router's n > 8192 rule never interferes. `soft` SKIPs instead of FAILing
// on allocation/copy errors.
void RunCaseV4vsV3(std::mt19937& rng, const std::string& name,
                   std::uint32_t pos, std::uint32_t ring,
                   std::uint32_t plane_rows, bool soft = false) {
  const std::uint32_t n_cells =
      ring != 0 ? (pos + 1 < 1024 ? pos + 1 : 1024) : pos + 1;
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems = static_cast<std::size_t>(kHeads) * n_cells;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), table(table_elems);
  std::vector<__half> kh(plane_elems), vh(plane_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : table)
    v = dist(rng);
  for (__half& v : kh)
    v = __float2half(dist(rng));
  for (__half& v : vh)
    v = __float2half(dist(rng));

  float *d_q = nullptr, *d_table = nullptr, *d_scores_v3 = nullptr,
        *d_scores_v4 = nullptr, *d_out_v3 = nullptr, *d_out_v4 = nullptr,
        *d_partials = nullptr;
  __half* d_kh = nullptr;
  __half* d_vh = nullptr;
  const auto chk = [&](hipError_t err, const char* what) {
    if (err == hipSuccess) {
      return true;
    }
    if (!soft) {
      std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
                << " (" << hipGetErrorString(err) << ")\n";
      g_fail = 1;
    }
    return false;
  };
  bool ok =
      chk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      chk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      chk(hipMalloc(&d_scores_v3, scores_elems * sizeof(float)),
          "malloc scores_v3") &&
      chk(hipMalloc(&d_scores_v4, scores_elems * sizeof(float)),
          "malloc scores_v4") &&
      chk(hipMalloc(&d_out_v3, q_elems * sizeof(float)), "malloc out_v3") &&
      chk(hipMalloc(&d_out_v4, q_elems * sizeof(float)), "malloc out_v4") &&
      chk(hipMalloc(&d_partials, partials_elems * sizeof(float)),
          "malloc partials") &&
      chk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      chk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh");
  if (!ok) {
    (void)hipFree(d_q);
    (void)hipFree(d_table);
    (void)hipFree(d_scores_v3);
    (void)hipFree(d_scores_v4);
    (void)hipFree(d_out_v3);
    (void)hipFree(d_out_v4);
    (void)hipFree(d_partials);
    (void)hipFree(d_kh);
    (void)hipFree(d_vh);
    if (soft) {
      std::cout << "SKIP " << name
                << ": device memory for v4-vs-v3 planes unavailable\n";
      return;
    }
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") &&
       HipOk(hipMemcpy(d_table, table.data(), table_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy table") &&
       HipOk(hipMemcpy(d_kh, kh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy kh") &&
       HipOk(hipMemcpy(d_vh, vh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy vh");
  if (!ok) {
    return;
  }
  hipStream_t stream = nullptr;
  try {
    superroc::hip::LaunchInkling2DecodeAttentionV3(
        d_q, d_kh, d_vh, d_table, d_scores_v3, n_cells, d_out_v3, d_partials,
        kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
        stream);
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << " V3 forced threw: " << e.what() << "\n";
    g_fail = 1;
    ok = false;
  }
  if (ok) {
    try {
      superroc::hip::LaunchInkling2DecodeAttentionV4(
          d_q, d_kh, d_vh, d_table, d_scores_v4, n_cells, d_out_v4, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " V4 forced threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> out_v3(q_elems), out_v4(q_elems);
  std::vector<float> sco_v3(scores_elems), sco_v4(scores_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(out_v3.data(), d_out_v3, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v3") &&
         HipOk(hipMemcpy(out_v4.data(), d_out_v4, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v4") &&
         HipOk(hipMemcpy(sco_v3.data(), d_scores_v3,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v3") &&
         HipOk(hipMemcpy(sco_v4.data(), d_scores_v4,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v4");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_table);
  (void)hipFree(d_scores_v3);
  (void)hipFree(d_scores_v4);
  (void)hipFree(d_out_v3);
  (void)hipFree(d_out_v4);
  (void)hipFree(d_partials);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  if (!ok) {
    return;
  }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    const double d =
        static_cast<double>(out_v4[i]) - static_cast<double>(out_v3[i]);
    num += d * d;
    den += static_cast<double>(out_v3[i]) * static_cast<double>(out_v3[i]);
  }
  const double rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-6);
  double s_maxdiff = 0.0;
  for (std::size_t i = 0; i < scores_elems; ++i) {
    const double d = std::fabs(static_cast<double>(sco_v4[i]) -
                               static_cast<double>(sco_v3[i]));
    if (OrInf(d) > s_maxdiff) {
      s_maxdiff = OrInf(d);
    }
  }
  Report(name + " v4-vs-v3", s_maxdiff == 0.0 && rel_l2 <= kTolRelL2,
         "scores_maxdiff=" + F(s_maxdiff) + " (must be 0) rel_l2=" + F(rel_l2) +
             " (tol " + F(kTolRelL2) + ") n=" + std::to_string(n_cells));
}

// V5 vs V4 (forced entries) at deep positions, full and local planes.
// V5's packed-pair dot changes the accumulation order AND rounds Q to half,
// so scores are no longer bitwise: gate is rel L2 <= 2e-4 for BOTH scores
// and out (vs V4; the ~9e-5 half-Q floor is noise-class). `soft` SKIPs
// instead of FAILing on allocation/copy errors.
void RunCaseV5vsV4(std::mt19937& rng, const std::string& name,
                   std::uint32_t pos, std::uint32_t ring,
                   std::uint32_t plane_rows, bool soft = false) {
  const std::uint32_t n_cells =
      ring != 0 ? (pos + 1 < 1024 ? pos + 1 : 1024) : pos + 1;
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems = static_cast<std::size_t>(kHeads) * n_cells;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), table(table_elems);
  std::vector<__half> kh(plane_elems), vh(plane_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : table)
    v = dist(rng);
  for (__half& v : kh)
    v = __float2half(dist(rng));
  for (__half& v : vh)
    v = __float2half(dist(rng));

  float *d_q = nullptr, *d_table = nullptr, *d_scores_v4 = nullptr,
        *d_scores_v5 = nullptr, *d_out_v4 = nullptr, *d_out_v5 = nullptr,
        *d_partials = nullptr;
  __half* d_kh = nullptr;
  __half* d_vh = nullptr;
  const auto chk = [&](hipError_t err, const char* what) {
    if (err == hipSuccess) {
      return true;
    }
    if (!soft) {
      std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
                << " (" << hipGetErrorString(err) << ")\n";
      g_fail = 1;
    }
    return false;
  };
  bool ok =
      chk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      chk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      chk(hipMalloc(&d_scores_v4, scores_elems * sizeof(float)),
          "malloc scores_v4") &&
      chk(hipMalloc(&d_scores_v5, scores_elems * sizeof(float)),
          "malloc scores_v5") &&
      chk(hipMalloc(&d_out_v4, q_elems * sizeof(float)), "malloc out_v4") &&
      chk(hipMalloc(&d_out_v5, q_elems * sizeof(float)), "malloc out_v5") &&
      chk(hipMalloc(&d_partials, partials_elems * sizeof(float)),
          "malloc partials") &&
      chk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      chk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh");
  if (!ok) {
    (void)hipFree(d_q);
    (void)hipFree(d_table);
    (void)hipFree(d_scores_v4);
    (void)hipFree(d_scores_v5);
    (void)hipFree(d_out_v4);
    (void)hipFree(d_out_v5);
    (void)hipFree(d_partials);
    (void)hipFree(d_kh);
    (void)hipFree(d_vh);
    if (soft) {
      std::cout << "SKIP " << name
                << ": device memory for v5-vs-v4 planes unavailable\n";
      return;
    }
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") &&
       HipOk(hipMemcpy(d_table, table.data(), table_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy table") &&
       HipOk(hipMemcpy(d_kh, kh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy kh") &&
       HipOk(hipMemcpy(d_vh, vh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy vh");
  if (!ok) {
    return;
  }
  hipStream_t stream = nullptr;
  try {
    superroc::hip::LaunchInkling2DecodeAttentionV4(
        d_q, d_kh, d_vh, d_table, d_scores_v4, n_cells, d_out_v4, d_partials,
        kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
        stream);
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << " V4 forced threw: " << e.what() << "\n";
    g_fail = 1;
    ok = false;
  }
  if (ok) {
    try {
      superroc::hip::LaunchInkling2DecodeAttentionV5(
          d_q, d_kh, d_vh, d_table, d_scores_v5, n_cells, d_out_v5, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " V5 forced threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> out_v4(q_elems), out_v5(q_elems);
  std::vector<float> sco_v4(scores_elems), sco_v5(scores_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(out_v4.data(), d_out_v4, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v4") &&
         HipOk(hipMemcpy(out_v5.data(), d_out_v5, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v5") &&
         HipOk(hipMemcpy(sco_v4.data(), d_scores_v4,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v4") &&
         HipOk(hipMemcpy(sco_v5.data(), d_scores_v5,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v5");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_table);
  (void)hipFree(d_scores_v4);
  (void)hipFree(d_scores_v5);
  (void)hipFree(d_out_v4);
  (void)hipFree(d_out_v5);
  (void)hipFree(d_partials);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  if (!ok) {
    return;
  }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    const double d =
        static_cast<double>(out_v5[i]) - static_cast<double>(out_v4[i]);
    num += d * d;
    den += static_cast<double>(out_v4[i]) * static_cast<double>(out_v4[i]);
  }
  const double rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-6);
  double s_num = 0.0, s_den = 0.0;
  for (std::size_t i = 0; i < scores_elems; ++i) {
    const double d =
        static_cast<double>(sco_v5[i]) - static_cast<double>(sco_v4[i]);
    s_num += d * d;
    s_den += static_cast<double>(sco_v4[i]) * static_cast<double>(sco_v4[i]);
  }
  const double s_rel = std::sqrt(s_num) / (std::sqrt(s_den) + 1e-6);
  Report(name + " v5-vs-v4", s_rel <= kTolV5 && rel_l2 <= kTolV5,
         "scores_rel_l2=" + F(s_rel) + " (tol " + F(kTolV5) +
             ") out_rel_l2=" + F(rel_l2) + " (tol " + F(kTolV5) +
             ") n=" + std::to_string(n_cells));
}

// V6s vs V5 (forced entries) at deep positions, full and local planes.
// Scores are NOT bitwise (WMMA accumulation order differs from the fdot2
// pairs, though the staged Q is V5's half Q scaled exactly): scores rel is
// report-only. Gate: out rel L2 <= 1e-5 AND every out finite on both paths
// (P x V stays in f32 exactly as V5 does it). `soft` SKIPs instead of
// FAILing on allocation/copy errors.
void RunCaseV6svsV5(std::mt19937& rng, const std::string& name,
                    std::uint32_t pos, std::uint32_t ring,
                    std::uint32_t plane_rows, bool soft = false) {
  const std::uint32_t n_cells =
      ring != 0 ? (pos + 1 < 1024 ? pos + 1 : 1024) : pos + 1;
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems = static_cast<std::size_t>(kHeads) * n_cells;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), table(table_elems);
  std::vector<__half> kh(plane_elems), vh(plane_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : table)
    v = dist(rng);
  for (__half& v : kh)
    v = __float2half(dist(rng));
  for (__half& v : vh)
    v = __float2half(dist(rng));

  float *d_q = nullptr, *d_table = nullptr, *d_scores_v5 = nullptr,
        *d_scores_v6s = nullptr, *d_out_v5 = nullptr, *d_out_v6s = nullptr,
        *d_partials = nullptr;
  __half* d_kh = nullptr;
  __half* d_vh = nullptr;
  const auto chk = [&](hipError_t err, const char* what) {
    if (err == hipSuccess) {
      return true;
    }
    if (!soft) {
      std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
                << " (" << hipGetErrorString(err) << ")\n";
      g_fail = 1;
    }
    return false;
  };
  bool ok =
      chk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      chk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      chk(hipMalloc(&d_scores_v5, scores_elems * sizeof(float)),
          "malloc scores_v5") &&
      chk(hipMalloc(&d_scores_v6s, scores_elems * sizeof(float)),
          "malloc scores_v6s") &&
      chk(hipMalloc(&d_out_v5, q_elems * sizeof(float)), "malloc out_v5") &&
      chk(hipMalloc(&d_out_v6s, q_elems * sizeof(float)), "malloc out_v6s") &&
      chk(hipMalloc(&d_partials, partials_elems * sizeof(float)),
          "malloc partials") &&
      chk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      chk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh");
  if (!ok) {
    (void)hipFree(d_q);
    (void)hipFree(d_table);
    (void)hipFree(d_scores_v5);
    (void)hipFree(d_scores_v6s);
    (void)hipFree(d_out_v5);
    (void)hipFree(d_out_v6s);
    (void)hipFree(d_partials);
    (void)hipFree(d_kh);
    (void)hipFree(d_vh);
    if (soft) {
      std::cout << "SKIP " << name
                << ": device memory for v6s-vs-v5 planes unavailable\n";
      return;
    }
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") &&
       HipOk(hipMemcpy(d_table, table.data(), table_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy table") &&
       HipOk(hipMemcpy(d_kh, kh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy kh") &&
       HipOk(hipMemcpy(d_vh, vh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy vh");
  if (!ok) {
    return;
  }
  hipStream_t stream = nullptr;
  try {
    superroc::hip::LaunchInkling2DecodeAttentionV5(
        d_q, d_kh, d_vh, d_table, d_scores_v5, n_cells, d_out_v5, d_partials,
        kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
        stream);
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << " V5 forced threw: " << e.what() << "\n";
    g_fail = 1;
    ok = false;
  }
  if (ok) {
    try {
      superroc::hip::LaunchInkling2DecodeAttentionV6s(
          d_q, d_kh, d_vh, d_table, d_scores_v6s, n_cells, d_out_v6s,
          d_partials, kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring,
          pos, kExtent, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " V6s forced threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> out_v5(q_elems), out_v6s(q_elems);
  std::vector<float> sco_v5(scores_elems), sco_v6s(scores_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(out_v5.data(), d_out_v5, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v5") &&
         HipOk(hipMemcpy(out_v6s.data(), d_out_v6s, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v6s") &&
         HipOk(hipMemcpy(sco_v5.data(), d_scores_v5,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v5") &&
         HipOk(hipMemcpy(sco_v6s.data(), d_scores_v6s,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v6s");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_table);
  (void)hipFree(d_scores_v5);
  (void)hipFree(d_scores_v6s);
  (void)hipFree(d_out_v5);
  (void)hipFree(d_out_v6s);
  (void)hipFree(d_partials);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  if (!ok) {
    return;
  }
  double num = 0.0, den = 0.0;
  std::uint32_t nonfinite = 0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    if (!std::isfinite(out_v5[i]) || !std::isfinite(out_v6s[i])) {
      ++nonfinite;
    }
    const double d =
        static_cast<double>(out_v6s[i]) - static_cast<double>(out_v5[i]);
    num += d * d;
    den += static_cast<double>(out_v5[i]) * static_cast<double>(out_v5[i]);
  }
  const double rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-6);
  double s_num = 0.0, s_den = 0.0;
  for (std::size_t i = 0; i < scores_elems; ++i) {
    const double d =
        static_cast<double>(sco_v6s[i]) - static_cast<double>(sco_v5[i]);
    s_num += d * d;
    s_den += static_cast<double>(sco_v5[i]) * static_cast<double>(sco_v5[i]);
  }
  const double s_rel = std::sqrt(s_num) / (std::sqrt(s_den) + 1e-6);
  Report(name + " v6s-vs-v5", rel_l2 <= kTolV6 && nonfinite == 0,
         "scores_rel_l2=" + F(s_rel) +
             " (report-only) out_rel_l2=" + F(rel_l2) + " (tol " + F(kTolV6) +
             ") nonfinite=" + std::to_string(nonfinite) +
             " n=" + std::to_string(n_cells));
}

// V6 vs the fp32 V1 oracle (forced entries) at deep positions, full
// and local planes. Scores are NOT bitwise (WMMA accumulation order +
// f16 P); scores rel is report-only. Gate: out rel L2 <= 3e-4 AND every
// out finite on both paths. `soft` SKIPs instead of FAILing on
// allocation/copy errors.
void RunCaseV6vsV1(std::mt19937& rng, const std::string& name,
                   std::uint32_t pos, std::uint32_t ring,
                   std::uint32_t plane_rows, bool soft = false) {
  const std::uint32_t n_cells =
      ring != 0 ? (pos + 1 < 1024 ? pos + 1 : 1024) : pos + 1;
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems = static_cast<std::size_t>(kHeads) * n_cells;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), table(table_elems);
  std::vector<__half> kh(plane_elems), vh(plane_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : table)
    v = dist(rng);
  for (__half& v : kh)
    v = __float2half(dist(rng));
  for (__half& v : vh)
    v = __float2half(dist(rng));

  float *d_q = nullptr, *d_table = nullptr, *d_scores_v1 = nullptr,
        *d_scores_v6 = nullptr, *d_out_v1 = nullptr, *d_out_v6 = nullptr,
        *d_partials = nullptr;
  __half* d_kh = nullptr;
  __half* d_vh = nullptr;
  const auto chk = [&](hipError_t err, const char* what) {
    if (err == hipSuccess) {
      return true;
    }
    if (!soft) {
      std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
                << " (" << hipGetErrorString(err) << ")\n";
      g_fail = 1;
    }
    return false;
  };
  bool ok =
      chk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      chk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      chk(hipMalloc(&d_scores_v1, scores_elems * sizeof(float)),
          "malloc scores_v1") &&
      chk(hipMalloc(&d_scores_v6, scores_elems * sizeof(float)),
          "malloc scores_v6") &&
      chk(hipMalloc(&d_out_v1, q_elems * sizeof(float)), "malloc out_v1") &&
      chk(hipMalloc(&d_out_v6, q_elems * sizeof(float)), "malloc out_v6") &&
      chk(hipMalloc(&d_partials, partials_elems * sizeof(float)),
          "malloc partials") &&
      chk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      chk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh");
  if (!ok) {
    (void)hipFree(d_q);
    (void)hipFree(d_table);
    (void)hipFree(d_scores_v1);
    (void)hipFree(d_scores_v6);
    (void)hipFree(d_out_v1);
    (void)hipFree(d_out_v6);
    (void)hipFree(d_partials);
    (void)hipFree(d_kh);
    (void)hipFree(d_vh);
    if (soft) {
      std::cout << "SKIP " << name
                << ": device memory for v6-vs-v1 planes unavailable\n";
      return;
    }
    return;
  }
  ok = HipOk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") &&
       HipOk(hipMemcpy(d_table, table.data(), table_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy table") &&
       HipOk(hipMemcpy(d_kh, kh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy kh") &&
       HipOk(hipMemcpy(d_vh, vh.data(), plane_elems * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy vh");
  if (!ok) {
    return;
  }
  hipStream_t stream = nullptr;
  try {
    superroc::hip::LaunchInkling2DecodeAttentionF16(
        d_q, d_kh, d_vh, d_table, d_scores_v1, n_cells, d_out_v1, kHeads,
        kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent, stream);
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << " V1 oracle threw: " << e.what() << "\n";
    g_fail = 1;
    ok = false;
  }
  if (ok) {
    try {
      superroc::hip::LaunchInkling2DecodeAttentionV6(
          d_q, d_kh, d_vh, d_table, d_scores_v6, n_cells, d_out_v6, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " V6 forced threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  std::vector<float> out_v1(q_elems), out_v6(q_elems);
  std::vector<float> sco_v1(scores_elems), sco_v6(scores_elems);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(out_v1.data(), d_out_v1, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v1") &&
         HipOk(hipMemcpy(out_v6.data(), d_out_v6, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out_v6") &&
         HipOk(hipMemcpy(sco_v1.data(), d_scores_v1,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v1") &&
         HipOk(hipMemcpy(sco_v6.data(), d_scores_v6,
                         scores_elems * sizeof(float), hipMemcpyDeviceToHost),
               "copy sco_v6");
  }
  (void)hipFree(d_q);
  (void)hipFree(d_table);
  (void)hipFree(d_scores_v1);
  (void)hipFree(d_scores_v6);
  (void)hipFree(d_out_v1);
  (void)hipFree(d_out_v6);
  (void)hipFree(d_partials);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  if (!ok) {
    return;
  }
  double num = 0.0, den = 0.0;
  std::uint32_t nonfinite = 0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    if (!std::isfinite(out_v1[i]) || !std::isfinite(out_v6[i])) {
      ++nonfinite;
    }
    const double d =
        static_cast<double>(out_v6[i]) - static_cast<double>(out_v1[i]);
    num += d * d;
    den += static_cast<double>(out_v1[i]) * static_cast<double>(out_v1[i]);
  }
  const double rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-6);
  double s_num = 0.0, s_den = 0.0;
  for (std::size_t i = 0; i < scores_elems; ++i) {
    const double d =
        static_cast<double>(sco_v6[i]) - static_cast<double>(sco_v1[i]);
    s_num += d * d;
    s_den += static_cast<double>(sco_v1[i]) * static_cast<double>(sco_v1[i]);
  }
  const double s_rel = std::sqrt(s_num) / (std::sqrt(s_den) + 1e-6);
  Report(name + " v6-vs-v1", rel_l2 <= kTolV6V1 && nonfinite == 0,
         "scores_rel_l2=" + F(s_rel) +
             " (report-only) out_rel_l2=" + F(rel_l2) + " (tol " + F(kTolV6V1) +
             ") nonfinite=" + std::to_string(nonfinite) +
             " n=" + std::to_string(n_cells));
}

// Per-call microbench: hipEvent around one launch, 3 warmups + 10 timed.
// `soft` SKIPs (no FAIL) when the planes do not fit in device memory.
// path: 0 = V1 oracle, 1 = V2 router, 2 = V3 forced, 3 = V4 forced,
// 4 = V4-nodot, 5 = V4-noO, 6 = V5 forced,
// 7 = V6s forced, 8 = V6 forced (f16 P x V, kept for comparison).
// path >= 2 lines also print GB/s (= n*8 kv heads*128 head_dim*2 planes*2 B).
void BenchOnePath(std::mt19937& rng, const std::string& name, std::uint32_t pos,
                  std::uint32_t ring, std::uint32_t plane_rows, int path,
                  bool soft = false) {
  const std::uint32_t n_cells =
      ring != 0 ? (pos + 1 < 1024 ? pos + 1 : 1024) : pos + 1;
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems = static_cast<std::size_t>(kHeads) * n_cells;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(q_elems), table(table_elems);
  std::vector<__half> kh(plane_elems), vh(plane_elems);
  for (float& v : q)
    v = dist(rng);
  for (float& v : table)
    v = dist(rng);
  for (__half& v : kh)
    v = __float2half(dist(rng));
  for (__half& v : vh)
    v = __float2half(dist(rng));

  float *d_q = nullptr, *d_table = nullptr, *d_scores = nullptr,
        *d_out = nullptr, *d_partials = nullptr;
  __half* d_kh = nullptr;
  __half* d_vh = nullptr;
  const auto chk = [&](hipError_t err, const char* what) {
    if (err == hipSuccess) {
      return true;
    }
    if (!soft) {
      std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
                << " (" << hipGetErrorString(err) << ")\n";
      g_fail = 1;
    }
    return false;
  };
  bool ok =
      chk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      chk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      chk(hipMalloc(&d_scores, scores_elems * sizeof(float)),
          "malloc scores") &&
      chk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc out") &&
      chk(hipMalloc(&d_partials, partials_elems * sizeof(float)),
          "malloc partials") &&
      chk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      chk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh") &&
      chk(hipMemcpy(d_q, q.data(), q_elems * sizeof(float),
                    hipMemcpyHostToDevice),
          "copy q") &&
      chk(hipMemcpy(d_table, table.data(), table_elems * sizeof(float),
                    hipMemcpyHostToDevice),
          "copy table") &&
      chk(hipMemcpy(d_kh, kh.data(), plane_elems * sizeof(__half),
                    hipMemcpyHostToDevice),
          "copy kh") &&
      chk(hipMemcpy(d_vh, vh.data(), plane_elems * sizeof(__half),
                    hipMemcpyHostToDevice),
          "copy vh");
  if (!ok) {
    (void)hipFree(d_q);
    (void)hipFree(d_table);
    (void)hipFree(d_scores);
    (void)hipFree(d_out);
    (void)hipFree(d_partials);
    (void)hipFree(d_kh);
    (void)hipFree(d_vh);
    if (soft) {
      std::cout << "SKIP bench " << name
                << ": device memory for the planes unavailable\n";
    }
    return;
  }
  hipStream_t stream = nullptr;
  const auto launch = [&]() {
    if (path == 8) {
      superroc::hip::LaunchInkling2DecodeAttentionV6(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else if (path == 7) {
      superroc::hip::LaunchInkling2DecodeAttentionV6s(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else if (path == 6) {
      superroc::hip::LaunchInkling2DecodeAttentionV5(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else if (path == 5) {
      superroc::hip::LaunchInkling2DecodeAttentionV4NoO(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else if (path == 4) {
      superroc::hip::LaunchInkling2DecodeAttentionV4NoDot(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else if (path == 3) {
      superroc::hip::LaunchInkling2DecodeAttentionV4(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else if (path == 2) {
      superroc::hip::LaunchInkling2DecodeAttentionV3(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else if (path == 1) {
      superroc::hip::LaunchInkling2DecodeAttentionV2(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials,
          kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent,
          stream);
    } else {
      superroc::hip::LaunchInkling2DecodeAttentionF16(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, kHeads, kKvHeads,
          kHeadDim, n_cells, plane_rows, ring, pos, kExtent, stream);
    }
  };
  try {
    for (int w = 0; w < 3; ++w) {
      launch();
    }
    if (!HipOk(hipDeviceSynchronize(), "warmup sync")) {
      return;
    }
    hipEvent_t start = nullptr, stop = nullptr;
    if (!HipOk(hipEventCreate(&start), "event start") ||
        !HipOk(hipEventCreate(&stop), "event stop")) {
      return;
    }
    if (!HipOk(hipEventRecord(start, stream), "record start")) {
      return;
    }
    for (int r = 0; r < 10; ++r) {
      launch();
    }
    ok = HipOk(hipEventRecord(stop, stream), "record stop") &&
         HipOk(hipEventSynchronize(stop), "sync stop");
    float total_ms = 0.0F;
    if (ok) {
      ok = HipOk(hipEventElapsedTime(&total_ms, start, stop), "elapsed");
    }
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
    if (ok) {
      const double us = static_cast<double>(total_ms) * 100.0;
      std::cout << "bench " << name << " "
                << (path == 8   ? "v6"
                    : path == 7 ? "v6s"
                    : path == 6 ? "v5"
                    : path == 5 ? "v4noO"
                    : path == 4 ? "v4nodot"
                    : path == 3 ? "v4"
                    : path == 2 ? "v3"
                    : path == 1 ? "v2"
                                : "v1")
                << " us=" << F(us) << " n=" << n_cells;
      if (path >= 2) {
        // Bytes per call = n * kv_heads(8) * head_dim(128) * 2 planes * 2 B.
        const double gbs = static_cast<double>(n_cells) * 4096.0 / us / 1000.0;
        std::cout << " gbs=" << F(gbs);
      }
      std::cout << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL bench " << name << " threw: " << e.what() << "\n";
    g_fail = 1;
  }
  (void)hipFree(d_q);
  (void)hipFree(d_table);
  (void)hipFree(d_scores);
  (void)hipFree(d_out);
  (void)hipFree(d_partials);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
}

// Old (path, bool) bench entry kept for the existing call sites.
void BenchOne(std::mt19937& rng, const std::string& name, std::uint32_t pos,
              std::uint32_t ring, std::uint32_t plane_rows, bool v2,
              bool soft = false) {
  BenchOnePath(rng, name, pos, ring, plane_rows, v2 ? 1 : 0, soft);
}

}  // namespace

int main(int argc, char** argv) {
  // The kernels of this test; inkling2_full_attention_test has the one-pass
  // form that serves rows of up to 1,024 cells instead.
  (void)::setenv("SUPERROC_INK_WINDOW_ONEPASS", "0", 0);
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_decode_attention_test: no HIP device; skipping\n";
    return 77;
  }
  const std::string arg = argc > 1 ? std::string(argv[1]) : "";
  std::mt19937 rng(20261122);
  if (arg == "--bench") {
    for (std::uint32_t n :
         {513U, 1024U, 4097U, 8192U, 16384U, 32768U, 65536U}) {
      std::cout << "occupancy n=" << n << " blocks_per_cu="
                << superroc::hip::Inkling2DattnV2MaxActiveBlocks(n) << "\n";
    }
    // S1-range points (n=512/1024) for the short-path analysis.
    for (std::uint32_t pos : {511U, 1023U}) {
      BenchOne(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U, false);
      BenchOne(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U, true);
    }
    BenchOne(rng, "local pos=1023", 1023U, 1U, 1024U, false);
    BenchOne(rng, "local pos=1023", 1023U, 1U, 1024U, true);
    // Mid/deep points for the long-context bandwidth table.
    for (std::uint32_t pos : {512U, 4096U, 8191U, 16383U, 32767U}) {
      BenchOne(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U, false);
      BenchOne(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U, true);
    }
    // Mid-range points for the 4097-regression rule (1024-cell slices
    // below 4608 cells vs 2048-cell at/above it).
    for (std::uint32_t pos : {1099U, 2047U, 2999U, 5999U}) {
      BenchOne(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U, false);
      BenchOne(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U, true);
    }
    BenchOne(rng, "full pos=65535", 65535U, 0U, 65536U, false, true);
    BenchOne(rng, "full pos=65535", 65535U, 0U, 65536U, true, true);
    // A-B-A-B V3 vs V4 at 16384/32768/65536 (GB/s = n*8*128*2*2/us).
    for (std::uint32_t pos : {16383U, 32767U}) {
      const std::string nm = "full pos=" + std::to_string(pos);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 2);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 2);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
    }
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 2, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 2, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    // A-B-A-B V4 vs V4-nodot and V4 vs V4-noO at 16384/32768/65536.
    // Needs SUPERROC_INK_I15A=1 (the variants throw without it).
    for (std::uint32_t pos : {16383U, 32767U}) {
      const std::string nm = "full pos=" + std::to_string(pos);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 4);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 4);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 5);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 5);
    }
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 4, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 4, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 5, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 5, true);
    // A-B-A-B V4 vs V5 at 16384/32768/65536.
    for (std::uint32_t pos : {16383U, 32767U}) {
      const std::string nm = "full pos=" + std::to_string(pos);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 6);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 3);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 6);
    }
    // A-B-A-B V5 vs V6s at 16384/32768 (us/slot + GB/s).
    for (std::uint32_t pos : {16383U, 32767U}) {
      const std::string nm = "full pos=" + std::to_string(pos);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 6);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 7);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 6);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 7);
    }
    // A-B-A-B V5 vs V6 at 16384/32768 (us/slot + GB/s).
    for (std::uint32_t pos : {16383U, 32767U}) {
      const std::string nm = "full pos=" + std::to_string(pos);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 6);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 8);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 6);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 8);
    }
    // A-B-A-B router (M1 at these n) vs V6 forced at
    // 1025/1536/2048/3072/4097/4608 (us/slot; GB/s on the V6 legs).
    for (std::uint32_t pos : {1024U, 1535U, 2047U, 3071U, 4096U, 4607U}) {
      const std::string nm = "full pos=" + std::to_string(pos);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 1);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 8);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 1);
      BenchOnePath(rng, nm, pos, 0U, 32768U, 8);
    }
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 6, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 3, true);
    BenchOnePath(rng, "full pos=65535", 65535U, 0U, 65536U, 6, true);
    return g_fail;
  }
  for (std::uint32_t pos : {0U, 26U, 1023U, 1024U, 4095U, 32767U}) {
    RunCase(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U);
  }
  RunCase(rng, "full pos=65535", 65535U, 0U, 65536U, true);
  // Past 65,536 cells: a split may still hold at most 512 of them, because the
  // kernels keep one score list of that size (a 68,840-token chat gave no
  // finite word scores while 128 splits were the most).
  for (std::uint32_t pos : {65536U, 70000U, 131071U}) {
    RunCase(rng, "full pos=" + std::to_string(pos), pos, 0U, 131072U, true);
  }
  for (std::uint32_t pos : {0U, 26U, 1023U, 1024U, 4095U, 32767U}) {
    RunCase(rng, "local pos=" + std::to_string(pos), pos, 1U, 1024U);
  }
  // V4 vs V3 (forced entries) at deep positions, full and local planes.
  for (std::uint32_t pos : {8193U, 16383U, 32767U}) {
    RunCaseV4vsV3(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U);
  }
  RunCaseV4vsV3(rng, "full pos=65535", 65535U, 0U, 65536U, true);
  for (std::uint32_t pos : {8193U, 16383U, 32767U, 65535U}) {
    RunCaseV4vsV3(rng, "local pos=" + std::to_string(pos), pos, 1U, 1024U);
  }
  // V5 vs V4 (forced entries) at deep positions, full and local
  // planes. Scores are NOT bitwise (half-Q + pair order): gate rel L2
  // <= 2e-4 (every other case keeps 1e-5).
  for (std::uint32_t pos : {8193U, 16383U, 32767U}) {
    RunCaseV5vsV4(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U);
  }
  RunCaseV5vsV4(rng, "full pos=65535", 65535U, 0U, 65536U, true);
  for (std::uint32_t pos : {8193U, 16383U, 32767U, 65535U}) {
    RunCaseV5vsV4(rng, "local pos=" + std::to_string(pos), pos, 1U, 1024U);
  }
  // V6s vs V5 (forced entries) at n = 4609/8192/16384/32768, full
  // and ring planes (ring cases cap n at 1024 with deep-pos wrap). Gate:
  // out rel L2 <= 1e-5, all out finite.
  for (std::uint32_t pos : {4608U, 8191U, 16383U, 32767U}) {
    RunCaseV6svsV5(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U);
  }
  for (std::uint32_t pos : {4608U, 8191U, 16383U, 32767U}) {
    RunCaseV6svsV5(rng, "local pos=" + std::to_string(pos), pos, 1U, 1024U);
  }
  // V6 vs the fp32 V1 oracle at n = 4609/8192/16384/32768, full and
  // ring planes. Gate: out rel L2 <= 3e-4, all out finite.
  for (std::uint32_t pos : {4608U, 8191U, 16383U, 32767U}) {
    RunCaseV6vsV1(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U);
  }
  // V6 vs the fp32 V1 oracle at n = 1025/1536/2048/3072/4097/4608,
  // full plane. Gate: out rel L2 <= 3e-4, all out finite.
  for (std::uint32_t pos : {1024U, 1535U, 2047U, 3071U, 4096U, 4607U}) {
    RunCaseV6vsV1(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U);
  }
  for (std::uint32_t pos : {4608U, 8191U, 16383U, 32767U}) {
    RunCaseV6vsV1(rng, "local pos=" + std::to_string(pos), pos, 1U, 1024U);
  }
  if (g_fail == 0) {
    std::cout << "inkling2_decode_attention_test ALL PASS\n";
  }
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
