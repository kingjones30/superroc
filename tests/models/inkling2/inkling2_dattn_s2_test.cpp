// Inkling 2 S2 gate test: the V2 router (S2 or M1 per
// SUPERROC_INK_DATTN_S2) against the V1 oracle on fixed-seed random F16
// planes, full and local slots, at the six gate depths n = 1, 2, 64, 513,
// 777, 1024. Gate: out rel L2 <= 1e-5, finite, one line per case.
// `--dump <file> <pos> <ring> [plane_rows]` runs one case and writes the
// router's out row (3072 floats, native endian) for the cross-process S2-vs
// -M1 max_rel compare (the S2 switch is process-wide: run once with
// SUPERROC_INK_DATTN_S2=1 and once with =0 on the same case). Exit 0 pass,
// 1 fail, 77 no HIP.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dattn_s2_test built without HIP\n";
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
constexpr double kTolRelL2 = 1e-5;
constexpr double kTolScores = 1e-6;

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

// One decode position: V2 router vs the V1 oracle. Returns the router out
// (empty when the launch failed).
std::vector<float> RunCase(std::mt19937& rng, const std::string& name,
                           std::uint32_t pos, std::uint32_t ring,
                           std::uint32_t plane_rows) {
  const std::uint32_t n_cells =
      ring != 0 ? (pos + 1 < 1024 ? pos + 1 : 1024) : pos + 1;
  const bool s2 = superroc::hip::Inkling2DattnV2UsesS2(n_cells, kHeadDim);
  const std::string path = s2 ? "s2" : "m1-or-other";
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
        *d_scores_ref = nullptr, *d_out = nullptr, *d_ref = nullptr,
        *d_partials = nullptr;
  __half* d_kh = nullptr;
  __half* d_vh = nullptr;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      HipOk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      HipOk(hipMalloc(&d_scores, scores_elems * sizeof(float)),
            "malloc scores") &&
      HipOk(hipMalloc(&d_scores_ref, scores_elems * sizeof(float)),
            "malloc scores_ref") &&
      HipOk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc out") &&
      HipOk(hipMalloc(&d_ref, q_elems * sizeof(float)), "malloc ref") &&
      HipOk(hipMalloc(&d_partials, partials_elems * sizeof(float)),
            "malloc partials") &&
      HipOk(hipMalloc(&d_kh, plane_elems * sizeof(__half)), "malloc kh") &&
      HipOk(hipMalloc(&d_vh, plane_elems * sizeof(__half)), "malloc vh");
  if (ok) {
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
  }
  hipStream_t stream = nullptr;
  if (ok) {
    try {
      superroc::hip::LaunchInkling2DecodeAttentionF16(
          d_q, d_kh, d_vh, d_table, d_scores_ref, n_cells, d_ref, kHeads,
          kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " V1 oracle threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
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
    return {};
  }
  bool finite = true;
  for (float v : got) {
    if (!std::isfinite(v)) {
      finite = false;
      break;
    }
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
  Report(path + " " + name,
         finite && rel_l2 <= kTolRelL2 && s_rel <= kTolScores,
         "rel_l2=" + F(rel_l2) + " (tol " + F(kTolRelL2) +
             ") scores_rel=" + F(s_rel) + " finite=" + (finite ? "1" : "0") +
             " n=" + std::to_string(n_cells));
  return got;
}

void Dump(const std::string& file, std::uint32_t pos, std::uint32_t ring,
          std::uint32_t plane_rows) {
  std::mt19937 rng(20261123);
  std::vector<float> out =
      RunCase(rng, "dump pos=" + std::to_string(pos), pos, ring, plane_rows);
  if (out.empty()) {
    return;
  }
  std::ofstream os(file, std::ios::binary);
  os.write(reinterpret_cast<const char*>(out.data()),
           static_cast<std::streamsize>(out.size() * sizeof(float)));
  os.close();
  if (!os) {
    std::cerr << "FAIL dump: cannot write " << file << "\n";
    g_fail = 1;
    return;
  }
  std::cout << "dump " << file << " elems=" << out.size() << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_dattn_s2_test: no HIP device; skipping\n";
    return 77;
  }
  const std::string arg = argc > 1 ? std::string(argv[1]) : "";
  if (arg == "--dump") {
    if (argc < 5) {
      std::cerr << "usage: inkling2_dattn_s2_test --dump <file> <pos> "
                   "<ring> [plane_rows]\n";
      return 1;
    }
    Dump(argv[2], static_cast<std::uint32_t>(std::stoul(argv[3])),
         static_cast<std::uint32_t>(std::stoul(argv[4])),
         argc > 5 ? static_cast<std::uint32_t>(std::stoul(argv[5])) : 32768U);
    return g_fail;
  }
  std::mt19937 rng(20261123);
  for (std::uint32_t pos : {0U, 1U, 63U, 512U, 776U, 1023U}) {
    RunCase(rng, "full pos=" + std::to_string(pos), pos, 0U, 32768U);
  }
  for (std::uint32_t pos : {0U, 1U, 63U, 512U, 776U, 1023U}) {
    RunCase(rng, "local pos=" + std::to_string(pos), pos, 1U, 1024U);
  }
  if (g_fail == 0) {
    std::cout << "inkling2_dattn_s2_test ALL PASS\n";
  }
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
