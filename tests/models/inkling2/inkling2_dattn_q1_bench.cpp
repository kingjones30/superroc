// INKDEC Q1 microbench (no model): random q / K / V / table at the real
// shapes (24 heads, 8 kv heads, head_dim 128) for n_cells in
// {1024, 2700, 8192, 32768} (default; override on the command line).
// Times 200 launches of today's V2 selection (S2 at n <= 1024, V6 above;
// honors SUPERROC_INK_DATTN_S2*, including the Q1.2 CAP/CELLS knobs) and
// reports us/call and GB/s (K + V bytes / time). One V1-oracle launch per
// depth guards correctness (rel L2, informational only).
// Exit 0 pass (all launches ran), 1 fail, 77 no HIP.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_dattn_q1_bench built without HIP\n";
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
constexpr int kIters = 200;
constexpr int kWarmup = 10;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess)
    return true;
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << " ("
            << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

void RunDepth(std::uint32_t n_cells) {
  const std::uint32_t plane_rows = n_cells;
  const std::uint32_t pos = n_cells - 1;
  const std::uint32_t ring = 0;
  const bool s2 = superroc::hip::Inkling2DattnV2UsesS2(n_cells, kHeadDim);
  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::size_t scores_elems = static_cast<std::size_t>(kHeads) * n_cells;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::mt19937 rng(20261128U + n_cells);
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
        *d_out = nullptr, *d_ref = nullptr, *d_partials = nullptr;
  __half *d_kh = nullptr, *d_vh = nullptr;
  bool ok =
      HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") &&
      HipOk(hipMalloc(&d_table, table_elems * sizeof(float)), "malloc table") &&
      HipOk(hipMalloc(&d_scores, scores_elems * sizeof(float)),
            "malloc scores") &&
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
    // One V1-oracle launch for the informational correctness check.
    try {
      superroc::hip::LaunchInkling2DecodeAttentionF16(
          d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_ref, kHeads, kKvHeads,
          kHeadDim, n_cells, plane_rows, ring, pos, kExtent, stream);
    } catch (const std::exception& e) {
      std::cerr << "FAIL n=" << n_cells << " V1 oracle threw: " << e.what()
                << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  auto launch_v2 = [&]() {
    superroc::hip::LaunchInkling2DecodeAttentionV2(
        d_q, d_kh, d_vh, d_table, d_scores, n_cells, d_out, d_partials, kHeads,
        kKvHeads, kHeadDim, n_cells, plane_rows, ring, pos, kExtent, stream);
  };
  if (ok) {
    try {
      for (int i = 0; i < kWarmup; ++i)
        launch_v2();
      if (!HipOk(hipDeviceSynchronize(), "warmup sync"))
        ok = false;
    } catch (const std::exception& e) {
      std::cerr << "FAIL n=" << n_cells << " V2 threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  float ms = 0.0F;
  if (ok) {
    hipEvent_t start = nullptr, stop = nullptr;
    ok = HipOk(hipEventCreate(&start), "event start") &&
         HipOk(hipEventCreate(&stop), "event stop");
    if (ok) {
      try {
        HipOk(hipEventRecord(start, stream), "record start");
        for (int i = 0; i < kIters; ++i)
          launch_v2();
        HipOk(hipEventRecord(stop, stream), "record stop");
        HipOk(hipEventSynchronize(stop), "event sync");
        HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      } catch (const std::exception& e) {
        std::cerr << "FAIL n=" << n_cells << " timed V2 threw: " << e.what()
                  << "\n";
        g_fail = 1;
        ok = false;
      }
    }
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
  }
  double rel_l2 = -1.0;
  if (ok) {
    std::vector<float> got(q_elems), ref(q_elems);
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(got.data(), d_out, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy out") &&
         HipOk(hipMemcpy(ref.data(), d_ref, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ref");
    if (ok) {
      double num = 0.0, den = 0.0;
      for (std::size_t i = 0; i < q_elems; ++i) {
        const double d =
            static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
      }
      rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-6);
    }
  }
  // optional scores dump for the base-vs-QKPAR max-abs diff
  // (SUPERROC_INK_DATTN_DUMP_SCORES=<path>: raw float32 scores dump).
  // optional out dump for the QKPAR-vs-TILE64 max-abs out diff
  // (SUPERROC_INK_DATTN_DUMP_OUT=<path>: raw float32 out dump).
  if (ok) {
    if (const char* dump = std::getenv("SUPERROC_INK_DATTN_DUMP_SCORES")) {
      if (dump[0] != '\0') {
        std::vector<float> scores(scores_elems);
        if (HipOk(
                hipMemcpy(scores.data(), d_scores, scores_elems * sizeof(float),
                          hipMemcpyDeviceToHost),
                "copy scores dump")) {
          FILE* f = std::fopen(dump, "wb");
          if (f != nullptr) {
            std::fwrite(scores.data(), sizeof(float), scores_elems, f);
            std::fclose(f);
          } else {
            std::cerr << "FAIL n=" << n_cells
                      << " scores dump open failed: " << dump << "\n";
            g_fail = 1;
            ok = false;
          }
        } else {
          ok = false;
        }
      }
    }
  }
  // optional out dump for the QKPAR-vs-TILE64 max-abs out diff.
  if (ok) {
    if (const char* dump = std::getenv("SUPERROC_INK_DATTN_DUMP_OUT")) {
      if (dump[0] != '\0') {
        std::vector<float> outv(q_elems);
        if (HipOk(hipMemcpy(outv.data(), d_out, q_elems * sizeof(float),
                            hipMemcpyDeviceToHost),
                  "copy out dump")) {
          FILE* f = std::fopen(dump, "wb");
          if (f != nullptr) {
            std::fwrite(outv.data(), sizeof(float), q_elems, f);
            std::fclose(f);
          } else {
            std::cerr << "FAIL n=" << n_cells
                      << " out dump open failed: " << dump << "\n";
            g_fail = 1;
            ok = false;
          }
        } else {
          ok = false;
        }
      }
    }
  }
  (void)hipFree(d_q);
  (void)hipFree(d_table);
  (void)hipFree(d_scores);
  (void)hipFree(d_out);
  (void)hipFree(d_ref);
  (void)hipFree(d_partials);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  if (!ok)
    return;
  // K + V bytes per call: n_cells * kv_heads * head_dim * 2 B * 2.
  const double bytes = static_cast<double>(n_cells) * kKvHeads * kHeadDim * 4.0;
  const double us = static_cast<double>(ms) * 1000.0 / kIters;
  const double gbs = bytes / (us * 1000.0);
  std::printf("Q1 n=%u path=%s us_per_call=%.3f gbs=%.2f rel_l2=%.3g\n",
              n_cells, s2 ? "s2" : "v6", us, gbs, rel_l2);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_dattn_q1_bench: no HIP device; skipping\n";
    return 77;
  }
  std::vector<std::uint32_t> depths = {1024U, 2700U, 8192U, 32768U};
  if (argc > 1) {
    depths.clear();
    for (int i = 1; i < argc; ++i)
      depths.push_back(static_cast<std::uint32_t>(std::stoul(argv[i])));
  }
  for (std::uint32_t n : depths) {
    if (n == 0)
      continue;
    RunDepth(n);
    if (g_fail != 0)
      break;
  }
  if (g_fail == 0)
    std::cout << "Q1-BENCH-OK\n";
  return g_fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
