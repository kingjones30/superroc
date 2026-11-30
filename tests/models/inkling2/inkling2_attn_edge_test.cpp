// Inkling 2 prefill attention PV edge on the matrix units:
// SUPERROC_INK_ATTN_EDGE=mma groups each row block's rows by visible key
// count and runs one WMMA per group with masked keys zeroed in V.
// Block-vs-single exactness: the same rows computed in one T = 2048 call
// and as the tail rows of calls ending at each of 8 sampled rows must
// memcmp equal (0 differing bytes) on the new path, for ring 0 and ring 1.
// New vs old on a full call is compared across two processes (the switch is
// read once): this binary writes the full-call output to <out.bin>; run
// once with the switch unset and once with =mma, then --cmp the files.
// Usage: inkling2_attn_edge_test <out.bin> | --cmp <a.bin> <b.bin>.
// Exit 0 pass, 1 fail, 77 no HIP device.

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
  std::cerr << "FAIL inkling2_attn_edge_test built without HIP\n";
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
constexpr std::uint32_t kRelDims = 16U;
constexpr std::uint32_t kExtent = 1024U;
constexpr std::uint32_t kWindow = 1024U;
constexpr std::uint32_t kT = 2048U;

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

// Run one attention call (T rows) with the given inputs; appends out.
bool RunAttn(const float* d_q, const __half* d_kh, const __half* d_vh,
             const float* d_r, const float* d_bias, const float* d_sinks,
             float* d_out, std::uint32_t T, std::uint32_t pos0,
             std::uint32_t plane_rows, std::uint32_t ring, std::uint32_t window,
             const std::string& name) {
  try {
    superroc::hip::Inkling2WmmaPrefillAttention(
        d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_out, kHeads, kKvHeads,
        kHeadDim, kRelDims, kExtent, T, pos0, plane_rows, ring, window,
        nullptr);
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << " prefill threw: " << e.what() << "\n";
    g_fail = 1;
    return false;
  }
  return true;
}

// One (ring) case: full T = 2048 call plus short calls ending at each of 8
// sampled rows. When edge_mode is set, every short call's rows must memcmp
// equal the full call's rows (0 differing bytes). Always fills full_out.
void RunCase(std::mt19937& rng, const std::string& name, std::uint32_t ring,
             bool edge_mode, std::vector<float>& full_out) {
  const std::uint32_t T = kT;
  const std::uint32_t pos0 = 0;
  const std::uint32_t window = ring != 0 ? kWindow : 0U;
  const std::uint32_t plane_rows = ring != 0 ? window + T : pos0 + T;
  const std::size_t q_elems = static_cast<std::size_t>(T) * kHeads * kHeadDim;
  const std::size_t kv_tok_elems =
      static_cast<std::size_t>(T) * kKvHeads * kHeadDim;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t r_elems = static_cast<std::size_t>(T) * kHeads * kRelDims;
  const std::size_t bias_elems = static_cast<std::size_t>(kExtent) * kRelDims;
  const std::size_t sink_elems = static_cast<std::size_t>(T) * kHeads;
  const std::size_t row_elems = static_cast<std::size_t>(kHeads) * kHeadDim;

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
        *d_bias = nullptr, *d_sinks = nullptr, *d_full = nullptr,
        *d_short = nullptr;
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
      HipOk(hipMalloc(&d_full, q_elems * sizeof(float)), "malloc full") &&
      HipOk(hipMalloc(&d_short, q_elems * sizeof(float)), "malloc short");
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

  for (std::uint32_t t = 0; t < T && ok; ++t) {
    const std::uint32_t row = ring != 0 ? (pos0 + t) % plane_rows : pos0 + t;
    const std::size_t off = static_cast<std::size_t>(t) * kKvHeads * kHeadDim;
    try {
      superroc::hip::LaunchInkling2KvWriteF16(d_kt + off, d_vt + off, d_kh,
                                              d_vh, kKvHeads, kHeadDim,
                                              plane_rows, row, nullptr);
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " kvwrite threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    ok = RunAttn(d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_full, T, pos0,
                 plane_rows, ring, window, name + " full");
  }
  full_out.assign(q_elems, 0.0F);
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync") &&
         HipOk(hipMemcpy(full_out.data(), d_full, q_elems * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy full");
  }
  // Short calls ending at 8 sampled rows (tail rows), compared against the
  // full call's rows 0..T'-1. Only meaningful on the new path (read-once
  // switch is already fixed for this process); the caller gates on it.
  static const std::uint32_t kSamples[8] = {5U,    100U,  512U,  1023U,
                                            1024U, 1500U, 2000U, 2047U};
  std::vector<float> short_out(q_elems);
  for (int s = 0; s < 8 && ok; ++s) {
    const std::uint32_t Tp = kSamples[s] + 1;
    if (!RunAttn(d_q, d_kh, d_vh, d_r, d_bias, d_sinks, d_short, Tp, pos0,
                 plane_rows, ring, window, name + " short")) {
      ok = false;
      break;
    }
    ok = HipOk(hipDeviceSynchronize(), "sync short") &&
         HipOk(
             hipMemcpy(short_out.data(), d_short,
                       static_cast<std::size_t>(Tp) * row_elems * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy short");
    if (!ok) {
      break;
    }
    if (edge_mode) {
      std::size_t diff = 0;
      const std::size_t n = static_cast<std::size_t>(Tp) * row_elems;
      if (std::memcmp(short_out.data(), full_out.data(), n * sizeof(float)) !=
          0) {
        const auto* a =
            reinterpret_cast<const unsigned char*>(short_out.data());
        const auto* b = reinterpret_cast<const unsigned char*>(full_out.data());
        for (std::size_t i = 0; i < n * sizeof(float); ++i) {
          if (a[i] != b[i]) {
            ++diff;
          }
        }
      }
      Report("attn-edge " + name + " s=" + std::to_string(kSamples[s]),
             diff == 0,
             "diffbytes=" + std::to_string(diff) + "/" +
                 std::to_string(n * sizeof(float)));
    }
  }
  if (!edge_mode) {
    std::cout << "NOTE " << name
              << ": edge switch off, block-vs-single gate skipped\n";
  }
  (void)hipFree(d_q);
  (void)hipFree(d_kt);
  (void)hipFree(d_vt);
  (void)hipFree(d_kh);
  (void)hipFree(d_vh);
  (void)hipFree(d_r);
  (void)hipFree(d_bias);
  (void)hipFree(d_sinks);
  (void)hipFree(d_full);
  (void)hipFree(d_short);
}

int CmpMain(const char* a_path, const char* b_path) {
  std::FILE* fa = std::fopen(a_path, "rb");
  std::FILE* fb = std::fopen(b_path, "rb");
  if (fa == nullptr || fb == nullptr) {
    std::cerr << "FAIL cmp: cannot open inputs\n";
    if (fa != nullptr) {
      std::fclose(fa);
    }
    if (fb != nullptr) {
      std::fclose(fb);
    }
    return 1;
  }
  double max_abs = 0.0, max_ref = 0.0;
  std::size_t n = 0;
  for (;;) {
    float a = 0.0F, b = 0.0F;
    const std::size_t ra = std::fread(&a, sizeof(float), 1, fa);
    const std::size_t rb = std::fread(&b, sizeof(float), 1, fb);
    if (ra != rb) {
      std::cerr << "FAIL cmp: different lengths\n";
      std::fclose(fa);
      std::fclose(fb);
      return 1;
    }
    if (ra == 0) {
      break;
    }
    ++n;
    const double d = std::fabs(static_cast<double>(a) - static_cast<double>(b));
    if (d > max_abs) {
      max_abs = d;
    }
    const double ar = std::fabs(static_cast<double>(a));
    if (ar > max_ref) {
      max_ref = ar;
    }
  }
  std::fclose(fa);
  std::fclose(fb);
  std::cout << "EDGE-CMP n=" << n << " max_abs=" << F(max_abs)
            << " max_ref=" << F(max_ref) << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::strcmp(argv[1], "--cmp") == 0) {
    return CmpMain(argv[2], argv[3]);
  }
  if (argc != 2) {
    std::cerr << "usage: inkling2_attn_edge_test <out.bin> | "
                 "--cmp <a.bin> <b.bin>\n";
    return 1;
  }
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_attn_edge_test: no HIP device; skipping\n";
    return 77;
  }
  const char* edge_env = std::getenv("SUPERROC_INK_ATTN_EDGE");
  const bool edge_mode =
      edge_env != nullptr && std::strcmp(edge_env, "mma") == 0;
  // The probe switch must be off: probes change outputs by design.
  const char* probe_env = std::getenv("SUPERROC_INK_ATTN_PROBE");
  if (probe_env != nullptr) {
    std::cerr << "FAIL edge test needs SUPERROC_INK_ATTN_PROBE unset\n";
    return 1;
  }
  std::mt19937 rng(0xE6E0u);
  std::vector<float> out0, out1;
  RunCase(rng, "ring=0", 0U, edge_mode, out0);
  RunCase(rng, "ring=1", 1U, edge_mode, out1);
  {
    std::FILE* f = std::fopen(argv[1], "wb");
    if (f == nullptr) {
      std::cerr << "FAIL cannot open " << argv[1] << "\n";
      return 1;
    }
    const bool wok =
        std::fwrite(out0.data(), sizeof(float), out0.size(), f) ==
            out0.size() &&
        std::fwrite(out1.data(), sizeof(float), out1.size(), f) == out1.size();
    std::fclose(f);
    if (!wok) {
      std::cerr << "FAIL short write to " << argv[1] << "\n";
      return 1;
    }
    std::cout << "ATTN-EDGE-OUT rings=2 floats=" << out0.size() + out1.size()
              << (edge_mode ? " (gated)" : " (gate skipped)") << "\n";
  }
  if (g_fail == 0) {
    std::cout << "ATTN-EDGE-OK cases=2 rings\n";
  }
  return g_fail;
}
#endif
