// R-row (1..8) fused router vs one single-row fused call per
// row, on synthetic gate/bias/x at real and small shapes. No model file.
//
// Shapes: (128 experts, k 2304, 8 used) is the model (products-first GEMV +
// one-wave top-k); (32, 512, 4) covers the serial-chain GEMV + wide top-k;
// (8, 100, 2) covers the scalar GEMV + wide top-k. Weight kinds: F32
// (random floats with one poisoned element, so no BF16 shadow) and
// BF16-shadow (rounded to exact BF16, so the widening path runs); the test
// asserts the shadow builder's null/non-null answer to prove both kernel
// instantiations ran. Per case: one LaunchInkling2RouterFusedRows call vs
// one LaunchInkling2MoeRouteFused call per row; memcmp of ids, weights and
// both score tables (prob, sel) — 0 differing bytes, else the first
// difference and exit 1. Timing (real shape, rows 8, BF16-shadow): 2 warm-up
// + 20 samples, median ms per call for single-row x 8 vs rows.
//
// Every device buffer is allocated up front per case and lives until main
// returns: the shadow cache is keyed by device pointer, so freeing a weight
// buffer and reallocating the same address mid-run would alias a stale
// entry.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/inkling2_bf16_shadow.hpp"
#include "src/models/inkling2/hip/inkling2_router_fused.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_router_rows_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;
int g_cases = 0;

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

struct DevMem {
  void* p = nullptr;
  explicit DevMem(std::size_t bytes = 16) { HIP_CHECK(hipMalloc(&p, bytes)); }
  ~DevMem() {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  DevMem(DevMem&& other) noexcept : p(other.p) { other.p = nullptr; }
  DevMem& operator=(DevMem&&) = delete;
};

// Round every element down to its BF16 value (keep the high 16 bits).
void RoundToBf16(std::vector<float>* v) {
  for (float& x : *v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    bits &= 0xFFFF0000u;
    std::memcpy(&x, &bits, sizeof(bits));
  }
}

void Fill(std::mt19937& rng, std::vector<float>* v, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& x : *v) {
    x = dist(rng);
  }
}

// Make one element definitely non-BF16 (set a low mantissa bit).
void PoisonOne(std::vector<float>* v, std::size_t i) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &(*v)[i], 4);
  bits |= 0x1u;
  if ((bits & 0xFFFFu) == 0u) {
    bits |= 0x2u;
  }
  std::memcpy(&(*v)[i], &bits, 4);
}

std::vector<float> CopyDtoH(const float* src, std::size_t n) {
  std::vector<float> out(n);
  HIP_CHECK(
      hipMemcpy(out.data(), src, n * sizeof(float), hipMemcpyDeviceToHost));
  return out;
}

std::vector<int> CopyDtoHInt(const int* src, std::size_t n) {
  std::vector<int> out(n);
  HIP_CHECK(hipMemcpy(out.data(), src, n * sizeof(int), hipMemcpyDeviceToHost));
  return out;
}

void CopyHtoD(void* dst, const std::vector<float>& src) {
  HIP_CHECK(hipMemcpy(dst, src.data(), src.size() * sizeof(float),
                      hipMemcpyHostToDevice));
}

// memcmp of two float buffers; reports diff bytes and the first difference.
bool CompareFloats(const char* cas, const std::vector<float>& got,
                   const std::vector<float>& ref) {
  bool pass = got.size() == ref.size();
  std::size_t diff = 0;
  std::size_t first = 0;
  if (pass) {
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
        if (diff == 0) {
          first = i;
        }
        ++diff;
      }
    }
    pass = diff == 0;
  }
  char nums[256];
  if (pass) {
    std::snprintf(nums, sizeof(nums), "diffbytes=0/%zu", got.size() * 4);
  } else if (got.size() != ref.size()) {
    std::snprintf(nums, sizeof(nums), "size %zu vs %zu", got.size(),
                  ref.size());
  } else {
    std::uint32_t a = 0, b = 0;
    std::memcpy(&a, &got[first], 4);
    std::memcpy(&b, &ref[first], 4);
    std::snprintf(nums, sizeof(nums),
                  "diffbytes=%zu/%zu first=%zu got=%a(0x%08x) ref=%a(0x%08x)",
                  diff * 4, got.size() * 4, first, (double)got[first], a,
                  (double)ref[first], b);
  }
  Report(cas, pass, nums);
  return pass;
}

bool CompareInts(const char* cas, const std::vector<int>& got,
                 const std::vector<int>& ref) {
  const bool pass =
      got.size() == ref.size() &&
      std::memcmp(got.data(), ref.data(), got.size() * sizeof(int)) == 0;
  char nums[256];
  if (pass) {
    std::snprintf(nums, sizeof(nums), "diffbytes=0/%zu",
                  got.size() * sizeof(int));
  } else {
    std::size_t first = 0;
    const std::size_t n = std::min(got.size(), ref.size());
    while (first < n && got[first] == ref[first]) {
      ++first;
    }
    const int a = first < got.size() ? got[first] : -999999;
    const int b = first < ref.size() ? ref[first] : -999999;
    std::snprintf(nums, sizeof(nums), "first=%zu got=%d ref=%d", first, a, b);
  }
  Report(cas, pass, nums);
  return pass;
}

constexpr float kScale = 8.0F;
constexpr float kNormEps = 1.0e-20F;

// Buffers for one (shape, weight-kind, rows) case. All device memory lives
// until main returns (shadow cache keyed by pointer).
struct CaseBufs {
  std::uint32_t n_expert = 0;
  std::uint32_t k = 0;
  std::uint32_t n_used = 0;
  std::uint32_t rows = 0;
  DevMem d_x;
  DevMem d_gate;
  DevMem d_bias;
  DevMem d_ids_rows;
  DevMem d_w_rows;
  DevMem d_ids_1;
  DevMem d_w_1;
  CaseBufs(std::uint32_t ne, std::uint32_t kk, std::uint32_t nu,
           std::uint32_t r)
      : n_expert(ne),
        k(kk),
        n_used(nu),
        rows(r),
        d_x(static_cast<std::size_t>(r) * kk * sizeof(float)),
        d_gate(static_cast<std::size_t>(ne) * kk * sizeof(float)),
        d_bias(ne * sizeof(float)),
        d_ids_rows(static_cast<std::size_t>(r) * nu * sizeof(int)),
        d_w_rows(static_cast<std::size_t>(r) * nu * sizeof(float)),
        d_ids_1(nu * sizeof(int)),
        d_w_1(nu * sizeof(float)) {}
};

std::vector<CaseBufs> g_bufs;

bool RunCase(std::mt19937& rng, std::uint32_t n_expert, std::uint32_t k,
             std::uint32_t n_used, std::uint32_t rows, bool bf16,
             const char* tag) {
  g_bufs.emplace_back(n_expert, k, n_used, rows);
  CaseBufs& b = g_bufs.back();
  std::vector<float> h_x(static_cast<std::size_t>(rows) * k);
  std::vector<float> h_gate(static_cast<std::size_t>(n_expert) * k);
  std::vector<float> h_bias(n_expert);
  Fill(rng, &h_x, -2.0F, 2.0F);
  Fill(rng, &h_gate, -2.0F, 2.0F);
  Fill(rng, &h_bias, -1.0F, 1.0F);
  if (bf16) {
    RoundToBf16(&h_gate);
  } else {
    PoisonOne(&h_gate, 0);
  }
  CopyHtoD(b.d_x.p, h_x);
  CopyHtoD(b.d_gate.p, h_gate);
  CopyHtoD(b.d_bias.p, h_bias);
  // Prove which GEMV instantiation both legs will run.
  const std::uint16_t* shadow = superroc::hip::Inkling2Bf16Shadow(
      b.d_gate.p, static_cast<std::size_t>(n_expert) * k, nullptr);
  const bool shadow_ok = bf16 ? (shadow != nullptr) : (shadow == nullptr);
  {
    char cas[128];
    std::snprintf(cas, sizeof(cas), "router-rows %s %s shadow-%s", tag,
                  bf16 ? "bf16" : "f32", shadow_ok ? "ok" : "WRONG");
    Report(cas, shadow_ok, shadow_ok ? "as expected" : "wrong path");
    if (!shadow_ok) {
      return false;
    }
  }
  const float* x = static_cast<const float*>(b.d_x.p);
  const float* gate = static_cast<const float*>(b.d_gate.p);
  const float* bias = static_cast<const float*>(b.d_bias.p);
  int* ids_rows = static_cast<int*>(b.d_ids_rows.p);
  float* w_rows = static_cast<float*>(b.d_w_rows.p);
  try {
    superroc::hip::LaunchInkling2RouterFusedRows(
        x, gate, bias, ids_rows, w_rows, k, n_expert, n_used, kScale, kNormEps,
        rows, k, n_used, nullptr);
  } catch (const std::exception& e) {
    Report("router-rows rows-launch", false, e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync rows")) {
    return false;
  }
  const float* prob_rows = nullptr;
  const float* sel_rows = nullptr;
  superroc::hip::Inkling2RouterFusedScorePtrs(&prob_rows, &sel_rows);
  std::vector<int> ids_got =
      CopyDtoHInt(ids_rows, static_cast<std::size_t>(rows) * n_used);
  std::vector<float> w_got =
      CopyDtoH(w_rows, static_cast<std::size_t>(rows) * n_used);
  std::vector<float> prob_got =
      CopyDtoH(prob_rows, static_cast<std::size_t>(rows) * n_expert);
  std::vector<float> sel_got =
      CopyDtoH(sel_rows, static_cast<std::size_t>(rows) * n_expert);
  // Reference: one single-row call per row.
  int* ids_1 = static_cast<int*>(b.d_ids_1.p);
  float* w_1 = static_cast<float*>(b.d_w_1.p);
  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    try {
      superroc::hip::LaunchInkling2MoeRouteFused(
          x + static_cast<std::size_t>(r) * k, gate, bias, ids_1, w_1, k,
          n_expert, n_used, kScale, kNormEps, nullptr);
    } catch (const std::exception& e) {
      Report("router-rows single-launch", false, e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync single")) {
      return false;
    }
    const float* prob_1 = nullptr;
    const float* sel_1 = nullptr;
    superroc::hip::Inkling2RouterFusedScorePtrs(&prob_1, &sel_1);
    std::vector<int> ids_ref = CopyDtoHInt(ids_1, n_used);
    std::vector<float> w_ref = CopyDtoH(w_1, n_used);
    std::vector<float> prob_ref = CopyDtoH(prob_1, n_expert);
    std::vector<float> sel_ref = CopyDtoH(sel_1, n_expert);
    const std::size_t io = static_cast<std::size_t>(r) * n_used;
    const std::size_t so = static_cast<std::size_t>(r) * n_expert;
    char cas[160];
    std::snprintf(cas, sizeof(cas), "router-rows %s %s rows=%u r=%u ids", tag,
                  bf16 ? "bf16" : "f32", rows, r);
    ok &= CompareInts(
        cas,
        std::vector<int>(ids_got.begin() + io, ids_got.begin() + io + n_used),
        ids_ref);
    std::snprintf(cas, sizeof(cas), "router-rows %s %s rows=%u r=%u weights",
                  tag, bf16 ? "bf16" : "f32", rows, r);
    ok &= CompareFloats(
        cas,
        std::vector<float>(w_got.begin() + io, w_got.begin() + io + n_used),
        w_ref);
    std::snprintf(cas, sizeof(cas), "router-rows %s %s rows=%u r=%u prob", tag,
                  bf16 ? "bf16" : "f32", rows, r);
    ok &= CompareFloats(cas,
                        std::vector<float>(prob_got.begin() + so,
                                           prob_got.begin() + so + n_expert),
                        prob_ref);
    std::snprintf(cas, sizeof(cas), "router-rows %s %s rows=%u r=%u sel", tag,
                  bf16 ? "bf16" : "f32", rows, r);
    ok &= CompareFloats(cas,
                        std::vector<float>(sel_got.begin() + so,
                                           sel_got.begin() + so + n_expert),
                        sel_ref);
  }
  ++g_cases;
  return ok;
}

double MedianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

// Timing at rows 8, real shape, BF16-shadow weights: 8 single-row calls vs
// one rows call. 2 warm-up + 20 samples, median ms per call.
bool RunTime(std::mt19937& rng, double* single_ms, double* rows_ms) {
  constexpr std::uint32_t n_expert = 128;
  constexpr std::uint32_t k = 2304;
  constexpr std::uint32_t n_used = 8;
  constexpr std::uint32_t rows = 8;
  g_bufs.emplace_back(n_expert, k, n_used, rows);
  CaseBufs& b = g_bufs.back();
  std::vector<float> h_x(static_cast<std::size_t>(rows) * k);
  std::vector<float> h_gate(static_cast<std::size_t>(n_expert) * k);
  std::vector<float> h_bias(n_expert);
  Fill(rng, &h_x, -2.0F, 2.0F);
  Fill(rng, &h_gate, -2.0F, 2.0F);
  Fill(rng, &h_bias, -1.0F, 1.0F);
  RoundToBf16(&h_gate);
  CopyHtoD(b.d_x.p, h_x);
  CopyHtoD(b.d_gate.p, h_gate);
  CopyHtoD(b.d_bias.p, h_bias);
  const float* x = static_cast<const float*>(b.d_x.p);
  const float* gate = static_cast<const float*>(b.d_gate.p);
  const float* bias = static_cast<const float*>(b.d_bias.p);
  int* ids_rows = static_cast<int*>(b.d_ids_rows.p);
  float* w_rows = static_cast<float*>(b.d_w_rows.p);
  int* ids_1 = static_cast<int*>(b.d_ids_1.p);
  float* w_1 = static_cast<float*>(b.d_w_1.p);
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  if (!HipOk(hipEventCreate(&start), "create start") ||
      !HipOk(hipEventCreate(&stop), "create stop")) {
    return false;
  }
  try {
    for (int i = 0; i < 2; ++i) {
      for (std::uint32_t r = 0; r < rows; ++r) {
        superroc::hip::LaunchInkling2MoeRouteFused(
            x + static_cast<std::size_t>(r) * k, gate, bias, ids_1, w_1, k,
            n_expert, n_used, kScale, kNormEps, nullptr);
      }
      superroc::hip::LaunchInkling2RouterFusedRows(
          x, gate, bias, ids_rows, w_rows, k, n_expert, n_used, kScale,
          kNormEps, rows, k, n_used, nullptr);
    }
    if (!HipOk(hipDeviceSynchronize(), "sync warmup")) {
      return false;
    }
    std::vector<double> samples;
    samples.reserve(20);
    for (int i = 0; i < 20; ++i) {
      HipOk(hipEventRecord(start, nullptr), "record start");
      for (std::uint32_t r = 0; r < rows; ++r) {
        superroc::hip::LaunchInkling2MoeRouteFused(
            x + static_cast<std::size_t>(r) * k, gate, bias, ids_1, w_1, k,
            n_expert, n_used, kScale, kNormEps, nullptr);
      }
      HipOk(hipEventRecord(stop, nullptr), "record stop");
      HipOk(hipEventSynchronize(stop), "sync stop");
      float ms = 0.0F;
      HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      samples.push_back(ms);
    }
    *single_ms = MedianMs(samples);
    samples.clear();
    for (int i = 0; i < 20; ++i) {
      HipOk(hipEventRecord(start, nullptr), "record start");
      superroc::hip::LaunchInkling2RouterFusedRows(
          x, gate, bias, ids_rows, w_rows, k, n_expert, n_used, kScale,
          kNormEps, rows, k, n_used, nullptr);
      HipOk(hipEventRecord(stop, nullptr), "record stop");
      HipOk(hipEventSynchronize(stop), "sync stop");
      float ms = 0.0F;
      HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      samples.push_back(ms);
    }
    *rows_ms = MedianMs(samples);
  } catch (const std::exception& e) {
    Report("router-rows timing", false, e.what());
    return false;
  }
  HipOk(hipEventDestroy(start), "destroy start");
  HipOk(hipEventDestroy(stop), "destroy stop");
  std::cout << "ROUTER-ROWS time rows=8 single-x8=" << *single_ms
            << "ms rows=" << *rows_ms << "ms\n";
  return g_fail == 0;
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_router_rows_test: no HIP device; skipping\n";
    return 77;
  }
  (void)::unsetenv("SUPERROC_INK_BF16");
  (void)::unsetenv("SUPERROC_INK_ROUTER_FUSED");
  // Launcher refuses rows outside 1..8.
  bool threw = false;
  try {
    superroc::hip::LaunchInkling2RouterFusedRows(
        nullptr, nullptr, nullptr, nullptr, nullptr, 2304, 128, 8, kScale,
        kNormEps, 9, 2304, 8, nullptr);
  } catch (const std::runtime_error&) {
    threw = true;
  } catch (...) {
  }
  Report("router-rows rows=9 refused", threw, threw ? "threw" : "no throw");
  std::mt19937 rng(20261127u);
  const std::uint32_t nes[] = {128, 32, 8};
  const std::uint32_t ks[] = {2304, 512, 100};
  const std::uint32_t us[] = {8, 4, 2};
  const char* tags[] = {"128x2304x8", "32x512x4", "8x100x2"};
  for (int t = 0; t < 3; ++t) {
    for (int w = 0; w < 2; ++w) {
      for (std::uint32_t r = 1; r <= 8; ++r) {
        RunCase(rng, nes[t], ks[t], us[t], r, w == 1, tags[t]);
      }
    }
  }
  double single_ms = 0.0;
  double rows_ms = 0.0;
  if (g_fail == 0) {
    RunTime(rng, &single_ms, &rows_ms);
  }
  std::cout << "ROUTER-ROWS-SUMMARY exact-cases=" << g_cases
            << " rows8 single-x8=" << single_ms << "ms rows=" << rows_ms
            << "ms\n";
  if (g_fail == 0) {
    std::cout << "INKLING2_ROUTER_ROWS ALL PASS\n";
  }
  return g_fail;
}
#endif
