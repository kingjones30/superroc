// gemma4 router logits on synthetic data (no model file).
//
// gemma4_router_test (label gemma4_unit):
//  * Gemma4RouterLogitsRows (one launch for every row) against the per-row
//    F32 GEMV it replaces, at 1, 7, 64 and 2048 rows. For every row the test
//    reports max_e |batched - gemv| / max_e |gemv| and requires it <= 1e-5.
//  * The top-8 expert ids as sets: compared on every row whose 8th and 9th
//    reference logits differ by more than 1e-4 of the larger of the two. Rows
//    where they are that close are counted and printed and their picks are
//    not compared (there the two kernels' own error is the tie).
//  * The cost of both forms at 2048 rows: mean of 10 launches after 3
//    warm-ups on one stream.
//  * Gemma4RouterVerifyRows (the verify pass's grouped F32 router GEMV,
//    one launch for n rows) against n separate LaunchGEMV calls at
//    n = 1, 2, 3, 4, 5, 8, 16: the output bytes must be identical
//    (memcmp == 0) for every n.
// Inputs are fixed-seed (splitmix64): x and gate are uniform in [-1, 1).
//
// Exit 0 = every check passed, 1 = a check failed, 77 = no GPU.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "src/models/gemma4/hip/gemma4_kernels.hpp"
#include "src/models/gemma4/hip/gemma4_router.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

namespace gpu = superroc::models::gemma4::gpu;

constexpr std::uint32_t kExperts = 128;
constexpr std::uint32_t kUsed = 8;
constexpr std::size_t kWidth = 2816;  // one router row
constexpr double kRelativeTolerance = 1e-5;
// From 32 rows on the matrix unit scores them, with the factors at half
// precision.
constexpr double kHalfFactorTolerance = 1e-3;
constexpr std::uint32_t kMatrixRows = 32;
constexpr double kNearTieTolerance = 1e-4;

int g_failures = 0;
int g_checks = 0;

#define G4_CHECK(cond, ...)                                    \
  do {                                                         \
    ++g_checks;                                                \
    if (!(cond)) {                                             \
      ++g_failures;                                            \
      std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                       \
      std::fprintf(stderr, "\n");                              \
    }                                                          \
  } while (0)

#define G4_HIP(e)                                                     \
  do {                                                                \
    const hipError_t err_ = (e);                                      \
    if (err_ != hipSuccess) {                                         \
      std::fprintf(stderr, "FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(err_));                          \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

// Fixed-seed generator (splitmix64), identical on every box.
struct Rng {
  std::uint64_t s{0};
  std::uint64_t Next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float Signed() {  // [-1, 1)
    return 2.0F * static_cast<float>(Next() >> 40) * (1.0F / 16777216.0F) -
           1.0F;
  }
};

float* DevAlloc(std::size_t n) {
  float* p = nullptr;
  G4_HIP(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(float)));
  return p;
}

void DevFree(float* p) {
  if (p != nullptr) {
    G4_HIP(hipFree(p));
  }
}

/// The row's kUsed + 1 largest ids in rank order: logit descending, equal
/// logits -> lower id. The last one is the 9th, for the near-tie test.
std::array<std::uint32_t, kUsed + 1> RankTop(const float* row) {
  std::vector<std::uint32_t> ids(kExperts);
  for (std::uint32_t i = 0; i < kExperts; ++i) {
    ids[i] = i;
  }
  std::stable_sort(ids.begin(), ids.end(),
                   [row](std::uint32_t a, std::uint32_t b) {
                     if (row[a] != row[b]) {
                       return row[a] > row[b];
                     }
                     return a < b;
                   });
  std::array<std::uint32_t, kUsed + 1> ranks{};
  for (std::uint32_t r = 0; r < kUsed + 1; ++r) {
    ranks[r] = ids[r];
  }
  return ranks;
}

/// The first kUsed ranks sorted, so two picks compare as sets.
std::array<std::uint32_t, kUsed> PickedSet(
    const std::array<std::uint32_t, kUsed + 1>& ranks) {
  std::array<std::uint32_t, kUsed> picks{};
  for (std::uint32_t r = 0; r < kUsed; ++r) {
    picks[r] = ranks[r];
  }
  std::sort(picks.begin(), picks.end());
  return picks;
}

double TimeMs(hipStream_t stream, const std::function<void()>& launch,
              int iters) {
  for (int i = 0; i < 3; ++i) {
    launch();
  }
  G4_HIP(hipStreamSynchronize(stream));
  hipEvent_t begin = nullptr;
  hipEvent_t end = nullptr;
  G4_HIP(hipEventCreate(&begin));
  G4_HIP(hipEventCreate(&end));
  G4_HIP(hipEventRecord(begin, stream));
  for (int i = 0; i < iters; ++i) {
    launch();
  }
  G4_HIP(hipEventRecord(end, stream));
  G4_HIP(hipEventSynchronize(end));
  float ms = 0.0F;
  G4_HIP(hipEventElapsedTime(&ms, begin, end));
  G4_HIP(hipEventDestroy(begin));
  G4_HIP(hipEventDestroy(end));
  return static_cast<double>(ms) / static_cast<double>(iters);
}

/// Refusals: null pointers, zero extents, a width that is not a multiple of
/// 32, and a width beyond the kernel's int arguments.
void TestRefusals(hipStream_t stream) {
  float* a = DevAlloc(32);
  float* b = DevAlloc(32);
  float* c = DevAlloc(32);
  G4_CHECK(gpu::Gemma4RouterLogitsRows(nullptr, b, 32, 2, 1, c, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "null x accepted");
  G4_CHECK(gpu::Gemma4RouterLogitsRows(a, nullptr, 32, 2, 1, c, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "null gate accepted");
  G4_CHECK(gpu::Gemma4RouterLogitsRows(a, b, 32, 2, 1, nullptr, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "null logits accepted");
  G4_CHECK(gpu::Gemma4RouterLogitsRows(a, b, 0, 2, 1, c, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "zero k accepted");
  G4_CHECK(gpu::Gemma4RouterLogitsRows(a, b, 32, 0, 1, c, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "zero experts accepted");
  G4_CHECK(gpu::Gemma4RouterLogitsRows(a, b, 32, 2, 0, c, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "zero rows accepted");
  G4_CHECK(gpu::Gemma4RouterLogitsRows(a, b, 31, 2, 1, c, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "k = 31 accepted");
  G4_CHECK(gpu::Gemma4RouterLogitsRows(a, b, 65568, 2, 1, c, stream) ==
               gpu::Gemma4Status::kBadArgument,
           "k beyond the int extents accepted");
  DevFree(a);
  DevFree(b);
  DevFree(c);
}

/// One row count: the batched launch against the per-row F32 GEMV.
void TestRows(std::uint32_t rows) {
  const std::size_t x_elems = kWidth * rows;
  const std::size_t gate_elems = kWidth * kExperts;
  const std::size_t logit_elems = static_cast<std::size_t>(rows) * kExperts;

  std::vector<float> x_host(x_elems);
  std::vector<float> gate_host(gate_elems);
  Rng rng{0x9E3779B9ULL + rows};
  for (float& v : x_host) {
    v = rng.Signed();
  }
  for (float& v : gate_host) {
    v = rng.Signed();
  }

  hipStream_t stream = nullptr;
  G4_HIP(hipStreamCreate(&stream));
  float* dx = DevAlloc(x_elems);
  float* dgate = DevAlloc(gate_elems);
  float* dbatched = DevAlloc(logit_elems);
  float* dgemv = DevAlloc(logit_elems);
  G4_HIP(hipMemcpy(dx, x_host.data(), x_elems * sizeof(float),
                   hipMemcpyHostToDevice));
  G4_HIP(hipMemcpy(dgate, gate_host.data(), gate_elems * sizeof(float),
                   hipMemcpyHostToDevice));

  const gpu::Gemma4Status st =
      gpu::Gemma4RouterLogitsRows(dx, dgate, static_cast<std::uint32_t>(kWidth),
                                  kExperts, rows, dbatched, stream);
  G4_CHECK(st == gpu::Gemma4Status::kOk, "T=%u batched launch refused (%d)",
           rows, static_cast<int>(st));
  for (std::uint32_t r = 0; r < rows; ++r) {
    superroc::hip::LaunchGEMV(dgate, superroc::core::GgmlType::kF32,
                              dx + r * kWidth,
                              dgemv + static_cast<std::size_t>(r) * kExperts,
                              kExperts, kWidth, stream);
  }
  G4_HIP(hipStreamSynchronize(stream));

  std::vector<float> batched(logit_elems);
  std::vector<float> gemv(logit_elems);
  G4_HIP(hipMemcpy(batched.data(), dbatched, logit_elems * sizeof(float),
                   hipMemcpyDeviceToHost));
  G4_HIP(hipMemcpy(gemv.data(), dgemv, logit_elems * sizeof(float),
                   hipMemcpyDeviceToHost));

  std::size_t near_ties = 0;
  std::size_t compared = 0;
  double worst_rel = 0.0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    const float* want = gemv.data() + static_cast<std::size_t>(r) * kExperts;
    const float* got = batched.data() + static_cast<std::size_t>(r) * kExperts;
    float magnitude = 0.0F;
    float difference = 0.0F;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      magnitude = std::max(magnitude, std::fabs(want[e]));
      difference = std::max(difference, OrInf(std::fabs(got[e] - want[e])));
    }
    const double rel = magnitude > 0.0F
                           ? static_cast<double>(difference / magnitude)
                           : (difference == 0.0F ? 0.0 : 1e9);
    worst_rel = std::max(worst_rel, OrInf(rel));
    const double tolerance =
        rows >= kMatrixRows ? kHalfFactorTolerance : kRelativeTolerance;
    G4_CHECK(rel <= tolerance,
             "T=%u row %u relative error %.3e > %.0e (abs %.3e, max |logit| "
             "%.3e)",
             rows, r, rel, tolerance, static_cast<double>(difference),
             static_cast<double>(magnitude));

    const auto want_ranks = RankTop(want);
    const auto got_ranks = RankTop(got);
    const double eighth = static_cast<double>(want[want_ranks[kUsed - 1]]);
    const double ninth = static_cast<double>(want[want_ranks[kUsed]]);
    const double scale = std::max(std::fabs(eighth), std::fabs(ninth));
    const double near =
        std::max(kNearTieTolerance * scale, 2.0 * tolerance * magnitude);
    if (std::fabs(eighth - ninth) <= near) {
      ++near_ties;
      continue;
    }
    ++compared;
    G4_CHECK(PickedSet(want_ranks) == PickedSet(got_ranks),
             "T=%u row %u top-8 picks differ (8th %.6e, 9th %.6e)", rows, r,
             eighth, ninth);
  }
  std::printf("ROWS %u near_ties %zu compared %zu max_rel %.3e\n", rows,
              near_ties, compared, worst_rel);

  if (rows == 2048) {
    const double batched_ms = TimeMs(
        stream,
        [&] {
          (void)gpu::Gemma4RouterLogitsRows(dx, dgate,
                                            static_cast<std::uint32_t>(kWidth),
                                            kExperts, rows, dbatched, stream);
        },
        10);
    const double gemv_ms = TimeMs(
        stream,
        [&] {
          for (std::uint32_t r = 0; r < rows; ++r) {
            superroc::hip::LaunchGEMV(
                dgate, superroc::core::GgmlType::kF32, dx + r * kWidth,
                dgemv + static_cast<std::size_t>(r) * kExperts, kExperts,
                kWidth, stream);
          }
        },
        10);
    std::printf(
        "TIME rows %u batched_ms %.3f per_row_gemv_ms %.3f "
        "speedup %.2f\n",
        rows, batched_ms, gemv_ms, gemv_ms / batched_ms);
  }

  DevFree(dx);
  DevFree(dgate);
  DevFree(dbatched);
  DevFree(dgemv);
  G4_HIP(hipStreamDestroy(stream));
}

/// The verify pass's grouped router GEMV: the bytes of Gemma4RouterVerifyRows
/// (one launch for n input rows) against n separate LaunchGEMV calls, for
/// n = 1, 2, 3, 4, 5, 8, 16.
void TestVerifyRowsBytes(hipStream_t stream) {
  const std::size_t w_elems = kWidth * kExperts;
  const std::size_t x_elems = kWidth * 16;
  const std::size_t y_elems = kExperts * 16;

  std::vector<float> w_host(w_elems);
  std::vector<float> x_host(x_elems);
  Rng rng{0x5EED5EEDULL};
  for (float& v : w_host) {
    v = rng.Signed();
  }
  for (float& v : x_host) {
    v = rng.Signed();
  }

  float* dw = DevAlloc(w_elems);
  float* dx = DevAlloc(x_elems);
  float* dy_grouped = DevAlloc(y_elems);
  float* dy_gemv = DevAlloc(y_elems);
  G4_HIP(hipMemcpy(dw, w_host.data(), w_elems * sizeof(float),
                   hipMemcpyHostToDevice));
  G4_HIP(hipMemcpy(dx, x_host.data(), x_elems * sizeof(float),
                   hipMemcpyHostToDevice));

  for (const std::uint32_t rows : {1U, 2U, 3U, 4U, 5U, 8U, 16U}) {
    const std::size_t y_bytes =
        static_cast<std::size_t>(rows) * kExperts * sizeof(float);
    const gpu::Gemma4Status st =
        gpu::Gemma4RouterVerifyRows(dw, dx, static_cast<std::uint32_t>(kWidth),
                                    kExperts, rows, dy_grouped, stream);
    G4_CHECK(st == gpu::Gemma4Status::kOk,
             "n=%u grouped router launch refused (%d)", rows,
             static_cast<int>(st));
    for (std::uint32_t r = 0; r < rows; ++r) {
      superroc::hip::LaunchGEMV(
          dw, superroc::core::GgmlType::kF32, dx + r * kWidth,
          dy_gemv + static_cast<std::size_t>(r) * kExperts, kExperts, kWidth,
          stream);
    }
    G4_HIP(hipStreamSynchronize(stream));
    std::vector<float> grouped(static_cast<std::size_t>(rows) * kExperts);
    std::vector<float> gemv(static_cast<std::size_t>(rows) * kExperts);
    G4_HIP(
        hipMemcpy(grouped.data(), dy_grouped, y_bytes, hipMemcpyDeviceToHost));
    G4_HIP(hipMemcpy(gemv.data(), dy_gemv, y_bytes, hipMemcpyDeviceToHost));
    const int equal = std::memcmp(grouped.data(), gemv.data(), y_bytes);
    G4_CHECK(equal == 0, "n=%u grouped router bytes differ from LaunchGEMV",
             rows);
    std::printf("VERIFYROWS n=%u %s\n", rows, equal == 0 ? "PASS" : "FAIL");
  }

  DevFree(dw);
  DevFree(dx);
  DevFree(dy_grouped);
  DevFree(dy_gemv);
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  hipStream_t stream = nullptr;
  G4_HIP(hipStreamCreate(&stream));
  TestRefusals(stream);
  TestVerifyRowsBytes(stream);
  G4_HIP(hipStreamDestroy(stream));
  for (const std::uint32_t rows : {1U, 7U, 64U, 2048U}) {
    TestRows(rows);
  }
  std::printf("RESULT %s checks=%d failures=%d\n",
              g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
