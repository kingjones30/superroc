// The norm that holds its row in registers against the one that reads it
// twice: the same bits for every width and row count, plain, in place and with
// the 16-bit copy, and nothing written past the last row. Batches of more than
// 64 rows take the kernel that reads twice; that is the reference. No model
// file.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/models/qwen/hip/ops/norm_residual.hpp"

namespace {

int failures = 0;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

#define CHECK_HIP(call)                                           \
  do {                                                            \
    if (const hipError_t e = (call); e != hipSuccess) {           \
      std::printf("FAIL: %s: %s\n", #call, hipGetErrorString(e)); \
      return 1;                                                   \
    }                                                             \
  } while (0)

int Run() {
  constexpr std::size_t kRows = 65, kWide = 6656, kGuard = 1024;
  constexpr float kEps = 1e-6F;
  std::vector<float> x(kRows * kWide), w(kWide);
  std::uint32_t seed = 271828;
  const auto next = [&] {
    seed = seed * 1664525U + 1013904223U;
    return static_cast<float>(static_cast<int>(seed >> 8) - (1 << 23));
  };
  for (auto& v : x)
    v = next() / 700000.F;
  for (auto& v : w)
    v = 1.F + next() / 30000000.F;
  float *dx = nullptr, *dw = nullptr, *dy = nullptr;
  std::uint16_t* dh = nullptr;
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  CHECK_HIP(hipMalloc(&dx, x.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dw, w.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dy, (x.size() + kGuard) * sizeof(float)));
  CHECK_HIP(hipMalloc(&dh, (x.size() + kGuard) * sizeof(std::uint16_t)));
  CHECK_HIP(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  CHECK_HIP(
      hipMemcpy(dw, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice));
  std::vector<float> want(x.size() + kGuard), got(want.size());
  std::vector<std::uint16_t> want_half(want.size()), got_half(want.size());
  const auto same = [&](std::size_t values, const char* what, std::size_t dim,
                        std::size_t rows) {
    std::size_t off = 0, past = 0, unset = 0;
    for (std::size_t i = 0; i < values; ++i) {
      off += std::memcmp(&want[i], &got[i], sizeof(float)) != 0;
      unset += got[i] == 0.F;
    }
    const auto* bytes = reinterpret_cast<const unsigned char*>(got.data());
    for (std::size_t i = values * sizeof(float); i < got.size() * sizeof(float);
         ++i)
      past += bytes[i] != 0x5A;
    if (off + past + unset != 0)
      std::printf(
          "%s, %zu wide, %zu rows: %zu differ, %zu zero, %zu bytes "
          "past the end\n",
          what, dim, rows, off, unset, past);
    Expect(off + past + unset == 0, what);
  };
  for (const std::size_t dim : {1024, 1536, 2048, 2304, 2560, 2688, 2816, 3072,
                                4096, 5120, 5376, 6144, 6656}) {
    for (const float* weight :
         {static_cast<const float*>(dw), static_cast<const float*>(nullptr)}) {
      superroc::hip::LaunchBatchedRMSNorm(dx, weight, dy, dh, kRows, dim, kEps,
                                          s);
      CHECK_HIP(hipStreamSynchronize(s));
      CHECK_HIP(hipMemcpy(want.data(), dy, want.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
      CHECK_HIP(hipMemcpy(want_half.data(), dh,
                          want_half.size() * sizeof(std::uint16_t),
                          hipMemcpyDeviceToHost));
      for (const std::size_t rows : {1, 2, 16, 64}) {
        CHECK_HIP(hipMemsetAsync(dy, 0x5A, got.size() * sizeof(float), s));
        CHECK_HIP(hipMemsetAsync(dh, 0x5A,
                                 got_half.size() * sizeof(std::uint16_t), s));
        superroc::hip::LaunchBatchedRMSNorm(dx, weight, dy, dh, rows, dim, kEps,
                                            s);
        CHECK_HIP(hipStreamSynchronize(s));
        CHECK_HIP(hipMemcpy(got.data(), dy, got.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_half.data(), dh,
                            got_half.size() * sizeof(std::uint16_t),
                            hipMemcpyDeviceToHost));
        same(rows * dim, "rows", dim, rows);
        Expect(std::equal(got_half.begin(), got_half.begin() + rows * dim,
                          want_half.begin()),
               "the 16-bit copy");
        Expect(got_half[rows * dim] == 0x5A5A, "past the 16-bit copy");
        // Only the 16-bit copy: the first output stays as it is.
        superroc::hip::LaunchBatchedRMSNorm(dy, weight, nullptr, dh, rows, dim,
                                            kEps, s);
        CHECK_HIP(hipStreamSynchronize(s));
        CHECK_HIP(hipMemcpy(got.data(), dy, got.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
        same(rows * dim, "rows kept", dim, rows);
      }
      // One row, in place.
      CHECK_HIP(hipMemsetAsync(dy, 0x5A, got.size() * sizeof(float), s));
      CHECK_HIP(hipMemcpyAsync(dy, dx, dim * sizeof(float),
                               hipMemcpyDeviceToDevice, s));
      superroc::hip::LaunchRMSNorm(dy, weight, dy, dim, kEps, s);
      CHECK_HIP(hipStreamSynchronize(s));
      CHECK_HIP(hipMemcpy(got.data(), dy, got.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
      same(dim, "one row in place", dim, 1);
    }
  }
  // 64 rows against the 65 that take the other kernel; lowest of nine, in turn.
  double best[2] = {1e9, 1e9};
  for (int round = 0; round < 18; ++round) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 50; ++i)
      superroc::hip::LaunchBatchedRMSNorm(
          dx, dw, dy, nullptr, round % 2 == 0 ? 64 : 65, kWide, kEps, s);
    CHECK_HIP(hipStreamSynchronize(s));
    best[round % 2] =
        std::min(best[round % 2], std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() - start)
                                          .count() /
                                      50);
  }
  std::printf("%zu wide: held %.2f us for 64 rows, read twice %.2f us for 65\n",
              kWide, best[0], best[1]);
  Expect(best[0] < 0.8 * best[1], "holding the row saves a fifth of the time");
  CHECK_HIP(hipFree(dx));
  CHECK_HIP(hipFree(dw));
  CHECK_HIP(hipFree(dy));
  CHECK_HIP(hipFree(dh));
  CHECK_HIP(hipStreamDestroy(s));
  return 0;
}

}  // namespace

int main() {
  if (Run() != 0)
    return 1;
  std::printf("row_norm_test: %s\n", failures == 0 ? "passed" : "FAILED");
  return failures == 0 ? 0 : 1;
}
