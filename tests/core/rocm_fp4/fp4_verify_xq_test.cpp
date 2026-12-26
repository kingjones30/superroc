// Super Roc QVO: superroc_fp4_gemv_verify_m_xq reuses the Q8 copy of x that the
// stream's slot set holds. It must be bit-identical to
// superroc_fp4_gemv_verify_m for the same x, m and k, and refuse
// (SUPERROC_FP4_ERR_ARG) when the copy is of a different x, m or k. Runs on a
// live ROCm device (label gpu).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/step_set.hpp"

namespace {
int failures = 0;
void Expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok)
    ++failures;
}
#define CHECK_HIP(x)                                           \
  do {                                                         \
    const hipError_t e_ = (x);                                 \
    if (e_ != hipSuccess) {                                    \
      std::printf("FAIL %s: %s\n", #x, hipGetErrorString(e_)); \
      return 1;                                                \
    }                                                          \
  } while (0)
}  // namespace

// Compare every output bit to the two separate projections. Padded guards
// also check that a row or token never lands in the other destination.
static int Dense31Test() {
  constexpr int k = 2560, a = 10240, b = 6144, guard = 32;
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  const auto rb = superroc_fp4_row_bytes(type, k);
  if (rb != 1360)
    return 1;
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  std::vector<std::uint8_t> w((a + b) * rb + 64);
  std::vector<std::int8_t> q(8 * k + 64);
  std::vector<float> d(8 * k / 32 + 16);
  std::uint32_t seed = 314159;
  auto next = [&] {
    seed = seed * 1664525U + 1013904223U;
    return seed >> 16;
  };
  for (std::size_t j = 0; j < w.size(); ++j)
    w[j] = j % 17 == 16 ? 10 + next() % 94 : next() & 255;
  for (auto& v : q)
    v = static_cast<int>(next() % 255) - 127;
  for (auto& v : d)
    v = (1 + next() % 255) / 8192.f;
  std::uint8_t* dw = nullptr;
  std::int8_t* dq = nullptr;
  float *dd = nullptr, *ref = nullptr, *got = nullptr;
  const int capacity = (a + b) * 8 + 3 * guard;
  const auto bytes = capacity * sizeof(float);
  CHECK_HIP(hipMalloc(&dw, w.size()));
  CHECK_HIP(hipMalloc(&dq, q.size()));
  CHECK_HIP(hipMalloc(&dd, d.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&ref, bytes));
  CHECK_HIP(hipMalloc(&got, bytes));
  CHECK_HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq, q.data(), q.size(), hipMemcpyHostToDevice));
  CHECK_HIP(
      hipMemcpy(dd, d.data(), d.size() * sizeof(float), hipMemcpyHostToDevice));
  auto* gate = dw + a * rb;
  for (int m : {0, 9})
    if (superroc_fp4_dense31(dw, gate, dq, dd, got, got + a, m, s) !=
        SUPERROC_FP4_ERR_ARG)
      return 1;
  std::vector<float> x(capacity), y(capacity);
  for (int m = 1; m <= 8; ++m) {
    const int z = 2 * guard + a * m;
    CHECK_HIP(hipMemsetAsync(ref, 0xa5, bytes, s));
    CHECK_HIP(hipMemsetAsync(got, 0xa5, bytes, s));
    if (superroc_fp4_gemv_q8_m(type, dw, dq, dd, ref + guard, k, a, m, s) !=
            SUPERROC_FP4_OK ||
        superroc_fp4_gemv_q8_m(type, gate, dq, dd, ref + z, k, b, m, s) !=
            SUPERROC_FP4_OK ||
        superroc_fp4_dense31(dw, gate, dq, dd, got + guard, got + z, m, s) !=
            SUPERROC_FP4_OK)
      return 1;
    CHECK_HIP(hipStreamSynchronize(s));
    CHECK_HIP(hipMemcpy(x.data(), ref, bytes, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(y.data(), got, bytes, hipMemcpyDeviceToHost));
    if (std::memcmp(x.data(), y.data(), bytes)) {
      for (int i = 0; i < capacity; ++i) {
        if (!std::memcmp(&x[i], &y[i], sizeof(float)))
          continue;
        std::printf("DENSE31 FAIL m=%d index=%d ref=%a got=%a\n", m, i, x[i],
                    y[i]);
        return 1;
      }
    }
    std::printf("DENSE31 exact m=%d floats=%d guards=ok\n", m, (a + b) * m);
  }
  CHECK_HIP(hipFree(dw));
  CHECK_HIP(hipFree(dq));
  CHECK_HIP(hipFree(dd));
  CHECK_HIP(hipFree(ref));
  CHECK_HIP(hipFree(got));
  CHECK_HIP(hipStreamDestroy(s));
  return 0;
}

// Nine to sixteen check rows on the matrix shapes of a 6,656-wide dense model:
// the same bits as passes of at most eight rows, and little more time: both
// wait for the weights (1.5 times eight rows with a dot product per block and
// check row, 1.06 on the matrix unit).
int CheckShapesTest() {
  constexpr int type = SUPERROC_FP4_Q4_0_ROCMFP4_FAST, max_rows = 16;
  constexpr int max_k = 19968, max_n = 202048;
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  const std::size_t bytes = superroc_fp4_row_bytes(type, 6656) * max_n;
  std::vector<std::uint8_t> w(bytes);
  std::vector<std::int8_t> q(static_cast<std::size_t>(max_rows) * max_k);
  std::vector<float> d(q.size() / 32);
  std::uint32_t seed = 271828;
  const auto next = [&] {
    seed = seed * 1664525U + 1013904223U;
    return seed >> 16;
  };
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = i % 17 == 16 ? 0x20U + next() % 64 : next() & 255U;
  for (auto& v : q)
    v = static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127);
  for (auto& v : d)
    v = static_cast<float>(1 + next() % 255) / 8192.0F;
  std::uint8_t* dw = nullptr;
  std::int8_t* dq = nullptr;
  float *dd = nullptr, *few = nullptr, *all = nullptr;
  const std::size_t outputs = static_cast<std::size_t>(max_rows) * max_n;
  CHECK_HIP(hipMalloc(&dw, bytes));
  CHECK_HIP(hipMalloc(&dq, q.size()));
  CHECK_HIP(hipMalloc(&dd, d.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&few, outputs * sizeof(float)));
  CHECK_HIP(hipMalloc(&all, outputs * sizeof(float)));
  CHECK_HIP(hipMemcpy(dw, w.data(), bytes, hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq, q.data(), q.size(), hipMemcpyHostToDevice));
  CHECK_HIP(
      hipMemcpy(dd, d.data(), d.size() * sizeof(float), hipMemcpyHostToDevice));
  struct Shape {
    int k, n;
  };
  std::vector<float> want(outputs), got(outputs);
  for (const Shape shape :
       {Shape{6656, 19968}, Shape{19968, 6656}, Shape{6656, 4096},
        Shape{4096, 6656}, Shape{6656, max_n}}) {
    const auto [k, n] = shape;
    for (int t = 0; t < max_rows; t += 8) {
      if (superroc_fp4_gemv_q8_m(type, dw, dq + static_cast<std::size_t>(t) * k,
                                 dd + static_cast<std::size_t>(t) * (k / 32),
                                 few + static_cast<std::size_t>(t) * n, k, n, 8,
                                 s) != SUPERROC_FP4_OK)
        return 1;
    }
    CHECK_HIP(hipStreamSynchronize(s));
    CHECK_HIP(hipMemcpy(want.data(), few, outputs * sizeof(float),
                        hipMemcpyDeviceToHost));
    for (const int m : {9, 12, 15, 16}) {
      const std::size_t used = static_cast<std::size_t>(m) * n;
      CHECK_HIP(hipMemsetAsync(all, 0, used * sizeof(float), s));
      if (superroc_fp4_gemv_verify_m_q(type, dw, dq, dd, all, k, n, m, s) !=
          SUPERROC_FP4_OK)
        return 1;
      CHECK_HIP(hipStreamSynchronize(s));
      CHECK_HIP(hipMemcpy(got.data(), all, used * sizeof(float),
                          hipMemcpyDeviceToHost));
      std::size_t bad = 0, off = 0;
      for (std::size_t i = 0; i < used; ++i) {
        bad += !std::isfinite(want[i]);
        off += std::memcmp(&want[i], &got[i], sizeof(float)) != 0;
      }
      char what[96];
      std::snprintf(what, sizeof what, "%d check rows, %d x %d, %zu differ", m,
                    n, k, off);
      Expect(bad == 0 && off == 0, what);
    }
  }
  // Lowest of nine, in turn, so that both see the same machine.
  const int k = 6656, n = 19968;
  double best[2] = {1e9, 1e9};
  for (int round = 0; round < 18; ++round) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) {
      const std::uint8_t* at = dw + i * superroc_fp4_row_bytes(type, k) * n;
      if ((round % 2 == 0
               ? superroc_fp4_gemv_q8_m(type, at, dq, dd, all, k, n, 8, s)
               : superroc_fp4_gemv_verify_m_q(type, at, dq, dd, all, k, n, 16,
                                              s)) != SUPERROC_FP4_OK)
        return 1;
    }
    CHECK_HIP(hipStreamSynchronize(s));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count() /
                      10;
    best[round % 2] = std::min(best[round % 2], ms);
  }
  std::printf("%d x %d: 8 rows %.3f ms, 16 rows %.3f ms\n", n, k, best[0],
              best[1]);
  Expect(best[1] < 1.3 * best[0], "16 check rows cost less than 1.3 times 8");
  CHECK_HIP(hipFree(dw));
  CHECK_HIP(hipFree(dq));
  CHECK_HIP(hipFree(dd));
  CHECK_HIP(hipFree(few));
  CHECK_HIP(hipFree(all));
  CHECK_HIP(hipStreamDestroy(s));
  return 0;
}

// Rows of several requests read the weights together, up to 32 at a time. Every
// row must equal the launch that serves it alone, bit for bit, on an even and
// an odd number of weight rows, and nothing past the last row may be written.
// The widths leave 0, 3, 16 and 33 blocks after the last full 64.
int WideRowsTest(int k) {
  constexpr int max_rows = 32;
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  if (superroc_fp4_slot_stream_attach(s) < 0 ||
      superroc_fp4_slots_warm_q8(k, s) != SUPERROC_FP4_OK) {
    std::printf("FAIL wide rows: no scratch\n");
    return 1;
  }
  std::vector<float> hx(static_cast<std::size_t>(max_rows) * k);
  for (std::size_t i = 0; i < hx.size(); ++i)
    hx[i] =
        static_cast<float>(static_cast<int>((i * 2654435761U) >> 20) - 2048) /
        1024.0F;
  float* dx = nullptr;
  CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(float)));
  CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  for (const int qtype :
       {SUPERROC_FP4_Q4_0_ROCMFP4, SUPERROC_FP4_Q4_0_ROCMFP4_FAST}) {
    const std::size_t rb = superroc_fp4_row_bytes(qtype, k);
    const std::size_t block = qtype == SUPERROC_FP4_Q4_0_ROCMFP4 ? 18 : 17;
    for (const int n : {48, 97}) {
      std::vector<std::uint8_t> w(static_cast<std::size_t>(n) * rb);
      // Codes take any value; a scale byte stays in the format's finite range.
      // One in eight is an edge of it: zero, below the lowest exponent, the
      // largest, and the two kinds that stand for no value.
      constexpr std::uint8_t kEdges[] = {0x00, 0x01, 0x07, 0x08,
                                         0x7E, 0x7F, 0x80, 0xFF};
      for (std::size_t i = 0; i < w.size(); ++i) {
        const auto byte = static_cast<std::uint8_t>((i * 40503U + 7U) >> 5);
        w[i] = i % block < 16
                   ? byte
                   : static_cast<std::uint8_t>(0x20U + (byte & 0x3FU));
        if (i % block >= 16 && i / block % 8 == 5) {
          w[i] = kEdges[(i / block / 8 + i % block) % 8];
        }
      }
      void* dw = nullptr;
      float *one = nullptr, *all = nullptr;
      const std::size_t outputs = static_cast<std::size_t>(max_rows) * n;
      CHECK_HIP(hipMalloc(&dw, w.size()));
      CHECK_HIP(hipMalloc(&one, outputs * sizeof(float)));
      CHECK_HIP(hipMalloc(&all, (outputs + 64) * sizeof(float)));
      CHECK_HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
      // The two-row launch is the reference: it is what a lone request uses.
      for (int row = 0; row < max_rows; row += 2) {
        Expect(
            superroc_fp4_gemv_verify_m(qtype, dw, dx + row * k, one + row * n,
                                       k, n, 2, s) == SUPERROC_FP4_OK,
            "two-row launch");
      }
      std::vector<float> want(outputs), got(outputs + 64);
      CHECK_HIP(hipStreamSynchronize(s));
      CHECK_HIP(hipMemcpy(want.data(), one, outputs * sizeof(float),
                          hipMemcpyDeviceToHost));
      std::size_t usable = 0;
      for (const float v : want)
        usable += std::isfinite(v) && v != 0.0F;
      Expect(usable * 10 >= outputs * 9, "reference rows are finite numbers");
      for (int m = 3; m <= max_rows; ++m) {
        CHECK_HIP(hipMemsetAsync(all, 0x5A, (outputs + 64) * sizeof(float), s));
        Expect(superroc_fp4_gemv_verify_m(qtype, dw, dx, all, k, n, m, s) ==
                   SUPERROC_FP4_OK,
               "shared launch");
        CHECK_HIP(hipStreamSynchronize(s));
        CHECK_HIP(hipMemcpy(got.data(), all, got.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
        const std::size_t used = static_cast<std::size_t>(m) * n;
        const bool same =
            std::memcmp(got.data(), want.data(), used * sizeof(float)) == 0;
        std::size_t touched = 0;
        for (std::size_t i = used * sizeof(float);
             i < got.size() * sizeof(float); ++i)
          touched +=
              reinterpret_cast<const unsigned char*>(got.data())[i] != 0x5A;
        if (!same || touched != 0)
          std::printf("type %d n %d rows %d: same %d, bytes past the end %zu\n",
                      qtype, n, m, same, touched);
        Expect(same, "a row equals its own launch");
        Expect(touched == 0, "nothing past the last row is written");
      }
      CHECK_HIP(hipFree(dw));
      CHECK_HIP(hipFree(one));
      CHECK_HIP(hipFree(all));
    }
  }
  CHECK_HIP(hipFree(dx));
  CHECK_HIP(hipStreamDestroy(s));
  std::printf("wide rows: %s\n", failures == 0 ? "exact" : "FAILED");
  return failures == 0 ? 0 : 1;
}

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  if (std::getenv("SUPERROC_TEST_DENSE31"))
    return Dense31Test();
  for (const int k : {2048, 96, 2560, 1056}) {
    if (WideRowsTest(k) != 0)
      return 1;
  }
  if (CheckShapesTest() != 0)
    return 1;
  const char* probe = std::getenv("SUPERROC_TEST_VERIFY80");
  const int k = probe ? 2560 : 2048, n1 = 512, n2 = probe ? 10242 : 96;
  const int m = probe ? std::atoi(probe) : 4;
  if (m < 2 || m > 5)
    return 2;
  const int qtype = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  const std::size_t rb = superroc_fp4_row_bytes(qtype, k);
  if (rb == 0) {
    std::printf("FAIL row_bytes\n");
    return 1;
  }
  std::vector<std::uint8_t> w1(static_cast<std::size_t>(n1) * rb),
      w2(static_cast<std::size_t>(n2) * rb);
  for (std::size_t i = 0; i < w1.size(); ++i)
    w1[i] = static_cast<std::uint8_t>((i * 2654435761u) >> 13);
  for (std::size_t i = 0; i < w2.size(); ++i)
    w2[i] = static_cast<std::uint8_t>((i * 40503u + 7u) >> 5);
  std::vector<float> hx(static_cast<std::size_t>(m) * k),
      hx2(static_cast<std::size_t>(m) * k);
  std::srand(12345);
  for (auto& v : hx)
    v = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX) * 4.0f -
        2.0f;
  for (auto& v : hx2)
    v = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX) * 4.0f -
        2.0f;

  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  if (superroc_fp4_slot_stream_attach(s) < 0) {
    std::printf("FAIL slot_stream_attach\n");
    return 1;
  }
  if (superroc_fp4_verify_m_reserve(8 * k) != SUPERROC_FP4_OK) {
    std::printf("FAIL verify_m_reserve\n");
    return 1;
  }
  void *dw1 = nullptr, *dw2 = nullptr;
  float *dx = nullptr, *dx2 = nullptr, *dy_ref = nullptr, *dy_xq = nullptr,
        *dy1 = nullptr;
  CHECK_HIP(hipMalloc(&dw1, w1.size()));
  CHECK_HIP(hipMalloc(&dw2, w2.size()));
  CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dx2, hx2.size() * sizeof(float)));
  CHECK_HIP(
      hipMalloc(&dy_ref, static_cast<std::size_t>(m) * n2 * sizeof(float)));
  CHECK_HIP(
      hipMalloc(&dy_xq, static_cast<std::size_t>(m) * n2 * sizeof(float)));
  CHECK_HIP(hipMalloc(&dy1, static_cast<std::size_t>(m) * n1 * sizeof(float)));
  CHECK_HIP(hipMemcpy(dw1, w1.data(), w1.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dw2, w2.data(), w2.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dx2, hx2.data(), hx2.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  // Reference: the second member quantises x itself.
  Expect(superroc_fp4_gemv_verify_m(qtype, dw2, dx, dy_ref, k, n2, m, s) ==
             SUPERROC_FP4_OK,
         "verify_m W2 (reference)");
  // Group: the first member quantises x, the second reuses it.
  Expect(superroc_fp4_gemv_verify_m(qtype, dw1, dx, dy1, k, n1, m, s) ==
             SUPERROC_FP4_OK,
         "verify_m W1 (group first member)");
  Expect(superroc_fp4_gemv_verify_m_xq(qtype, dw2, dx, dy_xq, k, n2, m, s) ==
             SUPERROC_FP4_OK,
         "verify_m_xq W2 (reuse)");
  CHECK_HIP(hipStreamSynchronize(s));
  std::vector<float> ref(static_cast<std::size_t>(m) * n2),
      xq(static_cast<std::size_t>(m) * n2);
  CHECK_HIP(hipMemcpy(ref.data(), dy_ref, ref.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  CHECK_HIP(hipMemcpy(xq.data(), dy_xq, xq.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Expect(std::memcmp(ref.data(), xq.data(), ref.size() * sizeof(float)) == 0,
         "reuse is bit-identical to quantising again");
  if (probe) {
    auto* file = std::fopen("verify80.bin", "wx");
    if (!file ||
        std::fwrite(ref.data(), sizeof(float), ref.size(), file) !=
            ref.size() ||
        std::fclose(file))
      return 1;
  }
  // Refusals: a different x, m or k than the held copy.
  Expect(superroc_fp4_gemv_verify_m_xq(qtype, dw2, dx2, dy_xq, k, n2, m, s) ==
             SUPERROC_FP4_ERR_ARG,
         "refuses another x");
  Expect(
      superroc_fp4_gemv_verify_m_xq(qtype, dw2, dx, dy_xq, k, n2,
                                    m == 3 ? 2 : 3, s) == SUPERROC_FP4_ERR_ARG,
      "refuses another m");
  Expect(superroc_fp4_gemv_verify_m_xq(qtype, dw2, dx, dy_xq, 1024, n2, m, s) ==
             SUPERROC_FP4_ERR_ARG,
         "refuses another k");
  // After quantising x2, x is no longer held.
  Expect(superroc_fp4_gemv_verify_m(qtype, dw1, dx2, dy1, k, n1, m, s) ==
             SUPERROC_FP4_OK,
         "verify_m W1 on x2");
  Expect(superroc_fp4_gemv_verify_m_xq(qtype, dw2, dx, dy_xq, k, n2, m, s) ==
             SUPERROC_FP4_ERR_ARG,
         "refuses the old x after a new quantisation");
  CHECK_HIP(hipStreamSynchronize(s));
  (void)hipFree(dw1);
  (void)hipFree(dw2);
  (void)hipFree(dx);
  (void)hipFree(dx2);
  (void)hipFree(dy_ref);
  (void)hipFree(dy_xq);
  (void)hipFree(dy1);
  (void)hipStreamDestroy(s);
  std::printf("fp4_verify_xq_test: %s\n", failures == 0 ? "passed" : "FAILED");
  return failures == 0 ? 0 : 1;
}
