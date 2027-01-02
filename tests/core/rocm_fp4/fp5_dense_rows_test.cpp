// Fp5DenseRows against the same products on the host.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/or_inf.hpp"

#define HIP_OK(call)                              \
  do {                                            \
    const hipError_t e_hip_ok_ = (call);          \
    if (e_hip_ok_ != hipSuccess) {                \
      std::printf("HIP FATAL %d: %s\n", __LINE__, \
                  hipGetErrorString(e_hip_ok_));  \
      std::fflush(stdout);                        \
      std::exit(1);                               \
    }                                             \
  } while (0)

static std::uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static std::uint64_t Next() {
  g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return g_rng >> 11;
}

struct Dev {
  void* p = nullptr;
  explicit Dev(std::size_t n) { HIP_OK(hipMalloc(&p, n ? n : 1)); }
  ~Dev() {
    if (p)
      HIP_OK(hipFree(p));
  }
};

static void FillFp5(std::vector<std::uint8_t>& w) {
  for (std::size_t i = 0; i < w.size();) {
    // Caller sizes w as blocks of 21 bytes.
    std::uint8_t* blk = &w[i];
    for (int j = 0; j < 16; ++j)
      blk[j] = (std::uint8_t)Next();
    std::uint32_t hi = (std::uint32_t)Next() ^ ((std::uint32_t)Next() << 16);
    std::memcpy(blk + 16, &hi, 4);
    blk[20] = (std::uint8_t)(60 + Next() % 31);
    i += 21;
  }
}

static void FillFp4Fast(std::vector<std::uint8_t>& w) {
  for (std::size_t i = 0; i < w.size();) {
    std::uint8_t* blk = &w[i];
    for (int j = 0; j < 16; ++j)
      blk[j] = (std::uint8_t)Next();
    blk[16] = (std::uint8_t)(60 + Next() % 31);
    i += 17;
  }
}

static void FillXqXd(std::vector<std::int8_t>& xq, std::vector<float>& xd) {
  for (auto& v : xq)
    v = (std::int8_t)((int)(Next() % 255) - 127);
  for (auto& v : xd)
    v = 0.001F + (float)(Next() % 19001) / 1e6F;
}

static int CheckGuards(const std::vector<float>& y, std::size_t n) {
  const std::uint32_t want = 0xA5A5A5A5U;
  for (std::size_t i = 0; i < 64; ++i) {
    std::uint32_t u = 0;
    std::memcpy(&u, &y[i], 4);
    if (u != want)
      return 0;
    std::memcpy(&u, &y[64 + n + i], 4);
    if (u != want)
      return 0;
  }
  return 1;
}

static int CheckOne(int n, int k, int m) {
  const int nblk = k / 32;
  const std::size_t row_bytes = (std::size_t)nblk * 21;
  std::vector<std::uint8_t> w((std::size_t)n * row_bytes);
  FillFp5(w);
  std::vector<std::int8_t> xq((std::size_t)m * (std::size_t)k);
  std::vector<float> xd((std::size_t)m * (std::size_t)nblk);
  FillXqXd(xq, xd);
  const std::size_t yn = (std::size_t)m * (std::size_t)n;
  std::vector<float> ref(yn, 0);
  std::vector<double> sums(yn, 0);
  for (int t = 0; t < m; ++t) {
    for (int r = 0; r < n; ++r) {
      double acc = 0;
      double sab = 0;
      const std::uint8_t* row = &w[(std::size_t)r * row_bytes];
      for (int b = 0; b < nblk; ++b) {
        const std::uint8_t* blk = row + (std::size_t)b * 21;
        const float ws = superroc::core::Fp5ScaleOf(blk[20]);
        double s = 0;
        for (int i = 0; i < 32; ++i) {
          const int code = superroc::core::Fp5CodeAt(blk, i);
          const int xv = (int)xq[(std::size_t)t * (std::size_t)k +
                                 (std::size_t)b * 32 + (std::size_t)i];
          s += (double)code * (double)xv;
        }
        const double term =
            (double)xd[(std::size_t)t * (std::size_t)nblk + (std::size_t)b] *
            (double)ws * s;
        acc += term;
        sab += std::fabs(term);
      }
      ref[(std::size_t)t * (std::size_t)n + (std::size_t)r] = (float)acc;
      sums[(std::size_t)t * (std::size_t)n + (std::size_t)r] = sab;
    }
  }
  for (std::size_t i = 0; i < yn; ++i) {
    if (!std::isfinite(ref[i]) || ref[i] == 0.0F) {
      std::printf("FP5ROWS n=%d k=%d m=%d FAIL ref bad\n", n, k, m);
      return 1;
    }
  }
  Dev dw(w.size()), dxq(xq.size()), dxd(xd.size() * 4), dy((yn + 128) * 4);
  HIP_OK(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dxq.p, xq.data(), xq.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dxd.p, xd.data(), xd.size() * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMemset(dy.p, 0xA5, (yn + 128) * 4));
  float* ymid = (float*)dy.p + 64;
  const bool launched =
      superroc::core::Fp5DenseRows(dw.p, (const std::int8_t*)dxq.p,
                                   (const float*)dxd.p, ymid, k, n, m, nullptr);
  if (!launched) {
    std::printf("FP5ROWS n=%d k=%d m=%d FAIL declined\n", n, k, m);
    return 1;
  }
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> got(yn + 128, 0);
  HIP_OK(hipMemcpy(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost));
  if (!CheckGuards(got, yn)) {
    std::printf("FP5ROWS n=%d k=%d m=%d FAIL guard\n", n, k, m);
    return 1;
  }
  double worst = 0;
  for (std::size_t i = 0; i < yn; ++i) {
    const double g = (double)got[64 + i];
    const double r = (double)ref[i];
    if (!std::isfinite(g)) {
      std::printf("FP5ROWS n=%d k=%d m=%d FAIL nonfinite\n", n, k, m);
      return 1;
    }
    const double tol = 1e-5 * sums[i] + 1e-6;
    const double d = superroc::test::OrInf(std::fabs(g - r));
    worst = std::max(worst, superroc::test::OrInf(d));
    if (d > tol) {
      std::printf("FP5ROWS n=%d k=%d m=%d FAIL diff %.6g\n", n, k, m, d);
      return 1;
    }
  }
  std::printf("FP5ROWS n=%d k=%d m=%d PASS worst %.3g\n", n, k, m, worst);
  return 0;
}

// One call of m rows against calls of at most 8 rows: same bytes.
// Rows of y past m stay at the guard pattern.
static int CheckWide(int n, int k, int m) {
  const int nblk = k / 32;
  const std::size_t row_bytes = (std::size_t)nblk * 21;
  std::vector<std::uint8_t> w((std::size_t)n * row_bytes);
  FillFp5(w);
  std::vector<std::int8_t> xq((std::size_t)m * (std::size_t)k);
  std::vector<float> xd((std::size_t)m * (std::size_t)nblk);
  FillXqXd(xq, xd);
  const int tail = 4;
  const std::size_t yn = (std::size_t)(m + tail) * (std::size_t)n;
  const std::size_t refn = (std::size_t)m * (std::size_t)n;
  Dev dw(w.size()), dxq(xq.size()), dxd(xd.size() * 4), dwide(yn * 4),
      dref(refn * 4);
  HIP_OK(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dxq.p, xq.data(), xq.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dxd.p, xd.data(), xd.size() * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMemset(dwide.p, 0xA5, yn * 4));
  HIP_OK(hipMemset(dref.p, 0xA5, refn * 4));
  if (!superroc::core::Fp5DenseRowsMatrix(dw.p, (const std::int8_t*)dxq.p,
                                          (const float*)dxd.p, (float*)dwide.p,
                                          k, n, m, nullptr)) {
    std::printf("FP5WIDE n=%d k=%d m=%d FAIL wide declined\n", n, k, m);
    return 1;
  }
  for (int done = 0; done < m; done += 8) {
    const int cur = m - done > 8 ? 8 : m - done;
    const std::int8_t* cxq =
        (const std::int8_t*)dxq.p + (std::size_t)done * (std::size_t)k;
    const float* cxd =
        (const float*)dxd.p + (std::size_t)done * (std::size_t)nblk;
    float* cy = (float*)dref.p + (std::size_t)done * (std::size_t)n;
    if (!superroc::core::Fp5DenseRows(dw.p, cxq, cxd, cy, k, n, cur, nullptr)) {
      std::printf("FP5WIDE n=%d k=%d m=%d FAIL piece declined\n", n, k, m);
      return 1;
    }
  }
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> got(yn, 0), ref(refn, 0);
  HIP_OK(hipMemcpy(got.data(), dwide.p, yn * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(ref.data(), dref.p, refn * 4, hipMemcpyDeviceToHost));
  if (std::memcmp(got.data(), ref.data(), refn * 4) != 0) {
    std::size_t at = 0;
    while (at < refn && std::memcmp(&got[at], &ref[at], 4) == 0) {
      ++at;
    }
    std::printf("FP5WIDE n=%d k=%d m=%d FAIL diff at %zu\n", n, k, m, at);
    return 1;
  }
  for (std::size_t i = refn; i < yn; ++i) {
    std::uint32_t u = 0;
    std::memcpy(&u, &got[i], 4);
    if (u != 0xA5A5A5A5U) {
      std::printf("FP5WIDE n=%d k=%d m=%d FAIL guard at %zu\n", n, k, m, i);
      return 1;
    }
  }
  std::printf("FP5WIDE n=%d k=%d m=%d PASS\n", n, k, m);
  return 0;
}

static double Median(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static double TimeFp5(const std::uint8_t* w, const std::int8_t* xq,
                      const float* xd, float* y, int k, int n, int m) {
  std::vector<double> us;
  us.reserve(50);
  for (int i = 0; i < 50; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok =
        superroc::core::Fp5DenseRows(w, xq, xd, y, k, n, m, nullptr);
    if (!ok)
      return -1.0;
    HIP_OK(hipDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  return Median(us);
}

static double TimeFp5Pieces(const std::uint8_t* w, const std::int8_t* xq,
                            const float* xd, float* y, int k, int n, int m) {
  std::vector<double> us;
  us.reserve(50);
  for (int i = 0; i < 50; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    for (int done = 0; done < m && ok; done += 8) {
      const int cur = m - done > 8 ? 8 : m - done;
      ok = superroc::core::Fp5DenseRows(
          w, xq + (std::size_t)done * (std::size_t)k,
          xd + (std::size_t)done * (std::size_t)(k / 32),
          y + (std::size_t)done * (std::size_t)n, k, n, cur, nullptr);
    }
    if (!ok)
      return -1.0;
    HIP_OK(hipDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  return Median(us);
}

static double TimeMatrix(const std::uint8_t* w, const std::int8_t* xq,
                         const float* xd, float* y, int k, int n, int m) {
  std::vector<double> us;
  us.reserve(50);
  for (int i = 0; i < 50; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok =
        superroc::core::Fp5DenseRowsMatrix(w, xq, xd, y, k, n, m, nullptr);
    if (!ok)
      return -1.0;
    HIP_OK(hipDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  return Median(us);
}

static double TimeFp4Pieces(const void* w, const std::int8_t* xq,
                            const float* xd, float* y, int k, int n, int m) {
  std::vector<double> us;
  us.reserve(50);
  for (int i = 0; i < 50; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    int rc = SUPERROC_FP4_OK;
    for (int done = 0; done < m && rc == SUPERROC_FP4_OK; done += 8) {
      const int cur = m - done > 8 ? 8 : m - done;
      rc = superroc_fp4_gemv_q8_m(
          SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w,
          xq + (std::size_t)done * (std::size_t)k,
          xd + (std::size_t)done * (std::size_t)(k / 32),
          y + (std::size_t)done * (std::size_t)n, k, n, cur, nullptr);
    }
    if (rc != SUPERROC_FP4_OK)
      return -1.0;
    HIP_OK(hipDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  return Median(us);
}

static int TimeOne(const std::uint8_t* dw5, const void* dw4, int k, int n,
                   int m, int small) {
  const int nblk = k / 32;
  std::vector<std::int8_t> xq((std::size_t)m * (std::size_t)k);
  std::vector<float> xd((std::size_t)m * (std::size_t)nblk);
  FillXqXd(xq, xd);
  Dev dxq(xq.size()), dxd(xd.size() * 4),
      dy((std::size_t)m * (std::size_t)n * 4);
  HIP_OK(hipMemcpy(dxq.p, xq.data(), xq.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dxd.p, xd.data(), xd.size() * 4, hipMemcpyHostToDevice));
  const double tnew =
      small ? TimeMatrix(dw5, (const std::int8_t*)dxq.p, (const float*)dxd.p,
                         (float*)dy.p, k, n, m)
            : TimeFp5(dw5, (const std::int8_t*)dxq.p, (const float*)dxd.p,
                      (float*)dy.p, k, n, m);
  const double tpieces =
      TimeFp5Pieces(dw5, (const std::int8_t*)dxq.p, (const float*)dxd.p,
                    (float*)dy.p, k, n, m);
  const double t4 = TimeFp4Pieces(dw4, (const std::int8_t*)dxq.p,
                                  (const float*)dxd.p, (float*)dy.p, k, n, m);
  if (tnew < 0 || tpieces < 0 || t4 < 0) {
    std::printf("time n=%d k=%d m=%d 5-bit FAIL 4-bit FAIL\n", n, k, m);
    return 1;
  }
  std::printf(
      "time n=%d k=%d m=%d 5bit-new %.1f us 5bit-pieces8 %.1f us 4bit "
      "%.1f us x%.2f\n",
      n, k, m, tnew, tpieces, t4, tpieces / tnew);
  return 0;
}

static int TimeAll() {
  const int n = 19968;
  const int k = 6656;
  const int nblk = k / 32;
  const int ms[4] = {16, 17, 21, 32};
  const int small[6] = {3, 4, 5, 6, 7, 8};
  std::vector<std::uint8_t> w5((std::size_t)n * (std::size_t)nblk * 21);
  FillFp5(w5);
  std::vector<std::uint8_t> w4((std::size_t)n * (std::size_t)nblk * 17);
  FillFp4Fast(w4);
  Dev dw5(w5.size()), dw4(w4.size());
  HIP_OK(hipMemcpy(dw5.p, w5.data(), w5.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dw4.p, w4.data(), w4.size(), hipMemcpyHostToDevice));
  int fail = 0;
  for (int mi = 0; mi < 6; ++mi)
    fail |= TimeOne((const std::uint8_t*)dw5.p, dw4.p, k, n, small[mi], 1);
  for (int mi = 0; mi < 4; ++mi)
    fail |= TimeOne((const std::uint8_t*)dw5.p, dw4.p, k, n, ms[mi], 0);
  const int ns[3] = {17408, 5120, 3072};
  const int ks[3] = {5120, 17408, 12288};
  for (int si = 0; si < 3; ++si) {
    const int nn = ns[si], kk = ks[si], nb = kk / 32;
    std::vector<std::uint8_t> s5((std::size_t)nn * (std::size_t)nb * 21);
    FillFp5(s5);
    std::vector<std::uint8_t> s4((std::size_t)nn * (std::size_t)nb * 17);
    FillFp4Fast(s4);
    Dev ds5(s5.size()), ds4(s4.size());
    HIP_OK(hipMemcpy(ds5.p, s5.data(), s5.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ds4.p, s4.data(), s4.size(), hipMemcpyHostToDevice));
    fail |= TimeOne((const std::uint8_t*)ds5.p, ds4.p, kk, nn, 8, 1);
    fail |= TimeOne((const std::uint8_t*)ds5.p, ds4.p, kk, nn, 21, 0);
  }
  return fail;
}

int main() {
  const int ns[5] = {12288, 512, 7, 513, 64};
  const int ks[5] = {2048, 2048, 2048, 5120, 96};
  const int ms[16] = {1, 2, 3, 6, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 31, 32};
  const int wide[11] = {9, 12, 13, 16, 17, 20, 21, 24, 25, 31, 32};
  int fail = 0;
  for (int si = 0; si < 5; ++si) {
    for (int mi = 0; mi < 16; ++mi) {
      fail |= CheckOne(ns[si], ks[si], ms[mi]);
    }
  }
  fail |= CheckOne(19968, 6656, 32);
  for (int si = 0; si < 5; ++si) {
    for (int wi = 0; wi < 11; ++wi) {
      fail |= CheckWide(ns[si], ks[si], wide[wi]);
    }
  }
  fail |= CheckWide(19968, 6656, 21);
  fail |= CheckWide(19968, 6656, 32);
  const int smallm[6] = {3, 4, 5, 6, 7, 8};
  for (int si = 0; si < 5; ++si) {
    for (int mi = 0; mi < 6; ++mi) {
      fail |= CheckWide(ns[si], ks[si], smallm[mi]);
    }
  }
  for (int mi = 0; mi < 6; ++mi) {
    fail |= CheckWide(19968, 6656, smallm[mi]);
  }
  fail |= TimeAll();
  std::printf(fail ? "FP5ROWS-FAIL\n" : "FP5ROWS-OK\n");
  return fail ? 1 : 0;
}
