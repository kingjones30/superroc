// Super Roc Q8 list: superroc_q8_gemv_verify_list_q runs up to six Q8_0
// rows-verify GEMVs in one launch (the five F2 input projections of a rows
// pass when they are Q8_0, plus attn_output with count 1). Every output is
// checked against a host reference in double (tolerance 2e-6 of the row
// maximum), a list of five equals five lists of one bit for bit, and one
// flipped weight byte must fail the reference check. Runs on a live ROCm
// device (label gpu).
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
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/testing/or_inf.hpp"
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

// Deterministic bytes; the same seed gives the same matrices on every run.
std::uint32_t rng_state = 0x12345678;
unsigned NextRand() {
  rng_state = rng_state * 1664525U + 1013904223U;
  return rng_state >> 16;
}

// Half bits (normal, finite, non-zero: exponent 10..18) to double.
double HalfBitsToDouble(std::uint16_t h) {
  const int e = (h >> 10) & 31;
  const int m = h & 1023;
  double v = (1.0 + m / 1024.0) * std::pow(2.0, e - 15);
  return (h & 0x8000) ? -v : v;
}
std::uint16_t RandomScaleBits() {
  const unsigned e = 10 + NextRand() % 9;
  return static_cast<std::uint16_t>((NextRand() & 0x8000) | (e << 10) |
                                    (NextRand() & 1023));
}

// One Q8_0 matrix: 34-byte blocks (half scale, then 32 int8 codes).
struct Q8Matrix {
  int k = 0, n = 0;
  std::vector<std::uint8_t> bytes;
  std::vector<double> scales;  // decoded weight scale per block
};
Q8Matrix MakeQ8Matrix(int k, int n) {
  Q8Matrix w;
  w.k = k;
  w.n = n;
  w.bytes.resize(static_cast<std::size_t>(n) * (k / 32) * 34);
  w.scales.resize(static_cast<std::size_t>(n) * (k / 32));
  for (int r = 0; r < n; ++r) {
    for (int b = 0; b < k / 32; ++b) {
      const std::uint16_t h = RandomScaleBits();
      std::uint8_t* blk =
          &w.bytes[(static_cast<std::size_t>(r) * (k / 32) + b) * 34];
      blk[0] = static_cast<std::uint8_t>(h);
      blk[1] = static_cast<std::uint8_t>(h >> 8);
      for (int l = 0; l < 32; ++l)
        blk[2 + l] = static_cast<std::uint8_t>(NextRand());
      w.scales[static_cast<std::size_t>(r) * (k / 32) + b] =
          HalfBitsToDouble(h);
    }
  }
  return w;
}

// Coded rows: xq holds int8 codes, xd one float scale a block (decoded from
// half bits, so finite and non-zero by construction).
struct Q8Rows {
  int k = 0, m = 0;
  std::vector<std::int8_t> xq;
  std::vector<float> xd;
  std::vector<double> xdd;
};
Q8Rows MakeQ8Rows(int k, int m) {
  Q8Rows x;
  x.k = k;
  x.m = m;
  x.xq.resize(static_cast<std::size_t>(m) * k);
  x.xd.resize(static_cast<std::size_t>(m) * (k / 32));
  x.xdd.resize(static_cast<std::size_t>(m) * (k / 32));
  for (int t = 0; t < m; ++t) {
    for (int i = 0; i < k; ++i)
      x.xq[static_cast<std::size_t>(t) * k + i] =
          static_cast<std::int8_t>(static_cast<int>(NextRand() & 255) - 128);
    for (int b = 0; b < k / 32; ++b) {
      const double d = HalfBitsToDouble(RandomScaleBits());
      x.xd[static_cast<std::size_t>(t) * (k / 32) + b] = static_cast<float>(d);
      x.xdd[static_cast<std::size_t>(t) * (k / 32) + b] = d;
    }
  }
  return x;
}

// Host reference in double: y[t][i] = sum_b dw * dx * dot(qw, xq).
void HostReference(const Q8Matrix& w, const Q8Rows& x, std::vector<double>& y,
                   int m) {
  const int nblk = w.k / 32;
  y.assign(static_cast<std::size_t>(m) * w.n, 0.0);
  for (int t = 0; t < m; ++t) {
    for (int i = 0; i < w.n; ++i) {
      double s = 0.0;
      for (int b = 0; b < nblk; ++b) {
        const std::uint8_t* blk =
            &w.bytes[(static_cast<std::size_t>(i) * nblk + b) * 34];
        long dot = 0;
        for (int l = 0; l < 32; ++l)
          dot += static_cast<int>(static_cast<std::int8_t>(blk[2 + l])) *
                 static_cast<int>(
                     x.xq[static_cast<std::size_t>(t) * w.k + b * 32 + l]);
        s += w.scales[static_cast<std::size_t>(i) * nblk + b] *
             x.xdd[static_cast<std::size_t>(t) * nblk + b] *
             static_cast<double>(dot);
      }
      y[static_cast<std::size_t>(t) * w.n + i] = s;
    }
  }
}

// Largest |got - want| over one row against 2e-6 of that row's maximum.
bool CheckRow(const float* got, const double* want, int n, double* worst) {
  double rowmax = 0.0;
  for (int i = 0; i < n; ++i)
    rowmax = std::max(rowmax, std::fabs(want[i]));
  if (!(rowmax > 0.0))
    return false;
  double diff = 0.0;
  for (int i = 0; i < n; ++i)
    diff = std::max(diff, superroc::test::OrInf(std::fabs(
                              static_cast<double>(got[i]) - want[i])));
  *worst = diff / rowmax;
  return diff < 2e-6 * rowmax;
}
}  // namespace

// Inkling's shapes: five F2 projections (k 2304; n 3072, 3072, 1024, 1024,
// 384) as one launch, and attn_output (k 3072, n 2304) with count 1. Rows
// 1 to 8 against the host reference, list-of-five against five lists of one,
// and one flipped weight byte that must fail the check.
static int ShapesTest() {
  constexpr int k = 2304, k_out = 3072;
  constexpr int kNs[5] = {3072, 3072, 1024, 1024, 384};
  constexpr int kOutN = 2304;
  constexpr int kMaxM = 8;
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  rng_state = 0x12345678;
  Q8Matrix ws[5] = {MakeQ8Matrix(k, kNs[0]), MakeQ8Matrix(k, kNs[1]),
                    MakeQ8Matrix(k, kNs[2]), MakeQ8Matrix(k, kNs[3]),
                    MakeQ8Matrix(k, kNs[4])};
  Q8Matrix w_out = MakeQ8Matrix(k_out, kOutN);
  // Three coded inputs like the rows pass: in0 for q/rel/gate, in1 for k,
  // in2 for v. The flip lane stays non-zero so the flip always moves a dot.
  Q8Rows x0 = MakeQ8Rows(k, kMaxM), x1 = MakeQ8Rows(k, kMaxM),
         x2 = MakeQ8Rows(k, kMaxM), x_out = MakeQ8Rows(k_out, kMaxM);
  for (int t = 0; t < kMaxM; ++t)
    x0.xq[static_cast<std::size_t>(t) * k] = 100;
  // A loud first block for the negative control (still finite scales).
  ws[0].bytes[0] = 0x00;
  ws[0].bytes[1] = 0x48;  // +8.0 (exp 18)
  ws[0].scales[0] = 8.0;
  for (int t = 0; t < kMaxM; ++t) {
    x0.xdd[static_cast<std::size_t>(t) * (k / 32)] = 8.0;
    x0.xd[static_cast<std::size_t>(t) * (k / 32)] = 8.0f;
  }
  std::uint8_t *dw[5] = {}, *dw_out = nullptr;
  std::int8_t *dq0 = nullptr, *dq1 = nullptr, *dq2 = nullptr, *dq_out = nullptr;
  float *dd0 = nullptr, *dd1 = nullptr, *dd2 = nullptr, *dd_out = nullptr;
  for (int i = 0; i < 5; ++i)
    CHECK_HIP(hipMalloc(&dw[i], ws[i].bytes.size()));
  CHECK_HIP(hipMalloc(&dw_out, w_out.bytes.size()));
  CHECK_HIP(hipMalloc(&dq0, x0.xq.size()));
  CHECK_HIP(hipMalloc(&dq1, x1.xq.size()));
  CHECK_HIP(hipMalloc(&dq2, x2.xq.size()));
  CHECK_HIP(hipMalloc(&dq_out, x_out.xq.size()));
  CHECK_HIP(hipMalloc(&dd0, x0.xd.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dd1, x1.xd.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dd2, x2.xd.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dd_out, x_out.xd.size() * sizeof(float)));
  for (int i = 0; i < 5; ++i)
    CHECK_HIP(hipMemcpy(dw[i], ws[i].bytes.data(), ws[i].bytes.size(),
                        hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dw_out, w_out.bytes.data(), w_out.bytes.size(),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq0, x0.xq.data(), x0.xq.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq1, x1.xq.data(), x1.xq.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq2, x2.xq.data(), x2.xq.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq_out, x_out.xq.data(), x_out.xq.size(),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dd0, x0.xd.data(), x0.xd.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dd1, x1.xd.data(), x1.xd.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dd2, x2.xd.data(), x2.xd.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dd_out, x_out.xd.data(), x_out.xd.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  std::size_t out_max = 0;
  for (int n : kNs)
    out_max = std::max(out_max, static_cast<std::size_t>(kMaxM) * n);
  out_max = std::max(out_max, static_cast<std::size_t>(kMaxM) * kOutN);
  float* dy = nullptr;
  CHECK_HIP(hipMalloc(&dy, 6 * out_max * sizeof(float)));
  float* dys = dy + 5 * out_max;  // count-1 result, past the five members
  float* dy1 = dy;  // five singles reuse the five slots (already on host)
  std::vector<float> got(out_max), one(out_max);
  std::vector<double> want;
  const std::int8_t* dqs[3] = {dq0, dq1, dq2};
  const float* dds[3] = {dd0, dd1, dd2};
  const Q8Rows* xs[3] = {&x0, &x1, &x2};
  const int groups[5] = {0, 0, 1, 2, 0};  // in0: q/rel/gate; in1: k; in2: v
  for (int m = 1; m <= kMaxM; ++m) {
    superroc_fp4_verify_list_item items[5];
    for (int i = 0; i < 5; ++i) {
      items[i].qtype = SUPERROC_FP4_Q8_0;
      items[i].w = dw[i];
      items[i].row_bytes = 0;
      items[i].xq = dqs[groups[i]];
      items[i].xd = dds[groups[i]];
      items[i].k = k;
      items[i].n = kNs[i];
      items[i].y_stride = kNs[i];
    }
    // One buffer per member: y of member i starts at i * out_max floats.
    for (int i = 0; i < 5; ++i)
      items[i].y = dy + static_cast<std::size_t>(i) * out_max;
    Expect(superroc_q8_gemv_verify_list_q(5, items, m, s) == SUPERROC_FP4_OK,
           "list of five launches");
    superroc_fp4_verify_list_item single{};
    single.qtype = SUPERROC_FP4_Q8_0;
    single.w = dw_out;
    single.row_bytes = 0;
    single.xq = dq_out;
    single.xd = dd_out;
    single.y = dys;
    single.k = k_out;
    single.n = kOutN;
    single.y_stride = kOutN;
    Expect(superroc_q8_gemv_verify_list_q(1, &single, m, s) == SUPERROC_FP4_OK,
           "list of one launches");
    CHECK_HIP(hipStreamSynchronize(s));
    for (int i = 0; i < 5; ++i) {
      CHECK_HIP(hipMemcpy(got.data(),
                          dy + static_cast<std::size_t>(i) * out_max,
                          static_cast<std::size_t>(m) * kNs[i] * sizeof(float),
                          hipMemcpyDeviceToHost));
      HostReference(ws[i], *xs[groups[i]], want, m);
      double worst = 0.0;
      bool ok = true;
      for (int t = 0; t < m; ++t) {
        double w = 0.0;
        ok = CheckRow(got.data() + static_cast<std::size_t>(t) * kNs[i],
                      want.data() + static_cast<std::size_t>(t) * kNs[i],
                      kNs[i], &w) &&
             ok;
        worst = std::max(worst, superroc::test::OrInf(w));
      }
      char what[128];
      std::snprintf(what, sizeof what, "rows=%d n=%d vs double worst=%.2e", m,
                    kNs[i], worst);
      Expect(ok, what);
    }
    CHECK_HIP(hipMemcpy(got.data(), dys,
                        static_cast<std::size_t>(m) * kOutN * sizeof(float),
                        hipMemcpyDeviceToHost));
    HostReference(w_out, x_out, want, m);
    double worst = 0.0;
    bool ok = true;
    for (int t = 0; t < m; ++t) {
      double w = 0.0;
      ok = CheckRow(got.data() + static_cast<std::size_t>(t) * kOutN,
                    want.data() + static_cast<std::size_t>(t) * kOutN, kOutN,
                    &w) &&
           ok;
      worst = std::max(worst, superroc::test::OrInf(w));
    }
    char what[128];
    std::snprintf(what, sizeof what,
                  "rows=%d attn_out %dx%d vs double worst=%.2e", m, k_out,
                  kOutN, worst);
    Expect(ok, what);
    // Five lists of one equal the list of five, byte for byte.
    for (int i = 0; i < 5; ++i) {
      superroc_fp4_verify_list_item it = items[i];
      it.y = dy1 + static_cast<std::size_t>(i) * out_max;
      Expect(superroc_q8_gemv_verify_list_q(1, &it, m, s) == SUPERROC_FP4_OK,
             "single launches");
    }
    CHECK_HIP(hipStreamSynchronize(s));
    for (int i = 0; i < 5; ++i) {
      CHECK_HIP(hipMemcpy(got.data(),
                          dy + static_cast<std::size_t>(i) * out_max,
                          static_cast<std::size_t>(m) * kNs[i] * sizeof(float),
                          hipMemcpyDeviceToHost));
      CHECK_HIP(hipMemcpy(one.data(),
                          dy1 + static_cast<std::size_t>(i) * out_max,
                          static_cast<std::size_t>(m) * kNs[i] * sizeof(float),
                          hipMemcpyDeviceToHost));
      char what[96];
      std::snprintf(what, sizeof what, "rows=%d n=%d five==five singles", m,
                    kNs[i]);
      Expect(std::memcmp(
                 got.data(), one.data(),
                 static_cast<std::size_t>(m) * kNs[i] * sizeof(float)) == 0,
             what);
    }
  }
  // Negative control: one flipped weight byte must fail the reference check.
  {
    std::vector<std::uint8_t> bad = ws[0].bytes;
    bad[2] ^= 0xFF;
    CHECK_HIP(hipMemcpy(dw[0], bad.data(), bad.size(), hipMemcpyHostToDevice));
    const int m = 8;
    superroc_fp4_verify_list_item items[5];
    for (int i = 0; i < 5; ++i) {
      items[i].qtype = SUPERROC_FP4_Q8_0;
      items[i].w = dw[i];
      items[i].row_bytes = 0;
      items[i].xq = dqs[groups[i]];
      items[i].xd = dds[groups[i]];
      items[i].y = dy + static_cast<std::size_t>(i) * out_max;
      items[i].k = k;
      items[i].n = kNs[i];
      items[i].y_stride = kNs[i];
    }
    Expect(superroc_q8_gemv_verify_list_q(5, items, m, s) == SUPERROC_FP4_OK,
           "flipped list launches");
    CHECK_HIP(hipStreamSynchronize(s));
    CHECK_HIP(hipMemcpy(got.data(), dy,
                        static_cast<std::size_t>(m) * kNs[0] * sizeof(float),
                        hipMemcpyDeviceToHost));
    HostReference(ws[0], x0, want, m);  // reference of the unflipped weights
    double worst = 0.0;
    for (int t = 0; t < m; ++t) {
      double w = 0.0;
      CheckRow(got.data() + static_cast<std::size_t>(t) * kNs[0],
               want.data() + static_cast<std::size_t>(t) * kNs[0], kNs[0], &w);
      worst = std::max(worst, superroc::test::OrInf(w));
    }
    char what[128];
    std::snprintf(what, sizeof what, "flipped byte caught worst=%.2e", worst);
    Expect(worst >= 2e-6, what);
  }
  // Entry refusals: wrong type, bad counts, bad rows, nulls.
  {
    superroc_fp4_verify_list_item it{};
    it.qtype = SUPERROC_FP4_Q8_0;
    it.w = dw[0];
    it.xq = dq0;
    it.xd = dd0;
    it.y = dy;
    it.k = k;
    it.n = kNs[0];
    it.y_stride = kNs[0];
    Expect(superroc_q8_gemv_verify_list_q(1, &it, 2, s) == SUPERROC_FP4_OK,
           "good call accepted");
    superroc_fp4_verify_list_item fp4 = it;
    fp4.qtype = 100;
    Expect(
        superroc_q8_gemv_verify_list_q(1, &fp4, 2, s) == SUPERROC_FP4_ERR_ARG,
        "refuses qtype 100");
    Expect(superroc_q8_gemv_verify_list_q(0, &it, 2, s) == SUPERROC_FP4_ERR_ARG,
           "refuses count 0");
    Expect(superroc_q8_gemv_verify_list_q(7, &it, 2, s) == SUPERROC_FP4_ERR_ARG,
           "refuses count 7");
    Expect(superroc_q8_gemv_verify_list_q(1, &it, 0, s) == SUPERROC_FP4_ERR_ARG,
           "refuses rows 0");
    Expect(superroc_q8_gemv_verify_list_q(1, &it, 9, s) == SUPERROC_FP4_ERR_ARG,
           "refuses rows 9");
    Expect(superroc_q8_gemv_verify_list_q(1, nullptr, 2, s) ==
               SUPERROC_FP4_ERR_ARG,
           "refuses null items");
    CHECK_HIP(hipStreamSynchronize(s));
  }
  for (int i = 0; i < 5; ++i)
    CHECK_HIP(hipFree(dw[i]));
  CHECK_HIP(hipFree(dw_out));
  CHECK_HIP(hipFree(dq0));
  CHECK_HIP(hipFree(dq1));
  CHECK_HIP(hipFree(dq2));
  CHECK_HIP(hipFree(dq_out));
  CHECK_HIP(hipFree(dd0));
  CHECK_HIP(hipFree(dd1));
  CHECK_HIP(hipFree(dd2));
  CHECK_HIP(hipFree(dd_out));
  CHECK_HIP(hipFree(dy));  // dys and dy1 point inside dy; freed once here
  CHECK_HIP(hipStreamDestroy(s));
  return 0;
}

// Median milliseconds of 21 runs after 3 warm-ups: the five matrices as one
// new launch, and as five LaunchBatchedQuantGEMMFp32 calls.
static int TimeTest() {
  constexpr int k = 2304;
  constexpr int kNs[5] = {3072, 3072, 1024, 1024, 384};
  constexpr int kMaxM = 8;
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  rng_state = 0x9abcdef0;
  Q8Matrix ws[5] = {MakeQ8Matrix(k, kNs[0]), MakeQ8Matrix(k, kNs[1]),
                    MakeQ8Matrix(k, kNs[2]), MakeQ8Matrix(k, kNs[3]),
                    MakeQ8Matrix(k, kNs[4])};
  Q8Rows x0 = MakeQ8Rows(k, kMaxM), x1 = MakeQ8Rows(k, kMaxM),
         x2 = MakeQ8Rows(k, kMaxM);
  std::vector<float> hx0(static_cast<std::size_t>(kMaxM) * k),
      hx1(static_cast<std::size_t>(kMaxM) * k),
      hx2(static_cast<std::size_t>(kMaxM) * k);
  for (auto& v : hx0)
    v = static_cast<float>(static_cast<int>(NextRand() % 4000) - 2000) /
        1000.0f;
  for (auto& v : hx1)
    v = static_cast<float>(static_cast<int>(NextRand() % 4000) - 2000) /
        1000.0f;
  for (auto& v : hx2)
    v = static_cast<float>(static_cast<int>(NextRand() % 4000) - 2000) /
        1000.0f;
  std::uint8_t* dw[5] = {};
  std::int8_t *dq0 = nullptr, *dq1 = nullptr, *dq2 = nullptr;
  float *dd0 = nullptr, *dd1 = nullptr, *dd2 = nullptr;
  float *dx0 = nullptr, *dx1 = nullptr, *dx2 = nullptr, *dy = nullptr;
  for (int i = 0; i < 5; ++i)
    CHECK_HIP(hipMalloc(&dw[i], ws[i].bytes.size()));
  for (int i = 0; i < 5; ++i)
    CHECK_HIP(hipMemcpy(dw[i], ws[i].bytes.data(), ws[i].bytes.size(),
                        hipMemcpyHostToDevice));
  CHECK_HIP(hipMalloc(&dq0, x0.xq.size()));
  CHECK_HIP(hipMalloc(&dq1, x1.xq.size()));
  CHECK_HIP(hipMalloc(&dq2, x2.xq.size()));
  CHECK_HIP(hipMalloc(&dd0, x0.xd.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dd1, x1.xd.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dd2, x2.xd.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dx0, hx0.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dx1, hx1.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dx2, hx2.size() * sizeof(float)));
  std::size_t out_max = static_cast<std::size_t>(kMaxM) * kNs[0];
  CHECK_HIP(hipMalloc(&dy, 5 * out_max * sizeof(float)));
  CHECK_HIP(hipMemcpy(dq0, x0.xq.data(), x0.xq.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq1, x1.xq.data(), x1.xq.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dq2, x2.xq.data(), x2.xq.size(), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dd0, x0.xd.data(), x0.xd.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dd1, x1.xd.data(), x1.xd.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dd2, x2.xd.data(), x2.xd.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dx0, hx0.data(), hx0.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dx1, hx1.data(), hx1.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dx2, hx2.data(), hx2.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  hipEvent_t start = nullptr, stop = nullptr;
  CHECK_HIP(hipEventCreate(&start));
  CHECK_HIP(hipEventCreate(&stop));
  const std::int8_t* dqs[3] = {dq0, dq1, dq2};
  const float* dds[3] = {dd0, dd1, dd2};
  const float* dxs[3] = {dx0, dx1, dx2};
  const int groups[5] = {0, 0, 1, 2, 0};
  std::printf("%-6s %-14s %-14s\n", "rows", "q8_list_ms", "five_gemm_ms");
  for (int m : {1, 2, 3, 4, 8}) {
    superroc_fp4_verify_list_item items[5];
    for (int i = 0; i < 5; ++i) {
      items[i].qtype = SUPERROC_FP4_Q8_0;
      items[i].w = dw[i];
      items[i].row_bytes = 0;
      items[i].xq = dqs[groups[i]];
      items[i].xd = dds[groups[i]];
      items[i].y = dy + static_cast<std::size_t>(i) * out_max;
      items[i].k = k;
      items[i].n = kNs[i];
      items[i].y_stride = kNs[i];
    }
    for (int w = 0; w < 3; ++w)
      if (superroc_q8_gemv_verify_list_q(5, items, m, s) != SUPERROC_FP4_OK)
        return 1;
    for (int w = 0; w < 3; ++w)
      for (int i = 0; i < 5; ++i)
        superroc::hip::LaunchBatchedQuantGEMMFp32(
            superroc::core::GgmlType::kQ8_0, dw[i], dxs[groups[i]],
            dy + static_cast<std::size_t>(i) * out_max,
            static_cast<std::size_t>(m), static_cast<std::size_t>(kNs[i]),
            static_cast<std::size_t>(k), s);
    CHECK_HIP(hipStreamSynchronize(s));
    std::vector<float> list_ms, gemm_ms;
    for (int r = 0; r < 21; ++r) {
      CHECK_HIP(hipEventRecord(start, s));
      if (superroc_q8_gemv_verify_list_q(5, items, m, s) != SUPERROC_FP4_OK)
        return 1;
      CHECK_HIP(hipEventRecord(stop, s));
      CHECK_HIP(hipEventSynchronize(stop));
      float ms = 0.0f;
      CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
      list_ms.push_back(ms);
      CHECK_HIP(hipEventRecord(start, s));
      for (int i = 0; i < 5; ++i)
        superroc::hip::LaunchBatchedQuantGEMMFp32(
            superroc::core::GgmlType::kQ8_0, dw[i], dxs[groups[i]],
            dy + static_cast<std::size_t>(i) * out_max,
            static_cast<std::size_t>(m), static_cast<std::size_t>(kNs[i]),
            static_cast<std::size_t>(k), s);
      CHECK_HIP(hipEventRecord(stop, s));
      CHECK_HIP(hipEventSynchronize(stop));
      CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
      gemm_ms.push_back(ms);
    }
    std::sort(list_ms.begin(), list_ms.end());
    std::sort(gemm_ms.begin(), gemm_ms.end());
    std::printf("%-6d %-14.4f %-14.4f\n", m, list_ms[10], gemm_ms[10]);
  }
  CHECK_HIP(hipEventDestroy(start));
  CHECK_HIP(hipEventDestroy(stop));
  for (int i = 0; i < 5; ++i)
    CHECK_HIP(hipFree(dw[i]));
  CHECK_HIP(hipFree(dq0));
  CHECK_HIP(hipFree(dq1));
  CHECK_HIP(hipFree(dq2));
  CHECK_HIP(hipFree(dd0));
  CHECK_HIP(hipFree(dd1));
  CHECK_HIP(hipFree(dd2));
  CHECK_HIP(hipFree(dx0));
  CHECK_HIP(hipFree(dx1));
  CHECK_HIP(hipFree(dx2));
  CHECK_HIP(hipFree(dy));
  CHECK_HIP(hipStreamDestroy(s));
  return 0;
}

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  if (ShapesTest() != 0)
    return 1;
  if (TimeTest() != 0)
    return 1;
  std::printf("q8_verify_list_test: %s\n", failures == 0 ? "passed" : "FAILED");
  return failures == 0 ? 0 : 1;
}
