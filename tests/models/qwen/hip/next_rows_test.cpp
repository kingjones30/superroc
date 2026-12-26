// The launch that ends one part of a layer and prepares the next against the
// launches it stands for: the residual add, the norm and the 8-bit copy, and
// the sum over a mixture layer's experts. The same bits for every width and
// row count, and nothing written past the last row. No model file.
#include "src/models/qwen/hip/ops/next_rows.hpp"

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

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"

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
      std::exit(1);                                               \
    }                                                             \
  } while (0)

template<typename T>
struct Device {
  T* p{nullptr};
  std::size_t n;
  explicit Device(std::size_t count) : n(count) {
    CHECK_HIP(hipMalloc(&p, count * sizeof(T)));
    Wipe();
  }
  ~Device() { (void)hipFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void Put(const std::vector<T>& v) {
    CHECK_HIP(
        hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  // Streams of their own do not wait for a fill.
  void Wipe() {
    CHECK_HIP(hipMemset(p, 0x5A, n * sizeof(T)));
    CHECK_HIP(hipDeviceSynchronize());
  }
  std::vector<T> Get() const {
    std::vector<T> v(n);
    CHECK_HIP(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

template<typename T>
bool Same(const std::vector<T>& a, const std::vector<T>& b, std::size_t n) {
  return std::memcmp(a.data(), b.data(), n * sizeof(T)) == 0;
}

template<typename T>
bool Untouched(const std::vector<T>& a, std::size_t from) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(a.data());
  for (std::size_t i = from * sizeof(T); i < a.size() * sizeof(T); ++i)
    if (bytes[i] != 0x5A)
      return false;
  return true;
}

std::uint32_t seed = 314159;

float Next(float size) {
  seed = seed * 1664525U + 1013904223U;
  return static_cast<float>(static_cast<int>(seed >> 8) - (1 << 23)) /
         static_cast<float>(1 << 23) * size;
}

// Rows with groups that are all zero, all negative, and with two values of the
// same magnitude at the top.
std::vector<float> Rows(std::size_t rows, std::size_t dim, float size) {
  std::vector<float> v(rows * dim);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::size_t group = i / 32 % 11;
    v[i] = Next(size) * (group == 3 ? 40.F : 1.F);
    if (group == 5)
      v[i] = -std::fabs(v[i]);
    if (group == 7)
      v[i] = 0.F;
    if (group == 9 && (i % 32 == 6 || i % 32 == 21))
      v[i] = i % 32 == 6 ? -2.F * size : 2.F * size;
  }
  return v;
}

void Codes(const float* x, std::size_t dim, std::size_t rows, hipStream_t s,
           std::vector<std::int8_t>* codes, std::vector<float>* scales) {
  codes->assign(rows * dim, 0);
  scales->assign(rows * dim / 32, 0.F);
  for (std::size_t r = 0; r < rows; ++r) {
    std::int8_t* q = nullptr;
    float* d = nullptr;
    if (superroc_fp4_ffn_x_map(static_cast<int>(dim), s, &q, &d) != 0 ||
        superroc_fp4_quant_q8(x + r * dim, static_cast<int>(dim),
                              SUPERROC_FP4_Q8_SLOT_FFN_X, s) != 0) {
      Expect(false, "the reference copy");
      return;
    }
    CHECK_HIP(hipMemcpyAsync(codes->data() + r * dim, q, dim,
                             hipMemcpyDeviceToHost, s));
    CHECK_HIP(hipMemcpyAsync(scales->data() + r * dim / 32, d,
                             dim / 32 * sizeof(float), hipMemcpyDeviceToHost,
                             s));
    CHECK_HIP(hipStreamSynchronize(s));
  }
}

// `used`: experts per row; 0: plain rows of y; -1: rows that are normed first.
void Check(std::size_t dim, std::size_t rows, int used, hipStream_t s) {
  namespace sh = superroc::hip;
  const auto kUsed = static_cast<std::size_t>(std::max(used, 0));
  const bool experts = used > 0;
  constexpr float kYEps = 1e-5F;
  constexpr float kEps = 1e-6F;
  const std::size_t n = rows * dim;
  const auto hidden = Rows(rows, dim, 3.F);
  auto y = Rows(rows, dim, 0.7F);
  const auto weight = Rows(1, dim, 1.3F);
  std::vector<float> parts;
  std::vector<float> weights(rows * kUsed);
  std::vector<float> shared(rows);
  if (experts) {
    parts = Rows(rows * (kUsed + 1), dim, 0.9F);
    for (float& w : weights)
      w = std::fabs(Next(0.4F));
    for (float& w : shared)
      w = std::fabs(Next(1.F));
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t j = 0; j < dim; ++j) {
        float sum = 0.F;
        for (std::size_t u = 0; u < kUsed; ++u)
          sum = std::fma(weights[r * kUsed + u],
                         parts[(r * kUsed + u) * dim + j], sum);
        y[r * dim + j] = sum + shared[r] * parts[(rows * kUsed + r) * dim + j];
      }
    }
  }
  constexpr std::size_t kGuard = 512;
  Device<float> d_weight(dim);
  Device<float> d_y(n);
  Device<float> d_hidden(n + kGuard);
  Device<float> d_want_hidden(n + kGuard);
  Device<float> d_normed(n + kGuard);
  Device<float> d_want(n + kGuard);
  Device<std::int8_t> d_codes(n + kGuard);
  Device<float> d_scales(n / 32 + kGuard);
  Device<float> d_parts(parts.size() + 1);
  Device<float> d_weights(weights.size());
  Device<float> d_shared(shared.size());
  d_weight.Put(weight);
  d_y.Put(y);
  d_want_hidden.Put(hidden);
  d_hidden.Put(hidden);
  if (experts)
    d_parts.Put(parts);
  d_weights.Put(weights);
  d_shared.Put(shared);
  Device<float> d_y_weight(dim);
  Device<float> d_y_normed(n);
  d_y_weight.Put(Rows(1, dim, 0.8F));
  if (used < 0)
    sh::LaunchBatchedRMSNorm(d_y.p, d_y_weight.p, d_y_normed.p, nullptr, rows,
                             dim, kYEps, s);
  sh::LaunchBatchedResidualAdd(d_want_hidden.p, used < 0 ? d_y_normed.p : d_y.p,
                               d_want_hidden.p, rows, dim, s);
  sh::LaunchBatchedRMSNorm(d_want_hidden.p, d_weight.p, d_want.p, nullptr, rows,
                           dim, kEps, s);
  std::vector<std::int8_t> want_codes;
  std::vector<float> want_scales;
  Codes(d_want.p, dim, rows, s, &want_codes, &want_scales);
  for (const bool coded : {true, false}) {
    d_hidden.Put(hidden);
    d_normed.Wipe();
    d_codes.Wipe();
    d_scales.Wipe();
    sh::NextRows next;
    if (experts) {
      next.parts = d_parts.p;
      next.weights = d_weights.p;
      next.shared = d_shared.p;
      next.used = used;
    } else {
      next.y = d_y.p;
      if (used < 0) {
        next.y_weight = d_y_weight.p;
        next.y_eps = kYEps;
      }
    }
    next.hidden = d_hidden.p;
    next.total = d_hidden.p;
    next.weight = d_weight.p;
    next.normed = d_normed.p;
    next.codes = coded ? d_codes.p : nullptr;
    next.scales = coded ? d_scales.p : nullptr;
    next.rows = rows;
    next.dim = dim;
    next.eps = kEps;
    sh::LaunchNextRows(next, s);
    CHECK_HIP(hipStreamSynchronize(s));
    const auto got_hidden = d_hidden.Get();
    const auto got = d_normed.Get();
    const auto codes = d_codes.Get();
    const auto scales = d_scales.Get();
    const bool ok =
        Same(got_hidden, d_want_hidden.Get(), n) && Untouched(got_hidden, n) &&
        Same(got, d_want.Get(), n) && Untouched(got, n) &&
        (coded ? Same(codes, want_codes, n) && Untouched(codes, n) &&
                     Same(scales, want_scales, n / 32) &&
                     Untouched(scales, n / 32)
               : Untouched(codes, 0) && Untouched(scales, 0));
    if (!ok) {
      std::printf(
          "%zu wide, %zu rows, experts %d, coded %d: hidden %d normed %d codes "
          "%d scales %d\n",
          dim, rows, used, coded, Same(got_hidden, d_want_hidden.Get(), n),
          Same(got, d_want.Get(), n), Same(codes, want_codes, n),
          Same(scales, want_scales, n / 32));
    }
    Expect(ok, "the same bits as separate launches");
  }
}

void CheckSwiGLU(std::size_t dim, std::size_t rows, hipStream_t s) {
  namespace sh = superroc::hip;
  const std::size_t n = rows * dim;
  constexpr std::size_t kGuard = 512;
  Device<float> gate(n);
  Device<float> up(n);
  Device<float> want(n + kGuard);
  Device<float> out(n + kGuard);
  Device<std::int8_t> codes(n + kGuard);
  Device<float> scales(n / 32 + kGuard);
  gate.Put(Rows(rows, dim, 4.F));
  up.Put(Rows(rows, dim, 2.F));
  sh::LaunchBatchedSwiGLUActivation(gate.p, up.p, want.p, nullptr, n, s);
  std::vector<std::int8_t> want_codes;
  std::vector<float> want_scales;
  Codes(want.p, dim, rows, s, &want_codes, &want_scales);
  sh::LaunchSwiGLUWithCodes(gate.p, up.p, out.p, codes.p, scales.p, n, s);
  CHECK_HIP(hipStreamSynchronize(s));
  Expect(Same(out.Get(), want.Get(), n) && Untouched(out.Get(), n) &&
             Same(codes.Get(), want_codes, n) && Untouched(codes.Get(), n) &&
             Same(scales.Get(), want_scales, n / 32) &&
             Untouched(scales.Get(), n / 32),
         "SwiGLU with codes");
}

// Microseconds of the launches between two matrices: apart and as one, the one
// with and without the codes.
void Bench(hipStream_t s) {
  namespace sh = superroc::hip;
  constexpr std::size_t kRows = 4;
  for (const std::size_t dim : {2048, 5120, 6656}) {
    for (const bool normed_first : {false, true}) {
      const std::size_t n = kRows * dim;
      Device<float> hidden(n), y(n), y_normed(n), weight(dim), y_weight(dim),
          normed(n), scales(n / 32);
      Device<std::int8_t> codes(n);
      hidden.Put(std::vector<float>(n, 0.F));
      y.Put(std::vector<float>(n, 1.F));
      weight.Put(std::vector<float>(dim, 1.F));
      y_weight.Put(std::vector<float>(dim, 1.F));
      double best[3] = {1e9, 1e9, 1e9};
      for (int round = 0; round < 27; ++round) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) {
          if (round % 3 == 0) {
            if (normed_first)
              sh::LaunchBatchedRMSNorm(y.p, y_weight.p, y_normed.p, nullptr,
                                       kRows, dim, 1e-6F, s);
            sh::LaunchBatchedResidualAdd(hidden.p, y.p, hidden.p, kRows, dim,
                                         s);
            sh::LaunchBatchedRMSNorm(hidden.p, weight.p, normed.p, nullptr,
                                     kRows, dim, 1e-6F, s);
            (void)superroc_fp4_quant_q8(normed.p, static_cast<int>(dim),
                                        SUPERROC_FP4_Q8_SLOT_FFN_X, s);
          } else {
            const bool coded = round % 3 == 1;
            sh::LaunchNextRows({.y = y.p,
                                .y_weight = normed_first ? y_weight.p : nullptr,
                                .y_eps = 1e-6F,
                                .hidden = hidden.p,
                                .total = hidden.p,
                                .weight = weight.p,
                                .normed = normed.p,
                                .codes = coded ? codes.p : nullptr,
                                .scales = coded ? scales.p : nullptr,
                                .rows = kRows,
                                .dim = dim},
                               s);
          }
        }
        CHECK_HIP(hipStreamSynchronize(s));
        const double us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - start)
                              .count() /
                          200;
        best[round % 3] = std::min(best[round % 3], us);
      }
      std::printf(
          "%zu wide, 4 rows, y %s: apart %.2f us, as one %.2f us, without "
          "codes %.2f us\n",
          dim, normed_first ? "normed" : "plain ", best[0], best[1], best[2]);
    }
  }
}

}  // namespace

int main() {
  hipStream_t s = nullptr;
  CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  int cases = 0;
  for (const std::size_t dim : {1024, 1536, 2048, 2304, 2560, 2816, 3072, 4096,
                                5120, 5376, 6144, 6656}) {
    for (const std::size_t rows : {1, 2, 3, 4, 5, 8, 17, 64}) {
      if (!superroc::hip::HasNextRows(rows, dim)) {
        Expect(false, "a kernel for every width here");
        continue;
      }
      Check(dim, rows, 0, s);
      Check(dim, rows, -1, s);
      cases += 2;
      if (dim == 2048 && rows <= 32) {
        for (int used = 4; used <= 8; ++used) {
          Check(dim, rows, used, s);
          ++cases;
        }
      }
    }
  }
  Expect(!superroc::hip::HasNextRows(65, 2048), "no more than 64 rows");
  Expect(!superroc::hip::HasNextRows(4, 2080), "no kernel, no launch");
  for (const std::size_t rows : {2, 3, 4, 7, 8}) {
    CheckSwiGLU(12288, rows, s);
    CheckSwiGLU(17408, rows, s);
    CheckSwiGLU(512, rows, s);
    cases += 3;
  }
  Bench(s);
  CHECK_HIP(hipStreamDestroy(s));
  std::printf("next rows: %d cases, %d failures\n", cases, failures);
  return failures == 0 ? 0 : 1;
}
