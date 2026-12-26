// The matrix-unit attention of decode and verification rows (head dim 256, half
// K/V): every row against the formula in double precision, a row alone against
// the same row in a pass bit for bit, over tile borders and the head shapes
// that use it. Needs no model file.
//
//   matrix_rows_attention_test                      the checks
//   matrix_rows_attention_test --bench [LENGTH...]  time of a launch, through
//   the
//       route that decoding takes (SUPERROC_ATTN_FOLDED=0 for the older
//       kernels)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/ops/attention.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

using superroc::test::OrInf;

constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kMaxRows = 8;

int g_fail = 0;

void Report(const std::string& name, bool pass, const std::string& what) {
  std::cout << (pass ? "PASS " : "FAIL ") << name << ": " << what << "\n";
  g_fail |= pass ? 0 : 1;
}

void Must(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::cerr << "FAIL hip " << what << ": " << hipGetErrorString(e) << "\n";
    std::exit(1);
  }
}

template<typename T>
T* Device(const std::vector<T>& v) {
  T* p = nullptr;
  Must(hipMalloc(&p, v.size() * sizeof(T)), "malloc");
  Must(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
       "copy");
  return p;
}

struct Shape {
  std::uint32_t heads;
  std::uint32_t kv;
};

struct Data {
  Shape shape;
  std::uint32_t context;
  std::size_t width;
  std::size_t kv_width;
  std::vector<float> q, gate, scratch;
  std::vector<_Float16> k, v;
  float *d_q, *d_gate, *d_out, *d_scratch;
  _Float16 *d_k, *d_v;

  Data(Shape s, std::uint32_t length)
      : shape(s),
        context(length),
        width(std::size_t{s.heads} * kDim),
        kv_width(std::size_t{s.kv} * kDim) {
    std::mt19937 rng(20261225);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    q.resize(width * kMaxRows);
    gate.resize(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] = 2.5F * normal(rng);
      gate[i] = 2.0F * normal(rng);
    }
    // One million drawn values, repeated at an odd step: enough for a test of
    // the reading order, and quick to fill.
    std::vector<_Float16> some(1U << 20U);
    for (_Float16& x : some) {
      x = static_cast<_Float16>(normal(rng));
    }
    const std::size_t n = kv_width * context;
    k.resize(n);
    v.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t turn = i / some.size();
      k[i] = some[(i * 5 + turn * 7919) % some.size()];
      v[i] = some[(i * 3 + turn * 104729 + 17) % some.size()];
    }
    scratch.assign(
        superroc::hip::detail::DecodeAttentionScratchElements(s.heads, kDim) *
            kMaxRows,
        0.0F);
    d_q = Device(q);
    d_gate = Device(gate);
    d_scratch = Device(scratch);
    d_out = Device(std::vector<float>(q.size(), 0.0F));
    d_k = Device(k);
    d_v = Device(v);
  }
  Data(const Data&) = delete;
  Data& operator=(const Data&) = delete;
  ~Data() {
    for (void* p : {static_cast<void*>(d_q), static_cast<void*>(d_gate),
                    static_cast<void*>(d_scratch), static_cast<void*>(d_out),
                    static_cast<void*>(d_k), static_cast<void*>(d_v)}) {
      (void)hipFree(p);
    }
  }

  [[nodiscard]] bool Rows(std::uint32_t start, std::uint32_t first,
                          std::uint32_t rows) const {
    return superroc::hip::LaunchQwenFoldedDecodeAttention(
        d_q + first * width, d_gate + first * width, d_k, d_v, d_out, 0,
        start + first, rows, context, shape.heads, shape.kv, kDim, nullptr,
        std::span<float>(d_scratch, scratch.size()));
  }

  [[nodiscard]] std::vector<float> Out(std::uint32_t rows) const {
    Must(hipDeviceSynchronize(), "sync");
    std::vector<float> out(width * rows);
    Must(hipMemcpy(out.data(), d_out, out.size() * sizeof(float),
                   hipMemcpyDeviceToHost),
         "read");
    return out;
  }

  /// Largest error of row `r` at `pos` against the formula, over the largest
  /// value of the row. Every fifth head: the sums are long.
  [[nodiscard]] double Error(const float* got, std::uint32_t pos,
                             std::uint32_t r) const {
    double worst = 0.0;
    double size = 0.0;
    std::vector<double> s(pos + 1);
    for (std::uint32_t h = r % 5; h < shape.heads; h += 5) {
      const std::size_t kv = std::size_t{h / (shape.heads / shape.kv)} * kDim;
      const float* qh = q.data() + r * width + std::size_t{h} * kDim;
      double top = -INFINITY;
      for (std::uint32_t t = 0; t <= pos; ++t) {
        const _Float16* kt = k.data() + t * kv_width + kv;
        double x = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          x += static_cast<double>(qh[d]) * static_cast<double>(kt[d]);
        }
        s[t] = x / 16.0;
        top = std::max(top, s[t]);
      }
      double sum = 0.0;
      std::vector<double> o(kDim, 0.0);
      for (std::uint32_t t = 0; t <= pos; ++t) {
        const double p = std::exp(s[t] - top);
        sum += p;
        const _Float16* vt = v.data() + t * kv_width + kv;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          o[d] += p * static_cast<double>(vt[d]);
        }
      }
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const std::size_t at = std::size_t{h} * kDim + d;
        const double want =
            o[d] / sum /
            (1.0 + std::exp(-static_cast<double>(gate[r * width + at])));
        worst = std::max(worst, OrInf(std::abs(want - got[at])));
        size = std::max(size, std::abs(want));
      }
    }
    return worst / size;
  }
};

void Check(const Data& data, std::uint32_t start, std::uint32_t rows,
           bool reference) {
  const std::string name =
      std::to_string(data.shape.heads) + "/" + std::to_string(data.shape.kv) +
      " start=" + std::to_string(start) + " rows=" + std::to_string(rows);
  if (!data.Rows(start, 0, rows)) {
    Report(name, false, "refused");
    return;
  }
  const std::vector<float> all = data.Out(rows);
  std::size_t differ = 0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    if (!data.Rows(start, r, 1)) {
      Report(name, false, "one row refused");
      return;
    }
    const std::vector<float> alone = data.Out(1);
    differ += std::memcmp(alone.data(), all.data() + r * data.width,
                          data.width * sizeof(float)) == 0
                  ? 0U
                  : 1U;
  }
  double worst = 0.0;
  if (reference) {
    for (const std::uint32_t r : {0U, rows - 1}) {
      worst = std::max(
          worst, OrInf(data.Error(all.data() + r * data.width, start + r, r)));
    }
  }
  char what[120];
  std::snprintf(what, sizeof(what), "%zu rows differ alone, error %.2e", differ,
                worst);
  Report(name, differ == 0 && worst < 1.5e-3, what);
}

int Bench(const std::vector<std::uint32_t>& lengths) {
  const std::uint32_t most = *std::max_element(lengths.begin(), lengths.end());
  for (const Shape s : {Shape{24, 4}, Shape{16, 2}, Shape{16, 4}}) {
    const Data data(s, most + kMaxRows);
    for (const std::uint32_t n : lengths) {
      std::printf("BENCH %u/%u length %6u:", s.heads, s.kv, n);
      for (const std::uint32_t rows : {1U, 2U, 3U, 5U, 8U}) {
        const auto go = [&] {
          superroc::hip::LaunchCausalDecodeAttention(
              data.d_q, data.d_gate, nullptr, nullptr, data.d_k, data.d_v,
              data.d_out, 0, n - 1, rows, data.context, s.heads, s.kv, kDim,
              nullptr, std::span<float>(data.d_scratch, data.scratch.size()));
        };
        go();
        Must(hipDeviceSynchronize(), "sync");
        constexpr int kTimes = 150;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kTimes; ++i) {
          go();
        }
        Must(hipDeviceSynchronize(), "sync");
        std::printf("  %u rows %6.1f us", rows,
                    std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t0)
                            .count() /
                        kTimes);
      }
      std::printf("\n");
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "no HIP device; skipping\n";
    return 77;
  }
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    std::vector<std::uint32_t> lengths;
    for (int i = 2; i < argc; ++i) {
      lengths.push_back(static_cast<std::uint32_t>(std::atoi(argv[i])));
    }
    if (lengths.empty()) {
      lengths = {1024, 2048, 4096, 8192, 32768};
    }
    return Bench(lengths);
  }
  for (const Shape s :
       {Shape{24, 4}, Shape{16, 2}, Shape{16, 4}, Shape{32, 2}}) {
    const Data data(s, 33000);
    const std::uint32_t most = 64 / (s.heads / s.kv);
    for (const std::uint32_t start : {1023U, 1024U, 1054U, 1055U, 5407U}) {
      for (std::uint32_t rows = 1; rows <= std::min(most, kMaxRows); ++rows) {
        Check(data, start, rows, rows == 1 || rows == 4);
      }
    }
    Check(data, 32766, 4, true);
    Check(data, 32996, 4, false);
  }
  std::cout << (g_fail == 0 ? "RESULT PASS\n" : "RESULT FAIL\n");
  return g_fail;
}
