// The matrix-unit attention of Flint and Muse Glimmer over the whole
// conversation (128 values a head, half K/V): every row against the formula in
// double precision, a row alone against the same row in a pass bit for bit,
// over tile and run borders. Needs no model file.
//
//   flint_matrix_rows_test                      the checks
//   flint_matrix_rows_test --bench [LENGTH...]  time of a launch
//   flint_matrix_rows_test --window=W --bench [LENGTH...]  of a window layer
//       (SUPERROC_FLINT_ATTN_MATRIX=0 for the older kernels)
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
#include <string>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

using superroc::test::OrInf;

constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kLayer = 1;  // of two: the first holds other keys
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
  std::vector<float> q, sinks;
  std::size_t scratch;
  std::vector<_Float16> k, v;
  float *d_q, *d_sinks, *d_out, *d_scratch;
  _Float16 *d_k, *d_v;
  std::uint32_t* d_pos;
  // A layer with a window, its planes a ring of `ring` positions or as long as
  // the conversation (0); the ring's copies and the entries a pass replaced.
  std::uint32_t window;
  std::uint32_t ring;
  _Float16* d_ring[4]{};  // k, v, old k, old v

  Data(Shape s, std::uint32_t length, std::uint32_t seen = 0,
       std::uint32_t ring_rows = 0)
      : shape(s),
        context(length),
        width(std::size_t{s.heads} * kDim),
        kv_width(std::size_t{s.kv} * kDim),
        window(seen),
        ring(ring_rows) {
    std::mt19937 rng(20261225);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    q.resize(width * kMaxRows);
    for (float& x : q) {
      x = 2.5F * normal(rng);
    }
    sinks.resize(s.heads);
    for (float& x : sinks) {
      x = 6.0F + normal(rng);
    }
    // One million drawn values, repeated at an odd step: enough for a test of
    // the reading order, and quick to fill.
    std::vector<_Float16> some(1U << 20U);
    for (_Float16& x : some) {
      x = static_cast<_Float16>(normal(rng));
    }
    const std::size_t n = kv_width * context * (kLayer + 1);
    k.resize(n);
    v.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t turn = i / some.size();
      k[i] = some[(i * 5 + turn * 7919) % some.size()];
      v[i] = some[(i * 3 + turn * 104729 + 17) % some.size()];
    }
    scratch = std::size_t{s.heads} * superroc::hip::kFlintAttnPartialSplits *
              (kDim + 2);
    d_q = Device(q);
    d_sinks = Device(sinks);
    d_scratch = Device(std::vector<float>(scratch, NAN));
    d_pos = Device(std::vector<std::uint32_t>(kMaxRows, 0U));
    d_out = Device(std::vector<float>(q.size(), 0.0F));
    d_k = Device(k);
    d_v = Device(v);
    for (int i = 0; i < 4 && ring != 0; ++i) {
      d_ring[i] = Device(std::vector<_Float16>(
          kv_width * (i < 2 ? ring : kMaxRows), _Float16{0}));
    }
  }
  Data(const Data&) = delete;
  Data& operator=(const Data&) = delete;
  ~Data() {
    for (void* p : {static_cast<void*>(d_q), static_cast<void*>(d_sinks),
                    static_cast<void*>(d_scratch), static_cast<void*>(d_out),
                    static_cast<void*>(d_k), static_cast<void*>(d_v),
                    static_cast<void*>(d_pos)}) {
      (void)hipFree(p);
    }
    for (_Float16* p : d_ring) {
      (void)hipFree(p);
    }
  }

  [[nodiscard]] std::uint32_t Oldest(std::uint32_t pos) const {
    return window != 0 && pos >= window ? pos + 1 - window : 0;
  }

  /// The ring as a pass of `rows` from `pos0` finds it: its own keys are
  /// written, those they replaced are in the copies, and what no row may use
  /// is NaN.
  void FillRing(std::uint32_t pos0, std::uint32_t rows) const {
    const std::uint32_t end = pos0 + rows;
    std::vector<_Float16> host[4];
    for (int i = 0; i < 4; ++i) {
      host[i].assign(kv_width * (i < 2 ? ring : kMaxRows), _Float16{NAN});
    }
    const auto put = [&](int to, std::uint32_t row, std::uint32_t key) {
      if (key < Oldest(pos0)) {
        return;
      }
      for (int i = 0; i < 2; ++i) {
        const auto& from = i == 0 ? k : v;
        std::memcpy(
            host[to + i].data() + row * kv_width,
            from.data() + (std::size_t{kLayer} * context + key) * kv_width,
            kv_width * sizeof(_Float16));
      }
    };
    for (std::uint32_t key = end > ring ? end - ring : 0; key < end; ++key) {
      put(0, key % ring, key);
    }
    for (std::uint32_t row = 0; row < rows; ++row) {
      if (pos0 + row >= ring) {
        put(2, row, pos0 + row - ring);
      }
    }
    for (int i = 0; i < 4; ++i) {
      Must(hipMemcpy(d_ring[i], host[i].data(),
                     host[i].size() * sizeof(_Float16), hipMemcpyHostToDevice),
           "ring");
    }
  }

  /// Rows start + first ... of a pass; one row takes the reply step's launch.
  [[nodiscard]] bool Rows(std::uint32_t start, std::uint32_t first,
                          std::uint32_t rows, bool with_sinks) const {
    std::vector<std::uint32_t> pos(rows);
    for (std::uint32_t r = 0; r < rows; ++r) {
      pos[r] = start + first + r;
    }
    Must(hipDeviceSynchronize(), "sync");
    Must(hipMemcpy(d_pos, pos.data(), rows * sizeof(std::uint32_t),
                   hipMemcpyHostToDevice),
         "positions");
    if (ring != 0) {
      FillRing(start + first, rows);
    }
    return Launch(first, rows, with_sinks, start + first);
  }

  [[nodiscard]] bool Launch(std::uint32_t first, std::uint32_t rows,
                            bool with_sinks, std::uint32_t pos0 = 0) const {
    const std::uint32_t splits = 64;
    const float* sink = with_sinks ? d_sinks : nullptr;
    const float* from = d_q + first * width;
    const _Float16* kp = ring != 0 ? d_ring[0] : d_k;
    const _Float16* vp = ring != 0 ? d_ring[1] : d_v;
    const std::uint32_t layer = ring != 0 ? 0 : kLayer;
    const std::uint32_t held = ring != 0 ? ring : context;
    if (rows == 1) {
      return superroc::hip::LaunchFlintDecodeAttentionF16(
                 from, kp, vp, d_out, layer, d_pos, window, held, shape.heads,
                 shape.kv, kDim, splits, d_scratch, sink, nullptr)
          .ok;
    }
    return superroc::hip::LaunchFlintDecodeAttentionF16Rows(
               from, kp, vp, d_out, layer, d_pos, rows, window, held,
               shape.heads, shape.kv, kDim, splits, d_scratch, sink, nullptr,
               d_ring[2], d_ring[3], ring != 0 ? pos0 : 0, ring != 0 ? rows : 0)
        .ok;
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
                             std::uint32_t r, bool with_sinks) const {
    double worst = 0.0;
    double size = 0.0;
    std::vector<double> s(pos + 1);
    for (std::uint32_t h = r % 5; h < shape.heads; h += 5) {
      const std::size_t kv = std::size_t{h / (shape.heads / shape.kv)} * kDim;
      const float* qh = q.data() + r * width + std::size_t{h} * kDim;
      double top = with_sinks ? sinks[h] : -INFINITY;
      for (std::uint32_t t = Oldest(pos); t <= pos; ++t) {
        const _Float16* kt =
            k.data() + (std::size_t{kLayer} * context + t) * kv_width + kv;
        double x = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          x += static_cast<double>(qh[d]) * static_cast<double>(kt[d]);
        }
        s[t] = x / std::sqrt(static_cast<double>(kDim));
        top = std::max(top, s[t]);
      }
      double sum = with_sinks ? std::exp(sinks[h] - top) : 0.0;
      std::vector<double> o(kDim, 0.0);
      for (std::uint32_t t = Oldest(pos); t <= pos; ++t) {
        const double p = std::exp(s[t] - top);
        sum += p;
        const _Float16* vt =
            v.data() + (std::size_t{kLayer} * context + t) * kv_width + kv;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          o[d] += p * static_cast<double>(vt[d]);
        }
      }
      for (std::uint32_t d = 0; d < kDim; ++d) {
        const std::size_t at = std::size_t{h} * kDim + d;
        const double want = o[d] / sum;
        worst = std::max(worst, OrInf(std::abs(want - got[at])));
        size = std::max(size, std::abs(want));
      }
    }
    return worst / size;
  }
};

void Check(const Data& data, std::uint32_t start, std::uint32_t rows,
           bool reference) {
  const bool with_sinks = rows % 2 == 0;
  const std::string name =
      std::to_string(data.shape.heads) + "/" + std::to_string(data.shape.kv) +
      (data.window == 0 ? "" : " window=" + std::to_string(data.window)) +
      (data.ring == 0 ? "" : " ring=" + std::to_string(data.ring)) +
      " start=" + std::to_string(start) + " rows=" + std::to_string(rows);
  if (!data.Rows(start, 0, rows, with_sinks)) {
    Report(name, false, "refused");
    return;
  }
  const std::vector<float> all = data.Out(rows);
  std::size_t differ = 0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    if (!data.Rows(start, r, 1, with_sinks)) {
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
      worst = std::max(worst, OrInf(data.Error(all.data() + r * data.width,
                                               start + r, r, with_sinks)));
    }
  }
  char what[120];
  std::snprintf(what, sizeof(what), "%zu rows differ alone, error %.2e", differ,
                worst);
  Report(name, differ == 0 && worst < 1.5e-3, what);
}

int Bench(const std::vector<std::uint32_t>& lengths, std::uint32_t window) {
  const std::uint32_t most = *std::max_element(lengths.begin(), lengths.end());
  for (const Shape s : {Shape{32, 4}, Shape{32, 2}, Shape{64, 4}}) {
    const Data data(s, most + kMaxRows, window);
    for (const std::uint32_t n : lengths) {
      std::printf("BENCH %u/%u length %6u:", s.heads, s.kv, n);
      for (const std::uint32_t rows : {1U, 2U, 3U, 4U, 8U}) {
        if (!data.Rows(n - 1, 0, rows, false)) {
          std::printf("  %u rows refused", rows);
          continue;
        }
        const auto go = [&] { (void)data.Launch(0, rows, false); };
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
  std::uint32_t window = 0;
  if (argc > 1 && std::string(argv[1]).starts_with("--window=")) {
    window = static_cast<std::uint32_t>(std::atoi(argv[1] + 9));
    ++argv;
    --argc;
  }
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    std::vector<std::uint32_t> lengths;
    for (int i = 2; i < argc; ++i) {
      lengths.push_back(static_cast<std::uint32_t>(std::atoi(argv[i])));
    }
    if (lengths.empty()) {
      lengths = {1024, 2048, 4096, 8192, 32768};
    }
    return Bench(lengths, window);
  }
  for (const Shape s : {Shape{32, 4}, Shape{64, 4}, Shape{16, 2}}) {
    const Data data(s, 33000);
    for (const std::uint32_t start :
         {0U, 14U, 15U, 16U, 126U, 1279U, 1407U, 5407U}) {
      for (std::uint32_t rows = 1; rows <= kMaxRows; ++rows) {
        Check(data, start, rows, rows != 3 && rows != 7);
      }
    }
    Check(data, 32766, 4, true);
    Check(data, 32992, 8, false);
  }
  struct Window {
    Shape shape;
    std::uint32_t window;
    std::uint32_t ring;
  };
  for (const Window& w :
       {Window{{32, 4}, 513, 0}, Window{{32, 2}, 1024, 1024},
        Window{{32, 2}, 1024, 1051}, Window{{64, 4}, 100, 128}}) {
    const Data data(w.shape, 5500, w.window, w.ring);
    for (const std::uint32_t start :
         {0U, 97U, 126U, 509U, 512U, 1020U, 1025U, 1050U, 2047U, 5407U}) {
      for (std::uint32_t rows = 1; rows <= kMaxRows; ++rows) {
        Check(data, start, rows, true);
      }
    }
  }
  std::cout << (g_fail == 0 ? "RESULT PASS\n" : "RESULT FAIL\n");
  return g_fail;
}
