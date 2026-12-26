// LFM2 prompt attention for long contexts against a double-precision
// reference, beside the scalar fp32 kernel and the first matrix-unit kernel.
// Row counts and start positions cut the kernel's sizes (16 rows per wave, 64
// rows per block, 32 keys per buffer), the context ends inside a buffer, and
// the largest score keeps growing along the context, so the running softmax
// has to rescale often. Rows past the prompt must stay untouched.
// Exit 0 pass, 1 fail, 77 no HIP device.
// With "time ROWS START..." it prints the time of both matrix-unit kernels.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL lfm2_prompt_attention_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

using superroc::hip::Lfm2LaunchStatus;

constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kHeadDim = 64;
constexpr std::uint32_t kKv = kKvHeads * kHeadDim;
constexpr std::uint32_t kAttn = kHeads * kHeadDim;

void Must(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
              << "\n";
    std::exit(1);
  }
}

void Must(const Lfm2LaunchStatus& st, const char* what) {
  if (!st.ok) {
    std::cerr << "FAIL " << what << ": "
              << (st.error != nullptr ? st.error : "?") << "\n";
    std::exit(1);
  }
  Must(hipDeviceSynchronize(), what);
}

template<typename T>
T* Device(std::size_t n) {
  T* p = nullptr;
  Must(hipMalloc(&p, n * sizeof(T)), "malloc");
  return p;
}

template<typename T>
T* Device(const std::vector<T>& host) {
  T* p = Device<T>(host.size());
  Must(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "upload");
  return p;
}

std::uint16_t HalfBits(float x) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(x));
}
float HalfValue(std::uint16_t bits) {
  return static_cast<float>(std::bit_cast<_Float16>(bits));
}

using Launch = decltype(&superroc::hip::LaunchLfm2PromptAttention64);

double Milliseconds(Launch launch, const float* q, const std::uint16_t* k,
                    const std::uint16_t* v, float* out, std::uint32_t start,
                    std::uint32_t rows, std::uint32_t max_ctx, int launches) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < launches; ++i) {
    const Lfm2LaunchStatus st =
        launch(q, k, v, out, 0, start, rows, max_ctx, nullptr);
    if (!st.ok) {
      std::cerr << "FAIL launch " << st.error << "\n";
      std::exit(1);
    }
  }
  Must(hipDeviceSynchronize(), "sync");
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
             .count() /
         launches;
}

int Time(int argc, char** argv) {
  const auto rows = static_cast<std::uint32_t>(std::atoi(argv[2]));
  std::uint32_t deepest = 0;
  for (int i = 3; i < argc; ++i) {
    deepest = std::max(deepest, static_cast<std::uint32_t>(std::atoi(argv[i])));
  }
  const std::uint32_t max_ctx = deepest + rows;
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<std::uint16_t> noise(1U << 20U);
  for (auto& x : noise) {
    x = HalfBits(normal(rng));
  }
  std::vector<std::uint16_t> plane(static_cast<std::size_t>(max_ctx) * kKv);
  for (std::size_t i = 0; i < plane.size(); ++i) {
    plane[i] = noise[(i * 5U + i / noise.size()) % noise.size()];
  }
  std::vector<float> h_q(static_cast<std::size_t>(rows) * kAttn);
  for (float& x : h_q) {
    x = normal(rng);
  }
  const float* q = Device(h_q);
  const std::uint16_t* k = Device(plane);
  std::reverse(plane.begin(), plane.end());
  const std::uint16_t* v = Device(plane);
  float* out = Device<float>(h_q.size());
  for (int i = 3; i < argc; ++i) {
    const auto start = static_cast<std::uint32_t>(std::atoi(argv[i]));
    const double flop = 256.0 * kHeads * rows * (start + 0.5 * rows);
    const int launches = std::clamp(static_cast<int>(1.0e12 / flop), 2, 200);
    double best[2] = {1e9, 1e9};
    const Launch kernels[2] = {&superroc::hip::LaunchLfm2WmmaAttention64,
                               &superroc::hip::LaunchLfm2PromptAttention64};
    for (int round = 0; round < 6; ++round) {
      const int which = (round + 1) / 2 % 2;  // 0 1 1 0 0 1
      best[which] =
          std::min(best[which], Milliseconds(kernels[which], q, k, v, out,
                                             start, rows, max_ctx, launches));
    }
    std::printf(
        "time rows=%u start=%u launches=%d first=%.3f ms (%.1f TFLOP/s) "
        "long=%.3f ms (%.1f TFLOP/s) ratio=%.2f\n",
        rows, start, launches, best[0], flop / best[0] * 1e-9, best[1],
        flop / best[1] * 1e-9, best[0] / best[1]);
    std::fflush(stdout);
  }
  return 0;
}

// The attention in double precision. k and v are the cache values, first is
// the first cache row of the layer.
std::vector<double> Reference(const std::vector<float>& q_rows,
                              const std::vector<float>& k,
                              const std::vector<float>& v, std::uint32_t first,
                              std::uint32_t start, std::uint32_t rows) {
  std::vector<double> want(static_cast<std::size_t>(rows) * kAttn);
  const auto head = [&](std::uint32_t r, std::uint32_t h) {
    const std::size_t row = static_cast<std::size_t>(r) * kAttn +
                            static_cast<std::size_t>(h) * kHeadDim;
    const float* q = &q_rows[row];
    double* o = &want[row];
    const auto at = [&](std::uint32_t p) {
      return (static_cast<std::size_t>(first) + p) * kKv +
             static_cast<std::size_t>(h / (kHeads / kKvHeads)) * kHeadDim;
    };
    std::vector<double> score(start + r + 1);
    double best = -std::numeric_limits<double>::infinity();
    for (std::uint32_t p = 0; p < score.size(); ++p) {
      double dot = 0.0;
      for (std::uint32_t d = 0; d < kHeadDim; ++d) {
        dot += static_cast<double>(q[d]) * k[at(p) + d];
      }
      score[p] = dot * 0.125;
      best = std::max(best, score[p]);
    }
    double total = 0.0;
    for (std::uint32_t p = 0; p < score.size(); ++p) {
      const double w = std::exp(score[p] - best);
      total += w;
      for (std::uint32_t d = 0; d < kHeadDim; ++d) {
        o[d] += w * v[at(p) + d];
      }
    }
    for (std::uint32_t d = 0; d < kHeadDim; ++d) {
      o[d] /= total;
    }
  };
  std::vector<std::thread> workers;
  const std::uint32_t n =
      std::clamp(std::thread::hardware_concurrency(), 1U, kHeads);
  for (std::uint32_t t = 0; t < n; ++t) {
    workers.emplace_back([&, t] {
      for (std::uint32_t h = t; h < kHeads; h += n) {
        for (std::uint32_t r = 0; r < rows; ++r) {
          head(r, h);
        }
      }
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return want;
}

struct Error {
  double worst{0.0};
  double rms{0.0};
};

Error Compare(const std::vector<float>& got, const std::vector<double>& want) {
  Error e;
  double sum = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
    // A NaN must not pass a comparison.
    e.worst = std::isfinite(d) ? std::max(e.worst, d)
                               : std::numeric_limits<double>::infinity();
    sum += d * d;
    norm += want[i] * want[i];
    if (!std::isfinite(d)) {
      e.rms = e.worst;
      return e;
    }
  }
  e.rms = std::sqrt(sum / norm);
  return e;
}

}  // namespace

// Which kernel the two switches choose. An explicit 0 of the older one asks
// for the scalar kernel, as it did before the new kernel was there.
bool SwitchesHold() {
  const auto chosen = &superroc::hip::Lfm2PromptAttentionChosen;
  return chosen(nullptr, nullptr) && chosen(nullptr, "1") &&
         !chosen(nullptr, "0") && !chosen("0", nullptr) && !chosen("0", "1") &&
         chosen("1", "0") && chosen("1", nullptr);
}

int main(int argc, char** argv) {
  if (!SwitchesHold()) {
    std::cout << "FAIL the switches choose the wrong kernel\n";
    return 1;
  }
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "lfm2_prompt_attention_test");
  if (gate != 0) {
    return gate;
  }
  if (argc > 3 && std::string(argv[1]) == "time") {
    return Time(argc, argv);
  }

  // 4,103 positions: the context ends inside a buffer of 32 keys, and the
  // planes end with it, so a read past the last key would leave them.
  constexpr std::uint32_t kMaxCtx = 4103;
  constexpr std::uint32_t kLayers = 2;
  constexpr std::uint32_t kMaxRows = 700;
  const std::size_t plane = static_cast<std::size_t>(kMaxCtx) * kKv;
  std::mt19937 rng(20261223);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<std::uint16_t> h_k(plane * kLayers), h_v(plane * kLayers);
  std::vector<float> axis(kHeadDim);
  for (float& x : axis) {
    x = normal(rng);
  }
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    for (std::uint32_t p = 0; p < kMaxCtx; ++p) {
      // Keys lean ever more towards one direction, which every query shares.
      const float lean = 2.0F * static_cast<float>(p) / kMaxCtx;
      for (std::uint32_t i = 0; i < kKv; ++i) {
        const std::size_t at =
            (static_cast<std::size_t>(layer) * kMaxCtx + p) * kKv + i;
        h_k[at] = HalfBits(normal(rng) + lean * axis[i % kHeadDim]);
        h_v[at] = HalfBits(normal(rng));
      }
    }
  }
  std::vector<float> h_q(static_cast<std::size_t>(kMaxRows) * kAttn);
  for (std::size_t i = 0; i < h_q.size(); ++i) {
    h_q[i] = normal(rng) + 0.5F * axis[i % kHeadDim];
  }

  std::vector<float> k_wide(h_k.size()), v_wide(h_v.size());
  std::transform(h_k.begin(), h_k.end(), k_wide.begin(), HalfValue);
  std::transform(h_v.begin(), h_v.end(), v_wide.begin(), HalfValue);

  const std::uint16_t* d_k = Device(h_k);
  const std::uint16_t* d_v = Device(h_v);
  const float* d_q = Device(h_q);
  constexpr std::size_t kGuardRows = 80;
  const std::size_t out_n = (kMaxRows + kGuardRows) * std::size_t{kAttn};
  float* d_out = Device<float>(out_n);

  int failed = 0;
  int cases = 0;
  double worst_ratio = 0.0;
  const std::uint32_t kRows[] = {1, 2, 15, 16, 17, 33, 63, 64, 65, 128, 300};
  const std::uint32_t kStarts[] = {0, 1, 15, 17, 31, 32, 1000, kMaxCtx};
  for (const std::uint32_t rows : kRows) {
    for (const std::uint32_t start_in : kStarts) {
      // The last start puts the prompt's end at the end of the context.
      const std::uint32_t start =
          start_in == kMaxCtx ? kMaxCtx - rows : start_in;
      const std::uint32_t layer = (rows + start) & 1U;
      const std::size_t n = static_cast<std::size_t>(rows) * kAttn;
      const std::vector<double> want =
          Reference(h_q, k_wide, v_wide, layer * kMaxCtx, start, rows);
      const auto run = [&](auto&& launch, const char* what) {
        Must(hipMemsetD32(d_out, 0x7fc0beef, out_n), "fill");
        Must(launch(), what);
        std::vector<float> got(out_n);
        Must(hipMemcpy(got.data(), d_out, out_n * sizeof(float),
                       hipMemcpyDeviceToHost),
             "download");
        return got;
      };
      const auto scalar = run(
          [&] {
            return superroc::hip::LaunchLfm2PrefillAttentionF16(
                d_q, d_k, d_v, d_out, layer, start, rows, kMaxCtx, kHeads,
                kKvHeads, nullptr);
          },
          "scalar");
      const auto first = run(
          [&] {
            return superroc::hip::LaunchLfm2WmmaAttention64(
                d_q, d_k, d_v, d_out, layer, start, rows, kMaxCtx, nullptr);
          },
          "first");
      const auto got = run(
          [&] {
            return superroc::hip::LaunchLfm2PromptAttention64(
                d_q, d_k, d_v, d_out, layer, start, rows, kMaxCtx, nullptr);
          },
          "long");
      bool clean = true;
      for (std::size_t i = n; i < out_n; ++i) {
        clean = clean && std::bit_cast<std::uint32_t>(got[i]) == 0x7fc0beefU;
      }
      const Error es = Compare(scalar, want);
      const Error e1 = Compare(first, want);
      const Error e2 = Compare(got, want);
      // fp16 queries and weights: a few 1e-4 of the values. No worse than the
      // first kernel, with room for the luck of the rounding.
      const bool ok = clean && e2.worst <= 6e-3 && e2.rms <= 1e-3 &&
                      e2.rms <= 1.25 * e1.rms + 1e-5;
      worst_ratio = std::max(worst_ratio, OrInf(e2.rms / (e1.rms + 1e-5)));
      ++cases;
      if (!ok) {
        ++failed;
      }
      if (!ok || start_in == kMaxCtx) {
        std::printf(
            "%s rows=%u start=%u: rms scalar %.2e first %.2e long %.2e, "
            "worst first %.2e long %.2e, rows past the prompt %s\n",
            ok ? "PASS" : "FAIL", rows, start, es.rms, e1.rms, e2.rms, e1.worst,
            e2.worst, clean ? "untouched" : "WRITTEN");
      }
    }
  }
  // The bits of a row depend on nothing but its query and the keys and values
  // up to its own: not on a second launch, not on the place where the prompt
  // is cut into passes (a server cuts it finer while other requests run), and
  // not on what the cache holds after it.
  const auto cut = [&](std::uint32_t start,
                       const std::vector<std::uint32_t>& pieces) {
    Must(hipMemsetD32(d_out, 0x7fc0beef, out_n), "fill");
    std::uint32_t row = 0;
    for (const std::uint32_t rows : pieces) {
      const std::size_t at = static_cast<std::size_t>(row) * kAttn;
      Must(superroc::hip::LaunchLfm2PromptAttention64(
               d_q + at, d_k, d_v, d_out + at, 1, start + row, rows, kMaxCtx,
               nullptr),
           "piece");
      row += rows;
    }
    std::vector<float> got(static_cast<std::size_t>(row) * kAttn);
    Must(hipMemcpy(got.data(), d_out, got.size() * sizeof(float),
                   hipMemcpyDeviceToHost),
         "download");
    return got;
  };
  for (const std::uint32_t start : {0U, 1003U, kMaxCtx - kMaxRows}) {
    const std::vector<float> whole = cut(start, {kMaxRows});
    for (const auto& [what, pieces] :
         std::vector<std::pair<const char*, std::vector<std::uint32_t>>>{
             {"the same launch again", {kMaxRows}},
             {"cut at 512", {512, kMaxRows - 512}},
             {"cut at whole blocks", {64, 128, 448, 60}},
             {"cut anywhere", {1, 7, 64, 100, 128, 15, 17, 368}}}) {
      const std::vector<float> other = cut(start, pieces);
      std::size_t values = 0;
      double worst = 0.0;
      for (std::size_t i = 0; i < whole.size(); ++i) {
        const double d = std::fabs(static_cast<double>(whole[i]) - other[i]);
        worst = std::isfinite(d) ? std::max(worst, d)
                                 : std::numeric_limits<double>::infinity();
        values += std::bit_cast<std::uint32_t>(whole[i]) !=
                          std::bit_cast<std::uint32_t>(other[i])
                      ? 1U
                      : 0U;
      }
      const bool ok =
          other.size() == whole.size() && values == 0 && std::isfinite(worst);
      std::printf("%s start=%u %s: %zu of %zu values differ, largest %.2e\n",
                  ok ? "PASS" : "FAIL", start, what, values, whole.size(),
                  worst);
      failed += ok ? 0 : 1;
    }
  }
  // The first pass of a cut prompt runs before the rows after it have keys and
  // values. NaN there must not show.
  {
    constexpr std::uint32_t kStart = 1003;
    constexpr std::uint32_t kFirst = 512;
    const std::vector<float> whole = cut(kStart, {kMaxRows});
    const std::size_t from =
        (static_cast<std::size_t>(kMaxCtx) + kStart + kFirst) * kKv;
    std::fill(h_k.begin() + static_cast<std::ptrdiff_t>(from), h_k.end(),
              std::uint16_t{0x7e00});
    std::fill(h_v.begin() + static_cast<std::ptrdiff_t>(from), h_v.end(),
              std::uint16_t{0x7e00});
    const std::uint16_t* early_k = Device(h_k);
    const std::uint16_t* early_v = Device(h_v);
    Must(superroc::hip::LaunchLfm2PromptAttention64(
             d_q, early_k, early_v, d_out, 1, kStart, kFirst, kMaxCtx, nullptr),
         "first pass");
    std::vector<float> got(std::size_t{kFirst} * kAttn);
    Must(hipMemcpy(got.data(), d_out, got.size() * sizeof(float),
                   hipMemcpyDeviceToHost),
         "download");
    std::size_t values = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      values += std::bit_cast<std::uint32_t>(whole[i]) !=
                        std::bit_cast<std::uint32_t>(got[i])
                    ? 1U
                    : 0U;
    }
    std::printf(
        "%s first pass of 512 before the rows after it: %zu of %zu "
        "values differ\n",
        values == 0 ? "PASS" : "FAIL", values, got.size());
    failed += values == 0 ? 0 : 1;
  }
  const Lfm2LaunchStatus past = superroc::hip::LaunchLfm2PromptAttention64(
      d_q, d_k, d_v, d_out, 0, kMaxCtx - 1, 2, kMaxCtx, nullptr);
  if (past.ok) {
    std::cout << "FAIL a prompt past the context was accepted\n";
    ++failed;
  }
  std::printf(
      "%d cases, %d failed, largest rms ratio to the first kernel %.2f\n",
      cases, failed, worst_ratio);
  return failed == 0 ? 0 : 1;
}
#endif
