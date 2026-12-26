// raon1_router_gemm_test — unit gate for the GEMM-scores router of the
// prompt pass (SUPERROC_RAON1_PF_ROUTER_BATCH=2): the one-multiply scores
// against a float64 CPU run and against mode 1's dots, the wave top-k
// against a CPU top-k on the same scores (byte for byte, ties included),
// and a per-launch micro-benchmark of mode 1 against GEMM + top-k.
//
// usage: raon1_router_gemm_test [bench]

#include "src/models/raon1/raon1_router_gemm.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_router_fused.hpp"
#include "src/models/raon1/raon1_router_batch.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

namespace qh = ::superroc::hip;
namespace rk = ::superroc::models::raon1::gpu;

int failures = 0;
long set_changed_rows = 0;
long order_changed_rows = 0;
long compared_rows = 0;

struct Dev {
  void* p = nullptr;
  Dev() = default;
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() {
    if (p != nullptr) {
      hipFree(p);
    }
  }
  void Alloc(std::size_t bytes) {
    if (hipMalloc(&p, bytes) != hipSuccess) {
      p = nullptr;
      std::fprintf(stderr, "hipMalloc %zu failed\n", bytes);
      std::exit(2);
    }
  }
};

struct Shape {
  std::uint32_t k;
  std::uint32_t n_expert;
  std::uint32_t n_used;
};

// Rows of random inputs; every seventh gate row is a copy of the row before
// it so the top-k meets ties, like the mode-1 unit test.
void Fill(std::vector<float>& x, std::vector<float>& gate,
          std::vector<float>& bias, std::uint32_t rows, const Shape& s,
          std::uint32_t seed, bool bf16) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ux(-1.5F, 1.5F);
  std::uniform_real_distribution<float> ug(-0.08F, 0.08F);
  std::uniform_real_distribution<float> ub(-0.02F, 0.02F);
  x.resize(static_cast<std::size_t>(rows) * s.k);
  gate.resize(static_cast<std::size_t>(s.n_expert) * s.k);
  bias.resize(s.n_expert);
  for (auto& v : x) {
    v = ux(rng);
  }
  for (std::uint32_t e = 0; e < s.n_expert; ++e) {
    float* row = gate.data() + static_cast<std::size_t>(e) * s.k;
    for (std::uint32_t i = 0; i < s.k; ++i) {
      row[i] = ug(rng);
    }
    if (e % 7 == 3 && e > 0) {
      std::memcpy(row, gate.data() + static_cast<std::size_t>(e - 1) * s.k,
                  s.k * sizeof(float));
    }
    bias[e] = ub(rng);
    if (e % 7 == 3 && e > 0) {
      bias[e] = bias[e - 1] + 0.001F;
    }
  }
  if (bf16) {
    for (auto& v : gate) {
      std::uint32_t bits;
      std::memcpy(&bits, &v, sizeof(bits));
      bits &= 0xffff0000u;
      std::memcpy(&v, &bits, sizeof(bits));
    }
  }
}

// Float64 scores in k-ascending order.
void RefScores64(const std::vector<float>& x, const std::vector<float>& gate,
                 std::vector<double>& ref, std::uint32_t rows, const Shape& s) {
  ref.resize(static_cast<std::size_t>(rows) * s.n_expert);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t e = 0; e < s.n_expert; ++e) {
      double acc = 0.0;
      for (std::uint32_t i = 0; i < s.k; ++i) {
        acc += static_cast<double>(x[static_cast<std::size_t>(r) * s.k + i]) *
               static_cast<double>(gate[static_cast<std::size_t>(e) * s.k + i]);
      }
      ref[static_cast<std::size_t>(r) * s.n_expert + e] = acc;
    }
  }
}

// The kernel's top-k on the same F32 scores: float sigmoid, strict greater,
// lowest id on a tie, u-ascending weight sum and scale.
void CpuTopK(const std::vector<float>& scores, const std::vector<float>& bias,
             std::vector<int>& ids, std::vector<float>& weights,
             std::uint32_t rows, const Shape& s) {
  ids.resize(static_cast<std::size_t>(rows) * s.n_used);
  weights.resize(static_cast<std::size_t>(rows) * s.n_used);
  std::vector<int> chosen(s.n_used);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t u = 0; u < s.n_used; ++u) {
      float best_sel = -3.402823466e+38F;
      int best = -1;
      for (std::uint32_t e = 0; e < s.n_expert; ++e) {
        bool taken = false;
        for (std::uint32_t v = 0; v < u; ++v) {
          if (chosen[v] == static_cast<int>(e)) {
            taken = true;
          }
        }
        if (taken) {
          continue;
        }
        const float sc = scores[static_cast<std::size_t>(r) * s.n_expert + e];
        const float p = 1.0F / (1.0F + std::exp(-sc));
        const float sel = p + bias[e];
        if (best < 0 || sel > best_sel ||
            (sel == best_sel && static_cast<int>(e) < best)) {
          best_sel = sel;
          best = static_cast<int>(e);
        }
      }
      chosen[u] = best;
    }
    float sum = 0.0F;
    for (std::uint32_t u = 0; u < s.n_used; ++u) {
      const float sc =
          scores[static_cast<std::size_t>(r) * s.n_expert + chosen[u]];
      const float p = 1.0F / (1.0F + std::exp(-sc));
      ids[static_cast<std::size_t>(r) * s.n_used + u] = chosen[u];
      weights[static_cast<std::size_t>(r) * s.n_used + u] = p;
      sum += p;
    }
    const float scale = 1.0F / (sum + 1e-20F);
    for (std::uint32_t u = 0; u < s.n_used; ++u) {
      weights[static_cast<std::size_t>(r) * s.n_used + u] *= scale;
    }
  }
}

bool Check(std::uint32_t rows, const Shape& s, std::uint32_t seed, bool bf16) {
  std::vector<float> hx, hgate, hbias;
  Fill(hx, hgate, hbias, rows, s, seed, bf16);
  std::vector<double> ref64;
  RefScores64(hx, hgate, ref64, rows, s);

  // w_b is router_batch's required weights out-arg; only its ids are read.
  Dev x, gate, bias, s_gemm, s_today, ids_b, w_b, ids_g, w_g;
  x.Alloc(hx.size() * sizeof(float));
  gate.Alloc(hgate.size() * sizeof(float));
  bias.Alloc(hbias.size() * sizeof(float));
  const std::size_t nscores = static_cast<std::size_t>(rows) * s.n_expert;
  s_gemm.Alloc(nscores * sizeof(float));
  s_today.Alloc(nscores * sizeof(float));
  const std::size_t nout = static_cast<std::size_t>(rows) * s.n_used;
  ids_b.Alloc(nout * sizeof(int));
  w_b.Alloc(nout * sizeof(float));
  ids_g.Alloc(nout * sizeof(int));
  w_g.Alloc(nout * sizeof(float));
  hipMemcpy(x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(gate.p, hgate.data(), hgate.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipMemcpy(bias.p, hbias.data(), hbias.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipStream_t stream = nullptr;

  bool ok = true;
  try {
    rk::router_gemm_scores(
        static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
        static_cast<float*>(s_gemm.p), rows, s.n_expert, s.k, stream);
    rk::router_scores_today(static_cast<const float*>(x.p),
                            static_cast<const float*>(gate.p),
                            static_cast<float*>(s_today.p), s.k, s.n_expert,
                            rows, s.k, s.n_expert, stream);
    rk::router_batch(
        static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
        static_cast<const float*>(bias.p), static_cast<int*>(ids_b.p),
        static_cast<float*>(w_b.p), s.k, s.n_expert, s.n_used, 1.0F, 1e-20F,
        rows, s.k, s.n_used, stream);
    rk::router_gemm_topk_pass(
        static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
        static_cast<const float*>(bias.p), static_cast<float*>(s_gemm.p),
        static_cast<int*>(ids_g.p), static_cast<float*>(w_g.p), s.k, s.n_expert,
        s.n_used, 1.0F, 1e-20F, rows, s.k, s.n_used, stream);
  } catch (const std::exception& e) {
    std::printf("FAIL k %u E %u K %u rows %u%s (throw: %s)\n", s.k, s.n_expert,
                s.n_used, rows, bf16 ? " bf16" : "", e.what());
    return false;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    std::printf("FAIL k %u E %u K %u rows %u%s (sync)\n", s.k, s.n_expert,
                s.n_used, rows, bf16 ? " bf16" : "");
    return false;
  }

  std::vector<float> h_gemm(nscores), h_today(nscores);
  std::vector<int> i_b(nout), i_g(nout), i_cpu;
  std::vector<float> w_gh(nout), w_cpu;
  hipMemcpy(h_gemm.data(), s_gemm.p, nscores * sizeof(float),
            hipMemcpyDeviceToHost);
  hipMemcpy(h_today.data(), s_today.p, nscores * sizeof(float),
            hipMemcpyDeviceToHost);
  hipMemcpy(i_b.data(), ids_b.p, nout * sizeof(int), hipMemcpyDeviceToHost);
  hipMemcpy(i_g.data(), ids_g.p, nout * sizeof(int), hipMemcpyDeviceToHost);
  hipMemcpy(w_gh.data(), w_g.p, nout * sizeof(float), hipMemcpyDeviceToHost);

  // Scores vs float64: max abs and L2-relative.
  double max_abs64 = 0.0, num = 0.0, den = 0.0;
  double max_abs_today = 0.0;
  for (std::size_t i = 0; i < nscores; ++i) {
    const double d64 = std::fabs(static_cast<double>(h_gemm[i]) - ref64[i]);
    // A NaN difference must fail the gate, not read as zero.
    max_abs64 = std::max(max_abs64, superroc::test::OrInf(d64));
    const double d = static_cast<double>(h_gemm[i]) - ref64[i];
    num += d * d;
    den += ref64[i] * ref64[i];
    max_abs_today =
        std::max(max_abs_today, superroc::test::OrInf(static_cast<double>(
                                    std::fabs(h_gemm[i] - h_today[i]))));
  }
  const double rel_l2 = std::sqrt(num) / std::sqrt(den);

  // Wave top-k vs the CPU top-k on the GPU's own scores: ids byte for byte
  // (the tie rule is exact on both sides); weights to 1e-6 (the host and
  // device expf can differ by one ulp, which the ids do not feel).
  CpuTopK(h_gemm, hbias, i_cpu, w_cpu, rows, s);
  std::size_t id_diff_cpu = 0;
  double w_max_abs_cpu = 0.0;
  for (std::size_t i = 0; i < nout; ++i) {
    if (i_cpu[i] != i_g[i]) {
      ++id_diff_cpu;
    }
    // A NaN difference must fail the gate, not read as zero.
    w_max_abs_cpu = std::max(
        w_max_abs_cpu, superroc::test::OrInf(
                           static_cast<double>(std::fabs(w_cpu[i] - w_gh[i]))));
  }

  // GEMM+top-k vs mode 1: rows whose top-k SET or order changed.
  long set_changed = 0, order_changed = 0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    std::vector<int> a(i_b.begin() + r * s.n_used,
                       i_b.begin() + (r + 1) * s.n_used);
    std::vector<int> b(i_g.begin() + r * s.n_used,
                       i_g.begin() + (r + 1) * s.n_used);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    if (a != b) {
      ++set_changed;
    } else {
      bool same_order = true;
      for (std::uint32_t u = 0; u < s.n_used; ++u) {
        if (i_b[r * s.n_used + u] != i_g[r * s.n_used + u]) {
          same_order = false;
        }
      }
      if (!same_order) {
        ++order_changed;
      }
    }
  }
  set_changed_rows += set_changed;
  order_changed_rows += order_changed;
  compared_rows += rows;

  ok = (rel_l2 <= 1e-6) && (max_abs64 <= 1e-3) && (max_abs_today <= 1e-3) &&
       (id_diff_cpu == 0) && (w_max_abs_cpu <= 1e-6);
  std::printf(
      "%s k %u E %u K %u rows %u%s: rel_l2 %.3g max_abs64 %.3g "
      "max_abs_today %.3g cpu_id %zu cpu_w_abs %.3g set %ld order %ld\n",
      ok ? "PASS" : "FAIL", s.k, s.n_expert, s.n_used, rows,
      bf16 ? " bf16" : "", rel_l2, max_abs64, max_abs_today, id_diff_cpu,
      w_max_abs_cpu, set_changed, order_changed);
  if (!ok && id_diff_cpu != 0) {
    for (std::size_t i = 0; i < nout; ++i) {
      if (i_cpu[i] != i_g[i]) {
        const std::uint32_t r = static_cast<std::uint32_t>(i / s.n_used);
        const std::uint32_t u = static_cast<std::uint32_t>(i % s.n_used);
        std::printf("  first id diff row %u slot %u: cpu %d gpu %d\n", r, u,
                    i_cpu[i], i_g[i]);
        break;
      }
    }
  }
  return ok;
}

void Bench(std::uint32_t rows) {
  const Shape s{2560, 128, 6};
  std::vector<float> hx, hgate, hbias;
  Fill(hx, hgate, hbias, rows, s, 7, true);
  Dev x, gate, bias, scores, ids, w;
  x.Alloc(hx.size() * sizeof(float));
  gate.Alloc(hgate.size() * sizeof(float));
  bias.Alloc(hbias.size() * sizeof(float));
  scores.Alloc(static_cast<std::size_t>(rows) * s.n_expert * sizeof(float));
  ids.Alloc(static_cast<std::size_t>(rows) * s.n_used * sizeof(int));
  w.Alloc(static_cast<std::size_t>(rows) * s.n_used * sizeof(float));
  hipMemcpy(x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(gate.p, hgate.data(), hgate.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipMemcpy(bias.p, hbias.data(), hbias.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipStream_t stream = nullptr;
  const int reps = 20;
  double us_old = 0.0, us_gemm = 0.0, us_topk = 0.0;
  for (int arm = 0; arm < 3; ++arm) {
    for (int i = 0; i < 3; ++i) {
      if (arm == 0) {
        rk::router_batch(
            static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
            static_cast<const float*>(bias.p), static_cast<int*>(ids.p),
            static_cast<float*>(w.p), s.k, s.n_expert, s.n_used, 1.0F, 1e-20F,
            rows, s.k, s.n_used, stream);
      } else if (arm == 1) {
        rk::router_gemm_scores(
            static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
            static_cast<float*>(scores.p), rows, s.n_expert, s.k, stream);
      } else {
        rk::router_gemm_topk(static_cast<const float*>(scores.p),
                             static_cast<const float*>(bias.p),
                             static_cast<int*>(ids.p), static_cast<float*>(w.p),
                             s.n_expert, s.n_used, 1.0F, 1e-20F, rows,
                             s.n_expert, s.n_used, stream);
      }
    }
    hipStreamSynchronize(stream);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
      if (arm == 0) {
        rk::router_batch(
            static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
            static_cast<const float*>(bias.p), static_cast<int*>(ids.p),
            static_cast<float*>(w.p), s.k, s.n_expert, s.n_used, 1.0F, 1e-20F,
            rows, s.k, s.n_used, stream);
      } else if (arm == 1) {
        rk::router_gemm_scores(
            static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
            static_cast<float*>(scores.p), rows, s.n_expert, s.k, stream);
      } else {
        rk::router_gemm_topk(static_cast<const float*>(scores.p),
                             static_cast<const float*>(bias.p),
                             static_cast<int*>(ids.p), static_cast<float*>(w.p),
                             s.n_expert, s.n_used, 1.0F, 1e-20F, rows,
                             s.n_expert, s.n_used, stream);
      }
    }
    hipStreamSynchronize(stream);
    const auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
    if (arm == 0) {
      us_old = us;
    } else if (arm == 1) {
      us_gemm = us;
    } else {
      us_topk = us;
    }
  }
  std::printf("BENCH rows %u: old %.1f us, new GEMM %.1f us + top-k %.1f us\n",
              rows, us_old, us_gemm, us_topk);
}

}  // namespace

int main(int argc, char** argv) {
  if (hipFree(nullptr) != hipSuccess) {
    std::printf("NO_DEVICE\n");
    return 2;
  }
  // No BF16 shadows in this process: Inkling2Bf16Shadow's cache is keyed by
  // device pointer and survives hipFree, so a recycled test address with the
  // same size but new content would read a stale shadow. Production weights
  // are never freed and never hit that; the test's F32 path keeps mode 1's
  // exact arithmetic either way.
  setenv("SUPERROC_INK_BF16", "0", 1);
  const std::vector<Shape> shapes = {{2560, 128, 6},
                                     {2560, 100, 6},
                                     {1024, 64, 4},
                                     {2048, 129, 6},
                                     {2560, 7, 6}};
  const std::vector<std::uint32_t> row_counts = {1, 5, 64, 395, 512};
  int checks = 0;
  for (const Shape& s : shapes) {
    for (std::uint32_t rows : row_counts) {
      if (!Check(rows, s, 1000 + checks, (checks % 2) == 1)) {
        ++failures;
      }
      ++checks;
    }
  }
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    Bench(512);
    Bench(395);
  }
  std::printf(
      "ROUTER_GEMM_UNIT %s (%d checks, %d failures; rows compared %ld, set "
      "changed %ld, order-only changed %ld)\n",
      failures == 0 ? "ALL PASS" : "FAIL", checks, failures, compared_rows,
      set_changed_rows, order_changed_rows);
  return failures == 0 ? 0 : 1;
}
