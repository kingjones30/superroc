// scale_search_test — SPEC-FQ1 part 2 exactness, SPEC-FQ2 hardening.
//
// 8M random blocks per case (normal, heavy-tailed, tiny 1e-30, huge 1e30),
// plus NaN / infinity / all-zero / one-non-zero / ties and two fixed FQ2
// regression blocks; weighted and not, n = 16 and 32: vector result == scalar
// result for every block, for EACH path the processor has (scalar, AVX2,
// AVX-512F), forced one at a time via x86::ForcedPath so one invocation
// covers them all. Also checks BestCodes32 and PrepareMseWeights byte
// equality. Prints one line per path: path=N cases=... mismatches=0.
//
// Making a block and its scalar result takes most of the time, so both are
// made once and every vector path is checked against them. Path 0 calls the
// scalar functions themselves; it can only go wrong in the dispatch, and runs
// on every 16th block.
//
// Usage: scale_search_test [--path=N] (no binary needed; runs in-process).
// Default runs every path the processor has; --path=N runs just that one.

#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#define SUPERROC_QUANT_PATH_PER_THREAD
#include "rocmfp4_encode.hpp"
#include "scale_search_x86.hpp"

namespace gqt = superroc::quant_tool;

namespace {

constexpr int kBlocks = 8000000;
// Each part has its own random numbers, so the blocks do not depend on the
// number of threads.
constexpr int kParts = 100;
constexpr int kPartBlocks = kBlocks / kParts;
static_assert(kPartBlocks * kParts == kBlocks);
constexpr int kDispatchEvery = 16;  // blocks between two checks of path 0

std::uint64_t RngNext(std::uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}
float RngFloat(std::uint64_t& s) {
  // uniform in [-1, 1]
  return (float)((double)RngNext(s) / (double)UINT64_MAX * 2.0 - 1.0);
}

void GenBlock(float* x, int n, int dist, std::uint64_t& s) {
  for (int i = 0; i < n; ++i) {
    float v = 0;
    if (dist == 0) {  // normal-ish (sum of 6 uniforms)
      double a = 0;
      for (int k = 0; k < 6; ++k)
        a += RngFloat(s);
      v = (float)(a / 2.0);
    } else if (dist == 1) {                 // heavy-tailed
      int e = (int)(RngNext(s) % 21) - 10;  // 2^-10 .. 2^10
      v = RngFloat(s) * ldexpf(1.0f, e * 2);
    } else if (dist == 2) {  // tiny 1e-30
      double a = 0;
      for (int k = 0; k < 6; ++k)
        a += RngFloat(s);
      v = (float)(a / 2.0 * 1e-30);
    } else {  // huge 1e30
      double a = 0;
      for (int k = 0; k < 6; ++k)
        a += RngFloat(s);
      v = (float)(a / 2.0 * 1e30);
      if (!std::isfinite(v))
        v = 1e30f;
    }
    // sprinkle NaN / Inf rarely (covers NaN/inf cases in every distribution)
    std::uint64_t r = RngNext(s);
    if ((r % 1000003ULL) == 0)
      v = std::numeric_limits<float>::quiet_NaN();
    else if ((r % 1000033ULL) == 0)
      v = (r & 1) ? std::numeric_limits<float>::infinity()
                  : -std::numeric_limits<float>::infinity();
    x[i] = v;
  }
}

void GenWeights(float* w, int n, std::uint64_t& s) {
  for (int i = 0; i < n; ++i) {
    std::uint64_t r = RngNext(s);
    if ((r % 17ULL) == 0)
      w[i] = 0.0f;
    else
      w[i] = (float)(0.1 + (double)(r % 1000) / 500.0);
  }
}

void Expect(bool c, const std::string& m) {
  if (!c) {
    std::cerr << "FAIL: " << m << "\n";
    std::exit(1);
  }
}

// First mismatching block (filled once, then printed after join).
struct FirstMismatch {
  bool have = false;
  int path = 0;
  int kind = 0;  // 0 = scale, 1 = prep weights, 2 = prep guard
  int dist = 0;
  bool weighted = false;
  int n = 0;
  std::vector<float> x, w, ms, ms2;
  std::uint8_t e_scalar = 0, e_vector = 0;
  float sigma2 = 0, ma1 = 0, maw1 = 0, ma2 = 0, maw2 = 0;
  bool f1 = false, f2 = false;
  int prep_idx = -1;
};
static FirstMismatch g_first;
static std::mutex g_first_mu;
static void SaveFirst(int dist, bool weighted, int n, const float* x,
                      const float* w, const float* ms, const float* ms2,
                      std::uint8_t e1, std::uint8_t e2) {
  std::lock_guard<std::mutex> lk(g_first_mu);
  if (g_first.have)
    return;
  g_first.have = true;
  g_first.path = gqt::x86::Path();
  g_first.dist = dist;
  g_first.weighted = weighted;
  g_first.n = n;
  g_first.x.assign(x, x + n);
  if (weighted && w)
    g_first.w.assign(w, w + n);
  if (weighted && ms)
    g_first.ms.assign(ms, ms + n);
  if (weighted && ms2)
    g_first.ms2.assign(ms2, ms2 + n);
  g_first.e_scalar = e1;
  g_first.e_vector = e2;
}
static void SavePrep(int dist, int n, const float* x, const float* w,
                     const float* ms, const float* ms2, int kind, int idx,
                     float sigma2, float ma1, float maw1, float ma2, float maw2,
                     bool f1, bool f2) {
  std::lock_guard<std::mutex> lk(g_first_mu);
  if (g_first.have)
    return;
  g_first.have = true;
  g_first.path = gqt::x86::Path();
  g_first.kind = kind;
  g_first.dist = dist;
  g_first.weighted = true;
  g_first.n = n;
  g_first.x.assign(x, x + n);
  g_first.w.assign(w, w + n);
  g_first.ms.assign(ms, ms + n);
  g_first.ms2.assign(ms2, ms2 + n);
  g_first.prep_idx = idx;
  g_first.sigma2 = sigma2;
  g_first.ma1 = ma1;
  g_first.maw1 = maw1;
  g_first.ma2 = ma2;
  g_first.maw2 = maw2;
  g_first.f1 = f1;
  g_first.f2 = f2;
}

// True for a block of finite values so small that every square is zero in F32.
// Each scale then rounds all values to code 0 with an error of zero, and the
// search returns the lowest one, kLowestScale. The scalar search tries all 126
// scales to find that out, which took half of this test's time. So it runs only
// on every kDispatchEvery-th of these blocks and has to give the same answer;
// the vector paths still run on all of them.
constexpr std::uint8_t kLowestScale = 1;
bool SquaresVanish(const float* x, int n, float max_abs) {
  if (!(max_abs > 0.0f && max_abs < 1e-23f))
    return false;
  for (int i = 0; i < n; ++i)
    if (x[i] != x[i])
      return false;
  return true;
}

// One case: dist 0..3, weighted?, n, on every path in `paths`.
void RunCase(int dist, bool weighted, int n, const std::vector<int>& paths,
             int nthreads) {
  std::atomic<long long> mism{0};
  std::atomic<long long> done[3] = {};
  std::atomic<int> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < nthreads; ++t) {
    th.emplace_back([&]() {
      std::vector<float> x(n), w(n), ms(n), ms2(n);
      std::uint8_t codes1[32], codes2[32];
      long long local = 0;
      long long checked[3] = {};
      std::uint64_t s = 0;
      for (int b = 0;; ++b) {
        if (b % kPartBlocks == 0) {
          const int part = next++;
          if (part >= kParts)
            break;
          s = 0x9e3779b97f4a7c15ULL ^
              (std::uint64_t)(part * 0x9e3779b9ULL + dist * 131ULL +
                              (weighted ? 17ULL : 0ULL) +
                              (std::uint64_t)n * 7919ULL);
        }
        const bool dispatch = b % kDispatchEvery == 0;
        const auto skip = [&](int path) { return path == 0 && !dispatch; };
        GenBlock(x.data(), n, dist, s);
        float max_abs = 0;
        for (int i = 0; i < n; ++i) {
          float ax = x[i] < 0 ? -x[i] : x[i];
          if (ax > max_abs)
            max_abs = ax;
        }
        const bool vanish = SquaresVanish(x.data(), n, max_abs);
        const auto reference = [&](auto&& search) {
          if (!vanish)
            return search();
          if (dispatch && search() != kLowestScale) {
            ++local;
            SaveFirst(dist, weighted, n, x.data(), nullptr, nullptr, nullptr,
                      search(), kLowestScale);
          }
          return kLowestScale;
        };
        if (!weighted) {
          const bool in_range =
              (max_abs > 0.0f) && (max_abs == max_abs) && max_abs <= 1e38f;
          const std::uint8_t e1 =
              in_range ? reference([&] {
                return gqt::ChooseScaleExhaustive(x.data(), n, max_abs);
              })
                       : gqt::ChooseScale(x.data(), n, max_abs);
          const float inv1 = e1 ? 1.0f / gqt::ScaleFromByte(e1) : 0.0f;
          if (n == 32) {
            for (int i = 0; i < 32; ++i)
              codes1[i] = gqt::BestIndexScaled(x[i], inv1);
          }
          for (int path : paths) {
            if (skip(path))
              continue;
            gqt::x86::ForcedPath() = path;
            ++checked[path];
            const std::uint8_t e2 =
                in_range ? gqt::ChooseScaleExhaustiveFast(x.data(), n, max_abs)
                         : gqt::ChooseScaleFast(x.data(), n, max_abs);
            if (e1 != e2) {
              ++local;
              SaveFirst(dist, weighted, n, x.data(), nullptr, nullptr, nullptr,
                        e1, e2);
            }
            // BestCodes32 byte equality (n == 32 only).
            if (n == 32) {
              gqt::BestCodes32Fast(x.data(), inv1, codes2);
              if (std::memcmp(codes1, codes2, 32) != 0)
                ++local;
            }
          }
        } else {
          GenWeights(w.data(), n, s);
          float sigma2 = 0;
          for (int i = 0; i < n; ++i)
            sigma2 += x[i] * x[i];
          sigma2 /= (float)n;
          float ma1, maw1;
          bool f1;
          gqt::PrepareMseWeights(x.data(), n, w.data(), sigma2, ms.data(), ma1,
                                 maw1, f1);
          const bool in_range = (ma1 > 0.0f) && (ma1 == ma1) && ma1 <= 1e38f;
          bool u1 = false;
          const std::uint8_t e1 =
              in_range ? reference([&] {
                return gqt::ChooseScaleExhaustiveWeighted(x.data(), ms.data(),
                                                          n, ma1, maw1);
              })
                       : gqt::ChooseScaleWeightedEx(x.data(), n, w.data(),
                                                    sigma2, nullptr, u1);
          for (int path : paths) {
            if (skip(path))
              continue;
            gqt::x86::ForcedPath() = path;
            ++checked[path];
            float ma2, maw2;
            bool f2;
            gqt::PrepareMseWeightsFast(x.data(), n, w.data(), sigma2,
                                       ms2.data(), ma2, maw2, f2);
            for (int i = 0; i < n; ++i) {
              bool b1 = ms[i] != ms[i], b2 = ms2[i] != ms2[i];
              if (b1 && b2)
                continue;  // both NaN (payload may differ) -> same outcome
              if (std::memcmp(&ms[i], &ms2[i], 4) != 0) {
                ++local;
                SavePrep(dist, n, x.data(), w.data(), ms.data(), ms2.data(), 1,
                         i, sigma2, ma1, maw1, ma2, maw2, f1, f2);
                break;
              }
            }
            {
              bool b1 = ma1 != ma1, b2 = ma2 != ma2;
              bool c1 = maw1 != maw1, c2 = maw2 != maw2;
              bool ok = ((b1 && b2) || ma1 == ma2) &&
                        ((c1 && c2) || maw1 == maw2) && f1 == f2;
              if (!ok) {
                ++local;
                SavePrep(dist, n, x.data(), w.data(), ms.data(), ms2.data(), 2,
                         -1, sigma2, ma1, maw1, ma2, maw2, f1, f2);
              }
            }
            std::uint8_t e2 = 0;
            if (in_range) {
              e2 = gqt::ChooseScaleExhaustiveWeightedFast(x.data(), ms2.data(),
                                                          n, ma2, maw2);
            } else {
              // fast path via same prepared weights is covered above; here just
              // check guard equality
              bool u2;
              e2 = gqt::ChooseScaleWeightedExFast(x.data(), n, w.data(), sigma2,
                                                  nullptr, u2);
              if (u1 != u2)
                ++local;
            }
            if (e1 != e2) {
              ++local;
              SaveFirst(dist, weighted, n, x.data(), w.data(), ms.data(),
                        ms2.data(), e1, e2);
            }
          }
        }
      }
      mism.fetch_add(local);
      for (int p = 0; p < 3; ++p)
        done[p].fetch_add(checked[p]);
    });
  }
  for (auto& t : th)
    t.join();
  if (mism.load() != 0) {
    std::lock_guard<std::mutex> lk(g_first_mu);
    if (g_first.have) {
      const int p = g_first.path;
      std::printf("FIRST_MISMATCH kind=%d dist=%d w=%d n=%d path=%d\n",
                  g_first.kind, g_first.dist, g_first.weighted ? 1 : 0,
                  g_first.n, p);
      if (g_first.kind != 0) {
        std::printf(
            "prep_idx=%d sigma2=%a ma1=%a maw1=%a ma2=%a maw2=%a f1=%d f2=%d\n",
            g_first.prep_idx, (double)g_first.sigma2, (double)g_first.ma1,
            (double)g_first.maw1, (double)g_first.ma2, (double)g_first.maw2,
            (int)g_first.f1, (int)g_first.f2);
      }
      for (int i = 0; i < g_first.n; ++i)
        std::printf("x[%d]=%a\n", i, (double)g_first.x[i]);
      if (g_first.weighted) {
        for (int i = 0; i < g_first.n; ++i)
          std::printf("w[%d]=%a\n", i, (double)g_first.w[i]);
        for (int i = 0; i < g_first.n; ++i)
          std::printf("ms[%d]=%a\n", i, (double)g_first.ms[i]);
        for (int i = 0; i < g_first.n; ++i)
          std::printf("ms2[%d]=%a\n", i, (double)g_first.ms2[i]);
      }
      if (g_first.kind != 0) {
        std::fflush(stdout);
      } else {
        std::printf("e_scalar=%d e_vector=%d\n", (int)g_first.e_scalar,
                    (int)g_first.e_vector);
        for (int k = 0; k < 2; ++k) {
          const int e = k ? (int)g_first.e_vector : (int)g_first.e_scalar;
          const float sh = gqt::ScaleFromByte((std::uint8_t)e);
          const float inv = sh ? 1.0f / sh : 0.0f;
          float serr = 0, appr = 0;
          if (!g_first.weighted) {
            serr =
                gqt::BlockMseForScale(g_first.x.data(), g_first.n, e, 3.0e38f);
#if defined(__x86_64__) || defined(__i386__)
            if (p == 2)
              appr = gqt::x86::ApproxErrAvx512(g_first.x.data(), g_first.n, sh,
                                               inv, 3.0e38f * 1.0001f);
            else if (p == 1)
              appr = gqt::x86::ApproxErrAvx2(g_first.x.data(), g_first.n, sh,
                                             inv, 3.0e38f * 1.0001f);
            else
              appr = serr;
#else
            appr = serr;
#endif
          } else {
            serr = gqt::BlockMseForScaleWeighted(
                g_first.x.data(), g_first.ms.data(), g_first.n, e, 3.0e38f);
#if defined(__x86_64__) || defined(__i386__)
            if (p == 2)
              appr = gqt::x86::ApproxErrWeightedAvx512(
                  g_first.x.data(), g_first.ms2.data(), g_first.n, sh, inv,
                  3.0e38f * 1.0001f);
            else if (p == 1)
              appr = gqt::x86::ApproxErrWeightedAvx2(
                  g_first.x.data(), g_first.ms2.data(), g_first.n, sh, inv,
                  3.0e38f * 1.0001f);
            else
              appr = serr;
#else
            appr = serr;
#endif
          }
          std::printf("e=%d sh=%a inv=%a scalar_err=%a approx=%a\n", e,
                      (double)sh, (double)inv, (double)serr, (double)appr);
        }
        std::fflush(stdout);
      }
    }
  }
  Expect(mism.load() == 0, "mismatch dist=" + std::to_string(dist) +
                               " w=" + (weighted ? "1" : "0") +
                               " n=" + std::to_string(n));
  for (int path : paths) {
    std::cout << "case dist=" << dist << " weighted=" << weighted << " n=" << n
              << " blocks=" << done[path].load() << " OK (path=" << path
              << ")\n";
  }
}

void RunEdges() {
  // all zero, one non-zero, ties, NaN/Inf specifics (small counts, exact).
  float x[32] = {0};
  for (int n : {16, 32}) {
    std::uint8_t e1 = gqt::ChooseScale(x, n, 0.0f);
    std::uint8_t e2 = gqt::ChooseScaleFast(x, n, 0.0f);
    Expect(e1 == e2, "all-zero");
    std::uint8_t c1[32], c2[32];
    for (int i = 0; i < 32; ++i)
      c1[i] = gqt::BestIndexScaled(x[i], 0.0f);
    gqt::BestCodes32Fast(x, 0.0f, c2);
    Expect(std::memcmp(c1, c2, 32) == 0, "all-zero codes");
  }
  // one non-zero at each position / value
  for (int pos : {0, 1, 15, 16, 31}) {
    for (float v : {1.0f, -1.0f, 1e-30f, 1e30f}) {
      float y[32] = {0};
      y[pos] = v;
      for (int n : {16, 32}) {
        if (pos >= n)
          continue;
        float ma = v < 0 ? -v : v;
        std::uint8_t e1 = gqt::ChooseScale(y, n, ma);
        std::uint8_t e2 = gqt::ChooseScaleFast(y, n, ma);
        Expect(e1 == e2, "one-nonzero");
      }
    }
  }
  // NaN / Inf blocks
  for (int k = 0; k < 1000; ++k) {
    float y[32];
    for (int i = 0; i < 32; ++i)
      y[i] = (float)(k + i) * 0.01f;
    y[k % 32] = std::numeric_limits<float>::quiet_NaN();
    y[(k + 7) % 32] = (k & 1) ? std::numeric_limits<float>::infinity()
                              : -std::numeric_limits<float>::infinity();
    for (int n : {16, 32}) {
      float ma = 0;
      for (int i = 0; i < n; ++i) {
        float ax = y[i] < 0 ? -y[i] : y[i];
        if (ax > ma)
          ma = ax;
      }
      std::uint8_t e1 = gqt::ChooseScale(y, n, ma);
      std::uint8_t e2 = gqt::ChooseScaleFast(y, n, ma);
      Expect(e1 == e2, "nan-inf");
    }
  }
  // ties: symmetric blocks run through both paths (tie rule keeps smaller e).
  for (int k = 0; k < 200000; ++k) {
    float y[32];
    std::uint64_t s = 12345ULL + (std::uint64_t)k * 987654321ULL;
    for (int i = 0; i < 32; ++i)
      y[i] = RngFloat(s) * 0.5f;
    for (int n : {16, 32}) {
      float ma = 0;
      for (int i = 0; i < n; ++i) {
        float ax = y[i] < 0 ? -y[i] : y[i];
        if (ax > ma)
          ma = ax;
      }
      if (!(ma > 0) || !(ma == ma))
        continue;
      std::uint8_t e1 = gqt::ChooseScaleExhaustive(y, n, ma);
      std::uint8_t e2 = gqt::ChooseScaleExhaustiveFast(y, n, ma);
      Expect(e1 == e2, "tie");
    }
  }
  std::cout << "edge cases OK (path=" << gqt::x86::Path() << ")\n";
}

// Paths this processor can execute (scalar always; vector ones by cpuid).
std::vector<int> AvailablePaths() {
  std::vector<int> v;
  v.push_back(0);
#if defined(__x86_64__) || defined(__i386__)
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx2"))
    v.push_back(1);
  if (__builtin_cpu_supports("avx512f"))
    v.push_back(2);
#endif
  return v;
}

// FQ2 fixed regression: the first AVX-512 mismatching blocks. Block A is an
// unweighted near-tie (scalar picks 45; the FMA-contracted exact sum picked
// 42). Block B is a weighted block whose prepared weight differed by 2 ulp
// (backend fused add(mul) to VFMADD inside the AVX-512 prep).
void RunRegression() {
  static const float kA[16] = {
      -0x1.06bd34p-1f, 0x1.9140cp-3f,   -0x1.1c1fd6p+0f, 0x1.d7dc18p-6f,
      0x1.70725ap-3f,  0x1.746bb8p-2f,  0x1.37e4d6p+0f,  -0x1.74d2a2p-4f,
      -0x1.5327dcp-1f, -0x1.4ac43ep+0f, 0x1.97240ep+0f,  -0x1.53c3fep-1f,
      -0x1.76ca68p-1f, -0x1.4fd96cp-3f, 0x1.74b78cp-2f,  0x1.7ebfd4p-2f};
  float ma = 0;
  for (int i = 0; i < 16; ++i) {
    float ax = kA[i] < 0 ? -kA[i] : kA[i];
    if (ax > ma)
      ma = ax;
  }
  std::uint8_t e1 = gqt::ChooseScaleExhaustive(kA, 16, ma);
  std::uint8_t e2 = gqt::ChooseScaleExhaustiveFast(kA, 16, ma);
  Expect(e1 == e2 && e1 == 45, "regression-A");
  static const float kBx[16] = {
      0x1.1d92ap-3f,   -0x1.1bc7c8p-6f, -0x1.95b248p-1f, -0x1.f4c34cp-1f,
      -0x1.5758dep-1f, 0x1.2be862p+0f,  0x1.ad319ap-2f,  0x1.0c9df6p-1f,
      -0x1.d0cc1p-2f,  0x1.650c78p-4f,  0x1.20abb6p-2f,  -0x1.7bf836p-1f,
      -0x1.4c3fccp+0f, -0x1.dc7bb4p-5f, 0x1.50b3d8p-7f,  0x1.490c4ep-1f};
  static const float kBw[16] = {
      0x1.fb645ap+0f, 0x1.23d70ap-1f, 0x1.fbe76cp-1f, 0x1.e66666p+0f,
      0x1.1cac08p-2f, 0x1.e978d4p+0f, 0x1.03126ep+0f, 0x1.cac084p-4f,
      0x1.07ef9ep+1f, 0x1.7be76cp+0f, 0x1.7be76cp+0f, 0x1.47ae14p+0f,
      0x1.7ef9dcp-2f, 0x1.a0418ap+0f, 0x1.be76c8p-3f, 0x1.a8f5c2p-1f};
  float s2 = 0;
  for (int i = 0; i < 16; ++i)
    s2 += kBx[i] * kBx[i];
  s2 /= 16.0f;
  float ms[16], ms2[16], ma1, maw1, ma2, maw2;
  bool f1, f2;
  gqt::PrepareMseWeights(kBx, 16, kBw, s2, ms, ma1, maw1, f1);
  gqt::PrepareMseWeightsFast(kBx, 16, kBw, s2, ms2, ma2, maw2, f2);
  Expect(std::memcmp(ms, ms2, sizeof(ms)) == 0, "regression-B weights");
  Expect(ma1 == ma2 && maw1 == maw2 && f1 == f2, "regression-B guard");
  {
    std::uint8_t b1 =
        gqt::ChooseScaleExhaustiveWeighted(kBx, ms, 16, ma1, maw1);
    std::uint8_t b2 =
        gqt::ChooseScaleExhaustiveWeightedFast(kBx, ms2, 16, ma2, maw2);
    Expect(b1 == b2, "regression-B scale");
  }
  std::cout << "regression A+B OK (path=" << gqt::x86::Path() << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  int only = -1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--path=0"))
      only = 0;
    if (!std::strcmp(argv[i], "--path=1"))
      only = 1;
    if (!std::strcmp(argv[i], "--path=2"))
      only = 2;
  }
  std::vector<int> paths = AvailablePaths();
  if (only >= 0) {
    bool ok = false;
    for (int p : paths)
      ok = ok || (p == only);
    Expect(ok, "requested path not available");
    paths.clear();
    paths.push_back(only);
  }
  // This test takes every processor for a while. Low priority leaves them to
  // the other tests that ctest runs at the same time, some with a short limit.
  if (nice(10) == -1)
    std::cerr << "note: priority not lowered\n";
  int nthreads = (int)std::thread::hardware_concurrency();
  if (nthreads < 1)
    nthreads = 1;
  if (nthreads > 32)
    nthreads = 32;
  std::cout << "scale_search_test threads=" << nthreads
            << " blocks/case=" << kBlocks << "\n";
  int cases = 0;
  for (int dist = 0; dist < 4; ++dist)
    for (bool w : {false, true})
      for (int n : {16, 32}) {
        RunCase(dist, w, n, paths, nthreads);
        ++cases;
      }
  for (int p : paths) {
    gqt::x86::ForcedPath() = p;
    RunEdges();
    RunRegression();
    std::cout << "path=" << p << " cases=" << cases << " mismatches=0\n";
  }
  std::cout << "scale_search_test PASS\n";
  return 0;
}
