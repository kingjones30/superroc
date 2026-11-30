// ling3_gemm_smalln_test.cpp — unit gate + microbench for the small-n F32
// GEMM (ling3_gemm_f32_smalln, kernels/ling3_gemm.hip).
//
//   1. BIT-IDENTITY to the exact sum: every tile's output is compared byte for
//      byte (memcmp) against a host f64 chain *and* a host f32
//      std::fmaf chain of the same order (acc = fma(w, x, acc), kk
//      ascending), over k tails, every n up to the 64-row cap and m from 1 to
//      2048 (token tails inside a block, inside a k-step). The kernel's
//      arithmetic contract is that chain, so the gate is 0 differing bytes
//      for every tile.
//      Not against ling3_gemm_fast: -ffast-math drops the contract(off)
//      pragma, so the compiled k_gemm_grp<64> fuses and reassociates, and
//      returns a different last bit for the same dot from its m<=8 path than
//      from its dense path. That distance is measured in units of
//      sum|w*x| * eps_f32 (the only scale it is meaningful at) and bounded at
//      8 eps here (SMALLN-DELTA) instead of being called identity.
//   2. A double-precision CPU dot per output, for sanity (rel err <= 1e-5):
//      identity to one reference alone would pass a kernel that is wrong the
//      same way twice.
//   3. Microbench at the model's shape (k = 2560, n = 32: ssm_beta.weight)
//      for m = 33 / 512 / 1024 / 2048: ling3_gemm_fast against every
//      instantiated tile, hipEvent-timed, us per call.
//
// Run on an otherwise idle GPU:
//   superroc_ling3_gemm_smalln_test [bench_iters=100]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ling3_gemm.hpp"

namespace {

int g_fail = 0;
int g_cases = 0;
int g_diff = 0;
int g_delta_shapes = 0;    // shapes whose output differs from ling3_gemm_fast
double g_max_ulp = 0.0;    // worst |gemm_fast - exact chain| over all shapes

unsigned g_state = 20261130u;
unsigned Rnd() {
  g_state = g_state * 1664525u + 1013904223u;
  return g_state;
}
// N(0, 1)-ish (sum of 4 uniforms, centred), the range a normed activation
// and a small F32 weight tensor have.
float Grnd() {
  float s = 0.f;
  for (int i = 0; i < 4; ++i) s += (float) (Rnd() & 0xffff) / 65535.0f;
  return (s - 2.f) * 1.7320508f;
}

#define HIPCK(expr)                                                          \
  do {                                                                       \
    hipError_t e_ = (expr);                                                  \
    if (e_ != hipSuccess) {                                                  \
      std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(e_));    \
      std::exit(9);                                                          \
    }                                                                        \
  } while (0)

void* DevAlloc(size_t bytes) {
  void* p = nullptr;
  HIPCK(hipMalloc(&p, bytes + LING3_TAIL_PAD));
  return p;
}

struct Tile {
  int tb, rb, bk;
};
const Tile kTiles[] = {{32, 32, 64}, {32, 16, 64}, {32, 64, 64}, {16, 32, 64},
                       {64, 32, 64}, {16, 16, 64}, {64, 64, 64}, {32, 32, 128},
                       {16, 32, 128}};
const int kNTiles = (int) (sizeof(kTiles) / sizeof(kTiles[0]));

// The measured delta against ling3_gemm_fast is scaled by sum|w*x|, the
// magnitude the chain's rounding error is proportional to (an ulp of the
// result would be meaningless where w.x cancels: |ref| near 0 with a 1-ulp
// difference reads as 1e8 "ulp").
const double kEpsF32 = 1.1920928955078125e-07;

// One (k, n, m) shape on every tile: identity bytes vs the exact chain and
// the CPU double reference for the production tile, plus the measured delta
// against ling3_gemm_fast (which -ffast-math fuses and reassociates).
void Check(int k, int n, int m, const float* W, const float* x, const float* dW,
           const float* dx, float* dref, float* dy) {
  const size_t ny = (size_t) m * (size_t) n;
  std::vector<float> ref(ny), got(ny), chain(ny);
  std::vector<double> sabs(ny, 0.0);
  int rc = ling3_gemm_fast(LING3_F32, dW, dx, dref, k, n, m);
  if (rc != LING3_OK) {
    std::printf("SMALLN-IDENT k=%d n=%d m=%d FAIL gemm_fast rc=%d\n", k, n, m, rc);
    ++g_fail;
    return;
  }
  HIPCK(hipMemcpy(ref.data(), dref, ny * sizeof(float), hipMemcpyDeviceToHost));
  double cpu_maxrel = 0.0;
  for (int t = 0; t < m; ++t) {
    for (int ti = 0; ti < n; ++ti) {
      double s = 0.0, ab = 0.0;
      float sf = 0.f;
      const float* w = W + (size_t) ti * (size_t) k;
      const float* xr = x + (size_t) t * (size_t) k;
      for (int i = 0; i < k; ++i) {
        s += (double) w[i] * (double) xr[i];
        ab += std::fabs((double) w[i] * (double) xr[i]);
        sf = std::fmaf(w[i], xr[i], sf);   // the kernel's exact chain
      }
      chain[(size_t) t * (size_t) n + ti] = 1.0f * sf;
      sabs[(size_t) t * (size_t) n + ti] = ab;
      const double g = (double) ref[(size_t) t * (size_t) n + ti];
      const double rel = std::fabs(g - s) / (ab > 0.0 ? ab : 1.0);
      if (rel > cpu_maxrel) cpu_maxrel = rel;
    }
  }
  if (cpu_maxrel > 1e-5) {
    std::printf("SMALLN-CPU k=%d n=%d m=%d FAIL gemm_fast vs double rel=%.3e\n", k, n, m,
                cpu_maxrel);
    ++g_fail;
  }
  // Delta against ling3_gemm_fast: reported and bounded, never called identity.
  int nd = 0;
  double maxeps = 0.0;   // max |ref - chain| / (sum|w*x| * eps_f32)
  for (size_t i = 0; i < ny; ++i) {
    if (std::memcmp(&ref[i], &chain[i], sizeof(float)) != 0) ++nd;
    const double q = sabs[i] > 0.0 ? std::fabs((double) ref[i] - (double) chain[i]) /
                                        (sabs[i] * kEpsF32)
                                  : 0.0;
    if (q > maxeps) maxeps = q;
  }
  if (nd != 0) ++g_delta_shapes;
  if (maxeps > g_max_ulp) g_max_ulp = maxeps;
  if (maxeps > 8.0) {
    std::printf("SMALLN-DELTA k=%d n=%d m=%d FAIL vs gemm_fast max_eps=%.2f\n", k, n, m,
                maxeps);
    ++g_fail;
  }
  for (int v = 0; v < kNTiles; ++v) {
    const Tile& tl = kTiles[v];
    rc = ling3_gemm_f32_smalln_cfg(tl.tb, tl.rb, tl.bk, dW, dx, dy, k, n, m);
    if (rc != LING3_OK) {
      std::printf("SMALLN-IDENT %dx%dx%d k=%d n=%d m=%d FAIL rc=%d\n", tl.tb, tl.rb, tl.bk, k,
                  n, m, rc);
      ++g_fail;
      continue;
    }
    HIPCK(hipMemcpy(got.data(), dy, ny * sizeof(float), hipMemcpyDeviceToHost));
    ++g_cases;
    const int bytes = std::memcmp(chain.data(), got.data(), ny * sizeof(float));
    if (bytes != 0) {
      ++g_diff;
      ++g_fail;
      size_t first = 0;
      while (first < ny && std::memcmp(&chain[first], &got[first], sizeof(float)) == 0) ++first;
      float maxabs = 0.f;
      for (size_t i = 0; i < ny; ++i) maxabs = std::max(maxabs, std::fabs(chain[i] - got[i]));
      std::printf("SMALLN-IDENT %dx%dx%d k=%d n=%d m=%d DIFFER first=%zu chain=%.9g got=%.9g maxabs=%.3e\n",
                  tl.tb, tl.rb, tl.bk, k, n, m, first, chain[first], got[first], maxabs);
    }
  }
}

double BenchUs(int iters, int (*fn)(void*), void* ctx) {
  hipEvent_t a, b;
  HIPCK(hipEventCreate(&a));
  HIPCK(hipEventCreate(&b));
  for (int i = 0; i < 8; ++i) (void) fn(ctx);
  HIPCK(hipDeviceSynchronize());
  HIPCK(hipEventRecord(a));
  for (int i = 0; i < iters; ++i) (void) fn(ctx);
  HIPCK(hipEventRecord(b));
  HIPCK(hipEventSynchronize(b));
  float ms = 0.f;
  HIPCK(hipEventElapsedTime(&ms, a, b));
  HIPCK(hipEventDestroy(a));
  HIPCK(hipEventDestroy(b));
  return 1000.0 * (double) ms / iters;
}

struct Ctx {
  int tile;  // -1 = ling3_gemm_fast
  const float *dW, *dx;
  float* dy;
  int k, n, m;
};

int RunFast(void* p) {
  Ctx* c = (Ctx*) p;
  return ling3_gemm_fast(LING3_F32, c->dW, c->dx, c->dy, c->k, c->n, c->m);
}
int RunTile(void* p) {
  Ctx* c = (Ctx*) p;
  const Tile& tl = kTiles[c->tile];
  return ling3_gemm_f32_smalln_cfg(tl.tb, tl.rb, tl.bk, c->dW, c->dx, c->dy, c->k, c->n, c->m);
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
  std::printf("SMALLN-TEST: %d tiles, production %dx%dx%d, bench_iters=%d\n", kNTiles,
              LING3_SMALLN_TB, LING3_SMALLN_RB, LING3_SMALLN_BK, iters);

  // ---- 1 + 2: identity and the double reference ----
  // Weights / activations for the largest shape (k = 2560, n = 64, m = 2048),
  // reused by every smaller shape (prefixes of the same data).
  const int kmax = 2560, nmax = 64, mmax = 2048;
  std::vector<float> W((size_t) nmax * (size_t) kmax), x((size_t) mmax * (size_t) kmax);
  for (float& v : W) v = 0.25f * Grnd();   // ssm_beta's range is [-0.77, 0.79]
  for (float& v : x) v = Grnd();
  float *dW = (float*) DevAlloc(W.size() * sizeof(float)),
        *dx = (float*) DevAlloc(x.size() * sizeof(float)),
        *dref = (float*) DevAlloc((size_t) mmax * (size_t) nmax * sizeof(float)),
        *dy = (float*) DevAlloc((size_t) mmax * (size_t) nmax * sizeof(float));
  HIPCK(hipMemcpy(dW, W.data(), W.size() * sizeof(float), hipMemcpyHostToDevice));
  HIPCK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));

  const int ks[] = {2560, 64, 260, 1024, 1028};
  const int ns[] = {1, 7, 16, 31, 32, 33, 64};
  const int ms[] = {1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 511, 512, 513, 1024, 2048};
  for (int k : ks)
    for (int n : ns)
      for (int m : ms) {
        // W is [n][k] row-major for this k: re-map the big buffer's rows
        // (the row stride is kmax) so every case reads a contiguous [n][k].
        std::vector<float> Wk((size_t) n * (size_t) k);
        for (int r = 0; r < n; ++r)
          std::memcpy(Wk.data() + (size_t) r * (size_t) k, W.data() + (size_t) r * (size_t) kmax,
                      (size_t) k * sizeof(float));
        HIPCK(hipMemcpy(dW, Wk.data(), Wk.size() * sizeof(float), hipMemcpyHostToDevice));
        Check(k, n, m, Wk.data(), x.data(), dW, dx, dref, dy);
      }
  std::printf("SMALLN-SUMMARY: identity cases=%d differing=%d (k in {%d..}, n 1..%d, m 1..%d)\n",
              g_cases, g_diff, ks[0], nmax, mmax);
  std::printf("SMALLN-DELTA-SUMMARY: shapes=%d differing_from_gemm_fast=%d max_eps=%.2f\n",
              (int) (sizeof(ks) / sizeof(ks[0])) * 7 * 15, g_delta_shapes, g_max_ulp);

  // ---- 3: microbench at the model's shape ----
  const int k = 2560, n = 32;
  HIPCK(hipMemcpy(dW, W.data(), (size_t) n * (size_t) k * sizeof(float), hipMemcpyHostToDevice));
  std::printf("SMALLN-BENCH: k=%d n=%d (ssm_beta.weight), us/call over %d iters\n", k, n, iters);
  for (int m : {33, 512, 1024, 2048}) {
    Ctx c{-1, dW, dx, dy, k, n, m};
    const double fast = BenchUs(iters, RunFast, &c);
    std::printf("SMALLN-BENCH m=%-4d gemm_fast %8.2f", m, fast);
    for (int v = 0; v < kNTiles; ++v) {
      c.tile = v;
      const double us = BenchUs(iters, RunTile, &c);
      std::printf("  %dx%dx%d %7.2f", kTiles[v].tb, kTiles[v].rb, kTiles[v].bk, us);
    }
    std::printf("\n");
  }
  hipFree(dW);
  hipFree(dx);
  hipFree(dref);
  hipFree(dy);
  std::printf("%s fail=%d\n", g_fail == 0 ? "ALL PASS" : "FAILURES", g_fail);
  return g_fail == 0 ? 0 : 1;
}
