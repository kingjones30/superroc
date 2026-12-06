// Transposed prompt attention (Inkling2PrefillAttentionT) vs the served
// kernel (Inkling2WmmaPrefillAttention with
// SUPERROC_INK_ATTN_FASTEDGE=1), fixed-seed random inputs at the real shapes:
// window slots (ring, window 1024, plane 5120) and full slots (no ring) at
// several pass starts and row counts. Bound: max |diff| <= 3e-3
// and rms(diff) <= 2e-4 against the served kernel (measured at most 2.1e-3
// and 9.8e-5), where outputs are
// averages of V rows of rms ~1 and both kernels round P to f16 (one f16
// rounding of a weight is 4.9e-4 relative). With the argument "time" it
// also prints us per call (5 timed launches after one warm-up) for the
// 4096-row cases. Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_attn_t_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKv = 8;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kRel = 16;
constexpr std::uint32_t kExtent = 1024;
constexpr std::uint32_t kWindow = 1024;
int g_fail = 0;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::cerr << "FAIL hip " << what << ": " << hipGetErrorString(e) << "\n";
    std::exit(1);
  }
}

struct Case {
  const char* name;
  bool window;
  std::uint32_t pos0;
  std::uint32_t T;
};

float RunOnce(int mode, const Case& c, const float* q, const __half* k,
              const __half* v, const float* r, const float* bias,
              const float* sinks, float* out, std::uint32_t plane_rows,
              int reps) {
  hipEvent_t a;
  hipEvent_t b;
  Check(hipEventCreate(&a), "event");
  Check(hipEventCreate(&b), "event");
  const auto launch = [&]() {
    if (mode == 0) {
      superroc::hip::Inkling2WmmaPrefillAttention(
          q, k, v, r, bias, sinks, out, kHeads, kKv, kDim, kRel, kExtent, c.T,
          c.pos0, plane_rows, c.window ? 1U : 0U, c.window ? kWindow : 0U,
          nullptr);
    } else {
      superroc::hip::Inkling2PrefillAttentionT(
          q, k, v, r, bias, sinks, out, kExtent, c.T, c.pos0, plane_rows,
          c.window ? 1U : 0U, c.window ? kWindow : 0U, nullptr);
    }
  };
  launch();
  Check(hipDeviceSynchronize(), "sync");
  float ms = 0.0F;
  if (reps > 0) {
    Check(hipEventRecord(a, nullptr), "rec");
    for (int i = 0; i < reps; ++i) {
      launch();
    }
    Check(hipEventRecord(b, nullptr), "rec");
    Check(hipEventSynchronize(b), "sync");
    Check(hipEventElapsedTime(&ms, a, b), "elapsed");
    ms /= static_cast<float>(reps);
  }
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return ms;
}

}  // namespace

int main(int argc, char** argv) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    std::cout << "SKIP no HIP device\n";
    return 77;
  }
  const bool timing = argc > 1 && std::string(argv[1]) == "time";
  setenv("SUPERROC_INK_ATTN_FASTEDGE", "1", 1);
  std::mt19937 rng(20261206U);
  std::normal_distribution<float> nd(0.0F, 1.0F);
  std::uniform_real_distribution<float> ud(-1.0F, 1.0F);
  const Case cases[] = {
      {"window pos0 0 T 4096", true, 0, 4096},
      {"window pos0 8192 T 4096", true, 8192, 4096},
      {"window pos0 4096 T 37", true, 4096, 37},
      {"window pos0 0 T 1000", true, 0, 1000},
      {"full pos0 0 T 4096", false, 0, 4096},
      {"full pos0 8192 T 4096", false, 8192, 4096},
      {"full pos0 28672 T 4096", false, 28672, 4096},
      {"full pos0 5000 T 37", false, 5000, 37},
  };
  for (const Case& c : cases) {
    const std::uint32_t plane_rows = c.window ? kWindow + 4096U : c.pos0 + c.T;
    const std::size_t qn = static_cast<std::size_t>(c.T) * kHeads * kDim;
    const std::size_t rn = static_cast<std::size_t>(c.T) * kHeads * kRel;
    const std::size_t kvn = static_cast<std::size_t>(kKv) * plane_rows * kDim;
    std::vector<float> q(qn);
    std::vector<float> r(rn);
    std::vector<float> bias(1024U * kRel);
    std::vector<float> sinks(static_cast<std::size_t>(c.T) * kHeads);
    std::vector<__half> k(kvn);
    std::vector<__half> v(kvn);
    for (auto& x : q)
      x = 1.3F * nd(rng);
    for (auto& x : r)
      x = 2.0F * ud(rng);
    for (auto& x : bias)
      x = 0.3F * nd(rng);
    for (auto& x : sinks)
      x = 2.0F * nd(rng);
    for (auto& x : k)
      x = __float2half(1.3F * nd(rng));
    for (auto& x : v)
      x = __float2half(nd(rng));
    float *dq, *dr, *db, *ds, *d0, *d1;
    __half *dk, *dv;
    Check(hipMalloc(&dq, qn * 4), "m");
    Check(hipMalloc(&dr, rn * 4), "m");
    Check(hipMalloc(&db, bias.size() * 4), "m");
    Check(hipMalloc(&ds, sinks.size() * 4), "m");
    Check(hipMalloc(&dk, kvn * 2), "m");
    Check(hipMalloc(&dv, kvn * 2), "m");
    Check(hipMalloc(&d0, qn * 4), "m");
    Check(hipMalloc(&d1, qn * 4), "m");
    Check(hipMemcpy(dq, q.data(), qn * 4, hipMemcpyHostToDevice), "c");
    Check(hipMemcpy(dr, r.data(), rn * 4, hipMemcpyHostToDevice), "c");
    Check(hipMemcpy(db, bias.data(), bias.size() * 4, hipMemcpyHostToDevice),
          "c");
    Check(hipMemcpy(ds, sinks.data(), sinks.size() * 4, hipMemcpyHostToDevice),
          "c");
    Check(hipMemcpy(dk, k.data(), kvn * 2, hipMemcpyHostToDevice), "c");
    Check(hipMemcpy(dv, v.data(), kvn * 2, hipMemcpyHostToDevice), "c");
    const int reps = (timing && c.T == 4096) ? 5 : 0;
    // mode 0: the served kernel (the test sets FASTEDGE=1), 1: transposed.
    const float t0 =
        RunOnce(0, c, dq, dk, dv, dr, db, ds, d0, plane_rows, reps);
    const float t1 =
        RunOnce(1, c, dq, dk, dv, dr, db, ds, d1, plane_rows, reps);
    std::vector<float> o0(qn), o1(qn);
    Check(hipMemcpy(o0.data(), d0, qn * 4, hipMemcpyDeviceToHost), "c");
    Check(hipMemcpy(o1.data(), d1, qn * 4, hipMemcpyDeviceToHost), "c");
    {
      const std::vector<float>& o = o1;
      double mx = 0.0;
      double ss = 0.0;
      double ref = 0.0;
      std::size_t bad = 0;
      for (std::size_t i = 0; i < qn; ++i) {
        if (!std::isfinite(o[i])) {
          ++bad;
          continue;
        }
        const double d = std::fabs(static_cast<double>(o[i]) - o0[i]);
        mx = std::max(mx, d);
        ss += d * d;
        ref += static_cast<double>(o0[i]) * o0[i];
      }
      const double rms = std::sqrt(ss / static_cast<double>(qn));
      const bool pass = bad == 0 && mx <= 3e-3 && rms <= 2e-4;
      std::printf(
          "%s %s: max|d| %.3g rms(d) %.3g rms(out) %.3g "
          "nonfinite %zu",
          pass ? "PASS" : "FAIL", c.name, mx, rms,
          std::sqrt(ref / static_cast<double>(qn)), bad);
      if (reps > 0) {
        std::printf("  us: served %.1f transposed %.1f", 1000.0 * t0,
                    1000.0 * t1);
      }
      std::printf("\n");
      g_fail |= pass ? 0 : 1;
    }
    // The dispatch: with SUPERROC_INK_ATTN_T=1 the served entry point runs
    // the transposed kernel (one more launch, the same bytes as above).
    {
      const std::uint64_t before = superroc::hip::Inkling2AttnTLaunches();
      setenv("SUPERROC_INK_ATTN_T", "1", 1);
      RunOnce(0, c, dq, dk, dv, dr, db, ds, d0, plane_rows, 0);
      unsetenv("SUPERROC_INK_ATTN_T");
      std::vector<float> od(qn);
      Check(hipMemcpy(od.data(), d0, qn * 4, hipMemcpyDeviceToHost), "c");
      const bool routed =
          superroc::hip::Inkling2AttnTLaunches() == before + 1 &&
          std::memcmp(od.data(), o1.data(), qn * 4) == 0;
      std::printf("%s %s: dispatch with SUPERROC_INK_ATTN_T=1\n",
                  routed ? "PASS" : "FAIL", c.name);
      g_fail |= routed ? 0 : 1;
    }
    for (void* p : {static_cast<void*>(dq), static_cast<void*>(dr),
                    static_cast<void*>(db), static_cast<void*>(ds),
                    static_cast<void*>(dk), static_cast<void*>(dv),
                    static_cast<void*>(d0), static_cast<void*>(d1)}) {
      (void)hipFree(p);
    }
  }
  std::cout << "transposed launches " << superroc::hip::Inkling2AttnTLaunches()
            << "\n"
            << (g_fail == 0 ? "ALL PASS" : "SOME FAILED") << "\n";
  return g_fail;
}
#endif
