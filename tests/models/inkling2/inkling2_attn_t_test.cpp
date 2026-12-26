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
// 4096-row cases.
// Exactness: every case also runs a frozen copy of the kernel as it was
// before its register fit (inkling2_attn_t_ref.hip, built into this test by
// the same compiler) and requires the engine kernel's output to be equal bit
// for bit; a sweep of short passes, pass starts, ring wrap and non-finite /
// signed-zero inputs is compared the same way. Every compared case also runs
// the forms the tuned recipe selects (SUPERROC_INK_ATTN_INTERIOR=2 and 4)
// against the same reference, and the output with the sigmoid gate folded in
// (one F16 row instead of an F32 row and a second kernel) must be the same
// for every form. Exit 0 pass, 1 fail, 77 no HIP device.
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

namespace inkling2_attn_t_ref {
void Run(const float* q, const __half* k_planes, const __half* v_planes,
         const float* r, const float* bias, const float* sinks, float* out,
         __half* bias16, std::uint32_t extent, std::uint32_t T,
         std::uint32_t pos0, std::uint32_t plane_rows, std::uint32_t ring,
         std::uint32_t window, hipStream_t stream);
}  // namespace inkling2_attn_t_ref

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

// Device buffers of one case, filled with fixed-seed inputs.
struct Bufs {
  std::size_t qn = 0;
  float* q = nullptr;
  float* r = nullptr;
  float* bias = nullptr;
  float* sinks = nullptr;
  __half* k = nullptr;
  __half* v = nullptr;
  float* out = nullptr;
  float* ref = nullptr;
  __half* bias16 = nullptr;
};

// special = 1 plants non-finite values and signed zeros in the inputs (a
// few K rows with +-inf, a few q / r entries with -0.0, +-inf, r entries
// that overflow f16, and band-table entries with +-inf, NaN and -0.0), so
// the non-finite score paths and the band's overflow run in both kernels.
Bufs MakeBufs(std::mt19937& rng, std::uint32_t T, std::uint32_t plane_rows,
              int special) {
  std::normal_distribution<float> nd(0.0F, 1.0F);
  std::uniform_real_distribution<float> ud(-1.0F, 1.0F);
  Bufs b;
  b.qn = static_cast<std::size_t>(T) * kHeads * kDim;
  const std::size_t rn = static_cast<std::size_t>(T) * kHeads * kRel;
  const std::size_t kvn = static_cast<std::size_t>(kKv) * plane_rows * kDim;
  std::vector<float> q(b.qn);
  std::vector<float> r(rn);
  std::vector<float> bias(1024U * kRel);
  std::vector<float> sinks(static_cast<std::size_t>(T) * kHeads);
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
  if (special != 0) {
    const float inf = INFINITY;
    for (std::size_t i = 0; i < q.size(); i += 997)
      q[i] = (i % 3 == 0) ? -0.0F : 0.0F;
    for (std::size_t i = 5; i < q.size(); i += 15013)
      q[i] = (i % 2 == 0) ? inf : -inf;
    for (std::size_t i = 3; i < r.size(); i += 389)
      r[i] = (i % 2 == 0) ? 1.0e6F : -0.0F;
    for (std::size_t row = 7; row < kvn / kDim; row += 211) {
      k[row * kDim + (row % kDim)] = __float2half(row % 2 == 0 ? inf : -inf);
    }
    for (std::size_t i = 11; i < v.size(); i += 401)
      v[i] = __float2half(-0.0F);
    for (std::size_t i = 2; i < bias.size(); i += 331)
      bias[i] = (i % 3 == 0) ? inf : ((i % 3 == 1) ? NAN : -0.0F);
    bias[17] = -inf;
  }
  Check(hipMalloc(&b.q, b.qn * 4), "m");
  Check(hipMalloc(&b.r, rn * 4), "m");
  Check(hipMalloc(&b.bias, bias.size() * 4), "m");
  Check(hipMalloc(&b.sinks, sinks.size() * 4), "m");
  Check(hipMalloc(&b.k, kvn * 2), "m");
  Check(hipMalloc(&b.v, kvn * 2), "m");
  Check(hipMalloc(&b.out, b.qn * 4), "m");
  Check(hipMalloc(&b.ref, b.qn * 4), "m");
  Check(hipMalloc(&b.bias16, 1024U * kRel * 2), "m");
  Check(hipMemcpy(b.q, q.data(), b.qn * 4, hipMemcpyHostToDevice), "c");
  Check(hipMemcpy(b.r, r.data(), rn * 4, hipMemcpyHostToDevice), "c");
  Check(hipMemcpy(b.bias, bias.data(), bias.size() * 4, hipMemcpyHostToDevice),
        "c");
  Check(
      hipMemcpy(b.sinks, sinks.data(), sinks.size() * 4, hipMemcpyHostToDevice),
      "c");
  Check(hipMemcpy(b.k, k.data(), kvn * 2, hipMemcpyHostToDevice), "c");
  Check(hipMemcpy(b.v, v.data(), kvn * 2, hipMemcpyHostToDevice), "c");
  return b;
}

void FreeBufs(Bufs& b) {
  for (void* p : {static_cast<void*>(b.q), static_cast<void*>(b.r),
                  static_cast<void*>(b.bias), static_cast<void*>(b.sinks),
                  static_cast<void*>(b.k), static_cast<void*>(b.v),
                  static_cast<void*>(b.out), static_cast<void*>(b.ref),
                  static_cast<void*>(b.bias16)}) {
    (void)hipFree(p);
  }
}

// Engine kernel vs the frozen reference on the same buffers: equal bytes.
bool ExactVsRef(const char* name, const Bufs& b, bool window,
                std::uint32_t pos0, std::uint32_t T, std::uint32_t plane_rows) {
  const std::uint32_t ring = window ? 1U : 0U;
  const std::uint32_t win = window ? kWindow : 0U;
  // Different fill bytes in the two outputs before every comparison, so a
  // row neither kernel writes cannot match by accident.
  Check(hipMemset(b.out, 0x5A, b.qn * 4), "s");
  Check(hipMemset(b.ref, 0xA5, b.qn * 4), "s");
  superroc::hip::Inkling2PrefillAttentionT(b.q, b.k, b.v, b.r, b.bias, b.sinks,
                                           b.out, kExtent, T, pos0, plane_rows,
                                           ring, win, nullptr);
  inkling2_attn_t_ref::Run(b.q, b.k, b.v, b.r, b.bias, b.sinks, b.ref, b.bias16,
                           kExtent, T, pos0, plane_rows, ring, win, nullptr);
  Check(hipDeviceSynchronize(), "sync");
  std::vector<std::uint32_t> o(b.qn), e(b.qn);
  Check(hipMemcpy(o.data(), b.out, b.qn * 4, hipMemcpyDeviceToHost), "c");
  Check(hipMemcpy(e.data(), b.ref, b.qn * 4, hipMemcpyDeviceToHost), "c");
  std::size_t diff = 0;
  std::size_t nonfinite = 0;
  std::size_t first = b.qn;
  for (std::size_t i = 0; i < b.qn; ++i) {
    if (o[i] != e[i]) {
      ++diff;
      first = first == b.qn ? i : first;
    }
    if ((o[i] & 0x7F800000U) == 0x7F800000U)
      ++nonfinite;
  }
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint32_t w : o) {
    h = (h ^ w) * 1099511628211ULL;
  }
  const bool pass = diff == 0;
  std::printf(
      "%s %s: bit-exact vs reference, %zu of %zu words differ "
      "(nonfinite %zu, fnv %016llx)",
      pass ? "PASS" : "FAIL", name, diff, b.qn, nonfinite,
      static_cast<unsigned long long>(h));
  if (!pass) {
    std::printf(" first at %zu: %08x vs %08x", first, o[first], e[first]);
  }
  std::printf("\n");
  return pass;
}

// The forms of the kernel the tuned recipe uses, on the same buffers: equal
// bytes to the reference output `b.ref` that ExactVsRef left, and equal
// bytes between the forms when the gate is folded in. Restores the caller's
// environment value.
bool FormsMatch(const char* name, const Bufs& b, bool window,
                std::uint32_t pos0, std::uint32_t T, std::uint32_t plane_rows) {
  constexpr const char* kVar = "SUPERROC_INK_ATTN_INTERIOR";
  const char* before = std::getenv(kVar);
  const std::string saved = before != nullptr ? before : "";
  const std::uint32_t ring = window ? 1U : 0U;
  const std::uint32_t win = window ? kWindow : 0U;
  __half* gated = nullptr;
  Check(hipMalloc(&gated, b.qn * 2), "m");
  std::vector<std::uint32_t> want(b.qn);
  std::vector<std::uint32_t> got(b.qn);
  std::vector<std::uint16_t> gate_want(b.qn);
  std::vector<std::uint16_t> gate_got(b.qn);
  Check(hipMemcpy(want.data(), b.ref, b.qn * 4, hipMemcpyDeviceToHost), "c");
  bool pass = true;
  std::uint64_t h = 1469598103934665603ULL;
  for (const char* form : {"0", "2", "4"}) {
    setenv(kVar, form, 1);
    Check(hipMemset(b.out, 0x5A, b.qn * 4), "s");
    superroc::hip::Inkling2PrefillAttentionT(b.q, b.k, b.v, b.r, b.bias,
                                             b.sinks, b.out, kExtent, T, pos0,
                                             plane_rows, ring, win, nullptr);
    // The query rows stand in for the gate rows: finite random values.
    Check(hipMemset(gated, form[0] == '0' ? 0x5A : 0xA5, b.qn * 2), "s");
    superroc::hip::Inkling2PrefillAttentionT(
        b.q, b.k, b.v, b.r, b.bias, b.sinks, b.out, kExtent, T, pos0,
        plane_rows, ring, win, nullptr, b.q, gated);
    Check(hipDeviceSynchronize(), "sync");
    Check(hipMemcpy(got.data(), b.out, b.qn * 4, hipMemcpyDeviceToHost), "c");
    std::vector<std::uint16_t>& g = form[0] == '0' ? gate_want : gate_got;
    Check(hipMemcpy(g.data(), gated, b.qn * 2, hipMemcpyDeviceToHost), "c");
    pass &= got == want && (form[0] == '0' || gate_got == gate_want);
  }
  for (std::uint16_t w : gate_want) {
    h = (h ^ w) * 1099511628211ULL;
  }
  if (before != nullptr) {
    setenv(kVar, saved.c_str(), 1);
  } else {
    unsetenv(kVar);
  }
  (void)hipFree(gated);
  std::printf("%s %s: tuned forms equal, gated output fnv %016llx\n",
              pass ? "PASS" : "FAIL", name, static_cast<unsigned long long>(h));
  return pass;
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
    Bufs bb = MakeBufs(rng, c.T, plane_rows, 0);
    const std::size_t qn = bb.qn;
    float* dq = bb.q;
    float* dr = bb.r;
    float* db = bb.bias;
    float* ds = bb.sinks;
    __half* dk = bb.k;
    __half* dv = bb.v;
    float* d0 = bb.ref;
    float* d1 = bb.out;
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
    g_fail |= ExactVsRef(c.name, bb, c.window, c.pos0, c.T, plane_rows) ? 0 : 1;
    g_fail |= FormsMatch(c.name, bb, c.window, c.pos0, c.T, plane_rows) ? 0 : 1;
    FreeBufs(bb);
  }
  // Exactness sweep: short and odd passes, pass starts around tile and
  // band edges, ring wrap (the window slots use a 3,072-row ring, the
  // window plus a 2,048-row pass), dead rows, and non-finite / signed-zero
  // inputs.
  {
    const std::uint32_t ts[] = {1, 15, 16, 17, 63, 64, 65, 129, 1024};
    const std::uint32_t p0s[] = {0, 1, 31, 63, 1000, 1024, 3001, 5119};
    int n = 0;
    for (int special = 0; special < 2; ++special) {
      for (const bool window : {true, false}) {
        for (const std::uint32_t t : ts) {
          for (const std::uint32_t p0 : p0s) {
            // Keep the sweep short: every combination of the edge sets for
            // T <= 129, the 1024-row pass at three starts.
            if (t == 1024 && p0 != 0 && p0 != 1000 && p0 != 5119) {
              continue;
            }
            const std::uint32_t plane = window ? kWindow + 2048U : p0 + t;
            Bufs sb = MakeBufs(rng, t, plane, special);
            char name[96];
            std::snprintf(name, sizeof(name), "sweep %s%s pos0 %u T %u",
                          window ? "window" : "full",
                          special != 0 ? " special" : "", p0, t);
            g_fail |= ExactVsRef(name, sb, window, p0, t, plane) ? 0 : 1;
            g_fail |= FormsMatch(name, sb, window, p0, t, plane) ? 0 : 1;
            FreeBufs(sb);
            ++n;
          }
        }
      }
    }
    std::printf("exactness sweep cases %d\n", n);
  }
  std::cout << "transposed launches " << superroc::hip::Inkling2AttnTLaunches()
            << "\n"
            << (g_fail == 0 ? "ALL PASS" : "SOME FAILED") << "\n";
  return g_fail;
}
#endif
