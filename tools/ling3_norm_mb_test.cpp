// ling3-norm-mb-test -- unit gate for the eight-block one-row norms.
//
// ops_add_rms_norm_mb / ops_rms_norm_mb spread one 2,560-wide row's RMSNorm
// over 8 blocks of 256 threads and optionally write the row's Q8_1 form. The
// design claims they are BIT-IDENTICAL to the one-block kernels, not merely
// close: the same per-thread squares, the same reduction tree, the same
// per-element expression, and a k_q8_1_quant epilogue whose bytes are the
// quantiser's.
//
// This test proves it on the device at Ling's width: for a set of inputs that
// includes the traps (all zeros -> d = 0, a -0.0 row, one huge element, ties at
// the amax, denormal-ish values, and random rows), it runs
//
//   reference : ops_add_rms_norm(a, b, w, y, rsum) ; ling3_quant_q8(y, n, GENERIC)
//   fused     : ops_add_rms_norm_mb(a, b, w, y', rsum', qs, ds)
//
// and memcmp's y, rsum, qs and ds. The same for the no-epilogue form and for
// ops_rms_norm vs ops_rms_norm_mb. It also checks that the mb form REFUSES a
// shape it does not serve (returns false, launches nothing).
//
// Run on an otherwise idle GPU. Small and fast: synthetic vectors, no model.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "src/models/ling3/kernels/ling3_gemv_q8.hpp"
#include "src/models/ling3/kernels/ling3_ops.hpp"

namespace {

constexpr int kH = 2560;
constexpr float kEps = 1e-5f;

std::uint64_t rng = 0x243F6A8885A308D3ULL;
std::uint32_t Next() {
  rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<std::uint32_t>(rng >> 32);
}

int failures = 0;
#define CHECK(cond, what)                                                       \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, (what));       \
      ++failures;                                                                \
    }                                                                           \
  } while (0)

#define HIPCK(expr)                                                             \
  do {                                                                          \
    const hipError_t e_ = (expr);                                                \
    if (e_ != hipSuccess) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d  HIP %s: %s\n", __FILE__, __LINE__,       \
                   #expr, hipGetErrorString(e_));                                \
      ++failures;                                                                \
      return;                                                                    \
    }                                                                           \
  } while (0)

float * DevFloats(int n) {
  float * p = nullptr;
  if (hipMalloc(&p, (size_t) n * sizeof(float)) != hipSuccess) return nullptr;
  return p;
}

void Up(float * d, const std::vector<float> & h) {
  hipMemcpy(d, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice);
}

std::vector<float> DownF(const float * d, size_t n) {
  std::vector<float> h(n);
  hipMemcpy(h.data(), d, n * sizeof(float), hipMemcpyDeviceToHost);
  return h;
}

std::vector<std::int8_t> DownQ(const std::int8_t * d, size_t n) {
  std::vector<std::int8_t> h(n);
  hipMemcpy(h.data(), d, n, hipMemcpyDeviceToHost);
  return h;
}

// First differing byte, or -1.
long FirstDiff(const void * a, const void * b, size_t n) {
  const unsigned char * x = static_cast<const unsigned char *>(a);
  const unsigned char * y = static_cast<const unsigned char *>(b);
  for (size_t i = 0; i < n; ++i) {
    if (x[i] != y[i]) return (long) i;
  }
  return -1;
}

int CompareBits(const char * what, const float * a, const float * b, size_t n) {
  std::vector<float> ha = DownF(a, n), hb = DownF(b, n);
  const long d = FirstDiff(ha.data(), hb.data(), n * sizeof(float));
  char msg[256];
  std::snprintf(msg, sizeof(msg), "%s: first differing float %ld (%.9g vs %.9g)",
                what, d, d >= 0 ? ha[(size_t) d] : 0.f, d >= 0 ? hb[(size_t) d] : 0.f);
  CHECK(d < 0, msg);
  return d < 0 ? 0 : 1;
}

int CompareQ8(const char * what, const std::int8_t * qa, const std::int8_t * qb, size_t n) {
  std::vector<std::int8_t> ha = DownQ(qa, n), hb = DownQ(qb, n);
  const long d = FirstDiff(ha.data(), hb.data(), n);
  char msg[256];
  std::snprintf(msg, sizeof(msg), "%s: first differing code %ld (%d vs %d)", what, d,
                d >= 0 ? (int) ha[(size_t) d] : 0, d >= 0 ? (int) hb[(size_t) d] : 0);
  CHECK(d < 0, msg);
  return d < 0 ? 0 : 1;
}

std::vector<float> MakeRow(int kind) {
  std::vector<float> v(kH);
  switch (kind) {
    case 0:  // zeros
      for (int i = 0; i < kH; ++i) v[i] = 0.0f;
      break;
    case 1:  // -0.0 everywhere
      for (int i = 0; i < kH; ++i) v[i] = -0.0f;
      break;
    case 2:  // one huge element
      for (int i = 0; i < kH; ++i) v[i] = 0.0f;
      v[1234] = 3.0e30f;
      break;
    case 3:  // amax tie between +x and -x at two indices
      for (int i = 0; i < kH; ++i) v[i] = 0.01f * (float) (i % 7);
      v[100] = -2.5f;
      v[2000] = 2.5f;
      break;
    case 4:  // subnormal-ish / tiny values
      for (int i = 0; i < kH; ++i) v[i] = (i & 1) ? 1.0e-38f : -1.0e-38f;
      break;
    case 5:  // a single value repeated (uniform row)
      for (int i = 0; i < kH; ++i) v[i] = 1.75f;
      break;
    default:  // random, signed, two magnitudes
      for (int i = 0; i < kH; ++i) {
        const std::int32_t r = (std::int32_t) Next();
        v[i] = ((float) (r % 40001) - 20000.0f) / 5000.0f;
      }
      break;
  }
  return v;
}

std::vector<float> MakeWeights(int kind) {
  std::vector<float> w(kH);
  for (int i = 0; i < kH; ++i) {
    const std::int32_t r = (std::int32_t) Next();
    w[i] = ((float) (r % 2001) - 1000.0f) / 250.0f;   // +-4
    if (kind == 1 && (i % 97) == 0) w[i] = 0.0f;      // zeros in the weight
    if (kind == 2 && (i % 31) == 0) w[i] = -w[i] - 1.0f;  // force negatives
  }
  return w;
}

void RunCase(int add, int kind, int wkind, bool epilogue) {
  const size_t nq = (size_t) kH / 32;
  std::vector<float> A = MakeRow(kind);
  std::vector<float> B = MakeRow((kind + 3) % 7);
  std::vector<float> W = MakeWeights(wkind);

  float * da = DevFloats(kH);
  float * db = DevFloats(kH);
  float * dw = DevFloats(kH);
  float * dy0 = DevFloats(kH);
  float * dy1 = DevFloats(kH);
  float * dr0 = DevFloats(kH);
  float * dr1 = DevFloats(kH);
  if (!da || !db || !dw || !dy0 || !dy1 || !dr0 || !dr1) {
    std::fprintf(stderr, "FAIL alloc (case add=%d kind=%d wkind=%d)\n", add, kind, wkind);
    ++failures;
    return;
  }
  Up(da, A);
  Up(db, B);
  Up(dw, W);

  // Reference path: the one-block kernel, then the real quantiser launch.
  if (add) {
    ling3::ops_add_rms_norm(da, db, dw, dy0, dr0, kH, 1, kEps, nullptr);
  } else {
    ling3::ops_rms_norm(da, dw, dy0, kH, 1, kEps, nullptr);
  }
  std::int8_t * qref = nullptr;
  float * dref = nullptr;
  CHECK(ling3_q8_slot_device(LING3_Q8_SLOT_GENERIC, kH, &qref, &dref) == 0,
        "slot GENERIC");
  CHECK(ling3_quant_q8(dy0, kH, LING3_Q8_SLOT_GENERIC, nullptr) == 0, "quant reference");

  // Fused path: the eight-block kernel, its epilogue into another slot.
  std::int8_t * qf = nullptr;
  float * df = nullptr;
  if (epilogue) {
    CHECK(ling3_q8_slot_device(LING3_Q8_SLOT_FFN_X, kH, &qf, &df) == 0, "slot FFN_X");
  }
  bool ran;
  if (add) {
    ran = ling3::ops_add_rms_norm_mb(da, db, dw, dy1, dr1, kH, kEps, qf, df, nullptr);
  } else {
    ran = ling3::ops_rms_norm_mb(da, dw, dy1, kH, kEps, qf, df, nullptr);
  }
  HIPCK(hipDeviceSynchronize());
  CHECK(ran, "mb form refused a served shape");

  char tag[160];
  std::snprintf(tag, sizeof(tag), "%s kind=%d wkind=%d epi=%d",
                add ? "add_rms_norm" : "rms_norm", kind, wkind, (int) epilogue);
  CompareBits((std::string("y ") + tag).c_str(), dy0, dy1, kH);
  if (add) {
    CompareBits((std::string("rsum ") + tag).c_str(), dr0, dr1, kH);
  }
  if (epilogue) {
    CompareQ8((std::string("qs ") + tag).c_str(), qref, qf, (size_t) kH);
    CompareBits((std::string("ds ") + tag).c_str(), dref, df, nq);
  }

  hipFree(da);
  hipFree(db);
  hipFree(dw);
  hipFree(dy0);
  hipFree(dy1);
  hipFree(dr0);
  hipFree(dr1);
}

// The model's own conditions: its epsilon (GGUF
// layer_norm_rms_epsilon), activations that span several decades and include
// overflow, NaN and denormal elements, and one launch immediately after
// another -- the eight-block barrier's counter is a device word reused across
// ~120 calls a token, which a single launch per case never exercises.
void RunStress(int mode, int iters) {
  const float eps = 9.999999974752427e-07f;
  std::vector<float> A(kH), B(kH), W(kH);
  for (int i = 0; i < kH; ++i) {
    const std::int32_t r = (std::int32_t) Next();
    A[i] = ((float) (r % 20001) - 10000.0f) / 1000.0f;          // +-10
    B[i] = ((float) (r % 4001) - 2000.0f) / 2000.0f;            // +-1
    W[i] = ((float) (r % 2001) - 1000.0f) / 500.0f;             // +-2
  }
  if (mode == 1) {                       // squared sum overflows to +Inf
    for (int i = 0; i < kH; ++i) A[i] = (i & 1) ? 1.0e19f : -1.0e19f;
    for (int i = 0; i < kH; ++i) B[i] = 0.0f;
  } else if (mode == 2) {                // NaN and Inf elements
    A[17] = std::numeric_limits<float>::quiet_NaN();
    A[999] = std::numeric_limits<float>::infinity();
    B[1234] = -std::numeric_limits<float>::infinity();
  } else if (mode == 3) {                // denormals and signed zeros
    for (int i = 0; i < kH; ++i) A[i] = (i % 3) ? 1.0e-39f : -0.0f;
    for (int i = 0; i < kH; ++i) B[i] = (i % 5) ? -1.0e-39f : 0.0f;
  }
  float * da = DevFloats(kH);
  float * db = DevFloats(kH);
  float * dw = DevFloats(kH);
  float * dy0 = DevFloats(kH);
  float * dy1 = DevFloats(kH);
  float * dr0 = DevFloats(kH);
  float * dr1 = DevFloats(kH);
  if (!da || !db || !dw || !dy0 || !dy1 || !dr0 || !dr1) {
    std::fprintf(stderr, "FAIL alloc (stress mode=%d)\n", mode);
    ++failures;
    return;
  }
  Up(da, A);
  Up(db, B);
  Up(dw, W);
  for (int it = 0; it < iters; ++it) {
    // Alternate which kernel goes first, so each is the one whose scratch
    // state follows a fresh launch and whose inputs were last touched by the
    // other.
    if ((it & 1) == 0) {
      ling3::ops_add_rms_norm(da, db, dw, dy0, dr0, kH, 1, eps, nullptr);
      (void) ling3::ops_add_rms_norm_mb(da, db, dw, dy1, dr1, kH, eps, nullptr,
                                        nullptr, nullptr);
    } else {
      (void) ling3::ops_add_rms_norm_mb(da, db, dw, dy1, dr1, kH, eps, nullptr,
                                        nullptr, nullptr);
      ling3::ops_add_rms_norm(da, db, dw, dy0, dr0, kH, 1, eps, nullptr);
    }
    HIPCK(hipDeviceSynchronize());
    char tag[96];
    std::snprintf(tag, sizeof(tag), "stress mode=%d it=%d y", mode, it);
    if (CompareBits(tag, dy0, dy1, kH) != 0) break;
    std::snprintf(tag, sizeof(tag), "stress mode=%d it=%d rsum", mode, it);
    if (CompareBits(tag, dr0, dr1, kH) != 0) break;
  }
  hipFree(da);
  hipFree(db);
  hipFree(dw);
  hipFree(dy0);
  hipFree(dy1);
  hipFree(dr0);
  hipFree(dr1);
}

void RunRefusals() {
  float * d = DevFloats(64);
  if (!d) return;
  // Not a 256*C width: must return false and launch nothing.
  CHECK(!ling3::ops_rms_norm_mb(d, d, d, 1280, kEps, nullptr, nullptr, nullptr),
        "mb accepted n=1280");
  CHECK(!ling3::ops_add_rms_norm_mb(d, d, d, d, nullptr, 5120, kEps, nullptr, nullptr,
                                    nullptr),
        "mb accepted n=5120");
  // Null weight: refused (the one-block kernel's scale-only branch is not served).
  CHECK(!ling3::ops_rms_norm_mb(d, nullptr, d, kH, kEps, nullptr, nullptr, nullptr),
        "mb accepted a null weight");
  hipFree(d);
}

}  // namespace

int main() {
  std::printf("ling3-norm-mb-test: H=%d eps=%g\n", kH, (double) kEps);
  for (int kind = 0; kind < 7; ++kind) {
    RunCase(1, kind, kind % 3, true);   // residual add + norm + epilogue
    RunCase(1, kind, kind % 3, false);  // residual add + norm, float row only
    RunCase(0, kind, kind % 3, true);   // plain norm + epilogue
    RunCase(0, kind, kind % 3, false);  // plain norm, float row only
  }
  RunRefusals();
  // The model's epsilon and its back-to-back launches, plus the value traps a
  // real activation row can contain (overflow, NaN/Inf, denormals).
  for (int mode = 0; mode < 4; ++mode) {
    RunStress(mode, 128);
  }
  if (failures == 0) {
    std::printf("PASS: every compared byte equal\n");
    return 0;
  }
  std::printf("FAILURES: %d\n", failures);
  return 1;
}
