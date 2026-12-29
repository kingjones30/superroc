// The routed experts of gemma4 in the 5.25-bit blocks (file type 141).
//
// A 141 block holds 32 weights in 21 bytes: 16 bytes of low nibbles, 4 bytes
// of fifth bits and one scale. The weight of a level u is (2u - 31) times the
// scale. This test runs the three paths of that type against a CPU image in
// double:
//
//  * the union path (Gemma4ExpertGeluVerify, the path a reply takes at this
//    type): rows 1 to 8. Every row is checked against the image, and every
//    row's bits are the same alone as in a pass of eight.
//  * the reply path (Gemma4ExpertGeluDecode): at 141 it is the union path of
//    one row, so its bits are the union path's bits of that row.
//  * the prompt path (Gemma4ExpertGeluPrefill): 9, 64 and 600 rows, once with
//    the F16 route (f16 = true) and once with the union route (f16 = false).
//
// One flipped weight byte must leave the tolerance: the check above has to
// fail on it. The 4-bit fast type (101) runs beside the 5.25-bit one and
// passes the same checks, so that work did not change it.
//
// The image: the activations are exact Q8 values (integer codes times a power
// of two, one code of 127 per block), so the quantisers give the CPU's codes
// exactly; the weights are decoded by the library's dequantiser. The union
// path quantises the h row to 8 bits, so its image does the same and the
// tolerance allows one code step for the h elements that sit on a rounding
// boundary. The F16 route keeps h in half, so its tolerance is the half step
// of the h row.
//
// Exit 0 = all checks passed, 1 = a check failed, 77 = no GPU.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/gemma4/hip/gemma4_moe.hpp"
#include "tests/testing/guarded_alloc.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace g4 = superroc::models::gemma4::gpu;

namespace {

int g_failures = 0;
int g_checks = 0;

#define G4_CHECK(cond, ...)                                    \
  do {                                                         \
    ++g_checks;                                                \
    if (!(cond)) {                                             \
      ++g_failures;                                            \
      std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                       \
      std::fprintf(stderr, "\n");                              \
    }                                                          \
  } while (0)

#define G4_HIP(e)                                                     \
  do {                                                                \
    const hipError_t err_ = (e);                                      \
    if (err_ != hipSuccess) {                                         \
      std::fprintf(stderr, "FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(err_));                          \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

// Fixed-seed generator (splitmix64), identical on every box.
struct Rng {
  std::uint64_t s;
  std::uint64_t Next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double Unit() {  // (0, 1)
    return (static_cast<double>(Next() >> 11) + 0.5) / 9007199254740992.0;
  }
};

// Device memory of the test, between two filled areas (a kernel that writes
// past the end of a buffer changes the filling and fails the check of the
// free). Every buffer is filled on the device before any launch reads it.
template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* p = superroc::test::GuardedAlloc(std::max<std::size_t>(count, 1) *
                                           sizeof(T));
    if (p == nullptr) {
      std::fprintf(stderr, "FAIL device buffer\n");
      std::exit(1);
    }
    data_ = static_cast<T*>(p);
  }
  // A buffer of count elements, uploaded from the given range.
  template<typename It>
  HipBuffer(std::size_t count, It first, It last) : HipBuffer(count) {
    std::vector<T> host(first, last);
    Upload(host);
  }
  ~HipBuffer() {
    if (data_ != nullptr && !superroc::test::GuardedFree(data_)) {
      ++g_failures;
      std::fprintf(stderr,
                   "FAIL a kernel wrote outside a buffer of %zu bytes\n",
                   count_ * sizeof(T));
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;

  T* get() const { return data_; }
  void Upload(const std::vector<T>& host) {
    if (host.size() != count_) {
      std::fprintf(stderr, "FAIL upload size\n");
      std::exit(1);
    }
    G4_HIP(hipMemcpy(data_, host.data(), count_ * sizeof(T),
                     hipMemcpyHostToDevice));
  }
  std::vector<T> Download() const {
    G4_HIP(hipDeviceSynchronize());
    std::vector<T> host(count_);
    G4_HIP(hipMemcpy(host.data(), data_, count_ * sizeof(T),
                     hipMemcpyDeviceToHost));
    return host;
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

// A matrix stack [n_mat][rows][k] in one of the block formats. Type 141:
// 32 weights in 21 bytes, random levels and a scale byte in 1..126. Type
// 101: 16 nibbles and one UE4M3 scale byte.
struct Mat {
  int qtype = 0;
  int n_mat = 0;
  int rows = 0;
  int k = 0;
  std::vector<std::uint8_t> bytes;

  std::size_t TypeSize() const {
    return qtype == SUPERROC_FP4_Q5_0_ROCMFP5
               ? static_cast<std::size_t>(superroc::core::kFp5BlockBytes)
               : 17U;
  }
  std::size_t Rb() const {
    return static_cast<std::size_t>(k / 32) * TypeSize();
  }
  const std::uint8_t* Row(int m, int r) const {
    return bytes.data() + (static_cast<std::size_t>(m) * rows + r) * Rb();
  }
  void Fill(int qt, int nm, int nr, int kk, std::uint64_t seed) {
    qtype = qt;
    n_mat = nm;
    rows = nr;
    k = kk;
    bytes.assign(static_cast<std::size_t>(nm) * nr * Rb(), 0);
    Rng rng{seed};
    if (qt == SUPERROC_FP4_Q5_0_ROCMFP5) {
      const std::size_t nblk = bytes.size() / TypeSize();
      for (std::size_t b = 0; b < nblk; ++b) {
        std::uint8_t* blk = bytes.data() + b * TypeSize();
        std::uint8_t level[32];
        for (int i = 0; i < 32; ++i) {
          level[i] = static_cast<std::uint8_t>(rng.Next() % 32);
        }
        for (int j = 0; j < 16; ++j) {
          blk[j] = static_cast<std::uint8_t>((level[j] & 0x0FU) |
                                             ((level[j + 16] & 0x0FU) << 4U));
        }
        std::uint32_t high = 0;
        for (int i = 0; i < 32; ++i) {
          high |= static_cast<std::uint32_t>((level[i] >> 4U) & 1U) << i;
        }
        std::memcpy(blk + 16, &high, 4);
        blk[20] = static_cast<std::uint8_t>(1 + rng.Next() % 126);
      }
      return;
    }
    static const std::uint8_t kUe[4] = {0x08, 0x10, 0x14, 0x18};
    const std::size_t nblk = bytes.size() / TypeSize();
    for (std::size_t b = 0; b < nblk; ++b) {
      std::uint8_t* blk = bytes.data() + b * TypeSize();
      const std::uint64_t r = rng.Next();
      for (int i = 0; i < 16; ++i) {
        blk[i] = static_cast<std::uint8_t>(rng.Next() & 0xFFU);
      }
      blk[16] = kUe[r & 3U];
    }
  }
  void Dequant(int m, int r, float* dst) const {
    const void* p = Row(m, r);
    const std::size_t kk = static_cast<std::size_t>(k);
    if (qtype == SUPERROC_FP4_Q5_0_ROCMFP5) {
      superroc::quant::DequantizeROCMFP5(p, dst, kk);
    } else {
      superroc::quant::DequantizeROCMFP4_Fast(p, dst, kk);
    }
  }
};

// x rows of exact Q8 values: per 32-block an exponent e in [4, 7], codes in
// [-127, 127] with one code of +-127, x = code * 2^-e. Both quantisers give
// these codes exactly.
std::vector<float> ExactQ8Rows(int rows, int k, std::uint64_t seed) {
  Rng rng{seed};
  std::vector<float> x(static_cast<std::size_t>(rows) * k);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < k / 32; ++b) {
      // The exponent is small enough that the F16 route's products stay
      // inside the half range even with the largest 5.25-bit scale (the
      // scale byte 126 stands for 14, the weights reach 434): the route
      // would otherwise overflow, and the rows would run on the union path.
      const float sc = std::ldexp(1.0F, -static_cast<int>(17 + rng.Next() % 4));
      const int peak = static_cast<int>(rng.Next() % 32);
      for (int j = 0; j < 32; ++j) {
        int code = static_cast<int>(rng.Next() % 255) - 127;
        if (j == peak) {
          code = (rng.Next() & 1U) != 0U ? 127 : -127;
        }
        x[static_cast<std::size_t>(r) * k + b * 32 + j] =
            static_cast<float>(code) * sc;
      }
    }
  }
  return x;
}

// The ids and the weights of n rows: n_used distinct experts of the n_expert
// and weights in (0, 1).
void RouteRows(int rows, int n_used, int n_expert, std::uint64_t seed,
               std::vector<std::int32_t>* ids, std::vector<float>* w) {
  Rng rng{seed};
  ids->assign(static_cast<std::size_t>(rows) * n_used, 0);
  w->assign(static_cast<std::size_t>(rows) * n_used, 0.0F);
  for (int r = 0; r < rows; ++r) {
    int got = 0;
    while (got < n_used) {
      const int c =
          static_cast<int>(rng.Next() % static_cast<std::uint64_t>(n_expert));
      bool dup = false;
      for (int i = 0; i < got; ++i) {
        dup = dup || (*ids)[static_cast<std::size_t>(r) * n_used + i] == c;
      }
      if (!dup) {
        (*ids)[static_cast<std::size_t>(r) * n_used + got] = c;
        (*w)[static_cast<std::size_t>(r) * n_used + got] =
            static_cast<float>(0.02 + 0.3 * rng.Unit());
        ++got;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// The CPU image
// ---------------------------------------------------------------------------

// Cache of dequantised matrices (one float matrix per (stack, index)).
struct DeqCache {
  std::map<std::pair<const Mat*, int>, std::vector<float>> m;
  const float* Get(const Mat& mat, int idx) {
    auto key = std::make_pair(&mat, idx);
    auto it = m.find(key);
    if (it != m.end()) {
      return it->second.data();
    }
    std::vector<float> f(static_cast<std::size_t>(mat.rows) * mat.k);
    for (int r = 0; r < mat.rows; ++r) {
      mat.Dequant(idx, r, f.data() + static_cast<std::size_t>(r) * mat.k);
    }
    return m.emplace(key, std::move(f)).first->second.data();
  }
};

// The GELU of the gemma4 kernels: the tanh form in f32.
float GeluTanhCpu(float g, float u) {
  const float c = 0.79788456080286535587989211986876F;
  const float a = 0.044715F;
  const float t = std::tanh(c * g * (1.0F + a * g * g));
  return 0.5F * g * (1.0F + t) * u;
}

double Dot(const float* a, const float* b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return s;
}

// The h row of one token: h[s * n_ff + j] = gelu(gate row j . x, up row j . x)
// with the gate rows [0, n_ff) and the up rows [n_ff, 2 n_ff) of the expert.
void CpuH(const Mat& gu, DeqCache& cache, const float* x, const int* ids,
          int n_used, int n_ff, std::vector<float>* h) {
  const int k = gu.k;
  h->assign(static_cast<std::size_t>(n_used) * n_ff, 0.0F);
  for (int s = 0; s < n_used; ++s) {
    const float* g = cache.Get(gu, ids[s]);
    const float* u = g + static_cast<std::size_t>(n_ff) * k;
    for (int j = 0; j < n_ff; ++j) {
      const float gv =
          static_cast<float>(Dot(g + static_cast<std::size_t>(j) * k, x, k));
      const float uv =
          static_cast<float>(Dot(u + static_cast<std::size_t>(j) * k, x, k));
      (*h)[static_cast<std::size_t>(s) * n_ff + j] = GeluTanhCpu(gv, uv);
    }
  }
}

// The single-token rule of superroc_fp4_quant_q8 (the value of largest
// magnitude, the first one on ties, sets d = max / 127; q = roundf(v / d)).
void Q8Codes(const float* v, int n, std::int8_t* q, float* d) {
  for (int b = 0; b < n / 32; ++b) {
    float amax = 0.0F;
    float mx = 0.0F;
    for (int j = 0; j < 32; ++j) {
      const float a = std::fabs(v[b * 32 + j]);
      if (a > amax) {
        amax = a;
        mx = v[b * 32 + j];
      }
    }
    const float dd = mx / 127.0F;
    const float id = dd != 0.0F ? 1.0F / dd : 0.0F;
    d[b] = dd;
    for (int j = 0; j < 32; ++j) {
      q[b * 32 + j] = static_cast<std::int8_t>(std::round(v[b * 32 + j] * id));
    }
  }
}

// Flags the h elements whose Q8 position lies within 0.005 of a rounding
// boundary (either rounding is then a correct result of the GPU's h).
void NearBoundary(const float* h, int n, const float* d,
                  std::vector<char>* near) {
  near->assign(static_cast<std::size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    if (d[i / 32] == 0.0F) {
      continue;
    }
    const double t = static_cast<double>(h[i]) / d[i / 32];
    const double f = t - std::floor(t);
    (*near)[static_cast<std::size_t>(i)] = std::fabs(f - 0.5) < 0.005 ? 1 : 0;
  }
}

// The image of one token for the union path: the h row goes to 8 bits, so
// the image does the same and the tolerance allows one code step for the h
// elements that sit on a rounding boundary.
void CpuImageQ8(const Mat& gu, const Mat& dn, DeqCache& cache, const float* x,
                const int* ids, const float* w, int n_used, int n_ff,
                std::vector<double>* y, std::vector<double>* mag,
                std::vector<double>* flip) {
  std::vector<float> h;
  CpuH(gu, cache, x, ids, n_used, n_ff, &h);
  const int nn = n_used * n_ff;
  std::vector<std::int8_t> q(static_cast<std::size_t>(nn));
  std::vector<float> d(static_cast<std::size_t>(nn / 32));
  Q8Codes(h.data(), nn, q.data(), d.data());
  std::vector<char> near;
  NearBoundary(h.data(), nn, d.data(), &near);
  const int k = dn.rows;
  y->assign(static_cast<std::size_t>(k), 0.0);
  mag->assign(static_cast<std::size_t>(k), 0.0);
  flip->assign(static_cast<std::size_t>(k), 0.0);
  for (int s = 0; s < n_used; ++s) {
    const float* dm = cache.Get(dn, ids[s]);
    for (int c = 0; c < k; ++c) {
      const float* row = dm + static_cast<std::size_t>(c) * n_ff;
      double acc = 0.0;
      double m = 0.0;
      double f = 0.0;
      for (int j = 0; j < n_ff; ++j) {
        const std::size_t o = static_cast<std::size_t>(s) * n_ff + j;
        const double p = static_cast<double>(row[j]) *
                         static_cast<double>(q[o]) *
                         static_cast<double>(d[o / 32]);
        acc += p;
        m += std::fabs(p);
        if (near[o] != 0) {
          f += std::fabs(static_cast<double>(row[j]) *
                         static_cast<double>(d[o / 32]));
        }
      }
      const double aw = std::fabs(static_cast<double>(w[s]));
      (*y)[static_cast<std::size_t>(c)] += static_cast<double>(w[s]) * acc;
      (*mag)[static_cast<std::size_t>(c)] += aw * m;
      (*flip)[static_cast<std::size_t>(c)] += aw * f;
    }
  }
}

// The image of one token for the F16 path: the h row stays in half, so the
// image uses the h values themselves.
void CpuImageHalf(const Mat& gu, const Mat& dn, DeqCache& cache, const float* x,
                  const int* ids, const float* w, int n_used, int n_ff,
                  std::vector<double>* y, std::vector<double>* mag) {
  std::vector<float> h;
  CpuH(gu, cache, x, ids, n_used, n_ff, &h);
  const int k = dn.rows;
  y->assign(static_cast<std::size_t>(k), 0.0);
  mag->assign(static_cast<std::size_t>(k), 0.0);
  for (int s = 0; s < n_used; ++s) {
    const float* dm = cache.Get(dn, ids[s]);
    for (int c = 0; c < k; ++c) {
      const float* row = dm + static_cast<std::size_t>(c) * n_ff;
      double acc = 0.0;
      double m = 0.0;
      for (int j = 0; j < n_ff; ++j) {
        const double hv =
            static_cast<double>(h[static_cast<std::size_t>(s) * n_ff + j]);
        const double p = static_cast<double>(row[j]) * hv;
        acc += p;
        m += std::fabs(p);
      }
      const double aw = std::fabs(static_cast<double>(w[s]));
      (*y)[static_cast<std::size_t>(c)] += static_cast<double>(w[s]) * acc;
      (*mag)[static_cast<std::size_t>(c)] += aw * m;
    }
  }
}

// The union path: |dy| <= 1e-5 * mag + 1.01 * flip. Returns the largest
// |dy| / (1e-5 * mag + 1.01 * flip) (<= 1 passes).
double YRatio(const float* gpu, const std::vector<double>& y,
              const std::vector<double>& mag, const std::vector<double>& flip) {
  double worst = 0.0;
  for (std::size_t c = 0; c < y.size(); ++c) {
    const double dy = std::fabs(static_cast<double>(gpu[c]) - y[c]);
    worst =
        std::max(worst, OrInf(dy / (1e-5 * mag[c] + 1.01 * flip[c] + 1e-30)));
  }
  return worst;
}

// The F16 path: the h row is kept in half, so its own step bounds the error:
// |dy| <= tol * mag.
double YRatioTol(const float* gpu, const std::vector<double>& y,
                 const std::vector<double>& mag, double tol) {
  double worst = 0.0;
  for (std::size_t c = 0; c < y.size(); ++c) {
    const double dy = std::fabs(static_cast<double>(gpu[c]) - y[c]);
    worst = std::max(worst, OrInf(dy / (tol * mag[c] + 1e-30)));
  }
  return worst;
}

// ---------------------------------------------------------------------------
// The paths
// ---------------------------------------------------------------------------

constexpr int kHidden = 2816;
constexpr int kExpertFf = 704;
constexpr int kExperts = 16;
constexpr int kUsed = 4;
// The F16 path keeps h and the down product in half, so its error against
// the double image is of the order of the half step (measured: 2e-3 of the
// magnitude sum at the 4-bit type, 2e-4 at the 5.25-bit one). The tolerance
// is ten times that.
constexpr double kF16Tol = 1e-2;

g4::Gemma4WeightType WType(int qtype) {
  return static_cast<g4::Gemma4WeightType>(qtype);
}

// The union path of n rows (the reply path at 141 is this path of one row).
g4::Gemma4Status LaunchUnion(int qtype, const std::uint8_t* gu,
                             const std::uint8_t* dn, const float* x,
                             const std::int32_t* ids, const float* w, int rows,
                             float* y) {
  return g4::Gemma4ExpertGeluVerify(
      WType(qtype), gu, dn, x, ids, w, static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(kUsed), static_cast<std::uint32_t>(kExperts),
      static_cast<std::uint32_t>(kHidden),
      static_cast<std::uint32_t>(kExpertFf), y, nullptr);
}

// The reply path of one row.
g4::Gemma4Status LaunchDecode(int qtype, const std::uint8_t* gu,
                              const std::uint8_t* dn, const float* x,
                              const std::int32_t* ids, const float* w,
                              float* y) {
  return g4::Gemma4ExpertGeluDecode(
      WType(qtype), gu, dn, x, ids, w, static_cast<std::uint32_t>(kUsed),
      static_cast<std::uint32_t>(kExperts), static_cast<std::uint32_t>(kHidden),
      static_cast<std::uint32_t>(kExpertFf), y, nullptr);
}

// The prompt path of n rows.
g4::Gemma4Status LaunchPrompt(int qtype, const std::uint8_t* gu,
                              const std::uint8_t* dn, const float* x,
                              const std::int32_t* ids, const float* w, int rows,
                              bool f16, float* y) {
  return g4::Gemma4ExpertGeluPrefill(
      WType(qtype), gu, dn, x, ids, w, static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(kUsed), static_cast<std::uint32_t>(kExperts),
      static_cast<std::uint32_t>(kHidden),
      static_cast<std::uint32_t>(kExpertFf), y, nullptr, f16, nullptr);
}

// The milliseconds of one launch, over `reps` launches.
double TimeMs(int qtype, bool union_path, int rows, int reps,
              const std::uint8_t* gu, const std::uint8_t* dn, const float* x,
              const std::int32_t* ids, const float* w, float* y) {
  const auto launch = [&] {
    const g4::Gemma4Status st =
        union_path ? LaunchUnion(qtype, gu, dn, x, ids, w, rows, y)
                   : LaunchPrompt(qtype, gu, dn, x, ids, w, rows, true, y);
    G4_CHECK(st == g4::Gemma4Status::kOk, "timing launch status %d",
             static_cast<int>(st));
  };
  launch();  // The scratch grows there.
  G4_HIP(hipDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) {
    launch();
  }
  G4_HIP(hipDeviceSynchronize());
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() /
         static_cast<double>(reps);
}

// ---------------------------------------------------------------------------
// The test of one type
// ---------------------------------------------------------------------------

void TestType(int qtype) {
  const bool five = (qtype == SUPERROC_FP4_Q5_0_ROCMFP5);
  DeqCache cache;
  Mat gu;
  Mat dn;
  gu.Fill(qtype, kExperts, 2 * kExpertFf, kHidden, 0x5A100ULL + qtype);
  dn.Fill(qtype, kExperts, kHidden, kExpertFf, 0x5A200ULL + qtype);
  // The row bytes of the kernels and of the file must agree.
  G4_CHECK(gu.Rb() ==
               static_cast<std::size_t>(superroc_fp4_row_bytes(qtype, kHidden)),
           "type %d row bytes %zu", qtype, gu.Rb());

  HipBuffer<std::uint8_t> d_gu(gu.bytes.size());
  HipBuffer<std::uint8_t> d_dn(dn.bytes.size());
  d_gu.Upload(gu.bytes);
  d_dn.Upload(dn.bytes);

  // --- the union path, rows 1 to 8 ---
  const std::vector<float> x8 = ExactQ8Rows(8, kHidden, 0x5B000ULL + qtype);
  std::vector<std::int32_t> ids8;
  std::vector<float> w8;
  RouteRows(8, kUsed, kExperts, 0x5C000ULL + qtype, &ids8, &w8);
  HipBuffer<float> d_x(x8.size());
  HipBuffer<std::int32_t> d_ids(ids8.size());
  HipBuffer<float> d_w(w8.size());
  d_x.Upload(x8);
  d_ids.Upload(ids8);
  d_w.Upload(w8);

  HipBuffer<float> d_y8(static_cast<std::size_t>(8) * kHidden);
  G4_CHECK(LaunchUnion(qtype, d_gu.get(), d_dn.get(), d_x.get(), d_ids.get(),
                       d_w.get(), 8, d_y8.get()) == g4::Gemma4Status::kOk,
           "union rows=8 status");
  const std::vector<float> y8 = d_y8.Download();

  double worst_union = 0.0;
  for (int i = 0; i < 8; ++i) {
    // The same row alone.
    HipBuffer<float> d_x1(
        kHidden, x8.begin() + static_cast<std::ptrdiff_t>(i) * kHidden,
        x8.begin() + static_cast<std::ptrdiff_t>(i + 1) * kHidden);
    HipBuffer<std::int32_t> d_ids1(
        static_cast<std::size_t>(kUsed),
        ids8.begin() + static_cast<std::ptrdiff_t>(i) * kUsed,
        ids8.begin() + static_cast<std::ptrdiff_t>(i + 1) * kUsed);
    HipBuffer<float> d_w1(
        static_cast<std::size_t>(kUsed),
        w8.begin() + static_cast<std::ptrdiff_t>(i) * kUsed,
        w8.begin() + static_cast<std::ptrdiff_t>(i + 1) * kUsed);
    HipBuffer<float> d_y1(kHidden);
    G4_CHECK(
        LaunchUnion(qtype, d_gu.get(), d_dn.get(), d_x1.get(), d_ids1.get(),
                    d_w1.get(), 1, d_y1.get()) == g4::Gemma4Status::kOk,
        "union rows=1 status");
    const std::vector<float> y1 = d_y1.Download();
    int bit_bad = 0;
    for (int c = 0; c < kHidden; ++c) {
      if (std::memcmp(&y1[static_cast<std::size_t>(c)],
                      &y8[static_cast<std::size_t>(i) * kHidden + c],
                      sizeof(float)) != 0) {
        ++bit_bad;
      }
    }
    G4_CHECK(bit_bad == 0,
             "type %d row %d: %d of %d elements differ from the pass of 8",
             qtype, i, bit_bad, kHidden);
    // The image of that row.
    std::vector<double> y;
    std::vector<double> mag;
    std::vector<double> flip;
    CpuImageQ8(gu, dn, cache, x8.data() + static_cast<std::size_t>(i) * kHidden,
               ids8.data() + static_cast<std::size_t>(i) * kUsed,
               w8.data() + static_cast<std::size_t>(i) * kUsed, kUsed,
               kExpertFf, &y, &mag, &flip);
    const double ratio = YRatio(y1.data(), y, mag, flip);
    worst_union = std::max(worst_union, OrInf(ratio));
    G4_CHECK(ratio <= 1.0, "type %d row %d: y over 1e-5 (%.3f)", qtype, i,
             ratio);
  }
  std::printf("UNION type=%d rows=8 worst_ratio=%.3e rel=%.3e\n", qtype,
              worst_union, worst_union * 1e-5);

  // --- the reply path of one row ---
  {
    HipBuffer<float> d_yd(kHidden);
    G4_CHECK(LaunchDecode(qtype, d_gu.get(), d_dn.get(), d_x.get(), d_ids.get(),
                          d_w.get(), d_yd.get()) == g4::Gemma4Status::kOk,
             "decode status");
    const std::vector<float> yd = d_yd.Download();
    std::vector<double> y;
    std::vector<double> mag;
    std::vector<double> flip;
    CpuImageQ8(gu, dn, cache, x8.data(), ids8.data(), w8.data(), kUsed,
               kExpertFf, &y, &mag, &flip);
    const double ratio = YRatio(yd.data(), y, mag, flip);
    std::printf("DECODE type=%d worst_ratio=%.3e rel=%.3e\n", qtype, ratio,
                ratio * 1e-5);
    G4_CHECK(ratio <= 1.0, "type %d: decode y over 1e-5 (%.3f)", qtype, ratio);
    if (five) {
      // At 141 the reply is the union path of one row: the same bits.
      int bit_bad = 0;
      for (int c = 0; c < kHidden; ++c) {
        if (std::memcmp(&yd[static_cast<std::size_t>(c)],
                        &y8[static_cast<std::size_t>(c)], sizeof(float)) != 0) {
          ++bit_bad;
        }
      }
      G4_CHECK(bit_bad == 0,
               "type 141: the reply row differs from the union row in %d of %d "
               "elements",
               bit_bad, kHidden);
    }
  }

  // --- the prompt path: 9, 64 and 600 rows ---
  for (int rows : {9, 64, 600}) {
    const std::vector<float> x = ExactQ8Rows(
        rows, kHidden, 0x5D000ULL + qtype + static_cast<std::uint64_t>(rows));
    std::vector<std::int32_t> ids;
    std::vector<float> w;
    RouteRows(rows, kUsed, kExperts,
              0x5E000ULL + qtype + static_cast<std::uint64_t>(rows), &ids, &w);
    HipBuffer<float> d_xp(x.size());
    HipBuffer<std::int32_t> d_idsp(ids.size());
    HipBuffer<float> d_wp(w.size());
    d_xp.Upload(x);
    d_idsp.Upload(ids);
    d_wp.Upload(w);
    HipBuffer<float> d_yp(static_cast<std::size_t>(rows) * kHidden);
    for (int f16 = 0; f16 < 2; ++f16) {
      G4_CHECK(LaunchPrompt(qtype, d_gu.get(), d_dn.get(), d_xp.get(),
                            d_idsp.get(), d_wp.get(), rows, f16 != 0,
                            d_yp.get()) == g4::Gemma4Status::kOk,
               "prompt rows=%d f16=%d status", rows, f16);
      const std::vector<float> yp = d_yp.Download();
      // The image of the sampled rows.
      const int stride = std::max(1, rows / 8);
      double worst = 0.0;
      int checked = 0;
      for (int r = 0; r < rows; r += stride) {
        std::vector<double> y;
        std::vector<double> mag;
        std::vector<double> flip;
        if (f16 != 0) {
          CpuImageHalf(gu, dn, cache,
                       x.data() + static_cast<std::size_t>(r) * kHidden,
                       ids.data() + static_cast<std::size_t>(r) * kUsed,
                       w.data() + static_cast<std::size_t>(r) * kUsed, kUsed,
                       kExpertFf, &y, &mag);
          worst = std::max(
              worst,
              OrInf(YRatioTol(yp.data() + static_cast<std::size_t>(r) * kHidden,
                              y, mag, kF16Tol)));
        } else {
          CpuImageQ8(gu, dn, cache,
                     x.data() + static_cast<std::size_t>(r) * kHidden,
                     ids.data() + static_cast<std::size_t>(r) * kUsed,
                     w.data() + static_cast<std::size_t>(r) * kUsed, kUsed,
                     kExpertFf, &y, &mag, &flip);
          worst = std::max(
              worst,
              OrInf(YRatio(yp.data() + static_cast<std::size_t>(r) * kHidden, y,
                           mag, flip)));
        }
        ++checked;
      }
      std::printf(
          "PROMPT type=%d rows=%d f16=%d checked=%d worst_ratio=%.3e "
          "rel=%.3e\n",
          qtype, rows, f16, checked, worst,
          worst * (f16 != 0 ? kF16Tol : 1e-5));
      if (f16 != 0) {
        G4_CHECK(worst <= 1.0, "type %d rows %d f16: y over %g (%.3f)", qtype,
                 rows, kF16Tol, worst);
      } else {
        G4_CHECK(worst <= 1.0, "type %d rows %d: y over 1e-5 (%.3f)", qtype,
                 rows, worst);
      }
    }
  }

  // --- one flipped weight byte must leave the tolerance ---
  {
    // The scale byte of the first down block of the expert of the first slot
    // of the first row: one bit of it changes the scale of that block, so
    // every output row that block feeds changes. The byte is at 20 in the
    // 5.25-bit block (21 bytes) and at 16 in the 4-bit fast block (17).
    const std::size_t expert = static_cast<std::size_t>(ids8[0]);
    const std::size_t scale_at = (qtype == SUPERROC_FP4_Q5_0_ROCMFP5) ? 20 : 16;
    const std::size_t off =
        (expert * static_cast<std::size_t>(kHidden)) * dn.Rb() + scale_at;
    G4_CHECK(off < dn.bytes.size(), "the flipped byte is inside the tensor");
    std::vector<std::uint8_t> flipped = dn.bytes;
    flipped[off] = static_cast<std::uint8_t>(flipped[off] ^ 0x40U);
    HipBuffer<float> d_yf(kHidden);
    G4_CHECK(LaunchUnion(qtype, d_gu.get(), d_dn.get(), d_x.get(), d_ids.get(),
                         d_w.get(), 1, d_yf.get()) == g4::Gemma4Status::kOk,
             "union rows=1 status");
    const std::vector<float> before = d_yf.Download();
    d_dn.Upload(flipped);
    G4_CHECK(LaunchUnion(qtype, d_gu.get(), d_dn.get(), d_x.get(), d_ids.get(),
                         d_w.get(), 1, d_yf.get()) == g4::Gemma4Status::kOk,
             "union rows=1 status");
    const std::vector<float> after = d_yf.Download();
    d_dn.Upload(dn.bytes);
    std::vector<double> y;
    std::vector<double> mag;
    std::vector<double> flip;
    CpuImageQ8(gu, dn, cache, x8.data(), ids8.data(), w8.data(), kUsed,
               kExpertFf, &y, &mag, &flip);
    // The flipped weight must break the check of the row.
    double worst = 0.0;
    for (int c = 0; c < kHidden; ++c) {
      const double dy =
          std::fabs(static_cast<double>(after[static_cast<std::size_t>(c)]) -
                    static_cast<double>(before[static_cast<std::size_t>(c)]));
      worst = std::max(
          worst, OrInf(dy / (1e-5 * mag[static_cast<std::size_t>(c)] + 1e-30)));
    }
    std::printf("FLIP type=%d worst_ratio=%.3e\n", qtype, worst);
    G4_CHECK(worst > 1.0,
             "type %d: the flipped weight byte stayed inside the tolerance "
             "(%.3f)",
             qtype, worst);
  }

  // --- the times ---
  {
    HipBuffer<float> d_x4(static_cast<std::size_t>(4) * kHidden);
    d_x4.Upload(std::vector<float>(x8.begin(), x8.begin() + 4 * kHidden));
    HipBuffer<std::int32_t> d_ids4(static_cast<std::size_t>(4) * kUsed);
    d_ids4.Upload(
        std::vector<std::int32_t>(ids8.begin(), ids8.begin() + 4 * kUsed));
    HipBuffer<float> d_w4(static_cast<std::size_t>(4) * kUsed);
    d_w4.Upload(std::vector<float>(w8.begin(), w8.begin() + 4 * kUsed));
    HipBuffer<float> d_yt(4 * kHidden);
    for (int rows : {1, 4}) {
      const double ms =
          TimeMs(qtype, true, rows, 20, d_gu.get(), d_dn.get(), d_x4.get(),
                 d_ids4.get(), d_w4.get(), d_yt.get());
      std::printf("TIMING type=%d path=union rows=%d ms=%.4f\n", qtype, rows,
                  ms);
    }
  }
  {
    const int rows = 600;
    const std::vector<float> x = ExactQ8Rows(rows, kHidden, 0x5F000ULL + qtype);
    std::vector<std::int32_t> ids;
    std::vector<float> w;
    RouteRows(rows, kUsed, kExperts, 0x60000ULL + qtype, &ids, &w);
    HipBuffer<float> d_xp(x.size());
    HipBuffer<std::int32_t> d_idsp(ids.size());
    HipBuffer<float> d_wp(w.size());
    d_xp.Upload(x);
    d_idsp.Upload(ids);
    d_wp.Upload(w);
    HipBuffer<float> d_yt(static_cast<std::size_t>(rows) * kHidden);
    for (int rows_p : {1, 4, 600}) {
      const double ms =
          TimeMs(qtype, false, rows_p, rows_p > 8 ? 3 : 20, d_gu.get(),
                 d_dn.get(), d_xp.get(), d_idsp.get(), d_wp.get(), d_yt.get());
      std::printf("TIMING type=%d path=prompt rows=%d ms=%.4f\n", qtype, rows_p,
                  ms);
    }
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  TestType(SUPERROC_FP4_Q5_0_ROCMFP5);
  TestType(SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
  std::printf("RESULT %s checks=%d failures=%d\n",
              g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
