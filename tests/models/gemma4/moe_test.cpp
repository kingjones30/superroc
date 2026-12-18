// gemma4 MoE operators on synthetic data (no model file).
//
// gemma4_moe_test (label gemma4_unit):
//  * Router (Gemma4RouteRows): ids equal to a CPU reference (softmax in
//    double, stable sort, descending) and weights within 1 ulp of the CPU
//    double result rounded to f32, on random logits, tie rows and
//    non-finite rows.
//  * Expert and dense GELU feed-forward, decode (one row): staged against a
//    double-accumulated CPU image of the same quantised operands: the GPU's
//    pre-quantisation h within 1e-5 of the slot's max |h|, the GPU's Q8_1 h
//    codes equal to the CPU quantiser applied to that h, and y within 1e-5
//    of the absolute magnitude sum of its products (CPU down with the GPU's
//    h codes). Types 100, 101 and Q8_0.
//  * Expert and dense GELU feed-forward, prompt pass (1..2048 rows): y
//    against the CPU image within 1e-5 of the magnitude sum plus, for every
//    h element whose CPU value lies within 0.005 of a Q8 rounding boundary,
//    one code step times its down products (a rounding there may land on
//    either side).
// Inputs x are exact Q8 values (integer codes times a power of two, one
// code of 127 per block), so both quantisers give the CPU's codes exactly.
// Weights: random FP4 nibbles / int8 codes with block scales drawn from four
// values, decoded on the CPU by the library's dequantisers.
//
// gemma4_moe_shared_test (label gemma4_shared, GEMMA4_MOE_SHARED_ONLY): only
// the OLD entry points of the shared kernels (SwiGLU and SiTU expert FFN,
// batch SiTU, SiTU prompt pass) on fixed synthetic data; each output is run
// twice (must be equal) and printed as a 64-bit FNV-1a hash. A build of the
// base tree and a build of the changed tree must print the same hashes; with
// G4_SHARED_GOLDEN=<file> the hashes are compared with that file.
//
// Exit 0 = all checks passed, 1 = a check failed, 77 = no GPU.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#if !defined(GEMMA4_MOE_SHARED_ONLY)
#include "src/models/gemma4/hip/gemma4_moe.hpp"
#endif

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
  float Normal() {
    const double u1 = Unit();
    const double u2 = Unit();
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.283185307179586 * u2));
  }
};

template<typename T>
struct Dev {
  T* p = nullptr;
  std::size_t n = 0;
  explicit Dev(std::size_t count) : n(count) {
    G4_HIP(hipMalloc(reinterpret_cast<void**>(&p),
                     std::max<std::size_t>(count, 1) * sizeof(T)));
  }
  ~Dev() { (void)hipFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void Put(const std::vector<T>& h) {
    G4_HIP(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> Get() const {
    std::vector<T> h(n);
    G4_HIP(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
  }
};

// ---------------------------------------------------------------------------
// Synthetic weights and the CPU image of the quantised operands
// ---------------------------------------------------------------------------

int TypeSize(int qtype) {
  if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4) {
    return 18;
  }
  if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST) {
    return 17;
  }
  return 34;  // Q8_0
}

std::size_t RowBytes(int qtype, int k) {
  return static_cast<std::size_t>(k / 32) *
         static_cast<std::size_t>(TypeSize(qtype));
}

// A matrix stack [n_mat][rows][k] in one of the three formats. FP4 blocks:
// random nibbles, UE4M3 scale bytes from {0x08, 0x10, 0x14, 0x18} (2^-7,
// 2^-6, 1.5 * 2^-6, 2^-5), type 100 two per block; Q8_0: f16 scales from
// {2^-7, 2^-6, 1.5 * 2^-6, 2^-5} and random int8 codes.
struct Mat {
  int qtype = 0;
  int n_mat = 0;
  int rows = 0;
  int k = 0;
  std::vector<std::uint8_t> bytes;

  std::size_t Rb() const { return RowBytes(qtype, k); }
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
    const int tsz = TypeSize(qt);
    const std::size_t nblk = bytes.size() / static_cast<std::size_t>(tsz);
    static const std::uint8_t kUe[4] = {0x08, 0x10, 0x14, 0x18};
    static const std::uint16_t kF16[4] = {0x2000, 0x2400, 0x2600, 0x2800};
    for (std::size_t b = 0; b < nblk; ++b) {
      std::uint8_t* blk = bytes.data() + b * static_cast<std::size_t>(tsz);
      const std::uint64_t r = rng.Next();
      if (qt == SUPERROC_FP4_Q8_0) {
        const std::uint16_t d = kF16[r & 3U];
        blk[0] = static_cast<std::uint8_t>(d & 0xFFU);
        blk[1] = static_cast<std::uint8_t>(d >> 8);
        for (int i = 0; i < 32; ++i) {
          blk[2 + i] = static_cast<std::uint8_t>(rng.Next() & 0xFFU);
        }
        continue;
      }
      for (int i = 0; i < 16; ++i) {
        blk[i] = static_cast<std::uint8_t>(rng.Next() & 0xFFU);
      }
      blk[16] = kUe[r & 3U];
      if (qt == SUPERROC_FP4_Q4_0_ROCMFP4) {
        blk[17] = kUe[(r >> 2) & 3U];
      }
    }
  }
  void Dequant(int m, int r, float* dst) const {
    const void* p = Row(m, r);
    const std::size_t kk = static_cast<std::size_t>(k);
    if (qtype == SUPERROC_FP4_Q8_0) {
      superroc::quant::DequantizeQ8_0(p, dst, kk);
    } else if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4) {
      superroc::quant::DequantizeROCMFP4_Dual(p, dst, kk);
    } else {
      superroc::quant::DequantizeROCMFP4_Fast(p, dst, kk);
    }
  }
};

// x rows of exact Q8 values: per 32-block an exponent e in [4, 7], codes in
// [-127, 127] with one code of +-127, x = code * 2^-e.
std::vector<float> ExactQ8Rows(int rows, int k, std::uint64_t seed) {
  Rng rng{seed};
  std::vector<float> x(static_cast<std::size_t>(rows) * k);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < k / 32; ++b) {
      const float sc = std::ldexp(1.0F, -static_cast<int>(4 + rng.Next() % 4));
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

std::uint64_t Fnv(const void* p, std::size_t n) {
  const auto* b = static_cast<const std::uint8_t*>(p);
  std::uint64_t h = 1469598103934665603ULL;
  for (std::size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
  return h;
}

#if !defined(GEMMA4_MOE_SHARED_ONLY)

namespace g4 = superroc::models::gemma4::gpu;

// Distance in units in the last place between two finite floats.
std::int64_t UlpDistance(float a, float b) {
  std::int32_t ia = 0;
  std::int32_t ib = 0;
  std::memcpy(&ia, &a, sizeof(a));
  std::memcpy(&ib, &b, sizeof(b));
  const std::int64_t la = ia < 0 ? std::int64_t{INT32_MIN} - ia : ia;
  const std::int64_t lb = ib < 0 ? std::int64_t{INT32_MIN} - ib : ib;
  return la > lb ? la - lb : lb - la;
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

// The contract's routing in double: softmax over all experts, the n_used
// largest probabilities in descending order (stable: ties -> lower id),
// w = p / max(sum of the selected p, 6.103515625e-5) * scale[id], rounded
// once to f32. NaN logits count as -inf; an infinite maximum gives the
// experts equal to it equal shares (the limit of the softmax).
void CpuRoute(const float* lg, const float* scale, int n_expert, int n_used,
              std::int32_t* ids, float* w) {
  std::vector<double> l(static_cast<std::size_t>(n_expert));
  double mx = -std::numeric_limits<double>::infinity();
  for (int e = 0; e < n_expert; ++e) {
    const float x = lg[e];
    l[static_cast<std::size_t>(e)] =
        std::isnan(x) ? -std::numeric_limits<double>::infinity() : x;
    mx = std::max(mx, l[static_cast<std::size_t>(e)]);
  }
  std::vector<double> p(static_cast<std::size_t>(n_expert));
  double sum = 0.0;
  for (int e = 0; e < n_expert; ++e) {
    const double le = l[static_cast<std::size_t>(e)];
    double v = 0.0;
    if (std::isinf(mx)) {
      v = le == mx ? 1.0 : 0.0;
    } else {
      v = std::exp(le - mx);
    }
    p[static_cast<std::size_t>(e)] = v;
    sum += v;
  }
  for (double& v : p) {
    v /= sum;
  }
  // Rank by the logit (strictly monotone with p in exact arithmetic; the
  // double p of two different f32 logits never tie), ties -> lower id.
  std::vector<int> order(static_cast<std::size_t>(n_expert));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return l[static_cast<std::size_t>(a)] > l[static_cast<std::size_t>(b)];
  });
  double sel = 0.0;
  for (int r = 0; r < n_used; ++r) {
    sel += p[static_cast<std::size_t>(order[static_cast<std::size_t>(r)])];
  }
  const double total = std::max(sel, 6.103515625e-5);
  for (int r = 0; r < n_used; ++r) {
    const int e = order[static_cast<std::size_t>(r)];
    ids[r] = e;
    double v = p[static_cast<std::size_t>(e)] / total;
    if (scale != nullptr) {
      v *= static_cast<double>(scale[e]);
    }
    w[r] = static_cast<float>(v);
  }
}

void TestRoute() {
  constexpr int kExpert = 128;
  constexpr int kUsed = 8;
  constexpr int kRandomRows = 4096;
  Rng rng{0x5EED0001ULL};
  std::vector<float> scale(kExpert);
  for (float& s : scale) {
    s = static_cast<float>(0.98 + 0.05 * rng.Unit());
  }
  std::vector<float> logits;
  // Random rows: normal * 3.
  for (int r = 0; r < kRandomRows; ++r) {
    for (int e = 0; e < kExpert; ++e) {
      logits.push_back(3.0F * rng.Normal());
    }
  }
  // Tie rows: equal logits inside the top 8, and across the 8/9 cut.
  const int tie_begin = kRandomRows;
  for (int r = 0; r < 64; ++r) {
    std::vector<float> row(kExpert);
    for (float& v : row) {
      v = rng.Normal();
    }
    const int a = static_cast<int>(rng.Next() % kExpert);
    const int b = static_cast<int>(rng.Next() % kExpert);
    const int c = static_cast<int>(rng.Next() % kExpert);
    if ((r & 1) == 0) {
      // Three experts share the largest logit.
      row[static_cast<std::size_t>(a)] = 5.0F;
      row[static_cast<std::size_t>(b)] = 5.0F;
      row[static_cast<std::size_t>(c)] = 5.0F;
    } else {
      // Twelve experts share one value that straddles the 8/9 cut.
      for (int i = 0; i < 12; ++i) {
        row[static_cast<std::size_t>((a + 11 * i) % kExpert)] = 4.0F;
      }
    }
    logits.insert(logits.end(), row.begin(), row.end());
  }
  // All-equal row (uniform over the 8 lowest ids).
  logits.insert(logits.end(), kExpert, 0.25F);
  // Non-finite rows: one +inf, two +inf, NaNs among finite, all -inf.
  {
    std::vector<float> row(kExpert, 0.0F);
    row[17] = std::numeric_limits<float>::infinity();
    logits.insert(logits.end(), row.begin(), row.end());
    row[90] = std::numeric_limits<float>::infinity();
    logits.insert(logits.end(), row.begin(), row.end());
    for (int e = 0; e < kExpert; ++e) {
      row[static_cast<std::size_t>(e)] = rng.Normal();
    }
    row[3] = std::numeric_limits<float>::quiet_NaN();
    row[64] = std::numeric_limits<float>::quiet_NaN();
    logits.insert(logits.end(), row.begin(), row.end());
    logits.insert(logits.end(), kExpert,
                  -std::numeric_limits<float>::infinity());
  }
  const int rows = static_cast<int>(logits.size() / kExpert);

  Dev<float> d_logits(logits.size());
  Dev<float> d_scale(kExpert);
  Dev<std::int32_t> d_ids(static_cast<std::size_t>(rows) * kUsed);
  Dev<float> d_w(static_cast<std::size_t>(rows) * kUsed);
  d_logits.Put(logits);
  d_scale.Put(scale);
  for (int with_scale = 0; with_scale < 2; ++with_scale) {
    const g4::Gemma4Status st =
        g4::Gemma4RouteRows(d_logits.p, with_scale != 0 ? d_scale.p : nullptr,
                            static_cast<std::uint32_t>(rows), kExpert, kUsed,
                            d_ids.p, d_w.p, nullptr);
    G4_CHECK(st == g4::Gemma4Status::kOk, "route launch %d",
             static_cast<int>(st));
    G4_HIP(hipDeviceSynchronize());
    const std::vector<std::int32_t> ids = d_ids.Get();
    const std::vector<float> w = d_w.Get();
    int id_bad = 0;
    int w_bad = 0;
    std::int64_t max_ulp = 0;
    int tie_rows_ok = 0;
    for (int r = 0; r < rows; ++r) {
      std::int32_t cid[kUsed];
      float cw[kUsed];
      CpuRoute(logits.data() + static_cast<std::size_t>(r) * kExpert,
               with_scale != 0 ? scale.data() : nullptr, kExpert, kUsed, cid,
               cw);
      bool row_ok = true;
      for (int s = 0; s < kUsed; ++s) {
        const std::size_t o =
            static_cast<std::size_t>(r) * kUsed + static_cast<std::size_t>(s);
        if (ids[o] != cid[s]) {
          if (id_bad < 5) {
            std::fprintf(stderr, "route row %d slot %d id gpu %d cpu %d\n", r,
                         s, ids[o], cid[s]);
          }
          ++id_bad;
          row_ok = false;
        }
        const std::int64_t u = UlpDistance(w[o], cw[s]);
        max_ulp = std::max(max_ulp, u);
        if (u > 1) {
          if (w_bad < 5) {
            std::fprintf(stderr, "route row %d slot %d w gpu %.9g cpu %.9g\n",
                         r, s, static_cast<double>(w[o]),
                         static_cast<double>(cw[s]));
          }
          ++w_bad;
          row_ok = false;
        }
      }
      if (r >= tie_begin && row_ok) {
        ++tie_rows_ok;
      }
    }
    std::printf(
        "ROUTE scale=%d rows=%d id_mismatch=%d weight_over_1ulp=%d "
        "max_ulp=%lld special_rows_ok=%d/%d\n",
        with_scale, rows, id_bad, w_bad, static_cast<long long>(max_ulp),
        tie_rows_ok, rows - tie_begin);
    G4_CHECK(id_bad == 0, "route ids differ in %d slots", id_bad);
    G4_CHECK(w_bad == 0, "route weights over 1 ulp in %d slots", w_bad);
  }
  // Argument checks: refused before any launch.
  G4_CHECK(
      g4::Gemma4RouteRows(nullptr, nullptr, 1, kExpert, kUsed, d_ids.p, d_w.p,
                          nullptr) == g4::Gemma4Status::kBadArgument,
      "null logits refused");
  G4_CHECK(
      g4::Gemma4RouteRows(d_logits.p, nullptr, 1, 257, kUsed, d_ids.p, d_w.p,
                          nullptr) == g4::Gemma4Status::kBadArgument,
      "n_expert 257 refused");
  G4_CHECK(
      g4::Gemma4RouteRows(d_logits.p, nullptr, 1, kExpert, 9, d_ids.p, d_w.p,
                          nullptr) == g4::Gemma4Status::kBadArgument,
      "n_used 9 refused");
  G4_CHECK(
      g4::Gemma4RouteRows(d_logits.p, nullptr, 0, kExpert, kUsed, d_ids.p,
                          d_w.p, nullptr) == g4::Gemma4Status::kBadArgument,
      "zero rows refused");
}

// The single-token Q8_1 rule of superroc_fp4_quant_q8 (the value of largest
// magnitude, first one on ties, sets d = max / 127; q = roundf(v / d)).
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

// One row of the GELU FFN: per slot s, h_s[j] = gelu(G x) * (U x) from the
// dequantised gate/up rows (gate rows [0, n_ff) and up rows [up0, up0+n_ff)
// of matrix ids[s] of `gu`, or of the separate `up` stack when up != null).
void CpuH(const Mat& gu, const Mat* up, DeqCache& cache, const float* x,
          const int* ids, int n_used, int n_ff, std::vector<float>* h) {
  const int k = gu.k;
  const int up0 = up != nullptr ? 0 : n_ff;
  h->assign(static_cast<std::size_t>(n_used) * n_ff, 0.0F);
  for (int s = 0; s < n_used; ++s) {
    const float* g = cache.Get(gu, ids[s]);
    const float* u = up != nullptr ? cache.Get(*up, ids[s])
                                   : g + static_cast<std::size_t>(up0) * k;
    for (int j = 0; j < n_ff; ++j) {
      const float gv =
          static_cast<float>(Dot(g + static_cast<std::size_t>(j) * k, x, k));
      const float uv =
          static_cast<float>(Dot(u + static_cast<std::size_t>(j) * k, x, k));
      (*h)[static_cast<std::size_t>(s) * n_ff + j] = GeluTanhCpu(gv, uv);
    }
  }
}

// y[c] = sum_s w_s * (D_s row c . hq_s) with the magnitude sum and, when
// `near` is given, the bound of a one-code flip of every flagged h element.
void CpuDown(const Mat& down, DeqCache& cache, const int* ids, const float* w,
             int n_used, int n_ff, const std::int8_t* q, const float* d,
             const std::vector<char>* near, std::vector<double>* y,
             std::vector<double>* mag, std::vector<double>* flip) {
  const int k = down.rows;
  y->assign(static_cast<std::size_t>(k), 0.0);
  mag->assign(static_cast<std::size_t>(k), 0.0);
  flip->assign(static_cast<std::size_t>(k), 0.0);
  std::vector<float> hq(static_cast<std::size_t>(n_ff));
  for (int s = 0; s < n_used; ++s) {
    const float* dm = cache.Get(down, ids[s]);
    for (int j = 0; j < n_ff; ++j) {
      const std::size_t o = static_cast<std::size_t>(s) * n_ff + j;
      hq[static_cast<std::size_t>(j)] = static_cast<float>(q[o]) * d[o / 32];
    }
    for (int c = 0; c < k; ++c) {
      const float* row = dm + static_cast<std::size_t>(c) * n_ff;
      double acc = 0.0;
      double m = 0.0;
      double f = 0.0;
      for (int j = 0; j < n_ff; ++j) {
        const double p = static_cast<double>(row[j]) * hq[j];
        acc += p;
        m += std::fabs(p);
        if (near != nullptr &&
            (*near)[static_cast<std::size_t>(s) * n_ff + j] != 0) {
          f += std::fabs(static_cast<double>(row[j]) *
                         d[(static_cast<std::size_t>(s) * n_ff + j) / 32]);
        }
      }
      const double aw = std::fabs(static_cast<double>(w[s]));
      (*y)[static_cast<std::size_t>(c)] += static_cast<double>(w[s]) * acc;
      (*mag)[static_cast<std::size_t>(c)] += aw * m;
      (*flip)[static_cast<std::size_t>(c)] += aw * f;
    }
  }
}

// Largest |dy| / mag since the last reset, for the report.
double g_rel_worst = 0.0;

// GPU y against the CPU result: |dy| <= 1e-5 * mag + 1.01 * flip + 1e-30.
// Returns the largest |dy| / (1e-5 * mag + 1.01 * flip) (<= 1 passes).
double YRatio(const float* gpu, const std::vector<double>& y,
              const std::vector<double>& mag, const std::vector<double>& flip) {
  double worst = 0.0;
  for (std::size_t c = 0; c < y.size(); ++c) {
    const double dy = std::fabs(static_cast<double>(gpu[c]) - y[c]);
    worst = std::max(worst, dy / (1e-5 * mag[c] + 1.01 * flip[c] + 1e-30));
    g_rel_worst = std::max(g_rel_worst, dy / (mag[c] + 1e-30));
  }
  return worst;
}

// Flags h elements whose Q8 position lies within 0.005 of a rounding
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

// ---------------------------------------------------------------------------
// GELU feed-forward, decode
// ---------------------------------------------------------------------------

// Checks one decode call that just ran on the null stream: GPU hs and MOE_H
// codes peeked from slot set 0, y read back.
void CheckDecode(const char* what, const Mat& gu, const Mat* up,
                 const Mat& down, const float* x, const int* ids,
                 const float* w, int n_used, int n_ff, const float* y_gpu,
                 DeqCache& cache) {
  const int nn = n_used * n_ff;
  std::vector<float> h_gpu(static_cast<std::size_t>(nn));
  std::vector<std::int8_t> q_gpu(static_cast<std::size_t>(nn));
  std::vector<float> d_gpu(static_cast<std::size_t>(nn / 32));
  G4_CHECK(superroc_fp4_moe_hs_peek(h_gpu.data(), nn) == 0, "%s hs peek", what);
  G4_CHECK(superroc_fp4_q8_peek(SUPERROC_FP4_Q8_SLOT_MOE_H, q_gpu.data(),
                                d_gpu.data(), nn) == 0,
           "%s codes peek", what);
  std::vector<float> h_cpu;
  CpuH(gu, up, cache, x, ids, n_used, n_ff, &h_cpu);
  // Stage 1: h within 1e-5 of each slot's max |h|.
  double h_ratio = 0.0;
  for (int s = 0; s < n_used; ++s) {
    double hmax = 0.0;
    for (int j = 0; j < n_ff; ++j) {
      hmax =
          std::max(hmax, std::fabs(static_cast<double>(
                             h_cpu[static_cast<std::size_t>(s) * n_ff + j])));
    }
    for (int j = 0; j < n_ff; ++j) {
      const std::size_t o = static_cast<std::size_t>(s) * n_ff + j;
      h_ratio = std::max(h_ratio,
                         std::fabs(static_cast<double>(h_gpu[o]) - h_cpu[o]) /
                             (1e-5 * hmax + 1e-30));
    }
  }
  // Stage 2: the GPU's codes are the Q8_1 rule applied to the GPU's h.
  std::vector<std::int8_t> q_ref(static_cast<std::size_t>(nn));
  std::vector<float> d_ref(static_cast<std::size_t>(nn / 32));
  Q8Codes(h_gpu.data(), nn, q_ref.data(), d_ref.data());
  int code_bad = 0;
  for (int i = 0; i < nn; ++i) {
    code_bad += q_ref[static_cast<std::size_t>(i)] !=
                q_gpu[static_cast<std::size_t>(i)];
  }
  int scale_bad = 0;
  for (int b = 0; b < nn / 32; ++b) {
    scale_bad +=
        std::memcmp(&d_ref[static_cast<std::size_t>(b)],
                    &d_gpu[static_cast<std::size_t>(b)], sizeof(float)) != 0;
  }
  // Stage 3: y against the CPU down product of the GPU's codes.
  std::vector<double> y;
  std::vector<double> mag;
  std::vector<double> flip;
  CpuDown(down, cache, ids, w, n_used, n_ff, q_gpu.data(), d_gpu.data(),
          nullptr, &y, &mag, &flip);
  g_rel_worst = 0.0;
  const double y_ratio = YRatio(y_gpu, y, mag, flip);
  std::printf(
      "DECODE %s h_err/1e-5=%.3f code_mismatch=%d scale_mismatch=%d "
      "y_err/1e-5=%.3f (max |dy|/mag %.2e)\n",
      what, h_ratio, code_bad, scale_bad, y_ratio, g_rel_worst);
  G4_CHECK(h_ratio <= 1.0, "%s h over 1e-5 (%.3f)", what, h_ratio);
  G4_CHECK(code_bad == 0 && scale_bad == 0, "%s codes differ %d/%d", what,
           code_bad, scale_bad);
  G4_CHECK(y_ratio <= 1.0, "%s y over 1e-5 (%.3f)", what, y_ratio);
}

g4::Gemma4WeightType WType(int qtype) {
  return static_cast<g4::Gemma4WeightType>(qtype);
}

constexpr int kHidden = 2816;
constexpr int kExpertFf = 704;
constexpr int kDenseFf = 2112;
constexpr int kExperts = 128;
constexpr int kTop = 8;

void TestDecode(int qtype) {
  char what[96];
  DeqCache cache;
  // Experts: all 128 allocated, ids drawn over the whole range.
  Mat gu;
  Mat dn;
  gu.Fill(qtype, kExperts, 2 * kExpertFf, kHidden, 0xA100ULL + qtype);
  dn.Fill(qtype, kExperts, kHidden, kExpertFf, 0xA200ULL + qtype);
  Dev<std::uint8_t> d_gu(gu.bytes.size());
  Dev<std::uint8_t> d_dn(dn.bytes.size());
  d_gu.Put(gu.bytes);
  d_dn.Put(dn.bytes);
  Dev<float> d_x(kHidden);
  Dev<std::int32_t> d_ids(kTop);
  Dev<float> d_w(kTop);
  Dev<float> d_y(kHidden);
  Rng rng{0xD0D0ULL + qtype};
  for (int trial = 0; trial < 3; ++trial) {
    const std::vector<float> x =
        ExactQ8Rows(1, kHidden, 0xB000ULL + qtype * 16 + trial);
    std::vector<std::int32_t> ids(kTop);
    // Distinct ids; trial 2 uses the last expert and expert 0.
    for (int s = 0; s < kTop; ++s) {
      ids[static_cast<std::size_t>(s)] =
          trial == 2 ? (s == 0 ? kExperts - 1 : s - 1)
                     : static_cast<int>((rng.Next() % 16) * 8 + s);
    }
    std::vector<float> w(kTop);
    for (float& v : w) {
      v = static_cast<float>(0.02 + 0.3 * rng.Unit());
    }
    d_x.Put(x);
    d_ids.Put(ids);
    d_w.Put(w);
    const g4::Gemma4Status st = g4::Gemma4ExpertGeluDecode(
        WType(qtype), d_gu.p, d_dn.p, d_x.p, d_ids.p, d_w.p, kTop, kExperts,
        kHidden, kExpertFf, d_y.p, nullptr);
    G4_CHECK(st == g4::Gemma4Status::kOk, "expert decode status %d",
             static_cast<int>(st));
    G4_HIP(hipDeviceSynchronize());
    std::snprintf(what, sizeof(what), "expert type=%d trial=%d", qtype, trial);
    CheckDecode(what, gu, nullptr, dn, x.data(), ids.data(), w.data(), kTop,
                kExpertFf, d_y.Get().data(), cache);
  }
  // Dense: separate gate and up, one "expert", weight 1.
  Mat g;
  Mat u;
  Mat dd;
  g.Fill(qtype, 1, kDenseFf, kHidden, 0xC100ULL + qtype);
  u.Fill(qtype, 1, kDenseFf, kHidden, 0xC200ULL + qtype);
  dd.Fill(qtype, 1, kHidden, kDenseFf, 0xC300ULL + qtype);
  Dev<std::uint8_t> d_g(g.bytes.size());
  Dev<std::uint8_t> d_u(u.bytes.size());
  Dev<std::uint8_t> d_d(dd.bytes.size());
  d_g.Put(g.bytes);
  d_u.Put(u.bytes);
  d_d.Put(dd.bytes);
  const std::vector<float> x = ExactQ8Rows(1, kHidden, 0xB900ULL + qtype);
  d_x.Put(x);
  const g4::Gemma4Status st =
      g4::Gemma4DenseGeluDecode(WType(qtype), d_g.p, d_u.p, d_d.p, d_x.p,
                                kHidden, kDenseFf, d_y.p, nullptr);
  G4_CHECK(st == g4::Gemma4Status::kOk, "dense decode status %d",
           static_cast<int>(st));
  G4_HIP(hipDeviceSynchronize());
  const int id0 = 0;
  const float w1 = 1.0F;
  std::snprintf(what, sizeof(what), "dense type=%d", qtype);
  CheckDecode(what, g, &u, dd, x.data(), &id0, &w1, 1, kDenseFf,
              d_y.Get().data(), cache);
  // Refusals before any launch.
  G4_CHECK(g4::Gemma4ExpertGeluDecode(WType(qtype), d_gu.p, d_dn.p, d_x.p,
                                      d_ids.p, d_w.p, kTop, kExperts, kHidden,
                                      kExpertFf + 16, d_y.p, nullptr) ==
               g4::Gemma4Status::kBadArgument,
           "n_ff %% 32 refused");
  G4_CHECK(g4::Gemma4ExpertGeluDecode(
               static_cast<g4::Gemma4WeightType>(14), d_gu.p, d_dn.p, d_x.p,
               d_ids.p, d_w.p, kTop, kExperts, kHidden, kExpertFf, d_y.p,
               nullptr) == g4::Gemma4Status::kBadArgument,
           "type 14 refused");
  G4_CHECK(g4::Gemma4DenseGeluDecode(WType(qtype), d_g.p, nullptr, d_d.p, d_x.p,
                                     kHidden, kDenseFf, d_y.p,
                                     nullptr) == g4::Gemma4Status::kBadArgument,
           "null up refused");
}

// ---------------------------------------------------------------------------
// GELU feed-forward, prompt pass
// ---------------------------------------------------------------------------

// Rows checked on the CPU: all of the first 48, then every row whose index
// is a multiple of the stride, and the last row.
std::vector<int> SampleRows(int n) {
  std::vector<int> r;
  const int stride = std::max(1, n / 48);
  for (int i = 0; i < n; ++i) {
    if (i < 48 || i % stride == 0 || i == n - 1) {
      r.push_back(i);
    }
  }
  return r;
}

double CheckPrefillRow(const Mat& gu, const Mat* up, const Mat& down,
                       DeqCache& cache, const float* x, const int* ids,
                       const float* w, int n_used, int n_ff, const float* y_gpu,
                       int* flagged) {
  std::vector<float> h;
  CpuH(gu, up, cache, x, ids, n_used, n_ff, &h);
  const int nn = n_used * n_ff;
  std::vector<std::int8_t> q(static_cast<std::size_t>(nn));
  std::vector<float> d(static_cast<std::size_t>(nn / 32));
  Q8Codes(h.data(), nn, q.data(), d.data());
  std::vector<char> near;
  NearBoundary(h.data(), nn, d.data(), &near);
  for (char c : near) {
    *flagged += c;
  }
  std::vector<double> y;
  std::vector<double> mag;
  std::vector<double> flip;
  CpuDown(down, cache, ids, w, n_used, n_ff, q.data(), d.data(), &near, &y,
          &mag, &flip);
  return YRatio(y_gpu, y, mag, flip);
}

void TestPrefill(int qtype, const std::vector<int>& row_counts) {
  DeqCache cache;
  // Experts: 32 allocated, so groups are large (the 64-token GEMM path and
  // the grouper's 256-token cap are both used at 2048 rows).
  constexpr int kAlloc = 32;
  Mat gu;
  Mat dn;
  gu.Fill(qtype, kAlloc, 2 * kExpertFf, kHidden, 0xE100ULL + qtype);
  dn.Fill(qtype, kAlloc, kHidden, kExpertFf, 0xE200ULL + qtype);
  Mat g;
  Mat u;
  Mat dd;
  g.Fill(qtype, 1, kDenseFf, kHidden, 0xF100ULL + qtype);
  u.Fill(qtype, 1, kDenseFf, kHidden, 0xF200ULL + qtype);
  dd.Fill(qtype, 1, kHidden, kDenseFf, 0xF300ULL + qtype);
  Dev<std::uint8_t> d_gu(gu.bytes.size());
  Dev<std::uint8_t> d_dn(dn.bytes.size());
  Dev<std::uint8_t> d_g(g.bytes.size());
  Dev<std::uint8_t> d_u(u.bytes.size());
  Dev<std::uint8_t> d_d(dd.bytes.size());
  d_gu.Put(gu.bytes);
  d_dn.Put(dn.bytes);
  d_g.Put(g.bytes);
  d_u.Put(u.bytes);
  d_d.Put(dd.bytes);
  hipStream_t stream = nullptr;
  G4_HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  for (int n : row_counts) {
    const std::vector<float> x =
        ExactQ8Rows(n, kHidden, 0x1234ULL + qtype * 4096 + n);
    Rng rng{0x77ULL + qtype * 4096 + n};
    std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * kTop);
    std::vector<float> w(static_cast<std::size_t>(n) * kTop);
    for (int r = 0; r < n; ++r) {
      int got = 0;
      while (got < kTop) {
        const int c = static_cast<int>(rng.Next() % kAlloc);
        bool dup = false;
        for (int i = 0; i < got; ++i) {
          dup = dup || ids[static_cast<std::size_t>(r) * kTop + i] == c;
        }
        if (!dup) {
          ids[static_cast<std::size_t>(r) * kTop + got] = c;
          w[static_cast<std::size_t>(r) * kTop + got] =
              static_cast<float>(0.02 + 0.3 * rng.Unit());
          ++got;
        }
      }
    }
    Dev<float> d_x(x.size());
    Dev<std::int32_t> d_ids(ids.size());
    Dev<float> d_w(w.size());
    Dev<float> d_y(x.size());
    Dev<float> d_yd(x.size());
    d_x.Put(x);
    d_ids.Put(ids);
    d_w.Put(w);
    g4::Gemma4Status st = g4::Gemma4ExpertGeluPrefill(
        WType(qtype), d_gu.p, d_dn.p, d_x.p, d_ids.p, d_w.p,
        static_cast<std::uint32_t>(n), kTop, kExperts, kHidden, kExpertFf,
        d_y.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "expert prefill status %d",
             static_cast<int>(st));
    st = g4::Gemma4DenseGeluPrefill(WType(qtype), d_g.p, d_u.p, d_d.p, d_x.p,
                                    static_cast<std::uint32_t>(n), kHidden,
                                    kDenseFf, d_yd.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "dense prefill status %d",
             static_cast<int>(st));
    G4_HIP(hipStreamSynchronize(stream));
    const std::vector<float> y = d_y.Get();
    const std::vector<float> yd = d_yd.Get();
    double worst = 0.0;
    double worst_d = 0.0;
    int flagged = 0;
    int flagged_d = 0;
    const std::vector<int> rows = SampleRows(n);
    const int id0 = 0;
    const float w1 = 1.0F;
    double rel = 0.0;
    double rel_d = 0.0;
    for (int r : rows) {
      const float* xr = x.data() + static_cast<std::size_t>(r) * kHidden;
      g_rel_worst = 0.0;
      worst = std::max(
          worst,
          CheckPrefillRow(
              gu, nullptr, dn, cache, xr,
              ids.data() + static_cast<std::size_t>(r) * kTop,
              w.data() + static_cast<std::size_t>(r) * kTop, kTop, kExpertFf,
              y.data() + static_cast<std::size_t>(r) * kHidden, &flagged));
      rel = std::max(rel, g_rel_worst);
      g_rel_worst = 0.0;
      worst_d = std::max(
          worst_d,
          CheckPrefillRow(g, &u, dd, cache, xr, &id0, &w1, 1, kDenseFf,
                          yd.data() + static_cast<std::size_t>(r) * kHidden,
                          &flagged_d));
      rel_d = std::max(rel_d, g_rel_worst);
    }
    std::printf(
        "PREFILL type=%d rows=%d checked=%zu expert_y_err/tol=%.3f "
        "(max |dy|/mag %.2e, flagged h %d) dense_y_err/tol=%.3f "
        "(max |dy|/mag %.2e, flagged h %d)\n",
        qtype, n, rows.size(), worst, rel, flagged, worst_d, rel_d, flagged_d);
    G4_CHECK(worst <= 1.0, "expert prefill type %d rows %d (%.3f)", qtype, n,
             worst);
    G4_CHECK(worst_d <= 1.0, "dense prefill type %d rows %d (%.3f)", qtype, n,
             worst_d);
  }
  // 2049 rows are refused before any launch (the buffers are never read).
  Dev<float> r_x(kHidden);
  Dev<std::int32_t> r_ids(kTop);
  Dev<float> r_w(kTop);
  Dev<float> r_y(kHidden);
  G4_CHECK(g4::Gemma4ExpertGeluPrefill(WType(qtype), d_gu.p, d_dn.p, r_x.p,
                                       r_ids.p, r_w.p, 2049, kTop, kExperts,
                                       kHidden, kExpertFf, r_y.p, stream) ==
               g4::Gemma4Status::kBadArgument,
           "2049 rows refused");
  G4_CHECK(g4::Gemma4DenseGeluPrefill(WType(qtype), d_g.p, d_u.p, d_d.p, r_x.p,
                                      2049, kHidden, kDenseFf, r_y.p,
                                      stream) == g4::Gemma4Status::kBadArgument,
           "dense 2049 rows refused");
  G4_HIP(hipStreamDestroy(stream));
}

// ---------------------------------------------------------------------------
// GELU feed-forward, multi-row verify (the routed-expert union path)
// ---------------------------------------------------------------------------

void TestExpertVerify(int qtype, const std::vector<int>& row_counts) {
  DeqCache cache;
  Mat gu;
  Mat dn;
  gu.Fill(qtype, kExperts, 2 * kExpertFf, kHidden, 0xE300ULL + qtype);
  dn.Fill(qtype, kExperts, kHidden, kExpertFf, 0xE400ULL + qtype);
  Mat g;
  Mat u;
  Mat dd;
  g.Fill(qtype, 1, kDenseFf, kHidden, 0xE500ULL + qtype);
  u.Fill(qtype, 1, kDenseFf, kHidden, 0xE600ULL + qtype);
  dd.Fill(qtype, 1, kHidden, kDenseFf, 0xE700ULL + qtype);
  Dev<std::uint8_t> d_gu(gu.bytes.size());
  Dev<std::uint8_t> d_dn(dn.bytes.size());
  Dev<std::uint8_t> d_g(g.bytes.size());
  Dev<std::uint8_t> d_u(u.bytes.size());
  Dev<std::uint8_t> d_d(dd.bytes.size());
  d_gu.Put(gu.bytes);
  d_dn.Put(dn.bytes);
  d_g.Put(g.bytes);
  d_u.Put(u.bytes);
  d_d.Put(dd.bytes);
  const int id0 = 0;
  const float w1 = 1.0F;
  hipStream_t stream = nullptr;
  G4_HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  for (int n : row_counts) {
    const std::vector<float> x =
        ExactQ8Rows(n, kHidden, 0xE800ULL + qtype * 4096 + n);
    Rng rng{0xE900ULL + qtype * 4096 + n};
    std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * kTop);
    std::vector<float> w(static_cast<std::size_t>(n) * kTop);
    for (int r = 0; r < n; ++r) {
      int got = 0;
      while (got < kTop) {
        // Row 0 draws over the whole range; the rest share a pool of 24,
        // so the union is smaller than all pairs.
        const int c = r == 0 ? static_cast<int>(rng.Next() % kExperts)
                             : static_cast<int>(rng.Next() % 24);
        bool dup = false;
        for (int i = 0; i < got; ++i) {
          dup = dup || ids[static_cast<std::size_t>(r) * kTop + i] == c;
        }
        if (!dup) {
          ids[static_cast<std::size_t>(r) * kTop + got] = c;
          w[static_cast<std::size_t>(r) * kTop + got] =
              static_cast<float>(0.02 + 0.3 * rng.Unit());
          ++got;
        }
      }
    }
    Dev<float> d_x(x.size());
    Dev<std::int32_t> d_ids(ids.size());
    Dev<float> d_w(w.size());
    Dev<float> d_y(x.size());
    Dev<float> d_yd(x.size());
    d_x.Put(x);
    d_ids.Put(ids);
    d_w.Put(w);
    g4::Gemma4Status st =
        g4::Gemma4ExpertGeluVerify(WType(qtype), d_gu.p, d_dn.p, d_x.p, d_ids.p,
                                   d_w.p, static_cast<std::uint32_t>(n), kTop,
                                   kExperts, kHidden, kExpertFf, d_y.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "expert verify status %d",
             static_cast<int>(st));
    st = g4::Gemma4DenseGeluVerify(WType(qtype), d_g.p, d_u.p, d_d.p, d_x.p,
                                   static_cast<std::uint32_t>(n), kHidden,
                                   kDenseFf, d_yd.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "dense verify status %d",
             static_cast<int>(st));
    G4_HIP(hipStreamSynchronize(stream));
    const std::vector<float> y1 = d_y.Get();
    const std::vector<float> yd1 = d_yd.Get();
    // A second run over the same inputs is bitwise identical.
    G4_HIP(hipMemset(d_y.p, 0, d_y.n * sizeof(float)));
    G4_HIP(hipMemset(d_yd.p, 0, d_yd.n * sizeof(float)));
    st =
        g4::Gemma4ExpertGeluVerify(WType(qtype), d_gu.p, d_dn.p, d_x.p, d_ids.p,
                                   d_w.p, static_cast<std::uint32_t>(n), kTop,
                                   kExperts, kHidden, kExpertFf, d_y.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "expert verify rerun status %d",
             static_cast<int>(st));
    st = g4::Gemma4DenseGeluVerify(WType(qtype), d_g.p, d_u.p, d_d.p, d_x.p,
                                   static_cast<std::uint32_t>(n), kHidden,
                                   kDenseFf, d_yd.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "dense verify rerun status %d",
             static_cast<int>(st));
    G4_HIP(hipStreamSynchronize(stream));
    const std::vector<float> y2 = d_y.Get();
    const std::vector<float> yd2 = d_yd.Get();
    const bool same =
        std::memcmp(y1.data(), y2.data(), y1.size() * sizeof(float)) == 0;
    const bool same_d =
        std::memcmp(yd1.data(), yd2.data(), yd1.size() * sizeof(float)) == 0;
    double worst = 0.0;
    double worst_d = 0.0;
    double rel = 0.0;
    double rel_d = 0.0;
    int flagged = 0;
    int flagged_d = 0;
    for (int r = 0; r < n; ++r) {
      const float* xr = x.data() + static_cast<std::size_t>(r) * kHidden;
      g_rel_worst = 0.0;
      worst = std::max(
          worst,
          CheckPrefillRow(
              gu, nullptr, dn, cache, xr,
              ids.data() + static_cast<std::size_t>(r) * kTop,
              w.data() + static_cast<std::size_t>(r) * kTop, kTop, kExpertFf,
              y1.data() + static_cast<std::size_t>(r) * kHidden, &flagged));
      rel = std::max(rel, g_rel_worst);
      g_rel_worst = 0.0;
      worst_d = std::max(
          worst_d,
          CheckPrefillRow(g, &u, dd, cache, xr, &id0, &w1, 1, kDenseFf,
                          yd1.data() + static_cast<std::size_t>(r) * kHidden,
                          &flagged_d));
      rel_d = std::max(rel_d, g_rel_worst);
    }
    std::printf(
        "VERIFY type=%d rows=%d rerun_bits=%s/%s expert_y_err/tol=%.3f "
        "(max |dy|/mag %.2e, flagged h %d) dense_y_err/tol=%.3f "
        "(max |dy|/mag %.2e, flagged h %d)\n",
        qtype, n, same ? "yes" : "NO", same_d ? "yes" : "NO", worst, rel,
        flagged, worst_d, rel_d, flagged_d);
    G4_CHECK(same && same_d, "rerun differs type %d rows %d", qtype, n);
    G4_CHECK(worst <= 1.0, "expert verify type %d rows %d (%.3f)", qtype, n,
             worst);
    G4_CHECK(worst_d <= 1.0, "dense verify type %d rows %d (%.3f)", qtype, n,
             worst_d);
  }
  // 17 rows are refused before any launch.
  Dev<float> r_x(kHidden);
  Dev<std::int32_t> r_ids(kTop);
  Dev<float> r_w(kTop);
  Dev<float> r_y(kHidden);
  G4_CHECK(g4::Gemma4ExpertGeluVerify(WType(qtype), d_gu.p, d_dn.p, r_x.p,
                                      r_ids.p, r_w.p, 17, kTop, kExperts,
                                      kHidden, kExpertFf, r_y.p,
                                      stream) == g4::Gemma4Status::kBadArgument,
           "17 rows refused");
  G4_HIP(hipStreamDestroy(stream));
}

// ---------------------------------------------------------------------------
// GELU feed-forward, multi-row verify dense fast path (RT2)
// ---------------------------------------------------------------------------

// The dense fast path (Gemma4DenseGeluVerifyFast: the plan and combine
// launches removed, the down kernel writing y directly) must be
// byte-identical to the union dense path (Gemma4DenseGeluVerify) on the real
// dense shapes (hidden 2816, dense FFN 2112), for every row count 1..16.
void TestDenseVerifyBytes(int qtype) {
  Mat g;
  Mat u;
  Mat dd;
  g.Fill(qtype, 1, kDenseFf, kHidden, 0xEA00ULL + qtype);
  u.Fill(qtype, 1, kDenseFf, kHidden, 0xEB00ULL + qtype);
  dd.Fill(qtype, 1, kHidden, kDenseFf, 0xEC00ULL + qtype);
  Dev<std::uint8_t> d_g(g.bytes.size());
  Dev<std::uint8_t> d_u(u.bytes.size());
  Dev<std::uint8_t> d_d(dd.bytes.size());
  d_g.Put(g.bytes);
  d_u.Put(u.bytes);
  d_d.Put(dd.bytes);
  hipStream_t stream = nullptr;
  G4_HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  for (int n = 1; n <= 16; ++n) {
    const std::vector<float> x =
        ExactQ8Rows(n, kHidden, 0xED00ULL + qtype * 4096 + n);
    Dev<float> d_x(x.size());
    Dev<float> d_old(x.size());
    Dev<float> d_fast(x.size());
    d_x.Put(x);
    g4::Gemma4Status st = g4::Gemma4DenseGeluVerify(
        WType(qtype), d_g.p, d_u.p, d_d.p, d_x.p, static_cast<std::uint32_t>(n),
        kHidden, kDenseFf, d_old.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "dense old status %d rows %d",
             static_cast<int>(st), n);
    st = g4::Gemma4DenseGeluVerifyFast(WType(qtype), d_g.p, d_u.p, d_d.p, d_x.p,
                                       static_cast<std::uint32_t>(n), kHidden,
                                       kDenseFf, d_fast.p, stream);
    G4_CHECK(st == g4::Gemma4Status::kOk, "dense fast status %d rows %d",
             static_cast<int>(st), n);
    G4_HIP(hipStreamSynchronize(stream));
    const std::vector<float> old_y = d_old.Get();
    const std::vector<float> fast_y = d_fast.Get();
    const bool same = std::memcmp(old_y.data(), fast_y.data(),
                                  old_y.size() * sizeof(float)) == 0;
    std::printf("DENSE-FAST type=%d rows=%d memcmp=%s\n", qtype, n,
                same ? "yes" : "NO");
    G4_CHECK(same, "dense fast bytes differ type %d rows %d", qtype, n);
  }
  G4_HIP(hipStreamDestroy(stream));
}

#endif  // !defined(GEMMA4_MOE_SHARED_ONLY)

// ---------------------------------------------------------------------------
// Old entry points of the shared kernels (bit identity across builds)
// ---------------------------------------------------------------------------

struct HashLog {
  std::vector<std::string> lines;
  void Add(const std::string& name, std::uint64_t a, std::uint64_t b) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "HASH %s %016llx", name.c_str(),
                  static_cast<unsigned long long>(a));
    std::printf("%s%s\n", buf, a == b ? "" : " NONDETERMINISTIC");
    G4_CHECK(a == b, "%s differs between two runs", name.c_str());
    lines.emplace_back(buf);
  }
};

// Runs `fn` twice into y (zeroed between) and logs both hashes.
template<typename F>
void Twice(HashLog& log, const std::string& name, Dev<float>& y, F&& fn) {
  std::uint64_t h[2] = {0, 0};
  for (int t = 0; t < 2; ++t) {
    G4_HIP(hipMemset(y.p, 0, y.n * sizeof(float)));
    const int rc = fn();
    G4_CHECK(rc == 0, "%s rc %d", name.c_str(), rc);
    G4_HIP(hipDeviceSynchronize());
    const std::vector<float> v = y.Get();
    h[t] = Fnv(v.data(), v.size() * sizeof(float));
  }
  log.Add(name, h[0], h[1]);
}

void TestShared(HashLog& log) {
  // SiTU merged gate_up (Inkling shape) and SwiGLU separate gate/up.
  constexpr int kK = 2304;
  constexpr int kFf = 1152;
  constexpr int kAlloc = 32;
  constexpr int kUsed = 8;
  const int types[3] = {SUPERROC_FP4_Q4_0_ROCMFP4,
                        SUPERROC_FP4_Q4_0_ROCMFP4_FAST, SUPERROC_FP4_Q8_0};
  for (int qtype : types) {
    Mat gu;
    Mat dn;
    gu.Fill(qtype, kAlloc, 2 * kFf, kK, 0x5100ULL + qtype);
    dn.Fill(qtype, kAlloc, kK, kFf, 0x5200ULL + qtype);
    Dev<std::uint8_t> d_gu(gu.bytes.size());
    Dev<std::uint8_t> d_dn(dn.bytes.size());
    d_gu.Put(gu.bytes);
    d_dn.Put(dn.bytes);
    for (int n : {1, 7, 64, 513, 2048}) {
      const std::vector<float> x = ExactQ8Rows(n, kK, 0x5300ULL + n);
      Rng rng{0x5400ULL + n};
      std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * kUsed);
      std::vector<float> w(ids.size());
      for (int r = 0; r < n; ++r) {
        for (int s = 0; s < kUsed; ++s) {
          ids[static_cast<std::size_t>(r) * kUsed + s] =
              static_cast<int>((rng.Next() % 4) * 8 + s);
          w[static_cast<std::size_t>(r) * kUsed + s] =
              static_cast<float>(0.05 + 0.2 * rng.Unit());
        }
      }
      Dev<float> d_x(x.size());
      Dev<std::int32_t> d_ids(ids.size());
      Dev<float> d_w(w.size());
      Dev<float> d_y(x.size());
      d_x.Put(x);
      d_ids.Put(ids);
      d_w.Put(w);
      const std::string t = "type=" + std::to_string(qtype);
      if (n == 1) {
        Twice(log, "situ_decode " + t, d_y, [&] {
          return superroc_fp4_expert_ffn_dev_situ(
              qtype, d_gu.p, d_dn.p, d_x.p, d_ids.p, d_w.p, kUsed, kAlloc, kK,
              kFf, 4.0F, 25.0F, d_y.p, nullptr);
        });
      }
      if (n <= 7) {
        Twice(log, "situ_batch " + t + " rows=" + std::to_string(n), d_y, [&] {
          return superroc_fp4_expert_ffn_dev_batch_situ(
              qtype, d_gu.p, d_dn.p, d_x.p, d_ids.p, d_w.p, n, kUsed, kAlloc,
              kK, kFf, 4.0F, 25.0F, d_y.p, nullptr, 1);
        });
      }
      Twice(log, "situ_prefill " + t + " rows=" + std::to_string(n), d_y, [&] {
        return superroc_fp4_moe_prefill_situ(
            qtype, d_gu.p, d_dn.p, d_x.p, d_ids.p, d_w.p, n, kUsed, kAlloc, kK,
            kFf, 4.0F, 25.0F, d_y.p, nullptr);
      });
    }
  }
  // SwiGLU (types 100/101 only): separate gate and up; n_ff 512 takes the
  // half-warp down kernel, 768 the warp-per-row one.
  for (int qtype :
       {SUPERROC_FP4_Q4_0_ROCMFP4, SUPERROC_FP4_Q4_0_ROCMFP4_FAST}) {
    for (int ff : {512, 768}) {
      constexpr int kKs = 2048;
      Mat g;
      Mat u;
      Mat dn;
      g.Fill(qtype, kAlloc, ff, kKs, 0x6100ULL + qtype + ff);
      u.Fill(qtype, kAlloc, ff, kKs, 0x6200ULL + qtype + ff);
      dn.Fill(qtype, kAlloc, kKs, ff, 0x6300ULL + qtype + ff);
      Dev<std::uint8_t> d_g(g.bytes.size());
      Dev<std::uint8_t> d_u(u.bytes.size());
      Dev<std::uint8_t> d_dn(dn.bytes.size());
      d_g.Put(g.bytes);
      d_u.Put(u.bytes);
      d_dn.Put(dn.bytes);
      const std::vector<float> x = ExactQ8Rows(1, kKs, 0x6400ULL + ff);
      const std::vector<std::int32_t> ids = {3, 9, 17, 22, 0, 31, 12, 5};
      const std::vector<float> w = {0.3F, 0.2F,  0.15F, 0.1F,
                                    0.1F, 0.07F, 0.05F, 0.03F};
      Dev<float> d_x(x.size());
      Dev<std::int32_t> d_ids(ids.size());
      Dev<float> d_w(w.size());
      Dev<float> d_y(x.size());
      d_x.Put(x);
      d_ids.Put(ids);
      d_w.Put(w);
      Twice(log,
            "swiglu_decode type=" + std::to_string(qtype) +
                " ff=" + std::to_string(ff),
            d_y, [&] {
              return superroc_fp4_expert_ffn_dev(
                  qtype, d_g.p, d_u.p, d_dn.p, d_x.p, d_ids.p, d_w.p, kUsed,
                  kAlloc, kKs, ff, 0.0F, d_y.p, nullptr);
            });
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
#if !defined(GEMMA4_MOE_SHARED_ONLY)
  TestRoute();
  for (int qtype : {SUPERROC_FP4_Q4_0_ROCMFP4, SUPERROC_FP4_Q4_0_ROCMFP4_FAST,
                    SUPERROC_FP4_Q8_0}) {
    TestDecode(qtype);
  }
  TestPrefill(SUPERROC_FP4_Q4_0_ROCMFP4, {1, 7, 64, 513, 2048});
  TestPrefill(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, {64, 2048});
  TestPrefill(SUPERROC_FP4_Q8_0, {7, 2048});
  TestExpertVerify(SUPERROC_FP4_Q4_0_ROCMFP4,
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  TestExpertVerify(SUPERROC_FP4_Q4_0_ROCMFP4_FAST,
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  TestExpertVerify(SUPERROC_FP4_Q8_0,
                   {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  TestDenseVerifyBytes(SUPERROC_FP4_Q4_0_ROCMFP4);
  TestDenseVerifyBytes(SUPERROC_FP4_Q4_0_ROCMFP4_FAST);
  TestDenseVerifyBytes(SUPERROC_FP4_Q8_0);
#else
  HashLog log;
  TestShared(log);
  const char* golden = std::getenv("G4_SHARED_GOLDEN");
  if (golden != nullptr && golden[0] != '\0') {
    std::ifstream in(golden);
    std::vector<std::string> want;
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("HASH ", 0) == 0) {
        want.push_back(line);
      }
    }
    G4_CHECK(want == log.lines, "hashes differ from %s (%zu vs %zu lines)",
             golden, want.size(), log.lines.size());
    std::printf("GOLDEN %s: %s\n", golden,
                want == log.lines ? "equal" : "DIFFERENT");
  }
#endif
  std::printf("RESULT %s checks=%d failures=%d\n",
              g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
