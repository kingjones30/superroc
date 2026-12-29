// Flint's ROCmFP5 attention launches against a host reference in double and
// against the Q8_0 launches fed the same weight values.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include "src/models/flint/hip/flint_fp5.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::printf("FAIL flint_fp5_test built without HIP\n");
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

#define HIP_OK(call)                              \
  do {                                            \
    const hipError_t e_hip_ok_ = (call);          \
    if (e_hip_ok_ != hipSuccess) {                \
      std::printf("HIP FATAL %d: %s\n", __LINE__, \
                  hipGetErrorString(e_hip_ok_));  \
      std::fflush(stdout);                        \
      std::exit(1);                               \
    }                                             \
  } while (0)

namespace hip = superroc::hip;
using superroc::core::GgmlType;

constexpr std::size_t kHidden = 2048;
constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKvHeads = 4;
constexpr std::uint32_t kDim = 128;
constexpr std::size_t kQ = kHeads * kDim;
constexpr std::size_t kKv = kKvHeads * kDim;
constexpr std::size_t kMost = 8;
constexpr std::size_t kBlock = superroc::core::kFp5BlockBytes;
constexpr std::size_t kQ8Bytes = 34;  // fp16 scale + 32 int8
constexpr std::uint32_t kContext = 40;
constexpr std::uint32_t kLayers = 3;
constexpr std::uint32_t kLayer = 1;
constexpr std::size_t kPlane = kLayers * kContext * kKv;
constexpr float kEps = 1e-5F;
constexpr float kTheta = 500000.0F;
constexpr double kLimit = 2e-6;
constexpr std::size_t kRowCounts[] = {1, 2, 3, 4, 5, 8};

std::uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
std::uint64_t Next() {
  g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return g_rng >> 11;
}

float Value() {
  const float u = static_cast<float>(Next() % 1000001) / 1000000.0F;
  return -1.0F + 2.0F * u;
}

std::vector<float> Values(std::size_t n, float scale = 1.0F) {
  std::vector<float> v(n);
  for (float& f : v) {
    f = scale * Value();
  }
  return v;
}

struct Dev {
  void* p = nullptr;
  explicit Dev(std::size_t n) { HIP_OK(hipMalloc(&p, n + 64)); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { (void)hipFree(p); }
  template<typename T>
  T* As() const {
    return static_cast<T*>(p);
  }
  float* F() const { return As<float>(); }
};

template<typename T>
void Up(const Dev& d, const std::vector<T>& v) {
  HIP_OK(hipMemcpy(d.p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
}

template<typename T>
std::vector<T> Down(const void* d, std::size_t n) {
  std::vector<T> v(n);
  HIP_OK(hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

void Fill(const Dev& d, std::size_t bytes) {
  HIP_OK(hipMemset(d.p, 0xFF, bytes));
}

void Need(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL %s refused\n", what);
    std::exit(1);
  }
}

// Runs body(begin, end) over [0, n) on every core.
template<typename Body>
void Split(std::size_t n, const Body& body) {
  const std::size_t parts =
      std::max<std::size_t>(1, std::thread::hardware_concurrency());
  std::vector<std::thread> workers;
  for (std::size_t i = 0; i < parts; ++i) {
    const std::size_t begin = n * i / parts;
    const std::size_t end = n * (i + 1) / parts;
    workers.emplace_back([&body, begin, end] { body(begin, end); });
  }
  for (auto& worker : workers) {
    worker.join();
  }
}

// One matrix in ROCmFP5 blocks and the same values in Q8_0 blocks.
struct Matrix {
  std::size_t m;
  std::size_t k;
  std::vector<std::uint8_t> fp5;
  Dev d5;
  Dev d8;
  Matrix(std::size_t rows, std::size_t width)
      : m(rows),
        k(width),
        fp5(rows * (width / 32) * kBlock),
        d5(fp5.size()),
        d8(rows * (width / 32) * kQ8Bytes) {
    std::vector<std::uint8_t> q8(rows * (width / 32) * kQ8Bytes);
    for (std::size_t b = 0; b < rows * (width / 32); ++b) {
      std::uint8_t* blk = &fp5[b * kBlock];
      for (int j = 0; j < 20; j += 4) {
        const auto bits = static_cast<std::uint32_t>(Next());
        std::memcpy(blk + j, &bits, 4);
      }
      // Scales from 2^-10 to about 2^-8, each exact as a half.
      blk[20] = static_cast<std::uint8_t>(16 + Next() % 16);
      const float scale = superroc::core::Fp5ScaleOf(blk[20]);
      const __half half = __float2half(scale);
      if (__half2float(half) != scale) {
        std::printf("FAIL scale byte %d is no half\n", blk[20]);
        std::exit(1);
      }
      std::uint8_t* out = &q8[b * kQ8Bytes];
      std::memcpy(out, &half, 2);
      for (int i = 0; i < 32; ++i) {
        out[2 + i] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(superroc::core::Fp5CodeAt(blk, i)));
      }
    }
    Up(d5, fp5);
    Up(d8, q8);
  }

  // out[t * m + r] in double.
  std::vector<double> Reference(const std::vector<float>& x,
                                std::size_t rows) const {
    const std::size_t nb = k / 32;
    std::vector<double> ref(rows * m);
    Split(m, [&](std::size_t begin, std::size_t end) {
      std::vector<double> w(k);
      for (std::size_t r = begin; r < end; ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* blk = &fp5[(r * nb + b) * kBlock];
          const double s = superroc::core::Fp5ScaleOf(blk[20]);
          for (int i = 0; i < 32; ++i) {
            w[b * 32 + i] = superroc::core::Fp5CodeAt(blk, i) * s;
          }
        }
        for (std::size_t t = 0; t < rows; ++t) {
          const float* in = x.data() + t * k;
          double acc = 0.0;
          for (std::size_t c = 0; c < k; ++c) {
            acc += w[c] * static_cast<double>(in[c]);
          }
          ref[t * m + r] = acc;
        }
      }
    });
    return ref;
  }
};

// Largest difference over the largest magnitude of its row; infinity when a
// row is not finite or is zero.
template<typename Want>
double Error(const std::vector<float>& got, const std::vector<Want>& want,
             std::size_t rows, std::size_t m) {
  double worst = 0.0;
  for (std::size_t t = 0; t < rows; ++t) {
    double top = 0.0;
    double diff = 0.0;
    bool any = false;
    for (std::size_t r = 0; r < m; ++r) {
      const double g = static_cast<double>(got[t * m + r]);
      const double w = static_cast<double>(want[t * m + r]);
      if (!std::isfinite(g) || !std::isfinite(w)) {
        return INFINITY;
      }
      any = any || g != 0.0;
      top = std::max(top, std::fabs(w));
      diff = std::max(diff, superroc::test::OrInf(std::fabs(g - w)));
    }
    if (!any || top == 0.0) {
      return INFINITY;
    }
    worst = std::max(worst, superroc::test::OrInf(diff / top));
  }
  return worst;
}

double Worst(std::initializer_list<double> errors) {
  double worst = 0.0;
  for (const double e : errors) {
    worst = std::max(worst, superroc::test::OrInf(e));
  }
  return worst;
}

bool Report(const char* what, std::size_t rows, double host, double q8) {
  const bool pass = host <= kLimit && q8 <= kLimit;
  std::printf("%s %s rows=%zu host=%.3g q8_0=%.3g\n", pass ? "PASS" : "FAIL",
              what, rows, host, q8);
  return pass;
}

// RMSNorm of one slice in double.
void Norm(double* v, const std::vector<float>& weight) {
  double sum = 0.0;
  for (std::size_t i = 0; i < weight.size(); ++i) {
    sum += v[i] * v[i];
  }
  const double inv =
      1.0 / std::sqrt(sum / static_cast<double>(weight.size()) + kEps);
  for (std::size_t i = 0; i < weight.size(); ++i) {
    v[i] = v[i] * inv * static_cast<double>(weight[i]);
  }
}

void Rope(double* v, std::uint32_t pos) {
  constexpr std::uint32_t kHalf = kDim / 2;
  for (std::uint32_t pair = 0; pair < kHalf; ++pair) {
    const double exponent = 2.0 * pair / kDim;
    const double angle = pos / std::pow(static_cast<double>(kTheta), exponent);
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double x0 = v[pair];
    const double x1 = v[pair + kHalf];
    v[pair] = x0 * c - x1 * s;
    v[pair + kHalf] = x0 * s + x1 * c;
  }
}

struct HeadOut {
  Dev q{kMost * kQ * sizeof(float)};
  Dev k{kMost * kKv * sizeof(float)};
  Dev v{kMost * kKv * sizeof(float)};
  Dev cache{2 * kPlane * sizeof(float)};
  Dev half{2 * kPlane * sizeof(__half)};
  void Clear() const {
    Fill(q, kMost * kQ * sizeof(float));
    Fill(k, kMost * kKv * sizeof(float));
    Fill(v, kMost * kKv * sizeof(float));
    Fill(cache, 2 * kPlane * sizeof(float));
    Fill(half, 2 * kPlane * sizeof(__half));
  }
};

struct Heads {
  Matrix wq{kQ, kHidden};
  Matrix wk{kKv, kHidden};
  Matrix wv{kKv, kHidden};
  std::vector<float> x = Values(kMost * kHidden);
  std::vector<float> q_norm = Values(kDim);
  std::vector<float> k_norm = Values(kDim);
  std::vector<std::uint32_t> pos;
  Dev dx{kMost * kHidden * sizeof(float)};
  Dev dqn{kDim * sizeof(float)};
  Dev dkn{kDim * sizeof(float)};
  Dev dpos{kMost * sizeof(std::uint32_t)};
  HeadOut old_out;
  HeadOut new_out;

  Heads() {
    for (std::uint32_t r = 0; r < kMost; ++r) {
      pos.push_back(7 + r);
    }
    Up(dx, x);
    Up(dqn, q_norm);
    Up(dkn, k_norm);
    Up(dpos, pos);
  }

  void New(std::size_t rows, bool rope, hipStream_t stream = nullptr) const {
    const void* const w[3] = {wq.d5.p, wk.d5.p, wv.d5.p};
    const HeadOut& o = new_out;
    Need(hip::LaunchFlintQkvHeadsFp5(
             w, dx.F(), kHidden, o.q.F(), o.k.F(), o.v.F(), dqn.F(), dkn.F(),
             o.cache.F(), o.cache.F() + kPlane, o.half.p, kLayer,
             dpos.As<std::uint32_t>(), static_cast<std::uint32_t>(rows), rope,
             kContext, kHeads, kKvHeads, kDim, kDim, kTheta, kEps, kPlane,
             stream)
             .ok,
         "qkv fp5");
  }

  // Today's Q8_0 launches: the fused one up to four rows, the separate ones
  // above.
  void Old(std::size_t rows, bool rope) const {
    const void* const w[3] = {wq.d8.p, wk.d8.p, wv.d8.p};
    const HeadOut& o = old_out;
    const auto* p = dpos.As<std::uint32_t>();
    if (rows <= 4) {
      Need(hip::LaunchFlintQkvHeads(
               w, dx.F(), kHidden, o.q.F(), o.k.F(), o.v.F(), dqn.F(), dkn.F(),
               o.cache.F(), o.cache.F() + kPlane, o.half.p, kLayer, p,
               static_cast<std::uint32_t>(rows), rope, kContext, kHeads,
               kKvHeads, kDim, kDim, kTheta, kEps, kPlane, nullptr)
               .ok,
           "qkv q8_0");
      return;
    }
    hip::LaunchBatchedQuantGEMMFp32(GgmlType::kQ8_0, w[0], dx.F(), o.q.F(),
                                    rows, kQ, kHidden, nullptr);
    hip::LaunchBatchedQuantGEMMFp32(GgmlType::kQ8_0, w[1], dx.F(), o.k.F(),
                                    rows, kKv, kHidden, nullptr);
    hip::LaunchBatchedQuantGEMMFp32(GgmlType::kQ8_0, w[2], dx.F(), o.v.F(),
                                    rows, kKv, kHidden, nullptr);
    Need(hip::LaunchFlintFusedQkRopeRows(
             o.q.F(), o.k.F(), o.v.F(), dqn.F(), dkn.F(), o.cache.F(),
             o.cache.F() + kPlane, o.half.p, kLayer, p,
             static_cast<std::uint32_t>(rows), rope ? 1U : 0U, kContext, kHeads,
             kKvHeads, kDim, kDim, kTheta, kEps, kPlane, nullptr)
             .ok,
         "qk rope rows");
  }

  // The cache entries of `rows` rows, gathered in row order; infinity unless
  // every other entry is untouched and the half plane holds their halves.
  double Cache(const HeadOut& o, std::size_t rows,
               std::vector<float>* gathered) const {
    const auto cache = Down<float>(o.cache.p, 2 * kPlane);
    const auto half = Down<__half>(o.half.p, 2 * kPlane);
    std::vector<char> used(2 * kPlane, 0);
    std::vector<char> used_half(2 * kPlane, 0);
    gathered->assign(2 * rows * kKv, 0.0F);
    for (std::size_t s = 0; s < 2; ++s) {
      for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t h = 0; h < kKvHeads; ++h) {
          for (std::size_t i = 0; i < kDim; ++i) {
            const std::size_t at =
                s * kPlane +
                ((kLayer * kKvHeads + h) * kContext + pos[r]) * kDim + i;
            const std::size_t at_half = s * kPlane + kLayer * kContext * kKv +
                                        (pos[r] * kKvHeads + h) * kDim + i;
            used[at] = 1;
            used_half[at_half] = 1;
            (*gathered)[(s * rows + r) * kKv + h * kDim + i] = cache[at];
            const __half want = __float2half(cache[at]);
            if (std::memcmp(&want, &half[at_half], 2) != 0) {
              return INFINITY;
            }
          }
        }
      }
    }
    for (std::size_t i = 0; i < 2 * kPlane; ++i) {
      std::uint32_t bits = 0;
      std::uint16_t hbits = 0;
      std::memcpy(&bits, &cache[i], 4);
      std::memcpy(&hbits, &half[i], 2);
      if ((!used[i] && bits != 0xFFFFFFFFU) ||
          (!used_half[i] && hbits != 0xFFFFU)) {
        return INFINITY;
      }
    }
    return 0.0;
  }
};

bool CheckHeads(const Heads& t) {
  const auto rq = t.wq.Reference(t.x, kMost);
  const auto rk = t.wk.Reference(t.x, kMost);
  const auto rv = t.wv.Reference(t.x, kMost);
  bool ok = true;
  for (const bool rope : {true, false}) {
    std::vector<double> hq = rq;
    std::vector<double> hk = rk;
    for (std::size_t r = 0; r < kMost; ++r) {
      for (std::size_t h = 0; h < kHeads; ++h) {
        double* v = &hq[r * kQ + h * kDim];
        Norm(v, t.q_norm);
        if (rope) {
          Rope(v, t.pos[r]);
        }
      }
      for (std::size_t h = 0; h < kKvHeads; ++h) {
        double* v = &hk[r * kKv + h * kDim];
        Norm(v, t.k_norm);
        if (rope) {
          Rope(v, t.pos[r]);
        }
      }
    }
    for (const std::size_t rows : kRowCounts) {
      t.old_out.Clear();
      t.new_out.Clear();
      t.Old(rows, rope);
      t.New(rows, rope);
      // A second launch: the counters must have reset.
      t.New(rows, rope);
      HIP_OK(hipDeviceSynchronize());
      const auto q = Down<float>(t.new_out.q.p, rows * kQ);
      const auto k = Down<float>(t.new_out.k.p, rows * kKv);
      const auto v = Down<float>(t.new_out.v.p, rows * kKv);
      std::vector<float> cache_new;
      std::vector<float> cache_old;
      const double layout = Worst({t.Cache(t.new_out, rows, &cache_new),
                                   t.Cache(t.old_out, rows, &cache_old)});
      std::vector<double> cache_ref(hk.begin(), hk.begin() + rows * kKv);
      cache_ref.insert(cache_ref.end(), rv.begin(), rv.begin() + rows * kKv);
      const double host =
          Worst({Error(q, hq, rows, kQ), Error(k, hk, rows, kKv),
                 Error(v, rv, rows, kKv),
                 Error(cache_new, cache_ref, 2 * rows, kKv), layout});
      const double q8 =
          Worst({Error(q, Down<float>(t.old_out.q.p, rows * kQ), rows, kQ),
                 Error(k, Down<float>(t.old_out.k.p, rows * kKv), rows, kKv),
                 Error(v, Down<float>(t.old_out.v.p, rows * kKv), rows, kKv),
                 Error(cache_new, cache_old, 2 * rows, kKv)});
      ok = Report(rope ? "qkv heads rope" : "qkv heads", rows, host, q8) && ok;
    }
  }
  // One flipped weight byte of q.
  const auto flipped = static_cast<std::uint8_t>(t.wq.fp5[0] ^ 0xFFU);
  HIP_OK(hipMemcpy(t.wq.d5.p, &flipped, 1, hipMemcpyHostToDevice));
  t.Old(2, false);
  t.New(2, false);
  HIP_OK(hipDeviceSynchronize());
  const double error = Error(Down<float>(t.new_out.q.p, 2 * kQ),
                             Down<float>(t.old_out.q.p, 2 * kQ), 2, kQ);
  HIP_OK(hipMemcpy(t.wq.d5.p, t.wq.fp5.data(), 1, hipMemcpyHostToDevice));
  const bool caught = !(error <= kLimit);
  std::printf("%s control qkv: one flipped weight byte gives %.3g\n",
              caught ? "PASS" : "FAIL", error);
  return ok && caught;
}

struct OutOut {
  Dev y{kMost * kHidden * sizeof(float)};
  Dev hidden{kMost * kHidden * sizeof(float)};
  Dev normed{kMost * kHidden * sizeof(float)};
  Dev qs{kMost * kHidden};
  Dev ds{kMost * kHidden / 32 * sizeof(float)};
  void Clear(const std::vector<float>& start) const {
    Fill(y, kMost * kHidden * sizeof(float));
    Up(hidden, start);
    Fill(normed, kMost * kHidden * sizeof(float));
    Fill(qs, kMost * kHidden);
    Fill(ds, kMost * kHidden / 32 * sizeof(float));
  }
};

struct Output {
  Matrix w{kHidden, kQ};
  std::vector<float> x = Values(kMost * kQ);
  std::vector<float> start = Values(kMost * kHidden);
  std::vector<float> norm = Values(kHidden);
  Dev dx{kMost * kQ * sizeof(float)};
  Dev dn{kHidden * sizeof(float)};
  OutOut old_out;
  OutOut new_out;

  Output() {
    Up(dx, x);
    Up(dn, norm);
  }

  void New(std::size_t rows, hipStream_t stream = nullptr) const {
    const OutOut& o = new_out;
    Need(hip::TryLaunchFlintFp5RowsAddNormQ8(
             w.d5.p, dx.F(), o.y.F(), rows, kHidden, kQ, o.hidden.F(), dn.F(),
             o.normed.F(), kEps, o.qs.As<std::int8_t>(), o.ds.F(), stream),
         "output fp5");
  }

  void Old(std::size_t rows) const {
    const OutOut& o = old_out;
    if (rows == 1) {
      Need(hip::LaunchFlintOprojNormQ8(
               w.d8.p, dx.F(), o.y.F(), kHidden, kQ, o.hidden.F(), dn.F(),
               o.normed.F(), o.qs.As<std::int8_t>(), o.ds.F(), kEps, nullptr)
               .ok,
           "output q8_0");
      return;
    }
    if (rows <= 4) {
      Need(hip::TryLaunchQ8RowsAddNormQ8(
               w.d8.p, dx.F(), o.y.F(), rows, kHidden, kQ, o.hidden.F(), dn.F(),
               o.normed.F(), kEps, o.qs.As<std::int8_t>(), o.ds.F(), nullptr),
           "output rows q8_0");
      return;
    }
    hip::LaunchBatchedQuantGEMMFp32(GgmlType::kQ8_0, w.d8.p, dx.F(), o.y.F(),
                                    rows, kHidden, kQ, nullptr);
    for (std::size_t r = 0; r < rows; ++r) {
      const std::size_t at = r * kHidden;
      Need(hip::LaunchLfm2AddRMSNormQ8(
               o.hidden.F() + at, o.y.F() + at, dn.F(), o.normed.F() + at,
               o.qs.As<std::int8_t>() + at, o.ds.F() + at / 32,
               static_cast<std::uint32_t>(kHidden), kEps, nullptr)
               .ok,
           "add norm q8");
    }
  }
};

// The Q8_1 copy of `normed`, coded on the host as the kernel codes it.
bool CodesMatch(const OutOut& o, std::size_t rows) {
  const auto normed = Down<float>(o.normed.p, rows * kHidden);
  const auto qs = Down<std::int8_t>(o.qs.p, rows * kHidden);
  const auto ds = Down<float>(o.ds.p, rows * kHidden / 32);
  for (std::size_t b = 0; b < ds.size(); ++b) {
    float amax = 0.0F;
    float top = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      const float v = normed[b * 32 + j];
      if (std::fabs(v) > amax) {
        amax = std::fabs(v);
        top = v;
      }
    }
    const float d = top / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    if (ds[b] != d) {
      return false;
    }
    for (std::size_t j = 0; j < 32; ++j) {
      const auto want =
          static_cast<std::int8_t>(std::round(normed[b * 32 + j] * id));
      if (qs[b * 32 + j] != want) {
        return false;
      }
    }
  }
  return true;
}

bool CheckOutput(const Output& t) {
  const auto ry = t.w.Reference(t.x, kMost);
  std::vector<double> rh(kMost * kHidden);
  std::vector<double> rn(kMost * kHidden);
  for (std::size_t i = 0; i < rh.size(); ++i) {
    rh[i] = static_cast<double>(t.start[i]) + ry[i];
    rn[i] = rh[i];
  }
  for (std::size_t r = 0; r < kMost; ++r) {
    Norm(&rn[r * kHidden], t.norm);
  }
  bool ok = true;
  for (const std::size_t rows : kRowCounts) {
    const std::size_t n = rows * kHidden;
    t.old_out.Clear(t.start);
    t.new_out.Clear(t.start);
    t.Old(rows);
    t.New(rows);
    HIP_OK(hipDeviceSynchronize());
    const auto y = Down<float>(t.new_out.y.p, n);
    const auto h = Down<float>(t.new_out.hidden.p, n);
    const auto nm = Down<float>(t.new_out.normed.p, n);
    const double host =
        Worst({Error(y, ry, rows, kHidden), Error(h, rh, rows, kHidden),
               Error(nm, rn, rows, kHidden)});
    const auto ds_new = Down<float>(t.new_out.ds.p, n / 32);
    const auto ds_old = Down<float>(t.old_out.ds.p, n / 32);
    const auto qs_new = Down<std::int8_t>(t.new_out.qs.p, n);
    const auto qs_old = Down<std::int8_t>(t.old_out.qs.p, n);
    std::size_t moved = 0;
    bool near = true;
    for (std::size_t i = 0; i < n; ++i) {
      const int step = std::abs(qs_new[i] - qs_old[i]);
      moved += step != 0 ? 1U : 0U;
      near = near && step <= 1;
    }
    const bool coded = CodesMatch(t.new_out, rows) && near;
    const double q8 = Worst(
        {Error(y, Down<float>(t.old_out.y.p, n), rows, kHidden),
         Error(h, Down<float>(t.old_out.hidden.p, n), rows, kHidden),
         Error(nm, Down<float>(t.old_out.normed.p, n), rows, kHidden),
         Error(ds_new, ds_old, rows, kHidden / 32), coded ? 0.0 : INFINITY});
    ok = Report("output add norm q8", rows, host, q8) && ok;
    if (moved != 0) {
      std::printf("  %zu of %zu Q8_1 codes one step apart\n", moved, n);
    }
  }
  const auto flipped = static_cast<std::uint8_t>(t.w.fp5[0] ^ 0xFFU);
  HIP_OK(hipMemcpy(t.w.d5.p, &flipped, 1, hipMemcpyHostToDevice));
  t.new_out.Clear(t.start);
  t.New(2);
  HIP_OK(hipDeviceSynchronize());
  const double error =
      Error(Down<float>(t.new_out.y.p, 2 * kHidden), ry, 2, kHidden);
  HIP_OK(hipMemcpy(t.w.d5.p, t.w.fp5.data(), 1, hipMemcpyHostToDevice));
  const bool caught = !(error <= kLimit);
  std::printf("%s control output: one flipped weight byte gives %.3g\n",
              caught ? "PASS" : "FAIL", error);
  return ok && caught;
}

// Both launches captured in a graph and replayed give the eager results.
bool CheckGraph(const Heads& h, const Output& o) {
  bool ok = true;
  for (const std::size_t rows : {1, 4, 8}) {
    const std::size_t n = rows * kHidden;
    h.new_out.Clear();
    o.new_out.Clear(o.start);
    h.New(rows, true);
    o.New(rows);
    HIP_OK(hipDeviceSynchronize());
    const auto q = Down<float>(h.new_out.q.p, rows * kQ);
    const auto cache = Down<std::uint32_t>(h.new_out.cache.p, 2 * kPlane);
    const auto normed = Down<float>(o.new_out.normed.p, n);
    const auto qs = Down<std::int8_t>(o.new_out.qs.p, n);

    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreate(&stream));
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    h.New(rows, true, stream);
    o.New(rows, stream);
    HIP_OK(hipStreamEndCapture(stream, &graph));
    HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    bool same = true;
    for (int rep = 0; rep < 2; ++rep) {
      h.new_out.Clear();
      o.new_out.Clear(o.start);
      HIP_OK(hipDeviceSynchronize());
      HIP_OK(hipGraphLaunch(exec, stream));
      HIP_OK(hipStreamSynchronize(stream));
      same = same && Down<float>(h.new_out.q.p, rows * kQ) == q &&
             Down<std::uint32_t>(h.new_out.cache.p, 2 * kPlane) == cache &&
             Down<float>(o.new_out.normed.p, n) == normed &&
             Down<std::int8_t>(o.new_out.qs.p, n) == qs;
    }
    HIP_OK(hipGraphExecDestroy(exec));
    HIP_OK(hipGraphDestroy(graph));
    HIP_OK(hipStreamDestroy(stream));
    std::printf("%s graph replay rows=%zu\n", same ? "PASS" : "FAIL", rows);
    ok = ok && same;
  }
  return ok;
}

// The separate reply and prompt launches, against the host.
bool CheckSeparate(const Output& o) {
  const auto ref = o.w.Reference(o.x, kMost);
  Dev y(kMost * kHidden * sizeof(float));
  Fill(y, kMost * kHidden * sizeof(float));
  hip::FlintFp5Rows(o.w.d5.p, o.dx.F(), y.F(), kMost, kHidden, kQ, nullptr,
                    "attn_output");
  HIP_OK(hipDeviceSynchronize());
  // The input is coded to 8 bits here.
  const double rows_error =
      Error(Down<float>(y.p, kMost * kHidden), ref, kMost, kHidden);
  std::vector<__half> half(o.x.size());
  for (std::size_t i = 0; i < half.size(); ++i) {
    half[i] = __float2half(o.x[i]);
  }
  Dev dh(half.size() * sizeof(__half));
  Up(dh, half);
  Fill(y, kMost * kHidden * sizeof(float));
  hip::FlintFp5Prompt(o.w.d5.p, dh.As<__half>(), y.F(), kMost, kHidden, kQ,
                      nullptr, "attn_output");
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  const double prompt_error =
      Error(Down<float>(y.p, kMost * kHidden), ref, kMost, kHidden);
  const bool pass = rows_error < 2e-2 && prompt_error < 2e-3;
  std::printf("%s separate rows=%.3g prompt=%.3g\n", pass ? "PASS" : "FAIL",
              rows_error, prompt_error);
  return pass;
}

template<typename Launch>
double MedianUs(const Launch& launch) {
  hipEvent_t e0 = nullptr;
  hipEvent_t e1 = nullptr;
  HIP_OK(hipEventCreate(&e0));
  HIP_OK(hipEventCreate(&e1));
  for (int i = 0; i < 3; ++i) {
    launch();
  }
  HIP_OK(hipDeviceSynchronize());
  std::vector<double> us;
  for (int i = 0; i < 21; ++i) {
    HIP_OK(hipEventRecord(e0, nullptr));
    launch();
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    float ms = 0.0F;
    HIP_OK(hipEventElapsedTime(&ms, e0, e1));
    us.push_back(static_cast<double>(ms) * 1000.0);
  }
  HIP_OK(hipEventDestroy(e0));
  HIP_OK(hipEventDestroy(e1));
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

void Times(const Heads& h, const Output& o) {
  for (const std::size_t rows : {1, 2, 4, 8}) {
    const double q_old = MedianUs([&] { h.Old(rows, true); });
    const double q_new = MedianUs([&] { h.New(rows, true); });
    o.old_out.Clear(o.start);
    o.new_out.Clear(o.start);
    const double o_old = MedianUs([&] { o.Old(rows); });
    const double o_new = MedianUs([&] { o.New(rows); });
    std::printf(
        "time rows=%zu qkv q8_0 %.1f us fp5 %.1f us output q8_0 %.1f us fp5 "
        "%.1f us%s\n",
        rows, q_old, q_new, o_old, o_new,
        rows > 4 ? " (q8_0 separate launches)" : "");
  }
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional, "flint_fp5_test");
  if (gate != 0) {
    return gate;
  }
  (void)superroc_fp4_slot_stream_attach_grow(nullptr, "flint_fp5_test", 0);
  if (!hip::WarmupRocmFp4Slots(kQ, nullptr) ||
      superroc_fp4_slots_warm_moe(0, 0, static_cast<int>(kMost * kQ)) !=
          SUPERROC_FP4_OK) {
    std::printf("FAIL warm-up\n");
    return 1;
  }
  bool ok = true;
  try {
    const Heads heads;
    const Output output;
    ok = CheckHeads(heads) && ok;
    ok = CheckOutput(output) && ok;
    ok = CheckGraph(heads, output) && ok;
    ok = CheckSeparate(output) && ok;
    Times(heads, output);
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
  }
  std::printf("%s\n", ok ? "FLINT_FP5-OK" : "FLINT_FP5-FAIL");
  return ok ? 0 : 1;
}
#endif  // defined(ENGINE_ENABLE_HIP)
