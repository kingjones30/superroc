// Synthetic-data checks of the gemma4 attention operators against a CPU
// formula with double accumulation (no model file).
//
//   gemma4_attention_test            all checks; exit 0 when every one passes
//   gemma4_attention_test --decode   the decode and verify checks alone
//   gemma4_attention_test --bench    decode timings at 4,096, 32,768 and
//                                    102,400 keys
//
// The CPU formulas follow the reference forward: RMS norm with the square sum
// in double, RoPE by the running product of base^(-2 / head_dim) in f32 with
// every pair rotated (frequency factor 1e30 included), and for full blocks
// K = rope(f32(V-hat) * k_norm). Scores, softmax and the value sum are in
// double. A row passes when its largest absolute difference is at most
// 1e-5 of the row's L2 norm.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/gemma4/hip/gemma4_attention.hpp"
#include "tests/testing/guarded_alloc.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {

namespace gpu = superroc::models::gemma4::gpu;
using superroc::quant::FloatToFp16;
using superroc::quant::Fp16ToFloat;

constexpr std::uint32_t kQHeads = 16;
constexpr std::uint32_t kFullKv = 2;
constexpr std::uint32_t kFullDim = 512;
constexpr std::uint32_t kSlidingKv = 8;
constexpr std::uint32_t kSlidingDim = 256;
constexpr std::uint32_t kWindow = 1024;
constexpr std::uint32_t kRingRows = 3072;
constexpr float kFullBase = 1e6F;
constexpr float kSlidingBase = 1e4F;
constexpr float kEps = 1e-6F;
constexpr double kRowTolerance = 1e-5;
/// Queries, keys and weights rounded to one half each.
constexpr double kLeanRowTolerance = 2e-3;
/// Whether the prompt passes below run in that form.
bool g_lean = false;
constexpr std::uint16_t kHalfNan = 0x7E00;

int g_failures = 0;
int g_checks = 0;
// Running hash of every buffer read back. All inputs have fixed seeds, so two
// builds of the kernels give the same bits when their hashes are equal.
std::uint64_t g_output_hash = 1469598103934665603ULL;

void Check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool HipOk(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::printf("FAIL hip %s: %s\n", what, hipGetErrorString(e));
    ++g_failures;
    return false;
  }
  return true;
}

template<typename T>
class DeviceBuffer {
public:
  explicit DeviceBuffer(std::size_t count)
      : ptr_(superroc::test::GuardedAlloc(std::max<std::size_t>(count, 1) *
                                          sizeof(T))),
        count_(count) {}
  ~DeviceBuffer() {
    if (ptr_ != nullptr && !superroc::test::GuardedFree(ptr_)) {
      Check(false, "a kernel wrote outside a buffer");
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  [[nodiscard]] T* get() const { return static_cast<T*>(ptr_); }
  bool Upload(const std::vector<T>& h) {
    return HipOk(
        hipMemcpy(ptr_, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
        "upload");
  }
  bool Download(std::vector<T>& h) {
    h.resize(count_);
    const bool ok = HipOk(
        hipMemcpy(h.data(), ptr_, count_ * sizeof(T), hipMemcpyDeviceToHost),
        "download");
    for (const T& x : h) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &x, sizeof(T));
      g_output_hash = (g_output_hash ^ bits) * 1099511628211ULL;
    }
    return ok;
  }

private:
  void* ptr_{nullptr};
  std::size_t count_{0};
};

/// splitmix64 with normal samples by Box-Muller.
class Rng {
public:
  explicit Rng(std::uint64_t seed) : s_(seed) {}
  std::uint64_t Next() {
    std::uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double Uniform() {
    return (static_cast<double>(Next() >> 11) + 0.5) * 0x1.0p-53;
  }
  float Normal() {
    const double u = Uniform();
    const double v = Uniform();
    return static_cast<float>(std::sqrt(-2.0 * std::log(u)) *
                              std::cos(6.283185307179586 * v));
  }

private:
  std::uint64_t s_;
};

std::vector<float> Normals(std::uint64_t seed, std::size_t n, float scale,
                           float offset = 0.0F) {
  Rng r(seed);
  std::vector<float> v(n);
  for (auto& x : v) {
    x = offset + scale * r.Normal();
  }
  return v;
}

/// The model's full-block factors: 64 x 1.0, then 192 x 1e30.
std::vector<float> ModelFactors() {
  std::vector<float> f(kFullDim / 2, 1e30F);
  std::fill_n(f.begin(), 64, 1.0F);
  return f;
}

/// The prompt pass's rotating-pair count: 1 + the last pair whose factor is
/// not above the identity threshold (2^64, the value the pass uses). The
/// model's factors give 64.
std::uint32_t RotatingPairCount(const std::vector<float>& factors) {
  constexpr float kIdentity = 18446744073709551616.0F;
  std::uint32_t rot = 0;
  for (std::uint32_t i = 0; i < factors.size(); ++i) {
    if (!(factors[i] > kIdentity)) {
      rot = i + 1;
    }
  }
  return rot;
}

// ----------------------------- CPU formulas --------------------------------

void CpuRmsNorm(float* x, const float* w, std::size_t n, float eps) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0F / std::sqrt(mean + eps);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = x[i] * scale;
  }
  if (w != nullptr) {
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = x[i] * w[i];
    }
  }
}

/// NEOX RoPE as the reference forward computes it: every pair rotated.
void CpuRope(float* x, std::uint32_t dim, std::uint32_t pos, float base,
             const float* factors) {
  const float theta_scale = std::pow(base, -2.0F / static_cast<float>(dim));
  const std::uint32_t half = dim / 2;
  float theta = static_cast<float>(pos);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float ff = factors != nullptr ? factors[i] : 1.0F;
    const float angle = theta / ff;
    const float cs = std::cos(angle);
    const float sn = std::sin(angle);
    const float x0 = x[i];
    const float x1 = x[i + half];
    const float a0 = x0 * cs;
    const float a1 = x1 * sn;
    const float b0 = x0 * sn;
    const float b1 = x1 * cs;
    x[i] = a0 - a1;
    x[i + half] = b0 + b1;
    theta *= theta_scale;
  }
}

/// Worst |a - b| / ||b||_2 over rows of `width`.
double WorstRowError(const std::vector<float>& a, const std::vector<float>& b,
                     std::size_t width) {
  double worst = 0.0;
  for (std::size_t r = 0; r * width < b.size(); ++r) {
    double norm = 0.0;
    double err = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
      const double ref = b[r * width + i];
      norm += ref * ref;
      err = std::max(
          err, OrInf(std::abs(static_cast<double>(a[r * width + i]) - ref)));
    }
    norm = std::sqrt(norm);
    const double rel = norm > 0.0 ? err / norm : err;
    if (std::isnan(rel)) {
      return rel;
    }
    worst = std::max(worst, OrInf(rel));
  }
  return worst;
}

// ----------------------------- full decode ---------------------------------

struct FullCase {
  std::uint32_t n_keys;
  float k_norm_scale;
  bool model_factors;
  bool split{false};  // the matrix-unit form of long conversations
};

/// CPU attention of the 16 query heads over plane rows 0 .. n_keys - 1.
std::vector<float> CpuFullDecode(const std::vector<float>& q,
                                 const std::vector<std::uint16_t>& plane,
                                 const std::vector<float>& kn,
                                 const float* factors, std::uint32_t n_keys) {
  const std::uint32_t group = kQHeads / kFullKv;
  std::vector<double> scores(static_cast<std::size_t>(kQHeads) * n_keys);
  std::vector<float> k(kFullDim);
  for (std::uint32_t t = 0; t < n_keys; ++t) {
    for (std::uint32_t g = 0; g < kFullKv; ++g) {
      const std::uint16_t* row =
          plane.data() + (static_cast<std::size_t>(t) * kFullKv + g) * kFullDim;
      for (std::uint32_t i = 0; i < kFullDim; ++i) {
        k[i] = Fp16ToFloat(row[i]) * kn[i];
      }
      CpuRope(k.data(), kFullDim, t, kFullBase, factors);
      for (std::uint32_t hh = 0; hh < group; ++hh) {
        const std::uint32_t h = g * group + hh;
        const float* qh = q.data() + static_cast<std::size_t>(h) * kFullDim;
        double s = 0.0;
        for (std::uint32_t i = 0; i < kFullDim; ++i) {
          s += static_cast<double>(qh[i]) * static_cast<double>(k[i]);
        }
        scores[static_cast<std::size_t>(h) * n_keys + t] = s;
      }
    }
  }
  std::vector<float> out(static_cast<std::size_t>(kQHeads) * kFullDim);
  std::vector<double> acc(kFullDim);
  for (std::uint32_t h = 0; h < kQHeads; ++h) {
    const std::uint32_t g = h / group;
    double* sh = scores.data() + static_cast<std::size_t>(h) * n_keys;
    double mx = -INFINITY;
    for (std::uint32_t t = 0; t < n_keys; ++t) {
      mx = std::max(mx, sh[t]);
    }
    double sum = 0.0;
    for (std::uint32_t t = 0; t < n_keys; ++t) {
      sh[t] = std::exp(sh[t] - mx);
      sum += sh[t];
    }
    std::fill(acc.begin(), acc.end(), 0.0);
    for (std::uint32_t t = 0; t < n_keys; ++t) {
      const std::uint16_t* row =
          plane.data() + (static_cast<std::size_t>(t) * kFullKv + g) * kFullDim;
      const double p = sh[t] / sum;
      for (std::uint32_t i = 0; i < kFullDim; ++i) {
        acc[i] += p * static_cast<double>(Fp16ToFloat(row[i]));
      }
    }
    for (std::uint32_t i = 0; i < kFullDim; ++i) {
      out[static_cast<std::size_t>(h) * kFullDim + i] =
          static_cast<float>(acc[i]);
    }
  }
  return out;
}

std::vector<std::uint16_t> RandomPlane(std::uint64_t seed, std::size_t rows) {
  Rng r(seed);
  std::vector<std::uint16_t> p(rows * kFullKv * kFullDim);
  for (auto& x : p) {
    x = FloatToFp16(r.Normal());
  }
  return p;
}

void TestFullDecode(const FullCase& c, std::uint64_t seed) {
  const std::vector<float> factors = ModelFactors();
  const float* hf = c.model_factors ? factors.data() : nullptr;
  const std::vector<float> q = Normals(seed, kQHeads * kFullDim, 1.0F);
  const std::vector<float> kn =
      Normals(seed + 1, kFullDim, 0.1F * c.k_norm_scale, c.k_norm_scale);
  std::vector<std::uint16_t> plane = RandomPlane(seed + 2, c.n_keys);
  plane.resize(plane.size() + 64 * kFullKv * kFullDim, kHalfNan);

  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> dout(kQHeads * kFullDim);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnDecodeScratchBytes(c.n_keys, kQHeads);
  DeviceBuffer<std::uint8_t> dscratch(scratch_bytes);
  if (dq.get() == nullptr || dplane.get() == nullptr ||
      dscratch.get() == nullptr || !dq.Upload(q) || !dkn.Upload(kn) ||
      !dfac.Upload(factors) || !dplane.Upload(plane)) {
    Check(false, "full decode buffers");
    return;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = c.n_keys + 64;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = c.model_factors ? dfac.get() : nullptr;
  rope.head_dim = kFullDim;
  rope.rot_pairs = c.split ? RotatingPairCount(factors) : 0;
  const gpu::Gemma4Status st = gpu::Gemma4AttnFullDecode(
      dq.get(), view, dkn.get(), rope, c.n_keys - 1, kQHeads, dout.get(),
      dscratch.get(), scratch_bytes, nullptr);
  std::vector<float> got;
  if (!HipOk(hipDeviceSynchronize(), "full decode") || !dout.Download(got)) {
    Check(false, "full decode run");
    return;
  }
  const std::vector<float> want = CpuFullDecode(q, plane, kn, hf, c.n_keys);
  const double err = WorstRowError(got, want, kFullDim);
  const bool ok = st == gpu::Gemma4Status::kOk &&
                  err <= (c.split ? kLeanRowTolerance : kRowTolerance);
  char name[176];
  std::snprintf(name, sizeof(name),
                "full_decode %skeys=%u k_norm=%.4g factors=%s: status %d, "
                "worst row error %.3e",
                c.split ? "split " : "", c.n_keys,
                static_cast<double>(c.k_norm_scale),
                c.model_factors ? "model" : "none", static_cast<int>(st), err);
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

// ----------------------------- sliding decode ------------------------------

/// K and V rows of one position (8 heads x 256 each, F16).
void SlidingRow(std::uint32_t pos, std::vector<std::uint16_t>& k,
                std::vector<std::uint16_t>& v) {
  Rng r(0xA5A5000000000000ULL ^ (static_cast<std::uint64_t>(pos) * 0x9E37ULL));
  k.resize(kSlidingKv * kSlidingDim);
  v.resize(kSlidingKv * kSlidingDim);
  for (auto& x : k) {
    x = FloatToFp16(r.Normal());
  }
  for (auto& x : v) {
    x = FloatToFp16(r.Normal());
  }
}

void TestSlidingDecode(std::uint32_t n_ctx, float q_scale, std::uint64_t seed) {
  const std::uint32_t pos = n_ctx - 1;
  const std::uint32_t lo = pos + 1 > kWindow ? pos + 1 - kWindow : 0;
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  // Ring: the window's positions in their rows, every other row NaN.
  std::vector<std::uint16_t> ring_k(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> ring_v(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> rk;
  std::vector<std::uint16_t> rv;
  std::vector<std::vector<std::uint16_t>> keys;
  std::vector<std::vector<std::uint16_t>> vals;
  for (std::uint32_t p = lo; p <= pos; ++p) {
    SlidingRow(p, rk, rv);
    const std::size_t row = p % kRingRows;
    std::copy(rk.begin(), rk.end(), ring_k.begin() + row * row_elems);
    std::copy(rv.begin(), rv.end(), ring_v.begin() + row * row_elems);
    keys.push_back(rk);
    vals.push_back(rv);
  }
  const std::vector<float> q = Normals(seed, kQHeads * kSlidingDim, q_scale);

  // CPU: query head h reads KV head h / 2.
  std::vector<float> want(kQHeads * kSlidingDim);
  const std::uint32_t n = pos + 1 - lo;
  std::vector<double> sc(n);
  for (std::uint32_t h = 0; h < kQHeads; ++h) {
    const std::uint32_t g = h / (kQHeads / kSlidingKv);
    double mx = -INFINITY;
    for (std::uint32_t t = 0; t < n; ++t) {
      double s = 0.0;
      for (std::uint32_t i = 0; i < kSlidingDim; ++i) {
        s += static_cast<double>(q[h * kSlidingDim + i]) *
             static_cast<double>(Fp16ToFloat(keys[t][g * kSlidingDim + i]));
      }
      sc[t] = s;
      mx = std::max(mx, s);
    }
    double sum = 0.0;
    for (auto& s : sc) {
      s = std::exp(s - mx);
      sum += s;
    }
    for (std::uint32_t i = 0; i < kSlidingDim; ++i) {
      double a = 0.0;
      for (std::uint32_t t = 0; t < n; ++t) {
        a += sc[t] / sum *
             static_cast<double>(Fp16ToFloat(vals[t][g * kSlidingDim + i]));
      }
      want[h * kSlidingDim + i] = static_cast<float>(a);
    }
  }

  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<std::uint16_t> dk(ring_k.size());
  DeviceBuffer<std::uint16_t> dv(ring_v.size());
  DeviceBuffer<float> dout(kQHeads * kSlidingDim);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnDecodeScratchBytes(kWindow, kQHeads);
  DeviceBuffer<std::uint8_t> dscratch(scratch_bytes);
  if (!dq.Upload(q) || !dk.Upload(ring_k) || !dv.Upload(ring_v)) {
    Check(false, "sliding decode buffers");
    return;
  }
  gpu::Gemma4RingView ring;
  ring.k = dk.get();
  ring.v = dv.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  const gpu::Gemma4Status st =
      gpu::Gemma4AttnSlidingDecode(dq.get(), ring, pos, kQHeads, dout.get(),
                                   dscratch.get(), scratch_bytes, nullptr);
  std::vector<float> got;
  if (!HipOk(hipDeviceSynchronize(), "sliding decode") || !dout.Download(got)) {
    Check(false, "sliding decode run");
    return;
  }
  const double err = WorstRowError(got, want, kSlidingDim);
  char name[160];
  std::snprintf(name, sizeof(name),
                "sliding_decode ctx=%u q_scale=%.3g: status %d, worst row "
                "error %.3e",
                n_ctx, static_cast<double>(q_scale), static_cast<int>(st), err);
  const bool ok = st == gpu::Gemma4Status::kOk && err <= kRowTolerance;
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

// ------------------------- multi-row verify --------------------------------

/// The n_rows rows at positions ctx - n_rows .. ctx - 1, run once per row and
/// once as a multi-row verify; every row's output must be byte-identical (the
/// verify reads each K/V row once for all rows, but keeps each row's bits).
void TestFullVerify(std::uint32_t ctx, std::uint32_t n_rows, std::uint64_t seed,
                    bool split = false) {
  const std::uint32_t pos0 = ctx - n_rows;
  const std::vector<float> factors = ModelFactors();
  const std::vector<float> q = Normals(
      seed, static_cast<std::size_t>(n_rows) * kQHeads * kFullDim, 1.0F);
  const std::vector<float> kn = Normals(seed + 1, kFullDim, 0.00625F, 0.0625F);
  std::vector<std::uint16_t> plane = RandomPlane(seed + 2, ctx);
  plane.resize(plane.size() + 64 * kFullKv * kFullDim, kHalfNan);
  const std::size_t rows_elems =
      static_cast<std::size_t>(n_rows) * kQHeads * kFullDim;

  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> dsingle(rows_elems);
  DeviceBuffer<float> dmulti(rows_elems);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnVerifyScratchBytes(ctx, kQHeads, n_rows);
  DeviceBuffer<std::uint8_t> dscratch(scratch_bytes);
  if (dq.get() == nullptr || dplane.get() == nullptr ||
      dsingle.get() == nullptr || dmulti.get() == nullptr ||
      dscratch.get() == nullptr || !dq.Upload(q) || !dkn.Upload(kn) ||
      !dfac.Upload(factors) || !dplane.Upload(plane)) {
    Check(false, "full verify buffers");
    return;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = ctx + 64;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  rope.rot_pairs = split ? RotatingPairCount(factors) : 0;
  for (std::uint32_t r = 0; r < n_rows; ++r) {
    const gpu::Gemma4Status s = gpu::Gemma4AttnFullDecode(
        dq.get() + static_cast<std::size_t>(r) * kQHeads * kFullDim, view,
        dkn.get(), rope, pos0 + r, kQHeads,
        dsingle.get() + static_cast<std::size_t>(r) * kQHeads * kFullDim,
        dscratch.get(), scratch_bytes, nullptr);
    if (s != gpu::Gemma4Status::kOk) {
      Check(false, "full verify single decode");
      return;
    }
  }
  const gpu::Gemma4Status st = gpu::Gemma4AttnFullVerify(
      dq.get(), view, dkn.get(), rope, pos0, n_rows, kQHeads, dmulti.get(),
      dscratch.get(), scratch_bytes, nullptr);
  std::vector<float> single;
  std::vector<float> multi;
  if (!HipOk(hipDeviceSynchronize(), "full verify") ||
      !dsingle.Download(single) || !dmulti.Download(multi)) {
    Check(false, "full verify run");
    return;
  }
  const bool same = std::memcmp(single.data(), multi.data(),
                                single.size() * sizeof(float)) == 0;
  char name[176];
  std::snprintf(name, sizeof(name),
                "full_verify %sctx=%u rows=%u: status %d, multi-row bits %s "
                "single-row",
                split ? "split " : "", ctx, n_rows, static_cast<int>(st),
                same ? "equal to" : "DIFFER from");
  const bool ok = st == gpu::Gemma4Status::kOk && same;
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

void TestSlidingVerify(std::uint32_t ctx, std::uint32_t n_rows,
                       std::uint64_t seed) {
  const std::uint32_t pos0 = ctx - n_rows;
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  std::vector<std::uint16_t> ring_k(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> ring_v(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> rk;
  std::vector<std::uint16_t> rv;
  const std::uint32_t last = ctx - 1;
  const std::uint32_t lo_first = pos0 + 1 > kWindow ? pos0 + 1 - kWindow : 0;
  for (std::uint32_t p = lo_first; p <= last; ++p) {
    SlidingRow(p, rk, rv);
    const std::size_t row = p % kRingRows;
    std::copy(rk.begin(), rk.end(), ring_k.begin() + row * row_elems);
    std::copy(rv.begin(), rv.end(), ring_v.begin() + row * row_elems);
  }
  const std::vector<float> q = Normals(
      seed, static_cast<std::size_t>(n_rows) * kQHeads * kSlidingDim, 1.0F);
  const std::size_t rows_elems =
      static_cast<std::size_t>(n_rows) * kQHeads * kSlidingDim;

  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<std::uint16_t> dk(ring_k.size());
  DeviceBuffer<std::uint16_t> dv(ring_v.size());
  DeviceBuffer<float> dsingle(rows_elems);
  DeviceBuffer<float> dmulti(rows_elems);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnVerifyScratchBytes(ctx, kQHeads, n_rows);
  DeviceBuffer<std::uint8_t> dscratch(scratch_bytes);
  if (dq.get() == nullptr || dk.get() == nullptr || dv.get() == nullptr ||
      dsingle.get() == nullptr || dmulti.get() == nullptr ||
      dscratch.get() == nullptr || !dq.Upload(q) || !dk.Upload(ring_k) ||
      !dv.Upload(ring_v)) {
    Check(false, "sliding verify buffers");
    return;
  }
  gpu::Gemma4RingView ring;
  ring.k = dk.get();
  ring.v = dv.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  for (std::uint32_t r = 0; r < n_rows; ++r) {
    const gpu::Gemma4Status s = gpu::Gemma4AttnSlidingDecode(
        dq.get() + static_cast<std::size_t>(r) * kQHeads * kSlidingDim, ring,
        pos0 + r, kQHeads,
        dsingle.get() + static_cast<std::size_t>(r) * kQHeads * kSlidingDim,
        dscratch.get(), scratch_bytes, nullptr);
    if (s != gpu::Gemma4Status::kOk) {
      Check(false, "sliding verify single decode");
      return;
    }
  }
  const gpu::Gemma4Status st = gpu::Gemma4AttnSlidingVerify(
      dq.get(), ring, pos0, n_rows, kQHeads, dmulti.get(), dscratch.get(),
      scratch_bytes, nullptr);
  std::vector<float> single;
  std::vector<float> multi;
  if (!HipOk(hipDeviceSynchronize(), "sliding verify") ||
      !dsingle.Download(single) || !dmulti.Download(multi)) {
    Check(false, "sliding verify run");
    return;
  }
  const bool same = std::memcmp(single.data(), multi.data(),
                                single.size() * sizeof(float)) == 0;
  char name[176];
  std::snprintf(name, sizeof(name),
                "sliding_verify ctx=%u rows=%u: status %d, multi-row bits %s "
                "single-row",
                ctx, n_rows, static_cast<int>(st),
                same ? "equal to" : "DIFFER from");
  const bool ok = st == gpu::Gemma4Status::kOk && same;
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

// ----------------------------- prompt pass ---------------------------------

/// Rows of a prompt chunk checked against the CPU formula: the first 8, the
/// last 8, every 97th and every row congruent to 5 mod 16 (a second residue
/// class, so a defect confined to one residue cannot hide between samples).
std::vector<std::uint32_t> SampleRows(std::uint32_t n_rows) {
  std::vector<std::uint32_t> rows;
  for (std::uint32_t r = 0; r < n_rows; ++r) {
    if (r < 8 || r + 8 >= n_rows || r % 97 == 0 || r % 16 == 5) {
      rows.push_back(r);
    }
  }
  return rows;
}

/// Runs fn(0) .. fn(n - 1), the reference rows of one case, on up to eight
/// threads.
template<typename Fn>
void ForRows(std::size_t n, const Fn& fn) {
  std::atomic<std::size_t> next{0};
  const auto work = [&] {
    for (std::size_t i = next++; i < n; i = next++) {
      fn(i);
    }
  };
  std::vector<std::thread> threads;
  for (std::size_t i = 1; i < std::min<std::size_t>(n, 8); ++i) {
    threads.emplace_back(work);
  }
  work();
  for (std::thread& t : threads) {
    t.join();
  }
}

/// Full-block K of keys 0 .. n_keys - 1, [key][kv head][512], as the
/// reference forms it.
std::vector<float> CpuFullKeys(const std::vector<std::uint16_t>& plane,
                               const std::vector<float>& kn,
                               const float* factors, std::uint32_t n_keys) {
  std::vector<float> keys(static_cast<std::size_t>(n_keys) * kFullKv *
                          kFullDim);
  for (std::uint32_t t = 0; t < n_keys; ++t) {
    for (std::uint32_t g = 0; g < kFullKv; ++g) {
      const std::size_t o =
          (static_cast<std::size_t>(t) * kFullKv + g) * kFullDim;
      for (std::uint32_t i = 0; i < kFullDim; ++i) {
        keys[o + i] = Fp16ToFloat(plane[o + i]) * kn[i];
      }
      CpuRope(keys.data() + o, kFullDim, t, kFullBase, factors);
    }
  }
  return keys;
}

/// One query row (16 heads) over keys 0 .. n_keys - 1 with precomputed K.
void CpuFullRow(const float* q, const std::vector<float>& keys,
                const std::vector<std::uint16_t>& plane, std::uint32_t n_keys,
                float* out) {
  const std::uint32_t group = kQHeads / kFullKv;
  std::vector<double> sc(n_keys);
  for (std::uint32_t h = 0; h < kQHeads; ++h) {
    const std::uint32_t g = h / group;
    const float* qh = q + static_cast<std::size_t>(h) * kFullDim;
    double mx = -INFINITY;
    for (std::uint32_t t = 0; t < n_keys; ++t) {
      const float* k =
          keys.data() + (static_cast<std::size_t>(t) * kFullKv + g) * kFullDim;
      double s = 0.0;
      for (std::uint32_t i = 0; i < kFullDim; ++i) {
        s += static_cast<double>(qh[i]) * static_cast<double>(k[i]);
      }
      sc[t] = s;
      mx = std::max(mx, s);
    }
    double sum = 0.0;
    for (auto& x : sc) {
      x = std::exp(x - mx);
      sum += x;
    }
    for (std::uint32_t i = 0; i < kFullDim; ++i) {
      double a = 0.0;
      for (std::uint32_t t = 0; t < n_keys; ++t) {
        a += sc[t] / sum *
             static_cast<double>(Fp16ToFloat(
                 plane[(static_cast<std::size_t>(t) * kFullKv + g) * kFullDim +
                       i]));
      }
      out[static_cast<std::size_t>(h) * kFullDim + i] = static_cast<float>(a);
    }
  }
}

void TestFullPrefill(std::uint32_t pos0, std::uint32_t n_rows,
                     std::uint64_t seed) {
  const std::vector<float> factors = ModelFactors();
  const std::uint32_t n_keys = pos0 + n_rows;
  const std::vector<float> q = Normals(
      seed, static_cast<std::size_t>(n_rows) * kQHeads * kFullDim, 1.0F);
  const std::vector<float> kn = Normals(seed + 1, kFullDim, 0.0125F, 0.125F);
  std::vector<std::uint16_t> plane = RandomPlane(seed + 2, n_keys);
  // Rows past the chunk's last position hold NaN: the causal rule must
  // keep them out.
  constexpr std::uint32_t kTail = 64;
  plane.resize(plane.size() + kTail * kFullKv * kFullDim, kHalfNan);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> dout(q.size());
  if (!dq.Upload(q) || !dkn.Upload(kn) || !dfac.Upload(factors) ||
      !dplane.Upload(plane)) {
    Check(false, "full prefill buffers");
    return;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = n_keys + kTail;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  const std::uint32_t rot = RotatingPairCount(factors);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnFullPrefillScratchBytes(n_keys, kFullKv, rot);
  DeviceBuffer<std::uint16_t> dscratch(scratch_bytes / sizeof(std::uint16_t));
  const gpu::Gemma4Status st = gpu::Gemma4AttnFullPrefill(
      dq.get(), view, dkn.get(), rope, pos0, n_rows, kQHeads, dout.get(),
      dscratch.get(), scratch_bytes, rot, nullptr, g_lean);
  std::vector<float> got;
  if (!HipOk(hipDeviceSynchronize(), "full prefill") || !dout.Download(got)) {
    Check(false, "full prefill run");
    return;
  }
  const std::vector<float> keys =
      CpuFullKeys(plane, kn, factors.data(), n_keys);
  const std::size_t row = static_cast<std::size_t>(kQHeads) * kFullDim;
  const std::vector<std::uint32_t> rows = SampleRows(n_rows);
  std::vector<float> g(rows.size() * row);
  std::vector<float> w(rows.size() * row);
  ForRows(rows.size(), [&](std::size_t at) {
    const std::size_t r = rows[at];
    CpuFullRow(q.data() + r * row, keys, plane,
               pos0 + static_cast<std::uint32_t>(r) + 1, w.data() + at * row);
    std::copy_n(got.begin() + r * row, row, g.begin() + at * row);
  });
  const double err = WorstRowError(g, w, kFullDim);
  char name[180];
  std::snprintf(name, sizeof(name),
                "%sfull_prefill pos0=%u rows=%u (%zu rows checked): status %d, "
                "worst row error %.3e",
                g_lean ? "lean " : "", pos0, n_rows, rows.size(),
                static_cast<int>(st), err);
  const bool ok = st == gpu::Gemma4Status::kOk &&
                  err <= (g_lean ? kLeanRowTolerance : kRowTolerance);
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

/// The pass over pre-formed keys and the one that forms them on read must give
/// the same bits. `kv` KV heads: 2 as in the 26B, 4 as in the 31B.
void TestFullPrefillScratchMatch(std::uint32_t pos0, std::uint32_t n_rows,
                                 std::uint32_t kv, std::uint64_t seed) {
  // A lean pass takes one half per key only from the scratch.
  if (g_lean)
    return;
  const std::uint32_t q_heads = kv * 8;
  const std::vector<float> factors = ModelFactors();
  const std::uint32_t n_keys = pos0 + n_rows;
  const std::vector<float> q = Normals(
      seed, static_cast<std::size_t>(n_rows) * q_heads * kFullDim, 1.0F);
  const std::vector<float> kn = Normals(seed + 1, kFullDim, 0.0125F, 0.125F);
  const std::vector<std::uint16_t> plane =
      RandomPlane(seed + 2, n_keys * kv / kFullKv);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> dfast(q.size());
  DeviceBuffer<float> dref(q.size());
  const std::uint32_t rot = RotatingPairCount(factors);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnFullPrefillScratchBytes(n_keys, kv, rot);
  DeviceBuffer<std::uint16_t> dscratch(scratch_bytes / sizeof(std::uint16_t));
  if (!dq.Upload(q) || !dkn.Upload(kn) || !dfac.Upload(factors) ||
      !dplane.Upload(plane)) {
    Check(false, "full prefill scratch match buffers");
    return;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = n_keys;
  view.kv_heads = kv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  const gpu::Gemma4Status fast = gpu::Gemma4AttnFullPrefill(
      dq.get(), view, dkn.get(), rope, pos0, n_rows, q_heads, dfast.get(),
      dscratch.get(), scratch_bytes, rot, nullptr, g_lean);
  const gpu::Gemma4Status ref = gpu::Gemma4AttnFullPrefill(
      dq.get(), view, dkn.get(), rope, pos0, n_rows, q_heads, dref.get(),
      nullptr, 0, 0, nullptr, g_lean);
  std::vector<float> a;
  std::vector<float> b;
  if (!HipOk(hipDeviceSynchronize(), "full prefill scratch match") ||
      !dfast.Download(a) || !dref.Download(b)) {
    Check(false, "full prefill scratch match run");
    return;
  }
  std::size_t differ = 0;
  std::size_t idle = 0;  // zeros or not finite: such rows would prove nothing
  for (std::size_t i = 0; i < a.size(); ++i) {
    differ += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1 : 0;
    idle += a[i] == 0.0F || !std::isfinite(a[i]) ? 1 : 0;
  }
  char name[200];
  std::snprintf(name, sizeof(name),
                "full_prefill scratch match pos0=%u rows=%u kv=%u: status "
                "%d/%d, %zu of %zu differ, %zu zero or not finite",
                pos0, n_rows, kv, static_cast<int>(fast), static_cast<int>(ref),
                differ, a.size(), idle);
  const bool ok = fast == gpu::Gemma4Status::kOk &&
                  ref == gpu::Gemma4Status::kOk && differ == 0 &&
                  idle < a.size() / 1000 + 1;
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

/// The first position whose keys and values a sliding prompt pass from `pos0`
/// uses: the exact form works on blocks of 16 rows and reads from the window
/// start of a block's first row, whether the pass starts there or not; the
/// lean one uses nothing that its rows do not see. The engine keeps those rows;
/// everything below may hold anything.
std::uint32_t FirstLoaded(std::uint32_t pos0) {
  const std::uint32_t block = g_lean ? pos0 : pos0 / 16 * 16;
  return block + 1 > kWindow ? block + 1 - kWindow : 0;
}

void TestSlidingPrefill(std::uint32_t pos0, std::uint32_t n_rows,
                        std::uint64_t seed) {
  const std::uint32_t first = FirstLoaded(pos0);
  const std::uint32_t last = pos0 + n_rows - 1;
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  std::vector<std::uint16_t> ring_k(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> ring_v(kRingRows * row_elems, kHalfNan);
  std::vector<std::vector<std::uint16_t>> keys(last - first + 1);
  std::vector<std::vector<std::uint16_t>> vals(last - first + 1);
  for (std::uint32_t p = first; p <= last; ++p) {
    SlidingRow(p, keys[p - first], vals[p - first]);
    const std::size_t row = p % kRingRows;
    std::copy(keys[p - first].begin(), keys[p - first].end(),
              ring_k.begin() + row * row_elems);
    std::copy(vals[p - first].begin(), vals[p - first].end(),
              ring_v.begin() + row * row_elems);
  }
  const std::size_t qrow = static_cast<std::size_t>(kQHeads) * kSlidingDim;
  const std::vector<float> q = Normals(seed, n_rows * qrow, 1.0F);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<std::uint16_t> dk(ring_k.size());
  DeviceBuffer<std::uint16_t> dv(ring_v.size());
  DeviceBuffer<float> dout(q.size());
  if (!dq.Upload(q) || !dk.Upload(ring_k) || !dv.Upload(ring_v)) {
    Check(false, "sliding prefill buffers");
    return;
  }
  gpu::Gemma4RingView ring;
  ring.k = dk.get();
  ring.v = dv.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  const gpu::Gemma4Status st = gpu::Gemma4AttnSlidingPrefill(
      dq.get(), ring, pos0, n_rows, kQHeads, dout.get(), nullptr, g_lean);
  std::vector<float> got;
  if (!HipOk(hipDeviceSynchronize(), "sliding prefill") ||
      !dout.Download(got)) {
    Check(false, "sliding prefill run");
    return;
  }
  const std::vector<std::uint32_t> rows = SampleRows(n_rows);
  std::vector<float> g(rows.size() * qrow);
  std::vector<float> w(rows.size() * qrow);
  ForRows(rows.size(), [&](std::size_t at) {
    const std::uint32_t r = rows[at];
    std::vector<double> sc;
    const std::uint32_t pos = pos0 + r;
    const std::uint32_t lo = pos + 1 > kWindow ? pos + 1 - kWindow : 0;
    sc.resize(pos + 1 - lo);
    std::vector<float> o(qrow);
    for (std::uint32_t h = 0; h < kQHeads; ++h) {
      const std::uint32_t kvh = h / (kQHeads / kSlidingKv);
      const float* qh = q.data() + r * qrow + h * kSlidingDim;
      double mx = -INFINITY;
      for (std::uint32_t t = lo; t <= pos; ++t) {
        const std::uint16_t* kr = keys[t - first].data() + kvh * kSlidingDim;
        double s = 0.0;
        for (std::uint32_t i = 0; i < kSlidingDim; ++i) {
          s += static_cast<double>(qh[i]) *
               static_cast<double>(Fp16ToFloat(kr[i]));
        }
        sc[t - lo] = s;
        mx = std::max(mx, s);
      }
      double sum = 0.0;
      for (auto& x : sc) {
        x = std::exp(x - mx);
        sum += x;
      }
      for (std::uint32_t i = 0; i < kSlidingDim; ++i) {
        double a = 0.0;
        for (std::uint32_t t = lo; t <= pos; ++t) {
          a += sc[t - lo] / sum *
               static_cast<double>(
                   Fp16ToFloat(vals[t - first][kvh * kSlidingDim + i]));
        }
        o[h * kSlidingDim + i] = static_cast<float>(a);
      }
    }
    std::copy(o.begin(), o.end(), w.begin() + at * qrow);
    std::copy_n(got.begin() + r * qrow, qrow, g.begin() + at * qrow);
  });
  const double err = WorstRowError(g, w, kSlidingDim);
  if (!std::isfinite(err)) {
    const auto bad = [](const std::vector<float>& x) {
      return std::find_if(x.begin(), x.end(),
                          [](float f) { return !std::isfinite(f); }) -
             x.begin();
    };
    std::printf("  first value that is not finite: got %td, want %td of %zu\n",
                bad(g), bad(w), g.size());
  }
  char name[180];
  std::snprintf(name, sizeof(name),
                "%ssliding_prefill pos0=%u rows=%u (%zu rows checked): status "
                "%d, worst row error %.3e",
                g_lean ? "lean " : "", pos0, n_rows, rows.size(),
                static_cast<int>(st), err);
  const bool ok = st == gpu::Gemma4Status::kOk &&
                  err <= (g_lean ? kLeanRowTolerance : kRowTolerance);
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

/// The same tail rows computed in one chunk and in two chunks split at
/// `cut`: the bytes must match. The two-chunk path runs the head chunk then
/// the tail chunk at the shifted start.
void TestSlidingPrefillSplit(std::uint32_t pos0, std::uint32_t cut,
                             std::uint32_t n_rows, std::uint64_t seed) {
  const std::uint32_t last = pos0 + n_rows - 1;
  const std::uint32_t first = FirstLoaded(pos0);
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  std::vector<std::uint16_t> ring_k(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> ring_v(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> rk;
  std::vector<std::uint16_t> rv;
  for (std::uint32_t p = first; p <= last; ++p) {
    SlidingRow(p, rk, rv);
    const std::size_t row = p % kRingRows;
    std::copy(rk.begin(), rk.end(), ring_k.begin() + row * row_elems);
    std::copy(rv.begin(), rv.end(), ring_v.begin() + row * row_elems);
  }
  const std::size_t qrow = static_cast<std::size_t>(kQHeads) * kSlidingDim;
  const std::vector<float> q = Normals(seed, n_rows * qrow, 1.0F);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<std::uint16_t> dk(ring_k.size());
  DeviceBuffer<std::uint16_t> dv(ring_v.size());
  DeviceBuffer<float> done(n_rows * qrow);
  DeviceBuffer<float> dhead(static_cast<std::size_t>(cut) * qrow);
  DeviceBuffer<float> dtail(static_cast<std::size_t>(n_rows - cut) * qrow);
  if (!dq.Upload(q) || !dk.Upload(ring_k) || !dv.Upload(ring_v)) {
    Check(false, "sliding split buffers");
    return;
  }
  gpu::Gemma4RingView ring;
  ring.k = dk.get();
  ring.v = dv.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  const gpu::Gemma4Status s1 = gpu::Gemma4AttnSlidingPrefill(
      dq.get(), ring, pos0, n_rows, kQHeads, done.get(), nullptr, g_lean);
  const gpu::Gemma4Status s2 = gpu::Gemma4AttnSlidingPrefill(
      dq.get(), ring, pos0, cut, kQHeads, dhead.get(), nullptr, g_lean);
  const gpu::Gemma4Status s3 = gpu::Gemma4AttnSlidingPrefill(
      dq.get() + static_cast<std::size_t>(cut) * qrow, ring, pos0 + cut,
      n_rows - cut, kQHeads, dtail.get(), nullptr, g_lean);
  std::vector<float> one;
  std::vector<float> two;
  if (!HipOk(hipDeviceSynchronize(), "sliding split") || !done.Download(one) ||
      !dtail.Download(two)) {
    Check(false, "sliding split run");
    return;
  }
  const bool same =
      s1 == gpu::Gemma4Status::kOk && s2 == gpu::Gemma4Status::kOk &&
      s3 == gpu::Gemma4Status::kOk &&
      std::memcmp(one.data() + static_cast<std::size_t>(cut) * qrow, two.data(),
                  two.size() * sizeof(float)) == 0;
  double max_diff = 0.0;
  if (!same && s1 == gpu::Gemma4Status::kOk && s3 == gpu::Gemma4Status::kOk) {
    const float* a = one.data() + static_cast<std::size_t>(cut) * qrow;
    for (std::size_t i = 0; i < two.size(); ++i) {
      max_diff =
          std::max(max_diff, OrInf(std::fabs(static_cast<double>(a[i]) -
                                             static_cast<double>(two[i]))));
    }
  }
  char name[200];
  std::snprintf(
      name, sizeof(name),
      "sliding_prefill_split pos0=%u cut=%u rows=%u: status %d/%d/%d, "
      "tail bits %s, max diff %.3e",
      pos0, cut, n_rows, static_cast<int>(s1), static_cast<int>(s2),
      static_cast<int>(s3), same ? "equal" : "DIFFER", max_diff);
  std::printf("%s %s\n", same ? "PASS" : "FAIL", name);
  Check(same, name);
}

/// Rows [pos0, pos0 + n_a) computed by a launch of n_a rows and by a launch of
/// n_b > n_a rows from the same start: the shared rows must match byte for
/// byte (a launch that ends inside a query block must not change its rows).
void TestSlidingPrefillEndShape(std::uint32_t pos0, std::uint32_t n_a,
                                std::uint32_t n_b, std::uint64_t seed,
                                bool neg_future = false) {
  const std::uint32_t last = pos0 + n_b - 1;
  const std::uint32_t first = FirstLoaded(pos0);
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  std::vector<std::uint16_t> ring_k(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> ring_v(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> rk;
  std::vector<std::uint16_t> rv;
  for (std::uint32_t p = first; p <= last; ++p) {
    SlidingRow(p, rk, rv);
    const std::size_t row = p % kRingRows;
    std::copy(rk.begin(), rk.end(), ring_k.begin() + row * row_elems);
    std::copy(rv.begin(), rv.end(), ring_v.begin() + row * row_elems);
  }
  if (neg_future) {
    // The first key tile's slots after n_a are masked for every compared
    // row: loaded in the n_b launch, absent or clamped in the n_a launch.
    // Make their V strictly negative so a zero-weight product would be -0.
    Rng r(seed + 7);
    const std::uint32_t block_end = pos0 / 16 * 16 + 16;
    for (std::uint32_t p = pos0 + n_a; p < block_end && p <= last; ++p) {
      const std::size_t row = (p % kRingRows) * row_elems;
      for (std::size_t i = 0; i < row_elems; ++i) {
        const float v = -(0.5F + 9999.0F * static_cast<float>(r.Uniform()));
        ring_v[row + i] = FloatToFp16(v);
      }
    }
  }
  const std::size_t qrow = static_cast<std::size_t>(kQHeads) * kSlidingDim;
  const std::vector<float> q = Normals(seed, n_b * qrow, 1.0F);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<std::uint16_t> dk(ring_k.size());
  DeviceBuffer<std::uint16_t> dv(ring_v.size());
  DeviceBuffer<float> da(static_cast<std::size_t>(n_a) * qrow);
  DeviceBuffer<float> db(static_cast<std::size_t>(n_b) * qrow);
  if (!dq.Upload(q) || !dk.Upload(ring_k) || !dv.Upload(ring_v)) {
    Check(false, "sliding end-shape buffers");
    return;
  }
  gpu::Gemma4RingView ring;
  ring.k = dk.get();
  ring.v = dv.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  const gpu::Gemma4Status sa = gpu::Gemma4AttnSlidingPrefill(
      dq.get(), ring, pos0, n_a, kQHeads, da.get(), nullptr, g_lean);
  const gpu::Gemma4Status sb = gpu::Gemma4AttnSlidingPrefill(
      dq.get(), ring, pos0, n_b, kQHeads, db.get(), nullptr, g_lean);
  std::vector<float> a;
  std::vector<float> b;
  if (!HipOk(hipDeviceSynchronize(), "sliding end-shape") || !da.Download(a) ||
      !db.Download(b)) {
    Check(false, "sliding end-shape run");
    return;
  }
  std::size_t first_diff = a.size();
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      first_diff = i;
      break;
    }
  }
  const bool same = sa == gpu::Gemma4Status::kOk &&
                    sb == gpu::Gemma4Status::kOk && first_diff == a.size();
  char name[200];
  const char* label =
      neg_future ? "sliding_prefill_own_tile_neg" : "sliding_prefill_end_shape";
  if (first_diff < a.size()) {
    std::snprintf(name, sizeof(name),
                  "%s pos0=%u rows=%u/%u: first "
                  "difference row %zu head %zu dim %zu (%.9g vs %.9g)",
                  label, pos0, n_a, n_b, first_diff / qrow,
                  (first_diff % qrow) / kSlidingDim, first_diff % kSlidingDim,
                  static_cast<double>(a[first_diff]),
                  static_cast<double>(b[first_diff]));
  } else {
    std::snprintf(name, sizeof(name),
                  "%s pos0=%u rows=%u/%u: status "
                  "%d/%d, shared rows %s",
                  label, pos0, n_a, n_b, static_cast<int>(sa),
                  static_cast<int>(sb), same ? "equal" : "DIFFER");
  }
  std::printf("%s %s\n", same ? "PASS" : "FAIL", name);
  Check(same, name);
}

/// The same sliding launch run twice: once with the ring row of the first
/// tile's first below-window key holding that position's real row, once
/// holding negative garbage. That key is below every live row's window
/// start, so the output rows must be byte-identical: the value tile must
/// load +0.0 there by position (a negative value half would turn the +0
/// weight product into -0 and the matrix-unit sum would drift), and the
/// row must be read nowhere else. `pos0` must be a multiple of 16 so the
/// poisoned ring row aliases no live key of the launch.
void TestSlidingPrefillBelowWindow(std::uint32_t pos0, std::uint32_t n_rows,
                                   std::uint64_t seed) {
  const std::uint32_t block_start = pos0 / 16 * 16;
  const std::uint32_t ws_first =
      block_start + 1 > kWindow ? block_start + 1 - kWindow : 0;
  const std::uint32_t last = pos0 + n_rows - 1;
  const std::uint32_t first = pos0 + 1 > kWindow ? pos0 + 1 - kWindow : 0;
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  std::vector<std::uint16_t> ring_k(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> ring_v(kRingRows * row_elems, kHalfNan);
  std::vector<std::uint16_t> rk;
  std::vector<std::uint16_t> rv;
  for (std::uint32_t p = first; p <= last; ++p) {
    SlidingRow(p, rk, rv);
    const std::size_t row = p % kRingRows;
    std::copy(rk.begin(), rk.end(), ring_k.begin() + row * row_elems);
    std::copy(rv.begin(), rv.end(), ring_v.begin() + row * row_elems);
  }
  std::vector<std::uint16_t> bad_k = ring_k;
  std::vector<std::uint16_t> bad_v = ring_v;
  if (ws_first > 0) {
    // The poisoned row: the first block's first tile, key 0. Run A keeps
    // the position's real row there; run B overwrites it with values that
    // are finite and strictly negative, mixed magnitude, every half: each
    // zero-weight product becomes -0, the pattern the H39/H39b probe
    // showed moves a matrix-unit sum.
    const std::uint32_t poison = block_start - kWindow;
    const std::size_t base = (poison % kRingRows) * row_elems;
    SlidingRow(poison, rk, rv);
    std::copy(rk.begin(), rk.end(), ring_k.begin() + base);
    std::copy(rv.begin(), rv.end(), ring_v.begin() + base);
    Rng r(seed);
    for (std::size_t i = 0; i < row_elems; ++i) {
      const float k = -(0.5F + 9999.0F * static_cast<float>(r.Uniform()));
      const float v = -(0.5F + 9999.0F * static_cast<float>(r.Uniform()));
      bad_k[base + i] = FloatToFp16(k);
      bad_v[base + i] = FloatToFp16(v);
    }
  }
  const std::size_t qrow = static_cast<std::size_t>(kQHeads) * kSlidingDim;
  const std::vector<float> q = Normals(seed + 1, n_rows * qrow, 1.0F);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<std::uint16_t> dk(ring_k.size());
  DeviceBuffer<std::uint16_t> dv(ring_v.size());
  DeviceBuffer<float> da(static_cast<std::size_t>(n_rows) * qrow);
  DeviceBuffer<float> db(static_cast<std::size_t>(n_rows) * qrow);
  gpu::Gemma4RingView ring;
  ring.k = dk.get();
  ring.v = dv.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  bool up = dq.Upload(q) && dk.Upload(ring_k) && dv.Upload(ring_v);
  const gpu::Gemma4Status sa =
      up ? gpu::Gemma4AttnSlidingPrefill(dq.get(), ring, pos0, n_rows, kQHeads,
                                         da.get(), nullptr, g_lean)
         : gpu::Gemma4Status::kBadArgument;
  up = up && dk.Upload(bad_k) && dv.Upload(bad_v);
  const gpu::Gemma4Status sb =
      up ? gpu::Gemma4AttnSlidingPrefill(dq.get(), ring, pos0, n_rows, kQHeads,
                                         db.get(), nullptr, g_lean)
         : gpu::Gemma4Status::kBadArgument;
  std::vector<float> a;
  std::vector<float> b;
  if (!up || !HipOk(hipDeviceSynchronize(), "sliding below-window") ||
      !da.Download(a) || !db.Download(b)) {
    Check(false, "sliding below-window run");
    return;
  }
  std::size_t first_diff = a.size();
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      first_diff = i;
      break;
    }
  }
  const bool same = sa == gpu::Gemma4Status::kOk &&
                    sb == gpu::Gemma4Status::kOk && first_diff == a.size();
  char name[200];
  if (first_diff < a.size()) {
    std::snprintf(name, sizeof(name),
                  "sliding_prefill_below_window pos0=%u rows=%u ws=%u: first "
                  "difference row %zu head %zu dim %zu (%.9g vs %.9g)",
                  pos0, n_rows, ws_first, first_diff / qrow,
                  (first_diff % qrow) / kSlidingDim, first_diff % kSlidingDim,
                  static_cast<double>(a[first_diff]),
                  static_cast<double>(b[first_diff]));
  } else {
    std::snprintf(name, sizeof(name),
                  "sliding_prefill_below_window pos0=%u rows=%u ws=%u: "
                  "status %d/%d, rows %s",
                  pos0, n_rows, ws_first, static_cast<int>(sa),
                  static_cast<int>(sb), same ? "equal" : "DIFFER");
  }
  std::printf("%s %s\n", same ? "PASS" : "FAIL", name);
  Check(same, name);
}

/// The full prompt path's rows [pos0, pos0 + n_a) from a launch of n_a rows
/// and from a launch of n_b > n_a rows: byte-identical.
void TestFullPrefillEndShape(std::uint32_t pos0, std::uint32_t n_a,
                             std::uint32_t n_b, std::uint64_t seed,
                             bool neg_future = false) {
  const std::vector<float> factors = ModelFactors();
  const std::uint32_t n_keys = pos0 + n_b;
  const std::vector<float> q =
      Normals(seed, static_cast<std::size_t>(n_b) * kQHeads * kFullDim, 1.0F);
  const std::vector<float> kn = Normals(seed + 1, kFullDim, 0.0125F, 0.125F);
  std::vector<std::uint16_t> plane = RandomPlane(seed + 2, n_keys);
  if (neg_future) {
    // The first key tile's slots after n_a are masked for every compared
    // row: loaded in the n_b launch, absent or clamped in the n_a launch.
    // Make their V strictly negative so a zero-weight product would be -0.
    Rng r(seed + 7);
    const std::uint32_t block_end = pos0 / 16 * 16 + 16;
    const std::size_t row_elems = static_cast<std::size_t>(kFullKv) * kFullDim;
    for (std::uint32_t p = pos0 + n_a; p < block_end && p < n_keys; ++p) {
      for (std::size_t i = 0; i < row_elems; ++i) {
        const float v = -(0.5F + 9999.0F * static_cast<float>(r.Uniform()));
        plane[static_cast<std::size_t>(p) * row_elems + i] = FloatToFp16(v);
      }
    }
  }
  constexpr std::uint32_t kTail = 64;
  plane.resize(plane.size() + kTail * kFullKv * kFullDim, kHalfNan);
  const std::size_t qrow = static_cast<std::size_t>(kQHeads) * kFullDim;
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> da(static_cast<std::size_t>(n_a) * qrow);
  DeviceBuffer<float> db(q.size());
  if (!dq.Upload(q) || !dkn.Upload(kn) || !dfac.Upload(factors) ||
      !dplane.Upload(plane)) {
    Check(false, "full end-shape buffers");
    return;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = n_keys + kTail;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  const std::uint32_t rot = RotatingPairCount(factors);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnFullPrefillScratchBytes(n_keys, kFullKv, rot);
  DeviceBuffer<std::uint16_t> dscratch(scratch_bytes / sizeof(std::uint16_t));
  const gpu::Gemma4Status sa = gpu::Gemma4AttnFullPrefill(
      dq.get(), view, dkn.get(), rope, pos0, n_a, kQHeads, da.get(),
      dscratch.get(), scratch_bytes, rot, nullptr, g_lean);
  const gpu::Gemma4Status sb = gpu::Gemma4AttnFullPrefill(
      dq.get(), view, dkn.get(), rope, pos0, n_b, kQHeads, db.get(),
      dscratch.get(), scratch_bytes, rot, nullptr, g_lean);
  std::vector<float> a;
  std::vector<float> b;
  if (!HipOk(hipDeviceSynchronize(), "full end-shape") || !da.Download(a) ||
      !db.Download(b)) {
    Check(false, "full end-shape run");
    return;
  }
  std::size_t first_diff = a.size();
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      first_diff = i;
      break;
    }
  }
  const bool same = sa == gpu::Gemma4Status::kOk &&
                    sb == gpu::Gemma4Status::kOk && first_diff == a.size();
  const char* label =
      neg_future ? "full_prefill_own_tile_neg" : "full_prefill_end_shape";
  char name[200];
  if (first_diff < a.size()) {
    std::snprintf(name, sizeof(name),
                  "%s pos0=%u rows=%u/%u: first "
                  "difference row %zu head %zu dim %zu (%.9g vs %.9g)",
                  label, pos0, n_a, n_b, first_diff / qrow,
                  (first_diff % qrow) / kFullDim, first_diff % kFullDim,
                  static_cast<double>(a[first_diff]),
                  static_cast<double>(b[first_diff]));
  } else {
    std::snprintf(name, sizeof(name),
                  "%s pos0=%u rows=%u/%u: status %d/%d, "
                  "shared rows %s",
                  label, pos0, n_a, n_b, static_cast<int>(sa),
                  static_cast<int>(sb), same ? "equal" : "DIFFER");
  }
  std::printf("%s %s\n", same ? "PASS" : "FAIL", name);
  Check(same, name);
}

/// The same tail rows of the full prompt path computed in one chunk and in
/// two chunks split at `cut`: the bytes must match.
void TestFullPrefillSplit(std::uint32_t pos0, std::uint32_t cut,
                          std::uint32_t n_rows, std::uint64_t seed) {
  const std::vector<float> factors = ModelFactors();
  const std::uint32_t n_keys = pos0 + n_rows;
  const std::vector<float> q = Normals(
      seed, static_cast<std::size_t>(n_rows) * kQHeads * kFullDim, 1.0F);
  const std::vector<float> kn = Normals(seed + 1, kFullDim, 0.0125F, 0.125F);
  std::vector<std::uint16_t> plane = RandomPlane(seed + 2, n_keys);
  constexpr std::uint32_t kTail = 64;
  plane.resize(plane.size() + kTail * kFullKv * kFullDim, kHalfNan);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> done(q.size());
  DeviceBuffer<float> dhead(static_cast<std::size_t>(cut) * kQHeads * kFullDim);
  DeviceBuffer<float> dtail(static_cast<std::size_t>(n_rows - cut) * kQHeads *
                            kFullDim);
  if (!dq.Upload(q) || !dkn.Upload(kn) || !dfac.Upload(factors) ||
      !dplane.Upload(plane)) {
    Check(false, "full split buffers");
    return;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = n_keys + kTail;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  const std::uint32_t rot = RotatingPairCount(factors);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnFullPrefillScratchBytes(n_keys, kFullKv, rot);
  DeviceBuffer<std::uint16_t> dscratch(scratch_bytes / sizeof(std::uint16_t));
  const std::size_t qrow = static_cast<std::size_t>(kQHeads) * kFullDim;
  const gpu::Gemma4Status s1 = gpu::Gemma4AttnFullPrefill(
      dq.get(), view, dkn.get(), rope, pos0, n_rows, kQHeads, done.get(),
      dscratch.get(), scratch_bytes, rot, nullptr, g_lean);
  const gpu::Gemma4Status s2 = gpu::Gemma4AttnFullPrefill(
      dq.get(), view, dkn.get(), rope, pos0, cut, kQHeads, dhead.get(),
      dscratch.get(), scratch_bytes, rot, nullptr, g_lean);
  const gpu::Gemma4Status s3 = gpu::Gemma4AttnFullPrefill(
      dq.get() + static_cast<std::size_t>(cut) * qrow, view, dkn.get(), rope,
      pos0 + cut, n_rows - cut, kQHeads, dtail.get(), dscratch.get(),
      scratch_bytes, rot, nullptr, g_lean);
  std::vector<float> one;
  std::vector<float> two;
  if (!HipOk(hipDeviceSynchronize(), "full split") || !done.Download(one) ||
      !dtail.Download(two)) {
    Check(false, "full split run");
    return;
  }
  const bool same =
      s1 == gpu::Gemma4Status::kOk && s2 == gpu::Gemma4Status::kOk &&
      s3 == gpu::Gemma4Status::kOk &&
      std::memcmp(one.data() + static_cast<std::size_t>(cut) * qrow, two.data(),
                  two.size() * sizeof(float)) == 0;
  double max_diff = 0.0;
  if (!same && s1 == gpu::Gemma4Status::kOk && s3 == gpu::Gemma4Status::kOk) {
    const float* a = one.data() + static_cast<std::size_t>(cut) * qrow;
    for (std::size_t i = 0; i < two.size(); ++i) {
      max_diff =
          std::max(max_diff, OrInf(std::fabs(static_cast<double>(a[i]) -
                                             static_cast<double>(two[i]))));
    }
  }
  char name[200];
  std::snprintf(name, sizeof(name),
                "full_prefill_split pos0=%u cut=%u rows=%u: status %d/%d/%d, "
                "tail bits %s, max diff %.3e",
                pos0, cut, n_rows, static_cast<int>(s1), static_cast<int>(s2),
                static_cast<int>(s3), same ? "equal" : "DIFFER", max_diff);
  std::printf("%s %s\n", same ? "PASS" : "FAIL", name);
  Check(same, name);
}

// ----------------------------- norm + rope + write -------------------------

/// Sliding: n rows from pos0; the ring rows written must be the F16 of the
/// kernel's own f32 output, every other row untouched.
void TestNormRopeSliding(std::uint32_t pos0, std::uint32_t n_rows,
                         std::uint64_t seed) {
  const std::size_t qn =
      static_cast<std::size_t>(n_rows) * kQHeads * kSlidingDim;
  const std::size_t kvn =
      static_cast<std::size_t>(n_rows) * kSlidingKv * kSlidingDim;
  std::vector<float> q = Normals(seed, qn, 3.0F, 0.5F);
  std::vector<float> k = Normals(seed + 1, kvn, 2.0F);
  std::vector<float> v = Normals(seed + 2, kvn, 0.7F);
  const std::vector<float> qw = Normals(seed + 3, kSlidingDim, 0.05F, 1.0F);
  const std::vector<float> kw = Normals(seed + 4, kSlidingDim, 0.01F, 0.122F);
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  const std::uint16_t sentinel = 0x3C00;  // 1.0
  std::vector<std::uint16_t> ring(kRingRows * row_elems, sentinel);

  DeviceBuffer<float> dq(qn);
  DeviceBuffer<float> dk(kvn);
  DeviceBuffer<float> dv(kvn);
  DeviceBuffer<float> dqw(kSlidingDim);
  DeviceBuffer<float> dkw(kSlidingDim);
  DeviceBuffer<std::uint16_t> drk(ring.size());
  DeviceBuffer<std::uint16_t> drv(ring.size());
  if (!dq.Upload(q) || !dk.Upload(k) || !dv.Upload(v) || !dqw.Upload(qw) ||
      !dkw.Upload(kw) || !drk.Upload(ring) || !drv.Upload(ring)) {
    Check(false, "norm rope sliding buffers");
    return;
  }
  gpu::Gemma4RingView view;
  view.k = drk.get();
  view.v = drv.get();
  view.rows = kRingRows;
  view.kv_heads = kSlidingKv;
  view.head_dim = kSlidingDim;
  view.window = kWindow;
  gpu::Gemma4RopeParams rope;
  rope.base = kSlidingBase;
  rope.factors = nullptr;
  rope.head_dim = kSlidingDim;
  const gpu::Gemma4Status st = gpu::Gemma4QkNormRopeWriteSliding(
      dq.get(), dk.get(), dv.get(), dqw.get(), dkw.get(), kEps, rope, pos0,
      n_rows, kQHeads, view, nullptr);
  std::vector<float> gq;
  std::vector<float> gk;
  std::vector<float> gv;
  std::vector<std::uint16_t> grk;
  std::vector<std::uint16_t> grv;
  if (!HipOk(hipDeviceSynchronize(), "norm rope sliding") || !dq.Download(gq) ||
      !dk.Download(gk) || !dv.Download(gv) || !drk.Download(grk) ||
      !drv.Download(grv)) {
    Check(false, "norm rope sliding run");
    return;
  }
  for (std::uint32_t r = 0; r < n_rows; ++r) {
    for (std::uint32_t h = 0; h < kQHeads; ++h) {
      float* x =
          q.data() + (static_cast<std::size_t>(r) * kQHeads + h) * kSlidingDim;
      CpuRmsNorm(x, qw.data(), kSlidingDim, kEps);
      CpuRope(x, kSlidingDim, pos0 + r, kSlidingBase, nullptr);
    }
    for (std::uint32_t h = 0; h < kSlidingKv; ++h) {
      const std::size_t o =
          (static_cast<std::size_t>(r) * kSlidingKv + h) * kSlidingDim;
      CpuRmsNorm(k.data() + o, kw.data(), kSlidingDim, kEps);
      CpuRope(k.data() + o, kSlidingDim, pos0 + r, kSlidingBase, nullptr);
      CpuRmsNorm(v.data() + o, nullptr, kSlidingDim, kEps);
    }
  }
  const double eq = WorstRowError(gq, q, kSlidingDim);
  const double ek = WorstRowError(gk, k, kSlidingDim);
  const double ev = WorstRowError(gv, v, kSlidingDim);
  std::size_t bad_rows = 0;
  for (std::uint32_t row = 0; row < kRingRows; ++row) {
    // Which chunk row (if any) owns this ring row.
    std::int64_t owner = -1;
    for (std::uint32_t r = 0; r < n_rows; ++r) {
      if ((pos0 + r) % kRingRows == row) {
        owner = r;
      }
    }
    for (std::size_t i = 0; i < row_elems; ++i) {
      const std::uint16_t want_k =
          owner < 0 ? sentinel
                    : FloatToFp16(
                          gk[static_cast<std::size_t>(owner) * row_elems + i]);
      const std::uint16_t want_v =
          owner < 0 ? sentinel
                    : FloatToFp16(
                          gv[static_cast<std::size_t>(owner) * row_elems + i]);
      if (grk[row * row_elems + i] != want_k ||
          grv[row * row_elems + i] != want_v) {
        ++bad_rows;
        break;
      }
    }
  }
  char name[200];
  std::snprintf(name, sizeof(name),
                "norm_rope_sliding pos0=%u rows=%u: status %d, q %.3e k %.3e "
                "v %.3e, ring rows wrong %zu",
                pos0, n_rows, static_cast<int>(st), eq, ek, ev, bad_rows);
  const bool ok = st == gpu::Gemma4Status::kOk && eq <= kRowTolerance &&
                  ek <= kRowTolerance && ev <= kRowTolerance && bad_rows == 0;
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

/// Full: q with the model's factors; p -> V-hat written to plane rows.
/// `factor_value` replaces the 192 large factors (1e30 in the model).
void TestNormRopeFull(std::uint32_t pos0, std::uint32_t n_rows,
                      bool all_identity, std::uint64_t seed) {
  const std::size_t qn = static_cast<std::size_t>(n_rows) * kQHeads * kFullDim;
  const std::size_t pn = static_cast<std::size_t>(n_rows) * kFullKv * kFullDim;
  std::vector<float> factors = ModelFactors();
  if (all_identity) {
    std::fill(factors.begin(), factors.end(), 1e30F);
  }
  std::vector<float> q = Normals(seed, qn, 2.0F, -0.3F);
  std::vector<float> p = Normals(seed + 1, pn, 5.0F);
  const std::vector<float> qw = Normals(seed + 3, kFullDim, 0.05F, 1.0F);
  const std::uint32_t capacity = pos0 + n_rows + 3;
  const std::uint16_t sentinel = 0x3C00;
  std::vector<std::uint16_t> plane(
      static_cast<std::size_t>(capacity) * kFullKv * kFullDim, sentinel);

  DeviceBuffer<float> dq(qn);
  DeviceBuffer<float> dp(pn);
  DeviceBuffer<float> dqw(kFullDim);
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  if (!dq.Upload(q) || !dp.Upload(p) || !dqw.Upload(qw) ||
      !dfac.Upload(factors) || !dplane.Upload(plane)) {
    Check(false, "norm rope full buffers");
    return;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = capacity;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  const gpu::Gemma4Status st =
      gpu::Gemma4QkNormRopeWriteFull(dq.get(), dp.get(), dqw.get(), kEps, rope,
                                     pos0, n_rows, kQHeads, view, nullptr);
  std::vector<float> gq;
  std::vector<float> gp;
  std::vector<std::uint16_t> gplane;
  if (!HipOk(hipDeviceSynchronize(), "norm rope full") || !dq.Download(gq) ||
      !dp.Download(gp) || !dplane.Download(gplane)) {
    Check(false, "norm rope full run");
    return;
  }
  // The identity claim of the contract, on the CPU formula itself: rotating
  // the pairs with factor 1e30 changes no value.
  std::size_t identity_changes = 0;
  for (std::uint32_t r = 0; r < n_rows; ++r) {
    for (std::uint32_t h = 0; h < kQHeads; ++h) {
      float* x =
          q.data() + (static_cast<std::size_t>(r) * kQHeads + h) * kFullDim;
      CpuRmsNorm(x, qw.data(), kFullDim, kEps);
      std::vector<float> before(x, x + kFullDim);
      CpuRope(x, kFullDim, pos0 + r, kFullBase, factors.data());
      for (std::uint32_t i = 0; i < kFullDim / 2; ++i) {
        if (factors[i] > 1e20F &&
            (x[i] != before[i] ||
             x[i + kFullDim / 2] != before[i + kFullDim / 2])) {
          ++identity_changes;
        }
      }
    }
    for (std::uint32_t h = 0; h < kFullKv; ++h) {
      CpuRmsNorm(
          p.data() + (static_cast<std::size_t>(r) * kFullKv + h) * kFullDim,
          nullptr, kFullDim, kEps);
    }
  }
  const double eq = WorstRowError(gq, q, kFullDim);
  const double ep = WorstRowError(gp, p, kFullDim);
  std::size_t bad = 0;
  const std::size_t row_elems = kFullKv * kFullDim;
  for (std::uint32_t row = 0; row < capacity; ++row) {
    const bool written = row >= pos0 && row < pos0 + n_rows;
    for (std::size_t i = 0; i < row_elems; ++i) {
      const std::uint16_t want =
          written
              ? FloatToFp16(
                    gp[static_cast<std::size_t>(row - pos0) * row_elems + i])
              : sentinel;
      if (gplane[static_cast<std::size_t>(row) * row_elems + i] != want) {
        ++bad;
        break;
      }
    }
  }
  char name[220];
  std::snprintf(name, sizeof(name),
                "norm_rope_full pos0=%u rows=%u factors=%s: status %d, q "
                "%.3e vhat %.3e, plane rows wrong %zu, identity changes %zu",
                pos0, n_rows, all_identity ? "all-1e30" : "model",
                static_cast<int>(st), eq, ep, bad, identity_changes);
  const bool ok = st == gpu::Gemma4Status::kOk && eq <= kRowTolerance &&
                  ep <= kRowTolerance && bad == 0 && identity_changes == 0;
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  Check(ok, name);
}

// ----------------------------- argument checks -----------------------------

void TestArgumentChecks() {
  const int before = g_failures;
  DeviceBuffer<float> f(kQHeads * kFullDim * 4);
  DeviceBuffer<std::uint16_t> h(kRingRows * kSlidingKv * kSlidingDim);
  gpu::Gemma4RingView ring;
  ring.k = h.get();
  ring.v = h.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  gpu::Gemma4RopeParams rs;
  rs.base = kSlidingBase;
  rs.head_dim = kSlidingDim;
  // A chunk larger than rows - window would overwrite rows its own first
  // queries read.
  Check(gpu::Gemma4QkNormRopeWriteSliding(
            f.get(), f.get(), f.get(), f.get(), f.get(), kEps, rs, 0, 2049,
            kQHeads, ring, nullptr) == gpu::Gemma4Status::kBadArgument,
        "sliding write refuses n_rows + window > rows");
  Check(gpu::Gemma4QkNormRopeWriteSliding(
            nullptr, f.get(), f.get(), f.get(), f.get(), kEps, rs, 0, 1,
            kQHeads, ring, nullptr) == gpu::Gemma4Status::kBadArgument,
        "sliding write refuses a null q");
  gpu::Gemma4FullPlaneView plane;
  plane.vhat = h.get();
  plane.capacity = 100;
  plane.kv_heads = kFullKv;
  plane.head_dim = kFullDim;
  gpu::Gemma4RopeParams rf;
  rf.base = kFullBase;
  rf.head_dim = kFullDim;
  Check(gpu::Gemma4QkNormRopeWriteFull(f.get(), f.get(), f.get(), kEps, rf, 99,
                                       2, kQHeads, plane, nullptr) ==
            gpu::Gemma4Status::kBadArgument,
        "full write refuses rows past the capacity");
  Check(gpu::Gemma4AttnFullDecode(f.get(), plane, f.get(), rf, 100, kQHeads,
                                  f.get(), f.get(), 1 << 20,
                                  nullptr) == gpu::Gemma4Status::kBadArgument,
        "full decode refuses pos >= capacity");
  plane.capacity = 4096;
  Check(gpu::Gemma4AttnFullDecode(f.get(), plane, f.get(), rf, 4000, kQHeads,
                                  f.get(), f.get(), 64,
                                  nullptr) == gpu::Gemma4Status::kBadArgument,
        "full decode refuses a scratch that is too small");
  Check(gpu::Gemma4AttnSlidingDecode(f.get(), ring, 5000, 12, f.get(), f.get(),
                                     1 << 20, nullptr) ==
            gpu::Gemma4Status::kBadArgument,
        "sliding decode refuses a query head count that is not 2 per KV head");
  std::printf("%s argument checks\n", g_failures == before ? "PASS" : "FAIL");
}

// ----------------------------- bench ---------------------------------------

double TimeMs(const std::function<void()>& fn, int iters) {
  hipEvent_t a = nullptr;
  hipEvent_t b = nullptr;
  (void)hipEventCreate(&a);
  (void)hipEventCreate(&b);
  for (int i = 0; i < 5; ++i) {
    fn();
  }
  (void)hipEventRecord(a, nullptr);
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  (void)hipEventRecord(b, nullptr);
  (void)hipEventSynchronize(b);
  float ms = 0.0F;
  (void)hipEventElapsedTime(&ms, a, b);
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return static_cast<double>(ms) / iters;
}

int Bench() {
  const std::vector<float> factors = ModelFactors();
  constexpr std::uint32_t kMax = 102400;
  const std::vector<float> q = Normals(11, kQHeads * kFullDim, 1.0F);
  const std::vector<float> kn = Normals(12, kFullDim, 0.006F, 0.0625F);
  const std::vector<std::uint16_t> plane = RandomPlane(13, kMax);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> dout(kQHeads * kFullDim);
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnDecodeScratchBytes(kMax, kQHeads);
  DeviceBuffer<std::uint8_t> dscratch(scratch_bytes);
  const std::uint32_t prefill_rot = RotatingPairCount(factors);
  const std::size_t prefill_scratch_bytes =
      gpu::Gemma4AttnFullPrefillScratchBytes(kMax, kFullKv, prefill_rot);
  DeviceBuffer<std::uint16_t> dprefill(prefill_scratch_bytes /
                                       sizeof(std::uint16_t));
  if (!dq.Upload(q) || !dkn.Upload(kn) || !dfac.Upload(factors) ||
      !dplane.Upload(plane)) {
    return 1;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = kMax;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  // Factor sets: the model's (64 rotating pairs), all 1e30 (no rotation,
  // isolates the cost of the cos/sin table) and none (256 rotating pairs).
  std::vector<float> identity(factors.size(), 1e30F);
  DeviceBuffer<float> dident(identity.size());
  if (!dident.Upload(identity)) {
    return 1;
  }
  const struct {
    const char* name;
    const float* f;
    std::uint32_t rot_pairs;
  } sets[] = {{"model", dfac.get(), 0},
              {"model split", dfac.get(), prefill_rot},
              {"all-1e30", dident.get(), 0},
              {"none", nullptr, 0}};
  for (const auto& fs : sets) {
    rope.factors = fs.f;
    rope.rot_pairs = fs.rot_pairs;
    for (std::uint32_t keys :
         {260U, 516U, 1028U, 2048U, 4096U, 8192U, 32768U, 102400U}) {
      gpu::Gemma4Status st = gpu::Gemma4Status::kOk;
      const double ms = TimeMs(
          [&] {
            st = gpu::Gemma4AttnFullDecode(
                dq.get(), view, dkn.get(), rope, keys - 1, kQHeads, dout.get(),
                dscratch.get(), scratch_bytes, nullptr);
          },
          200);
      const double bytes = static_cast<double>(keys) * kFullKv * kFullDim * 2.0;
      std::printf(
          "BENCH full_decode L1 factors=%s keys=%u: %.1f us per block, "
          "plane %.2f MB, %.1f GB/s; 5 full blocks %.3f ms per token "
          "(status %d)\n",
          fs.name, keys, ms * 1000.0, bytes / 1e6, bytes / (ms * 1e6), 5.0 * ms,
          static_cast<int>(st));
    }
  }
  rope.factors = dfac.get();

  // The rows of one drafted pass in one call.
  {
    constexpr std::uint32_t kRows = 8;
    const std::vector<float> qv =
        Normals(15, static_cast<std::size_t>(kRows) * kQHeads * kFullDim, 1.0F);
    DeviceBuffer<float> dqv(qv.size());
    DeviceBuffer<float> doutv(qv.size());
    const std::size_t vbytes =
        gpu::Gemma4AttnVerifyScratchBytes(kMax, kQHeads, kRows);
    DeviceBuffer<std::uint8_t> dv(vbytes);
    if (!dqv.Upload(qv)) {
      return 1;
    }
    for (std::uint32_t rows : {4U, 8U, 104U, 108U}) {
      // 104 and 108: four and eight rows on the matrix units.
      rope.rot_pairs = rows > 100 ? prefill_rot : 0;
      const char* form = rows > 100 ? "split " : "";
      rows %= 100;
      for (std::uint32_t keys :
           {260U, 516U, 1028U, 2048U, 4096U, 8192U, 16384U, 32768U}) {
        gpu::Gemma4Status st = gpu::Gemma4Status::kOk;
        const double ms = TimeMs(
            [&] {
              st = gpu::Gemma4AttnFullVerify(
                  dqv.get(), view, dkn.get(), rope, keys - rows, rows, kQHeads,
                  doutv.get(), dv.get(), vbytes, nullptr);
            },
            200);
        std::printf(
            "BENCH full_verify %srows=%u keys=%u: %.1f us per block "
            "(status %d)\n",
            form, rows, keys, ms * 1000.0, static_cast<int>(st));
      }
    }
    rope.rot_pairs = 0;
  }

  // Prompt pass: one 2,048-row chunk at several positions.
  {
    const std::vector<float> qp =
        Normals(14, static_cast<std::size_t>(2048) * kQHeads * kFullDim, 1.0F);
    DeviceBuffer<float> dqp(qp.size());
    DeviceBuffer<float> doutp(qp.size());
    if (!dqp.Upload(qp)) {
      return 1;
    }
    for (std::uint32_t pos0 : {0U, 4096U, 30720U, 32768U, 100000U}) {
      gpu::Gemma4Status st = gpu::Gemma4Status::kOk;
      const double ms = TimeMs(
          [&] {
            st = gpu::Gemma4AttnFullPrefill(
                dqp.get(), view, dkn.get(), rope, pos0, 2048, kQHeads,
                doutp.get(), dprefill.get(), prefill_scratch_bytes, prefill_rot,
                nullptr, g_lean);
          },
          5);
      std::printf(
          "BENCH full_prefill rows=2048 pos0=%u: %.3f ms per block, keys "
          "read %.1f MB (status %d)\n",
          pos0, ms, (pos0 + 2048.0) * kFullKv * kFullDim * 2.0 / 1e6,
          static_cast<int>(st));
    }
  }

  // Sliding decode with a full window.
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  std::vector<std::uint16_t> rk(kRingRows * row_elems);
  Rng r(21);
  for (auto& x : rk) {
    x = FloatToFp16(r.Normal());
  }
  const std::vector<float> qs = Normals(22, kQHeads * kSlidingDim, 1.0F);
  DeviceBuffer<float> dqs(qs.size());
  DeviceBuffer<std::uint16_t> drk(rk.size());
  DeviceBuffer<std::uint16_t> drv(rk.size());
  if (!dqs.Upload(qs) || !drk.Upload(rk) || !drv.Upload(rk)) {
    return 1;
  }
  gpu::Gemma4RingView ring;
  ring.k = drk.get();
  ring.v = drv.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  gpu::Gemma4Status st = gpu::Gemma4Status::kOk;
  const double ms = TimeMs(
      [&] {
        st = gpu::Gemma4AttnSlidingDecode(dqs.get(), ring, 5000, kQHeads,
                                          dout.get(), dscratch.get(),
                                          scratch_bytes, nullptr);
      },
      200);
  const double bytes = 1024.0 * row_elems * 2.0 * 2.0;
  std::printf(
      "BENCH sliding_decode window=1024: %.1f us per block, %.2f MB, %.1f "
      "GB/s; 25 sliding blocks %.3f ms per token (status %d; one ring "
      "reused, so it may sit in cache)\n",
      ms * 1000.0, bytes / 1e6, bytes / (ms * 1e6), 25.0 * ms,
      static_cast<int>(st));
  {
    constexpr std::uint32_t kRows = 8;
    const std::vector<float> qv = Normals(
        24, static_cast<std::size_t>(kRows) * kQHeads * kSlidingDim, 1.0F);
    DeviceBuffer<float> dqv(qv.size());
    DeviceBuffer<float> doutv(qv.size());
    const std::size_t vbytes =
        gpu::Gemma4AttnVerifyScratchBytes(5000, kQHeads, kRows);
    DeviceBuffer<std::uint8_t> dv(vbytes);
    if (!dqv.Upload(qv)) {
      return 1;
    }
    for (std::uint32_t rows : {4U, 8U}) {
      const double vms = TimeMs(
          [&] {
            st = gpu::Gemma4AttnSlidingVerify(dqv.get(), ring, 5000 - rows,
                                              rows, kQHeads, doutv.get(),
                                              dv.get(), vbytes, nullptr);
          },
          200);
      std::printf(
          "BENCH sliding_verify rows=%u window=1024: %.1f us per "
          "block (status %d)\n",
          rows, vms * 1000.0, static_cast<int>(st));
    }
  }
  {
    const std::vector<float> qp = Normals(
        23, static_cast<std::size_t>(2048) * kQHeads * kSlidingDim, 1.0F);
    DeviceBuffer<float> dqp(qp.size());
    DeviceBuffer<float> doutp(qp.size());
    if (!dqp.Upload(qp)) {
      return 1;
    }
    for (std::uint32_t pos0 : {0U, 4096U, 32768U, 100000U}) {
      const double pms = TimeMs(
          [&] {
            st = gpu::Gemma4AttnSlidingPrefill(dqp.get(), ring, pos0, 2048,
                                               kQHeads, doutp.get(), nullptr,
                                               g_lean);
          },
          5);
      std::printf(
          "BENCH sliding_prefill rows=2048 pos0=%u: %.3f ms per block, 25 "
          "sliding blocks %.1f ms per chunk (status %d)\n",
          pos0, pms, 25.0 * pms, static_cast<int>(st));
    }
  }
  return 0;
}

/// One call of each prompt kernel (2,048 rows at pos0 4,096) and of the full
/// decode (32,768 keys), for a profiler.
int Profile() {
  const std::vector<float> factors = ModelFactors();
  constexpr std::uint32_t kKeys = 32768;
  const std::vector<float> q =
      Normals(31, static_cast<std::size_t>(2048) * kQHeads * kFullDim, 1.0F);
  const std::vector<float> kn = Normals(32, kFullDim, 0.006F, 0.0625F);
  const std::vector<std::uint16_t> plane = RandomPlane(33, kKeys);
  DeviceBuffer<float> dq(q.size());
  DeviceBuffer<float> dkn(kn.size());
  DeviceBuffer<float> dfac(factors.size());
  DeviceBuffer<std::uint16_t> dplane(plane.size());
  DeviceBuffer<float> dout(q.size());
  const std::size_t scratch_bytes =
      gpu::Gemma4AttnDecodeScratchBytes(kKeys, kQHeads);
  DeviceBuffer<std::uint8_t> dscratch(scratch_bytes);
  const std::size_t row_elems = kSlidingKv * kSlidingDim;
  std::vector<std::uint16_t> rk(kRingRows * row_elems);
  Rng r(34);
  for (auto& x : rk) {
    x = FloatToFp16(r.Normal());
  }
  DeviceBuffer<std::uint16_t> drk(rk.size());
  if (!dq.Upload(q) || !dkn.Upload(kn) || !dfac.Upload(factors) ||
      !dplane.Upload(plane) || !drk.Upload(rk)) {
    return 1;
  }
  gpu::Gemma4FullPlaneView view;
  view.vhat = dplane.get();
  view.capacity = kKeys;
  view.kv_heads = kFullKv;
  view.head_dim = kFullDim;
  gpu::Gemma4RopeParams rope;
  rope.base = kFullBase;
  rope.factors = dfac.get();
  rope.head_dim = kFullDim;
  gpu::Gemma4RingView ring;
  ring.k = drk.get();
  ring.v = drk.get();
  ring.rows = kRingRows;
  ring.kv_heads = kSlidingKv;
  ring.head_dim = kSlidingDim;
  ring.window = kWindow;
  const int a = static_cast<int>(
      gpu::Gemma4AttnFullPrefill(dq.get(), view, dkn.get(), rope, 4096, 2048,
                                 kQHeads, dout.get(), nullptr, g_lean));
  const int b = static_cast<int>(gpu::Gemma4AttnSlidingPrefill(
      dq.get(), ring, 4096, 2048, kQHeads, dout.get(), nullptr, g_lean));
  const int c = static_cast<int>(gpu::Gemma4AttnFullDecode(
      dq.get(), view, dkn.get(), rope, kKeys - 1, kQHeads, dout.get(),
      dscratch.get(), scratch_bytes, nullptr));
  std::printf("PROFILE status %d %d %d\n", a, b, c);
  return HipOk(hipDeviceSynchronize(), "profile") ? 0 : 1;
}

}  // namespace

namespace {

/// The prompt pass, in the form g_lean names.
void TestPromptPasses(std::uint64_t& seed) {
  // B3: prompt pass (chunks of 1 .. 2048 rows, consecutive chunks, windows
  // across a chunk boundary, ring wrap).
  TestFullPrefill(0, 1, seed++);
  TestFullPrefill(0, 2048, seed++);
  TestFullPrefill(2048, 2048, seed++);
  TestFullPrefill(1000, 37, seed++);
  TestFullPrefill(1024, 300, seed++);
  TestFullPrefill(32768, 64, seed++);
  TestFullPrefill(100000, 5, seed++);
  TestFullPrefill(131072, 5, seed++);
  for (std::uint32_t n = 2; n <= 9; ++n) {
    TestFullPrefill(500, n, seed++);
    TestSlidingPrefill(1500, n, seed++);
  }
  TestFullPrefill(0, 33, seed++);
  // Starts and ends on each side of a block (4 rows) and a key tile (16).
  for (const std::uint32_t pos0 :
       {0U, 1U, 4U, 15U, 16U, 1000U, 2048U, 30720U}) {
    for (const std::uint32_t n : {1U, 3U, 4U, 5U, 16U, 17U, 2048U}) {
      TestFullPrefillScratchMatch(pos0, n, 2, seed++);
    }
  }
  TestFullPrefillScratchMatch(1000, 37, 4, seed++);
  TestFullPrefillScratchMatch(8192, 2048, 4, seed++);
  TestSlidingPrefill(3070, 2048, seed++);
  TestSlidingPrefill(0, 1, seed++);
  TestSlidingPrefill(0, 2048, seed++);
  TestSlidingPrefill(2048, 2048, seed++);
  TestSlidingPrefill(5000, 100, seed++);
  TestSlidingPrefill(1024, 2048, seed++);
  TestSlidingPrefill(32768, 2048, seed++);
  TestSlidingPrefill(100000, 17, seed++);

  for (std::uint32_t pos0 : {0U, 3000U}) {
    for (std::uint32_t cut :
         {1U, 17U, 31U, 32U, 33U, 1000U, 1023U, 1024U, 1025U, 2047U}) {
      TestSlidingPrefillSplit(pos0, cut, 2048, seed++);
      TestFullPrefillSplit(pos0, cut, 2048, seed++);
    }
  }
  for (const auto& c : {std::array<std::uint32_t, 3>{0, 17, 32},
                        std::array<std::uint32_t, 3>{0, 2033, 2048},
                        std::array<std::uint32_t, 3>{17, 2032, 2047},
                        std::array<std::uint32_t, 3>{3000, 1, 16},
                        std::array<std::uint32_t, 3>{3000, 33, 48},
                        std::array<std::uint32_t, 3>{0, 32, 48}}) {
    TestSlidingPrefillEndShape(c[0], c[1], c[2], seed++);
    TestFullPrefillEndShape(c[0], c[1], c[2], seed++);
  }

  // Own tile with strictly negative V in the masked future slots: a launch
  // that ends inside the first key tile vs one that runs past it. The matrix
  // unit must not let the masked slots reach the shared rows' sums (H46).
  TestSlidingPrefillEndShape(1040, 5, 32, seed++, true);
  TestSlidingPrefillEndShape(3072, 9, 48, seed++, true);
  TestFullPrefillEndShape(1040, 5, 32, seed++, true);
  TestFullPrefillEndShape(3072, 9, 48, seed++, true);

  // The first tile's below-window key: its ring row holding the position's
  // real row vs holding negative garbage must give byte-identical rows.
  TestSlidingPrefillBelowWindow(1040, 16, seed++);
  TestSlidingPrefillBelowWindow(3072, 2048, seed++);
  TestSlidingPrefillBelowWindow(5120, 64, seed++);
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP no HIP device\n");
    return 77;
  }
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    return Bench();
  }
  if (argc > 1 && std::strcmp(argv[1], "--profile") == 0) {
    return Profile();
  }
  const bool decode_only = argc > 1 && std::strcmp(argv[1], "--decode") == 0;
  const bool lean_only = argc > 1 && std::strcmp(argv[1], "--lean") == 0;
  if (argc > 1 && std::strcmp(argv[1], "--sliding") == 0) {
    for (const bool lean : {false, true}) {
      g_lean = lean;
      for (const std::uint32_t pos0 :
           {0U, 40U, 1496U, 1500U, 3070U, 32768U, 32779U}) {
        for (const std::uint32_t n : {1U, 2U, 9U, 100U}) {
          TestSlidingPrefill(pos0, n, 7);
        }
      }
    }
    std::printf("RESULT %d/%d\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
  }
  const bool prompt_only =
      lean_only || (argc > 1 && std::strcmp(argv[1], "--prompt") == 0);
  const auto result = [] {
    std::printf("RESULT %d/%d passed, output hash %016llx\n",
                g_checks - g_failures, g_checks,
                static_cast<unsigned long long>(g_output_hash));
    return g_failures == 0 ? 0 : 1;
  };

  std::uint64_t seed = 300;
  if (prompt_only) {
    g_lean = lean_only;
    TestPromptPasses(seed);
    return result();
  }

  TestArgumentChecks();

  // B1: norm + RoPE + cache write.
  TestNormRopeSliding(0, 1, 101);
  TestNormRopeSliding(3070, 5, 102);  // ring wrap inside the chunk
  TestNormRopeSliding(99999, 2048, 103);
  TestNormRopeFull(0, 1, false, 201);
  TestNormRopeFull(32768, 7, false, 202);
  TestNormRopeFull(262143, 2, false, 203);
  TestNormRopeFull(100000, 3, true, 204);

  // B0 / B2: full decode, layout L1.
  const FullCase full[] = {
      {1, 0.0625F, true},     {1023, 0.0625F, true},   {1024, 0.0625F, true},
      {1025, 0.0625F, true},  {3072, 0.0625F, true},   {8192, 0.0625F, true},
      {32769, 0.0625F, true}, {100000, 0.0625F, true}, {131073, 0.0625F, true},
      {1025, 0.5F, true},     {32769, 0.5F, true},     {1025, 0.0625F, false},
      {4097, 0.25F, false},   {2, 0.0625F, true},      {7, 0.0625F, true},
      {8, 0.0625F, true},     {9, 0.0625F, true},      {31, 0.0625F, true},
      {33, 0.0625F, true},    {63, 0.0625F, true},     {65, 0.0625F, true},
      {129, 0.0625F, true},
  };
  for (const FullCase& c : full) {
    TestFullDecode(c, seed++);
  }
  // The same rows on the matrix units; below 1,024 keys both are one kernel.
  for (const std::uint32_t keys : {1023U, 1024U, 1025U, 1040U, 3072U, 8191U,
                                   8193U, 32769U, 100000U, 131073U}) {
    TestFullDecode({keys, 0.0625F, true, true}, seed++);
  }
  TestFullDecode({1025, 0.5F, true, true}, seed++);
  TestFullDecode({32769, 0.5F, true, true}, seed++);

  // B2: sliding decode, window edges and ring wrap.
  for (std::uint32_t ctx :
       {1U, 1023U, 1024U, 1025U, 3072U, 8192U, 100000U, 131073U}) {
    TestSlidingDecode(ctx, 1.0F, seed++);
  }
  TestSlidingDecode(3073, 4.0F, seed++);

  // B4: multi-row verify, byte-identical to the per-row decode.
  for (std::uint32_t ctx : {512U, 4097U, 32769U}) {
    for (std::uint32_t n : {1U, 2U, 3U, 4U, 5U, 8U, 16U}) {
      TestFullVerify(ctx, n, seed++);
    }
  }
  // 1,026: the rows straddle the first length of the matrix-unit form; 4,099
  // and 4,114: their own positions lie in two tiles of 16 keys; 8,194: a step
  // of the split length.
  for (std::uint32_t ctx : {1026U, 2048U, 4099U, 4114U, 8194U, 32769U}) {
    for (std::uint32_t n : {1U, 2U, 3U, 4U, 5U, 8U, 16U}) {
      TestFullVerify(ctx, n, seed++, true);
    }
  }
  for (std::uint32_t ctx : {512U, 1025U, 5000U, 100000U}) {
    for (std::uint32_t n : {1U, 2U, 3U, 4U, 5U, 8U, 16U}) {
      TestSlidingVerify(ctx, n, seed++);
    }
  }

  if (decode_only) {
    return result();
  }

  // Both forms of the prompt pass: with the rounded-off halves and without.
  TestPromptPasses(seed);
  g_lean = true;
  TestPromptPasses(seed);

  return result();
}
