// DFly2.1 drafter kernels against host formulas (part A, no file needed) and
// one Propose call against a host float model from the same file (part B).
// Guard zones of 4096 bytes sit behind every kernel output and are checked.

#include "src/models/hy4_flash/kernels/rocm/dfly.hpp"

#include <fcntl.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/hy4_flash/dfly.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "tests/testing/or_inf.hpp"
#include "vendored_quantize.hpp"

using superroc::test::OrInf;

namespace dfly = superroc::models::hy4_flash::rocm;
namespace hdfly = superroc::models::hy4_flash;
namespace core = superroc::core;

namespace {

constexpr double kF32Tol = 2e-5;
constexpr double kHalfTol = 2e-3;
constexpr std::uint32_t kGuardBytes = 4096;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<float>& ref) {
  double scale = 0.0;
  for (const float v : ref) {
    scale = std::max(scale, std::fabs(static_cast<double>(v)));
  }
  if (scale == 0.0) {
    scale = 1.0;
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double error =
        std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
    worst = std::max(worst, OrInf(error / scale));
  }
  return worst;
}

bool FiniteNonZero(const std::vector<float>& v) {
  bool any = false;
  for (float x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
    if (x != 0.0f) {
      any = true;
    }
  }
  return any;
}

// Device output with a 4096-byte guard zone behind it, checked after the run.
struct GuardedBytes {
  std::uint8_t* data{nullptr};
  std::size_t data_bytes{0};
  void* base{nullptr};
  std::size_t total{0};
};

GuardedBytes AllocGuarded(std::size_t data_bytes) {
  GuardedBytes g;
  g.data_bytes = data_bytes;
  g.total = data_bytes + kGuardBytes;
  CheckHip(hipMalloc(&g.base, g.total), "hipMalloc guarded");
  g.data = static_cast<std::uint8_t*>(g.base);
  CheckHip(hipMemset(g.data + data_bytes, 0xA5, kGuardBytes), "guard fill");
  return g;
}

bool CheckGuard(const GuardedBytes& g, std::vector<std::uint8_t>* tail) {
  tail->assign(kGuardBytes, 0);
  CheckHip(hipMemcpy(tail->data(), g.data + g.data_bytes, kGuardBytes,
                     hipMemcpyDeviceToHost),
           "guard read");
  for (std::uint8_t v : *tail) {
    if (v != 0xA5) {
      return false;
    }
  }
  return true;
}

void FreeGuarded(GuardedBytes* g) {
  if (g->base != nullptr) {
    (void)hipFree(g->base);
    g->base = nullptr;
  }
}

void HostAttend(const std::vector<float>& query,
                const std::vector<__half>& cache,
                const std::vector<float>& sinks,
                const std::vector<std::int32_t>* list, std::uint32_t n,
                std::uint32_t start, std::uint32_t tokens,
                std::vector<float>* lat) {
  constexpr std::uint32_t kRow = 576;
  constexpr std::uint32_t kLat = 512;
  lat->assign(static_cast<std::size_t>(tokens) * 32 * kLat, 0.0f);
  std::vector<float> qhalf(static_cast<std::size_t>(tokens) * 32 * kRow);
  for (std::size_t i = 0; i < qhalf.size(); ++i) {
    qhalf[i] = __half2float(__float2half_rn(query[i]));
  }
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::uint32_t n_slots = list != nullptr ? n + t + 1 : start + t + 1;
    for (std::uint32_t h = 0; h < 32; ++h) {
      const float* qrow =
          qhalf.data() + (static_cast<std::size_t>(t) * 32 + h) * kRow;
      std::vector<std::int32_t> rows;
      rows.reserve(n_slots);
      for (std::uint32_t s = 0; s < n_slots; ++s) {
        if (list != nullptr) {
          rows.push_back(s < n ? (*list)[s]
                               : static_cast<std::int32_t>(start + (s - n)));
        } else {
          rows.push_back(static_cast<std::int32_t>(s));
        }
      }
      std::vector<double> scores;
      std::vector<std::int32_t> live;
      double mx = sinks[h];
      for (std::int32_t r : rows) {
        if (r < 0 || r > static_cast<std::int32_t>(start + t)) {
          continue;
        }
        double dot = 0.0;
        const __half* crow = cache.data() + static_cast<std::size_t>(r) * kRow;
        for (std::uint32_t d = 0; d < kRow; ++d) {
          dot += static_cast<double>(qrow[d]) * __half2float(crow[d]);
        }
        scores.push_back(dot / 16.0);
        live.push_back(r);
        mx = std::max(mx, scores.back());
      }
      double den = std::exp(static_cast<double>(sinks[h]) - mx);
      for (double s : scores) {
        den += std::exp(s - mx);
      }
      float* out = lat->data() + (static_cast<std::size_t>(t) * 32 + h) * kLat;
      for (std::uint32_t l = 0; l < kLat; ++l) {
        double acc = 0.0;
        for (std::size_t i = 0; i < live.size(); ++i) {
          acc +=
              std::exp(scores[i] - mx) / den *
              __half2float(cache[static_cast<std::size_t>(live[i]) * kRow + l]);
        }
        out[l] = static_cast<float>(acc);
      }
    }
  }
}

void PrintAttendBuffers(const char* kind, std::uint32_t cache_rows, bool listed,
                        std::uint32_t n, std::uint32_t start,
                        std::uint32_t tokens) {
  const std::uint32_t list_max = listed && n > 0 ? n - 1 : 0;
  const std::uint32_t max_row =
      listed ? std::max(list_max, start + tokens - 1) : start + tokens - 1;
  std::printf(
      "dfly attend buffers %s cache %u rows %uB maxrow %u list %s "
      "sinks 32 128B query %ux32x576 %uB maxidx %u lat %ux32x512 %uB "
      "maxidx %u\n",
      kind, cache_rows, cache_rows * 576u * 2u, max_row,
      listed ? "2048 8192B" : "none", tokens, tokens * 32u * 576u * 4u,
      tokens * 32u * 576u - 1u, tokens, tokens * 32u * 512u * 4u,
      tokens * 32u * 512u - 1u);
}

bool RunAttendList(std::uint32_t n, std::uint32_t tokens, double* worst) {
  const std::uint32_t cache_rows = 2064;
  const std::uint32_t start = 2049;
  if (n > 2048 || start + tokens - 1 >= cache_rows) {
    std::printf("attend list covers rows past the cache n=%u tokens=%u\n", n,
                tokens);
    return false;
  }
  std::vector<float> cache_f =
      MakeValues(static_cast<std::size_t>(cache_rows) * 576, 11 + n, 0.5f);
  std::vector<__half> cache(cache_f.size());
  for (std::size_t i = 0; i < cache_f.size(); ++i) {
    cache[i] = __float2half_rn(cache_f[i]);
  }
  const std::vector<float> query =
      MakeValues(static_cast<std::size_t>(tokens) * 32 * 576, 21 + n, 0.5f);
  const std::vector<float> sinks = MakeValues(32, 31 + n, 0.5f);
  std::vector<std::int32_t> list(2048);
  for (std::uint32_t i = 0; i < 2048; ++i) {
    list[i] = static_cast<std::int32_t>(i);
  }
  std::vector<float> ref;
  HostAttend(query, cache, sinks, &list, n, start, tokens, &ref);
  HipBuffer<float> dq(query.size());
  HipBuffer<__half> dc(cache.size());
  HipBuffer<float> ds(sinks.size());
  HipBuffer<std::int32_t> di(list.size());
  HipBuffer<std::int32_t> dn(1);
  GuardedBytes gl;
  gl = AllocGuarded(ref.size() * sizeof(float));
  CheckHip(hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
           "c");
  CheckHip(hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
           "s");
  CheckHip(hipMemcpy(di.get(), list.data(), di.bytes(), hipMemcpyHostToDevice),
           "i");
  const std::int32_t nn = static_cast<std::int32_t>(n);
  CheckHip(hipMemcpy(dn.get(), &nn, sizeof(nn), hipMemcpyHostToDevice), "n");
  if (!dfly::DflyAttend(dq.get(), dc.get(), ds.get(), di.get(), dn.get(), start,
                        tokens, reinterpret_cast<float*>(gl.data), nullptr)) {
    std::printf("attend list launch refused n=%u tokens=%u\n", n, tokens);
    FreeGuarded(&gl);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync attend");
  std::vector<float> got(ref.size());
  CheckHip(hipMemcpy(got.data(), gl.data, gl.data_bytes, hipMemcpyDeviceToHost),
           "read lat");
  std::vector<std::uint8_t> tail;
  const bool guard = CheckGuard(gl, &tail);
  FreeGuarded(&gl);
  const double err = MaxRelativeError(got, ref);
  *worst = std::max(*worst, OrInf(err));
  if (!guard) {
    std::printf("attend list n=%u tokens=%u guard broken\n", n, tokens);
    return false;
  }
  return FiniteNonZero(ref) && err <= kHalfTol;
}

bool RunAttendPlain(std::uint32_t start, std::uint32_t tokens, double* worst) {
  const std::uint32_t cache_rows = start + tokens;
  if (start + tokens > 2048) {
    std::printf("attend plain covers rows past row 2047 start=%u tokens=%u\n",
                start, tokens);
    return false;
  }
  std::vector<float> cache_f =
      MakeValues(static_cast<std::size_t>(cache_rows) * 576, 41 + start, 0.5f);
  std::vector<__half> cache(cache_f.size());
  for (std::size_t i = 0; i < cache_f.size(); ++i) {
    cache[i] = __float2half_rn(cache_f[i]);
  }
  const std::vector<float> query =
      MakeValues(static_cast<std::size_t>(tokens) * 32 * 576, 51 + start, 0.5f);
  const std::vector<float> sinks = MakeValues(32, 61 + start, 0.5f);
  std::vector<float> ref;
  HostAttend(query, cache, sinks, nullptr, 0, start, tokens, &ref);
  HipBuffer<float> dq(query.size());
  HipBuffer<__half> dc(cache.size());
  HipBuffer<float> ds(sinks.size());
  GuardedBytes gl;
  gl = AllocGuarded(ref.size() * sizeof(float));
  CheckHip(hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
           "c");
  CheckHip(hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
           "s");
  if (!dfly::DflyAttend(dq.get(), dc.get(), ds.get(), nullptr, nullptr, start,
                        tokens, reinterpret_cast<float*>(gl.data), nullptr)) {
    std::printf("attend plain launch refused start=%u tokens=%u\n", start,
                tokens);
    FreeGuarded(&gl);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync attend");
  std::vector<float> got(ref.size());
  CheckHip(hipMemcpy(got.data(), gl.data, gl.data_bytes, hipMemcpyDeviceToHost),
           "read lat");
  std::vector<std::uint8_t> tail;
  const bool guard = CheckGuard(gl, &tail);
  FreeGuarded(&gl);
  const double err = MaxRelativeError(got, ref);
  *worst = std::max(*worst, OrInf(err));
  if (!guard) {
    std::printf("attend plain start=%u tokens=%u guard broken\n", start,
                tokens);
    return false;
  }
  return FiniteNonZero(ref) && err <= kHalfTol;
}

bool TestPair(double* pair_err, bool* pair_guard) {
  const std::vector<float> a = MakeValues(3072, 71, 1.0f);
  const std::vector<float> wa = MakeValues(3072, 72, 1.0f);
  const std::vector<float> b = MakeValues(3072, 73, 1.0f);
  const std::vector<float> wb = MakeValues(3072, 74, 1.0f);
  std::vector<double> ra(6144);
  {
    double sa = 0.0;
    double sb = 0.0;
    for (int i = 0; i < 3072; ++i) {
      sa += static_cast<double>(a[i]) * a[i];
      sb += static_cast<double>(b[i]) * b[i];
    }
    const double ia = 1.0 / std::sqrt(sa / 3072.0 + 1e-5);
    const double ib = 1.0 / std::sqrt(sb / 3072.0 + 1e-5);
    for (int i = 0; i < 3072; ++i) {
      ra[i] = a[i] * ia * wa[i];
      ra[3072 + i] = b[i] * ib * wb[i];
    }
  }
  HipBuffer<float> da(a.size());
  HipBuffer<float> dwa(wa.size());
  HipBuffer<float> db(b.size());
  HipBuffer<float> dwb(wb.size());
  GuardedBytes go;
  go = AllocGuarded(6144 * sizeof(float));
  CheckHip(hipMemcpy(da.get(), a.data(), da.bytes(), hipMemcpyHostToDevice),
           "pa");
  CheckHip(hipMemcpy(dwa.get(), wa.data(), dwa.bytes(), hipMemcpyHostToDevice),
           "pwa");
  CheckHip(hipMemcpy(db.get(), b.data(), db.bytes(), hipMemcpyHostToDevice),
           "pb");
  CheckHip(hipMemcpy(dwb.get(), wb.data(), dwb.bytes(), hipMemcpyHostToDevice),
           "pwb");
  if (!dfly::DflyPair(da.get(), dwa.get(), db.get(), dwb.get(),
                      reinterpret_cast<float*>(go.data), nullptr)) {
    std::printf("pair launch refused\n");
    FreeGuarded(&go);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync pair");
  std::vector<float> got(6144);
  CheckHip(hipMemcpy(got.data(), go.data, go.data_bytes, hipMemcpyDeviceToHost),
           "read pair");
  std::vector<std::uint8_t> tail;
  *pair_guard = CheckGuard(go, &tail);
  FreeGuarded(&go);
  std::vector<float> ref(6144);
  for (int i = 0; i < 6144; ++i) {
    ref[i] = static_cast<float>(ra[i]);
  }
  *pair_err = MaxRelativeError(got, ref);
  return *pair_guard && FiniteNonZero(ref) && *pair_err <= kF32Tol;
}

bool TestFuse(double* fuse_err, bool* fuse_guard) {
  const std::uint32_t slots = 7;
  const std::vector<float> x = MakeValues(7 * 3072, 81, 1.0f);
  const std::vector<float> f = MakeValues(3072, 82, 0.5f);
  const std::vector<float> g0 = MakeValues(3072, 83, 0.5f);
  const std::vector<float> g1 = MakeValues(3072, 84, 0.5f);
  const std::vector<float> g2 = MakeValues(3072, 85, 0.5f);
  std::vector<float> fref(7 * 3072);
  for (std::uint32_t s = 0; s < slots; ++s) {
    for (int i = 0; i < 3072; ++i) {
      double v = x[s * 3072 + i];
      if (s == 0) {
        v += static_cast<double>(f[i]) * g0[i];
      } else if (s == 1) {
        v += static_cast<double>(f[i]) * g1[i];
      } else if (s == 2) {
        v += static_cast<double>(f[i]) * g2[i];
      }
      fref[s * 3072 + i] = static_cast<float>(v);
    }
  }
  HipBuffer<float> dx(x.size());
  HipBuffer<float> df(f.size());
  HipBuffer<float> dg0(g0.size());
  HipBuffer<float> dg1(g1.size());
  HipBuffer<float> dg2(g2.size());
  GuardedBytes gf;
  gf = AllocGuarded(fref.size() * sizeof(float));
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "fx");
  CheckHip(hipMemcpy(df.get(), f.data(), df.bytes(), hipMemcpyHostToDevice),
           "ff");
  CheckHip(hipMemcpy(dg0.get(), g0.data(), dg0.bytes(), hipMemcpyHostToDevice),
           "fg0");
  CheckHip(hipMemcpy(dg1.get(), g1.data(), dg1.bytes(), hipMemcpyHostToDevice),
           "fg1");
  CheckHip(hipMemcpy(dg2.get(), g2.data(), dg2.bytes(), hipMemcpyHostToDevice),
           "fg2");
  if (!dfly::DflyFuse(dx.get(), df.get(), dg0.get(), dg1.get(), dg2.get(),
                      slots, reinterpret_cast<float*>(gf.data), nullptr)) {
    std::printf("fuse launch refused\n");
    FreeGuarded(&gf);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync fuse");
  std::vector<float> fgot(fref.size());
  CheckHip(
      hipMemcpy(fgot.data(), gf.data, gf.data_bytes, hipMemcpyDeviceToHost),
      "read fuse");
  std::vector<std::uint8_t> tail;
  *fuse_guard = CheckGuard(gf, &tail);
  FreeGuarded(&gf);
  *fuse_err = MaxRelativeError(fgot, fref);
  return *fuse_guard && FiniteNonZero(fref) && *fuse_err <= kF32Tol;
}

bool TestPickF32(std::int32_t* got_id, float* got_conf, bool* tie_ok,
                 bool* guard_ok) {
  constexpr std::uint32_t kV = 120832;
  const std::vector<float> base = MakeValues(kV, 91, 1.0f);
  const std::vector<float> corr = MakeValues(kV, 92, 1.0f);
  const std::vector<float> h = MakeValues(3072, 93, 1.0f);
  const std::vector<float> d = MakeValues(128, 94, 1.0f);
  const std::vector<float> cw = MakeValues(3200, 95, 0.5f);
  const std::vector<float> cb = MakeValues(1, 96, 0.5f);
  constexpr float kScale = 0.7f;
  double best = -1e300;
  std::int32_t want = -1;
  for (std::uint32_t i = 0; i < kV; ++i) {
    const double v =
        static_cast<double>(base[i]) + static_cast<double>(corr[i]) * kScale;
    if (v > best) {
      best = v;
      want = static_cast<std::int32_t>(i);
    }
  }
  double sum = 0.0;
  for (int k = 0; k < 3200; ++k) {
    sum += static_cast<double>(cw[k]) * (k < 3072 ? h[k] : d[k - 3072]);
  }
  const float want_conf =
      static_cast<float>(1.0 / (1.0 + std::exp(-(sum + cb[0]))));
  HipBuffer<float> dbase(base.size());
  HipBuffer<float> dcorr(corr.size());
  HipBuffer<float> dh(h.size());
  HipBuffer<float> dd(d.size());
  HipBuffer<float> dcw(cw.size());
  HipBuffer<float> dcb(cb.size());
  GuardedBytes gi;
  gi = AllocGuarded(sizeof(std::int32_t));
  GuardedBytes gc;
  gc = AllocGuarded(sizeof(float));
  HipBuffer<std::uint8_t> dscratch(dfly::kDflyPickScratchBytes);
  CheckHip(
      hipMemcpy(dbase.get(), base.data(), dbase.bytes(), hipMemcpyHostToDevice),
      "kbase");
  CheckHip(
      hipMemcpy(dcorr.get(), corr.data(), dcorr.bytes(), hipMemcpyHostToDevice),
      "kcorr");
  CheckHip(hipMemcpy(dh.get(), h.data(), dh.bytes(), hipMemcpyHostToDevice),
           "kh");
  CheckHip(hipMemcpy(dd.get(), d.data(), dd.bytes(), hipMemcpyHostToDevice),
           "kd");
  CheckHip(hipMemcpy(dcw.get(), cw.data(), dcw.bytes(), hipMemcpyHostToDevice),
           "kcw");
  CheckHip(hipMemcpy(dcb.get(), cb.data(), dcb.bytes(), hipMemcpyHostToDevice),
           "kcb");
  if (!dfly::DflyPick(
          dbase.get(), dcorr.get(), kScale, dh.get(), dd.get(), dcw.get(),
          dcb.get(), reinterpret_cast<std::int32_t*>(gi.data),
          reinterpret_cast<float*>(gc.data), dscratch.get(), nullptr)) {
    std::printf("pick launch refused\n");
    FreeGuarded(&gi);
    FreeGuarded(&gc);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync pick");
  CheckHip(hipMemcpy(got_id, gi.data, sizeof(*got_id), hipMemcpyDeviceToHost),
           "read id");
  CheckHip(
      hipMemcpy(got_conf, gc.data, sizeof(*got_conf), hipMemcpyDeviceToHost),
      "read conf");
  std::vector<std::uint8_t> tail;
  *guard_ok = CheckGuard(gi, &tail) && CheckGuard(gc, &tail);
  FreeGuarded(&gi);
  FreeGuarded(&gc);
  if (*got_id != want) {
    std::printf("pick id %d, expected %d\n", *got_id, want);
    return false;
  }
  const double scale = std::max(std::fabs(static_cast<double>(want_conf)), 1.0);
  if (OrInf(std::fabs(static_cast<double>(*got_conf - want_conf)) / scale) >
      kF32Tol) {
    std::printf("pick conf %.6f, expected %.6f\n", *got_conf, want_conf);
    return false;
  }
  // Ties take the lowest index: plant equal maxima at 5, 100 and 120831.
  std::vector<float> tie_base(kV, -1.0f);
  tie_base[5] = 3.0f;
  tie_base[100] = 3.0f;
  tie_base[kV - 1] = 3.0f;
  std::vector<float> tie_corr(kV, 0.0f);
  CheckHip(hipMemcpy(dbase.get(), tie_base.data(), dbase.bytes(),
                     hipMemcpyHostToDevice),
           "tie base");
  CheckHip(hipMemcpy(dcorr.get(), tie_corr.data(), dcorr.bytes(),
                     hipMemcpyHostToDevice),
           "tie corr");
  HipBuffer<std::int32_t> did(1);
  HipBuffer<float> dconf(1);
  if (!dfly::DflyPick(dbase.get(), dcorr.get(), kScale, dh.get(), dd.get(),
                      dcw.get(), dcb.get(), did.get(), dconf.get(),
                      dscratch.get(), nullptr)) {
    std::printf("pick tie launch refused\n");
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync tie");
  std::int32_t tie_id = -1;
  CheckHip(hipMemcpy(&tie_id, did.get(), sizeof(tie_id), hipMemcpyDeviceToHost),
           "read tie");
  *tie_ok = (tie_id == 5);
  if (!*tie_ok) {
    std::printf("pick tie id %d, expected 5\n", tie_id);
    return false;
  }
  return *guard_ok;
}

// ---------- Part B: one Propose call against a host float model ----------

void EachPiece(char* arg, const std::function<void(const char*)>& fn) {
  for (char* p = arg; p != nullptr;) {
    char* at = std::strchr(p, '@');
    if (at != nullptr) {
      *at = '\0';
    }
    if (*p != '\0') {
      fn(p);
    }
    p = at != nullptr ? at + 1 : nullptr;
  }
}

const char* FileArg(int argc, char** argv, bool* fallback) {
  *fallback = false;
  const char* found = nullptr;
  for (int i = 1; i < argc; ++i) {
    EachPiece(argv[i], [&](const char* piece) {
      if (found == nullptr && std::strncmp(piece, "FILE=", 5) == 0) {
        found = piece + 5;
      }
    });
  }
  if (found != nullptr) {
    return found;
  }
  for (int i = 1; i < argc; ++i) {
    EachPiece(argv[i], [&](const char* piece) {
      if (found == nullptr) {
        const std::size_t n = std::strlen(piece);
        if (n > 5 && std::strcmp(piece + n - 5, ".gguf") == 0) {
          found = piece;
        }
      }
    });
  }
  if (found != nullptr) {
    return found;
  }
  if (const char* env = std::getenv("FILE")) {
    return env;
  }
  // The lane names the file without its value; it lies at this test-box path.
  bool bare = false;
  for (int i = 1; i < argc; ++i) {
    EachPiece(argv[i], [&](const char* piece) {
      if (std::strcmp(piece, "FILE") == 0) {
        bare = true;
      }
    });
  }
  if (bare) {
    *fallback = true;
    const char* path = std::getenv("HY4_DFLY_GGUF");
    return path != nullptr ? path : "Hy4.1-Flash-DFly2.1-Q8_0.gguf";
  }
  return nullptr;
}

void ParFor(std::int64_t n,
            const std::function<void(std::int64_t, std::int64_t)>& fn) {
  int threads = 16;
  if (n < threads) {
    threads = static_cast<int>(n);
  }
  if (threads < 1) {
    threads = 1;
  }
  std::vector<std::thread> pool;
  for (int i = 0; i < threads; ++i) {
    const std::int64_t a = n * i / threads;
    const std::int64_t b = n * (i + 1) / threads;
    pool.emplace_back([=, &fn] { fn(a, b); });
  }
  for (auto& t : pool) {
    t.join();
  }
}

struct Q8Mat {
  const std::uint8_t* data{nullptr};
  std::uint64_t rows{0};
  std::uint64_t cols{0};
  std::size_t rb{0};
};

Q8Mat AsQ8(const core::GgufTensorInfo* info) {
  Q8Mat m;
  m.data = static_cast<const std::uint8_t*>(info->data);
  m.cols = info->dimensions[0];
  m.rows = info->dimensions[1];
  m.rb = static_cast<std::size_t>(m.cols / 32) * 34;
  return m;
}

void HostGemvQ8(const Q8Mat& m, const float* x, float* y) {
  ParFor(static_cast<std::int64_t>(m.rows),
         [&](std::int64_t a, std::int64_t b) {
           std::vector<float> buf(static_cast<std::size_t>(m.cols));
           for (std::int64_t i = a; i < b; ++i) {
             superroc::quant::DequantizeQ8_0(m.data + i * m.rb, buf.data(),
                                             static_cast<std::size_t>(m.cols));
             double sum = 0.0;
             for (std::uint64_t k = 0; k < m.cols; ++k) {
               sum += static_cast<double>(buf[k]) * x[k];
             }
             y[i] = static_cast<float>(sum);
           }
         });
}

void HostEmbedRow(const Q8Mat& m, std::uint32_t token, float* out) {
  superroc::quant::DequantizeQ8_0(m.data + token * m.rb, out,
                                  static_cast<std::size_t>(m.cols));
}

void HostRms(const float* x, const float* w, float* out, int n) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) {
    ss += static_cast<double>(x[i]) * x[i];
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / n + 1e-5));
  for (int i = 0; i < n; ++i) {
    out[i] = x[i] * inv * w[i];
  }
}

void HostRope64(const float* x, float pos, float theta, float* y) {
  for (int pair = 0; pair < 32; ++pair) {
    const float freq =
        std::pow(theta, -2.0f * static_cast<float>(pair) / 64.0f);
    const float angle = pos * freq;
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float x0 = x[2 * pair];
    const float x1 = x[2 * pair + 1];
    y[2 * pair] = x0 * c - x1 * s;
    y[2 * pair + 1] = x1 * c + x0 * s;
  }
}

void HostQueryRow(const Q8Mat& kb, const float* q, float pos, float theta,
                  int head, float* out) {
  std::vector<float> buf(kb.cols);
  for (std::uint64_t l = 0; l < 512; ++l) {
    const std::uint8_t* row =
        kb.data + (static_cast<std::size_t>(head) * 512 + l) * kb.rb;
    superroc::quant::DequantizeQ8_0(row, buf.data(),
                                    static_cast<std::size_t>(kb.cols));
    double sum = 0.0;
    for (std::uint64_t k = 0; k < 192; ++k) {
      sum += static_cast<double>(buf[k]) * q[k];
    }
    out[l] = static_cast<float>(sum);
  }
  HostRope64(q + 192, pos, theta, out + 512);
}

void HostCacheRow(const float* kv_a, const float* norm, float pos, float theta,
                  float* out) {
  HostRms(kv_a, norm, out, 512);
  HostRope64(kv_a + 512, pos, theta, out + 512);
  for (int i = 0; i < 576; ++i) {
    out[i] = __half2float(__float2half_rn(out[i]));
  }
}

void HostValueRow(const Q8Mat& vb, const float* lat, const float* gate,
                  int head, float* out) {
  std::vector<float> buf(vb.cols);
  for (std::uint64_t v = 0; v < 256; ++v) {
    const std::uint8_t* row =
        vb.data + (static_cast<std::size_t>(head) * 256 + v) * vb.rb;
    superroc::quant::DequantizeQ8_0(row, buf.data(),
                                    static_cast<std::size_t>(vb.cols));
    double sum = 0.0;
    for (std::uint64_t l = 0; l < 512; ++l) {
      sum += static_cast<double>(buf[l]) * lat[l];
    }
    const float g = gate[v];
    out[v] = static_cast<float>((1.0f / (1.0f + std::exp(-g))) * sum);
  }
}

void HostAttendB(const float* query, const std::vector<__half>& cache,
                 const float* sinks, const std::int32_t* list, std::uint32_t n,
                 std::uint32_t start, std::uint32_t tokens, bool no_local,
                 float* lat) {
  constexpr std::uint32_t kRow = 576;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const std::uint32_t n_slots = list != nullptr ? n + t + 1 : start + t + 1;
    const std::uint32_t keep =
        no_local ? (list != nullptr ? n : start) : n_slots;
    for (std::uint32_t h = 0; h < 32; ++h) {
      const float* qrow = query + (static_cast<std::size_t>(t) * 32 + h) * kRow;
      double mx = sinks[h];
      std::vector<double> scores;
      std::vector<std::int32_t> live;
      for (std::uint32_t s = 0; s < keep; ++s) {
        const std::int32_t r =
            list != nullptr
                ? (s < n ? list[s] : static_cast<std::int32_t>(start + (s - n)))
                : static_cast<std::int32_t>(s);
        if (r < 0 || r > static_cast<std::int32_t>(start + t)) {
          continue;
        }
        double dot = 0.0;
        const __half* crow = cache.data() + static_cast<std::size_t>(r) * kRow;
        for (std::uint32_t d = 0; d < kRow; ++d) {
          dot += static_cast<double>(qrow[d]) * __half2float(crow[d]);
        }
        scores.push_back(dot / 16.0);
        live.push_back(r);
        mx = std::max(mx, scores.back());
      }
      double den = std::exp(static_cast<double>(sinks[h]) - mx);
      for (double s : scores) {
        den += std::exp(s - mx);
      }
      float* out = lat + (static_cast<std::size_t>(t) * 32 + h) * 512;
      for (std::uint32_t l = 0; l < 512; ++l) {
        double acc = 0.0;
        for (std::size_t i = 0; i < live.size(); ++i) {
          acc +=
              std::exp(scores[i] - mx) / den *
              __half2float(cache[static_cast<std::size_t>(live[i]) * kRow + l]);
        }
        out[l] = static_cast<float>(acc);
      }
    }
  }
}

enum class Fault { kNone, kNoLocal, kGate1Slot2, kScale0 };

struct HostCtx {
  const core::GgufReader* reader{nullptr};
  Q8Mat embed;
  Q8Mat output;
  std::vector<__half> cache[5];
  std::vector<float> hidden;
  float scales[7]{};
  float theta{1e7f};
};

const core::GgufTensorInfo* Need(const core::GgufReader& r,
                                 const std::string& n, bool* ok) {
  const auto* info = r.FindTensor(n);
  if (info == nullptr) {
    std::printf("host model misses %s\n", n.c_str());
    *ok = false;
  }
  return info;
}

bool HostPropose(const HostCtx& ctx, std::uint32_t anchor, std::uint32_t slots,
                 std::uint32_t pos, const std::int32_t* list, Fault fault,
                 std::vector<std::int32_t>* drafts,
                 std::vector<float>* confidence, std::vector<float>* top_gap) {
  bool ok = true;
  const core::GgufReader& r = *ctx.reader;
  const std::string p = "";
  const auto T = [&](const std::string& n) { return Need(r, p + n, &ok); };
  std::vector<const core::GgufTensorInfo*> ft(6);
  ft[0] = T("dfly_fusion_enorm.weight");
  ft[1] = T("dfly_fusion_hnorm.weight");
  ft[2] = T("dfly_fusion_gate.weight");
  ft[3] = T("dfly_fusion_gate1.weight");
  ft[4] = T("dfly_fusion_gate2.weight");
  ft[5] = T("dfly_fusion_eh.weight");
  const auto* c_enorm = T("dfly_correction_enorm.weight");
  const auto* c_hnorm = T("dfly_correction_hnorm.weight");
  const auto* c_gate = T("dfly_correction_gate.weight");
  const auto* c_up = T("dfly_correction_up.weight");
  const auto* c_down = T("dfly_correction_down.weight");
  const auto* c_out = T("dfly_correction_out.weight");
  const auto* c_w = T("dfly_confidence.weight");
  const auto* c_b = T("dfly_confidence.bias");
  const auto* o_norm = T("output_norm.weight");
  if (!ok) {
    return false;
  }
  const float* fenorm = static_cast<const float*>(ft[0]->data);
  const float* fhnorm = static_cast<const float*>(ft[1]->data);
  const float* fgate = static_cast<const float*>(ft[2]->data);
  const float* fgate1 = static_cast<const float*>(ft[3]->data);
  const float* fgate2 = static_cast<const float*>(ft[4]->data);
  const Q8Mat feh = AsQ8(ft[5]);

  std::vector<float> e(slots * 3072);
  for (std::uint32_t j = 0; j < slots; ++j) {
    HostEmbedRow(ctx.embed, j == 0 ? anchor : 120009, e.data() + j * 3072);
  }
  std::vector<float> pair(6144);
  HostRms(e.data(), fenorm, pair.data(), 3072);
  HostRms(ctx.hidden.data(), fhnorm, pair.data() + 3072, 3072);
  std::vector<float> f(3072);
  HostGemvQ8(feh, pair.data(), f.data());
  std::vector<float> x(slots * 3072);
  for (std::uint32_t j = 0; j < slots; ++j) {
    const float* g = j == 0   ? fgate
                     : j == 1 ? fgate1
                     : (j == 2 && fault != Fault::kGate1Slot2)
                         ? fgate2
                         : (j == 2 ? fgate1 : nullptr);
    for (int i = 0; i < 3072; ++i) {
      float v = e[j * 3072 + i];
      if (g != nullptr) {
        v += f[i] * g[i];
      }
      x[j * 3072 + i] = v;
    }
  }
  std::vector<__half> cache[5];
  for (int l = 0; l < 5; ++l) {
    cache[l] = ctx.cache[l];
  }
  std::vector<float> a(slots * 3072), qa(slots * 1024), qr(slots * 1024);
  std::vector<float> ka(slots * 576), q(slots * 32 * 256);
  std::vector<float> query(slots * 32 * 576), lat(slots * 32 * 512);
  std::vector<float> g(slots * 32 * 256), o(slots * 32 * 256);
  std::vector<float> u(slots * 3072), tmp(slots * 3072);
  std::vector<float> w0(slots * 9216), w1(slots * 9216);
  for (int l = 0; l < 5; ++l) {
    const std::string blk = "blk." + std::to_string(l) + ".";
    const auto* an = T(blk + "attn_norm.weight");
    const auto* sinks = T(blk + "attn_sinks.weight");
    const auto* q_a = T(blk + "attn_q_a.weight");
    const auto* q_an = T(blk + "attn_q_a_norm.weight");
    const auto* q_b = T(blk + "attn_q_b.weight");
    const auto* kv_a = T(blk + "attn_kv_a_mqa.weight");
    const auto* kv_an = T(blk + "attn_kv_a_norm.weight");
    const auto* k_b = T(blk + "attn_k_b.weight");
    const auto* v_b = T(blk + "attn_v_b.weight");
    const auto* ag = T(blk + "attn_gate.weight");
    const auto* ao = T(blk + "attn_output.weight");
    const auto* pan = T(blk + "post_attention_norm.weight");
    const auto* fn = T(blk + "ffn_norm.weight");
    const auto* fg = T(blk + "ffn_gate.weight");
    const auto* fu = T(blk + "ffn_up.weight");
    const auto* fd = T(blk + "ffn_down.weight");
    if (!ok) {
      return false;
    }
    const Q8Mat m_qa = AsQ8(q_a);
    const Q8Mat m_kva = AsQ8(kv_a);
    const Q8Mat m_qb = AsQ8(q_b);
    const Q8Mat m_kb = AsQ8(k_b);
    const Q8Mat m_vb = AsQ8(v_b);
    const Q8Mat m_ag = AsQ8(ag);
    const Q8Mat m_ao = AsQ8(ao);
    const Q8Mat m_fg = AsQ8(fg);
    const Q8Mat m_fu = AsQ8(fu);
    const Q8Mat m_fd = AsQ8(fd);
    for (std::uint32_t j = 0; j < slots; ++j) {
      HostRms(x.data() + j * 3072, static_cast<const float*>(an->data),
              a.data() + j * 3072, 3072);
      HostGemvQ8(m_qa, a.data() + j * 3072, qa.data() + j * 1024);
      HostGemvQ8(m_kva, a.data() + j * 3072, ka.data() + j * 576);
    }
    for (std::uint32_t j = 0; j < slots; ++j) {
      HostRms(qa.data() + j * 1024, static_cast<const float*>(q_an->data),
              qr.data() + j * 1024, 1024);
      HostGemvQ8(m_qb, qr.data() + j * 1024, q.data() + j * 32 * 256);
    }
    for (std::uint32_t j = 0; j < slots; ++j) {
      const float pj = static_cast<float>(pos + j);
      for (int h = 0; h < 32; ++h) {
        HostQueryRow(m_kb, q.data() + (j * 32 + h) * 256, pj, ctx.theta, h,
                     query.data() + (j * 32 + h) * 576);
      }
      std::vector<float> row(576);
      HostCacheRow(ka.data() + j * 576, static_cast<const float*>(kv_an->data),
                   pj, ctx.theta, row.data());
      for (int i = 0; i < 576; ++i) {
        cache[l][(pos + j) * 576 + i] = __float2half_rn(row[i]);
      }
    }
    {
      std::vector<float> qhalf(query.size());
      for (std::size_t i = 0; i < query.size(); ++i) {
        qhalf[i] = __half2float(__float2half_rn(query[i]));
      }
      HostAttendB(qhalf.data(), cache[l],
                  static_cast<const float*>(sinks->data), list,
                  list != nullptr ? 2048 : 0, pos, slots,
                  fault == Fault::kNoLocal, lat.data());
    }
    for (std::uint32_t j = 0; j < slots; ++j) {
      HostGemvQ8(m_ag, a.data() + j * 3072, g.data() + j * 32 * 256);
      for (int h = 0; h < 32; ++h) {
        HostValueRow(m_vb, lat.data() + (j * 32 + h) * 512,
                     g.data() + (j * 32 + h) * 256, h,
                     o.data() + (j * 32 + h) * 256);
      }
      HostGemvQ8(m_ao, o.data() + j * 32 * 256, u.data() + j * 3072);
      HostRms(u.data() + j * 3072, static_cast<const float*>(pan->data),
              tmp.data() + j * 3072, 3072);
      for (int i = 0; i < 3072; ++i) {
        x[j * 3072 + i] += tmp[j * 3072 + i];
      }
      HostRms(x.data() + j * 3072, static_cast<const float*>(fn->data),
              a.data() + j * 3072, 3072);
      HostGemvQ8(m_fg, a.data() + j * 3072, w0.data() + j * 9216);
      HostGemvQ8(m_fu, a.data() + j * 3072, w1.data() + j * 9216);
      for (int i = 0; i < 9216; ++i) {
        const float gg = w0[j * 9216 + i];
        w0[j * 9216 + i] = (gg / (1.0f + std::exp(-gg))) * w1[j * 9216 + i];
      }
      HostGemvQ8(m_fd, w0.data() + j * 9216, u.data() + j * 3072);
      for (int i = 0; i < 3072; ++i) {
        x[j * 3072 + i] += u[j * 3072 + i];
      }
    }
  }
  std::vector<float> h(slots * 3072);
  for (std::uint32_t j = 0; j < slots; ++j) {
    HostRms(x.data() + j * 3072, static_cast<const float*>(o_norm->data),
            h.data() + j * 3072, 3072);
  }
  std::vector<float> base(slots * 120832);
  for (std::uint32_t j = 0; j < slots; ++j) {
    ParFor(120832, [&](std::int64_t a0, std::int64_t b0) {
      std::vector<float> buf(3072);
      const std::size_t rb = static_cast<std::size_t>(3072 / 32) * 34;
      for (std::int64_t i = a0; i < b0; ++i) {
        superroc::quant::DequantizeQ8_0(ctx.output.data + i * rb, buf.data(),
                                        3072);
        double sum = 0.0;
        for (int k = 0; k < 3072; ++k) {
          sum += static_cast<double>(buf[k]) * h[j * 3072 + k];
        }
        base[j * 120832 + i] = static_cast<float>(sum);
      }
    });
  }
  const float* chn = static_cast<const float*>(c_hnorm->data);
  const float* cen = static_cast<const float*>(c_enorm->data);
  const Q8Mat m_cg = AsQ8(c_gate);
  const Q8Mat m_cu = AsQ8(c_up);
  const Q8Mat m_cd = AsQ8(c_down);
  const Q8Mat m_co = AsQ8(c_out);
  const float* cwv = static_cast<const float*>(c_w->data);
  const float cbv = static_cast<const float*>(c_b->data)[0];
  drafts->assign(slots, -1);
  confidence->assign(slots, 0.0f);
  top_gap->assign(slots, 0.0f);
  std::vector<float> prev(3072), c6(6144), cg(3072), cu(3072), dd(128);
  std::vector<float> corr(120832);
  for (std::uint32_t j = 0; j < slots; ++j) {
    if (j == 0) {
      HostEmbedRow(ctx.embed, anchor, prev.data());
    } else {
      HostEmbedRow(ctx.embed, static_cast<std::uint32_t>((*drafts)[j - 1]),
                   prev.data());
    }
    HostRms(h.data() + j * 3072, chn, c6.data(), 3072);
    HostRms(prev.data(), cen, c6.data() + 3072, 3072);
    HostGemvQ8(m_cg, c6.data(), cg.data());
    HostGemvQ8(m_cu, c6.data(), cu.data());
    for (int i = 0; i < 3072; ++i) {
      cg[i] = (cg[i] / (1.0f + std::exp(-cg[i]))) * cu[i];
    }
    HostGemvQ8(m_cd, cg.data(), dd.data());
    HostGemvQ8(m_co, dd.data(), corr.data());
    const float sc = fault == Fault::kScale0 ? ctx.scales[0] : ctx.scales[j];
    double best = -1e300;
    double second = -1e300;
    std::int32_t want = -1;
    for (std::uint32_t i = 0; i < 120832; ++i) {
      const double v = static_cast<double>(base[j * 120832 + i]) +
                       static_cast<double>(corr[i]) * sc;
      if (v > best) {
        second = best;
        best = v;
        want = static_cast<std::int32_t>(i);
      } else if (v > second) {
        second = v;
      }
    }
    (*drafts)[j] = want;
    {
      // Relative gap of the two largest logits: a draft may differ only
      // where this is below 1e-3.
      const double size = std::max(std::fabs(best), std::fabs(second));
      (*top_gap)[j] =
          size > 0.0 ? static_cast<float>((best - second) / size) : 0.0f;
    }
    double sum = 0.0;
    for (int k = 0; k < 3200; ++k) {
      sum += static_cast<double>(cwv[k]) *
             (k < 3072 ? h[j * 3072 + k] : dd[k - 3072]);
    }
    (*confidence)[j] = static_cast<float>(1.0 / (1.0 + std::exp(-(sum + cbv))));
  }
  return ok;
}

bool PartB(const char* path) {
  bool ok = true;
  std::string error;
  auto reader = core::GgufReader::OpenFile(path, &error);
  if (reader == nullptr) {
    std::printf("dfly file open failed: %s\n", error.c_str());
    return false;
  }
  // Stand-in target: seeded randoms, built on the host, uploaded once.
  std::uint32_t rng = 0xD711U;
  constexpr std::uint32_t kV = 120832;
  constexpr std::uint32_t kCacheRows = 5010;
  const std::size_t q8rb = static_cast<std::size_t>(3072 / 32) * 34;
  std::vector<std::uint8_t> embed_host(static_cast<std::size_t>(kV) * q8rb);
  std::vector<std::uint8_t> output_host(static_cast<std::size_t>(kV) * q8rb);
  {
    std::vector<float> row(3072);
    for (std::uint32_t i = 0; i < kV; ++i) {
      for (float& v : row) {
        v = 0.02f * (static_cast<float>(
                         static_cast<int>(NextRandom(&rng) & 0xFFFFU) - 32768) /
                     32768.0F);
      }
      quantize_row_q8_0_ref(
          row.data(),
          reinterpret_cast<block_q8_0*>(embed_host.data() + i * q8rb), 3072);
      for (float& v : row) {
        v = 0.02f * (static_cast<float>(
                         static_cast<int>(NextRandom(&rng) & 0xFFFFU) - 32768) /
                     32768.0F);
      }
      quantize_row_q8_0_ref(
          row.data(),
          reinterpret_cast<block_q8_0*>(output_host.data() + i * q8rb), 3072);
    }
  }
  HipBuffer<std::uint8_t> d_embed(embed_host.size());
  HipBuffer<std::uint8_t> d_output(output_host.size());
  CheckHip(hipMemcpy(d_embed.get(), embed_host.data(), d_embed.bytes(),
                     hipMemcpyHostToDevice),
           "embed up");
  CheckHip(hipMemcpy(d_output.get(), output_host.data(), d_output.bytes(),
                     hipMemcpyHostToDevice),
           "output up");
  HipBuffer<__half> d_cache[5] = {
      HipBuffer<__half>(static_cast<std::size_t>(kCacheRows) * 576),
      HipBuffer<__half>(static_cast<std::size_t>(kCacheRows) * 576),
      HipBuffer<__half>(static_cast<std::size_t>(kCacheRows) * 576),
      HipBuffer<__half>(static_cast<std::size_t>(kCacheRows) * 576),
      HipBuffer<__half>(static_cast<std::size_t>(kCacheRows) * 576)};
  HostCtx ctx;
  ctx.reader = reader.get();
  ctx.embed.data = embed_host.data();
  ctx.embed.rows = kV;
  ctx.embed.cols = 3072;
  ctx.embed.rb = q8rb;
  ctx.output.data = output_host.data();
  ctx.output.rows = kV;
  ctx.output.cols = 3072;
  ctx.output.rb = q8rb;
  ctx.hidden = MakeValues(3072, 0x1D0U, 1.0f);
  {
    std::vector<float> row(576);
    for (int l = 0; l < 5; ++l) {
      ctx.cache[l].assign(static_cast<std::size_t>(kCacheRows) * 576,
                          __float2half_rn(0.0f));
      for (std::uint32_t i = 0; i < kCacheRows; ++i) {
        for (float& v : row) {
          v = (static_cast<float>(static_cast<int>(NextRandom(&rng) & 0xFFFFU) -
                                  32768) /
               32768.0F);
        }
        for (int k = 0; k < 576; ++k) {
          ctx.cache[l][i * 576 + k] = __float2half_rn(row[k]);
        }
      }
      CheckHip(
          hipMemcpy(d_cache[l].get(), ctx.cache[l].data(),
                    static_cast<std::size_t>(kCacheRows) * 576 * sizeof(__half),
                    hipMemcpyHostToDevice),
          "cache up");
    }
  }
  HipBuffer<float> d_hidden(3072);
  CheckHip(hipMemcpy(d_hidden.get(), ctx.hidden.data(), 3072 * sizeof(float),
                     hipMemcpyHostToDevice),
           "hidden up");
  // Sorted list of 2048 distinct rows below 5000.
  std::vector<std::int32_t> hlist;
  {
    std::vector<std::uint8_t> taken(5000, 0);
    while (hlist.size() < 2048) {
      const std::int32_t r = static_cast<std::int32_t>(NextRandom(&rng) % 5000);
      if (!taken[r]) {
        taken[r] = 1;
        hlist.push_back(r);
      }
    }
    std::sort(hlist.begin(), hlist.end());
  }
  HipBuffer<std::int32_t> d_list(2048);
  HipBuffer<std::int32_t> d_count(1);
  CheckHip(hipMemcpy(d_list.get(), hlist.data(), 2048 * sizeof(std::int32_t),
                     hipMemcpyHostToDevice),
           "list up");
  const std::int32_t cnt = 2048;
  CheckHip(hipMemcpy(d_count.get(), &cnt, sizeof(cnt), hipMemcpyHostToDevice),
           "count up");
  {
    const auto* sc = reader->FindTensor("dfly_correction_scale.weight");
    if (sc == nullptr) {
      std::printf("host model misses correction scales\n");
      return false;
    }
    std::memcpy(ctx.scales, sc->data, sizeof(ctx.scales));
  }

  hdfly::DflyTarget target{core::GgmlType::kQ8_0, d_embed.get(),
                           core::GgmlType::kQ8_0, d_output.get(), 1e7f};
  auto drafter = hdfly::Hy4Drafter::Load(path, target, &error);
  if (drafter == nullptr) {
    std::printf("dfly load failed: %s\n", error.c_str());
    return false;
  }
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreate(&stream), "stream");
  const std::uint32_t anchor = 1000;
  struct Case {
    std::uint32_t slots;
    std::uint32_t pos;
    bool listed;
  };
  const Case cases[] = {{7, 700, false},
                        {7, 5000, true},
                        {1, 700, false},
                        {1, 5000, true},
                        {7, 700, true}};
  for (const Case& c : cases) {
    for (int l = 0; l < 5; ++l) {
      CheckHip(hipMemcpy(d_cache[l].get(), ctx.cache[l].data(),
                         ctx.cache[l].size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "cache refresh");
    }
    hdfly::DflyView view;
    view.stream = stream;
    view.hidden = d_hidden.get();
    for (int l = 0; l < 5; ++l) {
      view.rows[l] = d_cache[l].get();
      view.list[l] = c.listed ? d_list.get() : nullptr;
      view.count[l] = c.listed ? d_count.get() : nullptr;
    }
    view.position = c.pos;
    std::vector<std::int32_t> dev_d(c.slots, -1);
    std::vector<float> dev_c(c.slots, 0.0f);
    if (!drafter->Propose(view, anchor, c.slots, dev_d.data(), dev_c.data(),
                          &error)) {
      std::printf("dfly propose failed slots=%u pos=%u: %s\n", c.slots, c.pos,
                  error.c_str());
      ok = false;
      continue;
    }
    std::vector<std::int32_t> host_d;
    std::vector<float> host_c;
    std::vector<float> gap;
    if (!HostPropose(ctx, anchor, c.slots, c.pos,
                     c.listed ? hlist.data() : nullptr, Fault::kNone, &host_d,
                     &host_c, &gap)) {
      ok = false;
      continue;
    }
    bool match = true;
    std::uint32_t bad_slot = 0;
    bool tie_stop = false;
    for (std::uint32_t j = 0; j < c.slots; ++j) {
      if (dev_d[j] != host_d[j]) {
        match = false;
        bad_slot = j;
        // A draft may differ only where the host's two largest logits are
        // closer than 1e-3 of their size; later slots are not compared.
        tie_stop = gap[j] < 1e-3f;
        break;
      }
    }
    const std::uint32_t compared = tie_stop ? bad_slot : c.slots;
    double cerr = 0.0;
    for (std::uint32_t j = 0; j < compared; ++j) {
      cerr = std::max(
          cerr, OrInf(std::fabs(static_cast<double>(dev_c[j] - host_c[j]))));
    }
    const char* kind = c.listed ? "list" : "plain";
    if (tie_stop) {
      std::printf(
          "dfly file slots=%u pos=%u %s tie at slot %u (gap %.3e), later slots "
          "not compared\n",
          c.slots, c.pos, kind, bad_slot, gap[bad_slot]);
      continue;
    }
    if (!match) {
      std::printf(
          "dfly file slots=%u pos=%u %s MISMATCH slot %u dev %d host %d gap "
          "%.3e conf %.4f\n",
          c.slots, c.pos, kind, bad_slot, dev_d[bad_slot], host_d[bad_slot],
          gap[bad_slot], cerr);
      ok = false;
      continue;
    }
    if (cerr > 0.01) {
      std::printf(
          "dfly file slots=%u pos=%u %s MISMATCH drafts match conf %.4f\n",
          c.slots, c.pos, kind, cerr);
      ok = false;
      continue;
    }
    std::printf("dfly file slots=%u pos=%u %s drafts ok conf %.4f\n", c.slots,
                c.pos, kind, cerr);
  }
  // Planted faults, one after the other: each must FAIL, then it is taken
  // back by running the next case from the clean model again.
  const struct {
    Fault fault;
    const char* name;
  } faults[] = {{Fault::kNoLocal, "no-local-rows"},
                {Fault::kGate1Slot2, "gate1-slot2"},
                {Fault::kScale0, "scale0-all"}};
  for (const auto& fl : faults) {
    hdfly::DflyView view;
    view.stream = stream;
    view.hidden = d_hidden.get();
    for (int l = 0; l < 5; ++l) {
      view.rows[l] = d_cache[l].get();
      view.list[l] = nullptr;
      view.count[l] = nullptr;
    }
    view.position = 700;
    std::vector<std::int32_t> dev_d(7, -1);
    std::vector<float> dev_c(7, 0.0f);
    if (!drafter->Propose(view, anchor, 7, dev_d.data(), dev_c.data(),
                          &error)) {
      std::printf("dfly fault %s propose failed: %s\n", fl.name, error.c_str());
      ok = false;
      continue;
    }
    std::vector<std::int32_t> host_d;
    std::vector<float> host_c;
    std::vector<float> gap;
    if (!HostPropose(ctx, anchor, 7, 700, nullptr, fl.fault, &host_d, &host_c,
                     &gap)) {
      ok = false;
      continue;
    }
    bool differ = false;
    int first = -1;
    double maxc = 0.0;
    for (int j = 0; j < 7; ++j) {
      if (dev_d[j] != host_d[j]) {
        differ = true;
        if (first < 0) {
          first = j;
        }
      }
      maxc = std::max(
          maxc, OrInf(std::fabs(static_cast<double>(dev_c[j] - host_c[j]))));
      // Faults must move the needle past baseline noise (about 2e-4 here);
      // 1e-3 catches even the quiet gate1-slot2 swap.
      if (maxc > 0.001) {
        differ = true;
      }
    }
    if (differ) {
      std::printf(
          "dfly fault %s: FAIL as required (first slot %d maxconf %.4f)\n",
          fl.name, first, maxc);
    } else {
      std::printf("dfly fault %s NOT detected (maxconf %.4f)\n", fl.name, maxc);
      ok = false;
    }
  }
  // Step 7: median of 20 Propose calls after 3 warm ones, at position 700.
  for (std::uint32_t slots : {7u, 4u, 1u}) {
    hdfly::DflyView view;
    view.stream = stream;
    view.hidden = d_hidden.get();
    for (int l = 0; l < 5; ++l) {
      view.rows[l] = d_cache[l].get();
      view.list[l] = nullptr;
      view.count[l] = nullptr;
    }
    view.position = 700;
    std::vector<std::int32_t> dev_d(slots, -1);
    std::vector<float> dev_c(slots, 0.0f);
    for (int w = 0; w < 3; ++w) {
      if (!drafter->Propose(view, anchor, slots, dev_d.data(), dev_c.data(),
                            &error)) {
        std::printf("dfly time warmup failed: %s\n", error.c_str());
        ok = false;
      }
    }
    std::vector<double> ms;
    for (int r = 0; r < 20; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      if (!drafter->Propose(view, anchor, slots, dev_d.data(), dev_c.data(),
                            &error)) {
        std::printf("dfly time call failed: %s\n", error.c_str());
        ok = false;
        break;
      }
      const auto t1 = std::chrono::steady_clock::now();
      ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    if (!ms.empty()) {
      std::sort(ms.begin(), ms.end());
      const double median = (ms[9] + ms[10]) / 2.0;
      std::printf("dfly time slots=%u median %.2f ms\n", slots, median);
    }
  }
  CheckHip(hipStreamDestroy(stream), "stream destroy");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  bool ok = true;
  bool sel_attend = false;
  bool sel_pair = false;
  bool sel_fuse = false;
  bool sel_pick = false;
  bool sel_file = false;
  for (int i = 1; i < argc; ++i) {
    EachPiece(argv[i], [&](const char* piece) {
      if (std::strcmp(piece, "attend") == 0) {
        sel_attend = true;
      } else if (std::strcmp(piece, "pair") == 0) {
        sel_pair = true;
      } else if (std::strcmp(piece, "fuse") == 0) {
        sel_fuse = true;
      } else if (std::strcmp(piece, "pick") == 0) {
        sel_pick = true;
      } else if (std::strcmp(piece, "file") == 0) {
        sel_file = true;
      }
    });
  }
  const bool all =
      !sel_attend && !sel_pair && !sel_fuse && !sel_pick && !sel_file;
  if (all || sel_attend) {
    PrintAttendBuffers("list", 2064, true, 2048, 2049, 7);
    double worst = 0.0;
    const std::uint32_t ns[] = {1, 511, 512, 513, 2047, 2048};
    const std::uint32_t toks[] = {1, 2, 7};
    for (std::uint32_t n : ns) {
      for (std::uint32_t t : toks) {
        ok = RunAttendList(n, t, &worst) && ok;
      }
    }
    std::printf(
        "dfly attend list n=1,511,512,513,2047,2048 tokens=1,2,7 worst %.3e\n",
        worst);
    PrintAttendBuffers("plain", 2048, false, 0, 2041, 7);
    {
      double pworst = 0.0;
      const std::uint32_t starts[] = {0, 1, 15, 16, 600, 2041};
      const std::uint32_t ptoks[] = {1, 2, 7};
      for (std::uint32_t s : starts) {
        for (std::uint32_t t : ptoks) {
          ok = RunAttendPlain(s, t, &pworst) && ok;
        }
      }
      std::printf(
          "dfly attend plain start=0,1,15,16,600,2041 tokens=1,2,7 worst "
          "%.3e\n",
          pworst);
    }
  }
  if (all || sel_pair) {
    double pair_err = 0.0;
    bool pair_guard = false;
    ok = TestPair(&pair_err, &pair_guard) && ok;
    std::printf("dfly pair rel %.3e guard %d in 12288B out 24576B\n", pair_err,
                pair_guard ? 1 : 0);
  }
  if (all || sel_fuse) {
    double fuse_err = 0.0;
    bool fuse_guard = false;
    ok = TestFuse(&fuse_err, &fuse_guard) && ok;
    std::printf("dfly fuse rel %.3e guard %d in 86016B out 86016B\n", fuse_err,
                fuse_guard ? 1 : 0);
  }
  if (all || sel_pick) {
    std::int32_t id = -1;
    float conf = 0.0f;
    bool tie = false;
    bool guard = false;
    ok = TestPickF32(&id, &conf, &tie, &guard) && ok;
    std::printf(
        "dfly pick id %d conf %.6f tie %d guard %d base 483328B maxidx 120831 "
        "scratch 1024B\n",
        id, conf, tie ? 1 : 0, guard ? 1 : 0);
  }
  if (all || sel_file) {
    bool fallback = false;
    const char* file = FileArg(argc, argv, &fallback);
    if (file == nullptr || *file == '\0') {
      std::printf("dfly file part left out\n");
    } else {
      if (fallback) {
        std::printf("dfly file fallback %s\n", file);
      }
      ok = PartB(file) && ok;
    }
  }
  std::printf("dfly test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
