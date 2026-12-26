// Hyper-connection kernels against their formulas, computed on the host with
// double accumulators. Two shapes: the model's 3,072-wide rows (the vector
// path) and a narrow row that takes the generic path.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/glue.hpp"
#include "src/models/nemochonk/kernels/rocm/hc.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace nc = superroc::models::nemochonk::rocm;
namespace {

constexpr float kEps = 1e-5f;  // CONTRACT §1 layer_norm_rms_epsilon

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
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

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

/// Largest element error over the reference row's own magnitude.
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

std::vector<float> CpuRead(const std::vector<float>& x,
                           const std::vector<float>& w,
                           const std::vector<float>& g, std::uint32_t tokens,
                           std::uint32_t hidden) {
  std::vector<float> out(static_cast<std::size_t>(tokens) * hidden);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float* xt = x.data() + static_cast<std::size_t>(t) * 3 * hidden;
    double ss = 0.0;
    std::vector<double> mixed(hidden);
    for (std::uint32_t i = 0; i < hidden; ++i) {
      mixed[i] = static_cast<double>(w[0]) * xt[i] +
                 static_cast<double>(w[1]) * xt[hidden + i] +
                 static_cast<double>(w[2]) * xt[2 * hidden + i];
      ss += mixed[i] * mixed[i];
    }
    const double scale = 1.0 / std::sqrt(ss / hidden + kEps);
    for (std::uint32_t i = 0; i < hidden; ++i) {
      out[static_cast<std::size_t>(t) * hidden + i] =
          static_cast<float>(mixed[i] * scale * g[i]);
    }
  }
  return out;
}

std::vector<float> CpuWrite(const std::vector<float>& x,
                            const std::vector<float>& mix,
                            const std::vector<float>& w,
                            const std::vector<float>& u, std::uint32_t tokens,
                            std::uint32_t hidden) {
  std::vector<float> out(x.size());
  for (std::uint32_t t = 0; t < tokens; ++t) {
    const float* xt = x.data() + static_cast<std::size_t>(t) * 3 * hidden;
    const float* ut = u.data() + static_cast<std::size_t>(t) * hidden;
    float* ot = out.data() + static_cast<std::size_t>(t) * 3 * hidden;
    for (std::uint32_t i = 0; i < hidden; ++i) {
      for (std::uint32_t s = 0; s < 3; ++s) {
        double v = static_cast<double>(w[s]) * ut[i];
        for (std::uint32_t k = 0; k < 3; ++k) {
          v += static_cast<double>(mix[s * 3 + k]) * xt[k * hidden + i];
        }
        ot[s * hidden + i] = static_cast<float>(v);
      }
    }
  }
  return out;
}

bool RunCase(std::uint32_t hidden, std::uint32_t tokens, std::uint32_t seed,
             double tolerance) {
  const std::size_t n = static_cast<std::size_t>(tokens) * 3 * hidden;
  const std::vector<float> x = MakeValues(n, seed, 1.0f);
  const std::vector<float> w0 = MakeValues(3, seed + 1, 1.0f);
  const std::vector<float> w1 = MakeValues(3, seed + 2, 1.0f);
  const std::vector<float> g0 = MakeValues(hidden, seed + 3, 1.0f);
  const std::vector<float> g1 = MakeValues(hidden, seed + 4, 1.0f);
  const std::vector<float> u =
      MakeValues(static_cast<std::size_t>(tokens) * hidden, seed + 5, 1.0f);
  const std::vector<float> mix = MakeValues(9, seed + 6, 0.6f);

  const std::vector<float> cpu0 = CpuRead(x, w0, g0, tokens, hidden);
  const std::vector<float> cpu1 = CpuRead(x, w1, g1, tokens, hidden);
  const std::vector<float> cpu_x = CpuWrite(x, mix, w0, u, tokens, hidden);

  HipBuffer<float> dx(n);
  HipBuffer<float> dw0(3);
  HipBuffer<float> dw1(3);
  HipBuffer<float> dg0(hidden);
  HipBuffer<float> dg1(hidden);
  HipBuffer<float> du(static_cast<std::size_t>(tokens) * hidden);
  HipBuffer<float> dmix(9);
  HipBuffer<float> dout0(static_cast<std::size_t>(tokens) * hidden);
  HipBuffer<float> dout1(static_cast<std::size_t>(tokens) * hidden);
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "copy x");
  CheckHip(hipMemcpy(dw0.get(), w0.data(), dw0.bytes(), hipMemcpyHostToDevice),
           "copy w0");
  CheckHip(hipMemcpy(dw1.get(), w1.data(), dw1.bytes(), hipMemcpyHostToDevice),
           "copy w1");
  CheckHip(hipMemcpy(dg0.get(), g0.data(), dg0.bytes(), hipMemcpyHostToDevice),
           "copy g0");
  CheckHip(hipMemcpy(dg1.get(), g1.data(), dg1.bytes(), hipMemcpyHostToDevice),
           "copy g1");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "copy u");
  CheckHip(
      hipMemcpy(dmix.get(), mix.data(), dmix.bytes(), hipMemcpyHostToDevice),
      "copy mix");

  const bool ran0 = nc::HcRead(dx.get(), dw0.get(), dg0.get(), dout0.get(),
                               tokens, hidden, kEps, nullptr);
  const bool ran2 =
      nc::HcRead2(dx.get(), dw0.get(), dg0.get(), dout0.get(), dw1.get(),
                  dg1.get(), dout1.get(), tokens, hidden, kEps, nullptr);
  const bool ran_w = nc::HcWrite(dx.get(), dmix.get(), dw0.get(), du.get(),
                                 tokens, hidden, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync");

  std::vector<float> gpu0(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu1(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu_x(n);
  CheckHip(
      hipMemcpy(gpu0.data(), dout0.get(), dout0.bytes(), hipMemcpyDeviceToHost),
      "read 0");
  CheckHip(
      hipMemcpy(gpu1.data(), dout1.get(), dout1.bytes(), hipMemcpyDeviceToHost),
      "read 1");
  CheckHip(hipMemcpy(gpu_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
           "read x");

  const bool read_ok =
      MaxRelativeError(gpu0, cpu0) <= tolerance && ran0 && ran2;
  const bool write_ok = MaxRelativeError(gpu_x, cpu_x) <= tolerance && ran_w;
  std::printf(
      "hc hidden=%u tokens=%u: read rel %.3e read2 rel %.3e write rel %.3e\n",
      hidden, tokens, MaxRelativeError(gpu0, cpu0),
      MaxRelativeError(gpu1, cpu1), MaxRelativeError(gpu_x, cpu_x));
  return read_ok && write_ok;
}

/// Fused write + read against CpuRead(CpuWrite(x)): checks both the updated
/// streams and the read rows, single and paired.
bool RunFusedCase(std::uint32_t hidden, std::uint32_t tokens,
                  std::uint32_t seed, double tolerance) {
  const std::size_t n = static_cast<std::size_t>(tokens) * 3 * hidden;
  const std::vector<float> x = MakeValues(n, seed, 1.0f);
  const std::vector<float> rw0 = MakeValues(3, seed + 1, 1.0f);
  const std::vector<float> rw1 = MakeValues(3, seed + 2, 1.0f);
  const std::vector<float> inject = MakeValues(3, seed + 3, 1.0f);
  const std::vector<float> rg0 = MakeValues(hidden, seed + 4, 1.0f);
  const std::vector<float> rg1 = MakeValues(hidden, seed + 5, 1.0f);
  const std::vector<float> u =
      MakeValues(static_cast<std::size_t>(tokens) * hidden, seed + 6, 1.0f);
  const std::vector<float> mix = MakeValues(9, seed + 7, 0.6f);

  const std::vector<float> cpu_x = CpuWrite(x, mix, inject, u, tokens, hidden);
  const std::vector<float> cpu0 = CpuRead(cpu_x, rw0, rg0, tokens, hidden);
  const std::vector<float> cpu1 = CpuRead(cpu_x, rw1, rg1, tokens, hidden);

  HipBuffer<float> dx(n);
  HipBuffer<float> drw0(3);
  HipBuffer<float> drw1(3);
  HipBuffer<float> dinject(3);
  HipBuffer<float> drg0(hidden);
  HipBuffer<float> drg1(hidden);
  HipBuffer<float> du(static_cast<std::size_t>(tokens) * hidden);
  HipBuffer<float> dmix(9);
  HipBuffer<float> dout0(static_cast<std::size_t>(tokens) * hidden);
  HipBuffer<float> dout1(static_cast<std::size_t>(tokens) * hidden);
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "copy x");
  CheckHip(
      hipMemcpy(drw0.get(), rw0.data(), drw0.bytes(), hipMemcpyHostToDevice),
      "copy rw0");
  CheckHip(
      hipMemcpy(drw1.get(), rw1.data(), drw1.bytes(), hipMemcpyHostToDevice),
      "copy rw1");
  CheckHip(hipMemcpy(dinject.get(), inject.data(), dinject.bytes(),
                     hipMemcpyHostToDevice),
           "copy inject");
  CheckHip(
      hipMemcpy(drg0.get(), rg0.data(), drg0.bytes(), hipMemcpyHostToDevice),
      "copy rg0");
  CheckHip(
      hipMemcpy(drg1.get(), rg1.data(), drg1.bytes(), hipMemcpyHostToDevice),
      "copy rg1");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "copy u");
  CheckHip(
      hipMemcpy(dmix.get(), mix.data(), dmix.bytes(), hipMemcpyHostToDevice),
      "copy mix");

  // Single fused write+read; then put x back and run the paired form.
  const bool ran1 =
      nc::HcWriteRead(dx.get(), dmix.get(), dinject.get(), du.get(), drw0.get(),
                      drg0.get(), dout0.get(), tokens, hidden, kEps, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync single");
  std::vector<float> gpu0s(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu_xs(n);
  CheckHip(hipMemcpy(gpu0s.data(), dout0.get(), dout0.bytes(),
                     hipMemcpyDeviceToHost),
           "read single 0");
  CheckHip(
      hipMemcpy(gpu_xs.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
      "read single x");
  const bool ok1 = ran1 && MaxRelativeError(gpu0s, cpu0) <= tolerance &&
                   MaxRelativeError(gpu_xs, cpu_x) <= tolerance;

  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "restore x");
  const bool ran2 =
      nc::HcWriteRead2(dx.get(), dmix.get(), dinject.get(), du.get(),
                       drw0.get(), drg0.get(), dout0.get(), drw1.get(),
                       drg1.get(), dout1.get(), tokens, hidden, kEps, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync pair");

  std::vector<float> gpu0(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu1(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu_x(n);
  CheckHip(
      hipMemcpy(gpu0.data(), dout0.get(), dout0.bytes(), hipMemcpyDeviceToHost),
      "read 0");
  CheckHip(
      hipMemcpy(gpu1.data(), dout1.get(), dout1.bytes(), hipMemcpyDeviceToHost),
      "read 1");
  CheckHip(hipMemcpy(gpu_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
           "read x");

  const bool ok2 = ran2 && MaxRelativeError(gpu0, cpu0) <= tolerance &&
                   MaxRelativeError(gpu1, cpu1) <= tolerance &&
                   MaxRelativeError(gpu_x, cpu_x) <= tolerance;
  std::printf(
      "hc fused hidden=%u tokens=%u: read rel %.3e read2 rel %.3e "
      "write rel %.3e (single %.3e)\n",
      hidden, tokens, MaxRelativeError(gpu0, cpu0),
      MaxRelativeError(gpu1, cpu1), MaxRelativeError(gpu_x, cpu_x),
      MaxRelativeError(gpu0s, cpu0));
  return ok1 && ok2;
}

/// Fused write + read with the residual argument: the write must use
/// u + residual exactly as an elementwise add before CpuWrite would.
bool RunResidualCase(std::uint32_t hidden, std::uint32_t seed,
                     double tolerance) {
  const std::size_t n = 3u * hidden;
  const std::vector<float> x = MakeValues(n, seed, 1.0f);
  const std::vector<float> rw0 = MakeValues(3, seed + 1, 1.0f);
  const std::vector<float> rw1 = MakeValues(3, seed + 2, 1.0f);
  const std::vector<float> inject = MakeValues(3, seed + 3, 1.0f);
  const std::vector<float> rg0 = MakeValues(hidden, seed + 4, 1.0f);
  const std::vector<float> rg1 = MakeValues(hidden, seed + 5, 1.0f);
  const std::vector<float> u = MakeValues(hidden, seed + 6, 1.0f);
  const std::vector<float> res = MakeValues(hidden, seed + 8, 1.0f);
  const std::vector<float> mix = MakeValues(9, seed + 7, 0.6f);
  std::vector<float> ueff(hidden);
  for (std::uint32_t i = 0; i < hidden; ++i) {
    ueff[i] = u[i] + res[i];
  }
  const std::vector<float> cpu_x = CpuWrite(x, mix, inject, ueff, 1, hidden);
  const std::vector<float> cpu0 = CpuRead(cpu_x, rw0, rg0, 1, hidden);
  const std::vector<float> cpu1 = CpuRead(cpu_x, rw1, rg1, 1, hidden);

  HipBuffer<float> dx(n);
  HipBuffer<float> drw0(3);
  HipBuffer<float> drw1(3);
  HipBuffer<float> dinject(3);
  HipBuffer<float> drg0(hidden);
  HipBuffer<float> drg1(hidden);
  HipBuffer<float> du(hidden);
  HipBuffer<float> dres(hidden);
  HipBuffer<float> dmix(9);
  HipBuffer<float> dout0(hidden);
  HipBuffer<float> dout1(hidden);
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "copy x");
  CheckHip(
      hipMemcpy(drw0.get(), rw0.data(), drw0.bytes(), hipMemcpyHostToDevice),
      "copy rw0");
  CheckHip(
      hipMemcpy(drw1.get(), rw1.data(), drw1.bytes(), hipMemcpyHostToDevice),
      "copy rw1");
  CheckHip(hipMemcpy(dinject.get(), inject.data(), dinject.bytes(),
                     hipMemcpyHostToDevice),
           "copy inject");
  CheckHip(
      hipMemcpy(drg0.get(), rg0.data(), drg0.bytes(), hipMemcpyHostToDevice),
      "copy rg0");
  CheckHip(
      hipMemcpy(drg1.get(), rg1.data(), drg1.bytes(), hipMemcpyHostToDevice),
      "copy rg1");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "copy u");
  CheckHip(
      hipMemcpy(dres.get(), res.data(), dres.bytes(), hipMemcpyHostToDevice),
      "copy residual");
  CheckHip(
      hipMemcpy(dmix.get(), mix.data(), dmix.bytes(), hipMemcpyHostToDevice),
      "copy mix");

  const bool ran1 = nc::HcWriteRead(
      dx.get(), dmix.get(), dinject.get(), du.get(), drw0.get(), drg0.get(),
      dout0.get(), 1, hidden, kEps, nullptr, dres.get());
  CheckHip(hipDeviceSynchronize(), "sync residual single");
  std::vector<float> gpu0s(hidden);
  std::vector<float> gpu_xs(n);
  CheckHip(hipMemcpy(gpu0s.data(), dout0.get(), dout0.bytes(),
                     hipMemcpyDeviceToHost),
           "read residual single 0");
  CheckHip(
      hipMemcpy(gpu_xs.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
      "read residual single x");
  const bool ok1 = ran1 && MaxRelativeError(gpu0s, cpu0) <= tolerance &&
                   MaxRelativeError(gpu_xs, cpu_x) <= tolerance;

  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "restore x");
  const bool ran2 = nc::HcWriteRead2(
      dx.get(), dmix.get(), dinject.get(), du.get(), drw0.get(), drg0.get(),
      dout0.get(), drw1.get(), drg1.get(), dout1.get(), 1, hidden, kEps,
      nullptr, dres.get());
  CheckHip(hipDeviceSynchronize(), "sync residual pair");
  std::vector<float> gpu0(hidden);
  std::vector<float> gpu1(hidden);
  std::vector<float> gpu_x(n);
  CheckHip(
      hipMemcpy(gpu0.data(), dout0.get(), dout0.bytes(), hipMemcpyDeviceToHost),
      "read residual 0");
  CheckHip(
      hipMemcpy(gpu1.data(), dout1.get(), dout1.bytes(), hipMemcpyDeviceToHost),
      "read residual 1");
  CheckHip(hipMemcpy(gpu_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
           "read residual x");
  const bool ok2 = ran2 && MaxRelativeError(gpu0, cpu0) <= tolerance &&
                   MaxRelativeError(gpu1, cpu1) <= tolerance &&
                   MaxRelativeError(gpu_x, cpu_x) <= tolerance;
  std::printf(
      "hc residual hidden=%u: read rel %.3e read2 rel %.3e write rel %.3e\n",
      hidden, MaxRelativeError(gpu0, cpu0), MaxRelativeError(gpu1, cpu1),
      MaxRelativeError(gpu_x, cpu_x));

  // The first read row as halves: the floats above and a cast after them.
  // Only the model width can; the others refuse and launch nothing.
  HipBuffer<__half> dcast(hidden);
  HipBuffer<__half> dhalf(2 * hidden);
  HipBuffer<__half> dcast1(hidden);
  HipBuffer<__half> dhalf1(hidden);
  if (hidden % 8 == 0 &&
      (!nc::CastToFp16Vec8(dout0.get(), dcast.get(), hidden, nullptr) ||
       !nc::CastToFp16Vec8(dout1.get(), dcast1.get(), hidden, nullptr)))
    return false;
  for (const bool pair : {false, true}) {
    CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
             "restore x");
    CheckHip(hipMemset(dhalf.get(), 0x7F, dhalf.bytes()), "clear halves");
    CheckHip(hipMemset(dout1.get(), 0, dout1.bytes()), "clear out1");
    auto* out = reinterpret_cast<float*>(dhalf.get());
    const bool ran =
        pair ? nc::HcWriteRead2(dx.get(), dmix.get(), dinject.get(), du.get(),
                                drw0.get(), drg0.get(), out, drw1.get(),
                                drg1.get(), dout1.get(), 1, hidden, kEps,
                                nullptr, dres.get(), true, dhalf1.get())
             : nc::HcWriteRead(dx.get(), dmix.get(), dinject.get(), du.get(),
                               drw0.get(), drg0.get(), out, 1, hidden, kEps,
                               nullptr, dres.get(), true);
    if (ran != (hidden == nc::kHcHidden))
      return false;
    if (!ran)
      continue;
    std::vector<std::uint16_t> want(hidden);
    std::vector<std::uint16_t> got(2 * hidden);
    std::vector<float> second(hidden);
    CheckHip(hipMemcpy(want.data(), dcast.get(), dcast.bytes(),
                       hipMemcpyDeviceToHost),
             "read cast");
    CheckHip(hipMemcpy(got.data(), dhalf.get(), dhalf.bytes(),
                       hipMemcpyDeviceToHost),
             "read halves");
    CheckHip(hipMemcpy(second.data(), dout1.get(), dout1.bytes(),
                       hipMemcpyDeviceToHost),
             "read out1");
    CheckHip(
        hipMemcpy(gpu_xs.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
        "read halves x");
    std::vector<std::uint16_t> want1(hidden);
    std::vector<std::uint16_t> got1(hidden);
    CheckHip(hipMemcpy(want1.data(), dcast1.get(), dcast1.bytes(),
                       hipMemcpyDeviceToHost),
             "read second cast");
    CheckHip(hipMemcpy(got1.data(), dhalf1.get(), dhalf1.bytes(),
                       hipMemcpyDeviceToHost),
             "read second halves");
    if (std::memcmp(want.data(), got.data(), hidden * 2) != 0 ||
        std::count(got.begin() + hidden, got.end(), 0x7F7F) !=
            static_cast<std::ptrdiff_t>(hidden) ||
        gpu_xs != gpu_x || (pair && (second != gpu1 || got1 != want1))) {
      std::printf("hc halves (%s): FAILED\n", pair ? "pair" : "single");
      return false;
    }
    std::printf("hc halves (%s): same as floats and a cast\n",
                pair ? "pair" : "single");
  }
  return ok1 && ok2;
}

/// Many rows at once: rounding a product straight to a half, instead of to a
/// float and then to a half, moves about one value in 16,000 by its last bit.
/// One row of the cases above rarely holds such a value.
bool RunHalfRows(std::uint32_t tokens, std::uint32_t seed) {
  constexpr std::uint32_t hidden = nc::kHcHidden;
  const std::size_t cells = static_cast<std::size_t>(tokens) * hidden;
  const std::vector<float> x = MakeValues(3 * cells, seed, 1.0f);
  const auto fill = [&](HipBuffer<float>& to, std::uint32_t at, float scale) {
    const std::vector<float> host =
        MakeValues(to.bytes() / sizeof(float), seed + at, scale);
    CheckHip(
        hipMemcpy(to.get(), host.data(), to.bytes(), hipMemcpyHostToDevice),
        "upload");
  };
  HipBuffer<float> dx(3 * cells);
  HipBuffer<float> mix(9);
  fill(mix, 1, 0.6f);
  HipBuffer<float> inject(3);
  fill(inject, 2, 1.0f);
  HipBuffer<float> u(cells);
  fill(u, 3, 1.0f);
  HipBuffer<float> rw0(3);
  fill(rw0, 4, 1.0f);
  HipBuffer<float> rg0(hidden);
  fill(rg0, 5, 1.0f);
  HipBuffer<float> rw1(3);
  fill(rw1, 6, 1.0f);
  HipBuffer<float> rg1(hidden);
  fill(rg1, 7, 1.0f);
  HipBuffer<float> out0(cells);
  HipBuffer<float> out1(cells);
  HipBuffer<__half> want0(cells);
  HipBuffer<__half> want1(cells);
  HipBuffer<__half> got1(cells);
  const auto restore = [&] {
    CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
             "restore x");
  };
  const auto moved = [&](const __half* got, HipBuffer<__half>& want) {
    std::vector<std::uint16_t> a(cells);
    std::vector<std::uint16_t> b(cells);
    CheckHip(hipMemcpy(a.data(), got, 2 * cells, hipMemcpyDeviceToHost),
             "read halves");
    CheckHip(hipMemcpy(b.data(), want.get(), 2 * cells, hipMemcpyDeviceToHost),
             "read casts");
    std::size_t count = 0;
    for (std::size_t i = 0; i < cells; ++i)
      count += a[i] != b[i];
    return count;
  };
  restore();
  if (!nc::HcWriteRead2(dx.get(), mix.get(), inject.get(), u.get(), rw0.get(),
                        rg0.get(), out0.get(), rw1.get(), rg1.get(), out1.get(),
                        tokens, hidden, kEps, nullptr) ||
      !nc::CastToFp16Vec8(out0.get(), want0.get(), cells, nullptr) ||
      !nc::CastToFp16Vec8(out1.get(), want1.get(), cells, nullptr))
    return false;
  bool ok = true;
  for (const bool pair : {false, true}) {
    restore();
    const bool ran =
        pair ? nc::HcWriteRead2(dx.get(), mix.get(), inject.get(), u.get(),
                                rw0.get(), rg0.get(), out0.get(), rw1.get(),
                                rg1.get(), out1.get(), tokens, hidden, kEps,
                                nullptr, nullptr, true, got1.get())
             : nc::HcWriteRead(dx.get(), mix.get(), inject.get(), u.get(),
                               rw0.get(), rg0.get(), out0.get(), tokens, hidden,
                               kEps, nullptr, nullptr, true);
    if (!ran)
      return false;
    const std::size_t first =
        moved(reinterpret_cast<const __half*>(out0.get()), want0);
    const std::size_t second = pair ? moved(got1.get(), want1) : 0;
    std::printf("hc half rows (%s), %u rows: %zu and %zu of %zu values moved\n",
                pair ? "pair" : "single", tokens, first, second, cells);
    ok = ok && first == 0 && second == 0;
  }
  return ok;
}

/// Host bfloat16 rounding, round to nearest even: the same bits the device
/// helper writes.
std::uint16_t HostToBf16(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  if ((bits & 0x7fffffffU) > 0x7f800000U) {
    return 0x7fc0;
  }
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

float HostFromBf16(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &wide, sizeof v);
  return v;
}

/// Bfloat16 streams against the F32 route fed streams already rounded to
/// bfloat16: read outputs agree to a few roundings, written streams match the
/// F32 writes rounded to bfloat16.
bool RunBf16Case(std::uint32_t tokens, std::uint32_t seed) {
  constexpr std::uint32_t hidden = nc::kHcHidden;
  const std::size_t n = static_cast<std::size_t>(tokens) * 3 * hidden;
  const std::size_t row = static_cast<std::size_t>(tokens) * hidden;
  std::vector<float> x = MakeValues(n, seed, 1.0f);
  std::vector<std::uint16_t> xb(n);
  for (std::size_t i = 0; i < n; ++i) {
    xb[i] = HostToBf16(x[i]);
    x[i] = HostFromBf16(xb[i]);
  }
  const std::vector<float> rw0 = MakeValues(3, seed + 1, 1.0f);
  const std::vector<float> rw1 = MakeValues(3, seed + 2, 1.0f);
  const std::vector<float> inject = MakeValues(3, seed + 3, 1.0f);
  const std::vector<float> rg0 = MakeValues(hidden, seed + 4, 1.0f);
  const std::vector<float> rg1 = MakeValues(hidden, seed + 5, 1.0f);
  const std::vector<float> u = MakeValues(row, seed + 6, 1.0f);
  const std::vector<float> mix = MakeValues(9, seed + 7, 0.6f);

  HipBuffer<float> dx32(n);
  HipBuffer<std::uint16_t> dx16(n);
  HipBuffer<float> drw0(3);
  HipBuffer<float> drw1(3);
  HipBuffer<float> dinject(3);
  HipBuffer<float> drg0(hidden);
  HipBuffer<float> drg1(hidden);
  HipBuffer<float> du(row);
  HipBuffer<float> dmix(9);
  HipBuffer<float> dout0_32(row);
  HipBuffer<float> dout1_32(row);
  HipBuffer<float> dout0_16(row);
  HipBuffer<float> dout1_16(row);
  const auto upload = [&](HipBuffer<float>& to, const std::vector<float>& v) {
    CheckHip(hipMemcpy(to.get(), v.data(), to.bytes(), hipMemcpyHostToDevice),
             "copy");
  };
  upload(dx32, x);
  upload(drw0, rw0);
  upload(drw1, rw1);
  upload(dinject, inject);
  upload(drg0, rg0);
  upload(drg1, rg1);
  upload(du, u);
  upload(dmix, mix);
  CheckHip(
      hipMemcpy(dx16.get(), xb.data(), dx16.bytes(), hipMemcpyHostToDevice),
      "copy bf16 x");
  auto* x16_as_f32 = reinterpret_cast<float*>(dx16.get());

  bool ok = true;
  const auto same_floats = [&](const char* what, HipBuffer<float>& a,
                               HipBuffer<float>& b) {
    std::vector<float> va(row);
    std::vector<float> vb(row);
    CheckHip(hipMemcpy(va.data(), a.get(), a.bytes(), hipMemcpyDeviceToHost),
             "read out");
    CheckHip(hipMemcpy(vb.data(), b.get(), b.bytes(), hipMemcpyDeviceToHost),
             "read out");
    // The two routes are two kernels: the compiler may fuse another product of
    // the three-term sum, so the rows agree to a few roundings, not to the bit.
    std::size_t off = 0;
    float largest = 0.0f;
    for (std::size_t i = 0; i < row; ++i) {
      const float difference = std::fabs(va[i] - vb[i]);
      off += !(difference <= 4e-6f);
      largest = std::fmax(largest, difference);
    }
    std::printf("hc bf16 %s tokens=%u: %zu off, largest %g: %s\n", what, tokens,
                off, static_cast<double>(largest), off == 0 ? "ok" : "FAIL");
    return off == 0;
  };
  const auto same_streams = [&](const char* what) {
    std::vector<float> vf(n);
    std::vector<std::uint16_t> vb(n);
    CheckHip(
        hipMemcpy(vf.data(), dx32.get(), dx32.bytes(), hipMemcpyDeviceToHost),
        "read f32 streams");
    CheckHip(
        hipMemcpy(vb.data(), dx16.get(), dx16.bytes(), hipMemcpyDeviceToHost),
        "read bf16 streams");
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < n; ++i) {
      diffs += HostToBf16(vf[i]) != vb[i];
    }
    std::printf("hc bf16 %s tokens=%u: %zu diffs\n", what, tokens, diffs);
    return diffs == 0;
  };

  // Pack: float streams packed in place give the uploaded bfloat16 bytes.
  {
    HipBuffer<float> dpack(n);
    upload(dpack, x);
    const bool packed =
        nc::HcStreamsPackBf16(dpack.get(), tokens, hidden, nullptr);
    CheckHip(hipDeviceSynchronize(), "sync pack");
    std::vector<std::uint16_t> got(n);
    CheckHip(hipMemcpy(got.data(), dpack.get(), got.size() * sizeof(got[0]),
                       hipMemcpyDeviceToHost),
             "read packed");
    const bool same = packed && got == xb;
    std::printf("hc bf16 pack tokens=%u: %s\n", tokens,
                same ? "byte-equal" : "FAIL");
    ok = same && ok;
  }

  // Reads, then fused write+read, then the standalone write.
  const bool ran_read =
      nc::HcRead2(dx32.get(), drw0.get(), drg0.get(), dout0_32.get(),
                  drw1.get(), drg1.get(), dout1_32.get(), tokens, hidden, kEps,
                  nullptr) &&
      nc::HcRead2(x16_as_f32, drw0.get(), drg0.get(), dout0_16.get(),
                  drw1.get(), drg1.get(), dout1_16.get(), tokens, hidden, kEps,
                  nullptr, true);
  CheckHip(hipDeviceSynchronize(), "sync reads");
  ok = ran_read && ok;
  ok = same_floats("read0", dout0_32, dout0_16) && ok;
  ok = same_floats("read1", dout1_32, dout1_16) && ok;

  const bool ran_fused =
      nc::HcWriteRead2(dx32.get(), dmix.get(), dinject.get(), du.get(),
                       drw0.get(), drg0.get(), dout0_32.get(), drw1.get(),
                       drg1.get(), dout1_32.get(), tokens, hidden, kEps,
                       nullptr) &&
      nc::HcWriteRead2(x16_as_f32, dmix.get(), dinject.get(), du.get(),
                       drw0.get(), drg0.get(), dout0_16.get(), drw1.get(),
                       drg1.get(), dout1_16.get(), tokens, hidden, kEps,
                       nullptr, nullptr, false, nullptr, true);
  CheckHip(hipDeviceSynchronize(), "sync fused");
  ok = ran_fused && ok;
  ok = same_floats("write-read0", dout0_32, dout0_16) && ok;
  ok = same_floats("write-read1", dout1_32, dout1_16) && ok;
  ok = same_streams("write-read streams") && ok;

  upload(dx32, x);
  CheckHip(
      hipMemcpy(dx16.get(), xb.data(), dx16.bytes(), hipMemcpyHostToDevice),
      "restore bf16 x");
  const bool ran_write = nc::HcWrite(dx32.get(), dmix.get(), dinject.get(),
                                     du.get(), tokens, hidden, nullptr) &&
                         nc::HcWrite(x16_as_f32, dmix.get(), dinject.get(),
                                     du.get(), tokens, hidden, nullptr, true);
  CheckHip(hipDeviceSynchronize(), "sync write");
  ok = ran_write && ok;
  ok = same_streams("write streams") && ok;
  return ok;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool ok = true;
  ok = RunCase(nc::kHcHidden, 5, 0x1234567u, 1e-3) && ok;
  ok = RunCase(100, 3, 0x89abcdefu, 1e-3) && ok;
  ok = RunCase(101, 2, 0x2545f491u, 1e-3) && ok;  // odd width: scalar paths
  ok = RunFusedCase(nc::kHcHidden, 1, 0x51ed270bu, 1e-3) && ok;
  ok = RunFusedCase(100, 1, 0x7f4a7c15u, 1e-3) && ok;
  ok = RunResidualCase(nc::kHcHidden, 0x31415926u, 1e-3) && ok;
  ok = RunResidualCase(100, 0x27182818u, 1e-3) && ok;
  ok = RunResidualCase(101, 0x16180339u, 1e-3) && ok;
  ok = RunHalfRows(128, 0x0badf00du) && ok;
  ok = RunBf16Case(9, 0x1bf16u) && ok;
  ok = RunBf16Case(100, 0x2bf16u) && ok;
  // Unusable arguments launch nothing.
  ok = !nc::HcRead(nullptr, nullptr, nullptr, nullptr, 1, nc::kHcHidden, kEps,
                   nullptr) &&
       ok;
  ok = !nc::HcWrite(nullptr, nullptr, nullptr, nullptr, 1, nc::kHcHidden,
                    nullptr) &&
       ok;
  ok = !nc::HcWriteRead(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, 1, nc::kHcHidden, kEps, nullptr) &&
       ok;
  ok = !nc::HcWriteRead2(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         nullptr, nullptr, nullptr, nullptr, 1, nc::kHcHidden,
                         kEps, nullptr) &&
       ok;
  std::printf("hc kernels: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
