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

#include "src/models/nemochonk/kernels/rocm/hc.hpp"

namespace nc = superroc::models::nemochonk::rocm;
namespace {

constexpr float kEps = 1e-5f;  // CONTRACT §1 layer_norm_rms_epsilon

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

template <typename T>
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
    worst = std::max(worst, error / scale);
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
  CheckHip(hipMemcpy(dmix.get(), mix.data(), dmix.bytes(),
                     hipMemcpyHostToDevice),
           "copy mix");

  const bool ran0 = nc::HcRead(dx.get(), dw0.get(), dg0.get(), dout0.get(),
                               tokens, hidden, kEps, nullptr);
  const bool ran2 =
      nc::HcRead2(dx.get(), dw0.get(), dg0.get(), dout0.get(), dw1.get(),
                  dg1.get(), dout1.get(), tokens, hidden, kEps, nullptr);
  const bool ran_w =
      nc::HcWrite(dx.get(), dmix.get(), dw0.get(), du.get(), tokens, hidden,
                  nullptr);
  CheckHip(hipDeviceSynchronize(), "sync");

  std::vector<float> gpu0(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu1(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu_x(n);
  CheckHip(hipMemcpy(gpu0.data(), dout0.get(), dout0.bytes(),
                     hipMemcpyDeviceToHost),
           "read 0");
  CheckHip(hipMemcpy(gpu1.data(), dout1.get(), dout1.bytes(),
                     hipMemcpyDeviceToHost),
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

  const std::vector<float> cpu_x =
      CpuWrite(x, mix, inject, u, tokens, hidden);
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
  CheckHip(hipMemcpy(drw0.get(), rw0.data(), drw0.bytes(),
                     hipMemcpyHostToDevice),
           "copy rw0");
  CheckHip(hipMemcpy(drw1.get(), rw1.data(), drw1.bytes(),
                     hipMemcpyHostToDevice),
           "copy rw1");
  CheckHip(hipMemcpy(dinject.get(), inject.data(), dinject.bytes(),
                     hipMemcpyHostToDevice),
           "copy inject");
  CheckHip(hipMemcpy(drg0.get(), rg0.data(), drg0.bytes(),
                     hipMemcpyHostToDevice),
           "copy rg0");
  CheckHip(hipMemcpy(drg1.get(), rg1.data(), drg1.bytes(),
                     hipMemcpyHostToDevice),
           "copy rg1");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "copy u");
  CheckHip(hipMemcpy(dmix.get(), mix.data(), dmix.bytes(),
                     hipMemcpyHostToDevice),
           "copy mix");

  // Single fused write+read; then put x back and run the paired form.
  const bool ran1 = nc::HcWriteRead(dx.get(), dmix.get(), dinject.get(),
                                    du.get(), drw0.get(), drg0.get(),
                                    dout0.get(), tokens, hidden, kEps,
                                    nullptr);
  CheckHip(hipDeviceSynchronize(), "sync single");
  std::vector<float> gpu0s(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu_xs(n);
  CheckHip(hipMemcpy(gpu0s.data(), dout0.get(), dout0.bytes(),
                     hipMemcpyDeviceToHost),
           "read single 0");
  CheckHip(hipMemcpy(gpu_xs.data(), dx.get(), dx.bytes(),
                     hipMemcpyDeviceToHost),
           "read single x");
  const bool ok1 =
      ran1 && MaxRelativeError(gpu0s, cpu0) <= tolerance &&
      MaxRelativeError(gpu_xs, cpu_x) <= tolerance;

  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "restore x");
  const bool ran2 = nc::HcWriteRead2(
      dx.get(), dmix.get(), dinject.get(), du.get(), drw0.get(), drg0.get(),
      dout0.get(), drw1.get(), drg1.get(), dout1.get(), tokens, hidden, kEps,
      nullptr);
  CheckHip(hipDeviceSynchronize(), "sync pair");

  std::vector<float> gpu0(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu1(static_cast<std::size_t>(tokens) * hidden);
  std::vector<float> gpu_x(n);
  CheckHip(hipMemcpy(gpu0.data(), dout0.get(), dout0.bytes(),
                     hipMemcpyDeviceToHost),
           "read 0");
  CheckHip(hipMemcpy(gpu1.data(), dout1.get(), dout1.bytes(),
                     hipMemcpyDeviceToHost),
           "read 1");
  CheckHip(hipMemcpy(gpu_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
           "read x");

  const bool ok2 =
      ran2 && MaxRelativeError(gpu0, cpu0) <= tolerance &&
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
  CheckHip(hipMemcpy(drw0.get(), rw0.data(), drw0.bytes(),
                     hipMemcpyHostToDevice),
           "copy rw0");
  CheckHip(hipMemcpy(drw1.get(), rw1.data(), drw1.bytes(),
                     hipMemcpyHostToDevice),
           "copy rw1");
  CheckHip(hipMemcpy(dinject.get(), inject.data(), dinject.bytes(),
                     hipMemcpyHostToDevice),
           "copy inject");
  CheckHip(hipMemcpy(drg0.get(), rg0.data(), drg0.bytes(),
                     hipMemcpyHostToDevice),
           "copy rg0");
  CheckHip(hipMemcpy(drg1.get(), rg1.data(), drg1.bytes(),
                     hipMemcpyHostToDevice),
           "copy rg1");
  CheckHip(hipMemcpy(du.get(), u.data(), du.bytes(), hipMemcpyHostToDevice),
           "copy u");
  CheckHip(hipMemcpy(dres.get(), res.data(), dres.bytes(),
                     hipMemcpyHostToDevice),
           "copy residual");
  CheckHip(hipMemcpy(dmix.get(), mix.data(), dmix.bytes(),
                     hipMemcpyHostToDevice),
           "copy mix");

  const bool ran1 = nc::HcWriteRead(dx.get(), dmix.get(), dinject.get(),
                                    du.get(), drw0.get(), drg0.get(),
                                    dout0.get(), 1, hidden, kEps, nullptr,
                                    dres.get());
  CheckHip(hipDeviceSynchronize(), "sync residual single");
  std::vector<float> gpu0s(hidden);
  std::vector<float> gpu_xs(n);
  CheckHip(hipMemcpy(gpu0s.data(), dout0.get(), dout0.bytes(),
                     hipMemcpyDeviceToHost),
           "read residual single 0");
  CheckHip(hipMemcpy(gpu_xs.data(), dx.get(), dx.bytes(),
                     hipMemcpyDeviceToHost),
           "read residual single x");
  const bool ok1 =
      ran1 && MaxRelativeError(gpu0s, cpu0) <= tolerance &&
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
  CheckHip(hipMemcpy(gpu0.data(), dout0.get(), dout0.bytes(),
                     hipMemcpyDeviceToHost),
           "read residual 0");
  CheckHip(hipMemcpy(gpu1.data(), dout1.get(), dout1.bytes(),
                     hipMemcpyDeviceToHost),
           "read residual 1");
  CheckHip(hipMemcpy(gpu_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
           "read residual x");
  const bool ok2 =
      ran2 && MaxRelativeError(gpu0, cpu0) <= tolerance &&
      MaxRelativeError(gpu1, cpu1) <= tolerance &&
      MaxRelativeError(gpu_x, cpu_x) <= tolerance;
  std::printf(
      "hc residual hidden=%u: read rel %.3e read2 rel %.3e write rel %.3e\n",
      hidden, MaxRelativeError(gpu0, cpu0), MaxRelativeError(gpu1, cpu1),
      MaxRelativeError(gpu_x, cpu_x));
  return ok1 && ok2;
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
