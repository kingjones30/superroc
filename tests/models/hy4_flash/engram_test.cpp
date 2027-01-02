// Engram kernels against the header formulas with double accumulators.
#include "src/models/hy4_flash/kernels/rocm/engram.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;
namespace hf = superroc::models::hy4_flash::rocm;

namespace {

constexpr float kNormEps = 0x1p-23f;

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
    if (data_ != nullptr)
      (void)hipFree(data_);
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
    value =
        scale * (static_cast<float>(
                     static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                 32768.0F);
  }
  return values;
}

double MaxRelativeError(const std::vector<float>& got,
                        const std::vector<float>& ref) {
  double scale = 0.0;
  for (const float v : ref)
    scale = std::max(scale, std::fabs((double)v));
  if (scale == 0.0)
    scale = 1.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst,
                     OrInf(std::fabs((double)got[i] - (double)ref[i]) / scale));
  }
  return worst;
}

bool FiniteNonZero(const std::vector<float>& v) {
  bool any = false;
  for (float x : v) {
    if (!std::isfinite(x))
      return false;
    if (x != 0.0F)
      any = true;
  }
  return any;
}

std::vector<float> CpuNorm(const std::vector<float>& e,
                           const std::vector<float>& lookup,
                           std::uint32_t tokens) {
  std::vector<float> n(e.size());
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t h = 0; h < 16; ++h) {
      double ss = 0.0;
      for (std::uint32_t d = 0; d < 96; ++d) {
        const double v = e[((std::size_t)t * 16 + h) * 96 + d];
        ss += v * v;
      }
      const double rms = std::sqrt(ss / 96 + kNormEps);
      for (std::uint32_t d = 0; d < 96; ++d) {
        const std::size_t at = ((std::size_t)t * 16 + h) * 96 + d;
        n[at] = (float)(e[at] / rms * lookup[h * 96 + d]);
      }
    }
  }
  return n;
}

std::vector<float> CpuApply(
    const std::vector<float>& x, const std::vector<float>& kv,
    const std::vector<float>& kv_b, const std::vector<float>& gate,
    const std::vector<float>& pre_gamma, const std::vector<float>& hc_scale,
    const std::vector<std::uint8_t>& live, std::uint32_t tokens) {
  std::vector<float> out = x;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    if (live[t] == 0)
      continue;
    const float* kvt = kv.data() + (std::size_t)t * 5 * 3072;
    float* xt = out.data() + (std::size_t)t * 4 * 3072;
    double rms_key[4], rms_x[4], rms_val = 0.0;
    {
      double ss = 0.0;
      for (std::uint32_t i = 0; i < 3072; ++i) {
        const double v = kvt[4 * 3072 + i] + kv_b[4 * 3072 + i];
        ss += v * v;
      }
      rms_val = std::sqrt(ss / 3072 + kNormEps);
    }
    for (std::uint32_t s = 0; s < 4; ++s) {
      double ssk = 0.0, ssx = 0.0;
      for (std::uint32_t i = 0; i < 3072; ++i) {
        const double k = kvt[s * 3072 + i] + kv_b[s * 3072 + i];
        const double xv = xt[s * 3072 + i];
        ssk += k * k;
        ssx += xv * xv;
      }
      rms_key[s] = std::sqrt(ssk / 3072 + kNormEps);
      rms_x[s] = std::sqrt(ssx / 3072 + kNormEps);
    }
    double ds[4] = {0, 0, 0, 0};
    for (std::uint32_t s = 0; s < 4; ++s) {
      double sum = 0.0;
      for (std::uint32_t i = 0; i < 3072; ++i) {
        const double k = kvt[s * 3072 + i] + kv_b[s * 3072 + i];
        const double xv = xt[s * 3072 + i];
        sum += (double)gate[s * 3072 + i] * (k / rms_key[s]) * (xv / rms_x[s]);
      }
      ds[s] = sum / std::sqrt(3072.0);
    }
    double gs[4];
    for (std::uint32_t s = 0; s < 4; ++s) {
      const double d = ds[s];
      const double ad = d >= 0 ? d : -d;
      const double mag = ad > 1e-6 ? ad : 1e-6;
      const double sign = d >= 0 ? 1.0 : -1.0;
      gs[s] = 1.0 / (1.0 + std::exp(-sign * std::sqrt(mag)));
    }
    for (std::uint32_t i = 0; i < 3072; ++i) {
      const double v = kvt[4 * 3072 + i] + kv_b[4 * 3072 + i];
      const double m = (double)pre_gamma[i] * v / rms_val;
      for (std::uint32_t s = 0; s < 4; ++s) {
        xt[s * 3072 + i] += (float)((gs[s] + hc_scale[s * 3072 + i]) * m);
      }
    }
  }
  return out;
}

bool RunCase(std::uint32_t tokens, std::uint32_t seed, bool zero_row) {
  const std::vector<float> e =
      MakeValues((std::size_t)tokens * 1536, seed, 1.0F);
  std::vector<float> e_use = e;
  if (zero_row && tokens > 0) {
    for (std::uint32_t d = 0; d < 96; ++d)
      e_use[d] = 0.0F;
  }
  const std::vector<float> lookup = MakeValues(1536, seed + 1, 1.0F);
  const std::vector<float> kv =
      MakeValues((std::size_t)tokens * 5 * 3072, seed + 2, 1.0F);
  const std::vector<float> kv_b = MakeValues(5 * 3072, seed + 3, 0.5F);
  const std::vector<float> gate = MakeValues(4 * 3072, seed + 4, 0.5F);
  const std::vector<float> pre_gamma = MakeValues(3072, seed + 5, 1.0F);
  const std::vector<float> hc_scale = MakeValues(4 * 3072, seed + 6, 0.2F);
  const std::vector<float> x =
      MakeValues((std::size_t)tokens * 4 * 3072, seed + 7, 1.0F);
  std::vector<std::uint8_t> live(tokens, 1);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    if (t % 3 == 2)
      live[t] = 0;
  }

  const std::vector<float> cpu_n = CpuNorm(e_use, lookup, tokens);
  const std::vector<float> cpu_x =
      CpuApply(x, kv, kv_b, gate, pre_gamma, hc_scale, live, tokens);
  if (!FiniteNonZero(cpu_n))
    return false;

  HipBuffer<float> de((std::size_t)tokens * 1536);
  HipBuffer<float> dlookup(1536);
  HipBuffer<float> dn((std::size_t)tokens * 1536);
  HipBuffer<float> dx((std::size_t)tokens * 4 * 3072);
  HipBuffer<float> dkv((std::size_t)tokens * 5 * 3072);
  HipBuffer<float> dkvb(5 * 3072);
  HipBuffer<float> dgate(4 * 3072);
  HipBuffer<float> dgamma(3072);
  HipBuffer<float> dhc(4 * 3072);
  HipBuffer<std::uint8_t> dlive(tokens == 0 ? 1 : tokens);
  CheckHip(hipMemcpy(de.get(), e_use.data(), de.bytes(), hipMemcpyHostToDevice),
           "e");
  CheckHip(hipMemcpy(dlookup.get(), lookup.data(), dlookup.bytes(),
                     hipMemcpyHostToDevice),
           "l");
  CheckHip(hipMemcpy(dx.get(), x.data(), dx.bytes(), hipMemcpyHostToDevice),
           "x");
  CheckHip(hipMemcpy(dkv.get(), kv.data(), dkv.bytes(), hipMemcpyHostToDevice),
           "kv");
  CheckHip(
      hipMemcpy(dkvb.get(), kv_b.data(), dkvb.bytes(), hipMemcpyHostToDevice),
      "kvb");
  CheckHip(
      hipMemcpy(dgate.get(), gate.data(), dgate.bytes(), hipMemcpyHostToDevice),
      "g");
  CheckHip(hipMemcpy(dgamma.get(), pre_gamma.data(), dgamma.bytes(),
                     hipMemcpyHostToDevice),
           "pg");
  CheckHip(
      hipMemcpy(dhc.get(), hc_scale.data(), dhc.bytes(), hipMemcpyHostToDevice),
      "hc");
  CheckHip(hipMemcpy(dlive.get(), live.data(), tokens * sizeof(std::uint8_t),
                     hipMemcpyHostToDevice),
           "live");

  if (!hf::EngramNorm(de.get(), dlookup.get(), dn.get(), tokens, nullptr)) {
    std::printf("engram tokens=%u: Norm refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync norm");
  std::vector<float> gpu_n((std::size_t)tokens * 1536);
  CheckHip(hipMemcpy(gpu_n.data(), dn.get(), dn.bytes(), hipMemcpyDeviceToHost),
           "n");
  const double err_n = MaxRelativeError(gpu_n, cpu_n);

  hf::EngramWeights weights{dkvb.get(), dgate.get(), dgamma.get(), dhc.get()};
  if (!hf::EngramApply(dx.get(), dkv.get(), weights, dlive.get(), tokens,
                       nullptr)) {
    std::printf("engram tokens=%u: Apply refused\n", tokens);
    return false;
  }
  CheckHip(hipDeviceSynchronize(), "sync apply");
  std::vector<float> gpu_x((std::size_t)tokens * 4 * 3072);
  CheckHip(hipMemcpy(gpu_x.data(), dx.get(), dx.bytes(), hipMemcpyDeviceToHost),
           "x");
  const double err_x = MaxRelativeError(gpu_x, cpu_x);
  const bool ok = err_n <= 2e-5 && err_x <= 2e-5;
  std::printf("engram tokens=%u: norm %.3e apply %.3e\n", tokens, err_n, err_x);
  return ok;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool ok = true;
  ok = RunCase(1, 0x0e9711aaU, true) && ok;
  ok = RunCase(7, 0x1a2b3c4dU, true) && ok;
  ok = RunCase(64, 0x5d6e7f80U, true) && ok;
  ok = !hf::EngramNorm(nullptr, nullptr, nullptr, 1, nullptr) && ok;
  std::printf("engram_test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
