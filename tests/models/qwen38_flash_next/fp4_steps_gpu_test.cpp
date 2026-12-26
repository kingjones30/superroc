// The kernels that spell out the 4-bit steps themselves instead of going
// through the shared decoders, with both sets of steps (fp4_steps.hpp): the
// element-wise small projection, and the drafter's 8-bit to 4-bit copy.
// Random weights; needs a GPU and no model file.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace {

namespace rocm = superroc::models::qwen38_flash_next::rocm;
namespace quant = superroc::quant;

int failures = 0;
void Check(bool ok, const char* what, int set, long at, double value) {
  if (!ok && ++failures <= 20) {
    std::printf("FAIL %s, set %d, at %ld: %g\n", what, set, at, value);
  }
}

template<class T>
class Device {
public:
  explicit Device(std::size_t count) : count_(count) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) {
      std::puts("no device memory");
      std::exit(1);
    }
    data_ = static_cast<T*>(p);
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    Copy(data_, host.data(), hipMemcpyHostToDevice);
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  [[nodiscard]] T* get() const { return data_; }
  [[nodiscard]] std::vector<T> Download() const {
    std::vector<T> host(count_);
    if (hipDeviceSynchronize() != hipSuccess) {
      std::puts("a launch failed");
      std::exit(1);
    }
    Copy(host.data(), data_, hipMemcpyDeviceToHost);
    return host;
  }

private:
  void Copy(void* to, const void* from, hipMemcpyKind kind) const {
    if (hipMemcpy(to, from, count_ * sizeof(T), kind) != hipSuccess) {
      std::puts("a copy failed");
      std::exit(1);
    }
  }
  T* data_ = nullptr;
  std::size_t count_ = 0;
};

void SmallProjection(int set, bool fast, std::uint32_t tokens) {
  constexpr std::uint32_t kRows = 48;
  constexpr std::uint32_t kCols = 2048;
  const std::size_t row_bytes = kCols / 32 * (fast ? 17 : 18);
  std::mt19937 rng(static_cast<unsigned>(set * 100 + tokens));
  std::vector<std::uint8_t> w(kRows * row_bytes);
  for (std::size_t i = 0; i < w.size(); ++i) {
    // All codes; scale bytes from the subnormal ones to 2^-1.
    const bool scale = i % (row_bytes * 32 / kCols) >= 16;
    w[i] = static_cast<std::uint8_t>(scale ? rng() % 60 : rng());
  }
  std::vector<float> x(static_cast<std::size_t>(tokens) * kCols);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::generate(x.begin(), x.end(), [&] { return normal(rng); });
  const Device<std::uint8_t> dw(w);
  const Device<float> dx(x);
  const Device<float> dy(static_cast<std::size_t>(tokens) * kRows);
  rocm::SmallGemm(dw.get(),
                  fast ? rocm::WeightType::kQ4_0_ROCMFP4_FAST
                       : rocm::WeightType::kQ4_0_ROCMFP4,
                  dx.get(), dy.get(), tokens, kRows, kCols, nullptr);
  const std::vector<float> y = dy.Download();
  std::vector<float> row(kCols);
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::uint8_t* bytes = w.data() + r * row_bytes;
    if (fast) {
      quant::DequantizeROCMFP4_Fast(bytes, row.data(), kCols);
    } else {
      quant::DequantizeROCMFP4_Dual(bytes, row.data(), kCols);
    }
    for (std::uint32_t t = 0; t < tokens; ++t) {
      double want = 0;
      double size = 0;
      for (std::uint32_t c = 0; c < kCols; ++c) {
        const double p =
            static_cast<double>(row[c]) * static_cast<double>(x[t * kCols + c]);
        want += p;
        size += std::fabs(p);
      }
      const double off =
          std::fabs(static_cast<double>(y[t * kRows + r]) - want) / size;
      Check(off < 1e-5,
            fast ? "small projection, one scale" : "small projection, two", set,
            static_cast<long>(t * kRows + r), off);
    }
  }
}

void DrafterCopy(int set) {
  constexpr std::size_t kBlocks = 2048;
  std::mt19937 rng(static_cast<unsigned>(set));
  std::vector<std::uint8_t> q8(kBlocks * 34);
  for (std::size_t b = 0; b < kBlocks; ++b) {
    const std::uint16_t half = quant::FloatToFp16(
        std::ldexp(1.0F + static_cast<float>(rng() % 100) / 100.0F,
                   -8 - static_cast<int>(rng() % 6)));
    std::memcpy(&q8[b * 34], &half, 2);
    for (std::size_t i = 0; i < 32; ++i) {
      q8[b * 34 + 2 + i] = b == 7 ? 0U : static_cast<std::uint8_t>(rng());
    }
  }
  const Device<std::uint8_t> from(q8);
  const Device<std::uint8_t> to(kBlocks * 17);
  superroc::hip::kernels::LaunchDFlashQuantizeQ8_0ToRocmFp4Fast(
      from.get(), to.get(), kBlocks * 32, nullptr);
  const std::vector<std::uint8_t> out = to.Download();
  const superroc::core::Fp4Steps& steps = superroc::core::HostFp4Steps();
  std::vector<float> want(kBlocks * 32);
  std::vector<float> got(kBlocks * 32);
  quant::DequantizeQ8_0(q8.data(), want.data(), want.size());
  quant::DequantizeROCMFP4_Fast(out.data(), got.data(), got.size());
  for (std::size_t b = 0; b < kBlocks; ++b) {
    // The smallest error that any scale byte allows.
    double best = std::numeric_limits<double>::max();
    double size = 0;
    for (int e = 0; e < 127; ++e) {
      const float scale =
          (e < 8 ? static_cast<float>(e)
                 : std::ldexp(static_cast<float>(8 + (e & 7)), e / 8 - 1)) *
          steps.low;
      double error = 0;
      size = 0;
      for (std::size_t i = 0; i < 32; ++i) {
        const float v = want[b * 32 + i];
        double least = std::numeric_limits<double>::max();
        for (std::uint32_t q = 0; q < 16; ++q) {
          const double d = static_cast<double>(
              v -
              static_cast<float>(superroc::core::Fp4StepOf(steps, q)) * scale);
          least = std::min(least, d * d);
        }
        error += least;
        size += static_cast<double>(v) * static_cast<double>(v);
      }
      best = std::min(best, error);
    }
    double error = 0;
    for (std::size_t i = 0; i < 32; ++i) {
      const double d = static_cast<double>(want[b * 32 + i] - got[b * 32 + i]);
      error += d * d;
    }
    Check(error <= best * 1.0001 + size * 1e-9, "drafter copy", set,
          static_cast<long>(b), size > 0 ? error / size : error);
  }
}

}  // namespace

int main() {
  for (const int set : {1, 2, 3, 1}) {
    if (!superroc::core::SelectFp4Steps(set)) {
      std::puts("the kernels did not take the steps");
      return 1;
    }
    for (const std::uint32_t tokens : {1U, 3U, 8U, 12U}) {
      SmallProjection(set, true, tokens);
      SmallProjection(set, false, tokens);
    }
    DrafterCopy(set);
  }
  std::printf(failures == 0 ? "fp4_steps_gpu_test: all equal\n"
                            : "fp4_steps_gpu_test: %d failures\n",
              failures);
  return failures == 0 ? 0 : 1;
}
