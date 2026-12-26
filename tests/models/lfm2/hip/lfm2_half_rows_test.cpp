// The F16 rows of the LFM2 prompt pass against the fp32 steps they replace,
// bit for bit: residual sum + norm + cast in one pass, and SwiGLU + cast.
// Rows past the prompt must stay untouched.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::cerr << "FAIL lfm2_half_rows_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

namespace hip = superroc::hip;

constexpr std::size_t kGuard = 512;
constexpr std::uint16_t kUntouched = 0x5a5a;

void Must(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err)
              << "\n";
    std::exit(1);
  }
}

template<typename T>
struct Gpu {
  T* p = nullptr;
  std::size_t n = 0;
  explicit Gpu(std::size_t count) : n(count) {
    Must(hipMalloc(&p, n * sizeof(T)), "malloc");
  }
  explicit Gpu(const std::vector<T>& host) : Gpu(host.size()) { Put(host); }
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;
  ~Gpu() { (void)hipFree(p); }
  void Put(const std::vector<T>& host) {
    Must(hipMemcpy(p, host.data(), n * sizeof(T), hipMemcpyHostToDevice),
         "upload");
  }
  std::vector<T> Get() const {
    std::vector<T> host(n);
    Must(hipDeviceSynchronize(), "sync");
    Must(hipMemcpy(host.data(), p, n * sizeof(T), hipMemcpyDeviceToHost),
         "download");
    return host;
  }
};

std::vector<float> Normal(std::size_t n, float scale, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0F, scale);
  std::vector<float> v(n);
  for (float& x : v) {
    x = dist(rng);
  }
  return v;
}

int g_failed = 0;

// Same bits in the first `used` halves, the fill pattern after them, and
// values that say something: finite, and nearly all of them not zero.
void Check(const std::string& name, const std::vector<std::uint16_t>& got,
           const std::vector<std::uint16_t>& want, std::size_t used) {
  std::size_t differ = 0;
  std::size_t stray = 0;
  std::size_t zero = 0;
  std::size_t odd = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (i >= used) {
      stray += got[i] != kUntouched;
      continue;
    }
    differ += got[i] != want[i];
    zero += (want[i] & 0x7fff) == 0;
    odd += (want[i] & 0x7c00) == 0x7c00;
  }
  const bool ok = differ == 0 && stray == 0 && odd == 0 && zero * 20 < used;
  g_failed += !ok;
  std::cout << (ok ? "ok   " : "FAIL ") << name << ": " << differ << " of "
            << used << " differ, " << stray << " stray writes, " << zero
            << " zero, " << odd << " not finite\n";
}

void NormCase(std::size_t batch, std::size_t dim, bool with_residual) {
  constexpr float kEps = 1e-5F;
  const std::size_t n = batch * dim;
  const std::vector<float> hidden = Normal(n, 3.0F, 1);
  const Gpu<float> x(hidden);
  const Gpu<float> x2(hidden);
  const Gpu<float> delta(Normal(n, 0.7F, 2));
  const Gpu<float> weight(Normal(dim, 0.9F, 3));
  const Gpu<float> normed(n);
  const std::vector<std::uint16_t> fill(n + kGuard, kUntouched);
  const Gpu<std::uint16_t> want(fill);
  const Gpu<std::uint16_t> got(fill);

  if (with_residual) {
    hip::LaunchBatchedResidualAdd(x.p, delta.p, x.p, batch, dim, nullptr);
  }
  hip::LaunchBatchedRMSNorm(x.p, weight.p, normed.p, nullptr, batch, dim, kEps,
                            nullptr);
  hip::LaunchFloatToFp16(normed.p, want.p, n, nullptr);
  hip::LaunchBatchedRMSNormFp16(x2.p, with_residual ? delta.p : nullptr,
                                weight.p, with_residual ? x2.p : nullptr, got.p,
                                batch, dim, kEps, nullptr);
  Must(hipGetLastError(), "norm launches");
  const std::string name = std::string("norm") +
                           (with_residual ? " + residual " : " ") +
                           std::to_string(batch) + " x " + std::to_string(dim);
  Check(name, got.Get(), want.Get(), n);
  if (x.Get() != x2.Get()) {
    ++g_failed;
    std::cout << "FAIL " << name << ": the residual sum differs\n";
  }
}

void SwigluCase(std::size_t count) {
  const Gpu<float> gate(Normal(count, 2.5F, 4));
  const Gpu<float> up(Normal(count, 1.5F, 5));
  const Gpu<float> act(count);
  const std::vector<std::uint16_t> fill(count + kGuard, kUntouched);
  const Gpu<std::uint16_t> want(fill);
  const Gpu<std::uint16_t> got(fill);
  hip::LaunchBatchedSwiGLUActivation(gate.p, up.p, act.p, nullptr, count,
                                     nullptr);
  hip::LaunchFloatToFp16(act.p, want.p, count, nullptr);
  const hip::Lfm2LaunchStatus st =
      hip::LaunchLfm2SwigluHalf(gate.p, up.p, got.p, count, nullptr);
  if (!st.ok) {
    ++g_failed;
    std::cout << "FAIL swiglu " << count << ": " << st.error << "\n";
    return;
  }
  Check("swiglu " + std::to_string(count), got.Get(), want.Get(), count);
}

}  // namespace

// The weights of a block read the same rows, so one weight that the F16 kernels
// cannot run keeps its whole block off F16 rows, and one that the 8-bit kernels
// cannot run keeps it off 8-bit rows.
void BlockCase() {
  using superroc::core::GgmlType;
  constexpr GgmlType kFp4 = GgmlType::kQ4_0_ROCMFP4;
  constexpr GgmlType kFast = GgmlType::kQ4_0_ROCMFP4_FAST;
  constexpr GgmlType kOther = GgmlType::kQ8_0;
  constexpr GgmlType kPlain = GgmlType::kF16;
  struct Case {
    const char* what;
    hip::Lfm2DenseBlock block;
    bool half;
    bool mixed;
    bool q8;
  };
  const Case cases[] = {
      {"all ROCmFP4",
       {{kFp4, 2048}, {kFast, 2048}, {kFp4, 4608}},
       true,
       false,
       true},
      {"first ROCmFP4, then Q8_0",
       {{kFp4, 2048}, {kOther, 2048}},
       false,
       true,
       false},
      {"first Q8_0, then ROCmFP4",
       {{kOther, 2048}, {kFp4, 2048}},
       false,
       true,
       false},
      {"last one of four Q8_0",
       {{kFp4, 2048}, {kFp4, 2048}, {kFp4, 2048}, {kOther, 2048}},
       false,
       true,
       false},
      {"all Q8_0", {{kOther, 2048}, {kOther, 2048}}, false, false, false},
      {"Q4_K and Q6_K",
       {{GgmlType::kQ4_K, 2048}, {GgmlType::kQ6_K, 2048}},
       false,
       false,
       true},
      {"Q4_K, Q6_K and Q8_0",
       {{GgmlType::kQ4_K, 2048}, {GgmlType::kQ6_K, 2048}, {kOther, 2048}},
       false,
       false,
       false},
      {"first F16, then Q8_0",
       {{kPlain, 2048}, {kOther, 2048}},
       false,
       false,
       false},
      {"first ROCmFP4, then F16",
       {{kFp4, 2048}, {kPlain, 2048}},
       false,
       true,
       false},
      {"a width the kernels do not take",
       {{kFp4, 2048}, {kFp4, 2040}},
       false,
       true,
       true},
      {"no weights", {}, false, false, false},
  };
  for (const Case& c : cases) {
    const bool ok = c.block.OnHalfRows() == c.half &&
                    c.block.Mixed() == c.mixed && c.block.OnQ8Rows() == c.q8;
    g_failed += ok ? 0 : 1;
    std::cout << (ok ? "ok   " : "FAIL ") << "block: " << c.what << "\n";
  }
}

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  BlockCase();
  if (g_failed != 0) {
    return 1;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP no HIP device\n";
    return 77;
  }
  for (const std::size_t dim : {std::size_t{1024}, std::size_t{2048}}) {
    for (const std::size_t batch :
         {std::size_t{1}, std::size_t{37}, std::size_t{4096}}) {
      NormCase(batch, dim, false);
      NormCase(batch, dim, true);
    }
  }
  for (const std::size_t count :
       {std::size_t{4}, std::size_t{1020}, std::size_t{1028},
        std::size_t{4096} * 8192}) {
    SwigluCase(count);
  }
  float one = 0.0F;
  if (hip::LaunchLfm2SwigluHalf(&one, &one, &one, 6, nullptr).ok ||
      hip::LaunchLfm2SwigluHalf(nullptr, &one, &one, 8, nullptr).ok) {
    ++g_failed;
    std::cout << "FAIL a bad request was not refused\n";
  }
  std::cout << (g_failed == 0 ? "PASS" : "FAIL") << " lfm2_half_rows_test, "
            << g_failed << " failed\n";
  return g_failed == 0 ? 0 : 1;
}
#endif
