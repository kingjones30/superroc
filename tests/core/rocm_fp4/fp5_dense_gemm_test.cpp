// Fp5DenseGemm against the same products on the host.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/fp5_dense.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

constexpr int kGuard = 64;
constexpr float kSentinel = 12345.0F;

std::uint64_t g_rng = 0xC0FFEE123456789ULL;

std::uint64_t Next() {
  g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return g_rng >> 11;
}

#define HIP_OK(call)                                                      \
  do {                                                                    \
    const hipError_t e_hip_ok_ = (call);                                  \
    if (e_hip_ok_ != hipSuccess) {                                        \
      std::printf("HIP FATAL %s:%d: %s: %s\n", __FILE__, __LINE__, #call, \
                  hipGetErrorString(e_hip_ok_));                          \
      std::fflush(stdout);                                                \
      return false;                                                       \
    }                                                                     \
  } while (0)

void FillFp5(std::vector<std::uint8_t>& w, std::size_t m, std::size_t k) {
  const std::size_t nb = k / 32;
  w.resize(m * nb * 21);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      std::uint8_t* blk = w.data() + (r * nb + b) * 21;
      for (int i = 0; i < 16; ++i) {
        blk[i] = static_cast<std::uint8_t>(Next());
      }
      for (int i = 16; i < 20; ++i) {
        blk[i] = static_cast<std::uint8_t>(Next());
      }
      blk[20] = static_cast<std::uint8_t>(60 + (Next() % 31));
    }
  }
}

void FillFp4Fast(std::vector<std::uint8_t>& w, std::size_t m, std::size_t k) {
  const std::size_t nb = k / 32;
  w.resize(m * nb * 17);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      std::uint8_t* blk = w.data() + (r * nb + b) * 17;
      for (int i = 0; i < 16; ++i) {
        blk[i] = static_cast<std::uint8_t>(Next());
      }
      blk[16] = static_cast<std::uint8_t>(16 + (Next() % 80));
    }
  }
}

void FillX(std::vector<__half>& x, std::size_t batch, std::size_t k,
           std::size_t stride) {
  x.assign(batch * stride, __float2half(0.0F));
  for (std::size_t t = 0; t < batch; ++t) {
    for (std::size_t c = 0; c < k; ++c) {
      const float u = static_cast<float>(Next() % 1000001) / 1000000.0F;
      const float v = -2.0F + 4.0F * u;
      x[t * stride + c] = __float2half(v);
    }
  }
}

std::vector<std::size_t> SpreadRows(std::size_t batch) {
  std::vector<std::size_t> rows(24);
  if (batch <= 1) {
    std::fill(rows.begin(), rows.end(), 0);
    return rows;
  }
  for (int i = 0; i < 24; ++i) {
    rows[static_cast<std::size_t>(i)] =
        static_cast<std::size_t>(i) * (batch - 1) / 23;
  }
  rows.front() = 0;
  rows.back() = batch - 1;
  return rows;
}

float SplitAt(const std::vector<float>& out, const std::vector<float>& gate,
              std::size_t tok, std::size_t r, std::size_t m) {
  const std::size_t width = m / 2;
  const std::size_t h = r / 512;
  const std::size_t j = r % 512;
  const std::size_t off = tok * width + h * 256 + (j < 256 ? j : j - 256);
  return (j < 256 ? out : gate)[off];
}

bool GuardsHold(const std::vector<float>& buf, std::size_t n) {
  for (int i = 0; i < kGuard; ++i) {
    if (buf[static_cast<std::size_t>(i)] != kSentinel) {
      return false;
    }
    if (buf[static_cast<std::size_t>(kGuard) + n +
            static_cast<std::size_t>(i)] != kSentinel) {
      return false;
    }
  }
  return true;
}

bool RunCase(std::size_t m, std::size_t k, std::size_t batch, bool split,
             std::size_t x_stride) {
  if (x_stride == 0) {
    x_stride = k;
  }
  char name[96];
  std::snprintf(name, sizeof(name), "%s m=%zu k=%zu batch=%zu stride=%zu",
                split ? "split" : "plain", m, k, batch, x_stride);

  std::vector<std::uint8_t> w;
  FillFp5(w, m, k);
  std::vector<__half> x;
  FillX(x, batch, k, x_stride);

  const std::size_t out_n = split ? batch * (m / 2) : batch * m;
  const std::size_t gate_n = split ? batch * (m / 2) : 0;
  std::vector<float> host_out(kGuard + out_n + kGuard, kSentinel);
  std::vector<float> host_gate(kGuard + (gate_n == 0 ? 1 : gate_n) + kGuard,
                               kSentinel);

  std::uint8_t* d_w = nullptr;
  __half* d_x = nullptr;
  float* d_out_raw = nullptr;
  float* d_gate_raw = nullptr;
  HIP_OK(hipMalloc(&d_w, w.size()));
  HIP_OK(hipMalloc(&d_x, x.size() * sizeof(__half)));
  HIP_OK(hipMalloc(&d_out_raw, host_out.size() * sizeof(float)));
  if (split) {
    HIP_OK(hipMalloc(&d_gate_raw, host_gate.size() * sizeof(float)));
  }
  HIP_OK(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_x, x.data(), x.size() * sizeof(__half),
                   hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_out_raw, host_out.data(), host_out.size() * sizeof(float),
                   hipMemcpyHostToDevice));
  if (split) {
    HIP_OK(hipMemcpy(d_gate_raw, host_gate.data(),
                     host_gate.size() * sizeof(float), hipMemcpyHostToDevice));
  }

  float* d_out = d_out_raw + kGuard;
  float* d_gate = split ? d_gate_raw + kGuard : nullptr;
  const bool launched = superroc::core::Fp5DenseGemm(
      d_w, d_x, d_out, d_gate, batch, m, k, x_stride, 1u, nullptr);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  if (!launched) {
    std::printf("FAIL %s: launcher declined\n", name);
    hipFree(d_w);
    hipFree(d_x);
    hipFree(d_out_raw);
    hipFree(d_gate_raw);
    return false;
  }

  HIP_OK(hipMemcpy(host_out.data(), d_out_raw, host_out.size() * sizeof(float),
                   hipMemcpyDeviceToHost));
  if (split) {
    HIP_OK(hipMemcpy(host_gate.data(), d_gate_raw,
                     host_gate.size() * sizeof(float), hipMemcpyDeviceToHost));
  }
  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_out_raw);
  hipFree(d_gate_raw);

  bool ok = GuardsHold(host_out, out_n);
  if (split) {
    ok = ok && GuardsHold(host_gate, gate_n);
  }
  if (!ok) {
    std::printf("FAIL %s: guard floats changed\n", name);
    return false;
  }

  std::vector<float> got_out(host_out.begin() + kGuard,
                             host_out.begin() + kGuard + out_n);
  std::vector<float> got_gate;
  if (split) {
    got_gate.assign(host_gate.begin() + kGuard,
                    host_gate.begin() + kGuard + gate_n);
  }

  for (float v : got_out) {
    if (!std::isfinite(v)) {
      std::printf("FAIL %s: non-finite output\n", name);
      return false;
    }
  }
  for (float v : got_gate) {
    if (!std::isfinite(v)) {
      std::printf("FAIL %s: non-finite gate\n", name);
      return false;
    }
  }

  const std::size_t nb = k / 32;
  const auto rows = SpreadRows(batch);
  for (std::size_t t : rows) {
    bool any = false;
    double worst = 0.0;
    double worst_lim = 0.0;
    std::size_t worst_r = 0;
    for (std::size_t r = 0; r < m; ++r) {
      double acc = 0.0;
      double abs_sum = 0.0;
      const std::uint8_t* row =
          w.data() + r * nb * static_cast<std::size_t>(21);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 21;
        const double scale =
            static_cast<double>(superroc::core::Fp5ScaleOf(blk[20]));
        for (int i = 0; i < 32; ++i) {
          const double term =
              static_cast<double>(superroc::core::Fp5CodeAt(blk, i)) * scale *
              static_cast<double>(__half2float(x[t * x_stride + b * 32 + i]));
          acc += term;
          abs_sum += std::fabs(term);
        }
      }
      const float got =
          split ? SplitAt(got_out, got_gate, t, r, m) : got_out[t * m + r];
      if (got != 0.0F) {
        any = true;
      }
      const double diff = std::fabs(static_cast<double>(got) - acc);
      const double lim = 2e-5 * abs_sum + 1e-6;
      if (superroc::test::OrInf(diff) > worst) {
        worst = superroc::test::OrInf(diff);
        worst_lim = lim;
        worst_r = r;
      }
      if (!(diff <= lim)) {
        std::printf("FAIL %s: t=%zu r=%zu got=%.9g want=%.9g lim=%.9g\n", name,
                    t, r, static_cast<double>(got), acc, lim);
        return false;
      }
    }
    if (!any) {
      std::printf("FAIL %s: checked row t=%zu is zero\n", name, t);
      return false;
    }
    (void)worst;
    (void)worst_lim;
    (void)worst_r;
  }

  std::printf("PASS %s\n", name);
  return true;
}

double MedianMs(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  if (n % 2 == 1) {
    return static_cast<double>(v[n / 2]);
  }
  return 0.5 *
         (static_cast<double>(v[n / 2 - 1]) + static_cast<double>(v[n / 2]));
}

bool TimeOne(bool split, std::size_t m, std::size_t k, std::size_t batch) {
  std::vector<std::uint8_t> w5;
  std::vector<std::uint8_t> w4;
  FillFp5(w5, m, k);
  FillFp4Fast(w4, m, k);
  std::vector<__half> x;
  FillX(x, batch, k, k);

  const std::size_t out_n = split ? batch * (m / 2) : batch * m;
  std::uint8_t* d_w5 = nullptr;
  std::uint8_t* d_w4 = nullptr;
  __half* d_x = nullptr;
  float* d_out = nullptr;
  float* d_gate = nullptr;
  HIP_OK(hipMalloc(&d_w5, w5.size()));
  HIP_OK(hipMalloc(&d_w4, w4.size()));
  HIP_OK(hipMalloc(&d_x, x.size() * sizeof(__half)));
  // The 4-bit split kernel does not take every shape; the plain one that
  // stands in for it writes all m rows into one buffer.
  HIP_OK(hipMalloc(&d_out, batch * m * sizeof(float)));
  if (split) {
    HIP_OK(hipMalloc(&d_gate, out_n * sizeof(float)));
  }
  HIP_OK(hipMemcpy(d_w5, w5.data(), w5.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_w4, w4.data(), w4.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_x, x.data(), x.size() * sizeof(__half),
                   hipMemcpyHostToDevice));

  hipEvent_t e0 = nullptr;
  hipEvent_t e1 = nullptr;
  HIP_OK(hipEventCreate(&e0));
  HIP_OK(hipEventCreate(&e1));

  auto launch5 = [&]() {
    return superroc::core::Fp5DenseGemm(d_w5, d_x, d_out,
                                        split ? d_gate : nullptr, batch, m, k,
                                        0, 1u, nullptr);
  };
  auto launch4 = [&]() {
    namespace f16 = superroc::models::qwen38_flash_next::rocm;
    if (split) {
      if (f16::Fp4SplitF16Gemm(d_w4, d_x, d_out, d_gate, batch, m, k, true,
                               nullptr, 1u, 0)) {
        return true;
      }
      return f16::Fp4DenseF16Gemm(d_w4, d_x, d_out, batch, m, k, true, nullptr,
                                  1u, 0);
    }
    return f16::Fp4DenseF16Gemm(d_w4, d_x, d_out, batch, m, k, true, nullptr,
                                1u, 0);
  };

  if (!launch5() || !launch4()) {
    std::printf("FAIL time %s m=%zu k=%zu batch=%zu: launch declined\n",
                split ? "split" : "plain", m, k, batch);
    hipEventDestroy(e0);
    hipEventDestroy(e1);
    hipFree(d_w5);
    hipFree(d_w4);
    hipFree(d_x);
    hipFree(d_out);
    hipFree(d_gate);
    return false;
  }
  HIP_OK(hipDeviceSynchronize());

  std::vector<float> t5(20);
  std::vector<float> t4(20);
  for (int i = 0; i < 20; ++i) {
    HIP_OK(hipEventRecord(e0, nullptr));
    launch5();
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    HIP_OK(hipEventElapsedTime(&t5[static_cast<std::size_t>(i)], e0, e1));
  }
  for (int i = 0; i < 20; ++i) {
    HIP_OK(hipEventRecord(e0, nullptr));
    launch4();
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    HIP_OK(hipEventElapsedTime(&t4[static_cast<std::size_t>(i)], e0, e1));
  }

  std::printf("time %s batch=%zu 5-bit %.2f ms 4-bit %.2f ms\n",
              split ? "split" : "plain", batch, MedianMs(t5), MedianMs(t4));

  hipEventDestroy(e0);
  hipEventDestroy(e1);
  hipFree(d_w5);
  hipFree(d_w4);
  hipFree(d_x);
  hipFree(d_out);
  hipFree(d_gate);
  return true;
}

}  // namespace

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) {
    std::printf("FAIL no GPU\n");
    return 1;
  }

  bool ok = true;
  ok = RunCase(12288, 2048, 600, false, 0) && ok;
  ok = RunCase(8192, 2048, 128, false, 0) && ok;
  ok = RunCase(512, 2048, 37, false, 0) && ok;
  ok = RunCase(2048, 2048, 1, false, 0) && ok;
  ok = RunCase(300, 96, 130, false, 0) && ok;
  ok = RunCase(2560, 5120, 256, false, 0) && ok;
  ok = RunCase(12288, 2048, 600, true, 0) && ok;
  ok = RunCase(12288, 2048, 129, true, 0) && ok;
  ok = RunCase(512, 2048, 37, false, 2048 + 64) && ok;

  if (ok) {
    ok = TimeOne(true, 12288, 2048, 2048) && ok;
    ok = TimeOne(true, 12288, 2048, 512) && ok;
    ok = TimeOne(false, 8192, 2048, 2048) && ok;
    ok = TimeOne(false, 8192, 2048, 512) && ok;
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
