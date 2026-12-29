// Fp5DenseGemm lane kernel against the present kernel, bit for bit.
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
      blk[20] = static_cast<std::uint8_t>(8 + (Next() % 93));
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

bool CheckFetch() {
  std::uint8_t blk[21];
  for (int i = 0; i < 21; ++i) {
    blk[i] = static_cast<std::uint8_t>(Next());
  }
  std::uint32_t code4[4];
  std::uint32_t t[2];
  __builtin_memcpy(code4, blk, 16);
  __builtin_memcpy(t, blk + 13, 8);
  const std::uint32_t high = (t[0] >> 24) | (t[1] << 8);
  const std::uint8_t scale = static_cast<std::uint8_t>(t[1] >> 24);
  const std::uint32_t want = static_cast<std::uint32_t>(blk[16]) |
                             (static_cast<std::uint32_t>(blk[17]) << 8) |
                             (static_cast<std::uint32_t>(blk[18]) << 16) |
                             (static_cast<std::uint32_t>(blk[19]) << 24);
  bool ok = high == want && scale == blk[20];
  for (int i = 0; i < 16 && ok; ++i) {
    if (reinterpret_cast<const std::uint8_t*>(code4)[i] != blk[i]) {
      ok = false;
    }
  }
  std::printf("%s fetch high=0x%08x scale=%u\n", ok ? "PASS" : "FAIL", high,
              scale);
  return ok;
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

bool FiniteAll(const std::vector<float>& buf, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(buf[static_cast<std::size_t>(kGuard) + i])) {
      return false;
    }
  }
  return true;
}

bool EqualCase(std::size_t m, std::size_t k, std::size_t batch, bool split) {
  char name[96];
  std::snprintf(name, sizeof(name), "%s m=%zu k=%zu batch=%zu",
                split ? "split" : "plain", m, k, batch);
  const std::size_t x_stride = k;

  std::vector<std::uint8_t> w;
  FillFp5(w, m, k);
  std::vector<__half> x;
  FillX(x, batch, k, x_stride);

  const std::size_t out_n = split ? batch * (m / 2) : batch * m;
  const std::size_t gate_n = split ? batch * (m / 2) : 0;
  std::vector<float> host0(kGuard + out_n + kGuard, kSentinel);
  std::vector<float> host_gate0(kGuard + (gate_n == 0 ? 1 : gate_n) + kGuard,
                                kSentinel);
  std::vector<float> host1(kGuard + out_n + kGuard, kSentinel);
  std::vector<float> host_gate1(kGuard + (gate_n == 0 ? 1 : gate_n) + kGuard,
                                kSentinel);

  std::uint8_t* d_w = nullptr;
  __half* d_x = nullptr;
  float* d_out0_raw = nullptr;
  float* d_gate0_raw = nullptr;
  float* d_out1_raw = nullptr;
  float* d_gate1_raw = nullptr;
  HIP_OK(hipMalloc(&d_w, w.size()));
  HIP_OK(hipMalloc(&d_x, x.size() * sizeof(__half)));
  HIP_OK(hipMalloc(&d_out0_raw, host0.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_out1_raw, host1.size() * sizeof(float)));
  if (split) {
    HIP_OK(hipMalloc(&d_gate0_raw, host_gate0.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_gate1_raw, host_gate1.size() * sizeof(float)));
  }
  HIP_OK(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_x, x.data(), x.size() * sizeof(__half),
                   hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_out0_raw, host0.data(), host0.size() * sizeof(float),
                   hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_out1_raw, host1.data(), host1.size() * sizeof(float),
                   hipMemcpyHostToDevice));
  if (split) {
    HIP_OK(hipMemcpy(d_gate0_raw, host_gate0.data(),
                     host_gate0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_gate1_raw, host_gate1.data(),
                     host_gate1.size() * sizeof(float), hipMemcpyHostToDevice));
  }

  float* d_out0 = d_out0_raw + kGuard;
  float* d_gate0 = split ? d_gate0_raw + kGuard : nullptr;
  float* d_out1 = d_out1_raw + kGuard;
  float* d_gate1 = split ? d_gate1_raw + kGuard : nullptr;
  const bool launched0 = superroc::core::Fp5DenseGemmWith(
      false, d_w, d_x, d_out0, d_gate0, batch, m, k, 0, 1u, nullptr);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  const bool launched1 = superroc::core::Fp5DenseGemmWith(
      true, d_w, d_x, d_out1, d_gate1, batch, m, k, 0, 1u, nullptr);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  if (!launched0 || !launched1) {
    std::printf("FAIL %s: launcher declined present=%d lane=%d\n", name,
                static_cast<int>(launched0), static_cast<int>(launched1));
    hipFree(d_w);
    hipFree(d_x);
    hipFree(d_out0_raw);
    hipFree(d_gate0_raw);
    hipFree(d_out1_raw);
    hipFree(d_gate1_raw);
    return false;
  }

  HIP_OK(hipMemcpy(host0.data(), d_out0_raw, host0.size() * sizeof(float),
                   hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(host1.data(), d_out1_raw, host1.size() * sizeof(float),
                   hipMemcpyDeviceToHost));
  if (split) {
    HIP_OK(hipMemcpy(host_gate0.data(), d_gate0_raw,
                     host_gate0.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(host_gate1.data(), d_gate1_raw,
                     host_gate1.size() * sizeof(float), hipMemcpyDeviceToHost));
  }
  hipFree(d_w);
  hipFree(d_x);
  hipFree(d_out0_raw);
  hipFree(d_gate0_raw);
  hipFree(d_out1_raw);
  hipFree(d_gate1_raw);

  if (!GuardsHold(host0, out_n) || !GuardsHold(host1, out_n)) {
    std::printf("FAIL %s: guard floats changed\n", name);
    return false;
  }
  if (split &&
      (!GuardsHold(host_gate0, gate_n) || !GuardsHold(host_gate1, gate_n))) {
    std::printf("FAIL %s: guard floats changed (gate)\n", name);
    return false;
  }
  if (!FiniteAll(host0, out_n) || !FiniteAll(host1, out_n)) {
    std::printf("FAIL %s: non-finite output\n", name);
    return false;
  }
  if (split &&
      (!FiniteAll(host_gate0, gate_n) || !FiniteAll(host_gate1, gate_n))) {
    std::printf("FAIL %s: non-finite gate\n", name);
    return false;
  }
  if (std::memcmp(host0.data(), host1.data(), host0.size() * sizeof(float)) !=
      0) {
    std::printf("FAIL %s: lane differs from present (out)\n", name);
    return false;
  }
  if (split && std::memcmp(host_gate0.data(), host_gate1.data(),
                           host_gate0.size() * sizeof(float)) != 0) {
    std::printf("FAIL %s: lane differs from present (gate)\n", name);
    return false;
  }

  std::printf("PASS equal %s\n", name);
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

  auto launch_present = [&]() {
    return superroc::core::Fp5DenseGemmWith(false, d_w5, d_x, d_out,
                                            split ? d_gate : nullptr, batch, m,
                                            k, 0, 1u, nullptr);
  };
  auto launch_lane = [&]() {
    return superroc::core::Fp5DenseGemmWith(true, d_w5, d_x, d_out,
                                            split ? d_gate : nullptr, batch, m,
                                            k, 0, 1u, nullptr);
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

  if (!launch_present() || !launch_lane() || !launch4()) {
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

  std::vector<float> t_present(20);
  std::vector<float> t_lane(20);
  std::vector<float> t4(20);
  for (int i = 0; i < 20; ++i) {
    HIP_OK(hipEventRecord(e0, nullptr));
    launch_present();
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    HIP_OK(
        hipEventElapsedTime(&t_present[static_cast<std::size_t>(i)], e0, e1));
  }
  for (int i = 0; i < 20; ++i) {
    HIP_OK(hipEventRecord(e0, nullptr));
    launch_lane();
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    HIP_OK(hipEventElapsedTime(&t_lane[static_cast<std::size_t>(i)], e0, e1));
  }
  for (int i = 0; i < 20; ++i) {
    HIP_OK(hipEventRecord(e0, nullptr));
    launch4();
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    HIP_OK(hipEventElapsedTime(&t4[static_cast<std::size_t>(i)], e0, e1));
  }

  const double present = MedianMs(t_present);
  const double lane = MedianMs(t_lane);
  std::printf(
      "time %s m=%zu k=%zu batch=%zu present %.2f ms lane %.2f ms 4-bit %.2f "
      "ms\n",
      split ? "split" : "plain", m, k, batch, present, lane, MedianMs(t4));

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
  ok = CheckFetch() && ok;
  const std::size_t ms[] = {17408, 5120, 5120, 4096};
  const std::size_t ks[] = {5120, 17408, 5120, 2560};
  const std::size_t batches[] = {64, 128, 200, 512, 1000};
  for (int s = 0; s < 4; ++s) {
    for (std::size_t b : batches) {
      ok = EqualCase(ms[s], ks[s], b, false) && ok;
      ok = EqualCase(ms[s], ks[s], b, true) && ok;
    }
  }

  if (ok) {
    ok = TimeOne(true, 17408, 5120, 2048) && ok;
    ok = TimeOne(false, 5120, 17408, 2048) && ok;
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
