// raon1_dense_prequant_test: unit gate for the pre-quantized dense route
// (SUPERROC_RAON1_PF_DENSE_GRP=2) and the narrow F32 tiles.
//
// Synthetic tensors only: a fixed-seed generator builds every input, so the
// test needs a GPU but no model file.
//  - Narrow F32 tiles (8/16/32 tokens per block) must be byte-identical to
//    the wide 64-token path, on a 17-row mix shape and a 208-row shape.
//  - The pipelined 128-wide stage kernel (16/32-token tiles) must be
//    byte-identical to the wide path on 17/32/40-row shapes.
//  - The chassis Q8_1 pre-quantized Q8_0 GEMM (the =2 route) must agree with
//    the exact fp32 GEMM on the same weights and input.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/raon1/raon1_kernels.hpp"

namespace core = ::superroc::core;
namespace qh = ::superroc::hip;
namespace rk = ::superroc::models::raon1::gpu;

namespace {

int g_fail = 0;
unsigned g_state = 0xD9ABu;
unsigned Rnd() {
  g_state = g_state * 1664525u + 1013904223u;
  return g_state;
}

#define HIPCK(expr)                                                       \
  do {                                                                    \
    hipError_t e_ = (expr);                                               \
    if (e_ != hipSuccess) {                                               \
      std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(e_)); \
      std::exit(9);                                                       \
    }                                                                     \
  } while (0)

std::uint16_t F32ToF16(float f) {
  std::uint32_t b = 0;
  std::memcpy(&b, &f, 4);
  std::uint32_t s = (b >> 16) & 0x8000u;
  int e = static_cast<int>((b >> 23) & 0xFFu) - 112;
  std::uint32_t m = b & 0x7FFFFFu;
  if (e <= 0)
    return static_cast<std::uint16_t>(s);
  if (e >= 31)
    return static_cast<std::uint16_t>(s | 0x7BFFu);
  return static_cast<std::uint16_t>(s | (static_cast<std::uint32_t>(e) << 10) |
                                    (m >> 13));
}

// Narrow-tile identity: every tile must match the 64-token path byte for
// byte on the same buffers.
//
// Pipelined 128-wide stage identity: the 16/32-token staged kernel must
// match the 64-token kernel byte for byte on the same buffers.
void CheckStaged(int batch, int m, int k) {
  std::vector<float> x(static_cast<std::size_t>(batch) * k);
  std::vector<float> w(static_cast<std::size_t>(m) * k);
  for (auto& v : x)
    v = static_cast<float>(Rnd() % 2001u) / 1000.0f - 1.0f;
  for (auto& v : w)
    v = static_cast<float>(Rnd() % 2001u) / 1000.0f - 1.0f;
  float *dx = nullptr, *dw = nullptr, *dy = nullptr;
  HIPCK(hipMalloc(&dx, x.size() * sizeof(float)));
  HIPCK(hipMalloc(&dw, w.size() * sizeof(float)));
  HIPCK(hipMalloc(&dy, static_cast<std::size_t>(batch) * m * sizeof(float)));
  HIPCK(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  HIPCK(
      hipMemcpy(dw, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice));
  rk::f32_gemm_wide(dx, dw, dy, batch, m, k, nullptr);
  HIPCK(hipDeviceSynchronize());
  std::vector<float> ref(static_cast<std::size_t>(batch) * m);
  HIPCK(hipMemcpy(ref.data(), dy, ref.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  for (int tile : {16, 32}) {
    bool ok = rk::f32_gemm_s128(dx, dw, dy, batch, m, k, tile, nullptr);
    HIPCK(hipDeviceSynchronize());
    std::vector<float> got(ref.size(), 0);
    HIPCK(hipMemcpy(got.data(), dy, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    bool eq = ok && std::memcmp(got.data(), ref.data(),
                                ref.size() * sizeof(float)) == 0;
    std::printf("DENSE_PREQUANT_STAGED m=%d tile=%d bytes_equal=%s\n", m, tile,
                eq ? "yes" : "no");
    if (!eq)
      g_fail = 1;
  }
  bool refused = !rk::f32_gemm_s128(dx, dw, dy, batch, m, k, 7, nullptr);
  std::printf("DENSE_PREQUANT_STAGED m=%d tile=7 refused=%s\n", m,
              refused ? "yes" : "no");
  if (!refused)
    g_fail = 1;
  HIPCK(hipFree(dx));
  HIPCK(hipFree(dw));
  HIPCK(hipFree(dy));
}

void CheckTiles(int batch, int m, int k) {
  std::vector<float> x(static_cast<std::size_t>(batch) * k);
  std::vector<float> w(static_cast<std::size_t>(m) * k);
  for (auto& v : x)
    v = static_cast<float>(Rnd() % 2001u) / 1000.0f - 1.0f;
  for (auto& v : w)
    v = static_cast<float>(Rnd() % 2001u) / 1000.0f - 1.0f;
  float *dx = nullptr, *dw = nullptr, *dy = nullptr;
  HIPCK(hipMalloc(&dx, x.size() * sizeof(float)));
  HIPCK(hipMalloc(&dw, w.size() * sizeof(float)));
  HIPCK(hipMalloc(&dy, static_cast<std::size_t>(batch) * m * sizeof(float)));
  HIPCK(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  HIPCK(
      hipMemcpy(dw, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice));
  if (!rk::f32_gemm_tile(dx, dw, dy, batch, m, k, 64, nullptr)) {
    std::printf("DENSE_PREQUANT_TILE m=%d tile=64 refused FAIL\n", m);
    g_fail = 1;
  }
  HIPCK(hipDeviceSynchronize());
  std::vector<float> ref(static_cast<std::size_t>(batch) * m);
  HIPCK(hipMemcpy(ref.data(), dy, ref.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  for (int tile : {32, 16, 8}) {
    bool ok = rk::f32_gemm_tile(dx, dw, dy, batch, m, k, tile, nullptr);
    HIPCK(hipDeviceSynchronize());
    std::vector<float> got(ref.size(), 0);
    HIPCK(hipMemcpy(got.data(), dy, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    bool eq = ok && std::memcmp(got.data(), ref.data(),
                                ref.size() * sizeof(float)) == 0;
    std::printf("DENSE_PREQUANT_TILE m=%d tile=%d bytes_equal=%s\n", m, tile,
                eq ? "yes" : "no");
    if (!eq)
      g_fail = 1;
  }
  bool refused = !rk::f32_gemm_tile(dx, dw, dy, batch, m, k, 7, nullptr);
  std::printf("DENSE_PREQUANT_TILE m=%d tile=7 refused=%s\n", m,
              refused ? "yes" : "no");
  if (!refused)
    g_fail = 1;
  HIPCK(hipFree(dx));
  HIPCK(hipFree(dw));
  HIPCK(hipFree(dy));
}

void ErrorNumbers(const std::vector<float>& got, const std::vector<double>& ref,
                  double* rel_l2, double* max_rel) {
  double num = 0, den = 0, mr = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
    double a = std::fabs(ref[i]);
    double r = (a > 1e-6) ? std::fabs(d) / a : std::fabs(d);
    if (r > mr)
      mr = r;
  }
  *rel_l2 = (den > 0) ? std::sqrt(num / den) : 0;
  *max_rel = mr;
}

}  // namespace

int main() {
  std::setbuf(stdout, nullptr);
  CheckTiles(48, 17, 1024);
  CheckTiles(48, 208, 1024);
  CheckStaged(48, 17, 1024);
  CheckStaged(64, 32, 2560);
  CheckStaged(48, 40, 2048);

  // Q8_0 weights packed by hand (fp16 scale, then 32 int8 codes per block);
  // the host reference multiplies the dequantized values in fp64.
  const int K = 256, M = 64, batch = 32;
  const int num_kb = K / 32;
  std::vector<std::uint8_t> w(static_cast<std::size_t>(M) * num_kb * 34, 0);
  std::vector<float> wf32(static_cast<std::size_t>(M) * K, 0);
  const std::uint16_t d = F32ToF16(0.25f);
  for (int r = 0; r < M; ++r) {
    for (int kb = 0; kb < num_kb; ++kb) {
      std::uint8_t* blk =
          w.data() + (static_cast<std::size_t>(r) * num_kb + kb) * 34;
      std::memcpy(blk, &d, 2);
      for (int e = 0; e < 32; ++e) {
        int q = static_cast<int>(Rnd() % 17u) - 8;
        blk[2 + e] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
        wf32[static_cast<std::size_t>(r) * K + kb * 32 + e] =
            0.25f * static_cast<float>(q);
      }
    }
  }
  std::vector<float> x(static_cast<std::size_t>(batch) * K);
  for (auto& v : x)
    v = static_cast<float>(Rnd() % 2001u) / 1000.0f - 1.0f;
  std::vector<double> ref(static_cast<std::size_t>(batch) * M, 0.0);
  for (int t = 0; t < batch; ++t)
    for (int r = 0; r < M; ++r) {
      double acc = 0;
      for (int j = 0; j < K; ++j)
        acc += static_cast<double>(wf32[static_cast<std::size_t>(r) * K + j]) *
               static_cast<double>(x[static_cast<std::size_t>(t) * K + j]);
      ref[static_cast<std::size_t>(t) * M + r] = acc;
    }

  void* dW = nullptr;
  float *dX = nullptr, *dY = nullptr;
  void* dQ8 = nullptr;
  HIPCK(hipMalloc(&dW, w.size()));
  HIPCK(hipMalloc(&dX, x.size() * sizeof(float)));
  HIPCK(hipMalloc(&dY, ref.size() * sizeof(float)));
  HIPCK(hipMemcpy(dW, w.data(), w.size(), hipMemcpyHostToDevice));
  HIPCK(
      hipMemcpy(dX, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  std::vector<float> got(ref.size(), 0);
  qh::LaunchBatchedQuantGEMMFp32(core::GgmlType::kQ8_0, dW, dX, dY, batch, M, K,
                                 nullptr);
  HIPCK(hipDeviceSynchronize());
  HIPCK(hipMemcpy(got.data(), dY, got.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  double rel_l2 = 0, max_rel = 0;
  ErrorNumbers(got, ref, &rel_l2, &max_rel);
  bool exact_ok = (rel_l2 < 1e-3) && (max_rel < 1e-3);
  std::printf("DENSE_PREQUANT_Q80 exact rel_l2=%.3g max_rel=%.3g %s\n", rel_l2,
              max_rel, exact_ok ? "PASS" : "FAIL");
  if (!exact_ok)
    g_fail = 1;

  const std::size_t q8b = qh::QuantizedActivationBytes(batch, K);
  HIPCK(hipMalloc(&dQ8, q8b));
  qh::LaunchQuantizeActivationQ8_1FromFp32(dX, dQ8, batch, K, nullptr);
  qh::LaunchBatchedQuantGEMMPreQuantized(core::GgmlType::kQ8_0, dW, dQ8, dY,
                                         batch, M, K, nullptr);
  HIPCK(hipDeviceSynchronize());
  HIPCK(hipMemcpy(got.data(), dY, got.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  ErrorNumbers(got, ref, &rel_l2, &max_rel);
  bool pq_ok =
      (rel_l2 < 1e-2) && std::isfinite(rel_l2) && std::isfinite(max_rel);
  std::printf("DENSE_PREQUANT_Q80 prequant rel_l2=%.3g max_rel=%.3g %s\n",
              rel_l2, max_rel, pq_ok ? "PASS" : "FAIL");
  if (!pq_ok)
    g_fail = 1;

  HIPCK(hipFree(dW));
  HIPCK(hipFree(dX));
  HIPCK(hipFree(dY));
  HIPCK(hipFree(dQ8));
  if (g_fail == 0)
    std::printf("DENSE_PREQUANT_TEST PASS\n");
  else
    std::printf("DENSE_PREQUANT_TEST FAIL\n");
  return g_fail != 0 ? 1 : 0;
}
