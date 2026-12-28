#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/modules/ffn.hpp"
#include "src/models/qwen/modules/layer_view.hpp"
#include "src/models/qwen/modules/module_ctx.hpp"
#include "src/models/qwen/modules/norm.hpp"
#include "src/models/qwen/modules/quant_gemm.hpp"
#include "src/models/qwen/modules/residual.hpp"
#include "tests/models/qwen/hip/support/bfloat16.hpp"
#include "tests/models/qwen/hip/support/comparisons.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

// Four sparse index weights must reproduce single-token rounding. Exercise
// both decode block sizes and prove unused rows and sentinels stay untouched.
void TestExactF32Rows(std::size_t k) {
  constexpr std::size_t m = 4, guard = 4, count = 8 * m + 2 * guard;
  std::vector<float> w(m * k), x(8 * k), got(count), ref(count);
  std::uint32_t state = 71;
  const auto sample = [&]() {
    state = state * 1664525u + 1013904223u;
    return (static_cast<int>(state >> 9) - 4194304) / 4194559.0F;
  };
  std::generate(w.begin(), w.end(), sample);
  std::generate(x.begin(), x.end(), sample);
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  float *dw = nullptr, *dx = nullptr, *out = nullptr, *base = nullptr;
  const std::size_t bytes = count * sizeof(float);
  HIP_CHECK(hipMalloc(&dw, w.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&out, bytes));
  HIP_CHECK(hipMalloc(&base, bytes));
  HIP_CHECK(
      hipMemcpy(dw, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  const auto launch = [&](std::size_t n, std::size_t cols) {
    return superroc::hip::TryLaunchExactF32Rows(dw, dx, out + guard, n, m, cols,
                                                stream);
  };
  superroc::test::Expect(!launch(0, k) && !launch(1, k) && !launch(9, k) &&
                             !launch(2, 0) && !launch(2, k - 1),
                         "invalid exact row shape accepted");
  for (std::size_t rows = 2; rows <= 8; ++rows) {
    HIP_CHECK(hipMemsetAsync(out, 0xff, bytes, stream));
    HIP_CHECK(hipMemsetAsync(base, 0xff, bytes, stream));
    for (std::size_t r = 0; r < rows; ++r) {
      superroc::hip::LaunchGEMV(dw, superroc::core::GgmlType::kF32, dx + r * k,
                                base + guard + r * m, m, k, stream);
    }
    superroc::test::Expect(launch(rows, k), "exact indexer launch declined");
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(ref.data(), base, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got.data(), out, bytes, hipMemcpyDeviceToHost));
    superroc::test::Expect(std::memcmp(ref.data(), got.data(), bytes) == 0,
                           "indexer weights differ from single-row GEMV");
    for (std::size_t i = 0; i < count; ++i) {
      const bool touched = i >= guard && i < guard + rows * m;
      std::uint32_t bits;
      std::memcpy(&bits, &got[i], sizeof(bits));
      superroc::test::Expect(
          touched ? std::isfinite(got[i]) : bits == 0xffffffffu,
          "indexer output or guard mismatch");
    }
  }
  HIP_CHECK(hipFree(dw));
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(out));
  HIP_CHECK(hipFree(base));
  HIP_CHECK(hipStreamDestroy(stream));
}

void TestGpuGEMV() {
  // Test 1: FP32 GEMV baseline fallback
  {
    const std::size_t M = 4;
    const std::size_t K = 8;
    std::vector<float> h_A(M * K, 1.0F);  // all ones
    std::vector<float> h_x(K, 2.0F);      // all twos
    std::vector<float> h_y(M, 0.0F);

    float *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
    HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x, K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, M * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * K * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(
        hipMemcpy(d_x, h_x.data(), K * sizeof(float), hipMemcpyHostToDevice));

    superroc::hip::LaunchGEMV(d_A, superroc::core::GgmlType::kF32, d_x, d_y, M,
                              K);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(
        hipMemcpy(h_y.data(), d_y, M * sizeof(float), hipMemcpyDeviceToHost));

    // Each row has K=8 ones * 2.0 = 16.0
    for (std::size_t m = 0; m < M; ++m) {
      superroc::test::ExpectNear(16.0F, h_y[m], 1e-4F,
                                 "FP32 GEMV result mismatch");
    }

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
  }

  // Test 2: BF16 Wave32 Single-Row, Dual-Row, Quad-Row and Qwen projection
  // shapes
  const std::vector<std::pair<std::size_t, std::size_t>> test_shapes = {
      {1, 256},     // Single row (kWave32SingleRow)
      {2, 512},     // Dual row (kWave32DualRow)
      {3, 256},     // Odd rows (kWave32SingleRow)
      {4, 512},     // Quad row (kWave32QuadRow)
      {64, 1024},   // Medium quad row
      {256, 4096},  // Large Qwen-like projection
  };

  for (const auto& [M, K] : test_shapes) {
    std::vector<std::uint16_t> h_A(M * K);
    std::vector<float> h_A_f32(M * K);
    std::vector<float> h_x(K);
    std::vector<float> h_y_ref(M, 0.0F);
    std::vector<float> h_y(M, 0.0F);

    for (std::size_t i = 0; i < M * K; ++i) {
      const float val =
          0.05F * static_cast<float>(static_cast<int>(i % 13) - 6);
      h_A_f32[i] = val;
      h_A[i] = superroc::test::FloatToBf16Bits(val);
    }
    for (std::size_t k = 0; k < K; ++k) {
      h_x[k] = 0.1F * static_cast<float>(static_cast<int>(k % 17) - 8);
    }

    // CPU reference computation
    for (std::size_t m = 0; m < M; ++m) {
      float dot = 0.0F;
      for (std::size_t k = 0; k < K; ++k) {
        dot += superroc::test::Bf16BitsToFloat(h_A[m * K + k]) * h_x[k];
      }
      h_y_ref[m] = dot;
    }

    void* d_A = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(std::uint16_t)));
    HIP_CHECK(hipMalloc(&d_x, K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_y, M * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * K * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(
        hipMemcpy(d_x, h_x.data(), K * sizeof(float), hipMemcpyHostToDevice));

    superroc::hip::LaunchGEMV(d_A, superroc::core::GgmlType::kBF16, d_x, d_y, M,
                              K);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(
        hipMemcpy(h_y.data(), d_y, M * sizeof(float), hipMemcpyDeviceToHost));

    std::cout << "M=" << M << " K=" << K
              << " h_A[0]=" << superroc::test::Bf16BitsToFloat(h_A[0])
              << " h_x[0]=" << h_x[0] << " ref[0]=" << h_y_ref[0]
              << " y[0]=" << h_y[0] << "\n";

    float max_diff = 0.0F;
    for (std::size_t m = 0; m < M; ++m) {
      max_diff = std::max(max_diff, OrInf(std::abs(h_y[m] - h_y_ref[m])));
    }
    std::cout << "Shape M=" << M << " K=" << K << " max diff=" << max_diff
              << " y[0]=" << h_y[0] << " ref[0]=" << h_y_ref[0] << "\n";
    superroc::test::Expect(max_diff < 1e-2F, "BF16 GEMV result mismatch");

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_y));
  }
}

void TestBatchedGEMM() {
  constexpr std::size_t batch = 4;
  constexpr std::size_t M = 8;
  constexpr std::size_t K = 16;

  std::vector<float> h_A(M * K, 1.5F);
  std::vector<float> h_X(batch * K);
  for (std::size_t b = 0; b < batch; ++b) {
    for (std::size_t k = 0; k < K; ++k) {
      h_X[b * K + k] = static_cast<float>(b + 1);
    }
  }
  std::vector<float> h_Y(batch * M, 0.0F);

  float *d_A = nullptr, *d_X = nullptr, *d_Y = nullptr;
  HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_X, batch * K * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_Y, batch * M * sizeof(float)));

  HIP_CHECK(
      hipMemcpy(d_A, h_A.data(), M * K * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_X, h_X.data(), batch * K * sizeof(float),
                      hipMemcpyHostToDevice));

  superroc::hip::LaunchBatchedGEMM(d_A, false, d_X, d_Y, batch, M, K);
  HIP_CHECK(hipDeviceSynchronize());

  HIP_CHECK(hipMemcpy(h_Y.data(), d_Y, batch * M * sizeof(float),
                      hipMemcpyDeviceToHost));

  for (std::size_t b = 0; b < batch; ++b) {
    const float expected =
        static_cast<float>(b + 1) * 1.5F * static_cast<float>(K);
    for (std::size_t m = 0; m < M; ++m) {
      const float diff = std::abs(h_Y[b * M + m] - expected);
      if (diff > 1e-4F) {
        std::cerr << "BatchedGEMM mismatch at b=" << b << " m=" << m
                  << " got=" << h_Y[b * M + m] << " expected=" << expected
                  << "\n";
        superroc::test::Expect(false, "batched GEMM result mismatch");
      }
    }
  }

  HIP_CHECK(hipFree(d_A));
  HIP_CHECK(hipFree(d_X));
  HIP_CHECK(hipFree(d_Y));
}

// From 8,192 inputs on, the one-row BF16 product runs on 256 or 512 lanes
// (gemm_route.hpp) while several rows keep 32: another order of addition, so
// the two differ in the last bits by design. No published file has a BF16
// matrix that wide. When this test finds them equal, the shape belongs into
// TestExactBf16SmallBatchGEMM.
void TestWideBf16RowsDifferByDesign() {
  constexpr std::size_t kRows = 8;
  constexpr std::size_t kM = 5120;
  constexpr std::size_t kK = 17408;
  std::vector<std::uint16_t> weights(kM * kK);
  std::vector<float> input(kRows * kK);
  std::uint32_t seed = 0x2545F491U;
  const auto random = [&seed] {
    seed = (seed * 1664525U) + 1013904223U;
    return (static_cast<float>(seed >> 8U) / 8388608.0F) - 1.0F;
  };
  for (auto& value : weights) {
    value = superroc::test::FloatToBf16Bits(random());
  }
  for (auto& value : input) {
    value = random();
  }
  void* d_weights = nullptr;
  float* d_input = nullptr;
  float* d_rows = nullptr;
  float* d_alone = nullptr;
  HIP_CHECK(hipMalloc(&d_weights, weights.size() * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_input, input.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_rows, kRows * kM * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_alone, kRows * kM * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_weights, weights.data(),
                      weights.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_input, input.data(), input.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  superroc::hip::LaunchExactBf16GEMMFp32SmallBatch(d_weights, d_input, d_rows,
                                                   kRows, kM, kK);
  for (std::size_t row = 0; row < kRows; ++row) {
    superroc::hip::LaunchGEMV(d_weights, superroc::core::GgmlType::kBF16,
                              d_input + (row * kK), d_alone + (row * kM), kM,
                              kK);
  }
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> rows(kRows * kM);
  std::vector<float> alone(kRows * kM);
  HIP_CHECK(hipMemcpy(rows.data(), d_rows, rows.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(alone.data(), d_alone, alone.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  std::size_t other = 0;
  float largest = 0.0F;
  double square = 0.0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    superroc::test::Expect(std::isfinite(rows[i]) && std::isfinite(alone[i]),
                           "wide BF16 product is not finite");
    other += rows[i] != alone[i] ? 1U : 0U;
    largest = std::max(largest, OrInf(std::abs(rows[i] - alone[i])));
    square += static_cast<double>(alone[i]) * alone[i];
  }
  const double rms = std::sqrt(square / static_cast<double>(rows.size()));
  std::cout << "wide BF16 rows: " << other << " of " << rows.size()
            << " values differ from the row alone, largest difference "
            << largest << ", value size " << rms << " (by design)\n";
  superroc::test::Expect(largest <= 1e-5 * rms,
                         "wide BF16 rows differ by more than rounding");
  superroc::test::Expect(other > 0,
                         "wide BF16 rows now equal the row alone: move this "
                         "shape to TestExactBf16SmallBatchGEMM");
  HIP_CHECK(hipFree(d_weights));
  HIP_CHECK(hipFree(d_input));
  HIP_CHECK(hipFree(d_rows));
  HIP_CHECK(hipFree(d_alone));
}

void TestExactBf16SmallBatchGEMM(std::size_t batch, std::size_t M = 65,
                                 std::size_t K = 264) {
  std::vector<std::uint16_t> h_A(M * K);
  std::vector<float> h_X(batch * K);
  for (std::size_t index = 0; index < h_A.size(); ++index) {
    const float value =
        0.03125F * static_cast<float>(static_cast<int>(index % 29) - 14);
    h_A[index] = superroc::test::FloatToBf16Bits(value);
  }
  for (std::size_t index = 0; index < h_X.size(); ++index) {
    h_X[index] =
        0.01563F * static_cast<float>(static_cast<int>(index % 37) - 18);
  }

  void* d_A = nullptr;
  float* d_X = nullptr;
  float* d_batched = nullptr;
  float* d_sequential = nullptr;
  HIP_CHECK(hipMalloc(&d_A, h_A.size() * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_X, h_X.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_batched, batch * M * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_sequential, batch * M * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_A, h_A.data(), h_A.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  superroc::hip::LaunchExactBf16GEMMFp32SmallBatch(d_A, d_X, d_batched, batch,
                                                   M, K);
  for (std::size_t token = 0; token < batch; ++token) {
    superroc::hip::LaunchGEMV(d_A, superroc::core::GgmlType::kBF16,
                              d_X + (token * K), d_sequential + (token * M), M,
                              K);
  }
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> h_batched(batch * M);
  std::vector<float> h_sequential(batch * M);
  HIP_CHECK(hipMemcpy(h_batched.data(), d_batched,
                      h_batched.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(h_sequential.data(), d_sequential,
                      h_sequential.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  superroc::test::Expect(
      std::memcmp(h_batched.data(), h_sequential.data(),
                  h_batched.size() * sizeof(float)) == 0,
      "exact BF16 small-batch GEMM differs from sequential decode");

  HIP_CHECK(hipFree(d_sequential));
  HIP_CHECK(hipFree(d_batched));
  HIP_CHECK(hipFree(d_X));
  HIP_CHECK(hipFree(d_A));
}

void TestHipblasGEMM() {
  hipblasHandle_t handle = nullptr;
  HIPBLAS_CHECK(hipblasCreate(&handle));

  constexpr std::size_t batch = 4;
  constexpr std::size_t M = 8;
  constexpr std::size_t K = 16;

  // Test FP32
  {
    std::vector<float> h_A(M * K, 1.5F);
    std::vector<float> h_X(batch * K);
    for (std::size_t b = 0; b < batch; ++b) {
      for (std::size_t k = 0; k < K; ++k) {
        h_X[b * K + k] = static_cast<float>(b + 1);
      }
    }
    std::vector<float> h_Y(batch * M, 0.0F);

    float *d_A = nullptr, *d_X = nullptr, *d_Y = nullptr;
    HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_X, batch * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_Y, batch * M * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * K * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_X, h_X.data(), batch * K * sizeof(float),
                        hipMemcpyHostToDevice));

    superroc::hip::LaunchHipblasGEMM(handle, d_A, false, d_X, d_Y, batch, M, K,
                                     nullptr);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_Y.data(), d_Y, batch * M * sizeof(float),
                        hipMemcpyDeviceToHost));

    for (std::size_t b = 0; b < batch; ++b) {
      const float expected =
          static_cast<float>(b + 1) * 1.5F * static_cast<float>(K);
      for (std::size_t m = 0; m < M; ++m) {
        const float diff = std::abs(h_Y[b * M + m] - expected);
        if (diff >= 1e-4F) {
          std::cerr << "Mismatch in FP32 HipblasGEMM at b=" << b << " m=" << m
                    << "\n";
          std::abort();
        }
      }
    }

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_Y));
  }

  // Test BF16
  {
    std::vector<std::uint16_t> h_A(M * K);
    for (std::size_t i = 0; i < M * K; ++i) {
      h_A[i] = superroc::test::FloatToBf16Bits(1.5F);
    }
    std::vector<float> h_X(batch * K);
    for (std::size_t b = 0; b < batch; ++b) {
      for (std::size_t k = 0; k < K; ++k) {
        h_X[b * K + k] = static_cast<float>(b + 1);
      }
    }
    std::vector<float> h_Y(batch * M, 0.0F);

    void* d_A = nullptr;
    float *d_X = nullptr, *d_Y = nullptr;
    void* d_x_bf16 = nullptr;
    HIP_CHECK(hipMalloc(&d_A, M * K * sizeof(std::uint16_t)));
    HIP_CHECK(hipMalloc(&d_X, batch * K * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_Y, batch * M * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_x_bf16, batch * K * sizeof(std::uint16_t)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), M * K * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_X, h_X.data(), batch * K * sizeof(float),
                        hipMemcpyHostToDevice));

    superroc::hip::LaunchHipblasGEMM(handle, d_A, true, d_X, d_Y, batch, M, K,
                                     d_x_bf16);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_Y.data(), d_Y, batch * M * sizeof(float),
                        hipMemcpyDeviceToHost));

    for (std::size_t b = 0; b < batch; ++b) {
      const float expected =
          static_cast<float>(b + 1) * 1.5F * static_cast<float>(K);
      for (std::size_t m = 0; m < M; ++m) {
        const float diff = std::abs(h_Y[b * M + m] - expected);
        if (diff >= 1e-2F) {
          std::cerr << "Mismatch in BF16 HipblasGEMM at b=" << b << " m=" << m
                    << " got=" << h_Y[b * M + m] << " expected=" << expected
                    << "\n";
          std::abort();
        }
      }
    }

    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_Y));
    HIP_CHECK(hipFree(d_x_bf16));
  }

  HIPBLAS_CHECK(hipblasDestroy(handle));
}

void TestHipblasLtGEMM() {
  constexpr std::size_t batch = 32;
  constexpr std::size_t m = 256;
  constexpr std::size_t k = 64;

  std::vector<std::uint16_t> h_a(m * k, superroc::test::FloatToBf16Bits(1.5F));
  std::vector<std::uint16_t> h_x(batch * k);
  for (std::size_t b = 0; b < batch; ++b) {
    const auto value =
        superroc::test::FloatToBf16Bits(static_cast<float>(b + 1));
    std::fill_n(h_x.begin() + static_cast<std::ptrdiff_t>(b * k), k, value);
  }
  std::vector<float> h_y(batch * m, 0.0F);

  void* d_a = nullptr;
  void* d_x = nullptr;
  float* d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_a, h_a.size() * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_y, h_y.size() * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));

  superroc::hip::HipblasLtGemm gemm;
  if (!gemm.RunBf16(d_a, d_x, d_y, batch, m, k)) {
    std::cerr << "hipBLASLt did not return a supported BF16 GEMM plan\n";
    std::abort();
  }
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float),
                      hipMemcpyDeviceToHost));

  for (std::size_t b = 0; b < batch; ++b) {
    const float expected =
        static_cast<float>(b + 1) * 1.5F * static_cast<float>(k);
    for (std::size_t row = 0; row < m; ++row) {
      if (std::abs(h_y[b * m + row] - expected) >= 1e-2F) {
        std::cerr << "hipBLASLt mismatch at batch=" << b << " row=" << row
                  << " got=" << h_y[b * m + row] << " expected=" << expected
                  << '\n';
        std::abort();
      }
    }
  }

  HIP_CHECK(hipFree(d_y));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_a));
}

#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "Qwen dense GEMM and BLAS ops test");
  if (device_status != superroc::test::kHipTestSuccess) {
    return device_status;
  }

  TestGpuGEMV();
  for (auto k : {4096U, 16380U, 16384U})
    TestExactF32Rows(k);
  TestBatchedGEMM();
  for (std::size_t batch : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
    TestExactBf16SmallBatchGEMM(batch);
  }
  for (const auto batch : {94U, 135U, 2048U})
    TestExactBf16SmallBatchGEMM(batch, 1024, 5120);
  TestExactBf16SmallBatchGEMM(135, 5120, 6144);
  TestExactBf16SmallBatchGEMM(135, 12288, 5120);
  TestWideBf16RowsDifferByDesign();
  TestHipblasGEMM();
  TestHipblasLtGEMM();
  std::cout << "Qwen dense GEMM and BLAS ops test passed on gfx1151.\n";
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen dense GEMM and BLAS ops test.\n";
  return 77;
#endif
}
