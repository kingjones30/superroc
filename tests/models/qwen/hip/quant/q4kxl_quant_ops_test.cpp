// opt-q4kxl: equivalence tests for every quantization format the Unsloth
// Qwen3.8-27B UD-Q4_K_XL shard uses.
//
// The shard mixes Q5_K, IQ4_XS, Q4_K, Q6_K, IQ4_NL, Q3_K and Q8_0, and all of
// them are now decoded on the GPU straight from their packed form. Two device
// routes consume that decode and both are checked here against the CPU oracles
// in ggml_dequant.cpp:
//
//   * the decode GEMV (LaunchQ8KBlockGEMV -> QuantWarpBlockDot), exact fp32
//   * the prefill WMMA GEMM (LaunchBatchedQuantGEMMPreQuantized ->
//     WKQuantA8BlockedWmmaGEMMKernel), which additionally quantizes the
//     activation to Q8_1, so it is checked against a CPU model of the same
//     W-quant x Q8-activation arithmetic rather than against exact fp32.
//
// Weight bytes are filled from a deterministic PRNG rather than from hand-set
// patterns: a wrong nibble order, scale-pair unpack or sign-mask index is only
// reliably caught when every field takes many distinct values.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

#include "tests/testing/or_inf.hpp"
#include "tests/testing/order_rounding.hpp"

using superroc::test::OrInf;

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/kernels/q4_0_gemv.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace {

std::vector<float> HalvesToFloats(const std::vector<std::uint16_t>& halves) {
  std::vector<float> out(halves.size());
  std::transform(halves.begin(), halves.end(), out.begin(),
                 [](std::uint16_t bits) {
                   __half h;
                   std::memcpy(&h, &bits, sizeof(h));
                   return __half2float(h);
                 });
  return out;
}

constexpr std::size_t kK = 1024;

struct FormatCase {
  superroc::core::GgmlType type;
  const char* name;
};

const FormatCase kFormats[] = {
    {superroc::core::GgmlType::kQ4_K, "Q4_K"},
    {superroc::core::GgmlType::kQ5_K, "Q5_K"},
    {superroc::core::GgmlType::kQ6_K, "Q6_K"},
    {superroc::core::GgmlType::kQ3_K, "Q3_K"},
    {superroc::core::GgmlType::kIQ4_NL, "IQ4_NL"},
    {superroc::core::GgmlType::kIQ4_XS, "IQ4_XS"},
    {superroc::core::GgmlType::kIQ3_S, "IQ3_S"},
    {superroc::core::GgmlType::kQ8_0, "Q8_0"},
    {superroc::core::GgmlType::kQ4_0_ROCMFP4, "ROCMFP4"},
    {superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST, "ROCMFP4_FAST"},
};

std::uint32_t NextRandom(std::uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

/// Fills a weight buffer with pseudo-random bytes. Half-precision scale fields
/// are overwritten with well-conditioned values so the comparison is not
/// dominated by denormals or infinities drawn from random bit patterns.
std::vector<std::uint8_t> MakeWeights(superroc::core::GgmlType type,
                                      std::size_t rows, std::size_t k,
                                      std::uint32_t seed) {
  const std::size_t row_bytes = superroc::quant::QuantizedRowBytes(type, k);
  std::vector<std::uint8_t> bytes(rows * row_bytes);
  std::uint32_t state = seed;
  for (auto& byte : bytes) {
    byte = static_cast<std::uint8_t>(NextRandom(state) & 0xFFU);
  }

  // fp16 values in [0.5, 1.0) keep every product comfortably in range.
  auto tame_half = [&](std::uint8_t* at) {
    const std::uint16_t bits =
        static_cast<std::uint16_t>(0x3800U | (NextRandom(state) & 0x03FFU));
    std::memcpy(at, &bits, sizeof(bits));
  };

  const std::size_t block_bytes = superroc::quant::QuantizedRowBytes(
      type, superroc::quant::QuantizedBlockElements(type));
  for (std::size_t off = 0; off < bytes.size(); off += block_bytes) {
    std::uint8_t* block = bytes.data() + off;
    switch (type) {
      case superroc::core::GgmlType::kQ4_K:
      case superroc::core::GgmlType::kQ5_K:
        tame_half(block);      // d
        tame_half(block + 2);  // dmin
        break;
      case superroc::core::GgmlType::kQ4_0_ROCMFP4:
        // Dual UE4M3 scales, one per 16-value half, kept in [0.5, 1.0).
        block[16] =
            static_cast<std::uint8_t>(0x38U | (NextRandom(state) & 0x07U));
        block[17] =
            static_cast<std::uint8_t>(0x38U | (NextRandom(state) & 0x07U));
        break;
      case superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST:
        // Single UE4M3 scale per 32-value block, kept in [0.5, 1.0).
        block[16] =
            static_cast<std::uint8_t>(0x38U | (NextRandom(state) & 0x07U));
        break;
      case superroc::core::GgmlType::kQ6_K:
        tame_half(block + 208);  // d is last
        break;
      case superroc::core::GgmlType::kQ3_K:
        tame_half(block + 108);  // d is last
        break;
      case superroc::core::GgmlType::kIQ4_NL:
      case superroc::core::GgmlType::kIQ4_XS:
      case superroc::core::GgmlType::kIQ3_S:
      case superroc::core::GgmlType::kQ8_0:
        tame_half(block);  // d is first
        break;
      default:
        break;
    }
  }
  return bytes;
}

float CpuDot(superroc::core::GgmlType type, const void* row,
             std::span<const float> x, std::size_t k) {
  switch (type) {
    case superroc::core::GgmlType::kQ4_K:
      return superroc::quant::DotProductQ4_K(row, x, k);
    case superroc::core::GgmlType::kQ5_K:
      return superroc::quant::DotProductQ5_K(row, x, k);
    case superroc::core::GgmlType::kQ6_K:
      return superroc::quant::DotProductQ6_K(row, x, k);
    case superroc::core::GgmlType::kQ3_K:
      return superroc::quant::DotProductQ3_K(row, x, k);
    case superroc::core::GgmlType::kIQ4_NL:
      return superroc::quant::DotProductIQ4_NL(row, x, k);
    case superroc::core::GgmlType::kIQ4_XS:
      return superroc::quant::DotProductIQ4_XS(row, x, k);
    case superroc::core::GgmlType::kIQ3_S:
      return superroc::quant::DotProductIQ3_S(row, x, k);
    case superroc::core::GgmlType::kQ4_0_ROCMFP4:
      return superroc::quant::DotProductROCMFP4_Dual(row, x, k);
    case superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return superroc::quant::DotProductROCMFP4_Fast(row, x, k);
    default:
      return superroc::quant::DotProductQ8_0(row, x, k);
  }
}

void Dequantize(superroc::core::GgmlType type, const void* row, float* out,
                std::size_t k) {
  switch (type) {
    case superroc::core::GgmlType::kQ4_K:
      superroc::quant::DequantizeQ4_K(row, out, k);
      return;
    case superroc::core::GgmlType::kQ5_K:
      superroc::quant::DequantizeQ5_K(row, out, k);
      return;
    case superroc::core::GgmlType::kQ6_K:
      superroc::quant::DequantizeQ6_K(row, out, k);
      return;
    case superroc::core::GgmlType::kQ3_K:
      superroc::quant::DequantizeQ3_K(row, out, k);
      return;
    case superroc::core::GgmlType::kIQ4_NL:
      superroc::quant::DequantizeIQ4_NL(row, out, k);
      return;
    case superroc::core::GgmlType::kIQ4_XS:
      superroc::quant::DequantizeIQ4_XS(row, out, k);
      return;
    case superroc::core::GgmlType::kIQ3_S:
      superroc::quant::DequantizeIQ3_S(row, out, k);
      return;
    case superroc::core::GgmlType::kQ4_0_ROCMFP4:
      superroc::quant::DequantizeROCMFP4_Dual(row, out, k);
      return;
    case superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST:
      superroc::quant::DequantizeROCMFP4_Fast(row, out, k);
      return;
    default:
      superroc::quant::DequantizeQ8_0(row, out, k);
      return;
  }
}

bool g_failed = false;

void Report(const char* what, const char* format, double worst,
            double tolerance) {
  const bool ok = worst <= tolerance;
  std::cout << (ok ? "[ OK ] " : "[FAIL] ") << what << " " << format
            << " worst relative error " << worst << " (tolerance " << tolerance
            << ")\n";
  if (!ok) {
    g_failed = true;
  }
}

/// The decode GEMV dequantizes to fp32 and accumulates in fp32, so it must
/// track the CPU oracle to rounding.
void TestDecodeGemv(const FormatCase& format) {
  constexpr std::size_t kM = 64;
  const auto weights = MakeWeights(format.type, kM, kK, 0x5EED1234U);

  std::vector<float> x(kK);
  std::uint32_t state = 0xA5A5A5A5U;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }

  void* d_w = nullptr;
  void* d_x = nullptr;
  void* d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_y, kM * sizeof(float)));
  HIP_CHECK(
      hipMemcpy(d_w, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  superroc::hip::LaunchQ8KBlockGEMV(d_w, format.type, static_cast<float*>(d_x),
                                    static_cast<float*>(d_y), kM, kK, nullptr);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> gpu(kM);
  HIP_CHECK(
      hipMemcpy(gpu.data(), d_y, kM * sizeof(float), hipMemcpyDeviceToHost));

  const std::size_t row_bytes =
      superroc::quant::QuantizedRowBytes(format.type, kK);
  std::vector<float> row_values(kK);
  double worst = 0.0;
  for (std::size_t row = 0; row < kM; ++row) {
    const float expected =
        CpuDot(format.type, weights.data() + (row * row_bytes), x, kK);
    // Normalize by the magnitude of the terms being summed, not by the result.
    // These dots are random-signed and cancel heavily, so |result| understates
    // the conditioning by orders of magnitude and would make the threshold a
    // measure of luck. Against sum|w_j x_j| the tolerance is a genuine bound on
    // per-term error, which is what actually distinguishes fp32 accumulation
    // noise from a mis-decoded field.
    Dequantize(format.type, weights.data() + (row * row_bytes),
               row_values.data(), kK);
    double magnitude = 0.0;
    for (std::size_t j = 0; j < kK; ++j) {
      magnitude += std::abs(static_cast<double>(row_values[j]) *
                            static_cast<double>(x[j]));
    }
    const double scale = std::max(1e-6, magnitude);
    worst = std::max(
        worst,
        OrInf(std::abs(static_cast<double>(gpu[row] - expected)) / scale));
  }
  Report("decode GEMV", format.name, worst, 1e-6);

  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_y));
}

/// The prefill GEMM quantizes the activation to Q8_1 per 32 elements, so the
/// reference must apply the same activation quantization before comparing.
void TestPrefillGemm(const FormatCase& format, std::size_t batch,
                     std::size_t kM = 128) {
  const auto weights = MakeWeights(format.type, kM, kK, 0x1BADB002U);

  std::vector<float> x(batch * kK);
  std::uint32_t state = 0xC0FFEEU;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }

  // CPU model of the device arithmetic: quantize each 32-element activation
  // block to int8 exactly as QuantizeActivationToQ8_1Kernel does, then take the
  // dot with the dequantized weight row.
  std::vector<float> x_requantized(x.size());
  for (std::size_t token = 0; token < batch; ++token) {
    for (std::size_t block = 0; block < kK / 32; ++block) {
      float max_abs = 0.0F;
      for (std::size_t j = 0; j < 32; ++j) {
        max_abs =
            std::max(max_abs, std::abs(x[(token * kK) + (block * 32) + j]));
      }
      const float d = max_abs / 127.0F;
      const float inverse = (d != 0.0F) ? (1.0F / d) : 0.0F;
      for (std::size_t j = 0; j < 32; ++j) {
        const std::size_t at = (token * kK) + (block * 32) + j;
        x_requantized[at] =
            d *
            static_cast<float>(static_cast<int>(std::round(x[at] * inverse)));
      }
    }
  }

  void* d_w = nullptr;
  void* d_x = nullptr;
  void* d_q8 = nullptr;
  void* d_y = nullptr;
  const std::size_t act_bytes =
      superroc::hip::QuantizedActivationBytes(batch, kK);
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_q8, act_bytes));
  HIP_CHECK(hipMalloc(&d_y, batch * kM * sizeof(float)));
  HIP_CHECK(
      hipMemcpy(d_w, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_y, 0, batch * kM * sizeof(float)));

  superroc::hip::LaunchQuantizeActivationQ8_1FromFp32(
      static_cast<const float*>(d_x), d_q8, batch, kK, nullptr);
  superroc::hip::LaunchBatchedQuantGEMMPreQuantized(
      format.type, d_w, d_q8, static_cast<float*>(d_y), batch, kM, kK, nullptr);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> gpu(batch * kM);
  HIP_CHECK(hipMemcpy(gpu.data(), d_y, gpu.size() * sizeof(float),
                      hipMemcpyDeviceToHost));

  const std::size_t row_bytes =
      superroc::quant::QuantizedRowBytes(format.type, kK);
  std::vector<float> row_values(kK);
  double worst = 0.0;
  for (std::size_t row = 0; row < kM; ++row) {
    Dequantize(format.type, weights.data() + (row * row_bytes),
               row_values.data(), kK);
    for (std::size_t token = 0; token < batch; ++token) {
      double expected = 0.0;
      double magnitude = 0.0;
      for (std::size_t j = 0; j < kK; ++j) {
        const double term =
            static_cast<double>(row_values[j]) *
            static_cast<double>(x_requantized[(token * kK) + j]);
        expected += term;
        magnitude += std::abs(term);
      }
      // See TestDecodeGemv: normalizing by sum|terms| rather than by |result|
      // keeps the threshold a bound on per-term error instead of a bound on how
      // much the sum happened to cancel.
      const double scale = std::max(1e-6, magnitude);
      worst = std::max(
          worst, OrInf(std::abs(static_cast<double>(gpu[(token * kM) + row]) -
                                expected) /
                       scale));
    }
  }
  Report(batch <= 8 ? "prefill GEMM (small batch)" : "prefill GEMM",
         format.name, worst, 1e-6);

  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_q8));
  HIP_CHECK(hipFree(d_y));
}

// Sessions that draft together read a four-bit drafter's head and feed-forward
// once: every session's row must equal the launch that serves it alone.
void TestDraftRowsExactness(std::size_t tokens, std::size_t rows,
                            std::size_t columns) {
  constexpr std::size_t kBlockBytes = 18;
  const std::size_t bytes = rows * (columns / 32) * kBlockBytes;
  std::vector<std::uint8_t> weights(2 * bytes);
  std::uint32_t state = 0x0F1E2D3CU;
  for (std::size_t offset = 0; offset < weights.size(); ++offset) {
    const std::size_t at = offset % kBlockBytes;
    const auto random = static_cast<std::uint8_t>(NextRandom(state) >> 9U);
    // Bytes 0-1 are a half-precision scale between 2^-8 and 2^-6.
    weights[offset] = at == 0   ? random
                      : at == 1 ? static_cast<std::uint8_t>(0x1CU + random % 8U)
                                : random;
  }
  std::vector<float> x(tokens * columns);
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_shared = nullptr;
  float* d_alone = nullptr;
  constexpr std::size_t kGuard = 64;
  const std::size_t outputs = tokens * rows;
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_shared, (outputs + kGuard) * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_alone, outputs * sizeof(float)));
  HIP_CHECK(
      hipMemcpy(d_w, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  const void* const up = static_cast<const std::uint8_t*>(d_w) + bytes;
  for (const bool swiglu : {false, true}) {
    HIP_CHECK(hipMemset(d_shared, 0xA5, (outputs + kGuard) * sizeof(float)));
    const bool launched =
        swiglu ? superroc::hip::TryLaunchQ4_0RowsSwiglu(
                     d_w, up, d_x, d_shared, tokens, rows, columns, nullptr)
               : superroc::hip::TryLaunchQ4_0RowsGemv(
                     d_w, d_x, d_shared, tokens, rows, columns, nullptr);
    for (std::size_t token = 0; token < tokens; ++token) {
      const float* const input = d_x + token * columns;
      float* const output = d_alone + token * rows;
      if (swiglu) {
        superroc::hip::LaunchQ4_0Swiglu(d_w, up, input, output, rows, columns,
                                        nullptr);
      } else {
        superroc::hip::LaunchQ4_0Gemv(d_w, input, output, rows, columns,
                                      nullptr);
      }
    }
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> shared(outputs + kGuard);
    std::vector<float> alone(outputs);
    HIP_CHECK(hipMemcpy(shared.data(), d_shared, shared.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(alone.data(), d_alone, alone.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    std::size_t mismatches = launched ? 0 : 1;
    std::size_t nonzero = 0;
    for (std::size_t index = 0; index < outputs; ++index) {
      mismatches += !std::isfinite(alone[index]) ||
                    std::bit_cast<std::uint32_t>(alone[index]) !=
                        std::bit_cast<std::uint32_t>(shared[index]);
      nonzero += alone[index] != 0.0F;
    }
    for (std::size_t index = outputs; index < shared.size(); ++index) {
      mismatches += std::bit_cast<std::uint32_t>(shared[index]) != 0xA5A5A5A5U;
    }
    const bool ok = mismatches == 0 && nonzero * 2 > outputs;
    std::cout << (ok ? "[ OK ] " : "[FAIL] ") << "draft rows "
              << (swiglu ? "feed-forward " : "matrix ") << rows << "x"
              << columns << " tokens " << tokens << " mismatches " << mismatches
              << " of " << outputs << "\n";
    if (!ok) {
      g_failed = true;
    }
  }
  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_shared));
  HIP_CHECK(hipFree(d_alone));
}

/// The small-batch draft path must be BIT-EXACT with the single-token decode
/// GEMV, not merely close: speculative verification accepts a drafted token
/// only if the verifier reproduces exactly what the unspeculated decode would
/// have emitted, so any reassociation at batch > 1 silently changes which
/// tokens are accepted.
void TestSmallBatchExactness(const FormatCase& format, std::size_t batch,
                             std::size_t rows = 64, std::size_t columns = kK) {
  const auto weights = MakeWeights(format.type, rows, columns, 0x2468ACE0U);

  std::vector<float> x(batch * columns);
  std::uint32_t state = 0x13579BDFU;
  for (auto& value : x) {
    const float unit =
        static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                           32768) /
        32768.0F;
    value = std::ldexp(unit, static_cast<int>(NextRandom(state) % 12U) - 6);
  }

  void* d_w = nullptr;
  void* d_x = nullptr;
  void* d_batched = nullptr;
  void* d_single = nullptr;
  HIP_CHECK(hipMalloc(&d_w, weights.size()));
  HIP_CHECK(hipMalloc(&d_x, x.size() * sizeof(float)));
  constexpr std::size_t guard_rows = 8;
  HIP_CHECK(hipMalloc(&d_batched, (batch + guard_rows) * rows * sizeof(float)));
  HIP_CHECK(
      hipMemset(d_batched, 0xA5, (batch + guard_rows) * rows * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_single, rows * sizeof(float)));
  HIP_CHECK(
      hipMemcpy(d_w, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  superroc::hip::LaunchBatchedQuantGEMMFp32(
      format.type, d_w, static_cast<const float*>(d_x),
      static_cast<float*>(d_batched), batch, rows, columns, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> batched((batch + guard_rows) * rows);
  HIP_CHECK(hipMemcpy(batched.data(), d_batched, batched.size() * sizeof(float),
                      hipMemcpyDeviceToHost));

  std::size_t mismatches = 0;
  for (std::size_t index = batch * rows; index < batched.size(); ++index)
    mismatches += std::bit_cast<std::uint32_t>(batched[index]) != 0xA5A5A5A5U;
  std::vector<float> single(rows);
  for (std::size_t token = 0; token < batch; ++token) {
    superroc::hip::LaunchQ8KBlockGEMV(
        d_w, format.type, static_cast<const float*>(d_x) + (token * columns),
        static_cast<float*>(d_single), rows, columns, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(single.data(), d_single, rows * sizeof(float),
                        hipMemcpyDeviceToHost));
    for (std::size_t row = 0; row < rows; ++row) {
      const float actual = batched[(token * rows) + row];
      if (!std::isfinite(actual) || !std::isfinite(single[row]) ||
          std::bit_cast<std::uint32_t>(actual) !=
              std::bit_cast<std::uint32_t>(single[row])) {
        ++mismatches;
      }
    }
  }

  std::cout << (mismatches == 0 ? "[ OK ] " : "[FAIL] ") << "batch " << batch
            << " bit-exact vs decode GEMV " << format.name << " mismatches "
            << mismatches << " of " << (batch * rows) << "\n";
  if (mismatches != 0) {
    g_failed = true;
  }

  HIP_CHECK(hipFree(d_w));
  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_batched));
  HIP_CHECK(hipFree(d_single));
}

// AR's fused FFN and verification must produce identical finite activations.
// Check separate and packed gate/up rows, including mixed quantization
// formats, two distinct inputs and incomplete row groups.
void TestFusedSwiGLU(superroc::core::GgmlType gate_type,
                     superroc::core::GgmlType up_type, std::size_t rows,
                     std::size_t columns) {
  using superroc::test::DeviceBuffer;
  constexpr std::size_t batch = 2;
  const DeviceBuffer<std::uint8_t> gate(
      MakeWeights(gate_type, rows, columns, 0x5EED1234U));
  const DeviceBuffer<std::uint8_t> up(
      MakeWeights(up_type, rows, columns, 0xA5A5A5A5U));
  std::vector<float> x(batch * columns);
  std::uint32_t state = 0x13579BDFU;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) *
            0.000001F;
  }
  const DeviceBuffer<float> input(x);
  DeviceBuffer<float> fused(batch * rows), gate_out(batch * rows),
      up_out(batch * rows), split(batch * rows);
  HIP_CHECK(hipMemset(fused.data(), 0xFF, batch * rows * sizeof(float)));
  HIP_CHECK(hipMemset(split.data(), 0xFF, batch * rows * sizeof(float)));
  for (std::size_t token = 0; token < batch; ++token) {
    superroc::hip::LaunchFusedSwiGLUGEMV(
        gate.data(), gate_type, up.data(), up_type,
        input.data() + token * columns, fused.data() + token * rows, rows,
        columns, nullptr);
  }
  superroc::hip::LaunchBatchedQuantGEMMFp32(gate_type, gate.data(),
                                            input.data(), gate_out.data(),
                                            batch, rows, columns, nullptr);
  superroc::hip::LaunchBatchedQuantGEMMFp32(up_type, up.data(), input.data(),
                                            up_out.data(), batch, rows, columns,
                                            nullptr);
  superroc::hip::LaunchBatchedSwiGLUActivation(gate_out.data(), up_out.data(),
                                               split.data(), nullptr,
                                               batch * rows, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto actual = fused.CopyToHost();
  const auto expected = split.CopyToHost();
  const auto gate_values = gate_out.CopyToHost();
  const auto up_values = up_out.CopyToHost();
  std::vector<float> packed_values(2 * batch * rows);
  for (std::size_t token = 0; token < batch; ++token) {
    std::copy_n(gate_values.data() + token * rows, rows,
                packed_values.data() + 2 * token * rows);
    std::copy_n(up_values.data() + token * rows, rows,
                packed_values.data() + (2 * token + 1) * rows);
  }
  const DeviceBuffer<float> packed_input(packed_values);
  DeviceBuffer<float> packed_output(batch * rows);
  HIP_CHECK(
      hipMemset(packed_output.data(), 0xFF, batch * rows * sizeof(float)));
  superroc::hip::LaunchPackedSwiGLUActivation(
      packed_input.data(), packed_output.data(), batch, rows, nullptr);
  HIP_CHECK(hipDeviceSynchronize());
  const auto packed = packed_output.CopyToHost();
  std::size_t mismatches = 0;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    if (!std::isfinite(actual[index]) || !std::isfinite(expected[index]) ||
        !std::isfinite(packed[index]) ||
        std::bit_cast<std::uint32_t>(actual[index]) !=
            std::bit_cast<std::uint32_t>(expected[index]) ||
        std::bit_cast<std::uint32_t>(packed[index]) !=
            std::bit_cast<std::uint32_t>(expected[index])) {
      ++mismatches;
    }
  }
  std::cout << (mismatches == 0 ? "[ OK ] " : "[FAIL] ")
            << "fused/packed SwiGLU vs verification "
            << superroc::core::ToString(gate_type) << "/"
            << superroc::core::ToString(up_type) << " " << rows << "x"
            << columns << ": " << mismatches << " of " << actual.size()
            << " differ\n";
  g_failed |= mismatches != 0;
}

// Concurrent fused projections must retain the scalar FFN result for each
// independent input, including the final incomplete output-row group.
void TestPackedProjectionSwiGLU(const FormatCase& format) {
  using superroc::test::DeviceBuffer;
  constexpr std::size_t rows = 17408;
  constexpr std::size_t columns = 5120;
  constexpr std::size_t max_batch = 64;
  const auto host_weights =
      MakeWeights(format.type, 2 * rows, columns, 0x627A1234U);
  const DeviceBuffer<std::uint8_t> weights(host_weights);
  std::vector<float> x(max_batch * columns);
  std::uint32_t state = 0x4712BDFU;
  for (auto& value : x) {
    value = static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                               32768) *
            0.000001F;
  }
  const DeviceBuffer<float> input(x);
  DeviceBuffer<float> scalar(max_batch * rows), batched(max_batch * rows);
  for (std::size_t token = 0; token < max_batch; ++token) {
    superroc::hip::LaunchFusedSwiGLUGEMV(
        weights.data(), format.type, weights.data() + host_weights.size() / 2,
        format.type, input.data() + token * columns,
        scalar.data() + token * rows, rows, columns, nullptr);
  }
  const auto expected = scalar.CopyToHost();
  for (const std::size_t batch : {14U, 16U, 32U, 48U, 64U}) {
    HIP_CHECK(
        hipMemset(batched.data(), 0xFF, max_batch * rows * sizeof(float)));
    const bool launched = superroc::hip::TryLaunchPackedQuantSwiGLUFp32(
        format.type, weights.data(), input.data(), batched.data(), batch, rows,
        columns, nullptr);
    const auto actual = batched.CopyToHost();
    std::size_t mismatches = 0;
    for (std::size_t index = 0; index < batch * rows; ++index) {
      if (!std::isfinite(actual[index]) || !std::isfinite(expected[index]) ||
          std::bit_cast<std::uint32_t>(actual[index]) !=
              std::bit_cast<std::uint32_t>(expected[index]))
        ++mismatches;
    }
    std::cout << (launched && mismatches == 0 ? "[ OK ] " : "[FAIL] ")
              << "packed projection/SwiGLU batch " << batch << " "
              << format.name << ": " << mismatches << " of " << batch * rows
              << " differ\n";
    g_failed |= !launched || mismatches != 0;
  }
}

// Compare against independently decoded weights and FP64 dot products, not
// against the quantized activation that the implementation itself produces.
// Every format shares this test; large and ragged tiles exercise both stores.
void TestFp16Prefill(const FormatCase& format, std::size_t rows,
                     std::size_t batch) {
  using superroc::test::DeviceBuffer;
  const auto weights = MakeWeights(format.type, rows, kK, 0x821314U);
  std::uint32_t state = 0x726135U;
  const auto value = [&] {
    return std::bit_cast<float>((NextRandom(state) & 0x807FFFFFU) |
                                0x3C000000U);
  };
  std::vector<float> x(batch * kK), gate(batch * rows);
  for (float& item : x)
    item = value();
  for (float& item : gate)
    item = value() * 32.0F;
  DeviceBuffer<std::uint8_t> d_weights(weights);
  DeviceBuffer<float> d_x(x), d_gate(gate), d_half_y(batch * rows),
      d_a8_y(batch * rows);
  DeviceBuffer<std::uint16_t> d_half_x(batch * kK);
  DeviceBuffer<std::uint8_t> d_q8(
      superroc::hip::QuantizedActivationBytes(batch, kK));
  superroc::hip::LaunchFloatToFp16(d_x.data(), d_half_x.data(), x.size(),
                                   nullptr);
  superroc::hip::LaunchBatchedQuantGEMMFp16(format.type, d_weights.data(),
                                            d_half_x.data(), d_half_y.data(),
                                            batch, rows, kK, nullptr);
  superroc::hip::LaunchQuantizeActivationQ8_1FromFp32(d_x.data(), d_q8.data(),
                                                      batch, kK, nullptr);
  superroc::hip::LaunchBatchedQuantGEMMPreQuantized(
      format.type, d_weights.data(), d_q8.data(), d_a8_y.data(), batch, rows,
      kK, nullptr);
  const auto actual = d_half_y.CopyToHost();
  const auto a8 = d_a8_y.CopyToHost();
  bool passed = std::ranges::all_of(
      actual, [](float item) { return std::isfinite(item); });
  double half_error = 0.0, a8_error = 0.0, half_max = 0.0, a8_max = 0.0;
  std::vector<float> decoded(kK);
  const std::size_t row_bytes =
      superroc::quant::QuantizedRowBytes(format.type, kK);
  for (std::size_t sample = 0; sample < 256; ++sample) {
    const std::size_t row = (sample * 137 + 17) % rows;
    const std::size_t token = (sample * 61 + 7) % batch;
    Dequantize(format.type, weights.data() + row * row_bytes, decoded.data(),
               kK);
    double expected = 0.0;
    for (std::size_t j = 0; j < kK; ++j)
      expected += static_cast<double>(decoded[j]) * x[token * kK + j];
    const double error_half = actual[token * rows + row] - expected;
    const double error_a8 = a8[token * rows + row] - expected;
    half_error += error_half * error_half;
    a8_error += error_a8 * error_a8;
    half_max = std::max(half_max, std::abs(error_half));
    a8_max = std::max(a8_max, std::abs(error_a8));
  }
  passed &= half_error < a8_error * 0.25 && half_max < a8_max;

  // The residual must be added after the complete dot product, including
  // when the output reuses the live residual buffer.
  DeviceBuffer<float> d_residual(gate), d_residual_expected(batch * rows);
  superroc::hip::LaunchBatchedResidualAdd(d_gate.data(), d_half_y.data(),
                                          d_residual_expected.data(), batch,
                                          rows, nullptr);
  superroc::hip::LaunchBatchedQuantGEMMResidualFp16(
      format.type, d_weights.data(), d_half_x.data(), d_residual.data(), batch,
      rows, kK, nullptr);
  const auto residual = d_residual.CopyToHost();
  const auto residual_expected = d_residual_expected.CopyToHost();
  passed &= std::memcmp(residual.data(), residual_expected.data(),
                        residual.size() * sizeof(float)) == 0;

  if (rows >= 4096) {
    // This is the production alias epoch: the up buffer holds the half
    // activation after the up projection, while the norm input stays live.
    DeviceBuffer<float> d_activation(batch * rows), d_up_storage(batch * rows);
    DeviceBuffer<std::uint16_t> d_expected(batch * rows);
    superroc::hip::LaunchBatchedSwiGLUActivation(d_gate.data(), d_half_y.data(),
                                                 d_activation.data(), nullptr,
                                                 batch * rows, nullptr);
    superroc::hip::LaunchFloatToFp16(d_activation.data(), d_expected.data(),
                                     batch * rows, nullptr);
    superroc::hip::LaunchBatchedQuantGEMMSwiGLUFp16(
        format.type, d_weights.data(), d_half_x.data(), d_gate.data(),
        d_up_storage.data(), batch, rows, kK, nullptr);
    std::vector<std::uint16_t> fused(batch * rows);
    HIP_CHECK(hipMemcpy(fused.data(), d_up_storage.data(),
                        fused.size() * sizeof(std::uint16_t),
                        hipMemcpyDeviceToHost));
    passed &= fused == d_expected.CopyToHost();
    passed &= std::ranges::all_of(
        fused, [](std::uint16_t bits) { return (bits & 0x7C00U) != 0x7C00U; });

    // Independent gate and up matrices catch swapped fragments. Compare the
    // paired kernel with two standalone projections and the activation.
    // Synthetic block scales are much larger than model weights; bound both
    // projections so their product remains representable in FP16.
    auto paired_input = x;
    for (float& item : paired_input)
      item *= 0.03125F;
    d_x.CopyFrom(paired_input);
    superroc::hip::LaunchFloatToFp16(d_x.data(), d_half_x.data(), x.size(),
                                     nullptr);
    superroc::hip::LaunchBatchedQuantGEMMFp16(format.type, d_weights.data(),
                                              d_half_x.data(), d_half_y.data(),
                                              batch, rows, kK, nullptr);
    DeviceBuffer<std::uint8_t> d_gate_weights(
        MakeWeights(format.type, rows, kK, 0x173841U));
    superroc::hip::LaunchBatchedQuantGEMMFp16(
        format.type, d_gate_weights.data(), d_half_x.data(), d_gate.data(),
        batch, rows, kK, nullptr);
    superroc::hip::LaunchBatchedSwiGLUActivation(d_gate.data(), d_half_y.data(),
                                                 d_activation.data(), nullptr,
                                                 batch * rows, nullptr);
    superroc::hip::LaunchFloatToFp16(d_activation.data(), d_expected.data(),
                                     batch * rows, nullptr);
    const bool paired = superroc::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
        format.type, format.type, d_gate_weights.data(), d_weights.data(),
        d_half_x.data(), d_up_storage.data(), batch, rows, kK, nullptr);
    const bool supported =
        format.type == superroc::core::GgmlType::kQ4_K ||
        format.type == superroc::core::GgmlType::kQ5_K ||
        format.type == superroc::core::GgmlType::kQ6_K ||
        format.type == superroc::core::GgmlType::kIQ4_XS ||
        format.type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
        format.type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
    passed &= paired == supported;
    if (paired) {
      HIP_CHECK(hipMemcpy(fused.data(), d_up_storage.data(),
                          fused.size() * sizeof(std::uint16_t),
                          hipMemcpyDeviceToHost));
      // The large tiles of our own 4-bit types start their sums at columns of
      // their own, the paired launch at others than the two single ones.
      const auto single = d_expected.CopyToHost();
      passed &=
          superroc::test::FirstOutsideOrderRounding(
              HalvesToFloats(single), HalvesToFloats(fused)) == single.size();
      passed &= std::ranges::all_of(fused, [](std::uint16_t bits) {
        return (bits & 0x7C00U) != 0x7C00U;
      });
    }
  }
  std::cout << (passed ? "[ OK ] " : "[FAIL] ") << "FP16 prefill "
            << format.name << " " << rows << "x" << kK << " batch=" << batch
            << " FP64 RMSE ratio=" << std::sqrt(half_error / a8_error) << '\n';
  g_failed |= !passed;
}

/// Rows whose width is no multiple of 64: whole tiles must stop at the end of
/// a row all the same.
void TestFp16PrefillWidth(const FormatCase& format, std::size_t rows,
                          std::size_t batch, std::size_t k) {
  using superroc::test::DeviceBuffer;
  const auto weights = MakeWeights(format.type, rows, k, 0x511937U);
  std::uint32_t state = 0x260117U;
  std::vector<float> x(batch * k);
  for (float& item : x)
    item =
        std::bit_cast<float>((NextRandom(state) & 0x807FFFFFU) | 0x3C000000U);
  DeviceBuffer<std::uint8_t> d_weights(weights);
  DeviceBuffer<float> d_x(x), d_y(batch * rows);
  DeviceBuffer<std::uint16_t> d_half_x(batch * k);
  superroc::hip::LaunchFloatToFp16(d_x.data(), d_half_x.data(), x.size(),
                                   nullptr);
  superroc::hip::LaunchBatchedQuantGEMMFp16(format.type, d_weights.data(),
                                            d_half_x.data(), d_y.data(), batch,
                                            rows, k, nullptr);
  const auto actual = d_y.CopyToHost();
  std::vector<float> decoded(k);
  const std::size_t row_bytes =
      superroc::quant::QuantizedRowBytes(format.type, k);
  double worst = 0.0;
  for (std::size_t sample = 0; sample < 256; ++sample) {
    const std::size_t row = (sample * 137 + 17) % rows;
    const std::size_t token = (sample * 61 + 7) % batch;
    Dequantize(format.type, weights.data() + row * row_bytes, decoded.data(),
               k);
    double expected = 0.0, size = 0.0;
    for (std::size_t j = 0; j < k; ++j) {
      const double part = static_cast<double>(decoded[j]) * x[token * k + j];
      expected += part;
      size += std::abs(part);
    }
    const double error = std::abs(actual[token * rows + row] - expected) / size;
    worst = std::max(worst, superroc::test::OrInf(error));
  }
  const bool passed = worst < 1e-3;
  std::cout << (passed ? "[ OK ] " : "[FAIL] ") << "FP16 prefill "
            << format.name << " " << rows << "x" << k << " batch=" << batch
            << " largest error=" << worst << '\n';
  g_failed |= !passed;
}

void TestFp16MixedPair(superroc::core::GgmlType gate_type,
                       superroc::core::GgmlType up_type, std::size_t rows,
                       std::size_t batch) {
  using superroc::test::DeviceBuffer;
  constexpr std::size_t kK = 768;
  std::uint32_t state = 0x493578U;
  std::vector<float> input(batch * kK);
  // Match the bounded inputs used by the same-format fusion test: synthetic
  // quantization scales are much larger than the checkpoint's scales.
  for (float& item : input)
    item =
        std::bit_cast<float>((NextRandom(state) & 0x807FFFFFU) | 0x3C000000U) *
        0.03125F;
  DeviceBuffer<std::uint8_t> gate_weights(
      MakeWeights(gate_type, rows, kK, 0x173841U));
  DeviceBuffer<std::uint8_t> up_weights(
      MakeWeights(up_type, rows, kK, 0x639482U));
  DeviceBuffer<float> x(input), gate(batch * rows), up(batch * rows),
      activation(batch * rows), output(batch * rows);
  DeviceBuffer<std::uint16_t> half_x(input.size()), expected(batch * rows);
  superroc::hip::LaunchFloatToFp16(x.data(), half_x.data(), input.size(),
                                   nullptr);
  superroc::hip::LaunchBatchedQuantGEMMFp16(gate_type, gate_weights.data(),
                                            half_x.data(), gate.data(), batch,
                                            rows, kK, nullptr);
  superroc::hip::LaunchBatchedQuantGEMMFp16(up_type, up_weights.data(),
                                            half_x.data(), up.data(), batch,
                                            rows, kK, nullptr);
  superroc::hip::LaunchBatchedSwiGLUActivation(gate.data(), up.data(),
                                               activation.data(), nullptr,
                                               batch * rows, nullptr);
  superroc::hip::LaunchFloatToFp16(activation.data(), expected.data(),
                                   batch * rows, nullptr);
  bool passed = superroc::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
      gate_type, up_type, gate_weights.data(), up_weights.data(), half_x.data(),
      output.data(), batch, rows, kK, nullptr);
  std::vector<std::uint16_t> actual(batch * rows);
  HIP_CHECK(hipMemcpy(actual.data(), output.data(),
                      actual.size() * sizeof(std::uint16_t),
                      hipMemcpyDeviceToHost));
  const auto reference = expected.CopyToHost();
  std::size_t mismatches = 0, nonfinite = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    mismatches += actual[i] != reference[i];
    nonfinite +=
        (actual[i] & 0x7C00U) == 0x7C00U || (reference[i] & 0x7C00U) == 0x7C00U;
  }
  passed &= mismatches == 0 && nonfinite == 0;
  std::cout << (passed ? "[ OK ] " : "[FAIL] ") << "FP16 mixed gate/up "
            << static_cast<int>(gate_type) << "/" << static_cast<int>(up_type)
            << " rows=" << rows << " batch=" << batch
            << " mismatches=" << mismatches << " nonfinite=" << nonfinite
            << '\n';
  g_failed |= !passed;
}

void TestFp16Norm() {
  using superroc::test::DeviceBuffer;
  // A full chunk exposes rare FP16 ties affected by contracting the first
  // two squared values in a different order.
  constexpr std::size_t dim = 5120, batch = 2048, elements = batch * dim;
  std::uint32_t state = 0x764203U;
  const auto value = [&] {
    return std::bit_cast<float>((NextRandom(state) & 0x807FFFFFU) |
                                0x3F000000U);
  };
  std::vector<float> input(elements), residual(elements), weight(dim);
  for (float& item : input)
    item = value();
  for (float& item : residual)
    item = value();
  for (float& item : weight)
    item = value();
  DeviceBuffer<float> d_input(input), d_residual(residual), d_weight(weight),
      d_sum(elements), d_norm(elements);
  DeviceBuffer<std::uint16_t> d_expected(elements), d_actual(elements);
  for (bool add_residual : {false, true}) {
    d_input.CopyFrom(input);
    if (add_residual)
      superroc::hip::LaunchBatchedResidualAdd(
          d_input.data(), d_residual.data(), d_sum.data(), batch, dim, nullptr);
    else
      d_sum.CopyFrom(input);
    superroc::hip::LaunchBatchedRMSNorm(d_sum.data(), d_weight.data(),
                                        d_norm.data(), nullptr, batch, dim,
                                        1e-6F, nullptr);
    superroc::hip::LaunchFloatToFp16(d_norm.data(), d_expected.data(), elements,
                                     nullptr);
    superroc::hip::LaunchBatchedRMSNormFp16(
        d_input.data(), add_residual ? d_residual.data() : nullptr,
        d_weight.data(), add_residual ? d_input.data() : nullptr,
        d_actual.data(), batch, dim, 1e-6F, nullptr);
    bool passed = d_actual.CopyToHost() == d_expected.CopyToHost();
    if (add_residual) {
      const auto actual_sum = d_input.CopyToHost();
      const auto expected_sum = d_sum.CopyToHost();
      passed &= std::memcmp(actual_sum.data(), expected_sum.data(),
                            elements * sizeof(float)) == 0;
    }
    std::cout << (passed ? "[ OK ] " : "[FAIL] ")
              << "FP16 norm/residual rounding, residual=" << add_residual
              << '\n';
    g_failed |= !passed;
  }
}

}  // namespace

int main() {
  TestFp16Norm();
  for (const auto& format : kFormats) {
    TestFp16Prefill(format, 4097, 257);
    if (format.type == superroc::core::GgmlType::kQ4_K ||
        format.type == superroc::core::GgmlType::kQ5_K) {
      TestFp16Prefill(format, 4096, 256);
    }
  }
  TestFp16Prefill({superroc::core::GgmlType::kQ8_0, "Q8_0"}, 48, 129);
  TestFp16Prefill({superroc::core::GgmlType::kQ6_K, "Q6_K"}, 1057, 129);
  TestFp16Prefill({superroc::core::GgmlType::kIQ4_NL, "IQ4_NL"}, 48, 129);
  TestFp16Prefill({superroc::core::GgmlType::kIQ4_XS, "IQ4_XS"}, 1057, 129);
  // Attention K/V projections use the larger tile at long prefill widths.
  // An incomplete final token tile must preserve the same FP32 dot order.
  for (const auto& format :
       {FormatCase{superroc::core::GgmlType::kQ4_K, "Q4_K"},
        FormatCase{superroc::core::GgmlType::kQ5_K, "Q5_K"},
        FormatCase{superroc::core::GgmlType::kQ6_K, "Q6_K"},
        FormatCase{superroc::core::GgmlType::kQ8_0, "Q8_0"}}) {
    TestFp16Prefill(format, 1024, 1025);
  }
  for (const auto& format : kFormats) {
    TestDecodeGemv(format);
  }
  for (const auto& format : kFormats) {
    TestPrefillGemm(format, 4);
    TestPrefillGemm(format, 128);
    // 128 is narrower and 288 wider than the 256-token macro tile the wide
    // route launches, so between them they cover a partially and a fully
    // populated token block plus a ragged tail.
    TestPrefillGemm(format, 288);
    if (format.type == superroc::core::GgmlType::kQ4_K ||
        format.type == superroc::core::GgmlType::kQ5_K ||
        format.type == superroc::core::GgmlType::kQ6_K ||
        format.type == superroc::core::GgmlType::kQ8_0) {
      // Native wave64: partial token tiles and a partial output-row tile.
      TestPrefillGemm(format, 129, 1057);
    }
    if (format.type == superroc::core::GgmlType::kIQ4_XS) {
      TestPrefillGemm(format, 129, 1024);
    }
  }
  for (const auto& format :
       {FormatCase{superroc::core::GgmlType::kQ4_0_ROCMFP4, "ROCMFP4"},
        FormatCase{superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST,
                   "ROCMFP4_FAST"}}) {
    for (const std::size_t batch : {128U, 129U, 255U, 256U, 1024U}) {
      TestPrefillGemm(format, batch);
    }
    for (const std::size_t batch : {200U, 256U, 1024U}) {
      TestFp16PrefillWidth(format, 1024, batch, 1024);
      TestFp16PrefillWidth(format, 1024, batch, 1056);
    }
  }
  for (const auto& format : kFormats) {
    if (format.type == superroc::core::GgmlType::kQ8_0) {
      continue;  // Q8_0's concurrent projection shapes are checked below.
    }
    for (const std::size_t batch :
         {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
          std::size_t{5}, std::size_t{6}, std::size_t{7}, std::size_t{8}}) {
      TestSmallBatchExactness(format, batch);
    }
  }
  TestSmallBatchExactness({superroc::core::GgmlType::kQ4_K, "Q4_K"}, 8, 1280,
                          5120);
  // The 2048-wide family, rows of several requests in one read: its output
  // head.
  for (const std::size_t batch :
       {9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U, 21U, 25U, 32U}) {
    TestSmallBatchExactness({superroc::core::GgmlType::kQ6_K, "Q6_K head"},
                            batch, 248320, 2048);
    // Its recurrence projections, on the path of a mixed-type group.
    TestSmallBatchExactness(
        {superroc::core::GgmlType::kQ4_0_ROCMFP4, "ROCMFP4"}, batch, 8192,
        2048);
    TestSmallBatchExactness(
        {superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST, "ROCMFP4_FAST"}, batch,
        4096, 2048);
  }
  for (std::size_t tokens = 2; tokens <= 8; ++tokens) {
    TestDraftRowsExactness(tokens, 67, 5120);
    TestDraftRowsExactness(tokens, 1024, 17408);
  }
  const FormatCase q8{superroc::core::GgmlType::kQ8_0, "Q8_0"};
  TestSmallBatchExactness(q8, 16, 34816, 5120);
  TestSmallBatchExactness(q8, 32, 10240, 5120);
  TestSmallBatchExactness(q8, 64, 5120, 17408);
  TestSmallBatchExactness(q8, 24, 34816, 5120);
  TestSmallBatchExactness(q8, 24, 10240, 5120);
  TestSmallBatchExactness(q8, 36, 5120, 17408);
  TestSmallBatchExactness(q8, 36, 5120, 6144);
  for (const auto batch : {17U, 23U, 25U, 31U, 33U, 35U}) {
    TestSmallBatchExactness(q8, batch, 34816, 5120);
    TestSmallBatchExactness(q8, batch, 5120, 17408);
  }
  TestSmallBatchExactness(q8, 19, 10240, 5120);
  TestSmallBatchExactness(q8, 28, 5120, 6144);
  // Production IQ4 verification shapes cover the two lane partials, grouped
  // requests and the longer down projection with independent token inputs.
  const FormatCase iq4{superroc::core::GgmlType::kIQ4_XS, "IQ4_XS"};
  TestSmallBatchExactness(iq4, 12, 34816, 5120);
  TestSmallBatchExactness(iq4, 28, 34816, 5120);
  TestSmallBatchExactness(iq4, 16, 5120, 17408);
  TestSmallBatchExactness(iq4, 42, 5120, 17408);
  using Type = superroc::core::GgmlType;
  // Q3_K and IQ4_NL FFNs share complete fourteen/sixteen-position groups,
  // including multiple requests and the last incomplete output-row tile.
  for (const auto& format :
       {FormatCase{Type::kQ3_K, "Q3_K"}, FormatCase{Type::kIQ4_NL, "IQ4_NL"}}) {
    for (const std::size_t batch : {14U, 32U, 42U, 64U})
      TestSmallBatchExactness(format, batch, 17408, 5120);
  }
  // Individual gate/up matrices keep fourteen-row blocks intact, including
  // three concurrent groups that previously needed a separate short tail.
  for (const auto& format : {FormatCase{Type::kQ4_K, "Q4_K"},
                             FormatCase{Type::kQ5_K, "Q5_K"}, iq4}) {
    TestSmallBatchExactness(format, 8, 34816, 5120);
    TestSmallBatchExactness(format, 8, 5120, 17408);
    TestSmallBatchExactness(format, 14, 17408, 5120);
    TestSmallBatchExactness(format, 42, 17408, 5120);
    TestPackedProjectionSwiGLU(format);
  }
  const std::pair<Type, Type> fused_formats[] = {
      {Type::kQ4_K, Type::kQ4_K},     {Type::kQ5_K, Type::kQ5_K},
      {Type::kIQ4_XS, Type::kIQ4_XS}, {Type::kQ4_K, Type::kQ5_K},
      {Type::kIQ4_XS, Type::kQ4_K},   {Type::kIQ4_XS, Type::kQ5_K},
      {Type::kQ4_K, Type::kIQ4_XS}};
  for (const auto& [gate, up] : fused_formats) {
    TestFusedSwiGLU(gate, up, 66, 768);
    if (gate != up) {
      // Different byte strides, full tiles, and both row and token tails.
      TestFp16MixedPair(gate, up, 256, 256);
      TestFp16MixedPair(gate, up, 263, 259);
    }
  }
  // Additional FP16 pairs cover the remaining FFN layers in this checkpoint.
  // Keep complete tiles and independently ragged row/token tails.
  for (const auto& [gate, up] : {std::pair{Type::kQ6_K, Type::kQ5_K},
                                 std::pair{Type::kIQ4_XS, Type::kQ3_K},
                                 std::pair{Type::kQ3_K, Type::kIQ4_XS},
                                 std::pair{Type::kIQ4_NL, Type::kIQ4_XS},
                                 std::pair{Type::kIQ4_NL, Type::kQ5_K},
                                 std::pair{Type::kQ5_K, Type::kIQ4_NL}}) {
    TestFp16MixedPair(gate, up, 256, 256);
    TestFp16MixedPair(gate, up, 263, 259);
  }
  TestFusedSwiGLU(Type::kQ4_K, Type::kQ5_K, 65, 768);
  TestFusedSwiGLU(Type::kQ8_0, Type::kQ8_0, 17408, 5120);
  TestFusedSwiGLU(Type::kQ6_K, Type::kQ6_K, 17408, 5120);
  if (g_failed) {
    std::cerr << "q4kxl quant equivalence FAILED\n";
    return 1;
  }
  std::cout << "q4kxl quant equivalence passed\n";
  return 0;
}

#else
int main() {
  return 0;
}
#endif
