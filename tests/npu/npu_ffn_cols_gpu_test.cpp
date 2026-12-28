// The GPU's gate and up kernel on its leading columns only: the values of the
// full product in those columns, and nothing written in the others. GPU, no
// NPU.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"

namespace {

using superroc::core::GgmlType;

int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      ++failures;                                                      \
      std::cerr << "FAIL " << #cond << " (line " << __LINE__ << ")\n"; \
    }                                                                  \
  } while (0)

constexpr std::size_t kBatch = 512;
constexpr std::size_t kColumns = 2048;
constexpr std::size_t kInput = 5120;
constexpr std::uint16_t kUntouched = 0x7E00;  // Quiet NaN.

void Must(hipError_t status) {
  if (status != hipSuccess) {
    std::cerr << "HIP: " << hipGetErrorString(status) << "\n";
    std::exit(1);
  }
}

struct Free {
  void operator()(void* p) const { (void)hipFree(p); }
};

template<typename T>
std::unique_ptr<T, Free> OnGpu(const std::vector<T>& values) {
  T* p = nullptr;
  Must(hipMalloc(&p, values.size() * sizeof(T)));
  Must(hipMemcpy(p, values.data(), values.size() * sizeof(T),
                 hipMemcpyHostToDevice));
  return std::unique_ptr<T, Free>(p);
}

// Rows of the Q4_K family with small, finite scales.
std::vector<std::uint8_t> Weights(GgmlType type, std::mt19937& random) {
  std::vector<std::uint8_t> bytes(
      superroc::quant::EncodedSizeBytes(type, kInput * kColumns));
  for (std::uint8_t& b : bytes)
    b = static_cast<std::uint8_t>(random());
  const std::size_t block = superroc::quant::EncodedSizeBytes(type, 256);
  // The two half-precision scales stand at the start of a Q4_K or Q5_K block
  // and at the end of a Q6_K one, which has a single scale.
  const std::uint16_t scale = 0x1400;
  for (std::size_t i = 0; i < bytes.size(); i += block) {
    if (type == GgmlType::kQ6_K) {
      std::memcpy(&bytes[i + block - 2], &scale, 2);
    } else {
      std::memcpy(&bytes[i], &scale, 2);
      std::memcpy(&bytes[i + 2], &scale, 2);
    }
  }
  return bytes;
}

void TestPair(GgmlType gate_type, GgmlType up_type) {
  std::mt19937 random(7);
  const auto gate = OnGpu(Weights(gate_type, random));
  const auto up = OnGpu(Weights(up_type, random));
  std::uniform_real_distribution<float> even(-1.0F, 1.0F);
  std::vector<__half> rows(kBatch * kInput);
  for (__half& h : rows)
    h = __float2half(even(random));
  const auto x = OnGpu(rows);
  const auto run = [&](std::size_t limit, bool* launched) {
    const auto y =
        OnGpu(std::vector<std::uint16_t>(kBatch * kColumns, kUntouched));
    *launched = superroc::hip::TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
        gate_type, up_type, gate.get(), up.get(), x.get(), y.get(), kBatch,
        kColumns, kInput, nullptr, limit);
    Must(hipDeviceSynchronize());
    std::vector<std::uint16_t> out(kBatch * kColumns);
    Must(hipMemcpy(out.data(), y.get(), out.size() * 2, hipMemcpyDeviceToHost));
    return out;
  };
  bool launched = false;
  const auto full = run(0, &launched);
  CHECK(launched);
  // Two no-op launches otherwise agree on every untouched output.
  std::size_t invalid = 0;
  std::size_t nonzero = 0;
  for (const std::uint16_t bits : full) {
    invalid += (bits & 0x7C00U) == 0x7C00U;
    nonzero += (bits & 0x7FFFU) != 0;
  }
  CHECK(invalid == 0);
  CHECK(nonzero > full.size() / 2);
  for (const std::size_t limit : {std::size_t{640}, std::size_t{1024}}) {
    const auto part = run(limit, &launched);
    CHECK(launched);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < part.size(); ++i)
      wrong += part[i] != (i % kColumns < limit ? full[i] : kUntouched);
    CHECK(wrong == 0);
  }
  (void)run(600, &launched);
  CHECK(!launched);
  (void)run(kColumns + 128, &launched);
  CHECK(!launched);
}

}  // namespace

int main() {
  TestPair(GgmlType::kQ4_K, GgmlType::kQ4_K);
  TestPair(GgmlType::kQ5_K, GgmlType::kQ5_K);
  TestPair(GgmlType::kQ6_K, GgmlType::kQ6_K);
  TestPair(GgmlType::kQ4_K, GgmlType::kQ5_K);
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
