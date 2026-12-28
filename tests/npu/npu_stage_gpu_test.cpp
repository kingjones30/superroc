// The GPU's encoding and landing against the CPU's codecs: the encoded bytes
// are the same bytes, a landed value is within one F16 step, and nothing beside
// the landed columns is written. GPU, no NPU.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "src/npu/npu_stage.hpp"
#include "src/npu/qwen_codecs.hpp"
#include "src/npu/weight_rows.hpp"

namespace {

int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      ++failures;                                                      \
      std::cerr << "FAIL " << #cond << " (line " << __LINE__ << ")\n"; \
    }                                                                  \
  } while (0)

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

template<typename T>
std::vector<T> FromGpu(const std::unique_ptr<T, Free>& p, std::size_t count) {
  std::vector<T> values(count);
  Must(hipMemcpy(values.data(), p.get(), count * sizeof(T),
                 hipMemcpyDeviceToHost));
  return values;
}

std::uint16_t HalfBits(float value) {
  const __half h = __float2half(value);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

void TestEncode(std::size_t rows, std::size_t tokens, std::size_t k,
                std::mt19937& random) {
  // Any bits at all, but no infinity and no NaN.
  std::vector<std::uint16_t> half(rows * k);
  for (std::uint16_t& h : half) {
    do {
      h = static_cast<std::uint16_t>(random());
    } while ((h & 0x7C00U) == 0x7C00U);
  }
  std::vector<float> values(tokens * k, 0.0F);
  std::transform(half.begin(), half.end(), values.begin(),
                 superroc::npu::HalfBitsToFloat);
  const auto expected =
      superroc::npu::EncodeActivations(values.data(), tokens, k);
  const auto input = OnGpu(half);
  const auto groups = OnGpu(std::vector<std::uint8_t>(expected.size(), 0xAA));
  CHECK(superroc::npu::LaunchNpuActivationGroups(input.get(), groups.get(),
                                                 rows, tokens, k, nullptr));
  Must(hipDeviceSynchronize());
  CHECK(FromGpu(groups, expected.size()) == expected);
}

void TestLanding(std::uint32_t rows, std::mt19937& random) {
  constexpr std::size_t kColumns = 1024;
  constexpr std::size_t kWide = 3072;
  constexpr std::uint32_t kFirst = 1024;
  constexpr std::uint16_t kUntouched = 0x7BFF;
  const std::size_t bytes = superroc::npu::EncodedDecodeBytes(rows, kColumns);
  std::vector<std::uint8_t> gate(bytes);
  std::vector<std::uint8_t> up(bytes);
  for (auto* groups : {&gate, &up}) {
    for (std::size_t i = 0; i < bytes; ++i) {
      (*groups)[i] = static_cast<std::uint8_t>(i % 9 == 0 ? 110 + random() % 22
                                                          : random() % 256);
    }
  }
  const auto g = superroc::npu::DecodeOutput(gate.data(), rows);
  const auto u = superroc::npu::DecodeOutput(up.data(), rows);
  const auto d_gate = OnGpu(gate);
  const auto d_up = OnGpu(up);
  // Include every padded row and one guard row even on exact tiles.
  const auto slots = superroc::npu::EncodedOutputRows(rows) + 1;
  const auto y = OnGpu(std::vector<std::uint16_t>(kWide * slots, kUntouched));
  CHECK(superroc::npu::LaunchNpuLandSwiGLUF16(d_gate.get(), d_up.get(), rows,
                                              y.get(), kWide, kFirst, nullptr));
  Must(hipDeviceSynchronize());
  const auto got = FromGpu(y, kWide * slots);
  CHECK(std::all_of(got.begin() + kWide * rows, got.end(),
                    [](std::uint16_t h) { return h == kUntouched; }));
  std::size_t wrong = 0;
  std::size_t finite = 0;
  std::size_t outside = 0;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t c = 0; c < kWide; ++c) {
      const std::uint16_t bits = got[r * kWide + c];
      if (c < kFirst || c >= kFirst + kColumns) {
        outside += bits != kUntouched;
        continue;
      }
      const std::size_t i = r * kColumns + c - kFirst;
      const std::uint16_t want =
          HalfBits(g[i] * (1.0F / (1.0F + std::exp(-g[i]))) * u[i]);
      finite += (want & 0x7C00U) != 0x7C00U && (want & 0x7FFFU) != 0;
      // The two exponential functions can differ in the last bit.
      wrong += std::abs(static_cast<int>(bits) - static_cast<int>(want)) > 1 &&
               ((bits | want) & 0x7FFFU) != 0;
    }
  }
  CHECK(wrong == 0);
  CHECK(outside == 0);
  // Not a comparison of zeros and infinities.
  CHECK(finite > kColumns * rows / 2);
}

// The plain landings give the decoded values, as floats and rounded once.
void TestPlainLanding(std::uint32_t rows, std::mt19937& random) {
  constexpr std::size_t kColumns = 1024;
  constexpr std::size_t kWide = 3072;
  constexpr std::uint32_t kFirst = 1024;
  constexpr float kFloat = -77.0F;
  constexpr std::uint16_t kHalf = 0x7BFF;
  std::vector<std::uint8_t> groups(
      superroc::npu::EncodedDecodeBytes(rows, kColumns));
  for (std::size_t i = 0; i < groups.size(); ++i) {
    groups[i] = static_cast<std::uint8_t>(i % 9 == 0 ? 110 + random() % 22
                                                     : random() % 256);
  }
  const auto want = superroc::npu::DecodeOutput(groups.data(), rows);
  const auto input = OnGpu(groups);
  const auto slots = superroc::npu::EncodedOutputRows(rows) + 1;
  const auto floats = OnGpu(std::vector<float>(kWide * slots, kFloat));
  const auto halves = OnGpu(std::vector<std::uint16_t>(kWide * slots, kHalf));
  CHECK(superroc::npu::LaunchNpuLandF32(input.get(), rows, floats.get(), kWide,
                                        kFirst, nullptr));
  CHECK(superroc::npu::LaunchNpuLandF16(input.get(), rows, halves.get(), kWide,
                                        kFirst, nullptr));
  constexpr float kLimit = 40.0F;
  const auto squares = OnGpu(std::vector<std::uint16_t>(kWide * slots, kHalf));
  CHECK(superroc::npu::LaunchNpuLandSquaredReluF16(
      input.get(), rows, squares.get(), kWide, kFirst, kLimit, nullptr));
  Must(hipDeviceSynchronize());
  const auto f = FromGpu(floats, kWide * slots);
  const auto h = FromGpu(halves, kWide * slots);
  const auto q = FromGpu(squares, kWide * slots);
  std::size_t wrong_squares = 0;
  std::size_t positive = 0;
  std::size_t wrong = 0;
  std::size_t outside = 0;
  std::size_t live = 0;
  for (std::size_t r = 0; r < slots; ++r) {
    for (std::size_t c = 0; c < kWide; ++c) {
      const std::size_t at = r * kWide + c;
      if (r >= rows || c < kFirst || c >= kFirst + kColumns) {
        outside += f[at] != kFloat || h[at] != kHalf || q[at] != kHalf;
        continue;
      }
      const float value = want[r * kColumns + c - kFirst];
      live += value != 0.0F;
      wrong += !(f[at] == value) || h[at] != HalfBits(value);
      const float clamped = std::max(0.0F, kLimit * std::tanh(value / kLimit));
      const int want_square = HalfBits(clamped * clamped);
      // The two hyperbolic tangents can differ in their last bits.
      wrong_squares += std::abs(int{q[at]} - want_square) > 1;
      positive += want_square != 0;
    }
  }
  CHECK(wrong == 0);
  CHECK(outside == 0);
  CHECK(live > kColumns * rows / 2);
  CHECK(wrong_squares == 0);
  CHECK(positive > kColumns * rows / 5);
}

void TestRefusals() {
  std::uint8_t byte = 0;
  CHECK(!superroc::npu::LaunchNpuActivationGroups(&byte, &byte, 100, 100, 2048,
                                                  nullptr));
  CHECK(!superroc::npu::LaunchNpuActivationGroups(&byte, &byte, 129, 128, 2048,
                                                  nullptr));
  CHECK(!superroc::npu::LaunchNpuActivationGroups(&byte, &byte, 128, 128, 2000,
                                                  nullptr));
  CHECK(!superroc::npu::LaunchNpuLandSwiGLUF16(&byte, &byte, 128, &byte, 1024,
                                               1, nullptr));
  CHECK(!superroc::npu::LaunchNpuLandF16(&byte, 128, &byte, 1024, 1, nullptr));
}

}  // namespace

int main() {
  std::mt19937 random(7);
  TestEncode(4096, 4096, 5120, random);
  TestEncode(2000, 2048, 2560, random);
  TestEncode(1537, 4096, 2048, random);
  TestLanding(4096, random);
  TestLanding(3000, random);
  TestLanding(1537, random);  // One live row in the final 512-row tile.
  TestPlainLanding(4096, random);
  TestPlainLanding(1537, random);
  TestRefusals();
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
