// Every weight type that the NPU's weight preparation reads: the same values as
// the engine's own reader of that type, bit for bit. CPU only.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/npu/weight_rows.hpp"

namespace {

int g_failures = 0;

void Check(bool cond, const char* name, int line) {
  if (cond) {
    return;
  }
  ++g_failures;
  std::cerr << "FAIL " << name << " (line " << line << ")\n";
}
#define CHECK(cond) Check((cond), #cond, __LINE__)

// Deterministic pseudo-random bytes: a 64-bit LCG, so every run of the suite
// sees the same blocks.
class Lcg {
public:
  explicit Lcg(std::uint64_t seed) : state_(seed) {}

  std::uint8_t NextByte() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>(state_ >> 33);
  }

  void Fill(std::vector<std::uint8_t>* out) {
    for (auto& byte : *out) {
      byte = NextByte();
    }
  }

private:
  std::uint64_t state_;
};

// One type's expected canonical dequantiser.
using ReferenceFn = void (*)(const void*, float*, std::size_t);

struct Case {
  int type_id;
  const char* name;
  ReferenceFn reference;  // null for the dense types, handled below
};

constexpr std::size_t k = 512;  // whole blocks for every covered type

// Quantized types: run the dispatcher and the canonical dequantiser on the
// same synthetic bytes and require identical output bytes.
void TestQuantType(const Case& test_case) {
  const std::size_t bytes = superroc::npu::WeightRowBytes(test_case.type_id, k);
  CHECK(bytes != 0);
  if (bytes == 0) {
    std::cerr << "  " << test_case.name << ": no row stride\n";
    return;
  }
  std::vector<std::uint8_t> src(bytes);
  Lcg(static_cast<std::uint64_t>(0x9E3779B97F4A7C15ULL) +
      static_cast<std::uint64_t>(test_case.type_id))
      .Fill(&src);
  std::vector<float> want(k, 0.0F);
  std::vector<float> got(k, 0.0F);
  test_case.reference(src.data(), want.data(), k);
  const bool ok = superroc::npu::DequantizeWeightRow(test_case.type_id,
                                                     src.data(), got.data(), k);
  CHECK(ok);
  // Bit-for-bit: the formats can decode NaN/Inf from a random scale, and
  // NaN != NaN would make a value comparison fail on correct output. The
  // dispatcher must produce the same bytes the canonical codec does.
  const bool same =
      std::memcmp(want.data(), got.data(), k * sizeof(float)) == 0;
  CHECK(same);
  if (!same) {
    std::cerr << "  " << test_case.name << ": dequantised bytes differ\n";
  }
}

// F32 is a byte copy of the row.
void TestF32() {
  std::vector<std::uint8_t> src(k * sizeof(float));
  Lcg(0x1234567890ABCDEFULL).Fill(&src);
  const auto* floats = reinterpret_cast<const float*>(src.data());
  std::vector<float> got(k, 0.0F);
  CHECK(superroc::npu::DequantizeWeightRow(0, src.data(), got.data(), k));
  CHECK(std::memcmp(floats, got.data(), k * sizeof(float)) == 0);
}

// F16 decodes through the canonical FP16-to-FP32 conversion.
void TestF16() {
  std::vector<std::uint8_t> src(k * sizeof(std::uint16_t));
  Lcg(0xC0FFEEULL).Fill(&src);
  const auto* halves = reinterpret_cast<const std::uint16_t*>(src.data());
  std::vector<float> got(k, 0.0F);
  CHECK(superroc::npu::DequantizeWeightRow(1, src.data(), got.data(), k));
  bool ok = true;
  for (std::size_t i = 0; i < k; ++i) {
    const float expected = superroc::quant::Fp16ToFloat(halves[i]);
    std::uint32_t want_bits = 0;
    std::uint32_t got_bits = 0;
    std::memcpy(&want_bits, &expected, sizeof(want_bits));
    std::memcpy(&got_bits, &got[i], sizeof(got_bits));
    ok = ok && (want_bits == got_bits);
  }
  CHECK(ok);
}

// BF16 is the high half of the FP32 pattern.
void TestBf16() {
  std::vector<std::uint8_t> src(k * sizeof(std::uint16_t));
  Lcg(0xB16B00B5ULL).Fill(&src);
  const auto* halves = reinterpret_cast<const std::uint16_t*>(src.data());
  std::vector<float> got(k, 0.0F);
  CHECK(superroc::npu::DequantizeWeightRow(30, src.data(), got.data(), k));
  bool ok = true;
  for (std::size_t i = 0; i < k; ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(halves[i]) << 16U;
    float expected = 0.0F;
    std::memcpy(&expected, &bits, sizeof(expected));
    std::uint32_t want_bits = 0;
    std::uint32_t got_bits = 0;
    std::memcpy(&want_bits, &expected, sizeof(want_bits));
    std::memcpy(&got_bits, &got[i], sizeof(got_bits));
    ok = ok && (want_bits == got_bits);
  }
  CHECK(ok);
}

// An unsupported type is refused and writes nothing.
void TestUnsupportedRefuses() {
  std::vector<std::uint8_t> src(64 * 32);
  Lcg(7).Fill(&src);
  std::vector<float> got(64, 1.25F);
  const std::vector<float> untouched = got;
  CHECK(!superroc::npu::DequantizeWeightRow(3, src.data(), got.data(), 64));
  CHECK(!superroc::npu::DequantizeWeightRow(65535, src.data(), got.data(), 64));
  CHECK(std::memcmp(got.data(), untouched.data(), got.size() * sizeof(float)) ==
        0);
}

// Every accepted type reports a stride and decodes without refusing.
void TestEveryAcceptedTypeDecodes() {
  const int types[] = {0,  1,  2,  8,  15, 11,  12, 13,
                       14, 20, 21, 23, 30, 100, 101};
  for (int type_id : types) {
    const std::size_t bytes = superroc::npu::WeightRowBytes(type_id, k);
    CHECK(bytes != 0);
    std::vector<std::uint8_t> src(bytes);
    Lcg(static_cast<std::uint64_t>(type_id) * 0x9E3779B9ULL).Fill(&src);
    std::vector<float> got(k, 0.0F);
    CHECK(
        superroc::npu::DequantizeWeightRow(type_id, src.data(), got.data(), k));
  }
}

}  // namespace

int main() {
  TestF32();
  TestF16();
  TestBf16();

  const Case cases[] = {
      {2, "Q4_0", superroc::quant::DequantizeQ4_0},
      {8, "Q8_0", superroc::quant::DequantizeQ8_0},
      {15, "Q8_K", superroc::quant::DequantizeQ8_K},
      {11, "Q3_K", superroc::quant::DequantizeQ3_K},
      {12, "Q4_K", superroc::quant::DequantizeQ4_K},
      {13, "Q5_K", superroc::quant::DequantizeQ5_K},
      {14, "Q6_K", superroc::quant::DequantizeQ6_K},
      {20, "IQ4_NL", superroc::quant::DequantizeIQ4_NL},
      {21, "IQ3_S", superroc::quant::DequantizeIQ3_S},
      {23, "IQ4_XS", superroc::quant::DequantizeIQ4_XS},
      {100, "Q4_0_ROCMFP4", superroc::quant::DequantizeROCMFP4_Dual},
      {101, "Q4_0_ROCMFP4_FAST", superroc::quant::DequantizeROCMFP4_Fast},
  };
  for (const Case& test_case : cases) {
    TestQuantType(test_case);
  }
  TestUnsupportedRefuses();
  TestEveryAcceptedTypeDecodes();

  if (g_failures != 0) {
    std::cerr << "weight_dequant: " << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "WEIGHT_DEQUANT_PASS\n";
  return 0;
}
