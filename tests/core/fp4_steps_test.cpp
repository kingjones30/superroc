// The packed tables of fp4_steps.hpp against plain arithmetic, and the reader's
// rule that one process holds one set.
#include "src/core/rocm_fp4/fp4_steps.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"

namespace {

int failures = 0;
void Check(bool ok, const char* what, int set, int at) {
  if (!ok) {
    std::printf("FAIL %s, set %d, entry %d\n", what, set, at);
    ++failures;
  }
}

int Byte(const std::uint32_t* words, int at) {
  return static_cast<int>(words[at / 4] >> (8 * (at % 4)) & 0xFFU);
}

float HalfFromHighByte(int high) {
  return superroc::quant::Fp16ToFloat(static_cast<std::uint16_t>(high << 8));
}

}  // namespace

int main() {
  using namespace superroc;  // NOLINT
  constexpr int kMagnitudes[core::kFp4StepSetCount][8] = {
      {0, 1, 2, 3, 4, 6, 8, 10},
      {1, 3, 5, 7, 10, 12, 16, 20},
      {0, 1, 2, 3, 4, 5, 6, 8},
      {0, 1, 2, 3, 4, 6, 8, 12}};
  constexpr float kUnits[core::kFp4StepSetCount] = {
      1.0F / 1024.0F, 1.0F / 4096.0F, 1.0F / 4096.0F, 1.0F / 16384.0F};
  for (int set = 1; set <= core::kFp4StepSetCount; ++set) {
    const core::Fp4Steps& steps = core::kFp4StepSets[set - 1];
    const float unit = kUnits[set - 1];
    for (int q = 0; q < 16; ++q) {
      const int magnitude = kMagnitudes[set - 1][q & 7];
      const int step = q < 8 ? magnitude : -magnitude;
      Check(core::Fp4StepOf(steps, static_cast<std::uint32_t>(q)) == step,
            "code", set, q);
      Check(Byte(steps.biased, q) == step + 32, "biased", set, q);
      if (q < 8) {
        // At most three significant bits, or the high byte is not the step.
        Check((quant::FloatToFp16(static_cast<float>(magnitude)) & 0xFF) == 0,
              "significant bits", set, q);
        Check(HalfFromHighByte(Byte(steps.half, q)) ==
                  static_cast<float>(magnitude),
              "half", set, q);
        Check(HalfFromHighByte(Byte(steps.half_tail, q)) ==
                  static_cast<float>(magnitude) * 128.0F * 1024.0F * unit,
              "half_tail", set, q);
        Check(HalfFromHighByte(Byte(steps.half_low, q)) ==
                  static_cast<float>(q) * unit,
              "half_low", set, q);
      }
    }
    Check(steps.low == unit, "low", set, 0);
    Check(
        steps.unit == std::ldexp(1.0F, static_cast<int>(steps.float_exponent)),
        "unit", set, 0);
    Check(core::SelectFp4Steps(set), "select", set, 0);
    Check(core::CurrentFp4Steps() == set, "current", set, 0);
    // Every scale byte through the host decoder and the binary16 forms.
    for (int e = 0; e < 256; ++e) {
      const float scale =
          e > 0x7E ? 0.0F
          : e < 8
              ? static_cast<float>(e) * unit
              : std::ldexp(static_cast<float>(8 + (e & 7)), e / 8 - 1) * unit;
      const float selected =
          core::Fp4ScaleSelect(steps, static_cast<std::uint8_t>(e));
      Check(std::bit_cast<std::uint32_t>(selected) ==
                std::bit_cast<std::uint32_t>(scale),
            "scale selection", set, e);
      std::vector<std::uint8_t> block(18);
      for (int i = 0; i < 16; ++i) {
        block[static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>(i | (15 - i) << 4);
      }
      block[16] = static_cast<std::uint8_t>(e);
      block[17] = 0x41;
      float out[32];
      quant::DequantizeROCMFP4_Dual(block.data(), out, 32);
      float fast[32];
      quant::DequantizeROCMFP4_Fast(block.data(), fast, 32);
      for (int j = 0; j < 16; ++j) {
        const float low = static_cast<float>(core::Fp4StepOf(
                              steps, static_cast<std::uint32_t>(j))) *
                          scale;
        const float high = static_cast<float>(
            core::Fp4StepOf(steps, static_cast<std::uint32_t>(15 - j)));
        Check(out[j] == low && fast[j] == low, "dequant low", set, e);
        Check(out[j + 16] == high * std::ldexp(9.0F, 7) * unit, "dequant high",
              set, e);
        Check(fast[j + 16] == high * scale, "dequant fast", set, e);
      }
      const std::uint16_t half =
          models::qwen38_flash_next::rocm::fp4_f16::Fp4ScaleByteToHalf(
              static_cast<std::uint8_t>(e), steps.half_exponent);
      Check(quant::Fp16ToFloat(half) == scale, "scale to half", set, e);
    }
  }
  Check(!core::SelectFp4Steps(0) &&
            !core::SelectFp4Steps(core::kFp4StepSetCount + 1) &&
            core::CurrentFp4Steps() == core::kFp4StepSetCount,
        "no such set", core::kFp4StepSetCount + 1, 0);
  Check(core::SelectFp4Steps(1), "select back", 1, 0);
  std::string error;
  // Fail an update at one code object and its rollback at another.
  // A retry for the old set must repair the stale object before succeeding.
  static bool fail = false;
  static int writes = 0;
  static const core::Fp4Steps* installed = nullptr;
  static core::Fp4StepsSite first([](const core::Fp4Steps& steps) {
    return !fail || &steps != &core::kFp4StepSets[0];
  });
  static core::Fp4StepsSite second([](const core::Fp4Steps& steps) {
    ++writes;
    if (fail && &steps == &core::kFp4StepSets[1])
      return false;
    installed = &steps;
    return true;
  });
  Check(!core::ClaimFp4Steps(0, &error) && !error.empty(), "zero claim", 0, 0);
  Check(core::SelectFp4Steps(2), "prime sites", 2, 0);
  fail = true;
  Check(!core::SelectFp4Steps(1) && core::CurrentFp4Steps() == 2 &&
            installed == &core::kFp4StepSets[0],
        "partial rollback", 2, 0);
  Check(!core::ClaimFp4Steps(2, &error), "stale constant refused", 2, 0);
  fail = false;
  Check(core::ClaimFp4Steps(2, &error) && installed == &core::kFp4StepSets[1],
        "repair on retry", 2, 0);
  const int repaired = writes;
  Check(core::SelectFp4Steps(2) && writes == repaired, "clean fast path", 2, 0);
  Check(core::ClaimFp4Steps(2, &error), "claim again", 2, 0);
  Check(!core::ClaimFp4Steps(1, &error) &&
            error.find("holds set 2") != std::string::npos &&
            error.find("needs set 1") != std::string::npos,
        "name both step sets", 1, 0);
  Check(!core::ClaimFp4Steps(3, nullptr), "refuse without diagnostic", 3, 0);
  Check(!core::ClaimFp4Steps(-1, &error) &&
            error.find("Unknown") != std::string::npos,
        "invalid set is not a conflict", -1, 0);
  Check(!core::SelectFp4Steps(3) && core::CurrentFp4Steps() == 2 &&
            writes == repaired,
        "direct selection respects claim", 3, 0);
  std::printf(failures == 0 ? "fp4_steps_test: all equal\n"
                            : "fp4_steps_test: %d failures\n",
              failures);
  return failures == 0 ? 0 : 1;
}
