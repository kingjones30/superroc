#include "src/core/quant/ggml_dequant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

constexpr std::size_t kBlockElements = 256;

void ExpectNear(float actual, float expected, std::string_view message,
                float tolerance = 1.0e-5F) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "Assertion failed: " << message << " actual=" << actual
              << " expected=" << expected << '\n';
    std::exit(1);
  }
}

std::array<std::uint8_t, 144> MakeQ4Block(
    const std::array<std::uint8_t, 8>& scales,
    const std::array<std::uint8_t, 8>& minima) {
  std::array<std::uint8_t, 144> block{};
  block[0] = 0x00;
  block[1] = 0x3C;
  block[2] = 0x00;
  block[3] = 0x38;
  for (std::size_t index = 0; index < 4; ++index) {
    block[4 + index] = static_cast<std::uint8_t>(
        (scales[index] & 0x3FU) | ((scales[index + 4] >> 4U) << 6U));
    block[8 + index] = static_cast<std::uint8_t>(
        (minima[index] & 0x3FU) | ((minima[index + 4] >> 4U) << 6U));
    block[12 + index] = static_cast<std::uint8_t>(
        (scales[index + 4] & 0x0FU) | ((minima[index + 4] & 0x0FU) << 4U));
  }
  for (std::size_t pair = 0; pair < 4; ++pair) {
    for (std::size_t lane = 0; lane < 32; ++lane) {
      const auto low = static_cast<std::uint8_t>((lane + pair) & 0x0FU);
      const auto high = static_cast<std::uint8_t>((15U - lane + pair) & 0x0FU);
      block[16 + (pair * 32) + lane] =
          static_cast<std::uint8_t>(low | (high << 4U));
    }
  }
  return block;
}

std::array<std::uint8_t, 210> MakeQ6Block(
    const std::array<std::int8_t, 16>& scales) {
  std::array<std::uint8_t, 210> block{};
  const auto logical_quant = [](std::size_t index) {
    return static_cast<std::int8_t>(static_cast<int>((index * 7U) % 64U) - 32);
  };
  for (std::size_t half = 0; half < 2; ++half) {
    for (std::size_t lane = 0; lane < 32; ++lane) {
      std::array<std::uint8_t, 4> code{};
      for (std::size_t segment = 0; segment < code.size(); ++segment) {
        code[segment] = static_cast<std::uint8_t>(
            logical_quant((half * 128) + (segment * 32) + lane) + 32);
      }
      block[(half * 64) + lane] = static_cast<std::uint8_t>(
          (code[0] & 0x0FU) | ((code[2] & 0x0FU) << 4U));
      block[(half * 64) + 32 + lane] = static_cast<std::uint8_t>(
          (code[1] & 0x0FU) | ((code[3] & 0x0FU) << 4U));
      block[128 + (half * 32) + lane] = static_cast<std::uint8_t>(
          ((code[0] >> 4U) & 0x03U) | (((code[1] >> 4U) & 0x03U) << 2U) |
          (((code[2] >> 4U) & 0x03U) << 4U) |
          (((code[3] >> 4U) & 0x03U) << 6U));
    }
  }
  std::ranges::copy(scales, block.begin() + 192);
  block[208] = 0x00;
  block[209] = 0x3C;
  return block;
}

std::array<std::uint8_t, 110> MakeQ3Block(
    const std::array<std::int8_t, 16>& scales) {
  std::array<std::uint8_t, 110> block{};
  for (std::size_t index = 0; index < scales.size(); ++index) {
    const auto encoded = static_cast<std::uint8_t>(scales[index] + 32);
    if (index < 8) {
      block[96 + index] |= encoded & 0x0FU;
    } else {
      block[96 + index - 8] |=
          static_cast<std::uint8_t>((encoded & 0x0FU) << 4U);
    }
    block[104 + (index % 4)] |= static_cast<std::uint8_t>(
        ((encoded >> 4U) & 0x03U) << (2U * (index / 4)));
  }

  for (std::size_t index = 0; index < kBlockElements; ++index) {
    const std::size_t half = index / 128;
    const std::size_t within_half = index % 128;
    const std::size_t pair = within_half / 32;
    const std::size_t lane = within_half % 32;
    const auto quant =
        static_cast<std::int8_t>(static_cast<int>((index * 3U) % 8U) - 4);
    const auto low = static_cast<std::uint8_t>(quant < 0 ? quant + 4 : quant);
    block[32 + (half * 32) + lane] |=
        static_cast<std::uint8_t>(low << (2U * pair));
    if (quant >= 0) {
      block[lane] |= static_cast<std::uint8_t>(1U << ((half * 4) + pair));
    }
  }
  block[108] = 0x00;
  block[109] = 0x3C;
  return block;
}

void TestQ4() {
  const std::array<std::uint8_t, 8> scales{1, 7, 15, 31, 32, 47, 55, 63};
  const std::array<std::uint8_t, 8> minima{0, 1, 2, 3, 4, 5, 6, 7};
  const auto block = MakeQ4Block(scales, minima);
  std::array<float, kBlockElements> actual{};
  superroc::quant::DequantizeQ4_K(block.data(), actual.data(), actual.size());

  std::array<float, kBlockElements> expected{};
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const std::size_t group = index / 32;
    const std::size_t pair = group / 2;
    const std::size_t lane = index % 32;
    const auto quant =
        group % 2 == 0 ? static_cast<std::uint8_t>((lane + pair) & 0x0FU)
                       : static_cast<std::uint8_t>((15U - lane + pair) & 0x0FU);
    expected[index] = static_cast<float>(scales[group] * quant) -
                      (0.5F * static_cast<float>(minima[group]));
    ExpectNear(actual[index], expected[index], "Q4_K dequant value");
  }

  std::array<float, kBlockElements> vector{};
  std::iota(vector.begin(), vector.end(), -0.5F);
  const float expected_dot = std::inner_product(
      expected.begin(), expected.end(), vector.begin(), 0.0F);
  ExpectNear(
      superroc::quant::DotProductQ4_K(block.data(), vector, vector.size()),
      expected_dot, "Q4_K dot product");
}

void TestQ6() {
  const std::array<std::int8_t, 16> scales{-8, -7, -6, -5, -4, -3, -2, -1,
                                           1,  2,  3,  4,  5,  6,  7,  8};
  const auto block = MakeQ6Block(scales);
  std::array<float, kBlockElements> actual{};
  superroc::quant::DequantizeQ6_K(block.data(), actual.data(), actual.size());

  std::array<float, kBlockElements> expected{};
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const std::size_t half = index / 128;
    const std::size_t within_half = index % 128;
    const std::size_t segment = within_half / 32;
    const std::size_t lane = within_half % 32;
    const std::size_t scale_index = (half * 8) + (lane / 16) + (segment * 2);
    const auto quant =
        static_cast<std::int8_t>(static_cast<int>((index * 7U) % 64U) - 32);
    expected[index] =
        static_cast<float>(scales[scale_index]) * static_cast<float>(quant);
    ExpectNear(actual[index], expected[index], "Q6_K dequant value");
  }

  std::array<float, kBlockElements> vector{};
  std::iota(vector.begin(), vector.end(), -0.25F);
  const float expected_dot = std::inner_product(
      expected.begin(), expected.end(), vector.begin(), 0.0F);
  ExpectNear(
      superroc::quant::DotProductQ6_K(block.data(), vector, vector.size()),
      expected_dot, "Q6_K dot product");
}

void TestQ3() {
  const std::array<std::int8_t, 16> scales{-32, -27, -18, -9, -1, 0,  1,  7,
                                           12,  18,  23,  27, 29, 30, 31, -16};
  const auto block = MakeQ3Block(scales);
  std::array<float, kBlockElements> actual{};
  superroc::quant::DequantizeQ3_K(block.data(), actual.data(), actual.size());

  std::array<float, kBlockElements> expected{};
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const std::size_t half = index / 128;
    const std::size_t within_half = index % 128;
    const std::size_t scale_index =
        (half * 8) + ((within_half / 32) * 2) + ((within_half % 32) / 16);
    const auto quant =
        static_cast<std::int8_t>(static_cast<int>((index * 3U) % 8U) - 4);
    expected[index] =
        static_cast<float>(scales[scale_index]) * static_cast<float>(quant);
    ExpectNear(actual[index], expected[index], "Q3_K dequant value");
  }

  std::array<float, kBlockElements> vector{};
  std::iota(vector.begin(), vector.end(), 0.125F);
  const float expected_dot = std::inner_product(
      expected.begin(), expected.end(), vector.begin(), 0.0F);
  ExpectNear(
      superroc::quant::DotProductQ3_K(block.data(), vector, vector.size()),
      expected_dot, "Q3_K dot product");
}

void TestQ8() {
  struct Q8Block {
    float d;
    std::int8_t qs[256];
    std::int16_t bsums[16];
  };
  Q8Block block{};
  block.d = 0.00390625F;
  for (std::size_t i = 0; i < kBlockElements; ++i) {
    block.qs[i] = static_cast<std::int8_t>(static_cast<int>(i % 65) - 32);
    block.bsums[i / 16] += block.qs[i];
  }

  std::array<float, kBlockElements> actual{};
  superroc::quant::DequantizeQ8_K(&block, actual.data(), actual.size());

  std::array<float, kBlockElements> expected{};
  for (std::size_t index = 0; index < kBlockElements; ++index) {
    expected[index] = block.d * static_cast<float>(block.qs[index]);
    ExpectNear(actual[index], expected[index], "Q8_K dequant value");
  }

  std::array<float, kBlockElements> vector{};
  std::iota(vector.begin(), vector.end(), -0.75F);
  const float expected_dot = std::inner_product(
      expected.begin(), expected.end(), vector.begin(), 0.0F);
  ExpectNear(superroc::quant::DotProductQ8_K(&block, vector, vector.size()),
             expected_dot, "Q8_K dot product");
}

void TestQ8_0() {
  constexpr std::size_t kQ8_0Elements = 32;
  struct Q8_0Block {
    std::uint16_t d;
    std::int8_t qs[kQ8_0Elements];
  };
  static_assert(sizeof(Q8_0Block) == 34);
  Q8_0Block block{};
  block.d = 0x3800;  // fp16 0.5
  for (std::size_t i = 0; i < kQ8_0Elements; ++i) {
    block.qs[i] = static_cast<std::int8_t>(static_cast<int>(i % 65) - 32);
  }

  std::array<float, kQ8_0Elements> actual{};
  superroc::quant::DequantizeQ8_0(&block, actual.data(), actual.size());

  std::array<float, kQ8_0Elements> expected{};
  for (std::size_t index = 0; index < kQ8_0Elements; ++index) {
    expected[index] = superroc::quant::Fp16ToFloat(block.d) *
                      static_cast<float>(block.qs[index]);
    ExpectNear(actual[index], expected[index], "Q8_0 dequant value");
  }

  std::array<float, kQ8_0Elements> vector{};
  std::iota(vector.begin(), vector.end(), -0.75F);
  const float expected_dot = std::inner_product(
      expected.begin(), expected.end(), vector.begin(), 0.0F);
  ExpectNear(superroc::quant::DotProductQ8_0(&block, vector, vector.size()),
             expected_dot, "Q8_0 dot product");
}

void TestQ4_0() {
  constexpr std::size_t kQ4_0Elements = 32;
  // Same 18-byte layout the header declares; asserted so a packing change on
  // either side of the test is a compile error rather than a silent mismatch.
  superroc::quant::block_q4_0 block{};
  static_assert(sizeof(superroc::quant::block_q4_0) == 18);
  block.d = 0x3C00;  // fp16 1.0
  for (std::size_t j = 0; j < 16; ++j) {
    const auto low = static_cast<std::uint8_t>((j * 3U) & 0x0FU);
    const auto high = static_cast<std::uint8_t>(15U - (j % 9U));
    block.qs[j] = static_cast<std::uint8_t>(low | (high << 4U));
  }

  std::array<float, kQ4_0Elements> actual{};
  superroc::quant::DequantizeQ4_0(&block, actual.data(), actual.size());

  const float scale = superroc::quant::Fp16ToFloat(block.d);
  for (std::size_t j = 0; j < 16; ++j) {
    const int low = static_cast<int>(block.qs[j] & 0x0FU) - 8;
    const int high = static_cast<int>(block.qs[j] >> 4U) - 8;
    ExpectNear(actual[j], scale * static_cast<float>(low), "Q4_0 low nibble");
    ExpectNear(actual[j + 16], scale * static_cast<float>(high),
               "Q4_0 high nibble");
  }

  // The unbiased range is [-8, +7] and both ends must be reachable. qs[j]
  // carries element j in its low nibble and element j+16 in its high nibble,
  // so qs[0] alone moves elements 0 and 16.
  superroc::quant::block_q4_0 extremes{};
  extremes.d = 0x3C00;
  for (std::size_t j = 0; j < 16; ++j) {
    extremes.qs[j] = 0x00;  // -8 in both nibbles
  }
  std::array<float, kQ4_0Elements> low_values{};
  superroc::quant::DequantizeQ4_0(&extremes, low_values.data(),
                                  low_values.size());
  for (std::size_t index = 0; index < kQ4_0Elements; ++index) {
    ExpectNear(low_values[index], -8.0F, "Q4_0 minimum");
  }

  extremes.qs[0] = 0xFF;  // +7 in both nibbles
  std::array<float, kQ4_0Elements> high_values{};
  superroc::quant::DequantizeQ4_0(&extremes, high_values.data(),
                                  high_values.size());
  ExpectNear(high_values[0], 7.0F, "Q4_0 maximum (low nibble)");
  ExpectNear(high_values[16], 7.0F, "Q4_0 maximum (high nibble)");
  ExpectNear(high_values[1], -8.0F, "Q4_0 untouched neighbour");

  if (superroc::quant::QuantizedRowBytes(superroc::core::GgmlType::kQ4_0, 32) !=
          18 ||
      superroc::quant::QuantizedBlockElements(
          superroc::core::GgmlType::kQ4_0) != 32) {
    std::cerr << "Assertion failed: Q4_0 stride contract\n";
    std::exit(1);
  }
}

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

void TestFloatToFp16() {
  using superroc::quant::FloatToFp16;
  using superroc::quant::Fp16ToFloat;
  // Every finite half and both infinities survive the round trip.
  for (std::uint32_t h = 0; h < 0x10000U; ++h) {
    const bool is_nan = ((h >> 10U) & 0x1FU) == 31U && (h & 0x3FFU) != 0U;
    if (is_nan) {
      continue;
    }
    const auto half = static_cast<std::uint16_t>(h);
    if (FloatToFp16(Fp16ToFloat(half)) != half) {
      std::cerr << "Assertion failed: half round trip of 0x" << std::hex << h
                << '\n';
      std::exit(1);
    }
  }
  // Round to nearest, ties to even.
  Expect(FloatToFp16(1.0F + std::ldexp(1.0F, -11)) == 0x3C00,
         "half tie rounds down to an even mantissa");
  Expect(FloatToFp16(1.0F + (3.0F * std::ldexp(1.0F, -11))) == 0x3C02,
         "half tie rounds up to an even mantissa");
  Expect(FloatToFp16(1.0F + std::ldexp(1.0F, -11) + std::ldexp(1.0F, -20)) ==
             0x3C01,
         "above a tie rounds up");
  Expect(FloatToFp16(65519.0F) == 0x7BFF, "largest half");
  Expect(FloatToFp16(65520.0F) == 0x7C00, "overflow becomes infinity");
  Expect(FloatToFp16(-1.0e9F) == 0xFC00, "negative overflow");
  Expect(FloatToFp16(std::ldexp(1.0F, -24)) == 0x0001, "smallest subnormal");
  Expect(FloatToFp16(std::ldexp(1.0F, -25)) == 0x0000,
         "half of the smallest subnormal ties to zero");
  Expect(FloatToFp16(std::ldexp(1.5F, -25)) == 0x0001,
         "above half of the smallest subnormal rounds up");
  Expect(FloatToFp16(-0.0F) == 0x8000, "negative zero keeps its sign");
  Expect((FloatToFp16(std::nanf("")) & 0x7C00U) == 0x7C00U &&
             (FloatToFp16(std::nanf("")) & 0x03FFU) != 0U,
         "NaN stays NaN");
}

void TestQuantizeQ4_0() {
  using superroc::quant::block_q4_0;
  // Values on a Q4_0 grid whose largest magnitude is the -8 code come back
  // exactly: the scale is that value over -8.
  std::array<float, 64> grid{};
  for (std::size_t index = 0; index < grid.size(); ++index) {
    const int code = static_cast<int>((index * 7U) % 16U) - 8;  // -8 .. 7
    grid[index] = 0.25F * static_cast<float>(code);
  }
  std::array<block_q4_0, 2> blocks{};
  superroc::quant::QuantizeQ4_0(grid.data(), blocks.data(), grid.size());
  std::array<float, 64> back{};
  superroc::quant::DequantizeQ4_0(blocks.data(), back.data(), back.size());
  for (std::size_t index = 0; index < grid.size(); ++index) {
    ExpectNear(back[index], grid[index], "Q4_0 grid round trip", 0.0F);
  }
  Expect(blocks[0].d == 0x3400, "Q4_0 scale of the grid block is 0.25");

  // Arbitrary values: every element within half a step, and the element of
  // largest magnitude kept to half precision. A positive maximum gives a
  // negative scale, so it also lands on the -8 code.
  std::array<float, 96> values{};
  std::uint32_t state = 0x1234567U;
  for (auto& value : values) {
    state = (state * 1664525U) + 1013904223U;
    value = (static_cast<float>(state >> 8U) / 8388608.0F) - 1.0F;  // [-1, 1)
  }
  values[40] = 1.75F;  // positive maximum of the second block
  values[70] = -2.5F;  // negative maximum of the third block
  std::array<block_q4_0, 3> packed{};
  superroc::quant::QuantizeQ4_0(values.data(), packed.data(), values.size());
  std::array<float, 96> restored{};
  superroc::quant::DequantizeQ4_0(packed.data(), restored.data(),
                                  restored.size());
  for (std::size_t block = 0; block < 3; ++block) {
    float amax = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      amax = std::max(amax, std::abs(values[(block * 32) + j]));
    }
    const float step = amax / 8.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      const std::size_t index = (block * 32) + j;
      // The code range is [-8, 7] steps of the signed scale, so one end of
      // the block's range can be clipped by up to one step.
      const float limit = (step * 1.001F) + 1.0e-6F;
      if (std::abs(restored[index] - values[index]) > limit) {
        std::cerr << "Assertion failed: Q4_0 error at " << index
                  << " actual=" << restored[index]
                  << " expected=" << values[index] << '\n';
        std::exit(1);
      }
    }
  }
  ExpectNear(restored[40], 1.75F, "Q4_0 keeps a positive maximum", 1.0e-3F);
  ExpectNear(restored[70], -2.5F, "Q4_0 keeps a negative maximum", 1.0e-3F);
  double squared = 0.0;
  double reference = 0.0;
  for (std::size_t index = 0; index < values.size(); ++index) {
    const double diff = static_cast<double>(restored[index] - values[index]);
    squared += diff * diff;
    reference += static_cast<double>(values[index]) * values[index];
  }
  Expect(squared < 0.02 * reference, "Q4_0 relative error stays 4-bit sized");

  // A block of zeros has a zero scale and decodes to zeros; values that are
  // not finite count as zero instead of poisoning the scale.
  std::array<float, 32> zeros{};
  block_q4_0 zero_block{};
  zero_block.d = 0x1234;
  superroc::quant::QuantizeQ4_0(zeros.data(), &zero_block, zeros.size());
  Expect(superroc::quant::Fp16ToFloat(zero_block.d) == 0.0F,
         "Q4_0 zero block has a zero scale");
  std::array<float, 32> zero_back{};
  zero_back.fill(1.0F);
  superroc::quant::DequantizeQ4_0(&zero_block, zero_back.data(),
                                  zero_back.size());
  for (const float value : zero_back) {
    Expect(value == 0.0F, "Q4_0 zero block decodes to zeros");
  }
  std::array<float, 32> odd{};
  odd[3] = std::numeric_limits<float>::infinity();
  odd[5] = std::nanf("");
  odd[7] = -4.0F;
  odd[9] = 1.0F;
  block_q4_0 odd_block{};
  superroc::quant::QuantizeQ4_0(odd.data(), &odd_block, odd.size());
  std::array<float, 32> odd_back{};
  superroc::quant::DequantizeQ4_0(&odd_block, odd_back.data(), odd_back.size());
  ExpectNear(odd_back[3], 0.0F, "Q4_0 infinity counts as zero");
  ExpectNear(odd_back[5], 0.0F, "Q4_0 NaN counts as zero");
  ExpectNear(odd_back[7], -4.0F, "Q4_0 finite maximum beside non-finite");
  ExpectNear(odd_back[9], 1.0F, "Q4_0 finite value beside non-finite");
}

void TestQ5_K() {
  constexpr std::size_t kQ5Elements = 256;
  struct Q5Block {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
  };
  static_assert(sizeof(Q5Block) == 176);

  // QuantizedRowBytes covers every packed projection/embedding format used by
  // Qwen, including both Q8 layouts.
  if (superroc::quant::QuantizedRowBytes(superroc::core::GgmlType::kQ5_K,
                                         kQ5Elements) != 176 ||
      superroc::quant::QuantizedRowBytes(superroc::core::GgmlType::kQ8_K,
                                         256) != 292 ||
      superroc::quant::QuantizedRowBytes(superroc::core::GgmlType::kQ8_0, 32) !=
          34 ||
      superroc::quant::EncodedSizeBytes(superroc::core::GgmlType::kF32, 8) !=
          32 ||
      superroc::quant::EncodedSizeBytes(superroc::core::GgmlType::kBF16, 8) !=
          16 ||
      superroc::quant::EncodedSizeBytes(superroc::core::GgmlType::kE4M3, 96) !=
          96 ||
      superroc::quant::EncodedSizeBytes(superroc::core::GgmlType::kQ8_K, 256) !=
          292) {
    std::cerr << "Assertion failed: QuantizedRowBytes contract\n";
    std::exit(1);
  }

  // Build a handcrafted block. scales[12] is chosen so GetQ4ScaleMin(0..7)
  // yields (scale=4, min=1) for every index: packed[0..3]=4, packed[4..7]=1,
  // packed[8..11]=0x14 (high-half scale/min encodings) -> sc=4, m=1 all 8.
  const auto make_block = [](bool high_bits) {
    Q5Block block{};
    block.d = 0x3400;     // fp16 0.25
    block.dmin = 0x3000;  // fp16 0.125
    for (std::size_t index = 0; index < 4; ++index) {
      block.scales[index] = 4;
      block.scales[index + 4] = 1;
      block.scales[index + 8] = 0x14;
    }
    // qs[gg*32+lane] nibbles: group 0 low nibble=1, group 1 -> 2, etc.
    for (std::size_t gg = 0; gg < 4; ++gg) {
      const auto nibble = static_cast<std::uint8_t>(gg + 1);
      const auto val = static_cast<std::uint8_t>(nibble | (nibble << 4U));
      for (std::size_t lane = 0; lane < 32; ++lane) {
        block.qs[(gg * 32) + lane] = val;
      }
    }
    if (high_bits) {
      for (std::size_t lane = 0; lane < 32; ++lane) {
        block.qh[lane] = 0xFF;
      }
    }
    return block;
  };

  const auto check_block = [](const Q5Block& block, bool high_bits) {
    std::array<float, kQ5Elements> actual{};
    superroc::quant::DequantizeQ5_K(&block, actual.data(), actual.size());

    std::array<float, kQ5Elements> expected{};
    for (std::size_t index = 0; index < kQ5Elements; ++index) {
      const std::size_t gg = index / 64;
      const auto quant = static_cast<float>(gg + 1 + (high_bits ? 16 : 0));
      // Fp16ToFloat(0x3400)=0.25, Fp16ToFloat(0x3000)=0.125, sc=4, m=1.
      expected[index] = quant - 0.125F;
      ExpectNear(actual[index], expected[index],
                 high_bits ? "Q5_K dequant (high bits)" : "Q5_K dequant value");
    }

    std::array<float, kQ5Elements> unit{};
    unit.fill(1.0F);
    const float expected_dot =
        std::accumulate(expected.begin(), expected.end(), 0.0F);
    ExpectNear(superroc::quant::DotProductQ5_K(&block, unit, unit.size()),
               expected_dot, "Q5_K dot product");
  };

  check_block(make_block(false), false);  // no high bits
  check_block(make_block(true), true);    // all high bits set
}

struct ModelSample {
  std::size_t index;
  float value;
};

void TestModelRow(const superroc::core::GgufReader& reader,
                  std::string_view name, superroc::core::GgmlType expected_type,
                  std::size_t expected_k, std::span<const ModelSample> samples,
                  double expected_dot) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr || tensor->data == nullptr ||
      tensor->dimensions.empty()) {
    std::cerr << "Assertion failed: missing model tensor " << name << '\n';
    std::exit(1);
  }
  if (tensor->type != expected_type ||
      tensor->dimensions.front() != expected_k) {
    std::cerr << "Assertion failed: model tensor contract " << name << '\n';
    std::exit(1);
  }

  std::vector<float> row(expected_k);
  switch (tensor->type) {
    case superroc::core::GgmlType::kQ4_K:
      superroc::quant::DequantizeQ4_K(tensor->data, row.data(), row.size());
      break;
    case superroc::core::GgmlType::kQ6_K:
      superroc::quant::DequantizeQ6_K(tensor->data, row.data(), row.size());
      break;
    default:
      std::cerr << "Assertion failed: unsupported model tensor type " << name
                << '\n';
      std::exit(1);
  }

  for (const auto& sample : samples) {
    ExpectNear(row[sample.index], sample.value, "real GGUF dequant value",
               1.0e-8F);
  }

  std::vector<float> input(expected_k);
  for (std::size_t index = 0; index < input.size(); ++index) {
    input[index] =
        static_cast<float>(static_cast<int>(index % 257) - 128) / 64.0F;
  }
  const float actual_dot =
      tensor->type == superroc::core::GgmlType::kQ4_K
          ? superroc::quant::DotProductQ4_K(tensor->data, input, input.size())
          : superroc::quant::DotProductQ6_K(tensor->data, input, input.size());
  ExpectNear(actual_dot, static_cast<float>(expected_dot),
             "real GGUF dot product", 5.0e-4F);
}

void TestModelRows(const std::filesystem::path& model_path) {
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(model_path, &error);
  if (reader == nullptr) {
    std::cerr << "Assertion failed: MTP GGUF opens: " << error << '\n';
    std::exit(1);
  }

  constexpr std::array<ModelSample, 16> kQ4Samples{{
      {0, 0.008269786834716797F},
      {1, -0.019530773162841797F},
      {15, 0.023714542388916016F},
      {31, -0.01335287094116211F},
      {32, 0.009994983673095703F},
      {63, 0.005248546600341797F},
      {64, -0.002658843994140625F},
      {127, 0.013089179992675781F},
      {128, -0.006126880645751953F},
      {255, -0.0026617050170898438F},
      {256, -0.002628028392791748F},
      {511, 0.013987362384796143F},
      {1023, -0.0033451318740844727F},
      {2047, 0.0010213851928710938F},
      {4095, -0.00015413761138916016F},
      {5119, -0.0033974647521972656F},
  }};
  TestModelRow(*reader, "blk.64.nextn.eh_proj.weight",
               superroc::core::GgmlType::kQ4_K, 10240, kQ4Samples,
               1.1511284159496427);

  constexpr std::array<ModelSample, 16> kQ6Samples{{
      {0, -0.0027894973754882812F},
      {1, -0.013947486877441406F},
      {15, -0.024175643920898438F},
      {31, 0.009633064270019531F},
      {32, -0.003979682922363281F},
      {63, 0.008864402770996094F},
      {64, 0.0030994415283203125F},
      {127, -0.006855964660644531F},
      {128, -0.008070945739746094F},
      {255, 0.011157989501953125F},
      {256, -0.03636360168457031F},
      {511, 0.024633407592773438F},
      {1023, -0.0008414983749389648F},
      {2047, -0.012941122055053711F},
      {4095, 0.02767181396484375F},
      {5119, -0.012220144271850586F},
  }};
  TestModelRow(*reader, "blk.64.attn_q.weight", superroc::core::GgmlType::kQ6_K,
               5120, kQ6Samples, 0.5780322588980198);
}

// The reference data file: per type eight blocks of random bytes with finite
// scales (seed 1) and the floats the reference dequantizer produces for
// them. It is made by make_types.py from the gguf package (the sources
// llama.cpp ships), so it is the yardstick for every type the host reads.
struct ReferenceType {
  std::uint32_t type = 0;
  std::uint32_t block_elements = 0;
  std::uint32_t block_bytes = 0;
  std::uint32_t block_count = 0;
};

std::filesystem::path ReferenceDataPath() {
  if (const char* from_env =
          ::superroc::core::GetEnv("SUPERROC_GGML_TYPES_DATA");
      from_env != nullptr && std::string_view(from_env).size() > 0) {
    return std::filesystem::path(from_env);
  }
  // Next to this source file, so the test finds the data wherever it is run
  // from: the compiler records the path it was given.
  const std::filesystem::path next_to_source =
      std::filesystem::path(__FILE__).parent_path() / "data" / "ggml_types.bin";
  std::error_code error;
  if (std::filesystem::exists(next_to_source, error)) {
    return next_to_source;
  }
  return std::filesystem::path("tests/core/data/ggml_types.bin");
}

std::uint32_t FloatBits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// The distance between two floats in units in the last place.
std::int64_t UlpDistance(float actual, float expected) {
  auto ordered = [](float value) {
    const auto bits = static_cast<std::int32_t>(FloatBits(value));
    return bits < 0 ? static_cast<std::int32_t>(0x80000000) - bits : bits;
  };
  const auto left = static_cast<std::int64_t>(ordered(actual));
  const auto right = static_cast<std::int64_t>(ordered(expected));
  return left > right ? left - right : right - left;
}

void TestReferenceTypes() {
  const std::filesystem::path path = ReferenceDataPath();
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    std::cerr << "Assertion failed: cannot open the reference data at " << path
              << '\n';
    std::exit(1);
  }
  std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
  if (bytes.size() < 16) {
    std::cerr << "Assertion failed: the reference data is too short\n";
    std::exit(1);
  }
  std::size_t position = 0;
  const std::string magic(bytes.begin(), bytes.begin() + 8);
  if (magic != "SROCTYPS") {
    std::cerr << "Assertion failed: the reference data has the wrong magic\n";
    std::exit(1);
  }
  position = 8;
  std::uint32_t format_version = 0;
  std::uint32_t type_count = 0;
  std::memcpy(&format_version, bytes.data() + position, sizeof(format_version));
  position += sizeof(format_version);
  std::memcpy(&type_count, bytes.data() + position, sizeof(type_count));
  position += sizeof(type_count);
  if (format_version != 1) {
    std::cerr << "Assertion failed: unknown reference format " << format_version
              << '\n';
    std::exit(1);
  }

  for (std::uint32_t index = 0; index < type_count; ++index) {
    ReferenceType entry;
    std::memcpy(&entry, bytes.data() + position, sizeof(entry));
    position += sizeof(entry);
    const auto type = static_cast<superroc::core::GgmlType>(entry.type);
    const std::size_t block_bytes = entry.block_bytes;
    const std::size_t block_count = entry.block_count;
    const std::size_t block_elements = entry.block_elements;
    const std::size_t row_bytes = block_bytes * block_count;
    const std::size_t row_elements = block_elements * block_count;
    const auto* raw = bytes.data() + position;
    position += row_bytes;
    const auto* expected =
        reinterpret_cast<const float*>(bytes.data() + position);
    position += row_elements * sizeof(float);

    // The size rules of the host have to agree with the reference: same
    // block geometry, same encoded size.
    const std::size_t block_elements_host =
        superroc::quant::QuantizedBlockElements(type);
    if (block_elements_host != 0 && block_elements_host != block_elements) {
      std::cerr << "Assertion failed: " << superroc::core::ToString(type)
                << " has " << block_elements_host << " weights per block, the "
                << "reference says " << block_elements << '\n';
      std::exit(1);
    }
    const std::size_t encoded =
        superroc::quant::EncodedSizeBytes(type, row_elements);
    if (encoded != row_bytes) {
      std::cerr << "Assertion failed: " << superroc::core::ToString(type)
                << " takes " << encoded << " bytes for " << row_elements
                << " weights, the reference file holds " << row_bytes << '\n';
      std::exit(1);
    }

    std::vector<float> actual(row_elements, 0.0F);
    if (!superroc::quant::DequantizeRow(type, raw, actual.data(),
                                        actual.size())) {
      std::cerr << "Assertion failed: the dispatcher refused "
                << superroc::core::ToString(type) << '\n';
      std::exit(1);
    }
    std::int64_t worst = 0;
    std::size_t near = 0;
    for (std::size_t element = 0; element < row_elements; ++element) {
      if (FloatBits(actual[element]) == FloatBits(expected[element])) {
        continue;
      }
      const std::int64_t distance =
          UlpDistance(actual[element], expected[element]);
      worst = std::max(worst, superroc::test::OrInf(distance));
      if (distance <= 1) {
        ++near;
      }
    }
    if (worst > 1) {
      std::cerr << "Assertion failed: " << superroc::core::ToString(type)
                << " differs from the reference by " << worst
                << " unit(s) in the last place\n";
      std::exit(1);
    }
    if (near != 0) {
      std::cout << superroc::core::ToString(type) << ": " << near << " of "
                << row_elements
                << " values are one unit in the last place "
                   "away from the reference\n";
    }
  }
}

void TestDispatcher() {
  if (superroc::quant::CanDequantize(superroc::core::GgmlType::kI32)) {
    std::cerr << "Assertion failed: I32 has no dequantizer\n";
    std::exit(1);
  }
  if (superroc::quant::CanDequantize(superroc::core::GgmlType::kQ8_1)) {
    std::cerr << "Assertion failed: Q8_1 has no dequantizer\n";
    std::exit(1);
  }
  if (!superroc::quant::CanDequantize(superroc::core::GgmlType::kQ2_K) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kIQ2_XXS) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kIQ2_XS) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kIQ2_S) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kIQ1_S) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kIQ1_M) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kQ2_0) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kF32) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kF16) ||
      !superroc::quant::CanDequantize(superroc::core::GgmlType::kBF16)) {
    std::cerr << "Assertion failed: the dispatcher refuses a readable type\n";
    std::exit(1);
  }
  // A row that is not a whole number of blocks is refused, not half read.
  float scratch[64] = {0.0F};
  if (superroc::quant::DequantizeRow(superroc::core::GgmlType::kQ2_0, scratch,
                                     scratch, 65)) {
    std::cerr << "Assertion failed: Q2_0 took a row of 65 weights\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  TestQ4();
  TestQ6();
  TestQ3();
  TestQ8();
  TestQ8_0();
  TestQ4_0();
  TestFloatToFp16();
  TestQuantizeQ4_0();
  TestQ5_K();
  TestReferenceTypes();
  TestDispatcher();
  if (const char* model = ::superroc::core::GetEnv("SUPERROC_MTP_MODEL");
      model != nullptr && std::string_view(model).size() > 0) {
    TestModelRows(model);
  }
  return 0;
}
