#include "src/core/quant/packed16.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"

namespace {
using superroc::core::GgmlType;
namespace q = superroc::quant;

constexpr std::size_t kRandomBlocks = 2000;
constexpr std::uint16_t kScales[] = {0x0000, 0x8000, 0x0001, 0x8001,
                                     0x03ff, 0x83ff, 0x0400, 0x8400,
                                     0x3c00, 0xbc00, 0x7bff, 0xfbff};
constexpr std::uint8_t kPatterns[] = {0x00, 0xff, 0x55, 0xaa, 0x80, 0x7f};

void Require(bool ok, const char* message) {
  if (!ok) {
    std::cerr << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

template<typename Block>
void SetScale(Block& b, std::uint16_t bits) {
  if constexpr (std::is_same_v<Block, q::block_iq1_m>) {
    for (int i = 0; i < 4; ++i) {
      auto& high = b.scales[2 * i + 1];
      high = static_cast<std::uint8_t>((high & 15) |
                                       (((bits >> (4 * i)) & 15) << 4));
    }
  } else {
    b.d = bits;
  }
}

template<typename Block>
void Compare(GgmlType type, const char* name, const Block* blocks,
             std::size_t count) {
  constexpr std::size_t width = std::is_same_v<Block, q::block_q2_0> ? 64 : 256;
  const std::size_t n = count * width;
  const auto bytes = q::Packed16RowBytes(n);
  Require(bytes == ((n + 255) / 256) * 148, "wrong packed row size");
  std::vector<std::uint8_t> packed(bytes + 2, 0xa5);
  std::vector<float> reference(n);
  std::vector<float> actual(n + 1, 1.0F);
  Require(q::DequantizeRow(type, blocks, reference.data(), n),
          "reference rejected row");
  q::Packed16FromRow(type, blocks, packed.data() + 1, n);
  Require(packed.front() == 0xa5 && packed.back() == 0xa5,
          "packed row overrun");
  q::Packed16ToFloat(type, packed.data() + 1, actual.data(), n);
  Require(actual.back() == 1.0F, "float row overrun");
  for (std::size_t i = 0; i < n; ++i) {
    const auto want = std::bit_cast<std::uint32_t>(reference[i]);
    const auto got = std::bit_cast<std::uint32_t>(actual[i]);
    if (got != want) {
      std::cerr << name << " block " << i / width << " lane " << i % width
                << std::hex << " expected 0x" << want << " got 0x" << got
                << '\n';
      std::exit(EXIT_FAILURE);
    }
  }
}

template<typename Block>
void Check(GgmlType type, const char* name, std::mt19937& rng) {
  Require(q::Packed16Takes(type), name);
  std::vector<Block> blocks(kRandomBlocks);
  for (auto& b : blocks) {
    auto* raw = reinterpret_cast<std::uint8_t*>(&b);
    for (std::size_t i = 0; i < sizeof(Block); ++i)
      raw[i] = static_cast<std::uint8_t>(rng());
    std::uint16_t bits;
    do {
      bits = static_cast<std::uint16_t>(rng());
    } while ((bits & 0x7c00) == 0x7c00);
    SetScale(b, bits);
  }
  for (auto bits : kScales) {
    for (auto pattern : kPatterns) {
      Block b;
      std::memset(&b, pattern, sizeof(b));
      SetScale(b, bits);
      blocks.push_back(b);
    }
  }
  Compare(type, name, blocks.data(), blocks.size());
  if constexpr (std::is_same_v<Block, q::block_q2_0>) {
    for (std::size_t count = 1; count <= 7; ++count)
      Compare(type, name, blocks.data(), count);
  }
  std::cout << name << " bitwise OK " << kRandomBlocks << " random + "
            << blocks.size() - kRandomBlocks << " edge blocks\n";
}
}  // namespace

int main() {
  Require(q::Packed16RowBytes(0) == 0, "empty row has storage");
  Require(!q::Packed16Takes(GgmlType::kQ2_K), "offset type accepted");
  Require(!q::Packed16Takes(GgmlType::kF32), "float type accepted");
  std::mt19937 rng(0x16);
  Check<q::block_iq1_s>(GgmlType::kIQ1_S, "IQ1_S", rng);
  Check<q::block_iq1_m>(GgmlType::kIQ1_M, "IQ1_M", rng);
  Check<q::block_iq2_xxs>(GgmlType::kIQ2_XXS, "IQ2_XXS", rng);
  Check<q::block_iq2_xs>(GgmlType::kIQ2_XS, "IQ2_XS", rng);
  Check<q::block_iq2_s>(GgmlType::kIQ2_S, "IQ2_S", rng);
  Check<q::block_iq3_xxs>(GgmlType::kIQ3_XXS, "IQ3_XXS", rng);
  Check<q::block_iq3_s>(GgmlType::kIQ3_S, "IQ3_S", rng);
  Check<q::block_iq4_xs>(GgmlType::kIQ4_XS, "IQ4_XS", rng);
  Check<q::block_q3_K>(GgmlType::kQ3_K, "Q3_K", rng);
  Check<q::block_q2_0>(GgmlType::kQ2_0, "Q2_0", rng);
  return EXIT_SUCCESS;
}
