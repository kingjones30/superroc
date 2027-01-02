#include "src/core/quant/packed16.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::quant {
namespace {
using core::GgmlType;
using Byte = std::uint8_t;
constexpr std::size_t kWidth = 256;

// Each group of 32 pairs lane j (low) with j+16 (high). The last
// 20 bytes hold sixteen signed factors and a base, or four Q2_0 scales.
struct Tile {
  Byte codes[128];
  std::int8_t factors[16];
  float base;

  void Put(int i, int code) {
    codes[16 * (i / 32) + i % 16] |=
        static_cast<Byte>(code << (i & 16 ? 4 : 0));
  }

  void Pair(int group, int factor) {
    factors[2 * group] = factors[2 * group + 1] =
        static_cast<std::int8_t>(factor);
  }
};
static_assert(sizeof(Tile) == 148);
static_assert(offsetof(Tile, factors) == 128 && offsetof(Tile, base) == 144);

constexpr std::int8_t kIq1[16] = {1, 7, 9, -1, -7, -9};
constexpr std::int8_t kIq2[16] = {8, 25, 43, -8, -25, -43};
constexpr std::int8_t kIq3xxs[16] = {4,  12,  20,  28,  36,  44,  52,  62,
                                     -4, -12, -20, -28, -36, -44, -52, -62};
constexpr std::int8_t kIq3s[16] = {1,  3,  5,  7,  9,  11,  13,  15,
                                   -1, -3, -5, -7, -9, -11, -13, -15};
constexpr std::int8_t kQ3[16] = {-4, -3, -2, -1, 0, 1, 2, 3};
constexpr std::int8_t kQ2[16] = {-1, 0, 1, 2};

const std::int8_t* Table(GgmlType type) {
  switch (type) {
    case GgmlType::kIQ1_S:
    case GgmlType::kIQ1_M:
      return kIq1;
    case GgmlType::kIQ2_XXS:
    case GgmlType::kIQ2_XS:
    case GgmlType::kIQ2_S:
      return kIq2;
    case GgmlType::kIQ3_XXS:
      return kIq3xxs;
    case GgmlType::kIQ3_S:
      return kIq3s;
    case GgmlType::kIQ4_XS:
      return kValuesIq4Nl;
    case GgmlType::kQ3_K:
      return kQ3;
    case GgmlType::kQ2_0:
      return kQ2;
    default:
      return nullptr;
  }
}

template<typename T>
T Read(const void* p) {
  T out;
  std::memcpy(&out, p, sizeof(T));
  return out;
}

int Nibble(const Byte* data, int i) {
  return (data[i / 2] >> (4 * (i % 2))) & 15;
}

// Invert the byte alphabets once. All source grid entries belong to
// the corresponding alphabet. The IQ1 shift is folded into each code.
constexpr auto Inverse(const std::int8_t (&values)[16]) {
  std::array<Byte, 256> result{};
  for (Byte i = 0; i < 16; ++i)
    result[static_cast<Byte>(values[i])] = i;
  return result;
}

void PutIq1(Tile& t, int group, int index, bool negative_shift) {
  constexpr auto codes = Inverse(kIq1);
  const auto grid = Iq1sGrid()[index];
  for (int j = 0; j < 8; ++j) {
    const auto value = static_cast<std::int8_t>(grid >> (8 * j));
    t.Put(8 * group + j,
          codes[static_cast<Byte>(8 * value + (negative_shift ? -1 : 1))]);
  }
}

void Pack(Tile& t, const block_iq1_s& b) {
  t.base = Fp16ToFloat(b.d) / 8;
  for (int g = 0; g < 8; ++g) {
    const int h = b.qh[g];
    t.Pair(g, 1 + 2 * ((h >> 12) & 7));
    for (int j = 0; j < 4; ++j) {
      const int i = 4 * g + j;
      PutIq1(t, i, b.qs[i] | (((h >> (3 * j)) & 7) << 8), (h & 0x8000) != 0);
    }
  }
}

void Pack(Tile& t, const block_iq1_m& b) {
  std::uint16_t d = 0;
  for (int i = 0; i < 4; ++i) {
    const auto word = Read<std::uint16_t>(b.scales + 2 * i);
    d |= static_cast<std::uint16_t>((word >> 12) << (4 * i));
    for (int j = 0; j < 4; ++j)
      t.factors[4 * i + j] =
          static_cast<std::int8_t>(1 + 2 * ((word >> (3 * j)) & 7));
  }
  t.base = Fp16ToFloat(d) / 8;
  for (int i = 0; i < 32; ++i) {
    const int h = Nibble(b.qh, i);
    PutIq1(t, i, b.qs[i] | ((h & 7) << 8), (h & 8) != 0);
  }
}

template<const std::int8_t (&Values)[16], typename Word>
void PutSigned(Tile& t, int offset, Word grid, int signs) {
  constexpr auto codes = Inverse(Values);
  for (int j = 0; j < static_cast<int>(sizeof(Word)); ++j) {
    const int magnitude = static_cast<Byte>(grid >> (8 * j));
    const int value = (signs & (1 << j)) ? -magnitude : magnitude;
    t.Put(offset + j, codes[static_cast<Byte>(value)]);
  }
}

void Pack(Tile& t, const block_iq2_xxs& b) {
  t.base = Fp16ToFloat(b.d) / 8;
  for (int g = 0; g < 8; ++g) {
    const auto* p = reinterpret_cast<const Byte*>(b.qs) + 8 * g;
    const auto word = Read<std::uint32_t>(p + 4);
    t.Pair(g, 1 + 2 * static_cast<int>(word >> 28));
    for (int j = 0; j < 4; ++j)
      PutSigned<kIq2>(t, 32 * g + 8 * j, Iq2xxsGrid()[p[j]],
                      Iq2xsSigns()[(word >> (7 * j)) & 127]);
  }
}

void Pack(Tile& t, const block_iq2_xs& b) {
  t.base = Fp16ToFloat(b.d) / 8;
  for (int i = 0; i < 16; ++i)
    t.factors[i] = static_cast<std::int8_t>(1 + 2 * Nibble(b.scales, i));
  for (int i = 0; i < 32; ++i) {
    const auto word = b.qs[i];
    PutSigned<kIq2>(t, 8 * i, Iq2xsGrid()[word & 511], Iq2xsSigns()[word >> 9]);
  }
}

void Pack(Tile& t, const block_iq2_s& b) {
  t.base = Fp16ToFloat(b.d) / 8;
  for (int i = 0; i < 16; ++i)
    t.factors[i] = static_cast<std::int8_t>(1 + 2 * Nibble(b.scales, i));
  for (int i = 0; i < 32; ++i) {
    const int high = (b.qh[i / 4] >> (2 * (i % 4))) & 3;
    PutSigned<kIq2>(t, 8 * i, Iq2sGrid()[b.qs[i] | (high << 8)], b.qs[32 + i]);
  }
}

void Pack(Tile& t, const block_iq3_xxs& b) {
  t.base = Fp16ToFloat(b.d) / 4;
  for (int g = 0; g < 8; ++g) {
    const auto word = Read<std::uint32_t>(b.qs + 64 + 4 * g);
    t.Pair(g, 1 + 2 * static_cast<int>(word >> 28));
    for (int j = 0; j < 8; ++j) {
      const int signs = Iq2xsSigns()[(word >> (7 * (j / 2))) & 127];
      PutSigned<kIq3xxs>(t, 32 * g + 4 * j, Iq3xxsGrid()[b.qs[8 * g + j]],
                         signs >> (4 * (j % 2)));
    }
  }
}

void Pack(Tile& t, const block_iq3_s& b) {
  t.base = Fp16ToFloat(b.d);
  for (int g = 0; g < 8; ++g) {
    t.Pair(g, 1 + 2 * Nibble(b.scales, g));
    for (int j = 0; j < 8; ++j) {
      const int i = 8 * g + j;
      const int high = (b.qh[g] >> j) & 1;
      PutSigned<kIq3s>(t, 4 * i, Iq3sGrid()[b.qs[i] | (high << 8)],
                       b.signs[i / 2] >> (4 * (i % 2)));
    }
  }
}

void Pack(Tile& t, const block_iq4_xs& b) {
  t.base = Fp16ToFloat(b.d);
  std::memcpy(t.codes, b.qs, sizeof(t.codes));
  for (int g = 0; g < 8; ++g) {
    const int high = (b.scales_h >> (2 * g)) & 3;
    t.Pair(g, (Nibble(b.scales_l, g) | (high << 4)) - 32);
  }
}

void Pack(Tile& t, const block_q3_K& b) {
  t.base = Fp16ToFloat(b.d);
  for (int i = 0; i < 16; ++i) {
    const int low = (b.scales[i % 8] >> (4 * (i / 8))) & 15;
    const int high = (b.scales[8 + i % 4] >> (2 * (i / 4))) & 3;
    t.factors[i] = static_cast<std::int8_t>((low | (high << 4)) - 32);
  }
  for (int g = 0; g < 8; ++g) {
    for (int j = 0; j < 32; ++j) {
      const int low = (b.qs[32 * (g / 4) + j] >> (2 * (g % 4))) & 3;
      t.Put(32 * g + j, low | (((b.hmask[j] >> g) & 1) << 2));
    }
  }
}

void PackQ2(Tile& t, const Byte* src, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    const auto b = Read<block_q2_0>(src + i * sizeof(block_q2_0));
    const float scale = Fp16ToFloat(b.d);
    std::memcpy(t.factors + i * sizeof(float), &scale, sizeof(float));
    for (int j = 0; j < 64; ++j)
      t.Put(64 * static_cast<int>(i) + j, (b.qs[j / 4] >> (2 * (j % 4))) & 3);
  }
}

template<typename Block>
void PackRow(const Byte* src, Byte* dst, std::size_t n) {
  for (; n != 0; n -= kWidth, src += sizeof(Block), dst += sizeof(Tile)) {
    Tile t{};
    Pack(t, Read<Block>(src));
    std::memcpy(dst, &t, sizeof(t));
  }
}
}  // namespace

bool Packed16Takes(core::GgmlType type) noexcept {
  return Table(type) != nullptr;
}

std::size_t Packed16RowBytes(std::size_t n) noexcept {
  return (n / kWidth + (n % kWidth != 0)) * sizeof(Tile);
}

void Packed16FromRow(core::GgmlType type, const void* src, Byte* dst,
                     std::size_t n) {
  const auto* data = static_cast<const Byte*>(src);
  if (type == GgmlType::kQ2_0) {
    if (n % 64 != 0)
      return;
    for (std::size_t left = n / 64; left != 0;) {
      const auto count = std::min<std::size_t>(4, left);
      Tile t{};
      PackQ2(t, data, count);
      std::memcpy(dst, &t, sizeof(t));
      data += count * sizeof(block_q2_0);
      dst += sizeof(Tile);
      left -= count;
    }
    return;
  }
  if (n % kWidth != 0)
    return;
  switch (type) {
    case GgmlType::kIQ1_S:
      return PackRow<block_iq1_s>(data, dst, n);
    case GgmlType::kIQ1_M:
      return PackRow<block_iq1_m>(data, dst, n);
    case GgmlType::kIQ2_XXS:
      return PackRow<block_iq2_xxs>(data, dst, n);
    case GgmlType::kIQ2_XS:
      return PackRow<block_iq2_xs>(data, dst, n);
    case GgmlType::kIQ2_S:
      return PackRow<block_iq2_s>(data, dst, n);
    case GgmlType::kIQ3_XXS:
      return PackRow<block_iq3_xxs>(data, dst, n);
    case GgmlType::kIQ3_S:
      return PackRow<block_iq3_s>(data, dst, n);
    case GgmlType::kIQ4_XS:
      return PackRow<block_iq4_xs>(data, dst, n);
    case GgmlType::kQ3_K:
      return PackRow<block_q3_K>(data, dst, n);
    default:
      return;
  }
}

void Packed16ToFloat(core::GgmlType type, const Byte* src, float* dst,
                     std::size_t n) {
  const auto* table = Table(type);
  const bool q2 = type == GgmlType::kQ2_0;
  if (!table || n % (q2 ? 64 : kWidth) != 0)
    return;
  while (n != 0) {
    const Tile t = Read<Tile>(src);
    const auto count = std::min(n, kWidth);
    for (std::size_t i = 0; i < count; i += 16) {
      const float scale = q2 ? Read<float>(t.factors + sizeof(float) * (i / 64))
                             : t.base * t.factors[i / 16];
      const auto* codes = t.codes + 16 * (i / 32);
      const int shift = (i & 16) ? 4 : 0;
      for (int j = 0; j < 16; ++j)
        dst[j] = scale * table[(codes[j] >> shift) & 15];
      dst += 16;
    }
    n -= count;
    src += sizeof(Tile);
  }
}

}  // namespace superroc::quant
