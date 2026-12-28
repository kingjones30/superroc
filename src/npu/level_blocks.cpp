#include "src/npu/level_blocks.hpp"

#include <array>
#include <bit>
#include <cstring>

#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace superroc::npu {
namespace {

constexpr std::size_t kGroup = 32;       // Weights of a row with one scale.
constexpr std::size_t kGroupBytes = 17;  // 16 bytes of codes and the scale.
constexpr std::size_t kScaleBytes = 512;

// The level of each of our codes, one row per step set: the decoder's
// tables (tools/npu/array4/kernel/decode_codes.h, README there). Sets 1, 3
// and 4 use codes 0 to 14; set 2, which has no zero, uses all 16.
constexpr std::array<std::array<std::int8_t, 16>, 4> kCodeLevel = {{
    {-10, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 10, 0},
    {-20, -16, -12, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 12, 16, 20},
    {-8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 0},
    {-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 0},
}};
constexpr std::array<int, 4> kCodeCount = {15, 16, 15, 15};

// Our code for the level a file's nibble stands for, in the set in use.
std::array<std::uint8_t, 16> Ordered(const core::Fp4Steps& steps, int set) {
  std::array<std::uint8_t, 16> out{};
  for (int nibble = 0; nibble < 16; ++nibble) {
    const int level = core::Fp4StepOf(steps, nibble);
    out[nibble] = 0;
    for (int code = 0; code < kCodeCount[set - 1]; ++code) {
      if (kCodeLevel[set - 1][code] == level) {
        out[nibble] = static_cast<std::uint8_t>(code);
        break;
      }
    }
  }
  return out;
}

// The scale's 4 bits of exponent and 3 of mantissa as a 16-bit float, with
// the set's scale unit (fp4_steps.hpp: sets 2 and 3 scale a quarter as far
// as set 1, set 4 a sixteenth).
std::uint16_t Scale(std::uint8_t e, const core::Fp4Steps& steps) {
  if (e > 0x7E)
    return 0;
  const unsigned exponent = e >> 3;
  const unsigned mantissa = e & 7U;
  if (exponent != 0) {
    return static_cast<std::uint16_t>(((exponent + steps.float_exponent) << 7) |
                                      (mantissa << 4));
  }
  const float small = static_cast<float>(mantissa) * steps.low;
  return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(small) >> 16);
}

}  // namespace

bool HasLevelBlocks(core::GgmlType type) noexcept {
  // A file's 4-bit tensors reach here as the fast type, with the process
  // already holding the file's set; the file spellings of a set (types
  // 130 to 133) are taken only while that set is in use.
  const int set = core::CurrentFp4Steps();
  switch (type) {
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return true;
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS2:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2:
      return set == 2;
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS3:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3:
      return set == 3;
    default:
      return false;
  }
}

std::size_t LevelBlocksBytes(std::size_t rows, std::size_t columns) noexcept {
  if (rows % (2 * kLevelBlockRows) != 0 || columns % kLevelBlockColumns != 0) {
    return 0;
  }
  return rows / kLevelBlockRows * (columns / kLevelBlockColumns) *
         kLevelBlockBytes;
}

bool PackLevelBlocks(core::GgmlType type, const std::uint8_t* weights,
                     std::size_t row_bytes, std::size_t rows,
                     std::size_t columns, std::uint8_t* out) {
  if (!HasLevelBlocks(type) || LevelBlocksBytes(rows, columns) == 0 ||
      row_bytes < columns / kGroup * kGroupBytes) {
    return false;
  }
  const core::Fp4Steps& steps = core::HostFp4Steps();
  const auto ordered = Ordered(steps, core::CurrentFp4Steps());
  const std::size_t across = columns / kLevelBlockColumns;
  const auto pairs = static_cast<std::ptrdiff_t>(rows / (2 * kLevelBlockRows));
  for (std::ptrdiff_t pair = 0; pair < pairs; ++pair) {
    for (std::size_t at = 0; at < across * 2; ++at) {
      const std::size_t first_row =
          (static_cast<std::size_t>(pair) * 2 + at % 2) * kLevelBlockRows;
      std::uint8_t* block =
          out +
          (static_cast<std::size_t>(pair) * across * 2 + at) * kLevelBlockBytes;
      std::memset(block, 0, kLevelBlockBytes);
      for (std::size_t r = 0; r < kLevelBlockRows; ++r) {
        const std::uint8_t* row =
            weights + (first_row + r) * row_bytes +
            at / 2 * (kLevelBlockColumns / kGroup) * kGroupBytes;
        for (std::size_t g = 0; g < kLevelBlockColumns / kGroup; ++g) {
          const std::uint8_t* group = row + g * kGroupBytes;
          const std::uint16_t scale = Scale(group[16], steps);
          std::memcpy(block + (g * kLevelBlockRows + r) * 2, &scale, 2);
          for (std::size_t i = 0; i < kGroup; ++i) {
            const unsigned code =
                i < 16 ? group[i] & 15U : unsigned{group[i - 16]} >> 4;
            const std::size_t column = g * kGroup + i;
            const std::size_t lane =
                ((column / 8 * 4 + r / 8) * 8 + r % 8) * 8 + column % 8;
            block[kScaleBytes + lane / 2] |=
                static_cast<std::uint8_t>(ordered[code] << (4 * (lane % 2)));
          }
        }
      }
    }
  }
  return true;
}

}  // namespace superroc::npu
