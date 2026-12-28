#include "src/npu/qwen_codecs.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace superroc::npu {
namespace {

std::uint32_t BiasedExponent(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits >> 23) & 0xFFu;
}

void EncodeOneGroup(const float* v, std::uint8_t* out) {
  std::uint32_t top = 0;
  for (std::size_t i = 0; i < kCodecGroupValues; ++i) {
    const std::uint32_t e = BiasedExponent(v[i]);
    if (e > top) {
      top = e;
    }
  }
  float inv = 0.0F;
  if (top >= 7) {
    int shift = 133 - static_cast<int>(top);
    inv = std::ldexp(1.0F, shift);
  }
  out[0] = static_cast<std::uint8_t>(top);
  for (std::size_t i = 0; i < kCodecGroupValues; ++i) {
    float q = std::nearbyint(v[i] * inv);
    if (q > 127.0F) {
      q = 127.0F;
    } else if (q < -128.0F) {
      q = -128.0F;
    }
    out[1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
  }
}

void DecodeOneGroup(const std::uint8_t* in, float* v) {
  const float mult = std::ldexp(1.0F, static_cast<int>(in[0]) - 127) / 64.0F;
  for (std::size_t i = 0; i < kCodecGroupValues; ++i) {
    const float q = static_cast<float>(static_cast<std::int8_t>(in[1 + i]));
    v[i] = q * mult;
  }
}

}  // namespace

void EncodeGroupsInto(const float* values, std::size_t count,
                      std::uint8_t* out) {
  const std::size_t groups = count / kCodecGroupValues;
  for (std::size_t g = 0; g < groups; ++g) {
    EncodeOneGroup(values + g * kCodecGroupValues, out + g * kCodecGroupBytes);
  }
}

std::vector<std::uint8_t> EncodeGroups(const float* values, std::size_t count) {
  std::vector<std::uint8_t> out(EncodedTileBytes(count));
  EncodeGroupsInto(values, count, out.data());
  return out;
}

std::vector<float> DecodeGroups(const std::uint8_t* groups,
                                std::size_t group_count) {
  std::vector<float> out(group_count * kCodecGroupValues);
  for (std::size_t g = 0; g < group_count; ++g) {
    DecodeOneGroup(groups + g * kCodecGroupBytes,
                   out.data() + g * kCodecGroupValues);
  }
  return out;
}

std::vector<std::uint8_t> EncodeActivations(const float* values,
                                            std::size_t rows,
                                            std::size_t cols) {
  if (values == nullptr || !ActivationLayoutValid(rows, cols)) {
    return {};
  }
  std::vector<std::uint8_t> out(EncodedTileBytes(rows * cols));
  const std::size_t groups = rows * cols / kCodecGroupValues;
  for (std::size_t g = 0; g < groups; ++g) {
    const CodecIndex src = ActivationGroupSource(g, cols);
    EncodeOneGroup(values + src.row * cols + src.column,
                   out.data() + g * kCodecGroupBytes);
  }
  return out;
}

std::vector<float> DecodeActivations(const std::uint8_t* groups,
                                     std::size_t rows, std::size_t cols) {
  if (groups == nullptr || !ActivationLayoutValid(rows, cols)) {
    return {};
  }
  std::vector<float> out(rows * cols);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < cols; column += kCodecGroupValues) {
      const std::size_t g = ActivationGroupIndex(row, column, cols);
      DecodeOneGroup(groups + g * kCodecGroupBytes,
                     out.data() + row * cols + column);
    }
  }
  return out;
}

bool EncodeWeightColumnsInto(const float* values, std::size_t k,
                             std::size_t column0, std::size_t columns,
                             std::uint8_t* out, std::size_t out_bytes) {
  if (values == nullptr || out == nullptr || !WeightLayoutValid(k) ||
      column0 % kCodecGroupValues != 0 || columns % kCodecGroupValues != 0 ||
      column0 + columns > kCodecSliceColumns ||
      out_bytes < EncodedTileBytes(k * kCodecSliceColumns)) {
    return false;
  }
  for (std::size_t j = 0; j < columns; ++j) {
    const std::size_t column = column0 + j;
    const float* source = values + j * k;
    for (std::size_t k_index = 0; k_index < k; k_index += kCodecGroupValues) {
      EncodeOneGroup(
          source + k_index,
          out + WeightGroupIndex(column, k_index, k) * kCodecGroupBytes);
    }
  }
  return true;
}

std::vector<std::uint8_t> EncodeWeights(const float* values, std::size_t k) {
  if (values == nullptr || !WeightLayoutValid(k)) {
    return {};
  }
  std::vector<std::uint8_t> out(EncodedTileBytes(k * kCodecSliceColumns));
  EncodeWeightColumnsInto(values, k, 0, kCodecSliceColumns, out.data(),
                          out.size());
  return out;
}

std::vector<float> DecodeWeights(const std::uint8_t* groups, std::size_t k) {
  if (groups == nullptr || !WeightLayoutValid(k)) {
    return {};
  }
  std::vector<float> out(k * kCodecSliceColumns);
  for (std::size_t column = 0; column < kCodecSliceColumns; ++column) {
    for (std::size_t k_index = 0; k_index < k; k_index += kCodecGroupValues) {
      const std::size_t g = WeightGroupIndex(column, k_index, k);
      DecodeOneGroup(groups + g * kCodecGroupBytes,
                     out.data() + column * k + k_index);
    }
  }
  return out;
}

std::vector<std::uint8_t> EncodeOutput(const float* values, std::size_t rows) {
  if (values == nullptr || !OutputLayoutValid(rows, kCodecSliceColumns)) {
    return {};
  }
  // The program writes whole 512-row C tiles, so the stream is sized for
  // every tile the rows fall in; the groups of the padding rows stay zero,
  // which is what those rows of a real C buffer hold.
  std::vector<std::uint8_t> out(EncodedDecodeBytes(rows, kCodecSliceColumns));
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < kCodecSliceColumns;
         column += kCodecGroupValues) {
      const std::size_t g = OutputGroupIndex(row, column, kCodecSliceColumns);
      EncodeOneGroup(values + row * kCodecSliceColumns + column,
                     out.data() + g * kCodecGroupBytes);
    }
  }
  return out;
}

std::vector<float> DecodeOutput(const std::uint8_t* groups, std::size_t rows) {
  if (groups == nullptr || !OutputLayoutValid(rows, kCodecSliceColumns)) {
    return {};
  }
  std::vector<float> out(rows * kCodecSliceColumns);
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < kCodecSliceColumns;
         column += kCodecGroupValues) {
      const std::size_t g = OutputGroupIndex(row, column, kCodecSliceColumns);
      DecodeOneGroup(groups + g * kCodecGroupBytes,
                     out.data() + row * kCodecSliceColumns + column);
    }
  }
  return out;
}

std::vector<float> FusedSwiglu(const float* gate, const float* up,
                               std::size_t count) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float g = gate[i];
    const float silu = g / (1.0F + std::exp(-g));
    out[i] = silu * up[i];
  }
  return out;
}

}  // namespace superroc::npu
