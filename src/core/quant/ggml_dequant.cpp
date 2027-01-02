#include "src/core/quant/ggml_dequant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

#include "src/core/rocm_fp4/fp4_steps.hpp"
#include "src/core/rocm_fp4/fp5_block.hpp"

namespace superroc::quant {

// Standard half-precision float to single-precision float conversion
float Fp16ToFloat(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1F;
  const std::uint32_t mant = h & 0x3FF;

  if (exp == 0) {
    if (mant == 0) {
      float zero = 0.0f;
      std::memcpy(&zero, &sign, sizeof(float));
      return zero;
    }
    const float f =
        (static_cast<float>(mant) / 1024.0f) * std::ldexp(1.0f, -14);
    return (h & 0x8000) ? -f : f;
  }
  if (exp == 31) {
    const std::uint32_t val = sign | 0x7F800000U | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &val, sizeof(float));
    return f;
  }

  const std::uint32_t val = sign | ((exp + 112) << 23) | (mant << 13);
  float f = 0.0f;
  std::memcpy(&f, &val, sizeof(float));
  return f;
}

// Block layouts (block_q4_K, block_q5_K, block_q6_K, block_q3_K,
// block_q8_K, block_q8_0) now live in the header; they are the canonical
// layout source. Definitions removed here to avoid ODR redefinition.

namespace {

void GetQ4ScaleMin(std::size_t index, const std::uint8_t* packed,
                   std::uint8_t& scale, std::uint8_t& minimum) noexcept {
  if (index < 4) {
    scale = packed[index] & 0x3FU;
    minimum = packed[index + 4] & 0x3FU;
    return;
  }
  scale = static_cast<std::uint8_t>((packed[index + 4] & 0x0FU) |
                                    ((packed[index - 4] >> 6U) << 4U));
  minimum = static_cast<std::uint8_t>((packed[index + 4] >> 4U) |
                                      ((packed[index] >> 6U) << 4U));
}

std::array<std::int8_t, 16> UnpackQ3Scales(
    const std::uint8_t* packed) noexcept {
  std::array<std::int8_t, 16> scales{};
  for (std::size_t index = 0; index < scales.size(); ++index) {
    const auto low =
        index < 8 ? packed[index] & 0x0FU : (packed[index - 8] >> 4U) & 0x0FU;
    const auto high = (packed[8 + (index % 4)] >> (2U * (index / 4))) & 0x03U;
    scales[index] =
        static_cast<std::int8_t>(static_cast<int>(low | (high << 4U)) - 32);
  }
  return scales;
}

float Q4Value(const block_q4_K& block, std::size_t index) noexcept {
  const std::size_t group = index / 32;
  const std::size_t pair = group / 2;
  const bool high_nibble = (group & 1U) != 0;
  const std::size_t lane = index % 32;
  const std::uint8_t packed = block.qs[(pair * 32) + lane];
  const std::uint8_t quant = high_nibble ? packed >> 4U : packed & 0x0FU;
  std::uint8_t scale = 0;
  std::uint8_t minimum = 0;
  GetQ4ScaleMin(group, block.scales, scale, minimum);
  return Fp16ToFloat(block.d) * static_cast<float>(scale) *
             static_cast<float>(quant) -
         Fp16ToFloat(block.dmin) * static_cast<float>(minimum);
}

float Q5Value(const block_q5_K& block, std::size_t index) noexcept {
  const std::size_t gg = index / 64;  // 0..3
  const std::size_t wv = index % 64;  // 0..63
  const std::size_t lane = wv % 32;   // 0..31
  const bool lohalf = (wv < 32);
  const std::uint8_t qb = block.qs[(gg * 32) + lane];
  const std::uint8_t quant4 = lohalf ? (qb & 0x0FU) : (qb >> 4U);
  const std::uint8_t qhb = block.qh[lane];
  const int bit = static_cast<int>(2 * gg) + (lohalf ? 0 : 1);  // 0..7
  const std::uint8_t quant = static_cast<std::uint8_t>(
      quant4 + (((qhb >> bit) & 1U) ? 16U : 0U));       // 0..31
  const std::size_t sis = (2 * gg) + (lohalf ? 0 : 1);  // 0..7
  std::uint8_t sc = 0;
  std::uint8_t m = 0;
  GetQ4ScaleMin(sis, block.scales, sc, m);
  return Fp16ToFloat(block.d) * static_cast<float>(sc) *
             static_cast<float>(quant) -
         Fp16ToFloat(block.dmin) * static_cast<float>(m);
}

float Q6Value(const block_q6_K& block, std::size_t index) noexcept {
  const std::size_t half = index / 128;
  const std::size_t within_half = index % 128;
  const std::size_t segment = within_half / 32;
  const std::size_t lane = within_half % 32;
  const std::size_t ql_base = half * 64;
  const std::uint8_t qh = block.qh[(half * 32) + lane];

  std::uint8_t low = 0;
  std::uint8_t high = 0;
  switch (segment) {
    case 0:
      low = block.ql[ql_base + lane] & 0x0FU;
      high = qh & 0x03U;
      break;
    case 1:
      low = block.ql[ql_base + 32 + lane] & 0x0FU;
      high = (qh >> 2U) & 0x03U;
      break;
    case 2:
      low = block.ql[ql_base + lane] >> 4U;
      high = (qh >> 4U) & 0x03U;
      break;
    default:
      low = block.ql[ql_base + 32 + lane] >> 4U;
      high = (qh >> 6U) & 0x03U;
      break;
  }

  const std::size_t scale_index = (half * 8) + (lane / 16) + (segment * 2);
  const auto quant =
      static_cast<std::int8_t>(static_cast<int>((high << 4U) | low) - 32);
  return Fp16ToFloat(block.d) * static_cast<float>(block.scales[scale_index]) *
         static_cast<float>(quant);
}

float Q3Value(const block_q3_K& block,
              const std::array<std::int8_t, 16>& scales,
              std::size_t index) noexcept {
  const std::size_t half = index / 128;
  const std::size_t within_half = index % 128;
  const std::size_t scale_pair = within_half / 32;
  const std::size_t lane = within_half % 32;
  const std::size_t quant_index = (half * 32) + lane;
  const std::uint8_t shift = static_cast<std::uint8_t>(2U * scale_pair);
  const std::uint8_t high_mask =
      static_cast<std::uint8_t>(1U << ((half * 4) + scale_pair));
  const auto low =
      static_cast<std::int8_t>((block.qs[quant_index] >> shift) & 0x03U);
  const auto quant = static_cast<std::int8_t>(
      static_cast<int>(low) - ((block.hmask[lane] & high_mask) != 0 ? 0 : 4));
  const std::size_t scale_index = (half * 8) + (scale_pair * 2) + (lane / 16);
  return Fp16ToFloat(block.d) * static_cast<float>(scales[scale_index]) *
         static_cast<float>(quant);
}

}  // namespace

std::size_t QuantizedRowBytes(core::GgmlType type,
                              std::size_t elements) noexcept {
  const std::size_t block_qk = QuantizedBlockElements(type);
  std::size_t block_bytes = 0;
  switch (type) {
    // GGML storage layouts also used by the DeepSeek runtime. Storage support
    // here does not imply that every model has a compute kernel for the type.
    case core::GgmlType::kQ4_0:
      block_bytes = 18;
      break;
    case core::GgmlType::kQ4_0_ROCMFP4:
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS2:
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS3:
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS4:
    case core::GgmlType::kQ4_0_ROCMFP4_FINE:
      block_bytes = 18;
      break;
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS4:
      block_bytes = 17;
      break;
    case core::GgmlType::kQ5_0_ROCMFP5:
      block_bytes = core::kFp5BlockBytes;
      break;
    case core::GgmlType::kQ4_1:
      block_bytes = 20;
      break;
    case core::GgmlType::kQ5_0:
      block_bytes = 22;
      break;
    case core::GgmlType::kQ5_1:
      block_bytes = 24;
      break;
    case core::GgmlType::kQ8_1:
      block_bytes = 36;
      break;
    case core::GgmlType::kQ2_K:
      block_bytes = 84;
      break;
    case core::GgmlType::kIQ2_XXS:
      block_bytes = 66;
      break;
    case core::GgmlType::kIQ2_XS:
      block_bytes = sizeof(block_iq2_xs);
      break;
    case core::GgmlType::kIQ1_S:
      block_bytes = sizeof(block_iq1_s);
      break;
    case core::GgmlType::kIQ2_S:
      block_bytes = sizeof(block_iq2_s);
      break;
    case core::GgmlType::kIQ1_M:
      block_bytes = sizeof(block_iq1_m);
      break;
    case core::GgmlType::kQ2_0:
      block_bytes = sizeof(block_q2_0);
      break;
    case core::GgmlType::kQ3_K:
      block_bytes = sizeof(block_q3_K);
      break;
    case core::GgmlType::kQ4_K:
      block_bytes = sizeof(block_q4_K);
      break;
    case core::GgmlType::kQ5_K:
      block_bytes = sizeof(block_q5_K);
      break;
    case core::GgmlType::kQ6_K:
      block_bytes = sizeof(block_q6_K);
      break;
    case core::GgmlType::kQ8_K:
      block_bytes = sizeof(block_q8_K);
      break;
    case core::GgmlType::kQ8_0:
      block_bytes = sizeof(block_q8_0);
      break;
    case core::GgmlType::kQ8_0_ROCMFPX:
      block_bytes = sizeof(block_q8_0_rocmfpx);
      break;
    case core::GgmlType::kMXFP4:
      block_bytes = sizeof(block_mxfp4);
      break;
    case core::GgmlType::kNVFP4:
      block_bytes = sizeof(block_nvfp4);
      break;
    case core::GgmlType::kIQ4_NL:
      block_bytes = sizeof(block_iq4_nl);
      break;
    case core::GgmlType::kIQ4_XS:
      block_bytes = sizeof(block_iq4_xs);
      break;
    case core::GgmlType::kIQ3_S:
      block_bytes = sizeof(block_iq3_s);
      break;
    case core::GgmlType::kIQ3_XXS:
      block_bytes = sizeof(block_iq3_xxs);
      break;
    default:
      return 0;
  }
  if ((elements % block_qk) != 0) {
    return 0;
  }
  const std::size_t blocks = elements / block_qk;
  if (blocks > std::numeric_limits<std::size_t>::max() / block_bytes) {
    return 0;
  }
  return blocks * block_bytes;
}

std::size_t EncodedSizeBytes(core::GgmlType type,
                             std::size_t elements) noexcept {
  switch (type) {
    case core::GgmlType::kI32:
      if (elements >
          std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t)) {
        return 0;
      }
      return elements * sizeof(std::int32_t);
    case core::GgmlType::kF32:
      if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return 0;
      }
      return elements * sizeof(float);
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
      if (elements >
          std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        return 0;
      }
      return elements * sizeof(std::uint16_t);
    case core::GgmlType::kE4M3:
      return elements;
    default:
      return QuantizedRowBytes(type, elements);
  }
}

void DequantizeQ4_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q4_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q4Value(blocks[b], i);
    }
  }
}

void DequantizeQ5_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q5_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q5Value(blocks[b], i);
    }
  }
}

void DequantizeQ6_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q6_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q6Value(blocks[b], i);
    }
  }
}

void DequantizeQ3_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q3_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    const auto scales = UnpackQ3Scales(blocks[b].scales);
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q3Value(blocks[b], scales, i);
    }
  }
}

void DequantizeQ8_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q8_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = blocks[b].d * static_cast<float>(blocks[b].qs[i]);
    }
  }
}

float DotProductQ4_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q4_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q4Value(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductQ5_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q5_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q5Value(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductQ6_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q6_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q6Value(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductQ3_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q3_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const auto scales = UnpackQ3Scales(blocks[b].scales);
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q3Value(blocks[b], scales, i) * v[i];
    }
  }
  return sum;
}

float DotProductQ8_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q8_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += blocks[b].d * static_cast<float>(blocks[b].qs[i]) * v[i];
    }
  }
  return sum;
}

void DequantizeQ8_0(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q8_0*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    for (std::size_t i = 0; i < 32; ++i) {
      dst[(b * 32) + i] = d * static_cast<float>(blocks[b].qs[i]);
    }
  }
}

float Mxfp4ScaleToFloat(std::uint8_t e) noexcept {
  // 0.5 * 2^(e - 127) = 2^(e - 128). e = 0 decodes to the smallest float
  // subnormal, as ggml's precomputed denormal pattern does.
  return std::ldexp(1.0F, static_cast<int>(e) - 128);
}

void DequantizeMXFP4(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_mxfp4*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float scale = Mxfp4ScaleToFloat(blocks[b].e);
    const std::size_t base = b * 32;
    for (std::size_t j = 0; j < 16; ++j) {
      const std::uint8_t packed = blocks[b].qs[j];
      dst[base + j] = scale * static_cast<float>(kValuesMxfp4[packed & 0x0FU]);
      dst[base + j + 16] =
          scale * static_cast<float>(kValuesMxfp4[packed >> 4U]);
    }
  }
}

float Nvfp4ScaleToFloat(std::uint8_t x) noexcept {
  if (x == 0 || x == 0x7F) {
    return 0.0F;
  }
  const int e = (x >> 3) & 15;
  const int m = x & 7;
  if (e == 0) {
    return 0.5F * std::ldexp(static_cast<float>(m), -9);
  }
  return 0.5F * std::ldexp(1.0F + static_cast<float>(m) / 8.0F, e - 7);
}

void DequantizeNVFP4(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_nvfp4*>(src);
  const std::size_t nb = k / 64;

  for (std::size_t b = 0; b < nb; ++b) {
    const std::size_t base = b * 64;
    for (std::size_t s = 0; s < 4; ++s) {
      const float scale = Nvfp4ScaleToFloat(blocks[b].d[s]);
      for (std::size_t j = 0; j < 8; ++j) {
        const std::uint8_t packed = blocks[b].qs[(s * 8) + j];
        dst[base + (s * 16) + j] =
            static_cast<float>(kValuesMxfp4[packed & 0x0FU]) * scale;
        dst[base + (s * 16) + 8 + j] =
            static_cast<float>(kValuesMxfp4[packed >> 4U]) * scale;
      }
    }
  }
}

std::uint16_t FloatToFp16(float f) noexcept {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = (x >> 16U) & 0x8000U;
  const std::uint32_t mag = x & 0x7fffffffU;

  if (mag >= 0x7f800000U) {  // inf / NaN
    return static_cast<std::uint16_t>(sign | 0x7c00U |
                                      (mag > 0x7f800000U ? 0x200U : 0U));
  }
  if (mag >= 0x47800000U) {  // >= 2^16: past the largest half
    return static_cast<std::uint16_t>(sign | 0x7c00U);
  }
  if (mag >= 0x38800000U) {  // >= 2^-14: a normal half
    // The exponent is rebased from the float bias (127) to the half bias (15)
    // before the mantissa is shifted down; rounding adds to the combined
    // value, so a mantissa carry reaches the exponent.
    std::uint32_t val =
        (((mag >> 23U) - 112U) << 10U) | ((mag >> 13U) & 0x3ffU);
    const std::uint32_t rem = mag & 0x1fffU;
    if (rem > 0x1000U || (rem == 0x1000U && (val & 1U) != 0U)) {
      ++val;
    }
    return static_cast<std::uint16_t>(sign | val);
  }
  if (mag < 0x33000000U) {  // < 2^-25: rounds to zero
    return static_cast<std::uint16_t>(sign);
  }
  // A subnormal half: make the leading one explicit, shift, then round.
  const std::uint32_t m = (mag & 0x7fffffU) | 0x800000U;
  const std::uint32_t shift = 126U - (mag >> 23U);  // 14 .. 24
  std::uint32_t h = m >> shift;
  const std::uint32_t rem = m & ((1U << shift) - 1U);
  const std::uint32_t half = 1U << (shift - 1U);
  if (rem > half || (rem == half && (h & 1U) != 0U)) {
    ++h;
  }
  return static_cast<std::uint16_t>(sign | h);
}

void QuantizeQ8_0(const float* src, void* dst, std::size_t k) noexcept {
  auto* blocks = static_cast<block_q8_0*>(dst);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* x = src + (b * 32);
    float amax = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      const float v = std::isfinite(x[j]) ? std::fabs(x[j]) : 0.0F;
      if (v > amax) {
        amax = v;
      }
    }
    const float d = amax / 127.0F;
    blocks[b].d = FloatToFp16(d);
    const float stored = Fp16ToFloat(blocks[b].d);
    if (!std::isfinite(stored) || stored == 0.0F) {
      blocks[b].d = 0;
      for (std::size_t j = 0; j < 32; ++j) {
        blocks[b].qs[j] = 0;
      }
      continue;
    }
    const float id = 1.0F / stored;
    for (std::size_t j = 0; j < 32; ++j) {
      const float v = std::isfinite(x[j]) ? x[j] : 0.0F;
      const int q = static_cast<int>(std::round(v * id));
      blocks[b].qs[j] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
    }
  }
}

void QuantizeQ4_0(const float* src, void* dst, std::size_t k) noexcept {
  auto* blocks = static_cast<block_q4_0*>(dst);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* x = src + (b * 32);
    float amax = 0.0F;
    float max = 0.0F;
    for (std::size_t j = 0; j < 32; ++j) {
      const float v = std::isfinite(x[j]) ? x[j] : 0.0F;
      if (std::fabs(v) > amax) {
        amax = std::fabs(v);
        max = v;
      }
    }
    const float d = max / -8.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    blocks[b].d = FloatToFp16(d);
    const auto code = [id](float value) {
      const float v = std::isfinite(value) ? value : 0.0F;
      // Truncation of (q + 8.5) rounds q to nearest; q is in [-8, 8].
      const int q = static_cast<int>((v * id) + 8.5F);
      return static_cast<std::uint8_t>(std::clamp(q, 0, 15));
    };
    for (std::size_t j = 0; j < 16; ++j) {
      blocks[b].qs[j] =
          static_cast<std::uint8_t>(code(x[j]) | (code(x[j + 16]) << 4U));
    }
  }
}

void DequantizeQ4_0(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q4_0*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    for (std::size_t j = 0; j < 16; ++j) {
      const int low = static_cast<int>(blocks[b].qs[j] & 0x0FU) - 8;
      const int high = static_cast<int>(blocks[b].qs[j] >> 4U) - 8;
      dst[(b * 32) + j] = d * static_cast<float>(low);
      dst[(b * 32) + j + 16] = d * static_cast<float>(high);
    }
  }
}

// ggml-quants.c dequantize_row_q4_1: x0 = qs[j] & 0xf, x1 = qs[j] >> 4,
// y = x0 * d + m, in that association.
void DequantizeQ4_1(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q4_1*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    const float m = Fp16ToFloat(blocks[b].m);
    for (std::size_t j = 0; j < 16; ++j) {
      const int low = static_cast<int>(blocks[b].qs[j] & 0x0FU);
      const int high = static_cast<int>(blocks[b].qs[j] >> 4U);
      dst[(b * 32) + j] = static_cast<float>(low) * d + m;
      dst[(b * 32) + j + 16] = static_cast<float>(high) * d + m;
    }
  }
}

// ggml-quants.c dequantize_row_q5_0, bit for bit: element j's 5th bit is qh
// bit j, element 16 + j's is qh bit 16 + j (the `(qh >> (j + 12)) & 0x10` form
// ggml writes it in; see block_q5_0).
void DequantizeQ5_0(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q5_0*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    std::uint32_t qh = 0;
    std::memcpy(&qh, blocks[b].qh, sizeof(qh));
    for (std::size_t j = 0; j < 16; ++j) {
      const std::uint8_t xh0 =
          static_cast<std::uint8_t>(((qh >> j) << 4U) & 0x10U);
      const std::uint8_t xh1 =
          static_cast<std::uint8_t>((qh >> (j + 12U)) & 0x10U);
      const int low = static_cast<int>(
          static_cast<std::int8_t>(((blocks[b].qs[j] & 0x0FU) | xh0) - 16));
      const int high = static_cast<int>(
          static_cast<std::int8_t>(((blocks[b].qs[j] >> 4U) | xh1) - 16));
      dst[(b * 32) + j] = static_cast<float>(low) * d;
      dst[(b * 32) + j + 16] = static_cast<float>(high) * d;
    }
  }
}

// ggml's dequantize_row_q5_1, in the association dequantize_row_q4_1 uses:
// y = code * d + m with the 5-bit code's high bit from qh.
void DequantizeQ5_1(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q5_1*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    const float m = Fp16ToFloat(blocks[b].m);
    std::uint32_t qh = 0;
    std::memcpy(&qh, blocks[b].qh, sizeof(qh));
    for (std::size_t j = 0; j < 16; ++j) {
      const int low = static_cast<int>((blocks[b].qs[j] & 0x0FU) |
                                       (((qh >> j) & 1U) << 4U));
      const int high = static_cast<int>((blocks[b].qs[j] >> 4U) |
                                        (((qh >> (j + 16U)) & 1U) << 4U));
      dst[(b * 32) + j] = static_cast<float>(low) * d + m;
      dst[(b * 32) + j + 16] = static_cast<float>(high) * d + m;
    }
  }
}

namespace {

float DotDecoded(const float* w, const float* v, std::size_t k) {
  float sum = 0.0F;
  for (std::size_t i = 0; i < k; ++i) {
    sum += w[i] * v[i];
  }
  return sum;
}

}  // namespace

float DotProductQ4_0(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  std::vector<float> w(k);
  DequantizeQ4_0(row_data, w.data(), k);
  return DotDecoded(w.data(), vec.data(), k);
}

float DotProductQ4_1(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  std::vector<float> w(k);
  DequantizeQ4_1(row_data, w.data(), k);
  return DotDecoded(w.data(), vec.data(), k);
}

float DotProductQ5_0(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  std::vector<float> w(k);
  DequantizeQ5_0(row_data, w.data(), k);
  return DotDecoded(w.data(), vec.data(), k);
}

float DotProductQ8_0(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q8_0*>(row_data);
  const std::size_t nb = k / 32;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    const float* v = vec.data() + b * 32;

    for (std::size_t i = 0; i < 32; ++i) {
      sum += d * static_cast<float>(blocks[b].qs[i]) * v[i];
    }
  }
  return sum;
}

float Ue4m3ScaleToFloat(std::uint8_t e) noexcept {
  if (e > 0x7e) {
    return 0.0F;
  }
  const int exp = (e >> 3) & 0x0F;
  const int mant = e & 0x07;
  if (exp == 0) {
    return static_cast<float>(mant) * std::ldexp(1.0F, -10);
  }
  return static_cast<float>(8 + mant) * std::ldexp(1.0F, exp - 11);
}

void DequantizeQ8_0_ROCMFPX(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q8_0_rocmfpx*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float scale = Ue4m3ScaleToFloat(blocks[b].e);
    for (std::size_t i = 0; i < 32; ++i) {
      dst[(b * 32) + i] = scale * static_cast<float>(blocks[b].qs[i]);
    }
  }
}

void RepackQ8_0_ROCMFPXToQ8_0(const void* src, void* dst,
                              std::size_t blocks) noexcept {
  const auto* in = static_cast<const block_q8_0_rocmfpx*>(src);
  auto* out = static_cast<block_q8_0*>(dst);
  for (std::size_t b = 0; b < blocks; ++b) {
    out[b].d = FloatToFp16(Ue4m3ScaleToFloat(in[b].e));
    std::memcpy(out[b].qs, in[b].qs, 32);
  }
}

// ---------------------------------------------------------------------------
// IQ4_NL / IQ4_XS / IQ3_S (opt-q4kxl): the Unsloth UD-Q4_K_XL Qwen3.8-27B shard
// mixes these three with Q3_K/Q4_K/Q5_K/Q6_K/Q8_0, so every one of them needs a
// CPU oracle here before the HIP path can be validated against it. All three
// mirror ggml-quants.c (dequantize_row_iq4_nl / _iq4_xs / _iq3_s) element for
// element.
// ---------------------------------------------------------------------------

namespace {

// 512-entry IQ3_S grid, verbatim from ggml-common.h. Each entry packs four
// uint8 magnitudes for one group of four elements.
constexpr std::uint32_t kIq3sGrid[512] = {
    0x01010101U, 0x01010103U, 0x01010105U, 0x0101010bU, 0x0101010fU,
    0x01010301U, 0x01010303U, 0x01010305U, 0x01010309U, 0x0101030dU,
    0x01010501U, 0x01010503U, 0x0101050bU, 0x01010707U, 0x01010901U,
    0x01010905U, 0x0101090bU, 0x0101090fU, 0x01010b03U, 0x01010b07U,
    0x01010d01U, 0x01010d05U, 0x01010f03U, 0x01010f09U, 0x01010f0fU,
    0x01030101U, 0x01030103U, 0x01030105U, 0x01030109U, 0x01030301U,
    0x01030303U, 0x0103030bU, 0x01030501U, 0x01030507U, 0x0103050fU,
    0x01030703U, 0x0103070bU, 0x01030909U, 0x01030d03U, 0x01030d0bU,
    0x01030f05U, 0x01050101U, 0x01050103U, 0x0105010bU, 0x0105010fU,
    0x01050301U, 0x01050307U, 0x0105030dU, 0x01050503U, 0x0105050bU,
    0x01050701U, 0x01050709U, 0x01050905U, 0x0105090bU, 0x0105090fU,
    0x01050b03U, 0x01050b07U, 0x01050f01U, 0x01050f07U, 0x01070107U,
    0x01070303U, 0x0107030bU, 0x01070501U, 0x01070505U, 0x01070703U,
    0x01070707U, 0x0107070dU, 0x01070909U, 0x01070b01U, 0x01070b05U,
    0x01070d0fU, 0x01070f03U, 0x01070f0bU, 0x01090101U, 0x01090307U,
    0x0109030fU, 0x01090503U, 0x01090509U, 0x01090705U, 0x01090901U,
    0x01090907U, 0x01090b03U, 0x01090f01U, 0x010b0105U, 0x010b0109U,
    0x010b0501U, 0x010b0505U, 0x010b050dU, 0x010b0707U, 0x010b0903U,
    0x010b090bU, 0x010b090fU, 0x010b0d0dU, 0x010b0f07U, 0x010d010dU,
    0x010d0303U, 0x010d0307U, 0x010d0703U, 0x010d0b05U, 0x010d0f03U,
    0x010f0101U, 0x010f0105U, 0x010f0109U, 0x010f0501U, 0x010f0505U,
    0x010f050dU, 0x010f0707U, 0x010f0b01U, 0x010f0b09U, 0x03010101U,
    0x03010103U, 0x03010105U, 0x03010109U, 0x03010301U, 0x03010303U,
    0x03010307U, 0x0301030bU, 0x0301030fU, 0x03010501U, 0x03010505U,
    0x03010703U, 0x03010709U, 0x0301070dU, 0x03010b09U, 0x03010b0dU,
    0x03010d03U, 0x03010f05U, 0x03030101U, 0x03030103U, 0x03030107U,
    0x0303010dU, 0x03030301U, 0x03030309U, 0x03030503U, 0x03030701U,
    0x03030707U, 0x03030903U, 0x03030b01U, 0x03030b05U, 0x03030f01U,
    0x03030f0dU, 0x03050101U, 0x03050305U, 0x0305030bU, 0x0305030fU,
    0x03050501U, 0x03050509U, 0x03050705U, 0x03050901U, 0x03050907U,
    0x03050b0bU, 0x03050d01U, 0x03050f05U, 0x03070103U, 0x03070109U,
    0x0307010fU, 0x03070301U, 0x03070307U, 0x03070503U, 0x0307050fU,
    0x03070701U, 0x03070709U, 0x03070903U, 0x03070d05U, 0x03070f01U,
    0x03090107U, 0x0309010bU, 0x03090305U, 0x03090309U, 0x03090703U,
    0x03090707U, 0x03090905U, 0x0309090dU, 0x03090b01U, 0x03090b09U,
    0x030b0103U, 0x030b0301U, 0x030b0307U, 0x030b0503U, 0x030b0701U,
    0x030b0705U, 0x030b0b03U, 0x030d0501U, 0x030d0509U, 0x030d050fU,
    0x030d0909U, 0x030d090dU, 0x030f0103U, 0x030f0107U, 0x030f0301U,
    0x030f0305U, 0x030f0503U, 0x030f070bU, 0x030f0903U, 0x030f0d05U,
    0x030f0f01U, 0x05010101U, 0x05010103U, 0x05010107U, 0x0501010bU,
    0x0501010fU, 0x05010301U, 0x05010305U, 0x05010309U, 0x0501030dU,
    0x05010503U, 0x05010507U, 0x0501050fU, 0x05010701U, 0x05010705U,
    0x05010903U, 0x05010907U, 0x0501090bU, 0x05010b01U, 0x05010b05U,
    0x05010d0fU, 0x05010f01U, 0x05010f07U, 0x05010f0bU, 0x05030101U,
    0x05030105U, 0x05030301U, 0x05030307U, 0x0503030fU, 0x05030505U,
    0x0503050bU, 0x05030703U, 0x05030709U, 0x05030905U, 0x05030b03U,
    0x05050103U, 0x05050109U, 0x0505010fU, 0x05050503U, 0x05050507U,
    0x05050701U, 0x0505070fU, 0x05050903U, 0x05050b07U, 0x05050b0fU,
    0x05050f03U, 0x05050f09U, 0x05070101U, 0x05070105U, 0x0507010bU,
    0x05070303U, 0x05070505U, 0x05070509U, 0x05070703U, 0x05070707U,
    0x05070905U, 0x05070b01U, 0x05070d0dU, 0x05090103U, 0x0509010fU,
    0x05090501U, 0x05090507U, 0x05090705U, 0x0509070bU, 0x05090903U,
    0x05090f05U, 0x05090f0bU, 0x050b0109U, 0x050b0303U, 0x050b0505U,
    0x050b070fU, 0x050b0901U, 0x050b0b07U, 0x050b0f01U, 0x050d0101U,
    0x050d0105U, 0x050d010fU, 0x050d0503U, 0x050d0b0bU, 0x050d0d03U,
    0x050f010bU, 0x050f0303U, 0x050f050dU, 0x050f0701U, 0x050f0907U,
    0x050f0b01U, 0x07010105U, 0x07010303U, 0x07010307U, 0x0701030bU,
    0x0701030fU, 0x07010505U, 0x07010703U, 0x07010707U, 0x0701070bU,
    0x07010905U, 0x07010909U, 0x0701090fU, 0x07010b03U, 0x07010d07U,
    0x07010f03U, 0x07030103U, 0x07030107U, 0x0703010bU, 0x07030309U,
    0x07030503U, 0x07030507U, 0x07030901U, 0x07030d01U, 0x07030f05U,
    0x07030f0dU, 0x07050101U, 0x07050305U, 0x07050501U, 0x07050705U,
    0x07050709U, 0x07050b01U, 0x07070103U, 0x07070301U, 0x07070309U,
    0x07070503U, 0x07070507U, 0x0707050fU, 0x07070701U, 0x07070903U,
    0x07070907U, 0x0707090fU, 0x07070b0bU, 0x07070f07U, 0x07090107U,
    0x07090303U, 0x0709030dU, 0x07090505U, 0x07090703U, 0x07090b05U,
    0x07090d01U, 0x07090d09U, 0x070b0103U, 0x070b0301U, 0x070b0305U,
    0x070b050bU, 0x070b0705U, 0x070b0909U, 0x070b0b0dU, 0x070b0f07U,
    0x070d030dU, 0x070d0903U, 0x070f0103U, 0x070f0107U, 0x070f0501U,
    0x070f0505U, 0x070f070bU, 0x09010101U, 0x09010109U, 0x09010305U,
    0x09010501U, 0x09010509U, 0x0901050fU, 0x09010705U, 0x09010903U,
    0x09010b01U, 0x09010f01U, 0x09030105U, 0x0903010fU, 0x09030303U,
    0x09030307U, 0x09030505U, 0x09030701U, 0x0903070bU, 0x09030907U,
    0x09030b03U, 0x09030b0bU, 0x09050103U, 0x09050107U, 0x09050301U,
    0x0905030bU, 0x09050503U, 0x09050707U, 0x09050901U, 0x09050b0fU,
    0x09050d05U, 0x09050f01U, 0x09070109U, 0x09070303U, 0x09070307U,
    0x09070501U, 0x09070505U, 0x09070703U, 0x0907070bU, 0x09090101U,
    0x09090105U, 0x09090509U, 0x0909070fU, 0x09090901U, 0x09090f03U,
    0x090b010bU, 0x090b010fU, 0x090b0503U, 0x090b0d05U, 0x090d0307U,
    0x090d0709U, 0x090d0d01U, 0x090f0301U, 0x090f030bU, 0x090f0701U,
    0x090f0907U, 0x090f0b03U, 0x0b010105U, 0x0b010301U, 0x0b010309U,
    0x0b010505U, 0x0b010901U, 0x0b010909U, 0x0b01090fU, 0x0b010b05U,
    0x0b010d0dU, 0x0b010f09U, 0x0b030103U, 0x0b030107U, 0x0b03010bU,
    0x0b030305U, 0x0b030503U, 0x0b030705U, 0x0b030f05U, 0x0b050101U,
    0x0b050303U, 0x0b050507U, 0x0b050701U, 0x0b05070dU, 0x0b050b07U,
    0x0b070105U, 0x0b07010fU, 0x0b070301U, 0x0b07050fU, 0x0b070909U,
    0x0b070b03U, 0x0b070d0bU, 0x0b070f07U, 0x0b090103U, 0x0b090109U,
    0x0b090501U, 0x0b090705U, 0x0b09090dU, 0x0b0b0305U, 0x0b0b050dU,
    0x0b0b0b03U, 0x0b0b0b07U, 0x0b0d0905U, 0x0b0f0105U, 0x0b0f0109U,
    0x0b0f0505U, 0x0d010303U, 0x0d010307U, 0x0d01030bU, 0x0d010703U,
    0x0d010707U, 0x0d010d01U, 0x0d030101U, 0x0d030501U, 0x0d03050fU,
    0x0d030d09U, 0x0d050305U, 0x0d050709U, 0x0d050905U, 0x0d050b0bU,
    0x0d050d05U, 0x0d050f01U, 0x0d070101U, 0x0d070309U, 0x0d070503U,
    0x0d070901U, 0x0d09050bU, 0x0d090907U, 0x0d090d05U, 0x0d0b0101U,
    0x0d0b0107U, 0x0d0b0709U, 0x0d0b0d01U, 0x0d0d010bU, 0x0d0d0901U,
    0x0d0f0303U, 0x0d0f0307U, 0x0f010101U, 0x0f010109U, 0x0f01010fU,
    0x0f010501U, 0x0f010505U, 0x0f01070dU, 0x0f010901U, 0x0f010b09U,
    0x0f010d05U, 0x0f030105U, 0x0f030303U, 0x0f030509U, 0x0f030907U,
    0x0f03090bU, 0x0f050103U, 0x0f050109U, 0x0f050301U, 0x0f05030dU,
    0x0f050503U, 0x0f050701U, 0x0f050b03U, 0x0f070105U, 0x0f070705U,
    0x0f07070bU, 0x0f070b07U, 0x0f090103U, 0x0f09010bU, 0x0f090307U,
    0x0f090501U, 0x0f090b01U, 0x0f0b0505U, 0x0f0b0905U, 0x0f0d0105U,
    0x0f0d0703U, 0x0f0f0101U,
};

constexpr std::uint8_t kSignMaskIq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

// IQ3_XXS grid and sign tables.
constexpr std::uint32_t kIq3xxsGrid[256] = {
    0x04040404U, 0x04040414U, 0x04040424U, 0x04040c0cU, 0x04040c1cU,
    0x04040c3eU, 0x04041404U, 0x04041414U, 0x04041c0cU, 0x04042414U,
    0x04043e1cU, 0x04043e2cU, 0x040c040cU, 0x040c041cU, 0x040c0c04U,
    0x040c0c14U, 0x040c140cU, 0x040c142cU, 0x040c1c04U, 0x040c1c14U,
    0x040c240cU, 0x040c2c24U, 0x040c3e04U, 0x04140404U, 0x04140414U,
    0x04140424U, 0x04140c0cU, 0x04141404U, 0x04141414U, 0x04141c0cU,
    0x04141c1cU, 0x04141c3eU, 0x04142c0cU, 0x04142c3eU, 0x04143e2cU,
    0x041c040cU, 0x041c043eU, 0x041c0c04U, 0x041c0c14U, 0x041c142cU,
    0x041c3e04U, 0x04240c1cU, 0x04241c3eU, 0x04242424U, 0x04242c3eU,
    0x04243e1cU, 0x04243e2cU, 0x042c040cU, 0x042c043eU, 0x042c1c14U,
    0x042c2c14U, 0x04341c2cU, 0x04343424U, 0x043e0c04U, 0x043e0c24U,
    0x043e0c34U, 0x043e241cU, 0x043e340cU, 0x0c04040cU, 0x0c04041cU,
    0x0c040c04U, 0x0c040c14U, 0x0c04140cU, 0x0c04141cU, 0x0c041c04U,
    0x0c041c14U, 0x0c041c24U, 0x0c04243eU, 0x0c042c04U, 0x0c0c0404U,
    0x0c0c0414U, 0x0c0c0c0cU, 0x0c0c1404U, 0x0c0c1414U, 0x0c14040cU,
    0x0c14041cU, 0x0c140c04U, 0x0c140c14U, 0x0c14140cU, 0x0c141c04U,
    0x0c143e14U, 0x0c1c0404U, 0x0c1c0414U, 0x0c1c1404U, 0x0c1c1c0cU,
    0x0c1c2434U, 0x0c1c3434U, 0x0c24040cU, 0x0c24042cU, 0x0c242c04U,
    0x0c2c1404U, 0x0c2c1424U, 0x0c2c2434U, 0x0c2c3e0cU, 0x0c34042cU,
    0x0c3e1414U, 0x0c3e2404U, 0x14040404U, 0x14040414U, 0x14040c0cU,
    0x14040c1cU, 0x14041404U, 0x14041414U, 0x14041434U, 0x14041c0cU,
    0x14042414U, 0x140c040cU, 0x140c041cU, 0x140c042cU, 0x140c0c04U,
    0x140c0c14U, 0x140c140cU, 0x140c1c04U, 0x140c341cU, 0x140c343eU,
    0x140c3e04U, 0x14140404U, 0x14140414U, 0x14140c0cU, 0x14140c3eU,
    0x14141404U, 0x14141414U, 0x14141c3eU, 0x14142404U, 0x14142c2cU,
    0x141c040cU, 0x141c0c04U, 0x141c0c24U, 0x141c3e04U, 0x141c3e24U,
    0x14241c2cU, 0x14242c1cU, 0x142c041cU, 0x142c143eU, 0x142c240cU,
    0x142c3e24U, 0x143e040cU, 0x143e041cU, 0x143e0c34U, 0x143e242cU,
    0x1c04040cU, 0x1c040c04U, 0x1c040c14U, 0x1c04140cU, 0x1c04141cU,
    0x1c042c04U, 0x1c04342cU, 0x1c043e14U, 0x1c0c0404U, 0x1c0c0414U,
    0x1c0c1404U, 0x1c0c1c0cU, 0x1c0c2424U, 0x1c0c2434U, 0x1c14040cU,
    0x1c14041cU, 0x1c140c04U, 0x1c14142cU, 0x1c142c14U, 0x1c143e14U,
    0x1c1c0c0cU, 0x1c1c1c1cU, 0x1c241c04U, 0x1c24243eU, 0x1c243e14U,
    0x1c2c0404U, 0x1c2c0434U, 0x1c2c1414U, 0x1c2c2c2cU, 0x1c340c24U,
    0x1c341c34U, 0x1c34341cU, 0x1c3e1c1cU, 0x1c3e3404U, 0x24040424U,
    0x24040c3eU, 0x24041c2cU, 0x24041c3eU, 0x24042c1cU, 0x24042c3eU,
    0x240c3e24U, 0x24141404U, 0x24141c3eU, 0x24142404U, 0x24143404U,
    0x24143434U, 0x241c043eU, 0x241c242cU, 0x24240424U, 0x24242c0cU,
    0x24243424U, 0x242c142cU, 0x242c241cU, 0x242c3e04U, 0x243e042cU,
    0x243e0c04U, 0x243e0c14U, 0x243e1c04U, 0x2c040c14U, 0x2c04240cU,
    0x2c043e04U, 0x2c0c0404U, 0x2c0c0434U, 0x2c0c1434U, 0x2c0c2c2cU,
    0x2c140c24U, 0x2c141c14U, 0x2c143e14U, 0x2c1c0414U, 0x2c1c2c1cU,
    0x2c240c04U, 0x2c24141cU, 0x2c24143eU, 0x2c243e14U, 0x2c2c0414U,
    0x2c2c1c0cU, 0x2c342c04U, 0x2c3e1424U, 0x2c3e2414U, 0x34041424U,
    0x34042424U, 0x34042434U, 0x34043424U, 0x340c140cU, 0x340c340cU,
    0x34140c3eU, 0x34143424U, 0x341c1c04U, 0x341c1c34U, 0x34242424U,
    0x342c042cU, 0x342c2c14U, 0x34341c1cU, 0x343e041cU, 0x343e140cU,
    0x3e04041cU, 0x3e04042cU, 0x3e04043eU, 0x3e040c04U, 0x3e041c14U,
    0x3e042c14U, 0x3e0c1434U, 0x3e0c2404U, 0x3e140c14U, 0x3e14242cU,
    0x3e142c14U, 0x3e1c0404U, 0x3e1c0c2cU, 0x3e1c1c1cU, 0x3e1c3404U,
    0x3e24140cU, 0x3e24240cU, 0x3e2c0404U, 0x3e2c0414U, 0x3e2c1424U,
    0x3e341c04U,
};
constexpr std::uint8_t kSignsIq2xs[128] = {
    0,   129, 130, 3,   132, 5,   6,   135, 136, 9,   10,  139, 12,  141, 142,
    15,  144, 17,  18,  147, 20,  149, 150, 23,  24,  153, 154, 27,  156, 29,
    30,  159, 160, 33,  34,  163, 36,  165, 166, 39,  40,  169, 170, 43,  172,
    45,  46,  175, 48,  177, 178, 51,  180, 53,  54,  183, 184, 57,  58,  187,
    60,  189, 190, 63,  192, 65,  66,  195, 68,  197, 198, 71,  72,  201, 202,
    75,  204, 77,  78,  207, 80,  209, 210, 83,  212, 85,  86,  215, 216, 89,
    90,  219, 92,  221, 222, 95,  96,  225, 226, 99,  228, 101, 102, 231, 232,
    105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119,
    120, 249, 250, 123, 252, 125, 126, 255,
};

// The four grids below come from ggml's ggml-common.h (MIT), like the IQ3
// ones above: the IQ2_XXS, IQ2_XS and IQ2_S codebooks (eight uint8
// magnitudes per entry) and the IQ1 codebook (eight int8 magnitudes per
// entry).
// iq2xxs_grid: 256 entries
constexpr std::uint64_t kIq2xxsGrid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL,
    0x0808080808082b08ULL, 0x0808080808082b2bULL, 0x0808080808190819ULL,
    0x0808080808191908ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL,
    0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL,
    0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x080808082b080808ULL,
    0x080808082b08082bULL, 0x080808082b082b2bULL, 0x080808082b2b082bULL,
    0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL,
    0x080808192b192b08ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL,
    0x0808082b082b082bULL, 0x0808082b2b08082bULL, 0x0808190808080819ULL,
    0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL,
    0x0808190819082b08ULL, 0x08081908192b0808ULL, 0x080819082b080819ULL,
    0x080819082b081908ULL, 0x080819082b190808ULL, 0x080819082b2b1908ULL,
    0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL,
    0x080819192b080808ULL, 0x080819192b190819ULL, 0x0808192b08082b19ULL,
    0x0808192b08190808ULL, 0x0808192b19080808ULL, 0x0808192b2b081908ULL,
    0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL,
    0x08082b0819080819ULL, 0x08082b0819081908ULL, 0x08082b0819190808ULL,
    0x08082b081919082bULL, 0x08082b082b082b08ULL, 0x08082b1908081908ULL,
    0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL,
    0x08190808082b0819ULL, 0x0819080819080808ULL, 0x08190808192b0808ULL,
    0x081908082b081908ULL, 0x081908082b190808ULL, 0x081908082b191919ULL,
    0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL,
    0x0819082b082b1908ULL, 0x0819082b19081919ULL, 0x0819190808080808ULL,
    0x0819190808082b08ULL, 0x08191908082b0808ULL, 0x08191908082b1919ULL,
    0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL,
    0x08192b0808080819ULL, 0x08192b0808081908ULL, 0x08192b0808190808ULL,
    0x08192b0819080808ULL, 0x08192b082b080819ULL, 0x08192b1908080808ULL,
    0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL,
    0x082b080819081908ULL, 0x082b0808192b0819ULL, 0x082b08082b080808ULL,
    0x082b08082b08082bULL, 0x082b0819082b2b19ULL, 0x082b081919082b08ULL,
    0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL,
    0x082b19081919192bULL, 0x082b191908080808ULL, 0x082b191919080819ULL,
    0x082b1919192b1908ULL, 0x082b192b2b190808ULL, 0x082b2b0808082b08ULL,
    0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL,
    0x1908080808192b08ULL, 0x19080808082b0819ULL, 0x19080808082b1908ULL,
    0x1908080819080808ULL, 0x1908080819082b08ULL, 0x190808081919192bULL,
    0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL,
    0x19080819192b0819ULL, 0x190808192b080808ULL, 0x190808192b081919ULL,
    0x1908082b08080819ULL, 0x1908082b08190808ULL, 0x1908082b19082b08ULL,
    0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL,
    0x190819082b192b19ULL, 0x190819190819082bULL, 0x19081919082b1908ULL,
    0x1908192b08080808ULL, 0x19082b0808080819ULL, 0x19082b0808081908ULL,
    0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL,
    0x19082b192b08082bULL, 0x19082b2b19081919ULL, 0x19082b2b2b190808ULL,
    0x1919080808080808ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL,
    0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL,
    0x191908192b2b1908ULL, 0x1919082b2b190819ULL, 0x191919082b190808ULL,
    0x191919082b19082bULL, 0x1919191908082b2bULL, 0x1919192b08080819ULL,
    0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL,
    0x19192b2b08082b08ULL, 0x192b080808081908ULL, 0x192b080808190808ULL,
    0x192b080819080808ULL, 0x192b0808192b2b08ULL, 0x192b081908080808ULL,
    0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL,
    0x192b19190819082bULL, 0x192b19192b081908ULL, 0x192b2b081908082bULL,
    0x2b08080808080808ULL, 0x2b0808080808082bULL, 0x2b08080808082b2bULL,
    0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL,
    0x2b08190808080819ULL, 0x2b08190808081908ULL, 0x2b08190808190808ULL,
    0x2b08190808191919ULL, 0x2b08190819080808ULL, 0x2b081908192b0808ULL,
    0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL,
    0x2b082b080808082bULL, 0x2b082b1908081908ULL, 0x2b082b2b08190819ULL,
    0x2b19080808081908ULL, 0x2b19080808190808ULL, 0x2b190808082b1908ULL,
    0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL,
    0x2b191908082b082bULL, 0x2b19190819081908ULL, 0x2b19191919190819ULL,
    0x2b192b082b080819ULL, 0x2b192b19082b0808ULL, 0x2b2b08080808082bULL,
    0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL,
    0x2b2b2b1908081908ULL,
};

// iq2xs_grid: 512 entries
constexpr std::uint64_t kIq2xsGrid[512] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL,
    0x0808080808082b08ULL, 0x0808080808082b2bULL, 0x0808080808190819ULL,
    0x0808080808191908ULL, 0x080808080819192bULL, 0x0808080808192b19ULL,
    0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL,
    0x080808081908192bULL, 0x0808080819082b19ULL, 0x0808080819190808ULL,
    0x080808081919082bULL, 0x0808080819191919ULL, 0x0808080819192b08ULL,
    0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x080808082b080808ULL,
    0x080808082b08082bULL, 0x080808082b081919ULL, 0x080808082b082b08ULL,
    0x080808082b190819ULL, 0x080808082b191908ULL, 0x080808082b192b19ULL,
    0x080808082b2b0808ULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL,
    0x080808190819082bULL, 0x0808081908191919ULL, 0x0808081908192b08ULL,
    0x0808081908192b2bULL, 0x08080819082b0819ULL, 0x08080819082b1908ULL,
    0x0808081919080808ULL, 0x080808191908082bULL, 0x0808081919081919ULL,
    0x0808081919082b08ULL, 0x0808081919190819ULL, 0x0808081919191908ULL,
    0x08080819192b0808ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL,
    0x080808192b081908ULL, 0x080808192b190808ULL, 0x0808082b08080808ULL,
    0x0808082b0808082bULL, 0x0808082b08081919ULL, 0x0808082b08082b08ULL,
    0x0808082b08190819ULL, 0x0808082b08191908ULL, 0x0808082b082b0808ULL,
    0x0808082b19080819ULL, 0x0808082b19081908ULL, 0x0808082b19190808ULL,
    0x0808082b19191919ULL, 0x0808082b2b080808ULL, 0x0808082b2b082b2bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192bULL,
    0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL,
    0x0808190808191919ULL, 0x0808190808192b08ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL,
    0x0808190819081919ULL, 0x0808190819082b08ULL, 0x0808190819190819ULL,
    0x0808190819191908ULL, 0x080819081919192bULL, 0x08081908192b0808ULL,
    0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908081919ULL,
    0x0808191908082b08ULL, 0x0808191908190819ULL, 0x0808191908191908ULL,
    0x08081919082b0808ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x0808191919190808ULL, 0x08081919192b0819ULL, 0x080819192b080808ULL,
    0x0808192b08080819ULL, 0x0808192b08081908ULL, 0x0808192b08190808ULL,
    0x0808192b082b192bULL, 0x0808192b19080808ULL, 0x0808192b1908082bULL,
    0x0808192b2b081908ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808082b2bULL,
    0x08082b0808190819ULL, 0x08082b0808191908ULL, 0x08082b08082b0808ULL,
    0x08082b08082b1919ULL, 0x08082b0819080819ULL, 0x08082b0819081908ULL,
    0x08082b0819190808ULL, 0x08082b0819192b08ULL, 0x08082b082b080808ULL,
    0x08082b082b2b0808ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL,
    0x08082b1908081908ULL, 0x08082b1908190808ULL, 0x08082b1919080808ULL,
    0x08082b192b080819ULL, 0x08082b192b082b19ULL, 0x08082b2b08080808ULL,
    0x08082b2b082b0808ULL, 0x08082b2b082b2b08ULL, 0x08082b2b2b19192bULL,
    0x08082b2b2b2b0808ULL, 0x0819080808080819ULL, 0x0819080808081908ULL,
    0x081908080808192bULL, 0x0819080808082b19ULL, 0x0819080808190808ULL,
    0x081908080819082bULL, 0x0819080808191919ULL, 0x0819080808192b08ULL,
    0x08190808082b0819ULL, 0x08190808082b1908ULL, 0x0819080819080808ULL,
    0x081908081908082bULL, 0x0819080819081919ULL, 0x0819080819082b08ULL,
    0x0819080819190819ULL, 0x0819080819191908ULL, 0x08190808192b0808ULL,
    0x08190808192b2b2bULL, 0x081908082b080819ULL, 0x081908082b081908ULL,
    0x081908082b190808ULL, 0x0819081908080808ULL, 0x081908190808082bULL,
    0x0819081908081919ULL, 0x0819081908082b08ULL, 0x0819081908190819ULL,
    0x0819081908191908ULL, 0x08190819082b0808ULL, 0x0819081919080819ULL,
    0x0819081919081908ULL, 0x0819081919190808ULL, 0x081908192b080808ULL,
    0x081908192b191908ULL, 0x081908192b19192bULL, 0x0819082b08080819ULL,
    0x0819082b08081908ULL, 0x0819082b0808192bULL, 0x0819082b08190808ULL,
    0x0819082b19080808ULL, 0x0819082b192b0808ULL, 0x0819190808080808ULL,
    0x081919080808082bULL, 0x0819190808081919ULL, 0x0819190808082b08ULL,
    0x0819190808190819ULL, 0x0819190808191908ULL, 0x08191908082b0808ULL,
    0x0819190819080819ULL, 0x0819190819081908ULL, 0x0819190819082b19ULL,
    0x0819190819190808ULL, 0x08191908192b1908ULL, 0x081919082b080808ULL,
    0x0819191908080819ULL, 0x0819191908081908ULL, 0x0819191908190808ULL,
    0x0819191919080808ULL, 0x0819192b08080808ULL, 0x0819192b08191908ULL,
    0x0819192b19082b19ULL, 0x08192b0808080819ULL, 0x08192b0808081908ULL,
    0x08192b0808190808ULL, 0x08192b080819082bULL, 0x08192b0819080808ULL,
    0x08192b0819191908ULL, 0x08192b082b08192bULL, 0x08192b1908080808ULL,
    0x08192b1908081919ULL, 0x08192b19192b192bULL, 0x08192b2b19190819ULL,
    0x08192b2b2b2b2b19ULL, 0x082b080808080808ULL, 0x082b08080808082bULL,
    0x082b080808081919ULL, 0x082b080808082b08ULL, 0x082b080808082b2bULL,
    0x082b080808190819ULL, 0x082b080808191908ULL, 0x082b0808082b0808ULL,
    0x082b080819080819ULL, 0x082b080819081908ULL, 0x082b080819190808ULL,
    0x082b08082b080808ULL, 0x082b08082b2b0808ULL, 0x082b081908080819ULL,
    0x082b081908081908ULL, 0x082b081908190808ULL, 0x082b081919080808ULL,
    0x082b081919082b08ULL, 0x082b0819192b1919ULL, 0x082b082b08080808ULL,
    0x082b082b082b082bULL, 0x082b082b2b080808ULL, 0x082b082b2b2b2b08ULL,
    0x082b190808080819ULL, 0x082b190808081908ULL, 0x082b190808190808ULL,
    0x082b1908082b2b19ULL, 0x082b190819080808ULL, 0x082b191908080808ULL,
    0x082b191919080819ULL, 0x082b19191919082bULL, 0x082b19192b192b19ULL,
    0x082b192b08080819ULL, 0x082b192b08192b2bULL, 0x082b192b2b2b192bULL,
    0x082b2b0808080808ULL, 0x082b2b0808082b08ULL, 0x082b2b0808082b2bULL,
    0x082b2b08082b0808ULL, 0x082b2b0819191919ULL, 0x082b2b082b082b08ULL,
    0x082b2b082b2b082bULL, 0x082b2b19192b2b08ULL, 0x082b2b192b190808ULL,
    0x082b2b2b08082b08ULL, 0x082b2b2b082b0808ULL, 0x082b2b2b2b08082bULL,
    0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL,
    0x1908080808081908ULL, 0x190808080808192bULL, 0x1908080808082b19ULL,
    0x1908080808190808ULL, 0x190808080819082bULL, 0x1908080808191919ULL,
    0x1908080808192b08ULL, 0x19080808082b0819ULL, 0x19080808082b1908ULL,
    0x1908080819080808ULL, 0x190808081908082bULL, 0x1908080819081919ULL,
    0x1908080819082b08ULL, 0x1908080819082b2bULL, 0x1908080819190819ULL,
    0x1908080819191908ULL, 0x19080808192b0808ULL, 0x19080808192b1919ULL,
    0x190808082b080819ULL, 0x190808082b081908ULL, 0x190808082b190808ULL,
    0x1908081908080808ULL, 0x190808190808082bULL, 0x1908081908081919ULL,
    0x1908081908082b08ULL, 0x1908081908190819ULL, 0x1908081908191908ULL,
    0x19080819082b0808ULL, 0x1908081919080819ULL, 0x1908081919081908ULL,
    0x1908081919190808ULL, 0x190808192b080808ULL, 0x190808192b081919ULL,
    0x190808192b2b082bULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL,
    0x1908082b08190808ULL, 0x1908082b0819082bULL, 0x1908082b082b2b19ULL,
    0x1908082b19080808ULL, 0x1908190808080808ULL, 0x190819080808082bULL,
    0x1908190808081919ULL, 0x1908190808082b08ULL, 0x1908190808190819ULL,
    0x1908190808191908ULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL,
    0x1908190819080819ULL, 0x1908190819081908ULL, 0x1908190819190808ULL,
    0x190819082b080808ULL, 0x190819082b191908ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x1908191908190808ULL, 0x19081919082b1908ULL,
    0x1908191919080808ULL, 0x190819192b192b2bULL, 0x1908192b08080808ULL,
    0x1908192b08082b2bULL, 0x1908192b19081908ULL, 0x1908192b19190808ULL,
    0x19082b0808080819ULL, 0x19082b0808081908ULL, 0x19082b0808190808ULL,
    0x19082b0819080808ULL, 0x19082b0819081919ULL, 0x19082b0819191908ULL,
    0x19082b08192b082bULL, 0x19082b1908080808ULL, 0x19082b1908190819ULL,
    0x19082b1919081908ULL, 0x19082b1919190808ULL, 0x19082b19192b2b19ULL,
    0x19082b2b08081908ULL, 0x1919080808080808ULL, 0x191908080808082bULL,
    0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL,
    0x1919080808191908ULL, 0x19190808082b0808ULL, 0x19190808082b2b08ULL,
    0x1919080819080819ULL, 0x1919080819081908ULL, 0x1919080819190808ULL,
    0x191908082b080808ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x1919081908190808ULL, 0x1919081908191919ULL, 0x1919081919080808ULL,
    0x191908191908082bULL, 0x1919082b08080808ULL, 0x1919082b19081908ULL,
    0x1919082b2b2b2b2bULL, 0x1919190808080819ULL, 0x1919190808081908ULL,
    0x1919190808190808ULL, 0x19191908082b0819ULL, 0x1919190819080808ULL,
    0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b2b0819ULL,
    0x1919191908080808ULL, 0x1919191908082b08ULL, 0x191919192b080808ULL,
    0x191919192b082b08ULL, 0x1919192b082b0819ULL, 0x1919192b192b2b08ULL,
    0x1919192b2b2b0819ULL, 0x19192b0808080808ULL, 0x19192b0808191908ULL,
    0x19192b0819080819ULL, 0x19192b0819190808ULL, 0x19192b082b192b19ULL,
    0x19192b1908192b2bULL, 0x19192b1919080808ULL, 0x19192b191908082bULL,
    0x19192b2b2b081919ULL, 0x192b080808080819ULL, 0x192b080808081908ULL,
    0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b080819191908ULL,
    0x192b0808192b082bULL, 0x192b08082b08192bULL, 0x192b08082b2b2b19ULL,
    0x192b081908080808ULL, 0x192b082b082b1908ULL, 0x192b082b19082b2bULL,
    0x192b082b2b19082bULL, 0x192b190808080808ULL, 0x192b19080819192bULL,
    0x192b191908190808ULL, 0x192b191919080808ULL, 0x192b191919081919ULL,
    0x192b19192b2b1908ULL, 0x192b2b0808080819ULL, 0x192b2b08192b2b2bULL,
    0x192b2b19082b1919ULL, 0x192b2b2b0808192bULL, 0x192b2b2b19191908ULL,
    0x192b2b2b192b082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808081919ULL, 0x2b08080808082b08ULL, 0x2b08080808190819ULL,
    0x2b08080808191908ULL, 0x2b080808082b0808ULL, 0x2b080808082b2b2bULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL,
    0x2b0808082b080808ULL, 0x2b0808082b08082bULL, 0x2b0808082b2b2b08ULL,
    0x2b0808082b2b2b2bULL, 0x2b08081908080819ULL, 0x2b08081908081908ULL,
    0x2b0808190808192bULL, 0x2b08081908190808ULL, 0x2b08081919080808ULL,
    0x2b08081919190819ULL, 0x2b08081919192b19ULL, 0x2b08082b08080808ULL,
    0x2b08082b082b0808ULL, 0x2b08082b2b080808ULL, 0x2b08082b2b08082bULL,
    0x2b08082b2b2b0808ULL, 0x2b08082b2b2b2b08ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190819080808ULL, 0x2b081908192b0808ULL,
    0x2b0819082b082b19ULL, 0x2b08191908080808ULL, 0x2b08191919081908ULL,
    0x2b0819192b2b1919ULL, 0x2b08192b08192b08ULL, 0x2b08192b192b2b2bULL,
    0x2b082b0808080808ULL, 0x2b082b0808082b08ULL, 0x2b082b08082b1919ULL,
    0x2b082b0819192b2bULL, 0x2b082b082b080808ULL, 0x2b082b082b08082bULL,
    0x2b082b082b2b2b08ULL, 0x2b082b190808192bULL, 0x2b082b2b082b082bULL,
    0x2b082b2b2b080808ULL, 0x2b082b2b2b082b08ULL, 0x2b082b2b2b19192bULL,
    0x2b082b2b2b2b2b08ULL, 0x2b19080808080819ULL, 0x2b19080808081908ULL,
    0x2b19080808190808ULL, 0x2b19080819080808ULL, 0x2b1908081919192bULL,
    0x2b1908082b081908ULL, 0x2b19081908080808ULL, 0x2b190819082b082bULL,
    0x2b190819192b1908ULL, 0x2b19082b1919192bULL, 0x2b19082b2b082b19ULL,
    0x2b19190808080808ULL, 0x2b19190808081919ULL, 0x2b19190819081908ULL,
    0x2b19190819190808ULL, 0x2b19190819192b08ULL, 0x2b191919082b2b19ULL,
    0x2b1919192b190808ULL, 0x2b1919192b19082bULL, 0x2b19192b19080819ULL,
    0x2b192b0819190819ULL, 0x2b192b082b2b192bULL, 0x2b192b1919082b19ULL,
    0x2b192b2b08191919ULL, 0x2b192b2b192b0808ULL, 0x2b2b080808080808ULL,
    0x2b2b08080808082bULL, 0x2b2b080808082b08ULL, 0x2b2b080808082b2bULL,
    0x2b2b0808082b0808ULL, 0x2b2b0808082b2b2bULL, 0x2b2b08082b2b0808ULL,
    0x2b2b081919190819ULL, 0x2b2b081919192b19ULL, 0x2b2b08192b2b192bULL,
    0x2b2b082b08080808ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b08ULL,
    0x2b2b082b082b2b2bULL, 0x2b2b082b2b080808ULL, 0x2b2b082b2b2b0808ULL,
    0x2b2b190819080808ULL, 0x2b2b19082b191919ULL, 0x2b2b192b192b1919ULL,
    0x2b2b192b2b192b08ULL, 0x2b2b2b0808082b2bULL, 0x2b2b2b08082b0808ULL,
    0x2b2b2b08082b082bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b0808ULL,
    0x2b2b2b082b2b2b08ULL, 0x2b2b2b1908081908ULL, 0x2b2b2b192b081908ULL,
    0x2b2b2b192b08192bULL, 0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b082b2b2bULL,
    0x2b2b2b2b2b190819ULL, 0x2b2b2b2b2b2b2b2bULL,
};

// iq2s_grid: 1024 entries
constexpr std::uint64_t kIq2sGrid[1024] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL,
    0x0808080808082b08ULL, 0x0808080808082b2bULL, 0x0808080808190819ULL,
    0x0808080808191908ULL, 0x080808080819192bULL, 0x0808080808192b19ULL,
    0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL,
    0x080808081908192bULL, 0x0808080819082b19ULL, 0x0808080819190808ULL,
    0x080808081919082bULL, 0x0808080819191919ULL, 0x0808080819192b08ULL,
    0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x08080808192b192bULL,
    0x08080808192b2b19ULL, 0x080808082b080808ULL, 0x080808082b08082bULL,
    0x080808082b081919ULL, 0x080808082b082b08ULL, 0x080808082b190819ULL,
    0x080808082b191908ULL, 0x080808082b2b0808ULL, 0x080808082b2b1919ULL,
    0x080808082b2b2b2bULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL,
    0x080808190819082bULL, 0x0808081908191919ULL, 0x0808081908192b08ULL,
    0x08080819082b0819ULL, 0x08080819082b1908ULL, 0x0808081919080808ULL,
    0x080808191908082bULL, 0x0808081919081919ULL, 0x0808081919082b08ULL,
    0x0808081919190819ULL, 0x0808081919191908ULL, 0x080808191919192bULL,
    0x0808081919192b19ULL, 0x08080819192b0808ULL, 0x08080819192b1919ULL,
    0x08080819192b2b08ULL, 0x080808192b080819ULL, 0x080808192b081908ULL,
    0x080808192b190808ULL, 0x080808192b19082bULL, 0x080808192b191919ULL,
    0x080808192b2b0819ULL, 0x080808192b2b1908ULL, 0x0808082b08080808ULL,
    0x0808082b0808082bULL, 0x0808082b08081919ULL, 0x0808082b08082b08ULL,
    0x0808082b08190819ULL, 0x0808082b08191908ULL, 0x0808082b082b0808ULL,
    0x0808082b082b2b2bULL, 0x0808082b19080819ULL, 0x0808082b19081908ULL,
    0x0808082b1908192bULL, 0x0808082b19082b19ULL, 0x0808082b19190808ULL,
    0x0808082b19191919ULL, 0x0808082b2b080808ULL, 0x0808082b2b081919ULL,
    0x0808082b2b082b2bULL, 0x0808082b2b191908ULL, 0x0808082b2b2b082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192bULL,
    0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL,
    0x0808190808191919ULL, 0x0808190808192b08ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x08081908082b192bULL, 0x08081908082b2b19ULL,
    0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL,
    0x0808190819082b08ULL, 0x0808190819082b2bULL, 0x0808190819190819ULL,
    0x0808190819191908ULL, 0x080819081919192bULL, 0x0808190819192b19ULL,
    0x08081908192b0808ULL, 0x08081908192b082bULL, 0x08081908192b1919ULL,
    0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b08192bULL,
    0x080819082b082b19ULL, 0x080819082b190808ULL, 0x080819082b191919ULL,
    0x080819082b192b08ULL, 0x080819082b2b0819ULL, 0x080819082b2b1908ULL,
    0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908081919ULL,
    0x0808191908082b08ULL, 0x0808191908082b2bULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x080819190819192bULL, 0x0808191908192b19ULL,
    0x08081919082b0808ULL, 0x08081919082b1919ULL, 0x08081919082b2b08ULL,
    0x0808191919080819ULL, 0x0808191919081908ULL, 0x080819191908192bULL,
    0x0808191919082b19ULL, 0x0808191919190808ULL, 0x080819191919082bULL,
    0x0808191919191919ULL, 0x0808191919192b08ULL, 0x08081919192b0819ULL,
    0x08081919192b1908ULL, 0x080819192b080808ULL, 0x080819192b08082bULL,
    0x080819192b081919ULL, 0x080819192b082b08ULL, 0x080819192b190819ULL,
    0x080819192b191908ULL, 0x080819192b2b0808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b0808192bULL, 0x0808192b08082b19ULL,
    0x0808192b08190808ULL, 0x0808192b08191919ULL, 0x0808192b19080808ULL,
    0x0808192b19081919ULL, 0x0808192b19082b08ULL, 0x0808192b19190819ULL,
    0x0808192b19191908ULL, 0x0808192b192b0808ULL, 0x0808192b2b080819ULL,
    0x0808192b2b081908ULL, 0x0808192b2b190808ULL, 0x08082b0808080808ULL,
    0x08082b080808082bULL, 0x08082b0808081919ULL, 0x08082b0808082b08ULL,
    0x08082b0808190819ULL, 0x08082b0808191908ULL, 0x08082b080819192bULL,
    0x08082b0808192b19ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL,
    0x08082b08082b2b2bULL, 0x08082b0819080819ULL, 0x08082b0819081908ULL,
    0x08082b081908192bULL, 0x08082b0819082b19ULL, 0x08082b0819190808ULL,
    0x08082b081919082bULL, 0x08082b0819191919ULL, 0x08082b0819192b08ULL,
    0x08082b08192b0819ULL, 0x08082b08192b1908ULL, 0x08082b082b080808ULL,
    0x08082b082b081919ULL, 0x08082b082b191908ULL, 0x08082b082b2b2b2bULL,
    0x08082b1908080819ULL, 0x08082b1908081908ULL, 0x08082b1908190808ULL,
    0x08082b190819082bULL, 0x08082b1908191919ULL, 0x08082b1908192b08ULL,
    0x08082b19082b0819ULL, 0x08082b1919080808ULL, 0x08082b1919081919ULL,
    0x08082b1919082b08ULL, 0x08082b1919190819ULL, 0x08082b1919191908ULL,
    0x08082b19192b0808ULL, 0x08082b192b080819ULL, 0x08082b192b190808ULL,
    0x08082b2b08080808ULL, 0x08082b2b08190819ULL, 0x08082b2b08191908ULL,
    0x08082b2b082b082bULL, 0x08082b2b082b2b08ULL, 0x08082b2b082b2b2bULL,
    0x08082b2b19190808ULL, 0x08082b2b2b192b19ULL, 0x0819080808080819ULL,
    0x0819080808081908ULL, 0x081908080808192bULL, 0x0819080808082b19ULL,
    0x0819080808190808ULL, 0x081908080819082bULL, 0x0819080808191919ULL,
    0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL,
    0x08190808082b192bULL, 0x0819080819080808ULL, 0x081908081908082bULL,
    0x0819080819081919ULL, 0x0819080819082b08ULL, 0x0819080819190819ULL,
    0x0819080819191908ULL, 0x081908081919192bULL, 0x0819080819192b19ULL,
    0x08190808192b0808ULL, 0x08190808192b082bULL, 0x08190808192b1919ULL,
    0x08190808192b2b08ULL, 0x081908082b080819ULL, 0x081908082b081908ULL,
    0x081908082b08192bULL, 0x081908082b190808ULL, 0x081908082b191919ULL,
    0x081908082b192b08ULL, 0x081908082b2b0819ULL, 0x081908082b2b1908ULL,
    0x0819081908080808ULL, 0x081908190808082bULL, 0x0819081908081919ULL,
    0x0819081908082b08ULL, 0x0819081908082b2bULL, 0x0819081908190819ULL,
    0x0819081908191908ULL, 0x081908190819192bULL, 0x0819081908192b19ULL,
    0x08190819082b0808ULL, 0x08190819082b082bULL, 0x08190819082b1919ULL,
    0x08190819082b2b08ULL, 0x0819081919080819ULL, 0x0819081919081908ULL,
    0x081908191908192bULL, 0x0819081919082b19ULL, 0x0819081919190808ULL,
    0x081908191919082bULL, 0x0819081919191919ULL, 0x0819081919192b08ULL,
    0x08190819192b0819ULL, 0x08190819192b1908ULL, 0x081908192b080808ULL,
    0x081908192b08082bULL, 0x081908192b081919ULL, 0x081908192b082b08ULL,
    0x081908192b190819ULL, 0x081908192b191908ULL, 0x0819082b08080819ULL,
    0x0819082b08081908ULL, 0x0819082b08082b19ULL, 0x0819082b08190808ULL,
    0x0819082b08191919ULL, 0x0819082b082b0819ULL, 0x0819082b082b1908ULL,
    0x0819082b19080808ULL, 0x0819082b19081919ULL, 0x0819082b19190819ULL,
    0x0819082b19191908ULL, 0x0819082b2b080819ULL, 0x0819082b2b081908ULL,
    0x0819082b2b190808ULL, 0x0819190808080808ULL, 0x081919080808082bULL,
    0x0819190808081919ULL, 0x0819190808082b08ULL, 0x0819190808190819ULL,
    0x0819190808191908ULL, 0x081919080819192bULL, 0x0819190808192b19ULL,
    0x08191908082b0808ULL, 0x08191908082b1919ULL, 0x08191908082b2b08ULL,
    0x0819190819080819ULL, 0x0819190819081908ULL, 0x081919081908192bULL,
    0x0819190819082b19ULL, 0x0819190819190808ULL, 0x081919081919082bULL,
    0x0819190819191919ULL, 0x0819190819192b08ULL, 0x08191908192b0819ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x081919082b08082bULL,
    0x081919082b081919ULL, 0x081919082b082b08ULL, 0x081919082b190819ULL,
    0x081919082b191908ULL, 0x081919082b2b0808ULL, 0x0819191908080819ULL,
    0x0819191908081908ULL, 0x081919190808192bULL, 0x0819191908082b19ULL,
    0x0819191908190808ULL, 0x081919190819082bULL, 0x0819191908191919ULL,
    0x0819191908192b08ULL, 0x08191919082b0819ULL, 0x08191919082b1908ULL,
    0x0819191919080808ULL, 0x081919191908082bULL, 0x0819191919081919ULL,
    0x0819191919082b08ULL, 0x0819191919190819ULL, 0x0819191919191908ULL,
    0x08191919192b0808ULL, 0x081919192b080819ULL, 0x081919192b081908ULL,
    0x081919192b190808ULL, 0x0819192b08080808ULL, 0x0819192b08081919ULL,
    0x0819192b08082b08ULL, 0x0819192b08190819ULL, 0x0819192b08191908ULL,
    0x0819192b082b0808ULL, 0x0819192b19080819ULL, 0x0819192b19081908ULL,
    0x0819192b19190808ULL, 0x0819192b2b080808ULL, 0x0819192b2b2b2b2bULL,
    0x08192b0808080819ULL, 0x08192b0808081908ULL, 0x08192b080808192bULL,
    0x08192b0808082b19ULL, 0x08192b0808190808ULL, 0x08192b0808191919ULL,
    0x08192b0808192b08ULL, 0x08192b08082b0819ULL, 0x08192b0819080808ULL,
    0x08192b081908082bULL, 0x08192b0819081919ULL, 0x08192b0819082b08ULL,
    0x08192b0819190819ULL, 0x08192b0819191908ULL, 0x08192b08192b0808ULL,
    0x08192b082b080819ULL, 0x08192b082b081908ULL, 0x08192b1908080808ULL,
    0x08192b190808082bULL, 0x08192b1908081919ULL, 0x08192b1908082b08ULL,
    0x08192b1908190819ULL, 0x08192b1908191908ULL, 0x08192b19082b0808ULL,
    0x08192b1919080819ULL, 0x08192b1919081908ULL, 0x08192b1919190808ULL,
    0x08192b19192b2b19ULL, 0x08192b192b2b082bULL, 0x08192b2b08081908ULL,
    0x08192b2b08190808ULL, 0x08192b2b19080808ULL, 0x08192b2b1919192bULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL,
    0x082b080808082b08ULL, 0x082b080808190819ULL, 0x082b080808191908ULL,
    0x082b08080819192bULL, 0x082b080808192b19ULL, 0x082b0808082b0808ULL,
    0x082b0808082b1919ULL, 0x082b0808082b2b2bULL, 0x082b080819080819ULL,
    0x082b080819081908ULL, 0x082b080819190808ULL, 0x082b08081919082bULL,
    0x082b080819191919ULL, 0x082b0808192b1908ULL, 0x082b08082b080808ULL,
    0x082b08082b082b2bULL, 0x082b08082b191908ULL, 0x082b08082b2b2b2bULL,
    0x082b081908080819ULL, 0x082b081908081908ULL, 0x082b081908190808ULL,
    0x082b08190819082bULL, 0x082b081908191919ULL, 0x082b0819082b0819ULL,
    0x082b081919080808ULL, 0x082b08191908082bULL, 0x082b081919081919ULL,
    0x082b081919190819ULL, 0x082b081919191908ULL, 0x082b0819192b0808ULL,
    0x082b08192b080819ULL, 0x082b08192b081908ULL, 0x082b08192b190808ULL,
    0x082b082b08080808ULL, 0x082b082b08082b2bULL, 0x082b082b082b082bULL,
    0x082b082b082b2b08ULL, 0x082b082b082b2b2bULL, 0x082b082b19081908ULL,
    0x082b082b19190808ULL, 0x082b082b2b082b08ULL, 0x082b082b2b082b2bULL,
    0x082b082b2b2b2b08ULL, 0x082b190808080819ULL, 0x082b190808081908ULL,
    0x082b19080808192bULL, 0x082b190808082b19ULL, 0x082b190808190808ULL,
    0x082b190808191919ULL, 0x082b190808192b08ULL, 0x082b1908082b0819ULL,
    0x082b1908082b1908ULL, 0x082b190819080808ULL, 0x082b19081908082bULL,
    0x082b190819081919ULL, 0x082b190819082b08ULL, 0x082b190819190819ULL,
    0x082b190819191908ULL, 0x082b1908192b0808ULL, 0x082b19082b080819ULL,
    0x082b19082b081908ULL, 0x082b19082b190808ULL, 0x082b191908080808ULL,
    0x082b191908081919ULL, 0x082b191908082b08ULL, 0x082b191908190819ULL,
    0x082b191908191908ULL, 0x082b1919082b0808ULL, 0x082b191919080819ULL,
    0x082b191919081908ULL, 0x082b191919190808ULL, 0x082b1919192b192bULL,
    0x082b19192b080808ULL, 0x082b192b08080819ULL, 0x082b192b08081908ULL,
    0x082b192b08190808ULL, 0x082b192b19080808ULL, 0x082b192b19192b19ULL,
    0x082b2b0808080808ULL, 0x082b2b0808081919ULL, 0x082b2b0808190819ULL,
    0x082b2b0808191908ULL, 0x082b2b0819080819ULL, 0x082b2b0819081908ULL,
    0x082b2b0819190808ULL, 0x082b2b082b082b2bULL, 0x082b2b082b2b2b2bULL,
    0x082b2b1908080819ULL, 0x082b2b1908081908ULL, 0x082b2b1908190808ULL,
    0x082b2b192b191919ULL, 0x082b2b2b08082b2bULL, 0x082b2b2b082b082bULL,
    0x082b2b2b192b1908ULL, 0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x190808080808192bULL,
    0x1908080808082b19ULL, 0x1908080808190808ULL, 0x190808080819082bULL,
    0x1908080808191919ULL, 0x1908080808192b08ULL, 0x1908080808192b2bULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x19080808082b192bULL,
    0x1908080819080808ULL, 0x190808081908082bULL, 0x1908080819081919ULL,
    0x1908080819082b08ULL, 0x1908080819082b2bULL, 0x1908080819190819ULL,
    0x1908080819191908ULL, 0x190808081919192bULL, 0x1908080819192b19ULL,
    0x19080808192b0808ULL, 0x19080808192b082bULL, 0x19080808192b1919ULL,
    0x190808082b080819ULL, 0x190808082b081908ULL, 0x190808082b190808ULL,
    0x190808082b191919ULL, 0x190808082b192b08ULL, 0x190808082b2b0819ULL,
    0x190808082b2b1908ULL, 0x1908081908080808ULL, 0x190808190808082bULL,
    0x1908081908081919ULL, 0x1908081908082b08ULL, 0x1908081908190819ULL,
    0x1908081908191908ULL, 0x190808190819192bULL, 0x1908081908192b19ULL,
    0x19080819082b0808ULL, 0x19080819082b082bULL, 0x19080819082b1919ULL,
    0x1908081919080819ULL, 0x1908081919081908ULL, 0x190808191908192bULL,
    0x1908081919082b19ULL, 0x1908081919190808ULL, 0x190808191919082bULL,
    0x1908081919191919ULL, 0x1908081919192b08ULL, 0x19080819192b0819ULL,
    0x19080819192b1908ULL, 0x190808192b080808ULL, 0x190808192b08082bULL,
    0x190808192b081919ULL, 0x190808192b082b08ULL, 0x190808192b190819ULL,
    0x190808192b191908ULL, 0x190808192b2b0808ULL, 0x1908082b08080819ULL,
    0x1908082b08081908ULL, 0x1908082b08190808ULL, 0x1908082b0819082bULL,
    0x1908082b08191919ULL, 0x1908082b08192b08ULL, 0x1908082b082b1908ULL,
    0x1908082b19080808ULL, 0x1908082b19081919ULL, 0x1908082b19082b08ULL,
    0x1908082b19190819ULL, 0x1908082b19191908ULL, 0x1908082b192b0808ULL,
    0x1908082b2b080819ULL, 0x1908082b2b081908ULL, 0x1908190808080808ULL,
    0x190819080808082bULL, 0x1908190808081919ULL, 0x1908190808082b08ULL,
    0x1908190808082b2bULL, 0x1908190808190819ULL, 0x1908190808191908ULL,
    0x190819080819192bULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL,
    0x19081908082b082bULL, 0x19081908082b1919ULL, 0x19081908082b2b08ULL,
    0x1908190819080819ULL, 0x1908190819081908ULL, 0x190819081908192bULL,
    0x1908190819082b19ULL, 0x1908190819190808ULL, 0x190819081919082bULL,
    0x1908190819191919ULL, 0x1908190819192b08ULL, 0x19081908192b0819ULL,
    0x19081908192b1908ULL, 0x190819082b080808ULL, 0x190819082b08082bULL,
    0x190819082b081919ULL, 0x190819082b082b08ULL, 0x190819082b190819ULL,
    0x190819082b191908ULL, 0x190819082b2b0808ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x190819190808192bULL, 0x1908191908082b19ULL,
    0x1908191908190808ULL, 0x190819190819082bULL, 0x1908191908191919ULL,
    0x1908191908192b08ULL, 0x19081919082b0819ULL, 0x19081919082b1908ULL,
    0x1908191919080808ULL, 0x190819191908082bULL, 0x1908191919081919ULL,
    0x1908191919082b08ULL, 0x1908191919190819ULL, 0x1908191919191908ULL,
    0x19081919192b0808ULL, 0x19081919192b2b2bULL, 0x190819192b080819ULL,
    0x190819192b081908ULL, 0x190819192b190808ULL, 0x1908192b08080808ULL,
    0x1908192b0808082bULL, 0x1908192b08081919ULL, 0x1908192b08082b08ULL,
    0x1908192b08190819ULL, 0x1908192b08191908ULL, 0x1908192b082b0808ULL,
    0x1908192b19080819ULL, 0x1908192b19081908ULL, 0x1908192b19190808ULL,
    0x1908192b2b080808ULL, 0x1908192b2b2b1919ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808082b19ULL, 0x19082b0808190808ULL,
    0x19082b080819082bULL, 0x19082b0808191919ULL, 0x19082b0808192b08ULL,
    0x19082b08082b0819ULL, 0x19082b08082b1908ULL, 0x19082b0819080808ULL,
    0x19082b081908082bULL, 0x19082b0819081919ULL, 0x19082b0819082b08ULL,
    0x19082b0819190819ULL, 0x19082b0819191908ULL, 0x19082b08192b0808ULL,
    0x19082b082b081908ULL, 0x19082b082b190808ULL, 0x19082b1908080808ULL,
    0x19082b190808082bULL, 0x19082b1908081919ULL, 0x19082b1908082b08ULL,
    0x19082b1908190819ULL, 0x19082b1908191908ULL, 0x19082b19082b0808ULL,
    0x19082b1919080819ULL, 0x19082b1919081908ULL, 0x19082b1919190808ULL,
    0x19082b192b080808ULL, 0x19082b192b19192bULL, 0x19082b2b08080819ULL,
    0x19082b2b08081908ULL, 0x19082b2b08190808ULL, 0x19082b2b19080808ULL,
    0x1919080808080808ULL, 0x191908080808082bULL, 0x1919080808081919ULL,
    0x1919080808082b08ULL, 0x1919080808190819ULL, 0x1919080808191908ULL,
    0x191908080819192bULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL,
    0x19190808082b082bULL, 0x19190808082b1919ULL, 0x19190808082b2b08ULL,
    0x1919080819080819ULL, 0x1919080819081908ULL, 0x191908081908192bULL,
    0x1919080819082b19ULL, 0x1919080819190808ULL, 0x191908081919082bULL,
    0x1919080819191919ULL, 0x1919080819192b08ULL, 0x19190808192b0819ULL,
    0x19190808192b1908ULL, 0x191908082b080808ULL, 0x191908082b08082bULL,
    0x191908082b081919ULL, 0x191908082b082b08ULL, 0x191908082b190819ULL,
    0x191908082b191908ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x191908190808192bULL, 0x1919081908082b19ULL, 0x1919081908190808ULL,
    0x191908190819082bULL, 0x1919081908191919ULL, 0x1919081908192b08ULL,
    0x19190819082b0819ULL, 0x19190819082b1908ULL, 0x1919081919080808ULL,
    0x191908191908082bULL, 0x1919081919081919ULL, 0x1919081919082b08ULL,
    0x1919081919190819ULL, 0x1919081919191908ULL, 0x19190819192b0808ULL,
    0x191908192b080819ULL, 0x191908192b081908ULL, 0x191908192b190808ULL,
    0x1919082b08080808ULL, 0x1919082b08081919ULL, 0x1919082b08082b08ULL,
    0x1919082b08190819ULL, 0x1919082b08191908ULL, 0x1919082b082b0808ULL,
    0x1919082b19080819ULL, 0x1919082b19081908ULL, 0x1919082b19190808ULL,
    0x1919082b192b2b19ULL, 0x1919082b2b080808ULL, 0x1919190808080819ULL,
    0x1919190808081908ULL, 0x191919080808192bULL, 0x1919190808082b19ULL,
    0x1919190808190808ULL, 0x191919080819082bULL, 0x1919190808191919ULL,
    0x1919190808192b08ULL, 0x19191908082b0819ULL, 0x19191908082b1908ULL,
    0x1919190819080808ULL, 0x191919081908082bULL, 0x1919190819081919ULL,
    0x1919190819082b08ULL, 0x1919190819190819ULL, 0x1919190819191908ULL,
    0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b081908ULL,
    0x191919082b190808ULL, 0x1919191908080808ULL, 0x191919190808082bULL,
    0x1919191908081919ULL, 0x1919191908082b08ULL, 0x1919191908190819ULL,
    0x1919191908191908ULL, 0x19191919082b0808ULL, 0x1919191919080819ULL,
    0x1919191919081908ULL, 0x1919191919190808ULL, 0x191919192b080808ULL,
    0x1919192b08080819ULL, 0x1919192b08081908ULL, 0x1919192b08190808ULL,
    0x1919192b082b192bULL, 0x1919192b19080808ULL, 0x19192b0808080808ULL,
    0x19192b080808082bULL, 0x19192b0808081919ULL, 0x19192b0808082b08ULL,
    0x19192b0808190819ULL, 0x19192b0808191908ULL, 0x19192b08082b0808ULL,
    0x19192b0819080819ULL, 0x19192b0819081908ULL, 0x19192b0819190808ULL,
    0x19192b0819192b2bULL, 0x19192b082b080808ULL, 0x19192b1908080819ULL,
    0x19192b1908081908ULL, 0x19192b1908190808ULL, 0x19192b1919080808ULL,
    0x19192b2b08080808ULL, 0x19192b2b08192b19ULL, 0x19192b2b2b081919ULL,
    0x19192b2b2b2b2b08ULL, 0x192b080808080819ULL, 0x192b080808081908ULL,
    0x192b08080808192bULL, 0x192b080808190808ULL, 0x192b08080819082bULL,
    0x192b080808191919ULL, 0x192b080808192b08ULL, 0x192b0808082b0819ULL,
    0x192b0808082b1908ULL, 0x192b080819080808ULL, 0x192b080819081919ULL,
    0x192b080819082b08ULL, 0x192b080819190819ULL, 0x192b080819191908ULL,
    0x192b0808192b0808ULL, 0x192b08082b081908ULL, 0x192b08082b190808ULL,
    0x192b081908080808ULL, 0x192b08190808082bULL, 0x192b081908081919ULL,
    0x192b081908082b08ULL, 0x192b081908190819ULL, 0x192b081908191908ULL,
    0x192b0819082b0808ULL, 0x192b081919080819ULL, 0x192b081919081908ULL,
    0x192b081919190808ULL, 0x192b08192b080808ULL, 0x192b08192b192b19ULL,
    0x192b082b08081908ULL, 0x192b082b08190808ULL, 0x192b082b19080808ULL,
    0x192b082b1919192bULL, 0x192b082b2b2b0819ULL, 0x192b190808080808ULL,
    0x192b190808081919ULL, 0x192b190808082b08ULL, 0x192b190808190819ULL,
    0x192b190808191908ULL, 0x192b1908082b0808ULL, 0x192b190819080819ULL,
    0x192b190819081908ULL, 0x192b190819190808ULL, 0x192b19082b080808ULL,
    0x192b191908080819ULL, 0x192b191908081908ULL, 0x192b191908190808ULL,
    0x192b191919080808ULL, 0x192b191919082b2bULL, 0x192b1919192b2b08ULL,
    0x192b19192b19082bULL, 0x192b192b08080808ULL, 0x192b192b2b191908ULL,
    0x192b2b0808080819ULL, 0x192b2b0808081908ULL, 0x192b2b0808190808ULL,
    0x192b2b08192b1919ULL, 0x192b2b082b192b08ULL, 0x192b2b1908080808ULL,
    0x192b2b19082b2b2bULL, 0x192b2b2b1908082bULL, 0x192b2b2b2b2b0819ULL,
    0x2b08080808080808ULL, 0x2b0808080808082bULL, 0x2b08080808081919ULL,
    0x2b08080808082b08ULL, 0x2b08080808190819ULL, 0x2b08080808191908ULL,
    0x2b08080808192b19ULL, 0x2b080808082b0808ULL, 0x2b080808082b1919ULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL,
    0x2b0808081919082bULL, 0x2b08080819191919ULL, 0x2b08080819192b08ULL,
    0x2b080808192b0819ULL, 0x2b0808082b080808ULL, 0x2b0808082b081919ULL,
    0x2b0808082b190819ULL, 0x2b0808082b191908ULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b08081908082b19ULL, 0x2b08081908190808ULL,
    0x2b0808190819082bULL, 0x2b08081908191919ULL, 0x2b08081908192b08ULL,
    0x2b080819082b0819ULL, 0x2b080819082b1908ULL, 0x2b08081919080808ULL,
    0x2b0808191908082bULL, 0x2b08081919081919ULL, 0x2b08081919082b08ULL,
    0x2b08081919190819ULL, 0x2b08081919191908ULL, 0x2b0808192b080819ULL,
    0x2b0808192b081908ULL, 0x2b0808192b190808ULL, 0x2b0808192b2b2b19ULL,
    0x2b08082b08080808ULL, 0x2b08082b08081919ULL, 0x2b08082b08082b2bULL,
    0x2b08082b08190819ULL, 0x2b08082b08191908ULL, 0x2b08082b19080819ULL,
    0x2b08082b19081908ULL, 0x2b08082b19190808ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b0819080808192bULL, 0x2b08190808082b19ULL,
    0x2b08190808190808ULL, 0x2b0819080819082bULL, 0x2b08190808191919ULL,
    0x2b08190808192b08ULL, 0x2b081908082b0819ULL, 0x2b08190819080808ULL,
    0x2b0819081908082bULL, 0x2b08190819081919ULL, 0x2b08190819082b08ULL,
    0x2b08190819190819ULL, 0x2b08190819191908ULL, 0x2b081908192b0808ULL,
    0x2b0819082b080819ULL, 0x2b0819082b081908ULL, 0x2b0819082b190808ULL,
    0x2b08191908080808ULL, 0x2b0819190808082bULL, 0x2b08191908081919ULL,
    0x2b08191908082b08ULL, 0x2b08191908190819ULL, 0x2b08191908191908ULL,
    0x2b081919082b0808ULL, 0x2b08191919080819ULL, 0x2b08191919081908ULL,
    0x2b08191919190808ULL, 0x2b0819192b080808ULL, 0x2b0819192b082b2bULL,
    0x2b08192b08080819ULL, 0x2b08192b08081908ULL, 0x2b08192b08190808ULL,
    0x2b08192b082b2b19ULL, 0x2b08192b19080808ULL, 0x2b082b0808080808ULL,
    0x2b082b0808081919ULL, 0x2b082b0808190819ULL, 0x2b082b0808191908ULL,
    0x2b082b0819080819ULL, 0x2b082b0819081908ULL, 0x2b082b0819190808ULL,
    0x2b082b082b2b082bULL, 0x2b082b1908080819ULL, 0x2b082b1908081908ULL,
    0x2b082b1919080808ULL, 0x2b082b19192b1919ULL, 0x2b082b2b082b082bULL,
    0x2b082b2b19192b08ULL, 0x2b082b2b19192b2bULL, 0x2b082b2b2b08082bULL,
    0x2b082b2b2b2b082bULL, 0x2b19080808080819ULL, 0x2b19080808081908ULL,
    0x2b19080808082b19ULL, 0x2b19080808190808ULL, 0x2b1908080819082bULL,
    0x2b19080808191919ULL, 0x2b19080808192b08ULL, 0x2b190808082b1908ULL,
    0x2b19080819080808ULL, 0x2b1908081908082bULL, 0x2b19080819081919ULL,
    0x2b19080819082b08ULL, 0x2b19080819190819ULL, 0x2b19080819191908ULL,
    0x2b190808192b0808ULL, 0x2b1908082b080819ULL, 0x2b1908082b081908ULL,
    0x2b1908082b190808ULL, 0x2b19081908080808ULL, 0x2b19081908081919ULL,
    0x2b19081908190819ULL, 0x2b19081908191908ULL, 0x2b19081919080819ULL,
    0x2b19081919081908ULL, 0x2b19081919190808ULL, 0x2b19081919192b2bULL,
    0x2b19082b08080819ULL, 0x2b19082b08081908ULL, 0x2b19082b08190808ULL,
    0x2b19082b19080808ULL, 0x2b19082b2b2b192bULL, 0x2b19190808080808ULL,
    0x2b1919080808082bULL, 0x2b19190808081919ULL, 0x2b19190808082b08ULL,
    0x2b19190808190819ULL, 0x2b19190808191908ULL, 0x2b191908082b0808ULL,
    0x2b19190819080819ULL, 0x2b19190819081908ULL, 0x2b19190819190808ULL,
    0x2b1919082b080808ULL, 0x2b1919082b19192bULL, 0x2b19191908080819ULL,
    0x2b19191908081908ULL, 0x2b19191908190808ULL, 0x2b19191919080808ULL,
    0x2b1919192b192b08ULL, 0x2b1919192b2b0819ULL, 0x2b19192b08080808ULL,
    0x2b19192b1908192bULL, 0x2b19192b192b1908ULL, 0x2b192b0808080819ULL,
    0x2b192b0808081908ULL, 0x2b192b0808190808ULL, 0x2b192b08082b192bULL,
    0x2b192b0819080808ULL, 0x2b192b082b2b2b19ULL, 0x2b192b1908080808ULL,
    0x2b192b1919082b19ULL, 0x2b192b191919082bULL, 0x2b192b2b2b190808ULL,
    0x2b2b080808080808ULL, 0x2b2b080808081919ULL, 0x2b2b080808082b2bULL,
    0x2b2b080808191908ULL, 0x2b2b0808082b082bULL, 0x2b2b0808082b2b2bULL,
    0x2b2b080819080819ULL, 0x2b2b080819081908ULL, 0x2b2b080819190808ULL,
    0x2b2b08082b2b082bULL, 0x2b2b08082b2b2b2bULL, 0x2b2b081919080808ULL,
    0x2b2b0819192b1919ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b2bULL,
    0x2b2b082b082b082bULL, 0x2b2b082b082b2b08ULL, 0x2b2b082b082b2b2bULL,
    0x2b2b082b2b08082bULL, 0x2b2b082b2b082b08ULL, 0x2b2b082b2b082b2bULL,
    0x2b2b082b2b2b2b08ULL, 0x2b2b190808080819ULL, 0x2b2b190808081908ULL,
    0x2b2b190808190808ULL, 0x2b2b190819080808ULL, 0x2b2b19082b082b19ULL,
    0x2b2b19082b2b1908ULL, 0x2b2b191908080808ULL, 0x2b2b191908192b19ULL,
    0x2b2b192b19190819ULL, 0x2b2b2b0808082b2bULL, 0x2b2b2b08082b2b08ULL,
    0x2b2b2b082b2b082bULL, 0x2b2b2b1919191908ULL, 0x2b2b2b192b08192bULL,
    0x2b2b2b2b08082b08ULL, 0x2b2b2b2b08082b2bULL, 0x2b2b2b2b082b0808ULL,
    0x2b2b2b2b082b082bULL, 0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b2b082b08ULL,
    0x2b2b2b2b2b2b2b2bULL,
};

// iq1s_grid: 2048 entries
constexpr std::uint64_t kIq1sGrid[2048] = {
    0xffffffffffffffffULL, 0xffffffffffffff01ULL, 0xffffffffffff0000ULL,
    0xffffffffffff01ffULL, 0xffffffffffff0101ULL, 0xffffffffff00ff00ULL,
    0xffffffffff000000ULL, 0xffffffffff01ffffULL, 0xffffffffff01ff01ULL,
    0xffffffffff0101ffULL, 0xffffffffff010101ULL, 0xffffffff00ff0000ULL,
    0xffffffff0000ff00ULL, 0xffffffff000000ffULL, 0xffffffff00000001ULL,
    0xffffffff00010000ULL, 0xffffffff01ffffffULL, 0xffffffff01ffff01ULL,
    0xffffffff01ff01ffULL, 0xffffffff01ff0101ULL, 0xffffffff01000000ULL,
    0xffffffff0101ffffULL, 0xffffffff0101ff01ULL, 0xffffffff010101ffULL,
    0xffffffff01010101ULL, 0xffffff00ffff00ffULL, 0xffffff00ffff0000ULL,
    0xffffff00ff00ff00ULL, 0xffffff00ff0000ffULL, 0xffffff00ff000001ULL,
    0xffffff00ff000100ULL, 0xffffff00ff000101ULL, 0xffffff00ff010000ULL,
    0xffffff0000ffff00ULL, 0xffffff0000ff0001ULL, 0xffffff0000ff0100ULL,
    0xffffff000000ff01ULL, 0xffffff0000000000ULL, 0xffffff0000000101ULL,
    0xffffff000001ff00ULL, 0xffffff00000100ffULL, 0xffffff0000010001ULL,
    0xffffff00000101ffULL, 0xffffff0001ff0000ULL, 0xffffff000100ff00ULL,
    0xffffff00010000ffULL, 0xffffff0001000001ULL, 0xffffff0001010000ULL,
    0xffffff01ffffffffULL, 0xffffff01ffffff01ULL, 0xffffff01ffff01ffULL,
    0xffffff01ffff0101ULL, 0xffffff01ff000000ULL, 0xffffff01ff01ffffULL,
    0xffffff01ff01ff01ULL, 0xffffff01ff0101ffULL, 0xffffff01ff010101ULL,
    0xffffff0100ff0000ULL, 0xffffff010000ff00ULL, 0xffffff0100000100ULL,
    0xffffff01000100ffULL, 0xffffff0100010100ULL, 0xffffff0101ffffffULL,
    0xffffff0101ffff01ULL, 0xffffff0101ff01ffULL, 0xffffff0101ff0101ULL,
    0xffffff010100ff00ULL, 0xffffff0101000000ULL, 0xffffff0101000100ULL,
    0xffffff010101ffffULL, 0xffffff010101ff01ULL, 0xffffff01010101ffULL,
    0xffffff0101010101ULL, 0xffff00ffff00ff00ULL, 0xffff00ffff0000ffULL,
    0xffff00ffff000001ULL, 0xffff00ffff010000ULL, 0xffff00ff00ffff00ULL,
    0xffff00ff00ff0100ULL, 0xffff00ff00000000ULL, 0xffff00ff00000101ULL,
    0xffff00ff000100ffULL, 0xffff00ff00010000ULL, 0xffff00ff0100ff00ULL,
    0xffff00ff01000100ULL, 0xffff00ff01010000ULL, 0xffff0000ffffff00ULL,
    0xffff0000ffff00ffULL, 0xffff0000ffff0000ULL, 0xffff0000ffff0001ULL,
    0xffff0000ff000000ULL, 0xffff0000ff0001ffULL, 0xffff0000ff000101ULL,
    0xffff0000ff010100ULL, 0xffff000000ffffffULL, 0xffff000000ff0000ULL,
    0xffff000000ff0101ULL, 0xffff00000000ffffULL, 0xffff00000000ff00ULL,
    0xffff0000000000ffULL, 0xffff000000000000ULL, 0xffff000000000001ULL,
    0xffff000000000100ULL, 0xffff00000001ffffULL, 0xffff00000001ff01ULL,
    0xffff000000010000ULL, 0xffff0000000101ffULL, 0xffff000000010101ULL,
    0xffff000001ffff00ULL, 0xffff00000100ff00ULL, 0xffff000001000000ULL,
    0xffff0000010001ffULL, 0xffff000001000101ULL, 0xffff00000101ff00ULL,
    0xffff0000010100ffULL, 0xffff000001010000ULL, 0xffff000001010001ULL,
    0xffff000001010100ULL, 0xffff0001ff0000ffULL, 0xffff0001ff000100ULL,
    0xffff000100ffff00ULL, 0xffff000100ff00ffULL, 0xffff00010000ffffULL,
    0xffff00010000ff01ULL, 0xffff000100000000ULL, 0xffff0001000001ffULL,
    0xffff00010001ffffULL, 0xffff00010001ff00ULL, 0xffff000100010001ULL,
    0xffff000100010100ULL, 0xffff000101ff0000ULL, 0xffff00010100ff00ULL,
    0xffff0001010000ffULL, 0xffff000101000100ULL, 0xffff01ffffffffffULL,
    0xffff01ffffffff01ULL, 0xffff01ffffff01ffULL, 0xffff01ffffff0101ULL,
    0xffff01ffff000000ULL, 0xffff01ffff01ffffULL, 0xffff01ffff01ff01ULL,
    0xffff01ffff0101ffULL, 0xffff01ffff010101ULL, 0xffff01ff00ff0000ULL,
    0xffff01ff0000ff00ULL, 0xffff01ff00000001ULL, 0xffff01ff00010000ULL,
    0xffff01ff01ffffffULL, 0xffff01ff01ffff01ULL, 0xffff01ff01ff01ffULL,
    0xffff01ff01ff0101ULL, 0xffff01ff01000000ULL, 0xffff01ff0101ffffULL,
    0xffff01ff0101ff01ULL, 0xffff01ff010101ffULL, 0xffff01ff01010101ULL,
    0xffff0100ffff0000ULL, 0xffff0100ff00ff00ULL, 0xffff0100ff0000ffULL,
    0xffff0100ff000100ULL, 0xffff0100ff0100ffULL, 0xffff0100ff010000ULL,
    0xffff010000ffff00ULL, 0xffff01000000ffffULL, 0xffff01000000ff00ULL,
    0xffff010000000000ULL, 0xffff01000001ff00ULL, 0xffff0100000100ffULL,
    0xffff010000010100ULL, 0xffff01000100ff00ULL, 0xffff0100010000ffULL,
    0xffff010001000001ULL, 0xffff010001000100ULL, 0xffff010001010000ULL,
    0xffff0101ffffffffULL, 0xffff0101ffffff01ULL, 0xffff0101ffff01ffULL,
    0xffff0101ffff0101ULL, 0xffff0101ff000000ULL, 0xffff0101ff01ffffULL,
    0xffff0101ff01ff01ULL, 0xffff0101ff0101ffULL, 0xffff0101ff010101ULL,
    0xffff010100ff0000ULL, 0xffff01010000ff00ULL, 0xffff010100000100ULL,
    0xffff01010001ff00ULL, 0xffff010100010000ULL, 0xffff010101ffffffULL,
    0xffff010101ffff01ULL, 0xffff010101ff0000ULL, 0xffff010101ff01ffULL,
    0xffff010101ff0101ULL, 0xffff010101000000ULL, 0xffff01010101ffffULL,
    0xffff01010101ff01ULL, 0xffff0101010101ffULL, 0xffff010101010101ULL,
    0xff00ffffff00ffffULL, 0xff00ffffff00ff00ULL, 0xff00ffffff0000ffULL,
    0xff00ffffff000100ULL, 0xff00ffffff0100ffULL, 0xff00ffffff010000ULL,
    0xff00ffff00ffff00ULL, 0xff00ffff00ff00ffULL, 0xff00ffff0000ffffULL,
    0xff00ffff00000000ULL, 0xff00ffff000001ffULL, 0xff00ffff0001ff00ULL,
    0xff00ffff000100ffULL, 0xff00ffff00010000ULL, 0xff00ffff00010100ULL,
    0xff00ffff0100ff00ULL, 0xff00ffff010000ffULL, 0xff00ffff01000001ULL,
    0xff00ffff0101ff00ULL, 0xff00ffff01010000ULL, 0xff00ff00ffffff00ULL,
    0xff00ff00ffff00ffULL, 0xff00ff00ffff0001ULL, 0xff00ff00ffff0100ULL,
    0xff00ff00ff00ffffULL, 0xff00ff00ff00ff01ULL, 0xff00ff00ff000000ULL,
    0xff00ff00ff0001ffULL, 0xff00ff00ff01ff00ULL, 0xff00ff00ff0100ffULL,
    0xff00ff00ff010100ULL, 0xff00ff0000ff0000ULL, 0xff00ff0000ff0101ULL,
    0xff00ff000000ffffULL, 0xff00ff000000ff00ULL, 0xff00ff000000ff01ULL,
    0xff00ff00000000ffULL, 0xff00ff0000000000ULL, 0xff00ff0000000001ULL,
    0xff00ff0000000100ULL, 0xff00ff000001ffffULL, 0xff00ff0000010000ULL,
    0xff00ff0001ff00ffULL, 0xff00ff000100ff01ULL, 0xff00ff0001000000ULL,
    0xff00ff000101ff00ULL, 0xff00ff00010100ffULL, 0xff00ff01ff00ff00ULL,
    0xff00ff01ff0000ffULL, 0xff00ff01ff000001ULL, 0xff00ff01ff010000ULL,
    0xff00ff0100ffffffULL, 0xff00ff0100ff0001ULL, 0xff00ff0100ff0100ULL,
    0xff00ff010000ff01ULL, 0xff00ff0100000000ULL, 0xff00ff01000001ffULL,
    0xff00ff0100000101ULL, 0xff00ff01000100ffULL, 0xff00ff0100010001ULL,
    0xff00ff0101ff0000ULL, 0xff00ff010100ff00ULL, 0xff00ff01010000ffULL,
    0xff00ff0101000001ULL, 0xff00ff0101010000ULL, 0xff0000ffffffff00ULL,
    0xff0000ffffff0001ULL, 0xff0000ffffff0100ULL, 0xff0000ffff0000ffULL,
    0xff0000ffff000000ULL, 0xff0000ffff0001ffULL, 0xff0000ffff000100ULL,
    0xff0000ffff01ff00ULL, 0xff0000ffff010001ULL, 0xff0000ff00ffff00ULL,
    0xff0000ff00ff0000ULL, 0xff0000ff00ff0001ULL, 0xff0000ff00ff01ffULL,
    0xff0000ff00ff0101ULL, 0xff0000ff0000ff00ULL, 0xff0000ff000000ffULL,
    0xff0000ff00000000ULL, 0xff0000ff00000001ULL, 0xff0000ff00000100ULL,
    0xff0000ff0001ff01ULL, 0xff0000ff00010000ULL, 0xff0000ff000101ffULL,
    0xff0000ff01ff00ffULL, 0xff0000ff01ff0100ULL, 0xff0000ff0100ffffULL,
    0xff0000ff010000ffULL, 0xff0000ff01000000ULL, 0xff0000ff010001ffULL,
    0xff0000ff01000100ULL, 0xff0000ff01000101ULL, 0xff0000ff0101ff00ULL,
    0xff0000ff010100ffULL, 0xff0000ff01010000ULL, 0xff0000ff01010100ULL,
    0xff000000ffffff01ULL, 0xff000000ffff0000ULL, 0xff000000ffff0101ULL,
    0xff000000ff00ff00ULL, 0xff000000ff0000ffULL, 0xff000000ff000000ULL,
    0xff000000ff000001ULL, 0xff000000ff000100ULL, 0xff000000ff01ffffULL,
    0xff000000ff01ff01ULL, 0xff000000ff010000ULL, 0xff000000ff0101ffULL,
    0xff000000ff010101ULL, 0xff00000000ffff00ULL, 0xff00000000ff00ffULL,
    0xff00000000ff0000ULL, 0xff00000000ff0001ULL, 0xff0000000000ff00ULL,
    0xff0000000000ff01ULL, 0xff000000000000ffULL, 0xff00000000000000ULL,
    0xff00000000000001ULL, 0xff00000000000100ULL, 0xff00000000000101ULL,
    0xff0000000001ff00ULL, 0xff000000000100ffULL, 0xff00000000010000ULL,
    0xff00000000010001ULL, 0xff00000000010100ULL, 0xff00000001ffffffULL,
    0xff00000001ffff01ULL, 0xff00000001ff00ffULL, 0xff00000001ff0000ULL,
    0xff00000001ff01ffULL, 0xff00000001ff0101ULL, 0xff0000000100ffffULL,
    0xff0000000100ff00ULL, 0xff000000010000ffULL, 0xff00000001000000ULL,
    0xff00000001000001ULL, 0xff00000001000100ULL, 0xff00000001000101ULL,
    0xff0000000101ffffULL, 0xff0000000101ff01ULL, 0xff00000001010000ULL,
    0xff000001ffffff00ULL, 0xff000001ffff00ffULL, 0xff000001ffff0000ULL,
    0xff000001ffff0001ULL, 0xff000001ff000000ULL, 0xff000001ff000001ULL,
    0xff000001ff0001ffULL, 0xff000001ff000101ULL, 0xff000001ff01ff00ULL,
    0xff000001ff010001ULL, 0xff00000100ffffffULL, 0xff00000100ffff01ULL,
    0xff00000100ff00ffULL, 0xff00000100ff0000ULL, 0xff00000100ff01ffULL,
    0xff00000100ff0101ULL, 0xff0000010000ff00ULL, 0xff00000100000000ULL,
    0xff00000100000001ULL, 0xff000001000001ffULL, 0xff00000100000100ULL,
    0xff0000010001ff00ULL, 0xff000001000100ffULL, 0xff00000100010000ULL,
    0xff000001000101ffULL, 0xff00000100010100ULL, 0xff00000100010101ULL,
    0xff00000101ff0001ULL, 0xff00000101ff0101ULL, 0xff0000010100ff01ULL,
    0xff00000101000000ULL, 0xff000001010100ffULL, 0xff00000101010100ULL,
    0xff0001ffff00ff00ULL, 0xff0001ffff000001ULL, 0xff0001ffff010000ULL,
    0xff0001ff00ffff00ULL, 0xff0001ff00ff00ffULL, 0xff0001ff00ff0001ULL,
    0xff0001ff00ff0100ULL, 0xff0001ff0000ffffULL, 0xff0001ff00000000ULL,
    0xff0001ff000001ffULL, 0xff0001ff00000101ULL, 0xff0001ff0001ffffULL,
    0xff0001ff0001ff00ULL, 0xff0001ff000100ffULL, 0xff0001ff00010001ULL,
    0xff0001ff00010100ULL, 0xff0001ff01ff0000ULL, 0xff0001ff0100ff00ULL,
    0xff0001ff010000ffULL, 0xff0001ff01010000ULL, 0xff000100ff00ffffULL,
    0xff000100ff00ff01ULL, 0xff000100ff000000ULL, 0xff000100ff000101ULL,
    0xff000100ff01ff00ULL, 0xff000100ff010000ULL, 0xff00010000ffff01ULL,
    0xff00010000ff00ffULL, 0xff00010000ff0000ULL, 0xff00010000ff01ffULL,
    0xff0001000000ff00ULL, 0xff000100000000ffULL, 0xff00010000000000ULL,
    0xff00010000000001ULL, 0xff00010000000100ULL, 0xff00010000000101ULL,
    0xff0001000001ffffULL, 0xff00010000010000ULL, 0xff00010000010101ULL,
    0xff00010001ff0100ULL, 0xff0001000100ff00ULL, 0xff0001000100ff01ULL,
    0xff00010001000000ULL, 0xff000100010001ffULL, 0xff0001000101ff00ULL,
    0xff00010001010001ULL, 0xff00010001010100ULL, 0xff000101ffff0100ULL,
    0xff000101ff000001ULL, 0xff000101ff0100ffULL, 0xff000101ff010001ULL,
    0xff00010100ff00ffULL, 0xff00010100ff0001ULL, 0xff00010100ff0100ULL,
    0xff0001010000ffffULL, 0xff0001010000ff01ULL, 0xff00010100000000ULL,
    0xff000101000001ffULL, 0xff0001010001ff00ULL, 0xff00010100010001ULL,
    0xff00010100010100ULL, 0xff00010101ff0000ULL, 0xff0001010100ff00ULL,
    0xff00010101000001ULL, 0xff00010101000101ULL, 0xff01ffffffffffffULL,
    0xff01ffffffffff01ULL, 0xff01ffffffff01ffULL, 0xff01ffffffff0101ULL,
    0xff01ffffff000000ULL, 0xff01ffffff01ffffULL, 0xff01ffffff01ff01ULL,
    0xff01ffffff010000ULL, 0xff01ffffff0101ffULL, 0xff01ffffff010101ULL,
    0xff01ffff00ff0000ULL, 0xff01ffff0000ff00ULL, 0xff01ffff00000100ULL,
    0xff01ffff0001ff00ULL, 0xff01ffff00010000ULL, 0xff01ffff01ffffffULL,
    0xff01ffff01ffff01ULL, 0xff01ffff01ff01ffULL, 0xff01ffff01ff0101ULL,
    0xff01ffff01000000ULL, 0xff01ffff0101ffffULL, 0xff01ffff0101ff01ULL,
    0xff01ffff01010000ULL, 0xff01ffff010101ffULL, 0xff01ffff01010101ULL,
    0xff01ff00ffff0000ULL, 0xff01ff00ff00ff00ULL, 0xff01ff00ff0000ffULL,
    0xff01ff00ff000100ULL, 0xff01ff00ff010000ULL, 0xff01ff0000ffff01ULL,
    0xff01ff0000ff00ffULL, 0xff01ff0000ff0100ULL, 0xff01ff0000000000ULL,
    0xff01ff00000001ffULL, 0xff01ff0000000101ULL, 0xff01ff000001ff00ULL,
    0xff01ff00000100ffULL, 0xff01ff0000010000ULL, 0xff01ff0000010001ULL,
    0xff01ff0001ff0000ULL, 0xff01ff000100ffffULL, 0xff01ff0001000001ULL,
    0xff01ff0001000100ULL, 0xff01ff0001010000ULL, 0xff01ff01ffffff00ULL,
    0xff01ff01ffff01ffULL, 0xff01ff01ffff0101ULL, 0xff01ff01ff00ff00ULL,
    0xff01ff01ff000000ULL, 0xff01ff01ff01ffffULL, 0xff01ff01ff01ff01ULL,
    0xff01ff01ff0101ffULL, 0xff01ff01ff010101ULL, 0xff01ff0100ff0000ULL,
    0xff01ff010000ff00ULL, 0xff01ff0100000001ULL, 0xff01ff0100000100ULL,
    0xff01ff0100010000ULL, 0xff01ff0101ffff00ULL, 0xff01ff0101ff01ffULL,
    0xff01ff0101ff0101ULL, 0xff01ff010100ff00ULL, 0xff01ff0101000000ULL,
    0xff01ff010101ffffULL, 0xff01ff010101ff01ULL, 0xff01ff01010101ffULL,
    0xff01ff0101010101ULL, 0xff0100ffffff0000ULL, 0xff0100ffff0000ffULL,
    0xff0100ffff000001ULL, 0xff0100ffff000100ULL, 0xff0100ffff010000ULL,
    0xff0100ff00ff00ffULL, 0xff0100ff00ff0000ULL, 0xff0100ff00ff0001ULL,
    0xff0100ff00ff0100ULL, 0xff0100ff0000ff01ULL, 0xff0100ff00000000ULL,
    0xff0100ff000001ffULL, 0xff0100ff00000101ULL, 0xff0100ff00010001ULL,
    0xff0100ff01ff0000ULL, 0xff0100ff0100ff00ULL, 0xff0100ff010000ffULL,
    0xff0100ff01000100ULL, 0xff0100ff0101ff00ULL, 0xff0100ff01010000ULL,
    0xff010000ffff0100ULL, 0xff010000ff000000ULL, 0xff010000ff01ff00ULL,
    0xff010000ff010100ULL, 0xff01000000ffffffULL, 0xff01000000ff0000ULL,
    0xff01000000ff01ffULL, 0xff0100000000ff00ULL, 0xff010000000000ffULL,
    0xff01000000000000ULL, 0xff01000000000100ULL, 0xff0100000001ff01ULL,
    0xff01000000010000ULL, 0xff010000000101ffULL, 0xff01000001ff0100ULL,
    0xff0100000100ffffULL, 0xff010000010000ffULL, 0xff01000001000000ULL,
    0xff010000010001ffULL, 0xff01000001000101ULL, 0xff0100000101ff00ULL,
    0xff010000010100ffULL, 0xff01000001010001ULL, 0xff01000001010100ULL,
    0xff010001ffff0000ULL, 0xff010001ff00ffffULL, 0xff010001ff00ff01ULL,
    0xff010001ff000100ULL, 0xff010001ff010000ULL, 0xff01000100ffff00ULL,
    0xff01000100ff0100ULL, 0xff01000100000000ULL, 0xff0100010001ffffULL,
    0xff0100010001ff00ULL, 0xff01000100010100ULL, 0xff01000101ff00ffULL,
    0xff01000101ff0001ULL, 0xff0100010100ffffULL, 0xff01000101000101ULL,
    0xff0101ffffffffffULL, 0xff0101ffffffff01ULL, 0xff0101ffffff01ffULL,
    0xff0101ffffff0101ULL, 0xff0101ffff000000ULL, 0xff0101ffff01ffffULL,
    0xff0101ffff01ff01ULL, 0xff0101ffff0101ffULL, 0xff0101ffff010101ULL,
    0xff0101ff00ff0000ULL, 0xff0101ff0000ff00ULL, 0xff0101ff000000ffULL,
    0xff0101ff00010000ULL, 0xff0101ff01ffffffULL, 0xff0101ff01ffff01ULL,
    0xff0101ff01ff01ffULL, 0xff0101ff01ff0101ULL, 0xff0101ff0101ffffULL,
    0xff0101ff0101ff01ULL, 0xff0101ff010101ffULL, 0xff0101ff01010101ULL,
    0xff010100ffff0100ULL, 0xff010100ff00ff00ULL, 0xff010100ff0000ffULL,
    0xff010100ff000100ULL, 0xff010100ff010000ULL, 0xff01010000ff0001ULL,
    0xff01010000ff0100ULL, 0xff0101000000ff01ULL, 0xff01010000000000ULL,
    0xff0101000001ff00ULL, 0xff010100000100ffULL, 0xff01010000010001ULL,
    0xff01010000010100ULL, 0xff01010001ff0000ULL, 0xff0101000100ffffULL,
    0xff01010001000001ULL, 0xff01010001000100ULL, 0xff010100010100ffULL,
    0xff01010001010000ULL, 0xff010101ffffffffULL, 0xff010101ffffff01ULL,
    0xff010101ffff01ffULL, 0xff010101ffff0101ULL, 0xff010101ff01ffffULL,
    0xff010101ff01ff01ULL, 0xff010101ff0101ffULL, 0xff010101ff010101ULL,
    0xff01010100ff0000ULL, 0xff0101010000ff00ULL, 0xff01010100000001ULL,
    0xff01010100000100ULL, 0xff01010100010000ULL, 0xff01010101ffffffULL,
    0xff01010101ffff01ULL, 0xff01010101ff01ffULL, 0xff01010101ff0101ULL,
    0xff01010101000000ULL, 0xff0101010101ffffULL, 0xff0101010101ff01ULL,
    0xff010101010101ffULL, 0xff01010101010101ULL, 0x00ffffffffff0000ULL,
    0x00ffffffff00ff00ULL, 0x00ffffffff000001ULL, 0x00ffffffff010000ULL,
    0x00ffffff00ff0100ULL, 0x00ffffff0000ff01ULL, 0x00ffffff00000000ULL,
    0x00ffffff000001ffULL, 0x00ffffff00000101ULL, 0x00ffffff0001ff00ULL,
    0x00ffffff000100ffULL, 0x00ffffff00010001ULL, 0x00ffffff010000ffULL,
    0x00ffffff01000100ULL, 0x00ffffff0101ff00ULL, 0x00ffffff01010001ULL,
    0x00ffff00ffffffffULL, 0x00ffff00ffffff00ULL, 0x00ffff00ffff00ffULL,
    0x00ffff00ffff0001ULL, 0x00ffff00ffff0100ULL, 0x00ffff00ff00ff01ULL,
    0x00ffff00ff000000ULL, 0x00ffff00ff000001ULL, 0x00ffff00ff0001ffULL,
    0x00ffff00ff000101ULL, 0x00ffff00ff01ff00ULL, 0x00ffff00ff010001ULL,
    0x00ffff00ff010100ULL, 0x00ffff0000ff0000ULL, 0x00ffff0000ff01ffULL,
    0x00ffff0000ff0101ULL, 0x00ffff000000ff00ULL, 0x00ffff00000000ffULL,
    0x00ffff0000000000ULL, 0x00ffff0000000001ULL, 0x00ffff0000000100ULL,
    0x00ffff0000000101ULL, 0x00ffff0000010000ULL, 0x00ffff00000101ffULL,
    0x00ffff0000010101ULL, 0x00ffff0001ffff00ULL, 0x00ffff0001ff00ffULL,
    0x00ffff0001ff0001ULL, 0x00ffff000100ffffULL, 0x00ffff000100ff01ULL,
    0x00ffff0001000000ULL, 0x00ffff000101ffffULL, 0x00ffff000101ff00ULL,
    0x00ffff000101ff01ULL, 0x00ffff01ffff0000ULL, 0x00ffff01ff00ff00ULL,
    0x00ffff01ff0000ffULL, 0x00ffff01ff000001ULL, 0x00ffff01ff010000ULL,
    0x00ffff0100ffff00ULL, 0x00ffff010000ff01ULL, 0x00ffff0100000000ULL,
    0x00ffff0100000101ULL, 0x00ffff01000100ffULL, 0x00ffff0100010100ULL,
    0x00ffff0101ff0100ULL, 0x00ffff01010000ffULL, 0x00ffff0101010000ULL,
    0x00ff00ffffffff00ULL, 0x00ff00ffff000000ULL, 0x00ff00ffff000100ULL,
    0x00ff00ffff010100ULL, 0x00ff00ff00ff0000ULL, 0x00ff00ff00ff01ffULL,
    0x00ff00ff00ff0101ULL, 0x00ff00ff0000ff00ULL, 0x00ff00ff000000ffULL,
    0x00ff00ff00000000ULL, 0x00ff00ff00000001ULL, 0x00ff00ff0001ff00ULL,
    0x00ff00ff0001ff01ULL, 0x00ff00ff00010000ULL, 0x00ff00ff000101ffULL,
    0x00ff00ff00010101ULL, 0x00ff00ff01ffff00ULL, 0x00ff00ff01ff0001ULL,
    0x00ff00ff01ff0100ULL, 0x00ff00ff0100ffffULL, 0x00ff00ff0100ff01ULL,
    0x00ff00ff01000000ULL, 0x00ff00ff0101ffffULL, 0x00ff00ff0101ff00ULL,
    0x00ff00ff01010100ULL, 0x00ff0000ffffff00ULL, 0x00ff0000ffffff01ULL,
    0x00ff0000ffff0000ULL, 0x00ff0000ffff0101ULL, 0x00ff0000ff00ff00ULL,
    0x00ff0000ff0000ffULL, 0x00ff0000ff000000ULL, 0x00ff0000ff000001ULL,
    0x00ff0000ff000100ULL, 0x00ff0000ff01ffffULL, 0x00ff0000ff010000ULL,
    0x00ff0000ff010101ULL, 0x00ff000000ffff00ULL, 0x00ff000000ff00ffULL,
    0x00ff000000ff0000ULL, 0x00ff000000ff0001ULL, 0x00ff000000ff0100ULL,
    0x00ff00000000ffffULL, 0x00ff00000000ff00ULL, 0x00ff0000000000ffULL,
    0x00ff000000000000ULL, 0x00ff000000000001ULL, 0x00ff0000000001ffULL,
    0x00ff000000000100ULL, 0x00ff00000001ff00ULL, 0x00ff0000000100ffULL,
    0x00ff000000010000ULL, 0x00ff000000010001ULL, 0x00ff000000010100ULL,
    0x00ff000001ffff01ULL, 0x00ff000001ff00ffULL, 0x00ff000001ff0000ULL,
    0x00ff000001ff01ffULL, 0x00ff00000100ff00ULL, 0x00ff0000010000ffULL,
    0x00ff000001000000ULL, 0x00ff000001000001ULL, 0x00ff000001000100ULL,
    0x00ff000001000101ULL, 0x00ff000001010000ULL, 0x00ff0000010101ffULL,
    0x00ff000001010101ULL, 0x00ff0001ffffff00ULL, 0x00ff0001ffff0000ULL,
    0x00ff0001ffff0100ULL, 0x00ff0001ff0000ffULL, 0x00ff0001ff000000ULL,
    0x00ff0001ff0001ffULL, 0x00ff0001ff000101ULL, 0x00ff0001ff01ff00ULL,
    0x00ff0001ff0100ffULL, 0x00ff0001ff010100ULL, 0x00ff000100ffffffULL,
    0x00ff000100ffff01ULL, 0x00ff000100ff0000ULL, 0x00ff000100ff01ffULL,
    0x00ff00010000ffffULL, 0x00ff00010000ff00ULL, 0x00ff00010000ff01ULL,
    0x00ff000100000000ULL, 0x00ff000100000001ULL, 0x00ff000100000100ULL,
    0x00ff00010001ff01ULL, 0x00ff000100010000ULL, 0x00ff0001000101ffULL,
    0x00ff000101ffff00ULL, 0x00ff000101ff0000ULL, 0x00ff000101ff0101ULL,
    0x00ff0001010000ffULL, 0x00ff000101000000ULL, 0x00ff00010101ff00ULL,
    0x00ff0001010100ffULL, 0x00ff000101010001ULL, 0x00ff01ffffff0000ULL,
    0x00ff01ffff00ff00ULL, 0x00ff01ffff000000ULL, 0x00ff01ffff000101ULL,
    0x00ff01ffff010000ULL, 0x00ff01ff00ffff01ULL, 0x00ff01ff00ff0100ULL,
    0x00ff01ff0000ffffULL, 0x00ff01ff00000000ULL, 0x00ff01ff000001ffULL,
    0x00ff01ff0001ff00ULL, 0x00ff01ff000100ffULL, 0x00ff01ff00010001ULL,
    0x00ff01ff00010100ULL, 0x00ff01ff01ff0000ULL, 0x00ff01ff0100ff00ULL,
    0x00ff01ff010000ffULL, 0x00ff01ff01000001ULL, 0x00ff01ff01000100ULL,
    0x00ff01ff01010000ULL, 0x00ff0100ffffff00ULL, 0x00ff0100ffff0000ULL,
    0x00ff0100ffff0001ULL, 0x00ff0100ffff0101ULL, 0x00ff0100ff00ffffULL,
    0x00ff0100ff0000ffULL, 0x00ff0100ff000000ULL, 0x00ff0100ff0001ffULL,
    0x00ff0100ff01ff00ULL, 0x00ff0100ff0100ffULL, 0x00ff0100ff010001ULL,
    0x00ff010000ffffffULL, 0x00ff010000ff0000ULL, 0x00ff010000ff0101ULL,
    0x00ff01000000ff00ULL, 0x00ff01000000ff01ULL, 0x00ff0100000000ffULL,
    0x00ff010000000000ULL, 0x00ff010000000001ULL, 0x00ff010000000100ULL,
    0x00ff01000001ffffULL, 0x00ff01000001ff01ULL, 0x00ff010000010000ULL,
    0x00ff010000010001ULL, 0x00ff010000010101ULL, 0x00ff010001ff0001ULL,
    0x00ff010001ff0100ULL, 0x00ff01000100ff01ULL, 0x00ff010001000000ULL,
    0x00ff010001000001ULL, 0x00ff0100010001ffULL, 0x00ff01000101ff00ULL,
    0x00ff0100010100ffULL, 0x00ff010001010001ULL, 0x00ff010001010100ULL,
    0x00ff0101ff000001ULL, 0x00ff010100ff00ffULL, 0x00ff010100ff0001ULL,
    0x00ff010100ff0100ULL, 0x00ff010100000000ULL, 0x00ff0101000001ffULL,
    0x00ff010100000101ULL, 0x00ff0101000100ffULL, 0x00ff010100010100ULL,
    0x00ff0101010000ffULL, 0x00ff010101010000ULL, 0x0000ffffffffff00ULL,
    0x0000ffffffff00ffULL, 0x0000ffffffff0000ULL, 0x0000ffffffff0001ULL,
    0x0000ffffffff0100ULL, 0x0000ffffff00ff01ULL, 0x0000ffffff000000ULL,
    0x0000ffffff000101ULL, 0x0000ffffff01ff00ULL, 0x0000ffffff0100ffULL,
    0x0000ffffff010100ULL, 0x0000ffff00ffffffULL, 0x0000ffff00ff0000ULL,
    0x0000ffff00ff01ffULL, 0x0000ffff0000ff00ULL, 0x0000ffff000000ffULL,
    0x0000ffff00000000ULL, 0x0000ffff00000001ULL, 0x0000ffff00000100ULL,
    0x0000ffff00010000ULL, 0x0000ffff000101ffULL, 0x0000ffff01ff0001ULL,
    0x0000ffff01ff0100ULL, 0x0000ffff01000000ULL, 0x0000ffff010001ffULL,
    0x0000ffff0101ffffULL, 0x0000ffff0101ff00ULL, 0x0000ffff01010001ULL,
    0x0000ffff01010100ULL, 0x0000ff00ffff0000ULL, 0x0000ff00ffff01ffULL,
    0x0000ff00ffff0100ULL, 0x0000ff00ffff0101ULL, 0x0000ff00ff00ff00ULL,
    0x0000ff00ff0000ffULL, 0x0000ff00ff000000ULL, 0x0000ff00ff000001ULL,
    0x0000ff00ff0001ffULL, 0x0000ff00ff000100ULL, 0x0000ff00ff01ffffULL,
    0x0000ff00ff010000ULL, 0x0000ff00ff010001ULL, 0x0000ff00ff0101ffULL,
    0x0000ff00ff010101ULL, 0x0000ff0000ffff00ULL, 0x0000ff0000ff00ffULL,
    0x0000ff0000ff0000ULL, 0x0000ff0000ff0001ULL, 0x0000ff0000ff0100ULL,
    0x0000ff000000ffffULL, 0x0000ff000000ff00ULL, 0x0000ff000000ff01ULL,
    0x0000ff00000000ffULL, 0x0000ff0000000000ULL, 0x0000ff0000000001ULL,
    0x0000ff00000001ffULL, 0x0000ff0000000100ULL, 0x0000ff0000000101ULL,
    0x0000ff000001ff00ULL, 0x0000ff00000100ffULL, 0x0000ff0000010000ULL,
    0x0000ff0000010001ULL, 0x0000ff0000010100ULL, 0x0000ff0001ffff01ULL,
    0x0000ff0001ff0000ULL, 0x0000ff000100ff00ULL, 0x0000ff00010000ffULL,
    0x0000ff0001000000ULL, 0x0000ff0001000001ULL, 0x0000ff0001000100ULL,
    0x0000ff000101ffffULL, 0x0000ff0001010000ULL, 0x0000ff0001010101ULL,
    0x0000ff01ffffff00ULL, 0x0000ff01ffff0001ULL, 0x0000ff01ff00ff01ULL,
    0x0000ff01ff000000ULL, 0x0000ff01ff000101ULL, 0x0000ff01ff01ff00ULL,
    0x0000ff01ff0100ffULL, 0x0000ff0100ffff01ULL, 0x0000ff0100ff0000ULL,
    0x0000ff0100ff0101ULL, 0x0000ff010000ff00ULL, 0x0000ff01000000ffULL,
    0x0000ff0100000000ULL, 0x0000ff0100000001ULL, 0x0000ff0100000100ULL,
    0x0000ff010001ff01ULL, 0x0000ff0100010000ULL, 0x0000ff0101ff0000ULL,
    0x0000ff010100ffffULL, 0x0000ff010100ff01ULL, 0x0000ff0101000000ULL,
    0x0000ff0101000100ULL, 0x0000ff0101000101ULL, 0x0000ff01010100ffULL,
    0x000000ffffff00ffULL, 0x000000ffffff0000ULL, 0x000000ffff00ff00ULL,
    0x000000ffff0000ffULL, 0x000000ffff000000ULL, 0x000000ffff000001ULL,
    0x000000ffff0001ffULL, 0x000000ffff000100ULL, 0x000000ffff01ff00ULL,
    0x000000ffff010000ULL, 0x000000ffff0101ffULL, 0x000000ffff010101ULL,
    0x000000ff00ffff00ULL, 0x000000ff00ff00ffULL, 0x000000ff00ff0000ULL,
    0x000000ff00ff0001ULL, 0x000000ff00ff0100ULL, 0x000000ff00ff0101ULL,
    0x000000ff0000ffffULL, 0x000000ff0000ff00ULL, 0x000000ff000000ffULL,
    0x000000ff00000000ULL, 0x000000ff00000001ULL, 0x000000ff000001ffULL,
    0x000000ff00000100ULL, 0x000000ff00000101ULL, 0x000000ff0001ff00ULL,
    0x000000ff0001ff01ULL, 0x000000ff000100ffULL, 0x000000ff00010000ULL,
    0x000000ff00010001ULL, 0x000000ff00010100ULL, 0x000000ff01ffffffULL,
    0x000000ff01ff01ffULL, 0x000000ff01ff0101ULL, 0x000000ff0100ff00ULL,
    0x000000ff010000ffULL, 0x000000ff01000000ULL, 0x000000ff01000001ULL,
    0x000000ff01000100ULL, 0x000000ff0101ff00ULL, 0x000000ff010100ffULL,
    0x000000ff01010000ULL, 0x000000ff01010101ULL, 0x00000000ffffff00ULL,
    0x00000000ffffff01ULL, 0x00000000ffff00ffULL, 0x00000000ffff0000ULL,
    0x00000000ffff0001ULL, 0x00000000ffff0100ULL, 0x00000000ff00ffffULL,
    0x00000000ff00ff00ULL, 0x00000000ff00ff01ULL, 0x00000000ff0000ffULL,
    0x00000000ff000000ULL, 0x00000000ff000001ULL, 0x00000000ff000100ULL,
    0x00000000ff000101ULL, 0x00000000ff01ff00ULL, 0x00000000ff0100ffULL,
    0x00000000ff010000ULL, 0x00000000ff010001ULL, 0x00000000ff010100ULL,
    0x0000000000ffffffULL, 0x0000000000ffff00ULL, 0x0000000000ffff01ULL,
    0x0000000000ff00ffULL, 0x0000000000ff0000ULL, 0x0000000000ff0001ULL,
    0x0000000000ff01ffULL, 0x0000000000ff0100ULL, 0x000000000000ffffULL,
    0x000000000000ff00ULL, 0x000000000000ff01ULL, 0x00000000000000ffULL,
    0x0000000000000000ULL, 0x0000000000000001ULL, 0x00000000000001ffULL,
    0x0000000000000100ULL, 0x0000000000000101ULL, 0x000000000001ffffULL,
    0x000000000001ff00ULL, 0x00000000000100ffULL, 0x0000000000010000ULL,
    0x0000000000010001ULL, 0x00000000000101ffULL, 0x0000000000010100ULL,
    0x0000000000010101ULL, 0x0000000001ffff00ULL, 0x0000000001ff00ffULL,
    0x0000000001ff0000ULL, 0x0000000001ff0100ULL, 0x0000000001ff0101ULL,
    0x000000000100ffffULL, 0x000000000100ff00ULL, 0x00000000010000ffULL,
    0x0000000001000000ULL, 0x0000000001000001ULL, 0x00000000010001ffULL,
    0x0000000001000100ULL, 0x000000000101ff00ULL, 0x00000000010100ffULL,
    0x0000000001010000ULL, 0x0000000001010001ULL, 0x0000000001010100ULL,
    0x00000001ffffffffULL, 0x00000001ffffff00ULL, 0x00000001ffffff01ULL,
    0x00000001ffff00ffULL, 0x00000001ffff0001ULL, 0x00000001ffff01ffULL,
    0x00000001ffff0100ULL, 0x00000001ff00ff00ULL, 0x00000001ff0000ffULL,
    0x00000001ff000000ULL, 0x00000001ff0001ffULL, 0x00000001ff000100ULL,
    0x00000001ff01ffffULL, 0x00000001ff01ff00ULL, 0x00000001ff01ff01ULL,
    0x00000001ff0100ffULL, 0x00000001ff010000ULL, 0x00000001ff010001ULL,
    0x00000001ff0101ffULL, 0x00000001ff010100ULL, 0x0000000100ffff00ULL,
    0x0000000100ff0000ULL, 0x0000000100ff0001ULL, 0x0000000100ff01ffULL,
    0x0000000100ff0100ULL, 0x0000000100ff0101ULL, 0x000000010000ffffULL,
    0x000000010000ff00ULL, 0x000000010000ff01ULL, 0x00000001000000ffULL,
    0x0000000100000000ULL, 0x0000000100000001ULL, 0x00000001000001ffULL,
    0x0000000100000100ULL, 0x0000000100000101ULL, 0x000000010001ff00ULL,
    0x00000001000100ffULL, 0x0000000100010000ULL, 0x0000000100010100ULL,
    0x0000000101ffff01ULL, 0x0000000101ff0000ULL, 0x0000000101ff0001ULL,
    0x0000000101ff01ffULL, 0x0000000101ff0100ULL, 0x0000000101ff0101ULL,
    0x000000010100ff00ULL, 0x0000000101000000ULL, 0x0000000101000101ULL,
    0x000000010101ff01ULL, 0x0000000101010000ULL, 0x0000000101010001ULL,
    0x00000001010101ffULL, 0x0000000101010100ULL, 0x000001ffffff00ffULL,
    0x000001ffffff0000ULL, 0x000001ffffff0001ULL, 0x000001ffffff0100ULL,
    0x000001ffff00ffffULL, 0x000001ffff000000ULL, 0x000001ffff0001ffULL,
    0x000001ffff01ff00ULL, 0x000001ffff010101ULL, 0x000001ff00ff0000ULL,
    0x000001ff00ff01ffULL, 0x000001ff00ff0101ULL, 0x000001ff0000ff00ULL,
    0x000001ff000000ffULL, 0x000001ff00000000ULL, 0x000001ff00000001ULL,
    0x000001ff000001ffULL, 0x000001ff00000100ULL, 0x000001ff0001ffffULL,
    0x000001ff0001ff01ULL, 0x000001ff000100ffULL, 0x000001ff00010000ULL,
    0x000001ff01ffff01ULL, 0x000001ff01ff0100ULL, 0x000001ff0100ffffULL,
    0x000001ff0100ff01ULL, 0x000001ff01000000ULL, 0x000001ff010001ffULL,
    0x000001ff0101ff00ULL, 0x000001ff01010100ULL, 0x00000100ffffff00ULL,
    0x00000100ffffff01ULL, 0x00000100ffff0000ULL, 0x00000100ffff0101ULL,
    0x00000100ff00ff00ULL, 0x00000100ff0000ffULL, 0x00000100ff000000ULL,
    0x00000100ff000001ULL, 0x00000100ff000100ULL, 0x00000100ff010000ULL,
    0x0000010000ffff00ULL, 0x0000010000ff00ffULL, 0x0000010000ff0000ULL,
    0x0000010000ff0001ULL, 0x0000010000ff0100ULL, 0x000001000000ffffULL,
    0x000001000000ff00ULL, 0x000001000000ff01ULL, 0x00000100000000ffULL,
    0x0000010000000000ULL, 0x0000010000000001ULL, 0x00000100000001ffULL,
    0x0000010000000100ULL, 0x0000010000000101ULL, 0x000001000001ff00ULL,
    0x00000100000100ffULL, 0x0000010000010000ULL, 0x0000010000010001ULL,
    0x0000010000010100ULL, 0x0000010001ffff00ULL, 0x0000010001ff0000ULL,
    0x0000010001ff0100ULL, 0x000001000100ff00ULL, 0x00000100010000ffULL,
    0x0000010001000000ULL, 0x0000010001000001ULL, 0x00000100010001ffULL,
    0x0000010001000100ULL, 0x0000010001010000ULL, 0x00000101ffff00ffULL,
    0x00000101ffff01ffULL, 0x00000101ff000000ULL, 0x00000101ff000101ULL,
    0x00000101ff01ffffULL, 0x00000101ff010000ULL, 0x00000101ff010001ULL,
    0x00000101ff010100ULL, 0x0000010100ff0000ULL, 0x0000010100ff01ffULL,
    0x0000010100ff0100ULL, 0x000001010000ff00ULL, 0x0000010100000000ULL,
    0x0000010100000001ULL, 0x00000101000001ffULL, 0x0000010100000100ULL,
    0x000001010001ff01ULL, 0x0000010100010000ULL, 0x00000101000101ffULL,
    0x0000010100010101ULL, 0x0000010101ffff00ULL, 0x0000010101ff0101ULL,
    0x000001010100ff01ULL, 0x0000010101000000ULL, 0x0000010101000001ULL,
    0x00000101010001ffULL, 0x0000010101000101ULL, 0x000001010101ff00ULL,
    0x0001ffffffff0000ULL, 0x0001ffffff0000ffULL, 0x0001ffffff000001ULL,
    0x0001ffffff000100ULL, 0x0001ffffff010000ULL, 0x0001ffff00ff00ffULL,
    0x0001ffff0000ffffULL, 0x0001ffff00000000ULL, 0x0001ffff00000001ULL,
    0x0001ffff000001ffULL, 0x0001ffff00000101ULL, 0x0001ffff0001ff00ULL,
    0x0001ffff000100ffULL, 0x0001ffff00010001ULL, 0x0001ffff00010100ULL,
    0x0001ffff01ffff00ULL, 0x0001ffff01000001ULL, 0x0001ffff01010000ULL,
    0x0001ff00ffffff00ULL, 0x0001ff00ffff00ffULL, 0x0001ff00ffff0001ULL,
    0x0001ff00ffff0100ULL, 0x0001ff00ff00ff01ULL, 0x0001ff00ff000000ULL,
    0x0001ff00ff01ff00ULL, 0x0001ff00ff01ff01ULL, 0x0001ff00ff010001ULL,
    0x0001ff00ff010100ULL, 0x0001ff0000ff0000ULL, 0x0001ff0000ff0100ULL,
    0x0001ff000000ff00ULL, 0x0001ff0000000000ULL, 0x0001ff0000000001ULL,
    0x0001ff0000000100ULL, 0x0001ff0000010000ULL, 0x0001ff0000010001ULL,
    0x0001ff0000010101ULL, 0x0001ff0001ff00ffULL, 0x0001ff0001ff0101ULL,
    0x0001ff000100ff01ULL, 0x0001ff0001000000ULL, 0x0001ff000101ff00ULL,
    0x0001ff0001010001ULL, 0x0001ff0001010100ULL, 0x0001ff01ff00ff00ULL,
    0x0001ff01ff000001ULL, 0x0001ff01ff000100ULL, 0x0001ff0100ffffffULL,
    0x0001ff0100ffff00ULL, 0x0001ff0100ff0001ULL, 0x0001ff0100000000ULL,
    0x0001ff0100000001ULL, 0x0001ff01000001ffULL, 0x0001ff010001ffffULL,
    0x0001ff0101ff0000ULL, 0x0001ff010100ff00ULL, 0x0001ff0101000001ULL,
    0x0001ff0101010000ULL, 0x000100ffff00ff00ULL, 0x000100ffff00ff01ULL,
    0x000100ffff000000ULL, 0x000100ffff000001ULL, 0x000100ffff000101ULL,
    0x000100ffff01ff00ULL, 0x000100ffff010001ULL, 0x000100ffff010100ULL,
    0x000100ff00ffffffULL, 0x000100ff00ffff01ULL, 0x000100ff00ff0000ULL,
    0x000100ff00ff01ffULL, 0x000100ff00ff0101ULL, 0x000100ff0000ff00ULL,
    0x000100ff000000ffULL, 0x000100ff00000000ULL, 0x000100ff00000001ULL,
    0x000100ff00000100ULL, 0x000100ff00000101ULL, 0x000100ff0001ffffULL,
    0x000100ff0001ff01ULL, 0x000100ff00010000ULL, 0x000100ff01ff00ffULL,
    0x000100ff01ff0000ULL, 0x000100ff01ff0100ULL, 0x000100ff0100ffffULL,
    0x000100ff0100ff01ULL, 0x000100ff010000ffULL, 0x000100ff01000000ULL,
    0x000100ff01000001ULL, 0x000100ff010001ffULL, 0x000100ff01000101ULL,
    0x000100ff0101ff00ULL, 0x000100ff010100ffULL, 0x000100ff01010100ULL,
    0x00010000ffff0000ULL, 0x00010000ffff01ffULL, 0x00010000ffff0101ULL,
    0x00010000ff00ff00ULL, 0x00010000ff000000ULL, 0x00010000ff000001ULL,
    0x00010000ff000100ULL, 0x0001000000ff00ffULL, 0x0001000000ff0000ULL,
    0x0001000000ff0001ULL, 0x0001000000ff0100ULL, 0x000100000000ffffULL,
    0x000100000000ff00ULL, 0x00010000000000ffULL, 0x0001000000000000ULL,
    0x0001000000000001ULL, 0x0001000000000100ULL, 0x000100000001ff00ULL,
    0x00010000000100ffULL, 0x0001000000010000ULL, 0x0001000000010001ULL,
    0x0001000000010100ULL, 0x0001000001ff0001ULL, 0x0001000001ff0100ULL,
    0x0001000001ff0101ULL, 0x000100000100ff00ULL, 0x0001000001000000ULL,
    0x0001000001000001ULL, 0x0001000001000100ULL, 0x0001000001000101ULL,
    0x000100000101ff01ULL, 0x0001000001010000ULL, 0x0001000001010001ULL,
    0x00010000010101ffULL, 0x00010001ffffff01ULL, 0x00010001ffff0100ULL,
    0x00010001ff000000ULL, 0x00010001ff01ffffULL, 0x00010001ff010001ULL,
    0x00010001ff0101ffULL, 0x00010001ff010100ULL, 0x0001000100ffffffULL,
    0x0001000100ff0000ULL, 0x0001000100ff01ffULL, 0x0001000100ff0101ULL,
    0x000100010000ff00ULL, 0x00010001000000ffULL, 0x0001000100000000ULL,
    0x0001000100000001ULL, 0x00010001000001ffULL, 0x0001000100000101ULL,
    0x000100010001ffffULL, 0x0001000100010000ULL, 0x00010001000101ffULL,
    0x0001000101ffffffULL, 0x0001000101ffff01ULL, 0x0001000101ff0000ULL,
    0x0001000101ff0101ULL, 0x00010001010000ffULL, 0x0001000101000001ULL,
    0x00010001010001ffULL, 0x0001000101000100ULL, 0x000100010101ffffULL,
    0x00010001010100ffULL, 0x0001000101010001ULL, 0x0001000101010101ULL,
    0x000101ffff000001ULL, 0x000101ffff000100ULL, 0x000101ffff010000ULL,
    0x000101ff00ffff00ULL, 0x000101ff0000ff01ULL, 0x000101ff00000000ULL,
    0x000101ff00000101ULL, 0x000101ff0001ff00ULL, 0x000101ff00010100ULL,
    0x000101ff01ff0000ULL, 0x000101ff0100ff00ULL, 0x000101ff010001ffULL,
    0x000101ff01010001ULL, 0x00010100ffffff00ULL, 0x00010100ffff00ffULL,
    0x00010100ff00ffffULL, 0x00010100ff000000ULL, 0x00010100ff01ff00ULL,
    0x00010100ff0100ffULL, 0x00010100ff010001ULL, 0x00010100ff010100ULL,
    0x0001010000ffffffULL, 0x0001010000ffff00ULL, 0x0001010000ff0000ULL,
    0x0001010000ff0001ULL, 0x0001010000ff01ffULL, 0x000101000000ff00ULL,
    0x00010100000000ffULL, 0x0001010000000000ULL, 0x0001010000000001ULL,
    0x0001010000000100ULL, 0x000101000001ffffULL, 0x0001010000010000ULL,
    0x0001010000010101ULL, 0x0001010001ffff01ULL, 0x0001010001ff00ffULL,
    0x0001010001ff0101ULL, 0x0001010001000000ULL, 0x000101000101ff00ULL,
    0x00010100010100ffULL, 0x0001010001010000ULL, 0x0001010001010100ULL,
    0x00010101ff00ff00ULL, 0x00010101ff000001ULL, 0x00010101ff0001ffULL,
    0x0001010100ffff00ULL, 0x0001010100ff00ffULL, 0x0001010100ff0100ULL,
    0x000101010000ffffULL, 0x0001010100000000ULL, 0x00010101000001ffULL,
    0x0001010100000101ULL, 0x00010101000100ffULL, 0x0001010100010000ULL,
    0x0001010100010100ULL, 0x0001010101ff0001ULL, 0x00010101010000ffULL,
    0x00010101010001ffULL, 0x0001010101000101ULL, 0x0001010101010001ULL,
    0x01ffffffffffffffULL, 0x01ffffffffffff01ULL, 0x01ffffffffff01ffULL,
    0x01ffffffffff0101ULL, 0x01ffffffff01ffffULL, 0x01ffffffff01ff01ULL,
    0x01ffffffff0101ffULL, 0x01ffffffff010101ULL, 0x01ffffff00ff0000ULL,
    0x01ffffff0000ffffULL, 0x01ffffff0000ff00ULL, 0x01ffffff000000ffULL,
    0x01ffffff00000001ULL, 0x01ffffff00000100ULL, 0x01ffffff00010000ULL,
    0x01ffffff01ffffffULL, 0x01ffffff01ffff01ULL, 0x01ffffff01ff01ffULL,
    0x01ffffff01ff0101ULL, 0x01ffffff01000000ULL, 0x01ffffff0101ffffULL,
    0x01ffffff0101ff01ULL, 0x01ffffff010101ffULL, 0x01ffffff01010101ULL,
    0x01ffff00ffff0000ULL, 0x01ffff00ff00ff00ULL, 0x01ffff00ff0000ffULL,
    0x01ffff00ff000001ULL, 0x01ffff00ff000100ULL, 0x01ffff00ff010000ULL,
    0x01ffff0000ffff00ULL, 0x01ffff0000ff00ffULL, 0x01ffff0000ff0100ULL,
    0x01ffff000000ffffULL, 0x01ffff000000ff01ULL, 0x01ffff0000000000ULL,
    0x01ffff0000000001ULL, 0x01ffff00000001ffULL, 0x01ffff0000000100ULL,
    0x01ffff00000100ffULL, 0x01ffff0000010001ULL, 0x01ffff0000010100ULL,
    0x01ffff0001ff0000ULL, 0x01ffff0001ff0100ULL, 0x01ffff00010000ffULL,
    0x01ffff0001000001ULL, 0x01ffff0001000100ULL, 0x01ffff0001010000ULL,
    0x01ffff01ffffffffULL, 0x01ffff01ffffff01ULL, 0x01ffff01ffff01ffULL,
    0x01ffff01ffff0101ULL, 0x01ffff01ff000000ULL, 0x01ffff01ff01ffffULL,
    0x01ffff01ff01ff01ULL, 0x01ffff01ff0101ffULL, 0x01ffff01ff010101ULL,
    0x01ffff010000ff00ULL, 0x01ffff01000000ffULL, 0x01ffff0100000100ULL,
    0x01ffff0100010000ULL, 0x01ffff0101ffffffULL, 0x01ffff0101ffff01ULL,
    0x01ffff0101ff01ffULL, 0x01ffff0101ff0101ULL, 0x01ffff0101000000ULL,
    0x01ffff010101ffffULL, 0x01ffff010101ff01ULL, 0x01ffff01010101ffULL,
    0x01ffff0101010101ULL, 0x01ff00ffff0000ffULL, 0x01ff00ffff000100ULL,
    0x01ff00ff00ffff00ULL, 0x01ff00ff00ff00ffULL, 0x01ff00ff0000ff00ULL,
    0x01ff00ff00000000ULL, 0x01ff00ff00000101ULL, 0x01ff00ff0001ff00ULL,
    0x01ff00ff000100ffULL, 0x01ff00ff00010100ULL, 0x01ff00ff010000ffULL,
    0x01ff00ff01000100ULL, 0x01ff0000ffffff00ULL, 0x01ff0000ffff0100ULL,
    0x01ff0000ff00ff01ULL, 0x01ff0000ff000000ULL, 0x01ff0000ff000101ULL,
    0x01ff0000ff010001ULL, 0x01ff0000ff010100ULL, 0x01ff000000ffffffULL,
    0x01ff000000ffff00ULL, 0x01ff000000ff0000ULL, 0x01ff000000ff01ffULL,
    0x01ff00000000ff00ULL, 0x01ff0000000000ffULL, 0x01ff000000000000ULL,
    0x01ff000000000001ULL, 0x01ff000000000100ULL, 0x01ff000000000101ULL,
    0x01ff000000010000ULL, 0x01ff000000010001ULL, 0x01ff0000000101ffULL,
    0x01ff000000010101ULL, 0x01ff000001ffff00ULL, 0x01ff000001ff00ffULL,
    0x01ff000001ff0001ULL, 0x01ff000001ff0100ULL, 0x01ff00000100ffffULL,
    0x01ff00000100ff01ULL, 0x01ff000001000000ULL, 0x01ff0000010001ffULL,
    0x01ff000001010001ULL, 0x01ff0001ff00ff00ULL, 0x01ff0001ff000001ULL,
    0x01ff0001ff000100ULL, 0x01ff0001ff010000ULL, 0x01ff000100ffff00ULL,
    0x01ff000100ff00ffULL, 0x01ff000100ff0100ULL, 0x01ff000100ff0101ULL,
    0x01ff00010000ffffULL, 0x01ff000100000000ULL, 0x01ff000100000100ULL,
    0x01ff000100000101ULL, 0x01ff00010001ff00ULL, 0x01ff000100010001ULL,
    0x01ff000100010101ULL, 0x01ff000101ff0000ULL, 0x01ff00010100ff00ULL,
    0x01ff000101000101ULL, 0x01ff0001010100ffULL, 0x01ff01ffffffffffULL,
    0x01ff01ffffffff01ULL, 0x01ff01ffffff01ffULL, 0x01ff01ffffff0101ULL,
    0x01ff01ffff000000ULL, 0x01ff01ffff01ffffULL, 0x01ff01ffff01ff01ULL,
    0x01ff01ffff0101ffULL, 0x01ff01ffff010101ULL, 0x01ff01ff00ffff00ULL,
    0x01ff01ff00ff0000ULL, 0x01ff01ff0000ff00ULL, 0x01ff01ff000000ffULL,
    0x01ff01ff00000100ULL, 0x01ff01ff00010000ULL, 0x01ff01ff00010100ULL,
    0x01ff01ff01ffffffULL, 0x01ff01ff01ffff01ULL, 0x01ff01ff01ff01ffULL,
    0x01ff01ff01ff0101ULL, 0x01ff01ff01000000ULL, 0x01ff01ff0101ffffULL,
    0x01ff01ff0101ff01ULL, 0x01ff01ff010101ffULL, 0x01ff01ff01010101ULL,
    0x01ff0100ffff0000ULL, 0x01ff0100ffff0001ULL, 0x01ff0100ff00ff00ULL,
    0x01ff0100ff0000ffULL, 0x01ff0100ff000001ULL, 0x01ff0100ff010000ULL,
    0x01ff010000ffff00ULL, 0x01ff010000ff00ffULL, 0x01ff010000ff0001ULL,
    0x01ff010000ff0100ULL, 0x01ff01000000ffffULL, 0x01ff01000000ff01ULL,
    0x01ff010000000000ULL, 0x01ff010000000101ULL, 0x01ff01000001ff00ULL,
    0x01ff0100000100ffULL, 0x01ff010001ff0000ULL, 0x01ff010001000001ULL,
    0x01ff010001000100ULL, 0x01ff010001010000ULL, 0x01ff0101ffffffffULL,
    0x01ff0101ffffff01ULL, 0x01ff0101ffff01ffULL, 0x01ff0101ffff0101ULL,
    0x01ff0101ff000000ULL, 0x01ff0101ff01ffffULL, 0x01ff0101ff01ff01ULL,
    0x01ff0101ff0101ffULL, 0x01ff0101ff010101ULL, 0x01ff010100ff0000ULL,
    0x01ff01010000ff00ULL, 0x01ff0101000000ffULL, 0x01ff010100000001ULL,
    0x01ff010101ffffffULL, 0x01ff010101ffff01ULL, 0x01ff010101ff01ffULL,
    0x01ff010101ff0101ULL, 0x01ff010101000000ULL, 0x01ff01010101ffffULL,
    0x01ff01010101ff01ULL, 0x01ff0101010101ffULL, 0x01ff010101010101ULL,
    0x0100ffffffff0000ULL, 0x0100ffffff00ff00ULL, 0x0100ffffff000001ULL,
    0x0100ffffff0001ffULL, 0x0100ffffff000100ULL, 0x0100ffffff010000ULL,
    0x0100ffff00ffff00ULL, 0x0100ffff00ff0001ULL, 0x0100ffff00ff0100ULL,
    0x0100ffff00000000ULL, 0x0100ffff000001ffULL, 0x0100ffff00000101ULL,
    0x0100ffff00010100ULL, 0x0100ffff00010101ULL, 0x0100ffff01ff0000ULL,
    0x0100ffff0100ff00ULL, 0x0100ffff010000ffULL, 0x0100ffff01000001ULL,
    0x0100ffff01000100ULL, 0x0100ffff01010000ULL, 0x0100ff00ffffff00ULL,
    0x0100ff00ffff00ffULL, 0x0100ff00ffff0001ULL, 0x0100ff00ffff0100ULL,
    0x0100ff00ff00ffffULL, 0x0100ff00ff000000ULL, 0x0100ff00ff0001ffULL,
    0x0100ff00ff000101ULL, 0x0100ff00ff01ff00ULL, 0x0100ff00ff0100ffULL,
    0x0100ff00ff010001ULL, 0x0100ff00ff010100ULL, 0x0100ff0000ffffffULL,
    0x0100ff0000ff0000ULL, 0x0100ff000000ffffULL, 0x0100ff000000ff00ULL,
    0x0100ff00000000ffULL, 0x0100ff0000000000ULL, 0x0100ff0000000001ULL,
    0x0100ff0000000100ULL, 0x0100ff000001ff01ULL, 0x0100ff0000010000ULL,
    0x0100ff0001ff00ffULL, 0x0100ff0001ff0001ULL, 0x0100ff000100ff01ULL,
    0x0100ff0001000000ULL, 0x0100ff00010001ffULL, 0x0100ff000101ff00ULL,
    0x0100ff00010100ffULL, 0x0100ff0001010001ULL, 0x0100ff0001010100ULL,
    0x0100ff01ffff0000ULL, 0x0100ff01ff00ff00ULL, 0x0100ff01ff0000ffULL,
    0x0100ff01ff000100ULL, 0x0100ff01ff010000ULL, 0x0100ff0100ff00ffULL,
    0x0100ff0100ff0001ULL, 0x0100ff0100ff0100ULL, 0x0100ff010000ffffULL,
    0x0100ff010000ff01ULL, 0x0100ff0100000000ULL, 0x0100ff01000001ffULL,
    0x0100ff0100010001ULL, 0x0100ff0100010100ULL, 0x0100ff0101ff0000ULL,
    0x0100ff01010000ffULL, 0x0100ff0101000001ULL, 0x0100ff0101010100ULL,
    0x010000ffffffff00ULL, 0x010000ffffff00ffULL, 0x010000ffffff0001ULL,
    0x010000ffff00ffffULL, 0x010000ffff000000ULL, 0x010000ffff0001ffULL,
    0x010000ffff010001ULL, 0x010000ff00ffffffULL, 0x010000ff00ff0101ULL,
    0x010000ff0000ff00ULL, 0x010000ff000000ffULL, 0x010000ff00000000ULL,
    0x010000ff00000001ULL, 0x010000ff000001ffULL, 0x010000ff00000100ULL,
    0x010000ff0001ffffULL, 0x010000ff0001ff00ULL, 0x010000ff0001ff01ULL,
    0x010000ff00010000ULL, 0x010000ff01ff00ffULL, 0x010000ff01ff0001ULL,
    0x010000ff0100ff01ULL, 0x010000ff010000ffULL, 0x010000ff01000000ULL,
    0x010000ff010001ffULL, 0x010000ff0101ff00ULL, 0x010000ff01010100ULL,
    0x01000000ffffffffULL, 0x01000000ffff0000ULL, 0x01000000ffff01ffULL,
    0x01000000ffff0101ULL, 0x01000000ff00ffffULL, 0x01000000ff00ff00ULL,
    0x01000000ff0000ffULL, 0x01000000ff000000ULL, 0x01000000ff000001ULL,
    0x01000000ff000100ULL, 0x01000000ff01ff00ULL, 0x01000000ff010000ULL,
    0x01000000ff010100ULL, 0x01000000ff010101ULL, 0x0100000000ffff00ULL,
    0x0100000000ff00ffULL, 0x0100000000ff0000ULL, 0x0100000000ff0001ULL,
    0x0100000000ff0100ULL, 0x010000000000ffffULL, 0x010000000000ff00ULL,
    0x010000000000ff01ULL, 0x01000000000000ffULL, 0x0100000000000000ULL,
    0x0100000000000001ULL, 0x01000000000001ffULL, 0x0100000000000100ULL,
    0x0100000000000101ULL, 0x010000000001ff00ULL, 0x01000000000100ffULL,
    0x0100000000010000ULL, 0x0100000000010001ULL, 0x0100000000010100ULL,
    0x0100000001ffff00ULL, 0x0100000001ff0000ULL, 0x0100000001ff01ffULL,
    0x010000000100ff00ULL, 0x010000000100ff01ULL, 0x01000000010000ffULL,
    0x0100000001000000ULL, 0x0100000001000001ULL, 0x0100000001000100ULL,
    0x0100000001000101ULL, 0x010000000101ffffULL, 0x010000000101ff01ULL,
    0x0100000001010000ULL, 0x01000000010101ffULL, 0x0100000001010101ULL,
    0x01000001ffffff00ULL, 0x01000001ffff00ffULL, 0x01000001ff00ffffULL,
    0x01000001ff000000ULL, 0x01000001ff000100ULL, 0x01000001ff01ffffULL,
    0x01000001ff010001ULL, 0x01000001ff010100ULL, 0x0100000100ff0000ULL,
    0x0100000100ff01ffULL, 0x0100000100ff0100ULL, 0x010000010000ff00ULL,
    0x010000010000ff01ULL, 0x0100000100000000ULL, 0x0100000100000001ULL,
    0x0100000100000100ULL, 0x0100000100010000ULL, 0x01000001000101ffULL,
    0x0100000101ffff01ULL, 0x0100000101ff00ffULL, 0x0100000101ff0100ULL,
    0x0100000101ff0101ULL, 0x010000010100ff01ULL, 0x01000001010000ffULL,
    0x0100000101000000ULL, 0x01000001010100ffULL, 0x0100000101010001ULL,
    0x0100000101010100ULL, 0x010001ffffff0000ULL, 0x010001ffff000001ULL,
    0x010001ffff000100ULL, 0x010001ffff010000ULL, 0x010001ff00ffff00ULL,
    0x010001ff00ff0001ULL, 0x010001ff0000ffffULL, 0x010001ff0000ff01ULL,
    0x010001ff00000000ULL, 0x010001ff00000001ULL, 0x010001ff00000101ULL,
    0x010001ff000100ffULL, 0x010001ff00010000ULL, 0x010001ff01ff0000ULL,
    0x010001ff0100ff00ULL, 0x010001ff01000001ULL, 0x010001ff01000100ULL,
    0x010001ff01010000ULL, 0x01000100ffff00ffULL, 0x01000100ffff0001ULL,
    0x01000100ffff0100ULL, 0x01000100ff00ffffULL, 0x01000100ff00ff01ULL,
    0x01000100ff000000ULL, 0x01000100ff0001ffULL, 0x01000100ff000101ULL,
    0x01000100ff01ffffULL, 0x01000100ff01ff00ULL, 0x01000100ff0100ffULL,
    0x01000100ff010001ULL, 0x0100010000ffffffULL, 0x0100010000ffff01ULL,
    0x0100010000ff0000ULL, 0x0100010000ff01ffULL, 0x0100010000ff0101ULL,
    0x010001000000ff00ULL, 0x01000100000000ffULL, 0x0100010000000000ULL,
    0x0100010000000001ULL, 0x0100010000000100ULL, 0x010001000001ff01ULL,
    0x0100010000010000ULL, 0x0100010000010001ULL, 0x0100010000010101ULL,
    0x0100010001ffff00ULL, 0x0100010001ff00ffULL, 0x010001000100ffffULL,
    0x010001000100ff01ULL, 0x0100010001000000ULL, 0x0100010001000101ULL,
    0x010001000101ff00ULL, 0x0100010001010001ULL, 0x01000101ffff0000ULL,
    0x01000101ff000000ULL, 0x01000101ff010000ULL, 0x0100010100ff00ffULL,
    0x0100010100ff0001ULL, 0x0100010100ff0100ULL, 0x010001010000ffffULL,
    0x0100010100000000ULL, 0x01000101000001ffULL, 0x010001010001ff00ULL,
    0x0100010101ff0000ULL, 0x010001010100ff00ULL, 0x01000101010000ffULL,
    0x0100010101000000ULL, 0x0100010101000001ULL, 0x0101ffffffffffffULL,
    0x0101ffffffffff01ULL, 0x0101ffffffff01ffULL, 0x0101ffffffff0101ULL,
    0x0101ffffff000000ULL, 0x0101ffffff01ffffULL, 0x0101ffffff01ff01ULL,
    0x0101ffffff0101ffULL, 0x0101ffffff010101ULL, 0x0101ffff00ff0000ULL,
    0x0101ffff0000ff00ULL, 0x0101ffff000000ffULL, 0x0101ffff00000001ULL,
    0x0101ffff00000100ULL, 0x0101ffff01ffffffULL, 0x0101ffff01ffff01ULL,
    0x0101ffff01ff01ffULL, 0x0101ffff01ff0101ULL, 0x0101ffff01000000ULL,
    0x0101ffff0101ffffULL, 0x0101ffff0101ff01ULL, 0x0101ffff010101ffULL,
    0x0101ffff01010101ULL, 0x0101ff00ffff0000ULL, 0x0101ff00ffff0100ULL,
    0x0101ff00ff00ff00ULL, 0x0101ff00ff0000ffULL, 0x0101ff00ff000001ULL,
    0x0101ff00ff000100ULL, 0x0101ff00ff000101ULL, 0x0101ff0000ff0001ULL,
    0x0101ff0000ff0100ULL, 0x0101ff000000ff00ULL, 0x0101ff0000000000ULL,
    0x0101ff00000001ffULL, 0x0101ff0000000101ULL, 0x0101ff000001ff00ULL,
    0x0101ff00000100ffULL, 0x0101ff0001ff0000ULL, 0x0101ff000100ffffULL,
    0x0101ff000100ff01ULL, 0x0101ff0001000001ULL, 0x0101ff0001000100ULL,
    0x0101ff01ffffff01ULL, 0x0101ff01ffff01ffULL, 0x0101ff01ffff0101ULL,
    0x0101ff01ff00ffffULL, 0x0101ff01ff000100ULL, 0x0101ff01ff01ff01ULL,
    0x0101ff01ff0101ffULL, 0x0101ff01ff010101ULL, 0x0101ff0100ff0000ULL,
    0x0101ff010000ff00ULL, 0x0101ff0100000001ULL, 0x0101ff0100000100ULL,
    0x0101ff0100010000ULL, 0x0101ff0101ffffffULL, 0x0101ff0101ffff01ULL,
    0x0101ff0101ff01ffULL, 0x0101ff0101ff0101ULL, 0x0101ff0101000000ULL,
    0x0101ff010101ffffULL, 0x0101ff010101ff01ULL, 0x0101ff01010101ffULL,
    0x0101ff0101010101ULL, 0x010100ffff000100ULL, 0x010100ffff010000ULL,
    0x010100ff00ffff00ULL, 0x010100ff00ff00ffULL, 0x010100ff0000ffffULL,
    0x010100ff000000ffULL, 0x010100ff00000000ULL, 0x010100ff000001ffULL,
    0x010100ff00000101ULL, 0x010100ff0001ff00ULL, 0x010100ff00010000ULL,
    0x010100ff00010001ULL, 0x010100ff000101ffULL, 0x010100ff00010100ULL,
    0x010100ff01ff0000ULL, 0x01010000ffff0001ULL, 0x01010000ffff0100ULL,
    0x01010000ff00ffffULL, 0x01010000ff00ff01ULL, 0x01010000ff000000ULL,
    0x01010000ff0001ffULL, 0x01010000ff010001ULL, 0x01010000ff010100ULL,
    0x0101000000ffff01ULL, 0x0101000000ff0000ULL, 0x010100000000ff00ULL,
    0x01010000000000ffULL, 0x0101000000000000ULL, 0x0101000000000001ULL,
    0x0101000000000100ULL, 0x0101000000010000ULL, 0x0101000000010101ULL,
    0x0101000001ffff00ULL, 0x0101000001ff00ffULL, 0x0101000001ff0000ULL,
    0x0101000001ff0001ULL, 0x0101000001ff0100ULL, 0x010100000100ff01ULL,
    0x0101000001000000ULL, 0x01010000010001ffULL, 0x01010001ffff0000ULL,
    0x01010001ff00ff00ULL, 0x01010001ff000001ULL, 0x01010001ff000101ULL,
    0x01010001ff01ff00ULL, 0x01010001ff010000ULL, 0x0101000100ff00ffULL,
    0x0101000100ff0001ULL, 0x0101000100ff0101ULL, 0x010100010000ff01ULL,
    0x0101000100000000ULL, 0x0101000100000001ULL, 0x01010001000001ffULL,
    0x010100010001ffffULL, 0x010100010001ff01ULL, 0x0101000101ff0001ULL,
    0x010100010100ffffULL, 0x0101000101000000ULL, 0x0101000101000001ULL,
    0x0101000101000100ULL, 0x010100010101ff00ULL, 0x01010001010100ffULL,
    0x0101000101010001ULL, 0x010101ffffffffffULL, 0x010101ffffffff01ULL,
    0x010101ffffff01ffULL, 0x010101ffffff0101ULL, 0x010101ffff01ffffULL,
    0x010101ffff01ff01ULL, 0x010101ffff0101ffULL, 0x010101ffff010101ULL,
    0x010101ff0000ff00ULL, 0x010101ff000000ffULL, 0x010101ff00000001ULL,
    0x010101ff00000100ULL, 0x010101ff01ffffffULL, 0x010101ff01ffff01ULL,
    0x010101ff01ff01ffULL, 0x010101ff01ff0101ULL, 0x010101ff01000000ULL,
    0x010101ff0101ffffULL, 0x010101ff0101ff01ULL, 0x010101ff010101ffULL,
    0x010101ff01010101ULL, 0x01010100ffff0000ULL, 0x01010100ff0000ffULL,
    0x01010100ff000100ULL, 0x01010100ff01ff00ULL, 0x01010100ff010000ULL,
    0x0101010000ffff00ULL, 0x010101000000ffffULL, 0x0101010000000000ULL,
    0x0101010000000101ULL, 0x010101000001ff00ULL, 0x0101010000010001ULL,
    0x0101010000010100ULL, 0x010101000100ffffULL, 0x0101010001000001ULL,
    0x01010101ffffffffULL, 0x01010101ffffff01ULL, 0x01010101ffff01ffULL,
    0x01010101ffff0101ULL, 0x01010101ff01ffffULL, 0x01010101ff01ff01ULL,
    0x01010101ff0101ffULL, 0x01010101ff010101ULL, 0x010101010000ff00ULL,
    0x01010101000000ffULL, 0x0101010100000001ULL, 0x0101010101ffffffULL,
    0x0101010101ffff01ULL, 0x0101010101ff01ffULL, 0x0101010101ff0101ULL,
    0x0101010101000000ULL, 0x010101010101ffffULL, 0x010101010101ff01ULL,
    0x01010101010101ffULL, 0x0101010101010101ULL,
};

float Iq4NlValue(const block_iq4_nl& block, std::size_t index) noexcept {
  const std::size_t lane = index % 16;
  const bool high_nibble = index >= 16;
  const std::uint8_t packed = block.qs[lane];
  const std::uint8_t code = high_nibble ? (packed >> 4U) : (packed & 0x0FU);
  return Fp16ToFloat(block.d) * static_cast<float>(kValuesIq4Nl[code]);
}

float Iq4XsValue(const block_iq4_xs& block, std::size_t index) noexcept {
  const std::size_t ib = index / 32;  // 0..7 sub-block
  const std::size_t within = index % 32;
  const std::size_t lane = within % 16;
  const bool high_nibble = within >= 16;
  const std::uint8_t packed = block.qs[(ib * 16) + lane];
  const std::uint8_t code = high_nibble ? (packed >> 4U) : (packed & 0x0FU);
  const int ls =
      static_cast<int>((block.scales_l[ib / 2] >> (4U * (ib % 2))) & 0x0FU) |
      static_cast<int>(((block.scales_h >> (2U * ib)) & 0x03U) << 4U);
  return Fp16ToFloat(block.d) * static_cast<float>(ls - 32) *
         static_cast<float>(kValuesIq4Nl[code]);
}

float Iq3sValue(const block_iq3_s& block, std::size_t index) noexcept {
  const std::size_t ib32 = index / 32;    // 0..7 sub-block
  const std::size_t within = index % 32;  // 0..31
  const std::size_t l = within / 8;       // 0..3 group of eight
  const std::size_t j = within % 8;       // 0..7 element in the group
  // Each group of eight is two grid lookups of four values each.
  const std::size_t half = j / 4;  // 0 -> grid1, 1 -> grid2
  const std::size_t jj = j % 4;

  const std::uint8_t qh_byte = block.qh[ib32];
  const std::size_t qs_index = (ib32 * 8) + (2 * l) + half;
  const int shift = static_cast<int>(8 - (2 * l) - half);
  const std::uint32_t grid_index =
      static_cast<std::uint32_t>(block.qs[qs_index]) |
      ((static_cast<std::uint32_t>(qh_byte) << shift) & 256U);
  const auto* grid =
      reinterpret_cast<const std::uint8_t*>(&kIq3sGrid[grid_index]);

  const std::uint8_t sign_byte = block.signs[(ib32 * 4) + l];
  const bool negate = (sign_byte & kSignMaskIq2xs[j]) != 0;

  const std::uint8_t scale_byte = block.scales[ib32 / 2];
  const int scale_nibble = static_cast<int>(
      (ib32 % 2 == 0) ? (scale_byte & 0x0FU)
                      : static_cast<unsigned>(scale_byte >> 4U));
  const float db =
      Fp16ToFloat(block.d) * static_cast<float>(1 + (2 * scale_nibble));

  const float magnitude = static_cast<float>(grid[jj]);
  return negate ? -db * magnitude : db * magnitude;
}

float Iq3xxsValue(const block_iq3_xxs& block, std::size_t index) noexcept {
  const std::size_t ib32 = index / 32;
  const std::size_t within = index % 32;
  const std::size_t l = within / 8;
  const std::size_t j = within % 8;
  const std::size_t half = j / 4;
  const std::size_t jj = j % 4;
  const std::uint8_t* scales_and_signs = block.qs + 64;
  std::uint32_t aux32 = 0;
  std::memcpy(&aux32, scales_and_signs + (4 * ib32), sizeof(aux32));
  const float db =
      Fp16ToFloat(block.d) * (0.5F + static_cast<float>(aux32 >> 28)) * 0.5F;
  const std::uint8_t signs = kSignsIq2xs[(aux32 >> (7 * l)) & 127U];
  const auto* grid = reinterpret_cast<const std::uint8_t*>(
      &kIq3xxsGrid[block.qs[(ib32 * 8) + (2 * l) + half]]);
  const bool negate = (signs & kSignMaskIq2xs[j]) != 0;
  const float magnitude = static_cast<float>(grid[jj]);
  return negate ? -db * magnitude : db * magnitude;
}

// The value helpers below mirror ggml-quants.c element for element: the
// order of the float operations is the one of dequantize_row_q2_K,
// _iq2_xxs, _iq2_xs, _iq2_s, _iq1_s, _iq1_m and _q2_0, so the results are
// the same floats the reference produces.

float Q2KValue(const block_q2_K& block, std::size_t index) noexcept {
  const std::size_t half = index / 128;  // 0..1 super-block half
  const std::size_t within = index % 128;
  const std::size_t group = within / 16;  // 0..7 group of sixteen
  const std::size_t lane = within % 16;   // 0..15 element in the group
  const std::size_t shift = 2 * (group / 2);
  const std::size_t byte = (half * 32) + ((group % 2) * 16) + lane;
  const auto code = static_cast<std::int8_t>((block.qs[byte] >> shift) & 0x03U);
  const std::uint8_t packed = block.scales[(half * 8) + group];
  const float dl = Fp16ToFloat(block.d) * static_cast<float>(packed & 0x0FU);
  const float ml = Fp16ToFloat(block.dmin) * static_cast<float>(packed >> 4U);
  return dl * static_cast<float>(code) - ml;
}

float Iq2xxsValue(const block_iq2_xxs& block, std::size_t index) noexcept {
  const std::size_t ib32 = index / 32;
  const std::size_t within = index % 32;
  const std::size_t l = within / 8;
  const std::size_t j = within % 8;
  std::uint32_t aux32[2] = {0, 0};
  std::memcpy(aux32, block.qs + (4 * ib32), sizeof(aux32));
  const auto* aux8 = reinterpret_cast<const std::uint8_t*>(aux32);
  const float db = Fp16ToFloat(block.d) *
                   (0.5F + static_cast<float>(aux32[1] >> 28)) * 0.25F;
  const auto* grid =
      reinterpret_cast<const std::uint8_t*>(&kIq2xxsGrid[aux8[l]]);
  const std::uint8_t signs = kSignsIq2xs[(aux32[1] >> (7 * l)) & 127U];
  const float sign = (signs & kSignMaskIq2xs[j]) != 0 ? -1.0F : 1.0F;
  return db * static_cast<float>(grid[j]) * sign;
}

float Iq2xsValue(const block_iq2_xs& block, std::size_t index) noexcept {
  const std::size_t ib32 = index / 32;
  const std::size_t within = index % 32;
  const std::size_t l = within / 8;
  const std::size_t j = within % 8;
  const float d = Fp16ToFloat(block.d);
  const float db_low =
      d * (0.5F + static_cast<float>(block.scales[ib32] & 0x0FU)) * 0.25F;
  const float db_high =
      d * (0.5F + static_cast<float>(block.scales[ib32] >> 4U)) * 0.25F;
  const float db = l < 2 ? db_low : db_high;
  const std::uint16_t code = block.qs[(4 * ib32) + l];
  const auto* grid =
      reinterpret_cast<const std::uint8_t*>(&kIq2xsGrid[code & 511U]);
  const std::uint8_t signs = kSignsIq2xs[code >> 9U];
  const float sign = (signs & kSignMaskIq2xs[j]) != 0 ? -1.0F : 1.0F;
  return db * static_cast<float>(grid[j]) * sign;
}

float Iq2sValue(const block_iq2_s& block, std::size_t index) noexcept {
  const std::size_t ib32 = index / 32;
  const std::size_t within = index % 32;
  const std::size_t l = within / 8;
  const std::size_t j = within % 8;
  const float d = Fp16ToFloat(block.d);
  const float db_low =
      d * (0.5F + static_cast<float>(block.scales[ib32] & 0x0FU)) * 0.25F;
  const float db_high =
      d * (0.5F + static_cast<float>(block.scales[ib32] >> 4U)) * 0.25F;
  const float dl = l < 2 ? db_low : db_high;
  const std::uint16_t code =
      static_cast<std::uint16_t>(block.qs[(4 * ib32) + l]) |
      static_cast<std::uint16_t>((block.qh[ib32] << (8 - 2 * l)) & 0x300U);
  const auto* grid = reinterpret_cast<const std::uint8_t*>(&kIq2sGrid[code]);
  const std::uint8_t signs = block.qs[32 + (4 * ib32) + l];
  const float sign = (signs & kSignMaskIq2xs[j]) != 0 ? -1.0F : 1.0F;
  return dl * static_cast<float>(grid[j]) * sign;
}

float Iq1sValue(const block_iq1_s& block, std::size_t index) noexcept {
  const std::size_t ib = index / 32;
  const std::size_t within = index % 32;
  const std::size_t l = within / 8;
  const std::size_t j = within % 8;
  const float dl = Fp16ToFloat(block.d) *
                   static_cast<float>(2 * ((block.qh[ib] >> 12) & 7U) + 1);
  const float delta = (block.qh[ib] & 0x8000U) != 0 ? -0.125F : 0.125F;
  const std::uint16_t index_bits =
      static_cast<std::uint16_t>(block.qs[(4 * ib) + l]) |
      static_cast<std::uint16_t>(((block.qh[ib] >> (3 * l)) & 7U) << 8U);
  const auto* grid =
      reinterpret_cast<const std::int8_t*>(&kIq1sGrid[index_bits]);
  return dl * (static_cast<float>(grid[j]) + delta);
}

float Iq1mValue(const block_iq1_m& block, std::size_t index) noexcept {
  const std::size_t ib = index / 32;
  const std::size_t within = index % 32;
  const std::size_t l = within / 8;
  const std::size_t j = within % 8;
  std::uint16_t sc[4] = {0, 0, 0, 0};
  std::memcpy(sc, block.scales, sizeof(sc));
  const auto scale_bits =
      static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) |
                                 ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U));
  const float d = Fp16ToFloat(scale_bits);
  const float dl_low =
      d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7U) + 1);
  const float dl_high =
      d *
      static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7U) + 1);
  const float dl = l < 2 ? dl_low : dl_high;

  const std::uint8_t qh_low = block.qh[2 * ib];
  const std::uint8_t qh_high = block.qh[(2 * ib) + 1];
  const std::uint16_t indices[4] = {
      static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(block.qs[(4 * ib) + 0]) |
          ((qh_low << 8) & 0x700U)),
      static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(block.qs[(4 * ib) + 1]) |
          ((qh_low << 4) & 0x700U)),
      static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(block.qs[(4 * ib) + 2]) |
          ((qh_high << 8) & 0x700U)),
      static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(block.qs[(4 * ib) + 3]) |
          ((qh_high << 4) & 0x700U)),
  };
  const float deltas[4] = {
      (qh_low & 0x08U) != 0 ? -0.125F : 0.125F,
      (qh_low & 0x80U) != 0 ? -0.125F : 0.125F,
      (qh_high & 0x08U) != 0 ? -0.125F : 0.125F,
      (qh_high & 0x80U) != 0 ? -0.125F : 0.125F,
  };
  const auto* grid =
      reinterpret_cast<const std::int8_t*>(&kIq1sGrid[indices[l]]);
  return dl * (static_cast<float>(grid[j]) + deltas[l]);
}

float Q20Value(const block_q2_0& block, std::size_t index) noexcept {
  const float d = Fp16ToFloat(block.d);
  const std::uint8_t byte = block.qs[index / 4];
  const auto code = static_cast<int>((byte >> ((index % 4) * 2)) & 0x03U);
  return static_cast<float>(code - 1) * d;
}

}  // namespace

const std::uint32_t* Iq3sGrid() noexcept {
  return kIq3sGrid;
}

const std::uint32_t* Iq3xxsGrid() noexcept {
  return kIq3xxsGrid;
}

const std::uint8_t* Iq2xsSigns() noexcept {
  return kSignsIq2xs;
}

const std::uint64_t* Iq2xxsGrid() noexcept {
  return kIq2xxsGrid;
}

const std::uint64_t* Iq2xsGrid() noexcept {
  return kIq2xsGrid;
}

const std::uint64_t* Iq2sGrid() noexcept {
  return kIq2sGrid;
}

const std::uint64_t* Iq1sGrid() noexcept {
  return kIq1sGrid;
}

void DequantizeIQ4_NL(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_nl*>(src);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 32; ++i) {
      dst[(b * 32) + i] = Iq4NlValue(blocks[b], i);
    }
  }
}

void DequantizeIQ4_XS(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_xs*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq4XsValue(blocks[b], i);
    }
  }
}

void DequantizeIQ3_S(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_iq3_s*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq3sValue(blocks[b], i);
    }
  }
}

void DequantizeIQ3_XXS(const void* src, float* dst, std::size_t k) {
  if (k % 256 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_iq3_xxs*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq3xxsValue(blocks[b], i);
    }
  }
}

void DequantizeQ2_K(const void* src, float* dst, std::size_t k) {
  if (k % 256 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_q2_K*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q2KValue(blocks[b], i);
    }
  }
}

void DequantizeIQ2_XXS(const void* src, float* dst, std::size_t k) {
  if (k % 256 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_iq2_xxs*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq2xxsValue(blocks[b], i);
    }
  }
}

void DequantizeIQ2_XS(const void* src, float* dst, std::size_t k) {
  if (k % 256 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_iq2_xs*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq2xsValue(blocks[b], i);
    }
  }
}

void DequantizeIQ2_S(const void* src, float* dst, std::size_t k) {
  if (k % 256 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_iq2_s*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq2sValue(blocks[b], i);
    }
  }
}

void DequantizeIQ1_S(const void* src, float* dst, std::size_t k) {
  if (k % 256 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_iq1_s*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq1sValue(blocks[b], i);
    }
  }
}

void DequantizeIQ1_M(const void* src, float* dst, std::size_t k) {
  if (k % 256 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_iq1_m*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq1mValue(blocks[b], i);
    }
  }
}

void DequantizeQ2_0(const void* src, float* dst, std::size_t k) {
  if (k % 64 != 0) {
    return;
  }
  const auto* blocks = static_cast<const block_q2_0*>(src);
  const std::size_t nb = k / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 64; ++i) {
      dst[(b * 64) + i] = Q20Value(blocks[b], i);
    }
  }
}

float DotProductIQ4_NL(const void* row_data, std::span<const float> vec,
                       std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_nl*>(row_data);
  const std::size_t nb = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 32);
    for (std::size_t i = 0; i < 32; ++i) {
      sum += Iq4NlValue(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductIQ4_XS(const void* row_data, std::span<const float> vec,
                       std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_xs*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 256);
    for (std::size_t i = 0; i < 256; ++i) {
      sum += Iq4XsValue(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductIQ3_S(const void* row_data, std::span<const float> vec,
                      std::size_t k) {
  const auto* blocks = static_cast<const block_iq3_s*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 256);
    for (std::size_t i = 0; i < 256; ++i) {
      sum += Iq3sValue(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductIQ3_XXS(const void* row_data, std::span<const float> vec,
                        std::size_t k) {
  if (k % 256 != 0) {
    return 0.0F;
  }
  const auto* blocks = static_cast<const block_iq3_xxs*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 256);
    for (std::size_t i = 0; i < 256; ++i) {
      sum += Iq3xxsValue(blocks[b], i) * v[i];
    }
  }
  return sum;
}

namespace {

float RocmFp4Bits(std::uint32_t bits) noexcept {
  union {
    std::uint32_t u;
    float f;
  } cast{};
  cast.u = bits;
  return cast.f;
}

// Fine scale byte: 3 exponent bits, 5 fraction bits. Byte 1 is 2^-16,
// the largest 63 * 2^-10. All 256 bytes are valid.
float RocmFp4FineScale(std::uint8_t e) noexcept {
  const unsigned x = static_cast<unsigned>(e) >> 5;
  const unsigned f = static_cast<unsigned>(e) & 31U;
  const unsigned mant = x != 0U ? (32U | f) : f;
  const int exp = (x != 0U ? static_cast<int>(x) : 1) - 17;
  return std::ldexp(static_cast<float>(mant), exp);
}

// Unsigned E4M3 at half scale. e > 0x7e -> 0. lqw:dequant-impl
float RocmFp4Ue4m3Half(std::uint8_t e) noexcept {
  if (e > 0x7e) {
    return 0.0F;
  }
  const int exp = (e >> 3) & 0xF;
  const int man = e & 0x7;
  if (exp == 0) {
    return static_cast<float>(man) * SUPERROC_FP4_STEPS.low;
  }
  const std::uint32_t bits =
      (static_cast<std::uint32_t>(exp) + SUPERROC_FP4_STEPS.float_exponent)
          << 23 |
      (static_cast<std::uint32_t>(man) << 20);
  return RocmFp4Bits(bits);
}

float RocmFp4Element(bool fast, const std::uint8_t* blk, int local) noexcept {
  const int qs_i = local & 15;
  const std::uint8_t byte = blk[static_cast<std::size_t>(qs_i)];
  const unsigned nib = local < 16 ? (byte & 0x0FU) : (byte >> 4);
  const int eoff = (!fast && local >= 16) ? 17 : 16;
  return static_cast<float>(core::Fp4StepOf(SUPERROC_FP4_STEPS, nib)) *
         RocmFp4Ue4m3Half(blk[static_cast<std::size_t>(eoff)]);
}

float RocmFp4FineElement(const std::uint8_t* blk, int local) noexcept {
  const int qs_i = local & 15;
  const std::uint8_t byte = blk[static_cast<std::size_t>(qs_i)];
  const unsigned nib = local < 16 ? (byte & 0x0FU) : (byte >> 4);
  const int eoff = local >= 16 ? 17 : 16;
  return static_cast<float>(core::Fp4StepOf(core::kFp4StepSets[3], nib)) *
         RocmFp4FineScale(blk[static_cast<std::size_t>(eoff)]);
}

}  // namespace

void DequantizeROCMFP4_Dual(const void* src, float* dst, std::size_t k) {
  const auto* bytes = static_cast<const std::uint8_t*>(src);
  const std::size_t blocks = k / 32;
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint8_t* blk = bytes + b * 18;
    float* y = dst + b * 32;
    for (int j = 0; j < 32; ++j) {
      y[j] = RocmFp4Element(false, blk, j);
    }
  }
}

void DequantizeROCMFP4_Fast(const void* src, float* dst, std::size_t k) {
  const auto* bytes = static_cast<const std::uint8_t*>(src);
  const std::size_t blocks = k / 32;
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint8_t* blk = bytes + b * 17;
    float* y = dst + b * 32;
    for (int j = 0; j < 32; ++j) {
      y[j] = RocmFp4Element(true, blk, j);
    }
  }
}

void DequantizeROCMFP4_Fine(const void* src, float* dst, std::size_t k) {
  const auto* bytes = static_cast<const std::uint8_t*>(src);
  const std::size_t blocks = k / 32;
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint8_t* blk = bytes + b * 18;
    float* y = dst + b * 32;
    for (int j = 0; j < 32; ++j) {
      y[j] = RocmFp4FineElement(blk, j);
    }
  }
}

void DequantizeROCMFP5(const void* src, float* dst, std::size_t k) {
  const auto* block = static_cast<const std::uint8_t*>(src);
  for (std::size_t b = 0; b < k / 32; ++b, block += core::kFp5BlockBytes) {
    const float scale = core::Fp5ScaleOf(block[20]);
    for (int j = 0; j < 32; ++j) {
      dst[b * 32 + j] = static_cast<float>(core::Fp5CodeAt(block, j)) * scale;
    }
  }
}

float DotProductROCMFP4_Dual(const void* row, std::span<const float> vec,
                             std::size_t k) {
  const auto* bytes = static_cast<const std::uint8_t*>(row);
  const std::size_t blocks = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint8_t* blk = bytes + b * 18;
    const float* v = vec.data() + (b * 32);
    for (int j = 0; j < 32; ++j) {
      sum += RocmFp4Element(false, blk, j) * v[j];
    }
  }
  return sum;
}

float DotProductROCMFP4_Fast(const void* row, std::span<const float> vec,
                             std::size_t k) {
  const auto* bytes = static_cast<const std::uint8_t*>(row);
  const std::size_t blocks = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint8_t* blk = bytes + b * 17;
    const float* v = vec.data() + (b * 32);
    for (int j = 0; j < 32; ++j) {
      sum += RocmFp4Element(true, blk, j) * v[j];
    }
  }
  return sum;
}

float DotProductROCMFP4_Fine(const void* row, std::span<const float> vec,
                             std::size_t k) {
  const auto* bytes = static_cast<const std::uint8_t*>(row);
  const std::size_t blocks = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < blocks; ++b) {
    const std::uint8_t* blk = bytes + b * 18;
    const float* v = vec.data() + (b * 32);
    for (int j = 0; j < 32; ++j) {
      sum += RocmFp4FineElement(blk, j) * v[j];
    }
  }
  return sum;
}

// The one dispatcher over every type this module can read. It answers the
// question "can the host turn these bytes into floats?" for the plain float
// layouts as well, so a caller does not need a type switch of its own.

// The raw step-set types (130 to 135) are left out: their values depend on the
// step set, and OpenFile has already turned them into types 100 and 101.
bool CanDequantize(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kF32:
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
    case core::GgmlType::kQ4_0:
    case core::GgmlType::kQ4_1:
    case core::GgmlType::kQ5_0:
    case core::GgmlType::kQ5_1:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ8_K:
    case core::GgmlType::kQ2_K:
    case core::GgmlType::kQ2_0:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ3_S:
    case core::GgmlType::kIQ3_XXS:
    case core::GgmlType::kIQ2_XXS:
    case core::GgmlType::kIQ2_XS:
    case core::GgmlType::kIQ2_S:
    case core::GgmlType::kIQ1_S:
    case core::GgmlType::kIQ1_M:
    case core::GgmlType::kMXFP4:
    case core::GgmlType::kNVFP4:
    case core::GgmlType::kQ8_0_ROCMFPX:
    case core::GgmlType::kQ4_0_ROCMFP4:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
    case core::GgmlType::kQ4_0_ROCMFP4_FINE:
    case core::GgmlType::kQ5_0_ROCMFP5:
      return true;
    default:
      return false;
  }
}

bool DequantizeRow(core::GgmlType type, const void* src, float* dst,
                   std::size_t k) {
  // A quantized row is a whole number of blocks; a partial block is refused
  // rather than half read.
  const std::size_t block = QuantizedBlockElements(type);
  if (block != 0 && (k % block) != 0) {
    return false;
  }
  switch (type) {
    case core::GgmlType::kF32:
      std::memcpy(dst, src, k * sizeof(float));
      return true;
    case core::GgmlType::kF16: {
      const auto* bits = static_cast<const std::uint16_t*>(src);
      for (std::size_t i = 0; i < k; ++i) {
        dst[i] = Fp16ToFloat(bits[i]);
      }
      return true;
    }
    case core::GgmlType::kBF16: {
      const auto* bits = static_cast<const std::uint16_t*>(src);
      for (std::size_t i = 0; i < k; ++i) {
        dst[i] =
            std::bit_cast<float>(static_cast<std::uint32_t>(bits[i]) << 16U);
      }
      return true;
    }
    case core::GgmlType::kQ4_0:
      DequantizeQ4_0(src, dst, k);
      return true;
    case core::GgmlType::kQ4_1:
      DequantizeQ4_1(src, dst, k);
      return true;
    case core::GgmlType::kQ5_0:
      DequantizeQ5_0(src, dst, k);
      return true;
    case core::GgmlType::kQ5_1:
      DequantizeQ5_1(src, dst, k);
      return true;
    case core::GgmlType::kQ8_0:
      DequantizeQ8_0(src, dst, k);
      return true;
    case core::GgmlType::kQ3_K:
      DequantizeQ3_K(src, dst, k);
      return true;
    case core::GgmlType::kQ4_K:
      DequantizeQ4_K(src, dst, k);
      return true;
    case core::GgmlType::kQ5_K:
      DequantizeQ5_K(src, dst, k);
      return true;
    case core::GgmlType::kQ6_K:
      DequantizeQ6_K(src, dst, k);
      return true;
    case core::GgmlType::kQ8_K:
      DequantizeQ8_K(src, dst, k);
      return true;
    case core::GgmlType::kQ2_K:
      DequantizeQ2_K(src, dst, k);
      return true;
    case core::GgmlType::kQ2_0:
      DequantizeQ2_0(src, dst, k);
      return true;
    case core::GgmlType::kIQ4_NL:
      DequantizeIQ4_NL(src, dst, k);
      return true;
    case core::GgmlType::kIQ4_XS:
      DequantizeIQ4_XS(src, dst, k);
      return true;
    case core::GgmlType::kIQ3_S:
      DequantizeIQ3_S(src, dst, k);
      return true;
    case core::GgmlType::kIQ3_XXS:
      DequantizeIQ3_XXS(src, dst, k);
      return true;
    case core::GgmlType::kIQ2_XXS:
      DequantizeIQ2_XXS(src, dst, k);
      return true;
    case core::GgmlType::kIQ2_XS:
      DequantizeIQ2_XS(src, dst, k);
      return true;
    case core::GgmlType::kIQ2_S:
      DequantizeIQ2_S(src, dst, k);
      return true;
    case core::GgmlType::kIQ1_S:
      DequantizeIQ1_S(src, dst, k);
      return true;
    case core::GgmlType::kIQ1_M:
      DequantizeIQ1_M(src, dst, k);
      return true;
    case core::GgmlType::kMXFP4:
      DequantizeMXFP4(src, dst, k);
      return true;
    case core::GgmlType::kNVFP4:
      DequantizeNVFP4(src, dst, k);
      return true;
    case core::GgmlType::kQ8_0_ROCMFPX:
      DequantizeQ8_0_ROCMFPX(src, dst, k);
      return true;
    case core::GgmlType::kQ4_0_ROCMFP4:
      DequantizeROCMFP4_Dual(src, dst, k);
      return true;
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      DequantizeROCMFP4_Fast(src, dst, k);
      return true;
    case core::GgmlType::kQ4_0_ROCMFP4_FINE:
      DequantizeROCMFP4_Fine(src, dst, k);
      return true;
    case core::GgmlType::kQ5_0_ROCMFP5:
      DequantizeROCMFP5(src, dst, k);
      return true;
    default:
      return false;
  }
}

}  // namespace superroc::quant
