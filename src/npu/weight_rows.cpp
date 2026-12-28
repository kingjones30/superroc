#include "src/npu/weight_rows.hpp"

#include <cstring>

#include "src/core/quant/ggml_dequant.hpp"

namespace superroc::npu {

bool IsStageableWeightType(::superroc::core::GgmlType type) noexcept {
  switch (type) {
    case ::superroc::core::GgmlType::kF32:
    case ::superroc::core::GgmlType::kF16:
    case ::superroc::core::GgmlType::kQ4_0:
    case ::superroc::core::GgmlType::kQ8_0:
    case ::superroc::core::GgmlType::kQ8_K:
    case ::superroc::core::GgmlType::kQ3_K:
    case ::superroc::core::GgmlType::kQ4_K:
    case ::superroc::core::GgmlType::kQ5_K:
    case ::superroc::core::GgmlType::kQ6_K:
    case ::superroc::core::GgmlType::kIQ4_NL:
    case ::superroc::core::GgmlType::kIQ3_S:
    case ::superroc::core::GgmlType::kIQ4_XS:
    case ::superroc::core::GgmlType::kBF16:
    case ::superroc::core::GgmlType::kQ4_0_ROCMFP4:
    case ::superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST:
      return true;
    default:
      return false;
  }
}

namespace {

float Bf16ToFloat(std::uint16_t bits) noexcept {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16U;
  float value = 0.0F;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

}  // namespace

std::size_t WeightRowBytes(int type_id, std::size_t k) {
  const auto type = static_cast<::superroc::core::GgmlType>(type_id);
  if (!IsStageableWeightType(type)) {
    return 0;
  }
  return ::superroc::quant::EncodedSizeBytes(type, k);
}

bool DequantizeWeightRow(int type_id, const void* src, float* dst,
                         std::size_t k) {
  const auto type = static_cast<::superroc::core::GgmlType>(type_id);
  switch (type) {
    case ::superroc::core::GgmlType::kF32:
      std::memcpy(dst, src, k * sizeof(float));
      return true;
    case ::superroc::core::GgmlType::kF16: {
      const auto* values = static_cast<const std::uint16_t*>(src);
      for (std::size_t i = 0; i < k; ++i) {
        dst[i] = ::superroc::quant::Fp16ToFloat(values[i]);
      }
      return true;
    }
    case ::superroc::core::GgmlType::kBF16: {
      const auto* values = static_cast<const std::uint16_t*>(src);
      for (std::size_t i = 0; i < k; ++i) {
        dst[i] = Bf16ToFloat(values[i]);
      }
      return true;
    }
    case ::superroc::core::GgmlType::kQ4_0:
      ::superroc::quant::DequantizeQ4_0(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ8_0:
      ::superroc::quant::DequantizeQ8_0(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ8_K:
      ::superroc::quant::DequantizeQ8_K(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ3_K:
      ::superroc::quant::DequantizeQ3_K(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ4_K:
      ::superroc::quant::DequantizeQ4_K(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ5_K:
      ::superroc::quant::DequantizeQ5_K(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ6_K:
      ::superroc::quant::DequantizeQ6_K(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kIQ4_NL:
      ::superroc::quant::DequantizeIQ4_NL(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kIQ3_S:
      ::superroc::quant::DequantizeIQ3_S(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kIQ4_XS:
      ::superroc::quant::DequantizeIQ4_XS(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ4_0_ROCMFP4:
      ::superroc::quant::DequantizeROCMFP4_Dual(src, dst, k);
      return true;
    case ::superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST:
      ::superroc::quant::DequantizeROCMFP4_Fast(src, dst, k);
      return true;
    default:
      return false;
  }
}

float HalfBitsToFloat(std::uint16_t bits) noexcept {
  const std::uint32_t sign = (bits & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1Fu;
  const std::uint32_t mant = bits & 0x3FFu;
  std::uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      // Subnormal: renormalize into the FP32 mantissa.
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | (static_cast<std::uint32_t>(exp + 112) << 23) | (mant << 13);
  }
  float value = 0;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

}  // namespace superroc::npu
