// The 5-bit block (rocm_fp4/fp5_block.hpp): every level at every place, the
// four-at-a-time form the kernels use, the scales, and the row reader.
#include "src/core/rocm_fp4/fp5_block.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"

namespace {
int failures = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL %s\n", what);
    ++failures;
  }
}
void Put(std::uint8_t* block, int i, int level) {
  std::uint8_t& low = block[i & 15];
  low = static_cast<std::uint8_t>(i < 16 ? (low & 0xF0) | (level & 15)
                                         : (low & 0x0F) | ((level & 15) << 4));
  std::uint8_t& high = block[16 + (i >> 3)];
  high = static_cast<std::uint8_t>((high & ~(1 << (i & 7))) |
                                   ((level >> 4) << (i & 7)));
}
}  // namespace

int main() {
  namespace core = superroc::core;
  bool level_ok = true;
  bool word_ok = true;
  bool row_ok = true;
  for (int shift = 0; shift < 32; ++shift) {
    std::uint8_t row[2 * core::kFp5BlockBytes] = {};
    for (int b = 0; b < 2; ++b) {
      std::uint8_t* block = row + b * core::kFp5BlockBytes;
      for (int i = 0; i < 32; ++i) {
        Put(block, i, (i * 7 + shift + b) & 31);
      }
      block[20] = static_cast<std::uint8_t>(40 + shift + b);
    }
    float out[64];
    superroc::quant::DequantizeROCMFP5(row, out, 64);
    for (int b = 0; b < 2; ++b) {
      const std::uint8_t* block = row + b * core::kFp5BlockBytes;
      std::uint32_t high = 0;
      std::memcpy(&high, block + 16, 4);
      const float scale = core::Fp5ScaleOf(block[20]);
      for (int i = 0; i < 32; ++i) {
        const int want = 2 * ((i * 7 + shift + b) & 31) - 31;
        level_ok &= core::Fp5CodeAt(block, i) == want;
        std::uint32_t low = 0;
        std::memcpy(&low, block + (i & 12), 4);
        const std::uint32_t levels =
            core::Fp5Levels(low >> (i < 16 ? 0 : 4), high >> (i & 28));
        const auto code =
            static_cast<std::int8_t>(core::Fp5Codes(levels) >> (8 * (i & 3)));
        word_ok &= code == want;
        row_ok &= out[b * 32 + i] == static_cast<float>(want) * scale;
        const superroc_fp4_term term =
            superroc_fp4_term_block(SUPERROC_FP4_Q5_0_ROCMFP5, block, i);
        row_ok &= term.c0 == want && term.f == scale;
      }
    }
  }
  Check(level_ok, "a level at its place");
  Check(word_ok, "four codes at a time");
  Check(row_ok, "the row reader");
  bool scale_ok = true;
  for (std::uint32_t e = 0; e < 256; ++e) {
    const double want =
        e > 126 ? 0.0
        : e < 8 ? e * 0x1p-14
                : std::ldexp(8.0 + (e & 7U), static_cast<int>(e >> 3U) - 15);
    scale_ok &= static_cast<double>(core::Fp5ScaleOf(e)) == want;
  }
  Check(scale_ok, "the scales");
  Check(superroc::quant::QuantizedRowBytes(core::GgmlType::kQ5_0_ROCMFP5,
                                           2048) == 1344,
        "the bytes of a row");
  Check(superroc_fp4_row_bytes(SUPERROC_FP4_Q5_0_ROCMFP5, 2048) == 1344,
        "the bytes of a row in the kernels");
  std::printf("fp5_block_test: %s\n", failures == 0 ? "ALL OK" : "FAIL");
  return failures == 0 ? 0 : 1;
}
