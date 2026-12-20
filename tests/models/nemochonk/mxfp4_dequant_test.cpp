// MXFP4 (GGML storage type 39) dequantizer, on hand-built blocks. Every
// decoded value is an integer times a power of two, so the expected values
// are exact and the comparison is equality.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

void CheckClose(float got, float want, const std::string& what) {
  if (!(got == want)) {
    std::cerr << "FAIL: " << what << " (got " << got << ", want " << want
              << ")\n";
    ++g_failures;
  }
}

}  // namespace

int main() {
  using superroc::core::GgmlType;
  using superroc::core::ToString;
  using superroc::quant::block_mxfp4;
  using superroc::quant::DequantizeMXFP4;
  using superroc::quant::EncodedSizeBytes;
  using superroc::quant::kValuesMxfp4;
  using superroc::quant::Mxfp4ScaleToFloat;
  using superroc::quant::QuantizedBlockElements;

  // The sixteen codes, doubled E2M1, in table order.
  const std::int8_t kCodes[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                  0, -1, -2, -3, -4, -6, -8, -12};
  for (int i = 0; i < 16; ++i) {
    Check(kValuesMxfp4[i] == kCodes[i],
          "kValuesMxfp4[" + std::to_string(i) + "]");
  }

  // Geometry: 32 elements in 17 bytes; a row must be block aligned.
  Check(QuantizedBlockElements(GgmlType::kMXFP4) == 32,
        "MXFP4 block is 32 elements");
  Check(EncodedSizeBytes(GgmlType::kMXFP4, 32) == 17,
        "MXFP4 block is 17 bytes");
  Check(EncodedSizeBytes(GgmlType::kMXFP4, 64) == 34, "two MXFP4 blocks");
  Check(EncodedSizeBytes(GgmlType::kMXFP4, 33) == 0,
        "MXFP4 rejects a ragged row");
  Check(ToString(GgmlType::kMXFP4) == "MXFP4", "type 39 spells MXFP4");

  // Scale: 2^(e - 128). e = 127 gives 0.5, e = 130 gives 4.
  CheckClose(Mxfp4ScaleToFloat(127), 0.5F, "scale of e = 127");
  CheckClose(Mxfp4ScaleToFloat(130), 4.0F, "scale of e = 130");
  CheckClose(Mxfp4ScaleToFloat(0), std::ldexp(1.0F, -128),
             "scale of e = 0 is 2^-128");

  // Two hand-built blocks. Block 0 (e = 127) puts code j in the low nibble
  // of qs[j] and code 15 - j in the high nibble; block 1 (e = 130) swaps the
  // nibbles so a swapped read cannot pass on one block alone.
  block_mxfp4 blocks[2]{};
  blocks[0].e = 127;
  blocks[1].e = 130;
  for (std::size_t j = 0; j < 16; ++j) {
    const auto low = static_cast<std::uint8_t>(j);
    const auto high = static_cast<std::uint8_t>(15 - j);
    blocks[0].qs[j] = static_cast<std::uint8_t>((high << 4U) | low);
    blocks[1].qs[j] = static_cast<std::uint8_t>((low << 4U) | high);
  }

  float out[64] = {};
  DequantizeMXFP4(blocks, out, 64);

  const float scale0 = 0.5F;
  const float scale1 = 4.0F;
  for (std::size_t j = 0; j < 16; ++j) {
    CheckClose(out[j], static_cast<float>(kCodes[j]) * scale0,
               "block 0 element " + std::to_string(j) + " (low nibble)");
    CheckClose(out[j + 16], static_cast<float>(kCodes[15 - j]) * scale0,
               "block 0 element " + std::to_string(j + 16) +
                   " (high nibble)");
    CheckClose(out[32 + j], static_cast<float>(kCodes[15 - j]) * scale1,
               "block 1 element " + std::to_string(j) + " (low nibble)");
    CheckClose(out[32 + j + 16], static_cast<float>(kCodes[j]) * scale1,
               "block 1 element " + std::to_string(j + 16) +
                   " (high nibble)");
  }

  // Every code is reached in both blocks, so a wrong codebook entry fails.
  for (int code = 0; code < 16; ++code) {
    bool seen = false;
    for (float value : out) {
      if (value == static_cast<float>(kCodes[code]) * scale0 ||
          value == static_cast<float>(kCodes[code]) * scale1) {
        seen = true;
      }
    }
    Check(seen, "code " + std::to_string(code) + " decoded");
  }

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "mxfp4_dequant_test: ALL OK\n";
  return EXIT_SUCCESS;
}
