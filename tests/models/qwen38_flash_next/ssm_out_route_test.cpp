#include "src/models/qwen38_flash_next/ssm_out_route.hpp"

#include <iostream>
#include <stdexcept>

#include "src/core/gguf_reader.hpp"

namespace {

using superroc::models::qwen38_flash_next::SsmOutTakesTiledQ8;
using GgmlType = superroc::core::GgmlType;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    // Q8_0 weights always take the tiled 8-bit activation.
    Require(SsmOutTakesTiledQ8(GgmlType::kQ8_0, 4096, 32, false),
            "Q8_0 weights declined the tiled route");
    // The single-scale 4-bit type takes it on the half-precision prefill
    // route when the columns fit the tile buffer in whole blocks.
    Require(SsmOutTakesTiledQ8(GgmlType::kQ4_0_ROCMFP4_FAST, 4096, 8192, true),
            "single-scale 4-bit weights declined the tiled route");
    Require(
        !SsmOutTakesTiledQ8(GgmlType::kQ4_0_ROCMFP4_FAST, 4096, 8192, false),
        "single-scale 4-bit weights took the route off the prefill route");
    Require(!SsmOutTakesTiledQ8(GgmlType::kQ4_0_ROCMFP4_FAST, 4096, 2048, true),
            "single-scale 4-bit weights took the route past the tile buffer");
    Require(
        !SsmOutTakesTiledQ8(GgmlType::kQ4_0_ROCMFP4_FAST, 4100, 8192, true),
        "single-scale 4-bit weights took the tiled route with a partial block");
    // The two-scale type keeps the float output and the plain projection.
    Require(!SsmOutTakesTiledQ8(GgmlType::kQ4_0_ROCMFP4, 4096, 8192, true),
            "two-scale 4-bit weights took the tiled route");
    Require(!SsmOutTakesTiledQ8(GgmlType::kF32, 4096, 8192, true),
            "F32 weights took the tiled route");
    std::cout << "Linear-attention output route: Q8_0 and single-scale 4-bit "
                 "weights take tiled activations, the two-scale type and F32 "
                 "keep the float output\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
