#include "src/models/qwen38_flash_next/ssm_fused_route.hpp"

#include <iostream>
#include <stdexcept>

#include "src/core/gguf_reader.hpp"

namespace {

using superroc::models::qwen38_flash_next::SsmFusedProjectionApplies;
using GgmlType = superroc::core::GgmlType;

constexpr GgmlType kTwoScale = GgmlType::kQ4_0_ROCMFP4;
constexpr GgmlType kSingleScale = GgmlType::kQ4_0_ROCMFP4_FAST;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    // The 2560-wide geometry of the Flash-Next 4-bit file: two-scale qkv,
    // single-scale gate.
    Require(SsmFusedProjectionApplies(kTwoScale, kSingleScale, 10240, 6144,
                                      2560, 2560, true, false, false),
            "the 2560-wide geometry declined the fused projection");
    Require(SsmFusedProjectionApplies(kSingleScale, kSingleScale, 10240, 6144,
                                      2560, 2560, true, false, false),
            "a single-scale qkv declined the fused projection");
    Require(!SsmFusedProjectionApplies(kSingleScale, kSingleScale, 10240, 6144,
                                       2560, 2560, false, false, false),
            "a single-scale qkv took the fused projection with it off");
    Require(!SsmFusedProjectionApplies(kTwoScale, kTwoScale, 10240, 6144, 2560,
                                       2560, true, false, false),
            "a two-scale gate took the 2560-wide fused projection");
    // A chunk that captures a prompt-cache checkpoint copies raw rows the
    // fused kernel leaves unwritten: neither geometry takes it.
    Require(!SsmFusedProjectionApplies(kTwoScale, kSingleScale, 10240, 6144,
                                       2560, 2560, true, false, true),
            "the 2560-wide fused projection took a capturing chunk");
    Require(!SsmFusedProjectionApplies(kTwoScale, kTwoScale, 8192, 4096, 2048,
                                       2048, true, true, true),
            "the 2048-wide fused projection took a capturing chunk");
    // The 2048-wide geometry follows its switch and the half buffer width.
    Require(SsmFusedProjectionApplies(kTwoScale, kTwoScale, 8192, 4096, 2048,
                                      2048, true, true, false),
            "the 2048-wide geometry declined the fused projection");
    Require(!SsmFusedProjectionApplies(kTwoScale, kTwoScale, 8192, 4096, 2048,
                                       2048, true, false, false),
            "the 2048-wide geometry took the fused projection with it off");
    Require(!SsmFusedProjectionApplies(kTwoScale, kTwoScale, 8192, 4096, 2048,
                                       1024, true, true, false),
            "the 2048-wide geometry took the fused projection past the half "
            "buffer");
    Require(!SsmFusedProjectionApplies(kTwoScale, kSingleScale, 8192, 4096,
                                       2048, 2048, true, true, false),
            "a single-scale 2048-wide gate took the fused projection");
    Require(!SsmFusedProjectionApplies(GgmlType::kQ8_0, GgmlType::kQ8_0, 10240,
                                       6144, 2560, 2560, true, true, false),
            "Q8_0 weights took the 4-bit fused projection");
    std::cout << "Fused linear-attention projection: both 4-bit geometries, "
                 "never for a chunk that captures a checkpoint\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
