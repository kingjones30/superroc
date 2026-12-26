#include "src/models/qwen38_flash_next/staging_limits.hpp"

#include <iostream>
#include <stdexcept>

namespace {

using superroc::models::qwen38_flash_next::PlanStagingLimits;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    // A 2048-wide model with four hidden streams, alone and with a drafter
    // whose mixers are F16 and whose widest 8-bit tensor is 4096.
    const auto alone = PlanStagingLimits(2048, 8192, 2048, 2048, 4096);
    const auto drafted = PlanStagingLimits(2048, 8192, 2048, 8192, 4096);
    Require(alone.half_route == 2048, "the model's own width is not kept");
    Require(drafted.half_route == alone.half_route,
            "a drafter changes the prompt routes of the target");
    Require(drafted.half_buffer == 8192,
            "the F16 buffer does not hold the drafter's rows");
    Require(alone.half_buffer == 2048, "the F16 buffer is wider than needed");
    Require(alone.q8 == 8192 && drafted.q8 == 8192,
            "the 8-bit buffers do not hold the hidden streams in both modes");
    // Files wider than the shape keep their width.
    const auto wide = PlanStagingLimits(2560, 10240, 6144, 6144, 12288);
    Require(
        wide.half_route == 6144 && wide.half_buffer == 6144 && wide.q8 == 12288,
        "a wide tensor of the model file was cut");
    // A file without any F16 tensor still has the hidden width.
    const auto bare = PlanStagingLimits(2048, 8192, 1, 1, 32);
    Require(
        bare.half_route == 2048 && bare.half_buffer == 2048 && bare.q8 == 8192,
        "the shape's own widths are missing");
    std::cout << "PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
