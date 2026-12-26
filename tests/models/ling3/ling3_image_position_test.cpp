// Ling picture positions: the plan built for a prompt with pictures equals
// what the published model code gives for the same tokens (image_positions.inc,
// written by make_image_positions.py), and so does the choice of the position
// that turns each rotary pair. Pure host code, no artifact.

#include <iostream>
#include <iterator>
#include <string>

#include "src/models/ling3/kernels/ling3_rope_axis.hpp"
#include "src/models/ling3/vision_prompt.hpp"
#include "tests/models/ling3/image_position_cases.hpp"

int main() {
  using namespace superroc::testing::ling3_image;
  namespace vision = superroc::models::ling3::vision;
  int failures = 0;
  const auto check = [&](bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    failures += !ok;
  };

  for (const Case& c : kCases) {
    vision::PreparedPrompt got;
    std::string error;
    if (!vision::FillImageRope(c.tokens, 7, c.grids, &got, &error)) {
      check(false, c.name + ": " + error);
      continue;
    }
    std::string at;
    for (std::size_t i = 0; i < c.positions.size() && at.empty(); ++i) {
      if (i >= got.rope.size() || got.rope[i] != c.positions[i]) {
        at = ": token " + std::to_string(i / 3) + ", position " +
             std::to_string(i % 3) + " should be " +
             std::to_string(c.positions[i]);
      }
    }
    check(at.empty() && got.rope.size() == c.positions.size(), c.name + at);
    check(got.next_logical == c.next,
          c.name + ": next token at " + std::to_string(got.next_logical));
  }

  bool axes = true;
  for (int pair = 0; pair < static_cast<int>(std::size(kPairAxis)); ++pair) {
    axes = axes && ling3::RopePairAxis(pair) == kPairAxis[pair];
  }
  check(axes, "position that turns each rotary pair");

  std::string error;
  check(vision::RopeSelfCheck(&error), "self-check " + error);
  return failures == 0 ? 0 : 1;
}
