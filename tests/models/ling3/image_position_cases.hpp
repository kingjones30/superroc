#pragma once
// Positions of picture prompts as the published model code computes them.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace superroc::testing::ling3_image {

struct Case {
  std::string name;
  std::vector<std::int32_t> tokens;        // 7 = picture slot
  std::vector<std::pair<int, int>> grids;  // columns, rows
  std::vector<std::int32_t> positions;     // time, height, width per token
  std::int32_t next;                       // position of the next token
};

#include "tests/models/ling3/image_positions.inc"

}  // namespace superroc::testing::ling3_image
