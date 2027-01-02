#include "src/models/minicpmo/vision/slices.hpp"

#include <iostream>
#include <stdexcept>

namespace vision = superroc::models::minicpmo::vision;

int main() {
  struct Case {
    unsigned w, h, ow, oh, cols, lines, sw, sh;
  };
  // Scale to 448^2, truncate height then width, round to units of 56.
  // For example 1:9 becomes 149 by 1344, hence 3 by 24 such units.
  constexpr Case cases[] = {
      {1, 1, 448, 448, 0, 0, 0, 0},
      {448, 448, 448, 448, 0, 0, 0, 0},
      {1, 9, 168, 1344, 0, 0, 0, 0},
      {9, 1, 1344, 168, 0, 0, 0, 0},
      {224, 448, 336, 616, 0, 0, 0, 0},
      {448, 224, 616, 336, 0, 0, 0, 0},
      {896, 224, 896, 224, 0, 0, 0, 0},
      {224, 896, 224, 896, 0, 0, 0, 0},
      {896, 448, 616, 336, 2, 1, 448, 448},
      {448, 896, 336, 616, 1, 2, 448, 448},
      {1344, 448, 784, 280, 3, 1, 448, 448},
      {448, 1344, 280, 784, 1, 3, 448, 448},
      {896, 896, 448, 448, 2, 2, 448, 448},
      {4480, 4480, 448, 448, 3, 3, 448, 448},
      {4032, 448, 1344, 168, 9, 1, 448, 448},
  };
  for (auto c : cases) {
    const auto l = vision::Plan({c.w, c.h});
    if (l.overview.width != c.ow || l.overview.height != c.oh ||
        l.columns != c.cols || l.lines != c.lines || l.slice.width != c.sw ||
        l.slice.height != c.sh ||
        l.rows() !=
            (c.ow * c.oh + c.cols * c.lines * c.sw * c.sh) / (56 * 56)) {
      std::cerr << "layout mismatch for " << c.w << "x" << c.h << '\n';
      return 1;
    }
  }
  const auto tiny = vision::Prepare({1, 1, {0, 255, 0}});
  if (tiny.patches.size() != 3 * 448 * 448)
    return 1;
  for (std::size_t i = 0; i < tiny.patches.size(); ++i) {
    if (tiny.patches[i] != (i / (14 * 14) % 3 == 1 ? 1.F : -1.F))
      return 1;
  }
  try {
    (void)vision::Prepare({448, 448, {}});
    return 1;
  } catch (const std::runtime_error&) {
  }
  std::cout << std::size(cases) << " layouts and RGB patch checks passed\n";
}
