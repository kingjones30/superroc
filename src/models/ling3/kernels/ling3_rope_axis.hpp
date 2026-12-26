#ifndef LING3_ROPE_AXIS_HPP
#define LING3_ROPE_AXIS_HPP

namespace ling3 {

/// Which of a token's three positions (0 time, 1 height, 2 width) turns rotary
/// pair `pair` of the 32. The model's sections are [8, 12, 12]: the first
/// 24 pairs take height and width in turn, the last 8 take the time. A text
/// token has three equal positions, so for text the choice does not show.
constexpr int RopePairAxis(int pair) {
  return pair < 24 ? 1 + pair % 2 : 0;
}

}  // namespace ling3

#endif  // LING3_ROPE_AXIS_HPP
