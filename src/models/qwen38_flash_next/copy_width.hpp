#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_COPY_WIDTH_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_COPY_WIDTH_HPP_

#include <cstddef>
#include <cstdint>
#include <iterator>

namespace superroc::models::qwen38_flash_next {

// Copy counts exclude the anchor. Prices are single-session Flash-Next
// estimates on gfx1151, in ms. The first four are isolated verify medians,
// the last two come from pure copies in a server trace. Context, model and
// load can change these prices. They do not govern neural draft length.
inline constexpr std::size_t kCopyWidthKnots[] = {7, 15, 31, 63, 95, 127};
inline constexpr double kCopyRoundCostMs[] = {56.053,  97.302, 122.940,
                                              166.512, 204.96, 237.98};
inline constexpr std::size_t kCopyWidthKnotCount = std::size(kCopyWidthKnots);
static_assert(kCopyWidthKnotCount == std::size(kCopyRoundCostMs));

// Round price for an arbitrary width: exact at the knots, linearly
// interpolated between them (used when room clips a knot to a smaller width).
[[nodiscard]] inline double CopyRoundCostMs(std::size_t tokens) {
  if (tokens <= kCopyWidthKnots[0]) {
    return kCopyRoundCostMs[0];
  }
  for (std::size_t i = 1; i < kCopyWidthKnotCount; ++i) {
    if (tokens <= kCopyWidthKnots[i]) {
      const double span =
          static_cast<double>(kCopyWidthKnots[i] - kCopyWidthKnots[i - 1]);
      const double fraction =
          static_cast<double>(tokens - kCopyWidthKnots[i - 1]) / span;
      return kCopyRoundCostMs[i - 1] +
             fraction * (kCopyRoundCostMs[i] - kCopyRoundCostMs[i - 1]);
    }
  }
  return kCopyRoundCostMs[kCopyWidthKnotCount - 1];
}

// A continuing copy earns a wider verify only after a strong match and
// three consecutive hits. Longer matches start with a stronger prior.
// Both priors include one miss. Count the first real failure, never its
// untested suffix. The anchor is guaranteed. Maximise expected tokens per
// millisecond.
[[nodiscard]] inline std::size_t CopyProposalLimit(std::size_t room,
                                                   std::size_t matched,
                                                   std::uint64_t streak,
                                                   std::uint32_t hits,
                                                   std::uint32_t misses) {
  if (room <= 7 || streak < 3 || matched < 12) {
    return room < 7 ? room : 7;
  }
  const double prior_hits = matched >= 32 ? 39.0 : 19.0;
  const double successes = static_cast<double>(hits) + prior_hits;
  const double survival = successes / (successes + misses + 1.0);
  std::size_t best = kCopyWidthKnots[0];
  double best_score = -1.0;
  std::size_t previous = 0;
  double expected = 1.0;
  double term = 1.0;
  for (std::size_t i = 0; i < kCopyWidthKnotCount; ++i) {
    const std::size_t width =
        kCopyWidthKnots[i] < room ? kCopyWidthKnots[i] : room;
    for (; previous < width; ++previous) {
      term *= survival;
      expected += term;
    }
    const double score = expected / CopyRoundCostMs(width);
    if (score > best_score) {
      best_score = score;
      best = width;
    }
    if (width == room)
      break;
  }
  return best;
}

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_COPY_WIDTH_HPP_
