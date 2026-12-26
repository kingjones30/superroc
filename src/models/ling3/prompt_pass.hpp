#ifndef SUPERROC_LING3_PROMPT_PASS_HPP_
#define SUPERROC_LING3_PROMPT_PASS_HPP_

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace superroc::models::ling3 {

/// Tokens a prompt pass reads when nobody else writes or waits. The tuned
/// recipe takes the bound below for the file it was measured on, together with
/// the half-precision route (SUPERROC_LING3_PF16), where such a pass takes no
/// longer than 512 rows without it: a request that arrives during a pass waits
/// for its end. Beside other requests the scheduler asks for fewer
/// (--prefill-chunk).
inline constexpr std::uint32_t kPromptPassTokens = 512;

/// How far LING3_PREFILL_CHUNK may go by itself.
inline constexpr std::uint32_t kPromptPassBound = 2048;

/// The bound of a pass: SUPERROC_LING3_CHUNK_MAX (null: kPromptPassBound) in
/// [1, 8192], the largest pass that was measured.
inline std::uint32_t PromptPassMax(const char* asked) {
  const long v = asked != nullptr ? std::strtol(asked, nullptr, 10)
                                  : static_cast<long>(kPromptPassBound);
  return static_cast<std::uint32_t>(std::clamp(v, 1L, 8192L));
}

/// Tokens of a pass: LING3_PREFILL_CHUNK (null: the default) in [1, max].
inline std::uint32_t PromptPassTokens(const char* asked, std::uint32_t max) {
  const long v = asked != nullptr ? std::strtol(asked, nullptr, 10)
                                  : static_cast<long>(kPromptPassTokens);
  return static_cast<std::uint32_t>(std::clamp(v, 1L, static_cast<long>(max)));
}

/// Calls run(at, rows) for the rows [0, n) in order, at most `most` at a time,
/// until a call fails; whether all succeeded.
template<typename Run>
bool InPieces(int n, int most, const Run& run) {
  for (int at = 0; at < n; at += most) {
    if (!run(at, std::min(most, n - at)))
      return false;
  }
  return true;
}

}  // namespace superroc::models::ling3

#endif  // SUPERROC_LING3_PROMPT_PASS_HPP_
