#pragma once
// The rule every reader of a two-stage output head relies on.

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <span>

#include "src/core/sampling.hpp"

namespace superroc::testing {

/// The kept tokens are exactly those that reach the floor in the whole row,
/// with the whole row's values.
inline bool KeptMatches(const sampling::PartialLogitRow& kept,
                        std::span<const float> whole) {
  std::size_t k = 0;
  for (std::size_t i = 0; i < whole.size(); ++i) {
    const bool listed = k < kept.ids.size() && kept.ids[k] == i;
    if (listed ? std::memcmp(&kept.logits[k], &whole[i], sizeof(float)) != 0
               : !(whole[i] < kept.floor))
      return false;
    k += listed ? 1 : 0;
  }
  return kept.complete && kept.vocab == whole.size() && k != 0 &&
         k == kept.ids.size() && k == kept.logits.size();
}

/// The tokens within `slack` of the best one, by the whole row alone.
inline std::size_t InReach(std::span<const float> whole, float slack) {
  const double floor =
      static_cast<double>(*std::ranges::max_element(whole)) - slack;
  return static_cast<std::size_t>(std::ranges::count_if(
      whole, [&](float v) { return static_cast<double>(v) >= floor; }));
}

/// Each of these is kept, with the whole row's value. KeptMatches believes the
/// pass's own floor and cannot see one that is too high.
inline bool ReachIsKept(const sampling::PartialLogitRow& kept,
                        std::span<const float> whole, float slack) {
  const double floor =
      static_cast<double>(*std::ranges::max_element(whole)) - slack;
  for (std::size_t i = 0; i < whole.size(); ++i) {
    if (static_cast<double>(whole[i]) < floor)
      continue;
    const auto at = std::ranges::lower_bound(kept.ids, i);
    if (at == kept.ids.end() || *at != i ||
        std::memcmp(
            &kept.logits[static_cast<std::size_t>(at - kept.ids.begin())],
            &whole[i], sizeof(float)) != 0)
      return false;
  }
  return true;
}

}  // namespace superroc::testing
