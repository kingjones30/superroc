#pragma once

#include <algorithm>
#include <cstddef>

namespace superroc::cli::logits {

// Same rule as the server's PromptPassRows: a last pass may be longer, and a
// short tail is folded back so a pass is never a few leftover rows.
inline std::size_t PassRows(std::size_t remaining, std::size_t widest,
                            std::size_t min_rows, std::size_t longest) {
  if (remaining <= longest)
    return remaining;
  const std::size_t rows = std::min(remaining, widest);
  if (rows == widest && rows < remaining && remaining - rows < min_rows &&
      widest >= 2 * min_rows)
    return remaining - min_rows;
  return rows;
}

}  // namespace superroc::cli::logits
