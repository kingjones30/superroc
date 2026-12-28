#ifndef SUPERROC_MODELS_QWEN_HIP_DETAIL_PROMPT_PASS_ROW_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DETAIL_PROMPT_PASS_ROW_HPP_

#include <cstddef>
#include <stdexcept>

namespace superroc::hip::detail {

/// Which of a prompt pass's two homes holds one of its rows. A pass that runs
/// on its own keeps every row in the arena's rows. A pass that runs as a pair
/// of pieces half a layer apart keeps the first piece's rows in a buffer of
/// their own and the second piece's rows where one pass keeps them all, so a
/// row is found by the half it lies in.
struct PromptPassRowPlace {
  int half;         // 0 = the pair's first rows, 1 = the arena's rows
  std::size_t row;  // the row inside that half's rows
};

/// The place of `row` of a pass of `rows` rows whose first piece took `first`
/// of them (0 when the pass ran on its own). Throws past the pass's rows: a
/// reader that asks for a row the pass does not hold would otherwise read the
/// rows of another pass (or past the end of them).
inline PromptPassRowPlace PromptPassRowPlaceOf(std::size_t row,
                                               std::size_t rows,
                                               std::size_t first) {
  if (first > rows)
    throw std::logic_error("a prompt pass's first piece cannot exceed it");
  if (row >= rows)
    throw std::out_of_range("this prompt pass holds no row at that place");
  return row < first ? PromptPassRowPlace{0, row}
                     : PromptPassRowPlace{1, row - first};
}

}  // namespace superroc::hip::detail

#endif  // SUPERROC_MODELS_QWEN_HIP_DETAIL_PROMPT_PASS_ROW_HPP_
