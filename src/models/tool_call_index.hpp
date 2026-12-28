#ifndef SUPERROC_MODELS_TOOL_CALL_INDEX_HPP_
#define SUPERROC_MODELS_TOOL_CALL_INDEX_HPP_

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace superroc::models {

/// Finds the calls of a chat by the ids that its tool results name. It sorts
/// the ids instead of searching all of them for each result, so a chat with
/// thousands of calls takes no longer per call than a short one. Refers to the
/// ids: they have to outlive it.
class ToolCallIndex {
public:
  void Clear() {
    known_.clear();
    sorted_ = true;
  }

  /// The next call; its position is the number of calls added before it.
  void Add(std::string_view id) {
    known_.emplace_back(id, known_.size());
    sorted_ = false;
  }

  /// Position of the first call with this id, at `from` or behind it.
  [[nodiscard]] std::optional<std::size_t> First(std::string_view id,
                                                 std::size_t from = 0) {
    Sort();
    const auto found = std::ranges::lower_bound(known_, std::pair{id, from});
    if (found == known_.end() || found->first != id)
      return std::nullopt;
    return found->second;
  }

  /// Position of the last call with this id among the first `before` calls.
  [[nodiscard]] std::optional<std::size_t> LastBefore(std::string_view id,
                                                      std::size_t before) {
    Sort();
    const auto after = std::ranges::lower_bound(known_, std::pair{id, before});
    if (after == known_.begin() || std::prev(after)->first != id)
      return std::nullopt;
    return std::prev(after)->second;
  }

private:
  void Sort() {
    if (!sorted_)
      std::ranges::sort(known_);
    sorted_ = true;
  }

  std::vector<std::pair<std::string_view, std::size_t>> known_;
  bool sorted_{true};
};

}  // namespace superroc::models

#endif  // SUPERROC_MODELS_TOOL_CALL_INDEX_HPP_
