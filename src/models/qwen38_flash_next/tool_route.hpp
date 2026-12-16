#pragma once
#include <cstddef>
#include <string>
#include <string_view>

namespace superroc::models::qwen38_flash_next {

// Observe only committed assistant tokens, never the prompt or speculative
// suffix. Keep the first routing decision for the rest of this request.
class ToolRoute {
public:
  enum class Choice { Pending, Mtp, DFlash };
  Choice choice() const { return choice_; }
  std::size_t consumed() const { return consumed_; }
  void Reset() { *this = {}; }
  void Observe(std::string_view piece) {
    if (choice_ != Choice::Pending)
      return;
    ++consumed_;
    if (piece.size() > 128 - prefix_.size())
      return Finish(Choice::Mtp);
    prefix_.append(piece);
    std::string_view rest(prefix_);
    auto trim = [&] {
      rest.remove_prefix(rest.find_first_not_of(" \t\r\n") == rest.npos
                             ? rest.size()
                             : rest.find_first_not_of(" \t\r\n"));
    };
    trim();
    for (std::string_view marker : {"<tool_call>", "<function="}) {
      if (marker.starts_with(rest))
        return PendingOrStop();
      if (!rest.starts_with(marker))
        return Finish(Choice::Mtp);
      rest.remove_prefix(marker.size());
      trim();
    }
    const auto end = rest.find('>');
    if (end == rest.npos)
      return PendingOrStop();
    const auto name = rest.substr(0, end);
    // Route only a complete write function. Argument contents and incidental
    // words in prose never trigger the expensive bridge.
    Finish(name == "write" || name == "write_file" || name == "write_to_file"
               ? Choice::DFlash
               : Choice::Mtp);
  }

private:
  void Finish(Choice decision) {
    choice_ = decision;
    prefix_.clear();
  }
  void PendingOrStop() {
    if (consumed_ >= 24 || prefix_.size() >= 128)
      Finish(Choice::Mtp);
  }
  Choice choice_{Choice::Pending};
  std::size_t consumed_{};
  std::string prefix_;
};
}  // namespace superroc::models::qwen38_flash_next
