// Which vocabulary rows the Gemma 4 drafter's short head holds (CPU only).
//
// The list is set once, for every text. The words of a text that are not on it
// join it: names and identifiers come back in the reply. They stay for the
// texts that follow, until too many of them came together.

#ifndef SUPERROC_MODELS_GEMMA4_DRAFT_WORDS_HPP_
#define SUPERROC_MODELS_GEMMA4_DRAFT_WORDS_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace superroc::models::gemma4 {

class DraftWords {
public:
  /// The list for every text: distinct ids below `vocabulary`.
  void Set(std::span<const std::int32_t> list, std::size_t vocabulary) {
    *this = {};
    flags_.assign(vocabulary, 0);
    rows_.reserve(list.size());
    for (const std::int32_t id : list) {
      flags_[static_cast<std::size_t>(id)] = kOnList;
      rows_.push_back(static_cast<std::uint32_t>(id));
    }
    base_ = rows_.size();
  }

  /// The token id of every row of the short head, in the order of the rows.
  [[nodiscard]] std::span<const std::uint32_t> Rows() const noexcept {
    return rows_;
  }
  [[nodiscard]] bool OnList(std::int32_t id) const noexcept {
    return Known(id) && (flags_[static_cast<std::size_t>(id)] & kOnList) != 0;
  }

  /// A new conversation, or another one from its saved state: the words noted
  /// from here on are the ones of its text.
  void BeginText() noexcept {
    for (const std::int32_t id : text_)
      flags_[static_cast<std::size_t>(id)] &= static_cast<std::uint8_t>(~kText);
    text_.clear();
  }

  /// The words of `tokens` that are not on the list wait for their rows.
  void Note(std::span<const std::int32_t> tokens) {
    if (base_ == 0)
      return;
    for (const std::int32_t id : tokens) {
      if (!Known(id))
        continue;
      auto& flags = flags_[static_cast<std::size_t>(id)];
      if ((flags & kText) == 0) {
        flags |= kText;
        text_.push_back(id);
      }
      if ((flags & kOnList) == 0) {
        flags |= kOnList;
        waiting_.push_back(id);
      }
    }
  }

  /// Takes the words of earlier texts off the list. It is then the one of a
  /// program that read this text alone.
  void KeepThisText() {
    for (std::size_t row = base_; row < rows_.size(); ++row)
      TakeOff(static_cast<std::int32_t>(rows_[row]));
    rows_.resize(base_);
    for (const std::int32_t id : waiting_)
      TakeOff(id);
    waiting_.clear();
    for (const std::int32_t id : text_) {
      auto& flags = flags_[static_cast<std::size_t>(id)];
      if ((flags & kOnList) == 0) {
        flags |= kOnList;
        waiting_.push_back(id);
      }
    }
  }

  /// The words that need a row, to be copied behind Rows(). With more than
  /// `limit` beside the list, the list starts over with the newest.
  [[nodiscard]] std::span<const std::int32_t> Waiting(std::size_t limit) {
    if (rows_.size() - base_ + waiting_.size() > limit) {
      for (std::size_t row = base_; row < rows_.size(); ++row)
        TakeOff(static_cast<std::int32_t>(rows_[row]));
      rows_.resize(base_);
      if (waiting_.size() > limit) {
        const auto old = static_cast<std::ptrdiff_t>(waiting_.size() - limit);
        for (auto id = waiting_.begin(); id != waiting_.begin() + old; ++id)
          TakeOff(*id);
        waiting_.erase(waiting_.begin(), waiting_.begin() + old);
      }
    }
    return waiting_;
  }

  /// The rows of Waiting() are in place.
  void WaitingCopied() {
    for (const std::int32_t id : waiting_)
      rows_.push_back(static_cast<std::uint32_t>(id));
    waiting_.clear();
  }

private:
  static constexpr std::uint8_t kOnList = 1;  // has a row, or waits for one
  static constexpr std::uint8_t kText = 2;    // stands in this text

  [[nodiscard]] bool Known(std::int32_t id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < flags_.size();
  }
  void TakeOff(std::int32_t id) noexcept {
    flags_[static_cast<std::size_t>(id)] &= static_cast<std::uint8_t>(~kOnList);
  }

  std::size_t base_{0};              // rows for every text, the first ones
  std::vector<std::uint32_t> rows_;  // then the ones that texts added
  std::vector<std::int32_t> waiting_;
  std::vector<std::int32_t> text_;   // distinct words of this text, in order
  std::vector<std::uint8_t> flags_;  // of every vocabulary row
};

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_DRAFT_WORDS_HPP_
