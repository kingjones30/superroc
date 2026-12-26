#ifndef SUPERROC_TOKENIZATION_TOKEN_MEMO_HPP_
#define SUPERROC_TOKENIZATION_TOKEN_MEMO_HPP_

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace superroc::tokenization {

/// The tokens of long stretches of text that were encoded before.
///
/// A conversation comes back whole with every turn, and a server encodes it
/// more than once per turn. The stretches between special tokens are encoded
/// on their own, so a message that did not change has the same tokens again.
/// The text itself is the key: a hit is exact. In memory only; the stretches
/// not used for the longest time go first. Safe from several threads.
class TokenMemo {
public:
  /// Shorter text is encoded faster than it is worth keeping.
  static constexpr std::size_t kMinTextBytes = 512;

  explicit TokenMemo(std::size_t capacity_bytes)
      : capacity_bytes_(capacity_bytes) {}

  /// Copies the tokens of `text` to `tokens`; false when it is not kept.
  [[nodiscard]] bool Find(std::string_view text,
                          std::vector<std::uint32_t>* tokens) {
    if (!Eligible(text))
      return false;
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto found = index_.find(text);
    if (found == index_.end())
      return false;
    entries_.splice(entries_.begin(), entries_, found->second);
    *tokens = found->second->tokens;
    return true;
  }

  void Keep(std::string_view text, std::span<const std::uint32_t> tokens) {
    // One text never takes more than a quarter: the others would all go.
    if (!Eligible(text) || Bytes(text, tokens) > capacity_bytes_ / 4)
      return;
    std::list<Entry> added;
    added.push_back({std::string(text), {tokens.begin(), tokens.end()}});
    const std::lock_guard<std::mutex> lock(mutex_);
    if (index_.contains(text))
      return;
    entries_.splice(entries_.begin(), added);
    index_.emplace(entries_.front().text, entries_.begin());
    used_bytes_ += Bytes(text, tokens);
    while (used_bytes_ > capacity_bytes_) {
      const Entry& last = entries_.back();
      used_bytes_ -= Bytes(last.text, last.tokens);
      index_.erase(last.text);
      entries_.pop_back();
    }
  }

  [[nodiscard]] std::size_t used_bytes() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return used_bytes_;
  }

private:
  struct Entry {
    std::string text;
    std::vector<std::uint32_t> tokens;
  };

  [[nodiscard]] bool Eligible(std::string_view text) const noexcept {
    return capacity_bytes_ != 0 && text.size() >= kMinTextBytes;
  }
  [[nodiscard]] static std::size_t Bytes(
      std::string_view text, std::span<const std::uint32_t> tokens) noexcept {
    return text.size() + tokens.size_bytes();
  }

  const std::size_t capacity_bytes_;
  mutable std::mutex mutex_;
  // Most recently used first. The index points into the entries' own text.
  std::list<Entry> entries_;
  std::unordered_map<std::string_view, std::list<Entry>::iterator> index_;
  std::size_t used_bytes_{0};
};

}  // namespace superroc::tokenization

#endif  // SUPERROC_TOKENIZATION_TOKEN_MEMO_HPP_
