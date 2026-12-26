#ifndef SUPERROC_CORE_SPECULATIVE_NUMBERED_SOURCE_HPP_
#define SUPERROC_CORE_SPECULATIVE_NUMBERED_SOURCE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace superroc::speculative {

/// The files in `text` that are shown with line numbers, each without them.
/// A file is a run of at least three lines whose numbers count up by one,
/// with the same separator after the number: a tab, an arrow, a colon, or a
/// bar ("12\tcode", "  12→code", "12: code", "  12 | code").
/// `open` tells whether text after the end could still belong to the last file.
[[nodiscard]] std::vector<std::string> NumberedFiles(std::string_view text,
                                                     bool* open = nullptr);

/// Whether sessions copy from such files: yes, unless
/// SUPERROC_LOOKUP_NUMBERED=0.
[[nodiscard]] bool CopiesNumberedFiles();

/// Whether sessions also copy the prompt as inside a JSON string: yes,
/// unless SUPERROC_LOOKUP_ESCAPED=0.
[[nodiscard]] bool CopiesEscapedText();

/// The text as inside a JSON string: backslash and quote gain a backslash,
/// newline, return and tab become n, r and t, other bytes below 0x20 become
/// \u00xx, every other byte stays.
[[nodiscard]] std::string JsonEscaped(std::string_view text);

/// Agents read files with line numbers and write them without. The tokens of
/// such a passage then differ at every line start, so copying from the prompt
/// ends there. This holds the numbered passages of a token history a second
/// time, without the numbers and tokenized the way a model writes them.
class NumberedSource {
public:
  using Decode = std::function<std::string(std::span<const std::int32_t>)>;
  using Encode = std::function<std::vector<std::int32_t>(std::string_view)>;

  /// Ends each file in Tokens(). No token has this value.
  static constexpr std::int32_t kEnd = -1;
  /// How much history AddEscaped reads at most.
  static constexpr std::size_t kEscapedTokens = 65536;

  NumberedSource(Decode decode, Encode encode)
      : decode_(std::move(decode)), encode_(std::move(encode)) {}

  /// Covers `history`. Reads only what was added since the last call when
  /// `history` extends it, and starts over otherwise; a file it already knows
  /// is not tokenized again. Returns false when it started over: what Tokens()
  /// held before is gone.
  bool Update(std::span<const std::int32_t> history);

  /// Holds the prompt once more, as inside a JSON string, after the files.
  /// Reads the last kEscapedTokens of the history once. A second call does
  /// nothing until Update starts over.
  void AddEscaped();

  /// The files, each followed by kEnd.
  [[nodiscard]] std::span<const std::int32_t> Tokens() const { return tokens_; }

  /// Decodes `tokens` the way the history is read.
  [[nodiscard]] std::string Text(std::span<const std::int32_t> tokens) const {
    return decode_(tokens);
  }

private:
  Decode decode_;
  Encode encode_;
  std::vector<std::int32_t> history_;
  std::vector<std::int32_t> tokens_;
  std::unordered_map<std::string, std::vector<std::int32_t>> files_;
  bool open_{false};
  bool escaped_{false};
};

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_NUMBERED_SOURCE_HPP_
