#ifndef SUPERROC_CORE_ANSWER_WATCH_HPP_
#define SUPERROC_CORE_ANSWER_WATCH_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/reasoning.hpp"

namespace superroc::sampling {

/// `SUPERROC_REASONING_ANSWER_WATCH=<times>:<gap>`, for example `3:200`: a
/// thought ends once the same answer was stated `times` times in a row, each
/// at least `gap` characters behind the last one that counted. Zero times is
/// off.
struct ReasoningAnswerRule {
  enum Kinds : std::uint8_t { kLetters = 1, kNumbers = 2, kBoth = 3 };

  std::uint32_t times{0};
  std::uint32_t gap{0};
  /// The answers that count. A question with lettered choices is answered by a
  /// letter; in any other thought "so I" or "option B" states nothing.
  std::uint8_t kinds{kBoth};
  /// On eligible questions the classifier replaces the fixed repeat test.
  ReasoningDecider decider{ReasoningDecider::kOff};
  std::uint8_t choices{0};
  [[nodiscard]] bool operator==(const ReasoningAnswerRule&) const = default;
};

/// Parses the variable's value: 2 to 100 times, a gap of at most 1,000,000.
/// Throws `std::invalid_argument` on anything else. Callers treat unset or
/// empty as off before calling.
[[nodiscard]] ReasoningAnswerRule ParseReasoningAnswerRule(
    std::string_view text);

/// Whether `question` offers lettered choices: a line that begins with "A" and
/// a mark, as in "A.", "A)", "(A)", "**A:**", and a later one with "B" alike.
[[nodiscard]] bool OffersLetteredChoices(std::string_view question) noexcept;

/// The classifier's narrower contract. Zero for a free-form answer.
[[nodiscard]] std::uint8_t DeciderChoices(std::string_view question) noexcept;

/// The text of every token of a vocabulary, in one block.
class TokenTexts {
public:
  void Add(std::string_view text) {
    text_ += text;
    ends_.push_back(text_.size());
  }
  [[nodiscard]] std::size_t size() const noexcept { return ends_.size(); }
  /// Empty behind the end of the vocabulary.
  [[nodiscard]] std::string_view operator[](std::size_t token) const noexcept {
    if (token >= ends_.size())
      return {};
    const std::size_t begin = token == 0 ? 0 : ends_[token - 1];
    return std::string_view(text_).substr(begin, ends_[token] - begin);
  }

private:
  std::string text_;
  std::vector<std::size_t> ends_;
};

/// Reads a thought as it grows, in pieces of any size, and finds the answers
/// it states. Two forms count, and nothing else does:
///  - a letter A to J behind "answer (is | would be | should be | seems)",
///    "so", "choose", "pick", "choice", "option", "thus", "hence",
///    "therefore", an arrow or "=>", with an optional colon, parenthesis or
///    bold marks, and white space or a punctuation mark behind it. An "A" in
///    front of a word in small letters is the article;
///  - a whole number of up to six digits behind "answer (is | would be |
///    should be | =)" or in "boxed{". Leading zeros do not count.
/// The watch looks ahead one to four characters. After whitespace the opt-in
/// decider checks a bare "A" for an article and other choices for "is not".
/// The state is a few words and a short tail: no allocation,
/// no regular expression, cheap to copy with a sampler.
class AnswerScanner {
public:
  explicit AnswerScanner(ReasoningAnswerRule rule = {}) noexcept
      : rule_(rule) {}

  /// Reads the next piece. True once the rule is met, and from then on.
  bool Read(std::string_view piece) noexcept;
  [[nodiscard]] bool met() const noexcept { return met_; }
  /// Longest run of spaced statements for one choice in observe mode.
  [[nodiscard]] std::uint8_t choice_peak() const noexcept { return peak_; }
  /// The classifier saw a different choice or a break in an existing run.
  [[nodiscard]] bool choice_changed() const noexcept { return changed_; }
  /// Characters in front of the end of the statement that met the rule.
  [[nodiscard]] std::uint64_t met_at() const noexcept { return counted_at_; }
  /// Characters read so far.
  [[nodiscard]] std::uint64_t characters() const noexcept { return read_; }

private:
  /// What stands behind a possible answer and is not settled yet.
  enum class Open : std::uint8_t {
    kNone,
    /// Behind a letter and what closes it: bold marks, a parenthesis.
    kLetter,
    /// Behind "A" and white space: a word in small letters makes it an article.
    kArticle,
    /// After a choice, wait for the end of an affirmative clause.
    kConfirmation,
    kDigits,
    /// A bold answer needs a second closing star.
    kNumberBold,
    /// Wait for the operand or unit after whitespace or markup.
    kNumberSpace,
    /// A separator between digits may continue a decimal, count or time.
    kSeparator,
  };

  enum class Example : std::uint8_t { kOutside, kString, kEscape };
  [[nodiscard]] bool StartsQuotedExample() const noexcept;
  void ReadCharacter(char32_t c) noexcept;
  void Settle(char32_t c) noexcept;
  void DiscardNumber() noexcept;
  void DiscardChoice() noexcept;
  void State(bool question = false) noexcept;
  void Append(char c) noexcept;
  /// The character `back` places from the end of the tail, 0 where none is.
  [[nodiscard]] char Tail(std::size_t back) const noexcept {
    return back < tail_size_ && back < tail_.size()
               ? tail_[(tail_size_ - 1 - back) % tail_.size()]
               : '\0';
  }
  /// Moves `back` in front of `word` if the tail has it there.
  [[nodiscard]] bool Match(std::string_view word,
                           std::size_t* back) const noexcept;
  void SkipBlank(std::size_t* back) const noexcept;
  /// "answer", or with `number` also "boxed{", and the words that may follow.
  [[nodiscard]] bool AnswerWord(std::size_t back, bool number,
                                std::size_t* before = nullptr) const noexcept;
  bool TakeWord(std::string_view word, std::size_t* back) const noexcept;
  [[nodiscard]] bool RejectsAnswer(std::size_t before) const noexcept;
  [[nodiscard]] bool LetterMayFollow() noexcept;
  [[nodiscard]] bool NumberMayFollow() const noexcept;

  ReasoningAnswerRule rule_;
  bool met_{false};
  Example example_{Example::kOutside};
  std::array<char, sizeof("is the answer") - 1> confirmation_{};
  std::uint8_t confirmation_size_{0};
  // A character that is not complete yet.
  std::uint8_t missing_{0};
  char32_t partial_{0};
  std::uint64_t read_{0};
  // The text in front, one byte per character: other than plain ones as 1 (an
  // arrow) or 2, and a run of white space as one of them.
  std::array<char, 64> tail_{};
  std::size_t tail_size_{0};
  // The possible answer.
  Open open_{Open::kNone};
  std::uint8_t marks_{0};
  std::uint8_t digits_{0};
  bool closed_{false};
  bool rejected_answer_{false};
  std::uint32_t value_{0};
  std::uint64_t end_{0};
  // The answer that is being repeated.
  std::uint32_t current_{UINT32_MAX};
  std::uint32_t times_{0};
  std::uint64_t counted_at_{0};
  // Features of the prefix up to the candidate statement.
  std::uint64_t first_at_{0};
  bool changed_{false};
  bool explicit_answer_{false};
  std::uint8_t peak_{0};
  // Count statements separately from the classifier's historical cue count.
  std::uint32_t statements_{0};
};

}  // namespace superroc::sampling

#endif  // SUPERROC_CORE_ANSWER_WATCH_HPP_
