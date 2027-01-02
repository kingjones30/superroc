#ifndef SUPERROC_CORE_THOUGHT_QUOTES_HPP_
#define SUPERROC_CORE_THOUGHT_QUOTES_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/answer_watch.hpp"

namespace superroc::sampling {

/// The tags of a thought.
struct ThoughtTags {
  std::string start;
  std::string end;
  /// The text of the tokens, for a sampler.
  std::shared_ptr<const TokenTexts> texts;
  /// What opens a call and is one token of the vocabulary. Each ends with '>'.
  std::vector<std::string> calls{};
  /// Whether the thought may quote `end`. Where the end that a limit writes
  /// could be taken for a quote, the first end counts.
  bool quotes_end{true};
  /// The model writes `start` itself, as the first text of its reply. Else the
  /// prompt opened the thought.
  bool model_opens{false};
};

/// Tells the tag that ends a thought from one that the thought only quotes.
///
/// A model that works on code about chat formats names "</think>" in its
/// thoughts, and writes the name with the same token as the real end. Taken for
/// the end, the rest of the thought reached the client as the answer, and calls
/// that the thought only quoted were made.
///
/// A tag is quoted in an open code block, in an open `code span` or "string",
/// also at the start of a line where that text goes on,
/// shortly behind an opener on the same line, as in "<think>...</think>", and
/// behind a blank or an opening sign, as a word of a sentence: "the tag
/// </think> marks", "a closing tag (</think>)". The real
/// end stands at the start of a line, where templates and forced ends write it,
/// or right behind the last sentence. Some models write the line break also
/// into a string: a tag behind a string that the line above opened and left
/// open is quoted too.
///
/// A real end taken for a quote costs more than the opposite: the answer would
/// arrive as a thought. Thoughts forget to close a quotation, so a string that
/// has run for a while and ended a sentence is none.
///
/// A tag that opens a call ends a thought as well. A model opens its calls with
/// the one token it was trained on, so an opener that the thought spells with
/// other tokens only shows how a call looks. Behind a real opener nothing of
/// that kind is marked: the arguments of the call stand there.
///
/// The sampler and the text of the reply read the same tokens with one of these
/// each, so both decide alike. A few words of state, cheap to copy.
class ThoughtQuotes {
public:
  /// Goes in front of the last character of a quoted tag, so that no reader of
  /// the text takes it for the end or for a call: a space without width.
  static constexpr std::string_view kMark = "\xE2\x80\x8B";

  ThoughtQuotes() = default;
  explicit ThoughtQuotes(std::shared_ptr<const ThoughtTags> tags)
      : tags_(std::move(tags)),
        inside_(tags_ && !tags_->end.empty() &&
                tags_->end.size() <= tail_.size() &&
                tags_->start.size() <= tail_.size()),
        waiting_(inside_ && tags_->model_opens && !tags_->start.empty()) {}

  /// Whether the thought is still open, or may still begin.
  [[nodiscard]] bool inside() const noexcept { return inside_; }

  /// Whether the reply had a thought.
  [[nodiscard]] bool opened() const noexcept { return tags_ && !waiting_; }

  /// Reads the text of the next token. Where that completes a quoted tag the
  /// result is the same text with `kMark` in it, else nothing. `cut`: the
  /// sampler ends the thought here, wherever it stands; that tag is the end.
  std::optional<std::string> Read(std::string_view text, bool cut = false) {
    std::optional<std::string> marked;
    for (std::size_t i = 0; i < text.size() && inside_; ++i) {
      if (waiting_) {
        Wait(text[i]);
        continue;
      }
      Step(text[i]);
      if (!EndsWith(tags_->end)) {
        if (!tags_->start.empty() && EndsWith(tags_->start))
          opener_ = 1;
        if (OpensCall(text)) {
          if (!marked)
            marked = std::string(text);
          marked->insert(marked->size() - (text.size() - i), kMark);
        }
        continue;
      }
      if (cut || !tags_->quotes_end || !Quoted()) {
        inside_ = false;
        break;
      }
      if (!marked)
        marked = std::string(text);
      marked->insert(marked->size() - (text.size() - i), kMark);
      Resume();
    }
    return marked;
  }

  /// The end tag as `Read` marks it.
  [[nodiscard]] static std::string Marked(std::string_view tag) {
    std::string marked(tag);
    if (!marked.empty())
      marked.insert(marked.size() - 1, kMark);
    return marked;
  }

private:
  // A quote that long is none: its end was forgotten, or never meant.
  static constexpr std::uint16_t kLongest = 400;
  // A string of code that holds a tag is short.
  static constexpr std::uint16_t kShort = 40;
  // "<think>...</think>", "<think> and </think>".
  static constexpr std::uint16_t kPair = 24;

  static bool Letter(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           static_cast<unsigned char>(c) >= 0x80;
  }

  // Reads the start tag that the model writes. Other text is an answer.
  void Wait(char c) noexcept {
    if (matched_ == 0 && (c == ' ' || c == '\t' || c == '\r' || c == '\n'))
      return;
    if (c != tags_->start[matched_])
      inside_ = false;
    else if (++matched_ == tags_->start.size())
      waiting_ = false;
  }

  // Whether the last characters spell a tag that opens a call. `text`: the
  // token that holds the last of them. The tag as one token is a call.
  [[nodiscard]] bool OpensCall(std::string_view text) noexcept {
    if (calling_ || previous_ != '>')
      return false;
    for (const auto& call : tags_->calls) {
      if (call.size() > tail_.size() || !EndsWith(call))
        continue;
      calling_ = text == call;
      return !calling_;
    }
    return false;
  }

  // Whether a quote mark behind the last characters opens a string: behind a
  // blank or an opening sign, and behind the prefix of a literal as in r"...".
  [[nodiscard]] bool Opens() const noexcept {
    constexpr std::string_view kBefore = " \t\n([{<=,:;>/+|";
    if (previous_ == 0 || kBefore.find(previous_) != std::string_view::npos)
      return true;
    constexpr std::string_view kPrefix = "rbfuRBFUL";
    return kPrefix.find(previous_) != std::string_view::npos &&
           !Letter(before_) && (before_ < '0' || before_ > '9');
  }

  // Whether text that has been open for `since` characters, and whose last one
  // is `last`, still is a string and not a quotation that nobody closed.
  [[nodiscard]] static bool Open(std::uint16_t since, char last) noexcept {
    return since != 0 &&
           (since <= kShort || (last != '.' && last != '!' && last != '?'));
  }

  // A string that a line break inside it only seemed to end goes on.
  void Resume() noexcept {
    if (!line_start_ || !behind_mark_)
      return;
    if (broken_ == '"')
      double_ = 1;
    else if (broken_ == '\'')
      single_ = 1;
  }

  static void Count(std::uint16_t& since) noexcept {
    if (since != 0 && ++since > kLongest)
      since = 0;
  }

  // Quote characters in a row are read when the row is over.
  void CloseRun() noexcept {
    if (run_ == 0)
      return;
    if (fence_ != 0) {
      if (run_char_ == fence_char_ && run_ >= fence_ &&
          (run_first_ || fence_line_))
        fence_ = 0;
    } else if (span_ == 0 && run_ >= 3 && run_first_) {
      fence_ = run_;
      fence_char_ = run_char_;
      fence_line_ = true;
    } else if (run_char_ == '`') {
      if (span_ == 0) {
        span_ = 1;
        span_size_ = run_;
      } else if (run_ == span_size_) {
        span_ = 0;
      }
    }
    run_ = 0;
  }

  void Step(char c) noexcept {
    if (run_ != 0 && c != run_char_)
      CloseRun();
    // "three r's" is no r'...' of a program.
    if (prefixed_ && Letter(c))
      single_ = 0;
    prefixed_ = false;
    if (apostrophe_) {
      // "it's" goes on, "...</b>'" is over.
      if (!Letter(c))
        single_ = 0;
      apostrophe_ = false;
    }
    if (c == '<') {
      line_start_ = previous_ == '\n' || previous_ == 0;
      // No sentence ends with a blank or an opening sign.
      constexpr std::string_view kOpening = " \t([{<=,;|/";
      word_ =
          previous_ != 0 && kOpening.find(previous_) != std::string_view::npos;
      last_ = previous_;
    }
    if (c == '\n') {
      const std::uint16_t since = span_ != 0     ? span_
                                  : double_ != 0 ? double_
                                                 : single_;
      broken_ = span_ != 0 ? '`' : double_ != 0 ? '"' : '\'';
      behind_mark_ = since == 1 ||
                     (since <= kShort && Open(since, previous_) &&
                      previous_ != '.' && previous_ != '!' && previous_ != '?');
      // A blank line ends a code span, any line end a string.
      if (first_)
        span_ = 0;
      first_ = true;
      fence_line_ = false;
      if (double_ > 1)
        double_ = 0;
      if (single_ > 1)
        single_ = 0;
      opener_ = 0;
    } else {
      Count(span_);
      Count(double_);
      Count(single_);
      if (opener_ != 0 && ++opener_ > kPair + tags_->end.size() + 1)
        opener_ = 0;
      if (c == '`' || c == '~') {
        if (run_ == 0) {
          run_char_ = c;
          run_first_ = first_;
        }
        if (run_ < 255)
          ++run_;
      } else if (fence_ == 0 && span_ == 0 && previous_ != '\\') {
        if (c == '"') {
          double_ = double_ == 0 && Opens() ? 1 : 0;
        } else if (c == '\'') {
          if (single_ == 0) {
            single_ = Opens() ? 1 : 0;
            prefixed_ = single_ != 0 && Letter(previous_);
          } else if (Letter(previous_)) {
            apostrophe_ = true;
          } else {
            single_ = 0;
          }
        }
      }
      if (c != ' ' && c != '\t' && c != '\r')
        first_ = false;
    }
    before_ = previous_;
    previous_ = c;
    tail_[at_] = c;
    at_ = static_cast<std::uint8_t>((at_ + 1) % tail_.size());
  }

  [[nodiscard]] bool EndsWith(std::string_view tag) const noexcept {
    for (std::size_t i = 0; i < tag.size(); ++i)
      if (tail_[(at_ + tail_.size() - tag.size() + i) % tail_.size()] != tag[i])
        return false;
    return true;
  }

  [[nodiscard]] bool Quoted() const noexcept {
    if (line_start_)
      return behind_mark_ || fence_ != 0;
    return word_ || fence_ != 0 || opener_ != 0 || Open(span_, last_) ||
           Open(double_, last_) || Open(single_, last_);
  }

  std::shared_ptr<const ThoughtTags> tags_;
  std::array<char, 16> tail_{};
  std::uint16_t span_{0};    // characters since a code span began, or 0
  std::uint16_t double_{0};  // the same of "
  std::uint16_t single_{0};  // the same of '
  std::uint16_t opener_{0};  // the same of the start tag
  std::uint8_t at_{0};
  std::uint8_t run_{0};
  std::uint8_t fence_{0};
  std::uint8_t span_size_{0};
  char run_char_{0};
  char fence_char_{0};
  char previous_{0};
  char before_{0};
  char last_{0};    // in front of the last '<'
  char broken_{0};  // the kind of string that the last line break is in
  bool run_first_{false};
  bool first_{true};         // only blanks on this line so far
  bool fence_line_{false};   // still on the line that opened the code block
  bool line_start_{false};   // the last '<' stands at the start of a line
  bool word_{false};         // the last '<' stands behind a blank or a '('
  bool behind_mark_{false};  // the last line ended inside a string
  bool prefixed_{false};     // the last character opened r'...' or the like
  bool apostrophe_{false};
  bool inside_{false};
  bool calling_{false};      // the thought has opened a call
  bool waiting_{false};      // for the start tag
  std::uint8_t matched_{0};  // characters of the start tag read so far
};

}  // namespace superroc::sampling

#endif  // SUPERROC_CORE_THOUGHT_QUOTES_HPP_
