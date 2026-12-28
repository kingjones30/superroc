#ifndef SUPERROC_SERVER_TEXT_CALL_WATCH_HPP_
#define SUPERROC_SERVER_TEXT_CALL_WATCH_HPP_

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace superroc::server {

/// Recognizes a tool call that a model starts to write as plain text.
///
/// Some clients declare tools and also describe a text form of the call in
/// their prompt. A model that follows the prompt then writes
/// `{"tool": "write", ...` (often in a ```json fence) in its answer: the
/// client gets no call, and code inside such a string is often not valid JSON.
/// The opening alone tells: an object whose first key is one of a few names
/// and whose value is the name of a declared tool. Fed with the pieces of a
/// reply, the watch holds the first pieces of the answer back while they can
/// still become that opening; the caller then replaces them with the model's
/// own call form. Text that is anything else is let go at its first character
/// that does not fit.
class TextCallWatch {
public:
  struct Rules {
    /// The declared tools.
    std::vector<std::string> names;
    /// Opens the thought of a model that writes the opener itself. Empty when
    /// the reply starts inside its thought or without one.
    std::string thought_start;
    /// Close the thought. Empty for a reply without one.
    std::vector<std::string> thought_ends;
    /// Opens a call of the model's own form. A thought that ends with its first
    /// characters leaves nothing to watch for.
    std::string call_opener;
    /// The reply starts inside the thought.
    bool in_thought{false};
  };

  enum class Verdict {
    kPublish,  ///< Send this piece, and what was held before it.
    kHold,     ///< Keep this piece back; the next one decides.
    kCall,     ///< The held pieces and this one open a call of `name()`.
  };

  explicit TextCallWatch(Rules rules)
      : rules_(std::move(rules)),
        phase_(rules_.names.empty()           ? Phase::kDone
               : rules_.in_thought            ? Phase::kThought
               : rules_.thought_start.empty() ? Phase::kAnswer
                                              : Phase::kStart) {}

  /// Nothing is watched any more: every further piece is sent as it is.
  [[nodiscard]] bool done() const noexcept { return phase_ == Phase::kDone; }
  /// The declared tool of a kCall verdict.
  [[nodiscard]] const std::string& name() const noexcept { return name_; }

  [[nodiscard]] Verdict Feed(std::string_view piece) {
    switch (phase_) {
      case Phase::kDone:
        return Verdict::kPublish;
      case Phase::kStart: {
        text_ += piece;
        const std::string_view start = rules_.thought_start;
        if (text_.starts_with(start)) {
          phase_ = Phase::kThought;
          return Thought(std::exchange(text_, {}).substr(start.size()));
        }
        if (start.starts_with(text_))
          return Verdict::kPublish;
        // No thought: the answer started with the first piece. A reply whose
        // first pieces were sent already is left alone.
        if (text_.size() != piece.size())
          return Finish();
        text_.clear();
        phase_ = Phase::kAnswer;
        return Answer(piece);
      }
      case Phase::kThought:
        return Thought(piece);
      case Phase::kAnswer:
        return Answer(piece);
    }
    return Verdict::kPublish;
  }

private:
  enum class Phase { kStart, kThought, kAnswer, kDone };
  enum class Fit { kNo, kOpen, kCall };

  /// The longest opening that is worth waiting for besides the name itself.
  static constexpr std::size_t kMaxOpening = 64;

  Verdict Finish() {
    phase_ = Phase::kDone;
    text_.clear();
    return Verdict::kPublish;
  }

  Verdict Thought(std::string_view piece) {
    text_ += piece;
    std::size_t longest = 0;
    std::size_t at = std::string::npos;
    const std::string* found = nullptr;
    for (const std::string& end : rules_.thought_ends) {
      if (end.empty())
        continue;
      longest = std::max(longest, end.size());
      const std::size_t hit = text_.find(end);
      if (hit < at) {
        at = hit;
        found = &end;
      }
    }
    if (found == nullptr) {
      if (text_.size() > longest)
        text_.erase(0, text_.size() - longest);
      return Verdict::kPublish;
    }
    // A call of the model's own form ends the thought, too; and an answer that
    // begins inside the piece that ends the thought is sent with it.
    if (rules_.call_opener.starts_with(*found) ||
        at + found->size() != text_.size())
      return Finish();
    text_.clear();
    phase_ = Phase::kAnswer;
    return Verdict::kPublish;
  }

  Verdict Answer(std::string_view piece) {
    text_ += piece;
    switch (Match(text_)) {
      case Fit::kNo:
        return Finish();
      case Fit::kOpen:
        return Verdict::kHold;
      case Fit::kCall:
        phase_ = Phase::kDone;
        return Verdict::kCall;
    }
    return Finish();
  }

  static void SkipSpace(std::string_view text, std::size_t* at) {
    while (*at < text.size() && (text[*at] == ' ' || text[*at] == '\n' ||
                                 text[*at] == '\r' || text[*at] == '\t'))
      ++*at;
  }

  /// Reads a quoted word at `at` that has to be one of `words`. kCall when it
  /// is complete, kOpen when the text ends before that shows.
  template<class Words>
  static Fit Word(std::string_view text, std::size_t* at, const Words& words,
                  std::string* word) {
    if (*at == text.size())
      return Fit::kOpen;
    if (text[*at] != '"')
      return Fit::kNo;
    const std::size_t begin = *at + 1;
    const std::size_t end = text.find('"', begin);
    const std::string_view read =
        text.substr(begin, end == std::string_view::npos ? end : end - begin);
    const bool complete = end != std::string_view::npos;
    const auto fits = [&](std::string_view w) {
      return complete ? w == read : w.starts_with(read);
    };
    if (std::ranges::none_of(words, fits))
      return Fit::kNo;
    if (!complete)
      return Fit::kOpen;
    word->assign(read);
    *at = end + 1;
    return Fit::kCall;
  }

  Fit Match(std::string_view text) {
    static constexpr std::string_view kFence = "```";
    static constexpr std::string_view kKeys[] = {"tool", "name", "function",
                                                 "action", "tool_name"};
    std::size_t longest_name = 0;
    for (const std::string& name : rules_.names)
      longest_name = std::max(longest_name, name.size());
    std::size_t at = 0;
    SkipSpace(text, &at);
    if (at < text.size() && text[at] == '`') {
      const std::string_view rest = text.substr(at);
      if (!rest.starts_with(kFence))
        return kFence.starts_with(rest) ? Fit::kOpen : Fit::kNo;
      at += kFence.size();
      // The language of the fence is the model's guess: json, or that of the
      // code inside the call.
      while (at < text.size() &&
             (std::isalnum(static_cast<unsigned char>(text[at])) != 0 ||
              text[at] == '_' || text[at] == '+' || text[at] == '-'))
        ++at;
      SkipSpace(text, &at);
    }
    std::string word;
    Fit fit = Fit::kOpen;
    if (at < text.size() && text[at] != '{')
      return Fit::kNo;
    if (at < text.size()) {
      ++at;
      SkipSpace(text, &at);
      fit = Word(text, &at, kKeys, &word);
      if (fit == Fit::kCall) {
        SkipSpace(text, &at);
        if (at == text.size()) {
          fit = Fit::kOpen;
        } else if (text[at] != ':') {
          fit = Fit::kNo;
        } else {
          ++at;
          SkipSpace(text, &at);
          fit = Word(text, &at, rules_.names, &name_);
        }
      }
    }
    if (fit == Fit::kOpen && text.size() > kMaxOpening + longest_name)
      return Fit::kNo;
    return fit;
  }

  Rules rules_;
  Phase phase_;
  /// kStart: the reply so far. kThought: its last characters. kAnswer: the
  /// answer so far, all of it held.
  std::string text_;
  std::string name_;
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_TEXT_CALL_WATCH_HPP_
