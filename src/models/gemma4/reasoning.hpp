#ifndef SUPERROC_MODELS_GEMMA4_REASONING_HPP_
#define SUPERROC_MODELS_GEMMA4_REASONING_HPP_

#include <string>
#include <string_view>

/// Streaming splitter for Gemma 4's reasoning channel.
///
/// The model writes `<|channel>thought\n` ... `<channel|>` before the answer.
/// A parser that waits for the whole marker would stall whenever a token
/// boundary falls inside one, so this parser holds back only the longest
/// suffix of the pending text that could still become the marker it is
/// looking for, and flushes that suffix at Finish().
///
/// Text before the opening marker and everything after the closing marker is
/// content. A literal `<|channel` that never completes (for example inside a
/// code block after the answer) stays content. An empty thought block
/// (`<|channel>thought\n<channel|>`) yields empty reasoning.
namespace superroc::models::gemma4 {

class ReasoningChannelParser {
public:
  struct Delta {
    std::string reasoning;
    std::string content;
  };

  /// Feeds one token's text (or any chunk). Returns the text newly classified
  /// as reasoning and as content; the two are disjoint.
  [[nodiscard]] Delta Push(std::string_view chunk);

  /// Releases the held-back suffix into the stream that is open at the end.
  [[nodiscard]] Delta Finish();

private:
  enum class State : unsigned char {
    kBefore,     ///< before the opening marker: text is content
    kReasoning,  ///< inside the thought block
    kAfter,      ///< after the closing marker: text is content
  };

  State state_{State::kBefore};
  std::string pending_;
};

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_REASONING_HPP_
