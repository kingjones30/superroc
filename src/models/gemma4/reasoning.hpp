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

  /// True while the parser is inside a thought block: a Push whose delta has
  /// both channels released the reasoning first (the block closed), otherwise
  /// the content first (the block opened).
  [[nodiscard]] bool in_reasoning() const noexcept {
    return state_ == State::kReasoning;
  }

  /// The PROMPT opened the thought channel (thinking on: the template's
  /// generation prompt writes `<|channel>thought\n`), so the reply starts
  /// inside the reasoning phase. The model sometimes re-emits its own
  /// opening marker; those first bytes are skipped once. Call before the
  /// first Push.
  void StartInThought() noexcept {
    state_ = State::kReasoning;
    start_in_thought_ = true;
  }

  /// Longest proper prefix of `marker` that is a suffix of `text` -- the
  /// bytes a streaming caller must keep back so a marker that splits across
  /// chunks is never mistaken for prose. Exposed for the streaming filter,
  /// which feeds the parser only the bytes it can already classify.
  [[nodiscard]] static std::size_t HeldBackLength(std::string_view text,
                                                  std::string_view marker);

private:
  enum class State : unsigned char {
    kBefore,     ///< before the opening marker: text is content
    kReasoning,  ///< inside the thought block
    kAfter,      ///< after the closing marker: text is content
  };

  State state_{State::kBefore};
  std::string pending_;
  /// Set by StartInThought: the first Push resolves a possibly re-emitted
  /// leading opening marker before the reasoning scan starts.
  bool start_in_thought_{false};
};

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_REASONING_HPP_
