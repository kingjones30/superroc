#ifndef SUPERROC_SERVER_REPLY_SPANS_HPP_
#define SUPERROC_SERVER_REPLY_SPANS_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/thought_quotes.hpp"

namespace superroc::server {

/// How the raw text of a reply tells thought from answer, for one model family
/// and one request. The stop sequences and the count of thinking tokens read
/// replies through it. The default is a reply that is all answer.
struct ReplySpans {
  enum class Begin : std::uint8_t {
    kAnswer,
    /// The prompt opened a thought.
    kThought,
    /// A thought when the first text is one of `thought_starts`, else answer.
    kMayThink,
    /// Framing: a header has to come first.
    kFraming,
  };
  Begin begin{Begin::kAnswer};
  std::vector<std::string> thought_starts;
  std::vector<std::string> thought_ends;
  /// What opens a call. Inside a thought it ends the thought too.
  std::vector<std::string> call_starts;
  /// Families that write a reply as messages: what opens an answer message and
  /// what ends one. Text outside a message is framing.
  std::vector<std::string> answer_starts;
  std::vector<std::string> answer_ends;
  /// A thought may open inside an answer, not only at the start of the reply.
  bool reopens{false};
  /// Set where the thought may quote its own end:
  /// `SamplingConfig::thought_tags` of the request. The text of the reply marks
  /// such an end.
  std::shared_ptr<const sampling::ThoughtTags> quotes{};

  /// Whether the reply can hold anything but answer text.
  [[nodiscard]] bool may_think() const {
    return begin != Begin::kAnswer || !answer_ends.empty() ||
           (reopens && !thought_starts.empty());
  }
  /// Whether `text` contains one of the tags.
  [[nodiscard]] bool HasTag(std::string_view text) const {
    for (const auto* tags : {&thought_starts, &thought_ends, &call_starts,
                             &answer_starts, &answer_ends})
      for (const auto& tag : *tags)
        if (text.find(tag) != std::string_view::npos)
          return true;
    return false;
  }
};

/// Follows a reply and says of its text what is thought, answer or framing.
class ReplySpanReader {
public:
  enum class Part : std::uint8_t { kAnswer, kThought, kFraming };
  struct Step {
    /// Bytes at the front of the text that belong to `part`.
    std::size_t size{0};
    Part part{Part::kAnswer};
    /// The rest may still grow into a tag: read it again with more text.
    bool done{false};
  };

  explicit ReplySpanReader(ReplySpans spans = {}) : spans_(std::move(spans)) {
    for (auto* tags :
         {&spans_.thought_starts, &spans_.thought_ends, &spans_.call_starts,
          &spans_.answer_starts, &spans_.answer_ends})
      std::erase_if(*tags, [](const std::string& tag) { return tag.empty(); });
    using Begin = ReplySpans::Begin;
    may_open_ =
        spans_.begin == Begin::kMayThink && !spans_.thought_starts.empty();
    part_ = spans_.begin == Begin::kThought   ? Part::kThought
            : spans_.begin == Begin::kFraming ? Part::kFraming
                                              : Part::kAnswer;
  }

  [[nodiscard]] const ReplySpans& spans() const { return spans_; }
  [[nodiscard]] bool in_thought() const { return part_ == Part::kThought; }

  /// Whether all text from here on is answer.
  [[nodiscard]] bool settled() const {
    return part_ == Part::kAnswer && !may_open_ && spans_.answer_ends.empty() &&
           !(spans_.reopens && !spans_.thought_starts.empty());
  }

  /// Reads the front of `text`, everything not read so far. With `final` no
  /// more text comes.
  Step Next(std::string_view text, bool final) {
    if (text.empty())
      return {.part = part_, .done = true};
    if (settled())
      return {.size = text.size(), .part = part_, .done = true};
    if (may_open_)
      return Open(text, final);
    // The tag that starts first ends the part.
    Tag next;
    const auto look = [&](const std::vector<std::string>& tags, Part then) {
      for (const auto& tag : tags) {
        const auto position = text.find(tag);
        if (position < next.position)
          next = {.position = position, .size = tag.size(), .then = then};
        next.held = std::max(next.held, HeldPrefix(text, tag));
      }
    };
    if (part_ == Part::kThought) {
      look(spans_.thought_ends,
           spans_.answer_starts.empty() ? Part::kAnswer : Part::kFraming);
      look(spans_.call_starts, Part::kAnswer);
    } else if (part_ == Part::kFraming) {
      look(spans_.thought_starts, Part::kThought);
      look(spans_.answer_starts, Part::kAnswer);
    } else {
      if (spans_.reopens)
        look(spans_.thought_starts, Part::kThought);
      look(spans_.answer_ends, Part::kFraming);
    }
    if (next.position == std::string_view::npos) {
      const auto held = final ? 0 : next.held;
      return {.size = text.size() - held, .part = part_, .done = true};
    }
    if (next.position > 0)
      return {.size = next.position, .part = part_};
    part_ = next.then;
    return {.size = next.size, .part = Part::kFraming};
  }

private:
  struct Tag {
    std::size_t position{std::string_view::npos};
    std::size_t size{0};
    std::size_t held{0};
    Part then{Part::kAnswer};
  };

  // Whether the reply opens with a thought; blanks may come first.
  Step Open(std::string_view text, bool final) {
    const auto first = text.find_first_not_of(" \t\r\n");
    const auto start = first == std::string_view::npos ? std::string_view{}
                                                       : text.substr(first);
    for (const auto& tag : spans_.thought_starts) {
      if (start.starts_with(tag)) {
        may_open_ = false;
        part_ = Part::kThought;
        return {.size = first + tag.size(), .part = Part::kFraming};
      }
      if (!final && std::string_view(tag).starts_with(start))
        return {.part = part_, .done = true};
    }
    may_open_ = false;
    return {.part = part_};
  }

  // The longest tail of `text` that is the start of `tag`.
  static std::size_t HeldPrefix(std::string_view text, std::string_view tag) {
    for (auto size = std::min(text.size(), tag.size() - 1); size > 0; --size)
      if (text.ends_with(tag.substr(0, size)))
        return size;
    return 0;
  }

  ReplySpans spans_;
  Part part_{Part::kAnswer};
  bool may_open_{false};
};

/// How many tokens of a reply are thinking: the ones that begin inside a
/// thought, its tags not counted. `text_of` gives the text of one token. A
/// thought that mentions a call tag and goes on ends at its own end tag.
/// `thought_end`: the scheduler found the end of the first thought in the last
/// one of that many tokens; 0 when it did not look.
template<typename Token, typename TextOf>
[[nodiscard]] std::size_t CountThinkingTokens(ReplySpans spans,
                                              const std::vector<Token>& tokens,
                                              const TextOf& text_of,
                                              std::size_t thought_end = 0) {
  const auto calls = std::exchange(spans.call_starts, {});
  ReplySpanReader reader(spans);
  if (reader.settled())
    return 0;
  sampling::ThoughtQuotes quotes(spans.quotes);
  std::size_t count = 0;
  std::string pending;
  // Where the tokens whose part is not known yet begin in `pending`.
  std::deque<std::size_t> begins;
  const auto read = [&](bool final) {
    while (true) {
      const auto step = reader.Next(pending, final);
      while (!begins.empty() && begins.front() < step.size) {
        count += step.part == ReplySpanReader::Part::kThought;
        begins.pop_front();
      }
      for (auto& begin : begins)
        begin -= step.size;
      pending.erase(0, step.size);
      if (step.done)
        return;
    }
  };
  std::size_t read_tokens = 0;
  for (const auto& token : tokens) {
    ++read_tokens;
    begins.push_back(pending.size());
    const auto text = text_of(token);
    const auto marked = quotes.inside()
                            ? quotes.Read(text, read_tokens == thought_end)
                            : std::optional<std::string>();
    pending += marked ? std::string_view(*marked) : std::string_view(text);
    read(false);
    if (reader.settled())
      return count;
  }
  read(true);
  if (reader.in_thought() && !calls.empty()) {
    // The thought never closed: a call ended it.
    spans.thought_ends.insert(spans.thought_ends.end(), calls.begin(),
                              calls.end());
    return CountThinkingTokens(std::move(spans), tokens, text_of, thought_end);
  }
  return count;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_REPLY_SPANS_HPP_
