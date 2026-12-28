// Where a raw reply holds its thought and its answer: stop sequences belong to
// the answer, and the usage counts the tokens of the thought. The replies are
// written the way each model family writes them, cut into pieces at any byte.

#include "src/cli/serve/reply_spans.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/stop_sequences.hpp"

namespace {

using superroc::server::CountThinkingTokens;
using superroc::server::ReplySpans;
using superroc::server::StopSequenceFilter;
using Begin = ReplySpans::Begin;

void Expect(bool condition, const std::string& message) {
  if (condition)
    return;
  std::cerr << "Assertion failed: " << message << "\n";
  std::exit(1);
}

// The prompt opened the thought; <tool_call> counts when tools are offered.
ReplySpans PromptOpened(bool tools = false) {
  ReplySpans spans{.begin = Begin::kThought,
                   .thought_starts = {"<think>"},
                   .thought_ends = {"</think>"}};
  if (tools)
    spans.call_starts = {"<tool_call>"};
  return spans;
}

// The model opens the thought itself, when it thinks.
ReplySpans ModelOpened(bool tools = false) {
  auto spans = PromptOpened(tools);
  spans.begin = Begin::kMayThink;
  return spans;
}

ReplySpans Blocks() {
  return {.begin = Begin::kAnswer,
          .thought_starts = {"<|content_thinking|>"},
          .thought_ends = {"<|end_message|>"},
          .answer_starts = {"<|content_text|>", "<|content_invoke_tool_json|>"},
          .answer_ends = {"<|message_model|>", "<|end_message|>"},
          .reopens = true};
}

ReplySpans Channels(bool header_first) {
  return {.begin = header_first ? Begin::kFraming : Begin::kAnswer,
          .thought_starts = {" to=self<|message|>", " to= self<|message|>"},
          .thought_ends = {"<|eom|>", "<|eot|>"},
          .answer_starts = {"<|message|>"},
          .answer_ends = {"<|eom|>", "<|eot|>"}};
}

ReplySpans ThoughtChannel() {
  return {.begin = Begin::kMayThink,
          .thought_starts = {"<|channel>thought\n"},
          .thought_ends = {"<channel|>"},
          .reopens = true};
}

// The text before the stop sequence and the sequence that matched, the same
// for every split of the reply.
void Stops(const ReplySpans& spans, const std::vector<std::string>& sequences,
           const std::string& text, const std::string& expected,
           const std::string& matched) {
  for (std::size_t split = 0; split <= text.size() + 1; ++split) {
    StopSequenceFilter filter(sequences, spans);
    std::string output;
    if (split > text.size()) {
      for (const char byte : text)
        output += filter.Push(std::string_view(&byte, 1));
    } else {
      output += filter.Push(std::string_view(text).substr(0, split));
      output += filter.Push(std::string_view(text).substr(split));
    }
    output += filter.Finish();
    Expect(output == expected, "stop in [" + text + "] split at " +
                                   std::to_string(split) + " gave [" + output +
                                   "]");
    Expect(filter.stopped() == !matched.empty(),
           "stop found or not in [" + text + "]");
    if (filter.stopped())
      Expect(filter.matched_sequence() == matched,
             "the sequence that stopped [" + text + "]");
  }
}

void TestStopsBelongToTheAnswer() {
  // The model opens the thought itself.
  Stops(ModelOpened(), {"\n\n"}, "<think>One.\n\nTwo.</think>Yes.\n\nMore.",
        "<think>One.\n\nTwo.</think>Yes.", "\n\n");
  Stops(ModelOpened(), {"\n\n"}, "\n<think>One.\n\nTwo.",
        "\n<think>One.\n\nTwo.", "");
  // The tags are no answer either: thinking off is an empty thought.
  Stops(ModelOpened(), {">"}, "<think></think>a > b", "<think></think>a ", ">");
  Stops(ModelOpened(), {"think"}, "<think></think>I think so.",
        "<think></think>I ", "think");
  // Without a thought all of it is answer, a tag later on too.
  Stops(ModelOpened(), {"STOP"}, "a STOP b", "a ", "STOP");
  Stops(ModelOpened(), {"STOP"}, "The tag <think> STOP", "The tag <think> ",
        "STOP");
  Stops(ModelOpened(), {"<"}, "<", "<", "");
  Stops(ModelOpened(), {"\n"}, "\nHi", "", "\n");
  // A call ends the thought only when tools are offered.
  Stops(PromptOpened(true), {"STOP"}, "plan <tool_call>a STOP",
        "plan <tool_call>a ", "STOP");
  Stops(PromptOpened(false), {"STOP"}, "write <tool_call> STOP</think>ok STOP",
        "write <tool_call> STOP</think>ok ", "STOP");
  // A sequence that names a boundary is matched everywhere.
  Stops(ModelOpened(), {"</think>"}, "<think>a</think>b", "<think>a",
        "</think>");
  // Message blocks: every block with its own header.
  const std::string blocks =
      "<|message_model|><|content_thinking|>a. b.<|end_message|>"
      "<|message_model|><|content_text|>c";
  Stops(Blocks(), {"."}, blocks + ". d.<|end_message|>", blocks, ".");
  Stops(Blocks(), {"message", "|"}, blocks + "<|end_message|>",
        blocks + "<|end_message|>", "");
  Stops(Blocks(), {"."},
        blocks +
            "<|end_message|><|message_model|><|content_thinking|>e."
            "<|end_message|><|message_model|><|content_text|>f.",
        blocks +
            "<|end_message|><|message_model|><|content_thinking|>e."
            "<|end_message|><|message_model|><|content_text|>f",
        ".");
  // A possible tag can defer a complete stop. Preserve the preceding
  // answer until the tag is confirmed or the next bytes disprove it.
  Stops(Blocks(), {"x<"}, "ok x<plain", "ok ", "x<");
  Stops(Blocks(), {"x<|en", "en"}, "ok x<|endless", "ok ", "x<|en");
  Stops(Blocks(), {"x<"}, "ok x<|end_message|>", "ok x<|end_message|>", "");
  Stops(Blocks(), {"ab<|", "b<"}, "aaab<|else", "aaa", "b<");
  // A block reply without any header, as under a JSON grammar.
  Stops(Blocks(), {"}"}, "{\"a\":1}", "{\"a\":1", "}");
  // A sequence cannot match across the framing between two messages.
  Stops(Blocks(), {"cd"}, "<|content_text|>c<|end_message|><|content_text|>d",
        "<|content_text|>c<|end_message|><|content_text|>d", "");
  // Message channels.
  const std::string thought = " to=self<|message|>a. to b.<|eom|>";
  Stops(Channels(true), {".", " to"},
        thought + "<|start|>assistant to=user<|message|>c to d.",
        thought + "<|start|>assistant to=user<|message|>c", " to");
  Stops(Channels(true), {"user", "assistant"}, " to=user<|message|>Hello user",
        " to=user<|message|>Hello ", "user");
  Stops(Channels(false), {"."},
        "a<|eom|><|start|>assistant to=self<|message|>b.<|eom|>"
        "<|start|>assistant to=user<|message|>c.",
        "a<|eom|><|start|>assistant to=self<|message|>b.<|eom|>"
        "<|start|>assistant to=user<|message|>c",
        ".");
  // A thought channel, also a second one.
  Stops(ThoughtChannel(), {"."},
        "<|channel>thought\na.<channel|>b<|channel>thought\nc.<channel|>d.",
        "<|channel>thought\na.<channel|>b<|channel>thought\nc.<channel|>d",
        ".");
  // Without spans nothing changes.
  Stops({}, {"STOP"}, "<think>a STOP", "<think>a ", "STOP");
}

std::size_t Count(const ReplySpans& spans,
                  const std::vector<std::string>& tokens) {
  return CountThinkingTokens(spans, tokens,
                             [](const std::string& token) { return token; });
}

void ExpectCount(const ReplySpans& spans,
                 const std::vector<std::string>& tokens, std::size_t expected,
                 const std::string& what) {
  const auto got = Count(spans, tokens);
  Expect(got == expected, what + ": counted " + std::to_string(got) + ", not " +
                              std::to_string(expected));
}

void TestThinkingTokensAreCounted() {
  ExpectCount(PromptOpened(), {"a", "b", "\n", "</think>", "c"}, 3,
              "a thought the prompt opened");
  ExpectCount(PromptOpened(), {"<think>", "a", "</think>", "c"}, 2,
              "a tag repeated inside the thought is thinking");
  ExpectCount(PromptOpened(), {"a", "b"}, 2, "a thought that never closed");
  ExpectCount(PromptOpened(), {"</think>", "c"}, 0, "a thought closed at once");
  ExpectCount(PromptOpened(true),
              {"a", "<tool_call>", "\n", "x", "</tool_call>"}, 1,
              "a call ended the thought");
  ExpectCount(PromptOpened(true),
              {"use", "<tool_call>", "then", "</think>", "ok"}, 3,
              "a call tag that is only mentioned");
  ExpectCount(PromptOpened(false), {"a", "<tool_call>", "b"}, 3,
              "a call tag without tools");
  ExpectCount(ModelOpened(), {"<think>", "a", "b", "</think>", "c"}, 2,
              "a thought the model opened");
  ExpectCount(ModelOpened(), {"\n", "<", "think", ">", "a", "</think>", "c"}, 1,
              "a tag of several tokens");
  ExpectCount(ModelOpened(), {"The", " <think>", " tag", "</think>"}, 0,
              "a tag in the answer");
  ExpectCount(ModelOpened(), {"<think>", "</think>", "c"}, 0,
              "an empty thought");
  ExpectCount(ModelOpened(), {"Yes", "."}, 0, "no thought at all");
  ExpectCount({}, {"a", "</think>"}, 0, "a family without thinking");
  ExpectCount(
      Blocks(),
      {"<|message_model|>", "<|content_thinking|>", "a", "b", "<|end_message|>",
       "<|message_model|>", "<|content_text|>", "c", "<|end_message|>",
       "<|message_model|>", "<|content_thinking|>", "d", "<|end_message|>"},
      3, "thoughts in two blocks");
  ExpectCount(Channels(true),
              {" to", "=self", "<|message|>", "a", " b", "<|eom|>", "<|start|>",
               "assistant", " to", "=user", "<|message|>", "c", " to", "=self"},
              2, "a thought message");
  ExpectCount(Channels(true), {" to", "=user", "<|message|>", "c"}, 0,
              "an answer message alone");
  ExpectCount(Channels(true), {" to", "=self", "<|message|>", "a", " b"}, 2,
              "a thought message that was cut");
  ExpectCount(ThoughtChannel(),
              {"<|channel>", "thought", "\n", "a", "b", "<channel|>", "c"}, 2,
              "a thought channel");
}

}  // namespace

int main() {
  TestStopsBelongToTheAnswer();
  TestThinkingTokensAreCounted();
  std::cout << "All reply span tests passed\n";
  return 0;
}
