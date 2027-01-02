#ifndef SUPERROC_MODELS_HY4_FLASH_CHAT_HPP_
#define SUPERROC_MODELS_HY4_FLASH_CHAT_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {

/// The control words of Hy4.1 Flash. Every one of them is a single entry of
/// the vocabulary, so the renderer writes them as their ids and tokenizes only
/// the text between them; the ids are the same for both public templates (the
/// maker's ":opensource" and the ":6124c78e" of the other public file), so
/// both endings work.
///
/// The ids are the ones of the added tokens of the Hy4.1 Flash
/// tokenizer.json, checked against it.
struct Hy4ControlWords {
  TokenId hy_start{120000};
  TokenId hy_middle{120001};
  TokenId hy_end{120025};
  TokenId think_open{120029};
  TokenId think_close{120030};
  TokenId tool_call_open{120033};
  TokenId tool_call_close{120034};
  TokenId tool_calls_open{120035};
  TokenId tool_calls_close{120036};
  TokenId tool_response_open{120037};
  TokenId tool_response_close{120038};
  TokenId reasoning_mode{120039};
  TokenId arg_key_open{120040};
  TokenId arg_key_close{120041};
  TokenId arg_value_open{120042};
  TokenId arg_value_close{120043};
  /// The ending of the control words in the text the renderer writes. It is
  /// the text only: the ids above do not depend on it.
  std::string suffix{":opensource"};
};

/// The spellings of the control words, for the text the renderer writes and
/// the parser reads.
struct Hy4Spellings {
  std::string hy_start;
  std::string hy_middle;
  std::string hy_end;
  std::string think_open;
  std::string think_close;
  std::string tool_call_open;
  std::string tool_call_close;
  std::string tool_calls_open;
  std::string tool_calls_close;
  std::string tool_response_open;
  std::string tool_response_close;
  std::string reasoning_mode;
  std::string arg_key_open;
  std::string arg_key_close;
  std::string arg_value_open;
  std::string arg_value_close;
};

/// The spellings that go with the control words.
[[nodiscard]] Hy4Spellings Hy4MakeSpellings(const Hy4ControlWords& words);

/// The options of the renderer.
struct Hy4ChatOptions {
  /// The reasoning effort, written as the word it is given. The word a
  /// template allows is Hy4Effort's business.
  std::string effort{"high"};
  bool add_generation_prompt{true};
  /// The template's own default is that a conversation with tools keeps the
  /// thoughts of its history. A value here is the caller's.
  std::optional<bool> preserved_thinking{};
  Hy4ControlWords control_words{};
};

/// Renders the conversation the way the maker's template renders it: the
/// leading system message with the tools and the reasoning effort, the
/// thoughts of the history as the template keeps them, the tool results
/// clustered and ordered by the ids of the calls they answer, and the
/// arguments in the order they were given.
///
/// The control words are written out as the text of the ending the control
/// words carry.
[[nodiscard]] std::optional<std::string> RenderHy4Chat(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const Hy4ChatOptions& options = {}, std::string* error_msg = nullptr);

/// The same prompt as ids: every control word is its own id and the text
/// between them is tokenized.
[[nodiscard]] std::optional<std::vector<TokenId>> RenderHy4ChatIds(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const Hy4ChatOptions& options = {},
    std::string* error_msg = nullptr);

/// The effort word a template allows. The template itself says which of
/// max, high, low and no_think it takes, after "reasoning_effort not in [",
/// and the word is mapped onto that list: none, off, minimal and no_think
/// are no_think; low is low when the template lists it and high otherwise;
/// medium and high are high; xhigh and max are max when the template lists
/// it and high otherwise.
[[nodiscard]] std::string Hy4Effort(std::string_view word,
                                    std::string_view template_text);

/// One tool call of a reply.
struct Hy4ReplyToolCall {
  std::string name;
  std::vector<ChatMessage::ToolArgument> arguments;
};

/// A reply split into its parts.
struct Hy4Reply {
  /// The text between the thought markers.
  std::string thought;
  /// The text of the answer, before the tool calls.
  std::string answer;
  /// The text behind the tool calls block. A block that was never closed
  /// stands here as well.
  std::string trailing;
  std::vector<Hy4ReplyToolCall> tool_calls;
};

/// Splits a reply into its thought, its answer and its tool calls. The ids
/// are read with the tokenizer, so the control words are the ids they are.
[[nodiscard]] Hy4Reply ParseHy4Reply(std::span<const TokenId> tokens,
                                     const QwenTokenizer& tokenizer,
                                     std::span<const ChatTool> tools = {},
                                     const Hy4ControlWords& words = {});

/// The same split over the text of a reply. The control words are the
/// spellings the control words carry.
[[nodiscard]] Hy4Reply ParseHy4ReplyText(std::string_view text,
                                         std::span<const ChatTool> tools = {},
                                         const Hy4ControlWords& words = {});

}  // namespace superroc::tokenization

#endif  // SUPERROC_MODELS_HY4_FLASH_CHAT_HPP_
