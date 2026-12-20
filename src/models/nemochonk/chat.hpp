#ifndef SUPERROC_MODELS_NEMOCHONK_CHAT_HPP_
#define SUPERROC_MODELS_NEMOCHONK_CHAT_HPP_

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {

/// Pinned sha256 of tokenizer.chat_template in the NemoChonk-Nano GGUFs
/// (4,959 bytes: bos, [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS],
/// [INST], assistant [THINK] + text, [TOOL_CALLS]name[ARGS]{json},
/// [TOOL_RESULTS], [IMG], eos after an assistant turn).
inline constexpr std::string_view kNemoChonkChatTemplateSha256 =
    "4cd6d842cba2a13e460a2049cc8ced4a0dfcae4daf37648e20240170dc368986";

/// The template's control strings are single GGUF vocabulary entries of
/// token_type 3 (CONTROL), but the tokenizer does not register them as
/// special tokens for this pre-tokenizer, so writing them as text splits
/// them ("[INST]" -> 1091 213975 1093). The renderer therefore emits these
/// ids directly and tokenizes only the text between them. The ids are the
/// ones recorded in work/nc1/notes.md.
struct NemoChonkControlToken {
  std::string_view text;
  TokenId id;
};

inline constexpr NemoChonkControlToken kNemoChonkControlTokens[] = {
    {"<s>", 1},               {"</s>", 2},
    {"[INST]", 3},            {"[/INST]", 4},
    {"[AVAILABLE_TOOLS]", 5}, {"[/AVAILABLE_TOOLS]", 6},
    {"[TOOL_RESULTS]", 7},    {"[/TOOL_RESULTS]", 8},
    {"[TOOL_CALLS]", 9},      {"[IMG]", 10},
    {"[SYSTEM_PROMPT]", 17},  {"[/SYSTEM_PROMPT]", 18},
    {"[ARGS]", 32},           {"[THINK]", 34},
    {"[/THINK]", 35},         {"[MODEL_SETTINGS]", 36},
    {"[/MODEL_SETTINGS]", 37},
};

/// The id of a control string, or nullopt when the string is not one.
[[nodiscard]] std::optional<TokenId> NemoChonkControlTokenId(
    std::string_view text) noexcept;

/// The thought block's controls as vocabulary ids.
inline constexpr TokenId kNemoChonkThinkOpenId = 34;
inline constexpr TokenId kNemoChonkThinkCloseId = 35;

/// True when thinking must be off. The pinned template cannot express it (it
/// has low/high/max and no off level), so two request shapes mean off: a
/// request that disabled thinking (the serve surface maps reasoning_effort
/// none/off, chat_template_kwargs.enable_thinking false, chat_template_kwargs
/// .thinking_mode off/none and thinking.type disabled there), and a request
/// that asked for neither thinking nor an effort while the server's default
/// is the lowest level, which is this family's off. An effort the request
/// itself named, low included, is an ask and keeps thinking on.
[[nodiscard]] bool NemoChonkThinkingDisabled(
    const ReasoningOptions& reasoning) noexcept;

/// The assistant tokens that stand for an empty thought block ([THINK] then
/// [/THINK], both control ids). The template renders its smallest effort for a
/// request that disables thinking, and a prompt that ends with these two
/// tokens is one where the thought block is already closed, so the reply
/// starts as the answer instead of opening a thought block of its own.
[[nodiscard]] std::span<const TokenId> NemoChonkEmptyThinkPrefill() noexcept;

/// The template's `reasoning_effort` value for an engine effort. The engine
/// controls map off/none/minimal/low -> "low", default/medium/high -> "high",
/// xhigh/max -> "max" (work/nc1/notes.md).
[[nodiscard]] std::string_view NemoChonkReasoningEffort(
    QwenReasoningEffort effort) noexcept;

struct NemoChonkChatOptions {
  /// add_generation_prompt is carried for the engine's call shape, but the
  /// pinned template ignores it: a turn ends with "[/INST]" and the answer
  /// starts right after it, so both values render the same bytes.
  ChatTemplateOptions chat;
  /// JSON text of the template's `json_schema` setting (any JSON value,
  /// typically an object). nullopt means the setting is absent, the
  /// template's `json_schema is not none` false branch.
  std::optional<std::string> json_schema;
  /// Write an empty thought block before an assistant turn that carries no
  /// reasoning. The thinking-off shape sets this (its answer starts after
  /// [THINK][/THINK]), and so does the answer-only scoring variant of the
  /// in-turn perplexity run, the shape a turn takes when its answer needs no
  /// thought.
  bool empty_thought_block{false};
};

/// The engine's thinking controls as this template's single effort value:
/// disabled (off/none) and minimal/low -> "low", the default and
/// medium/high -> "high", xhigh/max -> "max". The disabled shape also writes
/// the empty thought block in history (see empty_thought_block), so a
/// conversation answered with thinking off renders the same ids it was
/// generated from. add_generation_prompt is the caller's (the template
/// renders the same bytes either way).
[[nodiscard]] NemoChonkChatOptions ResolveNemoChonkChatOptions(
    const ReasoningOptions& reasoning,
    bool add_generation_prompt = true) noexcept;

/// One assistant call read back from the response. `arguments_json` is the
/// text between [ARGS] and the next [TOOL_CALLS] (or the end of the turn),
/// trimmed; the renderer writes it back verbatim in history.
struct NemoChonkToolCall {
  std::string name;
  std::string arguments_json;
};

struct NemoChonkOutput {
  /// Text between [THINK] and [/THINK]; when [/THINK] never comes before eos
  /// this is everything after [THINK] and `content` is empty.
  std::string reasoning_content;
  /// The answer text. When the turn carries tool calls this is the text
  /// before the first [TOOL_CALLS].
  std::string content;
  std::vector<NemoChonkToolCall> tool_calls;
  bool ended_with_eos{false};
};

/// Renders the pinned template. Text parts are content (a control string a
/// client wrote stays the characters it wrote, read as text when tokenized);
/// every template control string is written as its control id.
[[nodiscard]] std::optional<std::string> NemoChonkRender(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const NemoChonkChatOptions& options = {},
    std::string* error_msg = nullptr);

/// Renders and tokenizes. The bos the template starts with is a control id;
/// Encode never adds one.
[[nodiscard]] std::optional<std::vector<TokenId>> NemoChonkRenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const NemoChonkChatOptions& options = {},
    std::string* error_msg = nullptr);

/// Reads a finished assistant turn: [THINK]..[/THINK] -> reasoning_content
/// (also when the closing tag never comes before eos), [TOOL_CALLS]name
/// [ARGS]{json} (one or more) -> tool_calls, eos (id 2) ends the turn.
[[nodiscard]] NemoChonkOutput ParseNemoChonkOutput(
    std::span<const TokenId> tokens, const QwenTokenizer& tokenizer);

/// The same parse over the reply's text. The template's controls are
/// vocabulary entries whose decoded bytes are their literal spellings, so a
/// caller that holds the served text (the transport) reads the same turn
/// here. `ended_with_eos` is false: text carries no token id, and the caller
/// knows the finish reason. Kept inline so every transport build that parses
/// a reply compiles it without a model library.
[[nodiscard]] inline NemoChonkOutput ParseNemoChonkText(std::string_view text) {
  NemoChonkOutput output;
  constexpr std::string_view kThinkOpen = "[THINK]";
  constexpr std::string_view kThinkClose = "[/THINK]";
  if (text.starts_with(kThinkOpen)) {
    const std::size_t body = kThinkOpen.size();
    const std::size_t close = text.find(kThinkClose, body);
    if (close == std::string_view::npos) {
      // The closing control never came before eos: everything after the
      // opener is reasoning and the answer is empty.
      output.reasoning_content = std::string(text.substr(body));
      return output;
    }
    output.reasoning_content = std::string(text.substr(body, close - body));
    text = text.substr(close + kThinkClose.size());
  }

  constexpr std::string_view kCallOpen = "[TOOL_CALLS]";
  constexpr std::string_view kArgsOpen = "[ARGS]";
  const std::size_t first_call = text.find(kCallOpen);
  if (first_call == std::string_view::npos) {
    output.content = std::string(text);
    return output;
  }
  output.content = std::string(text.substr(0, first_call));
  std::size_t position = first_call;
  while (position < text.size() && text.substr(position).starts_with(kCallOpen)) {
    const std::size_t call_begin = position;
    position += kCallOpen.size();
    const std::size_t args = text.find(kArgsOpen, position);
    if (args == std::string_view::npos) {
      // Without [ARGS] the bytes are not in the template's wire form; keep
      // them in the answer rather than inventing a call.
      output.content.append(text.substr(call_begin));
      return output;
    }
    NemoChonkToolCall call;
    call.name = std::string(text.substr(position, args - position));
    const std::size_t args_begin = args + kArgsOpen.size();
    const std::size_t next_call = text.find(kCallOpen, args_begin);
    const std::size_t args_end =
        next_call == std::string_view::npos ? text.size() : next_call;
    std::string_view raw =
        text.substr(args_begin, args_end - args_begin);
    while (!raw.empty() &&
           (raw.front() == ' ' || raw.front() == '\n' ||
            raw.front() == '\r' || raw.front() == '\t')) {
      raw.remove_prefix(1);
    }
    while (!raw.empty() &&
           (raw.back() == ' ' || raw.back() == '\n' || raw.back() == '\r' ||
            raw.back() == '\t')) {
      raw.remove_suffix(1);
    }
    call.arguments_json = std::string(raw);
    output.tool_calls.push_back(std::move(call));
    position = args_end;
  }
  if (position < text.size()) {
    output.content.append(text.substr(position));
  }
  return output;
}

}  // namespace superroc::tokenization

#endif  // SUPERROC_MODELS_NEMOCHONK_CHAT_HPP_
