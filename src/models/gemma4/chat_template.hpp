#ifndef SUPERROC_MODELS_GEMMA4_CHAT_TEMPLATE_HPP_
#define SUPERROC_MODELS_GEMMA4_CHAT_TEMPLATE_HPP_

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"

/// C++ rendering of Gemma 4's own `tokenizer.chat_template`.
///
/// Transcribed from the artifact's Jinja source because superroc does not
/// embed a Jinja engine. The text paths are implemented: the system /
/// developer preamble (including the `<|tool>` tool-declaration block the
/// template writes there, byte for byte), user, assistant ("model") and tool
/// turns, preserved reasoning (the `<|channel>thought ... <channel|>`
/// channel), assistant tool calls in the template's `call:name{key:value}`
/// framing, standalone `role: "tool"` responses, multi-part text content and
/// the image / audio / video markers.
///
/// Two byte-significant details:
///   * the template's `bos_token` prefix is NOT emitted here: the artifact
///     sets `tokenizer.ggml.add_bos_token = true`, the tokenizer prepends BOS,
///     and the reference server's /apply-template output drops it the same
///     way. The rendered text starts at `<|turn>`.
///   * every rendered content is trimmed like the template's `|trim`;
///     assistant content is first stripped of any `<|channel>` reasoning.
///
/// Thinking: `enable_thinking` puts `<|think|>` at the top of the first
/// system turn (creating that turn when there is no system message). With
/// `add_generation_prompt`, thinking off opens the model turn with an empty
/// thought block (`<|channel>thought\n<channel|>`).
namespace superroc::models::gemma4::chat {

using Json = superroc::json::Value;

/// One tool call of an assistant turn. `arguments` follows the template's
/// three shapes: an object (rendered key by key, keys sorted), null (nothing
/// between the braces), or a string (an already-serialized object whose
/// outer braces are stripped).
struct ToolCall {
  std::string name;
  std::string id;
  Json arguments;
};

/// A tool response embedded on an assistant turn (the template's legacy
/// `tool_responses` field).
struct ToolResponse {
  std::string name;
  Json response;
};

struct Message {
  /// "system", "developer", "user", "assistant" or "tool".
  std::string role;
  /// A string, or an array of parts with "type" and "text" members.
  Json content;
  /// Assistant turns only: the reasoning channel to keep. Empty means no
  /// reasoning block.
  std::string reasoning;
  /// Assistant turns only.
  std::vector<ToolCall> tool_calls;
  /// Assistant turns only: responses embedded Google/Gemma-style.
  std::vector<ToolResponse> tool_responses;
  /// `role: "tool"` turns only.
  std::string name;
  std::string tool_call_id;
};

struct RenderOptions {
  bool add_generation_prompt{true};
  /// The last message is an assistant's text that the model goes on with: its
  /// turn stays open behind the text, and no new one is opened.
  bool continue_final_message{false};
  /// The template's `enable_thinking` (default false in the artifact).
  bool enable_thinking{false};
  /// The template's `preserve_thinking`.
  bool preserve_thinking{false};
  /// The request's declared tools: each entry is the client's tool object
  /// (`{"type":"function","function":{...}}`), rendered as one
  /// `<|tool>declaration:...<tool|>` inside the system preamble, exactly
  /// where the template puts them. Declaring tools alone opens that preamble
  /// even with no system message and thinking off.
  std::vector<Json> tools;
};

/// Renders `messages` into the prompt text the model expects (without BOS).
/// Nullopt and `error_msg` only on malformed input: `content` of a non-tool
/// message that is neither a string nor an array.
[[nodiscard]] std::optional<std::string> RenderChat(
    const std::vector<Message>& messages, const RenderOptions& options = {},
    std::string* error_msg = nullptr);

/// Trims Python's `str.strip()` whitespace set (ASCII whitespace plus the
/// Unicode space separators). Exposed for the tests.
[[nodiscard]] std::string TrimSpace(std::string_view text);

/// The template's `strip_thinking` macro: drops every `<|channel>` ...
/// `<channel|>` thought segment, then trims.
[[nodiscard]] std::string StripThinking(std::string_view text);

}  // namespace superroc::models::gemma4::chat

#endif  // SUPERROC_MODELS_GEMMA4_CHAT_TEMPLATE_HPP_
