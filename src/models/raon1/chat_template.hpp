#ifndef SUPERROC_MODELS_RAON1_CHAT_TEMPLATE_HPP_
#define SUPERROC_MODELS_RAON1_CHAT_TEMPLATE_HPP_

#include <optional>
#include <string>
#include <vector>

/// C++ rendering of Raon-1 mini's chat template.
///
/// Transcribed from the model's own `tokenizer.chat_template` (Text-only
/// ChatML), because superroc does not embed a Jinja engine. The text paths
/// are implemented: system / user / assistant / tool turns, preserved or
/// closed thinking, the tools-list system turn, assistant tool calls in the
/// template's Qwen native `<tool_call><function=><parameter=>` framing, and
/// the generation prompt.
///
/// Two details that are byte-significant here:
///   * every content is trimmed (the template's `|trim`);
///   * the generation prompt opens the assistant turn with `<think>\n` when
///     thinking is on and with `<think></think>\n\n` when it is off, and an
///     assistant turn in the history that keeps no reasoning closes thinking
///     the same way.
namespace superroc::models::raon1::chat {

/// One tool offered to the model. `parameters_json` is the raw JSON of the
/// parameter object; `definition_json` is the complete client tool object
/// (`{"type":"function","function":{...}}`) with its field order preserved.
struct Tool {
  std::string name;
  std::string description;
  std::string parameters_json;
  std::string definition_json;
};

struct ToolCallArgument {
  std::string name;
  /// The value exactly as the caller supplies it: a raw string for string
  /// parameters, JSON text otherwise (the template dumps non-strings).
  std::string value;
};

struct ToolCall {
  std::string name;
  std::vector<ToolCallArgument> arguments;
};

struct Message {
  /// "system", "user", "assistant" or "tool". Anything else is rejected.
  std::string role;
  std::string content;
  /// Assistant turns only: the reasoning to preserve. Empty means "close
  /// thinking" (`<think></think>`), which is also what the template does with
  /// an assistant turn that carries no reasoning.
  std::string reasoning;
  /// Assistant turns only: tool calls the template renders with the Qwen
  /// native `<tool_call><function=...><parameter=...>` framing.
  std::vector<ToolCall> tool_calls;
};

struct RenderOptions {
  /// `add_generation_prompt`: appends the assistant opening turn.
  bool add_generation_prompt{true};
  /// `enable_thinking`: the template opens with `<think>\n` when it is true
  /// or undefined, and with `<think></think>\n\n` when it is false.
  bool enable_thinking{true};
  /// `truncate_history_thinking`: drops the reasoning of every assistant
  /// turn before the last user query when set.
  bool truncate_history_thinking{false};
};

/// Renders `messages` into the prompt string the model expects. When `tools`
/// is non-empty the template's tools system turn (tools block plus the
/// leading system message, if any) replaces the plain leading-system turn.
[[nodiscard]] std::optional<std::string> RenderChat(
    const std::vector<Message>& messages, const RenderOptions& options = {},
    std::string* error_msg = nullptr);
[[nodiscard]] std::optional<std::string> RenderChat(
    const std::vector<Message>& messages, const std::vector<Tool>& tools,
    const RenderOptions& options = {}, std::string* error_msg = nullptr);

}  // namespace superroc::models::raon1::chat

#endif  // SUPERROC_MODELS_RAON1_CHAT_TEMPLATE_HPP_
