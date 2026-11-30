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
/// closed thinking, and the generation prompt. Tool calls inside assistant
/// turns are rejected explicitly rather than approximated.
///
/// Two details that are byte-significant here:
///   * every content is trimmed (the template's `|trim`);
///   * the generation prompt opens the assistant turn with `<think>\n` when
///     thinking is on and with `<think></think>\n\n` when it is off, and an
///     assistant turn in the history that keeps no reasoning closes thinking
///     the same way.
namespace superroc::models::raon1::chat {

struct Message {
  /// "system", "user", "assistant" or "tool". Anything else is rejected.
  std::string role;
  std::string content;
  /// Assistant turns only: the reasoning to preserve. Empty means "close
  /// thinking" (`<think></think>`), which is also what the template does with
  /// an assistant turn that carries no reasoning.
  std::string reasoning;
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

/// Renders `messages` into the prompt string the model expects.
[[nodiscard]] std::optional<std::string> RenderChat(
    const std::vector<Message>& messages, const RenderOptions& options = {},
    std::string* error_msg = nullptr);

}  // namespace superroc::models::raon1::chat

#endif  // SUPERROC_MODELS_RAON1_CHAT_TEMPLATE_HPP_
