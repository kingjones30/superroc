#ifndef SUPERROC_MODELS_GLIMMER_GLIMMER_CHAT_HPP_
#define SUPERROC_MODELS_GLIMMER_GLIMMER_CHAT_HPP_

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {

/// Pinned sha256 of tokenizer.chat_template in both Muse Glimmer GGUFs.
inline constexpr std::string_view kGlimmerChatTemplateSha256 =
    "114f55ebdc1804c1af371197b9fdf2d6bb925966c9dfe46b73782a71bc07965e";

/// Thinking-off generation prompt when tools are offered: the prompt stops
/// after `to=` so the model picks a recipient (a tool or the user); the
/// server bans the reasoning `self` and intermediate `commentary` recipient
/// prefixes for the first generated token only (one-shot) and puts this
/// header back in front of the generated text for the parser.
inline constexpr std::string_view kGlimmerOffToolsGenerationPrompt =
    "<|start|>assistant to=";

/// The Glimmer generation prompt: thinking on opens the to=self reasoning
/// channel; thinking off opens the to=user answer channel when no tools are
/// offered (the model answers directly), or stops at `to=` with tools so the
/// model can choose a tool recipient or the user.
[[nodiscard]] constexpr std::string_view GlimmerGenerationPrompt(
    bool enable_thinking, bool has_tools = false) noexcept {
  if (enable_thinking) {
    return "<|start|>assistant";
  }
  return has_tools ? kGlimmerOffToolsGenerationPrompt
                   : "<|start|>assistant to=user<|message|>";
}

/// Whether a token's decoded text begins a banned recipient at the
/// thinking-off tools choice: the reasoning recipient `self` or the 1.5
/// intermediate `commentary` recipient, including a bare prefix token that
/// would complete into either (leading ASCII whitespace ignored), and every
/// whitespace-only token (no recipient starts with whitespace). Banning
/// `commentary` too keeps the one-shot first choice on `user` or a tool:
/// letting it through lets the model open a commentary block and then emit a
/// later `to=self` block once the ban has disarmed.
[[nodiscard]] constexpr bool GlimmerBansSelfRecipient(
    std::string_view decoded_token) noexcept {
  std::size_t at = 0;
  while (at < decoded_token.size() &&
         (decoded_token[at] == ' ' || decoded_token[at] == '\t' ||
          decoded_token[at] == '\n' || decoded_token[at] == '\r')) {
    ++at;
  }
  const std::string_view tail = decoded_token.substr(at);
  if (tail.empty()) {
    // A whitespace-only token: no recipient starts with whitespace, and
    // letting it through would disarm the one-shot ban before "self".
    return at > 0;
  }
  return tail.starts_with("self") || tail.starts_with("comment") ||
         std::string_view("self").starts_with(tail) ||
         std::string_view("commentary").starts_with(tail);
}

/// Vocabulary mask of the tokens banned for the first generated token after
/// the thinking-off tools prompt (`to=`): every token whose decoded text
/// begins with `self` or `commentary`, or is a prefix of either.
[[nodiscard]] std::vector<bool> GlimmerSelfRecipientBan(
    const QwenTokenizer& tokenizer);

/// The one token that closes a Glimmer tool-call header recipient (the
/// parser's kMuseMessage): a single-vocabulary special token whose text is
/// byte-literal. The recipient constraint releases only after it.
inline constexpr std::string_view kGlimmerRecipientEnd = "<|message|>";

/// True when `so_far` + `token_text` can still grow into an allowed
/// recipient: the concatenation is a prefix of some allowed recipient and
/// does not start with whitespace (no template recipient does; this also
/// refuses a whitespace-only `token_text` at the start of a recipient).
/// `allowed` holds the recipients exactly as the template writes them.
[[nodiscard]] bool GlimmerRecipientTokenAllowed(
    std::string_view so_far, std::string_view token_text,
    std::span<const std::string> allowed);

/// A tool-call header recipient exactly as the pinned 1.5 template writes a
/// name there: `esc` (control-sequence breaking: `<|` -> `< |`, `<image>` and
/// `<video>` lose their exact forms) plus `esc_header` (CR and LF become
/// spaces, so a recipient is always one header line).
[[nodiscard]] std::string GlimmerEscapeHeaderRecipient(std::string_view name);

/// The allowed recipient list for the thinking-off tools choice: `"user"`
/// (the turn-ending channel) plus every offered tool's recipient as the
/// template writes it — the bare tool name for function tools, the dotted
/// `namespace.member` name for 1.5 namespace tools — through the header
/// escape. Empty names are skipped.
[[nodiscard]] std::vector<std::string> GlimmerAllowedRecipients(
    std::span<const ChatTool> tools);

/// Reasoning-budget framing for the Glimmer to=self channel: the turn opens
/// after `<|start|>assistant`, a natural close is `<|eom|>`, and a spent
/// budget forces `<|eom|>` followed by the answer header so the answer
/// follows.
inline constexpr std::string_view kGlimmerReasoningStart = "assistant";
inline constexpr std::string_view kGlimmerReasoningForcedEnd =
    "<|eom|><|start|>assistant to=user<|message|>";
inline constexpr std::string_view kGlimmerReasoningEnd = "<|eom|>";

/// GLIMMER: Onyx ATEM render. Tool definitions are rendered (the pinned
/// template's render_tool_defs macro), as are tool-role messages and
/// assistant tool_calls. Image parts render as the pinned template's
/// `<|patch|>` marker, in message order; `image_offsets` receives each
/// marker's byte offset so the caller can expand it to vision tokens.
/// Encode must keep add_bos false: the template already emits bos_token.
[[nodiscard]] std::optional<std::string> GlimmerRender(  // audit J1
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr,
    std::vector<ContentSpan>* content_spans = nullptr,
    std::vector<std::size_t>* image_offsets = nullptr);

[[nodiscard]] std::optional<std::vector<TokenId>> GlimmerRenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr);

}  // namespace superroc::tokenization

#endif  // SUPERROC_MODELS_GLIMMER_GLIMMER_CHAT_HPP_
