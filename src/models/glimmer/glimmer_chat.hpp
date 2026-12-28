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

/// What the template itself ends a prompt with: the model writes the rest of
/// the header, " to=" and whom the message is for.
inline constexpr std::string_view kGlimmerGenerationPrompt =
    "<|start|>assistant";

/// The closed thought the engine plants with thinking off and tools: the
/// empty to=self message that opens the model's choice.
inline constexpr std::string_view kGlimmerClosedThought =
    "<|start|>assistant to=self<|message|><|eom|>";

/// The Glimmer generation prompt. The template knows no thinking-off prompt.
/// Without tools or pictures the engine opens the message to the user itself.
/// With tools the recipient is the model's to choose, which it learned to do
/// behind a thought: an empty one stands in front, else it answers without the
/// tool it needs. (Of 20 requests that need a tool, the first message went to
/// one in 20 with Glimmer 1.5 and in 18 with 1.0, where the other two ask for
/// a sentence first; of 20 that need none, in none.) The prompt must not
/// go on to `to=`: the vocabulary spells a recipient with its equals sign
/// ("=user", "=get"), and behind a bare "=" the model finds none of them.
///
/// With a picture and no tools the same empty thought stands in front of the
/// message to the user: without it the model thinks aloud into the reply.
[[nodiscard]] constexpr std::string_view GlimmerGenerationPrompt(
    bool enable_thinking, bool has_tools = false,
    bool has_images = false) noexcept {
  if (enable_thinking)
    return kGlimmerGenerationPrompt;
  if (has_tools)
    return "<|start|>assistant to=self<|message|><|eom|>"
           "<|start|>assistant";
  if (has_images)
    return "<|start|>assistant to=self<|message|><|eom|>"
           "<|start|>assistant to=user<|message|>";
  return "<|start|>assistant to=user<|message|>";
}

static_assert(
    GlimmerGenerationPrompt(false, true).starts_with(kGlimmerClosedThought));
static_assert(GlimmerGenerationPrompt(false, false, true)
                  .starts_with(kGlimmerClosedThought));

/// How many tokens at the end of a prompt the next turn may hold in another
/// form. With thinking off and tools, or thinking off with a picture, the
/// history does not repeat the empty thought, and a client that drops the
/// reply goes on with a message of the user: only the last `<|start|>` in
/// front of the reply is sure to stay. Zero for the prompts whose end the
/// history repeats as it is.
[[nodiscard]] std::size_t GlimmerPassingTokens(const QwenTokenizer& tokenizer,
                                               bool enable_thinking,
                                               bool has_tools,
                                               bool has_images = false);

/// The one token that closes a Glimmer tool-call header recipient (the
/// parser's kMuseMessage): a single-vocabulary special token whose text is
/// byte-literal. The recipient constraint releases only after it.
inline constexpr std::string_view kGlimmerRecipientEnd = "<|message|>";

/// The rest of a message's header: what begins it, and what stands between
/// that and the recipient.
inline constexpr std::string_view kGlimmerMessageStart = "<|start|>";
inline constexpr std::string_view kGlimmerMessageHeader = "assistant to=";

/// What a call begins with, behind the header that names its tool.
inline constexpr std::string_view kGlimmerCallStart =
    "<atem:function_calls>\n<atem:invoke name=\"";
/// What ends a call, and what then closes the block it stands in.
inline constexpr std::string_view kGlimmerCallEnd = "</atem:invoke>";
inline constexpr std::string_view kGlimmerCallClose =
    "\n</atem:function_calls>";

/// A tool-call header recipient exactly as the pinned 1.5 template writes a
/// name there: `esc` (control-sequence breaking: `<|` -> `< |`, `<image>` and
/// `<video>` lose their exact forms) plus `esc_header` (CR and LF become
/// spaces, so a recipient is always one header line).
[[nodiscard]] std::string GlimmerEscapeHeaderRecipient(std::string_view name);

/// Every offered tool as the recipient of a call, spelled as the template
/// writes it: the bare tool name for function tools, the dotted
/// `namespace.member` name for 1.5 namespace tools, both through the header
/// escape. Empty names are skipped.
[[nodiscard]] std::vector<std::string> GlimmerCallRecipients(
    std::span<const ChatTool> tools);

/// Reasoning-budget framing for the Glimmer to=self channel: behind
/// `<|start|>assistant` the model writes the recipient itself, and only a
/// message to itself is a thought. A natural close is `<|eom|>`, and a spent
/// budget forces `<|eom|>` followed by the answer header so the answer
/// follows.
inline constexpr std::string_view kGlimmerReasoningStart =
    " to=self<|message|>";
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
