#ifndef SUPERROC_MODELS_INKLING2_INKLING2_CHAT_HPP_
#define SUPERROC_MODELS_INKLING2_INKLING2_CHAT_HPP_

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/inkling2/vision/prompt.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {

/// Inkling 2 roles <|message_system|> <|message_user|> <|message_model|>
/// <|message_tool|>, content channels <|content_text|> <|content_thinking|>
/// <|content_xml|> <|content_invoke_tool_json|>, every message closed by
/// <|end_message|> and every assistant turn by <|content_model_end_sampling|>.
///
/// The official template never opens an assistant turn: the model writes
/// <|message_model|> itself, so `add_generation_prompt` is deliberately
/// ignored. Effort is `options.reasoning_strength` -- one of the template's
/// seven names ("none" "minimal" "low" "medium" "high" "xhigh" "max") or a
/// number in [0.0, 0.99]; empty means the template's own default ("high").
/// `options.reasoning_effort` is not read: Qwen's three-step scale has no
/// faithful spelling on Inkling's seven-step one.
[[nodiscard]] std::optional<std::string> Inkling2Render(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options = {}, std::string* error_msg = nullptr,
    std::vector<ContentSpan>* content_spans = nullptr);

/// `value` with the members of every object in the byte order of their names,
/// as Python's json.dumps(sort_keys=True) writes them. The prompt shows the
/// tools and earlier calls this way, and the model writes its own calls so.
[[nodiscard]] json::Value Inkling2SortedKeys(const json::Value& value);

/// Applies the usual thinking switches to the Inkling render options, which
/// ResolveQwenChatOptions filled from `reasoning`: enabled == false or a budget
/// of zero forces "none"; then a reasoning_strength stands as it is; then a set
/// effort maps to its template name; otherwise the strength is left empty (the
/// template default "high").
void Inkling2ApplyReasoning(const ReasoningOptions& reasoning,
                            ChatTemplateOptions* options);

/// The reasoning_effort levels a request can choose between, weakest first.
/// "max" is accepted too and renders as "xhigh".
[[nodiscard]] std::vector<std::string> Inkling2ReasoningEffortLevels();

/// Thinking off with tools: stands behind the last message. The model opens a
/// thought even at effort zero; where that is kept from opening it says it has
/// no such tool. Behind a closed thought it calls the tool that fits, and the
/// words decide: after "No thinking needed." it went on to think in ten of 24
/// tasks, after these in none.
inline constexpr std::string_view kInkling2ClosedThought =
    "<|message_model|><|content_thinking|>The tools above are mine to use. If "
    "one fits, I call it now.<|end_message|>";

/// Thinking off without tools: how the reply begins. Left alone the model opens
/// a thought at effort zero too, and the engine closes it at once: these
/// tokens, one pass for nearly each of them. The answer needs the closed
/// thought. Without it 122 of 150 school maths problems came out right, with it
/// 137.
inline constexpr std::string_view kInkling2AnswerOpening =
    "<|message_model|><|content_thinking|><|end_message|><|message_model|>"
    "<|content_text|>";
/// The thought at the beginning of it.
inline constexpr std::string_view kInkling2EmptyThought =
    "<|message_model|><|content_thinking|><|end_message|>";
static_assert(kInkling2AnswerOpening.starts_with(kInkling2EmptyThought));

/// True when the resolved effort is the template's zero ("none", 0). The model
/// still opens a thought at that level: whoever wants thinking off has to keep
/// the block from opening.
[[nodiscard]] bool Inkling2ThinkingOff(const ChatTemplateOptions& options);

/// Renders and tokenizes: framing bytes read as special tokens, message
/// content as text. A message that carries images uses the vision layout
/// (template, media split, one slot per merged patch). `image_slots` receives
/// those positions; null discards them. Text-only messages leave it empty.
[[nodiscard]] std::optional<std::vector<TokenId>> Inkling2RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr,
    std::vector<models::inkling2::vision::Placement>* image_slots = nullptr);

/// The reusable frontier of a text-only render, without rendering the
/// continuation: the template appends messages only (a message's bytes depend
/// on that message and the ones before it, and the effort line sits before the
/// first non-system message in every render that has one), so the render of
/// `messages` plus one empty user turn is the render of `messages` plus that
/// turn's framing, and the tokenizer splits the turn's opening role token off
/// before anything else (QwenTokenizer::Encode), so the continued ids are
/// `tokens` plus the turn's three. The frontier is the whole prompt, up to the
/// closed thought where it ends in one.
/// nullopt when the tokenizer does not split that token: the caller renders
/// the continuation itself, as before.
[[nodiscard]] std::optional<std::size_t> Inkling2StableFrontier(
    const QwenTokenizer& tokenizer, std::span<const TokenId> tokens);

// Incremental admission counters (SUPERROC_SERVE_INCREMENTAL_ADMIT) for the
// CPU self-check; the serve path never reads them.
[[nodiscard]] std::uint64_t Inkling2IncAdmitHitCount();
[[nodiscard]] std::uint64_t Inkling2IncAdmitMismatchCount();
void Inkling2IncAdmitResetForTest();

}  // namespace superroc::tokenization

#endif  // SUPERROC_MODELS_INKLING2_INKLING2_CHAT_HPP_
