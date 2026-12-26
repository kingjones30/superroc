#ifndef SUPERROC_MODELS_GLIMMER_GLIMMER15_CHAT_HPP_
#define SUPERROC_MODELS_GLIMMER_GLIMMER15_CHAT_HPP_

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {

/// Pinned sha256 of the 1.5 chat template (17,034 bytes, the HF repo's
/// chat_template.jinja). A 1.0 file keeps the 1.0 pins and GlimmerRender.
inline constexpr std::string_view kGlimmer15ChatTemplateSha256 =
    "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3";

/// True when the GGUF's tokenizer.chat_template is the pinned 1.5 template.
[[nodiscard]] bool HasGlimmer15Template(const core::GgufReader& reader);

/// The reasoning_effort levels a request can choose between, weakest first:
/// the 1.0 template's low, medium and high, or the 1.5 template's low, medium
/// and xhigh ("high" is accepted and renders as the template's default, which
/// is its xhigh).
[[nodiscard]] std::vector<std::string> GlimmerReasoningEffortLevels(
    bool template_15);

/// 1.5 native render: esc() neutralizes control sequences in caller text,
/// image parts render as <|patch|>, tools carry namespaces and deferral, and
/// assistant turns open to=self / to=commentary / to=<tool> / to=user.
/// `image_offsets` receives each marker's byte offset so the caller can
/// expand it to vision tokens. Encode must keep add_bos false: the template
/// already emits bos_token.
[[nodiscard]] std::optional<std::string> Glimmer15Render(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr,
    std::vector<ContentSpan>* content_spans = nullptr,
    std::vector<std::size_t>* image_offsets = nullptr);

[[nodiscard]] std::optional<std::vector<TokenId>> Glimmer15RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr);

}  // namespace superroc::tokenization

#endif  // SUPERROC_MODELS_GLIMMER_GLIMMER15_CHAT_HPP_
