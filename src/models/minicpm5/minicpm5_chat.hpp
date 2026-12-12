#ifndef SUPERROC_MODELS_MINICPM5_MINICPM5_CHAT_HPP_
#define SUPERROC_MODELS_MINICPM5_MINICPM5_CHAT_HPP_

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {

/// Pinned sha256 of tokenizer.chat_template (openbmb MiniCPM5).
inline constexpr std::string_view kMiniCpm5ChatTemplateSha256 =
    "cc945752db555d60949b16989df4ccfeb52a313d6b4b5c5229dd786e2e9fcf1c";

/// MiniCPM5 ChatML: <|im_start|>system/user/assistant, think blocks, XML
/// <function name="..."><param name="...">VALUE</param></function>.
[[nodiscard]] std::optional<std::string> MiniCpm5Render(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options = {}, std::string* error_msg = nullptr,
    std::vector<ContentSpan>* content_spans = nullptr);

[[nodiscard]] std::optional<std::vector<TokenId>> MiniCpm5RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr);

/// One MiniCPM5 call scanned from the start of `text`:
/// `<function name="NAME"><param name="P">VALUE</param>...</function>`.
struct MiniCpm5ToolCallScan {
  bool matched{false};
  std::size_t end{0};
  std::string name;
  std::vector<ChatMessage::ToolArgument> arguments;
  bool complete{false};
};

/// CDATA values are unwrapped. A call that has not closed is matched and
/// complete=false. Argument values stay strings until TypeMiniCpm5Arguments.
[[nodiscard]] MiniCpm5ToolCallScan ScanMiniCpm5ToolCall(std::string_view text);

/// VALUE stays a JSON string unless the parameters schema types that name as
/// number, integer, boolean, object, or array and the text parses as JSON.
void TypeMiniCpm5Arguments(MiniCpm5ToolCallScan& scan,
                           std::string_view parameters_json);

/// OpenAI tool_calls array for every complete call in `text`. Ids are
/// call_0, call_1, ... An unfinished call is not emitted.
[[nodiscard]] std::string MiniCpm5ToolCallsJson(
    std::string_view text, std::span<const ChatTool> tools);

}  // namespace superroc::tokenization

#endif  // SUPERROC_MODELS_MINICPM5_MINICPM5_CHAT_HPP_
