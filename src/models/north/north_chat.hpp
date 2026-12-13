#ifndef SUPERROC_MODELS_NORTH_NORTH_CHAT_HPP_
#define SUPERROC_MODELS_NORTH_NORTH_CHAT_HPP_

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {

/// Pinned sha256 of tokenizer.chat_template (publisher template, carried
/// by the stock file).
inline constexpr std::string_view kNorthChatTemplateSha256 =
    "d8366efb9f07c571da620ce6a924594fc52c80273a0fbb46a38b643972df95fd";
/// The seat file's template: same renders, with `is not none` guards added
/// to four loops.
inline constexpr std::string_view kNorthSeatChatTemplateSha256 =
    "f7287caba6e436a1b2471b07d048d38a72f0eaca13d05d200380ef9e58baf579";

/// North Mini Code chat format: the platform/tools system turn, developer
/// and role turns in <|START_TEXT|> blocks, thinking in
/// <|START_THINKING|> blocks, tool calls as a JSON array in
/// <|START_ACTION|>, tool results in <|START_TOOL_RESULT|>.
[[nodiscard]] std::optional<std::string> NorthRender(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options = {}, std::string* error_msg = nullptr,
    std::vector<ContentSpan>* content_spans = nullptr);

[[nodiscard]] std::optional<std::vector<TokenId>> NorthRenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr);

/// One tool call scanned from a <|START_ACTION|> block.
struct NorthToolCallScan {
  bool matched{false};
  bool complete{false};
  std::size_t end{0};
  std::string name;
  std::string arguments_json;
};

/// Offset of the <|END_ACTION|> that closes a block whose body starts at
/// `from`. Markers inside JSON strings, including after an escaped quote
/// or an escaped backslash, do not close the block. Returns npos when the
/// block is still open.
[[nodiscard]] std::size_t FindNorthActionClose(std::string_view text,
                                               std::size_t from);

/// The calls of the first complete <|START_ACTION|>[...]<|END_ACTION|>
/// block in `text`. A block that has not closed (or whose JSON does not
/// parse) completes no call.
[[nodiscard]] std::vector<NorthToolCallScan> ScanNorthToolCalls(
    std::string_view text);

/// OpenAI tool_calls array for every complete call in `text`. Ids are
/// call_0, call_1, ... An unfinished block emits nothing.
[[nodiscard]] std::string NorthToolCallsJson(std::string_view text,
                                             std::span<const ChatTool> tools);

}  // namespace superroc::tokenization

#endif  // SUPERROC_MODELS_NORTH_NORTH_CHAT_HPP_
