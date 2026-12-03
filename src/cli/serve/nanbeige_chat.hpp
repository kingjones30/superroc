#pragma once

#include <optional>
#include <span>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::server {

/// Super ROC: Nanbeige 4.3 chat GGUF detection. A llama-architecture GGUF is
/// Nanbeige chat when its tokenizer.chat_template opens ChatML assistant turns
/// that reason inside  thinking. Every other llama model keeps the plain
/// concatenation renderer, so a base model served by the same binary does not
/// change behaviour.
[[nodiscard]] bool IsNanbeigeChat(const core::GgufReader& reader);

/// Super ROC: native render of the Nanbeige 4.3 chat template — ChatML plus a
/// reasoning block, the template's default system lines, grouped tool results
/// and the XML tool-call dialect that Super ROC already parses as
/// ToolFormat::kQwen. Returns nullopt with `error_msg` set when the template
/// itself refuses the conversation (a system message that is not the first
/// turn). The caller tokenizes the result, so a rendered string is the whole
/// prompt including the generation prompt.
[[nodiscard]] std::optional<std::string> NanbeigeRender(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options = {},
    std::string* error_msg = nullptr);

}  // namespace superroc::server
