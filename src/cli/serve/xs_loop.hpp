#ifndef SUPERROC_SERVER_XS_LOOP_HPP_
#define SUPERROC_SERVER_XS_LOOP_HPP_

#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::server {

/// Compare one position across the last three cycles. Never infer a match
/// from truncated fields. The caller checks all positions for longer cycles.
[[nodiscard]] inline std::size_t XsRepeatedToolRoundsAtStride(
    std::span<const tokenization::ChatMessage> messages,
    std::size_t period) noexcept {
  using Role = tokenization::ChatRole;
  constexpr std::size_t kMaxBytes = 64 * 1024;
  constexpr std::size_t kMaxName = 256;
  constexpr std::size_t kMaxArguments = 32;
  // All callers bound the field length before scanning. A blank response
  // can contain nonbreaking or ideographic spaces from a rendered page.
  const auto blank = [](std::string_view text) {
    const auto size = static_cast<std::int32_t>(text.size());
    for (std::int32_t i = 0; i < size;) {
      UChar32 cp;
      U8_NEXT(text.data(), i, size, cp);
      if (cp < 0)
        return true;
      if (!u_isUWhiteSpace(cp))
        return false;
    }
    return true;
  };
  if (period == 0 || period > 3 || messages.size() < 2 + 2 * period)
    return 0;

  const auto& latest = messages[messages.size() - 2];
  const auto& result = messages.back();
  std::size_t rounds = 0;
  for (std::size_t i = 0; i < 3 && messages.size() >= 2 + 2 * i * period; ++i) {
    const auto end = messages.size() - 2 * i * period;
    const auto& assistant = messages[end - 2];
    const auto& tool = messages[end - 1];
    if (assistant.role != Role::kAssistant || tool.role != Role::kTool ||
        assistant.tool_calls.size() != 1 || !tool.tool_calls.empty() ||
        !assistant.images.empty() || !tool.images.empty() ||
        !assistant.tool_call_id.empty() || !tool.thought.empty() ||
        assistant.content.size() > kMaxBytes ||
        assistant.name.size() > kMaxName || tool.content.size() > kMaxBytes ||
        blank(tool.content))
      break;

    const auto& call = assistant.tool_calls.front();
    // Some clients omit both IDs. Reject one-sided or conflicting IDs.
    if (call.name.size() > kMaxName || blank(call.name) ||
        call.id.size() > kMaxName || call.id != tool.tool_call_id ||
        (!tool.name.empty() && tool.name != call.name) ||
        call.arguments.size() > kMaxArguments)
      break;

    // The first iteration validates latest's single call. Ignore private
    // reasoning and per-round IDs when comparing observable actions.
    const auto& reference = latest.tool_calls.front();
    if (rounds &&
        (call.name != reference.name || assistant.name != latest.name ||
         assistant.content != latest.content ||
         tool.content != result.content ||
         call.arguments.size() != reference.arguments.size()))
      break;

    std::size_t remaining = kMaxBytes;
    for (std::size_t i = 0; i < call.arguments.size(); ++i) {
      const auto& arg = call.arguments[i];
      const auto& ref = reference.arguments[i];
      if (arg.name.size() > kMaxName || blank(arg.name) ||
          arg.value.size() > remaining || arg.name != ref.name ||
          arg.is_string != ref.is_string || arg.value != ref.value)
        return rounds >= 2 ? rounds : 0;
      remaining -= arg.value.size();
      for (std::size_t j = 0; j < i; ++j)
        if (arg.name == call.arguments[j].name)
          return rounds >= 2 ? rounds : 0;
    }
    ++rounds;
  }
  return rounds >= 2 ? rounds : 0;
}

/// Polling may legitimately repeat. This signal alone never stops a call.
[[nodiscard]] inline std::size_t XsRepeatedToolRounds(
    const std::vector<tokenization::ChatMessage>& messages) noexcept {
  return XsRepeatedToolRoundsAtStride(messages, 1);
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_XS_LOOP_HPP_
