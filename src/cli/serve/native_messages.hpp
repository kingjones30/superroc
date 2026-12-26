#ifndef SUPERROC_CLI_SERVE_NATIVE_MESSAGES_HPP_
#define SUPERROC_CLI_SERVE_NATIVE_MESSAGES_HPP_

#include <string>
#include <utility>

#include "src/models/qwen/chat_template.hpp"

namespace superroc::server {

/// One message of a request in the shape that the Ling 3 and Raon renderers
/// read: the role by name (a developer speaks as the system), the text, the
/// thought sent back and the calls.
template<typename Message>
[[nodiscard]] Message NativeMessage(const tokenization::ChatMessage& message) {
  using tokenization::ChatRole;
  Message out;
  switch (message.role) {
    case ChatRole::kSystem:
    case ChatRole::kDeveloper:
      out.role = "system";
      break;
    case ChatRole::kAssistant:
      out.role = "assistant";
      break;
    case ChatRole::kTool:
      out.role = "tool";
      break;
    case ChatRole::kUser:
      out.role = "user";
      break;
  }
  out.content = tokenization::TextWithInstructions(message);
  out.reasoning = message.thought;
  out.tool_calls.reserve(message.tool_calls.size());
  for (const auto& call : message.tool_calls) {
    auto& copy = out.tool_calls.emplace_back();
    copy.name = call.name;
    copy.arguments.reserve(call.arguments.size());
    for (const auto& argument : call.arguments)
      copy.arguments.push_back({argument.name, argument.value});
  }
  return out;
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_NATIVE_MESSAGES_HPP_
