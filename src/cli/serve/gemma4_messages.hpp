#ifndef SUPERROC_CLI_SERVE_GEMMA4_MESSAGES_HPP_
#define SUPERROC_CLI_SERVE_GEMMA4_MESSAGES_HPP_

#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/gemma4/chat_template.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::server {

inline std::string ToGemmaRoleName(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
    case tokenization::ChatRole::kDeveloper:
      return "system";
    case tokenization::ChatRole::kUser:
      return "user";
    case tokenization::ChatRole::kAssistant:
      return "assistant";
    case tokenization::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

/// A request's messages in the shape the Gemma 4 renderer reads. A tool result
/// keeps the id of its call (and the name a client gave it): the template
/// writes the tool's name in front of the result, and "unknown" without them.
inline std::vector<models::gemma4::chat::Message> ToGemmaMessages(
    std::span<const tokenization::ChatMessage> request) {
  std::vector<models::gemma4::chat::Message> messages;
  messages.reserve(request.size());
  for (const auto& m : request) {
    models::gemma4::chat::Message out;
    out.role = ToGemmaRoleName(m.role);
    // The template reads the content only: the server's framing behind it (a
    // response format's schema text) goes into the same turn, as the Qwen
    // template reads it. Empty for every request without one, so the prompts
    // of before are unchanged.
    out.content = json::Value(m.content + m.framing_suffix);
    out.reasoning = m.thought;
    out.name = m.name;
    out.tool_call_id = m.tool_call_id;
    out.tool_calls.reserve(m.tool_calls.size());
    for (const auto& c : m.tool_calls) {
      models::gemma4::chat::ToolCall call;
      call.name = c.name;
      call.id = c.id;
      // The template renders an object argument key by key (keys sorted).
      // A string argument arrives as its raw text (is_string, the HTTP
      // layer keeps strings verbatim), a typed one as its JSON text from
      // the request parse.
      auto arguments = json::Value::object();
      for (const auto& a : c.arguments) {
        if (a.is_string) {
          arguments[a.name] = json::Value(a.value);
          continue;
        }
        json::Value value;
        try {
          value = json::parse(a.value);
        } catch (const std::exception& error) {
          throw std::invalid_argument(
              "tool call argument '" + a.name +
              "' is not valid JSON: " + std::string(error.what()));
        }
        arguments[a.name] =
            value.is_null() ? json::Value(a.value) : std::move(value);
      }
      call.arguments = std::move(arguments);
      out.tool_calls.push_back(std::move(call));
    }
    messages.push_back(std::move(out));
  }
  return messages;
}

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_GEMMA4_MESSAGES_HPP_
