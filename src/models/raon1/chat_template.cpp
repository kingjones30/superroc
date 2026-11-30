#include "src/models/raon1/chat_template.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

namespace superroc::models::raon1::chat {
namespace {

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>";

/// The template's `|trim` on a string: whitespace off both ends.
std::string Trim(std::string_view s) {
  const auto is_space = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
  };
  std::size_t begin = 0;
  std::size_t end = s.size();
  while (begin < end && is_space(s[begin])) {
    ++begin;
  }
  while (end > begin && is_space(s[end - 1])) {
    --end;
  }
  return std::string(s.substr(begin, end - begin));
}

bool HasPrefix(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool HasSuffix(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() &&
         s.substr(s.size() - suffix.size()) == suffix;
}

std::optional<std::string> Fail(std::string* error_msg, std::string what) {
  if (error_msg != nullptr) {
    *error_msg = std::move(what);
  }
  return std::nullopt;
}

/// The assistant body: the thinking block, the content, `<|im_end|>`.
std::string AssistantBody(std::string_view content, std::string_view reasoning,
                          bool preserve) {
  std::string out;
  const std::string reasoning_trimmed = Trim(reasoning);
  if (preserve && !reasoning_trimmed.empty()) {
    out += "<think>\n";
    out += reasoning_trimmed;
    out += "\n</think>\n\n";
  } else {
    out += "<think></think>\n\n";
  }
  out += content;
  out += kImEnd;
  return out;
}

}  // namespace

std::optional<std::string> RenderChat(const std::vector<Message>& messages,
                                      const RenderOptions& options,
                                      std::string* error_msg) {
  if (messages.empty()) {
    return Fail(error_msg, "No messages provided.");
  }

  std::string out;

  // A leading system turn is rendered before the loop and skipped inside it.
  if (messages[0].role == "system") {
    out += kImStart;
    out += "system\n";
    out += Trim(messages[0].content);
    out += kImEnd;
    out += "\n";
  }

  // The last user query that is not a tool response: turns before it may
  // drop their reasoning when truncate_history_thinking is set.
  std::size_t last_query_index = messages.size() - 1;
  for (std::size_t i = messages.size(); i-- > 0;) {
    const Message& m = messages[i];
    if (m.role != "user") {
      continue;
    }
    const std::string content = Trim(m.content);
    if (HasPrefix(content, "<tool_response>") &&
        HasSuffix(content, "</tool_response>")) {
      continue;
    }
    last_query_index = i;
    break;
  }

  for (std::size_t i = 0; i < messages.size(); ++i) {
    const Message& m = messages[i];
    std::string content = Trim(m.content);
    if (m.role == "system") {
      if (i != 0) {
        out += kImStart;
        out += "system\n";
        out += content;
        out += kImEnd;
        out += "\n";
      }
    } else if (m.role == "user") {
      out += kImStart;
      out += "user\n";
      out += content;
      out += kImEnd;
      out += "\n";
    } else if (m.role == "assistant") {
      std::string reasoning = m.reasoning;
      if (reasoning.empty() && HasPrefix(content, "<think>")) {
        const std::size_t close = content.find("</think>", 7);
        if (close != std::string::npos) {
          // reasoning = part before the close, newlines stripped (the
          // template's strip('\n') touches newlines only); content = what
          // follows, leading newlines off.
          std::string_view head =
              std::string_view(content).substr(7, close - 7);
          while (!head.empty() && head.front() == '\n') {
            head.remove_prefix(1);
          }
          while (!head.empty() && head.back() == '\n') {
            head.remove_suffix(1);
          }
          reasoning = std::string(head);
          std::string_view tail = std::string_view(content).substr(close + 8);
          while (!tail.empty() && tail.front() == '\n') {
            tail.remove_prefix(1);
          }
          content = std::string(tail);
        }
      }
      const bool preserve =
          !options.truncate_history_thinking || i > last_query_index;
      out += kImStart;
      out += "assistant\n";
      out += AssistantBody(content, reasoning, preserve);
      out += "\n";
    } else if (m.role == "tool") {
      if (i == 0) {
        return Fail(error_msg, "a tool turn cannot come first");
      }
      if (messages[i - 1].role != "tool") {
        out += kImStart;
        out += "user";
      }
      out += "\n<tool_response>\n";
      out += content;
      out += "\n</tool_response>";
      if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
        out += kImEnd;
        out += "\n";
      }
    } else {
      return Fail(error_msg, "Unexpected message role.");
    }
  }

  if (options.add_generation_prompt) {
    out += kImStart;
    out += "assistant\n";
    out += options.enable_thinking ? "<think>\n" : "<think></think>\n\n";
  }
  return out;
}

}  // namespace superroc::models::raon1::chat
