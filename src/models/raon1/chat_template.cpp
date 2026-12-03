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

/// The assistant body: the thinking block, the content, the tool calls (the
/// template's Qwen native framing, byte-identical to Qwen's AppendToolCalls
/// for the same inputs), `<|im_end|>`.
std::string AssistantBody(std::string_view content, std::string_view reasoning,
                          bool preserve,
                          const std::vector<ToolCall>& tool_calls,
                          std::string* error_msg, bool* failed) {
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
  bool first_call = true;
  for (const ToolCall& call : tool_calls) {
    if (call.name.empty()) {
      if (error_msg != nullptr) {
        *error_msg = "assistant tool call has no function name";
      }
      *failed = true;
      return {};
    }
    if (first_call) {
      // The template separates the first call from non-empty content with a
      // blank line and emits it bare otherwise; later calls take one newline.
      out += content.empty() ? "<tool_call>\n<function="
                             : "\n\n<tool_call>\n<function=";
    } else {
      out += "\n<tool_call>\n<function=";
    }
    first_call = false;
    out += call.name;
    out += ">\n";
    for (const ToolCallArgument& argument : call.arguments) {
      out += "<parameter=";
      out += argument.name;
      out += ">\n";
      out += argument.value;
      out += "\n</parameter>\n";
    }
    out += "</function>\n</tool_call>";
  }
  out += kImEnd;
  return out;
}

/// One tool object as the template's `tojson` dump would carry it: the full
/// client-supplied object when present (field order preserved), otherwise the
/// same `{"type": "function", "function": {...}}` shape the Qwen and Ling
/// renderers hand-build (matching the template's own example block).
std::string ToolToJson(const Tool& tool) {
  if (!tool.definition_json.empty()) {
    return tool.definition_json;
  }
  std::string out = "{\"type\": \"function\", \"function\": {\"name\": \"";
  out += tool.name;
  out += "\", \"description\": \"";
  out += tool.description;
  out += "\", \"parameters\": ";
  out +=
      tool.parameters_json.empty() ? std::string("{}") : tool.parameters_json;
  out += "}}";
  return out;
}

/// The tools-list system turn (template lines 57-72): the fixed instruction
/// block plus, when the first message is a non-empty system turn, that
/// content after a blank line. Verbatim from the template's own example.
void AppendToolsSystemTurn(std::string& out, const std::vector<Tool>& tools,
                           const std::vector<Message>& messages) {
  out += kImStart;
  out += "system\n";
  out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
  for (const Tool& tool : tools) {
    out += "\n";
    out += ToolToJson(tool);
  }
  out +=
      "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
      "following format with NO suffix:\n\n<tool_call>\n<function="
      "example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</"
      "parameter>\n<parameter=example_parameter_2>\nThis is the value for the "
      "second parameter\nthat can span\nmultiple lines\n</parameter>\n</"
      "function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls "
      "MUST follow the specified format: an inner <function=...></function> "
      "block must be nested within <tool_call></tool_call> XML tags\n- "
      "Required parameters MUST be specified\n- You may provide optional "
      "reasoning for your function call in natural language BEFORE the "
      "function call, but NOT after\n- If there is no function call "
      "available, answer the question like normal with your current knowledge "
      "and do not tell the user about function calls\n</IMPORTANT>";
  if (!messages.empty() && messages[0].role == "system") {
    const std::string content = Trim(messages[0].content);
    if (!content.empty()) {
      out += "\n\n";
      out += content;
    }
  }
  out += kImEnd;
  out += "\n";
}

}  // namespace

std::optional<std::string> RenderChat(const std::vector<Message>& messages,
                                      const RenderOptions& options,
                                      std::string* error_msg) {
  return RenderChat(messages, {}, options, error_msg);
}

std::optional<std::string> RenderChat(const std::vector<Message>& messages,
                                      const std::vector<Tool>& tools,
                                      const RenderOptions& options,
                                      std::string* error_msg) {
  if (messages.empty()) {
    return Fail(error_msg, "No messages provided.");
  }

  std::string out;

  if (!tools.empty()) {
    // A tools list replaces the plain leading-system turn with the template's
    // tools system turn (which already carries the leading system message).
    AppendToolsSystemTurn(out, tools, messages);
  } else if (messages[0].role == "system") {
    // A leading system turn is rendered before the loop and skipped inside it.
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
      bool body_failed = false;
      out += AssistantBody(content, reasoning, preserve, m.tool_calls,
                           error_msg, &body_failed);
      if (body_failed) {
        return std::nullopt;
      }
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
