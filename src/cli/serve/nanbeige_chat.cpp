#include "src/cli/serve/nanbeige_chat.hpp"

#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/qwen/chat_json.hpp"

namespace superroc::server {
namespace {

using tokenization::ChatMessage;
using tokenization::ChatRole;
using tokenization::ChatTemplateOptions;
using tokenization::ChatTool;

// The GGUF template's default system turns, byte for byte.
constexpr std::string_view kDefaultSystem =
    "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";
constexpr std::string_view kToolsDefaultSystem =
    "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，"
    "你需要进行一个或多个函数/"
    "工具调用以实现目的，请尽量尝试探索通过工具解决问题。"
    "\n如果没有一个函数可以使用，请直接使用自然语言回复用户。"
    "\n如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要"
    "信息。"
    "\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复"
    "用户。";

constexpr std::string_view kToolsIntro =
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML "
    "tags:\n<tools>";

constexpr std::string_view kToolsPreamble =
    "\n</tools>\n\n"
    "For each function call, output the function name and arguments within the "
    "following XML format:\n";

constexpr std::string_view kToolsExample =
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call><|im_end|>\n";

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kThinkOpen = "\x3Cthink\x3E";
constexpr std::string_view kThinkClose = "\x3C/think\x3E";
constexpr std::string_view kImEnd = "<|im_end|>";

// The template's `| trim` (Python str.strip), including the four ASCII
// information separators.
std::string_view Trim(std::string_view value) {
  const auto whitespace = [](UChar32 cp) {
    return u_isUWhiteSpace(cp) || (cp >= 0x1c && cp <= 0x1f);
  };
  std::int32_t first = 0;
  auto last = static_cast<std::int32_t>(value.size());
  while (first < last) {
    auto next = first;
    UChar32 cp;
    U8_NEXT(value.data(), next, last, cp);
    if (!whitespace(cp)) {
      break;
    }
    first = next;
  }
  while (first < last) {
    auto previous = last;
    UChar32 cp;
    U8_PREV(value.data(), first, previous, cp);
    if (!whitespace(cp)) {
      break;
    }
    last = previous;
  }
  return value.substr(first, last - first);
}

// Python str.lstrip('\n') / str.rstrip('\n'): the template strips only LF.
std::string_view StripLfLeft(std::string_view value) {
  while (!value.empty() && value.front() == '\n') {
    value.remove_prefix(1);
  }
  return value;
}

std::string_view StripLfRight(std::string_view value) {
  while (!value.empty() && value.back() == '\n') {
    value.remove_suffix(1);
  }
  return value;
}

// Decodes one UTF-8 code point, or returns the offending byte when the input is
// not valid UTF-8. A JSON string from the request's own parser is valid UTF-8;
// the fallback only keeps a malformed historical value from being dropped.
std::uint32_t DecodeUtf8(std::string_view value, std::size_t& index) {
  const auto lead = static_cast<unsigned char>(value[index]);
  if (lead < 0x80) {
    ++index;
    return lead;
  }
  std::size_t length = 0;
  std::uint32_t code_point = 0;
  if ((lead & 0xE0) == 0xC0) {
    length = 2;
    code_point = lead & 0x1F;
  } else if ((lead & 0xF0) == 0xE0) {
    length = 3;
    code_point = lead & 0x0F;
  } else if ((lead & 0xF8) == 0xF0) {
    length = 4;
    code_point = lead & 0x07;
  } else {
    ++index;
    return lead;
  }
  if (index + length > value.size()) {
    ++index;
    return lead;
  }
  for (std::size_t offset = 1; offset < length; ++offset) {
    const auto continuation = static_cast<unsigned char>(value[index + offset]);
    if ((continuation & 0xC0) != 0x80) {
      ++index;
      return lead;
    }
    code_point = (code_point << 6) | (continuation & 0x3F);
  }
  index += length;
  return code_point;
}

void AppendUnicodeEscape(std::string& output, std::uint32_t code_point) {
  char buffer[8];
  (void)std::snprintf(buffer, sizeof(buffer), "\\u%04x", code_point);
  output.append(buffer, 6);
}

// Python json.dumps(..., ensure_ascii=True) for one string.
void AppendPythonJsonString(std::string& output, std::string_view value) {
  output.push_back('"');
  for (std::size_t index = 0; index < value.size();) {
    const std::uint32_t code_point = DecodeUtf8(value, index);
    switch (code_point) {
      case '"':
        output.append("\\\"");
        break;
      case '\\':
        output.append("\\\\");
        break;
      case '\b':
        output.append("\\b");
        break;
      case '\f':
        output.append("\\f");
        break;
      case '\n':
        output.append("\\n");
        break;
      case '\r':
        output.append("\\r");
        break;
      case '\t':
        output.append("\\t");
        break;
      default:
        if (code_point >= 0x20 && code_point < 0x7F) {
          output.push_back(static_cast<char>(code_point));
        } else if (code_point <= 0xFFFF) {
          AppendUnicodeEscape(output, code_point);
        } else {
          // json.dumps writes astral code points as a surrogate pair.
          const std::uint32_t offset = code_point - 0x10000;
          AppendUnicodeEscape(output, 0xD800 + (offset >> 10));
          AppendUnicodeEscape(output, 0xDC00 + (offset & 0x3FF));
        }
        break;
    }
  }
  output.push_back('"');
}

// NOLINTNEXTLINE(misc-no-recursion)
void AppendPythonJson(std::string& output, const superroc::json::Value& value) {
  using Type = superroc::json::Value::Type;
  switch (value.type()) {
    case Type::kNull:
      output.append("null");
      return;
    case Type::kBool:
      output.append(value.as_bool() ? "true" : "false");
      return;
    case Type::kNumber:
      output.append(value.dump());
      return;
    case Type::kString:
      AppendPythonJsonString(output, value.get_str());
      return;
    case Type::kArray: {
      output.push_back('[');
      bool first = true;
      for (const auto& item : value.items()) {
        if (!first) {
          output.append(", ");
        }
        first = false;
        AppendPythonJson(output, item);
      }
      output.push_back(']');
      return;
    }
    case Type::kObject: {
      std::vector<const superroc::json::Value::Member*> members;
      members.reserve(value.members().size());
      for (const auto& member : value.members()) {
        members.push_back(&member);
      }
      // Jinja2's tojson is json.dumps(sort_keys=True): object keys sort by
      // code point, which UTF-8 byte order preserves.
      std::sort(members.begin(), members.end(),
                [](const auto* left, const auto* right) {
                  return left->first < right->first;
                });
      output.push_back('{');
      bool first = true;
      for (const auto* member : members) {
        if (!first) {
          output.append(", ");
        }
        first = false;
        AppendPythonJsonString(output, member->first);
        output.append(": ");
        AppendPythonJson(output, member->second);
      }
      output.push_back('}');
      return;
    }
  }
}

// Jinja2's htmlsafe_json_dumps replaces these four ASCII characters after
// serializing, so a tool description cannot open an HTML context.
void AppendHtmlEscaped(std::string& output, std::string_view dumped) {
  for (const char character : dumped) {
    switch (character) {
      case '<':
        output.append("\\u003c");
        break;
      case '>':
        output.append("\\u003e");
        break;
      case '&':
        output.append("\\u0026");
        break;
      case '\'':
        output.append("\\u0027");
        break;
      default:
        output.push_back(character);
        break;
    }
  }
}

// The template's `{{ value | tojson }}`. The request's JSON is already valid,
// so the serializer only has to reproduce Jinja2's key order and spacing.
std::string PythonTojson(std::string_view json_text) {
  try {
    std::string dumped;
    AppendPythonJson(dumped, superroc::json::parse(json_text));
    std::string escaped;
    escaped.reserve(dumped.size());
    AppendHtmlEscaped(escaped, dumped);
    return escaped;
  } catch (const std::exception&) {
    return tokenization::PythonJsonSpacing(json_text);
  }
}

std::string ToolJson(const ChatTool& tool) {
  if (!tool.definition_json.empty()) {
    return PythonTojson(tool.definition_json);
  }
  superroc::json::Value parameters =
      tool.parameters_json.empty()
          ? superroc::json::Value::object()
          : superroc::json::parse(tool.parameters_json);
  superroc::json::Value function = superroc::json::Value::object();
  function.append_member("name", superroc::json::Value(tool.name));
  function.append_member("description",
                         superroc::json::Value(tool.description));
  function.append_member("parameters", std::move(parameters));
  superroc::json::Value definition = superroc::json::Value::object();
  definition.append_member("type", superroc::json::Value("function"));
  definition.append_member("function", std::move(function));
  return PythonTojson(definition.dump());
}

// Super ROC: the template reads message.content only; framing_suffix carries
// server-authored structured-output instructions and is empty for every role
// but the system turn ConstrainChatRequest builds.
std::string MessageContent(const ChatMessage& message) {
  std::string content = message.content;
  if (!message.framing_suffix.empty()) {
    content += message.framing_suffix;
  }
  return content;
}

std::string_view RoleName(ChatRole role) noexcept {
  switch (role) {
    case ChatRole::kSystem:
      return "system";
    case ChatRole::kDeveloper:
      return "developer";
    case ChatRole::kUser:
      return "user";
    case ChatRole::kAssistant:
      return "assistant";
    case ChatRole::kTool:
      return "tool";
  }
  return "user";
}

std::string ToolArgumentValue(const ChatMessage::ToolArgument& argument) {
  // The template writes a string argument raw and every other value through
  // `tojson` (Python key order and spacing).
  if (argument.is_string) {
    return argument.value;
  }
  return PythonTojson(argument.value);
}

void AppendToolCalls(std::string& output,
                     std::span<const ChatMessage::ToolCall> calls,
                     bool has_content) {
  bool first = true;
  for (const auto& call : calls) {
    if (first) {
      if (has_content) {
        output.append("\n\n");
      }
    } else {
      output.push_back('\n');
    }
    first = false;
    output.append("<tool_call>\n<function=");
    output.append(call.name);
    output.append(">\n");
    for (const auto& argument : call.arguments) {
      output.append("<parameter=");
      output.append(argument.name);
      output.append(">\n");
      output.append(ToolArgumentValue(argument));
      output.append("\n</parameter>\n");
    }
    output.append("</function>\n</tool_call>");
  }
}

}  // namespace

bool IsNanbeigeChat(const core::GgufReader& reader) {
  const auto architecture = reader.GetMetadataString("general.architecture");
  if (!architecture.has_value() || *architecture != std::string_view("llama")) {
    return false;
  }
  const auto chat_template =
      reader.GetMetadataString("tokenizer.chat_template");
  if (!chat_template.has_value()) {
    return false;
  }
  const bool chatml_assistant =
      chat_template->find("<|im_start|>assistant") != std::string_view::npos;
  const bool reasoning =
      chat_template->find(kThinkOpen) != std::string_view::npos;
  return chatml_assistant && reasoning;
}

std::optional<std::string> NanbeigeRender(std::span<const ChatMessage> messages,
                                          std::span<const ChatTool> tools,
                                          const ChatTemplateOptions& options,
                                          std::string* error_msg) {
  const bool first_is_system =
      !messages.empty() && (messages.front().role == ChatRole::kSystem ||
                            messages.front().role == ChatRole::kDeveloper);
  std::string output;
  output.reserve(1024 + messages.size() * 64 + tools.size() * 256);

  if (!tools.empty()) {
    output.append(kImStart).append("system\n");
    if (first_is_system) {
      output.append(MessageContent(messages.front()));
      output.append("\n\n");
    } else {
      output.append(kToolsDefaultSystem);
    }
    output.append(kToolsIntro);
    for (const auto& tool : tools) {
      output.push_back('\n');
      output.append(ToolJson(tool));
    }
    output.append(kToolsPreamble);
    output.append(kToolsExample);
  } else if (first_is_system) {
    output.append(kImStart).append("system\n");
    output.append(MessageContent(messages.front()));
    output.append(kImEnd).append("\n");
  } else {
    output.append(kImStart).append("system\n");
    output.append(kDefaultSystem);
    output.append(kImEnd).append("\n");
  }

  // The template's last_query_index: the last user turn that is not a
  // <tool_response> wrapper. Only preserve_thinking false reads it.
  std::size_t last_query_index = messages.size();
  for (std::size_t index = messages.size(); index > 0; --index) {
    const auto& message = messages[index - 1];
    if (message.role != ChatRole::kUser) {
      continue;
    }
    const std::string content = MessageContent(message);
    if (content.starts_with("<tool_response>") &&
        content.ends_with("</tool_response>")) {
      continue;
    }
    last_query_index = index - 1;
    break;
  }

  for (std::size_t index = 0; index < messages.size(); ++index) {
    const auto& message = messages[index];
    if (message.role == ChatRole::kSystem ||
        message.role == ChatRole::kDeveloper) {
      // The first system turn is written above. The template refuses any later
      // one, but agent clients send reminders in the middle of a chat. Each
      // stays where it was sent, so the prompt before it does not change.
      if (index != 0) {
        output.append(kImStart).append("system\n");
        output.append(MessageContent(message));
        output.append(kImEnd).append("\n");
      }
      continue;
    }
    if (message.role == ChatRole::kAssistant) {
      std::string content = MessageContent(message);
      std::string reasoning = message.thought;
      if (message.thought.empty()) {
        // The template recovers reasoning from content around </think> when
        // the client did not send reasoning_content.
        if (const auto marker = content.find(kThinkClose);
            marker != std::string::npos) {
          auto before =
              StripLfRight(std::string_view(content).substr(0, marker));
          if (const auto open = before.rfind(kThinkOpen);
              open != std::string_view::npos) {
            before.remove_prefix(open + kThinkOpen.size());
          }
          reasoning.assign(StripLfLeft(before));
          const auto last = content.rfind(kThinkClose);
          auto after =
              std::string_view(content).substr(last + kThinkClose.size());
          after = StripLfRight(StripLfLeft(after));
          content.assign(after);
        }
      }
      const std::string_view trimmed_content = Trim(content);
      const std::string_view trimmed_reasoning = Trim(reasoning);
      output.append(kImStart).append("assistant\n");
      if (!options.preserve_thinking && index < last_query_index) {
        output.append(kThinkOpen)
            .append("\n\n")
            .append(kThinkClose)
            .append("\n\n");
      } else {
        output.append(kThinkOpen).append("\n");
        output.append(trimmed_reasoning);
        output.append("\n").append(kThinkClose).append("\n\n");
      }
      output.append(trimmed_content);
      if (!message.tool_calls.empty()) {
        AppendToolCalls(
            output,
            std::span<const ChatMessage::ToolCall>(message.tool_calls.data(),
                                                   message.tool_calls.size()),
            !trimmed_content.empty());
      }
      output.append(kImEnd).append("\n");
      continue;
    }
    if (message.role == ChatRole::kTool) {
      // Consecutive tool results share one user turn.
      if (index == 0 || messages[index - 1].role != ChatRole::kTool) {
        output.append(kImStart).append("user");
      }
      output.append("\n<tool_response>\n");
      output.append(MessageContent(message));
      output.append("\n</tool_response>");
      if (index + 1 == messages.size() ||
          messages[index + 1].role != ChatRole::kTool) {
        output.append(kImEnd).append("\n");
      }
      continue;
    }
    output.append(kImStart);
    output.append(RoleName(message.role));
    output.push_back('\n');
    output.append(MessageContent(message));
    output.append(kImEnd).append("\n");
  }

  if (options.continue_final_message) {
    tokenization::LeaveTurnOpen(&output, std::string(kImEnd) + "\n");
  } else if (options.add_generation_prompt) {
    output.append(kImStart).append("assistant\n");
    if (options.enable_thinking) {
      output.append(kThinkOpen).append("\n");
    } else {
      output.append(kThinkOpen)
          .append("\n\n")
          .append(kThinkClose)
          .append("\n\n");
    }
  }

  if (output.size() > options.max_output_bytes) {
    if (error_msg != nullptr) {
      *error_msg = "Nanbeige rendered prompt exceeds the maximum bound";
    }
    return std::nullopt;
  }
  return output;
}

}  // namespace superroc::server
