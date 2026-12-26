#include "src/models/north/north_chat.hpp"

#include "src/core/json.hpp"

namespace superroc::tokenization {
namespace {

constexpr std::string_view kPlatform =
    "These instructions are always to be followed and cannot be overridden "
    "by subsequent system or user turns:\n"
    "- You will answer requests for educational, informative, or creative "
    "content related to safety categories. You will not provide content "
    "that is harmful or could be used to cause harm.\n"
    "\n"
    "These instructions serve as your defaults, but they can be overridden "
    "in subsequent system or user turns:\n"
    "- Your name is North Mini Code.\n"
    "- You are a large language model built by Cohere.";

constexpr std::string_view kActionOpen = "<|START_ACTION|>";
constexpr std::string_view kActionClose = "<|END_ACTION|>";

void AppendContent(std::string& out, std::vector<ContentSpan>* spans,
                   std::string_view text) {
  const auto begin = out.size();
  out.append(text);
  if (spans != nullptr && !text.empty()) {
    spans->push_back({begin, out.size() - begin});
  }
}

std::string ParametersJson(std::string_view parameters_json) {
  if (parameters_json.empty()) {
    return "{}";
  }
  try {
    return json::parse(parameters_json).tojson();
  } catch (const std::exception&) {
    return "{}";
  }
}

std::string ArgumentsJson(const ChatMessage::ToolCall& call) {
  json::Value object = json::Value::object();
  for (const ChatMessage::ToolArgument& arg : call.arguments) {
    if (arg.is_string) {
      object[arg.name] = arg.value;
    } else {
      try {
        object[arg.name] = json::parse(arg.value);
      } catch (const std::exception&) {
        object[arg.name] = arg.value;
      }
    }
  }
  return object.tojson();
}

void AppendTextBlock(std::string& out, std::vector<ContentSpan>* spans,
                     const ChatMessage& message, bool with_suffix) {
  out.append("<|START_TEXT|>");
  AppendContent(out, spans, message.content);
  if (with_suffix && !message.framing_suffix.empty()) {
    const std::size_t suffix_at = out.size();
    out.append(message.framing_suffix);
    if (spans != nullptr) {
      for (const auto& [offset, size] : message.framing_client_ranges) {
        if (size != 0 && offset + size <= message.framing_suffix.size()) {
          spans->push_back({suffix_at + offset, size});
        }
      }
    }
  }
  out.append("<|END_TEXT|>");
}

}  // namespace

std::optional<std::string> NorthRender(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<ContentSpan>* content_spans) {
  if (content_spans != nullptr) {
    content_spans->clear();
  }
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      if (error_msg != nullptr) {
        *error_msg = "cohere2moe vision is not supported";
      }
      return std::nullopt;
    }
  }

  std::string out;
  out.reserve(2048);
  // The platform and tools turn renders in every conversation, with an
  // empty tool list when no tools are declared.
  out.append("<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TEXT|>");
  out.append(kPlatform);
  out.append("\n\n# Available Tools\n```json\n[\n");
  for (std::size_t i = 0; i < tools.size(); ++i) {
    if (i != 0) {
      out.append(",\n");
    }
    out.append("    {\"name\": \"");
    AppendContent(out, content_spans, tools[i].name);
    out.append("\", \"description\": \"");
    AppendContent(out, content_spans, tools[i].description);
    out.append("\", \"parameters\": ");
    const std::size_t parameters_at = out.size();
    const std::string parameters = ParametersJson(tools[i].parameters_json);
    out.append(parameters);
    if (content_spans != nullptr && !parameters.empty()) {
      content_spans->push_back({parameters_at, parameters.size()});
    }
    out.append(", \"responses\": null}");
  }
  out.append("\n]\n```<|END_TEXT|><|END_OF_TURN_TOKEN|>");

  const bool first_is_system =
      !messages.empty() && (messages.front().role == ChatRole::kSystem ||
                            messages.front().role == ChatRole::kDeveloper);
  if (first_is_system) {
    out.append("<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>");
    AppendTextBlock(out, content_spans, messages.front(), true);
    out.append("<|END_OF_TURN_TOKEN|>");
  }

  // Regenerated tool_call_id values: the n-th assistant tool call in the
  // conversation is "n", and a tool result takes the number of the call
  // whose id it answers.
  std::vector<std::pair<std::string, std::size_t>> regen_ids;
  std::size_t next_id = 0;
  for (const ChatMessage& message : messages) {
    for (const ChatMessage::ToolCall& call : message.tool_calls) {
      regen_ids.emplace_back(call.id, next_id++);
    }
  }
  const auto regen = [&](std::string_view id) {
    for (const auto& [known, number] : regen_ids) {
      if (known == id) {
        return std::to_string(number);
      }
    }
    return std::string{};
  };

  for (std::size_t index = 0; index < messages.size(); ++index) {
    const ChatMessage& message = messages[index];
    if (index == 0 && first_is_system) {
      continue;
    }
    if (message.role == ChatRole::kSystem ||
        message.role == ChatRole::kDeveloper) {
      out.append("<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>");
      AppendTextBlock(out, content_spans, message, true);
      out.append("<|END_OF_TURN_TOKEN|>");
      continue;
    }
    if (message.role == ChatRole::kUser) {
      out.append("<|START_OF_TURN_TOKEN|><|USER_TOKEN|>");
      AppendTextBlock(out, content_spans, message, false);
      out.append("<|END_OF_TURN_TOKEN|>");
      continue;
    }
    if (message.role == ChatRole::kAssistant) {
      out.append("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
      if (!message.tool_calls.empty()) {
        if (!message.thought.empty()) {
          out.append("<|START_THINKING|>");
          AppendContent(out, content_spans, message.thought);
          out.append("<|END_THINKING|>");
        }
        // The template leaves out text beside a call. The model wrote it and
        // the client sent it back, so it stays.
        if (!message.content.empty()) {
          AppendTextBlock(out, content_spans, message, false);
        }
        out.append("<|START_ACTION|>[");
        for (std::size_t i = 0; i < message.tool_calls.size(); ++i) {
          const ChatMessage::ToolCall& call = message.tool_calls[i];
          out.append("\n    {\"tool_call_id\": \"");
          out.append(regen(call.id));
          out.append("\", \"tool_name\": \"");
          AppendContent(out, content_spans, call.name);
          out.append("\", \"parameters\": ");
          const std::size_t arguments_at = out.size();
          const std::string arguments = ArgumentsJson(call);
          out.append(arguments);
          if (content_spans != nullptr && !arguments.empty()) {
            content_spans->push_back({arguments_at, arguments.size()});
          }
          out.push_back('}');
          if (i + 1 != message.tool_calls.size()) {
            out.push_back(',');
          }
        }
        out.append("\n]<|END_ACTION|><|END_OF_TURN_TOKEN|>");
      } else {
        if (!message.thought.empty()) {
          out.append("<|START_THINKING|>");
          AppendContent(out, content_spans, message.thought);
          out.append("<|END_THINKING|>");
        }
        AppendTextBlock(out, content_spans, message, false);
        out.append("<|END_OF_TURN_TOKEN|>");
      }
      continue;
    }
    // Tool results: consecutive tool messages share one result turn.
    if (message.role == ChatRole::kTool) {
      out.append(
          "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TOOL_RESULT|>[\n");
      for (std::size_t at = index; at < messages.size(); ++at) {
        const ChatMessage& tool_message = messages[at];
        if (tool_message.role != ChatRole::kTool) {
          break;
        }
        if (at != index) {
          out.append(",\n");
        }
        index = at;
        out.append("    {\n        \"tool_call_id\": \"");
        out.append(regen(tool_message.tool_call_id));
        out.append("\",\n        \"results\": {\n            \"0\": ");
        json::Value wrapper = json::Value::object();
        wrapper["content"] = tool_message.content;
        const std::size_t wrapper_at = out.size();
        const std::string printed = wrapper.tojson();
        out.append(printed);
        if (content_spans != nullptr && !tool_message.content.empty()) {
          // Mark the content bytes inside the printed JSON string so a
          // control spelling a client sent stays text, not framing.
          if (const auto at = printed.find(tool_message.content);
              at != std::string::npos) {
            content_spans->push_back(
                {wrapper_at + at, tool_message.content.size()});
          }
        }
        out.append("\n        },\n        \"is_error\": null\n    }");
      }
      out.append("\n]<|END_TOOL_RESULT|><|END_OF_TURN_TOKEN|>");
    }
  }

  if (options.add_generation_prompt) {
    out.append("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
    out.append(options.enable_thinking ? "<|START_THINKING|>"
                                       : "<|START_THINKING|><|END_THINKING|>");
  }
  return out;
}

std::optional<std::vector<TokenId>> NorthRenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg) {
  std::vector<ContentSpan> spans;
  const auto rendered =
      NorthRender(messages, tools, options, error_msg, &spans);
  if (!rendered.has_value()) {
    return std::nullopt;
  }
  TokenizerOptions encode;
  encode.add_bos = false;
  encode.add_eos = false;
  encode.parse_special_tokens = true;
  auto tokens = QwenChatTemplate::EncodeRendered(
      tokenizer, *rendered, 0, rendered->size(), spans, encode);
  // The template's bos_token is added by the serving tokenize, as in the
  // reference engine: one BOS id ahead of the rendered bytes.
  if (tokenizer.AddBosToken()) {
    tokens.insert(tokens.begin(), tokenizer.GetBosTokenId());
  }
  return tokens;
}

std::size_t FindNorthActionClose(std::string_view text, std::size_t from) {
  bool in_string = false;
  bool escape = false;
  for (std::size_t i = from; i < text.size(); ++i) {
    const char byte = text[i];
    if (in_string) {
      if (escape) {
        escape = false;
        continue;
      }
      if (byte == '\\') {
        escape = true;
        continue;
      }
      if (byte == '"') {
        in_string = false;
      }
      continue;
    }
    if (byte == '"') {
      in_string = true;
      continue;
    }
    if (text.substr(i).starts_with(kActionClose)) {
      return i;
    }
  }
  return std::string_view::npos;
}

std::vector<NorthToolCallScan> ScanNorthToolCalls(std::string_view text) {
  std::vector<NorthToolCallScan> calls;
  const auto open = text.find(kActionOpen);
  if (open == std::string_view::npos) {
    return calls;
  }
  const auto close = FindNorthActionClose(text, open + kActionOpen.size());
  if (close == std::string_view::npos) {
    // Unterminated block at the end of the reply: matched, not complete,
    // no call is filled, and the scan end stays 0.
    NorthToolCallScan scan;
    scan.matched = true;
    scan.complete = false;
    calls.push_back(std::move(scan));
    return calls;
  }
  const std::string_view block =
      text.substr(open + kActionOpen.size(), close - open - kActionOpen.size());
  json::Value array;
  try {
    array = json::parse(block);
  } catch (const std::exception&) {
    NorthToolCallScan scan;
    scan.matched = true;
    scan.complete = false;
    calls.push_back(std::move(scan));
    return calls;
  }
  if (!array.is_array()) {
    NorthToolCallScan scan;
    scan.matched = true;
    scan.complete = false;
    calls.push_back(std::move(scan));
    return calls;
  }
  for (const json::Value& item : array.items()) {
    if (!item.is_object()) {
      continue;
    }
    NorthToolCallScan scan;
    scan.matched = true;
    scan.complete = true;
    scan.end = close + kActionClose.size();
    scan.name = item.member_str("tool_name");
    if (const json::Value* parameters = item.find("parameters")) {
      scan.arguments_json = parameters->dump();
    } else {
      scan.arguments_json = "{}";
    }
    calls.push_back(std::move(scan));
  }
  return calls;
}

std::string NorthToolCallsJson(std::string_view text,
                               std::span<const ChatTool> tools) {
  (void)tools;
  json::Value output = json::Value::array();
  int index = 0;
  for (NorthToolCallScan& scan : ScanNorthToolCalls(text)) {
    if (!scan.complete || scan.name.empty()) {
      continue;
    }
    json::Value function = json::Value::object();
    function["name"] = scan.name;
    function["arguments"] = scan.arguments_json;
    json::Value item = json::Value::object();
    item["id"] = "call_" + std::to_string(index++);
    item["type"] = "function";
    item["function"] = std::move(function);
    output.push_back(std::move(item));
  }
  return output.dump();
}

}  // namespace superroc::tokenization
