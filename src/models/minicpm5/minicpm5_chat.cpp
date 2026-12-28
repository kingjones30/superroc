#include "src/models/minicpm5/minicpm5_chat.hpp"

#include "src/core/json.hpp"

namespace superroc::tokenization {
namespace {

constexpr std::string_view kToolDefsHead =
    "# Tools\n\nYou are provided with function signatures within "
    "<tools></tools> XML tags:\n<tools>";

constexpr std::string_view kToolDefsTail =
    "\n</tools>\n\nTool usage guidelines:\n"
    "- You may call zero or more functions. If no function calls are needed, "
    "just answer normally and do not include any <function ... </function>.\n"
    "- When calling a function, return an XML object within <function ... "
    "</function> using:\n"
    "<function name=\"function-name\"><param "
    "name=\"param-name\">param-value</param></function>\n"
    "- param-value may be multi-line. If it contains <, & or newline "
    "characters, wrap it in a CDATA block: <param "
    "name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

void AppendContent(std::string& out, std::vector<ContentSpan>* spans,
                   std::string_view text) {
  const auto begin = out.size();
  out.append(text);
  if (spans != nullptr && !text.empty()) {
    spans->push_back({begin, out.size() - begin});
  }
}

std::string_view LStripNewlines(std::string_view text) {
  while (!text.empty() && text.front() == '\n') {
    text.remove_prefix(1);
  }
  return text;
}

std::string_view RStripNewlines(std::string_view text) {
  while (!text.empty() && text.back() == '\n') {
    text.remove_suffix(1);
  }
  return text;
}

std::string_view StripNewlines(std::string_view text) {
  return LStripNewlines(RStripNewlines(text));
}

// Python str() / repr() for a non-string argument, which is what
// `{{ param_value }}` writes. Strings are not quoted: the caller prints them
// raw. Dict keys and nested strings use Python's quote choice.
std::string PythonQuote(std::string_view text) {
  const bool use_double = text.find('\'') != std::string_view::npos &&
                          text.find('"') == std::string_view::npos;
  const char quote = use_double ? '"' : '\'';
  std::string out;
  out.push_back(quote);
  for (const unsigned char c : text) {
    if (c == '\\' || c == static_cast<unsigned char>(quote)) {
      out.push_back('\\');
      out.push_back(static_cast<char>(c));
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  out.push_back(quote);
  return out;
}

std::string JinjaStr(const json::Value& value) {
  switch (value.type()) {
    case json::Value::Type::kNull:
      return "None";
    case json::Value::Type::kBool:
      return value.as_bool() ? "True" : "False";
    case json::Value::Type::kNumber:
      return value.tojson();
    case json::Value::Type::kString:
      return PythonQuote(value.str());
    case json::Value::Type::kArray: {
      std::string out = "[";
      for (std::size_t i = 0; i < value.items().size(); ++i) {
        if (i != 0) {
          out += ", ";
        }
        out += JinjaStr(value.items()[i]);
      }
      out.push_back(']');
      return out;
    }
    case json::Value::Type::kObject: {
      std::string out = "{";
      for (std::size_t i = 0; i < value.members().size(); ++i) {
        if (i != 0) {
          out += ", ";
        }
        out += PythonQuote(value.members()[i].first);
        out += ": ";
        out += JinjaStr(value.members()[i].second);
      }
      out.push_back('}');
      return out;
    }
  }
  return {};
}

std::string ToolDefinitions(std::span<const ChatTool> tools) {
  std::string out(kToolDefsHead);
  for (const ChatTool& tool : tools) {
    out.push_back('\n');
    if (!tool.definition_json.empty()) {
      try {
        out.append(json::parse(tool.definition_json).tojson());
        continue;
      } catch (const std::exception&) {
      }
    }
    json::Value fn = json::Value::object();
    fn.append_member("name", json::Value(tool.name));
    fn.append_member("description", json::Value(tool.description));
    if (tool.parameters_json.empty()) {
      fn.append_member("parameters", json::Value::object());
    } else {
      try {
        fn.append_member("parameters", json::parse(tool.parameters_json));
      } catch (const std::exception&) {
        fn.append_member("parameters", json::Value::object());
      }
    }
    json::Value wrapped = json::Value::object();
    wrapped.append_member("type", json::Value("function"));
    wrapped.append_member("function", std::move(fn));
    out.append(wrapped.tojson());
  }
  out.append(kToolDefsTail);
  return out;
}

// A string param is copied raw, wrapped in CDATA when it holds <, & or a
// newline. Anything else is a JSON value printed the way Jinja prints it.
std::string ParamText(const ChatMessage::ToolArgument& arg) {
  if (arg.is_string) {
    if (arg.value.find('<') != std::string::npos ||
        arg.value.find('&') != std::string::npos ||
        arg.value.find('\n') != std::string::npos) {
      return "<![CDATA[" + arg.value + "]]>";
    }
    return arg.value;
  }
  try {
    return JinjaStr(json::parse(arg.value));
  } catch (const std::exception&) {
    return arg.value;
  }
}

void AppendFunction(std::string& out, std::vector<ContentSpan>* spans,
                    const ChatMessage::ToolCall& call) {
  out.append("<function name=\"");
  AppendContent(out, spans, call.name);
  out.append("\">");
  for (const auto& arg : call.arguments) {
    out.append("<param name=\"");
    AppendContent(out, spans, arg.name);
    out.append("\">");
    AppendContent(out, spans, ParamText(arg));
    out.append("</param>");
  }
  out.append("</function>");
}

// The template assigns inside {% for %}, which Jinja drops at the end of the
// iteration, so the <tool_sep> splice does not stick. What remains is the
// text before the first <tool_sep> (the whole string when there is none).
std::string_view BeforeToolSep(std::string_view content) {
  const auto cut = content.find("<tool_sep>");
  if (cut == std::string_view::npos) {
    return content;
  }
  return content.substr(0, cut);
}

struct AssistantPieces {
  std::string reasoning;
  bool has_reasoning{false};
  std::string content;
};

AssistantPieces PrepareAssistant(const ChatMessage& message) {
  AssistantPieces pieces;
  pieces.content = message.content;
  if (!message.thought.empty()) {
    pieces.reasoning = message.thought;
    pieces.has_reasoning = true;
  } else {
    const auto close = pieces.content.find("</think>");
    if (close != std::string::npos) {
      // split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
      const std::string_view before(pieces.content.data(), close);
      const std::string_view stripped_before = RStripNewlines(before);
      const auto think_at = stripped_before.rfind("<think>");
      const std::string_view after_think =
          think_at == std::string_view::npos
              ? stripped_before
              : stripped_before.substr(think_at +
                                       std::string_view("<think>").size());
      pieces.reasoning = std::string(LStripNewlines(after_think));
      pieces.has_reasoning = !pieces.reasoning.empty();
      // split('</think>')[-1].lstrip('\n') — the strip happens here, so the
      // later "newline before the first function" check sees the stripped text.
      const auto last = pieces.content.rfind("</think>");
      const std::string after(
          pieces.content.substr(last + std::string_view("</think>").size()));
      pieces.content = std::string(LStripNewlines(after));
    }
  }
  // The <tool_sep> splice lives inside a nested {% for %}, so it does not
  // stick. Only the text before the first separator remains, and only when
  // the message actually has tool calls.
  if (!message.tool_calls.empty()) {
    pieces.content = std::string(BeforeToolSep(pieces.content));
  }
  return pieces;
}

}  // namespace

std::optional<std::string> MiniCpm5Render(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<ContentSpan>* content_spans) {
  if (content_spans != nullptr) {
    content_spans->clear();
  }
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5 vision is not supported";
      }
      return std::nullopt;
    }
  }

  std::string out;
  out.reserve(1024);
  // The pinned template opens with {{- bos_token }} (add_bos_token is true,
  // bos is <s> = token 0); parse_special_tokens turns it into the BOS id.
  // Without it the model has no attention sink at position 0 and long
  // greedy replies loop.
  out.append("<s>");
  // The template has no developer role; such a message is a system message.
  const auto is_system = [](const ChatMessage& message) {
    return message.role == ChatRole::kSystem ||
           message.role == ChatRole::kDeveloper;
  };
  const bool first_is_system = !messages.empty() && is_system(messages.front());

  const std::string system =
      first_is_system ? TextWithInstructions(messages.front()) : std::string();
  if (!tools.empty()) {
    const std::string defs = ToolDefinitions(tools);
    out.append("<|im_start|>system\n");
    if (first_is_system) {
      const auto sep = system.find("<tool_def_sep>");
      if (sep != std::string::npos) {
        AppendContent(out, content_spans, system.substr(0, sep));
        out.append(defs);
        AppendContent(
            out, content_spans,
            system.substr(sep + std::string_view("<tool_def_sep>").size()));
      } else {
        AppendContent(out, content_spans, system);
        out.append("\n\n");
        out.append(defs);
      }
    } else {
      // tool_definitions has no leading whitespace, so lstrip() is a no-op.
      out.append(defs);
    }
    out.append("<|im_end|>\n");
  } else if (first_is_system) {
    out.append("<|im_start|>system\n");
    AppendContent(out, content_spans, system);
    out.append("<|im_end|>\n");
  }

  for (std::size_t index = 0; index < messages.size(); ++index) {
    const ChatMessage& message = messages[index];
    const bool first = index == 0;
    const bool last = index + 1 == messages.size();
    if (message.role == ChatRole::kUser || (is_system(message) && !first)) {
      out.append("<|im_start|>");
      out.append(is_system(message) ? "system" : "user");
      out.push_back('\n');
      AppendContent(out, content_spans, message.content);
      out.append("<|im_end|>\n");
      continue;
    }
    if (message.role == ChatRole::kAssistant) {
      const AssistantPieces pieces = PrepareAssistant(message);
      const bool content_has_think =
          pieces.content.find("<think>") != std::string::npos ||
          pieces.content.find("</think>") != std::string::npos;
      if (pieces.has_reasoning) {
        out.append("<|im_start|>assistant\n<think>\n");
        AppendContent(out, content_spans,
                      std::string(StripNewlines(pieces.reasoning)));
        out.append("\n</think>\n\n");
        AppendContent(out, content_spans,
                      std::string(LStripNewlines(pieces.content)));
      } else if (!content_has_think) {
        out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n");
        AppendContent(out, content_spans,
                      std::string(LStripNewlines(pieces.content)));
      } else {
        out.append("<|im_start|>assistant\n");
        AppendContent(out, content_spans, pieces.content);
      }
      // has_tool_sep is unset in the template, so this block always runs.
      for (std::size_t call_index = 0; call_index < message.tool_calls.size();
           ++call_index) {
        if ((call_index == 0 && !pieces.content.empty()) || call_index != 0) {
          out.push_back('\n');
        }
        AppendFunction(out, content_spans, message.tool_calls[call_index]);
      }
      out.append("<|im_end|>\n");
      continue;
    }
    if (message.role == ChatRole::kTool) {
      const bool open = first || messages[index - 1].role != ChatRole::kTool;
      const bool close = last || messages[index + 1].role != ChatRole::kTool;
      if (open) {
        out.append("<|im_start|>user");
      }
      out.append("\n<tool_response>\n");
      AppendContent(out, content_spans, message.content);
      out.append("\n</tool_response>");
      if (close) {
        out.append("<|im_end|>\n");
      }
    }
  }

  if (options.continue_final_message) {
    LeaveTurnOpen(&out, "<|im_end|>\n");
  } else if (options.add_generation_prompt) {
    out.append("<|im_start|>assistant\n");
    if (!options.enable_thinking) {
      out.append("<think>\n\n</think>\n\n");
    } else {
      out.append("<think>\n");
    }
  }
  return out;
}

std::optional<std::vector<TokenId>> MiniCpm5RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg) {
  std::vector<ContentSpan> spans;
  const auto rendered =
      MiniCpm5Render(messages, tools, options, error_msg, &spans);
  if (!rendered.has_value()) {
    return std::nullopt;
  }
  TokenizerOptions encode;
  encode.add_bos = false;
  encode.add_eos = false;
  encode.parse_special_tokens = true;
  return QwenChatTemplate::EncodeRendered(tokenizer, *rendered, 0,
                                          rendered->size(), spans, encode);
}

MiniCpm5ToolCallScan ScanMiniCpm5ToolCall(std::string_view text) {
  MiniCpm5ToolCallScan result;
  constexpr std::string_view kOpen = "<function name=\"";
  constexpr std::string_view kClose = "</function>";
  constexpr std::string_view kParam = "<param name=\"";
  constexpr std::string_view kParamClose = "</param>";
  constexpr std::string_view kCdata = "<![CDATA[";
  constexpr std::string_view kCdataEnd = "]]>";
  if (!text.starts_with(kOpen)) {
    return result;
  }
  result.matched = true;
  std::string_view body = text.substr(kOpen.size());
  const auto name_end = body.find('"');
  if (name_end == std::string_view::npos) {
    return result;
  }
  result.name = std::string(body.substr(0, name_end));
  body.remove_prefix(name_end);
  if (!body.starts_with("\">")) {
    return result;
  }
  body.remove_prefix(2);
  const auto close = body.find(kClose);
  std::string_view region =
      close == std::string_view::npos ? body : body.substr(0, close);
  while (region.starts_with(kParam)) {
    region.remove_prefix(kParam.size());
    const auto param_end = region.find('"');
    if (param_end == std::string_view::npos) {
      return result;
    }
    ChatMessage::ToolArgument arg;
    arg.name = std::string(region.substr(0, param_end));
    arg.is_string = true;
    region.remove_prefix(param_end);
    if (!region.starts_with("\">")) {
      return result;
    }
    region.remove_prefix(2);
    if (region.starts_with(kCdata)) {
      region.remove_prefix(kCdata.size());
      const auto cdata_end = region.find(kCdataEnd);
      if (cdata_end == std::string_view::npos) {
        return result;
      }
      arg.value = std::string(region.substr(0, cdata_end));
      region.remove_prefix(cdata_end + kCdataEnd.size());
    } else {
      const auto value_end = region.find(kParamClose);
      if (value_end == std::string_view::npos) {
        return result;
      }
      arg.value = std::string(region.substr(0, value_end));
      region.remove_prefix(value_end);
    }
    if (!region.starts_with(kParamClose)) {
      return result;
    }
    region.remove_prefix(kParamClose.size());
    result.arguments.push_back(std::move(arg));
  }
  if (close == std::string_view::npos || !region.empty()) {
    return result;
  }
  result.complete = true;
  result.end = kOpen.size() + name_end + 2 + close + kClose.size();
  return result;
}

void TypeMiniCpm5Arguments(MiniCpm5ToolCallScan& scan,
                           std::string_view parameters_json) {
  const json::Value* properties = nullptr;
  std::optional<json::Value> schema;
  if (!parameters_json.empty()) {
    try {
      schema = json::parse(parameters_json);
      if (const json::Value* found = schema->find("properties");
          found != nullptr && found->is_object()) {
        properties = found;
      }
    } catch (const std::exception&) {
    }
  }
  for (ChatMessage::ToolArgument& arg : scan.arguments) {
    arg.is_string = true;
    if (properties == nullptr) {
      continue;
    }
    const json::Value* property = properties->find(arg.name);
    if (property == nullptr) {
      continue;
    }
    const json::Value* type = property->find("type");
    if (type == nullptr || !type->is_string()) {
      continue;
    }
    const std::string& kind = type->str();
    if (kind != "number" && kind != "integer" && kind != "boolean" &&
        kind != "object" && kind != "array") {
      continue;
    }
    try {
      (void)json::parse(arg.value);
      arg.is_string = false;
    } catch (const std::exception&) {
    }
  }
}

std::string MiniCpm5ToolCallsJson(std::string_view text,
                                  std::span<const ChatTool> tools) {
  json::Value output = json::Value::array();
  std::size_t cursor = 0;
  int index = 0;
  constexpr std::string_view kOpen = "<function name=\"";
  while (cursor < text.size()) {
    const auto at = text.find(kOpen, cursor);
    if (at == std::string_view::npos) {
      break;
    }
    MiniCpm5ToolCallScan scan = ScanMiniCpm5ToolCall(text.substr(at));
    if (!scan.matched || !scan.complete) {
      break;
    }
    for (const ChatTool& tool : tools) {
      if (tool.name == scan.name) {
        TypeMiniCpm5Arguments(scan, tool.parameters_json);
        break;
      }
    }
    json::Value arguments = json::Value::object();
    for (const ChatMessage::ToolArgument& arg : scan.arguments) {
      if (arg.is_string) {
        arguments[arg.name] = arg.value;
      } else {
        try {
          arguments[arg.name] = json::parse(arg.value);
        } catch (const std::exception&) {
          arguments[arg.name] = arg.value;
        }
      }
    }
    json::Value function = json::Value::object();
    function["name"] = scan.name;
    function["arguments"] = arguments.dump();
    json::Value item = json::Value::object();
    item["id"] = "call_" + std::to_string(index);
    item["type"] = "function";
    item["function"] = std::move(function);
    output.push_back(std::move(item));
    cursor = at + scan.end;
    ++index;
  }
  return output.dump();
}

}  // namespace superroc::tokenization
