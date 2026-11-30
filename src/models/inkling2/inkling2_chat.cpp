#include "src/models/inkling2/inkling2_chat.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <utility>

#include "src/core/json.hpp"
#include "src/models/inkling2/vision/prompt.hpp"

namespace superroc::tokenization {
namespace {

// The official template's effort map and its own default ("high"), spelled
// exactly as jinja writes the floats: 0.0 collapses to "0".
constexpr std::string_view kDefaultEffort = "high";
constexpr std::array<std::pair<std::string_view, std::string_view>, 7>
    kEffortNames{{
        {"none", "0"},
        {"minimal", "0.1"},
        {"low", "0.2"},
        {"medium", "0.7"},
        {"high", "0.9"},
        {"xhigh", "0.99"},
        {"max", "0.99"},
    }};

constexpr std::string_view kSystemToken = "<|message_system|>";
constexpr std::string_view kUserToken = "<|message_user|>";
constexpr std::string_view kModelToken = "<|message_model|>";
constexpr std::string_view kToolToken = "<|message_tool|>";
constexpr std::string_view kEndMessage = "<|end_message|>";
constexpr std::string_view kContentText = "<|content_text|>";
constexpr std::string_view kContentThinking = "<|content_thinking|>";
constexpr std::string_view kContentXml = "<|content_xml|>";
constexpr std::string_view kContentInvoke = "<|content_invoke_tool_json|>";
constexpr std::string_view kModelEndSampling = "<|content_model_end_sampling|>";

void AppendContent(std::string& out, std::vector<ContentSpan>* spans,
                   std::string_view text) {
  const auto begin = out.size();
  out.append(text);
  if (spans != nullptr && !text.empty()) {
    spans->push_back({begin, out.size() - begin});
  }
}

// Python's json.dumps(value, sort_keys=True, separators=(",", ":")). Key order
// is byte order, which is what std::string comparison gives for UTF-8.
json::Value SortJsonKeys(const json::Value& value) {
  if (value.is_object()) {
    json::Value out = json::Value::object();
    std::vector<json::Value::Member> members = value.members();
    std::sort(members.begin(), members.end(),
              [](const json::Value::Member& a, const json::Value::Member& b) {
                return a.first < b.first;
              });
    for (auto& member : members) {
      out.append_member(member.first, SortJsonKeys(member.second));
    }
    return out;
  }
  if (value.is_array()) {
    json::Value out = json::Value::array();
    for (const json::Value& item : value.items()) {
      out.push_back(SortJsonKeys(item));
    }
    return out;
  }
  return value;
}

// Compact spelling (",", ":"), which json::Value::dump() writes.
void AppendCompactJson(std::string& out, const json::Value& value) {
  out.append(value.dump());
}

// "Thinking effort level: N": a template name, else a number in [0.0, 0.99].
std::optional<std::string> ResolveEffort(const ChatTemplateOptions& options,
                                         std::string* error_msg) {
  const std::string& requested = options.reasoning_strength.empty()
                                     ? std::string(kDefaultEffort)
                                     : options.reasoning_strength;
  for (const auto& [name, spelled] : kEffortNames) {
    if (requested == name) {
      return std::string(spelled);
    }
  }
  const char* begin = requested.c_str();
  char* end = nullptr;
  const double number = std::strtod(begin, &end);
  if (end != begin + requested.size() || !std::isfinite(number) ||
      number < 0.0 || number > 0.99) {
    if (error_msg != nullptr) {
      *error_msg =
          "inkling2 reasoning effort must be a template name or a number in "
          "[0.0, 0.99], got '" +
          requested + "'";
    }
    return std::nullopt;
  }
  if (number == 0.0) {
    return std::string("0");
  }
  // Jinja spells a float the way Python's str() does, which is the shortest
  // round-trip form std::to_chars produces.
  char buffer[32];
  const auto [written, error] =
      std::to_chars(buffer, buffer + sizeof(buffer), number);
  if (error != std::errc{}) {
    if (error_msg != nullptr) {
      *error_msg = "inkling2 reasoning effort is not printable";
    }
    return std::nullopt;
  }
  return std::string(buffer, written);
}

void AppendEffort(std::string& out, const ChatTemplateOptions& options,
                  std::string* error_msg, bool* ok) {
  const auto effort = ResolveEffort(options, error_msg);
  if (!effort.has_value()) {
    *ok = false;
    return;
  }
  out.append(kSystemToken);
  out.append(kContentText);
  out.append("Thinking effort level: ");
  out.append(*effort);
  out.append(kEndMessage);
}

// <|message_system|>tool_declare<|content_xml|>[specs]<|end_message|>. Specs
// are the {"description","name","parameters","type"} objects the official
// template builds, with sorted keys and compact separators.
void AppendToolDeclare(std::string& out, std::span<const ChatTool> tools,
                       std::string* error_msg, bool* ok) {
  json::Value specs = json::Value::array();
  for (const ChatTool& tool : tools) {
    json::Value spec = json::Value::object();
    spec.append_member("description", json::Value(tool.description));
    spec.append_member("name", json::Value(tool.name));
    json::Value parameters = json::Value::object();
    if (!tool.parameters_json.empty()) {
      try {
        parameters = SortJsonKeys(json::parse(tool.parameters_json));
      } catch (const std::exception&) {
        if (error_msg != nullptr) {
          *error_msg = "inkling2 tool '" + tool.name +
                       "' has parameters that are not valid JSON";
        }
        *ok = false;
        return;
      }
    }
    if (!parameters.is_object()) {
      if (error_msg != nullptr) {
        *error_msg = "inkling2 tool '" + tool.name +
                     "' has parameters that are not an object";
      }
      *ok = false;
      return;
    }
    spec.append_member("parameters", std::move(parameters));
    spec.append_member("type", json::Value("function"));
    specs.push_back(std::move(spec));
  }
  out.append(kSystemToken);
  out.append("tool_declare");
  out.append(kContentXml);
  AppendCompactJson(out, specs);
  out.append(kEndMessage);
}

// <|message_model|>name<|content_invoke_tool_json|>{"name":"n","args":{...}}
// <|end_message|>, arguments sorted by key, every value compact. The
// <|message_model|> is this function's: an assistant message with tool calls
// and neither text nor reasoning opens with no header at all, and the
// template's own header token is spelled here, once per call.
void AppendToolCall(std::string& out, std::vector<ContentSpan>* spans,
                    const ChatMessage::ToolCall& call) {
  out.append(kModelToken);
  AppendContent(out, spans, call.name);
  out.append(kContentInvoke);
  out.append(R"({"name":)");
  out.append(json::Value(call.name).dump());
  out.append(R"(,"args":)");
  json::Value args = json::Value::object();
  for (const auto& argument : call.arguments) {
    if (argument.is_string) {
      args.append_member(argument.name, json::Value(argument.value));
    } else {
      json::Value parsed = json::Value(argument.value);
      try {
        parsed = json::parse(argument.value);
      } catch (const std::exception&) {
        // The caller kept the raw bytes; keep them verbatim too.
      }
      args.append_member(argument.name, std::move(parsed));
    }
  }
  // The args object arrives with its braces from dump(); one more closes the
  // {"name":...,"args":...} wrapper.
  AppendCompactJson(out, SortJsonKeys(args));
  out.append("}");
  out.append(kEndMessage);
}

std::string_view RoleToken(ChatRole role) {
  switch (role) {
    case ChatRole::kSystem:
      return kSystemToken;
    case ChatRole::kUser:
      return kUserToken;
    case ChatRole::kAssistant:
      return kModelToken;
    case ChatRole::kTool:
      return kToolToken;
    case ChatRole::kDeveloper:
      break;
  }
  return "";
}

// A tool message names its call after `name`, else the assistant tool call
// whose id it carries, exactly as the official template resolves it.
std::string ToolMessageHeader(const ChatMessage& message,
                              std::span<const ChatMessage> messages) {
  std::string header(kToolToken);
  if (!message.name.empty()) {
    header += message.name;
    return header;
  }
  if (message.tool_call_id.empty()) {
    return header;
  }
  for (const ChatMessage& previous : messages) {
    if (previous.role != ChatRole::kAssistant) {
      continue;
    }
    for (const auto& call : previous.tool_calls) {
      if (call.id == message.tool_call_id) {
        header += call.name;
        return header;
      }
    }
  }
  return header;
}

}  // namespace

void Inkling2ApplyReasoning(const ReasoningOptions& reasoning,
                            ChatTemplateOptions* options) {
  if (options == nullptr) {
    return;
  }
  const bool keep_strength = reasoning.reasoning_strength.has_value() &&
                             !(reasoning.strength_from_serve_default &&
                               reasoning.request_think_or_effort);
  if (keep_strength) {
    return;
  }
  if (reasoning.enabled.has_value() && !*reasoning.enabled) {
    options->reasoning_strength = "none";
    return;
  }
  if (reasoning.effort.has_value()) {
    switch (*reasoning.effort) {
      case ReasoningEffort::kMinimal:
        options->reasoning_strength = "minimal";
        break;
      case ReasoningEffort::kLow:
        options->reasoning_strength = "low";
        break;
      case ReasoningEffort::kMedium:
        options->reasoning_strength = "medium";
        break;
      case ReasoningEffort::kHigh:
        options->reasoning_strength = "high";
        break;
      case ReasoningEffort::kXHigh:
        options->reasoning_strength = "xhigh";
        break;
      case ReasoningEffort::kMax:
        options->reasoning_strength = "max";
        break;
    }
    return;
  }
  options->reasoning_strength.clear();
}

std::optional<std::string> Inkling2Render(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<ContentSpan>* content_spans) {
  if (content_spans != nullptr) {
    content_spans->clear();
  }
  for (const ChatMessage& message : messages) {
    if (message.role == ChatRole::kDeveloper) {
      if (error_msg != nullptr) {
        *error_msg = "inkling2 has no developer role";
      }
      return std::nullopt;
    }
  }
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      // Template, then the media split. Markers stay in the string; the
      // token ids and the slot positions come from Inkling2RenderAndTokenize.
      return models::inkling2::vision::Format(messages, tools, options,
                                              error_msg);
    }
  }

  std::string out;
  out.reserve(1024);
  bool ok = true;
  if (!tools.empty()) {
    AppendToolDeclare(out, tools, error_msg, &ok);
    if (!ok) {
      return std::nullopt;
    }
  }

  bool effort_emitted = false;
  for (const ChatMessage& message : messages) {
    if (!effort_emitted && message.role != ChatRole::kSystem) {
      AppendEffort(out, options, error_msg, &ok);
      if (!ok) {
        return std::nullopt;
      }
      effort_emitted = true;
    }

    // ToolMessageHeader spells the token itself: a tool message names the
    // call it answers right after it.
    std::string header(message.role == ChatRole::kTool
                           ? ToolMessageHeader(message, messages)
                           : std::string(RoleToken(message.role)));
    if (message.role == ChatRole::kAssistant && !message.name.empty()) {
      header += message.name;
    }
    // The template writes the header only through the thinking and text
    // channels. An assistant message that carries tool calls and neither text
    // nor reasoning opens with no header at all -- its <|message_model|> is
    // the one each tool call spells.
    bool header_emitted = false;
    const auto emit_header = [&]() {
      if (!header_emitted) {
        out.append(header);
        header_emitted = true;
      }
    };

    // The official template's channel order inside a message: reasoning,
    // then text, then tool calls.
    if (message.role == ChatRole::kAssistant && !message.thought.empty()) {
      emit_header();
      out.append(kContentThinking);
      AppendContent(out, content_spans, message.thought);
      out.append(kEndMessage);
    }
    const bool assistant_hidden =
        message.role == ChatRole::kAssistant &&
        (!message.tool_calls.empty() || !message.thought.empty());
    if (!message.content.empty() || !assistant_hidden) {
      emit_header();
      out.append(kContentText);
      AppendContent(out, content_spans, message.content);
      out.append(kEndMessage);
    }
    if (message.role == ChatRole::kAssistant) {
      for (const auto& call : message.tool_calls) {
        if (!message.name.empty() && message.name != call.name) {
          if (error_msg != nullptr) {
            *error_msg = "inkling2 assistant name '" + message.name +
                         "' does not match its tool call '" + call.name + "'";
          }
          return std::nullopt;
        }
        AppendToolCall(out, content_spans, call);
      }
      out.append(kModelEndSampling);
    }
  }

  if (!effort_emitted) {
    AppendEffort(out, options, error_msg, &ok);
    if (!ok) {
      return std::nullopt;
    }
  }
  return out;
}

std::optional<std::vector<TokenId>> Inkling2RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg,
    std::vector<models::inkling2::vision::Placement>* image_slots) {
  if (image_slots != nullptr) {
    image_slots->clear();
  }
  bool has_image = false;
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      has_image = true;
      break;
    }
  }
  if (has_image) {
    const auto placed = models::inkling2::vision::Place(
        tokenizer, messages, tools, options, models::inkling2::vision::Config{},
        error_msg);
    if (!placed.has_value()) {
      return std::nullopt;
    }
    if (image_slots != nullptr) {
      *image_slots = placed->images;
    }
    return placed->tokens;
  }
  std::vector<ContentSpan> spans;
  const auto rendered =
      Inkling2Render(messages, tools, options, error_msg, &spans);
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

}  // namespace superroc::tokenization
