#include "src/models/glimmer/glimmer_chat.hpp"

#include <algorithm>
#include <ctime>
#include <string_view>
#include <vector>

#include "src/models/closed_thought_history.hpp"

namespace superroc::tokenization {
namespace {

// Pinned template's render_content image branch.
constexpr std::string_view kImageMarker = "<|patch|>";

// Pinned template's render_atem macro. Argument values arrive pre-rendered by
// the API layer: strings raw, every other JSON type as the template's tojson
// (booleans true/false, null, objects/arrays and numbers as JSON literals).
void AppendAtemCall(std::string& out, const ChatMessage::ToolCall& call) {
  out.append(kGlimmerCallStart);
  out.append(call.name);
  out.append("\">\n");
  for (const auto& argument : call.arguments) {
    out.append("<atem:parameter name=\"");
    out.append(argument.name);
    out.append("\">");
    out.append(argument.value);
    out.append("</atem:parameter>\n");
  }
  out.append(kGlimmerCallEnd);
  out.append(kGlimmerCallClose);
}

void AppendJsonString(std::string* out, std::string_view value) {
  out->push_back('"');
  for (const unsigned char c : value) {
    switch (c) {
      case '"':
      case '\\':
        out->push_back('\\');
        out->push_back(static_cast<char>(c));
        break;
      case '\n':
        out->append("\\n");
        break;
      case '\r':
        out->append("\\r");
        break;
      case '\t':
        out->append("\\t");
        break;
      default:
        out->push_back(static_cast<char>(c));
        break;
    }
  }
  out->push_back('"');
}

// First dotted component, matching the pinned template's fn.name.split('.')[0].
std::string ToolNamespace(std::string_view name) {
  const auto dot = name.find('.');
  return std::string(name.substr(0, dot));
}

std::vector<std::string> ToolNamespaces(std::span<const ChatTool> tools) {
  std::vector<std::string> namespaces;
  for (const ChatTool& tool : tools) {
    std::string ns = ToolNamespace(tool.name);
    if (std::ranges::find(namespaces, ns) == namespaces.end()) {
      namespaces.push_back(std::move(ns));
    }
  }
  return namespaces;
}

// Text of the pinned template's render_tool_defs macro.
void AppendToolDefs(std::string* out, std::span<const ChatTool> tools) {
  out->append(
      "In this environment you have access to a set of tools you can use to "
      "answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block "
      "like the following:\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter "
      "name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
      "...\n"
      "</atem:invoke>\n"
      "</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and "
      "objects should use JSON format. Note that spaces for string values are "
      "not stripped. The output is not expected to be valid XML and is parsed "
      "with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n"
      "// Tool metadata\n");
  for (const std::string& ns : ToolNamespaces(tools)) {
    out->append("{\"name\": ");
    AppendJsonString(out, ns);
    out->append(", \"description\": \"\"}\n");
  }
  out->append("// Function schemas");
  for (const ChatTool& tool : tools) {
    out->append("\n{\"name\": ");
    AppendJsonString(out, tool.name);
    out->append(", \"description\": ");
    AppendJsonString(out, tool.description);
    out->append(", \"parameters\": ");
    out->append(tool.parameters_json.empty() ? "{}" : tool.parameters_json);
    out->push_back('}');
  }
  out->append(
      "\n\nHere's an example of how to call a function in the tool set:\n"
      "(If the tool namespace is not specified, invoke the function directly "
      "as `example_function_name` rather than "
      "`example_tool_name.example_function_name`)\n\n"
      "to=example_tool_name.example_function_name\n\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"example_tool_name.example_function_name\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the "
      "second parameter\n"
      "that can span\n"
      "\"multiple\" lines\n"
      "</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls>");
}

std::string_view ReasoningStrength(QwenReasoningEffort effort) noexcept {
  switch (effort) {
    case QwenReasoningEffort::kLow:
      return "low";
    case QwenReasoningEffort::kMedium:
      return "medium";
    case QwenReasoningEffort::kXHigh:
      // The pinned template's default is "high". Qwen's xhigh is that default.
      return "high";
  }
  return "high";
}

// llama.cpp's strftime_now('%Y-%m-%d') on the default system message.
void AppendCurrentDate(std::string* out, const ChatTemplateOptions& options) {
  if (!options.current_date.empty()) {
    out->append("\nCurrent date: ");
    out->append(options.current_date);
    out->push_back('.');
    return;
  }
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  if (localtime_r(&now, &local) == nullptr) {
    return;
  }
  char date[16];
  if (std::strftime(date, sizeof(date), "%Y-%m-%d", &local) == 0) {
    return;
  }
  out->append("\nCurrent date: ");
  out->append(date);
  out->push_back('.');
}

void AppendSystemTail(std::string* out, const ChatTemplateOptions& options,
                      std::span<const ChatTool> tools) {
  out->append("\n\n");
  out->append("Reasoning strength: ");
  // The pinned template uses reasoning_strength, else "high". Thinking off
  // always has the latter, as in Glimmer 1.5.
  if (!options.enable_thinking) {
    out->append(ReasoningStrength(QwenReasoningEffort::kDefault));
  } else if (!options.reasoning_strength.empty()) {
    out->append(options.reasoning_strength);
  } else {
    out->append(ReasoningStrength(options.reasoning_effort));
  }
  out->push_back('.');
  if (!tools.empty()) {
    out->append("\n\n");
    AppendToolDefs(out, tools);
  }
  out->append("\n\n# Valid recipients: \"self\"");
  for (const std::string& ns : ToolNamespaces(tools)) {
    out->append(", \"");
    out->append(ns);
    out->append(".*\"");
  }
  out->append(", \"user\".");
  out->append("<|eot|>");
}

// audit J1: message text is content (spelled control tokens stay text),
// tokenized without special matching -- same pattern as AppendContent in
// chat_template.cpp. Framing strings are unchanged.
void AppendContent(std::string& out, std::vector<ContentSpan>* spans,
                   std::string_view text) {
  const auto begin = out.size();
  out.append(text);
  if (spans != nullptr && !text.empty()) {
    spans->push_back({begin, out.size() - begin});
  }
}

// The template's render_content over a content-parts list: text fragments in
// message.content order with each image part's `<|patch|>` marker at its
// byte offset. Markers are framing, never content.
void AppendContentWithImages(std::string& out, std::vector<ContentSpan>* spans,
                             std::vector<std::size_t>* image_offsets,
                             const ChatMessage& message) {
  std::vector<const ChatMessage::ImagePart*> ordered;
  ordered.reserve(message.images.size());
  for (const auto& image : message.images)
    ordered.push_back(&image);
  std::stable_sort(ordered.begin(), ordered.end(),
                   [](const auto* left, const auto* right) {
                     return left->offset < right->offset;
                   });
  std::size_t cursor = 0;
  for (const auto* image : ordered) {
    AppendContent(out, spans,
                  std::string_view(message.content)
                      .substr(cursor, image->offset - cursor));
    if (image_offsets != nullptr)
      image_offsets->push_back(out.size());
    out.append(kImageMarker);
    cursor = image->offset;
  }
  AppendContent(out, spans, std::string_view(message.content).substr(cursor));
}

}  // namespace

std::optional<std::string> GlimmerRender(  // audit J1
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg, std::vector<ContentSpan>* content_spans,
    std::vector<std::size_t>* image_offsets) {
  for (const ChatMessage& message : messages) {
    for (const auto& image : message.images) {
      if (image.offset > message.content.size()) {
        if (error_msg != nullptr)
          *error_msg = "image part offset is outside the message content";
        return std::nullopt;
      }
    }
    // The pinned template does not render content beside assistant tool_calls,
    // so an image there would be silently dropped.
    if (!message.images.empty() && message.role == ChatRole::kAssistant &&
        !message.tool_calls.empty()) {
      if (error_msg != nullptr)
        *error_msg = "image beside assistant tool_calls is not rendered";
      return std::nullopt;
    }
  }

  const TokenId bos = tokenizer.GetBosTokenId();
  if (bos == kInvalidTokenId) {
    if (error_msg != nullptr) {
      *error_msg = "muse-glimmer tokenizer has no bos token";
    }
    return std::nullopt;
  }

  std::string out;
  out.reserve(1024);
  out.append(tokenizer.DecodeToken(bos));

  // The template looks for a system message anywhere, and closes each one with
  // the strength line and the whole tool list. A reminder that an agent client
  // sends later would then remove the default system turn from the start of the
  // prompt and repeat every tool. Only the first message opens the prompt here.
  const bool has_system =
      !messages.empty() && (messages.front().role == ChatRole::kSystem ||
                            messages.front().role == ChatRole::kDeveloper);
  // A system message of nothing but the server's instructions is not the
  // client's: they follow the default text.
  const bool only_instructions = has_system &&
                                 messages.front().content.empty() &&
                                 messages.front().images.empty() &&
                                 !messages.front().framing_suffix.empty();
  if (!has_system || only_instructions) {
    out.append(
        "<|start|>system<|message|>You are a helpful AI assistant.\n"
        "Knowledge cutoff: 2026-01-04.");
    // The pinned template inserts today's date before the strength line.
    AppendCurrentDate(&out, options);
    if (only_instructions) {
      out.append("\n\n");
      AppendContent(out, content_spans, messages.front().framing_suffix);
    }
    AppendSystemTail(&out, options, tools);
  }

  for (std::size_t i = only_instructions ? 1 : 0; i < messages.size(); ++i) {
    const ChatMessage& message = messages[i];
    if (message.role == ChatRole::kSystem ||
        message.role == ChatRole::kDeveloper) {
      out.append("<|start|>system<|message|>");
      AppendContentWithImages(out, content_spans, image_offsets, message);
      AppendContent(out, content_spans, message.framing_suffix);
      if (i == 0) {
        AppendSystemTail(&out, options, tools);
      } else {
        out.append("<|eot|>");
      }
      continue;
    }
    if (message.role == ChatRole::kUser) {
      out.append("<|start|>user<|message|>");
      AppendContentWithImages(out, content_spans, image_offsets, message);
      out.append("<|eot|>");
      continue;
    }
    if (message.role == ChatRole::kTool) {
      // Pinned template: message.name, else the name of the tool_call whose
      // id matches tool_call_id, else that id.
      std::string tool_name = message.name;
      if (tool_name.empty() && !message.tool_call_id.empty()) {
        tool_name = message.tool_call_id;
        for (const ChatMessage& earlier : messages) {
          for (const auto& call : earlier.tool_calls) {
            if (call.id == message.tool_call_id) {
              tool_name = call.name;
            }
          }
        }
      }
      out.append("<|start|>tool ");
      out.append(tool_name);
      out.append("<|message|><tool_output name=\"");
      out.append(tool_name);
      out.append("\">\n");
      AppendContentWithImages(out, content_spans, image_offsets, message);
      out.append("\n</tool_output><|eot|>");
      continue;
    }
    if (message.role == ChatRole::kAssistant) {
      if (!tools.empty() && message.thought.empty() &&
          !options.enable_thinking && superroc::models::KeepsClosedThought()) {
        out.append(kGlimmerClosedThought);
      }
      if (!message.tool_calls.empty()) {
        // Pinned template: optional to=self reasoning, then one turn per
        // call; the last call takes <|eom|> when the next message is also
        // assistant, else <|eot|>. Content beside calls is not rendered.
        if (!message.thought.empty()) {
          out.append("<|start|>assistant to=self<|message|>");
          AppendContent(out, content_spans, message.thought);  // audit J1
          out.append("<|eom|>");
        }
        for (std::size_t c = 0; c < message.tool_calls.size(); ++c) {
          const auto& call = message.tool_calls[c];
          out.append("<|start|>assistant to=");
          out.append(call.name);
          out.append("<|message|>");
          AppendAtemCall(out, call);
          if (c + 1 < message.tool_calls.size()) {
            out.append("<|eom|>");
          } else if (i + 1 < messages.size() &&
                     messages[i + 1].role == ChatRole::kAssistant) {
            out.append("<|eom|>");
          } else {
            out.append("<|eot|>");
          }
        }
        continue;
      }
      if (!message.thought.empty()) {
        out.append("<|start|>assistant to=self<|message|>");
        AppendContent(out, content_spans, message.thought);  // audit J1
        out.append("<|eom|>");
      }
      out.append("<|start|>assistant to=user<|message|>");
      AppendContentWithImages(out, content_spans, image_offsets, message);
      out.append("<|eot|>");
    }
  }
  if (options.add_generation_prompt) {
    out.append(
        GlimmerGenerationPrompt(options.enable_thinking, !tools.empty()));
  }
  return out;
}

std::size_t GlimmerPassingTokens(const QwenTokenizer& tokenizer,
                                 bool enable_thinking, bool has_tools) {
  if (enable_thinking || !has_tools)
    return 0;
  TokenizerOptions options;
  options.add_bos = false;
  options.parse_special_tokens = true;
  return tokenizer.Encode(GlimmerGenerationPrompt(false, true), options)
             .size() -
         tokenizer.Encode("<|start|>", options).size();
}

std::string GlimmerEscapeHeaderRecipient(std::string_view name) {
  // The pinned template's esc (control sequences cannot survive tokenization)
  // composed with esc_header (a recipient is one header line).
  std::string out;
  out.reserve(name.size());
  for (std::size_t at = 0; at < name.size();) {
    if (name.compare(at, 2, "<|") == 0) {
      out.append("< |");
      at += 2;
      continue;
    }
    if (name.compare(at, 7, "<image>") == 0) {
      out.append("< image>");
      at += 7;
      continue;
    }
    if (name.compare(at, 7, "<video>") == 0) {
      out.append("< video>");
      at += 7;
      continue;
    }
    const char next = name[at];
    out.push_back(next == '\r' || next == '\n' ? ' ' : next);
    ++at;
  }
  return out;
}

std::vector<std::string> GlimmerCallRecipients(
    std::span<const ChatTool> tools) {
  std::vector<std::string> recipients;
  for (const ChatTool& tool : tools) {
    if (tool.name.empty()) {
      continue;
    }
    if (tool.is_namespace) {
      for (const ChatTool& member : tool.namespace_tools) {
        if (member.name.empty()) {
          continue;
        }
        recipients.push_back(
            GlimmerEscapeHeaderRecipient(tool.name + "." + member.name));
      }
      continue;
    }
    recipients.push_back(GlimmerEscapeHeaderRecipient(tool.name));
  }
  return recipients;
}

std::optional<std::vector<TokenId>> GlimmerRenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg) {
  // An image is one marker here; its real span depends on the resized grid,
  // so the vision prompt path must expand it instead.
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      if (error_msg != nullptr)
        *error_msg = "Glimmer images require the vision prompt path";
      return std::nullopt;
    }
  }
  std::vector<ContentSpan> spans;  // audit J1
  const auto rendered =
      GlimmerRender(tokenizer, messages, tools, options, error_msg, &spans);
  if (!rendered.has_value()) {
    return std::nullopt;
  }
  TokenizerOptions tok_opts;
  tok_opts.add_bos = false;
  tok_opts.add_eos = false;
  tok_opts.parse_special_tokens = true;
  return QwenChatTemplate::EncodeRendered(tokenizer, *rendered, 0,
                                          rendered->size(), spans, tok_opts);
}

}  // namespace superroc::tokenization
