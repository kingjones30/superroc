#include "src/models/qwen/chat_template.hpp"

#include <unicode/uchar.h>
#include <unicode/utf8.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/model_family.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/lfm2/lfm2_chat.hpp"
#include "src/models/qwen/chat_json.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::tokenization {

std::size_t RenderedPromptBoundBytes(std::uint32_t context_tokens) noexcept {
  constexpr std::size_t kFloor = 1024ULL * 1024ULL;
  return std::max(kFloor,
                  std::size_t{context_tokens} * kMaxRenderedBytesPerToken);
}

ChatTemplateOptions ResolveQwenChatOptions(const ReasoningOptions& reasoning,
                                           bool add_vision_id) {
  return ResolveQwenChatOptions(reasoning, add_vision_id,
                                QwenChatTemplate::Profile::kQwen38Reasoning);
}

ChatTemplateOptions ResolveQwenChatOptions(const ReasoningOptions& reasoning,
                                           bool add_vision_id,
                                           QwenChatTemplate::Profile profile) {
  ChatTemplateOptions options;
  options.add_vision_id = add_vision_id;
  options.enable_thinking = reasoning.enabled.value_or(options.enable_thinking);
  options.preserve_thinking =
      reasoning.preserve_thinking.value_or(options.preserve_thinking);
  // Explicit reasoning_strength wins over the Qwen effort map.
  if (reasoning.reasoning_strength.has_value() &&
      !reasoning.reasoning_strength->empty()) {
    options.reasoning_strength = *reasoning.reasoning_strength;
  }
  if (profile == QwenChatTemplate::Profile::kQwen4) {
    // Qwen4 supports xhigh, high (default), low, and off (when thinking is
    // disabled). Medium has no distinct prompt string and maps to high.
    switch (reasoning.effort.value_or(ReasoningEffort::kHigh)) {
      case ReasoningEffort::kMinimal:
      case ReasoningEffort::kLow:
        options.reasoning_effort = QwenReasoningEffort::kLow;
        break;
      case ReasoningEffort::kMedium:
      case ReasoningEffort::kHigh:
        options.reasoning_effort = QwenReasoningEffort::kHigh;
        break;
      case ReasoningEffort::kXHigh:
      case ReasoningEffort::kMax:
        options.reasoning_effort = QwenReasoningEffort::kXHigh;
        break;
    }
    return options;
  }
  switch (reasoning.effort.value_or(ReasoningEffort::kXHigh)) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      options.reasoning_effort = QwenReasoningEffort::kLow;
      break;
    case ReasoningEffort::kMedium:
      options.reasoning_effort = QwenReasoningEffort::kMedium;
      break;
    case ReasoningEffort::kHigh:
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      options.reasoning_effort = QwenReasoningEffort::kXHigh;
      break;
  }
  return options;
}

namespace {

constexpr std::string_view kDefaultChatmlTemplate =
    "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + "
    "message['content'] + '<|im_end|>\\n'}}{% endfor %}{% if "
    "add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

constexpr std::string_view kLowReasoningInstruction =
    "Reasoning effort is set to low. Keep your thinking brief and focused, "
    "moving directly to the conclusion without unnecessary elaboration.";

constexpr std::string_view kXHighReasoningInstruction =
    "Reasoning effort is set to xhigh. Please think carefully through the "
    "task, validate key assumptions, consider plausible alternatives, and "
    "prioritize correctness, consistency, and clarity in the final answer.";

std::string TemplateSha256(std::string_view value) {
  const auto* begin = reinterpret_cast<const std::uint8_t*>(value.data());
  return crypto::Sha256Hex({begin, value.size()});
}

bool IsQwen38ReasoningTemplate(std::string_view value) {
  const std::string hash = TemplateSha256(value);
  return hash == QwenChatTemplate::OfficialTemplateSha256() ||
         hash == QwenChatTemplate::UnslothArtifactTemplateSha256();
}

/// A supported family whose file carries a template text this build has not
/// seen (publishers reword templates between uploads). The family's own
/// renderer still speaks its protocol, so the file is served with it and the
/// log says so. SUPERROC_STRICT_TEMPLATE=1 refuses such a file instead.
bool AcceptUnpinnedTemplate(std::string_view family, const std::string& sha,
                            std::string* error_msg) {
  const char* strict = std::getenv("SUPERROC_STRICT_TEMPLATE");
  if (strict != nullptr && strict[0] == '1' && strict[1] == '\0') {
    if (error_msg != nullptr) {
      *error_msg = std::string(family) +
                   " chat template SHA-256 is not the pinned template: " + sha;
    }
    return false;
  }
  std::fprintf(stderr,
               "[template] %.*s: unknown chat template %s; using the built-in "
               "%.*s renderer (SUPERROC_STRICT_TEMPLATE=1 refuses)\n",
               static_cast<int>(family.size()), family.data(),
               sha.substr(0, 16).c_str(), static_cast<int>(family.size()),
               family.data());
  return true;
}

bool IsQwen4Template(std::string_view value) {
  return TemplateSha256(value) == QwenChatTemplate::Qwen4TemplateSha256();
}

bool IsQwen4Artifact(const core::GgufReader& reader) {
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"qwen4"}) {
    return true;
  }
  const auto name = reader.GetMetadataString("general.name");
  return name.has_value() && name->find("Qwen4") != std::string_view::npos;
}

bool IsQwen38Artifact(const core::GgufReader& reader) {
  const auto name = reader.GetMetadataString("general.name");
  if (name.has_value() && name->find("Qwen3.8") != std::string_view::npos) {
    return true;
  }
  const auto config = reader.ExtractModelConfig();
  return config.has_value() && config->num_layers == 64 &&
         config->hidden_size == 5120 && config->vocab_size == 248320;
}

std::string_view Trim(std::string_view value) {
  const auto whitespace = [](UChar32 cp) {
    // Python str.strip also includes the four ASCII information separators.
    return u_isUWhiteSpace(cp) || (cp >= 0x1c && cp <= 0x1f);
  };
  std::int32_t first = 0;
  auto last = static_cast<std::int32_t>(value.size());
  while (first < last) {
    auto next = first;
    UChar32 cp;
    U8_NEXT(value.data(), next, last, cp);
    if (!whitespace(cp))
      break;
    first = next;
  }
  while (first < last) {
    auto previous = last;
    UChar32 cp;
    U8_PREV(value.data(), first, previous, cp);
    if (!whitespace(cp))
      break;
    last = previous;
  }
  return value.substr(first, last - first);
}

void AppendReasoningInstruction(std::string& output,
                                const ChatTemplateOptions& options) {
  if (!options.enable_thinking) {
    return;
  }
  switch (options.reasoning_effort) {
    case QwenReasoningEffort::kLow:
      output.append(kLowReasoningInstruction);
      return;
    case QwenReasoningEffort::kMedium:
      return;
    case QwenReasoningEffort::kDefault:
    case QwenReasoningEffort::kHigh:
    case QwenReasoningEffort::kXHigh:
      output.append(kXHighReasoningInstruction);
      return;
  }
}

std::optional<std::string_view> ResolveQwen4Effort(
    const ChatTemplateOptions& options, std::string* error_msg) {
  if (!options.reasoning_strength.empty()) {
    const std::string_view strength = options.reasoning_strength;
    if (strength != "xhigh" && strength != "high" && strength != "low" &&
        strength != "off") {
      if (error_msg != nullptr) {
        *error_msg = "Unexpected reasoning effort " +
                     options.reasoning_strength +
                     ". Supported efforts are xhigh, high, low and off.";
      }
      return std::nullopt;
    }
    if (options.enable_thinking && strength == "off") {
      if (error_msg != nullptr) {
        *error_msg =
            "Conflicting thinking settings: enable_thinking=true with "
            "reasoning_effort=off.";
      }
      return std::nullopt;
    }
    if (!options.enable_thinking && strength != "off") {
      if (error_msg != nullptr) {
        *error_msg =
            "Conflicting thinking settings: enable_thinking=false with "
            "reasoning_effort=" +
            options.reasoning_strength + ".";
      }
      return std::nullopt;
    }
    return strength;
  }
  if (!options.enable_thinking) {
    return std::string_view{"off"};
  }
  switch (options.reasoning_effort) {
    case QwenReasoningEffort::kDefault:
    case QwenReasoningEffort::kHigh:
      return std::string_view{"high"};
    case QwenReasoningEffort::kXHigh:
      return std::string_view{"xhigh"};
    case QwenReasoningEffort::kLow:
      return std::string_view{"low"};
    case QwenReasoningEffort::kMedium:
      if (error_msg != nullptr) {
        *error_msg =
            "Unexpected reasoning effort medium. Supported efforts are xhigh, "
            "high, low and off.";
      }
      return std::nullopt;
  }
  return std::string_view{"high"};
}

// Message text is text. Content spans are tokenized without special matching,
// so a vocabulary token a client sends — or the model itself wrote — reaches
// the model as the characters it contains, never as a control token that ends
// a turn in the middle of a conversation (#383).
void AppendContent(std::string& output, std::vector<ContentSpan>* spans,
                   std::string_view text) {
  const auto begin = output.size();
  output.append(text);
  if (spans != nullptr && !text.empty()) {
    spans->push_back({begin, output.size() - begin});
  }
}

// Keep images inside their owning message, including grouped tool results.
// Only the inserted vision markers are framing; surrounding text stays literal.
bool AppendMessageContent(std::string& output, const ChatMessage& message,
                          const ChatTemplateOptions& options,
                          std::size_t& image_count,
                          std::vector<std::size_t>* image_offsets,
                          std::vector<ContentSpan>* content_spans,
                          bool trim_content = true,
                          bool emit_vision_id = true) {
  if (message.images.empty()) {
    const std::string_view content = trim_content
                                         ? Trim(message.content)
                                         : std::string_view(message.content);
    AppendContent(output, content_spans, content);
    return !content.empty();
  }
  std::string rendered;
  std::vector<ContentSpan> spans;
  std::vector<std::size_t> offsets;
  std::size_t cursor = 0;
  for (const auto& image : message.images) {
    AppendContent(rendered, &spans,
                  std::string_view(message.content)
                      .substr(cursor, image.offset - cursor));
    ++image_count;
    if (emit_vision_id && options.add_vision_id)
      rendered.append("Picture " + std::to_string(image_count) + ": ");
    rendered.append(kVisionStart);
    offsets.push_back(rendered.size());
    rendered.append(kImagePad).append(kVisionEnd);
    cursor = image.offset;
  }
  AppendContent(rendered, &spans,
                std::string_view(message.content).substr(cursor));
  const std::string_view content =
      trim_content ? Trim(rendered) : std::string_view(rendered);
  const auto removed =
      static_cast<std::size_t>(content.data() - rendered.data());
  const auto start = output.size();
  if (image_offsets != nullptr)
    for (const auto offset : offsets)
      image_offsets->push_back(start + offset - removed);
  if (content_spans != nullptr) {
    for (const auto& span : spans) {
      const auto begin = std::max(span.offset, removed);
      const auto end =
          std::min(span.offset + span.size, removed + content.size());
      if (end > begin)
        content_spans->push_back({start + begin - removed, end - begin});
    }
  }
  output.append(content);
  return !content.empty();
}

void AppendJsonString(std::string& output, std::string_view value) {
  output.push_back('"');
  for (const unsigned char character : value) {
    switch (character) {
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
        output.push_back(static_cast<char>(character));
        break;
    }
  }
  output.push_back('"');
}

void AppendToolEntryJson(std::string& output, const ChatTool& tool,
                         std::vector<ContentSpan>* spans) {
  if (!tool.definition_json.empty()) {
    AppendContent(output, spans, PythonJsonSpacing(tool.definition_json));
    return;
  }
  std::string json = "{\"type\": \"function\", \"function\": {\"name\": ";
  AppendJsonString(json, tool.name);
  json.append(", \"description\": ");
  AppendJsonString(json, tool.description);
  json.append(", \"parameters\": ");
  json.append(tool.parameters_json.empty()
                  ? "{}"
                  : PythonJsonSpacing(tool.parameters_json));
  json.append("}}");
  AppendContent(output, spans, json);
}

// Each tool's JSON is client text, so it is content (spans in
// `spans`, offsets into `output`); the instructions around it stay framing.
void AppendToolsPrompt(std::string& output, std::span<const ChatTool> tools,
                       bool require_tool_call,
                       std::vector<ContentSpan>* spans) {
  if (tools.empty()) {
    return;
  }

  if (!output.empty()) {
    output.append("\n\n");
  }
  output.append(
      "# Tools\n\nYou have access to the following functions:\n\n<tools>");
  for (const auto& tool : tools) {
    output.push_back('\n');
    AppendToolEntryJson(output, tool, spans);
  }
  output.append(
      "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
      "following format with NO suffix:\n\n");
  output.append(QwenToolSyntax::kCallOpen);
  output.push_back('\n');
  output.append(QwenToolSyntax::kFunctionOpen);
  output.append("example_function_name>\n");
  output.append(QwenToolSyntax::kParameterOpen);
  output.append("example_parameter_1>\nvalue_1\n");
  output.append(QwenToolSyntax::kParameterClose);
  output.push_back('\n');
  output.append(QwenToolSyntax::kParameterOpen);
  output.append(
      "example_parameter_2>\nThis is the value for the second "
      "parameter\nthat can span\nmultiple lines\n");
  output.append(QwenToolSyntax::kParameterClose);
  output.push_back('\n');
  output.append(QwenToolSyntax::kFunctionClose);
  output.push_back('\n');
  output.append(QwenToolSyntax::kCallClose);
  output.append(
      "\n\n<IMPORTANT>\n"
      "Reminder:\n- Function calls MUST follow the specified format: an inner "
      "<function=...></function> block must be nested within "
      "<tool_call></tool_call> XML tags\n- Required parameters MUST be "
      "specified\n- You may provide optional reasoning for your function call "
      "in natural language BEFORE the function call, but NOT after\n- If "
      "there is no function call available, answer the question like normal "
      "with your current knowledge and do not tell the user about function "
      "calls\n</IMPORTANT>");
  if (require_tool_call) {
    output.append(
        "\n\nYou must call at least one available function. Do not answer the "
        "user directly.");
  }
}

void AppendQwen4ToolsPrompt(std::string& output,
                            std::span<const ChatTool> tools,
                            std::vector<ContentSpan>* spans) {
  output.append(
      "# Tools\n\nYou may call one or more functions to assist with the user "
      "query.\n\nYou are provided with function signatures within "
      "<tools></tools> XML tags:\n<tools>\n");
  for (const auto& tool : tools) {
    AppendToolEntryJson(output, tool, spans);
    output.push_back('\n');
  }
  output.append(
      "</tools>\n\nIf you choose to call a function, use exactly this "
      "format:\n");
  output.append(QwenToolSyntax::kCallOpen);
  output.push_back('\n');
  output.append(QwenToolSyntax::kFunctionOpen);
  output.append("{function-name}>\n");
  output.append(QwenToolSyntax::kParameterOpen);
  output.append("{parameter-name}>\n{parameter-value}\n");
  output.append(QwenToolSyntax::kParameterClose);
  output.push_back('\n');
  output.append(QwenToolSyntax::kFunctionClose);
  output.push_back('\n');
  output.append(QwenToolSyntax::kCallClose);
}

void AppendToolCalls(std::string& output,
                     std::span<const ChatMessage::ToolCall> calls,
                     std::vector<ContentSpan>* content_spans,
                     bool newline_between_calls = true) {
  bool first_call = true;
  for (const auto& call : calls) {
    if (!first_call && newline_between_calls) {
      output.push_back('\n');
    }
    first_call = false;
    output.append(QwenToolSyntax::kCallOpen);
    output.push_back('\n');
    output.append(QwenToolSyntax::kFunctionOpen);
    AppendContent(output, content_spans, call.name);
    output.append(">\n");
    for (const auto& argument : call.arguments) {
      output.append(QwenToolSyntax::kParameterOpen);
      AppendContent(output, content_spans, argument.name);
      output.append(">\n");
      AppendContent(output, content_spans, argument.value);
      output.push_back('\n');
      output.append(QwenToolSyntax::kParameterClose);
      output.push_back('\n');
    }
    output.append(QwenToolSyntax::kFunctionClose);
    output.push_back('\n');
    output.append(QwenToolSyntax::kCallClose);
  }
}

}  // namespace

namespace {

// The API surface trims framing with ASCII whitespace; the scanner keeps the
// same reading so parser decisions do not depend on Unicode table updates.
std::string_view TrimAscii(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front())) != 0)
    value.remove_prefix(1);
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back())) != 0)
    value.remove_suffix(1);
  return value;
}

// Qwen writes a parameter as "<parameter=name>\nVALUE\n</parameter>": one
// newline on each side is framing, everything else (a file's final newline,
// indentation, blank lines) belongs to the value.
std::string_view StripFramingNewlines(std::string_view value) {
  const std::string_view frame = value.starts_with("\r\n") ? "\r\n" : "\n";
  if (value.starts_with(frame)) {
    value.remove_prefix(frame.size());
    if (value.ends_with(frame))
      value.remove_suffix(frame.size());
  }
  return value;
}

// Where a value on lines of its own ends, or npos while it is open: at a
// closing tag on a line of its own, or at one that the rest of the call
// follows. Any other closing tag is text, as in code that holds one. The
// grammar of a Qwen call (JsonConstraint) ends the value at the same place.
// Behind the tag "\r\n" is a line break too. `compact`: a header without line
// breaks also admits blanks in front of the rest of the call.
std::size_t FramedValueEnd(std::string_view body, bool compact) {
  constexpr auto kClose = QwenToolSyntax::kParameterClose;
  const auto rest_of_call = [](std::string_view tail) {
    return tail.starts_with(QwenToolSyntax::kFunctionClose) ||
           tail.starts_with(QwenToolSyntax::kParameterOpen);
  };
  for (auto close = body.find(kClose); close != std::string_view::npos;
       close = body.find(kClose, close + 1)) {
    const auto tail = body.substr(close + kClose.size());
    const std::size_t line_break = tail.starts_with('\n')     ? 1
                                   : tail.starts_with("\r\n") ? 2
                                                              : 0;
    const bool own_line = close > 0 && body[close - 1] == '\n';
    if ((own_line && line_break != 0) ||
        rest_of_call(tail.substr(line_break)) ||
        (own_line && compact && rest_of_call(TrimAscii(tail))))
      return close;
  }
  return std::string_view::npos;
}

// Whether the closing tag behind a value on the line of its tag belongs to
// another call: the value was never closed, and the model started over. That
// call is the one to read. A <tool_call> alone is argument data; in the
// template's own form (`canonical`) so is an opener without a parameter, which
// has nothing the tag could close.
bool ClosesNextCall(std::string_view value, bool canonical) {
  const auto nested = value.find(QwenToolSyntax::kCallOpen);
  if (nested == std::string_view::npos)
    return false;
  const auto call =
      TrimAscii(value.substr(nested + QwenToolSyntax::kCallOpen.size()));
  if (!call.starts_with(QwenToolSyntax::kFunctionOpen))
    return false;
  const auto name_end = call.find('>');
  return !canonical || (name_end != std::string_view::npos &&
                        TrimAscii(call.substr(name_end + 1))
                            .starts_with(QwenToolSyntax::kParameterOpen));
}

// Holds back what may be the start of the closing tag of an unfinished value.
std::string_view BeforePartialClose(std::string_view value,
                                    std::string_view line_break) {
  const std::string close(QwenToolSyntax::kParameterClose);
  std::size_t held = 0;
  for (const std::string& before : {std::string(), std::string(line_break)})
    for (const std::string after : {"", "\n", "\r\n"})
      for (const auto next :
           {QwenToolSyntax::kFunctionClose, QwenToolSyntax::kParameterOpen}) {
        const std::string end = before + close + after + std::string(next);
        for (auto size = std::min(value.size(), end.size()); size > held;
             --size)
          if (end.starts_with(value.substr(value.size() - size)))
            held = size;
      }
  return value.substr(0, value.size() - held);
}

}  // namespace

QwenToolCallScan ScanQwenToolCall(std::string_view text) {
  QwenToolCallScan result;
  if (!text.starts_with(QwenToolSyntax::kCallOpen))
    return result;
  result.matched = true;
  const std::size_t begin = QwenToolSyntax::kCallOpen.size();
  result.progress = begin;
  result.end = begin;

  QwenToolCallSyntax call;
  call.canonical_header = text.starts_with(QwenToolSyntax::kNativeCallOpen);
  std::string_view body = text.substr(begin);
  const auto consume = [&](std::string_view tag) {
    body = TrimAscii(body);
    if (!body.starts_with(tag))
      return false;
    body.remove_prefix(tag.size());
    return true;
  };
  body = TrimAscii(body);
  if (consume(QwenToolSyntax::kFunctionOpen)) {
    const auto name_end = body.find('>');
    if (name_end == std::string_view::npos)
      return result;
    call.name = std::string(TrimAscii(body.substr(0, name_end)));
    body.remove_prefix(name_end + 1);
    if (call.name.empty())
      return result;
    bool valid = true;
    const bool canonical_parameters = call.canonical_header;
    while (consume(QwenToolSyntax::kParameterOpen)) {
      const auto parameter_name_end = body.find('>');
      if (parameter_name_end == std::string_view::npos) {
        valid = false;
        break;
      }
      const std::string spelled(body.substr(0, parameter_name_end));
      body.remove_prefix(parameter_name_end + 1);
      auto close = body.find(QwenToolSyntax::kParameterClose);
      const bool framed_value =
          body.starts_with('\n') || body.starts_with("\r\n");
      if (framed_value) {
        close = FramedValueEnd(body, !canonical_parameters);
        // Never recover a nested example from inside an unfinished value.
        result.progress =
            close == std::string_view::npos
                ? text.size()
                : static_cast<std::size_t>(body.data() - text.data()) + close +
                      QwenToolSyntax::kParameterClose.size();
        result.end = result.progress;
      }
      if (close == std::string_view::npos || spelled.empty()) {
        if (framed_value && !spelled.empty()) {
          auto value = body;
          const auto frame = body.starts_with("\r\n") ? std::string_view("\r\n")
                                                      : std::string_view("\n");
          value.remove_prefix(frame.size());
          value = BeforePartialClose(value, frame);
          if (frame == "\r\n" && value.ends_with('\r'))
            value.remove_suffix(1);
          call.unfinished = QwenToolCallParameter{.name = spelled,
                                                  .value = std::string(value),
                                                  .framed = true,
                                                  .progress = result.progress};
        }
        valid = false;
        break;
      }
      if (!framed_value &&
          ClosesNextCall(body.substr(0, close), canonical_parameters)) {
        valid = false;
        break;
      }
      const auto value = StripFramingNewlines(body.substr(0, close));
      call.parameters.push_back(
          QwenToolCallParameter{.name = spelled,
                                .value = std::string(value),
                                .framed = framed_value,
                                .progress = result.progress});
      body.remove_prefix(close + QwenToolSyntax::kParameterClose.size());
    }
    call.complete = valid && consume(QwenToolSyntax::kFunctionClose) &&
                    consume(QwenToolSyntax::kCallClose);
    if (call.complete)
      result.end = static_cast<std::size_t>(body.data() - text.data());
  } else {
    // Recovery boundaries belong to the envelope, not quoted JSON data. An
    // unfinished string owns the remaining bytes, including tool tags. Only a
    // JSON body is quoted data: Flint's raw <arg_value> text may contain a
    // bare '"' that never closes, and must not swallow the call's end.
    const bool quoted = TrimAscii(body).starts_with('{');
    bool in_string = false;
    bool escaped = false;
    std::size_t close = 0;
    for (; close < body.size(); ++close) {
      const char byte = body[close];
      if (in_string) {
        if (escaped)
          escaped = false;
        else if (byte == '\\')
          escaped = true;
        else if (byte == '"')
          in_string = false;
        continue;
      }
      if (quoted && byte == '"') {
        in_string = true;
        continue;
      }
      if (body.substr(close).starts_with(QwenToolSyntax::kCallClose) ||
          body.substr(close).starts_with(QwenToolSyntax::kCallOpen))
        break;
    }
    result.progress =
        static_cast<std::size_t>(body.data() - text.data()) + close;
    result.end = result.progress;
    if (body.substr(close).starts_with(QwenToolSyntax::kCallClose)) {
      result.progress += QwenToolSyntax::kCallClose.size();
      result.end = result.progress;
      call.native = false;
      call.json_payload = std::string(TrimAscii(body.substr(0, close)));
      call.complete = true;
    }
  }
  result.call = std::move(call);
  return result;
}

std::unique_ptr<QwenChatTemplate> QwenChatTemplate::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  auto template_str = reader.GetMetadataString("tokenizer.chat_template");
  // GLIMMER: never fall through to default ChatML.
  if (superroc::core::IsModelFamily(
          reader.GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kMuseGlimmer)) {
    if (!template_str.has_value() || template_str->empty()) {
      if (error_msg != nullptr) {
        *error_msg = "muse-glimmer GGUF is missing tokenizer.chat_template";
      }
      return nullptr;
    }
    const std::string sha = TemplateSha256(*template_str);
    // 1.0 pins, plus the 1.5 template (rendered by Glimmer15Render).
    if ((sha != MuseGlimmerTemplateSha256() &&
         sha != MuseGlimmerTemplateSha256Pretty() &&
         sha != kGlimmer15ChatTemplateSha256) &&
        !AcceptUnpinnedTemplate("muse-glimmer", sha, error_msg)) {
      return nullptr;
    }
    return std::unique_ptr<QwenChatTemplate>(new QwenChatTemplate(
        std::string(*template_str), sha, Profile::kMuseGlimmer));
  }
  // LFM2: pinned lfm2moe template, never fall through to default ChatML.
  if (superroc::core::IsLfm2Family(
          reader.GetMetadataString("general.architecture").value_or(""))) {
    if (!template_str.has_value() || template_str->empty()) {
      if (error_msg != nullptr) {
        *error_msg = "lfm2moe GGUF is missing tokenizer.chat_template";
      }
      return nullptr;
    }
    const std::string sha = TemplateSha256(*template_str);
    if ((tokenization::FindLfm2TemplateVariant(sha) == nullptr) &&
        !AcceptUnpinnedTemplate("lfm2moe", sha, error_msg)) {
      return nullptr;
    }
    return std::unique_ptr<QwenChatTemplate>(
        new QwenChatTemplate(std::string(*template_str), sha, Profile::kLfm2));
  }
  // MiniCPM5 rides the Flint chassis, so this pin has to win before Flint.
  if (superroc::core::IsModelFamily(
          reader.GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kMiniCpm5Moe)) {
    if (!template_str.has_value() || template_str->empty()) {
      if (error_msg != nullptr) {
        *error_msg = "minicpm5 GGUF is missing tokenizer.chat_template";
      }
      return nullptr;
    }
    const std::string sha = TemplateSha256(*template_str);
    if ((sha != MiniCpm5TemplateSha256()) &&
        !AcceptUnpinnedTemplate("minicpm5", sha, error_msg)) {
      return nullptr;
    }
    return std::unique_ptr<QwenChatTemplate>(new QwenChatTemplate(
        std::string(*template_str), sha, Profile::kMiniCpm5));
  }
  // North Mini Code rides the Flint chassis, so this pin wins before Flint.
  if (superroc::core::IsModelFamily(
          reader.GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kCohere2Moe)) {
    if (!template_str.has_value() || template_str->empty()) {
      if (error_msg != nullptr) {
        *error_msg = "cohere2moe GGUF is missing tokenizer.chat_template";
      }
      return nullptr;
    }
    const std::string sha = TemplateSha256(*template_str);
    if ((sha != NorthTemplateSha256() && sha != NorthSeatTemplateSha256()) &&
        !AcceptUnpinnedTemplate("cohere2moe", sha, error_msg)) {
      return nullptr;
    }
    return std::unique_ptr<QwenChatTemplate>(
        new QwenChatTemplate(std::string(*template_str), sha, Profile::kNorth));
  }
  if (superroc::core::IsModelFamily(
          reader.GetMetadataString("general.architecture").value_or(""),
          superroc::core::ModelFamilyId::kFlint)) {
    if (!template_str.has_value() || template_str->empty()) {
      if (error_msg != nullptr) {
        *error_msg = "flint GGUF is missing tokenizer.chat_template";
      }
      return nullptr;
    }
    const std::string sha = TemplateSha256(*template_str);
    if ((sha != FlintTemplateSha256()) &&
        !AcceptUnpinnedTemplate("flint", sha, error_msg)) {
      return nullptr;
    }
    return std::unique_ptr<QwenChatTemplate>(
        new QwenChatTemplate(std::string(*template_str), sha, Profile::kFlint));
  }
  if (IsQwen4Artifact(reader)) {
    if (!template_str.has_value() || template_str->empty()) {
      if (error_msg != nullptr) {
        *error_msg = "Qwen4 GGUF is missing tokenizer.chat_template";
      }
      return nullptr;
    }
    const std::string sha = TemplateSha256(*template_str);
    if ((sha != Qwen4TemplateSha256()) &&
        !AcceptUnpinnedTemplate("Qwen4", sha, error_msg)) {
      return nullptr;
    }
    return std::unique_ptr<QwenChatTemplate>(
        new QwenChatTemplate(std::string(*template_str), sha, Profile::kQwen4));
  }
  if (!template_str.has_value() || template_str->empty()) {
    if (IsQwen38Artifact(reader)) {
      if (error_msg != nullptr) {
        *error_msg = "Qwen3.8 GGUF is missing tokenizer.chat_template metadata";
      }
      return nullptr;
    }
    if (error_msg != nullptr) {
      *error_msg =
          "GGUF metadata missing 'tokenizer.chat_template', using default "
          "ChatML template";
    }
    return CreateDefault();
  }
  const Profile profile =
      IsQwen38ReasoningTemplate(*template_str) ? Profile::kQwen38Reasoning
      : IsQwen4Template(*template_str)         ? Profile::kQwen4
                                               : Profile::kLegacyChatMl;
  if (IsQwen38Artifact(reader) && profile != Profile::kQwen38Reasoning) {
    // Some finetunes ship a modified template.
    // Do not pretend it is the pinned reasoning template. Render with the
    // generic Qwen ChatML template and say so on stderr. rv27 fix 3: also
    // mirror the warning into error_msg when non-null, matching the
    // missing-template success-with-warning convention above, so an API
    // caller that checks only return + error_msg does not see a clean
    // success.
    const std::string sha = TemplateSha256(*template_str);
    const std::string warning =
        "Qwen3.8 chat template SHA-256 " + sha +
        " is not pinned; rendering with the generic Qwen ChatML template";
    std::fprintf(stderr, "superroc: %s\n", warning.c_str());
    if (error_msg != nullptr) {
      *error_msg = warning;
    }
    return CreateDefault();
  }
  return std::unique_ptr<QwenChatTemplate>(new QwenChatTemplate(
      std::string(*template_str), TemplateSha256(*template_str), profile));
}

bool QwenChatTemplate::ValidateGgufTemplate(const core::GgufReader& reader,
                                            std::string* error_msg) {
  // GLIMMER: a muse file with any other template must not load.
  // LFM2: same pin for lfm2moe.
  const auto arch =
      reader.GetMetadataString("general.architecture").value_or("");
  if (superroc::core::IsModelFamily(
          arch, superroc::core::ModelFamilyId::kMiniCpm5Moe)) {
    return CreateFromGguf(reader, error_msg) != nullptr;
  }
  if (superroc::core::IsModelFamily(
          arch, superroc::core::ModelFamilyId::kCohere2Moe)) {
    return CreateFromGguf(reader, error_msg) != nullptr;
  }
  if (superroc::core::IsModelFamily(
          arch, superroc::core::ModelFamilyId::kMuseGlimmer) ||
      superroc::core::IsLfm2Family(arch) ||
      superroc::core::IsModelFamily(arch,
                                    superroc::core::ModelFamilyId::kFlint) ||
      IsQwen4Artifact(reader)) {
    return CreateFromGguf(reader, error_msg) != nullptr;
  }
  if (!IsQwen38Artifact(reader)) {
    return true;
  }
  return CreateFromGguf(reader, error_msg) != nullptr;
}

std::unique_ptr<QwenChatTemplate> QwenChatTemplate::CreateDefault(
    std::string_view raw_template) {
  if (raw_template.empty()) {
    return std::unique_ptr<QwenChatTemplate>(new QwenChatTemplate(
        std::string(kDefaultChatmlTemplate),
        TemplateSha256(kDefaultChatmlTemplate), Profile::kLegacyChatMl));
  }
  const Profile profile =
      IsQwen38ReasoningTemplate(raw_template) ? Profile::kQwen38Reasoning
      : IsQwen4Template(raw_template)         ? Profile::kQwen4
                                              : Profile::kLegacyChatMl;
  return std::unique_ptr<QwenChatTemplate>(new QwenChatTemplate(
      std::string(raw_template), TemplateSha256(raw_template), profile));
}

std::vector<std::string> QwenChatTemplate::ReasoningEffortLevels(
    Profile profile) {
  // Keep in step with ResolveQwenChatOptions.
  switch (profile) {
    case Profile::kQwen38Reasoning:
      return {"low", "medium", "xhigh"};
    case Profile::kQwen4:
      return {"low", "high", "xhigh"};
    case Profile::kLegacyChatMl:
    case Profile::kMuseGlimmer:
    case Profile::kLfm2:
    case Profile::kMiniCpm5:
    case Profile::kFlint:
    case Profile::kNorth:
      break;
  }
  return {};
}

QwenChatTemplate::Profile QwenChatTemplate::ProfileFor(
    const core::GgufReader& reader) {
  // The same choice as RenderAndTokenize, which reads the pre-tokenizer.
  return reader.GetMetadataString("tokenizer.ggml.pre") ==
                 std::optional<std::string_view>{"qwen4"}
             ? Profile::kQwen4
             : Profile::kQwen38Reasoning;
}

std::vector<std::string> QwenChatTemplate::ReasoningEffortLevels(
    const core::GgufReader& reader) {
  if (ProfileFor(reader) == Profile::kQwen4)
    return ReasoningEffortLevels(Profile::kQwen4);
  // Every other Qwen file is rendered with the Qwen3.8 formatter, also those
  // of models that were never taught its effort instructions. Only a template
  // that has the setting, pinned or reworded, says that the model was.
  const auto text =
      reader.GetMetadataString("tokenizer.chat_template").value_or("");
  if (text.find("reasoning_effort") != std::string_view::npos ||
      IsQwen38ReasoningTemplate(text)) {
    return ReasoningEffortLevels(Profile::kQwen38Reasoning);
  }
  return {};
}

std::string_view QwenChatTemplate::GetTemplateId() const noexcept {
  switch (profile_) {
    case Profile::kLegacyChatMl:
      return "qwen-chatml-compiled-v1";
    case Profile::kQwen38Reasoning:
      return "qwen38-reasoning-compiled-v3";
    case Profile::kQwen4:
      return "qwen4-reasoning-compiled-v1";
    case Profile::kMuseGlimmer:  // GLIMMER
      return "muse-glimmer-onyx-atem-v1";
    case Profile::kLfm2:
      return "lfm2-chatml-think-v1";
    case Profile::kMiniCpm5:
      return "minicpm5-chatml-think-v1";
    case Profile::kFlint:
      return "flint-roles-v1";
    case Profile::kNorth:
      return "north-minicode-v1";
  }
  return "qwen-chatml-compiled-v1";
}

namespace {

std::optional<std::size_t> EstimateAndValidatePrompt(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg) {
  std::size_t estimated_len = 0;
  for (const auto& msg : messages) {
    estimated_len += msg.content.size() + msg.framing_suffix.size() +
                     msg.thought.size() + 32 + msg.images.size() * 64;
    std::size_t previous = 0;
    for (const auto& image : msg.images) {
      if ((msg.role != ChatRole::kUser && msg.role != ChatRole::kTool) ||
          image.bytes == nullptr || image.offset < previous ||
          image.offset > msg.content.size()) {
        if (error_msg != nullptr)
          *error_msg = "invalid user or tool image content";
        return std::nullopt;
      }
      previous = image.offset;
    }
    for (const auto& call : msg.tool_calls) {
      estimated_len += call.name.size() + 64;
      for (const auto& argument : call.arguments) {
        estimated_len += argument.name.size() + argument.value.size() + 40;
      }
    }
  }
  for (const auto& tool : tools) {
    estimated_len += tool.name.size() + tool.description.size() +
                     tool.parameters_json.size() +
                     2 * tool.definition_json.size() + 96;
  }
  if (options.add_generation_prompt) {
    estimated_len += 64;
  }
  estimated_len += kXHighReasoningInstruction.size() + 64;

  if (estimated_len > options.max_output_bytes ||
      estimated_len >
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    if (error_msg != nullptr) {
      *error_msg = "Rendered prompt estimated length (" +
                   std::to_string(estimated_len) +
                   " bytes) exceeds maximum bound (" +
                   std::to_string(options.max_output_bytes) + " bytes)";
    }
    return std::nullopt;
  }
  return estimated_len;
}

bool IsSystemMessage(const ChatMessage& message) {
  return message.role == ChatRole::kSystem ||
         message.role == ChatRole::kDeveloper;
}

/// Append `opening` and the trimmed text of a system or developer message.
/// Writes nothing and returns false when the message holds no text.
bool AppendSystemText(std::string& output, std::vector<ContentSpan>* spans,
                      const ChatMessage& message, std::string_view opening) {
  const std::string untrimmed = message.content + message.framing_suffix;
  const auto content = Trim(untrimmed);
  if (content.empty())
    return false;
  output.append(opening);
  const auto begin =
      static_cast<std::size_t>(content.data() - untrimmed.data());
  const auto client_end =
      std::min(message.content.size(), begin + content.size());
  const auto client_size = client_end > begin ? client_end - begin : 0;
  AppendContent(output, spans, content.substr(0, client_size));
  // The suffix is framing except its client ranges (offsets are into
  // framing_suffix; map them into the trimmed content).
  std::size_t at = client_size;
  for (const auto& [offset, size] : message.framing_client_ranges) {
    const std::size_t raw = message.content.size() + offset;
    const std::size_t from =
        std::clamp(raw > begin ? raw - begin : 0, at, content.size());
    const std::size_t to = std::clamp(
        raw + size > begin ? raw + size - begin : 0, from, content.size());
    output.append(content.substr(at, from - at));
    AppendContent(output, spans, content.substr(from, to - from));
    at = to;
  }
  output.append(content.substr(at));
  return true;
}

std::vector<const ChatMessage*> ReorderQwen4Messages(
    std::span<const ChatMessage> messages) {
  // Mirror the Qwen4 Jinja template's tool-result ordering: sort contiguous
  // text-only tool-result runs by matching assistant tool_calls[].id order when
  // every explicit tool_call_id resolves.
  std::vector<const ChatMessage*> ordered;
  ordered.reserve(messages.size());
  std::vector<std::string_view> call_ids;
  struct PendingTool {
    std::size_t position{0};
    const ChatMessage* msg{nullptr};
  };
  std::vector<PendingTool> pending;
  bool unresolved = false;

  const auto flush_pending = [&]() {
    if (pending.empty()) {
      unresolved = false;
      return;
    }
    if (!unresolved) {
      std::stable_sort(pending.begin(), pending.end(),
                       [](const PendingTool& a, const PendingTool& b) {
                         return a.position < b.position;
                       });
    }
    for (const auto& item : pending) {
      ordered.push_back(item.msg);
    }
    pending.clear();
    unresolved = false;
  };

  for (const auto& msg : messages) {
    if (msg.role != ChatRole::kTool) {
      flush_pending();
      if (msg.role == ChatRole::kAssistant) {
        call_ids.clear();
        for (const auto& call : msg.tool_calls) {
          if (!call.id.empty()) {
            call_ids.emplace_back(call.id);
          }
        }
      }
      ordered.push_back(&msg);
      continue;
    }
    if (!msg.images.empty()) {
      unresolved = true;
    }
    std::optional<std::size_t> position;
    if (!msg.tool_call_id.empty()) {
      for (std::size_t idx = 0; idx < call_ids.size(); ++idx) {
        if (call_ids[idx] == msg.tool_call_id) {
          position = idx;
          break;
        }
      }
    }
    if (!position.has_value()) {
      unresolved = true;
    }
    pending.push_back({position.value_or(0), &msg});
  }
  flush_pending();
  return ordered;
}

std::optional<std::string> RenderQwen4(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<std::size_t>* image_offsets, std::size_t* stable_prefix_bytes,
    std::vector<ContentSpan>* content_spans) {
  const auto effort = ResolveQwen4Effort(options, error_msg);
  if (!effort.has_value()) {
    return std::nullopt;
  }
  const auto estimated_len =
      EstimateAndValidatePrompt(messages, tools, options, error_msg);
  if (!estimated_len.has_value()) {
    return std::nullopt;
  }

  std::string output;
  output.reserve(*estimated_len + 256);

  // Qwen4 always opens with the system effort turn (+ tools when present).
  output.append(kImStart).append("system\nReasoning effort is set to ");
  output.append(*effort);
  output.push_back('.');
  if (!tools.empty()) {
    output.append("\n\n");
    AppendQwen4ToolsPrompt(output, tools, content_spans);
  }
  output.append(kImEnd).append("\n");

  const std::vector<const ChatMessage*> ordered =
      ReorderQwen4Messages(messages);

  std::optional<std::size_t> last_user_index;
  if (!options.preserve_thinking) {
    for (std::size_t idx = ordered.size(); idx > 0; --idx) {
      if (ordered[idx - 1]->role == ChatRole::kUser) {
        last_user_index = idx - 1;
        break;
      }
    }
  }

  const bool final_user_turn =
      ordered.size() >= 2 && ordered.back()->role == ChatRole::kUser &&
      ordered.back()->images.empty() &&
      (ordered[ordered.size() - 2]->role == ChatRole::kTool ||
       ordered[ordered.size() - 2]->role == ChatRole::kUser);

  std::size_t image_count = 0;
  std::optional<std::size_t> mutable_reasoning;
  bool seen_assistant = false;
  std::optional<std::size_t> final_user_start;

  for (std::size_t idx = 0; idx < ordered.size(); ++idx) {
    const ChatMessage& msg = *ordered[idx];
    if (msg.role == ChatRole::kSystem || msg.role == ChatRole::kDeveloper) {
      output.append(kImStart).append("system\n");
      AppendContent(output, content_spans, msg.content);
      if (!msg.framing_suffix.empty()) {
        std::size_t at = 0;
        const std::string_view suffix = msg.framing_suffix;
        for (const auto& [offset, size] : msg.framing_client_ranges) {
          const std::size_t from = std::clamp(offset, at, suffix.size());
          const std::size_t to = std::clamp(offset + size, from, suffix.size());
          output.append(suffix.substr(at, from - at));
          AppendContent(output, content_spans, suffix.substr(from, to - from));
          at = to;
        }
        output.append(suffix.substr(at));
      }
      output.append(kImEnd).append("\n");
    } else if (msg.role == ChatRole::kUser) {
      if (final_user_turn && seen_assistant && idx + 1 == ordered.size()) {
        final_user_start = output.size();
      }
      output.append(kImStart).append("user\n");
      AppendMessageContent(output, msg, options, image_count, image_offsets,
                           content_spans, /*trim_content=*/false,
                           /*emit_vision_id=*/false);
      output.append(kImEnd).append("\n");
    } else if (msg.role == ChatRole::kAssistant) {
      if (!options.preserve_thinking && last_user_index.has_value() &&
          idx > *last_user_index && !mutable_reasoning.has_value()) {
        mutable_reasoning = output.size();
      }
      seen_assistant = true;
      const bool drop_reasoning = !options.preserve_thinking &&
                                  last_user_index.has_value() &&
                                  idx < *last_user_index;
      const std::string_view reasoning =
          drop_reasoning ? std::string_view{} : Trim(msg.thought);
      output.append(kImStart).append("assistant\n<think>");
      if (*effort == "off" && reasoning.empty()) {
        output.append("</think>");
      } else {
        AppendContent(output, content_spans, reasoning);
        output.append("</think>");
      }
      AppendMessageContent(output, msg, options, image_count, image_offsets,
                           content_spans, /*trim_content=*/true,
                           /*emit_vision_id=*/false);
      if (!msg.tool_calls.empty()) {
        AppendToolCalls(output, msg.tool_calls, content_spans,
                        /*newline_between_calls=*/false);
      }
      output.append(kImEnd).append("\n");
    } else if (msg.role == ChatRole::kTool) {
      output.append(kImStart).append("tool\n");
      AppendMessageContent(output, msg, options, image_count, image_offsets,
                           content_spans, /*trim_content=*/false,
                           /*emit_vision_id=*/false);
      output.append("\n").append(kImEnd).append("\n");
    }

    if (output.size() > options.max_output_bytes) {
      if (error_msg != nullptr) {
        *error_msg =
            "Prompt exceeded max output bytes during message rendering";
      }
      return std::nullopt;
    }
  }

  if (stable_prefix_bytes != nullptr) {
    *stable_prefix_bytes = std::min(mutable_reasoning.value_or(output.size()),
                                    final_user_start.value_or(output.size()));
  }
  if (options.add_generation_prompt) {
    output.append(
        GenerationPrompt(*effort != "off", QwenChatTemplate::Profile::kQwen4));
  }

  if (output.size() > options.max_output_bytes) {
    if (error_msg != nullptr) {
      *error_msg = "Prompt exceeded max output bytes after generation prompt";
    }
    return std::nullopt;
  }
  return output;
}

}  // namespace

std::optional<std::string> QwenChatTemplate::Render(
    std::span<const ChatMessage> messages, const ChatTemplateOptions& options,
    std::string* error_msg) {
  return Render(messages, {}, options, error_msg);
}

std::optional<std::string> QwenChatTemplate::Render(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<std::size_t>* image_offsets, std::size_t* stable_prefix_bytes,
    std::vector<ContentSpan>* content_spans) {
  return RenderForProfile(Profile::kQwen38Reasoning, messages, tools, options,
                          error_msg, image_offsets, stable_prefix_bytes,
                          content_spans);
}

void OrderToolResults(std::vector<ChatMessage>* messages) {
  std::vector<std::string_view> calls;
  for (std::size_t at = 0; at < messages->size(); ++at) {
    if ((*messages)[at].role == ChatRole::kAssistant) {
      calls.clear();
      for (const auto& call : (*messages)[at].tool_calls)
        calls.emplace_back(call.id);
    }
    if ((*messages)[at].role != ChatRole::kTool)
      continue;
    std::size_t end = at;
    bool answers = true;
    while (end < messages->size() && (*messages)[end].role == ChatRole::kTool) {
      const std::string& id = (*messages)[end].tool_call_id;
      answers =
          answers && !id.empty() && std::ranges::find(calls, id) != calls.end();
      ++end;
    }
    if (answers) {
      std::stable_sort(messages->begin() + static_cast<std::ptrdiff_t>(at),
                       messages->begin() + static_cast<std::ptrdiff_t>(end),
                       [&](const ChatMessage& a, const ChatMessage& b) {
                         return std::ranges::find(calls, a.tool_call_id) <
                                std::ranges::find(calls, b.tool_call_id);
                       });
    }
    at = end - 1;
  }
}

std::optional<std::string> QwenChatTemplate::RenderForProfile(
    Profile profile, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg, std::vector<std::size_t>* image_offsets,
    std::size_t* stable_prefix_bytes, std::vector<ContentSpan>* content_spans) {
  if (image_offsets != nullptr)
    image_offsets->clear();
  if (content_spans != nullptr)
    content_spans->clear();
  if (messages.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "No messages provided";
    }
    return std::nullopt;
  }
  if (profile == Profile::kQwen4) {
    return RenderQwen4(messages, tools, options, error_msg, image_offsets,
                       stable_prefix_bytes, content_spans);
  }

  const auto estimated_len =
      EstimateAndValidatePrompt(messages, tools, options, error_msg);
  if (!estimated_len.has_value()) {
    return std::nullopt;
  }

  std::string output;
  output.reserve(*estimated_len);

  std::size_t message_index = 0;
  std::string system_content;
  std::vector<ContentSpan> system_content_spans;
  while (message_index < messages.size() &&
         IsSystemMessage(messages[message_index])) {
    AppendSystemText(system_content, &system_content_spans,
                     messages[message_index],
                     system_content.empty() ? "" : "\n");
    ++message_index;
  }

  std::string system_prefix;
  std::vector<ContentSpan> system_spans;
  AppendReasoningInstruction(system_prefix, options);
  AppendToolsPrompt(system_prefix, tools, options.require_tool_call,
                    &system_spans);
  if (!system_prefix.empty() && !system_content.empty()) {
    system_prefix.append("\n\n");
  }
  const auto system_content_offset = system_prefix.size();
  system_prefix.append(system_content);
  for (const auto& span : system_content_spans)
    system_spans.push_back({system_content_offset + span.offset, span.size});
  if (!system_prefix.empty()) {
    output.append(kImStart).append("system\n");
    const auto prefix_offset = output.size();
    output.append(system_prefix);
    output.append(kImEnd).append("\n");
    if (content_spans != nullptr) {
      for (const auto& span : system_spans)
        content_spans->push_back({prefix_offset + span.offset, span.size});
    }
  }

  std::size_t last_user_index = messages.size();
  for (std::size_t index = messages.size(); index > 0; --index) {
    if (messages[index - 1].role == ChatRole::kUser) {
      const auto content = Trim(messages[index - 1].content);
      if (messages[index - 1].images.empty() &&
          content.starts_with("<tool_response>") &&
          content.ends_with("</tool_response>"))
        continue;
      last_user_index = index - 1;
      break;
    }
  }
  // The reference refuses a chat without a user message. Clients send them (a
  // system message alone, or a history whose first turns were cut), so it is
  // rendered as it is, and every reply counts as part of the current cycle.
  const bool has_user = last_user_index != messages.size();
  if (!has_user)
    last_user_index = 0;
  const auto current_cycle = [&](std::size_t index) {
    return !has_user || index > last_user_index;
  };

  std::size_t image_count = 0;
  std::optional<std::size_t> mutable_reasoning;
  // Agent clients may end every request with a user message that the next
  // request replaces (per-turn runtime context) rather than keeps. A
  // checkpoint at the end of the prompt then never prefixes the next request.
  // Such context follows a tool result or another user message, not an
  // assistant reply, so only then keep the checkpoint before the final
  // text-only user turn. A client that keeps the message prefills it again.
  // Later system messages do not count: a reminder before or after the final
  // user turn neither turns this rule on nor off.
  const auto earlier = messages.first(last_user_index);
  const auto before_user =
      std::find_if_not(earlier.rbegin(), earlier.rend(), IsSystemMessage);
  const bool final_user_turn =
      has_user &&
      std::ranges::all_of(messages.subspan(last_user_index + 1),
                          IsSystemMessage) &&
      messages[last_user_index].images.empty() &&
      before_user != earlier.rend() &&
      (before_user->role == ChatRole::kTool ||
       before_user->role == ChatRole::kUser);
  const std::string later_system_turn = std::string(kImStart) + "system\n";
  bool seen_assistant = false;
  std::optional<std::size_t> final_user_start;
  for (; message_index < messages.size(); ++message_index) {
    const auto& msg = messages[message_index];
    // Agent clients send system messages in the middle of a chat, such as
    // reminders. Each one stays where it was sent, so the prompt before it
    // does not change and its cached state is used again. The reference
    // template refuses these; its successor and several finetunes of this
    // family write them as a system turn in place.
    if (IsSystemMessage(msg)) {
      if (AppendSystemText(output, content_spans, msg, later_system_turn))
        output.append(kImEnd).append("\n");
      continue;
    }
    const bool tool_result = msg.role == ChatRole::kTool;
    if (tool_result) {
      output.append(kImStart).append("user\n");
      while (message_index < messages.size() &&
             messages[message_index].role == ChatRole::kTool) {
        const auto& tool_message = messages[message_index];
        output.append("<tool_response>\n");
        AppendMessageContent(output, tool_message, options, image_count,
                             image_offsets, content_spans);
        output.append("\n</tool_response>");
        ++message_index;
        if (message_index < messages.size() &&
            messages[message_index].role == ChatRole::kTool) {
          output.push_back('\n');
        }
      }
      --message_index;
      output.append(kImEnd).append("\n");
      continue;
    }
    // Current tool-cycle assistants retain their reasoning even when older
    // reasoning is disabled. A new user turn removes it, including empty
    // <think> framing. Keep a checkpoint before the first affected assistant.
    if (!options.preserve_thinking && msg.role == ChatRole::kAssistant &&
        current_cycle(message_index) && !mutable_reasoning)
      mutable_reasoning = output.size();
    if (msg.role == ChatRole::kAssistant)
      seen_assistant = true;
    else if (final_user_turn && seen_assistant &&
             message_index == last_user_index)
      final_user_start = output.size();
    const auto role_name = ToString(msg.role);
    output.append(kImStart);
    output.append(role_name);
    output.push_back('\n');

    const std::string_view thought = Trim(msg.thought);
    if (msg.role == ChatRole::kAssistant &&
        (options.preserve_thinking || current_cycle(message_index))) {
      output.append("<think>\n");
      AppendContent(output, content_spans, thought);
      output.append("\n</think>\n\n");
    }

    const bool has_content = AppendMessageContent(
        output, msg, options, image_count, image_offsets, content_spans);
    if (msg.role == ChatRole::kAssistant && !msg.tool_calls.empty()) {
      if (has_content) {
        output.append("\n\n");
      }
      AppendToolCalls(output, msg.tool_calls, content_spans);
    }
    output.append(kImEnd).append("\n");

    if (output.size() > options.max_output_bytes) {
      if (error_msg != nullptr) {
        *error_msg =
            "Prompt exceeded max output bytes during message rendering";
      }
      return std::nullopt;
    }
  }

  if (stable_prefix_bytes != nullptr)
    *stable_prefix_bytes = std::min(mutable_reasoning.value_or(output.size()),
                                    final_user_start.value_or(output.size()));
  if (options.add_generation_prompt)
    output.append(GenerationPrompt(options.enable_thinking));

  if (output.size() > options.max_output_bytes) {
    if (error_msg != nullptr) {
      *error_msg = "Prompt exceeded max output bytes after generation prompt";
    }
    return std::nullopt;
  }

  return output;
}

std::string_view GenerationPrompt(bool enable_thinking) {
  return GenerationPrompt(enable_thinking,
                          QwenChatTemplate::Profile::kQwen38Reasoning);
}

std::string_view GenerationPrompt(bool enable_thinking,
                                  QwenChatTemplate::Profile profile) noexcept {
  if (profile == QwenChatTemplate::Profile::kQwen4) {
    static constexpr std::string_view kQwen4ThinkingSuffix =
        "assistant\n<think>";
    static constexpr std::string_view kQwen4AnsweredSuffix =
        "assistant\n<think></think>";
    static constexpr auto kQwen4Thinking =
        ConcatControlText<kImStart, kQwen4ThinkingSuffix>();
    static constexpr auto kQwen4Answered =
        ConcatControlText<kImStart, kQwen4AnsweredSuffix>();
    return enable_thinking
               ? std::string_view(kQwen4Thinking.data(), kQwen4Thinking.size())
               : std::string_view(kQwen4Answered.data(), kQwen4Answered.size());
  }
  static constexpr std::string_view kThinkingSuffix = "assistant\n<think>\n";
  static constexpr std::string_view kAnsweredSuffix =
      "assistant\n<think>\n\n</think>\n\n";
  static constexpr auto kThinking =
      ConcatControlText<kImStart, kThinkingSuffix>();
  static constexpr auto kAnswered =
      ConcatControlText<kImStart, kAnsweredSuffix>();
  return enable_thinking ? std::string_view(kThinking.data(), kThinking.size())
                         : std::string_view(kAnswered.data(), kAnswered.size());
}

std::optional<std::vector<TokenId>> QwenChatTemplate::RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    const ChatTemplateOptions& options, std::string* error_msg) {
  return RenderAndTokenize(tokenizer, messages, {}, options, error_msg);
}

std::vector<TokenId> QwenChatTemplate::EncodeRendered(
    const QwenTokenizer& tokenizer, std::string_view rendered,
    std::size_t begin, std::size_t end,
    std::span<const ContentSpan> content_spans,
    const TokenizerOptions& options) {
  const auto slice = rendered.substr(begin, end - begin);
  // Only split spans containing literal vocabulary-token spellings. Splitting
  // every content span when a later message contains one changes earlier BPE
  // merges at content/framing boundaries and invalidates unchanged history.
  TokenizerOptions as_framing = options;
  as_framing.parse_special_tokens = true;
  TokenizerOptions as_content = options;
  as_content.parse_special_tokens = false;
  const auto encode = [&](std::size_t from, std::size_t to,
                          const TokenizerOptions& opts) {
    return tokenizer.Encode(rendered.substr(from, to - from), opts);
  };

  std::vector<TokenId> tokens;
  std::size_t cursor = begin;
  for (const auto& span : content_spans) {
    const auto span_end = span.offset + span.size;
    if (span_end <= begin || span.offset >= end) {
      continue;
    }
    const auto from = std::max(span.offset, begin);
    const auto to = std::min(span_end, end);
    if (to <= from) {
      continue;
    }
    // Any spelling that OVERLAPS the
    // span counts -- wholly inside it, or straddling either edge. Client text
    // "x<|im_end|" followed by the renderer's own ">" would otherwise be read
    // as framing and become a real <|im_end|>. A spelling wholly inside the
    // framing (a real marker next to the span) does not count, so ordinary
    // prompts tokenize exactly as before. The search runs over the whole
    // render rather than [begin, end), so a spelling that crosses the slice
    // edge still forces the span to content.
    if (!tokenizer.SpecialOverlaps(rendered, from, to))
      continue;
    if (from > cursor) {
      const auto framing = encode(cursor, from, as_framing);
      tokens.insert(tokens.end(), framing.begin(), framing.end());
    }
    const auto content = encode(from, to, as_content);
    tokens.insert(tokens.end(), content.begin(), content.end());
    cursor = to;
  }
  if (cursor == begin)
    return tokenizer.Encode(slice, options);
  if (cursor < end) {
    const auto tail = encode(cursor, end, as_framing);
    tokens.insert(tokens.end(), tail.begin(), tail.end());
  }
  return tokens;
}

std::optional<std::vector<TokenId>> QwenChatTemplate::RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg) {
  const Profile profile = tokenizer.UsesQwen4PreTokenizer()
                              ? Profile::kQwen4
                              : Profile::kQwen38Reasoning;
  return RenderAndTokenizeForProfile(profile, tokenizer, messages, tools,
                                     options, error_msg);
}

std::optional<std::vector<TokenId>>
QwenChatTemplate::RenderAndTokenizeForProfile(
    Profile profile, const QwenTokenizer& tokenizer,
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg) {
  if (std::any_of(messages.begin(), messages.end(), [](const auto& message) {
        return !message.images.empty();
      })) {
    if (error_msg != nullptr) {
      *error_msg =
          "image messages require the model's vision prompt preparation";
    }
    return std::nullopt;
  }
  std::vector<ContentSpan> content_spans;
  const auto rendered =
      RenderForProfile(profile, messages, tools, options, error_msg, nullptr,
                       nullptr, &content_spans);
  if (!rendered.has_value()) {
    return std::nullopt;
  }

  TokenizerOptions tok_opts;
  tok_opts.add_bos = false;
  tok_opts.add_eos = false;
  tok_opts.parse_special_tokens = true;
  return EncodeRendered(tokenizer, *rendered, 0, rendered->size(),
                        content_spans, tok_opts);
}

}  // namespace superroc::tokenization
