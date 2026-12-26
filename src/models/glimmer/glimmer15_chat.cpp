#include "src/models/glimmer/glimmer15_chat.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/models/closed_thought_history.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"

namespace superroc::tokenization {
namespace {

constexpr std::string_view kImageContentError = "invalid message image content";

constexpr std::string_view kEmptyObjectSchema =
    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": "
    "false}";

// The 1.5 template's esc macro: caller text cannot tokenize as structure
// ("<|...|>" control tokens, bare media placeholders).
std::string ReplaceAll(std::string text, std::string_view from,
                       std::string_view to) {
  if (from.empty() || text.empty()) {
    return text;
  }
  std::string out;
  out.reserve(text.size());
  std::size_t at = 0;
  while (at < text.size()) {
    const auto hit = text.find(from, at);
    if (hit == std::string::npos) {
      out.append(text, at, std::string::npos);
      break;
    }
    out.append(text, at, hit - at);
    out.append(to);
    at = hit + from.size();
  }
  return out;
}

std::string Esc(std::string_view value) {
  std::string text = ReplaceAll(std::string(value), "<|", "< |");
  text = ReplaceAll(text, "<image>", "< image>");
  text = ReplaceAll(text, "<video>", "< video>");
  return text;
}

std::string EscHeader(std::string_view value) {
  std::string text = Esc(value);
  text = ReplaceAll(std::move(text), "\r", " ");
  text = ReplaceAll(std::move(text), "\n", " ");
  return text;
}

std::string EscAttr(std::string_view value) {
  std::string text = EscHeader(value);
  text = ReplaceAll(std::move(text), "&", "&amp;");
  text = ReplaceAll(std::move(text), "\"", "&quot;");
  text = ReplaceAll(std::move(text), "'", "&#39;");
  text = ReplaceAll(std::move(text), "<", "&lt;");
  text = ReplaceAll(std::move(text), ">", "&gt;");
  return text;
}

// A JSON string literal in the template's tojson spelling. esc() is applied
// afterwards at the call sites, as the template does (esc(x | tojson)).
std::string JsonString(std::string_view value) {
  return json::Value(std::string(value)).tojson();
}

// The template's instruction replacements, applied after esc, in order.
std::string EscInstructions(std::string_view value) {
  std::string text = Esc(value);
  text = ReplaceAll(std::move(text), "Reasoning effort", "Reasoning strength");
  text = ReplaceAll(std::move(text), "Reasoning Effort", "Reasoning Strength");
  text = ReplaceAll(std::move(text), "reasoning effort", "reasoning strength");
  text = ReplaceAll(std::move(text), "REASONING EFFORT", "REASONING STRENGTH");
  return text;
}

// The strength-line suppression check: 'reasoning strength:' in
// instructions.lower(). The substring is ASCII, so ASCII lowering cannot
// create or destroy a match that Python's lower() would decide differently.
bool ContainsReasoningStrength(std::string_view text) {
  std::string low;
  low.reserve(text.size());
  for (const char c : text) {
    const auto u = static_cast<unsigned char>(c);
    low.push_back(
        static_cast<char>(u >= 'A' && u <= 'Z' ? u + ('a' - 'A') : u));
  }
  return low.find("reasoning strength:") != std::string::npos;
}

// audit J1 pattern, as glimmer_chat.cpp: message text is content, tokenized
// as text even when it spells a control token (esc already neutralizes them,
// the span is belt and suspenders). Framing strings are unchanged.
void AppendContent(std::string& out, std::vector<ContentSpan>* spans,
                   std::string_view text) {
  if (text.empty()) {
    return;
  }
  const auto begin = out.size();
  out.append(text);
  if (spans != nullptr) {
    spans->push_back({begin, out.size() - begin});
  }
}

// One message's content: esc'd text segments with one <|patch|> per image at
// its offset (framing, outside the spans, so it tokenizes as the marker).
// The instructions mode applies the template's effort/strength replacements
// per segment, which is where they can match: the phrases contain no '<'.
void AppendEscapedText(std::string& out, std::vector<ContentSpan>* spans,
                       std::string_view text, bool instructions) {
  if (text.empty()) {
    return;
  }
  AppendContent(out, spans, instructions ? EscInstructions(text) : Esc(text));
}

// `image_offsets` (when given) receives each marker's byte offset in `out`,
// so the caller can expand the marker to the image's vision tokens.
void AppendMessageText(std::string& out, std::vector<ContentSpan>* spans,
                       std::string_view text,
                       std::span<const ChatMessage::ImagePart> images,
                       std::vector<std::size_t>* image_offsets = nullptr,
                       bool instructions = false) {
  std::size_t at = 0;
  for (const auto& image : images) {
    AppendEscapedText(out, spans, text.substr(at, image.offset - at),
                      instructions);
    if (image_offsets != nullptr) {
      image_offsets->push_back(out.size());
    }
    out.append("<|patch|>");
    at = image.offset;
  }
  AppendEscapedText(out, spans, text.substr(at), instructions);
}

bool ImagesValid(const ChatMessage& message, std::string* error_msg) {
  std::size_t previous = 0;
  for (const auto& image : message.images) {
    if (image.bytes == nullptr || image.offset < previous ||
        image.offset > message.content.size()) {
      if (error_msg != nullptr) {
        *error_msg = std::string(kImageContentError);
      }
      return false;
    }
    previous = image.offset;
  }
  return true;
}

// The template's render_atem. Values arrive pre-rendered by the API layer
// (strings raw, every other JSON type in tojson spelling), esc'd uniformly
// here exactly as the template esc's each branch's output.
void AppendAtemCall(std::string& out, const ChatMessage::ToolCall& call) {
  out.append(kGlimmerCallStart);
  out.append(EscAttr(call.name));
  out.append("\">\n");
  for (const auto& argument : call.arguments) {
    out.append("<atem:parameter name=\"");
    out.append(EscAttr(argument.name));
    out.append("\">");
    out.append(Esc(argument.value));
    out.append("</atem:parameter>\n");
  }
  out.append("</atem:invoke>\n</atem:function_calls>");
}

// One function-schema line, full or deferred (tool_name_and_description mode,
// the template's deferred_render_mode default).
bool AppendFnLine(std::string& fns, std::string name,
                  const std::string& description,
                  const std::string& parameters_json, bool deferred,
                  std::string* error_msg) {
  std::string line = "\n{\"name\": ";
  line += Esc(JsonString(name));
  line += ", \"description\": ";
  if (deferred) {
    line += Esc(JsonString(description + " [deferred: use tool_search to load "
                                         "full schema]"));
    line += ", \"defer_loading\": true}";
    fns += line;
    return true;
  }
  line += Esc(JsonString(description));
  line += ", \"parameters\": ";
  std::string parameters;
  if (parameters_json.empty()) {
    parameters = std::string(kEmptyObjectSchema);
  } else {
    json::Value parsed;
    try {
      parsed = json::parse_as_written(parameters_json);
    } catch (const std::exception& error) {
      if (error_msg != nullptr) {
        *error_msg = "tool '" + name +
                     "' parameters_json is not valid JSON: " + error.what();
      }
      return false;
    }
    if (parsed.empty()) {
      // A falsy parameters value renders as the template's empty schema.
      parameters = std::string(kEmptyObjectSchema);
    } else if (parsed.is_object()) {
      parameters = parsed.tojson();
      if (!parsed.contains("additionalProperties")) {
        parameters.pop_back();
        parameters += ", \"additionalProperties\": false}";
      }
    } else {
      parameters = parsed.tojson();
    }
  }
  line += Esc(parameters);
  line += "}";
  fns += line;
  return true;
}

// The pinned template's render_tool_defs (tool_name_and_description mode).
bool AppendToolDefs(std::string& out, std::span<const ChatTool> tools,
                    std::string* error_msg) {
  out.append(
      "In this environment you have access to a set of tools you can use to "
      "answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block "
      "like the following:\n"
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:"
      "parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists "
      "and objects should use JSON format. Note that spaces for string values "
      "are not stripped. The output is not expected to be valid XML and is "
      "parsed with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n");
  std::string meta;
  std::string fns;
  bool loose = false;
  for (const ChatTool& tool : tools) {
    if (tool.is_namespace) {
      const bool ns_deferred =
          tool.defer_loading.has_value() && *tool.defer_loading;
      std::string ns_desc = tool.description;
      if (ns_deferred) {
        ns_desc = (ns_desc.empty() ? std::string() : ns_desc + " ") +
                  "[deferred: use tool_search to discover functions]";
      }
      meta += "\n{\"name\": ";
      meta += Esc(JsonString(tool.name));
      meta += ", \"description\": ";
      meta += Esc(JsonString(ns_desc));
      meta += ns_deferred ? ", \"has_deferred_functions\": true}" : "}";
      // A member is eager only when the namespace mixes explicit-eager and
      // deferred members and this member is explicitly eager.
      bool any_not_false = false;
      bool any_explicit_false = false;
      for (const ChatTool& member : tool.namespace_tools) {
        any_not_false = any_not_false || !member.defer_loading.has_value() ||
                        *member.defer_loading;
        any_explicit_false =
            any_explicit_false ||
            (member.defer_loading.has_value() && !*member.defer_loading);
      }
      for (const ChatTool& member : tool.namespace_tools) {
        const bool eager = any_not_false && any_explicit_false &&
                           member.defer_loading.has_value() &&
                           !*member.defer_loading;
        if (!ns_deferred || eager) {
          if (!AppendFnLine(
                  fns, tool.name + "." + member.name, member.description,
                  member.parameters_json,
                  member.defer_loading.has_value() && *member.defer_loading,
                  error_msg)) {
            return false;
          }
        }
      }
    } else {
      if (!loose) {
        meta += "\n{\"name\": \"\", \"description\": \"\"}";
        loose = true;
      }
      if (!AppendFnLine(fns, tool.name, tool.description, tool.parameters_json,
                        tool.defer_loading.has_value() && *tool.defer_loading,
                        error_msg)) {
        return false;
      }
    }
  }
  out.append("// Tool metadata");
  out.append(meta);
  out.append("\n// Function schemas");
  out.append(fns);
  out.append(
      "\n\n"
      "Here are examples of how to call functions in the tool set. To "
      "make parallel tool calls, emit each call as its own message "
      "(one tool call per message) in consecutive messages, as shown "
      "below:\n"
      "(If the tool namespace is not specified, invoke the function "
      "directly as `example_function_name_1` rather than "
      "`example_tool_name_1.example_function_name_1`)\n\n"
      "to=example_tool_name_1.example_function_name_1\n\n"
      "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1."
      "example_function_name_1\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:"
      "parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
      "to=example_tool_name_2.example_function_name_2\n\n"
      "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2."
      "example_function_name_2\">\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value "
      "for the second parameter\nthat can span\n\"multiple\" lines\n"
      "</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_3\">value_3</atem:"
      "parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
      "Tool Use Constraints:\n"
      "You can only invoke one tool call in a single message. To "
      "invoke multiple tools in parallel, emit them across separate "
      "messages in the same assistant turn, one per message.");
  return true;
}

// The template's render_valid_recipients. Namespace tools list name.*; only
// the first plain function tool gives the [func_name] example; recipients are
// sorted by code point, which UTF-8 byte order gives for free.
void AppendValidRecipients(std::string& out, std::span<const ChatTool> tools) {
  out.append("Use the appropriate recipient for each message:\n\n");
  std::vector<std::string> recipients;
  recipients.emplace_back("\"self\"");
  out.append("- \"self\": private reasoning and tool planning.\n");
  recipients.emplace_back("\"commentary\"");
  out.append(
      "- \"commentary\": user-visible intermediate updates while the "
      "assistant will continue working, including messages sent to the user "
      "before or between tool calls.\n");
  if (!tools.empty()) {
    std::vector<std::string> names;
    bool have_plain = false;
    for (const ChatTool& tool : tools) {
      if (tool.is_namespace) {
        names.push_back(tool.name + ".*");
      } else if (!have_plain) {
        have_plain = true;
        names.push_back("[func_name] (e.g., " + tool.name + ")");
      }
    }
    std::vector<std::string> unique;
    for (const std::string& name : names) {
      if (std::find(unique.begin(), unique.end(), name) == unique.end()) {
        unique.push_back(name);
      }
    }
    std::sort(unique.begin(), unique.end());
    for (const std::string& name : unique) {
      recipients.push_back("\"" + EscHeader(name) + "\"");
    }
    out.append(
        "- \"tool\" or \"[tool name]\": the name of the tool to "
        "call.\n");
  }
  recipients.emplace_back("\"user\"");
  out.append(
      "- \"user\": messages that end the assistant turn, such as a completed "
      "response or clarification question that waits for the user's reply; "
      "do not use for pre-tool updates or partial responses.\n");
  out.append("\n# Valid recipients: ");
  for (std::size_t i = 0; i < recipients.size(); ++i) {
    if (i != 0) {
      out.append(", ");
    }
    out.append(recipients[i]);
  }
  out.push_back('.');
}

// The reasoning_effort map: low 8, medium 32, high 256, xhigh 512 (the
// template's default). An explicit reasoning_strength naming one of the four
// keys wins, as glimmer_chat.cpp's strength override does.
int ReasoningStrength(const ChatTemplateOptions& options) noexcept {
  constexpr std::array<std::pair<std::string_view, int>, 4> kKeys{{
      {"low", 8},
      {"medium", 32},
      {"high", 256},
      {"xhigh", 512},
  }};
  for (const auto& [key, strength] : kKeys) {
    if (options.reasoning_strength == key) {
      return strength;
    }
  }
  switch (options.reasoning_effort) {
    case QwenReasoningEffort::kLow:
      return 8;
    case QwenReasoningEffort::kMedium:
      return 32;
    case QwenReasoningEffort::kHigh:
      return 256;
    case QwenReasoningEffort::kDefault:
    case QwenReasoningEffort::kXHigh:
      break;
  }
  return 512;
}

// The template's current_date: an option pins it (tests), otherwise today's
// UTC date. Empty (clock failure) drops the line, as the template's falsy
// current_date does.
std::string CurrentDate(const ChatTemplateOptions& options) noexcept {
  if (!options.current_date.empty()) {
    return options.current_date;
  }
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  if (gmtime_r(&now, &utc) == nullptr) {
    return {};
  }
  char date[16];
  if (std::strftime(date, sizeof(date), "%Y-%m-%d", &utc) == 0) {
    return {};
  }
  return std::string(date);
}

std::string_view RoleText(ChatRole role) noexcept {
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

// The tool message's name: message.name, else the tool_call whose id matches
// tool_call_id (last match wins, as the template's search loop overwrites),
// else that id: a client that drops old messages sends results whose call is
// gone. The template refuses a result without any of them; it is still worth
// reading.
std::string ToolMessageName(std::span<const ChatMessage> messages,
                            const ChatMessage& message) {
  if (!message.name.empty()) {
    return message.name;
  }
  if (message.tool_call_id.empty()) {
    static std::once_flag said;
    std::call_once(said, [] {
      std::fputs(
          "event=tool_result_without_name reason=\"a tool result has no name "
          "and no tool_call_id; the prompt calls its tool unknown\"\n",
          stderr);
    });
    return "unknown";
  }
  std::string name = message.tool_call_id;
  for (const ChatMessage& other : messages) {
    for (const auto& call : other.tool_calls) {
      if (call.id == message.tool_call_id) {
        name = call.name;
      }
    }
  }
  return name;
}

}  // namespace

bool HasGlimmer15Template(const core::GgufReader& reader) {
  const auto template_str = reader.GetMetadataString("tokenizer.chat_template");
  if (!template_str.has_value() || template_str->empty()) {
    return false;
  }
  const auto* begin =
      reinterpret_cast<const std::uint8_t*>(template_str->data());
  return crypto::Sha256Hex({begin, template_str->size()}) ==
         kGlimmer15ChatTemplateSha256;
}

std::vector<std::string> GlimmerReasoningEffortLevels(bool template_15) {
  return {"low", "medium", template_15 ? "xhigh" : "high"};
}

std::optional<std::string> Glimmer15Render(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg, std::vector<ContentSpan>* content_spans,
    std::vector<std::size_t>* image_offsets) {
  if (content_spans != nullptr) {
    content_spans->clear();
  }
  if (image_offsets != nullptr) {
    image_offsets->clear();
  }
  for (const ChatMessage& message : messages) {
    if (!ImagesValid(message, error_msg)) {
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
  out.reserve(2048);
  out.append(tokenizer.DecodeToken(bos));

  // The first system/developer message becomes the instructions part; the
  // rest of the messages render in the loop.
  std::size_t rest_start = 0;
  std::string instructions;
  std::vector<ContentSpan> instruction_spans;
  std::vector<std::size_t> instruction_markers;
  if (!messages.empty() && (messages[0].role == ChatRole::kSystem ||
                            messages[0].role == ChatRole::kDeveloper)) {
    rest_start = 1;
    AppendMessageText(instructions, &instruction_spans,
                      TextWithInstructions(messages[0]), messages[0].images,
                      &instruction_markers,
                      /*instructions=*/true);
  }

  // The system block: parts joined with two newlines inside the framing.
  out.append("<|start|>system<|message|>");
  bool first_part = true;
  const auto append_part = [&out, &first_part](const std::string& part) {
    if (!first_part) {
      out.append("\n\n");
    }
    out.append(part);
    first_part = false;
  };
  append_part(
      "You are an open source large language model trained by Meta "
      "Superintelligence Labs");
  append_part("Knowledge cutoff: 2026-02-28.");
  const std::string current_date = CurrentDate(options);
  if (!current_date.empty()) {
    append_part("Current date: " + current_date + ".");
  }
  if (!instructions.empty()) {
    if (!first_part) {
      out.append("\n\n");
    }
    const auto base = out.size();
    out.append(instructions);
    if (content_spans != nullptr) {
      for (const auto& span : instruction_spans) {
        content_spans->push_back({base + span.offset, span.size});
      }
    }
    if (image_offsets != nullptr) {
      for (const auto marker : instruction_markers) {
        image_offsets->push_back(base + marker);
      }
    }
    first_part = false;
  }
  if (!tools.empty()) {
    std::string tool_defs;
    if (!AppendToolDefs(tool_defs, tools, error_msg)) {
      return std::nullopt;
    }
    append_part(tool_defs);
  }
  if (!options.json_schema_json.empty()) {
    append_part(
        "In your final response to the user's latest message the output must "
        "adhere to the following json schema: " +
        Esc(options.json_schema_json));
  }
  // Thinking off is the generation prompt's business. The line is the
  // template's own then, whatever level the request or the server names: at the
  // low level the model calls tools for questions that need none, and its plain
  // answers are longer, not better.
  const int strength = ReasoningStrength(
      options.enable_thinking ? options : ChatTemplateOptions{});
  if (!ContainsReasoningStrength(instructions)) {
    append_part("Reasoning strength: " + std::to_string(strength) + ".");
  }
  std::string recipients;
  AppendValidRecipients(recipients, tools);
  append_part(recipients);
  out.append("<|eot|>");

  for (std::size_t i = rest_start; i < messages.size(); ++i) {
    const ChatMessage& message = messages[i];
    if (out.size() > options.max_output_bytes) {
      if (error_msg != nullptr) {
        *error_msg = "Prompt exceeded max output bytes during rendering";
      }
      return std::nullopt;
    }
    const bool next_same_role =
        i + 1 < messages.size() && messages[i + 1].role == message.role;
    const std::string_view end_token = next_same_role ? "<|eom|>" : "<|eot|>";
    if (message.role == ChatRole::kSystem ||
        message.role == ChatRole::kDeveloper) {
      out.append("<|start|>");
      out.append(RoleText(message.role));
      out.append("<|message|>");
      AppendMessageText(out, content_spans, message.content, message.images,
                        image_offsets);
      out.append("<|eot|>");
      continue;
    }
    if (message.role == ChatRole::kUser) {
      out.append("<|start|>user<|message|>");
      AppendMessageText(out, content_spans, message.content, message.images,
                        image_offsets);
      out.append("<|eot|>");
      continue;
    }
    if (message.role == ChatRole::kTool) {
      const std::string name = ToolMessageName(messages, message);
      out.append("<|start|>tool ");
      out.append(EscHeader(name));
      out.append("<|message|><tool_output name=\"");
      out.append(EscAttr(name));
      out.append("\">\n");
      AppendMessageText(out, content_spans, message.content, message.images,
                        image_offsets);
      out.append("\n</tool_output><|eot|>");
      continue;
    }
    // Assistant. Reasoning renders with esc (not render_content); the body
    // is built first because the empty-body decision gates the turn shape.
    if (!tools.empty() && message.thought.empty() && !options.enable_thinking &&
        superroc::models::KeepsClosedThought()) {
      out.append(kGlimmerClosedThought);
    }
    if (!message.thought.empty()) {
      out.append("<|start|>assistant to=self<|message|>");
      AppendContent(out, content_spans, Esc(message.thought));
      out.append("<|eom|>");
    }
    std::string body;
    std::vector<ContentSpan> body_spans;
    std::vector<std::size_t> body_markers;
    AppendMessageText(body, &body_spans, message.content, message.images,
                      &body_markers);
    const auto emit_body = [&]() {
      const auto base = out.size();
      out.append(body);
      if (content_spans != nullptr) {
        for (const auto& span : body_spans) {
          content_spans->push_back({base + span.offset, span.size});
        }
      }
      if (image_offsets != nullptr) {
        for (const auto marker : body_markers) {
          image_offsets->push_back(base + marker);
        }
      }
    };
    if (!message.tool_calls.empty()) {
      if (!body.empty()) {
        out.append("<|start|>assistant to=commentary<|message|>");
        emit_body();
        out.append("<|eom|>");
      }
      for (std::size_t c = 0; c < message.tool_calls.size(); ++c) {
        const auto& call = message.tool_calls[c];
        out.append("<|start|>assistant to=");
        out.append(EscHeader(call.name));
        out.append("<|message|>");
        AppendAtemCall(out, call);
        out.append(c + 1 < message.tool_calls.size() ? "<|eom|>" : end_token);
      }
      continue;
    }
    if (!body.empty() || message.thought.empty()) {
      // No recipient field exists in ChatMessage, so the template's default
      // applies: to=user, end of turn.
      out.append("<|start|>assistant to=user<|message|>");
      emit_body();
      out.append("<|eot|>");
    }
  }
  if (options.add_generation_prompt) {
    out.append(
        GlimmerGenerationPrompt(options.enable_thinking, !tools.empty()));
  }
  return out;
}

std::optional<std::vector<TokenId>> Glimmer15RenderAndTokenize(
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
  std::vector<ContentSpan> spans;
  const auto rendered =
      Glimmer15Render(tokenizer, messages, tools, options, error_msg, &spans);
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
