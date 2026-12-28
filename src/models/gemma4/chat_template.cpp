#include "src/models/gemma4/chat_template.hpp"

#include <unicode/uchar.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/closed_thought_history.hpp"
#include "src/models/tool_call_index.hpp"

namespace superroc::models::gemma4::chat {
namespace {

struct Utf8Char {
  char32_t value{0};
  std::size_t length{1};
};

Utf8Char NextUtf8(std::string_view text, std::size_t offset) noexcept {
  const auto first = static_cast<std::uint8_t>(text[offset]);
  if (first < 0x80U) {
    return {.value = first, .length = 1};
  }
  std::size_t length = 0;
  char32_t value = 0;
  if ((first & 0xE0U) == 0xC0U) {
    length = 2;
    value = static_cast<char32_t>(first & 0x1FU);
  } else if ((first & 0xF0U) == 0xE0U) {
    length = 3;
    value = static_cast<char32_t>(first & 0x0FU);
  } else if ((first & 0xF8U) == 0xF0U) {
    length = 4;
    value = static_cast<char32_t>(first & 0x07U);
  } else {
    return {.value = first, .length = 1};
  }
  if (offset + length > text.size()) {
    return {.value = first, .length = 1};
  }
  for (std::size_t i = 1; i < length; ++i) {
    const auto byte = static_cast<std::uint8_t>(text[offset + i]);
    if ((byte & 0xC0U) != 0x80U) {
      return {.value = first, .length = 1};
    }
    value = (value << 6U) | static_cast<char32_t>(byte & 0x3FU);
  }
  return {.value = value, .length = length};
}

bool IsPythonSpace(char32_t value) noexcept {
  return value == ' ' || value == '\t' || value == '\n' || value == '\r' ||
         value == '\f' || value == '\v' ||
         (value < 0x80 && value >= 0x1C && value <= 0x1F) ||
         u_isUWhiteSpace(static_cast<UChar32>(value));
}

std::string JsonArgument(const Json& value, bool escape_keys);

/// The template's format_argument macro over every value shape it can meet.
std::string JsonArgument(const Json& value, bool escape_keys) {
  switch (value.type()) {
    case Json::Type::kNull:
      return "null";
    case Json::Type::kBool:
      return value.as_bool() ? "true" : "false";
    case Json::Type::kNumber:
      return value.dump();
    case Json::Type::kString:
      return "<|\"|>" + value.str() + "<|\"|>";
    case Json::Type::kArray: {
      std::string out = "[";
      const auto& items = value.items();
      for (std::size_t i = 0; i < items.size(); ++i) {
        if (i != 0) {
          out.push_back(',');
        }
        out += JsonArgument(items[i], escape_keys);
      }
      out.push_back(']');
      return out;
    }
    case Json::Type::kObject: {
      std::vector<const Json::Member*> members;
      members.reserve(value.members().size());
      for (const auto& member : value.members()) {
        members.push_back(&member);
      }
      std::sort(members.begin(), members.end(),
                [](const Json::Member* a, const Json::Member* b) {
                  return a->first < b->first;
                });
      std::string out = "{";
      for (std::size_t i = 0; i < members.size(); ++i) {
        if (i != 0) {
          out.push_back(',');
        }
        if (escape_keys) {
          out += "<|\"|>" + members[i]->first + "<|\"|>";
        } else {
          out += members[i]->first;
        }
        out.push_back(':');
        out += JsonArgument(members[i]->second, escape_keys);
      }
      out.push_back('}');
      return out;
    }
  }
  return {};
}

std::string FormatToolResponseBlock(const std::string& name,
                                    const Json& response) {
  std::string out = "<|tool_response>";
  out += "response:" + name;
  if (response.is_object()) {
    std::vector<const Json::Member*> members;
    members.reserve(response.members().size());
    for (const auto& member : response.members()) {
      members.push_back(&member);
    }
    std::sort(members.begin(), members.end(),
              [](const Json::Member* a, const Json::Member* b) {
                return a->first < b->first;
              });
    out.push_back('{');
    for (std::size_t i = 0; i < members.size(); ++i) {
      if (i != 0) {
        out.push_back(',');
      }
      out += members[i]->first;
      out.push_back(':');
      out += JsonArgument(members[i]->second, false);
    }
    out.push_back('}');
  } else {
    out += "{value:" + JsonArgument(response, false) + "}";
  }
  out += "<tool_response|>";
  return out;
}

/// The template's captured_content block: a string, or an array of parts.
bool RenderContent(const Json& content, bool model, std::string* out,
                   std::string* error_msg) {
  if (content.is_string()) {
    *out = model ? StripThinking(content.str()) : TrimSpace(content.str());
    return true;
  }
  if (content.is_array()) {
    out->clear();
    for (const Json& part : content.items()) {
      if (!part.is_object()) {
        continue;
      }
      const std::string type = part.member_str("type");
      if (type == "text") {
        const Json* text = part.find("text");
        const std::string text_value = text != nullptr ? text->str() : "";
        *out += model ? StripThinking(text_value) : TrimSpace(text_value);
      } else if (type == "image" || type == "image_url") {
        *out += "<|image|>";
      } else if (type == "audio" || type == "input_audio") {
        *out += "<|audio|>";
      } else if (type == "video") {
        *out += "<|video|>";
      }
    }
    return true;
  }
  if (error_msg != nullptr) {
    *error_msg = "message content must be a string or an array of parts";
  }
  return false;
}

std::string RenderToolCall(const ToolCall& call) {
  std::string out = "<|tool_call>call:" + call.name + "{";
  const Json& arguments = call.arguments;
  if (arguments.is_object()) {
    std::vector<const Json::Member*> members;
    members.reserve(arguments.members().size());
    for (const auto& member : arguments.members()) {
      members.push_back(&member);
    }
    std::sort(members.begin(), members.end(),
              [](const Json::Member* a, const Json::Member* b) {
                return a->first < b->first;
              });
    for (std::size_t i = 0; i < members.size(); ++i) {
      if (i != 0) {
        out.push_back(',');
      }
      out += members[i]->first;
      out.push_back(':');
      out += JsonArgument(members[i]->second, false);
    }
  } else if (arguments.is_string()) {
    // An already-serialized argument object: strip the outer braces so it
    // composes with the DSL braces rather than double-wrapping them.
    const std::string trimmed = TrimSpace(arguments.str());
    if (trimmed.size() >= 2 && trimmed.front() == '{' &&
        trimmed.back() == '}') {
      out.append(trimmed, 1, trimmed.size() - 2);
    } else {
      out += arguments.str();
    }
  }
  out += "}<tool_call|>";
  return out;
}

/// The tool a result belongs to: the call with its id in the latest message
/// before it that has one. A client may send a system message between the two.
class ToolNames {
public:
  explicit ToolNames(std::span<const Message* const> messages) {
    for (const Message* message : messages) {
      calls_before_.push_back(calls_.size());
      for (const ToolCall& call : message->tool_calls) {
        index_.Add(call.id);
        calls_.push_back({&call, calls_before_.back()});
      }
    }
  }

  /// Name for the result in message number `at`.
  std::string Of(std::size_t at, const Message& result) {
    if (!result.tool_call_id.empty()) {
      const std::string& id = result.tool_call_id;
      if (const auto latest = index_.LastBefore(id, calls_before_[at]))
        return calls_[*index_.First(id, calls_[*latest].message_begin)]
            .call->name;
    }
    return result.name.empty() ? "unknown" : result.name;
  }

private:
  struct Call {
    const ToolCall* call;
    std::size_t message_begin;  // The first call of its message.
  };
  models::ToolCallIndex index_;
  std::vector<Call> calls_;
  std::vector<std::size_t> calls_before_;
};

/// A member as the template's truthiness reads it: present, not null, not
/// false, not an empty string (the `|trim`ed description of a declaration is
/// skipped when it says nothing).
bool Truthy(const Json* value) {
  if (value == nullptr || value->is_null()) {
    return false;
  }
  if (value->is_string()) {
    return !value->str().empty();
  }
  return true;
}

/// A non-empty object or array (the Jinja truthiness of a container).
bool NonEmptyContainer(const Json* value) {
  return value != nullptr && value->is_object() && !value->members().empty();
}

/// The interpolated value inside `description:<|"|>...<|"|>`: strings go in
/// as written, anything else is dumped (the template would print its Python
/// form).
std::string Interpolated(const Json& value) {
  return value.is_string() ? value.str() : value.dump();
}

std::string Upper(const std::string& text) {
  std::string out = text;
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(::toupper(c));
  });
  return out;
}

/// The template's format_parameters macro: one `key:{...}` group per
/// property, keys in `|dictsort` order. Only description, the STRING enum,
/// the ARRAY items mapping, nullable and the OBJECT properties/required
/// survive inside a property, then `,type:<|"|>UPPER<|"|>}`. The macro's
/// `required` argument is never read by its body, so it is not carried here.
std::string FormatParameters(const Json& properties, bool filter_keys);

std::string FormatRequiredList(const Json& required) {
  std::string out = "required:[";
  const auto& items = required.items();
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) {
      out.push_back(',');
    }
    out += "<|\"|>" +
           (items[i].is_string() ? items[i].str() : items[i].dump()) + "<|\"|>";
  }
  out.push_back(']');
  return out;
}

/// One property of format_parameters's loop body.
std::string FormatProperty(const std::string& key, const Json& value,
                           bool filter_keys) {
  constexpr std::array<std::string_view, 5> kStandardKeys{
      "description", "type", "properties", "required", "nullable"};
  if (filter_keys && std::find(kStandardKeys.begin(), kStandardKeys.end(),
                               key) != kStandardKeys.end()) {
    return {};
  }
  std::string out = key + ":{";
  bool add_comma = false;
  const auto comma = [&out, &add_comma] {
    if (add_comma) {
      out.push_back(',');
    }
    add_comma = true;
  };
  const Json* description = value.find("description");
  if (Truthy(description)) {
    comma();
    out += "description:<|\"|>" + Interpolated(*description) + "<|\"|>";
  }
  std::string type;
  const Json* type_value = value.find("type");
  if (type_value != nullptr && type_value->is_string()) {
    type = Upper(type_value->str());
  } else if (type_value != nullptr && !type_value->is_null()) {
    // A non-string type (a union) has no Jinja-spelled form; keep it
    // readable rather than dropping the property.
    type = Upper(type_value->dump());
  }
  if (type == "STRING") {
    const Json* enum_value = value.find("enum");
    if (Truthy(enum_value)) {
      comma();
      out += "enum:" + JsonArgument(*enum_value, true);
    }
  } else if (type == "ARRAY") {
    const Json* items = value.find("items");
    if (NonEmptyContainer(items)) {
      comma();
      out += "items:{";
      bool found_first = false;
      std::vector<const Json::Member*> members;
      members.reserve(items->members().size());
      for (const auto& member : items->members()) {
        members.push_back(&member);
      }
      std::sort(members.begin(), members.end(),
                [](const Json::Member* a, const Json::Member* b) {
                  return a->first < b->first;
                });
      for (const Json::Member* member : members) {
        if (member->second.is_null()) {
          continue;
        }
        if (found_first) {
          out.push_back(',');
        }
        found_first = true;
        const std::string& item_key = member->first;
        const Json& item_value = member->second;
        if (item_key == "properties") {
          out += "properties:{";
          if (item_value.is_object()) {
            out += FormatParameters(item_value, /*filter_keys=*/false);
          }
          out.push_back('}');
        } else if (item_key == "required") {
          if (item_value.is_array()) {
            out += FormatRequiredList(item_value);
          }
        } else if (item_key == "type") {
          out += "type:";
          if (item_value.is_string()) {
            out += JsonArgument(Json(Upper(item_value.str())), true);
          } else if (item_value.is_array()) {
            Json upper_list = Json::array();
            for (const Json& item : item_value.items()) {
              upper_list.push_back(
                  Json(item.is_string() ? Upper(item.str()) : item.dump()));
            }
            out += JsonArgument(upper_list, true);
          } else {
            out += JsonArgument(item_value, true);
          }
        } else {
          out += item_key + ":" + JsonArgument(item_value, true);
        }
      }
      out.push_back('}');
    }
  }
  const Json* nullable = value.find("nullable");
  if (Truthy(nullable)) {
    comma();
    out += "nullable:true";
  }
  if (type == "OBJECT") {
    const Json* properties_value = value.find("properties");
    const bool properties_object =
        properties_value != nullptr && properties_value->is_object();
    if (properties_object) {
      comma();
      out += "properties:{" +
             FormatParameters(*properties_value,
                              /*filter_keys=*/false) +
             "}";
    } else if (value.is_object()) {
      // The template's elif: no properties member at all, so the property's
      // own members (standard keys stripped) are its sub-properties.
      comma();
      out +=
          "properties:{" + FormatParameters(value, /*filter_keys=*/true) + "}";
    }
    const Json* required = value.find("required");
    if (Truthy(required) && required->is_array() &&
        !required->items().empty()) {
      comma();
      out += FormatRequiredList(*required);
    }
  }
  if (add_comma) {
    out.push_back(',');
  }
  out += "type:<|\"|>" + type + "<|\"|>}";
  return out;
}

std::string FormatParameters(const Json& properties, bool filter_keys) {
  if (!properties.is_object()) {
    return {};
  }
  std::vector<const Json::Member*> members;
  members.reserve(properties.members().size());
  for (const auto& member : properties.members()) {
    members.push_back(&member);
  }
  std::sort(members.begin(), members.end(),
            [](const Json::Member* a, const Json::Member* b) {
              return a->first < b->first;
            });
  std::string out;
  bool found_first = false;
  for (const Json::Member* member : members) {
    const std::string part =
        FormatProperty(member->first, member->second, filter_keys);
    if (part.empty()) {
      continue;
    }
    if (found_first) {
      out.push_back(',');
    }
    found_first = true;
    out += part;
  }
  return out;
}

/// The template's format_function_declaration macro:
/// `declaration:NAME{description:<|"|>...<|"|>,parameters:{...}}` with the
/// parameters group's properties/required/type in that order.
std::string FormatFunctionDeclaration(const Json& tool) {
  const Json* function = tool.find("function");
  if (function == nullptr || !function->is_object()) {
    return {};
  }
  std::string out = "declaration:" + function->member_str("name");
  out += "{description:<|\"|>";
  const Json* description = function->find("description");
  if (description != nullptr) {
    out += Interpolated(*description);
  }
  out += "<|\"|>";
  const Json* parameters = function->find("parameters");
  if (NonEmptyContainer(parameters)) {
    out += ",parameters:{";
    const Json* properties = parameters->find("properties");
    if (NonEmptyContainer(properties)) {
      out += "properties:{" +
             FormatParameters(*properties,
                              /*filter_keys=*/false) +
             "},";
    }
    const Json* required = parameters->find("required");
    if (required != nullptr && required->is_array() &&
        !required->items().empty()) {
      out += FormatRequiredList(*required) + ",";
    }
    const Json* type = parameters->find("type");
    if (Truthy(type) && type->is_string()) {
      // The type group's closing brace is the parameters group's own close,
      // exactly as the macro writes it; without a type the macro leaves the
      // parameters brace open and its final brace closes it instead.
      out += "type:<|\"|>" + Upper(type->str()) + "<|\"|>}";
    }
  }
  const Json* response = function->find("response");
  if (response != nullptr) {
    out += ",response:{";
    const Json* description = response->find("description");
    if (Truthy(description)) {
      out += "description:<|\"|>" + Interpolated(*description) + "<|\"|>,";
    }
    const Json* type = response->find("type");
    if (type != nullptr && type->is_string() &&
        Upper(type->str()) == "OBJECT") {
      out += "type:<|\"|>OBJECT<|\"|>}";
    }
    out.push_back('}');
  }
  out.push_back('}');
  return out;
}

}  // namespace

std::string TrimSpace(std::string_view text) {
  std::size_t begin = 0;
  while (begin < text.size()) {
    const Utf8Char cp = NextUtf8(text, begin);
    if (!IsPythonSpace(cp.value)) {
      break;
    }
    begin += cp.length;
  }
  std::size_t end = text.size();
  while (end > begin) {
    std::size_t start = end - 1;
    while (start > begin &&
           (static_cast<std::uint8_t>(text[start]) & 0xC0U) == 0x80U) {
      --start;
    }
    const Utf8Char cp = NextUtf8(text.substr(0, end), start);
    if (!IsPythonSpace(cp.value)) {
      break;
    }
    end = start;
  }
  return std::string(text.substr(begin, end - begin));
}

std::string StripThinking(std::string_view text) {
  constexpr std::string_view kOpen = "<|channel>";
  constexpr std::string_view kClose = "<channel|>";
  std::string result;
  std::size_t offset = 0;
  while (offset <= text.size()) {
    const std::size_t close = text.find(kClose, offset);
    const std::size_t end =
        close == std::string_view::npos ? text.size() : close;
    const std::string_view part = text.substr(offset, end - offset);
    const std::size_t open = part.find(kOpen);
    if (open == std::string_view::npos) {
      result += part;
    } else {
      result += part.substr(0, open);
    }
    if (close == std::string_view::npos) {
      break;
    }
    offset = close + kClose.size();
  }
  return TrimSpace(result);
}

std::optional<std::string> RenderChat(const std::vector<Message>& messages,
                                      const RenderOptions& options,
                                      std::string* error_msg) {
  std::string out;
  const bool enable_thinking = options.enable_thinking;
  const bool preserve_thinking = options.preserve_thinking;
  // The template's ns.prev_message_type, live from the preamble on (the
  // tools block marks it, and the generation prompt reads it when no message
  // follows).
  const char* prev_message_type = nullptr;

  std::vector<const Message*> loop_messages;
  loop_messages.reserve(messages.size());
  for (const Message& message : messages) {
    loop_messages.push_back(&message);
  }

  const bool first_is_system =
      !messages.empty() && (messages.front().role == "system" ||
                            messages.front().role == "developer");

  // ----- setup: the system/tool definitions block -----
  // The template opens it for thinking, for declared tools, or for a leading
  // system/developer message; tools alone open it with no content of their
  // own.
  if (enable_thinking || first_is_system || !options.tools.empty()) {
    out += "<|turn>system\n";
    if (enable_thinking) {
      out += "<|think|>\n";
    }
    if (first_is_system) {
      const Json& content = messages.front().content;
      if (content.is_string()) {
        out += TrimSpace(content.str());
      } else if (content.is_array()) {
        for (const Json& item : content.items()) {
          if (!item.is_object()) {
            continue;
          }
          const Json* text = item.find("text");
          out += TrimSpace(text != nullptr ? text->str() : std::string()) + " ";
        }
      }
      loop_messages.erase(loop_messages.begin());
    }
    if (!options.tools.empty()) {
      for (const Json& tool : options.tools) {
        out += "<|tool>";
        out += TrimSpace(FormatFunctionDeclaration(tool));
        out += "<tool|>";
      }
      prev_message_type = "tool";
    }
    out += "<turn|>\n";
  }

  // ----- pre-scan for the last user turn (reasoning guard) -----
  long long last_user_idx = -1;
  for (std::size_t i = 0; i < loop_messages.size(); ++i) {
    if (loop_messages[i]->role == "user") {
      last_user_idx = static_cast<long long>(i);
    }
  }

  std::string prev_non_tool_role;

  // ----- message loop -----
  // Results up to here were rendered with the assistant turn that asked for
  // them.
  std::size_t results_done = 0;
  const auto append_result = [&](const std::string& name,
                                 const Message& result) {
    if (!result.content.is_array()) {
      out += FormatToolResponseBlock(name, result.content);
      return;
    }
    std::string text;
    for (const Json& part : result.content.items()) {
      if (part.is_object() && part.member_str("type") == "text") {
        const Json* value = part.find("text");
        text += value != nullptr ? value->str() : std::string();
      }
    }
    out += FormatToolResponseBlock(name, Json(text));
    for (const Json& part : result.content.items()) {
      if (!part.is_object()) {
        continue;
      }
      const std::string type = part.member_str("type");
      if (type == "image" || type == "image_url") {
        out += "<|image|>";
      } else if (type == "audio" || type == "input_audio") {
        out += "<|audio|>";
      } else if (type == "video") {
        out += "<|video|>";
      }
    }
  };
  ToolNames tool_names(loop_messages);
  for (std::size_t index = 0; index < loop_messages.size(); ++index) {
    const Message& message = *loop_messages[index];
    if (message.role == "tool") {
      if (index < results_done) {
        continue;
      }
      // A result without its call: a client cut the history between the two.
      // The template leaves it out; the model gets it here as a model turn
      // that holds the result, the way results follow a call.
      if (out.empty() || out.ends_with("<turn|>\n")) {
        out += "<|turn>model\n";
      }
      append_result(tool_names.Of(index, message), message);
      prev_message_type = "tool_response";
      prev_non_tool_role = "assistant";
      const bool last = index + 1 == loop_messages.size();
      if (!last && loop_messages[index + 1]->role != "tool" &&
          loop_messages[index + 1]->role != "assistant") {
        out += "<turn|>\n";
      }
      continue;
    }
    prev_message_type = nullptr;
    const std::string role =
        message.role == "assistant" ? "model" : message.role;
    const bool continue_same_model_turn =
        role == "model" && prev_non_tool_role == "assistant";
    if (!continue_same_model_turn) {
      out += "<|turn>" + role + "\n";
    }

    // Reasoning channel.
    const bool thinking_gate =
        static_cast<long long>(index) > last_user_idx ||
        (preserve_thinking && !message.tool_calls.empty());
    if (!message.reasoning.empty() && thinking_gate) {
      out += "<|channel>thought\n" + message.reasoning + "\n<channel|>";
    } else if (role == "model" && message.reasoning.empty() &&
               (options.continue_final_message &&
                        index + 1 == loop_messages.size()
                    ? enable_thinking || !continue_same_model_turn
                    : !continue_same_model_turn && !enable_thinking &&
                          ::superroc::models::KeepsClosedThought())) {
      // A message that the model goes on with has no thought to come: with
      // thinking on, a turn that opens without one makes it repeat itself.
      out += "<|channel>thought\n<channel|>";
    }

    // Assistant tool calls.
    if (!message.tool_calls.empty()) {
      for (const ToolCall& call : message.tool_calls) {
        out += RenderToolCall(call);
      }
      prev_message_type = "tool_call";
    }

    // Tool responses: embedded on the assistant turn or found by forwarding
    // over the consecutive role:"tool" messages that follow it.
    bool tool_response_out = false;
    if (!message.tool_responses.empty()) {
      for (const ToolResponse& response : message.tool_responses) {
        out += FormatToolResponseBlock(
            response.name.empty() ? "unknown" : response.name,
            response.response);
        tool_response_out = true;
        prev_message_type = "tool_response";
      }
    } else if (!message.tool_calls.empty()) {
      for (std::size_t k = index + 1; k < loop_messages.size(); ++k) {
        const Message& follow = *loop_messages[k];
        if (follow.role != "tool") {
          break;
        }
        append_result(tool_names.Of(k, follow), follow);
        results_done = k + 1;
        tool_response_out = true;
        prev_message_type = "tool_response";
      }
    }

    std::string captured;
    if (!RenderContent(message.content, role == "model", &captured,
                       error_msg)) {
      return std::nullopt;
    }
    out += captured;
    const bool has_content = !TrimSpace(captured).empty();

    // Role of the next non-tool message decides whether a model turn runs on.
    bool next_found = false;
    std::string next_role;
    for (std::size_t j = index + 1; j < loop_messages.size(); ++j) {
      if (loop_messages[j]->role != "tool") {
        next_role = loop_messages[j]->role;
        next_found = true;
        break;
      }
    }
    const bool continues_into_next =
        role == "model" && next_role == "assistant" &&
        (message.tool_calls.empty() || tool_response_out);

    // A call whose result comes next leaves its turn open for it. One that
    // another speaker's message follows has ended.
    if (prev_message_type != nullptr &&
        std::string_view(prev_message_type) == "tool_call" &&
        !tool_response_out && (!next_found || next_role == "assistant")) {
      out += "<|tool_response>";
    } else if (continues_into_next) {
      // The next assistant message continues this model turn.
    } else if (!(tool_response_out && !has_content && !next_found)) {
      out += "<turn|>\n";
    }

    prev_non_tool_role = message.role;
  }

  // ----- generation prompt -----
  if (options.continue_final_message) {
    constexpr std::string_view kTurnEnd = "<turn|>\n";
    if (out.ends_with(kTurnEnd))
      out.resize(out.size() - kTurnEnd.size());
  } else if (options.add_generation_prompt) {
    const std::string_view previous = prev_message_type != nullptr
                                          ? std::string_view(prev_message_type)
                                          : std::string_view();
    if (previous != "tool_response" && previous != "tool_call") {
      out += "<|turn>model\n";
      if (!enable_thinking) {
        out += "<|channel>thought\n<channel|>";
      }
    } else if (previous == "tool_response" && enable_thinking) {
      out += "<|channel>thought\n";
    }
  }
  return out;
}

}  // namespace superroc::models::gemma4::chat
