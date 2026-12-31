#include "src/models/nemochonk/chat.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "src/models/tool_call_index.hpp"

namespace superroc::tokenization {
namespace {

// The template's `tojson` is the one of transformers: json.dumps with
// ensure_ascii=False and the default ", " / ": " separators. Members keep their
// order and text stays as it is. Jinja's own filter sorts the keys and writes
// <, >, & and ' as escapes: the model would then read its past calls, code
// above all, in other words than it wrote them.
struct JsonValue {
  enum class Kind : std::uint8_t {
    kNull,
    kBool,
    kNumber,
    kString,
    kArray,
    kObject,
  };

  Kind kind{Kind::kNull};
  bool boolean{false};
  std::string scalar;  ///< string contents, or the number as written
  std::vector<JsonValue> items;
  std::vector<std::pair<std::string, JsonValue>> members;

  static JsonValue Null() { return {}; }
  static JsonValue Bool(bool value) {
    JsonValue out;
    out.kind = Kind::kBool;
    out.boolean = value;
    return out;
  }
  static JsonValue String(std::string text) {
    JsonValue out;
    out.kind = Kind::kString;
    out.scalar = std::move(text);
    return out;
  }
  static JsonValue Object() {
    JsonValue out;
    out.kind = Kind::kObject;
    return out;
  }
};

bool JsonTruthy(const JsonValue& value) {
  switch (value.kind) {
    case JsonValue::Kind::kNull:
      return false;
    case JsonValue::Kind::kBool:
      return value.boolean;
    case JsonValue::Kind::kNumber:
      return value.scalar != "0" && value.scalar != "0.0" &&
             value.scalar != "-0" && value.scalar != "-0.0";
    case JsonValue::Kind::kString:
      return !value.scalar.empty();
    case JsonValue::Kind::kArray:
      return !value.items.empty();
    case JsonValue::Kind::kObject:
      return !value.members.empty();
  }
  return false;
}

void AppendUtf8(std::string* out, std::uint32_t code_point) {
  if (code_point <= 0x7FU) {
    out->push_back(static_cast<char>(code_point));
  } else if (code_point <= 0x7FFU) {
    out->push_back(static_cast<char>(0xC0U | (code_point >> 6)));
    out->push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  } else if (code_point <= 0xFFFFU) {
    out->push_back(static_cast<char>(0xE0U | (code_point >> 12)));
    out->push_back(static_cast<char>(0x80U | ((code_point >> 6) & 0x3FU)));
    out->push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  } else {
    out->push_back(static_cast<char>(0xF0U | (code_point >> 18)));
    out->push_back(static_cast<char>(0x80U | ((code_point >> 12) & 0x3FU)));
    out->push_back(static_cast<char>(0x80U | ((code_point >> 6) & 0x3FU)));
    out->push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  }
}

// Decodes one UTF-8 sequence. Returns false on malformed input.
bool DecodeUtf8(std::string_view text, std::size_t* index,
                std::uint32_t* code_point) {
  const auto byte = [&](std::size_t at) {
    return static_cast<unsigned char>(text[at]);
  };
  const unsigned char lead = byte(*index);
  std::size_t length = 0;
  std::uint32_t value = 0;
  if (lead < 0x80U) {
    *code_point = lead;
    ++*index;
    return true;
  }
  if ((lead & 0xE0U) == 0xC0U) {
    length = 2;
    value = lead & 0x1FU;
  } else if ((lead & 0xF0U) == 0xE0U) {
    length = 3;
    value = lead & 0x0FU;
  } else if ((lead & 0xF8U) == 0xF0U) {
    length = 4;
    value = lead & 0x07U;
  } else {
    return false;
  }
  if (*index + length > text.size()) {
    return false;
  }
  for (std::size_t k = 1; k < length; ++k) {
    const unsigned char next = byte(*index + k);
    if ((next & 0xC0U) != 0x80U) {
      return false;
    }
    value = (value << 6) | (next & 0x3FU);
  }
  *code_point = value;
  *index += length;
  return true;
}

class JsonParser {
public:
  JsonParser(std::string_view text, std::string* error)
      : text_(text), error_(error) {}

  std::optional<JsonValue> Parse() {
    JsonValue value;
    SkipSpace();
    if (!ParseValue(&value, 0)) {
      return std::nullopt;
    }
    SkipSpace();
    if (position_ != text_.size()) {
      Fail("trailing characters after the JSON value");
      return std::nullopt;
    }
    return value;
  }

private:
  static constexpr int kMaxDepth = 64;

  void Fail(std::string_view message) {
    if (error_ != nullptr && error_->empty()) {
      *error_ = std::string(message) + " at byte " + std::to_string(position_);
    }
  }

  void SkipSpace() {
    while (position_ < text_.size()) {
      const char c = text_[position_];
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
        break;
      }
      ++position_;
    }
  }

  bool Consume(char expected) {
    if (position_ < text_.size() && text_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  bool ParseHex4(std::uint32_t* value) {
    if (position_ + 4 > text_.size()) {
      Fail("truncated \\u escape");
      return false;
    }
    std::uint32_t out = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = text_[position_ + static_cast<std::size_t>(k)];
      std::uint32_t digit = 0;
      if (c >= '0' && c <= '9') {
        digit = static_cast<std::uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        digit = static_cast<std::uint32_t>(c - 'a') + 10U;
      } else if (c >= 'A' && c <= 'F') {
        digit = static_cast<std::uint32_t>(c - 'A') + 10U;
      } else {
        Fail("bad hex digit in a \\u escape");
        return false;
      }
      out = (out << 4) | digit;
    }
    position_ += 4;
    *value = out;
    return true;
  }

  bool ParseString(std::string* out) {
    if (!Consume('"')) {
      Fail("expected a string");
      return false;
    }
    while (position_ < text_.size()) {
      const unsigned char c = static_cast<unsigned char>(text_[position_]);
      if (c == '"') {
        ++position_;
        return true;
      }
      if (c < 0x20U) {
        Fail("raw control character in a string");
        return false;
      }
      if (c != '\\') {
        std::size_t at = position_;
        std::uint32_t code_point = 0;
        if (!DecodeUtf8(text_, &at, &code_point)) {
          Fail("malformed UTF-8 in a string");
          return false;
        }
        out->append(text_.substr(position_, at - position_));
        position_ = at;
        continue;
      }
      ++position_;
      if (position_ >= text_.size()) {
        Fail("truncated escape");
        return false;
      }
      const char escape = text_[position_++];
      switch (escape) {
        case '"':
          out->push_back('"');
          break;
        case '\\':
          out->push_back('\\');
          break;
        case '/':
          out->push_back('/');
          break;
        case 'b':
          out->push_back('\b');
          break;
        case 'f':
          out->push_back('\f');
          break;
        case 'n':
          out->push_back('\n');
          break;
        case 'r':
          out->push_back('\r');
          break;
        case 't':
          out->push_back('\t');
          break;
        case 'u': {
          std::uint32_t unit = 0;
          if (!ParseHex4(&unit)) {
            return false;
          }
          std::uint32_t code_point = unit;
          if (unit >= 0xD800U && unit <= 0xDBFFU) {
            std::uint32_t low = 0;
            if (position_ + 6 <= text_.size() && text_[position_] == '\\' &&
                text_[position_ + 1] == 'u' && ParseHex4(&low) &&
                low >= 0xDC00U && low <= 0xDFFFU) {
              code_point =
                  0x10000U + ((unit - 0xD800U) << 10) + (low - 0xDC00U);
            } else {
              Fail("unpaired high surrogate");
              return false;
            }
          } else if (unit >= 0xDC00U && unit <= 0xDFFFU) {
            Fail("unpaired low surrogate");
            return false;
          }
          AppendUtf8(out, code_point);
          break;
        }
        default:
          Fail("unknown escape");
          return false;
      }
    }
    Fail("unterminated string");
    return false;
  }

  bool ParseNumber(std::string* out) {
    const std::size_t begin = position_;
    Consume('-');
    if (position_ >= text_.size()) {
      Fail("truncated number");
      return false;
    }
    if (text_[position_] == '0') {
      ++position_;
    } else if (text_[position_] >= '1' && text_[position_] <= '9') {
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
    } else {
      Fail("bad number");
      return false;
    }
    if (position_ < text_.size() && text_[position_] == '.') {
      ++position_;
      if (position_ >= text_.size() || text_[position_] < '0' ||
          text_[position_] > '9') {
        Fail("bad fraction");
        return false;
      }
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
    }
    if (position_ < text_.size() &&
        (text_[position_] == 'e' || text_[position_] == 'E')) {
      ++position_;
      if (position_ < text_.size() &&
          (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      if (position_ >= text_.size() || text_[position_] < '0' ||
          text_[position_] > '9') {
        Fail("bad exponent");
        return false;
      }
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
    }
    *out = std::string(text_.substr(begin, position_ - begin));
    return true;
  }

  bool ParseLiteral(std::string_view literal, JsonValue* out) {
    if (text_.substr(position_, literal.size()) != literal) {
      Fail("bad literal");
      return false;
    }
    position_ += literal.size();
    out->kind =
        literal == "null" ? JsonValue::Kind::kNull : JsonValue::Kind::kBool;
    out->boolean = literal == "true";
    return true;
  }

  bool ParseValue(JsonValue* out, int depth) {
    if (depth > kMaxDepth) {
      Fail("JSON nesting too deep");
      return false;
    }
    SkipSpace();
    if (position_ >= text_.size()) {
      Fail("expected a JSON value");
      return false;
    }
    const char c = text_[position_];
    if (c == '"') {
      out->kind = JsonValue::Kind::kString;
      return ParseString(&out->scalar);
    }
    if (c == '{') {
      ++position_;
      out->kind = JsonValue::Kind::kObject;
      SkipSpace();
      if (Consume('}')) {
        return true;
      }
      while (true) {
        std::string key;
        SkipSpace();
        if (!ParseString(&key)) {
          return false;
        }
        SkipSpace();
        if (!Consume(':')) {
          Fail("expected ':'");
          return false;
        }
        JsonValue member;
        if (!ParseValue(&member, depth + 1)) {
          return false;
        }
        bool replaced = false;
        for (auto& existing : out->members) {
          if (existing.first == key) {
            existing.second = std::move(member);
            replaced = true;
            break;
          }
        }
        if (!replaced) {
          out->members.emplace_back(std::move(key), std::move(member));
        }
        SkipSpace();
        if (Consume('}')) {
          return true;
        }
        if (!Consume(',')) {
          Fail("expected ',' or '}'");
          return false;
        }
      }
    }
    if (c == '[') {
      ++position_;
      out->kind = JsonValue::Kind::kArray;
      SkipSpace();
      if (Consume(']')) {
        return true;
      }
      while (true) {
        JsonValue item;
        if (!ParseValue(&item, depth + 1)) {
          return false;
        }
        out->items.push_back(std::move(item));
        SkipSpace();
        if (Consume(']')) {
          return true;
        }
        if (!Consume(',')) {
          Fail("expected ',' or ']'");
          return false;
        }
      }
    }
    if (c == 't') {
      return ParseLiteral("true", out);
    }
    if (c == 'f') {
      return ParseLiteral("false", out);
    }
    if (c == 'n') {
      return ParseLiteral("null", out);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      out->kind = JsonValue::Kind::kNumber;
      return ParseNumber(&out->scalar);
    }
    Fail("unexpected character");
    return false;
  }

  std::string_view text_;
  std::string* error_;
  std::size_t position_{0};
};

std::string CanonicalNumber(std::string_view literal) {
  if (literal.find_first_of(".eE") == std::string_view::npos) {
    // json.dumps of an int is the literal; "-0" parses to 0.
    if (literal == "-0") {
      return "0";
    }
    return std::string(literal);
  }
  double value = 0.0;
  const auto result =
      std::from_chars(literal.data(), literal.data() + literal.size(), value);
  if (result.ec != std::errc() ||
      result.ptr != literal.data() + literal.size()) {
    return std::string(literal);
  }
  char buffer[64];
  const auto written = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (written.ec != std::errc()) {
    return std::string(literal);
  }
  std::string out(buffer, written.ptr);
  if (out.find_first_of(".eE") == std::string::npos) {
    out.append(".0");
  }
  return out;
}

void AppendJsonString(std::string* out, std::string_view text) {
  out->push_back('"');
  for (const char c : text) {
    switch (c) {
      case '"':
        out->append("\\\"");
        break;
      case '\\':
        out->append("\\\\");
        break;
      case '\b':
        out->append("\\b");
        break;
      case '\f':
        out->append("\\f");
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
        if (static_cast<unsigned char>(c) < 0x20U) {
          static constexpr char kHex[] = "0123456789abcdef";
          out->append("\\u00");
          out->push_back(kHex[(static_cast<unsigned char>(c) >> 4) & 0xFU]);
          out->push_back(kHex[static_cast<unsigned char>(c) & 0xFU]);
        } else {
          out->push_back(c);
        }
    }
  }
  out->push_back('"');
}

void AppendJson(const JsonValue& value, std::string* out);

void AppendJsonObject(const JsonValue& value, std::string* out) {
  out->push_back('{');
  bool first = true;
  for (const auto& member : value.members) {
    if (!first) {
      out->append(", ");
    }
    first = false;
    AppendJsonString(out, member.first);
    out->append(": ");
    AppendJson(member.second, out);
  }
  out->push_back('}');
}

void AppendJson(const JsonValue& value, std::string* out) {
  switch (value.kind) {
    case JsonValue::Kind::kNull:
      out->append("null");
      break;
    case JsonValue::Kind::kBool:
      out->append(value.boolean ? "true" : "false");
      break;
    case JsonValue::Kind::kNumber:
      out->append(CanonicalNumber(value.scalar));
      break;
    case JsonValue::Kind::kString:
      AppendJsonString(out, value.scalar);
      break;
    case JsonValue::Kind::kArray: {
      out->push_back('[');
      bool first = true;
      for (const JsonValue& item : value.items) {
        if (!first) {
          out->append(", ");
        }
        first = false;
        AppendJson(item, out);
      }
      out->push_back(']');
      break;
    }
    case JsonValue::Kind::kObject:
      AppendJsonObject(value, out);
      break;
  }
}

std::string ToTemplateJson(const JsonValue& value) {
  std::string out;
  AppendJson(value, &out);
  return out;
}

bool ParseJsonText(std::string_view text, JsonValue* out,
                   std::string* error_msg) {
  std::string error;
  JsonParser parser(text, &error);
  const auto value = parser.Parse();
  if (!value.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "invalid JSON: " + error;
    }
    return false;
  }
  *out = *value;
  return true;
}

// Rendered output is kept as alternating text and control segments, so the
// control strings become their ids and everything else is tokenized as text.
struct Segment {
  bool control{false};
  std::string text;
  /// The image behind an [IMG] control; null for every other segment.
  const ChatMessage::ImagePart* image{nullptr};
};

void AppendTextSegment(std::vector<Segment>* segments, std::string_view text) {
  if (text.empty()) {
    return;
  }
  if (!segments->empty() && !segments->back().control) {
    segments->back().text.append(text);
  } else {
    segments->push_back({false, std::string(text)});
  }
}

bool AppendControlSegment(std::vector<Segment>* segments, std::string_view text,
                          std::string* error_msg) {
  const auto id = NemoChonkControlTokenId(text);
  if (!id.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = "unknown control string " + std::string(text);
    }
    return false;
  }
  segments->push_back({true, std::string(text)});
  return true;
}

void AppendJsonSegment(std::vector<Segment>* segments, const JsonValue& value) {
  AppendTextSegment(segments, ToTemplateJson(value));
}

// The template's content() macro. `text_state` is the namespace field
// `state.text`; content() starts with a "\n\n" separator when it is set.
bool AppendContent(std::vector<Segment>* segments, const ChatMessage& message,
                   std::string_view role, bool* text_state,
                   std::string* error_msg) {
  if (message.images.empty()) {
    if (!message.content.empty()) {
      if (*text_state) {
        AppendTextSegment(segments, "\n\n");
      }
      AppendTextSegment(segments, message.content);
      *text_state = true;
    }
    return true;
  }
  // A content list: text parts around image parts. The template renders [IMG]
  // for the image, and its image branch exists for user and tool only.
  if (role != "user" && role != "tool") {
    if (error_msg != nullptr) {
      *error_msg =
          "image content is not rendered for role " + std::string(role);
    }
    return false;
  }
  std::vector<const ChatMessage::ImagePart*> images;
  images.reserve(message.images.size());
  for (const auto& image : message.images) {
    images.push_back(&image);
  }
  std::stable_sort(images.begin(), images.end(),
                   [](const auto* left, const auto* right) {
                     return left->offset < right->offset;
                   });
  bool separator = *text_state;
  std::size_t position = 0;
  for (const ChatMessage::ImagePart* image : images) {
    const std::size_t offset = std::min(image->offset, message.content.size());
    if (offset > position) {
      if (separator) {
        AppendTextSegment(segments, "\n\n");
      }
      AppendTextSegment(segments, std::string_view(message.content)
                                      .substr(position, offset - position));
      separator = false;
      *text_state = true;
    }
    if (!AppendControlSegment(segments, "[IMG]", error_msg)) {
      return false;
    }
    segments->back().image = image;
    separator = false;
    *text_state = false;
    position = offset;
  }
  if (position < message.content.size()) {
    if (separator) {
      AppendTextSegment(segments, "\n\n");
    }
    AppendTextSegment(segments,
                      std::string_view(message.content).substr(position));
    *text_state = true;
  }
  return true;
}

// The template writes `args if args is string else args | tojson`; a chat
// message's arguments are name/value pairs, which is the object case.
bool BuildToolCallArguments(const ChatMessage::ToolCall& call, JsonValue* out,
                            std::string* error_msg) {
  JsonValue arguments = JsonValue::Object();
  for (const auto& argument : call.arguments) {
    JsonValue value;
    if (argument.is_string) {
      value = JsonValue::String(argument.value);
    } else if (!ParseJsonText(argument.value, &value, error_msg)) {
      return false;
    }
    bool replaced = false;
    for (auto& member : arguments.members) {
      if (member.first == argument.name) {
        member.second = std::move(value);
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      arguments.members.emplace_back(argument.name, std::move(value));
    }
  }
  *out = std::move(arguments);
  return true;
}

bool BuildToolDefinition(const ChatTool& tool, JsonValue* out,
                         std::string* error_msg) {
  JsonValue parameters = JsonValue::Object();
  if (!tool.parameters_json.empty()) {
    JsonValue parsed;
    if (!ParseJsonText(tool.parameters_json, &parsed, error_msg)) {
      return false;
    }
    // The template writes `fn.parameters or {}`: an empty or null parameters
    // value is the empty object.
    if (JsonTruthy(parsed)) {
      parameters = std::move(parsed);
    }
  }
  JsonValue function = JsonValue::Object();
  function.members.emplace_back("name", JsonValue::String(tool.name));
  function.members.emplace_back("description",
                                JsonValue::String(tool.description));
  function.members.emplace_back("parameters", std::move(parameters));
  JsonValue spec = JsonValue::Object();
  spec.members.emplace_back("type", JsonValue::String("function"));
  spec.members.emplace_back("function", std::move(function));
  *out = std::move(spec);
  return true;
}

std::string_view RoleKey(ChatRole role) noexcept {
  return ToString(role);
}

bool IsSystemRole(ChatRole role) noexcept {
  return role == ChatRole::kSystem || role == ChatRole::kDeveloper;
}

// The pinned template in template order. The assistant tail is written with
// eos (ChatMessage carries no prefix flag, so the template's default holds).
bool BuildSegments(std::span<const ChatMessage> messages,
                   std::span<const ChatTool> tools,
                   const NemoChonkChatOptions& options,
                   std::vector<Segment>* segments, std::string* error_msg) {
  if (!AppendControlSegment(segments, "<s>", error_msg)) {
    return false;
  }

  std::optional<JsonValue> schema;
  if (options.json_schema.has_value()) {
    JsonValue parsed;
    if (!ParseJsonText(*options.json_schema, &parsed, error_msg)) {
      return false;
    }
    // `json_schema is defined and json_schema is not none`: a JSON null is
    // Python None and takes the absent branch.
    if (parsed.kind != JsonValue::Kind::kNull) {
      schema = std::move(parsed);
    }
  }

  bool first_user = true;
  bool text_state = false;
  std::vector<const ChatMessage::ToolCall*> calls;
  std::vector<const ChatMessage*> results;
  const std::size_t count = messages.size();
  // Without --preserve-thinking only the turn in progress keeps its thoughts.
  std::size_t thoughts_from = 0;
  if (!options.chat.preserve_thinking) {
    for (std::size_t index = 0; index < count; ++index) {
      if (messages[index].role == ChatRole::kUser) {
        thoughts_from = index;
      }
    }
  }
  for (std::size_t index = 0; index < count; ++index) {
    const ChatMessage& message = messages[index];
    const std::string_view role = RoleKey(message.role);
    const bool first = index == 0 || RoleKey(messages[index - 1].role) != role;
    const bool last =
        index + 1 == count || RoleKey(messages[index + 1].role) != role;
    if (first || IsSystemRole(message.role)) {
      text_state = false;
    }
    if (IsSystemRole(message.role)) {
      if (!AppendControlSegment(segments, "[SYSTEM_PROMPT]", error_msg) ||
          !AppendContent(segments, message, role, &text_state, error_msg)) {
        return false;
      }
      // The JSON instruction belongs inside its system message, as text.
      if (!message.framing_suffix.empty())
        AppendTextSegment(segments, message.framing_suffix);
      if (!AppendControlSegment(segments, "[/SYSTEM_PROMPT]", error_msg)) {
        return false;
      }
      continue;
    }
    if (message.role == ChatRole::kUser) {
      if (first_user) {
        first_user = false;
        if (!tools.empty()) {
          if (!AppendControlSegment(segments, "[AVAILABLE_TOOLS]", error_msg)) {
            return false;
          }
          AppendTextSegment(segments, "[");
          bool first_tool = true;
          for (const ChatTool& tool : tools) {
            if (!first_tool) {
              AppendTextSegment(segments, ", ");
            }
            first_tool = false;
            JsonValue spec;
            if (!BuildToolDefinition(tool, &spec, error_msg)) {
              return false;
            }
            AppendJsonSegment(segments, spec);
          }
          AppendTextSegment(segments, "]");
          if (!AppendControlSegment(segments, "[/AVAILABLE_TOOLS]",
                                    error_msg)) {
            return false;
          }
        }
        // The template writes [MODEL_SETTINGS] inside its first-user guard,
        // so later user turns carry only [INST]..[/INST].
        if (!AppendControlSegment(segments, "[MODEL_SETTINGS]", error_msg)) {
          return false;
        }
        JsonValue settings = JsonValue::Object();
        if (schema.has_value()) {
          settings.members.emplace_back("json_schema", *schema);
        }
        settings.members.emplace_back(
            "reasoning_effort",
            JsonValue::String(
                std::string(MakerProfileOf(MakerModel::kNemoChonk)
                                .Written(options.chat.reasoning_strength))));
        AppendJsonSegment(segments, settings);
        if (!AppendControlSegment(segments, "[/MODEL_SETTINGS]", error_msg)) {
          return false;
        }
      }
      if (first && !AppendControlSegment(segments, "[INST]", error_msg)) {
        return false;
      }
      if (!AppendContent(segments, message, role, &text_state, error_msg)) {
        return false;
      }
      if (last && !AppendControlSegment(segments, "[/INST]", error_msg)) {
        return false;
      }
      continue;
    }
    if (message.role == ChatRole::kAssistant) {
      const std::string_view thought =
          index < thoughts_from ? std::string_view{} : message.thought;
      if (!thought.empty() || options.empty_thought_block) {
        if (!AppendControlSegment(segments, "[THINK]", error_msg)) {
          return false;
        }
        AppendTextSegment(segments, thought);
        if (!AppendControlSegment(segments, "[/THINK]", error_msg)) {
          return false;
        }
        text_state = false;
      }
      if (!AppendContent(segments, message, role, &text_state, error_msg)) {
        return false;
      }
      if (first) {
        calls.clear();
      }
      for (const auto& call : message.tool_calls) {
        calls.push_back(&call);
      }
      if (last) {
        for (const auto* call : calls) {
          if (!AppendControlSegment(segments, "[TOOL_CALLS]", error_msg)) {
            return false;
          }
          AppendTextSegment(segments, call->name);
          if (!AppendControlSegment(segments, "[ARGS]", error_msg)) {
            return false;
          }
          JsonValue arguments;
          if (!BuildToolCallArguments(*call, &arguments, error_msg)) {
            return false;
          }
          AppendJsonSegment(segments, arguments);
        }
        if (!AppendControlSegment(segments, "</s>", error_msg)) {
          return false;
        }
      }
      continue;
    }
    if (message.role == ChatRole::kTool) {
      results.push_back(&message);
      if (last) {
        // Each result once: at the first call with its id, the ones without a
        // call behind them.
        models::ToolCallIndex known;
        for (const auto* call : calls)
          known.Add(call->id);
        std::vector<std::pair<std::size_t, const ChatMessage*>> ordered;
        ordered.reserve(results.size());
        for (const ChatMessage* result : results) {
          const auto call = result->tool_call_id.empty()
                                ? std::nullopt
                                : known.First(result->tool_call_id);
          ordered.emplace_back(call.value_or(calls.size()), result);
        }
        std::ranges::stable_sort(
            ordered, {}, &std::pair<std::size_t, const ChatMessage*>::first);
        for (const auto& [call, result] : ordered) {
          bool result_state = false;
          if (!AppendControlSegment(segments, "[TOOL_RESULTS]", error_msg) ||
              !AppendContent(segments, *result, "tool", &result_state,
                             error_msg) ||
              !AppendControlSegment(segments, "[/TOOL_RESULTS]", error_msg)) {
            return false;
          }
        }
        results.clear();
        calls.clear();
      }
      continue;
    }
    if (error_msg != nullptr) {
      *error_msg = "unsupported chat role " + std::string(role);
    }
    return false;
  }
  return true;
}

}  // namespace

std::optional<TokenId> NemoChonkControlTokenId(std::string_view text) noexcept {
  for (const auto& entry : kNemoChonkControlTokens) {
    if (entry.text == text) {
      return entry.id;
    }
  }
  return std::nullopt;
}

std::vector<TokenId> NemoChonkTokenizeMarks(std::string_view text,
                                            const QwenTokenizer& tokenizer) {
  std::vector<TokenId> tokens;
  std::size_t position = 0;
  std::size_t part_begin = 0;
  const auto flush = [&](std::size_t end) {
    if (end <= part_begin) {
      return;
    }
    const auto encoded =
        tokenizer.Encode(text.substr(part_begin, end - part_begin));
    tokens.insert(tokens.end(), encoded.begin(), encoded.end());
  };
  while (position < text.size()) {
    // A mark begins with a bracket, or with the angle of the start and the
    // end of text.
    if (text[position] != '[' && text[position] != '<') {
      ++position;
      continue;
    }
    // The longest mark of the table that stands here. The picture mark is
    // none: it stands for a picture, and a raw prompt brings no picture.
    const NemoChonkControlToken* mark = nullptr;
    for (const auto& entry : kNemoChonkControlTokens) {
      if (entry.text == kNemoChonkImageMark) {
        continue;
      }
      if (text.compare(position, entry.text.size(), entry.text) != 0) {
        continue;
      }
      if (mark == nullptr || entry.text.size() > mark->text.size()) {
        mark = &entry;
      }
    }
    if (mark == nullptr) {
      ++position;
      continue;
    }
    flush(position);
    tokens.push_back(mark->id);
    position += mark->text.size();
    part_begin = position;
  }
  flush(text.size());
  return tokens;
}

std::span<const TokenId> NemoChonkEmptyThinkPrefill() noexcept {
  static constexpr TokenId kPrefill[] = {kNemoChonkThinkOpenId,
                                         kNemoChonkThinkCloseId};
  return kPrefill;
}

NemoChonkChatOptions ResolveNemoChonkChatOptions(
    const ReasoningOptions& reasoning, bool add_generation_prompt) {
  const AppliedThinking applied =
      ApplyThinking(MakerProfileOf(MakerModel::kNemoChonk), reasoning);
  NemoChonkChatOptions options;
  options.chat.add_generation_prompt = add_generation_prompt;
  options.chat.preserve_thinking =
      reasoning.preserve_thinking.value_or(options.chat.preserve_thinking);
  options.chat.reasoning_strength = applied.level;
  // Forced off: the serve path writes the two controls of an empty thought
  // behind the prompt, so an earlier turn without a thought has them as well.
  // Otherwise the next prompt would leave the retained session right after
  // [/INST] and could not reuse it.
  options.empty_thought_block = applied.off;
  return options;
}

std::optional<std::string> NemoChonkRender(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const NemoChonkChatOptions& options, std::string* error_msg) {
  std::vector<Segment> segments;
  if (!BuildSegments(messages, tools, options, &segments, error_msg)) {
    return std::nullopt;
  }
  std::size_t size = 0;
  for (const Segment& segment : segments) {
    size += segment.text.size();
  }
  std::string rendered;
  rendered.reserve(size);
  for (const Segment& segment : segments) {
    rendered.append(segment.text);
  }
  return rendered;
}

std::optional<std::vector<TokenId>> NemoChonkRenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const NemoChonkChatOptions& options,
    std::string* error_msg, std::vector<NemoChonkImageMarker>* images) {
  if (images != nullptr) {
    images->clear();
  }
  std::vector<Segment> segments;
  if (!BuildSegments(messages, tools, options, &segments, error_msg)) {
    return std::nullopt;
  }
  std::vector<TokenId> tokens;
  TokenizerOptions tokenizer_options;
  tokenizer_options.add_bos = false;
  tokenizer_options.add_eos = false;
  tokenizer_options.parse_special_tokens = false;
  for (const Segment& segment : segments) {
    if (segment.control) {
      const auto id = NemoChonkControlTokenId(segment.text);
      if (!id.has_value()) {
        if (error_msg != nullptr) {
          *error_msg = "unknown control string " + segment.text;
        }
        return std::nullopt;
      }
      if (images != nullptr && segment.image != nullptr) {
        images->push_back({tokens.size(), segment.image});
      }
      tokens.push_back(*id);
      continue;
    }
    const auto encoded = tokenizer.Encode(segment.text, tokenizer_options);
    tokens.insert(tokens.end(), encoded.begin(), encoded.end());
  }
  return tokens;
}

NemoChonkOutput ParseNemoChonkOutput(std::span<const TokenId> tokens,
                                     const QwenTokenizer& tokenizer) {
  NemoChonkOutput output;
  std::size_t usable = tokens.size();
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    if (tokens[index] == tokenizer.GetEosTokenId()) {
      usable = index;
      output.ended_with_eos = true;
      break;
    }
  }
  NemoChonkOutput parsed =
      ParseNemoChonkText(tokenizer.Decode(tokens.first(usable)));
  parsed.ended_with_eos = output.ended_with_eos;
  return parsed;
}

}  // namespace superroc::tokenization
