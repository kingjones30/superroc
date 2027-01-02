#include "src/models/hy4_flash/chat.hpp"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"

namespace superroc::tokenization {
namespace {

namespace json = superroc::json;

/// The fullwidth bar (U+FF5C) the Hy4 control words are written with.
constexpr std::string_view kBar = "\xEF\xBD\x9C";
/// The lower one eighth block (U+2581) of the picture placeholders.
constexpr std::string_view kBlock = "\xE2\x96\x81";

/// One piece of a rendered prompt: a control word (its id and its spelling) or
/// a run of text.
struct Piece {
  bool is_control{false};
  TokenId id{0};
  std::string text;
};

/// Collects the pieces of a rendered prompt. The text between two control
/// words is one piece, so that it is tokenized as one run.
class Builder {
public:
  void Text(std::string_view text) {
    if (text.empty()) {
      return;
    }
    if (!pieces_.empty() && !pieces_.back().is_control) {
      pieces_.back().text.append(text);
      return;
    }
    Piece piece;
    piece.text.assign(text);
    pieces_.push_back(std::move(piece));
  }

  void Control(TokenId id, std::string_view spelling) {
    Piece piece;
    piece.is_control = true;
    piece.id = id;
    piece.text.assign(spelling);
    pieces_.push_back(std::move(piece));
  }

  const std::vector<Piece>& pieces() const noexcept { return pieces_; }

private:
  std::vector<Piece> pieces_;
};

/// The tool of a name, or null when the reply names a tool that is not
/// declared.
const ChatTool* FindTool(std::span<const ChatTool> tools,
                         std::string_view name) {
  const auto found = std::ranges::find(tools, name, &ChatTool::name);
  return found == tools.end() ? nullptr : &*found;
}

/// The function object of a tool, as the template prints it: the keys in the
/// order they were given, without the ones the template leaves out.
json::Value ToolFunction(const ChatTool& tool) {
  if (!tool.definition_json.empty()) {
    try {
      const json::Value parsed = json::parse(tool.definition_json);
      const json::Value* function = parsed.find("function");
      const json::Value& source = function != nullptr ? *function : parsed;
      if (source.is_object()) {
        return source;
      }
    } catch (const std::exception&) {
    }
  }
  json::Value function = json::Value::object();
  function.append_member("name", json::Value(tool.name));
  function.append_member("description", json::Value(tool.description));
  if (tool.parameters_json.empty()) {
    function.append_member("parameters", json::Value::object());
  } else {
    try {
      function.append_member("parameters", json::parse(tool.parameters_json));
    } catch (const std::exception&) {
      function.append_member("parameters", json::Value::object());
    }
  }
  return function;
}

/// The tool as the template prints it: the function object with the keys in
/// the order they were given and the values as tojson writes them.
std::string ToolToJson(const ChatTool& tool) {
  const json::Value function = ToolFunction(tool);
  std::string out = "{";
  bool first = true;
  for (const auto& [key, value] : function.members()) {
    if (key == "defer_loading" || key == "strict") {
      continue;
    }
    if (!first) {
      out.append(", ");
    }
    first = false;
    out.append("\"").append(key).append("\": ");
    out.append(value.tojson());
  }
  out.append("}");
  return out;
}

/// The tools prompt of the template.
void AppendToolsPrompt(Builder& builder, std::span<const ChatTool> tools,
                       const Hy4ControlWords& words,
                       const Hy4Spellings& spellings) {
  builder.Text(
      "# Tools\n\nYou may call one or more functions to assist with the user "
      "query.");
  builder.Text(
      "\n\nYou are provided with function signatures within <tools></tools> "
      "XML tags:");
  builder.Text("\n<tools>\n");
  bool first = true;
  for (const ChatTool& tool : tools) {
    if (tool.defer_loading.has_value() && *tool.defer_loading) {
      continue;
    }
    if (!first) {
      builder.Text("\n");
    }
    first = false;
    builder.Text(ToolToJson(tool));
  }
  builder.Text("\n</tools>\n\n");
  builder.Text("For function call returns, you should first print ");
  builder.Control(words.tool_calls_open, spellings.tool_calls_open);
  builder.Text("\nFor each function call, you should return object like:\n");
  builder.Control(words.tool_call_open, spellings.tool_call_open);
  builder.Text("{function-name}");
  builder.Control(words.arg_key_open, spellings.arg_key_open);
  builder.Text("{arg-key-1}");
  builder.Control(words.arg_key_close, spellings.arg_key_close);
  builder.Control(words.arg_value_open, spellings.arg_value_open);
  builder.Text("{arg-value-1}");
  builder.Control(words.arg_value_close, spellings.arg_value_close);
  builder.Control(words.arg_key_open, spellings.arg_key_open);
  builder.Text("{arg-key-2}");
  builder.Control(words.arg_key_close, spellings.arg_key_close);
  builder.Control(words.arg_value_open, spellings.arg_value_open);
  builder.Text("{arg-value-2}");
  builder.Control(words.arg_value_close, spellings.arg_value_close);
  builder.Text("...");
  builder.Control(words.tool_call_close, spellings.tool_call_close);
  builder.Text("\nAt the end of function call returns, you should print ");
  builder.Control(words.tool_calls_close, spellings.tool_calls_close);
}

/// The value of an argument, as the template writes it: a string as it is,
/// anything else as tojson writes it.
std::string ArgumentValue(const ChatMessage::ToolArgument& argument) {
  if (argument.is_string) {
    return argument.value;
  }
  try {
    return json::parse_as_written(argument.value).tojson();
  } catch (const std::exception&) {
    return argument.value;
  }
}

/// One message of the conversation, with the tool results of a run gathered
/// into one.
struct Normed {
  const ChatMessage* message{nullptr};
  std::vector<const ChatMessage*> cluster;
  bool is_cluster{false};
};

/// The messages of the conversation, with the runs of tool results gathered
/// into one message each, as the template gathers them.
std::vector<Normed> MergeToolResponses(std::span<const ChatMessage> messages) {
  std::vector<Normed> normed;
  bool last_is_cluster = false;
  for (const ChatMessage& message : messages) {
    if (message.role == ChatRole::kTool) {
      if (last_is_cluster) {
        normed.back().cluster.push_back(&message);
        continue;
      }
      Normed entry;
      entry.is_cluster = true;
      entry.cluster.push_back(&message);
      normed.push_back(std::move(entry));
      last_is_cluster = true;
      continue;
    }
    Normed entry;
    entry.message = &message;
    normed.push_back(std::move(entry));
    last_is_cluster = false;
  }
  return normed;
}

/// The tool results of a run, in the order of the calls they answer. The order
/// is only used when every id of the calls is answered by exactly one result;
/// a result that answers none of them leaves the run as it was sent.
std::vector<const ChatMessage*> OrderToolResults(
    const std::vector<const ChatMessage*>& cluster,
    const std::vector<std::string>& tool_call_ids) {
  if (tool_call_ids.empty() || tool_call_ids.size() != cluster.size()) {
    return cluster;
  }
  std::vector<const ChatMessage*> ordered;
  for (const std::string& id : tool_call_ids) {
    const ChatMessage* hit = nullptr;
    std::size_t count = 0;
    for (const ChatMessage* message : cluster) {
      if (!message->tool_call_id.empty() && message->tool_call_id == id) {
        ++count;
        hit = message;
      }
    }
    if (count != 1) {
      return cluster;
    }
    ordered.push_back(hit);
  }
  return ordered;
}

/// The pieces of the rendered prompt.
std::vector<Piece> BuildPieces(std::span<const ChatMessage> messages,
                               std::span<const ChatTool> tools,
                               const Hy4ChatOptions& options) {
  const Hy4ControlWords& words = options.control_words;
  const Hy4Spellings spellings = Hy4MakeSpellings(words);
  Builder builder;

  const std::vector<Normed> normed = MergeToolResponses(messages);
  const bool has_leading_system =
      !normed.empty() && !normed.front().is_cluster &&
      normed.front().message->role == ChatRole::kSystem;
  // The index of the last user message. A conversation without a user
  // message has none, and the template's index is -1 then, so that every
  // turn is behind the last user turn.
  std::ptrdiff_t last_user_index = -1;
  for (std::size_t index = 0; index < normed.size(); ++index) {
    const Normed& entry = normed[index];
    if (!entry.is_cluster && entry.message->role == ChatRole::kUser) {
      last_user_index = static_cast<std::ptrdiff_t>(index);
    }
  }

  const bool preserve_thinking =
      options.preserved_thinking.value_or(!tools.empty());

  if (!has_leading_system) {
    builder.Control(words.hy_start, spellings.hy_start);
    builder.Text("system");
    builder.Control(words.hy_middle, spellings.hy_middle);
    if (!tools.empty()) {
      AppendToolsPrompt(builder, tools, words, spellings);
    }
    builder.Control(words.reasoning_mode, spellings.reasoning_mode);
    builder.Text("reasoning_effort:");
    builder.Text(options.effort);
    builder.Control(words.hy_end, spellings.hy_end);
  }

  std::vector<std::string> tool_call_ids;
  bool last_is_assistant = false;
  for (std::size_t index = 0; index < normed.size(); ++index) {
    const Normed& entry = normed[index];
    const bool is_last = index + 1 == normed.size();
    if (entry.is_cluster) {
      builder.Control(words.hy_start, spellings.hy_start);
      builder.Text("tool");
      builder.Control(words.hy_middle, spellings.hy_middle);
      for (const ChatMessage* result :
           OrderToolResults(entry.cluster, tool_call_ids)) {
        builder.Control(words.tool_response_open, spellings.tool_response_open);
        builder.Text(result->content);
        builder.Control(words.tool_response_close,
                        spellings.tool_response_close);
      }
      builder.Control(words.hy_end, spellings.hy_end);
      tool_call_ids.clear();
      continue;
    }

    const ChatMessage& message = *entry.message;
    switch (message.role) {
      case ChatRole::kSystem: {
        builder.Control(words.hy_start, spellings.hy_start);
        builder.Text("system");
        builder.Control(words.hy_middle, spellings.hy_middle);
        if (index == 0) {
          if (!tools.empty()) {
            AppendToolsPrompt(builder, tools, words, spellings);
          }
          if (!tools.empty() && !message.content.empty()) {
            builder.Text("\n\n");
          }
          builder.Text(message.content);
          builder.Control(words.reasoning_mode, spellings.reasoning_mode);
          builder.Text("reasoning_effort:");
          builder.Text(options.effort);
        } else {
          builder.Text(message.content);
        }
        builder.Control(words.hy_end, spellings.hy_end);
        break;
      }
      case ChatRole::kUser: {
        builder.Control(words.hy_start, spellings.hy_start);
        builder.Text("user");
        builder.Control(words.hy_middle, spellings.hy_middle);
        builder.Text(message.content);
        builder.Control(words.hy_end, spellings.hy_end);
        break;
      }
      case ChatRole::kAssistant: {
        const bool keep_thought =
            options.effort != "no_think" &&
            (preserve_thinking ||
             static_cast<std::ptrdiff_t>(index) > last_user_index) &&
            !message.thought.empty();
        builder.Control(words.hy_start, spellings.hy_start);
        builder.Text("assistant");
        builder.Control(words.hy_middle, spellings.hy_middle);
        builder.Control(words.think_open, spellings.think_open);
        if (keep_thought) {
          builder.Text(message.thought);
        }
        builder.Control(words.think_close, spellings.think_close);
        builder.Text(message.content);
        if (!message.tool_calls.empty()) {
          std::vector<std::string> ids;
          bool complete = true;
          for (const ChatMessage::ToolCall& call : message.tool_calls) {
            if (!call.id.empty()) {
              ids.push_back(call.id);
            } else {
              complete = false;
            }
          }
          tool_call_ids = complete ? ids : std::vector<std::string>{};
          builder.Control(words.tool_calls_open, spellings.tool_calls_open);
          for (const ChatMessage::ToolCall& call : message.tool_calls) {
            builder.Control(words.tool_call_open, spellings.tool_call_open);
            builder.Text(call.name);
            for (const ChatMessage::ToolArgument& argument : call.arguments) {
              builder.Control(words.arg_key_open, spellings.arg_key_open);
              builder.Text(argument.name);
              builder.Control(words.arg_key_close, spellings.arg_key_close);
              builder.Control(words.arg_value_open, spellings.arg_value_open);
              builder.Text(ArgumentValue(argument));
              builder.Control(words.arg_value_close, spellings.arg_value_close);
            }
            builder.Control(words.tool_call_close, spellings.tool_call_close);
          }
          builder.Control(words.tool_calls_close, spellings.tool_calls_close);
        }
        builder.Control(words.hy_end, spellings.hy_end);
        if (is_last) {
          last_is_assistant = true;
        }
        break;
      }
      case ChatRole::kTool:
        break;
      case ChatRole::kDeveloper: {
        builder.Control(words.hy_start, spellings.hy_start);
        builder.Text("developer");
        builder.Control(words.hy_middle, spellings.hy_middle);
        builder.Text(message.content);
        builder.Control(words.hy_end, spellings.hy_end);
        break;
      }
    }
    if (message.role != ChatRole::kAssistant || message.tool_calls.empty()) {
      tool_call_ids.clear();
    }
  }

  if (options.add_generation_prompt && !last_is_assistant) {
    builder.Control(words.hy_start, spellings.hy_start);
    builder.Text("assistant");
    builder.Control(words.hy_middle, spellings.hy_middle);
    builder.Control(words.think_open, spellings.think_open);
    if (options.effort == "no_think") {
      builder.Control(words.think_close, spellings.think_close);
    }
  }

  return builder.pieces();
}

/// The words of the effort list of a template, the ones it names after
/// "reasoning_effort not in [".
std::vector<std::string> ListedEfforts(std::string_view template_text) {
  constexpr std::string_view kMarker = "reasoning_effort not in [";
  const std::size_t at = template_text.find(kMarker);
  if (at == std::string_view::npos) {
    return {};
  }
  const std::size_t start = at + kMarker.size();
  const std::size_t end = template_text.find(']', start);
  if (end == std::string_view::npos) {
    return {};
  }
  std::vector<std::string> efforts;
  std::size_t cursor = start;
  while (cursor < end) {
    const std::size_t comma = template_text.find(',', cursor);
    const std::size_t stop =
        comma == std::string_view::npos || comma > end ? end : comma;
    std::string_view word = template_text.substr(cursor, stop - cursor);
    const auto is_edge = [](char c) {
      return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\'' ||
             c == '"';
    };
    while (!word.empty() && is_edge(word.front())) {
      word.remove_prefix(1);
    }
    while (!word.empty() && is_edge(word.back())) {
      word.remove_suffix(1);
    }
    if (!word.empty()) {
      efforts.emplace_back(word);
    }
    if (comma == std::string_view::npos || comma > end) {
      break;
    }
    cursor = comma + 1;
  }
  return efforts;
}

// The rule of the serve layer (src/cli/serve/openai_chat.cpp): a schema that
// takes a number, an integer, a boolean, an array, an object or a null does
// not take the text of such a value, so the text is read as JSON. The rest of
// the text is kept as it is.

/// A schema that refers to itself through a $ref, resolved.
const json::Value* ResolveToolSchema(const json::Value& root,
                                     const json::Value& schema) {
  const json::Value* target = &schema;
  std::vector<const json::Value*> seen;
  while (const auto* reference = target->find("$ref")) {
    if (std::ranges::find(seen, target) != seen.end()) {
      return nullptr;
    }
    seen.push_back(target);
    try {
      target = sampling::JsonConstraint::ResolveReference(root, *reference);
      if (target == &root) {
        return nullptr;
      }
    } catch (const std::invalid_argument&) {
      return nullptr;
    }
  }
  return target;
}

constexpr std::size_t kSchemaVisitBudget = 4096;

bool SchemaAccepts(const json::Value& root, const json::Value& original,
                   const json::Value& value, std::size_t depth = 0,
                   std::size_t* budget = nullptr) {
  std::size_t visits = kSchemaVisitBudget;
  if (budget == nullptr) {
    budget = &visits;
  }
  if (*budget == 0) {
    return true;
  }
  --*budget;
  const auto* resolved = ResolveToolSchema(root, original);
  if (resolved == nullptr || depth > 16) {
    return true;
  }
  const json::Value& schema = *resolved;
  const auto same_kind = [&](const json::Value& candidate) {
    return (candidate.is_string() && value.is_string()) ||
           (candidate.is_number() && value.is_number()) ||
           (candidate.is_bool() && value.is_bool()) ||
           (candidate.is_null() && value.is_null()) ||
           (candidate.is_array() && value.is_array()) ||
           (candidate.is_object() && value.is_object());
  };
  if (const auto* constant = schema.find("const")) {
    return same_kind(*constant);
  }
  if (const auto* values = schema.find("enum");
      values != nullptr && values->is_array()) {
    return std::ranges::any_of(values->items(), same_kind);
  }
  const auto matches = [&](std::string_view type) {
    return (type == "string" && value.is_string()) ||
           (type == "number" && value.is_number()) ||
           (type == "integer" && value.is_number() &&
            std::floor(value.as_double()) == value.as_double()) ||
           (type == "boolean" && value.is_bool()) ||
           (type == "null" && value.is_null()) ||
           (type == "array" && value.is_array()) ||
           (type == "object" && value.is_object());
  };
  if (const auto* type = schema.find("type")) {
    if (type->is_string()) {
      return matches(type->get_str());
    }
    if (type->is_array()) {
      return std::ranges::any_of(type->items(), [&](const auto& item) {
        return item.is_string() && matches(item.get_str());
      });
    }
    return false;
  }
  for (const auto* name : {"anyOf", "oneOf"}) {
    if (const auto* choices = schema.find(name);
        choices != nullptr && choices->is_array()) {
      return std::ranges::any_of(choices->items(), [&](const auto& item) {
        return SchemaAccepts(root, item, value, depth + 1, budget);
      });
    }
  }
  if (schema.contains("properties") ||
      (schema.contains("additionalProperties") &&
       !(schema.find("additionalProperties")->is_bool() &&
         schema.find("additionalProperties")->as_bool()))) {
    return value.is_object();
  }
  if (const auto* parts = schema.find("allOf");
      parts != nullptr && parts->is_array()) {
    return std::ranges::all_of(parts->items(), [&](const auto& item) {
      return SchemaAccepts(root, item, value, depth + 1, budget);
    });
  }
  if (schema.contains("items") || schema.contains("prefixItems")) {
    return value.is_array();
  }
  if (schema.contains("pattern") || schema.contains("minLength") ||
      schema.contains("maxLength")) {
    return value.is_string();
  }
  return true;
}

/// One piece of a reply: a control word (its id) or a run of text.
struct Segment {
  bool is_control{false};
  TokenId id{0};
  std::string text;
};

bool IsControlId(TokenId id, const Hy4ControlWords& words) {
  return id == words.hy_start || id == words.hy_middle || id == words.hy_end ||
         id == words.think_open || id == words.think_close ||
         id == words.tool_call_open || id == words.tool_call_close ||
         id == words.tool_calls_open || id == words.tool_calls_close ||
         id == words.tool_response_open || id == words.tool_response_close ||
         id == words.reasoning_mode || id == words.arg_key_open ||
         id == words.arg_key_close || id == words.arg_value_open ||
         id == words.arg_value_close;
}

/// A control word: the text it is written with and its id.
struct Spelling {
  std::string_view text;
  TokenId id;
};

/// The control words of the model, as the text and the id of each.
std::vector<Spelling> ControlSpellings(const Hy4ControlWords& words,
                                       const Hy4Spellings& spellings) {
  return {
      {spellings.hy_start, words.hy_start},
      {spellings.hy_middle, words.hy_middle},
      {spellings.hy_end, words.hy_end},
      {spellings.think_open, words.think_open},
      {spellings.think_close, words.think_close},
      {spellings.tool_call_open, words.tool_call_open},
      {spellings.tool_call_close, words.tool_call_close},
      {spellings.tool_calls_open, words.tool_calls_open},
      {spellings.tool_calls_close, words.tool_calls_close},
      {spellings.tool_response_open, words.tool_response_open},
      {spellings.tool_response_close, words.tool_response_close},
      {spellings.reasoning_mode, words.reasoning_mode},
      {spellings.arg_key_open, words.arg_key_open},
      {spellings.arg_key_close, words.arg_key_close},
      {spellings.arg_value_open, words.arg_value_open},
      {spellings.arg_value_close, words.arg_value_close},
  };
}

/// The pieces of a reply that is written as text.
std::vector<Segment> SegmentsFromText(std::string_view text,
                                      const Hy4ControlWords& words,
                                      const Hy4Spellings& spellings) {
  const std::vector<Spelling> spellings_list =
      ControlSpellings(words, spellings);
  std::vector<Segment> segments;
  const auto append_text = [&](std::string_view part) {
    if (part.empty()) {
      return;
    }
    if (!segments.empty() && !segments.back().is_control) {
      segments.back().text.append(part);
      return;
    }
    Segment segment;
    segment.text.assign(part);
    segments.push_back(std::move(segment));
  };
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    // The control word that comes first, and the longest one when two of
    // them start at the same place.
    std::size_t at = std::string_view::npos;
    std::size_t length = 0;
    TokenId id = 0;
    for (const Spelling& spelling : spellings_list) {
      if (spelling.text.empty()) {
        continue;
      }
      const std::size_t found = text.find(spelling.text, cursor);
      if (found == std::string_view::npos) {
        continue;
      }
      if (at == std::string_view::npos || found < at ||
          (found == at && spelling.text.size() > length)) {
        at = found;
        length = spelling.text.size();
        id = spelling.id;
      }
    }
    if (at == std::string_view::npos) {
      append_text(text.substr(cursor));
      break;
    }
    append_text(text.substr(cursor, at - cursor));
    Segment segment;
    segment.is_control = true;
    segment.id = id;
    segment.text.assign(text.substr(at, length));
    segments.push_back(std::move(segment));
    cursor = at + length;
  }
  return segments;
}

/// The pieces of a reply that is written as ids.
std::vector<Segment> SegmentsFromIds(std::span<const TokenId> tokens,
                                     const QwenTokenizer& tokenizer,
                                     const Hy4ControlWords& words) {
  const Hy4Spellings spellings = Hy4MakeSpellings(words);
  const std::vector<Spelling> spellings_list =
      ControlSpellings(words, spellings);
  std::vector<Segment> segments;
  for (const TokenId id : tokens) {
    if (IsControlId(id, words)) {
      Segment segment;
      segment.is_control = true;
      segment.id = id;
      // The text of the control word, so that a reply read from its ids
      // holds the same text as the same reply read from its text.
      for (const Spelling& spelling : spellings_list) {
        if (spelling.id == id) {
          segment.text.assign(spelling.text);
          break;
        }
      }
      segments.push_back(std::move(segment));
      continue;
    }
    const std::string text = tokenizer.DecodeTokenCopy(id);
    if (!segments.empty() && !segments.back().is_control) {
      segments.back().text.append(text);
      continue;
    }
    Segment segment;
    segment.text = text;
    segments.push_back(std::move(segment));
  }
  return segments;
}

/// The text of the segments in a row.
std::string SegmentText(const std::vector<Segment>& segments, std::size_t begin,
                        std::size_t end) {
  std::string out;
  for (std::size_t index = begin; index < end; ++index) {
    out.append(segments[index].text);
  }
  return out;
}

/// The text of a value without the white space around it.
std::string TrimText(std::string_view text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  const auto is_space = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  };
  while (begin < end && is_space(text[begin])) {
    ++begin;
  }
  while (end > begin && is_space(text[end - 1])) {
    --end;
  }
  return std::string(text.substr(begin, end - begin));
}

/// The reply of the segments.
Hy4Reply ParseSegments(const std::vector<Segment>& segments,
                       std::span<const ChatTool> tools,
                       const Hy4ControlWords& words) {
  Hy4Reply reply;

  // The thought, up to its closing marker.
  std::size_t cursor = 0;
  for (std::size_t index = 0; index < segments.size(); ++index) {
    if (!segments[index].is_control || segments[index].id != words.think_open) {
      continue;
    }
    std::size_t close = segments.size();
    for (std::size_t scan = index + 1; scan < segments.size(); ++scan) {
      if (segments[scan].is_control && segments[scan].id == words.think_close) {
        close = scan;
        break;
      }
    }
    reply.thought = SegmentText(segments, index + 1, close);
    cursor = close < segments.size() ? close + 1 : segments.size();
    break;
  }

  // The tool calls block.
  bool has_block = false;
  std::size_t block_begin = segments.size();
  std::size_t block_end = segments.size();
  for (std::size_t index = cursor; index < segments.size(); ++index) {
    if (!segments[index].is_control ||
        segments[index].id != words.tool_calls_open) {
      continue;
    }
    has_block = true;
    block_begin = index + 1;
    block_end = segments.size();
    for (std::size_t scan = index + 1; scan < segments.size(); ++scan) {
      if (segments[scan].is_control &&
          segments[scan].id == words.tool_calls_close) {
        block_end = scan;
        break;
      }
    }
    break;
  }

  reply.answer = SegmentText(segments, cursor,
                             has_block ? block_begin - 1 : segments.size());
  if (!has_block) {
    return reply;
  }

  // The calls of the block. A block that was not closed, or a call that was
  // not closed, gives no call at all.
  std::vector<Hy4ReplyToolCall> calls;
  std::size_t index = block_begin;
  bool complete = block_end < segments.size();
  while (complete && index < block_end) {
    if (!segments[index].is_control ||
        segments[index].id != words.tool_call_open) {
      complete = false;
      break;
    }
    ++index;
    Hy4ReplyToolCall call;
    std::size_t name_end = index;
    while (name_end < block_end && !segments[name_end].is_control) {
      ++name_end;
    }
    if (name_end >= block_end) {
      complete = false;
      break;
    }
    call.name = SegmentText(segments, index, name_end);
    index = name_end;

    // The schema of the tool says whether the value of an argument is text
    // or JSON.
    const ChatTool* tool = FindTool(tools, call.name);
    json::Value schema;
    bool have_schema = false;
    if (tool != nullptr) {
      try {
        schema = json::parse(tool->parameters_json);
        have_schema = true;
      } catch (const std::exception&) {
        have_schema = false;
      }
    }

    while (index < block_end && segments[index].is_control &&
           segments[index].id == words.arg_key_open) {
      ++index;
      std::size_t key_end = index;
      while (key_end < block_end && !segments[key_end].is_control) {
        ++key_end;
      }
      if (key_end >= block_end || segments[key_end].id != words.arg_key_close) {
        complete = false;
        break;
      }
      ChatMessage::ToolArgument argument;
      argument.name = SegmentText(segments, index, key_end);
      index = key_end + 1;
      if (index >= block_end || !segments[index].is_control ||
          segments[index].id != words.arg_value_open) {
        complete = false;
        break;
      }
      ++index;
      std::size_t value_end = index;
      while (value_end < block_end && !segments[value_end].is_control) {
        ++value_end;
      }
      if (value_end >= block_end ||
          segments[value_end].id != words.arg_value_close) {
        complete = false;
        break;
      }
      argument.value = SegmentText(segments, index, value_end);
      index = value_end + 1;

      const json::Value* property = nullptr;
      if (have_schema) {
        const json::Value* properties = schema.find("properties");
        if (properties != nullptr) {
          property = properties->find(argument.name);
        }
      }
      bool is_text = true;
      if (property != nullptr) {
        is_text = SchemaAccepts(schema, *property, json::Value(argument.value));
      }
      if (!is_text) {
        // The schema wants a number, an integer, a boolean, an array, an
        // object or a null, so the text is JSON.
        const std::string trimmed = TrimText(argument.value);
        json::Value parsed;
        try {
          parsed = json::parse_as_written(trimmed);
        } catch (const std::exception&) {
          complete = false;
          break;
        }
        if (!SchemaAccepts(schema, *property, parsed)) {
          complete = false;
          break;
        }
        argument.value = trimmed;
        argument.is_string = false;
      } else {
        argument.is_string = true;
      }
      call.arguments.push_back(std::move(argument));
    }
    if (!complete) {
      break;
    }
    if (index >= block_end || !segments[index].is_control ||
        segments[index].id != words.tool_call_close) {
      complete = false;
      break;
    }
    ++index;
    calls.push_back(std::move(call));
  }

  if (!complete) {
    reply.trailing = SegmentText(segments, block_begin - 1, segments.size());
    return reply;
  }

  reply.tool_calls = std::move(calls);
  reply.trailing = SegmentText(segments, block_end + 1, segments.size());
  return reply;
}

}  // namespace

Hy4Spellings Hy4MakeSpellings(const Hy4ControlWords& words) {
  const std::string& suffix = words.suffix;
  Hy4Spellings spellings;
  spellings.hy_start =
      "<" + std::string(kBar) + "hy_start" + suffix + std::string(kBar) + ">";
  spellings.hy_middle =
      "<" + std::string(kBar) + "hy_middle" + suffix + std::string(kBar) + ">";
  spellings.hy_end =
      "<" + std::string(kBar) + "hy_end" + suffix + std::string(kBar) + ">";
  spellings.think_open = "<think" + suffix + ">";
  spellings.think_close = "</think" + suffix + ">";
  spellings.tool_call_open = "<tool_call" + suffix + ">";
  spellings.tool_call_close = "</tool_call" + suffix + ">";
  spellings.tool_calls_open = "<tool_calls" + suffix + ">";
  spellings.tool_calls_close = "</tool_calls" + suffix + ">";
  spellings.tool_response_open = "<tool_response" + suffix + ">";
  spellings.tool_response_close = "</tool_response" + suffix + ">";
  spellings.reasoning_mode = "<" + std::string(kBar) + "reasoning_mode" +
                             suffix + std::string(kBar) + ">";
  spellings.arg_key_open = "<arg_key" + suffix + ">";
  spellings.arg_key_close = "</arg_key" + suffix + ">";
  spellings.arg_value_open = "<arg_value" + suffix + ">";
  spellings.arg_value_close = "</arg_value" + suffix + ">";
  return spellings;
}

std::optional<std::string> RenderHy4Chat(std::span<const ChatMessage> messages,
                                         std::span<const ChatTool> tools,
                                         const Hy4ChatOptions& options,
                                         std::string* error_msg) {
  (void)error_msg;
  const std::vector<Piece> pieces = BuildPieces(messages, tools, options);
  std::string out;
  for (const Piece& piece : pieces) {
    out.append(piece.text);
  }
  return out;
}

std::optional<std::vector<TokenId>> RenderHy4ChatIds(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const Hy4ChatOptions& options,
    std::string* error_msg) {
  (void)error_msg;
  const std::vector<Piece> pieces = BuildPieces(messages, tools, options);
  TokenizerOptions encode;
  encode.add_bos = false;
  encode.add_eos = false;
  // What a client writes never turns into a control word.
  encode.parse_special_tokens = false;
  std::vector<TokenId> ids;
  for (const Piece& piece : pieces) {
    if (piece.is_control) {
      ids.push_back(piece.id);
      continue;
    }
    const std::vector<TokenId> part = tokenizer.Encode(piece.text, encode);
    ids.insert(ids.end(), part.begin(), part.end());
  }
  return ids;
}

std::string Hy4Effort(std::string_view word, std::string_view template_text) {
  const std::vector<std::string> listed = ListedEfforts(template_text);
  const auto allows = [&](std::string_view effort) {
    return std::ranges::find(listed, effort) != listed.end();
  };
  if (word == "none" || word == "off" || word == "minimal" ||
      word == "no_think") {
    return "no_think";
  }
  if (word == "low") {
    return allows("low") ? "low" : "high";
  }
  if (word == "medium" || word == "high") {
    return "high";
  }
  if (word == "xhigh" || word == "max") {
    return allows("max") ? "max" : "high";
  }
  return "high";
}

Hy4Reply ParseHy4Reply(std::span<const TokenId> tokens,
                       const QwenTokenizer& tokenizer,
                       std::span<const ChatTool> tools,
                       const Hy4ControlWords& words) {
  const std::vector<Segment> segments =
      SegmentsFromIds(tokens, tokenizer, words);
  return ParseSegments(segments, tools, words);
}

Hy4Reply ParseHy4ReplyText(std::string_view text,
                           std::span<const ChatTool> tools,
                           const Hy4ControlWords& words) {
  const Hy4Spellings spellings = Hy4MakeSpellings(words);
  const std::vector<Segment> segments =
      SegmentsFromText(text, words, spellings);
  return ParseSegments(segments, tools, words);
}

}  // namespace superroc::tokenization
