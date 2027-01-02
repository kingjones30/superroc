// Hy4.1 Flash: the chat renderer against the golden conversations of the
// maker's template, and the reader of a reply against twenty replies.
//
// The golden conversations are the ones golden/make.py renders with the
// maker's jinja2 template: the text of the prompt and the ids the tokenizer
// gives that text. The C++ side must write the same text and the same ids
// for all of them, with both endings of the control words.
//
// The replies are written as text and as ids: the reader must find the same
// thought, the same answer and the same calls in both.

#include "src/models/hy4_flash/chat.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/models/hy4_flash/golden/hy4_chat_golden.hpp"
#include "tests/models/hy4_flash/vocab_files.hpp"

namespace {

namespace json = superroc::json;

using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTool;
using superroc::tokenization::Hy4ChatOptions;
using superroc::tokenization::Hy4ControlWords;
using superroc::tokenization::Hy4Effort;
using superroc::tokenization::Hy4Reply;
using superroc::tokenization::Hy4ReplyToolCall;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;

std::vector<std::string> SplitLines(std::string_view text) {
  std::vector<std::string> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    if (end == std::string_view::npos) {
      lines.emplace_back(text.substr(start));
      break;
    }
    lines.emplace_back(text.substr(start, end - start));
    start = end + 1;
  }
  return lines;
}

/// The tokenizer of the golden vocabulary, the same one the tokenizer test
/// builds.
std::unique_ptr<QwenTokenizer> BuildTokenizer(
    const superroc::testing::hy4::VocabFiles& files) {
  const auto vocab = SplitLines(files.vocab);
  std::vector<std::string> tokens = vocab;
  std::unordered_map<std::string, TokenId> special_tokens;
  for (const std::string& line : SplitLines(files.added)) {
    const auto tab = line.find('\t');
    if (tab == std::string::npos) {
      continue;
    }
    const auto id = static_cast<TokenId>(std::stoul(line.substr(0, tab)));
    const std::string content = line.substr(tab + 1);
    tokens.push_back(content);
    special_tokens[content] = id;
  }
  const auto merges = SplitLines(files.merges);
  std::string error;
  return QwenTokenizer::CreateFromVocabulary(tokens, merges, special_tokens,
                                             &error);
}

ChatRole RoleOf(const std::string& role) {
  if (role == "system") {
    return ChatRole::kSystem;
  }
  if (role == "developer") {
    return ChatRole::kDeveloper;
  }
  if (role == "assistant") {
    return ChatRole::kAssistant;
  }
  if (role == "tool") {
    return ChatRole::kTool;
  }
  return ChatRole::kUser;
}

/// The content of a message: a string as it is, a list of parts as the
/// template writes it (the text parts, one after the other).
std::string ContentOf(const json::Value& content) {
  if (content.is_string()) {
    return content.get_str();
  }
  if (!content.is_array()) {
    return std::string();
  }
  std::string out;
  for (const json::Value& part : content.items()) {
    if (part.is_string()) {
      out.append(part.get_str());
      continue;
    }
    const json::Value* type = part.find("type");
    if (type == nullptr || !type->is_string() || type->get_str() != "text") {
      continue;
    }
    const json::Value* text = part.find("text");
    if (text != nullptr && text->is_string()) {
      out.append(text->get_str());
    }
  }
  return out;
}

/// The messages of a golden conversation.
std::vector<ChatMessage> MessagesOf(const json::Value& array) {
  std::vector<ChatMessage> messages;
  for (const json::Value& item : array.items()) {
    const json::Value* role = item.find("role");
    ChatMessage message(
        RoleOf(role != nullptr && role->is_string() ? role->get_str()
                                                    : std::string("user")),
        std::string());
    const json::Value* content = item.find("content");
    if (content != nullptr) {
      message.content = ContentOf(*content);
    }
    const json::Value* reasoning = item.find("reasoning");
    if (reasoning != nullptr && reasoning->is_string()) {
      message.thought = reasoning->get_str();
    }
    const json::Value* call_id = item.find("tool_call_id");
    if (call_id != nullptr && call_id->is_string()) {
      message.tool_call_id = call_id->get_str();
    }
    const json::Value* calls = item.find("tool_calls");
    if (calls != nullptr && calls->is_array()) {
      for (const json::Value& call : calls->items()) {
        ChatMessage::ToolCall tool_call;
        const json::Value* id = call.find("id");
        if (id != nullptr && id->is_string()) {
          tool_call.id = id->get_str();
        }
        const json::Value* function = call.find("function");
        if (function == nullptr) {
          continue;
        }
        const json::Value* name = function->find("name");
        if (name != nullptr && name->is_string()) {
          tool_call.name = name->get_str();
        }
        const json::Value* arguments = function->find("arguments");
        if (arguments != nullptr && arguments->is_object()) {
          for (const auto& [key, value] : arguments->members()) {
            ChatMessage::ToolArgument argument;
            argument.name = key;
            if (value.is_string()) {
              argument.value = value.get_str();
              argument.is_string = true;
            } else {
              argument.value = value.tojson();
              argument.is_string = false;
            }
            tool_call.arguments.push_back(std::move(argument));
          }
        }
        message.tool_calls.push_back(std::move(tool_call));
      }
    }
    messages.push_back(std::move(message));
  }
  return messages;
}

/// The tools of a golden conversation.
std::vector<ChatTool> ToolsOf(const json::Value& array) {
  std::vector<ChatTool> tools;
  for (const json::Value& item : array.items()) {
    ChatTool tool;
    const json::Value* function = item.find("function");
    const json::Value& source = function != nullptr ? *function : item;
    const json::Value* name = source.find("name");
    if (name != nullptr && name->is_string()) {
      tool.name = name->get_str();
    }
    const json::Value* description = source.find("description");
    if (description != nullptr && description->is_string()) {
      tool.description = description->get_str();
    }
    const json::Value* parameters = source.find("parameters");
    if (parameters != nullptr) {
      tool.parameters_json = parameters->tojson();
    }
    tool.definition_json = item.tojson();
    tools.push_back(std::move(tool));
  }
  return tools;
}

// The control words of a reply, as the maker's template writes them.
const std::string kThinkOpen = "<think:opensource>";
const std::string kThinkClose = "</think:opensource>";
const std::string kToolCallOpen = "<tool_call:opensource>";
const std::string kToolCallClose = "</tool_call:opensource>";
const std::string kToolCallsOpen = "<tool_calls:opensource>";
const std::string kToolCallsClose = "</tool_calls:opensource>";
const std::string kArgKeyOpen = "<arg_key:opensource>";
const std::string kArgKeyClose = "</arg_key:opensource>";
const std::string kArgValueOpen = "<arg_value:opensource>";
const std::string kArgValueClose = "</arg_value:opensource>";

struct ExpectedArgument {
  std::string name;
  std::string value;
  bool is_string{true};
};

struct ExpectedCall {
  std::string name;
  std::vector<ExpectedArgument> arguments;
};

struct ReplyCase {
  std::string name;
  std::string text;
  std::string thought;
  std::string answer;
  std::string trailing;
  std::vector<ExpectedCall> calls;
};

/// The tools the replies call.
std::vector<ChatTool> ReplyTools() {
  std::vector<ChatTool> tools;
  ChatTool weather;
  weather.name = "get_weather";
  weather.description = "The weather of a city.";
  weather.parameters_json =
      R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]})";
  tools.push_back(std::move(weather));
  ChatTool search;
  search.name = "search";
  search.description = "Searches the web.";
  search.parameters_json =
      R"({"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"ratio":{"type":"number"},"verbose":{"type":"boolean"},"nothing":{"type":"null"},"tags":{"type":"array","items":{"type":"string"}},"filters":{"type":"object","properties":{"lang":{"type":"string"}}}},"required":["query"]})";
  tools.push_back(std::move(search));
  return tools;
}

/// The twenty replies.
std::vector<ReplyCase> ReplyCases() {
  std::vector<ReplyCase> cases;
  cases.push_back({"an answer without a thought",
                   "Hello there.",
                   "",
                   "Hello there.",
                   "",
                   {}});
  cases.push_back(
      {"a thought and an answer",
       kThinkOpen + "I think about it." + kThinkClose + "Hello there.",
       "I think about it.",
       "Hello there.",
       "",
       {}});
  cases.push_back({"a thought without an answer",
                   kThinkOpen + "I think." + kThinkClose,
                   "I think.",
                   "",
                   "",
                   {}});
  cases.push_back({"an empty thought",
                   kThinkOpen + kThinkClose + "Hi.",
                   "",
                   "Hi.",
                   "",
                   {}});
  cases.push_back({"a call without arguments",
                   kToolCallsOpen + kToolCallOpen + "get_weather" +
                       kToolCallClose + kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"get_weather", {}}}});
  cases.push_back({"a call with a string argument",
                   kToolCallsOpen + kToolCallOpen + "get_weather" +
                       kArgKeyOpen + "city" + kArgKeyClose + kArgValueOpen +
                       "Paris" + kArgValueClose + kToolCallClose +
                       kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"get_weather", {{"city", "Paris", true}}}}});
  cases.push_back({"a call with a number argument",
                   kToolCallsOpen + kToolCallOpen + "get_weather" +
                       kArgKeyOpen + "days" + kArgKeyClose + kArgValueOpen +
                       "3" + kArgValueClose + kToolCallClose + kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"get_weather", {{"days", "3", false}}}}});
  cases.push_back({"a call with a boolean argument",
                   kToolCallsOpen + kToolCallOpen + "search" + kArgKeyOpen +
                       "verbose" + kArgKeyClose + kArgValueOpen + "true" +
                       kArgValueClose + kToolCallClose + kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"search", {{"verbose", "true", false}}}}});
  cases.push_back({"a call with a null argument",
                   kToolCallsOpen + kToolCallOpen + "search" + kArgKeyOpen +
                       "nothing" + kArgKeyClose + kArgValueOpen + "null" +
                       kArgValueClose + kToolCallClose + kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"search", {{"nothing", "null", false}}}}});
  cases.push_back({"a call with an array argument",
                   kToolCallsOpen + kToolCallOpen + "search" + kArgKeyOpen +
                       "tags" + kArgKeyClose + kArgValueOpen +
                       "[\"weather\", \"news\"]" + kArgValueClose +
                       kToolCallClose + kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"search", {{"tags", "[\"weather\", \"news\"]", false}}}}});
  cases.push_back({"a call with an object argument",
                   kToolCallsOpen + kToolCallOpen + "search" + kArgKeyOpen +
                       "filters" + kArgKeyClose + kArgValueOpen +
                       "{\"lang\": \"fr\"}" + kArgValueClose + kToolCallClose +
                       kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"search", {{"filters", "{\"lang\": \"fr\"}", false}}}}});
  cases.push_back(
      {"a value with brackets and line breaks",
       kToolCallsOpen + kToolCallOpen + "get_weather" + kArgKeyOpen + "city" +
           kArgKeyClose + kArgValueOpen + "<b>bold</b>\nsecond line" +
           kArgValueClose + kToolCallClose + kToolCallsClose,
       "",
       "",
       "",
       {{"get_weather", {{"city", "<b>bold</b>\nsecond line", true}}}}});
  cases.push_back({"an unknown argument",
                   kToolCallsOpen + kToolCallOpen + "get_weather" +
                       kArgKeyOpen + "country" + kArgKeyClose + kArgValueOpen +
                       "France" + kArgValueClose + kToolCallClose +
                       kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"get_weather", {{"country", "France", true}}}}});
  cases.push_back({"two calls in one block",
                   kToolCallsOpen + kToolCallOpen + "get_weather" +
                       kArgKeyOpen + "city" + kArgKeyClose + kArgValueOpen +
                       "Paris" + kArgValueClose + kToolCallClose +
                       kToolCallOpen + "search" + kArgKeyOpen + "query" +
                       kArgKeyClose + kArgValueOpen + "news" + kArgValueClose +
                       kToolCallClose + kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"get_weather", {{"city", "Paris", true}}},
                    {"search", {{"query", "news", true}}}}});
  cases.push_back({"text after the block",
                   kToolCallsOpen + kToolCallOpen + "get_weather" +
                       kArgKeyOpen + "city" + kArgKeyClose + kArgValueOpen +
                       "Paris" + kArgValueClose + kToolCallClose +
                       kToolCallsClose + "Goodbye.",
                   "",
                   "",
                   "Goodbye.",
                   {{"get_weather", {{"city", "Paris", true}}}}});
  cases.push_back(
      {"a block that was not closed",
       kToolCallsOpen + kToolCallOpen + "get_weather" + kToolCallClose,
       "",
       "",
       kToolCallsOpen + kToolCallOpen + "get_weather" + kToolCallClose,
       {}});
  cases.push_back(
      {"a call that was not closed",
       kToolCallsOpen + kToolCallOpen + "get_weather" + kToolCallsClose,
       "",
       "",
       kToolCallsOpen + kToolCallOpen + "get_weather" + kToolCallsClose,
       {}});
  cases.push_back(
      {"a value that is not JSON for a number",
       kToolCallsOpen + kToolCallOpen + "get_weather" + kArgKeyOpen + "days" +
           kArgKeyClose + kArgValueOpen + "abc" + kArgValueClose +
           kToolCallClose + kToolCallsClose,
       "",
       "",
       kToolCallsOpen + kToolCallOpen + "get_weather" + kArgKeyOpen + "days" +
           kArgKeyClose + kArgValueOpen + "abc" + kArgValueClose +
           kToolCallClose + kToolCallsClose,
       {}});
  cases.push_back({"a thought, an answer and a call",
                   kThinkOpen + "Let me look." + kThinkClose + "One moment." +
                       kToolCallsOpen + kToolCallOpen + "get_weather" +
                       kArgKeyOpen + "city" + kArgKeyClose + kArgValueOpen +
                       "Paris" + kArgValueClose + kToolCallClose +
                       kToolCallsClose,
                   "Let me look.",
                   "One moment.",
                   "",
                   {{"get_weather", {{"city", "Paris", true}}}}});
  cases.push_back({"a call of a tool that is not declared",
                   kToolCallsOpen + kToolCallOpen + "unknown_tool" +
                       kArgKeyOpen + "x" + kArgKeyClose + kArgValueOpen + "1" +
                       kArgValueClose + kToolCallClose + kToolCallsClose,
                   "",
                   "",
                   "",
                   {{"unknown_tool", {{"x", "1", true}}}}});
  return cases;
}

/// The same reply, read from the text and from the ids.
bool SameReply(const ReplyCase& expected, const Hy4Reply& reply,
               std::string* why) {
  if (reply.thought != expected.thought) {
    *why = "the thought is \"" + reply.thought + "\", not \"" +
           expected.thought + "\"";
    return false;
  }
  if (reply.answer != expected.answer) {
    *why = "the answer is \"" + reply.answer + "\", not \"" + expected.answer +
           "\"";
    return false;
  }
  if (reply.trailing != expected.trailing) {
    *why = "the text behind the block is \"" + reply.trailing + "\", not \"" +
           expected.trailing + "\"";
    return false;
  }
  if (reply.tool_calls.size() != expected.calls.size()) {
    *why = "the reply holds " + std::to_string(reply.tool_calls.size()) +
           " calls, not " + std::to_string(expected.calls.size());
    return false;
  }
  for (std::size_t index = 0; index < expected.calls.size(); ++index) {
    const Hy4ReplyToolCall& call = reply.tool_calls[index];
    const ExpectedCall& want = expected.calls[index];
    if (call.name != want.name) {
      *why = "the call " + std::to_string(index) + " is " + call.name +
             ", not " + want.name;
      return false;
    }
    if (call.arguments.size() != want.arguments.size()) {
      *why = "the call " + want.name + " holds " +
             std::to_string(call.arguments.size()) + " arguments, not " +
             std::to_string(want.arguments.size());
      return false;
    }
    for (std::size_t at = 0; at < want.arguments.size(); ++at) {
      const ChatMessage::ToolArgument& argument = call.arguments[at];
      const ExpectedArgument& want_argument = want.arguments[at];
      if (argument.name != want_argument.name ||
          argument.value != want_argument.value ||
          argument.is_string != want_argument.is_string) {
        *why = "the argument " + want_argument.name + " of " + want.name +
               " is " + argument.name + "=" + argument.value +
               (argument.is_string ? " (text)" : " (json)") + ", not " +
               want_argument.name + "=" + want_argument.value +
               (want_argument.is_string ? " (text)" : " (json)");
        return false;
      }
    }
  }
  return true;
}

/// The first place two texts differ.
std::size_t FirstDifference(const std::string& left, const std::string& right) {
  const std::size_t size = std::min(left.size(), right.size());
  for (std::size_t index = 0; index < size; ++index) {
    if (left[index] != right[index]) {
      return index;
    }
  }
  return size;
}

}  // namespace

int main() {
  using namespace superroc::testing::hy4;

  VocabFiles files;
  if (!files.Load()) {
    std::cout << "SKIP hy4_chat_test: SUPERROC_HY4_VOCAB names no word list\n";
    return 77;
  }
  const std::unique_ptr<QwenTokenizer> tokenizer = BuildTokenizer(files);
  if (tokenizer == nullptr) {
    std::cout << "FAIL hy4_chat_test: cannot load the tokenizer\n";
    return 1;
  }

  json::Value golden;
  try {
    golden = json::parse(std::string_view(kChatGolden));
  } catch (const std::exception& e) {
    std::cout << "FAIL hy4_chat_test: cannot parse the golden file: "
              << e.what() << "\n";
    return 1;
  }

  const json::Value* templates = golden.find("templates");
  const json::Value* maker =
      templates != nullptr ? templates->find("maker") : nullptr;
  const json::Value* other =
      templates != nullptr ? templates->find("other") : nullptr;
  if (maker == nullptr || other == nullptr || !maker->is_string() ||
      !other->is_string()) {
    std::cout << "FAIL hy4_chat_test: the golden file holds no templates\n";
    return 1;
  }
  const std::string maker_text = maker->get_str();
  const std::string other_text = other->get_str();

  const json::Value* conversations = golden.find("conversations");
  if (conversations == nullptr || !conversations->is_array()) {
    std::cout << "FAIL hy4_chat_test: the golden file holds no conversations\n";
    return 1;
  }

  int n = 0;
  int failures = 0;
  for (const json::Value& conversation : conversations->items()) {
    ++n;
    const std::string name = conversation.member_str("name");
    const json::Value* messages_node = conversation.find("messages");
    const json::Value* tools_node = conversation.find("tools");
    const json::Value* ids_node = conversation.find("ids");
    if (messages_node == nullptr || tools_node == nullptr ||
        ids_node == nullptr) {
      std::cout << "FAIL " << n << ": the conversation is not complete\n";
      ++failures;
      continue;
    }
    const std::vector<ChatMessage> messages = MessagesOf(*messages_node);
    const std::vector<ChatTool> tools = ToolsOf(*tools_node);
    std::vector<TokenId> expected_ids;
    for (const json::Value& id : ids_node->items()) {
      expected_ids.push_back(static_cast<TokenId>(id.as_size(0)));
    }

    Hy4ChatOptions options;
    options.effort = conversation.member_str("effort");
    const json::Value* prompt_node = conversation.find("add_generation_prompt");
    options.add_generation_prompt =
        prompt_node == nullptr ? true : prompt_node->as_bool();

    // The maker's template: the same text and the same ids.
    const std::string expected_text = conversation.member_str("text");
    const auto text = RenderHy4Chat(messages, tools, options);
    if (!text.has_value() || *text != expected_text) {
      ++failures;
      const std::string got = text.has_value() ? *text : std::string();
      std::cout << "FAIL " << n << ": " << name << ": the text differs at "
                << FirstDifference(got, expected_text) << " (" << got.size()
                << " bytes, expected " << expected_text.size() << ")\n";
      continue;
    }
    const auto ids = RenderHy4ChatIds(*tokenizer, messages, tools, options);
    if (!ids.has_value() || *ids != expected_ids) {
      ++failures;
      const std::size_t size = ids.has_value() ? ids->size() : 0;
      std::cout << "FAIL " << n << ": " << name << ": the ids differ (" << size
                << " ids, expected " << expected_ids.size() << ")\n";
      continue;
    }

    // The other public file: the same ids with another ending of the
    // control words.
    Hy4ChatOptions other_options = options;
    other_options.control_words.suffix = ":6124c78e";
    const std::string expected_other = conversation.member_str("text_other");
    const auto other_rendered = RenderHy4Chat(messages, tools, other_options);
    if (!other_rendered.has_value() || *other_rendered != expected_other) {
      ++failures;
      const std::string got =
          other_rendered.has_value() ? *other_rendered : std::string();
      std::cout << "FAIL " << n << ": " << name
                << ": the text of the other ending differs at "
                << FirstDifference(got, expected_other) << "\n";
      continue;
    }
    const auto other_ids =
        RenderHy4ChatIds(*tokenizer, messages, tools, other_options);
    if (!other_ids.has_value() || *other_ids != expected_ids) {
      ++failures;
      std::cout << "FAIL " << n << ": " << name
                << ": the ids of the other ending differ\n";
      continue;
    }
    std::cout << "PASS " << n << ": " << name << ": " << expected_ids.size()
              << " ids and the text match\n";
  }

  if (n != 24) {
    std::cout << "FAIL hy4_chat_test: expected 24 conversations, got " << n
              << "\n";
    return 1;
  }
  if (failures != 0) {
    std::cout << "FAIL hy4_chat_test: " << failures << " conversation(s) "
              << "differ\n";
    return 1;
  }

  // The effort a template takes. The maker's template knows no_think and
  // high; the other one knows max, high, low and no_think as well.
  struct EffortCase {
    const char* word;
    const char* maker;
    const char* other;
  };
  const EffortCase kEfforts[] = {
      {"none", "no_think", "no_think"},
      {"off", "no_think", "no_think"},
      {"minimal", "no_think", "no_think"},
      {"no_think", "no_think", "no_think"},
      {"low", "high", "low"},
      {"medium", "high", "high"},
      {"high", "high", "high"},
      {"xhigh", "high", "max"},
      {"max", "high", "max"},
  };
  for (const EffortCase& effort : kEfforts) {
    const std::string maker_effort = Hy4Effort(effort.word, maker_text);
    const std::string other_effort = Hy4Effort(effort.word, other_text);
    if (maker_effort != effort.maker || other_effort != effort.other) {
      std::cout << "FAIL hy4_chat_test: the effort " << effort.word << " is "
                << maker_effort << "/" << other_effort << ", not "
                << effort.maker << "/" << effort.other << "\n";
      return 1;
    }
  }
  std::cout << "PASS hy4_chat_test: the efforts of both templates\n";

  // The reader of a reply, over the text and over the ids.
  const std::vector<ChatTool> reply_tools = ReplyTools();
  const Hy4ControlWords words;
  int replies = 0;
  for (const ReplyCase& expected : ReplyCases()) {
    ++replies;
    const Hy4Reply from_text =
        ParseHy4ReplyText(expected.text, reply_tools, words);
    std::string why;
    if (!SameReply(expected, from_text, &why)) {
      std::cout << "FAIL reply " << replies << ": " << expected.name << ": "
                << why << "\n";
      return 1;
    }
    superroc::tokenization::TokenizerOptions encode;
    encode.add_bos = false;
    encode.add_eos = false;
    encode.parse_special_tokens = true;
    const std::vector<TokenId> ids = tokenizer->Encode(expected.text, encode);
    const Hy4Reply from_ids =
        ParseHy4Reply(ids, *tokenizer, reply_tools, words);
    if (!SameReply(expected, from_ids, &why)) {
      std::cout << "FAIL reply " << replies << ": " << expected.name
                << ": the ids read " << why << "\n";
      return 1;
    }
    std::cout << "PASS reply " << replies << ": " << expected.name << "\n";
  }
  if (replies != 20) {
    std::cout << "FAIL hy4_chat_test: expected 20 replies, got " << replies
              << "\n";
    return 1;
  }

  std::cout << "PASS hy4_chat_test: all " << n << " conversations and "
            << replies << " replies match\n";
  return 0;
}
