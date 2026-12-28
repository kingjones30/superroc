// The tool results of a chat find the calls that they answer, in every chat
// format, and in a time that follows the length of the chat.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/gemma4/chat_template.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/tool_call_index.hpp"

namespace {

using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTool;
using superroc::tokenization::QwenChatTemplate;
namespace gemma4 = superroc::models::gemma4::chat;
using Profile = QwenChatTemplate::Profile;

void Check(bool ok, const std::string& what) {
  if (ok)
    return;
  std::cerr << "FAILED: " << what << '\n';
  std::exit(1);
}

ChatMessage Text(ChatRole role, std::string text) {
  ChatMessage message;
  message.role = role;
  message.content = std::move(text);
  return message;
}

ChatMessage Calls(const std::vector<std::string>& ids) {
  ChatMessage message = Text(ChatRole::kAssistant, "");
  for (const std::string& id : ids) {
    ChatMessage::ToolCall call;
    call.id = id;
    call.name = "look";
    message.tool_calls.push_back(std::move(call));
  }
  return message;
}

ChatMessage Result(std::string id, std::string text) {
  ChatMessage message = Text(ChatRole::kTool, std::move(text));
  message.tool_call_id = std::move(id);
  return message;
}

std::string Contents(const std::vector<ChatMessage>& messages) {
  std::string contents;
  for (const ChatMessage& message : messages)
    contents += message.content + ";";
  return contents;
}

void TestIndex() {
  superroc::models::ToolCallIndex index;
  Check(!index.First("a") && !index.LastBefore("a", 9), "no call, no position");
  for (const std::string_view id : {"b", "a", "", "a", "b"})
    index.Add(id);
  Check(index.First("a") == 1U && index.First("a", 2) == 3U &&
            !index.First("a", 4) && index.First("") == 2U && !index.First("c"),
        "the first call with an id");
  Check(index.LastBefore("a", 5) == 3U && index.LastBefore("a", 3) == 1U &&
            !index.LastBefore("a", 1) && index.LastBefore("b", 4) == 0U &&
            !index.LastBefore("c", 5),
        "the last call with an id before a place");
  index.Clear();
  index.Add("c");
  Check(index.First("c") == 0U && !index.First("a"), "a new list of calls");
}

void TestOrder() {
  const auto order = [](std::vector<ChatMessage> messages) {
    superroc::tokenization::OrderToolResults(&messages);
    return Contents(messages);
  };
  Check(order({Calls({"a", "b", "c"}), Result("c", "3"), Result("a", "1"),
               Result("b", "2"), Text(ChatRole::kUser, "u")}) == ";1;2;3;u;",
        "results stand in the order of their calls");
  Check(order({Calls({"a", "b"}), Result("b", "2"), Result("x", "9"),
               Result("a", "1")}) == ";2;9;1;",
        "a run with a result of no call stays as it was sent");
  Check(
      order({Calls({"a", "b"}), Result("b", "2"), Result("", "9")}) == ";2;9;",
      "a run with a result without an id stays as it was sent");
  Check(order({Calls({"a", "b", "a"}), Result("b", "2"), Result("a", "1"),
               Result("a", "3")}) == ";1;3;2;",
        "results with one id keep their order");
  Check(order({Calls({"a", "b"}), Result("b", "2"), Result("a", "1"),
               Calls({"b", "a"}), Result("a", "4"), Result("b", "3")}) ==
            ";1;2;;3;4;",
        "each run follows the calls before it");
}

using Render = std::function<std::string(const std::vector<ChatMessage>&)>;

std::string RenderQwen(Profile profile,
                       const std::vector<ChatMessage>& messages) {
  superroc::tokenization::ChatTemplateOptions options;
  options.max_output_bytes = std::size_t{1} << 30;
  std::string error;
  auto text = QwenChatTemplate::RenderForProfile(profile, messages, {}, options,
                                                 &error);
  Check(text.has_value(), "a chat with calls is rendered: " + error);
  return *std::move(text);
}

std::string RenderNemoChonk(const std::vector<ChatMessage>& messages) {
  superroc::tokenization::NemoChonkChatOptions options;
  options.chat.max_output_bytes = std::size_t{1} << 30;
  std::string error;
  auto text =
      superroc::tokenization::NemoChonkRender(messages, {}, options, &error);
  Check(text.has_value(), "a chat with calls is rendered: " + error);
  return *std::move(text);
}

std::string RenderGemma4(const std::vector<ChatMessage>& messages) {
  std::vector<gemma4::Message> converted;
  for (const ChatMessage& message : messages) {
    gemma4::Message& next = converted.emplace_back();
    next.role = message.role == ChatRole::kUser   ? "user"
                : message.role == ChatRole::kTool ? "tool"
                                                  : "assistant";
    next.content = message.content;
    next.tool_call_id = message.tool_call_id;
    for (const auto& call : message.tool_calls) {
      gemma4::ToolCall& copy = next.tool_calls.emplace_back();
      copy.id = call.id;
      copy.name = call.name;
    }
  }
  std::string error;
  auto text = gemma4::RenderChat(converted, {}, &error);
  Check(text.has_value(), "a chat with calls is rendered: " + error);
  return *std::move(text);
}

// The place of each text in the prompt grows from one to the next.
bool InOrder(std::string_view prompt,
             std::initializer_list<std::string_view> texts) {
  std::size_t at = 0;
  for (const std::string_view text : texts) {
    at = prompt.find(text, at);
    if (at == std::string_view::npos)
      return false;
    at += text.size();
  }
  return true;
}

std::size_t Count(std::string_view prompt, std::string_view text) {
  std::size_t count = 0;
  for (std::size_t at = prompt.find(text); at != std::string_view::npos;
       at = prompt.find(text, at + text.size()))
    ++count;
  return count;
}

void TestFormats() {
  const std::string prompt =
      RenderNemoChonk({Text(ChatRole::kUser, "go"), Calls({"a", "b", "a"}),
                       Result("x", "answer9"), Result("b", "answer2"),
                       Result("a", "answer1"), Result("a", "answer3")});
  Check(InOrder(prompt, {"answer1", "answer3", "answer2", "answer9"}),
        "results stand behind the calls that they answer");
  Check(Count(prompt, "answer") == 4, "each result stands there once");

  std::vector<ChatMessage> messages{Text(ChatRole::kUser, "go"),
                                    Calls({"a", "a"}), Result("a", "1"),
                                    Calls({"a"}), Result("a", "2")};
  messages[1].tool_calls[0].name = "first";
  messages[1].tool_calls[1].name = "second";
  messages[3].tool_calls[0].name = "third";
  Check(InOrder(RenderGemma4(messages),
                {"response:first", "call:third", "response:third"}),
        "a result has the name of the latest call with its id");
}

// Seconds for one turn with many calls whose results came in another order.
double Seconds(const Render& render, std::size_t count) {
  std::vector<std::string> ids;
  for (std::size_t i = 0; i < count; ++i)
    ids.push_back("call" + std::to_string(i));
  std::vector<ChatMessage> messages{Text(ChatRole::kUser, "go"), Calls(ids)};
  std::ranges::reverse(ids);
  for (const std::string& id : ids)
    messages.push_back(Result(id, "done"));
  messages.push_back(Text(ChatRole::kUser, "on"));
  const auto start = std::chrono::steady_clock::now();
  Check(!render(messages).empty(), "a long chat is rendered");
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

void TestTimeOfLongChats() {
  std::vector<std::pair<std::string, Render>> formats{
      {"order", [](auto messages) {
         superroc::tokenization::OrderToolResults(&messages);
         return Contents(messages);
       }}};
  for (const Profile profile :
       {Profile::kLegacyChatMl, Profile::kQwen38Reasoning, Profile::kQwen4,
        Profile::kMuseGlimmer, Profile::kLfm2, Profile::kMiniCpm5,
        Profile::kFlint, Profile::kNorth})
    formats.emplace_back("format " + std::to_string(static_cast<int>(profile)),
                         [profile](const auto& messages) {
                           return RenderQwen(profile, messages);
                         });
  formats.emplace_back("NemoChonk", RenderNemoChonk);
  formats.emplace_back("Gemma 4", RenderGemma4);
  for (const auto& [name, render] : formats) {
    const double few = std::min(Seconds(render, 1000), Seconds(render, 1000));
    const double many = Seconds(render, 16000);
    // 16 times the calls: 16 times the time, not 256 times.
    if (many > 60 * few + 0.05) {
      std::cerr << name << ": " << few << " s, then " << many << " s\n";
      Check(false, "the time follows the length of the chat");
    }
  }
}

}  // namespace

int main() {
  TestIndex();
  TestOrder();
  TestFormats();
  TestTimeOfLongChats();
  std::cout << "tool call order checks passed\n";
}
