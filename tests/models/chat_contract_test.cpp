// What every chat family does with the requests clients really send, whatever
// its template says about them.
// Late system and developer messages, as agent clients send them:
//  - none is refused, and its text reaches the model exactly once;
//  - it stays between the messages it was sent between;
//  - the prompt before it does not change, so its cached state is used again;
//  - the tools are not declared a second time;
//  - a developer message counts where the model has no developer role.
// Other shapes (two user messages in a row, a result whose call was cut from
// the history, no user message at all, ...): every text reaches the model once
// and in order.
// CPU only. GLIMMER_GGUF and GLIMMER15_GGUF add the two families whose
// renderer needs its tokenizer.

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/gemma4_messages.hpp"
#include "src/cli/serve/nanbeige_chat.hpp"
#include "src/cli/serve/native_messages.hpp"
#include "src/cli/serve/shared_prefix.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/flint/flint_chat.hpp"
#include "src/models/gemma4/chat_template.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/lfm2/lfm2_chat.hpp"
#include "src/models/ling3/chat_template.hpp"
#include "src/models/minicpm5/minicpm5_chat.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/north/north_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/chat_template.hpp"

namespace {
namespace tok = superroc::tokenization;
using tok::ChatMessage;
using tok::ChatRole;
using Messages = std::vector<ChatMessage>;
using Tools = std::vector<tok::ChatTool>;
using Renderer = std::function<std::optional<std::string>(
    const Messages&, const Tools&, std::string*)>;

int g_failures = 0;
int g_checks = 0;

void Expect(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cout << "FAIL " << what << "\n";
  }
}

std::size_t Count(std::string_view text, std::string_view part) {
  std::size_t count = 0;
  for (auto at = text.find(part); at != std::string_view::npos;
       at = text.find(part, at + part.size()))
    ++count;
  return count;
}

// The messages as the Ling 3 and Raon runners hand them to their renderers.
template<typename Message>
std::vector<Message> Converted(const Messages& messages) {
  std::vector<Message> converted;
  for (const auto& message : messages)
    converted.push_back(superroc::server::NativeMessage<Message>(message));
  return converted;
}

struct Family {
  std::string name;
  Renderer render;
  bool has_developer_role = false;
};

// The server writes the schema of the answer as an instruction behind the
// system message, and one of its own when the client sent none. A renderer that
// drops it leaves a model that is held to fields it has never seen.
constexpr std::string_view kInstruction =
    "Respond with a single JSON object matching this JSON Schema:\n"
    R"({"type":"object"})";

void CheckInstructions(const std::vector<Family>& families) {
  const std::string text(kInstruction);
  const std::string im =
      "<|im_start|>system\n" + text + "<|im_end|>\n<|im_start|>user\n";
  // The prompt around the instructions, up to the user's message.
  const std::map<std::string, std::string> goldens{
      {"qwen3.8", "in the final answer.\n\n" + im.substr(19)},
      {"qwen4", "Reasoning effort is set to high.<|im_end|>\n" + im},
      {"lfm2", "<|startoftext|>" + im},
      {"minicpm5", "<s>" + im},
      {"nanbeige", im},
      {"raon1", im},
      {"flint", "<|system|>" + text + "<|user|>"},
      {"inkling2",
       "<|message_system|><|content_text|>" + text +
           "<|end_message|><|message_system|><|content_text|>Thinking effort "
           "level: 0.9<|end_message|><|message_user|><|content_text|>"},
      {"ling3", "<role>SYSTEM</role>" + text +
                    "\ndetailed thinking on<|role_end|><role>HUMAN</role>"},
      {"north", "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TEXT|>" + text +
                    "<|END_TEXT|><|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|>"
                    "<|USER_TOKEN|><|START_TEXT|>"},
      {"glimmer",
       "<|start|>system<|message|>You are a helpful AI assistant.\n"
       "Knowledge cutoff: 2026-01-04.\nCurrent date: 2026-12-19.\n\n" +
           text +
           "\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", "
           "\"user\".<|eot|><|start|>user<|message|>"},
      {"glimmer1.5", "Current date: 2026-12-19.\n\n" + text +
                         "\n\nReasoning strength: 512.\n\nUse the "
                         "appropriate recipient for each message:"},
      // These two refuse a response format.
      {"gemma4", ""},
      {"nemochonk", ""}};
  const ChatMessage question(ChatRole::kUser, "Name a city.");
  ChatMessage own(ChatRole::kSystem, "");
  own.framing_suffix = text;
  own.framing_client_ranges = {{0, text.size()}};
  ChatMessage client(ChatRole::kSystem, "You know towns.");
  client.framing_suffix = "\n\n" + text;
  client.framing_client_ranges = {{2, text.size()}};
  for (const auto& family : families) {
    const auto golden = goldens.find(family.name);
    Expect(golden != goldens.end(),
           family.name + " has a prompt with the server's instructions here");
    if (golden == goldens.end() || family.name == "gemma4" ||
        family.name == "nemochonk")
      continue;
    std::string error;
    const auto alone = family.render({own, question}, {}, &error);
    Expect(alone && Count(*alone, text) == 1 &&
               alone->find(golden->second) < alone->find(question.content),
           family.name + " writes the instructions of the server:\n" +
               alone.value_or(error));
    const auto behind = family.render({client, question}, {}, &error);
    Expect(
        behind && Count(*behind, client.content + client.framing_suffix) == 1,
        family.name + " writes them behind the client's system message:\n" +
            behind.value_or(error));
  }
}

void CheckLateSystem(const Family& family) {
  tok::ChatTool tool;
  tool.name = "zebra_lookup";
  tool.description = "Find a zebra";
  tool.parameters_json =
      R"({"type": "object", "properties": {"stripe": {"type": "string"}}})";
  tool.definition_json =
      R"({"type": "function", "function": {"name": "zebra_lookup", )"
      R"("description": "Find a zebra", "parameters": )" +
      tool.parameters_json + "}}";
  constexpr std::string_view kReminder = "Reminder about kiwis";
  const ChatMessage system(ChatRole::kSystem, "You sort fruit.");
  const ChatMessage first(ChatRole::kUser, "Is the apple red?");
  const ChatMessage reply(ChatRole::kAssistant, "The apple is green.");
  const ChatMessage second(ChatRole::kUser, "And the plum?");
  for (const bool with_system : {true, false}) {
    for (const bool with_tools : {true, false}) {
      for (const ChatRole role : {ChatRole::kSystem, ChatRole::kDeveloper}) {
        for (const bool at_end : {true, false}) {
          const std::string what =
              family.name + (with_system ? ", system" : ", no system") +
              (with_tools ? ", tools" : "") +
              (role == ChatRole::kSystem ? ", late system message"
                                         : ", late developer message") +
              (at_end ? " at the end" : "");
          const Tools tools = with_tools ? Tools{tool} : Tools{};
          Messages before;
          if (with_system)
            before.push_back(system);
          before.push_back(first);
          before.push_back(reply);
          Messages after = before;
          const ChatMessage reminder(role, std::string(kReminder));
          before.push_back(second);
          if (at_end)
            after.push_back(second);
          after.push_back(reminder);
          if (!at_end)
            after.push_back(second);
          std::string error;
          const auto plain = family.render(before, tools, &error);
          const auto late = family.render(after, tools, &error);
          Expect(plain && late, what + " renders: " + error);
          if (!plain || !late)
            continue;
          Expect(Count(*late, kReminder) == 1, what + " is there once");
          Expect(Count(*late, tool.name) == Count(*plain, tool.name),
                 what + " does not repeat the tools");
          const auto at = late->find(kReminder);
          const auto user = late->find(second.content);
          Expect(at != std::string::npos && user != std::string::npos &&
                     (at_end ? user < at : at < user) &&
                     late->find(reply.content) < at,
                 what + " stays in its place");
          const auto same = static_cast<std::size_t>(
              std::ranges::mismatch(*plain, *late).in1 - plain->begin());
          const auto unchanged =
              at_end ? plain->find(second.content) + second.content.size()
                     : plain->find(reply.content) + reply.content.size();
          Expect(same >= unchanged, what + " leaves the prompt before it");
        }
      }
    }
  }
  std::string error;
  const auto as_system = family.render({system, first}, {}, &error);
  const auto as_developer = family.render(
      {ChatMessage(ChatRole::kDeveloper, system.content), first}, {}, &error);
  Expect(as_system && as_developer &&
             Count(*as_developer, system.content) == 1 &&
             (family.has_developer_role || *as_system == *as_developer),
         family.name + ", first developer message counts: " + error);
}

ChatMessage Result(const char* text, const char* id) {
  ChatMessage message(ChatRole::kTool, text);
  message.tool_call_id = id;
  return message;
}

ChatMessage Call(const char* text, const char* id) {
  ChatMessage message(ChatRole::kAssistant, text);
  ChatMessage::ToolCall call;
  call.id = id;
  call.name = "zebra_lookup";
  call.arguments.push_back({"stripe", "wide", true});
  message.tool_calls.push_back(std::move(call));
  return message;
}

void CheckShapes(const Family& family) {
  const ChatMessage system(ChatRole::kSystem, "SYS1");
  const ChatMessage user(ChatRole::kUser, "USR1");
  const ChatMessage user2(ChatRole::kUser, "USR2");
  const ChatMessage reply(ChatRole::kAssistant, "AST1");
  const ChatMessage reply2(ChatRole::kAssistant, "AST2");
  struct Shape {
    std::string name;
    Messages messages;
    std::vector<std::string> texts;
  };
  const std::vector<Shape> shapes{
      {"only a system message", {system}, {"SYS1"}},
      {"two system messages first",
       {system, ChatMessage(ChatRole::kSystem, "SYS2"), user},
       {"SYS1", "SYS2", "USR1"}},
      {"two user messages", {user, user2}, {"USR1", "USR2"}},
      {"two replies",
       {user, reply, reply2, user2},
       {"USR1", "AST1", "AST2", "USR2"}},
      {"a reply first", {system, reply, user}, {"SYS1", "AST1", "USR1"}},
      {"a reply last", {user, reply}, {"USR1", "AST1"}},
      {"an empty user message",
       {user, reply, ChatMessage(ChatRole::kUser, "")},
       {"USR1", "AST1"}},
      {"an empty reply",
       {user, ChatMessage(ChatRole::kAssistant, ""), user2},
       {"USR1", "USR2"}},
      {"a call and its result",
       {user, Call("", "c1"), Result("RES1", "c1")},
       {"USR1", "RES1"}},
      {"text beside a call",
       {user, Call("AST1", "c1"), Result("RES1", "c1"), user2},
       {"USR1", "AST1", "RES1", "USR2"}},
      {"a result without its call",
       {user, Result("RES1", "c9"), user2},
       {"USR1", "RES1", "USR2"}},
      {"a result first",
       {system, Result("RES1", "c9"), user},
       {"SYS1", "RES1", "USR1"}},
      {"two results without calls, then a reply",
       {user, Result("RES1", "c8"), Result("RES2", "c9"), reply, user2},
       {"USR1", "RES1", "RES2", "AST1", "USR2"}},
      {"a result after a plain reply",
       {user, reply, Result("RES1", "c9"), user2},
       {"USR1", "AST1", "RES1", "USR2"}},
      {"a call without a result",
       {user, Call("AST1", "c1"), user2},
       {"USR1", "AST1", "USR2"}},
      {"a result with another id",
       {user, Call("AST1", "c1"), Result("RES1", "c2")},
       {"USR1", "AST1", "RES1"}},
      {"a system message between tool rounds",
       {user, Call("", "c1"), Result("RES1", "c1"), system, Call("", "c2"),
        Result("RES2", "c2")},
       {"USR1", "RES1", "SYS1", "RES2"}},
      {"a user message between tool rounds",
       {user, Call("", "c1"), Result("RES1", "c1"), user2, Call("", "c2"),
        Result("RES2", "c2"), reply},
       {"USR1", "RES1", "USR2", "RES2", "AST1"}},
  };
  tok::ChatTool tool;
  tool.name = "zebra_lookup";
  tool.definition_json =
      R"({"type": "function", "function": {"name": "zebra_lookup"}})";
  for (const auto& shape : shapes) {
    for (const bool with_tools : {true, false}) {
      const std::string what =
          family.name + ", " + shape.name + (with_tools ? ", tools" : "");
      std::string error;
      const auto text = family.render(
          shape.messages, with_tools ? Tools{tool} : Tools{}, &error);
      Expect(text.has_value(), what + " renders: " + error);
      if (!text)
        continue;
      std::size_t last = 0;
      for (const auto& part : shape.texts) {
        const auto at = text->find(part);
        Expect(Count(*text, part) == 1, what + ": " + part + " is there once");
        // Gemma 4 writes the text beside a call after the call's result.
        const bool beside = family.name == "gemma4" && part == "RES1" &&
                            text->find("AST1") != std::string::npos;
        Expect(at != std::string::npos && (at >= last || beside),
               what + ": " + part + " is in its place");
        if (at != std::string::npos)
          last = at;
      }
    }
  }
}

std::unique_ptr<tok::QwenTokenizer> Tokenizer(const char* variable) {
  const char* path = std::getenv(variable);
  if (path == nullptr)
    return nullptr;
  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  return reader ? tok::QwenTokenizer::CreateFromGguf(*reader, &error) : nullptr;
}

// The saved point of a prompt serves the next turn only when that turn begins
// with the same tokens. In a row of tool calls it must hold all that was said,
// the thoughts that the client sends back with the calls included.
void CheckSavedPoint() {
  using superroc::server::ChatRequest;
  using superroc::server::TextRunnerToken;
  // Of a tokenizer only this counts: a control word is one token, and so is a
  // run of line breaks.
  const auto tokens = [](const std::string& text) {
    std::vector<TextRunnerToken> out;
    for (std::size_t at = 0; at < text.size();) {
      std::size_t end = at + 1;
      if (text.compare(at, 2, "<|") == 0)
        end = text.find("|>", at) + 2;
      while (text[at] == '\n' && end < text.size() && text[end] == '\n')
        ++end;
      out.push_back(static_cast<TextRunnerToken>(
          std::hash<std::string>{}(text.substr(at, end - at))));
      at = end;
    }
    return out;
  };
  const auto call = [](const char* thought, const char* id) {
    auto message = Call("", id);
    message.thought = thought;
    return message;
  };
  using Render = std::function<std::optional<std::string>(
      const Messages&, const tok::ChatTemplateOptions&)>;
  const auto lfm2 = [](std::size_t variant) -> Render {
    return [variant](const auto& m, const auto& o) {
      return tok::Lfm2Render(m, {}, o, nullptr, nullptr,
                             tok::kLfm2TemplateVariants[variant]);
    };
  };
  struct Case {
    std::string name;
    Render render;
  };
  const std::vector<Case> cases{
      {"lfm2.5-24b-a2b", lfm2(0)},
      {"lfm2.5-8b-a1b", lfm2(1)},
      {"minicpm5", [](const auto& m,
                      const auto& o) { return tok::MiniCpm5Render(m, {}, o); }},
      {"flint",
       [](const auto& m, const auto& o) { return tok::FlintRender(m, {}, o); }},
      {"north", [](const auto& m, const auto& o) {
         return tok::NorthRender(m, {}, o);
       }}};
  const std::vector<Messages> steps{
      {call("I look up the first.", "c1"), Result("RES1", "c1")},
      {call("Now the second.", "c2"), Result("RES2", "c2")},
      {ChatMessage(ChatRole::kAssistant, "Both."),
       ChatMessage(ChatRole::kUser, "Thanks.")}};
  for (const auto& [name, render] : cases) {
    const auto encoded =
        [&](const ChatRequest& request,
            bool open) -> std::optional<std::vector<TextRunnerToken>> {
      tok::ChatTemplateOptions options;
      options.add_generation_prompt = open;
      const auto text = render(
          Messages(request.messages.begin(), request.messages.end()), options);
      return text ? std::optional(tokens(*text)) : std::nullopt;
    };
    ChatRequest request({ChatMessage(ChatRole::kSystem, "You sort fruit."),
                         ChatMessage(ChatRole::kUser, "Which are ripe?")});
    for (std::size_t step = 0; step < steps.size(); ++step) {
      const auto prepared = superroc::server::PrepareToSharedPrefix(
          request,
          [&](const ChatRequest& chat) { return encoded(chat, true); });
      const auto said = encoded(request, false);
      Expect(prepared && said, name + " renders");
      if (!prepared || !said)
        break;
      Expect(prepared->cache_prefix_tokens >= said->size(),
             name + ", step " + std::to_string(step) +
                 ": the saved point holds " +
                 std::to_string(prepared->cache_prefix_tokens) + " of " +
                 std::to_string(said->size()) + " tokens that were said");
      for (const auto& message : steps[step])
        request.messages.push_back(message);
      // A new question may drop the thoughts of the one before.
      if (step + 1 == steps.size())
        break;
      const auto next = encoded(request, true);
      const auto same = std::ranges::mismatch(prepared->tokens, *next).in1 -
                        prepared->tokens.begin();
      Expect(static_cast<std::size_t>(same) >= prepared->cache_prefix_tokens,
             name + ", step " + std::to_string(step) +
                 ": the next one begins with the saved point");
    }
  }
}
}  // namespace

// A continued message ends the prompt with its own text, the turn open behind
// it: exactly the history that a client sends, without the end of its turn.
void CheckContinuedMessage() {
  using superroc::server::ChatRequest;
  using Render = std::function<std::optional<std::string>(
      const Messages&, const tok::ChatTemplateOptions&, std::size_t*)>;
  const auto qwen = [](tok::QwenChatTemplate::Profile profile) -> Render {
    return [profile](const auto& m, const auto& o, std::size_t* stable) {
      return tok::QwenChatTemplate::RenderForProfile(profile, m, {}, o, nullptr,
                                                     nullptr, stable);
    };
  };
  std::vector<std::tuple<std::string, std::string, Render>> cases{
      {"qwen3.8", "<|im_end|>\n",
       qwen(tok::QwenChatTemplate::Profile::kQwen38Reasoning)},
      {"qwen4", "<|im_end|>\n", qwen(tok::QwenChatTemplate::Profile::kQwen4)},
      {"minicpm5", "<|im_end|>\n",
       [](const auto& m, const auto& o, std::size_t*) {
         return tok::MiniCpm5Render(m, {}, o);
       }},
      {"nanbeige", "<|im_end|>\n",
       [](const auto& m, const auto& o, std::size_t*) {
         std::string error;
         return superroc::server::NanbeigeRender(m, {}, o, &error);
       }},
      {"gemma4", "<turn|>\n", [](const auto& m, const auto& o, std::size_t*) {
         superroc::models::gemma4::chat::RenderOptions render;
         render.add_generation_prompt = o.add_generation_prompt;
         render.continue_final_message = o.continue_final_message;
         render.enable_thinking = o.enable_thinking;
         return superroc::models::gemma4::chat::RenderChat(
             superroc::server::ToGemmaMessages(m), render);
       }}};
  for (const auto& variant : tok::kLfm2TemplateVariants)
    cases.emplace_back("lfm2 " + std::to_string(cases.size()), "<|im_end|>\n",
                       [&variant](const auto& m, const auto& o, std::size_t*) {
                         return tok::Lfm2Render(m, {}, o, nullptr, nullptr,
                                                variant);
                       });
  for (const auto& [name, end, render] : cases) {
    for (const bool thinking : {true, false}) {
      for (const char* thought : {"", "WHY1"}) {
        const std::string what = name + (thinking ? ", thinking" : "") +
                                 (*thought ? ", with a thought" : "");
        auto begun = ChatMessage(ChatRole::kAssistant, "Hel");
        begun.thought = thought;
        const Messages chat{ChatMessage(ChatRole::kSystem, "SYS1"),
                            ChatMessage(ChatRole::kUser, "USR1"), begun};
        tok::ChatTemplateOptions options;
        options.enable_thinking = thinking;
        options.add_generation_prompt = false;
        std::size_t whole = 0;
        const auto closed = render(chat, options, &whole);
        const auto before =
            render(Messages(chat.begin(), chat.end() - 1), options, &whole);
        options.continue_final_message = true;
        // Gemma 4 opens a turn with a thought when thinking is on, and repeats
        // itself in one that has none; with thinking off its template opens an
        // empty one before a new reply. So the open turn holds an empty one.
        if (name.starts_with("gemma") && *thought == 0) {
          const auto open = render(chat, options, &whole);
          Expect(open && before &&
                     *open == *before +
                                  "<|turn>model\n<|channel>thought\n"
                                  "<channel|>Hel",
                 what + ": the open turn has an empty thought: " +
                     open.value_or("refused"));
          continue;
        }
        for (const bool generation : {false, true}) {
          options.add_generation_prompt = generation;
          std::size_t stable = 0;
          const auto open = render(chat, options, &stable);
          Expect(open && closed && before, what + " renders");
          if (!open || !closed || !before)
            continue;
          Expect(*open + end == *closed && open->ends_with("Hel"),
                 what +
                     ": the prompt is the history with its last turn open: " +
                     *open);
          Expect(Count(*open, "<think>") == Count(*open, "</think>") &&
                     Count(*open, "<|channel>") == Count(*open, "<channel|>"),
                 what + ": no thought is open");
          if (name.starts_with("qwen"))
            Expect(stable == before->size(),
                   what + ": the saved point lies before the open turn, " +
                       std::to_string(stable) + " of " +
                       std::to_string(before->size()));
          // What the client sends one turn later begins with this prompt.
          options.continue_final_message = false;
          auto next = chat;
          next.back().content = "Hello";
          const auto later = render(next, options, &whole);
          Expect(later && later->starts_with(*open),
                 what + ": the finished message begins with the prompt");
          options.continue_final_message = true;
        }
      }
    }
  }
  ChatRequest request({ChatMessage(ChatRole::kUser, "USR1"),
                       ChatMessage(ChatRole::kAssistant, "Hel")});
  request.continue_final_message = true;
  const auto next = superroc::server::WithNextTurn(request, ChatRole::kUser);
  Expect(!next.continue_final_message && next.messages.size() == 2 &&
             next.messages[1].role == ChatRole::kUser,
         "the next turn does not hold the open message");
}

int main() {
  namespace gemma = superroc::models::gemma4::chat;
  namespace ling = superroc::models::ling3::chat;
  namespace raon = superroc::models::raon1::chat;
  const tok::ChatTemplateOptions options;
  std::vector<Family> families;
  for (const auto& [name, profile] :
       {std::pair{"qwen3.8", tok::QwenChatTemplate::Profile::kQwen38Reasoning},
        std::pair{"qwen4", tok::QwenChatTemplate::Profile::kQwen4}}) {
    families.push_back(
        {name, [&, profile](const auto& m, const auto& t, auto* error) {
           return tok::QwenChatTemplate::RenderForProfile(profile, m, t,
                                                          options, error);
         }});
  }
  families.push_back({"lfm2", [&](const auto& m, const auto& t, auto* error) {
                        return tok::Lfm2Render(m, t, options, error);
                      }});
  families.push_back(
      {"minicpm5", [&](const auto& m, const auto& t, auto* error) {
         return tok::MiniCpm5Render(m, t, options, error);
       }});
  families.push_back(
      {"inkling2", [&](const auto& m, const auto& t, auto* error) {
         return tok::Inkling2Render(m, t, options, error);
       }});
  families.push_back(
      {"nanbeige", [&](const auto& m, const auto& t, auto* error) {
         return superroc::server::NanbeigeRender(m, t, options, error);
       }});
  families.push_back({"flint",
                      [&](const auto& m, const auto& t, auto* error) {
                        return tok::FlintRender(m, t, options, error);
                      },
                      true});
  families.push_back({"north", [&](const auto& m, const auto& t, auto* error) {
                        return tok::NorthRender(m, t, options, error);
                      }});
  families.push_back(
      {"nemochonk", [&](const auto& m, const auto& t, auto* error) {
         return tok::NemoChonkRender(m, t, {}, error);
       }});
  families.push_back(
      {"gemma4", [&](const auto& m, const auto& t, auto* error) {
         gemma::RenderOptions render;
         for (const auto& tool : t)
           render.tools.push_back(superroc::json::parse(tool.definition_json));
         return gemma::RenderChat(superroc::server::ToGemmaMessages(m), render,
                                  error);
       }});
  families.push_back(
      {"ling3", [&](const auto& m, const auto& t, auto* error) {
         const auto messages = Converted<ling::Message>(m);
         std::vector<ling::Tool> tools;
         for (const auto& tool : t)
           tools.push_back({tool.name, tool.description, tool.parameters_json});
         return ling::RenderChat(messages, tools, true, true, error);
       }});
  families.push_back({"raon1", [&](const auto& m, const auto& t, auto* error) {
                        const auto messages = Converted<raon::Message>(m);
                        std::vector<raon::Tool> tools;
                        for (const auto& tool : t)
                          tools.push_back({tool.name, tool.description,
                                           tool.parameters_json,
                                           tool.definition_json});
                        return raon::RenderChat(messages, tools, {}, error);
                      }});
  {
    // Of its tokenizer a Glimmer renderer reads the opening token only.
    const std::vector<std::string> vocabulary{"<|im_start|>"};
    const auto opening = tok::QwenTokenizer::CreateFromVocabulary(
        vocabulary, {}, {{vocabulary[0], 0}});
    auto dated = options;
    dated.current_date = "2026-12-19";
    auto all = families;
    all.push_back({"glimmer", [&](const auto& m, const auto& t, auto* error) {
                     return tok::GlimmerRender(*opening, m, t, dated, error);
                   }});
    all.push_back(
        {"glimmer1.5", [&](const auto& m, const auto& t, auto* error) {
           return tok::Glimmer15Render(*opening, m, t, dated, error);
         }});
    CheckInstructions(all);
  }
  const auto glimmer = Tokenizer("GLIMMER_GGUF");
  if (glimmer) {
    families.push_back(
        {"glimmer", [&](const auto& m, const auto& t, auto* error) {
           return tok::GlimmerRender(*glimmer, m, t, options, error);
         }});
  }
  const auto glimmer15 = Tokenizer("GLIMMER15_GGUF");
  if (glimmer15) {
    families.push_back({"glimmer1.5",
                        [&](const auto& m, const auto& t, auto* error) {
                          return tok::Glimmer15Render(*glimmer15, m, t, options,
                                                      error);
                        },
                        true});
  }
  CheckContinuedMessage();
  CheckSavedPoint();
  for (const auto& family : families) {
    CheckLateSystem(family);
    CheckShapes(family);
  }
  // Two calls whose results come back in the other order: Gemma 4 reads each
  // result after its tool's name, which only the call's id gives.
  {
    ChatMessage calls = Call("", "c1");
    ChatMessage::ToolCall second;
    second.id = "c2";
    second.name = "lion_lookup";
    calls.tool_calls.push_back(std::move(second));
    std::string error;
    const auto text =
        gemma::RenderChat(superroc::server::ToGemmaMessages(Messages{
                              ChatMessage(ChatRole::kUser, "Which?"), calls,
                              Result("LION", "c2"), Result("ZEBRA", "c1")}),
                          {}, &error);
    const auto lion = text ? text->find("response:lion_lookup") : 0;
    const auto zebra = text ? text->find("response:zebra_lookup") : 0;
    Expect(text && lion != std::string::npos && zebra != std::string::npos &&
               lion < text->find("LION") && text->find("LION") < zebra &&
               zebra < text->find("ZEBRA"),
           "gemma4 names each result after its call: " + text.value_or(error));
  }
  // The same with a system message sent before a result, or between two: the
  // call is still in the history, and the turn that made it ends before the
  // message.
  {
    ChatMessage two = Call("", "c1");
    ChatMessage::ToolCall second;
    second.id = "c2";
    second.name = "lion_lookup";
    two.tool_calls.push_back(std::move(second));
    const ChatMessage user(ChatRole::kUser, "Which?");
    const ChatMessage reminder(ChatRole::kSystem, "KIWI");
    for (const auto& messages :
         {Messages{user, Call("", "c1"), reminder, Result("ZEBRA", "c1")},
          Messages{user, two, Result("LION", "c2"), reminder,
                   Result("ZEBRA", "c1")},
          Messages{user, two, reminder, Result("LION", "c2"),
                   Result("ZEBRA", "c1")}}) {
      std::string error;
      const auto text = gemma::RenderChat(
          superroc::server::ToGemmaMessages(messages), {}, &error);
      const auto zebra = text ? text->find("response:zebra_lookup") : 0;
      Expect(text && zebra != std::string::npos &&
                 zebra < text->find("ZEBRA") &&
                 Count(*text, "LION") == Count(*text, "response:lion_lookup") &&
                 Count(*text, "response:unknown") == 0,
             "gemma4 names a result after a system message: " +
                 text.value_or(error));
      Expect(text &&
                 Count(*text, "<|tool_response>") ==
                     Count(*text, "<tool_response|>") &&
                 Count(*text, "<|turn>") == Count(*text, "<turn|>") + 1,
             "gemma4 ends the turn before a system message: " +
                 text.value_or(error));
    }
  }
  // NemoChonk: the lowest effort is a level of thinking, whoever set it. The
  // thoughts of earlier turns stay by default and are left out on request; the
  // turn in progress keeps its own.
  {
    Messages messages{ChatMessage(ChatRole::kUser, "Is 1001 prime?"),
                      ChatMessage(ChatRole::kAssistant, "No."),
                      ChatMessage(ChatRole::kUser, "And 1003?"),
                      ChatMessage(ChatRole::kAssistant, "Let me see.")};
    messages[1].thought = "THOUGHT1";
    messages[3].thought = "THOUGHT2";
    const auto render = [&](const superroc::ReasoningOptions& reasoning) {
      std::string error;
      return tok::NemoChonkRender(messages, {},
                                  tok::ResolveNemoChonkChatOptions(reasoning),
                                  &error)
          .value_or(error);
    };
    superroc::ReasoningOptions reasoning;
    reasoning.effort = superroc::ReasoningEffort::kLow;
    for (const std::optional<bool> enabled :
         {std::optional<bool>{}, std::optional<bool>{true}}) {
      reasoning.enabled = enabled;
      Expect(Count(render(reasoning), "[THINK][/THINK]") == 0,
             "nemochonk thinks at the lowest effort");
    }
    reasoning = {};
    const std::string kept = "[THINK]THOUGHT1[/THINK]No.";
    const std::string current = "[THINK]THOUGHT2[/THINK]Let me see.";
    for (const std::optional<bool> preserve :
         {std::optional<bool>{}, std::optional<bool>{true}}) {
      reasoning.preserve_thinking = preserve;
      const auto text = render(reasoning);
      Expect(Count(text, kept) == 1 && Count(text, current) == 1,
             "nemochonk keeps earlier thoughts: " + text);
    }
    reasoning.preserve_thinking = false;
    auto text = render(reasoning);
    Expect(Count(text, "THOUGHT1") == 0 && Count(text, "[/INST]No.") == 1 &&
               Count(text, current) == 1,
           "nemochonk leaves earlier thoughts out on request: " + text);
    reasoning.enabled = false;
    text = render(reasoning);
    Expect(Count(text, "THOUGHT1") == 0 && Count(text, "[/INST]No.") == 1,
           "nemochonk, thinking off: nothing of ours in their place: " + text);
    setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
    text = render(reasoning);
    unsetenv("SUPERROC_FORCE_THINK_OFF");
    Expect(Count(text, "THOUGHT1") == 0 &&
               Count(text, "[/INST][THINK][/THINK]No.") == 1,
           "nemochonk, forced off: an empty block in their place: " + text);
  }
  // A history cut to start with a reply: without a user message every reply is
  // of the current cycle and keeps its reasoning, the first one too.
  for (const auto profile : {tok::QwenChatTemplate::Profile::kQwen38Reasoning,
                             tok::QwenChatTemplate::Profile::kQwen4}) {
    Messages messages{Call("", "c1"), Result("RES1", "c1"), Call("", "c2"),
                      Result("RES2", "c2")};
    messages[0].thought = "THOUGHT1";
    messages[2].thought = "THOUGHT2";
    tok::ChatTemplateOptions dropped;
    dropped.preserve_thinking = false;
    std::string error;
    const auto text = tok::QwenChatTemplate::RenderForProfile(
        profile, messages, {}, dropped, &error);
    Expect(
        text && Count(*text, "THOUGHT1") == 1 && Count(*text, "THOUGHT2") == 1,
        "qwen keeps the reasoning of a first reply: " + text.value_or(error));
  }
  std::cout << (g_failures == 0 ? "PASS " : "FAILURES ")
            << (g_failures == 0 ? g_checks : g_failures) << " of " << g_checks
            << " checks, " << families.size() << " families\n";
  return g_failures == 0 ? 0 : 1;
}
