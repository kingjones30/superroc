// The snapshot of a Glimmer prompt has to be a prefix of the next turn's
// prompt, or the next turn reads the conversation again: with and without
// thinking, after a call, after an answer, and when the client goes on with a
// message of the user because it dropped the reply. Runs with a small
// vocabulary; with GLIMMER15_GGUF also with the vocabulary of that file.

#include "src/cli/serve/glimmer_prompt.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

namespace tok = superroc::tokenization;
using superroc::server::ChatRequest;
using tok::ChatMessage;
using tok::ChatRole;

int failures = 0;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    ++failures;
  }
}

// Bytes, the control tokens and the recipients in one piece with their equals
// sign, as the model's own vocabulary has them.
std::unique_ptr<tok::QwenTokenizer> SmallVocabulary() {
  std::vector<std::string> tokens;
  for (int byte = 33; byte < 127; ++byte)
    tokens.emplace_back(1, static_cast<char>(byte));
  tokens.emplace_back("\xC4\xA0");  // the space
  tokens.emplace_back("\xC4\x8A");  // the line break
  std::vector<std::string> merges{"\xC4\xA0 t", "\xC4\xA0t o"};
  tokens.insert(tokens.end(), {"\xC4\xA0t", "\xC4\xA0to"});
  for (const std::string word :
       {"assistant", "system", "tool", "user", "=user", "=self", "=get"}) {
    for (std::size_t end = 1; end < word.size(); ++end) {
      merges.push_back(word.substr(0, end) + " " + word[end]);
      tokens.push_back(word.substr(0, end + 1));
    }
  }
  std::unordered_map<std::string, tok::TokenId> special;
  for (const std::string name :
       {"<|im_start|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"}) {
    special[name] = static_cast<tok::TokenId>(tokens.size());
    tokens.push_back(name);
  }
  return tok::QwenTokenizer::CreateFromVocabulary(tokens, merges, special);
}

// `as_generated`: earlier turns keep the closed thought in front of them.
void CheckNextTurnKeepsThePrompt(const tok::QwenTokenizer& tokenizer,
                                 const std::string& vocabulary,
                                 bool as_generated) {
  setenv("SUPERROC_FORCE_THINK_OFF", as_generated ? "1" : "0", 1);
  using Choice = ChatRequest::ToolChoice;
  struct Tools {
    std::string name;
    bool offered;
    Choice choice;
  };
  for (const bool template_15 : {false, true}) {
    for (const bool thinking : {true, false}) {
      for (const auto& [tools, offered, choice] :
           {Tools{"no tools", false, Choice::kAuto},
            Tools{"tools", true, Choice::kAuto},
            Tools{"a call required", true, Choice::kRequired},
            Tools{"no call allowed", true, Choice::kNone}}) {
        const bool may_call = offered && choice != Choice::kNone;
        ChatRequest request;
        request.reasoning.enabled = thinking;
        request.tool_choice = choice;
        if (offered)
          request.tools.push_back({.name = "get_weather",
                                   .description = "Weather of a city",
                                   .parameters_json = R"({"type":"object"})"});
        const auto prompt = [&](const std::vector<ChatMessage>& messages) {
          request.messages = messages;
          tok::ChatTemplateOptions options;
          options.current_date = "2026-12-19";
          options.enable_thinking = thinking;
          const auto shown = std::span<const tok::ChatTool>(request.tools)
                                 .first(may_call ? 1 : 0);
          auto tokens = template_15 ? tok::Glimmer15RenderAndTokenize(
                                          tokenizer, messages, shown, options)
                                    : tok::GlimmerRenderAndTokenize(
                                          tokenizer, messages, shown, options);
          return superroc::server::GlimmerPreparedPrompt(
              tokenizer, request, !thinking,
              tokens.value_or(std::vector<tok::TokenId>{}));
        };
        const std::vector<ChatMessage> first{
            ChatMessage(ChatRole::kUser, "Weather in Paris?")};
        const auto saved = prompt(first);
        const auto shares = [&](const std::vector<ChatMessage>& turn) {
          auto messages = first;
          messages.insert(messages.end(), turn.begin(), turn.end());
          const auto next = prompt(messages).tokens;
          return static_cast<std::size_t>(
              std::ranges::mismatch(saved.tokens, next).in1 -
              saved.tokens.begin());
        };
        ChatMessage reply(ChatRole::kAssistant, may_call ? "" : "It rains.");
        ChatMessage after(may_call ? ChatRole::kTool : ChatRole::kUser, "Rain");
        if (may_call) {
          reply.tool_calls.push_back({.id = "1",
                                      .name = "get_weather",
                                      .arguments = {{"city", "Paris", true}}});
          after.tool_call_id = "1";
        }
        const auto kept = saved.cache_prefix_tokens == 0
                              ? saved.tokens.size()
                              : saved.cache_prefix_tokens;
        const auto same = shares({reply, after});
        const std::string what =
            vocabulary + (template_15 ? " 1.5" : " 1.0") +
            (thinking ? ", thinking, " : ", no thinking, ") + tools +
            (as_generated ? ", as generated" : "");
        if (as_generated && !thinking && may_call) {
          Expect(!saved.tokens.empty() && kept <= same &&
                     same == saved.tokens.size(),
                 what + ": the next turn shares " + std::to_string(same) +
                     " of " + std::to_string(saved.tokens.size()) + " tokens");
        } else {
          // The word "assistant", and " to" of a header, are shared too.
          Expect(!saved.tokens.empty() && kept <= same && same - kept <= 2,
                 what + ": the snapshot at " + std::to_string(kept) + " of " +
                     std::to_string(saved.tokens.size()) +
                     " tokens, the next turn shares " + std::to_string(same));
        }
        if (saved.cache_prefix_tokens != 0) {
          const auto dropped =
              shares({ChatMessage(ChatRole::kUser, "And in Rome?")});
          Expect(kept <= dropped, what + ": the snapshot at " +
                                      std::to_string(kept) +
                                      ", a turn without the reply shares " +
                                      std::to_string(dropped));
        }
        Expect((saved.cache_prefix_tokens != 0) == (!thinking && may_call),
               what + ": a snapshot in front of the reply's part");
      }
    }
  }
}

}  // namespace

int main() {
  const auto small = SmallVocabulary();
  Expect(small != nullptr, "the small vocabulary loads");
  for (const bool as_generated : {false, true}) {
    if (small)
      CheckNextTurnKeepsThePrompt(*small, "small vocabulary,", as_generated);
  }
  if (const char* path = std::getenv("GLIMMER15_GGUF")) {
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenFile(path, &error);
    const auto tokenizer =
        reader ? tok::QwenTokenizer::CreateFromGguf(*reader, &error) : nullptr;
    Expect(tokenizer != nullptr, "GLIMMER15_GGUF: " + error);
    for (const bool as_generated : {false, true}) {
      if (tokenizer)
        CheckNextTurnKeepsThePrompt(*tokenizer, "file,", as_generated);
    }
  }
  if (failures == 0)
    std::cout << "glimmer_prompt_test passed\n";
  return failures == 0 ? 0 : 1;
}
