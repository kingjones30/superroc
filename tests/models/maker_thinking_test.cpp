// Every model runs with the thinking its maker recommends, and says truthfully
// what it runs with (src/core/maker_profile.hpp).
//
// The expected prompts are the makers' own templates run by jinja2
// (tests/fixtures/maker_thinking/generate.py), for every model of the table and
// every word a request can name. CPU only.

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/gemma4_messages.hpp"
#include "src/core/json.hpp"
#include "src/core/maker_profile.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/models/flint/flint_chat.hpp"
#include "src/models/gemma4/chat_template.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {
namespace tok = superroc::tokenization;
namespace json = superroc::json;
using superroc::AppliedThinking;
using superroc::ApplyThinking;
using superroc::MakerModel;
using superroc::MakerProfile;
using superroc::MakerProfileOf;
using superroc::ReasoningOptions;
using Messages = std::vector<tok::ChatMessage>;
using Tools = std::vector<tok::ChatTool>;

int g_failures = 0;
int g_checks = 0;

void Expect(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cout << "FAIL " << what << "\n";
  }
}

std::string ReadFile(const char* path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}

// Where two texts part, for the message of a failed check.
std::string Difference(const std::string& got, const std::string& want) {
  const auto at = static_cast<std::size_t>(
      std::ranges::mismatch(got, want).in1 - got.begin());
  const auto from = at < 60 ? 0 : at - 60;
  return "at byte " + std::to_string(at) + "\n  got  ..." +
         got.substr(from, 160) + "\n  want ..." +
         (from < want.size() ? want.substr(from, 160) : "");
}

// A request as the server settles it.
ReasoningOptions Settled(MakerModel model, const std::string& body,
                         ReasoningOptions server = {}) {
  ReasoningOptions wish;
  std::vector<std::string> notes;
  std::string error;
  Expect(superroc::ReadReasoningFields(json::parse(body),
                                       superroc::ReasoningFormat::kChat, &wish,
                                       &notes, &error),
         body + " is read: " + error);
  server.maker = &MakerProfileOf(model);
  superroc::ApplyReasoningDefaults(server, &wish);
  return wish;
}

std::string Effort(const std::string& word) {
  return R"({"reasoning_effort":")" + word + R"("})";
}

struct Model {
  std::string name;
  MakerModel model;
};
const std::vector<Model> kModels{
    {"qwen4", MakerModel::kQwen4},         {"venus", MakerModel::kAgentVenus},
    {"qwen38", MakerModel::kQwen38},       {"gemma31", MakerModel::kGemma4},
    {"glimmer15", MakerModel::kGlimmer15}, {"glimmer1", MakerModel::kGlimmer1},
    {"nemochonk", MakerModel::kNemoChonk}, {"inkling2", MakerModel::kInkling2},
    {"flint", MakerModel::kFlint}};

// The prompt of a request, by the model's own formatter.
std::string Prompt(MakerModel model, const Messages& messages,
                   const Tools& tools, const ReasoningOptions& reasoning) {
  // Of its tokenizer a Glimmer renderer reads the opening token only.
  static const std::vector<std::string> vocabulary{"<|im_start|>"};
  static const auto tokenizer = tok::QwenTokenizer::CreateFromVocabulary(
      vocabulary, {}, {{vocabulary[0], 0}});
  auto options =
      tok::ResolveChatOptions(MakerProfileOf(model), reasoning, false);
  options.current_date = "2026-12-19";
  std::string error;
  const auto text = [&]() -> std::optional<std::string> {
    using Profile = tok::QwenChatTemplate::Profile;
    switch (model) {
      case MakerModel::kQwen4:
      case MakerModel::kAgentVenus:
        return tok::QwenChatTemplate::RenderForProfile(
            Profile::kQwen4, messages, tools, options, &error);
      case MakerModel::kGemma4: {
        superroc::models::gemma4::chat::RenderOptions render;
        render.enable_thinking = options.enable_thinking;
        for (const auto& tool : tools)
          render.tools.push_back(json::parse(tool.definition_json));
        return superroc::models::gemma4::chat::RenderChat(
            superroc::server::ToGemmaMessages(messages), render, &error);
      }
      case MakerModel::kGlimmer15:
        return tok::Glimmer15Render(*tokenizer, messages, tools, options,
                                    &error);
      case MakerModel::kGlimmer1:
        return tok::GlimmerRender(*tokenizer, messages, tools, options, &error);
      case MakerModel::kNemoChonk:
        return tok::NemoChonkRender(messages, tools,
                                    tok::ResolveNemoChonkChatOptions(reasoning),
                                    &error);
      case MakerModel::kInkling2:
        return tok::Inkling2Render(messages, tools, options, &error);
      case MakerModel::kFlint:
        return tok::FlintRender(messages, tools, options, &error);
      default:
        return tok::QwenChatTemplate::RenderForProfile(
            Profile::kQwen38Reasoning, messages, tools, options, &error);
    }
  }();
  return text.value_or("no prompt: " + error);
}

Messages ReadMessages(const json::Value& list) {
  Messages out;
  for (const auto& item : list.items()) {
    const std::string role = item.member_str("role");
    out.emplace_back(role == "system"      ? tok::ChatRole::kSystem
                     : role == "user"      ? tok::ChatRole::kUser
                     : role == "assistant" ? tok::ChatRole::kAssistant
                                           : tok::ChatRole::kTool,
                     item.member_str("content"));
    out.back().tool_call_id = item.member_str("tool_call_id");
    if (const auto* calls = item.find("tool_calls")) {
      for (const auto& call : calls->items()) {
        const auto& function = *call.find("function");
        tok::ChatMessage::ToolCall made;
        made.id = call.member_str("id");
        made.name = function.member_str("name");
        for (const auto& [name, value] : function.find("arguments")->members())
          made.arguments.push_back(
              {name, value.is_string() ? value.str() : value.tojson(),
               value.is_string()});
        out.back().tool_calls.push_back(std::move(made));
      }
    }
  }
  return out;
}

// What each word becomes is what the maker's own template
// makes of it, in the prompt and in the earlier turns.
void TestPromptsAreTheMakers(const json::Value& goldens) {
  const auto& words = goldens.find("words")->items();
  tok::ChatTool tool;
  const auto& declared = *goldens.find("tool");
  const auto& function = *declared.find("function");
  tool.name = function.member_str("name");
  tool.description = function.member_str("description");
  // As the server hands a client's tool on: without spaces.
  tool.parameters_json = function.find("parameters")->dump();
  tool.definition_json = declared.dump();
  for (const auto& [name, model] : kModels) {
    const auto& golden = *goldens.find("models")->find(name);
    const auto& applied = golden.find("applied")->items();
    const auto& texts = golden.find("texts")->items();
    // Row 1 is "none". Without an off of the maker's it is row 0, nothing said.
    const std::size_t off = MakerProfileOf(model).can_turn_off ? 1 : 0;
    for (const auto& [title, chat] : golden.find("chats")->members()) {
      const Messages messages = ReadMessages(*chat.find("messages"));
      const Tools tools = chat.find("tools")->as_bool() ? Tools{tool} : Tools{};
      const auto check = [&](const std::string& what, std::size_t row,
                             const ReasoningOptions& reasoning) {
        const std::string& want =
            texts[chat.find("texts")->items()[row].as_size()].str();
        const auto got = Prompt(model, messages, tools, reasoning);
        Expect(got == want, name + ", " + title + ", " + what + ": " +
                                (got == want ? "" : Difference(got, want)));
        const std::string word =
            ApplyThinking(MakerProfileOf(model), reasoning).word;
        Expect(word == applied[row].str(),
               name + ", " + what + " reports " + word);
      };
      check("nothing said", 0, Settled(model, "{}"));
      for (std::size_t row = 1; row < words.size(); ++row) {
        // Flint: a wish to think opens the thought in the prompt (below).
        if (model == MakerModel::kFlint && row > 1)
          continue;
        check(words[row].str(), row == 1 ? off : row,
              Settled(model, Effort(words[row].str())));
      }
      // Every other way of saying off is the same.
      for (const std::string body :
           {R"({"chat_template_kwargs":{"enable_thinking":false}})",
            R"({"thinking":{"type":"disabled"}})",
            R"({"reasoning_budget_tokens":0})",
            R"({"chat_template_kwargs":{"enable_thinking":false,
                                        "reasoning_effort":"medium"}})"})
        check(body, off, Settled(model, body));
      ReasoningOptions server;
      server.enabled = false;
      check("a server that says off", off, Settled(model, "{}", server));
      server = {};
      server.budget_tokens = 0;
      check("a server that allows no thought", off,
            Settled(model, "{}", server));
      server = {};
      server.effort = superroc::ReasoningEffort::kLow;
      server.enabled = true;
      check("a server that says low", 3 - (model == MakerModel::kFlint ? 3 : 0),
            model == MakerModel::kFlint ? Settled(model, "{}")
                                        : Settled(model, "{}", server));
      // An off that has no effect leaves the server's level alone.
      if (off == 0 && model != MakerModel::kFlint) {
        check("off to a server that says low", 3,
              Settled(model, Effort("none"), server));
        server.enabled = false;
        check("a server that says off and low", 3,
              Settled(model, "{}", server));
        check("high to a server that says off", 5,
              Settled(model, Effort("high"), server));
      }
    }
  }
  // Flint opens its thought before nearly every question by itself. Where it is
  // asked to think the prompt opens it, which the maker's template never does.
  const Messages hello{{tok::ChatRole::kUser, "Hello"}};
  const auto plain =
      Prompt(MakerModel::kFlint, hello, {}, Settled(MakerModel::kFlint, "{}"));
  for (const std::string body : {Effort("low"), Effort("max")})
    Expect(Prompt(MakerModel::kFlint, hello, {},
                  Settled(MakerModel::kFlint, body)) == plain + "<think>",
           "Flint asked to think: the prompt opens the thought");
}

// Inkling's template takes numbers, Glimmer 1.0's any word.
void TestFreeLevels() {
  const auto line = [](MakerModel model, const std::string& strength) {
    const auto text = Prompt(
        model, {{tok::ChatRole::kUser, "Hello"}}, {},
        Settled(model, R"({"chat_template_kwargs":{"reasoning_strength":")" +
                           strength + R"("}})"));
    const std::string mark = model == MakerModel::kInkling2
                                 ? "Thinking effort level: "
                                 : "Reasoning strength: ";
    const auto from = text.find(mark) + mark.size();
    return text.substr(from, text.find_first_of("<\n", from) - from);
  };
  for (const auto& [sent, written] :
       std::map<std::string, std::string>{{"0.35", "0.35"},
                                          {"0.90", "0.9"},
                                          {"0.01", "0.01"},
                                          {"0.0", "0.9"},
                                          {"none", "0.9"},
                                          {"minimal", "0.1"},
                                          {"high", "0.9"},
                                          {"1.5", "0.9"},
                                          {"nonsense", "0.9"}})
    Expect(line(MakerModel::kInkling2, sent) == written,
           "Inkling " + sent + " writes " + line(MakerModel::kInkling2, sent));
  Expect(line(MakerModel::kGlimmer1, "very low") == "very low.",
         "Glimmer 1.0 writes a word of the client's own");
  Expect(line(MakerModel::kGlimmer15, "very low") == "512.",
         "Glimmer 1.5 has no such word and stays at its default");
}

// The whole table: a word the maker has is that word, any other one
// is the nearest he has, and the higher of two that are as near.
void TestNearestLevel() {
  for (const MakerProfile& maker : superroc::MakerProfiles()) {
    const std::string name(maker.name);
    if (maker.Levels().empty()) {
      Expect(superroc::NearestLevel(maker, "high") == nullptr,
             name + " has no levels");
      continue;
    }
    Expect(superroc::NearestLevel(maker, "nonsense") == nullptr,
           name + ": no level for a word that is none");
    Expect(maker.Level(maker.standard) != nullptr,
           name + ": the default is one of the levels");
    const auto& words = superroc::kReasoningWords;
    const auto place = [&](std::string_view word) {
      return static_cast<int>(std::ranges::find(words, word) - words.begin());
    };
    int before = -1;
    for (const auto& level : maker.Levels()) {
      Expect(place(level.word) > before && place(level.word) < 7,
             name + ": the levels stand weakest first");
      before = place(level.word);
    }
    for (const std::string_view word : words) {
      const auto* got = superroc::NearestLevel(maker, word);
      if (word == maker.own_mapping.word) {
        Expect(got->word == maker.own_mapping.written,
               name + " maps " + std::string(word) + " himself");
        continue;
      }
      if (maker.Level(word) != nullptr) {
        Expect(got->word == word, name + " has " + std::string(word));
        continue;
      }
      for (const auto& level : maker.Levels()) {
        const int far = std::abs(place(level.word) - place(word));
        const int near = std::abs(place(got->word) - place(word));
        Expect(near < far ||
                   (near == far && place(got->word) >= place(level.word)),
               name + ", " + std::string(word) + " becomes " +
                   std::string(got->word));
      }
    }
  }
}

// Models that start below their maker's default: only where nobody names a
// level, never above the default, and a request for off changes nothing.
void TestStartLevel() {
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  int lowered = 0;
  for (const MakerProfile& maker : superroc::MakerProfiles()) {
    const std::string name(maker.name);
    ReasoningOptions server;
    server.maker = &maker;
    superroc::TakeStartLevel(&server);
    if (maker.start.empty()) {
      Expect(!server.effort && !server.reasoning_strength,
             name + ": the maker's default counts");
      continue;
    }
    ++lowered;
    Expect(maker.Level(maker.start) != nullptr &&
               maker.Level(maker.start) < maker.Level(maker.standard),
           name + ": the start level is one of its levels, below the default");
    const auto applied = [&](ReasoningOptions request) {
      superroc::ApplyReasoningDefaults(server, &request);
      return ApplyThinking(maker, request).word;
    };
    Expect(applied({}) == maker.start, name + ": nothing said");
    Expect(applied({.enabled = true}) == maker.start, name + ": on");
    Expect(applied({.enabled = false}) == maker.start, name + ": off");
    Expect(applied({.effort = superroc::ReasoningEffort::kHigh}) == "high",
           name + ": a request's level wins");
    ReasoningOptions flags;
    flags.maker = &maker;
    flags.effort = superroc::ReasoningEffort::kMedium;
    superroc::TakeStartLevel(&flags);
    Expect(flags.effort == superroc::ReasoningEffort::kMedium,
           name + ": the server's own flag wins");
  }
  Expect(lowered == 3, "Muse Glimmer 1.5 and 1.0 and Inkling 2 Mini");
}

// The models whose maker has no off are never told to
// answer without a thought, and nothing in their prompt closes one.
void TestNoClosedThought() {
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  int without_off = 0;
  for (const MakerProfile& maker : superroc::MakerProfiles()) {
    if (maker.can_turn_off || maker.model == MakerModel::kNeverThinks)
      continue;
    ++without_off;
    const auto options = Settled(maker.model, Effort("none"));
    const AppliedThinking applied = ApplyThinking(maker, options);
    Expect(!applied.off && !options.enabled && !options.budget_tokens,
           std::string(maker.name) + " is not turned off");
    Expect(applied.word == maker.standard,
           std::string(maker.name) + " runs as its maker recommends");
    const auto nothing =
        Settled(maker.model, R"({"reasoning_budget_tokens":0})");
    Expect(!nothing.enabled && !nothing.budget_tokens,
           std::string(maker.name) + ": a limit of 0 is off as well");
    // A limit above 0 is the user's own.
    Expect(Settled(maker.model, R"({"reasoning_budget_tokens":50})")
                   .budget_tokens == 50U,
           std::string(maker.name) + ": a limit above 0 stays");
    ReasoningOptions server;
    server.budget_tokens = 900;
    Expect(Settled(maker.model, Effort("none"), server).budget_tokens == 900U,
           std::string(maker.name) + ": so does the server's");
  }
  Expect(without_off == 7, "seven rows without an off");
}

// SUPERROC_FORCE_THINK_OFF=1 closes the thought again, in the prompt and in the
// earlier turns, for the models that had it, and changes no other request.
void TestForcedOff() {
  const Messages first{{tok::ChatRole::kUser, "Hello"}};
  const Messages second{{tok::ChatRole::kUser, "Hello"},
                        {tok::ChatRole::kAssistant, "Hi."},
                        {tok::ChatRole::kUser, "And now?"}};
  tok::ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Weather";
  tool.parameters_json = R"({"type":"object"})";
  tool.definition_json =
      R"({"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object"}}})";
  struct Case {
    MakerModel model;
    std::string closed;  // the thought that the engine closes
    bool in_the_prompt;  // of the first turn, not only of the runner
    Tools tools;
  };
  const std::vector<Case> cases{
      {MakerModel::kGlimmer1,
       std::string(tok::kGlimmerClosedThought),
       true,
       {tool}},
      {MakerModel::kGlimmer15,
       std::string(tok::kGlimmerClosedThought),
       true,
       {tool}},
      {MakerModel::kNemoChonk, "[THINK][/THINK]", false, {}},
      {MakerModel::kInkling2,
       std::string(tok::kInkling2ClosedThought),
       true,
       {tool}},
      {MakerModel::kFlint,
       "<think>" + std::string(tok::kClosedThought) + "</think>",
       true,
       {}}};
  for (const auto& test : cases) {
    const std::string name(MakerProfileOf(test.model).name);
    const auto plain = [&](const Messages& messages) {
      return Prompt(test.model, messages, test.tools,
                    Settled(test.model, "{}"));
    };
    const auto off = [&](const Messages& messages) {
      return Prompt(test.model, messages, test.tools,
                    Settled(test.model, Effort("none")));
    };
    const auto high = [&] {
      return Prompt(test.model, second, test.tools,
                    Settled(test.model, Effort("high")));
    };
    setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
    const std::string before[] = {plain(first), plain(second), high()};
    for (const auto& text : {off(first), off(second)})
      Expect(text.find(test.closed) == std::string::npos,
             name + ": no closed thought of ours in the prompt");
    setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
    Expect(ApplyThinking(MakerProfileOf(test.model),
                         Settled(test.model, Effort("none")))
                   .word == "off",
           name + " forced off reports off");
    Expect((off(first).find(test.closed) != std::string::npos) ==
               test.in_the_prompt,
           name + " forced off closes the thought");
    const auto later = off(second);
    Expect(later.find(test.closed) < later.find("Hi."),
           name + " forced off keeps it in the earlier turn");
    const std::string after[] = {plain(first), plain(second), high()};
    for (int i = 0; i < 3; ++i)
      Expect(before[i] == after[i],
             name + ": the switch changes nothing for a request that thinks");
    setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  }
}

// The header, and one line of the log where it differs.
void TestHeaderAndNote() {
  struct Case {
    MakerModel model;
    std::string body;
    std::string header;
    std::string note;  // a part of it; empty for no line at all
  };
  const auto kwargs = [](const std::string& strength) {
    return R"({"chat_template_kwargs":{"reasoning_strength":")" + strength +
           R"("}})";
  };
  const std::vector<Case> cases{
      {MakerModel::kGlimmer15, "{}", "applied=xhigh; asked=-; source=maker",
       ""},
      {MakerModel::kGlimmer15, Effort("high"),
       "applied=high; asked=high; source=request", ""},
      {MakerModel::kGlimmer15, Effort("none"),
       "applied=xhigh; asked=off; source=maker", "always thinks"},
      {MakerModel::kGlimmer15, Effort("max"),
       "applied=xhigh; asked=max; source=request", "low, medium, high, xhigh"},
      {MakerModel::kGlimmer15, R"({"reasoning_budget_tokens":0})",
       "applied=xhigh; asked=off; source=maker", "nothing changes"},
      {MakerModel::kGlimmer15,
       R"({"chat_template_kwargs":{"enable_thinking":true}})",
       "applied=xhigh; asked=on; source=request", ""},
      {MakerModel::kFlint, Effort("none"),
       "applied=model; asked=off; source=maker", "nothing changes"},
      {MakerModel::kFlint, Effort("high"),
       "applied=on; asked=high; source=request", "no levels"},
      {MakerModel::kQwen4, Effort("none"),
       "applied=off; asked=off; source=request", ""},
      {MakerModel::kQwen4, Effort("medium"),
       "applied=high; asked=medium; source=request", "so it runs at 'high'"},
      {MakerModel::kAgentVenus, "{}", "applied=xhigh; asked=-; source=maker",
       ""},
      {MakerModel::kGemma4, "{}", "applied=off; asked=-; source=maker", ""},
      {MakerModel::kGemma4, Effort("low"),
       "applied=on; asked=low; source=request", "no levels"},
      {MakerModel::kInkling2, Effort("none"),
       "applied=high; asked=off; source=maker", "always thinks"},
      {MakerModel::kInkling2, kwargs("0.35"),
       "applied=0.35; asked=0.35; source=request", ""},
      {MakerModel::kGlimmer1, kwargs("a\\r\\nb c"),
       "applied=a??b?c; asked=a??b?c; source=request", ""},
      {MakerModel::kNeverThinks, Effort("high"),
       "applied=off; asked=high; source=request", "does not think"},
  };
  for (const auto& test : cases) {
    const auto options = Settled(test.model, test.body);
    const std::string what =
        std::string(MakerProfileOf(test.model).name) + " " + test.body;
    Expect(superroc::ThinkingHeader(options) == test.header,
           what + ": " + superroc::ThinkingHeader(options));
    const auto note = superroc::ThinkingNote(options);
    Expect(test.note.empty() ? note.empty()
                             : note.find(test.note) != std::string::npos,
           what + ", the log says: " + note);
  }
  ReasoningOptions server;
  server.effort = superroc::ReasoningEffort::kLow;
  server.enabled = true;
  Expect(superroc::ThinkingHeader(Settled(MakerModel::kQwen38, "{}", server)) ==
             "applied=low; asked=low; source=server",
         "the operator's level names the server");
  Expect(superroc::ThinkingHeader(
             Settled(MakerModel::kQwen38, Effort("xhigh"), server)) ==
             "applied=xhigh; asked=xhigh; source=request",
         "a request wins over the operator");
  Expect(superroc::ThinkingHeader(Settled(MakerModel::kInkling2, "{}"), true) ==
             "applied=off; asked=-; source=maker",
         "a required format starts the reply");
}

// Settling twice says the same as settling once, so a request can pass through
// a team or a second endpoint.
void TestSettledStays() {
  for (const MakerProfile& maker : superroc::MakerProfiles()) {
    for (const std::string word :
         {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
      auto once = Settled(maker.model, Effort(word));
      auto twice = once;
      superroc::SettleThinking(&twice);
      Expect(
          ApplyThinking(maker, once).word == ApplyThinking(maker, twice).word &&
              once.enabled == twice.enabled,
          std::string(maker.name) + ", " + word + ", settled twice");
    }
  }
}

// The table that users read is the table that the server follows.
void TestDocs(const std::string& docs) {
  Expect(!docs.empty(), "docs/SERVER.md is readable");
  for (const MakerProfile& maker : superroc::MakerProfiles()) {
    const auto row = superroc::MakerTableRow(maker);
    Expect(docs.find("\n" + row + "\n") != std::string::npos,
           "docs/SERVER.md lacks the row\n" + row);
  }
}

}  // namespace

int main() {
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  const json::Value goldens = json::parse(ReadFile(SUPERROC_MAKER_THINKING));
  TestPromptsAreTheMakers(goldens);
  TestFreeLevels();
  TestNearestLevel();
  TestStartLevel();
  TestNoClosedThought();
  TestForcedOff();
  TestHeaderAndNote();
  TestSettledStays();
  TestDocs(ReadFile(SUPERROC_SERVER_DOCS));
  std::cout << g_checks << " checks, " << g_failures << " failed\n";
  return g_failures == 0 ? 0 : 1;
}
