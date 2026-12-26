// Glimmer thinking off + reasoning budget unit checks (F2-F5).
// F2: thinking off renders the to=user answer header and changes nothing else
// of the prompt, thinking on leaves the render unchanged;
// ResolveQwenChatOptions carries the request's enable_thinking switch.
// F3: BuildReasoningBudget over the Glimmer tags yields a budget whose forced
// sequence is <|eom|> followed by the to=user answer header token ids, and the
// sampler emits exactly that sequence, after which answer tokens follow.
// F5: with tools offered, thinking off ends the prompt with an empty thought
// and "<|start|>assistant" (no prefilled recipient).
// G8: the grammar of such a reply lets the model pick the user or a tool.
// CPU only. Opens GLIMMER15_GGUF (1.5 render + budget tokenizer); the 1.0
// render check runs when GLIMMER_GGUF is also set. Exit 0 pass, 1 fail,
// 77 skipped (GLIMMER15_GGUF unset or unreadable).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/reasoning_tags.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/core/sampling.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/models/effort_levels_check.hpp"

namespace {

constexpr const char* kOffToolsTail =
    "<|start|>assistant to=self<|message|><|eom|><|start|>assistant";

namespace tok = superroc::tokenization;
using superroc::server::TextDecodeSelection;
using superroc::server::TextExecutionPlan;
using superroc::server::TextExecutionPlanKind;
using superroc::server::TextModelRunner;
using superroc::server::TextPrefillStep;
using superroc::server::TextRunnerDescriptor;
using superroc::server::TextRunnerResourceClaim;
using superroc::server::TextRunnerState;
using superroc::server::TextRunnerToken;

int fails = 0;

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL glimmer_thinking_test: " << msg << "\n";
    ++fails;
  } else {
    std::cout << "PASS " << msg << "\n";
  }
}

bool EndsWith(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() &&
         text.substr(text.size() - suffix.size()) == suffix;
}

class ThinkingState final : public TextRunnerState {
public:
  void Invalidate() noexcept override {}
};

// Minimal runner over the real tokenizer: what a budget and the grammar of a
// reply need is real.
class ThinkingRunner final : public TextModelRunner {
public:
  explicit ThinkingRunner(const tok::QwenTokenizer& tokenizer)
      : tokenizer_(&tokenizer) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "glimmer-thinking-test",
        .state_abi = "glimmer-thinking-v1",
        .max_context = 32768,
        .capabilities = {},
        .persistence = std::nullopt,
    };
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {};
  }
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }
  [[nodiscard]] TextRunnerToken TokenizeOne(std::string_view text) const {
    tok::TokenizerOptions options;
    options.add_bos = false;
    options.add_eos = false;
    options.parse_special_tokens = true;
    const auto ids = tokenizer_->Encode(text, options);
    return ids.empty() ? 0 : ids.front();
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    tok::TokenizerOptions options;
    options.add_bos = false;
    options.add_eos = false;
    options.parse_special_tokens = true;
    const auto ids = tokenizer_->Encode(text, options);
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    const auto ids = tokenizer_->Encode(text, {.parse_special_tokens = false});
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return superroc::server::GlimmerReasoningTags();
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
  }
  [[nodiscard]] bool MuseChannelParse() const override { return true; }
  [[nodiscard]] bool CommentaryChannel() const override { return true; }
  [[nodiscard]] superroc::server::TextGenerationBackend::InitialOutputState
  InitialOutputState(
      const superroc::server::ChatRequest& request) const override {
    using State = superroc::server::TextGenerationBackend::InitialOutputState;
    return request.reasoning.enabled.value_or(true) ? State::kReasoning
                                                    : State::kContent;
  }
  [[nodiscard]] std::shared_ptr<const superroc::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const superroc::sampling::ConstraintVocabulary>(
        VocabularySize(), [this](std::uint32_t id) {
          return superroc::sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id), tokenizer_->IsStopToken(id)};
        });
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const superroc::server::ChatRequest&) const override {
    return std::nullopt;
  }
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<ThinkingState>();
  }
  [[nodiscard]] TextPrefillStep Prefill(TextRunnerState&,
                                        std::span<const TextRunnerToken>,
                                        std::size_t,
                                        std::size_t) const override {
    return {};
  }
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState&, superroc::sampling::SamplerState&) const override {
    return {};
  }
  void Advance(TextRunnerState&, TextRunnerToken) const override {}
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState&) const override {
    return 0;
  }

private:
  const tok::QwenTokenizer* tokenizer_;
};

void CheckGlimmer15Render(const tok::QwenTokenizer& tokenizer) {
  std::vector<tok::ChatMessage> messages;
  messages.push_back(tok::ChatMessage(
      tok::ChatRole::kUser, "What is 17*23? Reply with the number only."));
  const std::span<const tok::ChatMessage> msgs(messages.data(),
                                               messages.size());
  const std::span<const tok::ChatTool> no_tools;

  tok::ChatTemplateOptions on;
  on.current_date = "2026-12-19";
  on.reasoning_effort = tok::QwenReasoningEffort::kXHigh;
  std::string error;
  const auto on_rendered =
      tok::Glimmer15Render(tokenizer, msgs, no_tools, on, &error);
  Expect(on_rendered.has_value(), "1.5 thinking-on render");
  if (on_rendered.has_value()) {
    Expect(EndsWith(*on_rendered, "<|start|>assistant"),
           "1.5 thinking-on generation prompt unchanged");
    Expect(on_rendered->find("Reasoning strength: 512.") != std::string::npos,
           "1.5 thinking-on strength default 512");
  }

  tok::ChatTemplateOptions off = on;
  off.enable_thinking = false;
  // Tokenized off prompt tail equals the answer header tokens.
  const auto off_tokens =
      tok::Glimmer15RenderAndTokenize(tokenizer, msgs, no_tools, off, &error);
  Expect(off_tokens.has_value(), "1.5 thinking-off tokenize");
  tok::TokenizerOptions encode_options;
  encode_options.add_bos = false;
  encode_options.parse_special_tokens = true;
  if (off_tokens.has_value()) {
    const auto header_ids = tokenizer.Encode(
        "<|start|>assistant to=user<|message|>", encode_options);
    const bool fits = header_ids.size() <= off_tokens->size();
    const std::vector<tok::TokenId> tail(
        fits
            ? off_tokens->end() - static_cast<std::ptrdiff_t>(header_ids.size())
            : off_tokens->end(),
        off_tokens->end());
    Expect(fits && tail == header_ids && !header_ids.empty(),
           "1.5 thinking-off token tail is the answer header");
  }

  // Tokenized on prompt ends with the generation prompt <|start|>assistant.
  const auto on_tokens =
      tok::Glimmer15RenderAndTokenize(tokenizer, msgs, no_tools, on, &error);
  Expect(on_tokens.has_value(), "1.5 thinking-on tokenize");
  if (on_tokens.has_value()) {
    const auto prompt_ids =
        tokenizer.Encode("<|start|>assistant", encode_options);
    const bool fits = prompt_ids.size() <= on_tokens->size();
    const std::vector<tok::TokenId> tail(
        fits ? on_tokens->end() - static_cast<std::ptrdiff_t>(prompt_ids.size())
             : on_tokens->end(),
        on_tokens->end());
    Expect(fits && tail == prompt_ids && !prompt_ids.empty(),
           "1.5 thinking-on token tail is <|start|>assistant");
  }
}

// The levels listed for clients are the prompts a request can get. The 1.0
// render reads nothing from the tokenizer but the opening token, so both
// templates are checked with either file.
void CheckEffortLevels(const tok::QwenTokenizer& tokenizer) {
  const std::vector<tok::ChatMessage> messages{
      tok::ChatMessage(tok::ChatRole::kUser, "Hello")};
  for (const bool template_15 : {false, true}) {
    const std::string wrong = superroc::testing::CheckEffortLevels(
        tok::GlimmerReasoningEffortLevels(template_15),
        [&](superroc::ReasoningEffort effort) {
          auto options = tok::ResolveQwenChatOptions({.effort = effort});
          options.current_date = "2026-12-19";
          return template_15
                     ? tok::Glimmer15Render(tokenizer, messages, {}, options)
                     : tok::GlimmerRender(tokenizer, messages, {}, options);
        });
    Expect(wrong.empty(), std::string(template_15 ? "1.5" : "1.0") +
                              " effort levels " + wrong);
  }
}

// Thinking off has one prompt, whatever level the request or the server names:
// that of a chat without a wish, but for its end. So a chat that names no level
// finds its stored conversation when it turns thinking off.
void CheckOffPrompt(const tok::QwenTokenizer& tokenizer) {
  const std::vector<tok::ChatMessage> messages{
      tok::ChatMessage(tok::ChatRole::kSystem, "Be brief."),
      tok::ChatMessage(tok::ChatRole::kUser, "Hello")};
  const auto wish = [](const std::string& body) {
    superroc::ReasoningOptions options;
    std::vector<std::string> notes;
    std::string error;
    Expect(superroc::ReadReasoningFields(superroc::json::parse(body),
                                         superroc::ReasoningFormat::kChat,
                                         &options, &notes, &error),
           "the request " + body + " is read: " + error);
    return options;
  };
  for (const bool template_15 : {false, true}) {
    const auto prompt = [&](superroc::ReasoningOptions request,
                            const superroc::ReasoningOptions& server) {
      superroc::ApplyReasoningDefaults(server, &request);
      auto options = tok::ResolveQwenChatOptions(request);
      options.current_date = "2026-12-19";
      return (template_15
                  ? tok::Glimmer15Render(tokenizer, messages, {}, options)
                  : tok::GlimmerRender(tokenizer, messages, {}, options))
          .value_or("");
    };
    const auto plain = prompt(wish("{}"), {});
    superroc::ReasoningOptions low, strength;
    low.effort = superroc::ReasoningEffort::kLow;
    strength.reasoning_strength = "low";
    for (const auto& server : {superroc::ReasoningOptions{}, low, strength}) {
      for (const std::string body :
           {R"({"chat_template_kwargs":{"enable_thinking":false}})",
            R"({"chat_template_kwargs":{"enable_thinking":false,
                                        "reasoning_effort":"low"}})",
            R"({"chat_template_kwargs":{"enable_thinking":false,
                                        "reasoning_strength":"low"}})",
            R"({"thinking":{"type":"disabled"},"reasoning_effort":"medium"})",
            R"({"reasoning_effort":"none"})"}) {
        Expect(!plain.empty() &&
                   prompt(wish(body), server) == plain + " to=user<|message|>",
               std::string(template_15 ? "1.5" : "1.0") +
                   " thinking off has one prompt, server " +
                   (server.effort               ? "effort"
                    : server.reasoning_strength ? "strength"
                                                : "without a level") +
                   ": " + body);
      }
    }
  }
}

void CheckGlimmer10Render(const tok::QwenTokenizer& tokenizer) {
  std::vector<tok::ChatMessage> messages;
  messages.push_back(tok::ChatMessage(tok::ChatRole::kUser, "Hello"));
  const std::span<const tok::ChatMessage> msgs(messages.data(),
                                               messages.size());
  const std::span<const tok::ChatTool> no_tools;
  tok::ChatTemplateOptions on;
  on.current_date = "2026-12-19";
  std::string error;
  const auto on_rendered =
      tok::GlimmerRender(tokenizer, msgs, no_tools, on, &error);
  Expect(on_rendered.has_value(), "1.0 thinking-on render");
  if (on_rendered.has_value()) {
    Expect(EndsWith(*on_rendered, "<|start|>assistant"),
           "1.0 thinking-on generation prompt unchanged");
    Expect(on_rendered->find("Reasoning strength: high.") != std::string::npos,
           "1.0 thinking-on strength default high");
  }
  tok::ChatTemplateOptions off = on;
  off.enable_thinking = false;
  const auto off_rendered =
      tok::GlimmerRender(tokenizer, msgs, no_tools, off, &error);
  Expect(off_rendered.has_value(), "1.0 thinking-off render");
  if (on_rendered.has_value() && off_rendered.has_value()) {
    Expect(EndsWith(*off_rendered, "<|start|>assistant to=user<|message|>"),
           "1.0 thinking-off generation prompt is the answer header");
    Expect(*off_rendered == *on_rendered + " to=user<|message|>",
           "1.0 thinking off changes the end of the prompt only");
  }
}

void CheckBudget(const tok::QwenTokenizer& tokenizer) {
  std::vector<tok::ChatMessage> messages;
  messages.push_back(tok::ChatMessage(
      tok::ChatRole::kUser, "What is 17*23? Reply with the number only."));
  const std::span<const tok::ChatMessage> msgs(messages.data(),
                                               messages.size());
  const std::span<const tok::ChatTool> no_tools;
  tok::ChatTemplateOptions on;
  on.current_date = "2026-12-19";
  std::string error;
  const auto prompt =
      tok::Glimmer15RenderAndTokenize(tokenizer, msgs, no_tools, on, &error);
  Expect(prompt.has_value(), "budget: prompt render");
  if (!prompt.has_value()) {
    return;
  }

  ThinkingRunner runner(tokenizer);
  tok::TokenizerOptions encode_options;
  encode_options.add_bos = false;
  encode_options.parse_special_tokens = true;

  const auto forced_ids = tokenizer.Encode(
      "<|eom|><|start|>assistant to=user<|message|>", encode_options);
  const auto ends_ids = tokenizer.Encode("<|eom|>", encode_options);
  Expect(ends_ids.size() == 1, "budget: <|eom|> is one token");
  Expect(forced_ids.size() >= 5 && forced_ids.front() == ends_ids.front(),
         "budget: forced tag starts with <|eom|>");
  const auto start_ids =
      tokenizer.Encode(tok::kGlimmerReasoningStart, encode_options);
  Expect(start_ids.size() > 1 &&
             tokenizer.Decode(start_ids) == tok::kGlimmerReasoningStart,
         "budget: the opener is the whole header of a message to itself");
  Expect(runner.TokenizeOne(tok::kGlimmerReasoningEnd) == ends_ids.front(),
         "budget: end tag tokenizes to <|eom|>");

  const auto budget = runner.BuildReasoningBudget(64, *prompt);
  Expect(budget != nullptr, "budget: BuildReasoningBudget armed");
  if (budget == nullptr) {
    return;
  }
  Expect(budget->tokens == 64, "budget: 64 tokens");
  Expect(budget->forced == forced_ids,
         "budget: forced sequence is <|eom|> + to=user answer header ids");
  Expect(budget->ends == ends_ids,
         "budget: natural end is the <|eom|> token id");
  Expect(budget->prompt.empty() && budget->opening.waits() &&
             budget->opening.tokens == start_ids && budget->opening.header,
         "budget: the prompt leaves the recipient to the model");

  // A non-end, complete-UTF-8 token for counting.
  const auto filler = runner.Tokenize(" a");
  Expect(!filler.empty(), "budget: filler token");
  if (filler.empty()) {
    return;
  }
  const auto filler_id =
      static_cast<superroc::sampling::TokenId>(filler.front());
  Expect(
      budget->partial_utf8 != nullptr &&
          static_cast<std::size_t>(filler_id) < budget->partial_utf8->size() &&
          !(*budget->partial_utf8)[filler_id] && filler_id != ends_ids.front(),
      "budget: filler token is complete UTF-8 and not an end");

  // Spent budget: 64 reasoning tokens then the forced sequence, then answer.
  superroc::sampling::SamplingConfig config;
  config.reasoning_budget = budget;
  superroc::sampling::SamplerState sampler(config);
  sampler.Accept(start_ids);
  std::size_t premature = 0;
  for (std::size_t i = 0; i + 1 < 64; ++i) {
    if (sampler.ForcedToken().has_value()) {
      ++premature;
    }
    sampler.Accept(filler_id);
  }
  Expect(premature == 0, "budget: nothing forced before the budget is spent");
  Expect(!sampler.ForcedToken().has_value(),
         "budget: 63 tokens leave one reasoning token");
  sampler.Accept(filler_id);
  std::vector<superroc::sampling::TokenId> emitted;
  for (std::size_t guard = 0; guard < forced_ids.size() + 4; ++guard) {
    const auto forced = sampler.ForcedToken();
    if (!forced.has_value()) {
      break;
    }
    emitted.push_back(*forced);
    sampler.Accept(*forced);
  }
  Expect(emitted == forced_ids,
         "budget: sampler forces <|eom|> + to=user answer header in order");
  Expect(!sampler.ForcedToken().has_value(),
         "budget: forced sequence ends and the answer follows");
  sampler.Accept(filler_id);
  Expect(!sampler.ForcedToken().has_value(),
         "budget: later answer tokens are never forced");
  sampler.Accept(tokenizer.Encode("<|eom|><|start|>assistant", encode_options));
  sampler.Accept(tokenizer.Encode(" to", encode_options));
  const auto user_ids = tokenizer.Encode(" to=user<|message|>", encode_options);
  Expect(start_ids.size() > 2 && user_ids.size() > 1 &&
             sampler.IsBanned(start_ids[1]) && !sampler.IsBanned(user_ids[1]),
         "budget: a further message to itself is refused");
  sampler.Accept(start_ids);
  Expect(sampler.ForcedToken() == forced_ids.front(),
         "budget: a further message to itself is closed at once");

  // Natural end: an <|eom|> token closes counting before the budget fires.
  superroc::sampling::SamplerState natural(config);
  natural.Accept(start_ids);
  for (int i = 0; i < 4; ++i) {
    natural.Accept(filler_id);
  }
  natural.Accept(ends_ids.front());
  for (int i = 0; i < 80; ++i) {
    natural.Accept(filler_id);
  }
  Expect(!natural.ForcedToken().has_value(),
         "budget: a natural <|eom|> closes reasoning with nothing forced");

  // The model writes the header with a space now and then.
  for (const std::string_view header :
       {" to= self<|message|>", " to=self <|message|>"}) {
    superroc::sampling::SamplerState spaced(config);
    spaced.Accept(tokenizer.Encode(header, encode_options));
    for (int i = 0; i < 64; ++i) {
      spaced.Accept(filler_id);
    }
    Expect(spaced.ForcedToken() == forced_ids.front(),
           "budget: white space in the header changes nothing");
  }

  // An answer or a tool call without a thought is not counted.
  for (const std::string_view header :
       {" to=user<|message|>", " to=get_weather<|message|>"}) {
    superroc::sampling::SamplerState direct(config);
    direct.Accept(tokenizer.Encode(header, encode_options));
    for (int i = 0; i < 80; ++i) {
      direct.Accept(filler_id);
    }
    Expect(!direct.ForcedToken().has_value(),
           "budget: a message to somebody else is never cut");
  }
}

tok::ChatTool WeatherTool() {
  tok::ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Get the weather for a city";
  tool.parameters_json =
      "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": "
      "\"string\"}}}";
  return tool;
}

void CheckGlimmer15OffTools(const tok::QwenTokenizer& tokenizer) {
  std::vector<tok::ChatMessage> messages;
  messages.push_back(
      tok::ChatMessage(tok::ChatRole::kUser, "What's the weather in Paris?"));
  std::vector<tok::ChatTool> tools{WeatherTool()};
  const std::span<const tok::ChatMessage> msgs(messages.data(),
                                               messages.size());
  const std::span<const tok::ChatTool> tool_span(tools.data(), tools.size());
  tok::ChatTemplateOptions on;
  on.current_date = "2026-12-19";
  std::string error;
  const auto on_rendered =
      tok::Glimmer15Render(tokenizer, msgs, tool_span, on, &error);
  Expect(on_rendered.has_value(), "F5: 1.5 tools thinking-on render");
  if (on_rendered.has_value()) {
    Expect(EndsWith(*on_rendered, "<|start|>assistant"),
           "F5: 1.5 tools thinking-on prompt unchanged");
  }
  tok::ChatTemplateOptions off = on;
  off.enable_thinking = false;
  const auto off_rendered =
      tok::Glimmer15Render(tokenizer, msgs, tool_span, off, &error);
  Expect(off_rendered.has_value(), "F5: 1.5 tools thinking-off render");
  if (off_rendered.has_value()) {
    Expect(EndsWith(*off_rendered, kOffToolsTail),
           "F5: 1.5 tools thinking-off prompt ends in an empty thought and an "
           "open header");
    Expect(off_rendered->find("<|start|>assistant to=user<|message|>") ==
               std::string::npos,
           "F5: 1.5 tools thinking-off does not prefill a recipient");
    Expect(off_rendered->find("get_weather") != std::string::npos,
           "F5: 1.5 tools thinking-off still renders tool definitions");
    // The system part is the one of thinking on, so the cached conversation
    // survives the switch.
    Expect(on_rendered.has_value() &&
               off_rendered->starts_with(on_rendered->substr(
                   0, on_rendered->size() -
                          std::string_view("<|start|>assistant").size())),
           "F5: 1.5 tools thinking-off differs only in its end");
  }
  tok::TokenizerOptions encode_options;
  encode_options.add_bos = false;
  encode_options.parse_special_tokens = true;
  const auto off_tokens =
      tok::Glimmer15RenderAndTokenize(tokenizer, msgs, tool_span, off, &error);
  Expect(off_tokens.has_value(), "F5: 1.5 tools thinking-off tokenize");
  if (off_tokens.has_value()) {
    const auto header_ids = tokenizer.Encode(kOffToolsTail, encode_options);
    const bool fits = header_ids.size() <= off_tokens->size();
    const std::vector<tok::TokenId> tail(
        fits
            ? off_tokens->end() - static_cast<std::ptrdiff_t>(header_ids.size())
            : off_tokens->end(),
        off_tokens->end());
    Expect(fits && tail == header_ids && !header_ids.empty(),
           "F5: 1.5 tools thinking-off token tail is that tail");
  }
  const std::span<const tok::ChatTool> no_tools;
  const auto no_tool_off =
      tok::Glimmer15Render(tokenizer, msgs, no_tools, off, &error);
  Expect(no_tool_off.has_value(), "F5: 1.5 no-tools thinking-off render");
  if (no_tool_off.has_value()) {
    Expect(EndsWith(*no_tool_off, "<|start|>assistant to=user<|message|>"),
           "F5: 1.5 no-tools thinking-off keeps the to=user answer header");
  }
}

// A client that drops old messages sends tool results whose call is gone. Both
// templates name them by the call's id. The 1.5 template refuses one that has
// no id either; the renderer does not.
void CheckResultWithoutCall(const tok::QwenTokenizer& tokenizer) {
  for (const bool template_15 : {false, true}) {
    for (const std::string id : {"call_9", ""}) {
      tok::ChatMessage result(tok::ChatRole::kTool, "18 degrees");
      result.tool_call_id = id;
      const std::vector<tok::ChatMessage> messages{
          tok::ChatMessage(tok::ChatRole::kUser, "Weather in Paris?"), result};
      const std::string name =
          !id.empty() ? id : (template_15 ? "unknown" : "");
      std::string error;
      const auto text =
          template_15
              ? tok::Glimmer15Render(tokenizer, messages, {}, {}, &error)
              : tok::GlimmerRender(tokenizer, messages, {}, {}, &error);
      Expect(text && text->find("<|start|>tool " + name +
                                "<|message|><tool_output name=\"" + name +
                                "\">\n18 degrees") != std::string::npos,
             std::string(template_15 ? "1.5" : "1.0") +
                 ": a tool result without its call, id \"" + id +
                 "\": " + error);
    }
  }
}

void CheckGlimmer10OffTools(const tok::QwenTokenizer& tokenizer) {
  std::vector<tok::ChatMessage> messages;
  messages.push_back(
      tok::ChatMessage(tok::ChatRole::kUser, "What's the weather in Paris?"));
  std::vector<tok::ChatTool> tools{WeatherTool()};
  const std::span<const tok::ChatMessage> msgs(messages.data(),
                                               messages.size());
  const std::span<const tok::ChatTool> tool_span(tools.data(), tools.size());
  tok::ChatTemplateOptions on;
  on.current_date = "2026-12-19";
  std::string error;
  const auto on_rendered =
      tok::GlimmerRender(tokenizer, msgs, tool_span, on, &error);
  Expect(on_rendered.has_value(), "F5: 1.0 tools thinking-on render");
  if (on_rendered.has_value()) {
    Expect(EndsWith(*on_rendered, "<|start|>assistant"),
           "F5: 1.0 tools thinking-on prompt unchanged");
  }
  tok::ChatTemplateOptions off = on;
  off.enable_thinking = false;
  const auto off_rendered =
      tok::GlimmerRender(tokenizer, msgs, tool_span, off, &error);
  Expect(off_rendered.has_value(), "F5: 1.0 tools thinking-off render");
  if (off_rendered.has_value()) {
    Expect(EndsWith(*off_rendered, kOffToolsTail),
           "F5: 1.0 tools thinking-off prompt ends in an empty thought and an "
           "open header");
    Expect(on_rendered.has_value() &&
               off_rendered->starts_with(on_rendered->substr(
                   0, on_rendered->size() -
                          std::string_view("<|start|>assistant").size())),
           "F5: 1.0 tools thinking-off differs only in its end");
  }
  const std::span<const tok::ChatTool> no_tools;
  const auto no_tool_off =
      tok::GlimmerRender(tokenizer, msgs, no_tools, off, &error);
  Expect(no_tool_off.has_value(), "F5: 1.0 no-tools thinking-off render");
  if (no_tool_off.has_value()) {
    Expect(EndsWith(*no_tool_off, "<|start|>assistant to=user<|message|>"),
           "F5: 1.0 no-tools thinking-off keeps the to=user answer header");
  }
}

void CheckRecipientHelpers() {
  // Every offered tool as the recipient of a call, exactly as the pinned 1.5
  // template writes a header name (escaped, no prefix).
  std::vector<tok::ChatTool> plain;
  plain.push_back([]() {
    tok::ChatTool tool;
    tool.name = "shell";
    return tool;
  }());
  Expect(tok::GlimmerCallRecipients(plain) == std::vector<std::string>{"shell"},
         "G2: a call goes to an offered tool by its name");
  std::vector<tok::ChatTool> namespaced;
  namespaced.push_back([]() {
    tok::ChatTool tool;
    tool.name = "web";
    tool.is_namespace = true;
    tok::ChatTool member;
    member.name = "search";
    tool.namespace_tools.push_back(member);
    tok::ChatTool empty;
    tool.namespace_tools.push_back(empty);
    return tool;
  }());
  namespaced.push_back([]() {
    tok::ChatTool tool;
    tool.name = "";
    return tool;
  }());
  const auto dotted = tok::GlimmerCallRecipients(namespaced);
  Expect(dotted == std::vector<std::string>{"web.search"},
         "G2: namespace tools contribute the dotted member recipients");
  Expect(tok::GlimmerEscapeHeaderRecipient("a<|b") == "a< |b" &&
             tok::GlimmerEscapeHeaderRecipient("x\ny") == "x y" &&
             tok::GlimmerEscapeHeaderRecipient("shell") == "shell" &&
             tok::GlimmerEscapeHeaderRecipient("p<image>q") == "p< image>q",
         "G2: header recipients carry the template's esc + esc_header");
}

// G8: what the model may write behind `<|start|>assistant`, on the request path
// of the server and with the vocabulary of the model file: every offered tool
// and the user by the tokens the model spells them with, no invented name, and
// behind a tool's name a call and nothing else.
void CheckReplyGrammar(const tok::QwenTokenizer& tokenizer) {
  using Choice = superroc::server::ChatRequest::ToolChoice;
  const ThinkingRunner runner(tokenizer);
  superroc::server::ChatRequest request(
      {tok::ChatMessage(tok::ChatRole::kUser, "What's the weather?")});
  request.reasoning.enabled = false;
  for (const char* name : {"get_current_weather", "search_web"})
    request.tools.push_back({.name = name, .parameters_json = "{}"});
  tok::ChatTool space;
  space.name = "web";
  space.is_namespace = true;
  space.namespace_tools.push_back({.name = "search"});
  request.tools.push_back(std::move(space));
  for (const auto choice : {Choice::kAuto, Choice::kRequired}) {
    const std::string when =
        choice == Choice::kAuto ? "G8: " : "G8, a call required: ";
    request.tool_choice = choice;
    const bool answers = choice == Choice::kAuto;
    std::vector<std::string> names{"get_current_weather", "search_web",
                                   "web.search"};
    // A name that begins like the thought's: the first of its tokens is one the
    // model may write then.
    if (!answers) {
      request.tools.push_back({.name = "self_check", .parameters_json = "{}"});
      names.push_back("self_check");
    }
    superroc::sampling::SamplingConfig sampling;
    (void)superroc::server::ConstrainChatRequest(request, runner, &sampling);
    Expect(sampling.constraint != nullptr, when + "the request has a grammar");
    if (!sampling.constraint)
      return;
    const auto& grammar = *sampling.constraint->grammar;
    const auto& vocabulary = *sampling.constraint->vocabulary;
    // How many bytes of `text` the model may write, by its own tokens.
    const auto allowed = [&](const std::string& text) {
      auto state = grammar.Start();
      std::size_t bytes = 0;
      for (const auto id : runner.Tokenize(text)) {
        if (!vocabulary.Allows(grammar, state, id))
          return bytes;
        state = vocabulary.Accept(grammar, state, id);
        bytes += tokenizer.DecodeToken(id).size();
      }
      return bytes;
    };
    const auto may = [&](const std::string& text) {
      return allowed(text) == text.size();
    };
    Expect(may(" to=user<|message|>It rains.") == answers,
           when + "an answer to the user");
    for (const auto& name : names) {
      const std::string header = " to=" + name + "<|message|>";
      const std::string call =
          std::string(tok::kGlimmerCallStart) + name + "\">\n</atem:invoke>";
      Expect(may(header + call), when + "a call of " + name);
      Expect(allowed(header + "It rains.") == header.size(),
             when + "words behind the name of " + name);
    }
    for (const std::string wrong :
         {" to=self<|message|>", " to=bash<|message|>", " to=<|message|>",
          " to=get_current<|message|>", "<|message|>It rains."})
      Expect(!may(wrong), when + "refused: " + wrong);
    // The recipient and its equals sign are one token.
    const auto user = runner.Tokenize("=user");
    const auto self = runner.Tokenize("=self");
    Expect(user.size() == 1 && self.size() == 1,
           when + "the recipients are single tokens");
    const std::vector<TextRunnerToken> choices{self.front(), user.front()};
    const std::vector<float> logits{99.0F, 1.0F};
    superroc::sampling::SamplerState sampler(sampling);
    for (const auto id : runner.Tokenize(" to"))
      sampler.Accept(id);
    if (answers)
      Expect(sampler.Distribution(logits, choices).best_token() == 1,
             when + "a thought is passed over for the answer");
  }
}

}  // namespace

int main() {
  // Unbuffered: pass lines survive a late crash in the runner's transcript.
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* env = std::getenv("GLIMMER15_GGUF");
  if (env == nullptr) {
    std::cerr << "SKIP glimmer_thinking_test: GLIMMER15_GGUF is not set\n";
    return 77;
  }
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(env, &error);
  if (reader == nullptr) {
    std::cerr << "SKIP glimmer_thinking_test: " << env
              << " unreadable: " << error << "\n";
    return 77;
  }
  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cerr << "FAIL glimmer_thinking_test: tokenizer: " << error << "\n";
    return 1;
  }

  CheckGlimmer15Render(*tokenizer);
  CheckEffortLevels(*tokenizer);
  CheckOffPrompt(*tokenizer);
  CheckGlimmer15OffTools(*tokenizer);
  CheckResultWithoutCall(*tokenizer);
  CheckRecipientHelpers();
  CheckReplyGrammar(*tokenizer);
  CheckBudget(*tokenizer);

  if (const char* env10 = std::getenv("GLIMMER_GGUF")) {
    std::string error10;
    auto reader10 = superroc::core::GgufReader::OpenFile(env10, &error10);
    if (reader10 == nullptr) {
      std::cout << "SKIP glimmer_thinking_test: 1.0 render (" << env10
                << " unreadable: " << error10 << ")\n";
    } else {
      auto tokenizer10 =
          tok::QwenTokenizer::CreateFromGguf(*reader10, &error10);
      if (tokenizer10 == nullptr) {
        std::cerr << "FAIL glimmer_thinking_test: 1.0 tokenizer: " << error10
                  << "\n";
        return 1;
      }
      CheckGlimmer10Render(*tokenizer10);
      CheckGlimmer10OffTools(*tokenizer10);
    }
  } else {
    std::cout
        << "SKIP glimmer_thinking_test: 1.0 render (GLIMMER_GGUF unset)\n";
  }

  if (fails != 0) {
    std::cerr << "FAIL glimmer_thinking_test: " << fails << " failures\n";
    return 1;
  }
  std::cout << "PASS glimmer_thinking_test\n";
  return 0;
}
