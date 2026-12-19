// Glimmer thinking off + reasoning budget unit checks (F2-F5).
// F2: thinking off renders the to=user answer header and the low strength
// level, thinking on leaves the render unchanged; ResolveQwenChatOptions
// carries the request's enable_thinking switch.
// F3: BuildReasoningBudget over the Glimmer tags yields a budget whose forced
// sequence is <|eom|> followed by the to=user answer header token ids, and the
// sampler emits exactly that sequence, after which answer tokens follow.
// F5: with tools offered, thinking off ends the prompt at
// "<|start|>assistant to=" (no prefilled recipient), the recipient token mask
// marks only self/commentary-prefix tokens, and a one-shot ban disarms after
// the first generated token so the model can pick user or a tool.
// CPU only. Opens GLIMMER15_GGUF (1.5 render + budget tokenizer); the 1.0
// render check runs when GLIMMER_GGUF is also set. Exit 0 pass, 1 fail,
// 77 skipped (GLIMMER15_GGUF unset or unreadable).
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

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

// Minimal runner over the real tokenizer: only the tag tokenization and
// Budget building that BuildReasoningBudget needs are real.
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
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {tok::kGlimmerReasoningStart,
            tok::kGlimmerReasoningForcedEnd,
            {tok::kGlimmerReasoningEnd}};
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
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

  // The request's enable_thinking switch comes from ResolveQwenChatOptions.
  superroc::ReasoningOptions off_request;
  off_request.enabled = false;
  off_request.effort = superroc::ReasoningEffort::kHigh;
  off_request.reasoning_strength = "high";
  tok::ChatTemplateOptions off = tok::ResolveQwenChatOptions(off_request);
  Expect(!off.enable_thinking, "ResolveQwenChatOptions carries enabled=false");
  off.current_date = "2026-12-19";
  const auto off_rendered =
      tok::Glimmer15Render(tokenizer, msgs, no_tools, off, &error);
  Expect(off_rendered.has_value(), "1.5 thinking-off render");
  if (off_rendered.has_value()) {
    Expect(EndsWith(*off_rendered, "<|start|>assistant to=user<|message|>"),
           "1.5 thinking-off generation prompt is the answer header");
    Expect(off_rendered->find("Reasoning strength: 8.") != std::string::npos,
           "1.5 thinking-off strength is the low level 8");
    Expect(off_rendered->find("Reasoning strength: 512.") == std::string::npos,
           "1.5 thinking-off ignores the 512 default");
  }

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
  if (off_rendered.has_value()) {
    Expect(EndsWith(*off_rendered, "<|start|>assistant to=user<|message|>"),
           "1.0 thinking-off generation prompt is the answer header");
    Expect(off_rendered->find("Reasoning strength: low.") != std::string::npos,
           "1.0 thinking-off strength is the low level");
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
  Expect(start_ids.size() == 1,
         "budget: start tag is a single token in the vocabulary");
  if (!start_ids.empty()) {
    Expect(runner.TokenizeOne(tok::kGlimmerReasoningStart) == start_ids.front(),
           "budget: start tag tokenizes to one assistant token");
  }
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
  Expect(budget->prompt.empty(),
         "budget: nothing counted between the trailing assistant token and "
         "generation");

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

  // Natural end: an <|eom|> token closes counting before the budget fires.
  superroc::sampling::SamplerState natural(config);
  for (int i = 0; i < 4; ++i) {
    natural.Accept(filler_id);
  }
  natural.Accept(ends_ids.front());
  for (int i = 0; i < 80; ++i) {
    natural.Accept(filler_id);
  }
  Expect(!natural.ForcedToken().has_value(),
         "budget: a natural <|eom|> closes reasoning with nothing forced");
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
    Expect(EndsWith(*off_rendered, "<|start|>assistant to="),
           "F5: 1.5 tools thinking-off prompt ends at to=");
    Expect(off_rendered->find("<|start|>assistant to=user<|message|>") ==
               std::string::npos,
           "F5: 1.5 tools thinking-off does not prefill a recipient");
    Expect(off_rendered->find("get_weather") != std::string::npos,
           "F5: 1.5 tools thinking-off still renders tool definitions");
    Expect(off_rendered->find("Reasoning strength: 8.") != std::string::npos,
           "F5: 1.5 tools thinking-off strength is the low level 8");
  }
  tok::TokenizerOptions encode_options;
  encode_options.add_bos = false;
  encode_options.parse_special_tokens = true;
  const auto off_tokens =
      tok::Glimmer15RenderAndTokenize(tokenizer, msgs, tool_span, off, &error);
  Expect(off_tokens.has_value(), "F5: 1.5 tools thinking-off tokenize");
  if (off_tokens.has_value()) {
    const auto header_ids =
        tokenizer.Encode("<|start|>assistant to=", encode_options);
    const bool fits = header_ids.size() <= off_tokens->size();
    const std::vector<tok::TokenId> tail(
        fits
            ? off_tokens->end() - static_cast<std::ptrdiff_t>(header_ids.size())
            : off_tokens->end(),
        off_tokens->end());
    Expect(fits && tail == header_ids && !header_ids.empty(),
           "F5: 1.5 tools thinking-off token tail is <|start|>assistant to=");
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
    Expect(EndsWith(*off_rendered, "<|start|>assistant to="),
           "F5: 1.0 tools thinking-off prompt ends at to=");
    Expect(off_rendered->find("Reasoning strength: low.") != std::string::npos,
           "F5: 1.0 tools thinking-off strength is the low level");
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

void CheckSelfRecipientBan(const tok::QwenTokenizer& tokenizer) {
  tok::TokenizerOptions encode_options;
  encode_options.add_bos = false;
  encode_options.parse_special_tokens = true;
  const auto banned = tok::GlimmerSelfRecipientBan(tokenizer);
  Expect(banned.size() == tokenizer.GetVocabSize(),
         "F5: self-recipient mask covers the vocabulary");
  const auto self_ids = tokenizer.Encode("self", encode_options);
  const auto spaced_self_ids = tokenizer.Encode(" self", encode_options);
  Expect(!self_ids.empty() && !spaced_self_ids.empty(),
         "F5: self tokens encode");
  bool self_banned = !self_ids.empty() && !spaced_self_ids.empty();
  for (const auto id : self_ids) {
    self_banned = self_banned && banned[id];
  }
  for (const auto id : spaced_self_ids) {
    self_banned = self_banned && banned[id];
  }
  Expect(self_banned, "F5: 'self' tokens are banned");
  const auto commentary_ids = tokenizer.Encode("commentary", encode_options);
  const auto comment_ids = tokenizer.Encode("comment", encode_options);
  Expect(!commentary_ids.empty() && !comment_ids.empty() &&
             banned[commentary_ids.front()] && banned[comment_ids.front()],
         "F5: 'commentary' and 'comment' recipient tokens are banned");
  const auto user_ids = tokenizer.Encode("user", encode_options);
  bool user_clear = !user_ids.empty();
  for (const auto id : user_ids) {
    user_clear = user_clear && !banned[id];
  }
  Expect(user_clear, "F5: 'user' tokens are not banned");
  Expect(tok::GlimmerBansSelfRecipient(" ") &&
             tok::GlimmerBansSelfRecipient("\n") &&
             !tok::GlimmerBansSelfRecipient(""),
         "F5: whitespace-only tokens are banned at the recipient position");
  const auto tool_ids = tokenizer.Encode("get_weather", encode_options);
  bool tool_clear = !tool_ids.empty();
  for (const auto id : tool_ids) {
    tool_clear = tool_clear && !banned[id];
  }
  Expect(tool_clear, "F5: tool recipient tokens are not banned");
  std::size_t banned_count = 0;
  bool only_self = true;
  for (std::size_t id = 0; id < banned.size(); ++id) {
    if (!banned[id]) {
      continue;
    }
    ++banned_count;
    only_self =
        only_self && tok::GlimmerBansSelfRecipient(
                         tokenizer.DecodeToken(static_cast<tok::TokenId>(id)));
  }
  Expect(banned_count >= 2 && only_self,
         "F5: banned tokens are exactly the self/commentary-prefix tokens");
  if (self_ids.empty() || user_ids.empty()) {
    return;
  }

  auto ban = std::make_shared<superroc::sampling::ReasoningWordBan>();
  ban->banned = banned;
  ban->ends.reserve(banned.size());
  for (std::size_t id = 0; id < banned.size(); ++id) {
    if (!banned[id]) {
      ban->ends.push_back(static_cast<superroc::sampling::TokenId>(id));
    }
  }
  superroc::sampling::SamplingConfig config;
  config.reasoning_word_ban = ban;
  superroc::sampling::SamplerState sampler(config);
  Expect(sampler.ReasoningBanActive(),
         "F5: self-recipient ban is armed for the first token");
  const auto self_id =
      static_cast<superroc::sampling::TokenId>(self_ids.front());
  const auto user_id =
      static_cast<superroc::sampling::TokenId>(user_ids.front());
  Expect(sampler.IsBanned(self_id) && !sampler.IsBanned(user_id),
         "F5: first token bans self and allows user");
  Expect(!sampler.CanSelectArgmax(self_id) && sampler.CanSelectArgmax(user_id),
         "F5: a raw self argmax is rejected at the recipient position");
  const std::vector<superroc::sampling::TokenId> ids{self_id, user_id};
  const std::vector<float> compact{9.0F, 7.0F};
  Expect(sampler.Distribution(compact, ids).best_token() == 1,
         "F5: recipient distribution drops self and picks the next token");
  sampler.Accept(user_id);
  Expect(!sampler.ReasoningBanActive() && !sampler.IsBanned(self_id) &&
             sampler.CanSelectArgmax(self_id),
         "F5: the ban disarms after the first generated token");
  Expect(sampler.Distribution(compact, ids).best_token() == 0,
         "F5: later tokens are not banned");
}

}  // namespace

int main() {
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
  CheckGlimmer15OffTools(*tokenizer);
  CheckSelfRecipientBan(*tokenizer);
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
      CheckSelfRecipientBan(*tokenizer10);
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
