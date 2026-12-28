// A tool call that the model starts to write as text becomes a call of its own
// form: what the watch recognizes at every cut of the reply, and what the
// client, the state and the sampler hold when the scheduler acts on it.

#include "src/cli/serve/text_call_watch.hpp"

#include <cstdlib>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/cli/serve/text_model_runner.hpp"

namespace {

using namespace superroc::server;
using Verdict = TextCallWatch::Verdict;

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL " << what << "\n";
  }
}

TextCallWatch::Rules AnswerRules() {
  return {.names = {"shell", "write", "write_all"},
          .thought_start = "",
          .thought_ends = {},
          .call_opener = "<call>",
          .in_thought = false};
}

/// Feeds `text` in pieces of `size` characters. Returns the tool the watch
/// finds, or "-" when it lets everything go; `sent` is what the client gets.
std::string Read(TextCallWatch::Rules rules, std::string_view text,
                 std::size_t size, std::string* sent) {
  TextCallWatch watch(std::move(rules));
  std::string held;
  for (std::size_t at = 0; at < text.size(); at += size) {
    const std::string piece(text.substr(at, size));
    const Verdict verdict = watch.Feed(piece);
    held += piece;
    if (verdict == Verdict::kCall)
      return watch.name();
    if (verdict == Verdict::kPublish) {
      *sent += held;
      held.clear();
    }
  }
  return "-";
}

void TestOpenings() {
  struct Case {
    std::string_view text;
    std::string_view tool;
  };
  const Case cases[] = {
      {R"({"tool":"write","path":"/a"})", "write"},
      {"```json\n{\"tool\": \"shell\", \"cmd\": \"ls\"}\n```", "shell"},
      {"\n```\n{ \"name\" : \"write_all\" , \"arguments\": {}}", "write_all"},
      {"```python\n{\"tool\":\"write\",\"path\":\"/a\"}\n```", "write"},
      {R"({"function":"shell"})", "shell"},
      {R"({"action": "write"})", "write"},
      {R"({"tool_name":"write"})", "write"},
      {R"({"tool":"delete","path":"/a"})", "-"},
      {R"({"name":"Alice","age":3})", "-"},
      {R"({"path":"/a","tool":"write"})", "-"},
      {R"({"tool":["write"]})", "-"},
      {R"({"tools":"write"})", "-"},
      {"```python\nprint(1)\n```", "-"},
      {"I will write the file with {\"tool\":\"write\"}.", "-"},
      {"`write` is the tool", "-"},
      {"[1, 2]", "-"},
      {"<call>write", "-"},
      {"", "-"},
  };
  for (const Case& c : cases) {
    for (const std::size_t size : {1, 2, 3, 7, 200}) {
      std::string sent;
      const std::string tool = Read(AnswerRules(), c.text, size, &sent);
      const std::string what =
          std::string(c.text) + " in pieces of " + std::to_string(size);
      Check(tool == c.tool, "wrong tool '" + tool + "': " + what);
      Check(tool == "-" ? sent == c.text : sent.empty(),
            "wrong text sent '" + sent + "': " + what);
    }
  }
  std::string sent;
  const std::string blank(400, ' ');
  Check(Read(AnswerRules(), blank, 1, &sent) == "-" && !sent.empty(),
        "white space is held for ever");
}

void TestThoughts() {
  auto rules = AnswerRules();
  rules.thought_start = "<open>thought\n";
  rules.thought_ends = {"<close>", "<call>"};
  const std::string call = R"({"tool":"write"})";
  std::string sent;
  // Control text comes in pieces of its own.
  const auto pieces = [&](std::initializer_list<std::string_view> list,
                          const TextCallWatch::Rules& r) {
    TextCallWatch watch(r);
    std::string held;
    sent.clear();
    for (const auto piece : list) {
      held += piece;
      const Verdict verdict = watch.Feed(piece);
      if (verdict == Verdict::kCall)
        return watch.name();
      if (verdict == Verdict::kPublish)
        sent += std::exchange(held, {});
    }
    return std::string("-");
  };
  Check(pieces({"<open>", "thought", "\n", call, " so", "<close>", call},
               rules) == "write" &&
            sent == "<open>thought\n" + call + " so<close>",
        "a call behind the thought, not the one inside it");
  Check(pieces({"<open>", "thought", "\n", "x", "<call>", call}, rules) == "-",
        "the model's own call ends the watch");
  Check(pieces({call}, rules) == "write", "a reply that skips the thought");
  Check(pieces({"Hello", call}, rules) == "-", "an answer that started");
  rules.thought_start.clear();
  rules.in_thought = true;
  Check(pieces({"x", "<clo", "se>", call}, rules) == "write",
        "an end of the thought in two pieces");
  Check(pieces({"x", "<close>Hi", call}, rules) == "-",
        "an answer inside the piece that ends the thought");
  rules.names.clear();
  Check(TextCallWatch(rules).done(), "no tools, nothing to watch");
}

// ---- The scheduler on a model that writes a script ----

constexpr TextRunnerToken kOpen = 1000;  // the first token of a real call

struct Script {
  std::vector<std::string> text;  ///< tokens 1, 2, ... of the reply
  std::vector<std::string> call;  ///< what follows once a call is opened
  std::size_t step{3};            ///< tokens of one decode step
  bool can_take_back{true};
  std::size_t cancel_at{0};  ///< the client leaves behind that many tokens
};

class ScriptState final : public TextRunnerState {
public:
  void Invalidate() noexcept override {
    prompt = 0;
    tokens.clear();
    opened.reset();
  }
  std::size_t prompt{0};
  std::vector<TextRunnerToken> tokens;
  std::optional<std::size_t> opened;  ///< tokens in front of the real call
};

class ScriptRunner final : public TextModelRunner {
public:
  explicit ScriptRunner(Script script) : script_(std::move(script)) {}

  ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "script",
            .state_abi = "script-v1",
            .max_context = 4096,
            .capabilities =
                TextRunnerCapabilities{.incremental_prefill = true,
                                       .incremental_text_is_exact = true,
                                       .multi_token_decode = true,
                                       .prefix_reuse = false},
            .persistence = std::nullopt};
  }
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {.resident_weights_bytes = 0,
            .state_capacity_bytes = 64,
            .per_request_state_bytes = 64,
            .temporary_scratch_bytes = 0,
            .retained_snapshot_capacity_bytes = 0,
            .requires_device_runtime_lock = false};
  }
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view) const override {
    return {kOpen, kOpen + 1};
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return Tokenize(text);
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::nullopt;
  }
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const auto token : tokens)
      text += token == kOpen ? "<call>" : token == kOpen + 1 ? "write{" : "?";
    return text;
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<ScriptState>();
  }
  [[nodiscard]] TextPrefillStep Prefill(TextRunnerState& state,
                                        std::span<const TextRunnerToken> prompt,
                                        std::size_t offset,
                                        std::size_t) const override {
    static_cast<ScriptState&>(state).prompt = prompt.size();
    // The scheduler may send the first token before the prompt step ends.
    if (state.prompt_logits_hook() != nullptr && *state.prompt_logits_hook())
      (*state.prompt_logits_hook())();
    return {.consumed_tokens = prompt.size() - offset, .decode_ready = true};
  }
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state,
      superroc::sampling::SamplerState&) const override {
    const auto& s = static_cast<const ScriptState&>(state);
    const auto& script = s.opened ? script_.call : script_.text;
    const std::size_t at = s.tokens.size() - (s.opened ? *s.opened + 2 : 0);
    if (at >= script.size())
      return {.stop = true};
    return {.stop = false,
            .token = static_cast<TextRunnerToken>((s.opened ? 500 : 1) + at),
            .piece = script[at]};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = static_cast<ScriptState&>(state);
    if (token == kOpen)
      s.opened = s.tokens.size();
    s.tokens.push_back(token);
    last = s.tokens;
  }
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      superroc::sampling::SamplerState& sampler) const override {
    if (script_.cancel_at != 0 &&
        static_cast<ScriptState&>(state).tokens.size() >= script_.cancel_at)
      cancel.get_future().get()();
    TextDecodeStep step;
    while (step.selections.size() < std::min(max_tokens, script_.step)) {
      auto selection = SelectNext(state, sampler);
      if (selection.stop) {
        step.stop = true;
        break;
      }
      Advance(state, selection.token);
      step.selections.push_back(std::move(selection));
    }
    return step;
  }
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state,
      superroc::sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    const auto& s = static_cast<const ScriptState&>(state);
    return s.prompt + s.tokens.size();
  }
  [[nodiscard]] std::string CallOpening(std::string_view) const override {
    return "<call>write{";
  }
  [[nodiscard]] bool TakeBack(TextRunnerState& state,
                              std::size_t tokens) const override {
    auto& s = static_cast<ScriptState&>(state);
    if (!script_.can_take_back || tokens > s.tokens.size())
      return false;
    s.tokens.resize(s.tokens.size() - tokens);
    last = s.tokens;
    ++taken_back;
    return true;
  }

  mutable std::vector<TextRunnerToken> last;
  mutable int taken_back{0};
  mutable std::promise<std::function<void()>> cancel;

private:
  Script script_;
};

struct Reply {
  std::string streamed;
  TextGenerationScheduler::Result result;
  std::vector<TextRunnerToken> state;
  int taken_back{0};
};

Reply Run(Script script, bool watched, std::size_t limit,
          std::vector<std::string> stops = {}, bool thinks = true) {
  auto runner = std::make_shared<ScriptRunner>(std::move(script));
  TextGenerationScheduler scheduler(
      std::make_shared<TextRunnerPool>(runner, 1));
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.stop_sequences = std::move(stops);
  if (watched) {
    auto rules = AnswerRules();
    if (thinks) {
      rules.in_thought = true;
      rules.thought_ends = {"</think>"};
    }
    metadata.text_calls = TextCallWatch(std::move(rules));
  }
  auto request =
      scheduler.Submit({7, 8, 9}, limit, {}, {}, true, std::move(metadata));
  runner->cancel.set_value([&request] { request.Cancel(); });
  Reply reply;
  reply.result = request.Wait([&](std::string_view piece) {
    reply.streamed += piece;
    return true;
  });
  reply.state = runner->last;
  reply.taken_back = runner->taken_back;
  return reply;
}

void TestScheduler() {
  const std::vector<std::string> text = {"hm",    "</think>", "```",   "json",
                                         "\n{\"", "tool",     "\":\"", "write",
                                         "\",\"", "path",     "\":",   "1}"};
  const std::vector<std::string> call = {"path", ":1", "}</call>"};
  for (std::size_t step = 1; step <= 12; ++step) {
    const std::string what = " with steps of " + std::to_string(step);
    const Script script{.text = text, .call = call, .step = step};
    const Reply plain = Run(script, false, 100);
    Check(
        plain.streamed == "hm</think>```json\n{\"tool\":\"write\",\"path\":1}",
        "an unwatched reply changed" + what);
    const Reply opened = Run(script, true, 100);
    Check(opened.streamed == "hm</think><call>write{path:1}</call>",
          "the client got '" + opened.streamed + "'" + what);
    Check(opened.taken_back == 1, "taken back more than once" + what);
    Check(opened.result.tokens == opened.state,
          "the state holds other tokens than the client" + what);
    Check(opened.result.finish_reason ==
              TextGenerationBackend::FinishReason::kStop,
          "the reply did not end by itself" + what);

    Script stuck = script;
    stuck.can_take_back = false;
    Check(Run(stuck, true, 100).streamed == plain.streamed,
          "a family that cannot take tokens back lost text" + what);

    // The limit may cut the reply while its text is held.
    for (std::size_t limit = 1; limit <= text.size(); ++limit) {
      const Reply a = Run(script, false, limit);
      const Reply b = Run(script, true, limit);
      Check(b.result.tokens.size() <= limit,
            "more than " + std::to_string(limit) + " tokens" + what);
      Check(b.taken_back != 0 || a.streamed == b.streamed,
            "text lost at the limit " + std::to_string(limit) + what);
      // A real call can be shorter than the text it replaces and end by itself.
      const auto finish = b.result.tokens.size() < limit
                              ? TextGenerationBackend::FinishReason::kStop
                              : TextGenerationBackend::FinishReason::kLength;
      Check(b.result.finish_reason == finish &&
                (b.taken_back != 0 || b.result.tokens.size() == limit),
            "the reply at the limit " + std::to_string(limit) +
                " ends for another reason" + what);
    }
  }
  // A reply without a thought: its very first token may belong to the text.
  const std::vector<std::string> bare(text.begin() + 2, text.end());
  for (std::size_t step = 1; step <= 11; ++step) {
    const std::string what = " with steps of " + std::to_string(step);
    const Script script{.text = bare, .call = call, .step = step};
    const Reply opened = Run(script, true, 100, {}, false);
    Check(opened.streamed == "<call>write{path:1}</call>",
          "without a thought the client got '" + opened.streamed + "'" + what);
    Check(opened.result.tokens == opened.state,
          "without a thought the state holds other tokens" + what);
  }
  // A reply that ends while text is held: the state has what the client got.
  for (std::size_t step = 1; step <= 12; ++step) {
    const std::string what = " with steps of " + std::to_string(step);
    const Script script{.text = text, .call = call, .step = step};
    const Reply stopped = Run(script, true, 100, {"</think>"});
    Check(stopped.streamed == "hm" && stopped.result.tokens == stopped.state,
          "a stop sequence left other tokens in the state" + what);
    for (std::size_t at = 1; step == 1 && at < 8; ++at) {  // 8 opens the call
      Script left = script;
      left.cancel_at = at;
      const Reply gone = Run(left, true, 100);
      Check(gone.result.cancelled && gone.result.tokens == gone.state,
            "a client that left behind token " + std::to_string(at) +
                " left other tokens in the state");
    }
  }
  // Text that only looks like a call for a while is sent as it is, also when
  // the reply ends inside it.
  for (const auto& tail :
       std::vector<std::vector<std::string>>{{"{\"", "tool", "\":", " 5}"},
                                             {"```", "json", "\n{\"", "name"},
                                             {"Hello", " there"}}) {
    std::vector<std::string> all = {"hm", "</think>"};
    all.insert(all.end(), tail.begin(), tail.end());
    for (std::size_t step = 1; step <= 6; ++step) {
      const Script script{.text = all, .call = call, .step = step};
      const Reply a = Run(script, false, 100);
      const Reply b = Run(script, true, 100);
      Check(a.streamed == b.streamed && a.result.tokens == b.result.tokens,
            "'" + a.streamed + "' became '" + b.streamed + "'");
      Check(Run(script, true, 100, {"there"}).streamed ==
                Run(script, false, 100, {"there"}).streamed,
            "a stop sequence reads other text");
    }
  }
}

/// Which replies are watched, and from which state on.
void TestRequests() {
  const ScriptRunner runner(Script{});
  using State = TextGenerationBackend::InitialOutputState;
  const std::string call = R"({"tool":"write"})";
  const auto read =
      [&](const ChatRequest& request, State initial,
          std::initializer_list<std::string_view> pieces,
          const superroc::sampling::SamplingConfig& sampling = {}) {
        auto watch = WatchForTextCalls(runner, request, sampling, initial);
        if (!watch)
          return std::string("none");
        for (const auto piece : pieces)
          if (watch->Feed(piece) == Verdict::kCall)
            return watch->name();
        return std::string("-");
      };
  ChatRequest request;
  request.tools.push_back({.name = "write"});
  Check(read(request, State::kContent, {call}) == "write", "no thought");
  Check(read(request, State::kReasoning, {"hm", "</think>", call}) == "write" &&
            read(request, State::kReasoning, {call, "hm"}) == "-",
        "the prompt opened the thought");
  Check(read(request, State::kAuto, {"<think>", call, "</think>", call}) ==
                "write" &&
            read(request, State::kAuto, {"<think>", call, "hm"}) == "-" &&
            read(request, State::kAuto, {call}) == "write",
        "the model decides whether it thinks");
  ChatRequest other = request;
  other.tools.clear();
  Check(read(other, State::kContent, {call}) == "none", "no tools");
  for (const auto choice :
       {ChatRequest::ToolChoice::kNone, ChatRequest::ToolChoice::kRequired}) {
    other = request;
    other.tool_choice = choice;
    Check(read(other, State::kContent, {call}) == "none", "a tool choice");
  }
  other = request;
  other.response_format = superroc::sampling::JsonConstraint::Object();
  Check(read(other, State::kContent, {call}) == "none", "a JSON answer");
}

}  // namespace

int main() {
  setenv("SUPERROC_TEXT_CALLS", "1", 1);
  TestRequests();
  TestOpenings();
  TestThoughts();
  TestScheduler();
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "text call watch: all checks passed\n";
  return EXIT_SUCCESS;
}
