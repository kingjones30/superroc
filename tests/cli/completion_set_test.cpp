#include "src/cli/serve/completion_set.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/json.hpp"

namespace {

using superroc::json::Value;
using superroc::server::CompletionSet;
using superroc::server::RawPrompt;
using superroc::server::ReadRawPrompts;
using superroc::server::RunCompletionSet;
using Backend = superroc::server::TextGenerationBackend;
using Ids = std::vector<std::uint32_t>;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

/// One token per byte, and token 1 in front of a raw text. The number of a
/// read token follows from it and the one before it, so a wrong start shows.
class FakeBackend final : public Backend {
public:
  struct Call {
    Ids prompt;
    std::string text;
    std::size_t max_tokens{0};
    superroc::sampling::SamplingConfig sampling;
    bool ignore_eos{false};
    std::vector<std::string> stops;
  };
  std::vector<Call> calls;
  std::size_t open{0};
  std::size_t most_open{0};
  std::size_t cancelled_requests{0};
  std::size_t sessions{1};
  bool client_left{false};
  bool loses_a_token{false};
  bool report_origins{false};
  bool add_bos{true};
  bool missing_first_time{false};
  using Scores = superroc::server::ScoredTexts;
  std::shared_ptr<Scores> scores = std::make_shared<Scores>();
  std::shared_ptr<Scores> scored_texts() const override { return scores; }
  double adjustment{0.0};

  static double Number(std::uint32_t before, std::uint32_t token) {
    return -(0.001 * before + 0.1 * token);
  }

  std::string model_id() const override { return "m"; }
  bool ready() const override { return true; }
  std::uint32_t max_context() const override { return 100; }
  std::vector<SessionState> session_states() const override {
    return std::vector<SessionState>(sessions);
  }
  std::size_t count_tokens(std::string_view text) const override {
    return text.size() + (add_bos ? 1 : 0);
  }
  std::optional<Ids> tokenize(std::string_view text,
                              bool add_special) const override {
    Ids ids;
    if (add_special && add_bos)
      ids.push_back(1);
    for (const char c : text)
      ids.push_back(static_cast<unsigned char>(c));
    return ids;
  }
  std::optional<std::string> detokenize(
      std::span<const std::uint32_t> tokens) const override {
    std::string text;
    for (const auto token : tokens) {
      if (token >= 256)
        return std::nullopt;
      text += token == 1 ? "<s>" : std::string(1, static_cast<char>(token));
    }
    return text;
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }
  Result chat(const superroc::server::ChatRequest&, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck&, const TokenCallback&) override {
    return {};
  }

  class Request final : public GenerationRequest {
  public:
    Request(FakeBackend& owner, Result result)
        : owner_(owner), result_(std::move(result)) {
      owner_.most_open = std::max(owner_.most_open, ++owner_.open);
    }
    Result Wait(const TokenCallback&, const ProgressCallback&,
                const StartCallback&) override {
      --owner_.open;
      return result_;
    }
    void Cancel() noexcept override { ++owner_.cancelled_requests; }

  private:
    FakeBackend& owner_;
    Result result_;
  };

  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancelled, bool stream, bool ignore_eos,
      std::string_view client, const std::vector<std::string>& stops,
      bool progress, bool cache) override {
    auto request =
        start_tokens(*tokenize(prompt, true), max_tokens, sampling, cancelled,
                     stream, ignore_eos, client, stops, progress, cache);
    calls.back().text = std::string(prompt);
    return request;
  }

  std::shared_ptr<GenerationRequest> start_tokens(
      Ids prompt, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck&, bool, bool ignore_eos, std::string_view,
      const std::vector<std::string>& stops, bool, bool) override {
    calls.push_back({prompt, {}, max_tokens, sampling, ignore_eos, stops});
    Result result;
    result.cancelled = client_left;
    result.prompt_tokens = prompt.size();
    result.finish_reason = FinishReason::kLength;
    result.tokens = sampling.given ? *sampling.given
                                   : Ids(max_tokens == 0 ? 3 : max_tokens, 'z');
    if (loses_a_token)
      result.tokens.pop_back();
    result.completion_tokens = result.tokens.size();
    result.prefill_tokens = result.prompt_tokens;
    result.prefill_ms = 3.0;
    result.decode_ms = sampling.given ? 11.0 : 5.0;
    if (missing_first_time && calls.size() == 1)
      result.prefill_ms = result.decode_ms = 0.0;
    if (report_origins) {
      result.draft_rounds = 1;
      if (sampling.given) {
        result.draft_tokens = result.grammar_tokens = 2;
        result.draft_accepted_tokens = result.grammar_accepted_tokens = 2;
      } else {
        result.draft_tokens = result.lookup_tokens = 3;
        result.draft_accepted_tokens = result.lookup_accepted_tokens = 1;
      }
    }
    auto before = prompt.back();
    for (const auto token : result.tokens) {
      // A control token has no text in a reply.
      const std::string text =
          token < 32 ? "" : std::string(1, static_cast<char>(token));
      result.text += text;
      if (sampling.logprobs) {
        auto& report = result.token_logprobs.emplace_back();
        report.token = token;
        report.text = text;
        report.logprob = Number(before, token) + adjustment;
        for (std::uint32_t i = 0; i < sampling.logprobs_top_n; ++i)
          report.top.push_back({token + i, report.logprob - i,
                                std::string(1, static_cast<char>(token + i))});
      }
      before = token;
    }
    return std::make_shared<Request>(*this, std::move(result));
  }
};

Value Parse(const std::string& text) {
  return superroc::json::parse(text);
}

CompletionSet Scoring(std::vector<RawPrompt> prompts, std::uint32_t top_n) {
  CompletionSet set;
  set.prompts = std::move(prompts);
  set.echo = true;
  set.generate = false;
  set.sampling.logprobs = true;
  set.sampling.logprobs_top_n = top_n;
  // The reply's settings, which say nothing about the text.
  set.sampling.temperature = 0.7F;
  set.sampling.repeat_penalty = 1.3F;
  return set;
}

void TestDraftOrigins() {
  FakeBackend backend;
  backend.report_origins = true;
  auto set = Scoring({{.text = "abc"}}, 1);
  const auto scores = RunCompletionSet(backend, set);
  Expect(scores.total.completion_tokens == 0 &&
             scores.total.draft_rounds == 1 && scores.total.draft_tokens == 2 &&
             scores.total.grammar_tokens == 2 &&
             scores.total.grammar_accepted_tokens == 2 &&
             scores.total.lookup_tokens == 0,
         "known prompt tokens retain their grammar counters");
  set.generate = true;
  set.max_tokens = 4;
  set.copies = 2;
  set.cache_prompt = false;
  const auto reply = RunCompletionSet(backend, set);
  const auto& total = reply.total;
  Expect(total.completion_tokens == 8 && total.draft_rounds == 3 &&
             total.draft_tokens == 8 && total.draft_accepted_tokens == 4 &&
             total.grammar_tokens == 2 && total.grammar_accepted_tokens == 2 &&
             total.lookup_tokens == 6 && total.lookup_accepted_tokens == 2,
         "scoring counts once, lookup counts once per reply");
}

void TestPromptForms() {
  std::vector<RawPrompt> prompts;
  const auto read = [&](const std::string& text) {
    const auto body = Parse("{\"prompt\":" + text + "}");
    return ReadRawPrompts(body.find("prompt"), &prompts);
  };
  Expect(!read(R"("one")") && prompts.size() == 1 && !prompts[0].ids &&
             prompts[0].text == "one",
         "a text");
  Expect(!read("[5,6,7]") && prompts.size() == 1 && prompts[0].ids &&
             prompts[0].tokens == Ids{5, 6, 7},
         "token ids are one prompt");
  Expect(!read(R"(["a","b"])") && prompts.size() == 2 && prompts[1].text == "b",
         "texts in order");
  Expect(!read(R"([[1],[2,3],"c"])") && prompts.size() == 3 &&
             prompts[1].tokens == Ids{2, 3} && !prompts[2].ids,
         "lists of ids in order");
  for (const std::string bad :
       {"[]", "null", "true", "{}", "7", "[[]]", "[1.5]", "[-1]", "[1,\"a\"]",
        "[\"a\",1]", "[4294967296]", "[[1,[2]]]", "[null]"})
    Expect(read(bad).has_value(), "refused: " + bad);
  Expect(ReadRawPrompts(nullptr, &prompts).has_value(), "no prompt");
  std::string many = "[\"a\"";
  for (std::size_t i = 0; i < superroc::server::kMaxRawPrompts; ++i)
    many += ",\"a\"";
  Expect(read(many + "]").has_value(), "too many prompts");
}

void TestScoresAGivenText() {
  FakeBackend backend;
  const auto reply = RunCompletionSet(backend, Scoring({{.text = "abc"}}, 2));
  Expect(backend.calls.size() == 1, "one reading");
  const auto& call = backend.calls[0];
  Expect(call.prompt == Ids{1} && call.max_tokens == 3 && call.ignore_eos &&
             call.stops.empty() && call.sampling.given &&
             *call.sampling.given == Ids({'a', 'b', 'c'}) &&
             call.sampling.temperature == 0.0F &&
             call.sampling.repeat_penalty == 1.0F,
         "the text is read, not sampled");
  const auto& choice = reply.choices.items().at(0);
  Expect(choice.find("text")->str() == "abc" &&
             choice.find("finish_reason")->str() == "length",
         "the prompt comes back");
  const auto* logged = choice.find("logprobs");
  const auto& numbers = logged->find("token_logprobs")->items();
  Expect(logged->find("tokens")->items().size() == 3 && numbers.size() == 3,
         "a token in front of the text is not reported");
  Expect(std::abs(numbers[0].as_double() - FakeBackend::Number(1, 'a')) < 1e-9,
         "but gives the first one its number");
  Expect(
      std::abs(numbers[2].as_double() - FakeBackend::Number('b', 'c')) < 1e-9 &&
          logged->find("top_logprobs")->items()[2].members().size() == 2 &&
          logged->find("text_offset")->items()[2].as_double() == 2,
      "each token has its own");
  Expect(reply.total.prompt_tokens == 4 && reply.total.completion_tokens == 0,
         "a read text counts as the prompt");
}

void TestTokenIdsAsTheyAre() {
  FakeBackend backend;
  // Token 5 has no text in a reply, and still belongs to the prompt.
  auto set = Scoring({{.text = {}, .tokens = {'a', 5, 'b'}, .ids = true}}, 1);
  set.generate = true;
  set.max_tokens = 1;
  set.stop_sequences = {"x"};
  const auto reply = RunCompletionSet(backend, set);
  Expect(backend.calls.size() == 2 && backend.calls[0].prompt == Ids{'a'} &&
             *backend.calls[0].sampling.given == Ids({5, 'b'}) &&
             backend.calls[1].prompt == Ids({'a', 5, 'b'}) &&
             !backend.calls[1].sampling.given &&
             backend.calls[1].sampling.temperature == 0.7F &&
             backend.calls[1].stops.size() == 1,
         "read first, then answered with the request's own settings");
  const auto& choice = reply.choices.items().at(0);
  Expect(choice.find("text")->str() ==
             "a\x05"
             "bz",
         "prompt and reply");
  const auto* logged = choice.find("logprobs");
  const auto& numbers = logged->find("token_logprobs")->items();
  Expect(numbers.size() == 4 && numbers[0].is_null() &&
             logged->find("top_logprobs")->items()[0].is_null() &&
             !numbers[1].is_null() && !numbers[3].is_null(),
         "nothing stands in front of the first id");
  std::string all;
  for (const auto& token : logged->find("tokens")->items())
    all += token.str();
  Expect(all == choice.find("text")->str(), "the tokens make up the text");
  Expect(reply.total.prompt_tokens == 3 && reply.total.completion_tokens == 1,
         "usage of a scored prompt with a reply");
}

void TestSharedStartIsReadOnce() {
  FakeBackend backend;
  (void)RunCompletionSet(backend, Scoring({{.text = "question A"}}, 2));
  const auto reply =
      RunCompletionSet(backend, Scoring({{.text = "question BC"}}, 1));
  Expect(backend.calls.size() == 2 && backend.calls[1].prompt.size() == 10 &&
             *backend.calls[1].sampling.given == Ids({'B', 'C'}),
         "only what is new is read");
  FakeBackend fresh;
  const auto whole =
      RunCompletionSet(fresh, Scoring({{.text = "question BC"}}, 1));
  Expect(reply.choices.dump() == whole.choices.dump(),
         "and the answer is the same");
  (void)RunCompletionSet(backend, Scoring({{.text = "question BC"}}, 1));
  Expect(backend.calls.size() == 2, "a known text is not read again");
  (void)RunCompletionSet(backend, Scoring({{.text = "question BC"}}, 5));
  Expect(backend.calls.size() == 3 && backend.calls[2].prompt.size() == 1,
         "more alternatives need a new reading");
  auto apart = Scoring({{.text = "question BC"}}, 1);
  apart.cache_prompt = false;
  (void)RunCompletionSet(backend, apart);
  Expect(backend.calls.size() == 4 && backend.calls[3].prompt.size() == 1,
         "cache_prompt false reads all of it");
}

void TestOrderAndCopies() {
  FakeBackend backend;
  backend.sessions = 2;
  CompletionSet set;
  set.prompts = {{.text = "a"}, {.text = "bb"}, {.text = "ccc"}};
  set.copies = 2;
  set.max_tokens = 4;
  set.sampling.seed = 40;
  std::size_t finished = 0;
  const auto reply = RunCompletionSet(
      backend, set, [&](const Backend::Result&) { ++finished; });
  Expect(reply.choices.items().size() == 6 && backend.calls.size() == 6 &&
             finished == 6 && backend.most_open == 2 && backend.open == 0,
         "as many at once as there are sessions");
  for (std::size_t i = 0; i < 6; ++i) {
    Expect(reply.choices.items()[i].find("index")->as_double() == i &&
               backend.calls[i].text == set.prompts[i / 2].text &&
               backend.calls[i].sampling.seed ==
                   static_cast<std::int64_t>(40 + i % 2) &&
               reply.choices.items()[i].find("logprobs")->is_null(),
           "in the order of the prompts, each copy with its own seed");
  }
  Expect(reply.total.prompt_tokens == 9 && reply.total.completion_tokens == 24,
         "a prompt counts once");

  set.copies = 1;
  set.echo = true;
  const auto echoed = RunCompletionSet(backend, set);
  Expect(echoed.choices.items()[1].find("text")->str() == "bbzzzz" &&
             backend.calls.size() == 9,
         "without logprobs the prompt is only repeated");
}

void TestEchoCopies() {
  FakeBackend backend;
  backend.sessions = 3;
  auto set = Scoring({{.text = "abc"}, {.text = "abX"}}, 2);
  set.copies = 8;
  set.max_tokens = 2;
  set.generate = true;
  const auto reply = RunCompletionSet(backend, set);
  Expect(reply.choices.size() == 16 && backend.calls.size() == 18,
         "score each prompt once, then generate each copy");
  for (std::size_t i = 0; i < reply.choices.size(); ++i) {
    const auto& choice = reply.choices.items()[i];
    const auto& log = *choice.find("logprobs");
    const auto& offsets = log.find("text_offset")->items();
    Expect(choice.find("text")->str() == set.prompts[i / 8].text + "zz" &&
               log.find("tokens")->size() == 5 && offsets.size() == 5 &&
               offsets[3].as_double() == 3 && offsets[4].as_double() == 4,
           "scores stay with the right prompt across queued replies");
  }
}

void TestSharedPromptScores() {
  FakeBackend backend;
  backend.sessions = 3;
  auto set = Scoring({{.text = "abc"}, {.text = "wx"}}, 2);
  set.generate = true;
  set.max_tokens = 2;
  set.copies = 4;
  const auto first = RunCompletionSet(backend, set);
  Expect(first.choices.items().size() == 8 && backend.most_open == 3 &&
             backend.calls.size() == 10,
         "score each prompt once while copies overlap");
  for (std::size_t i = 0; i < 8; ++i) {
    const auto& row = first.choices.items()[i];
    const std::string expected = i < 4 ? "abczz" : "wxzz";
    const auto* logs = row.find("logprobs");
    const auto& words = logs->find("tokens")->items();
    const auto& offsets = logs->find("text_offset")->items();
    Expect(row.find("text")->str() == expected &&
               words.size() == expected.size() &&
               offsets.size() == words.size(),
           "prompt and suffix appear once in each answer");
    for (std::size_t j = 0; j < words.size(); ++j)
      Expect(words[j].str() == expected.substr(j, 1) &&
                 offsets[j].as_double() == j,
             "offsets continue through the generated suffix");
  }
  const auto cached = RunCompletionSet(backend, set);
  Expect(cached.choices.dump() == first.choices.dump() &&
             backend.calls.size() == 18,
         "warm prompt scores preserve all choices");
  set.cache_prompt = false;
  const auto fresh = RunCompletionSet(backend, set);
  Expect(fresh.choices.dump() == first.choices.dump() &&
             backend.calls.size() == 28,
         "explicit cache opt-out still reads each prompt");
}

void TestModelChange() {
  FakeBackend backend;
  auto set = Scoring({{.text = "abc"}}, 2);
  const auto first = RunCompletionSet(backend, set).choices.dump();
  // The served name and token ids are the same after a quant swap.
  backend.scores = std::make_shared<FakeBackend::Scores>();
  backend.adjustment = -1.0;
  const auto next = RunCompletionSet(backend, set).choices.dump();
  Expect(backend.calls.size() == 2 && first != next,
         "a replacement model must score the same text again");
  Expect(RunCompletionSet(backend, set).choices.dump() == next &&
             backend.calls.size() == 2,
         "the replacement still reuses its own scores");

  for (bool cache : {true, false}) {
    set.cache_prompt = cache;
    set.prompts = {{.text = "more"}};
    bool retriable = false;
    try {
      (void)RunCompletionSet(backend, set, [&](const Backend::Result&) {
        backend.scores = std::make_shared<FakeBackend::Scores>();
        backend.adjustment -= 1.0;
      });
    } catch (const superroc::server::TextGenerationError& error) {
      retriable = error.http_status() == 503;
    }
    Expect(retriable, "a reload during scoring requires a fresh request");
    const auto calls = backend.calls.size();
    set.cache_prompt = true;
    (void)RunCompletionSet(backend, set);
    Expect(backend.calls.size() == calls + 1,
           "late scores cannot populate a replacement model's cache");
  }
}

void TestEmptyEcho() {
  FakeBackend backend;
  for (bool bos : {false, true}) {
    backend.add_bos = bos;
    const auto empty = RunCompletionSet(backend, Scoring({{.text = ""}}, 1));
    const auto& choice = empty.choices.items().at(0);
    Expect(backend.calls.empty() && choice.find("text")->str().empty() &&
               empty.total.prompt_tokens == (bos ? 1U : 0U) &&
               choice.find("logprobs")->find("tokens")->items().empty(),
           "empty echo has no visible scores with or without a BOS");
  }
}

void TestSetTimings() {
  FakeBackend backend;
  CompletionSet set;
  set.prompts = {{.text = "abc"}};
  set.copies = 3;
  set.max_tokens = 1;
  const auto singles = RunCompletionSet(backend, set).total;
  Expect(singles.completion_tokens == 3 && singles.decode_ms == 0.0,
         "three independent single tokens have no decode interval");
  set.max_tokens = 2;
  const auto timed = RunCompletionSet(backend, set).total;
  Expect(timed.prompt_tokens == 4 && timed.prefill_tokens == 12 &&
             timed.prefill_ms == 9.0 && timed.completion_tokens == 6 &&
             timed.decode_ms == 15.0,
         "measure all generated copies, charge prompt usage once");
  set.echo = true;
  set.sampling.logprobs = true;
  const auto echoed = RunCompletionSet(backend, set).total;
  Expect(echoed.completion_tokens == 6 && echoed.decode_ms == 15.0 &&
             echoed.prefill_ms == 12.0 && echoed.prefill_tokens == 13,
         "scoring a prompt adds no generated tokens or decode time");
  FakeBackend missing;
  missing.missing_first_time = true;
  set.echo = false;
  const auto partial = RunCompletionSet(missing, set).total;
  Expect(partial.completion_tokens == 6 && partial.decode_ms == 0.0 &&
             partial.prefill_tokens == 12 && partial.prefill_ms == 0.0,
         "later copies cannot restore missing timings");
}

void TestScoreLifetime() {
  using Cache = superroc::server::ScoredTexts;
  using Reports = std::vector<Cache::Report>;
  Cache cache;
  const Ids ids{1, 2, 3};
  Reports reports(3);
  reports[1].top.resize(3);
  reports[1].text = "original";
  auto original = std::make_shared<const Reports>(reports);
  cache.Keep(ids, original, 3);
  Reports prefix;
  auto active = cache.Find(ids, 3, prefix);
  Expect(active && active == original && prefix.empty(),
         "complete hit borrows the same scores");
  original.reset();
  Expect(!cache.Find(ids, 1, prefix) && prefix.size() == 3 &&
             prefix[1].top.size() == 1 && (*active)[1].top.size() == 3,
         "asking for fewer alternatives leaves live readers unchanged");
  Expect(!cache.Find(Ids{1, 2}, 3, prefix) && prefix.size() == 2,
         "a shorter query never exposes a cached suffix");
  Expect(!cache.Find(Ids{1, 2, 7}, 3, prefix) && prefix.size() == 2,
         "a different ending gets only the common prefix");
  Expect(!cache.Find(ids, 4, prefix) && prefix.empty(),
         "too few alternatives clears the scratch prefix");
  reports[1].text = "replacement";
  const auto newer = std::make_shared<const Reports>(reports);
  std::thread writer([&] {
    for (int i = 0; i < 200; ++i)
      cache.Keep(ids, newer, 3);
  });
  for (int i = 0; i < 200; ++i) {
    auto current = cache.Find(ids, 3, prefix);
    Expect(current == active || current == newer,
           "the cache returns one complete snapshot");
  }
  writer.join();
  Expect(cache.Find(ids, 3, prefix) == newer && (*active)[1].text == "original",
         "new readers see replacement while old readers retain their scores");
  const Ids full(Cache::kMaxTokens, 9);
  cache.Keep(full, std::make_shared<const Reports>(full.size()), 0);
  Expect(!cache.Find(ids, 3, prefix) && prefix.empty() &&
             (*active)[1].top.size() == 3,
         "eviction cannot invalidate a reader");
}

void TestWhatGoesWrong() {
  FakeBackend backend;
  backend.client_left = true;
  Expect(
      RunCompletionSet(backend, Scoring({{.text = "ab"}}, 0)).total.cancelled,
      "the client left while the text was read");
  backend.client_left = false;
  backend.loses_a_token = true;
  bool failed = false;
  try {
    (void)RunCompletionSet(backend, Scoring({{.text = "ab"}}, 0));
  } catch (const std::runtime_error&) {
    failed = true;
  }
  Expect(failed, "half a reading is an error, not a shorter answer");
  backend.loses_a_token = false;
  failed = false;
  try {
    (void)RunCompletionSet(backend,
                           Scoring({{.text = std::string(100, 'a')}}, 0));
  } catch (const std::length_error&) {
    failed = true;
  }
  Expect(failed, "a text beyond the context is refused");
}

}  // namespace

int main() {
  TestDraftOrigins();
  TestPromptForms();
  TestScoresAGivenText();
  TestTokenIdsAsTheyAre();
  TestSharedStartIsReadOnce();
  TestOrderAndCopies();
  TestEchoCopies();
  TestSharedPromptScores();
  TestScoreLifetime();
  TestModelChange();
  TestEmptyEcho();
  TestSetTimings();
  TestWhatGoesWrong();
  std::cout << "completion_set_test: ok\n";
  return 0;
}
