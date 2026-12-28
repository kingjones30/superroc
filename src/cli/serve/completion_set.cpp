#include "src/cli/serve/completion_set.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

#include "src/cli/serve/logprobs_json.hpp"
#include "src/core/utf8.hpp"

namespace superroc::server {

namespace {

using Backend = TextGenerationBackend;
using Report = sampling::CapturedTokenLogprobs;

std::optional<std::string> ReadTokenIds(const json::Value& list,
                                        std::vector<std::uint32_t>* tokens) {
  if (list.items().empty())
    return "'prompt' holds an empty list of token ids";
  for (const auto& item : list.items()) {
    const double id = item.is_number() ? item.as_double() : -1.0;
    if (!(id >= 0.0) || id > std::numeric_limits<std::uint32_t>::max() ||
        std::floor(id) != id)
      return "a list of token ids in 'prompt' may only hold whole numbers "
             "from 0";
    tokens->push_back(static_cast<std::uint32_t>(id));
  }
  return std::nullopt;
}

// A prompt as tokens; the first `hidden` were put in front of its text.
struct Tokens {
  std::vector<std::uint32_t> all;
  std::size_t hidden{0};
};

Tokens TokensOf(const Backend& backend, const RawPrompt& prompt) {
  if (prompt.ids)
    return {.all = prompt.tokens, .hidden = 0};
  auto all = backend.tokenize(prompt.text, true);
  const auto text = backend.tokenize(prompt.text, false);
  if (!all || !text)
    throw std::invalid_argument("this model cannot score a given text");
  const std::size_t hidden = all->size() - std::min(all->size(), text->size());
  return {.all = std::move(*all), .hidden = hidden};
}

// Adds what a run cost. Its prompt counts only where `prompt` says so.
void AddRun(const Backend::Result& run, bool prompt, Backend::Result* total) {
  if (total->ttft_ms == 0.0)
    total->ttft_ms = run.ttft_ms;
  if (prompt) {
    total->prompt_tokens += run.prompt_tokens;
    total->cached_prompt_tokens += run.cached_prompt_tokens;
  }
  total->completion_tokens += run.completion_tokens;
  total->prefill_tokens += run.prefill_tokens;
  total->prefill_ms += run.prefill_ms;
  total->decode_ms += run.decode_ms;
  total->draft_rounds += run.draft_rounds;
  total->draft_tokens += run.draft_tokens;
  total->draft_accepted_tokens += run.draft_accepted_tokens;
  total->mean_inter_token_ms =
      std::max(total->mean_inter_token_ms, run.mean_inter_token_ms);
  total->max_inter_token_ms =
      std::max(total->max_inter_token_ms, run.max_inter_token_ms);
}

class Runner {
public:
  Runner(Backend& backend, const CompletionSet& set,
         const std::function<void(const Backend::Result&)>& finished)
      : backend_(backend), set_(set), finished_(finished) {}
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;
  // An error or a client that left ends what still runs.
  ~Runner() {
    for (const auto& run : running_)
      run.request->Cancel();
  }

  CompletionSetReply Run() {
    reply_.choices = json::Value::array();
    // Several sessions answer several prompts at once.
    const std::size_t together =
        std::max<std::size_t>(1, backend_.session_states().size());
    for (const auto& prompt : set_.prompts) {
      Echo echo;
      if (set_.echo)
        echo.text = prompt.ids ? backend_.detokenize(prompt.tokens).value_or("")
                               : prompt.text;
      const bool scores = set_.echo && set_.sampling.logprobs;
      if (scores && !Score(TokensOf(backend_, prompt), &echo))
        return std::move(reply_);
      if (!set_.generate) {
        reply_.total.prompt_tokens += prompt.ids
                                          ? prompt.tokens.size()
                                          : backend_.count_tokens(prompt.text);
        for (std::size_t copy = 0; copy < set_.copies; ++copy)
          AddChoice(echo, nullptr);
        continue;
      }
      for (std::size_t copy = 0; copy < set_.copies; ++copy) {
        while (running_.size() >= together)
          if (!FinishOldest())
            return std::move(reply_);
        running_.push_back({echo, Start(prompt, copy), copy == 0});
      }
      // What was just read is still in the session.
      while (scores && !running_.empty())
        if (!FinishOldest())
          return std::move(reply_);
    }
    while (!running_.empty())
      if (!FinishOldest())
        break;
    return std::move(reply_);
  }

private:
  struct Echo {
    std::string text;
    std::vector<Report> reports;
  };
  struct Running {
    Echo echo;
    std::shared_ptr<Backend::GenerationRequest> request;
    bool first;
  };

  std::shared_ptr<Backend::GenerationRequest> Start(const RawPrompt& prompt,
                                                    std::size_t copy) {
    auto sampling = set_.sampling;
    if (sampling.seed >= 0)
      sampling.seed += static_cast<std::int64_t>(copy);
    if (prompt.ids)
      return backend_.start_tokens(prompt.tokens, set_.max_tokens, sampling,
                                   set_.is_cancelled, false, set_.ignore_eos,
                                   set_.client_id, set_.stop_sequences, false,
                                   set_.cache_prompt);
    return backend_.start_complete(prompt.text, set_.max_tokens, sampling,
                                   set_.is_cancelled, false, set_.ignore_eos,
                                   set_.client_id, set_.stop_sequences, false,
                                   set_.cache_prompt);
  }

  bool FinishOldest() {
    const auto run = std::move(running_.front());
    running_.pop_front();
    const auto result = run.request->Wait();
    if (finished_)
      finished_(result);
    if (result.cancelled) {
      reply_.total.cancelled = true;
      return false;
    }
    AddRun(result, run.first, &reply_.total);
    AddChoice(run.echo, &result);
    return true;
  }

  // Lets the model read the text: it says what it expects at every token and
  // gets the text's own token as the reply. False when the client left.
  bool Score(const Tokens& prompt, Echo* echo) {
    const auto& tokens = prompt.all;
    if (const auto context = backend_.max_context();
        context > 0 && tokens.size() > context)
      throw std::length_error(
          "the prompt has " + std::to_string(tokens.size()) +
          " tokens, but the context holds " + std::to_string(context));
    const auto top_n = set_.sampling.logprobs_top_n;
    auto& known = backend_.scored_texts();
    std::vector<Report> reports;
    if (set_.cache_prompt)
      reports = known.Find(tokens, top_n);
    if (reports.empty()) {
      // Nothing stands in front of the first token.
      Report& first = reports.emplace_back();
      first.token = tokens.front();
      first.logprob = std::numeric_limits<double>::quiet_NaN();
      first.text = backend_.detokenize(std::span(tokens).first(1)).value_or("");
    }
    if (reports.size() < tokens.size()) {
      const auto split =
          tokens.begin() + static_cast<std::ptrdiff_t>(reports.size());
      sampling::SamplingConfig reading;
      reading.logprobs = true;
      reading.logprobs_top_n = top_n;
      reading.given = std::make_shared<const std::vector<sampling::TokenId>>(
          split, tokens.end());
      auto result =
          backend_
              .start_tokens({tokens.begin(), split}, reading.given->size(),
                            reading, set_.is_cancelled, false, true,
                            set_.client_id, {}, false, set_.cache_prompt)
              ->Wait();
      const bool complete =
          !result.cancelled &&
          std::ranges::equal(result.tokens, *reading.given) &&
          result.token_logprobs.size() == result.tokens.size();
      // The text was read, not written.
      result.completion_tokens = 0;
      if (finished_)
        finished_(result);
      if (result.cancelled) {
        reply_.total.cancelled = true;
        return false;
      }
      if (!complete)
        throw std::runtime_error("the prompt was not read to its end");
      AddRun(result, false, &reply_.total);
      for (std::size_t i = 0; i < result.tokens.size(); ++i) {
        auto& report =
            reports.emplace_back(std::move(result.token_logprobs[i]));
        // The text of a control token too, which a reply does not show.
        report.text =
            backend_.detokenize(std::span(result.tokens).subspan(i, 1))
                .value_or(std::move(report.text));
      }
      if (set_.cache_prompt)
        known.Keep(tokens, reports, top_n);
    }
    echo->reports.assign(
        std::make_move_iterator(reports.begin() +
                                static_cast<std::ptrdiff_t>(prompt.hidden)),
        std::make_move_iterator(reports.end()));
    return true;
  }

  void AddChoice(const Echo& echo, const Backend::Result* result) {
    json::Value choice = json::Value::object();
    choice["text"] = core::Utf8Decoder{}.Push(
        echo.text + (result != nullptr ? result->text : std::string()), true);
    choice["index"] = static_cast<long long>(reply_.choices.items().size());
    choice["logprobs"] = json::Value();
    if (set_.sampling.logprobs) {
      auto reports = echo.reports;
      if (result != nullptr)
        reports.insert(reports.end(), result->token_logprobs.begin(),
                       result->token_logprobs.end());
      choice["logprobs"] = CompletionLogprobsJson(reports);
    }
    const bool limited =
        result == nullptr ||
        result->finish_reason == Backend::FinishReason::kLength;
    choice["finish_reason"] = limited ? "length" : "stop";
    reply_.choices.push_back(std::move(choice));
  }

  Backend& backend_;
  const CompletionSet& set_;
  const std::function<void(const Backend::Result&)>& finished_;
  std::deque<Running> running_;
  CompletionSetReply reply_;
};

}  // namespace

std::optional<std::string> ReadRawPrompts(const json::Value* input,
                                          std::vector<RawPrompt>* prompts) {
  prompts->clear();
  if (input != nullptr && input->is_string()) {
    prompts->push_back({.text = input->str(), .tokens = {}, .ids = false});
    return std::nullopt;
  }
  if (input == nullptr || !input->is_array() || input->items().empty())
    return "'prompt' must be a string, a list of token ids, or a list of "
           "strings or of such lists";
  if (input->items().front().is_number()) {
    auto& prompt = prompts->emplace_back();
    prompt.ids = true;
    return ReadTokenIds(*input, &prompt.tokens);
  }
  if (input->items().size() > kMaxRawPrompts)
    return "'prompt' may hold up to " + std::to_string(kMaxRawPrompts) +
           " prompts";
  for (const auto& item : input->items()) {
    auto& prompt = prompts->emplace_back();
    if (item.is_string()) {
      prompt.text = item.str();
    } else if (item.is_array()) {
      prompt.ids = true;
      if (auto error = ReadTokenIds(item, &prompt.tokens))
        return error;
    } else {
      return "a list in 'prompt' may only hold strings or lists of token ids";
    }
  }
  return std::nullopt;
}

CompletionSetReply RunCompletionSet(
    TextGenerationBackend& backend, const CompletionSet& set,
    const std::function<void(const TextGenerationBackend::Result&)>& finished) {
  return Runner(backend, set, finished).Run();
}

}  // namespace superroc::server
