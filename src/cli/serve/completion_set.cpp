#include "src/cli/serve/completion_set.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

#include "src/cli/serve/generation_metrics.hpp"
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
  AddGenerationWork(run, total);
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
    if (set_.echo && set_.sampling.logprobs)
      scores_ = backend_.scored_texts();
    // Several sessions answer several prompts at once.
    const std::size_t together =
        std::max<std::size_t>(1, backend_.session_states().size());
    for (const auto& prompt : set_.prompts) {
      // All copies of a prompt use the same immutable text and scores.
      std::shared_ptr<Echo> echo;
      const bool scores = set_.echo && set_.sampling.logprobs;
      if (set_.echo) {
        echo = std::make_shared<Echo>();
        echo->text = prompt.ids
                         ? backend_.detokenize(prompt.tokens).value_or("")
                         : prompt.text;
        if (scores && !Score(TokensOf(backend_, prompt), echo.get()))
          return std::move(reply_);
      }
      if (!set_.generate) {
        reply_.total.prompt_tokens += prompt.ids
                                          ? prompt.tokens.size()
                                          : backend_.count_tokens(prompt.text);
        for (std::size_t copy = 0; copy < set_.copies; ++copy)
          AddChoice(echo.get(), nullptr);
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
    if (scores_ && !reply_.total.cancelled &&
        scores_ != backend_.scored_texts())
      throw TextGenerationError(
          TextGenerationErrorCode::kSchedulerStopping,
          "model changed while scoring, retry the request");
    return std::move(reply_);
  }

private:
  struct Echo {
    std::string text;
    ScoredTexts::Scores reports;
    std::size_t hidden{0};
  };
  struct Running {
    std::shared_ptr<const Echo> echo;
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
    AddChoice(run.echo.get(), &result);
    return true;
  }

  // Lets the model read the text: it says what it expects at every token and
  // gets the text's own token as the reply. False when the client left.
  bool Score(const Tokens& prompt, Echo* echo) {
    const auto& tokens = prompt.all;
    // Empty text on a model without a BOS has no token to score.
    if (tokens.empty())
      return true;
    if (const auto context = backend_.max_context();
        context > 0 && tokens.size() > context)
      throw std::length_error(
          "the prompt has " + std::to_string(tokens.size()) +
          " tokens, but the context holds " + std::to_string(context));
    const auto top_n = set_.sampling.logprobs_top_n;
    auto& known = *scores_;
    std::vector<Report> reports;
    echo->hidden = prompt.hidden;
    if (set_.cache_prompt) {
      echo->reports = known.Find(tokens, top_n, reports);
      if (echo->reports)
        return true;
    }
    if (reports.empty()) {
      // Nothing stands in front of the first token.
      Report& first = reports.emplace_back();
      first.token = tokens.front();
      first.logprob = std::numeric_limits<double>::quiet_NaN();
      first.text = backend_.detokenize(std::span(tokens).first(1)).value_or("");
    }
    const bool extend = reports.size() < tokens.size();
    if (extend) {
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
      result.reasoning_tokens = 0;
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
    }
    echo->reports =
        std::make_shared<const std::vector<Report>>(std::move(reports));
    if (extend && set_.cache_prompt)
      known.Keep(tokens, echo->reports, top_n);
    return true;
  }

  void AddChoice(const Echo* echo, const Backend::Result* result) {
    json::Value choice = json::Value::object();
    std::string text;
    if (echo)
      text = echo->text;
    if (result)
      text += result->text;
    choice["text"] = core::Utf8Decoder{}.Push(text, true);
    choice["index"] = static_cast<long long>(reply_.choices.items().size());
    choice["logprobs"] = json::Value();
    if (set_.sampling.logprobs) {
      using Reports = std::span<const Report>;
      choice["logprobs"] = CompletionLogprobsJson(
          echo && echo->reports ? Reports(*echo->reports).subspan(echo->hidden)
                                : Reports{},
          0, result ? Reports(result->token_logprobs) : Reports{});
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
  std::shared_ptr<ScoredTexts> scores_;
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
