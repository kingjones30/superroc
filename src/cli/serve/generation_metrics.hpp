#ifndef SUPERROC_SERVER_GENERATION_METRICS_HPP_
#define SUPERROC_SERVER_GENERATION_METRICS_HPP_

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/core/json.hpp"

namespace superroc::server {

// Process-wide `/metrics` values. Token counters advance per prefill chunk and
// per generated token, so scrapes see work while requests are still running.
namespace detail {
inline std::atomic<std::uint64_t>& DeviceLostTotal() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalPromptTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalGenTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
// Request totals below are added once per request when it finishes.
inline std::atomic<std::uint64_t>& TotalCachedPromptTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<double>& TotalPromptSeconds() {
  static std::atomic<double> seconds{0.0};
  return seconds;
}
inline std::atomic<double>& TotalGenSeconds() {
  static std::atomic<double> seconds{0.0};
  return seconds;
}
inline std::atomic<std::uint64_t>& MaxSequenceTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalDraftRounds() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalDraftTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalDraftAcceptedTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalLookupTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalLookupAcceptedTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<double>& LastPromptSpeed() {
  static std::atomic<double> val{0.0};
  return val;
}
inline std::atomic<double>& LastGenSpeed() {
  static std::atomic<double> val{0.0};
  return val;
}
// Schedulers add their own deltas, so a draining scheduler and its
// replacement can both contribute during a model reload.
inline std::atomic<std::int64_t>& RequestsProcessing() {
  static std::atomic<std::int64_t> count{0};
  return count;
}
inline std::atomic<std::int64_t>& RequestsDeferred() {
  static std::atomic<std::int64_t> count{0};
  return count;
}
}  // namespace detail

inline double PrefillTokensPerSecond(
    const TextGenerationBackend::Result& result) {
  return result.prefill_ms > 0.0 ? static_cast<double>(result.prefill_tokens) *
                                       1000.0 / result.prefill_ms
                                 : 0.0;
}

/// One emitted token has no first-to-last interval. Keep this rule common
/// to API usage, timings, logs and the last measured generation rate.
inline double DecodeTokensPerSecond(
    const TextGenerationBackend::Result& result) {
  return result.completion_tokens > 1 && result.decode_ms > 0.0
             ? static_cast<double>(result.completion_tokens) * 1000.0 /
                   result.decode_ms
             : 0.0;
}

/// Shared by completion sets and teams. Sum executed work, even if it
/// overlapped. Each caller decides which prompt, cache hit and TTFT to bill.
/// Missing time for counted work makes the aggregate rate unknown.
inline void AddGenerationWork(const TextGenerationBackend::Result& run,
                              TextGenerationBackend::Result* total) {
  const auto elapsed = [](std::size_t tokens, double ms, std::size_t more,
                          double extra_ms) {
    if ((tokens && !(ms > 0.0)) || (more && !(extra_ms > 0.0)))
      return 0.0;
    const double sum = (tokens ? ms : 0.0) + (more ? extra_ms : 0.0);
    return std::isfinite(sum) ? sum : 0.0;
  };
  total->prefill_ms = elapsed(total->prefill_tokens, total->prefill_ms,
                              run.prefill_tokens, run.prefill_ms);
  // GenerationTimings treats a lone token as having no decode window.
  total->decode_ms = total->completion_tokens == 1 || run.completion_tokens == 1
                         ? 0.0
                         : elapsed(total->completion_tokens, total->decode_ms,
                                   run.completion_tokens, run.decode_ms);
  total->completion_tokens += run.completion_tokens;
  total->reasoning_tokens += run.reasoning_tokens;
  total->prefill_tokens += run.prefill_tokens;
  total->prefill_chunks += run.prefill_chunks;
  total->active_decode_prefill_chunks += run.active_decode_prefill_chunks;
  total->max_prefill_chunk_tokens =
      std::max(total->max_prefill_chunk_tokens, run.max_prefill_chunk_tokens);
  total->multi_token_steps += run.multi_token_steps;
  total->multi_token_selections += run.multi_token_selections;
  total->draft_rounds += run.draft_rounds;
  total->draft_tokens += run.draft_tokens;
  total->draft_accepted_tokens += run.draft_accepted_tokens;
  total->lookup_tokens += run.lookup_tokens;
  total->lookup_accepted_tokens += run.lookup_accepted_tokens;
  total->grammar_tokens += run.grammar_tokens;
  total->grammar_accepted_tokens += run.grammar_accepted_tokens;
}

/// Adds one finished request to the request totals and speed gauges. The
/// scheduler calls this when a request ends, whether or not its client reads
/// the result; failed requests are not added.
inline void RecordRequestMetrics(const TextGenerationBackend::Result& result) {
  const auto add_seconds = [](std::atomic<double>& total, double ms) {
    double current = total.load(std::memory_order_relaxed);
    while (!total.compare_exchange_weak(current, current + ms / 1000.0,
                                        std::memory_order_relaxed)) {
    }
  };
  detail::TotalCachedPromptTokens().fetch_add(
      std::min(result.cached_prompt_tokens, result.prompt_tokens),
      std::memory_order_relaxed);
  add_seconds(detail::TotalPromptSeconds(), result.prefill_ms);
  add_seconds(detail::TotalGenSeconds(), result.decode_ms);
  const std::uint64_t sequence_tokens =
      result.prompt_tokens + result.completion_tokens;
  std::uint64_t max_tokens =
      detail::MaxSequenceTokens().load(std::memory_order_relaxed);
  while (max_tokens < sequence_tokens &&
         !detail::MaxSequenceTokens().compare_exchange_weak(
             max_tokens, sequence_tokens, std::memory_order_relaxed)) {
  }
  detail::TotalDraftRounds().fetch_add(result.draft_rounds,
                                       std::memory_order_relaxed);
  detail::TotalDraftTokens().fetch_add(result.draft_tokens,
                                       std::memory_order_relaxed);
  detail::TotalDraftAcceptedTokens().fetch_add(result.draft_accepted_tokens,
                                               std::memory_order_relaxed);
  detail::TotalLookupTokens().fetch_add(result.lookup_tokens,
                                        std::memory_order_relaxed);
  detail::TotalLookupAcceptedTokens().fetch_add(result.lookup_accepted_tokens,
                                                std::memory_order_relaxed);
  const double prompt_per_second = PrefillTokensPerSecond(result);
  const double tok_per_sec = DecodeTokensPerSecond(result);

  if (prompt_per_second > 0.0) {
    detail::LastPromptSpeed().store(prompt_per_second,
                                    std::memory_order_relaxed);
  }
  if (tok_per_sec > 0.0) {
    detail::LastGenSpeed().store(tok_per_sec, std::memory_order_relaxed);
  }
}

/// How a reply ended, as the logs name it.
[[nodiscard]] inline std::string_view FinishName(
    const TextGenerationBackend::Result& result) {
  using Reason = TextGenerationBackend::FinishReason;
  if (result.cancelled || result.finish_reason == Reason::kCancelled)
    return "cancelled";
  return result.finish_reason == Reason::kLength         ? "length"
         : result.finish_reason == Reason::kStopSequence ? "stop_sequence"
                                                         : "stop";
}

/// `reasoning`: the thinking settings of a chat request, to say where its
/// reply length made the server's limit shorter.
inline std::string GenerationLogDetails(
    const TextGenerationBackend::Result& result,
    const ReasoningOptions& reasoning = {}) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(1)
      << "prompt_tokens=" << result.prompt_tokens
      << " prefill_tokens=" << result.prefill_tokens
      << " generated_tokens=" << result.completion_tokens
      << " finish=" << FinishName(result) << " cache="
      << (result.cache_disk_hit ? "disk"
          : result.cache_hit    ? "memory"
                                : "miss")
      << " cached_tokens=" << result.cached_prompt_tokens
      << " cache_restore_ms=" << result.cache_restore_ms
      << " queue_depth=" << result.queue_depth_at_submit
      << " resident_at_admission=" << result.resident_requests_at_admission
      << " queue_ms=" << result.queue_ms
      << " shared_prefix_wait_ms=" << result.shared_prefix_wait_ms
      << " ttft_ms=" << result.ttft_ms
      << " prefill_tail_ms=" << result.prefill_tail_ms
      << " prefill_tps=" << PrefillTokensPerSecond(result)
      << " decode_tps=" << DecodeTokensPerSecond(result)
      << " batch_width=" << result.physical_execution_width
      << " plan=" << result.execution_plan
      << " draft_accepted=" << result.draft_accepted_tokens
      << " draft_proposed=" << result.draft_tokens
      << " draft_rounds=" << result.draft_rounds;
  if (result.component_cache)
    out << " cache_schema=component-cache-v1 cache_reuse="
        << result.component_cache->reuse
        << " cache_captures=" << result.component_cache->captures
        << " cache_captured_capacity_bytes="
        << result.component_cache->captured_bytes
        << " cache_global_ledger_bytes="
        << result.component_cache->ledger.total_bytes;
  if (result.draft_tokens > 0)
    out << " acceptance_pct="
        << 100.0 * result.draft_accepted_tokens / result.draft_tokens;
  if (result.lookup_tokens > 0)
    out << " lookup_accepted=" << result.lookup_accepted_tokens
        << " lookup_proposed=" << result.lookup_tokens;
  if (result.grammar_tokens > 0)
    out << " grammar_accepted=" << result.grammar_accepted_tokens
        << " grammar_proposed=" << result.grammar_tokens;
  if (result.ngram_rows > 0)
    out << " ngram_rows=" << result.ngram_rows
        << " ngram_dedup_rows=" << result.ngram_dedup_rows
        << " ngram_cache_hits=" << result.ngram_cache_hits
        << " ngram_disk_reads=" << result.ngram_disk_reads;
  if (result.cache_snapshot_bytes > 0)
    out << " cache_snapshot_bytes=" << result.cache_snapshot_bytes;
  if (result.cache_disk_queued_bytes > 0)
    out << " cache_disk_queued_bytes=" << result.cache_disk_queued_bytes;
  if (!result.cache_hit && !result.cache_miss_reason.empty())
    out << " cache_miss_reason=" << result.cache_miss_reason
        << " common_prefix_tokens=" << result.cache_common_prefix_tokens
        << " nearest_checkpoint_tokens=" << result.cache_checkpoint_tokens;
  out << " loop_guard_fired=" << (result.loop_guard_fired ? 1 : 0)
      << " answer_watch_fired=" << (result.answer_watch_fired ? 1 : 0);
  if (reasoning.answer_reserve && reasoning.budget_tokens)
    out << " reasoning_budget=" << *reasoning.budget_tokens
        << " reasoning_budget_for=answer";
  if (reasoning.shortened_from && reasoning.budget_tokens)
    out << " reasoning_budget=" << *reasoning.budget_tokens
        << " reasoning_budget_shortened_from=" << *reasoning.shortened_from;
  if (const auto& d = result.decider; d.mode != ReasoningDecider::kOff) {
    out << " decider=" << ReasoningDeciderName(d.mode)
        << " choice_at=" << d.choice_at << " choice_closed=" << d.choice_closed
        << " repeated_at=" << d.repeated_at << " stalled_at=" << d.stalled_at
        << " stall_period=" << d.period;
    if (d.mode == ReasoningDecider::kObserve)
      out << " choice_peak=" << static_cast<unsigned>(d.choice_peak)
          << " choice_changed=" << d.choice_changed;
  }
  return out.str();
}

/// Timed prefill counts work actually executed; usage counts the full prompt.
inline json::Value GenerationTimings(
    const TextGenerationBackend::Result& result) {
  json::Value timings = json::Value::object();
  timings["prompt_n"] = result.prefill_tokens;
  timings["prompt_ms"] = result.prefill_ms;
  timings["prompt_per_token_ms"] =
      result.prefill_tokens > 0
          ? result.prefill_ms / static_cast<double>(result.prefill_tokens)
          : 0.0;
  timings["prompt_per_second"] = PrefillTokensPerSecond(result);
  timings["predicted_n"] = result.completion_tokens;
  // First-to-last emitted token has no window with fewer than two tokens,
  // and the wall time of a lone decode step is queue jitter, not a rate.
  // Report the llama.cpp pair (0 ms, 0 per second) instead of a fabricated
  // spike; lemonade's bench reads predicted_per_second directly.
  const bool predicted_timed = result.completion_tokens > 1;
  timings["predicted_ms"] = predicted_timed ? result.decode_ms : 0.0;
  timings["predicted_per_token_ms"] =
      predicted_timed
          ? result.decode_ms / static_cast<double>(result.completion_tokens)
          : 0.0;
  timings["predicted_per_second"] = DecodeTokensPerSecond(result);
  timings["cache_n"] = result.cached_prompt_tokens;
  timings["cache_restore_ms"] = result.cache_restore_ms;
  timings["cache_snapshot_ms"] = result.cache_snapshot_ms;
  timings["cache_disk_enqueue_ms"] = result.cache_disk_enqueue_ms;
  if (result.multi_token_steps) {
    timings["multi_token_steps"] = result.multi_token_steps;
    timings["multi_token_selections"] = result.multi_token_selections;
  }
  timings["draft_rounds"] = result.draft_rounds;
  timings["draft_n"] = result.draft_tokens;
  timings["draft_n_accepted"] = result.draft_accepted_tokens;
  if (result.component_cache)
    timings["component_cache"] = ComponentCacheJson(*result.component_cache);
  if (result.lookup_tokens > 0) {
    timings["lookup_n"] = result.lookup_tokens;
    timings["lookup_n_accepted"] = result.lookup_accepted_tokens;
  }
  if (result.grammar_tokens > 0) {
    timings["grammar_n"] = result.grammar_tokens;
    timings["grammar_n_accepted"] = result.grammar_accepted_tokens;
  }
  return timings;
}

/// llama-server `prompt_progress` object for streamed `return_progress`.
inline json::Value PromptProgressJson(
    const TextGenerationBackend::PromptProgress& progress) {
  json::Value value = json::Value::object();
  value["total"] = progress.total;
  value["cache"] = progress.cache;
  value["processed"] = progress.processed;
  value["time_ms"] = progress.time_ms;
  return value;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GENERATION_METRICS_HPP_
