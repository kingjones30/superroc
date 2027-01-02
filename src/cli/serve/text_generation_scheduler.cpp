#include "src/cli/serve/text_generation_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "src/cli/serve/drafter_watch.hpp"
#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/core/cache_timeline.hpp"
#include "src/core/env.hpp"
#include "src/core/prompt_limit.hpp"
#include "src/core/spec_request_tag.hpp"
#include "src/core/thought_quotes.hpp"

namespace superroc::server {
namespace {

constexpr std::size_t kDecodeProgressInterval = 50;
constexpr std::size_t kNoSession = std::numeric_limits<std::size_t>::max();

struct OutputBudget {
  explicit OutputBudget(std::size_t byte_limit) : limit(byte_limit) {}

  [[nodiscard]] bool TryReserve(std::size_t bytes) noexcept {
    std::size_t current = buffered_bytes.load(std::memory_order_relaxed);
    while (current <= limit && bytes <= limit - current) {
      const std::size_t updated = current + bytes;
      if (buffered_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        std::size_t high_water =
            max_buffered_bytes.load(std::memory_order_relaxed);
        while (high_water < updated &&
               !max_buffered_bytes.compare_exchange_weak(
                   high_water, updated, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
        }
        return true;
      }
    }
    return false;
  }

  void Release(std::size_t bytes) noexcept {
    if (bytes > 0) {
      buffered_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
    }
  }

  const std::size_t limit;
  std::atomic<std::size_t> buffered_bytes{0};
  std::atomic<std::size_t> max_buffered_bytes{0};
};

struct ScheduledRequest;

/// Requests holding each execution session, for `/slots`. No other mutex is
/// acquired while this table's mutex is held.
struct SessionTable {
  explicit SessionTable(std::size_t count) : requests(count) {}

  std::mutex mutex;
  std::vector<std::shared_ptr<const ScheduledRequest>> requests;
};

/// Wakes the scheduler thread out of a wait. A request and the thread of its
/// prompt copy can outlive the scheduler, so each holds its own reference.
struct SchedulerSignal {
  void Ring() noexcept {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      rung = true;
    }
    condition.notify_all();
  }

  std::mutex mutex;
  std::condition_variable condition;
  /// Something changed since the last wait. Requires mutex.
  bool rung{false};
};

struct ScheduledRequest {
  std::uint64_t id{0};
  /// The HTTP request id bound when the request was submitted (trace join key).
  std::string trace_request_id;
  std::string client_id{"anonymous"};
  std::vector<TextRunnerToken> prompt;
  std::shared_ptr<const TextPromptContext> prompt_context;
  // Remember worker, budget and vision hints after moving them into the lease.
  bool had_prompt_context{false};
  std::shared_ptr<ReplyRows> reply_rows;
  bool plain_worker{false};
  bool cache_prompt{true};
  std::size_t cache_prefix_tokens{0};
  bool stop_at_eos{true};
  bool warmup{false};
  std::size_t token_limit{1};
  sampling::SamplingConfig sampling;
  // Marks an end of the thought that the thought only quotes.
  sampling::ThoughtQuotes quotes;
  TextGenerationScheduler::CancellationCheck external_cancellation;
  bool publish_token_pieces{false};
  // Scheduler-thread only. Bound the number of short streams allowed
  // ahead of a buffered request already holding a runner lease.
  unsigned stream_passes{0};
  bool publish_prompt_progress{false};
  TextGenerationScheduler::Clock::time_point request_start;
  TextGenerationScheduler::Clock::time_point stream_start_deadline;
  std::optional<TextGenerationScheduler::Clock::time_point> deadline;
  /// The caller set the deadline. One that comes from the server's own limit
  /// holds for every request alike and says nothing about this one, so only a
  /// caller's deadline keeps a request out of shared and reordered prompts.
  bool own_deadline{false};
  std::size_t max_output_bytes{0};
  std::size_t max_buffered_output_bytes{0};
  std::shared_ptr<OutputBudget> output_budget;
  std::shared_ptr<SessionTable> sessions;
  std::shared_ptr<SchedulerSignal> signal;

  std::atomic<bool> cancellation_requested{false};
  std::atomic<TextRequestPhase> phase{TextRequestPhase::kQueued};

  TextRunnerPool::Request runner_request;
  TextGenerationScheduler::Result result;
  std::optional<TextGenerationScheduler::Clock::time_point> previous_token;
  std::chrono::duration<double, std::milli> inter_token_total{0};
  std::size_t inter_token_samples{0};
  std::size_t last_decode_progress_tokens{0};
  double last_decode_progress_ms{0.0};
  std::optional<TextGenerationScheduler::Clock::time_point> prefill_start;
  bool decode_due{false};
  // End of the last successful step, measured from the start of the reply.
  // The generation trace compares it with the published token count.
  std::size_t confirmed_end{0};
  std::optional<TextRunnerToken> preview_token;
  bool shared_admission{false};
  std::exception_ptr first_token_failure;
  bool advance_pending{false};
  bool preview_stops{false};
  std::size_t generated_output_bytes{0};
  // Byte offset of each logprobs report's token in the unfiltered output,
  // parallel to result.token_logprobs.
  std::vector<std::size_t> logprob_starts;
  StopSequenceFilter stop_filter;
  // Null when only the model, a stop sequence or a limit ends the reply.
  ChatRequest::ReplyEnd reply_end;
  // Empty unless a call written as text is turned into a real one. `held` are
  // the tokens of the answer that may still open such a call: the model has
  // written them, the client has not seen them.
  std::optional<TextCallWatch> text_calls;
  bool text_calls_watched{false};  ///< stays set when the watch is over
  std::vector<TextDecodeSelection> held;
  // The reply is over with the last token of its last step, so nothing of
  // what the step ran has to be taken back.
  bool step_ends_reply{false};

  std::mutex output_mutex;
  std::condition_variable output_condition;
  struct QueuedPiece {
    std::string text;
    // Parallel to the piece's token: present only when the runner captured
    // logprobs for it. Empty pieces (heartbeats, progress) carry none.
    std::optional<TextGenerationBackend::TokenMeta> meta;
  };
  std::deque<QueuedPiece> output_pieces;
  // Guarded by output_mutex. While a step publishes its tokens the reader
  // leaves them, the last `step_pieces` of the queue, where they are and is
  // not woken for them (see StepOutput).
  bool step_open{false};
  std::size_t step_pieces{0};
  std::optional<TextGenerationBackend::PromptProgress> pending_progress;
  // Set by the transport before Wait when it consumes per-token logprobs.
  TextGenerationBackend::TokenMetaCallback token_meta_callback;
  TextGenerationBackend::DrainedCallback drained_callback;
  // Set at admission for streams; the consumer reports its start at most once.
  bool admitted{false};
  std::size_t buffered_output_bytes{0};
  // A stalled consumer trips backpressure on every token, so the debug line is
  // written once per request. Only the scheduler thread touches this.
  bool backpressure_logged{false};
  // The reasoning loop guard's firing line is written once per request, the
  // first step whose sampler reports it. Only the scheduler thread touches
  // this.
  bool loop_guard_fired_logged{false};
  bool token_times{false};
  // Only the scheduler worker changes this, from admission through cleanup.
  bool counted_processing{false};
  // Admission waits at most once for a resident request to publish the
  // prompt prefix both share. Only the scheduler thread touches these.
  std::shared_ptr<ScheduledRequest> prefix_leader;
  std::size_t prefix_position{0};
  bool prefix_considered{false};
  std::optional<TextGenerationScheduler::Clock::time_point> prefix_wait_start;
  // Admission also waits, once and bounded, for a disk job writing a much
  // deeper prefix of the prompt (a conversation larger than the RAM budget).
  std::optional<TextGenerationScheduler::Clock::time_point>
      publication_wait_start;
  bool publication_waiting{false};
  TextPendingPublication publication;
  detail::PublicationWaitEstimate::Milliseconds publication_wait_limit{};
  // The held `/slots` session while counted_processing is set. Only the
  // scheduler worker changes it.
  std::size_t session{kNoSession};
  // Copies of result counters for `/slots`, which reads them from another
  // thread while the scheduler worker updates `result`.
  std::atomic<std::size_t> live_cached_prompt_tokens{0};
  std::atomic<std::size_t> live_prefill_tokens{0};
  std::atomic<std::size_t> live_generated_tokens{0};
  std::exception_ptr failure;
  bool terminal{false};
  // Long-prompt pause state; scheduler thread only.
  std::size_t aside_position{0};
  bool aside_planned{false};
  std::uint8_t asides{0};
  std::size_t resumed_at{0};

  ~ScheduledRequest() {
    // A completed stream may be discarded without ever consuming its output.
    // Return any remaining charge when the last request owner releases it.
    if (output_budget != nullptr)
      output_budget->Release(buffered_output_bytes);
  }
};

struct PendingClient {
  std::string client_id;
  std::deque<std::shared_ptr<ScheduledRequest>> requests;
};

void LogPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view stage, std::string_view release = {}) {
  if (!Logger::Enabled(LogLevel::kInfo))
    return;
  std::ostringstream line;
  line << "event=publication_wait request=" << request->id << " stage=" << stage
       << " checkpoint_id=" << request->publication.checkpoint_id
       << " pending_tokens=" << request->publication.pending_tokens
       << " available_tokens=" << request->publication.available_tokens
       << " limit_ms=" << request->publication_wait_limit.count();
  if (request->publication_wait_start)
    line << " wait_ms="
         << std::chrono::duration<double, std::milli>(
                TextGenerationScheduler::Clock::now() -
                *request->publication_wait_start)
                .count();
  if (!release.empty())
    line << " release=" << release;
  Logger::Info("cache", line.str());
}

void EndPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view reason) noexcept {
  if (!std::exchange(request->publication_waiting, false))
    return;
  try {
    LogPublicationWait(request, "release", reason);
  } catch (...) {
    // Observability cannot prevent cancellation or failure completion.
  }
}

bool IsTerminal(const std::shared_ptr<ScheduledRequest>& request) noexcept {
  return request->phase.load(std::memory_order_acquire) ==
         TextRequestPhase::kTerminal;
}

void ReleaseBufferedOutputLocked(
    const std::shared_ptr<ScheduledRequest>& request) noexcept {
  request->output_pieces.clear();
  request->output_budget->Release(request->buffered_output_bytes);
  request->buffered_output_bytes = 0;
}

void PublishTerminal(const std::shared_ptr<ScheduledRequest>& request,
                     std::exception_ptr failure = {},
                     bool discard_pending_output = false) noexcept {
  if (request->reply_rows) {
    request->reply_rows->push = {};
    request->reply_rows->finish = {};
  }
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    if (discard_pending_output) {
      ReleaseBufferedOutputLocked(request);
    }
    request->failure = std::move(failure);
    request->terminal = true;
    if (std::exchange(request->counted_processing, false)) {
      if (request->session != kNoSession) {
        const std::lock_guard<std::mutex> sessions_lock(
            request->sessions->mutex);
        request->sessions->requests[std::exchange(request->session, kNoSession)]
            .reset();
      }
      detail::RequestsProcessing().fetch_sub(1, std::memory_order_relaxed);
    }
    request->phase.store(TextRequestPhase::kTerminal,
                         std::memory_order_release);
  }
  request->output_condition.notify_all();
}

/// Queue cost of one streamed piece. A token whose decoded text is empty still
/// occupies a queue slot, so it is charged one byte: a zero cost would let an
/// unbounded number of them accumulate behind a slow consumer.
[[nodiscard]] std::size_t QueuedPieceCost(std::string_view piece) noexcept {
  return std::max<std::size_t>(piece.size(), 1);
}

// Debug-only backpressure line, extracted from the publish path: the fast
// path needs the `reason.empty()` branch, not fifteen lines of formatting.
// The once-per-request flag lives on the request; the budgets read here are
// only ever loaded, never taken, so this runs unlocked after PublishPiece
// releases output_mutex.
void LogBackpressure(const std::shared_ptr<ScheduledRequest>& request,
                     std::string_view reason, std::size_t buffered_bytes,
                     std::size_t piece_bytes) {
  if (!Logger::Enabled(LogLevel::kDebug) || request->backpressure_logged) {
    return;
  }
  request->backpressure_logged = true;
  Logger::Debug("scheduler",
                "event=backpressure request=" + std::to_string(request->id) +
                    " reason=" + std::string(reason) +
                    " buffered_bytes=" + std::to_string(buffered_bytes) +
                    " piece_bytes=" + std::to_string(piece_bytes) +
                    " request_limit_bytes=" +
                    std::to_string(request->max_buffered_output_bytes) +
                    " total_bytes=" +
                    std::to_string(request->output_budget->buffered_bytes.load(
                        std::memory_order_relaxed)) +
                    " total_limit_bytes=" +
                    std::to_string(request->output_budget->limit));
}

[[nodiscard]] bool PublishPiece(
    const std::shared_ptr<ScheduledRequest>& request, std::string piece,
    std::optional<TextGenerationBackend::TokenMeta> meta = {}) {
  if (!request->publish_token_pieces) {
    return true;
  }
  const std::size_t piece_bytes = QueuedPieceCost(piece);
  std::string_view reason;
  std::size_t buffered = 0;
  bool wake = false;
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    wake = !request->step_open;
    if (request->buffered_output_bytes > request->max_buffered_output_bytes ||
        piece_bytes > request->max_buffered_output_bytes -
                          request->buffered_output_bytes) {
      reason = "request_buffer";
      buffered = request->buffered_output_bytes;
    } else if (!request->output_budget->TryReserve(piece_bytes)) {
      reason = "total_buffer";
      buffered = request->buffered_output_bytes;
    } else {
      try {
        request->buffered_output_bytes += piece_bytes;
        request->result.max_buffered_output_bytes =
            std::max(request->result.max_buffered_output_bytes,
                     request->buffered_output_bytes);
        request->output_pieces.push_back(
            {.text = std::move(piece), .meta = std::move(meta)});
        if (request->step_open)
          ++request->step_pieces;
      } catch (...) {
        request->output_budget->Release(piece_bytes);
        request->buffered_output_bytes -= piece_bytes;
        throw;
      }
    }
  }
  if (reason.empty()) {
    if (wake)
      request->output_condition.notify_one();
    return true;
  }
  // Reported after releasing output_mutex: the line names which budget refused
  // the piece, which is the question an operator asks when a stream stalls.
  LogBackpressure(request, reason, buffered, piece_bytes);
  return false;
}

/// Hands the tokens of one step to the reader together: one wake-up instead of
/// one for each, and the transport can send them in one write.
class StepOutput {
public:
  explicit StepOutput(ScheduledRequest& request) : request_(request) {
    const std::lock_guard<std::mutex> lock(request_.output_mutex);
    request_.step_open = true;
  }

  ~StepOutput() noexcept {
    bool wake = false;
    {
      const std::lock_guard<std::mutex> lock(request_.output_mutex);
      request_.step_open = false;
      request_.step_pieces = 0;
      wake = !request_.output_pieces.empty();
    }
    if (wake)
      request_.output_condition.notify_one();
  }

  StepOutput(const StepOutput&) = delete;
  StepOutput& operator=(const StepOutput&) = delete;

private:
  ScheduledRequest& request_;
};

/// Lets a streaming consumer commit its response before prompt processing.
void PublishAdmission(const std::shared_ptr<ScheduledRequest>& request) {
  if (!request->publish_token_pieces) {
    return;
  }
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->admitted = true;
  }
  request->output_condition.notify_one();
}

/// Replaces unread progress, so a slow consumer holds at most one update.
void PublishPromptProgress(const std::shared_ptr<ScheduledRequest>& request) {
  if (!request->publish_prompt_progress) {
    return;
  }
  const auto now = TextGenerationScheduler::Clock::now();
  if (!request->prefill_start.has_value()) {
    request->prefill_start = now;
  }
  const std::size_t total = request->result.prompt_tokens;
  const std::size_t cache =
      std::min(request->result.cached_prompt_tokens, total);
  const TextGenerationBackend::PromptProgress progress{
      .total = total,
      .cache = cache,
      .processed = std::min(cache + request->result.prefill_tokens, total),
      .time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     now - *request->prefill_start)
                     .count(),
  };
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->pending_progress = progress;
  }
  request->output_condition.notify_one();
}

bool CancellationRequested(const std::shared_ptr<ScheduledRequest>& request) {
  if (request->cancellation_requested.load(std::memory_order_acquire)) {
    return true;
  }
  return request->external_cancellation && request->external_cancellation();
}

bool DeadlineExceeded(const std::shared_ptr<ScheduledRequest>& request) {
  return request->deadline.has_value() &&
         TextGenerationScheduler::Clock::now() >= *request->deadline;
}

/// The `--trace` generation record as known at submission: the effective
/// limits and sampling, and the prompt as the model reads it. Captured on the
/// submitting thread before the scheduler takes the prompt over.
struct GenerationTrace {
  json::Value record;
  std::string prompt;
};

// The shortest decimal that round-trips the float, so a configured 0.7 reads
// 0.7 rather than its widened 0.699999988.
double TraceFloat(float value) {
  std::array<char, 32> buffer{};
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    return value;
  }
  return std::strtod(std::string(buffer.data(), end).c_str(), nullptr);
}

GenerationTrace StartGenerationTrace(const ScheduledRequest& request,
                                     const TextModelRunner& runner) {
  GenerationTrace trace{
      .record = Trace::Record("generation", Trace::CurrentRequest()),
      // Special tokens decode to their spelling, so this is the rendered
      // template for every model without a per-model hook.
      .prompt = Trace::Text(runner.Decode(request.prompt)),
  };
  trace.record["generation"] = request.id;
  trace.record["max_tokens"] = request.token_limit;
  json::Value sampling = json::Value::object();
  sampling["temperature"] = TraceFloat(request.sampling.temperature);
  sampling["top_k"] = request.sampling.top_k;
  sampling["top_p"] = TraceFloat(request.sampling.top_p);
  sampling["min_p"] = TraceFloat(request.sampling.min_p);
  sampling["seed"] = request.sampling.seed;
  sampling["repeat_penalty"] = TraceFloat(request.sampling.repeat_penalty);
  sampling["repeat_last_n"] = request.sampling.repeat_last_n;
  sampling["frequency_penalty"] =
      TraceFloat(request.sampling.frequency_penalty);
  sampling["presence_penalty"] = TraceFloat(request.sampling.presence_penalty);
  sampling["constrained"] = request.sampling.constraint != nullptr;
  if (request.sampling.logit_bias)
    sampling["logit_bias"] = request.sampling.logit_bias->entries.size();
  trace.record["sampling"] = std::move(sampling);
  return trace;
}

void WriteGenerationTrace(GenerationTrace trace,
                          const TextGenerationScheduler::Result& result,
                          std::size_t confirmed_end,
                          const std::exception_ptr& failure) {
  auto& record = trace.record;
  if (result.component_cache)
    record["component_cache"] = ComponentCacheJson(*result.component_cache);
  record["prompt_tokens"] = result.prompt_tokens;
  record["cache"] = result.cache_disk_hit ? "disk"
                    : result.cache_hit    ? "memory"
                                          : "miss";
  record["cached_tokens"] = result.cached_prompt_tokens;
  if (!result.cache_hit && !result.cache_miss_reason.empty()) {
    record["cache_miss_reason"] = result.cache_miss_reason;
    record["common_prefix_tokens"] = result.cache_common_prefix_tokens;
    record["nearest_checkpoint_tokens"] = result.cache_checkpoint_tokens;
  }
  record["generated_tokens"] = result.tokens.size();
  record["unpublished_selections"] = confirmed_end > result.tokens.size()
                                         ? confirmed_end - result.tokens.size()
                                         : 0;
  record["finish"] = std::string(FinishName(result));
  if (!result.stop_sequence.empty()) {
    record["stop_sequence"] = Trace::Text(result.stop_sequence);
  }
  if (failure != nullptr) {
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      record["error"] = Trace::Text(error.what());
    } catch (...) {
      record["error"] = "unknown";
    }
  }
  record["prompt"] = std::move(trace.prompt);
  record["output"] = Trace::Text(result.text);
  Trace::Write(record);
}

std::size_t ResidentKiB() {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.starts_with("VmRSS:")) {
      std::istringstream value(line.substr(6));
      std::size_t kib = 0;
      if (value >> kib)
        return kib;
    }
  }
  return 0;
}

// The first constrained request would otherwise build the vocabulary inside
// its queue time (about 30 ms for Flash-Next's 248,320 tokens).
void PrepareStructuredOutput(const TextModelRunner& runner) {
  const auto resident = ResidentKiB();
  const auto started = std::chrono::steady_clock::now();
  const auto tokens = runner.PrepareConstraintVocabulary();
  // The first thought would build its texts otherwise.
  (void)runner.QuotableThoughtTags();
  if (tokens == 0)
    return;
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - started;
  std::ostringstream line;
  line << "event=structured_output_prepared vocabulary_tokens=" << tokens
       << " prepare_ms=" << std::fixed << std::setprecision(1)
       << elapsed.count() << " rss_delta_kib="
       << static_cast<long long>(ResidentKiB()) -
              static_cast<long long>(resident)
       << ' ' << Logger::MemoryStatus();
  Logger::Info("loader", line.str());
}

}  // namespace

struct TextGenerationScheduler::Request::Impl {
  explicit Impl(std::shared_ptr<ScheduledRequest> scheduled_request)
      : request(std::move(scheduled_request)) {}

  std::shared_ptr<ScheduledRequest> request;
  bool waited{false};
  /// Present only while `--trace` is armed; touched only by the consumer.
  std::optional<GenerationTrace> trace;
};

/// SUPERROC_SHARED_PREFILL_STEP: tokens of a prompt step that nobody waits
/// for yet, on a server with several sessions. 0 leaves the step to the
/// runner; anything else is at least 512, rounded down to whole blocks of 128
/// rows, where a cut does not move a reply.
static std::size_t SharedPrefillStep(std::size_t runner_step) {
  const char* value = core::GetEnv("SUPERROC_SHARED_PREFILL_STEP");
  if (value == nullptr || value[0] == '\0')
    return runner_step;
  std::size_t asked = 0;
  const char* const end = value + std::strlen(value);
  const auto [stop, error] = std::from_chars(value, end, asked);
  if (error == std::errc{} && stop == end && (asked == 0 || asked >= 512))
    return asked / 128 * 128;
  Logger::Warn("scheduler",
               "event=env_ignored name=SUPERROC_SHARED_PREFILL_STEP "
               "detail=use 0, or 512 or more");
  return runner_step;
}

struct TextGenerationScheduler::Impl {
  Impl(std::shared_ptr<TextRunnerPool> model_runner_pool,
       TextPrefillPolicy model_prefill_policy,
       TextSchedulerPolicy model_scheduler_policy)
      : runner_pool(std::move(model_runner_pool)),
        prefill_policy(model_prefill_policy),
        scheduler_policy(model_scheduler_policy),
        output_budget(std::make_shared<OutputBudget>(
            model_scheduler_policy.max_buffered_output_bytes_total)) {
    if (runner_pool == nullptr) {
      throw std::invalid_argument(
          "text generation scheduler runner pool must not be null");
    }
    sessions = std::make_shared<SessionTable>(runner_pool->capacity());
    if (prefill_policy.decode_active_tokens == 0) {
      throw std::invalid_argument(
          "active-decode prefill budget must be at least one token");
    }
    if (scheduler_policy.max_pending_requests == 0 ||
        scheduler_policy.max_pending_requests_per_client == 0 ||
        scheduler_policy.max_pending_requests_per_client >
            scheduler_policy.max_pending_requests ||
        scheduler_policy.max_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_total == 0 ||
        scheduler_policy.request_timeout.count() < 0 ||
        scheduler_policy.stall_timeout.count() < 0) {
      throw std::invalid_argument("invalid text scheduler limits");
    }
    incremental_prefill_supported =
        runner_pool->runner().Descriptor().capabilities.incremental_prefill;
    deterministic_prefill_cuts = runner_pool->runner()
                                     .Descriptor()
                                     .capabilities.deterministic_prefill_cuts;
    if (runner_pool->capacity() > 1 && incremental_prefill_supported &&
        !deterministic_prefill_cuts) {
      shared_prefill_step = SharedPrefillStep(
          runner_pool->runner().Descriptor().capabilities.shared_prefill_step);
    }
    final_token_advance_required =
        runner_pool->runner()
            .Descriptor()
            .capabilities.final_token_advance_required;
    incremental_text_is_exact = runner_pool->runner()
                                    .Descriptor()
                                    .capabilities.incremental_text_is_exact;
    multi_token_decode =
        runner_pool->runner().Descriptor().capabilities.multi_token_decode;
    watch_drafter =
        multi_token_decode &&
        !runner_pool->runner().Descriptor().capabilities.drafts_only_from_text;
    batched_multi_token_decode = runner_pool->runner()
                                     .Descriptor()
                                     .capabilities.batched_multi_token_decode;
    batched_multi_token_decode_max_width =
        runner_pool->runner()
            .Descriptor()
            .capabilities.batched_multi_token_decode_max_width;
    device_lost_requests.reserve(runner_pool->capacity());
    {
      const char* e = core::GetEnv("SUPERROC_STEP_ASIDE");
      step_aside_enabled = e == nullptr || e[0] != '0';
    }
    PrepareStructuredOutput(runner_pool->runner());
    worker = std::jthread(
        [this](const std::stop_token& stop_token) { Run(stop_token); });
    if (scheduler_policy.stall_timeout.count() > 0) {
      stall_monitor = std::jthread([this](const std::stop_token& stop_token) {
        MonitorStalls(stop_token);
      });
    }
  }

  ~Impl() {
    stall_monitor.request_stop();
    if (stall_monitor.joinable()) {
      stall_monitor.join();
    }
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      stopping = true;
    }
    worker.request_stop();
    queue_condition.notify_all();
    if (worker.joinable()) {
      worker.join();
    }
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  static double TokensPerSecond(std::size_t tokens, double elapsed_ms) {
    return elapsed_ms > 0.0 ? static_cast<double>(tokens) * 1000.0 / elapsed_ms
                            : 0.0;
  }

  void LogPrefillProgress(const std::shared_ptr<ScheduledRequest>& request,
                          std::size_t chunk_tokens,
                          double chunk_ms) const noexcept {
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    try {
      const std::size_t cached = std::min(request->result.cached_prompt_tokens,
                                          request->result.prompt_tokens);
      const std::size_t total = request->result.prompt_tokens - cached;
      const std::size_t processed =
          std::min(request->result.prefill_tokens, total);
      const double percentage =
          total > 0 ? static_cast<double>(processed) * 100.0 / total : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=prefill tokens=" << processed << '/' << total
              << " percentage=" << std::fixed << std::setprecision(1)
              << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(request->result.prefill_tokens,
                                 request->result.prefill_ms);
      Logger::Info("progress", message.str());
    } catch (...) {
    }
  }

  void LogDecodeProgress(const std::shared_ptr<ScheduledRequest>& request,
                         bool final = false) const noexcept {
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    const std::size_t generated = request->result.tokens.size();
    if (generated == 0 || generated == request->last_decode_progress_tokens ||
        (!final &&
         generated / kDecodeProgressInterval ==
             request->last_decode_progress_tokens / kDecodeProgressInterval)) {
      return;
    }
    try {
      const std::size_t chunk_tokens =
          generated - request->last_decode_progress_tokens;
      const double chunk_ms =
          request->result.decode_ms - request->last_decode_progress_ms;
      const double percentage =
          request->token_limit > 0
              ? static_cast<double>(generated) * 100.0 / request->token_limit
              : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=decode tokens=" << generated << '/'
              << request->token_limit << " percentage=" << std::fixed
              << std::setprecision(1) << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(generated, request->result.decode_ms);
      if (request->result.draft_tokens > 0) {
        message << " draft_accepted=" << request->result.draft_accepted_tokens
                << " draft_proposed=" << request->result.draft_tokens
                << " acceptance_percentage="
                << static_cast<double>(request->result.draft_accepted_tokens) *
                       100.0 / request->result.draft_tokens;
      }
      Logger::Info("progress", message.str());
      request->last_decode_progress_tokens = generated;
      request->last_decode_progress_ms = request->result.decode_ms;
    } catch (...) {
    }
  }

  // Records a fired reasoning loop guard or answer watch once per request: one
  // server log line with the request id, the generated reasoning tokens so far,
  // and for a loop the firing period and repeat count, plus the flag on the
  // request's `event=completed` line. The sampler latches the firing; the
  // scheduler owns the request id, so the sampler itself stays silent.
  void NoteLoopGuardFired(const std::shared_ptr<ScheduledRequest>& request) {
    if (request->loop_guard_fired_logged || !request->runner_request)
      return;
    const bool answered = request->runner_request.answer_watch_fired();
    if (!answered && !request->runner_request.loop_guard_fired())
      return;
    request->loop_guard_fired_logged = true;
    request->result.loop_guard_fired = !answered;
    request->result.answer_watch_fired = answered;
    try {
      std::ostringstream message;
      message << "request=" << request->id << " event="
              << (answered ? "answer_watch_fired" : "loop_guard_fired")
              << " reasoning_tokens="
              << request->runner_request.loop_guard_reasoning_tokens();
      if (!answered)
        message << " period=" << request->runner_request.loop_guard_period()
                << " repeats=" << request->runner_request.loop_guard_repeats();
      Logger::Info("scheduler", message.str());
    } catch (...) {
    }
  }

  /// Keeps the process-wide deferred gauge in step. Requires queue_mutex.
  void SetQueuedCountLocked(std::size_t count) {
    detail::RequestsDeferred().fetch_add(
        static_cast<std::int64_t>(count) -
            static_cast<std::int64_t>(queued_count),
        std::memory_order_relaxed);
    queued_count = count;
  }

  // Next session goes to the client holding the fewest; ties take turns.
  template<typename Pred>
  [[nodiscard]] std::deque<PendingClient>::iterator ChooseFewestClient(
      Pred& eligible) {
    auto chosen = queued_clients.end();
    if (queued_clients.empty())
      return chosen;
    const std::lock_guard<std::mutex> sessions_lock(sessions->mutex);
    const auto held = [&](const PendingClient& client) {
      return std::ranges::count_if(
          sessions->requests, [&](const auto& resident) {
            return resident != nullptr &&
                   resident->client_id == client.client_id;
          });
    };
    std::size_t fewest = std::numeric_limits<std::size_t>::max();
    for (auto it = queued_clients.begin(); it != queued_clients.end(); ++it) {
      if (!eligible(*it))
        continue;
      if (const auto count = held(*it);
          chosen == queued_clients.end() || count < fewest) {
        fewest = count;
        chosen = it;
        if (fewest == 0)
          break;
      }
    }
    return chosen;
  }

  void ReserveSessionLocked(const std::shared_ptr<ScheduledRequest>& request) {
    const std::lock_guard<std::mutex> sessions_lock(sessions->mutex);
    const auto free = std::find(sessions->requests.begin(),
                                sessions->requests.end(), nullptr);
    if (free != sessions->requests.end()) {
      request->session =
          static_cast<std::size_t>(free - sessions->requests.begin());
      *free = request;
    }
  }

  [[nodiscard]] std::shared_ptr<ScheduledRequest> PopQueued() {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    if (queued_clients.empty()) {
      return {};
    }
    auto eligible = [](const PendingClient&) { return true; };
    auto chosen = ChooseFewestClient(eligible);
    if (chosen == queued_clients.end())
      return {};
    auto client = std::move(*chosen);
    queued_clients.erase(chosen);
    auto request = std::move(client.requests.front());
    client.requests.pop_front();
    // Admission reserves a session before potentially slow cache preparation.
    // Publish the transfer before removing it from the deferred count. Admit
    // holds fewer than capacity requests here, so a session is always free.
    ReserveSessionLocked(request);
    request->counted_processing = true;
    detail::RequestsProcessing().fetch_add(1, std::memory_order_relaxed);
    SetQueuedCountLocked(queued_count - 1);
    if (!client.requests.empty()) {
      queued_clients.push_back(std::move(client));
    }
    return request;
  }

  [[nodiscard]] std::uint64_t ShortQueuedId(std::size_t max_tokens) const {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    for (const auto& client : queued_clients) {
      for (const auto& request : client.requests) {
        if (request->prompt.size() <= max_tokens)
          return request->id;
      }
    }
    return 0;
  }

  [[nodiscard]] std::shared_ptr<ScheduledRequest> PopShort(
      std::size_t max_tokens) {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    if (queued_clients.empty())
      return {};
    auto eligible = [&](const PendingClient& client) {
      return std::ranges::any_of(client.requests, [&](const auto& request) {
        return request->prompt.size() <= max_tokens;
      });
    };
    auto chosen = ChooseFewestClient(eligible);
    if (chosen == queued_clients.end())
      return {};
    auto client = std::move(*chosen);
    queued_clients.erase(chosen);
    auto short_it = std::find_if(client.requests.begin(), client.requests.end(),
                                 [&](const auto& request) {
                                   return request->prompt.size() <= max_tokens;
                                 });
    if (short_it == client.requests.end()) {
      if (!client.requests.empty())
        queued_clients.push_back(std::move(client));
      return {};
    }
    auto request = std::move(*short_it);
    client.requests.erase(short_it);
    ReserveSessionLocked(request);
    request->counted_processing = true;
    detail::RequestsProcessing().fetch_add(1, std::memory_order_relaxed);
    SetQueuedCountLocked(queued_count - 1);
    if (!client.requests.empty()) {
      queued_clients.push_back(std::move(client));
    }
    return request;
  }

  [[nodiscard]] bool WantsAside(
      const std::shared_ptr<ScheduledRequest>& request) const {
    if (!step_aside_enabled)
      return false;
    if (runner_pool->capacity() != 1)
      return false;
    if (!request->cache_prompt)
      return false;
    if (!request->result.tokens.empty() || !request->runner_request ||
        request->runner_request.prefill_complete())
      return false;
    const std::size_t remaining = request->runner_request.prompt_tokens() -
                                  request->runner_request.prefill_position();
    if (remaining < scheduler_policy.aside_min_remaining_tokens)
      return false;
    if (request->asides >= kMostAsides)
      return false;
    if (request->runner_request.prefill_position() < request->resumed_at)
      return false;
    if (request->runner_request.prefill_position() - request->resumed_at <
        scheduler_policy.aside_min_progress_tokens)
      return false;
    return ShortQueuedId(scheduler_policy.aside_max_short_tokens) != 0;
  }

  [[nodiscard]] bool RemoveQueued(
      const std::shared_ptr<ScheduledRequest>& request) {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    for (auto client = queued_clients.begin(); client != queued_clients.end();
         ++client) {
      const auto queued =
          std::find(client->requests.begin(), client->requests.end(), request);
      if (queued == client->requests.end()) {
        continue;
      }
      client->requests.erase(queued);
      SetQueuedCountLocked(queued_count - 1);
      if (client->requests.empty()) {
        queued_clients.erase(client);
      }
      return true;
    }
    return false;
  }

  [[nodiscard]] std::vector<TextGenerationBackend::SessionState>
  SessionSnapshot() const {
    std::vector<TextGenerationBackend::SessionState> states(
        runner_pool->capacity());
    const std::lock_guard<std::mutex> lock(sessions->mutex);
    for (std::size_t index = 0; index < states.size(); ++index) {
      auto& state = states[index];
      state.speculative = multi_token_decode;
      const auto& request = sessions->requests[index];
      if (request == nullptr) {
        continue;
      }
      // Identity, prompt size and limit are fixed before admission.
      const std::size_t generated =
          request->live_generated_tokens.load(std::memory_order_relaxed);
      state.processing = true;
      state.request_id = request->id;
      state.prompt_tokens = request->result.prompt_tokens;
      state.cached_prompt_tokens =
          request->live_cached_prompt_tokens.load(std::memory_order_relaxed);
      state.processed_prompt_tokens =
          request->live_prefill_tokens.load(std::memory_order_relaxed);
      state.generated_tokens = generated;
      state.remaining_tokens =
          request->token_limit - std::min(generated, request->token_limit);
    }
    return states;
  }

  [[nodiscard]] std::vector<std::shared_ptr<ScheduledRequest>> QueuedSnapshot()
      const {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    std::vector<std::shared_ptr<ScheduledRequest>> snapshot;
    snapshot.reserve(queued_count);
    for (const auto& client : queued_clients) {
      snapshot.insert(snapshot.end(), client.requests.begin(),
                      client.requests.end());
    }
    return snapshot;
  }

  void FinalizeResult(const std::shared_ptr<ScheduledRequest>& request,
                      TextGenerationBackend::FinishReason finish_reason) {
    request->result.completion_tokens = request->result.tokens.size();
    request->result.finish_reason = finish_reason;
    if (request->inter_token_samples > 0) {
      request->result.mean_inter_token_ms =
          request->inter_token_total.count() /
          static_cast<double>(request->inter_token_samples);
    }
    if (!incremental_text_is_exact) {
      request->result.text =
          runner_pool->runner().Decode(request->result.tokens);
    }
  }

  // Capture accepted work before completion or cancellation releases the
  // runner.
  void RecordReasoningOutcome(
      const std::shared_ptr<ScheduledRequest>& request) {
    NoteLoopGuardFired(request);
    if (request->runner_request) {
      request->result.reasoning_budget_fired =
          request->runner_request.reasoning_budget_fired();
      request->result.decider = request->runner_request.decider();
    }
  }

  void CompleteCancelled(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    EndPublicationWait(request, "cancelled");
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return;
    }
    try {
      if (request->runner_request && (request->warmup || request->reply_rows)) {
        // A cancelled warm-up keeps nothing either (see the completion path).
        request->runner_request.Invalidate();
      } else if (request->runner_request) {
        RecordReasoningOutcome(request);
        DropUnsent(request);
        const auto retained = request->runner_request.Cancel();
        request->result.component_cache = retained.component_cache;
        request->result.cache_snapshot_bytes = retained.snapshot_bytes;
        request->result.cache_snapshot_ms = retained.snapshot_ms;
        request->result.cache_disk_queued_bytes = retained.disk_queued_bytes;
        request->result.cache_disk_enqueue_ms = retained.disk_enqueue_ms;
      }
      request->result.cancelled = true;
      FinalizeResult(request, TextGenerationBackend::FinishReason::kCancelled);
      LogDecodeProgress(request, true);
      if (!request->warmup)
        RecordRequestMetrics(request->result);
      PublishTerminal(request, {}, true);
    } catch (...) {
      PublishTerminal(request, std::current_exception(), true);
    }
  }

  void CompleteFailure(const std::shared_ptr<ScheduledRequest>& request,
                       std::exception_ptr failure,
                       bool classified = false) noexcept {
    EndPublicationWait(request, "failed");
    if (IsTerminal(request))
      return;
    if (!classified)
      failure = ClassifyFailure(std::move(failure));
    if (request->runner_request) {
      if (device_lost.load(std::memory_order_acquire)) {
        // Retain the lease, snapshots and their workers until process exit.
        // Resetting state, freeing snapshots or joining transfers on the dead
        // context can block or crash before the supervisor can restart us.
        device_lost_requests.push_back(request);
      } else {
        request->runner_request.Invalidate();
      }
    }
    request->result.completion_tokens = request->result.tokens.size();
    LogDecodeProgress(request, true);
    PublishTerminal(request, std::move(failure), true);
  }

  void MarkDeviceLost(std::string_view reason) noexcept {
    if (device_lost.exchange(true, std::memory_order_acq_rel))
      return;
    detail::DeviceLostTotal().fetch_add(1, std::memory_order_relaxed);
    try {
      Logger::Error("scheduler", "event=device_lost remedy=restart reason=" +
                                     std::string(reason));
    } catch (...) {
      // Loss remains observable even if logging fails.
    }
  }

  // A device call that never returns blocks its thread, so nothing on that
  // thread can report it. This thread only reads atomics; it never touches
  // the device or the scheduler's queues.
  void MonitorStalls(const std::stop_token& stop_token) noexcept {
    const auto timeout = scheduler_policy.stall_timeout;
    const auto interval = std::clamp<std::chrono::milliseconds>(
        timeout / 4, std::chrono::milliseconds(1), std::chrono::minutes(1));
    std::mutex mutex;
    std::condition_variable_any condition;
    std::unique_lock<std::mutex> lock(mutex);
    std::uint64_t seen = progress.load(std::memory_order_relaxed);
    // Stalled time is counted in wake-ups, not read from the clock, so a
    // process paused as a whole (SIGSTOP, a cgroup freeze) is credited one
    // interval for the pause however long it lasted.
    std::chrono::milliseconds stalled{0};
    while (!stop_token.stop_requested()) {
      condition.wait_for(lock, stop_token, interval, [] { return false; });
      if (stop_token.stop_requested() ||
          device_lost.load(std::memory_order_acquire))
        return;
      const std::uint64_t now = progress.load(std::memory_order_relaxed);
      if (now != seen || !loop_working.load(std::memory_order_relaxed)) {
        seen = now;
        stalled = std::chrono::milliseconds(0);
        continue;
      }
      stalled += interval;
      if (stalled < timeout)
        continue;
      try {
        MarkDeviceLost("scheduler made no progress for " +
                       std::to_string(timeout.count()) + " ms");
      } catch (...) {
        MarkDeviceLost("scheduler made no progress");
      }
      return;
    }
  }

  // A GPU reset leaves this process's device context permanently unusable,
  // and every later work unit then fails with a raw driver message. Probe the
  // device only after a model failure, on this thread between work units, so
  // the probe never overlaps this scheduler's own GPU work.
  [[nodiscard]] std::exception_ptr ClassifyFailure(
      std::exception_ptr failure) noexcept {
    if (failure == nullptr)
      return failure;
    if (device_lost.load(std::memory_order_acquire))
      return device_lost_failure;
    try {
      std::string reason = "unknown failure";
      bool no_memory = false;
      try {
        std::rethrow_exception(failure);
      } catch (const TextGenerationError&) {
        return failure;
      } catch (const sampling::ConstraintLimitError& error) {
        return std::make_exception_ptr(TextGenerationError(
            TextGenerationErrorCode::kSchemaTooComplex, error.what()));
      } catch (const std::bad_alloc& error) {
        no_memory = true;
        reason = error.what();
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        // A non-standard exception keeps the generic reason.
      }
      if (!device_lost.load(std::memory_order_acquire)) {
        if (runner_pool->runner().DeviceUsable()) {
          // Drivers and the engine's own checks both end with these words.
          if (!no_memory && reason.find("out of memory") == std::string::npos)
            return failure;
          Logger::Error("scheduler", "event=out_of_memory reason=" + reason);
          return std::make_exception_ptr(TextGenerationError(
              TextGenerationErrorCode::kOutOfMemory, kOutOfMemoryMessage));
        }
        MarkDeviceLost(reason);
      }
      return device_lost_failure;
    } catch (...) {
      return failure;
    }
  }

  void CompleteDeadline(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    EndPublicationWait(request, "deadline");
    CompleteFailure(request, std::make_exception_ptr(TextGenerationError(
                                 TextGenerationErrorCode::kDeadlineExceeded,
                                 "text generation request deadline exceeded")));
  }

  [[nodiscard]] bool CompleteIfStopped(
      const std::shared_ptr<ScheduledRequest>& request,
      std::optional<Clock::time_point> decode_start = std::nullopt) noexcept {
    if (IsTerminal(request))
      return true;
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return true;
    }
    try {
      if (DeadlineExceeded(request)) {
        CompleteDeadline(request);
        return true;
      }
      if (CancellationRequested(request)) {
        // A cancellation inside a step publishes the result immediately,
        // before the ordinary end-of-step timer can include the work.
        if (decode_start) {
          const auto elapsed = Clock::now() - *decode_start;
          request->result.decode_ms +=
              std::chrono::duration<double, std::milli>(elapsed).count();
        }
        CompleteCancelled(request);
        return true;
      }
      return false;
    } catch (...) {
      CompleteFailure(request, std::current_exception());
      return true;
    }
  }

  /// Whether the reply is over although the model would write on: a stop
  /// sequence matched, or the client's reader ended it.
  static bool EndedEarly(const std::shared_ptr<ScheduledRequest>& request) {
    return request->stop_filter.stopped() || request->result.reply_ended;
  }

  void CompleteEarly(const std::shared_ptr<ScheduledRequest>& request) {
    CompleteSuccess(request,
                    request->stop_filter.stopped()
                        ? TextGenerationBackend::FinishReason::kStopSequence
                        : TextGenerationBackend::FinishReason::kStop);
  }

  void CompleteSuccess(const std::shared_ptr<ScheduledRequest>& request,
                       TextGenerationBackend::FinishReason finish_reason) {
    RecordReasoningOutcome(request);
    if (request->stop_filter.enabled()) {
      auto tail = request->stop_filter.Finish();
      request->result.text += tail;
      if (!tail.empty() && !PublishPiece(request, std::move(tail)))
        throw TextGenerationError(
            TextGenerationErrorCode::kOutputBackpressure,
            "text generation buffered output limit exceeded");
    }
    // An early end may land on a preview, an unadvanced AR token, or inside an
    // accepted speculative block. Retain only correctly labelled executed
    // state, using the same cache reconciliation as an interrupted request.
    // Read before the commit returns the leased state.
    const auto ngram = request->runner_request.ngram_rows();
    request->result.ngram_rows = ngram.rows;
    request->result.ngram_dedup_rows = ngram.dedup_rows;
    request->result.ngram_cache_hits = ngram.cache_hits;
    request->result.ngram_disk_reads = ngram.disk_reads;
    // A warm-up leaves no state behind. Committed, it would hold a
    // checkpoint nobody restores, and the first prompt after it would have to
    // move that checkpoint off the session's rows before writing its own.
    TextRunnerPool::Request::CommitMetrics cache_commit;
    if (request->warmup || request->reply_rows) {
      if (request->reply_rows)
        request->reply_rows->finish();
      // Prefill already published the immutable voice prefix. Release the
      // execution state without publishing a live reply or a retry snapshot.
      request->runner_request.Invalidate();
    } else {
      DropUnsent(request);
      cache_commit = EndedEarly(request) && !request->step_ends_reply
                         ? request->runner_request.Cancel()
                         : request->runner_request.Commit();
    }
    turn_ended = turn_ended || !request->warmup;
    // Only a request with a stable boundary copies the state it goes on from.
    if (request->cache_prefix_tokens != 0) {
      frontier_tokens = cache_commit.live_frontier.size();
      idle_frontier = std::move(cache_commit.live_frontier);
    }
    request->result.component_cache = cache_commit.component_cache;
    request->result.cache_snapshot_bytes = cache_commit.snapshot_bytes;
    request->result.cache_snapshot_ms = cache_commit.snapshot_ms;
    request->result.cache_disk_queued_bytes = cache_commit.disk_queued_bytes;
    request->result.cache_disk_enqueue_ms = cache_commit.disk_enqueue_ms;
    request->result.cache_shared_prefix_snapshots =
        cache_commit.shared_prefix_snapshots;
    request->result.cache_shared_prefix_bytes =
        cache_commit.shared_prefix_bytes;
    request->result.cache_shared_prefix_ms = cache_commit.shared_prefix_ms;
    FinalizeResult(request, finish_reason);
    LogDecodeProgress(request, true);
    // Recorded here rather than by the HTTP adapter, so a client that leaves
    // before reading the result still counts. A warm-up is not a request.
    if (!request->warmup)
      RecordRequestMetrics(request->result);
    PublishTerminal(request);
  }

  void ProcessQueuedCancellations() {
    for (const auto& request : QueuedSnapshot()) {
      try {
        const bool deadline_exceeded = DeadlineExceeded(request);
        const bool cancelled =
            !deadline_exceeded && CancellationRequested(request);
        if (!(deadline_exceeded || cancelled) || !RemoveQueued(request)) {
          continue;
        }
        if (deadline_exceeded) {
          CompleteDeadline(request);
        } else {
          CompleteCancelled(request);
        }
      } catch (...) {
        if (RemoveQueued(request)) {
          CompleteFailure(request, std::current_exception());
        }
      }
    }
  }

  /// The next turn of a conversation copies the state it goes on from before
  /// it reads its first token. Between two turns nobody waits for that copy, so
  /// it is made there, for a client whose last turn did go on from the state
  /// the reply before it had left.
  void SaveIdleFrontier() {
    static const bool enabled = [] {
      const char* value = core::GetEnv("SUPERROC_IDLE_CHECKPOINT");
      return value == nullptr || std::string_view(value) != "0";
    }();
    if (idle_frontier.empty())
      return;
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      if (queued_count != 0 || stopping)
        return;
    }
    auto frontier = std::exchange(idle_frontier, {});
    if (!enabled || !frontier_continues ||
        device_lost.load(std::memory_order_acquire))
      return;
    const auto started = Clock::now();
    const std::size_t tokens = frontier.size();
    try {
      const bool saved = runner_pool->SaveFrontier(std::move(frontier));
      core::CacheTimeline(
          "event=idle_checkpoint tokens=%zu saved=%d ms=%.3f", tokens,
          saved ? 1 : 0,
          std::chrono::duration<double, std::milli>(Clock::now() - started)
              .count());
    } catch (const std::exception& error) {
      // The next turn makes the copy itself, or reads from an earlier one.
      Logger::Warn("cache", std::string("event=idle_checkpoint_failed what=") +
                                error.what());
    }
  }

  void PrepareNextTurn() {
    if (!std::exchange(turn_ended, false) ||
        device_lost.load(std::memory_order_acquire))
      return;
    try {
      runner_pool->PrepareNextTurn([this] {
        const std::lock_guard<std::mutex> lock(queue_mutex);
        return queued_count != 0 || stopping;
      });
    } catch (const std::exception& error) {
      Logger::Warn(
          "scheduler",
          std::string("event=prepare_next_turn_failed what=") + error.what());
    }
  }

  /// Parks a cold request behind a resident one that is still prefilling the
  /// longest prefix both prompts share. That request publishes a checkpoint
  /// there, so this one restores it instead of prefilling the same tokens in
  /// lockstep. Prefill runs one request at a time, so waiting costs nothing.
  [[nodiscard]] bool WaitForSharedPrefix(
      const std::shared_ptr<ScheduledRequest>& request,
      std::span<const std::deque<std::shared_ptr<ScheduledRequest>>* const>
          residents,
      std::size_t waiting) {
    if (std::exchange(request->prefix_considered, true) ||
        !request->cache_prompt ||
        // Parked requests hold no runner lease; bound their reservations like
        // admitted ones.
        waiting + 1 >= runner_pool->capacity())
      return false;
    std::shared_ptr<ScheduledRequest> leader;
    std::size_t common = 0;
    const std::span<const TextRunnerToken> prompt(request->prompt);
    for (const auto* list : residents) {
      for (const auto& resident : *list) {
        if (IsTerminal(resident) || !resident->runner_request ||
            resident->runner_request.prefill_complete())
          continue;
        const auto other = resident->runner_request.prompt();
        const auto shared = static_cast<std::size_t>(
            std::ranges::mismatch(prompt, other).in1 - prompt.begin());
        if (shared <= common ||
            shared <= resident->runner_request.prefill_position())
          continue;
        const auto identity =
            request->prompt_context
                ? request->prompt_context->CacheIdentity(shared)
                : std::span<const std::uint8_t>{};
        if (!std::ranges::equal(
                identity, resident->runner_request.input_identity(shared)))
          continue;
        leader = resident;
        common = shared;
      }
    }
    if (leader == nullptr ||
        common < TextRunnerPool::Request::kSharedPrefixMinTokens)
      return false;
    // A longer retained prefix, such as this conversation's previous turn,
    // already beats waiting for a peer.
    const auto cached =
        runner_pool->CachedPrefixTokens(prompt, request->prompt_context.get());
    if (common < cached + TextRunnerPool::Request::kSharedPrefixMinTokens)
      return false;
    const auto position = leader->runner_request.ShareCheckpoint(common);
    if (position < cached + TextRunnerPool::Request::kSharedPrefixMinTokens)
      return false;
    request->prefix_leader = std::move(leader);
    request->prefix_position = position;
    request->prefix_wait_start = Clock::now();
    if (Logger::Enabled(LogLevel::kDebug)) {
      std::ostringstream line;
      line << "event=shared_prefix_wait id=" << request->id
           << " leader=" << request->prefix_leader->id << " tokens=" << position
           << " cached=" << cached << " prompt_tokens=" << prompt.size();
      Logger::Debug("cache", line.str());
    }
    return true;
  }

  /// A parked request resumes once its leader's checkpoint is retained, or
  /// once the leader can no longer publish it.
  [[nodiscard]] bool SharedPrefixSettled(
      const std::shared_ptr<ScheduledRequest>& request) const {
    const auto& leader = request->prefix_leader;
    if (IsTerminal(leader) || !leader->runner_request ||
        leader->runner_request.prefill_complete() ||
        leader->runner_request.prefill_position() > request->prefix_position)
      return true;
    return leader->runner_request.prefill_position() ==
               request->prefix_position &&
           runner_pool->CachedPrefixTokens(request->prompt,
                                           request->prompt_context.get()) >=
               request->prefix_position;
  }

  /// Drops stopped parked requests and releases settled ones in arrival
  /// order. Released requests are admitted before newer queued ones.
  void UpdateWaiting(std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    for (auto it = waiting.begin(); it != waiting.end();) {
      const auto& request = *it;
      if (CompleteIfStopped(request)) {
        it = waiting.erase(it);
        continue;
      }
      if (request->prefix_leader && SharedPrefixSettled(request)) {
        const double wait_ms = std::chrono::duration<double, std::milli>(
                                   Clock::now() - *request->prefix_wait_start)
                                   .count();
        request->result.shared_prefix_wait_ms = wait_ms;
        if (Logger::Enabled(LogLevel::kDebug)) {
          std::ostringstream line;
          line << "event=shared_prefix_ready id=" << request->id
               << " leader=" << request->prefix_leader->id
               << " tokens=" << request->prefix_position
               << " wait_ms=" << wait_ms;
          Logger::Debug("cache", line.str());
        }
        request->prefix_leader.reset();
      }
      if (request->publication_waiting) {
        const auto pending = runner_pool->PendingPublication(
            request->prompt, request->prompt_context.get(),
            request->publication.checkpoint_id);
        if (!pending) {
          // Published, failed or superseded: the matching job is no longer
          // pending. Its completion log carries this same checkpoint ID.
          EndPublicationWait(request, "not_pending");
        } else {
          request->publication = *pending;
          if (pending->Gain() <= TextPendingPublication::kMinimumGainTokens) {
            EndPublicationWait(request, "available");
          } else if (const auto limit =
                         publication_prefill.Limit(pending->Gain())) {
            // Better usable cache or faster recent prefill may shorten the
            // original deadline. Neither slower samples nor a new disk job
            // may extend it or restart this request's one publication wait.
            request->publication_wait_limit =
                std::min(request->publication_wait_limit, *limit);
            if (Clock::now() - *request->publication_wait_start >=
                request->publication_wait_limit)
              EndPublicationWait(
                  request, request->publication_wait_limit ==
                                   detail::PublicationWaitEstimate::kMaximumWait
                               ? "cap"
                               : "cost_bound");
          } else {
            EndPublicationWait(request, "no_estimate");
          }
        }
      }
      ++it;
    }
  }

  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopReleased(
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    const auto released =
        std::ranges::find_if(waiting, [](const auto& request) {
          return request->prefix_leader == nullptr &&
                 !request->publication_waiting;
        });
    if (released == waiting.end())
      return {};
    auto request = std::move(*released);
    waiting.erase(released);
    return request;
  }

  void UpdateAside(std::deque<std::shared_ptr<ScheduledRequest>>& aside) {
    for (auto it = aside.begin(); it != aside.end();) {
      if (CompleteIfStopped(*it)) {
        it = aside.erase(it);
        aside_short_served = false;
        continue;
      }
      ++it;
    }
  }

  [[nodiscard]] bool AdmitOne(
      std::shared_ptr<ScheduledRequest> request,
      const std::array<const std::deque<std::shared_ptr<ScheduledRequest>>*, 2>&
          residents,
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting,
      const std::stop_token& stop_token) {
    try {
      if (CompleteIfStopped(request))
        return false;
      if (WaitForSharedPrefix(request, residents, waiting.size())) {
        waiting.push_back(std::move(request));
        return false;
      }
      if (request->cache_prompt && !request->publication_wait_start) {
        if (const auto pending = runner_pool->PendingPublication(
                request->prompt, request->prompt_context.get())) {
          request->publication = *pending;
          if (const auto limit = publication_prefill.Limit(pending->Gain())) {
            request->publication_wait_limit = *limit;
            request->publication_wait_start = Clock::now();
            request->publication_waiting = true;
            LogPublicationWait(request, "start");
            waiting.push_back(std::move(request));
            return false;
          }
          LogPublicationWait(request, "skip", "no_estimate");
        }
      }
      const std::weak_ptr<ScheduledRequest> weak_request = request;
      request->runner_request = runner_pool->Acquire(
          std::move(request->prompt), request->sampling,
          [weak_request, stop_token] {
            const auto locked = weak_request.lock();
            return stop_token.stop_requested() || locked == nullptr ||
                   CancellationRequested(locked) || DeadlineExceeded(locked);
          },
          std::move(request->prompt_context), request->cache_prompt,
          request->cache_prefix_tokens, request->stop_at_eos);
      if (request->runner_request && frontier_tokens != 0) {
        frontier_continues =
            request->runner_request.cached_prompt_tokens() == frontier_tokens;
        frontier_tokens = 0;
        idle_frontier.clear();
      }
      request->runner_request.SetSnapshotHook(
          [signal = signal] { signal->Ring(); });
      progress.fetch_add(1, std::memory_order_relaxed);
      if (!request->runner_request) {
        CompleteCancelled(request);
        return false;
      }
      request->result.component_cache =
          request->runner_request.component_cache_metrics();
      request->result.cache_hit = request->runner_request.cache_hit();
      const auto lookup = request->runner_request.cache_lookup();
      request->result.cache_miss_reason = lookup.miss_reason;
      request->result.cache_common_prefix_tokens = lookup.common_prefix_tokens;
      request->result.cache_checkpoint_tokens = lookup.checkpoint_tokens;
      request->result.cached_prompt_tokens =
          request->runner_request.cached_prompt_tokens();
      request->live_cached_prompt_tokens.store(
          request->result.cached_prompt_tokens, std::memory_order_relaxed);
      request->result.cache_restore_bytes =
          request->runner_request.cache_restore_bytes();
      request->result.cache_restore_ms =
          request->runner_request.cache_restore_ms();
      request->result.cache_disk_hit = request->runner_request.cache_disk_hit();
      request->result.incremental_prefill_supported =
          incremental_prefill_supported;
      request->result.queue_ms = std::chrono::duration<double, std::milli>(
                                     Clock::now() - request->request_start)
                                     .count();
      request->result.resident_requests_at_admission =
          prefilling.size() + decoding.size() + residents[1]->size() + 1;
      PublishAdmission(request);
      PublishPromptProgress(request);
      request->phase.store(TextRequestPhase::kAdmitted,
                           std::memory_order_release);
      request->phase.store(request->runner_request.prefill_complete()
                               ? TextRequestPhase::kDecodeReady
                               : TextRequestPhase::kPrefilling,
                           std::memory_order_release);
      if (request->runner_request.prefill_complete()) {
        request->decode_due = true;
        decoding.push_back(std::move(request));
      } else {
        auto next = prefilling.end();
        if (!prefilling.empty() &&
            prefilling.back()->id == last_prefill_request_id) {
          --next;
        }
        prefilling.insert(next, std::move(request));
      }
      return true;
    } catch (...) {
      CompleteFailure(request, std::current_exception());
      return false;
    }
  }

  void Admit(std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
             std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
             std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
             std::deque<std::shared_ptr<ScheduledRequest>>& waiting,
             std::deque<std::shared_ptr<ScheduledRequest>>& aside,
             const std::stop_token& stop_token) {
    UpdateWaiting(waiting);
    UpdateAside(aside);
    const std::array<const std::deque<std::shared_ptr<ScheduledRequest>>*, 2>
        residents{&prefilling, &capturing};
    // A paused request in `aside` holds no session and is never counted.
    while (!stop_token.stop_requested() &&
           prefilling.size() + decoding.size() + capturing.size() <
               runner_pool->capacity()) {
      if (!aside.empty()) {
        if (!aside_short_served &&
            ShortQueuedId(scheduler_policy.aside_max_short_tokens) != 0) {
          auto short_request =
              PopShort(scheduler_policy.aside_max_short_tokens);
          if (short_request != nullptr) {
            aside_short_served = true;
            AdmitOne(std::move(short_request), residents, prefilling, decoding,
                     waiting, stop_token);
            continue;
          }
        }
        auto paused = std::move(aside.front());
        aside.pop_front();
        if (CompleteIfStopped(paused)) {
          aside_short_served = false;
          continue;
        }
        const auto saved_cached = paused->result.cached_prompt_tokens;
        const auto saved_hit = paused->result.cache_hit;
        const auto saved_miss = paused->result.cache_miss_reason;
        const auto saved_common = paused->result.cache_common_prefix_tokens;
        const auto saved_checkpoint = paused->result.cache_checkpoint_tokens;
        const auto saved_restore_bytes = paused->result.cache_restore_bytes;
        const auto saved_restore_ms = paused->result.cache_restore_ms;
        const auto saved_disk_hit = paused->result.cache_disk_hit;
        const auto saved_queue_ms = paused->result.queue_ms;
        AdmitOne(paused, residents, prefilling, decoding, waiting, stop_token);
        paused->result.cached_prompt_tokens = saved_cached;
        paused->live_cached_prompt_tokens.store(saved_cached,
                                                std::memory_order_relaxed);
        paused->result.cache_hit = saved_hit;
        paused->result.cache_miss_reason = saved_miss;
        paused->result.cache_common_prefix_tokens = saved_common;
        paused->result.cache_checkpoint_tokens = saved_checkpoint;
        paused->result.cache_restore_bytes = saved_restore_bytes;
        paused->result.cache_restore_ms = saved_restore_ms;
        paused->result.cache_disk_hit = saved_disk_hit;
        paused->result.queue_ms = saved_queue_ms;
        try {
          std::ostringstream line;
          line << "event=prompt_resumed id=" << paused->id
               << " position=" << paused->resumed_at << " waited_ms="
               << std::chrono::duration<double, std::milli>(Clock::now() -
                                                            aside_paused_at)
                      .count();
          Logger::Info("cache", line.str());
        } catch (...) {
        }
        aside_short_served = false;
        continue;
      }
      auto request = PopReleased(waiting);
      if (request == nullptr) {
        if (prefilling.size() + decoding.size() + capturing.size() +
                waiting.size() >=
            runner_pool->capacity())
          return;
        request = PopQueued();
      }
      if (request == nullptr)
        return;
      AdmitOne(std::move(request), residents, prefilling, decoding, waiting,
               stop_token);
    }
  }

  void RecordPrefill(const std::shared_ptr<ScheduledRequest>& request,
                     const TextPrefillStep& step, double step_ms,
                     double prompt_ms, bool decoder_runnable, bool peer_waiting,
                     bool first_in_chunk = true) {
    request->result.prefill_ms += prompt_ms;
    request->result.prefill_tokens += step.consumed_tokens;
    if (!decoder_runnable && !peer_waiting)
      publication_prefill.Observe(step.consumed_tokens, step_ms);
    request->live_prefill_tokens.store(request->result.prefill_tokens,
                                       std::memory_order_relaxed);
    detail::TotalPromptTokens().fetch_add(step.consumed_tokens,
                                          std::memory_order_relaxed);
    ++request->result.prefill_chunks;
    request->result.max_prefill_chunk_tokens = std::max(
        request->result.max_prefill_chunk_tokens, step.consumed_tokens);
    LogPrefillProgress(request, step.consumed_tokens, step_ms);
    PublishPromptProgress(request);

    if (decoder_runnable) {
      ++request->result.active_decode_prefill_chunks;
      if (first_in_chunk)
        ++consecutive_active_prefill_chunks;
      request->result.max_consecutive_active_prefill_chunks =
          std::max(request->result.max_consecutive_active_prefill_chunks,
                   consecutive_active_prefill_chunks);
    } else {
      consecutive_active_prefill_chunks = 0;
    }
  }

  // An already-resident group counts as one active prefill chunk.
  // No waiting for peers. Keep the queue untouched on clean scalar fallback.
  bool TrySharedPrefill(std::deque<std::shared_ptr<ScheduledRequest>>& pending,
                        std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
                        bool refresh, std::size_t width = 2) {
    if ((width != 2 && width != 3) || pending.size() < width)
      return false;
    std::array<TextRunnerPool::Request*, 3> slots{};
    auto batch = std::span(slots).first(width);
    std::size_t rows = 0;
    for (std::size_t i = 0; i < width; ++i) {
      if (width == 3 && pending[i]->plain_worker)
        return false;
      batch[i] = &pending[i]->runner_request;
      rows += batch[i]->prompt_tokens();
    }
    if (rows >= (width == 3 ? 128U : 96U) ||
        rows > prefill_policy.decode_active_tokens)
      return false;
    for (std::size_t i = 0; i < batch.size(); ++i) {
      if (CompleteIfStopped(pending[i])) {
        pending.erase(pending.begin() + i);
        return true;
      }
    }
    const auto start = Clock::now();
    try {
      const auto* preview = core::GetEnv("SUPERROC_PAIR_PREVIEW");
      const auto* early = core::GetEnv("SUPERROC_EARLY_FIRST_TOKEN");
      const bool publish =
          refresh && preview && std::string_view(preview) == "1" &&
          (!early || early[0] != '0') && !pending[0]->plain_worker &&
          !pending[1]->plain_worker;
      // The backend borrows these hooks during this synchronous pass only.
      // Restore on exceptions and on clean fallback to ordinary prefill.
      struct ResetHooks {
        std::span<TextRunnerPool::Request*> batch;
        ~ResetHooks() {
          for (auto* r : batch)
            r->SetPromptLogitsHook({});
        }
      } reset{publish ? std::span<TextRunnerPool::Request*>(batch)
                      : std::span<TextRunnerPool::Request*>{}};
      if (publish) {
        for (std::size_t i = 0; i < batch.size(); ++i)
          batch[i]->SetPromptLogitsHook(
              [this, &pending, i] { PublishPromptLogits(pending[i]); });
      }
      if (!runner_pool->TryPrefillCold(batch))
        return false;
    } catch (...) {
      const auto failure = ClassifyFailure(std::current_exception());
      for (std::size_t i = 0; i < batch.size(); ++i) {
        auto request = std::move(pending.front());
        pending.pop_front();
        if (!CompleteIfStopped(request))
          CompleteFailure(request, failure, true);
      }
      return true;
    }
    if (refresh)
      for (auto& peer : decoding)
        if (!peer->plain_worker)
          peer->shared_admission = true;
    const auto ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::fprintf(stderr,
                 pending.front()->plain_worker
                     ? "SUPERROC_WORKER_PAIR width=%zu rows=%zu ms=%.3f\n"
                     : "SUPERROC_SHARED_PREFILL width=%zu rows=%zu ms=%.3f\n",
                 batch.size(), rows, ms);
    for (std::size_t i = 0; i < batch.size(); ++i) {
      auto request = std::move(pending.front());
      pending.pop_front();
      try {
        last_prefill_request_id = request->id;
        const TextPrefillStep step{
            .consumed_tokens = request->runner_request.prompt_tokens(),
            .decode_ready = true};
        if (request->first_token_failure) {
          CompleteFailure(request,
                          std::exchange(request->first_token_failure, nullptr));
          continue;
        }
        double prompt_ms = ms;
        if (request->previous_token) {
          const auto offset = std::chrono::duration<double, std::milli>(
                                  start - request->request_start)
                                  .count();
          prompt_ms = std::clamp(request->result.ttft_ms - offset, 0.0, ms);
          request->result.prefill_tail_ms += ms - prompt_ms;
        }
        RecordPrefill(request, step, ms, prompt_ms, true, false, i == 0);
        if (CompleteIfStopped(request))
          continue;
        request->phase.store(TextRequestPhase::kDecodeReady,
                             std::memory_order_release);
        request->shared_admission = refresh;
        // Publish exactly one preview per lease. The existing first-step
        // check consumes it without streaming the same token twice.
        if (PrepareFirstSnapshot(request) || !IsTerminal(request))
          decoding.push_back(std::move(request));
      } catch (...) {
        const auto failure = ClassifyFailure(std::current_exception());
        if (!CompleteIfStopped(request))
          CompleteFailure(request, failure, true);
      }
    }
    return true;
  }

  /// The step of a prompt that nobody waits for yet. A request that arrives
  /// during a step waits for its end, so a server with several sessions takes
  /// the runner's shared step instead of all that is left. A remainder a
  /// little longer than the step stays whole: a short last pass costs more
  /// than it saves.
  [[nodiscard]] std::size_t LonePrefillBudget(
      const std::shared_ptr<ScheduledRequest>& request) const {
    const auto remaining = request->runner_request.prompt_tokens() -
                           request->runner_request.prefill_position();
    return shared_prefill_step == 0 ||
                   remaining <= shared_prefill_step + shared_prefill_step / 8
               ? request->runner_request.prompt_tokens()
               : shared_prefill_step;
  }

  void StepPrefill(const std::shared_ptr<ScheduledRequest>& request,
                   bool decoder_runnable, bool peer_waiting = false) {
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kPrefilling,
                           std::memory_order_release);
      last_prefill_request_id = request->id;
      // A slice of the work behind the next pass is a turn of its own: the
      // decoders and the other prompts run in between, a cancellation is seen,
      // and the stall monitor counts it.
      const auto prepare_start = Clock::now();
      if (request->runner_request.PreparePrefill()) {
        request->result.prefill_ms += std::chrono::duration<double, std::milli>(
                                          Clock::now() - prepare_start)
                                          .count();
        (void)CompleteIfStopped(request);
        return;
      }
      // Bound work for short waiting prefills and captures as well as decoders.
      // Long prefills alone retain the model's efficient chunk size. Runners
      // with deterministic cuts (Flint) never subdivide: their chunk
      // boundaries stay a function of their own prompt and position only.
      const bool bounded_prefill = incremental_prefill_supported &&
                                   !deterministic_prefill_cuts &&
                                   (decoder_runnable || peer_waiting);
      const std::size_t budget = bounded_prefill
                                     ? prefill_policy.decode_active_tokens
                                     : LonePrefillBudget(request);
      if ((decoder_runnable || runner_pool->capacity() > 1) &&
          !incremental_prefill_supported) {
        request->result.prefill_fallback_reason =
            "incremental_prefill_unavailable";
      }
      // The draft catch-up and prompt snapshot left in the step that ends the
      // prompt do not change the first token: publish it ahead of them.
      static const bool early_first_token = [] {
        const char* e = ::superroc::core::GetEnv("SUPERROC_EARLY_FIRST_TOKEN");
        return e == nullptr || e[0] != '0';
      }();
      // A watched reply may still lose its first tokens (TextCallWatch).
      if (multi_token_decode && early_first_token && !request->text_calls) {
        request->runner_request.SetPromptLogitsHook(
            [this, &request] { PublishPromptLogits(request); });
      }
      const auto start = Clock::now();
      const bool first_token_pending = !request->previous_token.has_value();
      const auto step = [&] {
        const ::superroc::core::SpecRequestTagScope spec_tag(
            request->trace_request_id);
        return request->runner_request.Prefill(budget);
      }();
      request->runner_request.SetPromptLogitsHook({});
      if (request->first_token_failure) {
        CompleteFailure(request,
                        std::exchange(request->first_token_failure, nullptr));
        return;
      }
      const double step_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - start)
              .count();
      // When the first token went out inside this step, the client's wait
      // for the prompt ended there. The rest of the step is reported as the
      // prompt's tail, not as prompt time.
      double prompt_ms = step_ms;
      if (first_token_pending && request->previous_token.has_value()) {
        const double step_start_ms = std::chrono::duration<double, std::milli>(
                                         start - request->request_start)
                                         .count();
        prompt_ms =
            std::clamp(request->result.ttft_ms - step_start_ms, 0.0, step_ms);
        request->result.prefill_tail_ms += step_ms - prompt_ms;
      }
      RecordPrefill(request, step, step_ms, prompt_ms, decoder_runnable,
                    peer_waiting);
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(step.decode_ready ? TextRequestPhase::kDecodeReady
                                             : TextRequestPhase::kPrefilling,
                           std::memory_order_release);
    } catch (...) {
      // Classify before the stop check: a request that is also cancelled or
      // past its deadline would otherwise reach Cancel() or a deadline error
      // on the context that just failed, and the DeviceUsable probe in
      // ClassifyFailure is the only place that notices the loss.
      const auto failure = ClassifyFailure(std::current_exception());
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure, true);
      }
    }
  }

  [[nodiscard]] std::optional<Clock::time_point> PrepareDecode(
      const std::shared_ptr<ScheduledRequest>& request) {
    if (CompleteIfStopped(request)) {
      return std::nullopt;
    }

    if (request->advance_pending) {
      if (!request->runner_request.PreparePromptSnapshot())
        return std::nullopt;
      request->advance_pending = false;
      if (!final_token_advance_required &&
          request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
        return std::nullopt;
      }
      // Snapshot capture and work for other requests are outside this step.
      return Clock::now();
    }
    request->phase.store(TextRequestPhase::kDecoding,
                         std::memory_order_release);
    const auto decode_start = Clock::now();
    // The prompt-logits hook may have published a first token whose piece
    // already ended the reply. The multi-token first-snapshot path
    // finishes the request right there, and a request that shares a decode
    // batch with a peer must finish the same way, before any further
    // selection or advance.
    if (request->preview_token && EndedEarly(request)) {
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      CompleteEarly(request);
      return std::nullopt;
    }
    const auto selection = request->runner_request.SelectNext();
    if (selection.stop) {
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return std::nullopt;
    }
    if (request->preview_token) {
      // The prompt-logits hook published this token when the prompt ended;
      // the multi-token path consumes it instead of publishing again, and so
      // does a request that shares a decode batch with a peer.
      if (selection.token != *request->preview_token) {
        throw std::runtime_error("first-token preview disagrees with decoding");
      }
      request->preview_token.reset();
      request->advance_pending = true;
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      return PrepareDecode(request);
    }

    if (!PublishSelection(request, selection, decode_start)) {
      return std::nullopt;
    }
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    NoteLoopGuardFired(request);
    if (EndedEarly(request)) {
      CompleteEarly(request);
      return std::nullopt;
    }
    request->advance_pending = true;
    return PrepareDecode(request);
  }

  /// Runs inside the prefill step that ends the prompt, so it must not
  /// complete the request: a failure waits for that step to return.
  void PublishPromptLogits(const std::shared_ptr<ScheduledRequest>& request) {
    if (!request->result.tokens.empty() || request->preview_stops)
      return;
    const auto preview = request->runner_request.PreviewPromptLogits();
    if (preview && !preview->stop) {
      request->first_token_failure = PublishSelectionOutput(request, *preview);
      if (!request->first_token_failure)
        request->preview_token = preview->token;
    }
    request->preview_stops = preview && preview->stop;
  }

  [[nodiscard]] bool PublishSelection(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeSelection& selection, Clock::time_point decode_start) {
    if (auto failure = PublishSelectionOutput(request, selection)) {
      CompleteFailure(request, failure);
      return false;
    }
    return !CompleteIfStopped(request, decode_start);
  }

  /// Sends one selected token to the client. Returns why it could not.
  [[nodiscard]] std::exception_ptr PublishSelectionOutput(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeSelection& selection) {
    const auto now = Clock::now();
    if (!request->previous_token.has_value()) {
      request->result.ttft_ms = std::chrono::duration<double, std::milli>(
                                    now - request->request_start)
                                    .count();
      core::CacheTimeline("event=first_token ttft_ms=%.3f",
                          request->result.ttft_ms);
    } else {
      const auto inter_token = now - *request->previous_token;
      request->inter_token_total += inter_token;
      request->result.max_inter_token_ms = std::max(
          request->result.max_inter_token_ms,
          std::chrono::duration<double, std::milli>(inter_token).count());
      ++request->inter_token_samples;
    }
    request->previous_token = now;
    if (request->token_times)
      request->result.token_ms.push_back(
          std::chrono::duration<float, std::milli>(now - request->request_start)
              .count() -
          static_cast<float>(request->result.ttft_ms));
    std::optional<std::string> marked;
    if (request->quotes.inside()) {
      const auto& runner = request->runner_request;
      marked = request->quotes.Read(
          selection.piece,
          runner && (runner.reasoning_budget_fired() ||
                     runner.loop_guard_fired() || runner.answer_watch_fired()));
      if (!request->quotes.inside() && request->quotes.opened())
        request->result.thought_end = request->result.tokens.size() + 1;
    }
    const std::string& text = marked ? *marked : selection.piece;
    if (text.size() >
        request->max_output_bytes - request->generated_output_bytes) {
      return std::make_exception_ptr(
          TextGenerationError(TextGenerationErrorCode::kOutputLimit,
                              "text generation output byte limit exceeded"));
    }
    const std::size_t piece_start = request->generated_output_bytes;
    request->generated_output_bytes += text.size();
    request->result.tokens.push_back(selection.token);
    request->live_generated_tokens.store(request->result.tokens.size(),
                                         std::memory_order_relaxed);
    detail::TotalGenTokens().fetch_add(1, std::memory_order_relaxed);
    // Logprobs are purely observational: when the request did not ask for
    // them, no entry is appended, no text is copied and no Decode runs, so
    // token_logprobs stays empty and the queued piece carries no metadata.
    // When armed, each token gets one entry in token_logprobs, in order; a
    // matched stop sequence then removes the entries of the tokens it
    // swallowed whole. Runners without a tokenizer leave text empty; fill it
    // from the runner so the transport never maps an id to text itself.
    const auto piece =
        request->stop_filter.enabled() ? request->stop_filter.Push(text) : text;
    std::optional<TextGenerationBackend::TokenMeta> meta;
    if (request->sampling.logprobs) {
      auto& logged = request->result.token_logprobs.emplace_back();
      request->logprob_starts.push_back(piece_start);
      if (selection.logprobs.has_value()) {
        logged = *selection.logprobs;
      } else {
        logged.token = selection.token;
        logged.logprob = std::numeric_limits<double>::quiet_NaN();
      }
      if (logged.text.empty()) {
        logged.text = selection.piece;
      }
      if (logged.text.empty()) {
        try {
          logged.text =
              runner_pool->runner().Decode(std::span<const TextRunnerToken>(
                  &request->result.tokens.back(), 1));
        } catch (...) {
        }
      }
      for (auto& entry : logged.top) {
        if (!entry.text.empty())
          continue;
        try {
          const TextRunnerToken id = static_cast<TextRunnerToken>(entry.token);
          entry.text = runner_pool->runner().Decode(
              std::span<const TextRunnerToken>(&id, 1));
        } catch (...) {
        }
      }
      if (selection.logprobs.has_value()) {
        meta = TextGenerationBackend::TokenMeta{
            .token = selection.token, .piece = piece, .logprobs = logged};
      }
    }
    // A token whose text the stop filter is holding back still reports: its
    // entry rides an empty piece, and the transport attaches it to the text
    // that follows. A token the matched stop sequence swallowed whole reports
    // nothing.
    const bool report_held =
        meta.has_value() && !request->stop_filter.stopped();
    if ((!piece.empty() || !request->stop_filter.enabled() || report_held) &&
        !PublishPiece(request, piece, std::move(meta))) {
      return std::make_exception_ptr(TextGenerationError(
          TextGenerationErrorCode::kOutputBackpressure,
          "text generation buffered output limit exceeded"));
    }
    if (incremental_text_is_exact) {
      request->result.text += piece;
    }
    if (request->stop_filter.stopped()) {
      request->result.stop_sequence = request->stop_filter.matched_sequence();
      // The reports follow the returned text: a token that starts at or past
      // its end contributed nothing to it.
      auto& reports = request->result.token_logprobs;
      while (!reports.empty() &&
             request->logprob_starts.back() >= request->result.text.size()) {
        reports.pop_back();
        request->logprob_starts.pop_back();
      }
    } else if (request->reply_end && !request->result.reply_ended) {
      request->result.reply_ended = request->reply_end(selection.piece);
    }
    return nullptr;
  }

  void FinishAdvanced(const std::shared_ptr<ScheduledRequest>& request,
                      Clock::time_point decode_start) {
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    LogDecodeProgress(request);
    if (CompleteIfStopped(request)) {
      return;
    }
    if (request->result.tokens.size() >= request->token_limit) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
    }
  }

  static void AccountStep(const std::shared_ptr<ScheduledRequest>& request,
                          const TextDecodeStep& step) {
    // Count confirmed selections before publication can stop. RemainingTokens
    // already excludes held text and credits a preview that this step repeats.
    request->confirmed_end = request->token_limit - RemainingTokens(*request) +
                             step.selections.size();
    auto& result = request->result;
    result.draft_rounds += step.draft_rounds;
    result.draft_tokens += step.draft_tokens;
    result.draft_accepted_tokens += step.draft_accepted_tokens;
    result.lookup_tokens += step.lookup_tokens;
    result.lookup_accepted_tokens += step.lookup_accepted_tokens;
    result.grammar_tokens += step.grammar_tokens;
    result.grammar_accepted_tokens += step.grammar_accepted_tokens;
  }

  static void AccountMultiTokenStep(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeStep& step) {
    ++request->result.multi_token_steps;
    request->result.multi_token_selections += step.selections.size();
    AccountStep(request, step);
  }

  /// Advances over the published token and publishes the tokens the same pass
  /// confirmed after it. False when that ended the request.
  [[nodiscard]] bool AdvancePublished(
      const std::shared_ptr<ScheduledRequest>& request,
      std::optional<Clock::time_point>& decode_start) {
    // The last token of a reply that ends at its limit is selected and never
    // stored, so that the next turn finds the same prefix.
    const auto taken =
        request->result.tokens.size() + (final_token_advance_required ? 0 : 1);
    const auto step = request->runner_request.AdvanceThroughGrammar(
        request->token_limit > taken ? request->token_limit - taken : 0);
    AccountStep(request, step);
    bool ended = false;
    {
      const StepOutput output(*request);
      for (const auto& selection : step.selections) {
        if (!PublishSelection(request, selection, *decode_start))
          return false;
        ended = EndedEarly(request);
        if (ended) {
          request->step_ends_reply = request->result.reply_ended &&
                                     &selection == &step.selections.back();
          break;
        }
      }
    }
    if (ended) {
      const auto elapsed = Clock::now() - *decode_start;
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(elapsed).count();
      decode_start.reset();
      CompleteEarly(request);
      return false;
    }
    if (!step.selections.empty())
      NoteLoopGuardFired(request);
    return true;
  }

  void StepDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    if (multi_token_decode || request->reply_rows) {
      StepMultiTokenDecode(request);
      return;
    }
    std::optional<Clock::time_point> decode_start;
    try {
      decode_start = PrepareDecode(request);
      if (!decode_start.has_value()) {
        return;
      }
      {
        const ::superroc::core::SpecRequestTagScope spec_tag(
            request->trace_request_id);
        if (!AdvancePublished(request, decode_start))
          return;
      }
      const auto start = *decode_start;
      decode_start.reset();
      FinishAdvanced(request, start);
    } catch (...) {
      // Classify before the stop check (see StepPrefill's catch).
      const auto failure = ClassifyFailure(std::current_exception());
      if (!CompleteIfStopped(request, decode_start)) {
        CompleteFailure(request, failure, true);
      }
    }
  }

  /// How many tokens the next step may bring.
  static std::size_t RemainingTokens(const ScheduledRequest& request) {
    return request.token_limit - request.result.tokens.size() -
           request.held.size() + (request.preview_token.has_value() ? 1 : 0);
  }

  /// The reply of a watched request ends: tokens that the client never got
  /// (held back, or the opening of a call behind a stop sequence) must not stay
  /// in the saved conversation.
  static void DropUnsent(const std::shared_ptr<ScheduledRequest>& request) {
    if (!request->text_calls_watched)
      return;
    request->held.clear();
    request->runner_request.TakeBackUnsent(request->result.tokens.size());
  }

  /// The tokens of `step` that the client gets now. Holds the ones back that
  /// may open a tool call written as text, and replaces them by the opening of
  /// a real call once that shows (see TextCallWatch).
  static void WatchTextCalls(const std::shared_ptr<ScheduledRequest>& request,
                             TextDecodeStep* step) {
    if (!request->text_calls)
      return;
    auto& held = request->held;
    std::vector<TextDecodeSelection> publish;
    const auto release = [&] {
      std::ranges::move(held, std::back_inserter(publish));
      held.clear();
    };
    for (std::size_t i = 0; i < step->selections.size(); ++i) {
      auto& selection = step->selections[i];
      const auto verdict = request->text_calls->Feed(selection.piece);
      if (verdict == TextCallWatch::Verdict::kCall) {
        // The tokens behind this one belong to the text, too.
        const std::size_t taken_back =
            held.size() + step->selections.size() - i;
        const std::size_t sent = request->result.tokens.size() + publish.size();
        auto opening = request->runner_request.OpenCall(
            taken_back, request->text_calls->name(),
            request->token_limit - sent);
        if (!opening.empty()) {
          // The runner took the old text back. Its replacement is forced.
          request->confirmed_end = sent;
          Logger::Info("scheduler",
                       "request=" + std::to_string(request->id) +
                           " event=text_call_opened name=" +
                           request->text_calls->name() +
                           " tokens_taken_back=" + std::to_string(taken_back) +
                           " tokens_written=" + std::to_string(opening.size()));
          held.clear();
          std::ranges::move(opening, std::back_inserter(publish));
          step->stop = false;
          break;
        }
      }
      held.push_back(std::move(selection));
      if (verdict != TextCallWatch::Verdict::kHold)
        release();
    }
    if (step->stop ||
        request->result.tokens.size() + publish.size() + held.size() >=
            request->token_limit) {
      release();
      request->text_calls.reset();
    } else if (request->text_calls->done()) {
      request->text_calls.reset();
    }
    step->selections = std::move(publish);
  }

  // One log line for a drafter that offers nothing or is never right.
  void WatchDrafter(const TextDecodeStep& step) {
    if (!watch_drafter)
      return;
    if (const auto line = drafter_watch.Observe(step))
      Logger::Warn("scheduler", *line);
  }

  void StepMultiTokenDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    std::optional<Clock::time_point> decode_start;
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      if (!PrepareFirstSnapshot(request))
        return;
      decode_start = Clock::now();
      const std::size_t remaining = RemainingTokens(*request);
      auto step = [&] {
        const ::superroc::core::SpecRequestTagScope spec_tag(
            request->trace_request_id);
        return request->runner_request.DecodeStep(remaining);
      }();
      AccountMultiTokenStep(request, step);
      WatchDrafter(step);

      CheckPreviewResult(request, step);
      WatchTextCalls(request, &step);
      {
        const StepOutput output(*request);
        for (const auto& selection : step.selections) {
          if (!PublishDecodedSelection(request, selection, *decode_start)) {
            return;
          }
          if (EndedEarly(request)) {
            request->step_ends_reply = request->result.reply_ended &&
                                       &selection == &step.selections.back();
            break;
          }
        }
      }
      NoteLoopGuardFired(request);

      const auto elapsed = Clock::now() - *decode_start;
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(elapsed).count();
      decode_start.reset();
      LogDecodeProgress(request);
      if (EndedEarly(request)) {
        CompleteEarly(request);
        return;
      }
      if (step.stop) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
        return;
      }
      if (request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
      }
    } catch (...) {
      // Classify before the stop check (see StepPrefill's catch).
      const auto failure = ClassifyFailure(std::current_exception());
      if (!CompleteIfStopped(request, decode_start)) {
        CompleteFailure(request, failure, true);
      }
    }
  }

  bool PrepareFirstSnapshot(const std::shared_ptr<ScheduledRequest>& request) {
    // A watched reply may still lose its first tokens.
    if (request->result.tokens.empty() && !request->preview_stops &&
        !request->text_calls) {
      const auto preview_start = Clock::now();
      const auto preview = request->runner_request.PreviewFirstToken();
      if (preview && !preview->stop) {
        if (!PublishSelection(request, *preview, preview_start))
          return false;
        request->preview_token = preview->token;
      }
      request->preview_stops = preview && preview->stop;
      request->result.decode_ms += std::chrono::duration<double, std::milli>(
                                       Clock::now() - preview_start)
                                       .count();
      LogDecodeProgress(request);
    }
    if (EndedEarly(request)) {
      CompleteEarly(request);
      return false;
    }
    if (!request->runner_request.PreparePromptSnapshot())
      return false;
    if (request->preview_stops) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return false;
    }
    return !CompleteIfStopped(request);
  }

  static void CheckPreviewResult(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeStep& step) {
    if (request->preview_token &&
        (step.selections.empty() ||
         step.selections.front().token != *request->preview_token)) {
      throw std::runtime_error("first-token preview disagrees with decoding");
    }
  }

  bool PublishDecodedSelection(const std::shared_ptr<ScheduledRequest>& request,
                               const TextDecodeSelection& selection,
                               Clock::time_point decode_start) {
    if (request->preview_token) {
      request->preview_token.reset();
      return true;
    }
    return PublishSelection(request, selection, decode_start);
  }

  void StepDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests,
      std::size_t admission_cap) {
    // A spoken step must read its own residual before another launch.
    // Keep the rest of this turn together on the normal batch path.
    if (std::ranges::any_of(
            requests, [](const auto& r) { return bool(r->reply_rows); })) {
      std::vector<std::shared_ptr<ScheduledRequest>> peers;
      for (const auto& r : requests) {
        if (r->reply_rows)
          StepDecode(r);
        else
          peers.push_back(r);
      }
      if (!peers.empty())
        StepDecodeBatch(peers, admission_cap);
      return;
    }
    const auto selected_plan = runner_pool->SelectDecodePlan(requests.size());
    if (batched_multi_token_decode &&
        (batched_multi_token_decode_max_width == 0 ||
         selected_plan.physical_width <=
             batched_multi_token_decode_max_width)) {
      StepMultiTokenDecodeBatch(requests, admission_cap);
      return;
    }
    if (requests.size() == 1) {
      StepDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      try {
        const auto decode_start = PrepareDecode(request);
        if (decode_start.has_value()) {
          prepared.push_back({
              .request = request,
              .decode_start = *decode_start,
          });
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    if (prepared.size() == 1) {
      try {
        prepared.front().request->runner_request.Advance();
        FinishAdvanced(prepared.front().request, prepared.front().decode_start);
      } catch (...) {
        CompleteFailure(prepared.front().request, std::current_exception());
      }
      return;
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      for (const auto& item : prepared) {
        if (CompleteIfStopped(item.request))
          continue;
        try {
          item.request->runner_request.Advance();
          FinishAdvanced(item.request, item.decode_start);
        } catch (...) {
          CompleteFailure(item.request, std::current_exception());
        }
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    runner_requests.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
    }
    std::vector<std::exception_ptr> failures;
    try {
      failures = runner_pool->AdvanceBatch(runner_requests, plan);
    } catch (...) {
      // Classify once before the stop checks, as the per-lane path does: a
      // stopped lane would otherwise cancel on the context that just failed.
      const auto failure = ClassifyFailure(std::current_exception());
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request, item.decode_start))
          CompleteFailure(item.request, failure, true);
      }
      return;
    }

    // Classify every failed lane before committing a successful peer: its
    // snapshot/commit may also touch the context that just failed.
    for (auto& failure : failures) {
      if (failure)
        failure = ClassifyFailure(std::move(failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    const std::string execution_plan =
        "batched-w" + std::to_string(plan.physical_width);
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      const auto& item = prepared[i];
      if (failures[i]) {
        if (!CompleteIfStopped(item.request, item.decode_start))
          CompleteFailure(item.request, failures[i], true);
        continue;
      }
      // Completing one request can throw (a cache commit or the stop
      // filter's tail). Fail only that request, as the single-request path
      // does; its peers in this batch still finish.
      try {
        item.request->result.physical_execution_width = std::max(
            item.request->result.physical_execution_width, plan.physical_width);
        item.request->result.execution_plan = execution_plan;
        FinishAdvanced(item.request, item.decode_start);
      } catch (...) {
        const auto failure = std::current_exception();
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure);
      }
    }
  }

  void StepMultiTokenDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests,
      std::size_t admission_cap) {
    if (requests.size() == 1) {
      StepMultiTokenDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
      std::size_t remaining;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      if (CompleteIfStopped(request)) {
        continue;
      }
      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      try {
        if (!PrepareFirstSnapshot(request))
          continue;
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        continue;
      }
      prepared.push_back({
          .request = request,
          .decode_start = Clock::now(),
          .remaining = RemainingTokens(*request),
      });
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    if (prepared.size() == 1) {
      StepMultiTokenDecode(prepared.front().request);
      return;
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      for (const auto& item : prepared) {
        StepMultiTokenDecode(item.request);
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    std::vector<std::size_t> max_tokens;
    std::vector<std::size_t> remaining;
    runner_requests.reserve(prepared.size());
    max_tokens.reserve(prepared.size());
    remaining.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
      max_tokens.push_back(admission_cap
                               ? std::min(item.remaining, admission_cap)
                               : item.remaining);
      remaining.push_back(item.remaining);
    }

    std::vector<TextDecodeStep> steps;
    try {
      steps = runner_pool->DecodeBatch(runner_requests, max_tokens, plan,
                                       remaining);
    } catch (...) {
      // Classify once before the stop checks (see the AdvanceBatch catch).
      const auto failure = ClassifyFailure(std::current_exception());
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request, item.decode_start))
          CompleteFailure(item.request, failure, true);
      }
      return;
    }

    for (auto& step : steps) {
      if (step.failure)
        step.failure = ClassifyFailure(std::move(step.failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    for (std::size_t index = 0; index < prepared.size(); ++index) {
      const auto& item = prepared[index];
      auto& step = steps[index];
      // The pool already accepted this step. Count its work even if the
      // client cancelled while the batch was running.
      if (!step.failure)
        AccountMultiTokenStep(item.request, step);
      if (CompleteIfStopped(item.request, item.decode_start))
        continue;
      if (step.failure) {
        if (!CompleteIfStopped(item.request, item.decode_start))
          CompleteFailure(item.request, step.failure, true);
        continue;
      }
      if (step.execution_plan.physical_width >=
          item.request->result.physical_execution_width) {
        item.request->result.physical_execution_width =
            step.execution_plan.physical_width;
        item.request->result.execution_plan =
            step.execution_plan.kind == TextExecutionPlanKind::kBatched
                ? "batched-w" +
                      std::to_string(step.execution_plan.physical_width)
                : (runner_pool->capacity() == 1 ? "serial-c1"
                                                : "serial-fallback");
      }
      // A shared pass may leave drafting out on purpose: only a pass with
      // drafts says something about the drafter.
      if (step.draft_tokens > 0)
        WatchDrafter(step);

      bool published = true;
      // On the first full-width turn a rejected draft can leave only
      // the already published token. Bridge that turn once as well, then
      // clear the per-request flag before normal decoding continues.
      const bool refresh = item.request->shared_admission &&
                           (admission_cap || prepared.size() == 8) &&
                           item.request->preview_token && !step.stop &&
                           step.selections.size() == 1;
      if (!admission_cap)
        item.request->shared_admission = false;
      try {
        CheckPreviewResult(item.request, step);
        WatchTextCalls(item.request, &step);
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
        continue;
      }
      // Publishing a token can throw for this request alone; fail only it.
      try {
        {
          const StepOutput output(*item.request);
          for (const auto& selection : step.selections) {
            if (!PublishDecodedSelection(item.request, selection,
                                         item.decode_start)) {
              published = false;
              break;
            }
            if (EndedEarly(item.request)) {
              item.request->step_ends_reply =
                  item.request->result.reply_ended &&
                  &selection == &step.selections.back();
              break;
            }
          }
        }
        // A one-row turn can consume just the token already streamed.
        // Preview only the completed target's next greedy selection. The
        // ordinary preview check consumes it exactly once on the next turn.
        if (refresh && published && !EndedEarly(item.request) &&
            !item.request->preview_token &&
            item.request->result.tokens.size() + 1 <
                item.request->token_limit &&
            !CompleteIfStopped(item.request, item.decode_start)) {
          auto next = item.request->runner_request.PreviewVerifiedNext();
          if (next && !next->stop) {
            published =
                PublishSelection(item.request, *next, item.decode_start);
            if (published) {
              item.request->preview_token = next->token;
              if (!admission_cap) {
                static const bool bridged = [] {
                  std::fprintf(stderr, "SUPERROC_SHARED_REFRESH full width\n");
                  return true;
                }();
                (void)bridged;
              }
              static const bool logged = [] {
                std::fprintf(stderr,
                             "SUPERROC_SHARED_REFRESH target preview\n");
                return true;
              }();
              (void)logged;
            }
          }
        }
      } catch (...) {
        const auto failure = std::current_exception();
        if (!CompleteIfStopped(item.request, item.decode_start))
          CompleteFailure(item.request, failure);
        continue;
      }
      if (!published || IsTerminal(item.request))
        continue;
      NoteLoopGuardFired(item.request);
      item.request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() -
                                                    item.decode_start)
              .count();
      LogDecodeProgress(item.request);
      try {
        if (EndedEarly(item.request)) {
          CompleteEarly(item.request);
        } else if (step.stop) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStop);
        } else if (item.request->result.tokens.size() >=
                   item.request->token_limit) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kLength);
        }
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
      }
    }
  }

  [[nodiscard]] static bool HasDueDecoder(
      const std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    return std::any_of(decoding.begin(), decoding.end(),
                       [](const auto& request) { return request->decode_due; });
  }

  /// Counts the tokens the model has advanced through. A published token
  /// still waiting for its advance, or a first-token preview, is not yet
  /// decode progress. The offset keeps the count from going below zero.
  [[nodiscard]] static std::size_t DecodedTokens(
      const ScheduledRequest& request) {
    return request.result.tokens.size() + 2 -
           (request.advance_pending ? 1 : 0) -
           (request.preview_token.has_value() ? 1 : 0);
  }

  static void MarkAllDecodersDue(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    for (const auto& request : decoding) {
      request->decode_due = true;
    }
  }

  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopDecoder(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      bool require_due) {
    const std::size_t candidates = decoding.size();
    for (std::size_t index = 0; index < candidates; ++index) {
      auto request = std::move(decoding.front());
      decoding.pop_front();
      if (!require_due || request->decode_due) {
        return request;
      }
      decoding.push_back(std::move(request));
    }
    auto request = std::move(decoding.front());
    decoding.pop_front();
    return request;
  }

  void CancelRemaining(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting,
      std::deque<std::shared_ptr<ScheduledRequest>>& aside) noexcept {
    std::vector<std::shared_ptr<ScheduledRequest>> remaining_queued;
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      remaining_queued.reserve(queued_count);
      for (auto& client : queued_clients) {
        std::move(client.requests.begin(), client.requests.end(),
                  std::back_inserter(remaining_queued));
      }
      queued_clients.clear();
      SetQueuedCountLocked(0);
    }
    for (const auto& request : remaining_queued) {
      CompleteCancelled(request);
    }
    for (const auto& request : prefilling) {
      CompleteCancelled(request);
    }
    for (const auto& request : decoding) {
      CompleteCancelled(request);
    }
    for (const auto& request : waiting) {
      CompleteCancelled(request);
    }
    for (const auto& request : aside) {
      CompleteCancelled(request);
    }
    prefilling.clear();
    decoding.clear();
    waiting.clear();
    aside.clear();
  }

  void Run(const std::stop_token& stop_token) noexcept {
    std::deque<std::shared_ptr<ScheduledRequest>> prefilling;
    std::deque<std::shared_ptr<ScheduledRequest>> decoding;
    std::deque<std::shared_ptr<ScheduledRequest>> capturing;
    // Cold requests waiting for a resident prefill of their shared prefix.
    std::deque<std::shared_ptr<ScheduledRequest>> waiting;
    // A long prefilling request paused at a checkpoint so a short queued
    // request can run on the single session. At most one entry.
    std::deque<std::shared_ptr<ScheduledRequest>> aside;
    // A prompt preview has not advanced the decode state. Permit one ready
    // peer to join it without waiting for arrivals or extending a live decode.
    const char* fair_flag = core::GetEnv("SUPERROC_SHORT_STREAM_FIRST");
    const bool stream_first = fair_flag && std::string_view(fair_flag) == "1";
    const char* pair_flag = core::GetEnv("SUPERROC_BATCH_START_PAIR");
    const bool pair_previews = pair_flag && std::string_view(pair_flag) == "1";
    const auto admission_cap = []() -> std::size_t {
      const char* value = core::GetEnv("SUPERROC_STREAM_ADMISSION_CAP");
      return value && (*value == '1' || *value == '2') && value[1] == 0
                 ? static_cast<std::size_t>(*value - '0')
                 : 0;
    }();
    const char* shared_flag = core::GetEnv("SUPERROC_SHARED_PREFILL");
    const bool shared_pair =
        shared_flag && std::string_view(shared_flag) == "2";
    const char* refresh_flag = core::GetEnv("SUPERROC_SHARED_REFRESH");
    const bool refresh = refresh_flag && std::string_view(refresh_flag) == "1";
    const char* solo_flag = core::GetEnv("SUPERROC_SECOND_SOLO");
    const bool second_solo = solo_flag && std::string_view(solo_flag) == "1";
    const char* ramp_flag = core::GetEnv("SUPERROC_STREAM_RAMP");
    const bool ramp = ramp_flag && std::string_view(ramp_flag) == "1";
    const char* burst_flag = core::GetEnv("SUPERROC_STREAM_DOUBLE");
    const bool double_short = burst_flag && std::string_view(burst_flag) == "1";
    const char* worker_flag = core::GetEnv("SUPERROC_WORKER_PAIR");
    const bool worker_pair =
        shared_pair && worker_flag && std::string_view(worker_flag) == "1";
    const char* open_flag = core::GetEnv("SUPERROC_OPEN_PAIR");
    const bool open_pair = open_flag && std::string_view(open_flag) == "1" &&
                           second_solo && shared_pair && pair_previews &&
                           refresh && ramp && batched_multi_token_decode &&
                           runner_pool->capacity() == 8;
    const auto cold_stream = [](const auto& r) {
      return r->publish_token_pieces && !r->own_deadline && !r->warmup &&
             r->sampling.temperature == 0.F && !r->sampling.shapes_rows() &&
             !r->sampling.uses_random_sampling() &&
             r->runner_request.prompt_tokens() <= 64;
    };
    const auto shareable = [&](const auto& r) {
      const auto n = r->runner_request.prompt_tokens();
      return !r->cache_prompt && !r->had_prompt_context && cold_stream(r) &&
             n >= 32 && n < 64 && !r->runner_request.cache_hit();
    };
    const char* pair_ramp_flag = core::GetEnv("SUPERROC_PAIR_RAMP");
    const bool pair_ramp = pair_ramp_flag &&
                           std::string_view(pair_ramp_flag) == "1" && ramp &&
                           refresh && shared_pair && pair_previews &&
                           admission_cap == 2 && batched_multi_token_decode;
    const auto* blend_flag = core::GetEnv("SUPERROC_BLEND129");
    const char* fold_flag = core::GetEnv("SUPERROC_PAIR_FOLD129");
    const char* tri_flag = core::GetEnv("SUPERROC_TRI129");
    const bool tri = open_pair && pair_ramp && !double_short && tri_flag &&
                     std::string_view(tri_flag) == "1";
    const bool blend = tri && blend_flag && std::string_view(blend_flag) == "1";
    const bool fold_pair = !tri && open_pair && pair_ramp && !double_short &&
                           fold_flag && std::string_view(fold_flag) == "1";
    const char* mixed_fair_flag = core::GetEnv("SUPERROC_MIXED_FAIR");
    const bool mixed_fair =
        mixed_fair_flag && std::string_view(mixed_fair_flag) == "1" &&
        batched_multi_token_decode && incremental_prefill_supported &&
        !deterministic_prefill_cuts;
    // Recognize short buffered work by shape, not by body or client.
    const auto cold_short = [](const auto& r) {
      return !r->cache_prompt && !r->runner_request.cache_hit() && !r->warmup &&
             !r->own_deadline && r->sampling.temperature == 0.F &&
             !r->sampling.shapes_rows() &&
             !r->sampling.uses_random_sampling() &&
             (r->publish_token_pieces
                  ? r->runner_request.prompt_tokens() <= 64
                  : r->token_limit <= 32 &&
                        r->runner_request.prompt_tokens() <= 128);
    };
    const auto worker_ready = [&](const auto& r) {
      const auto n = r->runner_request.prompt_tokens();
      return r->plain_worker && !r->publish_token_pieces &&
             r->token_limit <= 32 && !r->result.prefill_chunks && n >= 32 &&
             n < 64 && cold_short(r);
    };
    const char* team_flag = core::GetEnv("SUPERROC_WORKER_OPEN");
    const bool team_start = open_pair && worker_pair && mixed_fair &&
                            team_flag && std::string_view(team_flag) == "1";
    const char* cohort_flag = core::GetEnv("SUPERROC_MIXED_OPEN");
    const bool mixed_open =
        team_start && cohort_flag && std::string_view(cohort_flag) == "1";
    const char* mix_flag = core::GetEnv("SUPERROC_MIXED_PREFILL");
    const bool mix = !stream_first && multi_token_decode &&
                     incremental_prefill_supported &&
                     !deterministic_prefill_cuts && mix_flag &&
                     std::string_view(mix_flag) == "1";
    // Start with the arriving request. Then share short prefill turns
    // between two buffered jobs and one stream, FIFO within each class.
    // Count actual dispatches, never scheduler iterations. The first
    // buffered start counts toward the opening pair with a stream.
    unsigned buffered_starts = 1;
    bool started = false;
    auto pop_prefill = [&] {
      if (mix && started && prefilling.size() > 1) {
        const bool want_stream = buffered_starts >= 2;
        const auto limit =
            std::min<std::size_t>(128, prefill_policy.decode_active_tokens);
        for (auto it = prefilling.begin(); it != prefilling.end(); ++it) {
          const auto& r = *it;
          if (r->own_deadline || r->result.prefill_chunks ||
              r->runner_request.prompt_tokens() > limit)
            break;
          if (r->publish_token_pieces != want_stream)
            continue;
          if (it != prefilling.begin())
            std::rotate(prefilling.begin(), it, std::next(it));
          break;
        }
      }
      auto next = std::move(prefilling.front());
      prefilling.pop_front();
      if (mix) {
        started = true;
        buffered_starts =
            next->publish_token_pieces ? 0U : std::min(2U, buffered_starts + 1);
      }
      return next;
    };
    while (!stop_token.stop_requested()) {
      if (device_lost.load(std::memory_order_acquire))
        break;
      loop_working.store(true, std::memory_order_relaxed);
      ProcessQueuedCancellations();

      for (std::size_t count = capturing.size(); count != 0; --count) {
        auto request = std::move(capturing.front());
        capturing.pop_front();
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
          continue;
        }
        progress.fetch_add(1, std::memory_order_relaxed);
        if (!CompleteIfStopped(request)) {
          if (request->runner_request.prefill_complete()) {
            // Its capture already waited through peer prefill. Resume it
            // before another bounded chunk, as for any due decoder.
            request->decode_due = true;
            decoding.push_back(std::move(request));
          } else {
            prefilling.push_back(std::move(request));
          }
        }
      }
      Admit(prefilling, decoding, capturing, waiting, aside, stop_token);
      if (device_lost.load(std::memory_order_acquire))
        break;
      // An idle eight-slot server can open with a pair. The budget
      // starts at submission, not after acquisition. Any queued request,
      // cancellation or shutdown wakes it. Never wait behind active work.
      const auto open_ready = [&](const auto& r) {
        const auto n = r->runner_request.prompt_tokens();
        return !r->cache_prompt && !r->had_prompt_context && cold_stream(r) &&
               n >= 32 && n <= 47 && !r->runner_request.cache_hit() &&
               !r->result.prefill_chunks;
      };
      const bool idle_pair =
          open_pair && !stream_first && !mix && incremental_prefill_supported &&
          !deterministic_prefill_cuts && decoding.empty() &&
          capturing.empty() && waiting.empty() && !prefilling.empty();
      const bool opening = idle_pair && open_ready(prefilling.front());
      // At most 1 ms from submission for the first short worker. Never
      // wait behind active work or bypass a chat for a different partner.
      const bool team =
          idle_pair && team_start && worker_ready(prefilling.front()) &&
          prefilling.front()->runner_request.prompt_tokens() <= 47;
      if ((opening || team) && prefilling.size() == 1) {
        auto& first = prefilling.front();
        const auto until =
            first->request_start + std::chrono::milliseconds(team ? 1 : 6);
        if (Clock::now() < until) {
          std::unique_lock<std::mutex> lock(queue_mutex);
          queue_condition.wait_until(lock, until, [&] {
            return queued_count || stopping || stop_token.stop_requested() ||
                   first->cancellation_requested.load(
                       std::memory_order_relaxed) ||
                   device_lost.load(std::memory_order_acquire);
          });
          if (queued_count || stopping || stop_token.stop_requested() ||
              device_lost.load(std::memory_order_acquire))
            continue;
        }
      }
      // Only an idle server may group the first two chats around a
      // worker. Bound the group by submission time, not by an add-on
      // delay per arrival. Never reorder a deadline, an older worker,
      // a cached request or a partial fill. No waits behind a decoder.
      std::size_t left = prefilling.size(), right = prefilling.size();
      if (mixed_open && (opening || team) && prefilling.size() >= 2 &&
          !(opening && open_ready(prefilling[1]))) {
        auto oldest = prefilling.front()->request_start;
        auto newest = oldest;
        bool eligible = true;
        for (std::size_t i = 0; i < prefilling.size(); ++i) {
          const auto& r = prefilling[i];
          oldest = std::min(oldest, r->request_start);
          newest = std::max(newest, r->request_start);
          if (open_ready(r)) {
            if (left == prefilling.size())
              left = i;
            else if (right == prefilling.size())
              right = i;
          } else if (!worker_ready(r) || r->stream_passes ||
                     r->runner_request.prompt_tokens() > 47) {
            eligible = false;
            break;
          }
        }
        const auto end = oldest + std::chrono::milliseconds(1);
        if (!eligible || newest > end) {
          right = prefilling.size();
        } else if (right == prefilling.size() &&
                   prefilling.size() < runner_pool->capacity() &&
                   Clock::now() < end) {
          std::unique_lock<std::mutex> lock(queue_mutex);
          queue_condition.wait_until(lock, end, [&] {
            return queued_count || stopping || stop_token.stop_requested() ||
                   device_lost.load(std::memory_order_acquire) ||
                   std::any_of(prefilling.begin(), prefilling.end(),
                               [](const auto& r) {
                                 return r->cancellation_requested.load(
                                     std::memory_order_relaxed);
                               });
          });
          if (queued_count || stopping || stop_token.stop_requested() ||
              device_lost.load(std::memory_order_acquire))
            continue;
        }
      }
      // Select only from resident, unstarted prefills. Keep admission,
      // cancellation, due decoder turns and chunk size unchanged. Never
      // move a request past an older stream, a deadline or a partial fill.
      if (stream_first && prefilling.size() > 1 &&
          !prefilling.front()->publish_token_pieces) {
        auto it = prefilling.begin();
        for (; it != prefilling.end(); ++it) {
          const auto& r = *it;
          if (r->result.prefill_chunks || r->own_deadline ||
              r->stream_passes >= 2)
            break;
          if (!r->publish_token_pieces)
            continue;
          if (r->runner_request.prompt_tokens() <= 128) {
            for (auto older = prefilling.begin(); older != it; ++older)
              ++(*older)->stream_passes;
            std::rotate(prefilling.begin(), it, std::next(it));
            if (Logger::Enabled(LogLevel::kDebug))
              Logger::Debug("scheduler", "event=short_stream_first");
          }
          break;
        }
      }
      if (prefilling.empty() && decoding.empty()) {
        buffered_starts = 1;
        started = false;
        SaveIdleFrontier();
        PrepareNextTurn();
        std::unique_lock<std::mutex> lock(queue_mutex);
        const auto wake = [&] {
          return std::exchange(signal->rung, false) ||
                 stop_token.stop_requested() || stopping ||
                 (queued_count != 0 &&
                  capturing.size() + waiting.size() < runner_pool->capacity());
        };
        if (capturing.empty() && waiting.empty()) {
          // Only the idle wait has a timer. Arrival interrupts it immediately;
          // no clock checks or device polling are added to active work units.
          while (!wake()) {
            loop_working.store(false, std::memory_order_relaxed);
            const bool woken = queue_condition.wait_for(
                lock, scheduler_policy.device_probe_interval, wake);
            progress.fetch_add(1, std::memory_order_relaxed);
            loop_working.store(true, std::memory_order_relaxed);
            if (woken)
              break;
            lock.unlock();
            try {
              if (runner_pool->runner().PollDevice() ==
                  TextModelRunner::DeviceProbeStatus::kLost)
                MarkDeviceLost("idle device probe failed");
            } catch (...) {
              // An inconclusive probe must not kill a usable model.
            }
            lock.lock();
            if (device_lost.load(std::memory_order_acquire))
              break;
          }
        } else
          queue_condition.wait_for(lock, scheduler_policy.parked_poll_interval,
                                   wake);
        continue;
      }

      progress.fetch_add(1, std::memory_order_relaxed);
      const bool due_decoder = HasDueDecoder(decoding);
      const std::size_t resident_count = prefilling.size() + decoding.size();
      const bool preparing_multi_token_batch =
          multi_token_decode && resident_count > 1 && !prefilling.empty() &&
          runner_pool->SelectDecodePlan(resident_count).kind ==
              TextExecutionPlanKind::kBatched;
      if (preparing_multi_token_batch) {
        for (const auto& pending : prefilling) {
          pending->runner_request.PrepareBatchExecution();
        }
        for (const auto& ready : decoding) {
          ready->runner_request.PrepareBatchExecution();
        }
      }
      if (right < prefilling.size() && preparing_multi_token_batch) {
        // Stable within both classes. Undo both moves on clean fallback.
        auto begin = prefilling.begin();
        std::rotate(begin, begin + left, begin + left + 1);
        std::rotate(begin + 1, begin + right, begin + right + 1);
        if (TrySharedPrefill(prefilling, decoding, true)) {
          for (auto& r : prefilling)
            if (worker_ready(r))
              ++r->stream_passes;
          std::fprintf(stderr, "SUPERROC_MIXED_OPEN cold group\n");
          MarkAllDecodersDue(decoding);
          continue;
        }
        std::rotate(begin + 1, begin + 2, begin + right + 1);
        std::rotate(begin, begin + 1, begin + left + 1);
      }
      if (team && prefilling.size() >= 2 && preparing_multi_token_batch &&
          worker_ready(prefilling[1]) &&
          TrySharedPrefill(prefilling, decoding, false)) {
        std::fprintf(stderr, "SUPERROC_WORKER_OPEN idle pair\n");
        MarkAllDecodersDue(decoding);
        continue;
      }
      if (opening && prefilling.size() >= 2 && preparing_multi_token_batch &&
          open_ready(prefilling[1]) &&
          TrySharedPrefill(prefilling, decoding, true)) {
        if (decoding.size() == 2) {
          std::fprintf(stderr, "SUPERROC_OPEN_PAIR two cold streams\n");
          MarkAllDecodersDue(decoding);
        }
        continue;
      }
      // Give simultaneous new requests one bounded chunk to form their first
      // batch. Once decoding starts, every due decoder runs before more
      // prefill.
      const bool assemble_initial_batch =
          preparing_multi_token_batch &&
          consecutive_active_prefill_chunks == 0 &&
          prefilling.front()->runner_request.prompt_tokens() -
                  prefilling.front()->runner_request.prefill_position() <=
              prefill_policy.decode_active_tokens &&
          std::all_of(
              decoding.begin(), decoding.end(), [&](const auto& request) {
                if (request->result.tokens.empty())
                  return true;
                // Only the first peer, and only a short prompt. Never
                // defer an already advanced or stalled decoder.
                return pair_previews && decoding.size() == 1 &&
                       incremental_prefill_supported &&
                       !deterministic_prefill_cuts &&
                       request->preview_token.has_value() &&
                       request->result.tokens.size() == 1 &&
                       request->previous_token &&
                       Clock::now() - *request->previous_token <
                           std::chrono::milliseconds(80) &&
                       prefilling.front()->runner_request.prompt_tokens() <=
                           128;
              });
      // Limit any changes to a resident burst of short greedy streams.
      // Mixed traffic, deadlines, pending snapshots and partial prefills
      // retain the ordinary one-chunk scheduler.
      const bool short_burst =
          (ramp || double_short) && admission_cap &&
          preparing_multi_token_batch && incremental_prefill_supported &&
          !deterministic_prefill_cuts && resident_count >= 6 &&
          capturing.empty() && waiting.empty() &&
          std::all_of(prefilling.begin(), prefilling.end(),
                      [&](const auto& r) {
                        return !r->result.prefill_chunks && cold_stream(r);
                      }) &&
          std::all_of(decoding.begin(), decoding.end(), cold_stream);
      // Both opening streams just published their first target token.
      // Let one more resident pair join their first decode. Keep every
      // preview due for the normal check and never extend a partial turn.
      // The next decode must run after the second group.
      if ((fold_pair || blend) && short_burst && !mix && !stream_first &&
          due_decoder && decoding.size() == 2 && prefilling.size() == 6 &&
          consecutive_active_prefill_chunks == 1) {
        const auto eligible = [&](const auto& r) {
          return shareable(r) && !r->plain_worker && r->token_limit > 1 &&
                 !r->cancellation_requested.load(std::memory_order_relaxed);
        };
        const auto fresh = [&](const auto& r) {
          return eligible(r) && r->decode_due && r->shared_admission &&
                 r->preview_token && r->result.tokens.size() == 1 &&
                 !r->advance_pending && !EndedEarly(r) &&
                 !r->runner_request.SnapshotPending() && r->previous_token &&
                 Clock::now() - *r->previous_token <
                     std::chrono::milliseconds(12);
        };
        bool idle_queue;
        {
          const std::lock_guard<std::mutex> lock(queue_mutex);
          idle_queue = !queued_count && !stopping;
        }
        // A five-way opening needs two valid triples already resident.
        // If either group is too wide, keep the normal first decode turn.
        const auto fits = [&](std::size_t i) {
          const auto n = prefilling[i]->runner_request.prompt_tokens() +
                         prefilling[i + 1]->runner_request.prompt_tokens() +
                         prefilling[i + 2]->runner_request.prompt_tokens();
          return n < 128 && n <= prefill_policy.decode_active_tokens;
        };
        const std::size_t width = blend ? 3 : 2;
        if (idle_queue &&
            std::all_of(decoding.begin(), decoding.end(), fresh) &&
            std::all_of(prefilling.begin(), prefilling.end(), eligible) &&
            (!blend || (fits(0) && fits(3))) &&
            TrySharedPrefill(prefilling, decoding, true, width)) {
          MarkAllDecodersDue(decoding);
          if (decoding.size() == 2 + width)
            std::fprintf(stderr, "%s",
                         blend
                             ? "SUPERROC_BLEND129 five opening previews\n"
                             : "SUPERROC_PAIR_FOLD129 four opening previews\n");
          continue;
        }
      }
      // Optional second short prefill after a real decode turn. Only allow
      // one extra chunk. Every decoder must have produced output recently.
      const bool extra_short =
          double_short && short_burst && due_decoder && decoding.size() >= 3 &&
          consecutive_active_prefill_chunks == 1 &&
          std::all_of(decoding.begin(), decoding.end(), [&](const auto& r) {
            return r->previous_token && !r->advance_pending &&
                   Clock::now() - *r->previous_token <
                       std::chrono::milliseconds(74);
          });
      if (!prefilling.empty() && !decoding.empty() &&
          (!due_decoder || assemble_initial_batch || extra_short)) {
        if (extra_short) {
          static const bool trace = [] {
            std::fprintf(stderr, "SUPERROC_STREAM_DOUBLE short pair\n");
            return true;
          }();
          (void)trace;
        }
        // The first prompt always runs normally. Only join short, cold,
        // independent streams, in FIFO order, at a normal prefill turn.
        // Only adjacent workers. Do not skip a stream or wait for a
        // partner. The pool validates both context types and both leases.
        if (worker_pair && !mix && !stream_first && !extra_short &&
            preparing_multi_token_batch && incremental_prefill_supported &&
            !deterministic_prefill_cuts && prefilling.size() >= 2 &&
            capturing.empty() && waiting.empty() &&
            worker_ready(prefilling[0]) && worker_ready(prefilling[1]) &&
            std::all_of(decoding.begin(), decoding.end(), cold_short) &&
            TrySharedPrefill(prefilling, decoding, false)) {
          MarkAllDecodersDue(decoding);
          continue;
        }
        // Two adjacent cold chats can share one normal turn even when
        // other short jobs are workers. Retain class and FIFO boundaries.
        const auto is_worker = [](const auto& r) { return r->plain_worker; };
        if (team_start && !mix && !stream_first && !extra_short &&
            preparing_multi_token_batch && prefilling.size() >= 2 &&
            capturing.empty() && waiting.empty() && open_ready(prefilling[0]) &&
            open_ready(prefilling[1]) &&
            std::all_of(decoding.begin(), decoding.end(), cold_short) &&
            std::all_of(prefilling.begin(), prefilling.end(), cold_short) &&
            (std::any_of(decoding.begin(), decoding.end(), is_worker) ||
             std::any_of(prefilling.begin(), prefilling.end(), is_worker)) &&
            TrySharedPrefill(prefilling, decoding, true)) {
          MarkAllDecodersDue(decoding);
          continue;
        }
        const bool can_share =
            shared_pair && !mix && !stream_first && !extra_short &&
            preparing_multi_token_batch && incremental_prefill_supported &&
            !deterministic_prefill_cuts && prefilling.size() >= 2 &&
            capturing.empty() && waiting.empty() &&
            std::all_of(decoding.begin(), decoding.end(), shareable) &&
            std::all_of(prefilling.begin(), prefilling.end(),
                        [&](const auto& r) {
                          return !r->result.prefill_chunks && shareable(r);
                        });
        // With eight already resident, the ordinary second prefill can
        // publish its own prompt logits early. The remaining six still
        // form three FIFO pairs, with no wait for another arrival.
        const bool solo = can_share && second_solo && short_burst &&
                          pair_previews && assemble_initial_batch &&
                          resident_count == 8 && decoding.size() == 1;
        // For a complete resident burst keep the opening pair. Admit two
        // groups of three after their respective due decode turns. Only
        // start if both groups fit the short arithmetic and active budget.
        if (tri && short_burst && can_share && !solo && !due_decoder &&
            resident_count == 8 &&
            (decoding.size() == 2 || decoding.size() == 5)) {
          const auto ready = [](const auto& r) {
            return !r->plain_worker && !r->advance_pending &&
                   r->token_limit > 1 &&
                   !r->cancellation_requested.load(std::memory_order_relaxed);
          };
          bool fits = std::all_of(decoding.begin(), decoding.end(), ready) &&
                      std::all_of(prefilling.begin(), prefilling.end(), ready);
          for (std::size_t i = 0; fits && i < prefilling.size(); i += 3) {
            const auto rows =
                prefilling[i]->runner_request.prompt_tokens() +
                prefilling[i + 1]->runner_request.prompt_tokens() +
                prefilling[i + 2]->runner_request.prompt_tokens();
            fits = rows < 128 && rows <= prefill_policy.decode_active_tokens;
          }
          if (fits) {
            const std::lock_guard<std::mutex> lock(queue_mutex);
            fits = !queued_count && !stopping;
          }
          if (fits && TrySharedPrefill(prefilling, decoding, true, 3)) {
            MarkAllDecodersDue(decoding);
            continue;
          }
        }
        if (can_share && !solo &&
            TrySharedPrefill(prefilling, decoding, refresh)) {
          MarkAllDecodersDue(decoding);
          continue;
        }
        auto request = pop_prefill();
        StepPrefill(request, true);
        if (!IsTerminal(request)) {
          if (request->runner_request.SnapshotPending()) {
            capturing.push_back(std::move(request));
          } else if (request->runner_request.prefill_complete()) {
            if (solo) {
              // Arm both target previews before the two-user decode turn.
              decoding.front()->shared_admission = refresh;
              request->shared_admission = refresh;
              std::fprintf(stderr,
                           "SUPERROC_SECOND_SOLO resident=8 refresh=%d\n",
                           static_cast<int>(refresh));
            }
            decoding.push_back(std::move(request));
          } else {
            prefilling.push_back(std::move(request));
          }
        }
        MarkAllDecodersDue(decoding);
        continue;
      }

      if (!decoding.empty()) {
        const std::size_t candidate_count =
            due_decoder
                ? static_cast<std::size_t>(std::count_if(
                      decoding.begin(), decoding.end(),
                      [](const auto& request) { return request->decode_due; }))
                : decoding.size();
        const auto plan = runner_pool->SelectDecodePlan(candidate_count);
        const std::size_t batch_size =
            plan.kind == TextExecutionPlanKind::kBatched
                ? std::min(candidate_count, plan.physical_width)
                : 1;
        std::vector<std::shared_ptr<ScheduledRequest>> batch;
        std::vector<std::size_t> decoded_before;
        batch.reserve(batch_size);
        decoded_before.reserve(batch_size);
        for (std::size_t index = 0; index < batch_size; ++index) {
          auto request = PopDecoder(decoding, due_decoder);
          request->decode_due = false;
          decoded_before.push_back(DecodedTokens(*request));
          batch.push_back(std::move(request));
        }
        // For a burst of short greedy streams, shorten only the current
        // decode turn while another stream needs its first prefill. Keep the
        // request budget and all due-decoder guarantees unchanged.
        const bool admitting =
            admission_cap && batch.size() >= 2 && !prefilling.empty() &&
            prefilling.front()->publish_token_pieces &&
            !prefilling.front()->result.prefill_chunks &&
            prefilling.front()->runner_request.prompt_tokens() <= 128 &&
            std::all_of(batch.begin(), batch.end(), [](const auto& r) {
              return r->publish_token_pieces && !r->own_deadline &&
                     r->sampling.temperature == 0.F &&
                     !r->sampling.shapes_rows() &&
                     !r->sampling.uses_random_sampling();
            });
        // For eight resident chats, the opening two previews can also
        // take a single target row. StepDecodeBatch checks both previews
        // and refreshes from verified logits before the next prefill.
        // Never hold a decoder or wait for the rest of a burst.
        const bool shorten_pair =
            pair_ramp && short_burst && admitting && due_decoder &&
            batch.size() == 2 && prefilling.size() == 6 &&
            resident_count == 8 &&
            std::all_of(prefilling.begin(), prefilling.end(), shareable) &&
            std::all_of(batch.begin(), batch.end(), [&](const auto& r) {
              return r->shared_admission && r->preview_token &&
                     r->result.tokens.size() == 1 && shareable(r);
            });
        if (shorten_pair) {
          static const bool trace = [] {
            std::fprintf(stderr, "SUPERROC_PAIR_RAMP opening turn\n");
            return true;
          }();
          (void)trace;
        }
        const bool shorter =
            ramp && short_burst && admitting && batch.size() >= 4;
        if (shorter) {
          static const bool trace = [] {
            std::fprintf(stderr, "SUPERROC_STREAM_RAMP short turn\n");
            return true;
          }();
          (void)trace;
        }
        // A worker arriving behind multiple streams can pay for a wide
        // speculative verification before every short prefill. Bound only
        // this turn and retain one draft per row. No queue reordering or
        // deferred decoder. Worker-only batches keep their normal policy.
        const bool serving_worker =
            mixed_fair && !prefilling.empty() && capturing.empty() &&
            waiting.empty() && !prefilling.front()->publish_token_pieces &&
            !prefilling.front()->result.prefill_chunks &&
            cold_short(prefilling.front()) &&
            std::all_of(batch.begin(), batch.end(), cold_short) &&
            std::count_if(batch.begin(), batch.end(), [](const auto& r) {
              return r->publish_token_pieces;
            }) >= 2;
        if (serving_worker) {
          static const bool trace = [] {
            std::fprintf(stderr, "SUPERROC_MIXED_FAIR bounded turn\n");
            return true;
          }();
          (void)trace;
        }
        // A rejected proposal while workers wait must not strand a
        // previewed chat until the next worker pair has finished. Restrict
        // this to the explicit Qwen hint and the greedy text-only path.
        if (serving_worker && worker_pair && refresh &&
            prefilling.front()->plain_worker) {
          for (auto& r : batch)
            if (cold_stream(r) && !r->had_prompt_context && !r->cache_prompt &&
                !r->runner_request.cache_hit() && r->preview_token)
              r->shared_admission = true;
        }

        // Three pairs after two solo prompts leave a pair at the end.
        // Process one verified row on the first full turn to avoid a
        // 90 ms prompt pass plus a 60 ms verify without visible output.
        const bool finish_short =
            second_solo && ramp && refresh && shared_pair && due_decoder &&
            batch.size() == 8 && prefilling.empty() && capturing.empty() &&
            waiting.empty() &&
            std::all_of(batch.begin(), batch.end(),
                        [&](const auto& r) {
                          return r->shared_admission && cold_stream(r);
                        }) &&
            std::any_of(batch.begin(), batch.end(), [](const auto& r) {
              return r->preview_token && r->result.tokens.size() == 1;
            });
        const auto budget = (finish_short || shorten_pair) ? 1U
                            : serving_worker               ? 2U
                            : admitting ? (shorter ? 1U : admission_cap)
                                        : 0U;
        StepDecodeBatch(batch, budget);
        if (finish_short) {
          // Clear the one-turn hint even if a row stopped or was cancelled.
          for (auto& r : batch)
            r->shared_admission = false;
          std::fprintf(stderr, "SUPERROC_SECOND_SOLO full turn\n");
        }
        for (std::size_t index = 0; index < batch.size(); ++index) {
          auto& request = batch[index];
          if (!IsTerminal(request)) {
            if (request->runner_request.SnapshotPending()) {
              capturing.push_back(std::move(request));
            } else {
              // A decoder skipped because its prompt capture was pending
              // has not had its step. If the capture finished during the
              // step, it is still due before another peer chunk.
              if (DecodedTokens(*request) == decoded_before[index])
                request->decode_due = true;
              decoding.push_back(std::move(request));
            }
          }
        }
        continue;
      }

      auto request = pop_prefill();
      if (runner_pool->capacity() == 1 && decoding.empty() &&
          capturing.empty() && prefilling.empty() && aside.empty() && request &&
          request->runner_request && !IsTerminal(request)) {
        if (request->runner_request.prefill_position() >
            request->aside_position)
          request->aside_position = 0;
        // The end of a pass is a cut of the prompt's own plan, so the reply
        // stays the same also where it depends on the shape of the passes.
        if (request->aside_position == 0 && WantsAside(request))
          request->aside_position = request->runner_request.prefill_position();
        if (request->aside_position != 0 && request->runner_request &&
            request->runner_request.prefill_position() ==
                request->aside_position) {
          if (request->runner_request.SnapshotPending()) {
            capturing.push_back(std::move(request));
            continue;
          }
          const auto short_id =
              ShortQueuedId(scheduler_policy.aside_max_short_tokens);
          if (short_id == 0) {
            request->aside_position = 0;
          } else if (auto step_aside = request->runner_request.TakeAside(
                         request->aside_position)) {
            request->prompt = std::move(step_aside->prompt);
            request->prompt_context = std::move(step_aside->context);
            if (request->session != kNoSession) {
              const std::lock_guard<std::mutex> sessions_lock(sessions->mutex);
              sessions->requests[std::exchange(request->session, kNoSession)]
                  .reset();
            }
            if (std::exchange(request->counted_processing, false)) {
              detail::RequestsProcessing().fetch_sub(1,
                                                     std::memory_order_relaxed);
            }
            ++request->asides;
            request->resumed_at = request->aside_position;
            aside_paused_at = Clock::now();
            aside_short_served = false;
            try {
              std::ostringstream line;
              line << "event=prompt_aside id=" << request->id
                   << " position=" << request->aside_position
                   << " of=" << request->result.prompt_tokens
                   << " for=" << short_id;
              Logger::Info("cache", line.str());
            } catch (...) {
            }
            request->aside_position = 0;
            request->phase.store(TextRequestPhase::kQueued,
                                 std::memory_order_release);
            aside.push_back(std::move(request));
            continue;
          } else {
            // Nothing could be saved here. Once, ask for a place ahead.
            request->aside_position =
                std::exchange(request->aside_planned, true)
                    ? 0
                    : request->runner_request.ShareCheckpoint(
                          request->runner_request.prefill_position() +
                          scheduler_policy.aside_ahead_tokens);
            if (request->aside_position == 0)
              request->asides = kMostAsides;
          }
        }
      }
      // A peer whose prompt is read, or nearly, waits for its next token. One
      // that waits for a copy in the middle of a long prompt does not: like any
      // other long prompt it takes turns of the model's efficient size.
      const auto nearly_read = [&](const auto& peer) {
        return peer->runner_request.prompt_tokens() -
                   peer->runner_request.prefill_position() <=
               prefill_policy.decode_active_tokens;
      };
      StepPrefill(request, false,
                  std::ranges::any_of(prefilling, nearly_read) ||
                      std::ranges::any_of(capturing, nearly_read));
      if (!IsTerminal(request)) {
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
        } else if (request->runner_request.prefill_complete()) {
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          prefilling.push_back(std::move(request));
        }
      }
    }
    for (auto& request : capturing)
      decoding.push_back(std::move(request));
    CancelRemaining(prefilling, decoding, waiting, aside);
  }

  std::shared_ptr<TextRunnerPool> runner_pool;
  TextPrefillPolicy prefill_policy;
  TextSchedulerPolicy scheduler_policy;
  detail::PublicationWaitEstimate publication_prefill;
  /// The state the last reply left live: its tokens until they are copied or
  /// the next request comes, their number, and whether the last request went on
  /// from the state it found. Worker thread only.
  std::vector<TextRunnerToken> idle_frontier;
  std::size_t frontier_tokens{0};
  bool frontier_continues{false};
  /// A reply was finished since the last idle moment.
  bool turn_ended{false};
  std::shared_ptr<OutputBudget> output_budget;
  std::shared_ptr<SessionTable> sessions;
  bool incremental_prefill_supported{false};
  bool deterministic_prefill_cuts{false};
  std::size_t shared_prefill_step{0};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  /// The loaded drafter is watched until its first accepted token.
  bool watch_drafter{false};
  DrafterWatch drafter_watch;
  bool batched_multi_token_decode{false};
  std::size_t batched_multi_token_decode_max_width{0};
  const std::shared_ptr<SchedulerSignal> signal =
      std::make_shared<SchedulerSignal>();
  std::mutex& queue_mutex{signal->mutex};
  std::condition_variable& queue_condition{signal->condition};
  std::deque<PendingClient> queued_clients;
  std::size_t queued_count{0};
  // Long-prompt pause: one short request per pause, then the paused request
  // resumes. Scheduler thread only; at most one request ever waits in `aside`.
  // Read once at construction, as SUPERROC_EARLY_FIRST_TOKEN is.
  static constexpr std::uint8_t kMostAsides = 4;
  bool step_aside_enabled{true};
  bool aside_short_served{false};
  Clock::time_point aside_paused_at{};
  bool stopping{false};
  std::atomic<bool> device_lost{false};
  const std::exception_ptr device_lost_failure =
      std::make_exception_ptr(TextGenerationError(
          TextGenerationErrorCode::kDeviceLost, kDeviceLostMessage));
  std::vector<std::shared_ptr<ScheduledRequest>> device_lost_requests;
  std::size_t consecutive_active_prefill_chunks{0};
  std::uint64_t last_prefill_request_id{0};
  std::atomic<std::uint64_t> next_request_id{1};
  // Written by the scheduler thread and read by the stall monitor. `progress`
  // advances when a request is admitted, a work unit starts, a pending
  // capture completes or an idle wait returns; `loop_working` is false only
  // inside that idle wait. A loop that only polls a capture which never
  // completes makes no progress.
  std::atomic<std::uint64_t> progress{0};
  std::atomic<bool> loop_working{false};
  std::jthread worker;
  std::jthread stall_monitor;
};

TextGenerationScheduler::Request::Request() = default;

TextGenerationScheduler::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TextGenerationScheduler::Request::~Request() {
  Cancel();
}

TextGenerationScheduler::Request::Request(Request&&) noexcept = default;

TextGenerationScheduler::Request& TextGenerationScheduler::Request::operator=(
    Request&& other) noexcept {
  if (this != &other) {
    Cancel();
    impl_ = std::move(other.impl_);
  }
  return *this;
}

TextGenerationScheduler::Request::operator bool() const noexcept {
  return impl_ != nullptr && impl_->request != nullptr;
}

std::uint64_t TextGenerationScheduler::Request::id() const noexcept {
  return *this ? impl_->request->id : 0;
}

TextRequestPhase TextGenerationScheduler::Request::phase() const noexcept {
  return *this ? impl_->request->phase.load(std::memory_order_acquire)
               : TextRequestPhase::kTerminal;
}

TextGenerationScheduler::Result TextGenerationScheduler::Request::Wait(
    const TokenCallback& on_token, const ProgressCallback& on_progress,
    const StartCallback& on_start) {
  if (!*this) {
    throw std::logic_error("text scheduler request is empty");
  }
  if (impl_->waited) {
    throw std::logic_error("text scheduler request was already consumed");
  }
  impl_->waited = true;

  bool deliver_pieces = true;
  // Only streams with a start consumer use the queue deadline.
  bool started = !on_start || !impl_->request->publish_token_pieces;
  bool consumer_cancelled = false;
  std::exception_ptr callback_failure;
  Result result;
  std::exception_ptr scheduler_failure;
  // Pieces went to the consumer since the drained callback last ran.
  bool undrained = false;

  while (true) {
    std::string piece;
    std::optional<TextGenerationBackend::TokenMeta> token_meta;
    std::optional<TextGenerationBackend::PromptProgress> progress;
    bool start = false;
    bool has_piece = false;
    bool terminal = false;
    bool idle = false;
    {
      std::unique_lock<std::mutex> lock(impl_->request->output_mutex);
      // The tokens of an open step wait for each other. A request that ended
      // delivers what is left either way.
      const auto pieces = [&] {
        return impl_->request->output_pieces.size() >
               (impl_->request->terminal ? 0 : impl_->request->step_pieces);
      };
      const auto ready = [&] {
        return impl_->request->terminal ||
               (!started && impl_->request->admitted) ||
               impl_->request->pending_progress.has_value() || pieces();
      };
      if (undrained && !ready()) {
        // Never sleep on output that the transport still gathers.
        idle = true;
      } else if (started) {
        impl_->request->output_condition.wait(lock, ready);
      } else {
        // A request still queued at the deadline also starts, so transport
        // keepalives can run while it waits.
        const bool woke = impl_->request->output_condition.wait_until(
            lock, impl_->request->stream_start_deadline, ready);
        // Admission precedes this request's progress and output, even when
        // it also failed before the consumer woke.
        start = !woke || impl_->request->admitted;
      }
      if (idle || start) {
        // Handled below, before any progress or output.
      } else if (impl_->request->pending_progress.has_value()) {
        progress = std::exchange(impl_->request->pending_progress, {});
      } else if (pieces()) {
        has_piece = true;
        auto queued = std::move(impl_->request->output_pieces.front());
        impl_->request->output_pieces.pop_front();
        const std::size_t piece_bytes = QueuedPieceCost(queued.text);
        piece = std::move(queued.text);
        token_meta = std::move(queued.meta);
        impl_->request->buffered_output_bytes -= piece_bytes;
        impl_->request->output_budget->Release(piece_bytes);
      } else if (impl_->request->terminal) {
        result = impl_->request->result;
        scheduler_failure = impl_->request->failure;
        terminal = true;
      }
    }

    const auto deliver = [&](const auto& callback, const auto& value) {
      try {
        if (!callback(value)) {
          consumer_cancelled = true;
          deliver_pieces = false;
          Cancel();
        }
      } catch (...) {
        callback_failure = std::current_exception();
        deliver_pieces = false;
        Cancel();
      }
    };
    if (start) {
      started = true;
      if (deliver_pieces)
        deliver([&](bool) { return on_start(); }, true);
      continue;
    }
    if (progress.has_value() && deliver_pieces && on_progress) {
      deliver(on_progress, *progress);
    }
    // The token's logprobs precede its piece so a streaming transport can
    // attach them to the chunk the piece becomes.
    if (has_piece && deliver_pieces && token_meta.has_value() &&
        impl_->request->token_meta_callback) {
      deliver(impl_->request->token_meta_callback, *token_meta);
    }
    if (has_piece && deliver_pieces && on_token) {
      deliver(on_token, piece);
      undrained = impl_->request->drained_callback != nullptr;
    }
    if ((idle || terminal) && undrained) {
      undrained = false;
      if (deliver_pieces) {
        deliver([&](bool) { return impl_->request->drained_callback(); }, true);
      }
    }
    if (terminal) {
      break;
    }
  }

  if (consumer_cancelled) {
    result.cancelled = true;
    result.finish_reason = TextGenerationBackend::FinishReason::kCancelled;
  }
  if (impl_->trace.has_value()) {
    WriteGenerationTrace(
        *std::exchange(impl_->trace, std::nullopt), result,
        impl_->request->confirmed_end,
        callback_failure != nullptr ? callback_failure : scheduler_failure);
  }
  if (callback_failure != nullptr) {
    std::rethrow_exception(callback_failure);
  }
  if (scheduler_failure != nullptr) {
    std::rethrow_exception(scheduler_failure);
  }
  return result;
}

void TextGenerationScheduler::Request::Cancel() noexcept {
  if (*this && !IsTerminal(impl_->request)) {
    impl_->request->cancellation_requested.store(true,
                                                 std::memory_order_release);
    impl_->request->signal->Ring();
  }
}

void TextGenerationScheduler::Request::SetTokenMetaCallback(
    TextGenerationBackend::TokenMetaCallback callback) {
  if (*this) {
    impl_->request->token_meta_callback = std::move(callback);
  }
}

void TextGenerationScheduler::Request::SetDrainedCallback(
    TextGenerationBackend::DrainedCallback callback) {
  if (*this) {
    impl_->request->drained_callback = std::move(callback);
  }
}

TextGenerationScheduler::TextGenerationScheduler(
    std::shared_ptr<TextRunnerPool> runner_pool,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy)
    : impl_(std::make_unique<Impl>(std::move(runner_pool), prefill_policy,
                                   scheduler_policy)) {}

TextGenerationScheduler::~TextGenerationScheduler() = default;

const TextModelRunner& TextGenerationScheduler::runner() const noexcept {
  return impl_->runner_pool->runner();
}

std::size_t TextGenerationScheduler::capacity() const noexcept {
  return impl_->runner_pool->capacity();
}

bool TextGenerationScheduler::device_lost() const noexcept {
  return impl_->device_lost.load(std::memory_order_acquire);
}

std::vector<TextGenerationScheduler::SessionState>
TextGenerationScheduler::SessionStates() const {
  return impl_->SessionSnapshot();
}

std::size_t TextGenerationScheduler::buffered_output_bytes() const noexcept {
  return impl_->output_budget->buffered_bytes.load(std::memory_order_relaxed);
}

std::size_t TextGenerationScheduler::max_buffered_output_bytes()
    const noexcept {
  return impl_->output_budget->max_buffered_bytes.load(
      std::memory_order_relaxed);
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces) {
  return Submit(std::move(prompt), max_tokens, sampling, is_cancelled,
                publish_token_pieces, RequestMetadata{});
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces,
    RequestMetadata metadata) {
  if (prompt.empty()) {
    throw std::invalid_argument("text scheduler prompt must not be empty");
  }
  const auto context = impl_->runner_pool->runner().Descriptor().max_context;
  if (prompt.size() >= context) {
    // One place has to be left for the reply.
    throw std::length_error(PromptTooLong(prompt.size(), context - 1));
  }
  const std::size_t available = context - prompt.size();
  sampling.Validate();
  ValidateStopSequences(metadata.stop_sequences);
  // Ling-3's pieces are the exact decoded text (LingTokenizer::Decode is the
  // per-token TokenText concatenation), so Ling3TextRunner advertises
  // incremental_text_is_exact. The guard stays for the runner family whose
  // pieces are not Decode()-exact (llama SPM): admitting stop there would
  // stream trimmed pieces and then rebuild result.text with an untrimmed
  // Decode(), so fail closed instead.
  if (!metadata.stop_sequences.empty() && !impl_->incremental_text_is_exact)
    throw std::invalid_argument(
        "stop sequences require exact incremental token decoding");

  auto request = std::make_shared<ScheduledRequest>();
  request->stop_filter = StopSequenceFilter(std::move(metadata.stop_sequences),
                                            std::move(metadata.reply_spans));
  // The reader needs the text as it is returned (see the stop sequences).
  if (impl_->incremental_text_is_exact)
    request->reply_end = std::move(metadata.reply_end);
  // Only a step of several tokens leaves the state at the published ones.
  if (impl_->incremental_text_is_exact && impl_->multi_token_decode &&
      !request->sampling.logprobs)
    request->text_calls = std::move(metadata.text_calls);
  request->text_calls_watched = request->text_calls.has_value();
  request->id = impl_->next_request_id.fetch_add(1, std::memory_order_relaxed);
  request->client_id =
      metadata.client_id.empty() ? "anonymous" : std::move(metadata.client_id);
  request->result.prompt_tokens = prompt.size();
  request->result.token_metrics_recorded = true;
  request->result.client_id = request->client_id;
  request->result.configured_active_prefill_tokens =
      impl_->prefill_policy.decode_active_tokens;
  request->result.requested_logical_concurrency =
      impl_->runner_pool->capacity();
  request->result.execution_plan =
      impl_->runner_pool->capacity() == 1 ? "serial-c1" : "serial-fallback";
  request->prompt = std::move(prompt);
  if (metadata.prompt_context)
    request->reply_rows = metadata.prompt_context->reply_rows;
  if (request->reply_rows) {
    request->reply_rows->cancelled = [weak = std::weak_ptr(request)] {
      auto r = weak.lock();
      return !r || CancellationRequested(r) || DeadlineExceeded(r);
    };
  }
  request->had_prompt_context = static_cast<bool>(metadata.prompt_context);
  request->plain_worker =
      metadata.prompt_context && metadata.prompt_context->PlainWorker();
  request->prompt_context = std::move(metadata.prompt_context);
  request->cache_prompt = metadata.cache_prompt;
  request->cache_prefix_tokens = metadata.cache_prefix_tokens;
  request->stop_at_eos = metadata.stop_at_eos;
  request->warmup = metadata.warmup;
  request->token_times = metadata.token_times;
  request->token_limit =
      max_tokens > 0 ? std::min(max_tokens, available) : available;
  request->sampling = sampling;
  request->quotes = sampling::ThoughtQuotes(sampling.thought_tags);
  request->external_cancellation = is_cancelled;
  request->publish_token_pieces = publish_token_pieces;
  request->publish_prompt_progress =
      publish_token_pieces && metadata.return_progress;
  request->request_start = metadata.request_start;
  request->stream_start_deadline =
      request->request_start + impl_->scheduler_policy.stream_start_delay;
  request->deadline = metadata.deadline;
  request->own_deadline = metadata.deadline.has_value();
  if (!request->deadline.has_value() &&
      impl_->scheduler_policy.request_timeout.count() > 0) {
    request->deadline =
        request->request_start + impl_->scheduler_policy.request_timeout;
  }
  request->max_output_bytes =
      impl_->scheduler_policy.max_output_bytes_per_request;
  request->max_buffered_output_bytes =
      impl_->scheduler_policy.max_buffered_output_bytes_per_request;
  request->output_budget = impl_->output_budget;
  request->sessions = impl_->sessions;
  request->signal = impl_->signal;

  // Decoded before the enqueue below hands the prompt to the scheduler thread.
  request->trace_request_id = Trace::CurrentRequest();
  std::optional<GenerationTrace> trace;
  if (Trace::Enabled()) {
    trace = StartGenerationTrace(*request, impl_->runner_pool->runner());
  }

  // A refusal is reported and thrown after the lock below is released.
  // Admission-line inputs are snapshotted under the queue mutex and the
  // messages are assembled after the unlock: the timestamp and stderr write
  // behind Logger::Debug must not serialize every other Submit() behind this
  // one. The counters are the only mutable state read; `client_id`, the
  // limits and the submit depths written below are never rewritten by the
  // worker thread, and the refused request was never enqueued, so nothing
  // else can observe them in between.
  bool refused = false;
  TextGenerationErrorCode refusal_code = TextGenerationErrorCode::kQueueFull;
  std::string refusal_message;
  std::string_view refusal_reason;  // empty when the request was admitted
  std::size_t decision_queued = 0;
  std::size_t decision_client_queued = 0;
  // Snapshot for the admission log: once the block below unlocks, the
  // scheduler thread owns the request and moves `prompt` out of it, so any
  // later read of the vector would race even though the shared_ptr survives.
  std::size_t admitted_prompt_tokens = 0;
  {
    const std::lock_guard<std::mutex> lock(impl_->queue_mutex);
    if (impl_->stopping) {
      throw TextGenerationError(TextGenerationErrorCode::kSchedulerStopping,
                                "text generation scheduler is stopping");
    }
    if (impl_->device_lost.load(std::memory_order_acquire)) {
      throw TextGenerationError(TextGenerationErrorCode::kDeviceLost,
                                kDeviceLostMessage);
    }
    if (impl_->queued_count >= impl_->scheduler_policy.max_pending_requests) {
      refused = true;
      refusal_code = TextGenerationErrorCode::kQueueFull;
      refusal_message = "text generation pending queue is full";
      refusal_reason = "queue_full";
      decision_queued = impl_->queued_count;
    } else {
      auto client = std::find_if(
          impl_->queued_clients.begin(), impl_->queued_clients.end(),
          [&](const PendingClient& pending) {
            return pending.client_id == request->client_id;
          });
      if (client != impl_->queued_clients.end() &&
          client->requests.size() >=
              impl_->scheduler_policy.max_pending_requests_per_client) {
        refused = true;
        refusal_code = TextGenerationErrorCode::kClientQueueFull;
        refusal_message = "text generation client pending queue is full";
        refusal_reason = "client_quota";
        decision_queued = impl_->queued_count;
        decision_client_queued = client->requests.size();
      } else {
        if (client == impl_->queued_clients.end()) {
          impl_->queued_clients.push_back({
              .client_id = request->client_id,
              .requests = {},
          });
          client = std::prev(impl_->queued_clients.end());
        }
        decision_queued = impl_->queued_count + 1;
        decision_client_queued = client->requests.size() + 1;
        request->result.queue_depth_at_submit = decision_queued;
        request->result.client_queue_depth_at_submit = decision_client_queued;
        admitted_prompt_tokens = request->prompt.size();
        client->requests.push_back(request);
        impl_->SetQueuedCountLocked(impl_->queued_count + 1);
      }
    }
  }
  if (refused) {
    if (Logger::Enabled(LogLevel::kDebug)) {
      const bool quota = refusal_reason == "client_quota";
      std::string detail =
          "event=admission_refused reason=" + std::string(refusal_reason) +
          " queued=" + std::to_string(decision_queued);
      if (quota) {
        detail += " client_queued=" + std::to_string(decision_client_queued);
      }
      detail +=
          " limit=" +
          std::to_string(
              quota ? impl_->scheduler_policy.max_pending_requests_per_client
                    : impl_->scheduler_policy.max_pending_requests) +
          " client_id=" + request->client_id;
      Logger::Debug("scheduler", detail);
    }
    throw TextGenerationError(refusal_code, refusal_message);
  }
  impl_->queue_condition.notify_one();
  // Emitted after the notification, not between the enqueue and it: these
  // lines allocate, and a failure there would throw out of Submit for a
  // request the scheduler is already running. The counters are the locals
  // snapshotted above; every other value read here is immutable after Submit
  // set it up, so the worker thread cannot interleave with this line's reads.
  if (Logger::Enabled(LogLevel::kDebug)) {
    Logger::Debug(
        "scheduler",
        "event=admitted request=" + std::to_string(request->id) +
            " client_id=" + request->client_id +
            " queued=" + std::to_string(decision_queued) +
            " client_queued=" + std::to_string(decision_client_queued) +
            " prompt_tokens=" + std::to_string(admitted_prompt_tokens) +
            " max_tokens=" + std::to_string(request->token_limit));
  }
  auto handle = std::make_unique<Request::Impl>(std::move(request));
  handle->trace = std::move(trace);
  return Request(std::move(handle));
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces);
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces, RequestMetadata metadata) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces, std::move(metadata));
}

}  // namespace superroc::server
