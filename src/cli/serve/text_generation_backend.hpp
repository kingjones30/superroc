#ifndef SUPERROC_SERVER_TEXT_GENERATION_BACKEND_HPP_
#define SUPERROC_SERVER_TEXT_GENERATION_BACKEND_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/component_cache_metrics.hpp"
#include "src/cli/serve/scored_texts.hpp"
#include "src/core/maker_profile.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"
#include "src/core/text_sampling_defaults.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::server {

enum class TextGenerationErrorCode : std::uint8_t {
  kQueueFull,
  kClientQueueFull,
  kDeadlineExceeded,
  kOutputLimit,
  kOutputBackpressure,
  kSchedulerStopping,
  kToolChoiceUnsatisfied,
  kDeviceLost,
  kOutOfMemory,
  kSchemaTooComplex,
};

/// Client-facing message for a GPU context that can no longer execute work.
inline constexpr const char* kDeviceLostMessage =
    "GPU context lost; restart required";

/// Client-facing message for a request that found no memory to run in.
inline constexpr const char* kOutOfMemoryMessage =
    "out of GPU memory: this request needs more memory than is free now. Close "
    "other programs that use the GPU, send a shorter prompt, or start the "
    "server with a smaller --context";

class TextGenerationError final : public std::runtime_error {
public:
  TextGenerationError(TextGenerationErrorCode code, const std::string& message)
      : std::runtime_error(message), code_(code) {}

  [[nodiscard]] TextGenerationErrorCode code() const noexcept { return code_; }
  [[nodiscard]] int http_status() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
      case TextGenerationErrorCode::kClientQueueFull:
        return 429;
      case TextGenerationErrorCode::kDeadlineExceeded:
        return 408;
      case TextGenerationErrorCode::kOutputLimit:
      case TextGenerationErrorCode::kOutputBackpressure:
      case TextGenerationErrorCode::kSchedulerStopping:
      case TextGenerationErrorCode::kDeviceLost:
      case TextGenerationErrorCode::kOutOfMemory:
        return 503;
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return 502;
      case TextGenerationErrorCode::kSchemaTooComplex:
        return 400;
    }
    return 500;
  }
  [[nodiscard]] const char* stable_code() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
        return "queue_full";
      case TextGenerationErrorCode::kClientQueueFull:
        return "client_queue_full";
      case TextGenerationErrorCode::kDeadlineExceeded:
        return "deadline_exceeded";
      case TextGenerationErrorCode::kOutputLimit:
        return "output_limit";
      case TextGenerationErrorCode::kOutputBackpressure:
        return "output_backpressure";
      case TextGenerationErrorCode::kSchedulerStopping:
        return "scheduler_stopping";
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return "tool_choice_unsatisfied";
      case TextGenerationErrorCode::kDeviceLost:
        return "device_lost";
      case TextGenerationErrorCode::kOutOfMemory:
        return "out_of_memory";
      case TextGenerationErrorCode::kSchemaTooComplex:
        return "schema_too_complex";
    }
    return "generation_error";
  }
  [[nodiscard]] bool retryable() const noexcept {
    return code_ != TextGenerationErrorCode::kOutputLimit &&
           code_ != TextGenerationErrorCode::kToolChoiceUnsatisfied &&
           code_ != TextGenerationErrorCode::kDeviceLost &&
           code_ != TextGenerationErrorCode::kSchemaTooComplex;
  }

private:
  TextGenerationErrorCode code_;
};

struct SpokenAudio;

struct ReplyRows {
  tokenization::TokenId end{};
  std::function<bool()> cancelled;
  std::function<void(tokenization::TokenId, std::span<const float>)> push;
  std::function<void()> finish;
};

struct ChatRequest {
  enum class ToolChoice : std::uint8_t {
    kAuto,
    kNone,
    kRequired,
  };

  ChatRequest() = default;
  explicit ChatRequest(std::vector<tokenization::ChatMessage> chat_messages)
      : messages(std::move(chat_messages)) {}

  std::vector<tokenization::ChatMessage> messages;
  std::vector<tokenization::ChatTool> tools;
  std::string client_id{"anonymous"};
  ToolChoice tool_choice{ToolChoice::kAuto};
  std::string forced_tool_name;
  /// Responses namespace of each flattened function, echoed on its calls.
  std::map<std::string, std::string> tool_namespaces;
  bool constrained_tools{false};
  bool parallel_tool_calls{true};
  ReasoningOptions reasoning;
  bool add_vision_id{false};
  /// The model goes on with the text of the last message, an assistant's: that
  /// turn stays open behind it, and the reply is what comes after it.
  bool continue_final_message{false};
  /// Bypass prompt reuse for this request; its completed state may be retained.
  bool cache_prompt{true};
  /// Optional streaming prompt progress; never changes prompt or cache
  /// identity.
  bool return_progress{false};
  std::vector<std::string> stop_sequences;
  /// Reads the pieces of a reply while the model writes them, and returns true
  /// where the reply is over although the model would write on.
  using ReplyEnd = std::function<bool(std::string_view piece)>;
  /// Makes the reader of one reply in the format its generation reports
  /// (GenerationRequest::ToolFormat). The chat layer sets it for a client that
  /// takes one tool call at a time: the reply is over behind the first call.
  /// A backend that does not ask it generates more than the client gets.
  std::function<ReplyEnd(std::optional<sampling::JsonConstraint::ToolFormat>)>
      reply_end;
  std::shared_ptr<const sampling::JsonConstraint> response_format;
  std::string response_format_description;
  /// Private dispatch hint. It does not change the rendered prompt.
  bool subagent{false};
  /// Team lead mode (`MODEL:team`): the chat layer adds the `delegate` tool
  /// and runs workers. Never set on a worker; does not change scheduling.
  bool team{false};
  std::size_t output_budget{0};
  /// How many tokens one message of the stream carries (stream_output.hpp).
  /// Unset means the server's `--stream-interval`.
  std::optional<std::size_t> stream_interval;
  bool tool_cycle_reminder{false};
  std::shared_ptr<SpokenAudio> spoken;
  std::shared_ptr<ReplyRows> reply_rows;
};

/// Model-agnostic text generation boundary used by the HTTP transport.
///
/// Implementations retain ownership of tokenization, templates, complete
/// continuation state, and execution resources. The transport observes only
/// generated text pieces and aggregate request metrics.
class TextGenerationBackend {
public:
  using CancellationCheck = std::function<bool()>;
  using TokenCallback = std::function<bool(std::string_view)>;

  /// llama-server `prompt_progress`; `processed` includes cached tokens.
  struct PromptProgress {
    std::size_t total{0};
    std::size_t cache{0};
    std::size_t processed{0};
    std::int64_t time_ms{0};
  };
  using ProgressCallback = std::function<bool(const PromptProgress&)>;
  /// Called at most once, before progress or output, when a streaming request
  /// starts work or has waited in the queue for a bounded time.
  using StartCallback = std::function<bool()>;

  /// One execution session for llama-server `/slots`. Idle sessions report
  /// zero counts rather than the previous request's.
  struct SessionState {
    bool processing{false};
    bool speculative{false};
    std::uint64_t request_id{0};
    std::size_t prompt_tokens{0};
    std::size_t cached_prompt_tokens{0};
    /// Prompt tokens prefilled so far, excluding cached tokens.
    std::size_t processed_prompt_tokens{0};
    std::size_t generated_tokens{0};
    std::size_t remaining_tokens{0};
  };

  enum class FinishReason : std::uint8_t {
    kStop,
    kStopSequence,
    kLength,
    kCancelled,
  };

  enum class InitialOutputState : std::uint8_t {
    kAuto,
    kReasoning,
    kContent,
  };

  struct SamplingDefaults {
    /// Zero means generate until EOS or the remaining context is exhausted.
    std::size_t max_tokens{0};
    sampling::SamplingConfig sampling;
    MakerModel model{MakerModel::kUnspecified};
    sampling::SamplingOverrides supplied{sampling::SamplingOverrides::All()};
    sampling::FileSampling file;

    [[nodiscard]] sampling::SamplingConfig Resolve(
        std::optional<bool> thinking) const {
      return sampling::ResolveTextSampling(model, thinking, sampling, supplied,
                                           file);
    }
  };

  /// One published piece together with its token's logprobs, delivered to
  /// streaming transports in publication order, just before the piece.
  struct TokenMeta {
    tokenization::TokenId token{0};
    std::string piece;
    sampling::CapturedTokenLogprobs logprobs;
  };
  using TokenMetaCallback = std::function<bool(const TokenMeta&)>;
  /// Called when every piece published so far was delivered and Wait is about
  /// to sleep or to return: behind the last token of a step, not between them.
  /// A false return cancels the request.
  using DrainedCallback = std::function<bool()>;

  struct Result {
    std::optional<ComponentCacheMetrics> component_cache;
    std::string text;
    std::vector<tokenization::TokenId> tokens;
    /// Per-emitted-token logprobs parallel to `tokens`: empty unless the
    /// request asked for logprobs. When armed, one entry per emitted token;
    /// a placeholder carries the token with a non-finite logprob and empty
    /// text and top. Consumers must treat empty as "no logprobs", never as
    /// a vector parallel to `tokens`.
    std::vector<sampling::CapturedTokenLogprobs> token_logprobs;
    std::size_t prompt_tokens{0};
    std::size_t cached_prompt_tokens{0};
    std::size_t cache_restore_bytes{0};
    std::size_t cache_snapshot_bytes{0};
    /// Bytes admitted to background persistence; completion is logged by cache.
    std::size_t cache_disk_queued_bytes{0};
    std::size_t cache_shared_bytes{0};
    /// Shared-prefix snapshots queued while prefilling this request.
    std::size_t cache_shared_prefix_snapshots{0};
    std::size_t cache_shared_prefix_bytes{0};
    std::size_t completion_tokens{0};
    /// Generated reasoning tokens, excluding the closing template delimiter.
    std::size_t reasoning_tokens{0};
    /// The reasoning loop guard fired on this request and forced the reasoning
    /// end; also carried on the request's `event=completed` log line.
    bool loop_guard_fired{false};
    /// The same for the answer watch (`SUPERROC_REASONING_ANSWER_WATCH`), and
    /// for a reasoning budget that was spent.
    bool answer_watch_fired{false};
    bool reasoning_budget_fired{false};
    /// The tokens up to the tag that ended the first thought, for a model whose
    /// thoughts may quote that tag; 0 while none did.
    std::size_t thought_end{0};
    sampling::DeciderReport decider;
    /// Milliseconds from the first token to each one, for the thought log only:
    /// empty unless the request asked for them.
    std::vector<float> token_ms;
    /// Successful multi-token runner calls for this request, including steps
    /// without a draft. Count selections before output filters and rewinds.
    std::size_t multi_token_steps{0};
    std::size_t multi_token_selections{0};
    /// Number of speculative verification rounds actually executed.
    std::size_t draft_rounds{0};
    std::size_t draft_tokens{0};
    std::size_t draft_accepted_tokens{0};
    std::size_t lookup_tokens{0};
    std::size_t lookup_accepted_tokens{0};
    /// Of draft_tokens: text fixed by a schema or a tool grammar.
    std::size_t grammar_tokens{0};
    std::size_t grammar_accepted_tokens{0};
    /// Hashed n-gram embedding rows gathered for this request, split by how
    /// each was served.
    std::size_t ngram_rows{0};
    std::size_t ngram_dedup_rows{0};
    std::size_t ngram_cache_hits{0};
    std::size_t ngram_disk_reads{0};
    std::size_t prefill_tokens{0};
    std::size_t prefill_chunks{0};
    std::size_t active_decode_prefill_chunks{0};
    std::size_t max_prefill_chunk_tokens{0};
    std::size_t max_consecutive_active_prefill_chunks{0};
    std::size_t configured_active_prefill_tokens{0};
    std::size_t queue_depth_at_submit{0};
    std::size_t client_queue_depth_at_submit{0};
    std::size_t resident_requests_at_admission{0};
    std::size_t requested_logical_concurrency{1};
    std::size_t physical_execution_width{1};
    std::size_t max_buffered_output_bytes{0};
    double queue_ms{0.0};
    /// Part of queue_ms spent waiting for a concurrent request to publish
    /// the prompt prefix both share.
    double shared_prefix_wait_ms{0.0};
    double cache_restore_ms{0.0};
    double cache_snapshot_ms{0.0};
    double cache_disk_enqueue_ms{0.0};
    double cache_shared_prefix_ms{0.0};
    double ttft_ms{0.0};
    double mean_inter_token_ms{0.0};
    double max_inter_token_ms{0.0};
    /// Prompt time: the prefill steps, up to the first token when that token
    /// goes out inside the step that ends the prompt.
    double prefill_ms{0.0};
    /// What that last step did after the first token was out: the draft
    /// model's catch-up on the prompt and the prompt snapshot.
    double prefill_tail_ms{0.0};
    double decode_ms{0.0};
    std::string client_id{"anonymous"};
    std::string execution_plan{"serial-c1"};
    std::string prefill_fallback_reason;
    std::string cache_miss_reason;
    std::size_t cache_common_prefix_tokens{0};
    std::size_t cache_checkpoint_tokens{0};
    FinishReason finish_reason{FinishReason::kStop};
    std::string stop_sequence;
    /// ChatRequest::reply_end ended the generation, a normal stop. The last
    /// token may hold text behind the end of the reply.
    bool reply_ended{false};
    bool incremental_prefill_supported{false};
    bool cache_hit{false};
    bool cache_disk_hit{false};
    bool cancelled{false};
    /// Internal: the scheduler recorded this request's `/metrics` counters.
    bool token_metrics_recorded{false};
  };

  class GenerationRequest {
  public:
    GenerationRequest() = default;
    virtual ~GenerationRequest() = default;

    GenerationRequest(const GenerationRequest&) = delete;
    GenerationRequest& operator=(const GenerationRequest&) = delete;
    GenerationRequest(GenerationRequest&&) = delete;
    GenerationRequest& operator=(GenerationRequest&&) = delete;

    /// Streaming requests may report their start and prompt progress before
    /// any token. Backends without a queue may never report the start.
    virtual Result Wait(const TokenCallback& on_token = {},
                        const ProgressCallback& on_progress = {},
                        const StartCallback& on_start = {}) = 0;
    virtual void Cancel() noexcept = 0;
    /// Effective constrained tool format, including any schema fallback.
    /// Available before Wait and stable for this admitted request. Backends
    /// without this metadata retain the adapter's legacy format detection.
    [[nodiscard]] virtual std::optional<sampling::JsonConstraint::ToolFormat>
    ToolFormat() const {
      return std::nullopt;
    }
    /// Streaming transports call this before Wait when they consume
    /// per-token logprobs. The default ignores it; scheduler-backed requests
    /// deliver one TokenMeta per published piece. Non-scheduler backends
    /// (deferred requests) never deliver metas.
    virtual void SetTokenMetaCallback(const TokenMetaCallback&) {}
    /// Streaming transports that gather their writes call this before Wait.
    virtual void SetDrainedCallback(const DrainedCallback&) {}
    /// Whether Wait calls the drained callback. Without it a transport sends
    /// behind every token.
    [[nodiscard]] virtual bool reports_drained() const { return false; }
  };

  TextGenerationBackend() = default;
  virtual ~TextGenerationBackend() = default;

  TextGenerationBackend(const TextGenerationBackend&) = delete;
  TextGenerationBackend& operator=(const TextGenerationBackend&) = delete;
  TextGenerationBackend(TextGenerationBackend&&) = delete;
  TextGenerationBackend& operator=(TextGenerationBackend&&) = delete;

  [[nodiscard]] virtual std::string model_id() const = 0;
  [[nodiscard]] virtual bool ready() const = 0;
  /// True once a failed generation showed that the execution device can no
  /// longer run work, for example after a GPU reset. The loss is permanent.
  [[nodiscard]] virtual bool device_lost() const { return false; }
  /// Maximum tokens accepted by the loaded model under the configured context.
  /// Zero when no text model is loaded.
  [[nodiscard]] virtual std::uint32_t max_context() const { return 0; }
  /// Live execution sessions; empty when the backend has no session pool.
  [[nodiscard]] virtual std::vector<SessionState> session_states() const {
    return {};
  }
  /// Whether the loaded backend accepts image inputs in chat requests.
  [[nodiscard]] virtual bool supports_images() const { return false; }
  [[nodiscard]] virtual std::vector<std::string> voices() const { return {}; }
  [[nodiscard]] virtual bool supports_audio_input() const { return false; }
  [[nodiscard]] virtual bool joins_chat_parts() const { return false; }
  /// The served model file and build revision, as llama-server's /props
  /// reports them. Empty when unknown.
  [[nodiscard]] virtual std::string model_path() const { return {}; }
  [[nodiscard]] virtual std::string build_info() const { return {}; }
  [[nodiscard]] virtual SamplingDefaults sampling_defaults() const {
    return {};
  }
  /// The operator's thinking settings, and in `maker` how the loaded model
  /// thinks (src/core/maker_profile.hpp).
  [[nodiscard]] virtual ReasoningOptions reasoning_defaults() const {
    return {};
  }
  /// The required format of `request` begins the reply of this model, so it
  /// answers without a thought.
  [[nodiscard]] virtual bool format_starts_reply(
      const ChatRequest& /*request*/) const {
    return false;
  }
  /// Why this model cannot be held to the response format of `request`, or
  /// null when it can.
  [[nodiscard]] virtual std::optional<std::string> response_format_refusal(
      const ChatRequest& /*request*/) const {
    return std::nullopt;
  }

  /// The loaded tokenizer's control tokens, or null when it owns none. The
  /// parser treats a pipe-wrapped spelling as call framing only when this trie
  /// knows it; every other lookalike stays literal argument data (#383).
  [[nodiscard]] virtual InitialOutputState initial_output_state(
      const ChatRequest&) const {
    return InitialOutputState::kAuto;
  }
  /// True when the loaded model is Muse Glimmer (attention-only channels).
  [[nodiscard]] virtual bool muse_channel_parse() const { return false; }
  /// LFM2: true when the model emits LFM2.5 pythonic tool calls.
  [[nodiscard]] virtual bool lfm2_pythonic_tools() const { return false; }
  /// Inkling 2: true when the model emits the <|message_model|> block
  /// stream, parsed after generation with no grammar.
  [[nodiscard]] virtual bool inkling_block_parse() const { return false; }
  /// Gemma 4: true when the model emits the <|channel>thought ... <channel|>
  /// thought channel instead of the Qwen <think> block.
  [[nodiscard]] virtual bool gemma4_channel_parse() const { return false; }
  /// Ling3: true when tool calls are parsed after generation with no grammar.
  [[nodiscard]] virtual bool unconstrained_native_tools() const {
    return false;
  }
  /// NemoChonk: true when a reply carries the family's own controls
  /// ([THINK]/[/THINK] and [TOOL_CALLS]name[ARGS]{json}) instead of the Qwen
  ///  thinking block and <tool_call> XML, so it is parsed by the family's
  /// reader after generation with no grammar.
  [[nodiscard]] virtual bool nemochonk_parse() const { return false; }

  /// Whether the replies to a request think, as the log says it: "on" and
  /// "off", or "auto" where the model opens its thoughts itself. The families
  /// whose replies are read block by block report every reply as content, a
  /// thought included.
  [[nodiscard]] std::string_view thinking_status(
      const ChatRequest& request) const {
    const auto state = initial_output_state(request);
    if (state == InitialOutputState::kReasoning)
      return "on";
    const bool blocks = inkling_block_parse() || nemochonk_parse();
    return state == InitialOutputState::kAuto ||
                   (blocks && request.reasoning.enabled.value_or(true))
               ? "auto"
               : "off";
  }

  /// One-line summary of the configured speculative draft backend, surfaced
  /// in /health (e.g. "mtp depth=1 p_min=0.50 sampled_requests=no_draft").
  /// Empty when no draft backend is configured. An MTP draft head serves
  /// greedy requests only, so sampled (temperature > 0), penalized and
  /// constrained requests run without drafting.
  [[nodiscard]] virtual std::string speculative_status() const { return {}; }

  virtual Result complete(std::string_view prompt, std::size_t max_tokens,
                          const sampling::SamplingConfig& sampling,
                          const CancellationCheck& is_cancelled = {},
                          const TokenCallback& on_token = {},
                          std::string_view client_id = "anonymous",
                          const std::vector<std::string>& stop_sequences = {},
                          bool cache_prompt = true) = 0;

  virtual Result chat(const ChatRequest& request, std::size_t max_tokens,
                      const sampling::SamplingConfig& sampling,
                      const CancellationCheck& is_cancelled = {},
                      const TokenCallback& on_token = {}) = 0;

  Result complete(std::string_view prompt, std::size_t max_tokens,
                  float temperature, const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  const std::vector<std::string>& stop_sequences = {}) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return complete(prompt, max_tokens, config, is_cancelled, on_token,
                    "anonymous", stop_sequences);
  }

  Result chat(const ChatRequest& request, std::size_t max_tokens,
              float temperature, const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return chat(request, max_tokens, config, is_cancelled, on_token);
  }

  /// Reserves admission before a streaming response commits successful headers.
  ///
  /// Backends with an asynchronous scheduler override this. The default
  /// request defers the existing blocking chat call until Wait().
  virtual std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false);

  /// Raw prompt generation with admission reserved before SSE headers.
  virtual std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true);

  /// The same for a prompt of token ids, which is used as it is: no BOS is put
  /// in front. Throws `std::invalid_argument` where the backend takes none.
  virtual std::shared_ptr<GenerationRequest> start_tokens(
      std::vector<std::uint32_t> prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true);

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens, float temperature,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return start_chat(request, max_tokens, config, is_cancelled, stream_output);
  }

  [[nodiscard]] virtual std::size_t count_tokens(
      std::string_view text) const = 0;

  /// Prompt tokens a chat request would use after template rendering, without
  /// generating. Empty when the backend cannot tell.
  [[nodiscard]] virtual std::optional<std::size_t> count_chat_tokens(
      const ChatRequest&) const {
    return std::nullopt;
  }

  /// Identity of the loaded model for prompt scoring, even on a cache miss.
  /// Backends that reload return the current model's cache.
  [[nodiscard]] virtual std::shared_ptr<ScoredTexts> scored_texts() const {
    return scored_texts_;
  }

  /// Token ids of raw text. `add_special` adds what a raw prompt starts with
  /// (the BOS the model's file asks for). Empty when the backend cannot tell.
  [[nodiscard]] virtual std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view, bool /*add_special*/) const {
    return std::nullopt;
  }

  /// Text of token ids. Empty when the backend cannot tell or an id is
  /// outside the vocabulary.
  [[nodiscard]] virtual std::optional<std::string> detokenize(
      std::span<const std::uint32_t>) const {
    return std::nullopt;
  }

  /// The prompt text a chat request renders to: the model's template applied
  /// to its messages and tools, as generation would prepare it, without
  /// generating. Empty when the backend cannot tell.
  [[nodiscard]] virtual std::optional<std::string> render_chat_prompt(
      const ChatRequest&) const {
    return std::nullopt;
  }

private:
  std::shared_ptr<ScoredTexts> scored_texts_ = std::make_shared<ScoredTexts>();
};

inline std::shared_ptr<TextGenerationBackend::GenerationRequest>
TextGenerationBackend::start_tokens(
    std::vector<std::uint32_t> /*prompt*/, std::size_t /*max_tokens*/,
    const sampling::SamplingConfig& /*sampling*/,
    const CancellationCheck& /*is_cancelled*/, bool /*stream_output*/,
    bool /*ignore_eos*/, std::string_view /*client_id*/,
    const std::vector<std::string>& /*stop_sequences*/,
    bool /*return_progress*/, bool /*cache_prompt*/) {
  throw std::invalid_argument("this model takes no token ids as a prompt");
}

inline std::shared_ptr<TextGenerationBackend::GenerationRequest>
TextGenerationBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt) {
  (void)stream_output;
  (void)return_progress;
  if (ignore_eos)
    throw std::invalid_argument("backend does not support ignore_eos");
  class DeferredGenerationRequest final : public GenerationRequest {
  public:
    DeferredGenerationRequest(TextGenerationBackend& backend,
                              std::string prompt, std::size_t max_tokens,
                              sampling::SamplingConfig sampling,
                              CancellationCheck cancellation,
                              std::string client_id,
                              std::vector<std::string> stop_sequences,
                              bool cache_prompt)
        : backend_(backend),
          prompt_(std::move(prompt)),
          max_tokens_(max_tokens),
          sampling_(sampling),
          cancellation_(std::move(cancellation)),
          client_id_(std::move(client_id)),
          stop_sequences_(std::move(stop_sequences)),
          cache_prompt_(cache_prompt) {}

    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel))
        throw std::logic_error("generation request was already consumed");
      return backend_.complete(
          prompt_, max_tokens_, sampling_,
          [this] {
            return cancelled_.load(std::memory_order_acquire) ||
                   (cancellation_ && cancellation_());
          },
          on_token, client_id_, stop_sequences_, cache_prompt_);
    }
    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    TextGenerationBackend& backend_;
    std::string prompt_;
    std::size_t max_tokens_;
    sampling::SamplingConfig sampling_;
    CancellationCheck cancellation_;
    std::string client_id_;
    std::vector<std::string> stop_sequences_;
    bool cache_prompt_;
    std::atomic<bool> waited_{false};
    std::atomic<bool> cancelled_{false};
  };
  return std::make_shared<DeferredGenerationRequest>(
      *this, std::string(prompt), max_tokens, sampling, is_cancelled,
      std::string(client_id), stop_sequences, cache_prompt);
}

inline std::shared_ptr<TextGenerationBackend::GenerationRequest>
TextGenerationBackend::start_chat(const ChatRequest& request,
                                  std::size_t max_tokens,
                                  const sampling::SamplingConfig& sampling,
                                  const CancellationCheck& is_cancelled,
                                  bool stream_output) {
  (void)stream_output;
  class DeferredGenerationRequest final : public GenerationRequest {
  public:
    DeferredGenerationRequest(TextGenerationBackend& backend,
                              ChatRequest chat_request, std::size_t token_limit,
                              sampling::SamplingConfig sampling_config,
                              CancellationCheck external_cancellation)
        : backend_(backend),
          request_(std::move(chat_request)),
          max_tokens_(token_limit),
          sampling_(sampling_config),
          external_cancellation_(std::move(external_cancellation)) {}

    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel)) {
        throw std::logic_error("generation request was already consumed");
      }
      return backend_.chat(
          request_, max_tokens_, sampling_,
          [this] {
            return cancelled_.load(std::memory_order_acquire) ||
                   (external_cancellation_ && external_cancellation_());
          },
          on_token);
    }

    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    TextGenerationBackend& backend_;
    ChatRequest request_;
    std::size_t max_tokens_;
    sampling::SamplingConfig sampling_;
    CancellationCheck external_cancellation_;
    std::atomic<bool> waited_{false};
    std::atomic<bool> cancelled_{false};
  };

  return std::make_shared<DeferredGenerationRequest>(*this, request, max_tokens,
                                                     sampling, is_cancelled);
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_TEXT_GENERATION_BACKEND_HPP_
