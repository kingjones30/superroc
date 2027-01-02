#include "src/cli/serve/text_generation_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/drafter_watch.hpp"
#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/shutdown_signals.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/core/json.hpp"
#include "src/core/thought_quotes.hpp"

namespace {

using superroc::server::ChatRequest;
using superroc::server::TextDecodeSelection;
using superroc::server::TextDecodeStep;
using superroc::server::TextExecutionPlan;
using superroc::server::TextExecutionPlanKind;
using superroc::server::TextGenerationError;
using superroc::server::TextGenerationErrorCode;
using superroc::server::TextGenerationScheduler;
using superroc::server::TextModelRunner;
using superroc::server::TextPrefillPolicy;
using superroc::server::TextPrefillStep;
using superroc::server::TextRequestMetadata;
using superroc::server::TextRequestPhase;
using superroc::server::TextRunnerAdvance;
using superroc::server::TextRunnerCapabilities;
using superroc::server::TextRunnerDescriptor;
using superroc::server::TextRunnerPool;
using superroc::server::TextRunnerResourceClaim;
using superroc::server::TextRunnerState;
using superroc::server::TextRunnerToken;
using superroc::server::TextSchedulerPolicy;

constexpr auto kTestTimeout = std::chrono::seconds{5};

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

void TestPublicationWaitUsesRecentSubstantialPrefill() {
  using superroc::server::detail::PublicationWaitEstimate;
  PublicationWaitEstimate estimate;
  Expect(!estimate.Limit(55000),
         "an uncalibrated model must not park admission");
  for (const auto milliseconds :
       {0.0, -1.0, std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()})
    estimate.Observe(4096, milliseconds);
  estimate.Observe(32, 500);
  estimate.Observe(4096, 0.1);
  Expect(!estimate.Limit(55000),
         "invalid timings and tiny/overhead-dominated work cannot calibrate");

  estimate.Observe(55022, 32643.778743);
  const auto limit = estimate.Limit(55017);
  Expect(limit && limit->count() > 32640 && limit->count() < 32644,
         "the reproduced prefix gain costs about 32.64s, not 120s");
  Expect(estimate.Limit(0)->count() == 0,
         "no remaining saved prefill work permits no wait");
  Expect(estimate.Limit(10000000) == PublicationWaitEstimate::kMaximumWait,
         "large recomputation estimates retain the absolute ceiling");

  // Recent fast prefill must displace slow startup work rather than retain a
  // process-lifetime average. Token/time weighting ignores sample boundaries.
  for (int i = 0; i < 16; ++i)
    estimate.Observe(4096, 100);
  Expect(estimate.Limit(8192)->count() == 200,
         "recent prefill replaces stale startup measurements");
  PublicationWaitEstimate other_model;
  Expect(!other_model.Limit(8192), "another model/pool starts uncalibrated");
}

enum class EventKind : std::uint8_t {
  kPrefill,
  kAdvance,
};

struct Event {
  EventKind kind;
  TextRunnerToken label;
  std::size_t index;
  std::size_t count;
};

struct FakeControl {
  void Log(Event event) {
    const std::lock_guard<std::mutex> lock(mutex);
    events.push_back(event);
    condition.notify_all();
  }

  void WaitForAdvance(TextRunnerToken label) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool entered = condition.wait_for(lock, kTestTimeout, [&] {
      return advance_gate_entered && advance_gate_label == label;
    });
    Expect(entered, "timed out waiting for blocked decode advance");
  }

  void WaitForPrefill(TextRunnerToken label) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool entered = condition.wait_for(lock, kTestTimeout, [&] {
      return prefill_gate_entered && prefill_gate_label == label;
    });
    Expect(entered, "timed out waiting for blocked prefill");
  }

  void WaitForPromptLogits(TextRunnerToken label) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool entered = condition.wait_for(lock, kTestTimeout, [&] {
      return prompt_logits_gate_entered && prompt_logits_gate_label == label;
    });
    Expect(entered, "timed out waiting for blocked prompt logits");
  }

  void ReleaseAdvance() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release_advance = true;
    }
    condition.notify_all();
  }

  void ReleasePrefill() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release_prefill = true;
    }
    condition.notify_all();
  }

  void ReleasePromptLogits() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release_prompt_logits = true;
    }
    condition.notify_all();
  }

  void RecordInvalidation() {
    invalidations.fetch_add(1, std::memory_order_relaxed);
    condition.notify_all();
  }

  void WaitForInvalidations(std::size_t count) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool reached = condition.wait_for(lock, kTestTimeout, [&] {
      return invalidations.load(std::memory_order_relaxed) >= count;
    });
    Expect(reached, "timed out waiting for state invalidation");
  }

  [[nodiscard]] std::vector<Event> Events() const {
    const std::lock_guard<std::mutex> lock(mutex);
    return events;
  }

  [[nodiscard]] std::vector<std::vector<TextRunnerToken>> AdvanceBatches()
      const {
    const std::lock_guard<std::mutex> lock(mutex);
    return advance_batches;
  }

  mutable std::mutex mutex;
  std::condition_variable condition;
  std::vector<Event> events;
  std::vector<std::vector<TextRunnerToken>> advance_batches;
  std::optional<TextRunnerToken> block_advance_label;
  std::optional<TextRunnerToken> block_prefill_label;
  std::optional<TextRunnerToken> throw_advance_label;
  std::string throw_advance_text{"injected scheduler runner failure"};
  bool throw_advance_bad_alloc{false};
  // Set while the injected runner failure is in flight, so a test's
  // cancellation check can observe exactly the failing step.
  std::atomic<bool> advance_threw{false};
  // Makes the cache commit at completion fail for this request: the
  // checkpoint position read throws once the request has decoded.
  std::optional<TextRunnerToken> throw_commit_label;
  std::atomic<bool> device_usable{true};
  std::atomic<std::size_t> device_probes{0};
  std::atomic<std::size_t> idle_probes{0};
  std::atomic<TextModelRunner::DeviceProbeStatus> idle_probe_status{
      TextModelRunner::DeviceProbeStatus::kUsable};
  TextRunnerToken advance_gate_label{0};
  TextRunnerToken prefill_gate_label{0};
  TextRunnerToken prompt_logits_gate_label{0};
  bool advance_gate_entered{false};
  bool prefill_gate_entered{false};
  bool prompt_logits_gate_entered{false};
  bool release_advance{false};
  bool release_prefill{false};
  bool release_prompt_logits{false};
  bool call_prompt_logits_hook{false};
  bool block_after_prompt_logits{false};
  std::atomic<bool> prefill_returned{false};
  std::atomic<std::size_t> invalidations{0};
  std::atomic<std::size_t> states_created{0};
  bool structured_output{false};
  bool vocabulary_failure{false};
  std::atomic<std::size_t> vocabulary_builds{0};
  std::atomic<std::size_t> decode_calls{0};
  std::atomic<std::size_t> batch_preparations{0};
  std::atomic<std::int64_t> first_request_advance_ns{0};
  bool incremental_prefill{true};
  std::size_t prefill_capacity{std::numeric_limits<std::size_t>::max()};
  std::size_t shared_prefill_step{0};
  bool supports_batched_advance{false};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  std::size_t decode_step_tokens{3};
  bool drafts_only_from_text{false};
  bool silent_drafter{false};
  bool batched_multi_token_decode{false};
  /// Tokens one advance may confirm from the request's grammar.
  std::size_t confirmed_tokens{0};
  std::atomic<std::size_t> grammar_passes{0};
  /// A stop inside a decoded block goes back to where its step began, as the
  /// drafting runners do.
  bool rolls_steps_back{false};
  std::size_t actual_batch_width{4};
  bool prefix_reuse{true};
  bool preview_first_token{false};
  bool shared_prefill{false};
  bool record_turns{false};
  std::vector<TextRunnerToken> shared_labels;
  std::atomic<unsigned> shared_hooks{0};
  std::vector<std::vector<std::size_t>> turn_limits;
  /// Token limit of every request; checks which turns are marked as capped.
  std::size_t turn_token_limit{0};
  std::atomic<std::size_t> shared_width{0};
  std::vector<std::string> output_pieces;
  std::uint32_t max_context{128};
  std::optional<std::size_t> stop_after;
  std::optional<std::size_t> eos_after;
  std::function<void()> snapshot_callback;
  // Runs at the start of every advance, before the fake records it, so a
  // test can act while a decode step is in flight.
  std::function<void(TextRunnerToken)> advance_callback;
  // How long one slice of PreparePrefill takes (FakePictureContext).
  std::chrono::milliseconds slice{0};
  std::atomic<std::size_t> slices{0};
};

class FakeState final : public TextRunnerState {
public:
  explicit FakeState(std::shared_ptr<FakeControl> control)
      : control_(std::move(control)) {}

  void Invalidate() noexcept override {
    control_->RecordInvalidation();
    label = 0;
    position = 0;
    decode_count = 0;
    frontier.reset();
    slices_left = 0;
  }

  std::shared_ptr<FakeControl> control_;
  std::size_t slices_left{0};
  TextRunnerToken label{0};
  std::size_t position{0};
  std::size_t decode_count{0};
  std::optional<TextRunnerToken> frontier;
  std::optional<TextRunnerToken> step_frontier;
  std::size_t step_position{0};
};

FakeState& RequireFakeState(TextRunnerState& state) {
  auto* fake = dynamic_cast<FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected scheduler fake state");
  }
  return *fake;
}

const FakeState& RequireFakeState(const TextRunnerState& state) {
  const auto* fake = dynamic_cast<const FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected scheduler fake state");
  }
  return *fake;
}

struct FakeWorkerContext final : superroc::server::TextPromptContext {
  explicit FakeWorkerContext(bool value) : plain(value) {}
  [[nodiscard]] bool PlainWorker() const noexcept override { return plain; }
  bool plain;
};

/// A prompt whose first pass needs `slices` slices of other work.
struct FakePictureContext final : superroc::server::TextPromptContext {
  explicit FakePictureContext(std::size_t count) : slices(count) {}
  std::size_t slices;
};

class FakeRunner final : public TextModelRunner {
public:
  ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }

  explicit FakeRunner(std::shared_ptr<FakeControl> control)
      : control_(std::move(control)) {}

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const superroc::server::TextPromptContext> context)
      const override {
    if (const auto* picture =
            dynamic_cast<const FakePictureContext*>(context.get())) {
      RequireFakeState(state).slices_left = picture->slices;
      return;
    }
    if (!dynamic_cast<const FakeWorkerContext*>(context.get()))
      TextModelRunner::SetPromptContext(state, std::move(context));
  }

  [[nodiscard]] bool PreparePrefill(TextRunnerState& state,
                                    std::size_t) const override {
    auto& fake = RequireFakeState(state);
    if (fake.slices_left == 0)
      return false;
    std::this_thread::sleep_for(control_->slice);
    --fake.slices_left;
    control_->slices.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "scheduler-fake",
        .state_abi = "scheduler-fake-v1",
        .max_context = control_->max_context,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = control_->incremental_prefill,
                .shared_prefill_step = control_->shared_prefill_step,
                .snapshot = bool(control_->snapshot_callback),
                .fork = bool(control_->snapshot_callback),
                .final_token_advance_required =
                    control_->final_token_advance_required,
                .incremental_text_is_exact =
                    control_->incremental_text_is_exact,
                .multi_token_decode = control_->multi_token_decode,
                .drafts_only_from_text = control_->drafts_only_from_text,
                .batched_multi_token_decode =
                    control_->batched_multi_token_decode,
                .batched_multi_token_decode_max_width =
                    control_->actual_batch_width == 8 ? 8U : 4U,
                .prefix_reuse = control_->prefix_reuse,
            },
        .persistence = std::nullopt,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {
        .resident_weights_bytes = 0,
        .state_capacity_bytes = 8 * 64,
        .per_request_state_bytes = 64,
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes =
            control_->snapshot_callback ? 4096U : 0U,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{{
        .kind = TextExecutionPlanKind::kSerial,
        .physical_width = 1,
    }};
    if (control_->supports_batched_advance) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = 2,
      });
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = 4,
      });
      if (control_->actual_batch_width == 8)
        plans.push_back(
            {.kind = TextExecutionPlanKind::kBatched, .physical_width = 8});
    }
    return plans;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return {static_cast<TextRunnerToken>(text.size())};
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeText(
      std::string_view text) const override {
    return Tokenize(text);
  }

  [[nodiscard]] std::shared_ptr<const superroc::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    if (!control_->structured_output)
      return TextModelRunner::BuildConstraintVocabulary();
    if (control_->vocabulary_failure)
      throw std::runtime_error("vocabulary build failed");
    control_->vocabulary_builds.fetch_add(1, std::memory_order_relaxed);
    return std::make_shared<superroc::sampling::ConstraintVocabulary>(
        256, [&pieces = control_->output_pieces](std::uint32_t id) {
          // Label 1 writes `output_pieces` as the tokens 100, 101, ... No other
          // token has text then: a proposal must name the very token that is
          // written, not another one that reads the same.
          std::string text;
          if (pieces.empty())
            text = static_cast<char>(id);
          else if (id >= 100 && id - 100 < pieces.size())
            text = pieces[id - 100];
          return superroc::sampling::ConstraintVocabulary::Piece{
              std::move(text), false};
        });
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::nullopt;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    control_->decode_calls.fetch_add(1, std::memory_order_relaxed);
    std::string text;
    for (const TextRunnerToken token : tokens) {
      if (!text.empty()) {
        text.push_back(',');
      }
      text += std::to_string(token);
    }
    return text;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    control_->states_created.fetch_add(1, std::memory_order_relaxed);
    return std::make_unique<FakeState>(control_);
  }

  void PrepareBatchExecution(TextRunnerState& state) const override {
    (void)RequireFakeState(state);
    control_->batch_preparations.fetch_add(1, std::memory_order_relaxed);
  }

  [[nodiscard]] bool TryPrefillCold(
      std::span<const superroc::server::TextRunnerColdInput> inputs)
      const override {
    if (!control_->shared_prefill)
      return false;
    for (const auto& item : inputs) {
      if (!Prefill(item.state.get(), item.prompt, 0, item.prompt.size())
               .decode_ready)
        throw std::logic_error("fake shared prefill got a partial prompt");
      if (control_->call_prompt_logits_hook && item.logits_ready) {
        (*item.logits_ready)();
        ++control_->shared_hooks;
      }
    }
    if (control_->record_turns) {
      const std::lock_guard<std::mutex> lock(control_->mutex);
      for (const auto& item : inputs)
        control_->shared_labels.push_back(item.prompt.front());
    }
    control_->shared_width.store(inputs.size());
    return true;
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& fake = RequireFakeState(state);
    if (offset != fake.position || prompt.empty()) {
      throw std::logic_error("invalid scheduler fake prefill");
    }
    fake.label = prompt.front();
    // Work nobody asked for in slices happens here, all at once.
    std::this_thread::sleep_for(control_->slice * fake.slices_left);
    fake.slices_left = 0;
    const std::size_t consumed = std::min(
        {max_input_tokens, prompt.size() - offset, control_->prefill_capacity});

    {
      std::unique_lock<std::mutex> lock(control_->mutex);
      control_->events.push_back({
          .kind = EventKind::kPrefill,
          .label = fake.label,
          .index = fake.position,
          .count = consumed,
      });
      if (control_->block_prefill_label == fake.label &&
          !control_->prefill_gate_entered) {
        control_->prefill_gate_entered = true;
        control_->prefill_gate_label = fake.label;
        control_->condition.notify_all();
        const bool released = control_->condition.wait_for(
            lock, kTestTimeout, [&] { return control_->release_prefill; });
        if (!released) {
          throw std::runtime_error("prefill gate timed out");
        }
      }
    }

    fake.position += consumed;
    const bool ready = fake.position == prompt.size();
    if (ready) {
      fake.frontier = fake.label * 100;
    }
    if (ready && control_->call_prompt_logits_hook &&
        state.prompt_logits_hook() != nullptr && *state.prompt_logits_hook()) {
      (*state.prompt_logits_hook())();
    }
    if (ready && control_->block_after_prompt_logits) {
      std::unique_lock<std::mutex> lock(control_->mutex);
      control_->prompt_logits_gate_entered = true;
      control_->prompt_logits_gate_label = fake.label;
      control_->condition.notify_all();
      const bool released = control_->condition.wait_for(
          lock, kTestTimeout, [&] { return control_->release_prompt_logits; });
      if (!released) {
        throw std::runtime_error("prompt logits gate timed out");
      }
    }
    control_->prefill_returned.store(true, std::memory_order_relaxed);
    return {
        .consumed_tokens = consumed,
        .decode_ready = ready,
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state,
      superroc::sampling::SamplerState& sampler) const override {
    const auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("scheduler fake has no frontier");
    }
    if (control_->stop_after && fake.decode_count >= *control_->stop_after)
      return {.stop = true};
    if (control_->eos_after && fake.decode_count >= *control_->eos_after &&
        fake.stop_at_eos())
      return {.stop = true};
    if (!control_->output_pieces.empty()) {
      const auto index =
          static_cast<std::size_t>(*fake.frontier - fake.label * 100);
      if (index >= control_->output_pieces.size())
        return {.stop = true};
      TextDecodeSelection selection{.token = *fake.frontier,
                                    .piece = control_->output_pieces[index]};
      // The fake mirrors an armed runner: the report names the token with a
      // fixed logprob and one top entry, so the scheduler leg is pinned.
      if (sampler.logprobs_enabled()) {
        superroc::sampling::CapturedTokenLogprobs logged;
        logged.token = selection.token;
        logged.logprob = -0.5;
        logged.text = selection.piece;
        logged.top.push_back({selection.token, -0.5, selection.piece});
        selection.logprobs = std::move(logged);
      }
      return selection;
    }
    return {
        .stop = false,
        .token = *fake.frontier,
        .piece = std::to_string(*fake.frontier),
    };
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state,
      superroc::sampling::SamplerState& sampler) const override {
    if (!control_->preview_first_token)
      return std::nullopt;
    return SelectNext(state, sampler);
  }

  struct SnapshotState final : superroc::server::TextRunnerSnapshot {
    explicit SnapshotState(const FakeState& state)
        : label(state.label),
          position(state.position),
          decode_count(state.decode_count),
          frontier(state.frontier) {}
    TextRunnerToken label;
    std::size_t position, decode_count;
    std::optional<TextRunnerToken> frontier;
    std::size_t PayloadBytes() const noexcept override {
      return sizeof(SnapshotState);
    }
  };
  std::size_t SnapshotPayloadBytes(const TextRunnerState&) const override {
    return sizeof(SnapshotState);
  }
  std::unique_ptr<superroc::server::TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    if (control_->snapshot_callback)
      control_->snapshot_callback();
    return std::make_unique<SnapshotState>(RequireFakeState(state));
  }
  void RestoreOrFork(
      TextRunnerState& state,
      const superroc::server::TextRunnerSnapshot& snapshot) const override {
    auto& restored = RequireFakeState(state);
    const auto& saved = dynamic_cast<const SnapshotState&>(snapshot);
    restored.label = saved.label;
    restored.position = saved.position;
    restored.decode_count = saved.decode_count;
    restored.frontier = saved.frontier;
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    const auto started = std::chrono::steady_clock::now();
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value() || token != *fake.frontier) {
      throw std::logic_error("scheduler fake frontier mismatch");
    }
    if (control_->advance_callback)
      control_->advance_callback(fake.label);

    {
      std::unique_lock<std::mutex> lock(control_->mutex);
      if (control_->block_advance_label == fake.label &&
          fake.decode_count == 0 && !control_->advance_gate_entered) {
        control_->advance_gate_entered = true;
        control_->advance_gate_label = fake.label;
        control_->condition.notify_all();
        const bool released = control_->condition.wait_for(
            lock, kTestTimeout, [&] { return control_->release_advance; });
        if (!released) {
          throw std::runtime_error("advance gate timed out");
        }
      }
      if (control_->throw_advance_label == fake.label) {
        control_->advance_threw.store(true, std::memory_order_release);
        if (control_->throw_advance_bad_alloc)
          throw std::bad_alloc();
        if (control_->throw_advance_text.empty())
          throw superroc::sampling::ConstraintLimitError();
        throw std::runtime_error(control_->throw_advance_text);
      }
      control_->events.push_back({
          .kind = EventKind::kAdvance,
          .label = fake.label,
          .index = fake.decode_count,
          .count = 1,
      });
    }

    ++fake.position;
    ++fake.decode_count;
    fake.frontier = token + 1;
    if (fake.label == 1)
      control_->first_request_advance_ns.fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - started)
              .count(),
          std::memory_order_relaxed);
  }

  [[nodiscard]] TextDecodeStep AdvanceThroughGrammar(
      TextRunnerState& state, TextRunnerToken token, std::size_t max_tokens,
      superroc::sampling::SamplerState& sampler) const override {
    Advance(state, token);
    ++control_->grammar_passes;
    TextDecodeStep step;
    const auto proposal = sampler.GrammarDraft(
        {}, std::min(max_tokens, control_->confirmed_tokens));
    for (const auto expected : proposal.tokens) {
      auto selection = SelectNext(state, sampler);
      if (selection.stop || selection.token != expected)
        break;
      Advance(state, selection.token);
      step.selections.push_back(std::move(selection));
    }
    step.draft_rounds = proposal.tokens.empty() ? 0 : 1;
    step.draft_tokens = step.grammar_tokens = proposal.tokens.size();
    step.draft_accepted_tokens = step.grammar_accepted_tokens =
        step.selections.size();
    return step;
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      superroc::sampling::SamplerState& sampler) const override {
    if (!control_->multi_token_decode) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("scheduler fake has no multi-token frontier");
    }
    const std::size_t count =
        std::min(max_tokens, control_->decode_step_tokens);
    fake.step_frontier = fake.frontier;
    fake.step_position = fake.position;
    TextDecodeStep step;
    step.selections.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      auto selection = SelectNext(state, sampler);
      if (selection.stop) {
        step.stop = true;
        break;
      }
      Advance(state, selection.token);
      step.selections.push_back(std::move(selection));
    }
    if (control_->silent_drafter)
      return step;
    step.draft_rounds = 1;
    step.draft_tokens = count + 1;
    step.draft_accepted_tokens = count;
    step.lookup_tokens = count;
    step.lookup_accepted_tokens = count - 1;
    return step;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const superroc::server::TextRunnerDecode> decodes)
      const override {
    if (control_->record_turns) {
      const std::lock_guard<std::mutex> lock(control_->mutex);
      auto& limits = control_->turn_limits.emplace_back();
      for (const auto& d : decodes) {
        limits.push_back(d.max_tokens);
        // A runner may end a request's stored state on a budget that is not
        // capped, so a turn cut short for others has to say so.
        const auto left = control_->turn_token_limit -
                          RequireFakeState(d.state.get()).decode_count;
        Expect(control_->turn_token_limit == 0 ||
                   d.capped == (d.max_tokens < left),
               "a turn is marked as capped when its request goes on");
      }
    }
    auto steps = TextModelRunner::DecodeBatch(decodes);
    const auto width = std::min(control_->actual_batch_width, decodes.size());
    for (auto& step : steps) {
      step.execution_plan = {.kind = width > 1 ? TextExecutionPlanKind::kBatched
                                               : TextExecutionPlanKind::kSerial,
                             .physical_width = width};
    }
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<TextRunnerToken> labels;
    labels.reserve(advances.size());
    for (const auto& advance : advances) {
      labels.push_back(RequireFakeState(advance.state.get()).label);
    }
    {
      const std::lock_guard<std::mutex> lock(control_->mutex);
      control_->advance_batches.push_back(std::move(labels));
    }
    TextModelRunner::AdvanceBatch(advances);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    const auto& fake = RequireFakeState(state);
    if (control_->throw_commit_label == fake.label && fake.decode_count > 0)
      throw std::runtime_error("injected scheduler commit failure");
    return fake.position;
  }

  void PrepareCancellation(TextRunnerState& state) const override {
    auto& fake = RequireFakeState(state);
    if (!control_->rolls_steps_back || !fake.step_frontier)
      return;
    fake.decode_count -= fake.position - fake.step_position;
    fake.position = fake.step_position;
    fake.frontier = std::exchange(fake.step_frontier, std::nullopt);
  }

  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    control_->idle_probes.fetch_add(1, std::memory_order_relaxed);
    control_->condition.notify_all();
    return control_->idle_probe_status.load(std::memory_order_relaxed);
  }

  [[nodiscard]] bool DeviceUsable() const override {
    control_->device_probes.fetch_add(1, std::memory_order_relaxed);
    return control_->device_usable.load(std::memory_order_relaxed);
  }

private:
  std::shared_ptr<FakeControl> control_;
};

std::unique_ptr<TextGenerationScheduler> MakeScheduler(
    const std::shared_ptr<FakeControl>& control, std::size_t capacity,
    TextPrefillPolicy prefill_policy = {},
    TextSchedulerPolicy scheduler_policy = {}) {
  auto runner = std::make_shared<FakeRunner>(control);
  auto pool = std::make_shared<TextRunnerPool>(std::move(runner), capacity);
  return std::make_unique<TextGenerationScheduler>(
      std::move(pool), prefill_policy, scheduler_policy);
}

std::size_t EventIndex(std::span<const Event> events, EventKind kind,
                       TextRunnerToken label, std::size_t occurrence = 0) {
  std::size_t seen = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind == kind && events[index].label == label) {
      if (seen == occurrence) {
        return index;
      }
      ++seen;
    }
  }
  return events.size();
}

std::vector<TextRunnerToken> ExpectedTokens(TextRunnerToken label,
                                            std::size_t count) {
  std::vector<TextRunnerToken> tokens;
  tokens.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens.push_back(label * 100 + static_cast<TextRunnerToken>(index));
  }
  return tokens;
}

TextRequestMetadata ClientMetadata(std::string client_id) {
  return {
      .client_id = std::move(client_id),
      .deadline = std::nullopt,
      .request_start = TextGenerationScheduler::Clock::now(),
  };
}

std::vector<TextRunnerToken> SharedPrompt(std::size_t shared,
                                          TextRunnerToken tail_start,
                                          std::size_t tail) {
  std::vector<TextRunnerToken> prompt{1};
  for (std::size_t index = 1; index < shared; ++index)
    prompt.push_back(1000 + static_cast<TextRunnerToken>(index));
  for (std::size_t index = 0; index < tail; ++index)
    prompt.push_back(tail_start + static_cast<TextRunnerToken>(index));
  return prompt;
}

std::shared_ptr<FakeControl> SharedPrefixControl(bool snapshots) {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->prefill_capacity = 256;
  if (snapshots)
    control->snapshot_callback = [] {};
  return control;
}

void TestConcurrentSharedPrefixesPrefillOnce() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  const auto leader_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(leader_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  // Arrivals while the leader prefills: an identical prompt, one diverging
  // after the shared system prompt, and one sharing too little to wait for.
  auto identical = scheduler->Submit(leader_prompt, 2, 0.0F);
  auto diverging = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  auto unrelated = scheduler->Submit(SharedPrompt(100, 9000, 900), 2, 0.0F);
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = identical.Wait();
  const auto d = diverging.Wait();
  const auto e = unrelated.Wait();
  for (const auto* result : {&a, &b, &d, &e})
    Expect(result->tokens == ExpectedTokens(1, 2),
           "shared-prefix waiting preserves every output");
  Expect(a.prefill_tokens == 1300 && a.shared_prefix_wait_ms == 0.0,
         "the leader prefills its prompt without waiting");
  Expect(b.cached_prompt_tokens == 1299 && b.prefill_tokens == 1 &&
             b.shared_prefix_wait_ms > 0.0,
         "an identical arrival restores the leader's last prefill position");
  Expect(
      d.cached_prompt_tokens == 1200 && d.prefill_tokens == 100 &&
          d.shared_prefix_wait_ms > 0.0,
      "a diverging arrival restores the shared prefix and prefills its tail");
  Expect(e.cached_prompt_tokens == 0 && e.prefill_tokens == 1000 &&
             e.shared_prefix_wait_ms == 0.0,
         "a short shared prefix is prefilled without waiting");
}

// The leader is cancelled while the worker is still inside its first prefill
// chunk, before the follower can be admitted, so the follower never waits.
void TestLeaderCancelledBeforeFollowerIsAdmitted() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  leader.Cancel();
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = follower.Wait();
  Expect(a.cancelled, "the leader is cancelled");
  Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
             b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
         "a follower admitted after its leader's cancellation prefills alone");
}

void TestParkedFollowerSurvivesLeaderCancellation() {
  for (const bool fail_capture : {false, true}) {
    auto control = SharedPrefixControl(true);
    control->block_prefill_label = 1;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        if (!release.try_acquire_for(kTestTimeout))
          throw std::runtime_error("shared snapshot gate timed out");
        if (fail_capture)
          throw std::runtime_error("injected shared snapshot failure");
      }
    };
    auto scheduler = MakeScheduler(control, 2);
    const auto prompt = SharedPrompt(1200, 7000, 100);
    auto leader = scheduler->Submit(prompt, 2, 0.0F);
    control->WaitForPrefill(1);
    auto follower = scheduler->Submit(prompt, 2, 0.0F);
    control->ReleasePrefill();

    // This fresh short prompt has no grid or fallback snapshot at 1299.
    // Only the parked follower asks the leader to capture that boundary.
    const bool capturing = entered.try_acquire_for(kTestTimeout);
    const auto events = control->Events();
    const bool at_shared_boundary =
        !events.empty() && events.back().kind == EventKind::kPrefill &&
        events.back().index + events.back().count == prompt.size() - 1;
    leader.Cancel();
    release.release();
    Expect(capturing && at_shared_boundary,
           "the follower is parked before its leader is cancelled");

    auto completed = std::async(std::launch::async, [&] {
      return std::pair{leader.Wait(), follower.Wait()};
    });
    Expect(completed.wait_for(kTestTimeout) == std::future_status::ready,
           "a parked follower is released after leader cancellation");
    const auto [a, b] = completed.get();
    Expect(a.cancelled && a.tokens.empty(),
           "the leader is cancelled before completing prefill");
    Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
               b.shared_prefix_wait_ms > 0.0 &&
               b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
           "the parked follower completes with exact prompt accounting");
    Expect(b.cached_prompt_tokens == (fail_capture ? 0 : prompt.size() - 1),
           "only a successfully captured shared checkpoint is reused");

    auto next = std::async(std::launch::async, [&] {
      return scheduler->Submit({2, 20, 21}, 2, 0.0F).Wait();
    });
    Expect(next.wait_for(kTestTimeout) == std::future_status::ready,
           "leader cancellation leaves capacity for an independent request");
    const auto next_result = next.get();
    Expect(!next_result.cancelled && next_result.tokens == ExpectedTokens(2, 2),
           "the independent request completes with its own state");
  }
}

void TestSharedPrefixWaitRequiresSnapshots() {
  auto control = SharedPrefixControl(false);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto b = follower.Wait();
  Expect(b.tokens == ExpectedTokens(1, 2) && b.shared_prefix_wait_ms == 0.0 &&
             b.prefill_tokens == prompt.size(),
         "runners without snapshots never park concurrent requests");
}

void TestParkedFollowersReserveVisibleSessions() {
  namespace metrics = superroc::server::detail;
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      if (!release.try_acquire_for(kTestTimeout))
        throw std::runtime_error("shared snapshot gate timed out");
    }
  };
  auto scheduler = MakeScheduler(control, 2);
  const auto processing_before = metrics::RequestsProcessing().load();
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "shared checkpoint capture starts");
  auto third = scheduler->Submit({2, 20}, 2, 0.0F);
  bool exceeded_capacity = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  while (std::chrono::steady_clock::now() < deadline) {
    exceeded_capacity |=
        metrics::RequestsProcessing().load() - processing_before > 2;
    std::this_thread::yield();
  }
  const auto states = scheduler->SessionStates();
  const bool reserved = states.size() == 2 && states[0].processing &&
                        states[1].processing &&
                        states[0].request_id == leader.id() &&
                        states[1].request_id == follower.id();
  const bool queued = third.phase() == TextRequestPhase::kQueued;
  release.release();
  (void)leader.Wait();
  const auto reused = follower.Wait();
  const auto independent = third.Wait();
  Expect(!exceeded_capacity && reserved && queued,
         "parked followers reserve sessions and keep newer arrivals queued");
  Expect(reused.cached_prompt_tokens > 0 &&
             independent.tokens == ExpectedTokens(2, 2),
         "reserved followers resume and then release admission capacity");
}

void TestRetainedHistoryBeatsSharedPrefixWait() {
  auto control = SharedPrefixControl(true);
  auto scheduler = MakeScheduler(control, 3);
  const auto history = SharedPrompt(1200, 7000, 100);
  (void)scheduler->Submit(history, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  // The next turn of the retained conversation shares more with its own
  // checkpoint than with the leader, so it must not wait for the leader.
  auto next_turn = history;
  next_turn.insert(next_turn.end(), {9001, 9002, 9003});
  auto continuation = scheduler->Submit(next_turn, 2, 0.0F);
  control->ReleasePrefill();
  const auto c = continuation.Wait();
  (void)leader.Wait();
  Expect(c.shared_prefix_wait_ms == 0.0 &&
             c.cached_prompt_tokens >= history.size(),
         "a longer retained prefix is reused without waiting");
}

void TestAwaitedCheckpointSurvivesCachePressure() {
  auto control = SharedPrefixControl(true);
  auto scheduler = MakeScheduler(control, 2);
  // Fill every checkpoint record with unrelated conversations, as on a
  // long-running server. Optional copies can no longer be admitted.
  for (TextRunnerToken label = 2; label < 200; ++label)
    (void)scheduler->Submit({label, 1, 2}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 7000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto result = follower.Wait();
  Expect(result.shared_prefix_wait_ms > 0.0 &&
             result.cached_prompt_tokens == 1200 &&
             result.prefill_tokens == 100,
         "a checkpoint peers wait for is retained under cache pressure");
}

void TestFrontierIsCopiedBetweenTurns() {
  auto control = SharedPrefixControl(true);
  std::atomic<std::size_t> copies{0};
  control->snapshot_callback = [&copies] { ++copies; };
  auto scheduler = MakeScheduler(control, 1);
  const auto submit = [&](const std::vector<TextRunnerToken>& prompt) {
    superroc::server::TextRequestMetadata metadata;
    metadata.cache_prefix_tokens = prompt.size() - 1;
    return scheduler->Submit(prompt, 2, 0.0F, {}, false, metadata).Wait();
  };
  // Runs one turn and waits for the copies made in it and behind it.
  const auto turn = [&](const std::vector<TextRunnerToken>& prompt,
                        std::size_t want, std::string_view message) {
    const std::size_t before = copies.load();
    auto result = submit(prompt);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (copies.load() - before < want &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const std::size_t made = copies.load() - before;
    Expect(made == want, std::string(message) + ": " + std::to_string(made) +
                             " copies, not " + std::to_string(want));
    return result;
  };
  const auto go_on = [](std::vector<TextRunnerToken> prompt, const auto& reply,
                        TextRunnerToken tail) {
    prompt.insert(prompt.end(), reply.tokens.begin(), reply.tokens.end());
    prompt.insert(prompt.end(), {tail, tail + 1, tail + 2});
    return prompt;
  };

  const auto first = SharedPrompt(1, 7000, 40);
  // The stable boundary and the whole prompt.
  const auto a = turn(first, 2, "a first turn copies its prompt only");
  const auto second = go_on(first, a, 8000);
  // The state it goes on from as well and, now that this client is seen to go
  // on from there, the state its reply leaves.
  const auto b = turn(second, 4, "the second turn is copied ahead");
  Expect(b.cached_prompt_tokens == second.size() - 3,
         "the second turn goes on from the live state");
  const auto third = go_on(second, b, 9000);
  const auto c = turn(third, 3, "the third turn finds the copy made");
  Expect(c.cached_prompt_tokens == third.size() - 3,
         "the third turn goes on from the live state");
  // Another ending for the third turn starts from the copy made while idle.
  const auto other = go_on(second, b, 9500);
  const auto d = submit(other);
  Expect(d.cached_prompt_tokens == other.size() - 3,
         "the copy made between two turns can be restored");
  // A client that starts anew is not copied ahead.
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  (void)turn(SharedPrompt(1, 5000, 40), 2, "a new conversation is not");
}

void TestIdlePrefillUsesBulkWorkUnit() {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 1, {.decode_active_tokens = 2});

  const auto result = scheduler->Submit({7, 70, 71, 72, 73}, 2, 0.0F).Wait();

  const auto events = control->Events();
  Expect(events.front().kind == EventKind::kPrefill &&
             events.front().label == 7 && events.front().count == 5,
         "decode-idle prefill consumes the complete prompt");
  Expect(result.prefill_chunks == 1 && result.prefill_tokens == 5,
         "decode-idle prefill metrics report one bulk work unit");
  Expect(result.active_decode_prefill_chunks == 0,
         "decode-idle prefill is not counted as active-decode work");
  Expect(result.requested_logical_concurrency == 1 &&
             result.physical_execution_width == 1 &&
             result.execution_plan == "serial-c1",
         "C=1 telemetry reports immediate serial dispatch");
}

void TestRunnerCanSkipUnusedFinalAdvance() {
  auto control = std::make_shared<FakeControl>();
  control->final_token_advance_required = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.tokens == ExpectedTokens(7, 2),
         "skipped final advance preserves emitted tokens");

  std::size_t advances = 0;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kAdvance && event.label == 7) {
      ++advances;
    }
  }
  Expect(advances == 1,
         "runner skips the unused frontier computation after the final token");
}

void TestRunnerCanReuseExactIncrementalText() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.text == "700701",
         "exact incremental pieces form the final response text");
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "exact incremental text avoids duplicate final decoding");
}

// An end of the thought that the thought only quotes is marked in the text, so
// that no reader takes it for the end.
void TestQuotedThoughtEndIsMarked() {
  using superroc::sampling::ThoughtQuotes;
  using superroc::sampling::ThoughtTags;
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  control->output_pieces = {"The `",    "</think>", "` tag.",
                            "</think>", "Use `",    "</think>"};
  auto scheduler = MakeScheduler(control, 1);
  superroc::sampling::SamplingConfig sampling;
  sampling.temperature = 0.0F;
  const auto plain = scheduler->Submit({1, 10}, 6, sampling, {}, true).Wait();
  Expect(plain.text == "The `</think>` tag.</think>Use `</think>",
         "without tags the text is as the model wrote it");
  sampling.thought_tags = std::make_shared<ThoughtTags>(
      ThoughtTags{.start = "<think>", .end = "</think>", .texts = nullptr});
  std::string streamed;
  const auto result = scheduler->Submit({1, 10}, 6, sampling, {}, true)
                          .Wait([&](std::string_view piece) {
                            streamed += piece;
                            return true;
                          });
  Expect(result.text == "The `" + ThoughtQuotes::Marked("</think>") +
                            "` tag.</think>Use `</think>" &&
             streamed == result.text && result.tokens == plain.tokens,
         "the quoted end is marked, the real one and the answer are not");
}

// An armed `--trace` records each finished request under the HTTP request id
// bound where it was submitted: the prompt as the runner decodes it, the
// effective limits and sampling, the cache outcome and the raw output.
void TestGenerationTraceRecordsPromptAndOutput() {
  namespace fs = std::filesystem;
  using superroc::server::Trace;
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);
  (void)scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "an unarmed trace decodes no prompt");

  const auto path =
      fs::temp_directory_path() /
      ("superroc-scheduler-trace-" + std::to_string(::getpid()) + ".jsonl");
  fs::remove(path);
  Expect(!Trace::Open(path.string()).has_value(), "trace file opens");
  superroc::sampling::SamplingConfig sampling;
  sampling.temperature = 0.7F;
  sampling.top_k = 4;
  sampling.seed = 9;
  TextGenerationScheduler::Result result;
  {
    const Trace::RequestScope scope("r42");
    result = scheduler->Submit({7, 8}, 2, sampling).Wait();
  }
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 1,
         "an armed trace decodes the prompt once");
  control->throw_advance_label = 9;
  bool failed = false;
  {
    const Trace::RequestScope scope("r43");
    try {
      (void)scheduler->Submit({9}, 2, sampling).Wait();
    } catch (const std::runtime_error&) {
      failed = true;
    }
  }
  // A reader ends both replies on token four. Pairs end there, whereas
  // a three-token step followed by a capped pair confirms one more token.
  for (std::size_t width : {2U, 3U}) {
    auto c = std::make_shared<FakeControl>();
    c->incremental_text_is_exact = true;
    c->multi_token_decode = c->preview_first_token = true;
    c->decode_step_tokens = width;
    c->output_pieces = {"a", "b", "c", "d", "e"};
    auto paired = MakeScheduler(c, 1);
    TextRequestMetadata metadata;
    metadata.reply_end = [](std::string_view piece) { return piece == "d"; };
    const auto ended = paired->Submit({1}, 5, 0.0F, {}, false, metadata).Wait();
    Expect(ended.reply_ended && ended.completion_tokens == 4,
           "reader ends on the fourth token");
  }
  Trace::Close();
  Expect(failed, "the injected runner failure reaches the consumer");

  std::vector<superroc::json::Value> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      records.push_back(superroc::json::parse(line));
    }
  }
  fs::remove(path);
  Expect(records.size() == 4, "one generation record per request");
  for (std::size_t i = 0; i < records.size(); ++i) {
    Expect(records[i].find("unpublished_selections") &&
               records[i].member_size("unpublished_selections") ==
                   (i == 3 ? 1U : 0U),
           "only selections past the published reply count");
  }
  const auto& record = records.front();
  Expect(record.member_str("event") == "generation" &&
             record.member_str("request") == "r42",
         "the record names the bound HTTP request");
  Expect(record.member_str("prompt") == "7,8",
         "the prompt is recorded as the runner decodes it");
  Expect(!result.text.empty() && record.member_str("output") == result.text,
         "the output is the generated text before transport parsing");
  Expect(record.member_size("max_tokens") == 2 &&
             record.member_size("prompt_tokens") == 2 &&
             record.member_size("generated_tokens") == result.tokens.size(),
         "the record carries the effective limits and counts");
  const auto* recorded_sampling = record.find("sampling");
  Expect(recorded_sampling != nullptr &&
             recorded_sampling->find("temperature")->as_double() == 0.7 &&
             recorded_sampling->member_size("top_k") == 4 &&
             recorded_sampling->member_size("seed") == 9 &&
             !recorded_sampling->find("constrained")->as_bool(),
         "the record carries the effective sampling");
  Expect(record.member_str("cache") == "miss" &&
             record.member_str("finish") == "length" &&
             record.find("error") == nullptr,
         "the record carries the cache outcome and finish");
  const auto& failure = records[1];
  Expect(failure.member_str("request") == "r43" &&
             failure.member_str("prompt") == "9" &&
             failure.member_str("error") == "injected scheduler runner failure",
         "a failed request still records its prompt and the failure");
}

void TestMultiTokenStepsWithoutDrafts() {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = multi;
    control->silent_drafter = true;
    control->decode_step_tokens = 3;
    auto scheduler = MakeScheduler(control, 1);
    const auto result = scheduler->Submit({7}, 8, 0.0F).Wait();
    Expect(result.tokens == ExpectedTokens(7, 8) && result.draft_rounds == 0,
           "silent drafter preserves output and reports no verification");
    Expect(result.multi_token_steps == (multi ? 3U : 0U) &&
               result.multi_token_selections == (multi ? 8U : 0U),
           "only multi-token runner calls count, even without drafts");
  }
}

void TestMultiTokenDecodePublishesDraftMetricsAndDisablesPrefixReuse() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto first = scheduler->Submit({7}, 5, 0.0F).Wait();
  Expect(first.tokens == ExpectedTokens(7, 5),
         "multi-token decode preserves the generated trajectory");
  Expect(first.multi_token_steps == 2 && first.multi_token_selections == 5,
         "a final short step counts once");
  Expect(first.draft_rounds == 2 && first.draft_tokens == 7 &&
             first.draft_accepted_tokens == 5 && first.lookup_tokens == 5 &&
             first.lookup_accepted_tokens == 3,
         "multi-token decode reports accumulated draft statistics");
  Expect(!first.cache_hit,
         "multi-token state starts without continuation reuse");
  control->WaitForInvalidations(1);

  const auto second = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  Expect(second.multi_token_steps == 1 && second.multi_token_selections == 2,
         "the next request starts with fresh step counts");
  Expect(!second.cache_hit,
         "runner-disabled prefix reuse cannot retain speculative state");
}

// A request without a drafter: the text its grammar fixes is confirmed in the
// pass that advances over the token before it, and published in order. The
// space after the colon is what a proposal expects of a reply.
const std::vector<std::string> kGrammarPieces{"{\"", "a", "b", "c",
                                              "\":", " ", "1", "}"};

std::shared_ptr<const superroc::sampling::JsonConstraint> GrammarOfPieces() {
  return superroc::sampling::JsonConstraint::Compile(
      superroc::json::parse(R"({"type":"object","properties":{
        "abc":{"type":"integer","enum":[1]}},"required":["abc"],
        "additionalProperties":false})"),
      true);
}

void TestGrammarTextIsConfirmedWithTheAdvance() {
  const auto run = [](std::size_t confirmed, std::size_t limit,
                      std::string stop = {}, bool constrained = true) {
    auto control = std::make_shared<FakeControl>();
    control->structured_output = true;
    control->confirmed_tokens = confirmed;
    control->incremental_text_is_exact = true;
    control->output_pieces = kGrammarPieces;
    auto scheduler = MakeScheduler(control, 1);
    superroc::sampling::SamplingConfig sampling;
    if (constrained)
      sampling.constraint =
          scheduler->runner().BindConstraint(GrammarOfPieces());
    TextRequestMetadata metadata;
    if (!stop.empty())
      metadata.stop_sequences = {std::move(stop)};
    const auto result =
        scheduler->Submit({1, 10}, limit, sampling, {}, false, metadata).Wait();
    return std::pair{result, control->grammar_passes.load()};
  };
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  const std::size_t whole = kGrammarPieces.size();
  const auto [alone, alone_passes] = run(0, whole);
  const auto [ahead, ahead_passes] = run(3, whole);
  Expect(alone.tokens == ExpectedTokens(1, whole) &&
             ahead.tokens == alone.tokens && ahead.text == alone.text &&
             ahead.text == "{\"abc\": 1}" &&
             ahead.finish_reason == alone.finish_reason,
         "confirmed tokens are the ones plain decoding publishes");
  // The advance over the last token has no budget for more and is not counted:
  // seven passes for eight tokens one at a time. Ahead, a pass takes the token
  // that was drawn and up to three more: `{"` with a, b and c, then `":` with
  // the space, the 1 and the brace.
  Expect(alone_passes == whole - 1 && ahead_passes == 2,
         "one pass carries the pending token and the confirmed ones");
  Expect(alone.draft_tokens == 0 && ahead.grammar_tokens == 6 &&
             ahead.grammar_accepted_tokens == 6 && ahead.draft_tokens == 6 &&
             ahead.draft_accepted_tokens == 6 && ahead.draft_rounds == 2,
         "the text a grammar fixes is counted as its own kind of draft");
  // The budget holds inside a pass.
  const auto limited = run(7, 3).first;
  Expect(limited.tokens == ExpectedTokens(1, 3) &&
             limited.finish_reason == Finish::kLength,
         "a pass never confirms more tokens than the request may produce");
  // A stop sequence that a confirmed token completes ends the request there.
  const auto stopped = run(7, whole, "ab").first;
  Expect(
      stopped.text == "{\"" && stopped.finish_reason == Finish::kStopSequence,
      "a stop sequence inside the confirmed text ends the reply");
  const auto [free, free_passes] = run(7, whole, {}, false);
  Expect(free.tokens == alone.tokens && free_passes == 0,
         "a request without a grammar advances one token at a time");
  // The last token of a reply cut at its limit is not stored either way.
  const auto stored = [](std::size_t confirmed) {
    auto control = std::make_shared<FakeControl>();
    control->structured_output = true;
    control->confirmed_tokens = confirmed;
    control->incremental_text_is_exact = true;
    control->final_token_advance_required = false;
    control->output_pieces = kGrammarPieces;
    auto scheduler = MakeScheduler(control, 1);
    superroc::sampling::SamplingConfig sampling;
    sampling.constraint = scheduler->runner().BindConstraint(GrammarOfPieces());
    const auto result = scheduler->Submit({1, 10}, 5, sampling).Wait();
    Expect(result.tokens == ExpectedTokens(1, 5), "a reply cut at its limit");
    return std::ranges::count_if(control->Events(), [](const auto& event) {
      return event.kind == EventKind::kAdvance && event.label == 1;
    });
  };
  Expect(stored(0) == 4 && stored(7) == 4,
         "confirmed text leaves the last token of a cut reply out too");
}

void TestRequestTotalsDoNotNeedAConsumer() {
  namespace metrics = superroc::server::detail;
  const auto wait_terminal =
      [](const TextGenerationScheduler::Request& request) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (request.phase() != TextRequestPhase::kTerminal) {
          Expect(std::chrono::steady_clock::now() < deadline,
                 "request reaches terminal without a consumer");
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      };
  {
    auto control = std::make_shared<FakeControl>();
    auto scheduler = MakeScheduler(control, 1);
    superroc::server::RecordServerMetrics(
        scheduler->Submit({1, 10}, 1, 0.0F).Wait());
    const auto cached_before = metrics::TotalCachedPromptTokens().load();
    // Never waited on, like a stream whose first write fails.
    auto abandoned = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    wait_terminal(abandoned);
    Expect(metrics::TotalCachedPromptTokens().load() - cached_before == 3,
           "a finished request counts before anyone reads it");
    abandoned = {};
    const auto consumed = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F).Wait();
    superroc::server::RecordServerMetrics(consumed);
    Expect(metrics::TotalCachedPromptTokens().load() - cached_before ==
               3 + consumed.cached_prompt_tokens,
           "reading the result does not count it again");
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->incremental_prefill = false;
    control->multi_token_decode = true;
    control->prefix_reuse = false;
    auto scheduler = MakeScheduler(control, 1);
    const auto rounds_before = metrics::TotalDraftRounds().load();
    const auto drafts_before = metrics::TotalDraftTokens().load();
    const auto accepted_before = metrics::TotalDraftAcceptedTokens().load();
    auto request = scheduler->Submit({7}, 5, 0.0F);
    wait_terminal(request);
    Expect(
        metrics::TotalDraftRounds().load() - rounds_before == 2 &&
            metrics::TotalDraftTokens().load() - drafts_before == 7 &&
            metrics::TotalDraftAcceptedTokens().load() - accepted_before == 5,
        "draft totals count at completion");
  }
}

void TestWarmupIsNotCountedInRequestMetrics() {
  namespace metrics = superroc::server::detail;
  superroc::server::TextRequestMetadata warmup;
  warmup.client_id = "warmup";
  warmup.cache_prompt = false;
  warmup.warmup = true;
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  auto scheduler = MakeScheduler(control, 1);
  const auto rounds_before = metrics::TotalDraftRounds().load();
  const auto drafts_before = metrics::TotalDraftTokens().load();
  const auto warmed = scheduler->Submit({7}, 5, 0.0F, {}, false, warmup).Wait();
  Expect(warmed.tokens.size() == 5 && warmed.draft_rounds == 2 &&
             warmed.draft_tokens == 7,
         "a warm-up generates and reports like any request");
  Expect(metrics::TotalDraftRounds().load() == rounds_before &&
             metrics::TotalDraftTokens().load() == drafts_before,
         "a warm-up is not counted in the request totals");
  // The same request without the mark counts, as
  // TestRequestTotalsDoNotNeedAConsumer pins.
  (void)scheduler->Submit({7}, 5, 0.0F).Wait();
  Expect(metrics::TotalDraftRounds().load() - rounds_before == 2 &&
             metrics::TotalDraftTokens().load() - drafts_before == 7,
         "a client request after the warm-up is counted");

  // A finished request leaves its state for the conversation to continue
  // from; a warm-up leaves nothing.
  for (const bool mark : {false, true}) {
    auto retained = MakeScheduler(std::make_shared<FakeControl>(), 1);
    superroc::server::TextRequestMetadata first;
    first.warmup = mark;
    std::vector<TextRunnerToken> prompt{1, 10, 11, 12};
    const auto opened =
        retained->Submit(prompt, 3, 0.0F, {}, false, first).Wait();
    Expect(opened.tokens == ExpectedTokens(1, 3),
           "the first request generates its tokens");
    prompt.insert(prompt.end(), opened.tokens.begin(), opened.tokens.end());
    const auto next = retained->Submit(prompt, 2, 0.0F).Wait();
    Expect(next.tokens.size() == 2, "the continuation generates");
    Expect(
        mark ? next.cached_prompt_tokens == 0 : next.cached_prompt_tokens > 0,
        mark ? "a warm-up leaves no state to continue from"
             : "an ordinary request leaves its state to continue from");
  }

  // The same holds when the request is cancelled while it generates: an
  // ordinary request keeps what it reached, a warm-up keeps nothing.
  for (const bool mark : {false, true}) {
    auto blocked = std::make_shared<FakeControl>();
    blocked->snapshot_callback = [] {};
    blocked->block_advance_label = 1;
    auto retained = MakeScheduler(blocked, 1);
    superroc::server::TextRequestMetadata first;
    first.warmup = mark;
    const std::vector<TextRunnerToken> prompt{1, 10, 11, 12};
    auto opened = retained->Submit(prompt, 3, 0.0F, {}, false, first);
    blocked->WaitForAdvance(1);
    opened.Cancel();
    blocked->ReleaseAdvance();
    Expect(opened.Wait().cancelled, "the request is cancelled");
    std::vector<TextRunnerToken> longer = prompt;
    longer.push_back(13);
    const auto next = retained->Submit(longer, 2, 0.0F).Wait();
    Expect(
        mark ? next.cached_prompt_tokens == 0 : next.cached_prompt_tokens > 0,
        mark ? "a cancelled warm-up leaves no state"
             : "a cancelled request leaves the prompt it prefilled");
  }
}

void TestMultiTokenRunnerCanSwitchToBatchedExecution() {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F);
  control->WaitForPrefill(1);
  auto request_b = scheduler->Submit({2, 20}, 4, 0.0F);
  control->ReleasePrefill();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 4) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "batched speculative-capable requests preserve both trajectories");
  Expect(result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "speculative-capable requests can use the physical W2 plan");
  Expect(result_a.draft_rounds == 0 && result_b.draft_rounds == 0 &&
             result_a.draft_tokens == 0 && result_b.draft_tokens == 0,
         "target batching bypasses per-request draft steps");
  Expect(control->batch_preparations.load(std::memory_order_relaxed) >= 2,
         "both resident states are prepared before target batching");
}

void TestBatchFailureIsolation() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->throw_advance_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto failed = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto healthy = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    bool threw = false;
    try {
      (void)failed.Wait();
    } catch (const std::exception&) {
      threw = true;
    }
    Expect(threw, "failed batch member reports its error");
    const auto result = healthy.Wait();
    Expect(result.tokens == ExpectedTokens(2, 12),
           "a failing batch member must not fail or corrupt a healthy peer");
  }
}

void TestBatchedCompletionFailureIsIsolated() {
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  control->throw_commit_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  // The first request ends while its longer peer is still decoding, so its
  // completion (and the failing commit) runs inside a batched decode step.
  auto failed = scheduler->Submit({1}, 3, 0.0F);
  control->WaitForPrefill(1);
  auto healthy = scheduler->Submit({2}, 8, 0.0F);
  control->ReleasePrefill();
  bool threw = false;
  try {
    (void)failed.Wait();
  } catch (const std::exception&) {
    threw = true;
  }
  Expect(threw, "a batched request whose completion fails reports it");
  const auto result = healthy.Wait();
  Expect(result.tokens == ExpectedTokens(2, 8),
         "a peer finishes normally after a batched completion failure");

  bool batched = false;
  for (const auto& labels : control->AdvanceBatches()) {
    batched = batched || labels == std::vector<TextRunnerToken>({1, 2}) ||
              labels == std::vector<TextRunnerToken>({2, 1});
  }
  Expect(batched, "both requests decoded together in one batched step");

  auto next = std::async(std::launch::async, [&] {
    return scheduler->Submit({3}, 4, 0.0F).Wait();
  });
  Expect(next.wait_for(kTestTimeout) == std::future_status::ready,
         "the scheduler keeps serving after a batched completion failure");
  Expect(next.get().tokens == ExpectedTokens(3, 4),
         "a later request completes with its full token count");
}

void TestBatchDeviceLossFailsSuccessfulPeers() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    // A later failed lane must be classified before the earlier successful
    // lane commits and releases its state on the same unusable context.
    control->throw_advance_label = 2;
    control->device_usable = false;
    auto scheduler = MakeScheduler(control, 2);
    // AR gives the first decoder one advance before admitting the peer;
    // multi-token batching assembles the initial cohort before decoding.
    const std::size_t max_tokens = speculative ? 1 : 2;
    auto first = scheduler->Submit({1}, max_tokens, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, max_tokens, 0.0F);
    control->ReleasePrefill();
    for (auto* request : {&first, &second}) {
      bool lost = false;
      try {
        (void)request->Wait();
      } catch (const TextGenerationError& error) {
        lost = error.code() == TextGenerationErrorCode::kDeviceLost;
      }
      Expect(lost,
             "device loss fails the entire batch before committing peers");
    }
    Expect(control->device_probes == 1 && scheduler->device_lost(),
           "batch loss probes once and remains sticky");
  }
}

void TestSingleFailureIsClassifiedBeforeTheStopCheck() {
  // A decode that throws while its client has just cancelled must probe the
  // device before the cancellation path runs: Cancel() resets state on the
  // context that just failed, and the device-loss probe in ClassifyFailure
  // is the only thing that can notice the loss.
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 1;
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 1);
  auto request = scheduler->Submit({1}, 3, 0.0F, [&control] {
    return control->advance_threw.load(std::memory_order_acquire);
  });
  bool loss_reported = false;
  try {
    (void)request.Wait();
  } catch (const TextGenerationError& error) {
    loss_reported = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(loss_reported,
         "a decode that failed on an unusable device reports device loss");
  Expect(control->device_probes.load(std::memory_order_relaxed) >= 1 &&
             scheduler->device_lost(),
         "the failing decode probes the device and marks the loss");
}

void TestModelOwnedBatchMetrics() {
  for (const std::size_t actual_width : {1U, 2U}) {
    namespace metrics = superroc::server::detail;
    const auto prompt_before = metrics::TotalPromptTokens().load();
    const auto generated_before = metrics::TotalGenTokens().load();
    const auto rounds_before = metrics::TotalDraftRounds().load();
    const auto lookup_before = metrics::TotalLookupTokens().load();
    const auto kept_before = metrics::TotalLookupAcceptedTokens().load();
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    control->actual_batch_width = actual_width;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto first = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    for (const auto& result : {first.Wait(), second.Wait()}) {
      Expect(
          result.physical_execution_width == actual_width &&
              result.execution_plan ==
                  (actual_width == 1 ? "serial-fallback" : "batched-w2"),
          "scheduler reports the runner's actual subgroup or serial execution");
      Expect(result.draft_rounds == 4 && result.lookup_tokens == 12 &&
                 result.lookup_accepted_tokens == 8,
             "each batched request reports its own rounds and copies");
      Expect(result.token_metrics_recorded, "scheduled tokens counted live");
      superroc::server::RecordServerMetrics(result);
    }
    Expect(metrics::TotalPromptTokens().load() - prompt_before == 2 &&
               metrics::TotalGenTokens().load() - generated_before == 24 &&
               metrics::TotalDraftRounds().load() - rounds_before == 8 &&
               metrics::TotalLookupTokens().load() - lookup_before == 24 &&
               metrics::TotalLookupAcceptedTokens().load() - kept_before == 16,
           "speculative batches and HTTP completion count each token once");
  }
}

void TestMultiResidentPrefillUsesBoundedWorkUnits() {
  for (const auto capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 3;
    auto scheduler =
        MakeScheduler(control, capacity, {.decode_active_tokens = 2});
    const auto result =
        scheduler->Submit({7, 70, 71, 72, 73, 74, 75}, 2, 0.0F).Wait();
    std::vector<std::size_t> chunks;
    for (const auto& event : control->Events()) {
      if (event.kind == EventKind::kPrefill && event.label == 7)
        chunks.push_back(event.count);
    }
    Expect(chunks == std::vector<std::size_t>({3, 3, 1}),
           "idle prefill uses model geometry regardless of spare slots");
    Expect(
        result.prefill_chunks == 3 && result.active_decode_prefill_chunks == 0,
        "model-sized work units still yield for admission and cancellation");
  }
}

void TestArrivalDoesNotWaitForAnotherLongChunk() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = speculative;
    control->prefill_capacity = 4;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
    auto long_request = scheduler->Submit(
        {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 4, 0.0F);
    control->WaitForPrefill(1);
    auto short_request = scheduler->Submit({2}, 1, 0.0F);
    control->ReleasePrefill();
    Expect(short_request.Wait().tokens == ExpectedTokens(2, 1),
           "the arrival produces its independent first token");
    Expect(long_request.Wait().tokens == ExpectedTokens(1, 4),
           "the interrupted prefill retains its trajectory");
    const auto events = control->Events();
    const auto second_long = EventIndex(events, EventKind::kPrefill, 1, 1);
    Expect(EventIndex(events, EventKind::kPrefill, 2) < second_long,
           "a newcomer prefills before another chunk of the previous request");
    Expect(EventIndex(events, EventKind::kAdvance, 2) < second_long,
           "a ready short request does not wait to batch with a distant peer");
  }
}

/// Sets a switch for one scheduler and puts the old value back.
class ScopedSwitch {
public:
  ScopedSwitch(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name))
      old_ = old;
    ::setenv(name, value, 1);
  }
  ~ScopedSwitch() {
    if (old_)
      ::setenv(name_, old_->c_str(), 1);
    else
      ::unsetenv(name_);
  }
  ScopedSwitch(const ScopedSwitch&) = delete;
  ScopedSwitch& operator=(const ScopedSwitch&) = delete;

private:
  const char* name_;
  std::optional<std::string> old_;
};

// Nobody waits when the long prompt starts, yet the request that arrives
// during its first step must not wait for all of it.
void TestLonePromptLeavesRoomForArrivals() {
  const std::vector<TextRunnerToken> prompt = [] {
    std::vector<TextRunnerToken> tokens(25, 10);
    tokens.front() = 1;
    return tokens;
  }();
  const auto steps = [&](std::size_t capacity, bool arrival) {
    auto control = std::make_shared<FakeControl>();
    control->shared_prefill_step = 8;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, capacity);
    auto lone = scheduler->Submit(prompt, 2, 0.0F);
    control->WaitForPrefill(1);
    std::optional<TextGenerationScheduler::Request> peer;
    if (arrival)
      peer.emplace(scheduler->Submit({2}, 1, 0.0F));
    control->ReleasePrefill();
    if (peer)
      Expect(peer->Wait().tokens == ExpectedTokens(2, 1),
             "the arrival gets its own reply");
    Expect(lone.Wait().tokens == ExpectedTokens(1, 2),
           "a prompt read in shared steps keeps its reply");
    return control->Events();
  };
  const auto counts = [](const std::vector<Event>& events) {
    std::vector<std::size_t> found;
    for (const auto& event : events)
      if (event.kind == EventKind::kPrefill && event.label == 1)
        found.push_back(event.count);
    return found;
  };
  const auto shared = steps(2, true);
  Expect(EventIndex(shared, EventKind::kAdvance, 2) <
             EventIndex(shared, EventKind::kPrefill, 1, 1),
         "the arrival is answered before the long prompt's second step");
  Expect(counts(steps(2, false)) == std::vector<std::size_t>{8, 8, 9},
         "a remainder just over the step is not split");
  Expect(counts(steps(1, false)) == std::vector<std::size_t>{25},
         "a server with one session reads the prompt in the runner's steps");
  const ScopedSwitch off("SUPERROC_SHARED_PREFILL_STEP", "0");
  Expect(counts(steps(2, false)) == std::vector<std::size_t>{25},
         "the switch gives the step back to the runner");
}

void TestLongPrefillsKeepWideFairTurns() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit(
      {2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}, 2, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2),
         "interleaved prefills preserve both outputs");
  const auto events = control->Events();
  const auto a = EventIndex(events, EventKind::kPrefill, 1, 1);
  const auto b = EventIndex(events, EventKind::kPrefill, 2);
  const auto next_b = EventIndex(events, EventKind::kPrefill, 2, 1);
  Expect(b < a && a < next_b,
         "the newcomer gets one turn, then the older prefill progresses");
  Expect(
      events[a].count == 4 && events[b].count == 4 && events[next_b].count == 4,
      "long waiting prefills keep wide chunks before any decoder is ready");
}

void TestShortArrivalBehindWaitingPrefill() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 3, {.decode_active_tokens = 2});
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26}, 2, 0.0F);
  auto short_request = scheduler->Submit({3}, 1, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2) &&
             short_request.Wait().tokens == ExpectedTokens(3, 1),
         "three independent requests preserve their outputs");
  const auto events = control->Events();
  const auto second_start = EventIndex(events, EventKind::kPrefill, 2);
  Expect(events[second_start].count == 2,
         "a long peer gets bounded work ahead of a waiting short request");
  Expect(second_start < EventIndex(events, EventKind::kPrefill, 3) &&
             EventIndex(events, EventKind::kAdvance, 3) <
                 EventIndex(events, EventKind::kPrefill, 1, 1),
         "the short newcomer gets its first token without repeating the round");
}

void TestDecodeActivePrefillIsBounded(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens),
         "active decoder preserves its isolated trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "chunked prefill preserves the new request trajectory");

  const auto events = control->Events();
  std::size_t previous_b_prefill = events.size();
  std::size_t b_prefill_chunks = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 2) {
      continue;
    }
    Expect(events[index].count <= 2,
           "active-decode prefill respects its token budget");
    if (previous_b_prefill != events.size()) {
      bool a_advanced = false;
      for (std::size_t between = previous_b_prefill + 1; between < index;
           ++between) {
        a_advanced =
            a_advanced || (events[between].kind == EventKind::kAdvance &&
                           events[between].label == 1);
      }
      Expect(a_advanced, "an active decoder advances between prefill chunks");
    }
    previous_b_prefill = index;
    ++b_prefill_chunks;
  }
  Expect(b_prefill_chunks == 4,
         "long active-decode prompt is split into bounded chunks");
  Expect(result_b.prefill_chunks == 4 && result_b.prefill_tokens == 7 &&
             result_b.active_decode_prefill_chunks == 4 &&
             result_b.max_prefill_chunk_tokens == 2 &&
             result_b.max_consecutive_active_prefill_chunks == 1,
         "chunk metrics capture the selected active-decode policy");
}

void TestColdSharedPrefill() {
  const auto value = [](const char* key) {
    const char* s = std::getenv(key);
    return s ? std::string_view(s) : std::string_view{};
  };
  const bool enabled = value("SUPERROC_SHARED_PREFILL") == "2";
  if (value("SUPERROC_MIXED_PREFILL") == "1" ||
      value("SUPERROC_SHORT_STREAM_FIRST") == "1")
    return;
  auto run = [&](bool cached, bool buffered, bool supported, bool over) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = control->batched_multi_token_decode = true;
    control->supports_batched_advance = control->preview_first_token = true;
    control->shared_prefill = supported;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 4);
    auto submit = [&](TextRunnerToken label, std::size_t count, bool stream) {
      TextRequestMetadata meta;
      meta.cache_prompt = cached;
      return scheduler->Submit(std::vector<TextRunnerToken>(count, label), 5,
                               0.0F, {}, stream, std::move(meta));
    };
    auto first = submit(1, 32, true);
    control->WaitForPrefill(1);
    auto second = submit(2, 40, true);
    auto third = submit(3, over ? 56 : 55, true);
    auto last = submit(4, 45, !buffered);
    control->ReleasePrefill();
    auto wait = [](auto& req, TextRunnerToken label, std::size_t n) {
      const auto result = req.Wait([](std::string_view) { return true; });
      Expect(result.tokens == ExpectedTokens(label, 5) &&
                 result.prefill_tokens == n && result.prefill_chunks == 1,
             "shared prompt accounting and token isolation");
    };
    wait(first, 1, 32);
    wait(second, 2, 40);
    wait(third, 3, over ? 56 : 55);
    wait(last, 4, 45);
    const auto expected =
        enabled && !cached && !buffered && supported && !over ? 2U : 0U;
    Expect(control->shared_width.load() == expected,
           "cold streams share a bounded pass only when eligible");
  };
  run(false, false, true, false);  // 40 + 55 = 95 rows can share.
  run(false, false, true, true);   // 40 + 56 = 96 rows run separately.
  run(false, false, false, false);
  run(true, false, true, false);
  run(false, true, true, false);
}

// --request-timeout-ms gives every request a deadline. That limit must not
// cost the server its shared prompt passes; a caller's own deadline still
// keeps a request in a pass of its own.
void TestServerTimeoutKeepsSharedPrefill() {
  const ScopedSwitch shared("SUPERROC_SHARED_PREFILL", "2");
  const ScopedSwitch mixed("SUPERROC_MIXED_PREFILL", "0");
  const ScopedSwitch first_stream("SUPERROC_SHORT_STREAM_FIRST", "0");
  const auto width = [](std::chrono::milliseconds server_limit,
                        bool caller_deadline) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = control->batched_multi_token_decode = true;
    control->supports_batched_advance = control->preview_first_token = true;
    control->shared_prefill = true;
    control->block_prefill_label = 1;
    auto scheduler =
        MakeScheduler(control, 4, {}, {.request_timeout = server_limit});
    const auto submit = [&](TextRunnerToken label) {
      TextRequestMetadata meta;
      meta.cache_prompt = false;
      if (caller_deadline)
        meta.deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
      return scheduler->Submit(std::vector<TextRunnerToken>(40, label), 5, 0.0F,
                               {}, true, std::move(meta));
    };
    std::vector<TextGenerationScheduler::Request> requests;
    requests.push_back(submit(1));
    control->WaitForPrefill(1);
    for (TextRunnerToken label = 2; label <= 4; ++label)
      requests.push_back(submit(label));
    control->ReleasePrefill();
    for (std::size_t i = 0; i < requests.size(); ++i)
      Expect(requests[i].Wait([](std::string_view) { return true; }).tokens ==
                 ExpectedTokens(static_cast<TextRunnerToken>(i + 1), 5),
             "a time limit does not change a reply");
    return control->shared_width.load();
  };
  Expect(width(std::chrono::milliseconds{0}, false) == 2,
         "cold streams share a prompt pass");
  Expect(width(std::chrono::hours{1}, false) == 2,
         "the server's own time limit keeps the shared prompt pass");
  Expect(width(std::chrono::milliseconds{0}, true) == 0,
         "a caller's deadline keeps the request in its own pass");
}

// Block the first prefill until all peers are queued. Inspect actual runner
// calls instead of timing token callbacks or relying on a client race.
void TestColdAdmissionTurns() {
  auto flag = [](const char* key, std::string_view expected = "1") {
    const auto* value = std::getenv(key);
    return value && std::string_view(value) == expected;
  };
  if (flag("SUPERROC_MIXED_PREFILL") || flag("SUPERROC_SHORT_STREAM_FIRST") ||
      flag("SUPERROC_STREAM_DOUBLE"))
    return;
  const auto run = [&](bool mixed, bool preview = false) {
    auto c = std::make_shared<FakeControl>();
    c->multi_token_decode = c->batched_multi_token_decode = true;
    c->supports_batched_advance = c->record_turns = c->shared_prefill = true;
    c->call_prompt_logits_hook = c->preview_first_token = preview;
    c->actual_batch_width = 8;
    c->turn_token_limit = 12;
    c->block_prefill_label = 1;
    auto scheduler =
        MakeScheduler(c, 8, {}, {.max_pending_requests_per_client = 8});
    const std::size_t lengths[] = {32, 40, 50, 42, 36, 38, 44, 43};
    std::vector<TextGenerationScheduler::Request> requests;
    for (std::size_t i = 0; i < (mixed ? 3U : 8U); ++i) {
      TextRequestMetadata meta;
      meta.cache_prompt = false;
      requests.push_back(
          scheduler->Submit(std::vector<TextRunnerToken>(lengths[i], i + 1), 12,
                            0.0F, {}, !mixed || i < 2, std::move(meta)));
      if (!i)
        c->WaitForPrefill(1);
    }
    c->ReleasePrefill();
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto result = requests[i].Wait([](std::string_view) { return true; });
      Expect(result.tokens == ExpectedTokens(i + 1, 12) &&
                 result.prefill_tokens == lengths[i],
             "admission must preserve each stream and worker trajectory");
    }
    const std::lock_guard<std::mutex> lock(c->mutex);
    if (mixed) {
      Expect(c->shared_labels.empty(), "workers cannot enter shared prefill");
      const auto cap = flag("SUPERROC_MIXED_FAIR") ? 2U : 12U;
      Expect(c->turn_limits.size() >= 2 &&
                 c->turn_limits[0] == std::vector<std::size_t>({cap, cap}) &&
                 c->turn_limits[1].size() == 3 &&
                 std::all_of(c->turn_limits[1].begin(), c->turn_limits[1].end(),
                             [](auto n) { return n > 2; }),
             "a waiting worker bounds just the pending two-chat decode turn");
    } else if (flag("SUPERROC_SHARED_PREFILL", "2") &&
               flag("SUPERROC_BATCH_START_PAIR") &&
               flag("SUPERROC_STREAM_RAMP") &&
               flag("SUPERROC_STREAM_ADMISSION_CAP", "2")) {
      const auto expected =
          flag("SUPERROC_SECOND_SOLO")
              ? std::vector<TextRunnerToken>{3, 4, 5, 6, 7, 8}
              : std::vector<TextRunnerToken>{2, 3, 4, 5, 6, 7};
      const bool hooks = preview && flag("SUPERROC_PAIR_PREVIEW") &&
                         !flag("SUPERROC_EARLY_FIRST_TOKEN", "0") &&
                         flag("SUPERROC_SHARED_REFRESH");
      Expect(c->shared_hooks == (hooks ? expected.size() : 0U),
             "each eligible prompt must publish exactly one target preview");
      Expect(c->shared_labels == expected,
             "second-solo moves all three FIFO pairs back exactly one slot");
      if (flag("SUPERROC_SECOND_SOLO")) {
        const bool shorten =
            preview && !flag("SUPERROC_EARLY_FIRST_TOKEN", "0") &&
            flag("SUPERROC_SHARED_REFRESH") && flag("SUPERROC_PAIR_RAMP");
        const auto limit = shorten ? 1U : 2U;
        const bool fold = shorten && !flag("SUPERROC_TRI129") &&
                          flag("SUPERROC_OPEN_PAIR") &&
                          flag("SUPERROC_PAIR_FOLD129");
        Expect(!c->turn_limits.empty() &&
                   c->turn_limits.front() ==
                       std::vector<std::size_t>(fold ? 4 : 2, limit),
               "only four eligible previews may share the opening turn");
      }
    }
  };
  run(false);
  run(true);
  if (flag("SUPERROC_SECOND_SOLO") && flag("SUPERROC_BATCH_START_PAIR"))
    run(false, true);
}

// The first request is already inside prefill as the other seven are
// admitted. Assert turn widths directly so no host timing assumption is
// needed. Both triples must fit before the earliest one can start.
void TestColdTripleAdmission() {
  const auto flag = [](const char* key, std::string_view expected = "1") {
    const auto* value = std::getenv(key);
    return value && std::string_view(value) == expected;
  };
  if (!flag("SUPERROC_TRI129") || !flag("SUPERROC_OPEN_PAIR") ||
      !flag("SUPERROC_SHARED_REFRESH") || !flag("SUPERROC_PAIR_RAMP") ||
      !flag("SUPERROC_STREAM_RAMP") || !flag("SUPERROC_BATCH_START_PAIR") ||
      !flag("SUPERROC_SECOND_SOLO") || !flag("SUPERROC_SHARED_PREFILL", "2") ||
      !flag("SUPERROC_STREAM_ADMISSION_CAP", "2") ||
      flag("SUPERROC_MIXED_PREFILL") || flag("SUPERROC_SHORT_STREAM_FIRST") ||
      flag("SUPERROC_STREAM_DOUBLE"))
    return;

  const auto run = [&](std::size_t last, std::size_t budget, bool triple) {
    auto c = std::make_shared<FakeControl>();
    c->multi_token_decode = c->batched_multi_token_decode = true;
    c->supports_batched_advance = c->record_turns = c->shared_prefill = true;
    c->call_prompt_logits_hook = c->preview_first_token = true;
    c->actual_batch_width = 8;
    c->turn_token_limit = 12;
    c->block_prefill_label = 1;
    auto scheduler = MakeScheduler(c, 8, {.decode_active_tokens = budget},
                                   {.max_pending_requests_per_client = 8});
    const std::size_t lengths[] = {32, 40, 43, 42, 42, 43, 42, last};
    std::vector<TextGenerationScheduler::Request> requests;
    for (std::size_t i = 0; i < 8; ++i) {
      TextRequestMetadata meta;
      meta.cache_prompt = false;
      requests.push_back(
          scheduler->Submit(std::vector<TextRunnerToken>(lengths[i], i + 1), 12,
                            0.0F, {}, true, std::move(meta)));
      if (!i)
        c->WaitForPrefill(1);
    }
    c->ReleasePrefill();
    for (std::size_t i = 0; i < 8; ++i) {
      const auto result =
          requests[i].Wait([](std::string_view) { return true; });
      Expect(result.tokens == ExpectedTokens(i + 1, 12) &&
                 result.prefill_tokens == lengths[i] &&
                 result.prefill_chunks == 1,
             "triple admission preserves each response and prompt accounting");
    }
    const std::lock_guard<std::mutex> lock(c->mutex);
    Expect(c->shared_labels == std::vector<TextRunnerToken>({3, 4, 5, 6, 7, 8}),
           "shared admissions retain FIFO order");
    const auto widths = !triple ? std::vector<std::size_t>{2, 4, 6, 8}
                        : flag("SUPERROC_BLEND129")
                            ? std::vector<std::size_t>{5, 8}
                            : std::vector<std::size_t>{2, 5, 8};
    Expect(c->turn_limits.size() >= widths.size(), "all active groups decode");
    for (std::size_t i = 0; i < widths.size(); ++i)
      Expect(c->turn_limits[i].size() == widths[i],
             "triple admission checks both row bounds before joining");
  };
  run(42, 127, true);
  run(43, 512, false);  // Last group has 128 rows.
  run(42, 126, false);  // Both groups exceed the active chunk budget.
}

void TestWorkerPrefillPair() {
  auto enabled = [](const char* key, std::string_view expected = "1") {
    const auto* value = std::getenv(key);
    return value && std::string_view(value) == expected;
  };
  if (enabled("SUPERROC_MIXED_PREFILL") ||
      enabled("SUPERROC_SHORT_STREAM_FIRST"))
    return;
  const bool pair = enabled("SUPERROC_WORKER_PAIR") &&
                    enabled("SUPERROC_SHARED_PREFILL", "2");
  auto run = [&](bool plain, std::size_t length, std::size_t budget,
                 bool cache) {
    auto c = std::make_shared<FakeControl>();
    c->multi_token_decode = c->batched_multi_token_decode = true;
    c->supports_batched_advance = c->record_turns = c->shared_prefill = true;
    c->block_prefill_label = 1;
    auto scheduler = MakeScheduler(c, 4);
    TextRequestMetadata stream;
    stream.cache_prompt = false;
    auto chat = scheduler->Submit(std::vector<TextRunnerToken>(37, 1), 12, 0.0F,
                                  {}, true, std::move(stream));
    c->WaitForPrefill(1);
    auto worker = [&](TextRunnerToken label, std::size_t n, bool eligible) {
      TextRequestMetadata meta;
      meta.cache_prompt = cache;
      meta.prompt_context = std::make_shared<FakeWorkerContext>(eligible);
      return scheduler->Submit(std::vector<TextRunnerToken>(n, label), budget,
                               0.0F, {}, false, std::move(meta));
    };
    auto a = worker(2, 40, true);
    auto b = worker(3, length, plain);
    c->ReleasePrefill();
    const auto first = chat.Wait([](std::string_view) { return true; });
    const auto left = a.Wait();
    const auto right = b.Wait();
    Expect(first.tokens == ExpectedTokens(1, 12) &&
               left.tokens == ExpectedTokens(2, budget) &&
               right.tokens == ExpectedTokens(3, budget) &&
               left.prefill_tokens == 40 && right.prefill_tokens == length,
           "worker prefill preserves chat, worker trajectories and accounting");
    const std::lock_guard<std::mutex> lock(c->mutex);
    const bool allowed =
        pair && plain && length + 40 < 96 && budget <= 32 && !cache;
    Expect(c->shared_labels == (allowed ? std::vector<TextRunnerToken>{2, 3}
                                        : std::vector<TextRunnerToken>{}),
           "worker pairing requires two compatible cold worker contexts");
  };
  run(true, 55, 32, false);
  run(false, 55, 32, false);
  run(true, 56, 32, false);
  run(true, 55, 33, false);
  run(true, 55, 32, true);
}

void TestMixedPrefillTurns() {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->batched_multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto scheduler =
      MakeScheduler(control, 6, {}, {.max_pending_requests_per_client = 6});
  auto a = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto b = scheduler->Submit({2}, 2, 0.0F);
  auto c = scheduler->Submit({3}, 2, 0.0F);
  auto d = scheduler->Submit({4}, 2, 0.0F);
  auto e = scheduler->Submit({5}, 2, 0.0F, {}, true);
  auto f = scheduler->Submit({6}, 2, 0.0F, {}, true);
  control->ReleasePrefill();
  auto accept = [](std::string_view) { return true; };
  Expect(a.Wait().tokens == ExpectedTokens(1, 2) &&
             b.Wait().tokens == ExpectedTokens(2, 2) &&
             c.Wait().tokens == ExpectedTokens(3, 2) &&
             d.Wait().tokens == ExpectedTokens(4, 2) &&
             e.Wait(accept).tokens == ExpectedTokens(5, 2) &&
             f.Wait(accept).tokens == ExpectedTokens(6, 2),
         "mixed queue retains all six trajectories");
  std::vector<int> order;
  for (const auto& event : control->Events())
    if (event.kind == EventKind::kPrefill)
      order.push_back(event.label);
  auto enabled = [](const char* name) {
    const auto* value = std::getenv(name);
    return value && std::string_view(value) == "1";
  };
  if (enabled("SUPERROC_SHORT_STREAM_FIRST"))
    return;
  const auto expected = enabled("SUPERROC_MIXED_PREFILL")
                            ? std::vector<int>{1, 5, 2, 3, 6, 4}
                            : std::vector<int>{1, 2, 3, 4, 5, 6};
  Expect(order == expected,
         "short prefill turns retain FIFO within each class");
}

void TestShortStreamPassesAreBounded() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  auto first = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForAdvance(1);
  auto buffered = scheduler->Submit({2}, 2, 0.0F);
  auto a = scheduler->Submit({3}, 2, 0.0F, {}, true);
  auto b = scheduler->Submit({4}, 2, 0.0F, {}, true);
  auto c = scheduler->Submit({5}, 2, 0.0F, {}, true);
  control->ReleaseAdvance();
  auto accept = [](std::string_view) { return true; };
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             buffered.Wait().tokens == ExpectedTokens(2, 2) &&
             a.Wait(accept).tokens == ExpectedTokens(3, 2) &&
             b.Wait(accept).tokens == ExpectedTokens(4, 2) &&
             c.Wait(accept).tokens == ExpectedTokens(5, 2),
         "reordering prefills preserves each trajectory");
  const auto events = control->Events();
  auto pos = [&](int label) {
    return EventIndex(events, EventKind::kPrefill, label);
  };
  const char* flag = std::getenv("SUPERROC_SHORT_STREAM_FIRST");
  if (flag && std::string_view(flag) == "1") {
    Expect(pos(3) < pos(4) && pos(4) < pos(2) && pos(2) < pos(5),
           "two short streams may pass a buffered prefill, never a third");
  } else {
    Expect(pos(2) < pos(3) && pos(3) < pos(4) && pos(4) < pos(5),
           "default prefill order remains unchanged");
  }
}

void TestPrefillYieldsToEveryDueDecoder(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 2;
  auto scheduler = MakeScheduler(control, 3, {.decode_active_tokens = 2});

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  auto request_b = scheduler->Submit({2}, output_tokens, 0.0F);
  control->WaitForAdvance(2);
  auto request_c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens) &&
             result_b.tokens == ExpectedTokens(2, output_tokens) &&
             result_c.tokens == ExpectedTokens(3, 2),
         "all mixed prefill/decode trajectories remain isolated");

  const auto events = control->Events();
  std::size_t previous_c_prefill = events.size();
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 3) {
      continue;
    }
    if (previous_c_prefill != events.size()) {
      bool a_advanced = false;
      bool b_advanced = false;
      bool a_due = false;
      bool b_due = false;
      for (std::size_t after = previous_c_prefill + 1; after < events.size();
           ++after) {
        if (events[after].kind == EventKind::kAdvance) {
          const bool between = after < index;
          a_due = a_due || events[after].label == 1;
          b_due = b_due || events[after].label == 2;
          a_advanced = a_advanced || (between && events[after].label == 1);
          b_advanced = b_advanced || (between && events[after].label == 2);
        }
      }
      // A stream that was submitted early may have had its last token.
      Expect((a_advanced || !a_due) && (b_advanced || !b_due),
             "every due decoder advances before another prefill chunk");
    }
    previous_c_prefill = index;
  }
  Expect(result_c.max_consecutive_active_prefill_chunks == 1,
         "scheduler never runs consecutive chunks while decode is due");
}

void TestNonIncrementalRunnerFallsBackSafely() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(request_a.Wait().tokens == ExpectedTokens(1, 8),
         "fallback preserves the active decoder trajectory");
  const auto result_b = request_b.Wait();
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "fallback preserves the admitted request trajectory");
  Expect(
      !result_b.incremental_prefill_supported && result_b.prefill_chunks == 1 &&
          result_b.max_prefill_chunk_tokens == 5 &&
          result_b.prefill_fallback_reason == "incremental_prefill_unavailable",
      "non-incremental runners report their full-prefill fallback");
}

void TestPendingLimitsRejectBeforeStateAdmission() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 1,
                                     .max_pending_requests_per_client = 1,
                                 });

  auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                  ClientMetadata("queued-client"));

  bool rejected = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                            ClientMetadata("third-client"));
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kQueueFull;
  }
  Expect(rejected, "full pending queue rejects before admission");
  Expect(control->states_created.load(std::memory_order_relaxed) == 1,
         "rejected request cannot allocate another runner state");

  control->ReleaseAdvance();
  Expect(active.Wait().tokens == ExpectedTokens(1, 4) &&
             queued.Wait().tokens == ExpectedTokens(2, 1),
         "accepted work survives a queue rejection");
}

void TestPendingClientsAreRoundRobinAndIndividuallyBounded() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 4,
                                     .max_pending_requests_per_client = 2,
                                 });

  auto active = scheduler->Submit({1}, 3, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto client_a_first =
      scheduler->Submit({2}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_a_second =
      scheduler->Submit({3}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_b =
      scheduler->Submit({4}, 1, 0.0F, {}, false, ClientMetadata("client-b"));

  bool client_rejected = false;
  try {
    (void)scheduler->Submit({5}, 1, 0.0F, {}, false,
                            ClientMetadata("client-a"));
  } catch (const TextGenerationError& error) {
    client_rejected = error.code() == TextGenerationErrorCode::kClientQueueFull;
  }
  Expect(client_rejected, "one client cannot monopolize the pending queue");

  control->ReleaseAdvance();
  (void)active.Wait();
  (void)client_a_first.Wait();
  (void)client_a_second.Wait();
  (void)client_b.Wait();

  const auto events = control->Events();
  const std::size_t a_first = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_second = EventIndex(events, EventKind::kPrefill, 3);
  const std::size_t b_first = EventIndex(events, EventKind::kPrefill, 4);
  Expect(a_first < b_first && b_first < a_second,
         "pending clients rotate before one client receives another admission");
}

// Two long requests of one client stay while a short one of another ends.
// The free session goes to the client that then holds none, not to the one
// whose turn it would be.
void TestNextSessionGoesToTheClientWithTheFewest() {
  auto control = std::make_shared<FakeControl>();
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 3);
  const std::array<std::pair<const char*, std::size_t>, 6> work{{{"busy", 40},
                                                                 {"busy", 40},
                                                                 {"busy", 2},
                                                                 {"busy", 2},
                                                                 {"quiet", 2},
                                                                 {"quiet", 2}}};
  std::vector<TextGenerationScheduler::Request> requests;
  for (std::size_t i = 0; i < work.size(); ++i) {
    requests.push_back(scheduler->Submit({static_cast<TextRunnerToken>(i + 1)},
                                         work[i].second, 0.0F, {}, false,
                                         ClientMetadata(work[i].first)));
    if (i == 0)
      control->WaitForPrefill(1);
  }
  control->ReleasePrefill();
  for (std::size_t i = 0; i < requests.size(); ++i)
    Expect(
        requests[i].Wait().tokens ==
            ExpectedTokens(static_cast<TextRunnerToken>(i + 1), work[i].second),
        "the order of admission does not change a reply");
  const auto events = control->Events();
  const auto start = [&](TextRunnerToken label) {
    return EventIndex(events, EventKind::kPrefill, label);
  };
  Expect(start(2) < start(6) && start(5) < start(6),
         "both clients hold sessions before one of them ends");
  Expect(start(6) < start(3),
         "a client with two running requests waits for one with none");
}

void TestExpiredQueuedRequestNeverConsumesState() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto active = scheduler->Submit({1}, 3, 0.0F);
  control->WaitForAdvance(1);
  auto expired = scheduler->Submit(
      {2}, 1, 0.0F, {}, false,
      TextRequestMetadata{
          .client_id = "expired-client",
          .deadline = TextGenerationScheduler::Clock::now() -
                      std::chrono::milliseconds{1},
          .request_start = TextGenerationScheduler::Clock::now(),
      });
  control->ReleaseAdvance();

  bool deadline_reported = false;
  try {
    (void)expired.Wait();
  } catch (const TextGenerationError& error) {
    deadline_reported =
        error.code() == TextGenerationErrorCode::kDeadlineExceeded;
  }
  Expect(deadline_reported, "expired queued work reports a stable deadline");
  Expect(active.Wait().tokens == ExpectedTokens(1, 3),
         "expired queued work does not disturb active generation");
  Expect(control->states_created.load(std::memory_order_relaxed) == 1,
         "expired queued work never creates or acquires another state");
}

void TestSlowConsumerOutputIsBoundedAndReclaimed() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_buffered_output_bytes_per_request = 4,
                                     .max_buffered_output_bytes_total = 4,
                                 });

  auto request = scheduler->Submit({5}, 5, 0.0F, {}, true);
  std::mutex callback_mutex;
  std::condition_variable callback_condition;
  bool callback_entered = false;
  bool release_callback = false;
  bool backpressure_reported = false;
  std::jthread consumer([&] {
    try {
      (void)request.Wait([&](std::string_view) {
        std::unique_lock<std::mutex> lock(callback_mutex);
        callback_entered = true;
        control->ReleaseAdvance();
        callback_condition.notify_all();
        callback_condition.wait(lock, [&] { return release_callback; });
        return true;
      });
    } catch (const TextGenerationError& error) {
      backpressure_reported =
          error.code() == TextGenerationErrorCode::kOutputBackpressure;
    }
  });

  {
    std::unique_lock<std::mutex> lock(callback_mutex);
    const bool entered = callback_condition.wait_for(
        lock, kTestTimeout, [&] { return callback_entered; });
    Expect(entered, "slow consumer receives its first output piece");
  }
  control->WaitForInvalidations(1);
  {
    const std::lock_guard<std::mutex> lock(callback_mutex);
    release_callback = true;
  }
  callback_condition.notify_all();
  consumer.join();

  Expect(backpressure_reported,
         "bounded output queue fails a persistently slow consumer");
  Expect(scheduler->buffered_output_bytes() == 0,
         "failed slow-consumer output is fully reclaimed");
  Expect(scheduler->max_buffered_output_bytes() <= 4,
         "server-wide buffered output never exceeds its declared limit");

  const auto replacement = scheduler->Submit({6}, 2, 0.0F).Wait();
  Expect(replacement.tokens == ExpectedTokens(6, 2),
         "state is reusable after output backpressure cancellation");
}

void TestGeneratedOutputLimitAppliesWithoutStreaming() {
  auto control = std::make_shared<FakeControl>();
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_output_bytes_per_request = 4,
                                 });

  bool output_limit_reported = false;
  try {
    (void)scheduler->Submit({7}, 3, 0.0F).Wait();
  } catch (const TextGenerationError& error) {
    output_limit_reported =
        error.code() == TextGenerationErrorCode::kOutputLimit;
  }
  Expect(output_limit_reported,
         "non-streaming generation obeys its output byte limit");
  Expect(control->device_probes == 0 && !scheduler->device_lost(),
         "a scheduler-classified failure never probes the device");
}

void TestCompletedAbandonedStreamReleasesOutputBudget() {
  for (const bool replace_handle : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 2;
    auto scheduler =
        MakeScheduler(control, 1, {},
                      {
                          .max_buffered_output_bytes_per_request = 3,
                          .max_buffered_output_bytes_total = 3,
                      });

    TextGenerationScheduler::Request barrier;
    {
      auto abandoned = scheduler->Submit({1}, 1, 0.0F, {}, true);
      barrier = scheduler->Submit({2}, 1, 0.0F);
      // The next request cannot enter this single runner until the first has
      // completed. Leave its streamed token unread, as when HTTP headers fail.
      control->WaitForPrefill(2);
      Expect(abandoned.phase() == TextRequestPhase::kTerminal &&
                 scheduler->buffered_output_bytes() == 3,
             "completed stream retains its unread output before abandonment");
      if (replace_handle)
        abandoned = {};
    }
    control->ReleasePrefill();
    Expect(barrier.Wait().tokens == ExpectedTokens(2, 1),
           "abandoning completed output leaves the active request usable");

    std::string output;
    TextGenerationScheduler::Result replacement;
    try {
      replacement = scheduler->Submit({3}, 1, 0.0F, {}, true)
                        .Wait([&](std::string_view piece) {
                          output += piece;
                          return true;
                        });
    } catch (const TextGenerationError& error) {
      Expect(false,
             std::string("replacement stream failed after abandonment: ") +
                 error.what());
    }
    Expect(replacement.tokens == ExpectedTokens(3, 1) && output == "300" &&
               !replacement.cancelled,
           "replacement stream can reuse abandoned output capacity");
    Expect(scheduler->buffered_output_bytes() == 0,
           "abandoned and consumed output leave no reserved capacity");
  }
}

void TestCompletedStreamOutlivesScheduler() {
  for (const bool consume : {false, true}) {
    TextGenerationScheduler::Request request;
    {
      auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
      request = scheduler->Submit({1}, 1, 0.0F, {}, true);
      // Completion of later work proves this unread stream is already done.
      (void)scheduler->Submit({2}, 1, 0.0F).Wait();
      Expect(request.phase() == TextRequestPhase::kTerminal,
             "stream completes before its scheduler is destroyed");
    }
    if (consume) {
      std::string output;
      const auto result = request.Wait([&](std::string_view piece) {
        output += piece;
        return true;
      });
      Expect(result.tokens == ExpectedTokens(1, 1) && output == "100" &&
                 !result.cancelled,
             "completed output remains readable after scheduler destruction");
    }
    // Both unread and consumed requests release their final owner here.
  }
}

void TestMidGenerationAdmissionAndIsolatedTrajectories() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F, {}, true);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 2, 0.0F, {}, true);
  control->ReleaseAdvance();

  std::vector<std::string> pieces_a;
  const auto result_a = request_a.Wait([&](std::string_view piece) {
    pieces_a.emplace_back(piece);
    return true;
  });
  std::vector<std::string> pieces_b;
  const auto result_b = request_b.Wait([&](std::string_view piece) {
    pieces_b.emplace_back(piece);
    return true;
  });

  Expect(result_a.tokens == ExpectedTokens(1, 4),
         "request A follows its isolated greedy trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "request B follows its isolated greedy trajectory");
  Expect(pieces_a.size() == 4 && pieces_b.size() == 2,
         "each client receives only its own token pieces");

  const auto events = control->Events();
  const std::size_t b_prefill = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_last_advance =
      EventIndex(events, EventKind::kAdvance, 1, 3);
  Expect(b_prefill < a_last_advance,
         "request B begins prefill before request A completes");
}

void TestMidGenerationRequestJoinsNextDecodeBatch() {
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, 4, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 8) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "dynamic batching preserves both isolated trajectories");

  bool joined = false;
  for (const auto& labels : control->AdvanceBatches()) {
    joined = joined || labels == std::vector<TextRunnerToken>({1, 2}) ||
             labels == std::vector<TextRunnerToken>({2, 1});
  }
  Expect(joined,
         "request B joins request A at a decode boundary after prefill");
  Expect(result_a.physical_execution_width == 2 &&
             result_b.physical_execution_width == 2 &&
             result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "joined requests report the real W=2 execution plan");
}

void TestFifoReplacementAdmissionWithOneSlot() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto request_a = scheduler->Submit({1, 10}, 2, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 1, 0.0F);
  auto request_c = scheduler->Submit({3, 30}, 1, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(!result_a.cancelled && !result_b.cancelled && !result_c.cancelled,
         "all FIFO requests complete");

  std::vector<TextRunnerToken> prefill_order;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kPrefill) {
      prefill_order.push_back(event.label);
    }
  }
  Expect(prefill_order == std::vector<TextRunnerToken>({1, 2, 3}),
         "replacement admission preserves FIFO order");
}

void TestServerMetricsAreLive() {
  namespace metrics = superroc::server::detail;
  const auto read = [](const auto& value) {
    return value.load(std::memory_order_relaxed);
  };
  const auto prompt_before = read(metrics::TotalPromptTokens());
  const auto generated_before = read(metrics::TotalGenTokens());
  const auto processing_before = read(metrics::RequestsProcessing());
  const auto deferred_before = read(metrics::RequestsDeferred());
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 3, 0.0F);
    control->WaitForAdvance(1);
    Expect(read(metrics::TotalPromptTokens()) - prompt_before == 2,
           "prompt tokens are counted when prefill executes");
    Expect(read(metrics::TotalGenTokens()) - generated_before == 1,
           "generated tokens are counted before the request completes");
    Expect(read(metrics::RequestsProcessing()) - processing_before == 1,
           "the running request is reported");

    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(read(metrics::RequestsDeferred()) - deferred_before == 1,
           "the waiting request is reported");
    control->ReleaseAdvance();
    const auto active_result = active.Wait();
    const auto queued_result = queued.Wait();
    Expect(active_result.tokens.size() == 3, "active request completes");
    Expect(queued_result.tokens.size() == 1, "queued request completes");
    Expect(active_result.token_metrics_recorded &&
               queued_result.token_metrics_recorded,
           "scheduler results identify live token accounting");
    superroc::server::RecordServerMetrics(active_result);
    superroc::server::RecordServerMetrics(queued_result);
    Expect(read(metrics::TotalPromptTokens()) - prompt_before == 4,
           "HTTP completion does not count the prompt again");
    Expect(read(metrics::TotalGenTokens()) - generated_before == 4,
           "every generated token is counted once");
  }
  Expect(read(metrics::RequestsProcessing()) == processing_before &&
             read(metrics::RequestsDeferred()) == deferred_before,
         "a stopped scheduler withdraws its load");
}

void TestMetricsDuringCacheAdmission() {
  namespace metrics = superroc::server::detail;
  for (const bool cancel : {false, true}) {
    const auto processing_before = metrics::RequestsProcessing().load();
    const auto deferred_before = metrics::RequestsDeferred().load();
    auto control = std::make_shared<FakeControl>();
    std::binary_semaphore entered(0), release(0);
    std::atomic<bool> arm{false};
    control->snapshot_callback = [&] {
      if (arm.exchange(false)) {
        entered.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 2);
    const auto first = scheduler->Submit({1, 10}, 1, 0.0F).Wait();
    Expect(first.tokens == ExpectedTokens(1, 1), "first request completes");
    Expect(metrics::RequestsProcessing().load() == processing_before,
           "completed requests retire before Wait returns");

    arm.store(true);
    auto next = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    Expect(entered.try_acquire_for(kTestTimeout),
           "continuation admission captures its live checkpoint");
    Expect(metrics::RequestsProcessing().load() == processing_before + 1 &&
               metrics::RequestsDeferred().load() == deferred_before,
           "cache preparation remains visible as processing");
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(metrics::RequestsDeferred().load() == deferred_before + 1,
           "requests waiting behind cache preparation remain deferred");
    if (cancel) {
      next.Cancel();
      queued.Cancel();
    }
    release.release();
    const auto result = next.Wait();
    const auto queued_result = queued.Wait();
    Expect(result.cancelled == cancel && queued_result.cancelled == cancel,
           "admission and queued cancellation preserve request outcomes");
    if (!cancel)
      Expect(result.cache_hit && result.cached_prompt_tokens == 3,
             "continuation still reuses the live frontier");
    Expect(metrics::RequestsProcessing().load() == processing_before &&
               metrics::RequestsDeferred().load() == deferred_before,
           "completion and cancellation retire their gauges exactly once");
  }
  auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
  TextRequestMetadata metadata;
  metadata.prompt_context =
      std::make_shared<superroc::server::TextPromptContext>();
  bool failed = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false, metadata).Wait();
  } catch (const std::invalid_argument&) {
    failed = true;
  }
  Expect(failed, "unsupported prompt context fails during admission");
  Expect(metrics::RequestsProcessing().load() == 0 &&
             metrics::RequestsDeferred().load() == 0,
         "failed admission retires its processing count");
  Expect(scheduler->Submit({4}, 1, 0.0F).Wait().tokens == ExpectedTokens(4, 1),
         "failed admission releases the session for replacement work");
}

void TestSessionStatesFollowAdmittedRequests() {
  namespace metrics = superroc::server::detail;
  const auto processing_before = metrics::RequestsProcessing().load();
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  control->block_prefill_label = 2;
  auto scheduler = MakeScheduler(control, 2);
  const auto all_idle = [&] {
    const auto states = scheduler->SessionStates();
    return states.size() == 2 &&
           std::none_of(states.begin(), states.end(), [](const auto& state) {
             return state.processing || state.request_id != 0 ||
                    state.prompt_tokens != 0 || state.generated_tokens != 0;
           });
  };
  Expect(all_idle(), "every session starts idle");

  auto first = scheduler->Submit({1, 10}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[0].prompt_tokens == 2 &&
             states[0].cached_prompt_tokens == 0 &&
             states[0].processed_prompt_tokens == 2 &&
             states[0].generated_tokens == 1 &&
             states[0].remaining_tokens == 7 && !states[1].processing,
         "a decoding request reports its session progress");
  auto second = scheduler->Submit({2, 20, 21}, 1, 0.0F);
  Expect(!scheduler->SessionStates()[1].processing,
         "a queued request does not hold a session");
  control->ReleaseAdvance();
  control->WaitForPrefill(2);
  states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[1].processing && states[1].request_id == second.id() &&
             states[1].prompt_tokens == 3 &&
             states[1].processed_prompt_tokens == 0 &&
             states[1].generated_tokens == 0 && states[1].remaining_tokens == 1,
         "concurrent requests hold distinct sessions");
  Expect(metrics::RequestsProcessing().load() - processing_before == 2,
         "processing sessions match the processing gauge");
  control->ReleasePrefill();
  Expect(first.Wait().tokens.size() == 8 && second.Wait().tokens.size() == 1,
         "both requests complete");
  Expect(all_idle(), "completed requests release their sessions");

  auto cache_control = std::make_shared<FakeControl>();
  cache_control->snapshot_callback = [] {};
  auto cache_scheduler = MakeScheduler(cache_control, 2);
  (void)cache_scheduler->Submit({1, 10}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(cache_control->mutex);
    cache_control->block_prefill_label = 1;
  }
  auto continuation = cache_scheduler->Submit({1, 10, 100, 11}, 2, 0.0F);
  cache_control->WaitForPrefill(1);
  const auto resumed = cache_scheduler->SessionStates().front();
  Expect(resumed.processing && resumed.request_id == continuation.id() &&
             resumed.prompt_tokens == 4 && resumed.cached_prompt_tokens == 3 &&
             resumed.processed_prompt_tokens == 0,
         "a continuation reports its cached prompt tokens");
  continuation.Cancel();
  cache_control->ReleasePrefill();
  Expect(continuation.Wait().cancelled, "continuation is cancelled");
  Expect(!cache_scheduler->SessionStates().front().processing,
         "cancelled requests release their sessions");

  auto speculative = std::make_shared<FakeControl>();
  speculative->multi_token_decode = true;
  Expect(MakeScheduler(speculative, 1)->SessionStates().front().speculative,
         "multi-token decoding is reported as speculative");
}

void TestQueuedAndPrefillCancellation() {
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 2, 0.0F);
    control->WaitForAdvance(1);
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    queued.Cancel();
    control->ReleaseAdvance();

    Expect(!active.Wait().cancelled, "active request completes normally");
    Expect(queued.Wait().cancelled, "queued request cancellation is reported");
    const auto events = control->Events();
    Expect(EventIndex(events, EventKind::kPrefill, 2) == events.size(),
           "cancelled queued request never acquires a model state");
  }

  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    control->block_prefill_label = 4;
    auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});

    auto active = scheduler->Submit({1}, 4, 0.0F);
    control->WaitForAdvance(1);
    auto request = scheduler->Submit({4, 40, 41, 42}, 2, 0.0F);
    control->ReleaseAdvance();
    control->WaitForPrefill(4);
    request.Cancel();
    control->ReleasePrefill();

    const auto result = request.Wait();
    Expect(!active.Wait().cancelled,
           "active decoder survives another request cancellation");
    Expect(result.cancelled, "active-decode prefill cancellation is reported");
    Expect(EventIndex(control->Events(), EventKind::kAdvance, 4) ==
               control->Events().size(),
           "cancelled prefill never advances decode");
  }
}

// A server that is told to end while it warms up finishes the pass that runs
// and reads no further one; a pass cut in the middle can upset the GPU.
void TestSignalEndsWarmupBehindThePass() {
  using superroc::server::ShutdownSignals;
  superroc::server::TextRequestMetadata warmup;
  warmup.warmup = true;
  warmup.cache_prompt = false;
  const std::vector<TextRunnerToken> prompt(40, 4);
  const auto asked = [] { return ShutdownSignals::Requested() != 0; };
  for (const int signal : {0, SIGINT, SIGTERM}) {
    const ShutdownSignals signals;
    Expect(ShutdownSignals::Requested() == 0, "nothing is asked for yet");
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 8;
    control->block_prefill_label = 4;
    auto scheduler = MakeScheduler(control, 1);
    superroc::server::TextGenerationBackend::Result result;
    {
      const ShutdownSignals::Watch watch;
      auto request = scheduler->Submit(prompt, 2, 0.0F, asked, false, warmup);
      control->WaitForPrefill(4);
      if (signal != 0)
        Expect(::raise(signal) == 0, "raise the signal inside the first pass");
      control->ReleasePrefill();
      result = request.Wait();
    }
    Expect(ShutdownSignals::Requested() == signal, "the signal is kept");
    std::size_t passes = 0;
    for (const auto& event : control->Events())
      passes += event.kind == EventKind::kPrefill ? 1 : 0;
    Expect(result.cancelled == (signal != 0) &&
               result.tokens.empty() == (signal != 0) &&
               passes == (signal != 0 ? 1U : 5U),
           "a signal ends the warm-up behind the running pass");
  }
}

void TestCancelledStepTime() {
  using Clock = std::chrono::steady_clock;
  for (const bool batched : {false, true}) {
    for (const bool cancel : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->multi_token_decode = true;
      control->decode_step_tokens = 2;
      control->preview_first_token = true;
      control->supports_batched_advance = batched;
      control->batched_multi_token_decode = batched;
      control->block_advance_label = 2;
      std::atomic<bool> stopped{false};
      control->advance_callback = [&](TextRunnerToken label) {
        if (label == 1) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          stopped = cancel;
        }
      };
      auto scheduler = MakeScheduler(control, batched ? 2 : 1);
      std::optional<TextGenerationScheduler::Request> peer;
      if (batched) {
        peer.emplace(scheduler->Submit({2}, 12, 0.0F));
        control->WaitForAdvance(2);
      }
      const auto start = Clock::now();
      auto request =
          scheduler->Submit({1}, 2, 0.0F, [&] { return stopped.load(); });
      control->ReleaseAdvance();
      const auto result = request.Wait();
      const auto elapsed =
          std::chrono::duration<double, std::milli>(Clock::now() - start);
      const auto work_ms =
          control->first_request_advance_ns.load(std::memory_order_relaxed) /
          1e6;
      Expect(result.cancelled == cancel && work_ms > 0,
             "the request ran a step before it ended");
      // FakeRunner's two-token step verifies three proposals, two copied.
      Expect(result.draft_rounds == 1 && result.draft_tokens == 3 &&
                 result.draft_accepted_tokens == 2 &&
                 result.lookup_tokens == 2 &&
                 result.lookup_accepted_tokens == 1,
             "a completed step counts its drafts even on cancellation");
      Expect(result.decode_ms >= work_ms && result.decode_ms <= elapsed.count(),
             "decode time includes the last step exactly once");
      if (peer) {
        const auto other = peer->Wait();
        Expect(other.physical_execution_width == 2 &&
                   other.tokens == ExpectedTokens(2, 12),
               "the peer completes its shared decode normally");
      }
    }
  }
}

void TestDecodeCancellationAndStateReclamation() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1);

  auto cancelled = scheduler->Submit({5, 50}, 5, 0.0F, {}, true);
  std::size_t delivered_pieces = 0;
  const auto cancelled_result = cancelled.Wait([&](std::string_view) {
    ++delivered_pieces;
    control->ReleaseAdvance();
    return false;
  });
  Expect(cancelled_result.cancelled,
         "callback cancellation reaches the scheduler");
  Expect(delivered_pieces == 1,
         "no token is published after callback cancellation");

  auto replacement = scheduler->Submit({6, 60}, 2, 0.0F);
  const auto replacement_result = replacement.Wait();
  Expect(replacement_result.tokens == ExpectedTokens(6, 2),
         "cancelled state slot is immediately reusable");
  Expect(control->invalidations.load(std::memory_order_relaxed) >= 1,
         "decode cancellation invalidates partial model state");
}

void TestFourResidentRequestsMakeProgress() {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 4);

  std::vector<TextGenerationScheduler::Request> requests;
  for (TextRunnerToken label = 1; label <= 4; ++label) {
    requests.push_back(scheduler->Submit({label, label + 10}, 3, 0.0F));
  }
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto result = requests[index].Wait();
    Expect(result.tokens ==
               ExpectedTokens(static_cast<TextRunnerToken>(index + 1), 3),
           "C=4 serial fallback preserves isolated output");
    Expect(result.requested_logical_concurrency == 4 &&
               result.physical_execution_width == 1 &&
               result.execution_plan == "serial-fallback",
           "C=4 telemetry exposes the physical serial fallback");
  }
}

void TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement() {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  auto scheduler = MakeScheduler(control, 1);

  bool failed = false;
  try {
    auto request = scheduler->Submit({9, 90}, 2, 0.0F);
    (void)request.Wait();
  } catch (const std::runtime_error& exception) {
    failed = std::string_view(exception.what()) ==
             "injected scheduler runner failure";
  }
  Expect(failed, "runner failure reaches the submitting client");
  Expect(!scheduler->SessionStates().front().processing,
         "a failed request releases its visible session");
  // A probe still pending at its bound also reports a usable device.
  Expect(control->device_probes == 1 && !scheduler->device_lost(),
         "a failure on a usable device is probed once and stays recoverable");

  control->throw_advance_label.reset();
  auto replacement = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(replacement.Wait().tokens == ExpectedTokens(8, 2),
         "replacement request succeeds after runner failure");
  Expect(control->device_probes == 1, "successful work never probes");
}

// A request that found no memory says so: the client can wait, free some or
// send less. The model stays, and the next request that fits is served.
void TestMissingMemoryIsNamed() {
  for (const bool bad_alloc : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->throw_advance_label = 9;
    control->throw_advance_bad_alloc = bad_alloc;
    control->throw_advance_text = "HIP error in x.cpp:1 (y): out of memory";
    auto scheduler = MakeScheduler(control, 1);
    bool named = false;
    try {
      auto request = scheduler->Submit({9, 90}, 2, 0.0F);
      (void)request.Wait();
    } catch (const TextGenerationError& error) {
      named = error.code() == TextGenerationErrorCode::kOutOfMemory &&
              error.http_status() == 503 && error.retryable() &&
              std::string_view(error.stable_code()) == "out_of_memory" &&
              std::string_view(error.what()).starts_with("out of GPU memory");
    }
    Expect(named, "a request without memory is answered in those words");
    Expect(!scheduler->device_lost(), "the device is not lost");
    control->throw_advance_label.reset();
    auto next = scheduler->Submit({8, 80}, 2, 0.0F);
    Expect(next.Wait().tokens == ExpectedTokens(8, 2),
           "the next request is served");
  }
}

// A schema beyond the limits ends its own request with a refusal.
void TestTooComplexSchemaIsRefused() {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  control->throw_advance_text.clear();
  auto scheduler = MakeScheduler(control, 1);
  bool named = false;
  try {
    auto request = scheduler->Submit({9, 90}, 2, 0.0F);
    (void)request.Wait();
  } catch (const TextGenerationError& error) {
    named = error.http_status() == 400 && !error.retryable() &&
            std::string_view(error.stable_code()) == "schema_too_complex" &&
            std::string_view(error.what()).find("JSON schema") !=
                std::string_view::npos;
  }
  Expect(named, "a schema beyond the limits is refused in those words");
  control->throw_advance_label.reset();
  auto next = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(next.Wait().tokens == ExpectedTokens(8, 2),
         "the request behind it is served");
}

void TestIdleDeviceProbe() {
  using Status = TextModelRunner::DeviceProbeStatus;
  auto control = std::make_shared<FakeControl>();
  control->idle_probe_status = Status::kPending;
  TextSchedulerPolicy policy{.device_probe_interval =
                                 std::chrono::milliseconds(10)};
  const auto before = superroc::server::detail::DeviceLostTotal().load();
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  {
    std::unique_lock lock(control->mutex);
    Expect(
        control->condition.wait_for(lock, kTestTimeout,
                                    [&] { return control->idle_probes >= 2; }),
        "an idle scheduler submits/polls without generation or HTTP traffic");
  }
  Expect(!scheduler->device_lost(), "pending probe is inconclusive");
  Expect(superroc::server::detail::DeviceLostTotal() == before,
         "pending probes do not count as losses");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto probes = control->idle_probes.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  Expect(control->idle_probes == probes,
         "a pending idle probe never polls during active inference");
  control->ReleasePrefill();
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "arriving inference succeeds with an outstanding probe");
  control->idle_probe_status = Status::kLost;
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(), "idle probe loss is fatal and sticky");
  scheduler.reset();
  Expect(superroc::server::detail::DeviceLostTotal() == before + 1,
         "confirmed idle loss increments the counter once");
}

// A picture takes longer than the stall timeout, in slices that do not.
void TestPreparationRunsInTurns() {
  constexpr std::size_t kSlices = 40;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 100000;
  control->slice = std::chrono::milliseconds(20);
  // Another client streams all the time: count the slices it gets a token
  // after.
  std::atomic<std::size_t> in_between{0};
  std::size_t last_slice = 0;  // the scheduler's thread only
  control->advance_callback = [&](TextRunnerToken) {
    const std::size_t slice = control->slices;
    if (slice != last_slice && slice < kSlices)
      ++in_between;
    last_slice = slice;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  };
  TextSchedulerPolicy policy{.stall_timeout = std::chrono::milliseconds(400)};
  auto scheduler = MakeScheduler(control, 2, {}, policy);
  auto stream = scheduler->Submit({8, 80}, 90000, 0.0F);
  while (control->Events().size() < 3)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  TextRequestMetadata meta;
  meta.prompt_context = std::make_shared<FakePictureContext>(kSlices);
  auto picture = scheduler->Submit({1, 10}, 2, 0.0F, {}, false, meta);
  const auto result = picture.Wait();
  Expect(result.tokens == ExpectedTokens(1, 2) && !scheduler->device_lost(),
         "800 ms of slices pass a stall timeout of 400 ms");
  Expect(control->slices == kSlices, "every slice ran as a turn of its own");
  Expect(result.prefill_ms >= 700,
         "the slices count as the prompt time of their request");
  Expect(in_between >= kSlices - 2,
         "the other stream goes on between the slices");

  // Nobody waits for the rest once the client is gone.
  control->slices = 0;
  TextRequestMetadata long_meta;
  long_meta.prompt_context = std::make_shared<FakePictureContext>(100000);
  auto gone = scheduler->Submit({2, 20}, 2, 0.0F, {}, false, long_meta);
  while (control->slices < 3)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  gone.Cancel();
  Expect(gone.Wait().cancelled && control->slices < 100,
         "a cancelled request stops between two slices");
  stream.Cancel();
  (void)stream.Wait();
}

void TestStallMonitor() {
  const auto stall_timeout = std::chrono::milliseconds(500);
  const auto before = superroc::server::detail::DeviceLostTotal().load();
  {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1}, 2, 0.0F);
    control->WaitForPrefill(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Expect(!scheduler->device_lost(),
           "a blocked work unit is not reported without a stall timeout");
    control->ReleasePrefill();
    Expect(request.Wait().tokens == ExpectedTokens(1, 2),
           "the blocked request completes once released");
  }
  auto control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy{.stall_timeout = stall_timeout};
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  std::this_thread::sleep_for(stall_timeout + stall_timeout / 2);
  Expect(!scheduler->device_lost(), "an idle scheduler is never stalled");
  auto healthy = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(healthy.Wait().tokens == ExpectedTokens(8, 2) &&
             !scheduler->device_lost(),
         "a progressing request is not reported");

  control->block_prefill_label = 1;
  auto stalled = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(),
         "a work unit that never returns is reported as a lost device");
  Expect(superroc::server::detail::DeviceLostTotal() == before + 1,
         "a stall increments the loss counter once");
  bool rejected = false;
  try {
    (void)scheduler->Submit({8, 80}, 2, 0.0F);
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(rejected, "submissions after a stall fail before admission");
  // Let the fake work unit return so the scheduler thread can be joined.
  control->ReleasePrefill();
  bool failed = false;
  try {
    (void)stalled.Wait();
  } catch (const TextGenerationError& error) {
    failed = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(failed, "the stalled request reports device_lost");

  // A shared checkpoint capture that never completes. It runs on its own
  // thread, so the scheduler loop keeps turning and serves a peer, but the
  // requests parked on the capture make no progress.
  auto capture_control = SharedPrefixControl(true);
  capture_control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  capture_control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      (void)release.try_acquire_for(2 * kTestTimeout);
    }
  };
  auto capturing = MakeScheduler(capture_control, 3, {}, policy);
  const auto shared_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->WaitForPrefill(1);
  auto follower = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "the shared checkpoint capture starts");
  Expect(capturing->Submit({2, 20}, 2, 0.0F).Wait().tokens ==
                 ExpectedTokens(2, 2) &&
             !capturing->device_lost(),
         "the scheduler serves a peer while the capture is pending");
  const auto capture_deadline =
      TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!capturing->device_lost() &&
         TextGenerationScheduler::Clock::now() < capture_deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(capturing->device_lost(),
         "a capture that never completes is reported as a lost device");
  release.release();
  for (auto* parked : {&leader, &follower}) {
    try {
      (void)parked->Wait();
    } catch (const TextGenerationError&) {
      // Either outcome is fine; the request must not hang.
    }
  }
}

void TestDeviceLossIsStickyAndReported() {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  control->block_advance_label = 9;
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 2);

  const auto expect_device_lost = [](const auto& action,
                                     std::string_view message) {
    bool lost = false;
    try {
      action();
    } catch (const TextGenerationError& error) {
      lost = error.code() == TextGenerationErrorCode::kDeviceLost &&
             error.http_status() == 503 &&
             std::string_view(error.stable_code()) == "device_lost" &&
             std::string_view(error.what()) ==
                 superroc::server::kDeviceLostMessage;
    }
    Expect(lost, message);
  };
  auto failing = scheduler->Submit({9, 90}, 2, 0.0F);
  control->WaitForAdvance(9);
  const auto invalidations_before_loss = control->invalidations.load();
  auto queued = scheduler->Submit({8, 80}, 2, 0.0F);
  auto cancelled = scheduler->Submit({7, 70}, 2, 0.0F);
  cancelled.Cancel();
  control->ReleaseAdvance();
  expect_device_lost([&] { (void)failing.Wait(); },
                     "a failure on a lost device reports device_lost");
  Expect(scheduler->device_lost() && control->device_probes == 1,
         "the failing work unit probes the device once");
  expect_device_lost([&] { (void)queued.Wait(); },
                     "queued work fails without touching the lost device");
  expect_device_lost([&] { (void)cancelled.Wait(); },
                     "shutdown never resets a cancelled lost-device request");
  Expect(control->invalidations == invalidations_before_loss,
         "lost-device failure skips state invalidation and its HIP cleanup");
  const auto states = scheduler->SessionStates();
  Expect(std::none_of(states.begin(), states.end(),
                      [](const auto& state) { return state.processing; }),
         "device loss retires visible sessions without HIP cleanup");
  const auto events = control->Events();
  Expect(std::none_of(events.begin(), events.end(),
                      [](const auto& event) { return event.label != 9; }),
         "no peer performs model work after loss");

  control->throw_advance_label.reset();
  control->device_usable = true;
  expect_device_lost([&] { (void)scheduler->Submit({8, 80}, 2, 0.0F); },
                     "submissions after device loss fail before admission");
  Expect(control->device_probes == 1, "device loss is never probed again");
}

void TestStopSequenceChunkBoundaries() {
  using superroc::server::StopSequenceFilter;
  const auto check = [](std::vector<std::string> stops, std::string text,
                        std::string expected, std::string matched) {
    // Include single-byte token pieces and every two-piece boundary.
    for (std::size_t split = 0; split <= text.size() + 1; ++split) {
      StopSequenceFilter filter(stops);
      std::string output;
      if (split > text.size()) {
        for (const char byte : text)
          output += filter.Push(std::string_view(&byte, 1));
      } else {
        output += filter.Push(std::string_view(text).substr(0, split));
        output += filter.Push(std::string_view(text).substr(split));
      }
      output += filter.Finish();
      Expect(output == expected,
             "stop matching is independent of token boundaries");
      Expect(filter.stopped() == !matched.empty(), "correct stop detection");
      if (filter.stopped())
        Expect(filter.matched_sequence() == matched,
               "correct matched sequence");
    }
  };
  check({"<STOP>"}, "before<STOP>after", "before", "<STOP>");
  check({"END", "STOP"}, "stENDlaterSTOP", "st", "END");
  check({"abc", "b"}, "abc", "a", "b");
  check({"aba", "ba"}, "aba", "", "aba");
  check({"abab"}, "aaababtail", "aa", "abab");
  check({"┌終"}, "hi┌終later", "hi", "┌終");
  check({"STOP"}, "SSTOSTxST", "SSTOSTxST", "");
  check({"STOP"}, "STOP", "", "STOP");
}

// A reply that opens with reasoning: stop sequences belong to the answer.
void TestStopSequencesSkipReasoning() {
  using superroc::server::StopSequenceFilter;
  const auto check = [](std::vector<std::string> stops,
                        std::vector<std::string> ends, std::string text,
                        std::string expected, std::string matched) {
    superroc::server::ReplySpans spans;
    if (!ends.empty())
      spans = {.begin = superroc::server::ReplySpans::Begin::kThought,
               .thought_ends = ends};
    for (std::size_t split = 0; split <= text.size() + 1; ++split) {
      StopSequenceFilter filter(stops, spans);
      std::string output;
      if (split > text.size()) {
        for (const char byte : text)
          output += filter.Push(std::string_view(&byte, 1));
      } else {
        output += filter.Push(std::string_view(text).substr(0, split));
        output += filter.Push(std::string_view(text).substr(split));
      }
      output += filter.Finish();
      Expect(output == expected,
             "reasoning-aware stop matching is independent of token "
             "boundaries");
      Expect(filter.stopped() == !matched.empty(),
             "correct stop detection after reasoning");
      if (filter.stopped())
        Expect(filter.matched_sequence() == matched,
               "correct matched sequence after reasoning");
    }
  };
  const std::vector<std::string> think = {"</think>"};
  // The GSM8K case: the task's stop string appears in the reasoning first.
  check({"Question:"}, think,
        "The Question: asks for a sum.</think>It is 5.\nQuestion: next",
        "The Question: asks for a sum.</think>It is 5.\n", "Question:");
  // Reasoning that never ends is returned whole.
  check({"Question:"}, think, "Still on the Question: here",
        "Still on the Question: here", "");
  // Directly after the marker, and a marker lookalike before it.
  check({"A"}, think, "A A</think>A", "A A</think>", "A");
  check({"STOP"}, think, "</thin STOP</think>STOP", "</thin STOP</think>",
        "STOP");
  // A sequence that names the boundary is matched everywhere.
  check({"</think>"}, think, "abc</think>def", "abc", "</think>");
  check({"</think>\n\nFinal"}, think, "x</think>\n\nFinal answer", "x",
        "</think>\n\nFinal");
  check({"</think>\n\nFinal", "END"}, think, "END x</think>\n\nFinish END",
        "END x</think>\n\nFinish ", "END");
  // The first of several end markers ends the reasoning.
  check({"STOP"}, {"</think>", "<tool_call>"},
        "plan STOP <tool_call>{\"a\":1} STOP</think>",
        "plan STOP <tool_call>{\"a\":1} ", "STOP");
  // Without markers nothing changes; markers without sequences are inert.
  check({"STOP"}, {}, "a STOP b</think>STOP", "a ", "STOP");
  check({}, think, "a STOP b</think>STOP", "a STOP b</think>STOP", "");
}

void TestStopSequencesPreserveExecutedState() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    for (const bool preview : {false, true}) {
      for (const bool first : {false, true}) {
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->preview_first_token = preview;
        control->snapshot_callback = [] {};
        control->output_pieces =
            first ? std::vector<std::string>{"<STOP>tail", "later", "last"}
                  : std::vector<std::string>{"ab<ST", "OP>tail", "later"};
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        metadata.stop_sequences = {"<STOP>"};
        std::string streamed;
        auto request = scheduler->Submit({1, 10}, 8, 0.0F, {}, true, metadata);
        const auto result = request.Wait([&](std::string_view piece) {
          streamed += piece;
          return true;
        });
        Expect(
            result.finish_reason == Finish::kStopSequence && !result.cancelled,
            "stop sequence is a successful completion");
        Expect(result.stop_sequence == "<STOP>" &&
                   result.text == (first ? "" : "ab") &&
                   streamed == result.text,
               "neither the stop marker nor speculative tail leaks");
        Expect(result.tokens.size() == (first ? 1U : 2U) &&
                   result.completion_tokens == result.tokens.size(),
               "usage includes the token that completed the stop");
        // Repeating the prompt must not resume from an incorrectly labelled
        // generated frontier, including when preview or a speculative tail ran.
        const auto replay =
            scheduler->Submit({1, 10}, 8, 0.0F, {}, true, metadata).Wait();
        Expect(replay.tokens == result.tokens && replay.text == result.text,
               "a stopped request leaves a safe reusable prompt cache");
      }
    }
  }
}

void TestStopPrefixFlushAndBatchIsolation() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->batched_multi_token_decode = multi;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->output_pieces = {"hello", "<ST", "OP>tail", "ST"};
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto first = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    auto peer = scheduler->Submit({2}, 4, 0.0F);
    control->ReleasePrefill();
    const auto stopped = first.Wait();
    const auto full = peer.Wait();
    Expect(stopped.text == "hello" &&
               stopped.finish_reason == Finish::kStopSequence,
           "batched request stops on its own marker");
    Expect(full.text == "hello<STOP>tailST" &&
               full.finish_reason == Finish::kLength,
           "peer without stop sequences keeps every accepted token");
    metadata.stop_sequences = {"STXYZ"};
    for (const std::size_t limit : {4U, 8U}) {
      std::string streamed;
      const auto result =
          scheduler->Submit({4}, limit, 0.0F, {}, true, metadata)
              .Wait([&](std::string_view piece) {
                streamed += piece;
                return true;
              });
      Expect(result.text == "hello<STOP>tailST" && streamed == result.text &&
                 result.stop_sequence.empty() &&
                 result.finish_reason ==
                     (limit == 4 ? Finish::kLength : Finish::kStop),
             "unmatched stop prefix is flushed on both EOS and length");
    }
  }
}

void TestCancellationWithBufferedStopPrefix() {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->block_advance_label = 1;
    control->output_pieces = {"safe<ST", "OP>tail", "end"};
    auto scheduler = MakeScheduler(control, 1);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto request = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForAdvance(1);
    request.Cancel();
    control->ReleaseAdvance();
    std::string streamed;
    const auto result = request.Wait([&](std::string_view piece) {
      streamed += piece;
      return true;
    });
    Expect(result.cancelled &&
               result.finish_reason == superroc::server::TextGenerationBackend::
                                           FinishReason::kCancelled &&
               streamed.find("<ST") == std::string::npos,
           "cancellation does not flush a buffered stop prefix");
    const auto replacement = scheduler->Submit({2}, 3, 0.0F).Wait();
    Expect(!replacement.cancelled && replacement.text == "safe<STOP>tailend",
           "cancellation with a partial stop releases the runner");
  }
}

// The Ling-3 stop fix: a runner whose published pieces are the exact decoded
// text (Ling3TextRunner, tokenizer Decode == per-token TokenText
// concatenation) runs stop matching on the streamed bytes. This is the gate
// matrix a Ling-3 request with stop exercises: at the token level a match can
// land at the very start of the answer, inside one token, or across two
// tokens, and a held-back partial prefix must never stream early.
void TestLingStopMatchCasesAndHoldBack() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  struct Case {
    const char* name;
    std::vector<std::string> pieces;
    std::string stop;
    std::string expected_text;
    std::string matched;
    std::vector<std::string> expected_stream;
  };
  const Case cases[] = {
      // At the very start of the answer: nothing streams at all.
      {"very start", {"STOPtail", "later"}, "STOP", "", "STOP", {}},
      // Inside one token: the byte prefix inside the same token ("ST")
      // survives, the stop and its suffix are trimmed.
      {"inside one token",
       {"ab", "ST<NR>OPtail", "x"},
       "<NR>",
       "abST",
       "<NR>",
       {"ab", "ST"}},
      // Across two tokens: "ST" is held back until "OP" completes the match.
      {"across tokens",
       {"pre", "ST", "OPend", "z"},
       "STOP",
       "pre",
       "STOP",
       {"pre"}},
      // Never matching: the held "ST" prefix is released unchanged once the
      // next token proves it cannot complete a stop.
      {"never matching",
       {"an", "ST", "Q", "!"},
       "STOPX",
       "anSTQ!",
       "",
       {"an", "STQ", "!"}},
  };
  for (const Case& c : cases) {
    for (const bool multi : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->incremental_text_is_exact = true;
      control->multi_token_decode = multi;
      control->output_pieces = c.pieces;
      auto scheduler = MakeScheduler(control, 1);
      TextGenerationScheduler::RequestMetadata metadata;
      metadata.stop_sequences = {c.stop};
      std::vector<std::string> streamed;
      const auto result = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata)
                              .Wait([&](std::string_view piece) {
                                streamed.emplace_back(piece);
                                return true;
                              });
      const bool stopped = !c.matched.empty();
      Expect(result.text == c.expected_text &&
                 (stopped ? result.finish_reason == Finish::kStopSequence &&
                                result.stop_sequence == c.stop
                          : result.stop_sequence.empty() &&
                                result.finish_reason == Finish::kStop),
             std::string(c.name) + ": text and finish are exact");
      std::string joined;
      for (const auto& piece : streamed)
        joined += piece;
      Expect(joined == result.text,
             std::string(c.name) + ": stream and final text agree");
      if (!multi) {
        Expect(streamed == c.expected_stream,
               std::string(c.name) + ": held-back prefixes never stream early");
      }
    }
  }
}

/// Reads a reply and ends it behind "</c>".
superroc::server::ChatRequest::ReplyEnd EndBehindCall() {
  return [text = std::string()](std::string_view piece) mutable {
    text += piece;
    return text.ends_with("</c>");
  };
}

// The reply of a client that takes one call at a time ends behind the first
// (ChatRequest::reply_end): a normal stop, whose state ends there too, so that
// the next turn continues from it.
void TestReplyEndKeepsStateBehindTheCall() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  struct Case {
    std::string name;
    std::vector<std::string> pieces;
    std::size_t written;
    /// Tokens of prompt and reply the next turn finds: decoded one by one
    /// (the last token has not run), and in steps of three.
    std::size_t single, stepped;
  };
  const Case cases[] = {
      {"the last token of a step", {"a", "b", "</c>", "d", "e", "f"}, 3, 4, 5},
      {"inside a step", {"a", "b", "c", "d", "</c>", "f", "g"}, 5, 6, 5},
      {"the first token", {"</c>", "b", "c", "d"}, 1, 2, 2},
      {"over two tokens", {"a", "b", "c", "d", "</", "c>", "g"}, 6, 7, 8},
  };
  for (const auto& test : cases) {
    for (const bool multi : {false, true}) {
      for (const bool preview : {false, true}) {
        const auto where = test.name + (multi ? ", in steps" : ", one by one") +
                           (preview ? ", with a preview" : "") + ": ";
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->rolls_steps_back = true;
        control->preview_first_token = preview;
        control->output_pieces = test.pieces;
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        // Text that only begins like a stop sequence is held back until the
        // reply is over, and stays in it.
        for (const std::string stop : {"", "</c>#"}) {
          metadata.reply_end = EndBehindCall();
          metadata.stop_sequences.clear();
          if (!stop.empty())
            metadata.stop_sequences.push_back(stop);
          metadata.cache_prompt = stop.empty();
          std::string streamed, expected;
          for (std::size_t i = 0; i < test.written; ++i)
            expected += test.pieces[i];
          const auto result =
              scheduler->Submit({1, 10}, 16, 0.0F, {}, true, metadata)
                  .Wait([&](std::string_view piece) {
                    streamed += piece;
                    return true;
                  });
          Expect(result.finish_reason == Finish::kStop && !result.cancelled &&
                     result.reply_ended && result.stop_sequence.empty(),
                 where + "the end of a reply is a normal stop");
          Expect(result.text == expected && streamed == expected,
                 where + "the whole call is in the reply, and nothing more");
          Expect(result.tokens.size() == test.written &&
                     result.completion_tokens == test.written,
                 where + "usage ends with the call");
        }
        // The next turn: this reply, and what came of the call.
        std::vector<TextRunnerToken> next{1, 10};
        for (std::size_t i = 0; i < test.written; ++i)
          next.push_back(100 + static_cast<TextRunnerToken>(i));
        next.insert(next.end(), {55, 56, 57});
        const auto turn = scheduler->Submit(next, 1, 0.0F).Wait();
        const auto expected = multi ? test.stepped : test.single;
        Expect(turn.cached_prompt_tokens == expected,
               where + "the next turn continues from " +
                   std::to_string(expected) + " tokens, got " +
                   std::to_string(turn.cached_prompt_tokens));
      }
    }
  }
}

// The text of a grammar runs in the pass of the token in front of it. A reply
// that ends in such text ends there, and keeps the whole pass when the end is
// its last token.
void TestReplyEndInConfirmedText() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  for (const auto& [end, written, kept] :
       {std::tuple{"a", 2, 0}, std::tuple{"c", 4, 6},
        std::tuple{"\":", 5, 6}}) {
    auto control = std::make_shared<FakeControl>();
    control->structured_output = true;
    control->confirmed_tokens = 3;
    control->incremental_text_is_exact = true;
    control->output_pieces = kGrammarPieces;
    auto scheduler = MakeScheduler(control, 1);
    superroc::sampling::SamplingConfig sampling;
    sampling.constraint = scheduler->runner().BindConstraint(GrammarOfPieces());
    TextRequestMetadata metadata;
    metadata.reply_end = [text = std::string(),
                          end](std::string_view piece) mutable {
      return (text += piece).ends_with(end);
    };
    const auto result =
        scheduler->Submit({1, 10}, 8, sampling, {}, false, metadata).Wait();
    const std::string where = "a reply that ends with " + std::string(end);
    Expect(result.reply_ended && result.finish_reason == Finish::kStop &&
               result.text.ends_with(end) &&
               result.tokens.size() == static_cast<std::size_t>(written),
           where + " ends inside the confirmed text: " + result.text);
    if (kept == 0)
      continue;
    std::vector<TextRunnerToken> next{1, 10};
    next.insert(next.end(), result.tokens.begin(), result.tokens.end());
    next.insert(next.end(), {55, 56});
    const auto turn = scheduler->Submit(next, 1, 0.0F).Wait();
    Expect(turn.cached_prompt_tokens == static_cast<std::size_t>(kept),
           where + " is continued behind it, got " +
               std::to_string(turn.cached_prompt_tokens));
  }
}

void TestReplyEndBesideOtherEnds() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    // A peer in the same decode batches writes on.
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->batched_multi_token_decode = multi;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->output_pieces = {"a", "</c>", "STOP", "d", "e"};
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.reply_end = EndBehindCall();
    auto first = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    auto peer = scheduler->Submit({2}, 8, 0.0F);
    control->ReleasePrefill();
    const auto ended = first.Wait();
    const auto full = peer.Wait();
    Expect(ended.text == "a</c>" && ended.finish_reason == Finish::kStop &&
               ended.tokens.size() == 2,
           "a batched request ends behind its own call");
    Expect(full.text == "a</c>STOPde" && !full.reply_ended,
           "a peer that takes every call keeps every token");
    // The limit falls on the last token of the call: the reply is whole.
    metadata.reply_end = EndBehindCall();
    const auto limited =
        scheduler->Submit({3}, 2, 0.0F, {}, true, metadata).Wait();
    Expect(limited.text == "a</c>" && limited.finish_reason == Finish::kStop,
           "a reply that ends at the limit is not cut");
    // The first end wins.
    control->output_pieces = {"a", "STOP</c>", "d"};
    metadata.reply_end = EndBehindCall();
    metadata.stop_sequences = {"STOP"};
    const auto stopped =
        scheduler->Submit({4}, 8, 0.0F, {}, true, metadata).Wait();
    Expect(stopped.text == "a" && !stopped.reply_ended &&
               stopped.finish_reason == Finish::kStopSequence,
           "a stop sequence in front of the end ends the reply");
  }
  // Pieces that are not the exact text say nothing about the reply.
  auto control = std::make_shared<FakeControl>();
  control->output_pieces = {"a", "</c>", "d"};
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.reply_end = [](std::string_view) -> bool {
    throw std::logic_error("asked about inexact text");
  };
  const auto result = MakeScheduler(control, 1)
                          ->Submit({1}, 8, 0.0F, {}, true, metadata)
                          .Wait();
  Expect(result.tokens.size() == 3 && !result.reply_ended,
         "a runner without exact pieces writes on");
}

// The remaining non-exact runner family (llama SPM pieces are not Decode()
// exact) still fails closed instead of streaming trimmed pieces and then
// rebuilding an untrimmed final text.
void TestStopSequencesStillRequireExactIncrementalText() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = false;
  auto scheduler = MakeScheduler(control, 1);
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.stop_sequences = {"STOP"};
  bool refused = false;
  try {
    (void)scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(refused, "non-exact incremental text still refuses stop sequences");
}

}  // namespace

void TestFirstTokenPrecedesSnapshotAndPreservesBudget() {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    std::binary_semaphore captured(0), release(0);
    control->snapshot_callback = [&] {
      captured.release();
      release.acquire();
    };
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1, 10}, 7, 0.0F, {}, true);
    std::counting_semaphore<16> first_token(0);
    auto result = std::async(std::launch::async, [&] {
      return request.Wait([&](std::string_view) {
        first_token.release();
        return true;
      });
    });
    Expect(captured.try_acquire_for(kTestTimeout), "snapshot capture reached");
    const bool published = first_token.try_acquire_for(std::chrono::seconds(1));
    release.release();
    Expect(published, "first token is delivered while snapshot capture blocks");
    Expect(result.get().tokens == ExpectedTokens(1, 7),
           "preview is emitted once and counts toward the original budget");
  }
  for (const std::size_t limit : {1U, 7U}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->preview_first_token = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    auto scheduler = MakeScheduler(control, 4);
    std::vector<TextGenerationScheduler::Request> requests;
    for (TextRunnerToken label = 1; label <= 4; ++label)
      requests.push_back(scheduler->Submit({label, 10}, limit, 0.0F));
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto result = requests[index].Wait();
      Expect(result.tokens ==
                 ExpectedTokens(static_cast<TextRunnerToken>(index + 1), limit),
             "batched previews retain independent token limits");
      Expect(result.multi_token_steps == result.draft_rounds &&
                 result.multi_token_selections == result.draft_accepted_tokens,
             "each request counts only its own work, excluding the preview");
    }
  }
}

void TestDecodeBatchKeepsEachFirstTokenPreviewOnce() {
  // A runner that publishes the first token from the prompt-logits hook and
  // then decodes one token per step hands each request the same tokens as a
  // solo run, also when a peer shares the decode batch.
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->batched_multi_token_decode = false;
  control->supports_batched_advance = true;
  control->preview_first_token = true;
  control->call_prompt_logits_hook = true;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto first = scheduler->Submit({1, 10}, 4, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20}, 4, 0.0F);
  control->ReleasePrefill();

  TextGenerationScheduler::Result result_first, result_second;
  std::string failure;
  try {
    result_first = first.Wait();
    result_second = second.Wait();
  } catch (const std::exception& error) {
    failure = error.what();
  }
  Expect(failure.empty(),
         "both requests complete without an error, got: " + failure);
  Expect(result_first.tokens == ExpectedTokens(1, 4),
         "a request that decoded ahead of its peer keeps its preview once");
  Expect(result_second.tokens == ExpectedTokens(2, 4),
         "a request that joins a decode batch keeps its preview once");
}

void TestPreviewStopSequenceFinishesLikeASoloRun() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  // The prompt-logits hook publishes a first token whose piece already
  // completes the stop sequence. The multi-token first-snapshot path then
  // finishes the request as a stop sequence; a request whose first decode
  // step shares a decode batch with a peer must finish exactly the same way,
  // with the same tokens and text.
  const auto make_control = [](bool final_advance_required) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = true;
    control->batched_multi_token_decode = false;
    control->supports_batched_advance = true;
    control->preview_first_token = true;
    control->call_prompt_logits_hook = true;
    control->final_token_advance_required = final_advance_required;
    control->output_pieces = {"<STOP>tail", "later", "last",  "more", "end",
                              "six",        "seven", "eight", "nine"};
    return control;
  };
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.stop_sequences = {"<STOP>"};

  // The peer keeps decoding so the stopped request joins its decode batch:
  // hold the peer inside its first model advance, prefill the stopped
  // request during the hold, and let both meet at one decode boundary.
  const auto batched_request = [&](std::size_t limit) {
    auto control = make_control(limit == 1);
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto peer = scheduler->Submit({1}, 8, 0.0F);
    control->WaitForAdvance(1);
    auto request = scheduler->Submit({2}, limit, 0.0F, {}, true, metadata);
    control->ReleaseAdvance();
    auto result = request.Wait();
    Expect(!peer.Wait().cancelled, "the peer decodes to its own end");
    return result;
  };

  for (const std::size_t limit : {8U, 1U}) {
    const auto solo = MakeScheduler(make_control(limit == 1), 1)
                          ->Submit({2}, limit, 0.0F, {}, true, metadata)
                          .Wait();
    Expect(solo.finish_reason == Finish::kStopSequence &&
               solo.stop_sequence == "<STOP>" && solo.tokens.size() == 1,
           "the solo run stops on the preview's own stop sequence");
    const auto batched = batched_request(limit);
    Expect(batched.finish_reason == solo.finish_reason &&
               batched.tokens == solo.tokens &&
               batched.stop_sequence == solo.stop_sequence &&
               batched.text == solo.text,
           "the batched request stops exactly as the same request alone, got "
           "finish " +
               std::to_string(static_cast<int>(batched.finish_reason)) +
               " with " + std::to_string(batched.tokens.size()) + " tokens");
  }
}

void TestSnapshotDoesNotBlockOtherRequests() {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    control->supports_batched_advance = true;
    control->batched_multi_token_decode = multi;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
    const std::vector<TextRunnerToken> prompt =
        history ? std::vector<TextRunnerToken>(2200, 1)
                : std::vector<TextRunnerToken>{1, 10};
    auto first = scheduler->Submit(prompt, 7, 0.0F);
    const bool started = entered.try_acquire_for(kTestTimeout);
    auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 7, 0.0F);
    auto result = std::async(std::launch::async, [&] { return second.Wait(); });
    const bool independent =
        result.wait_for(kTestTimeout) == std::future_status::ready;
    release.release();
    Expect(started && independent,
           "neither an intermediate nor a final capture blocks other requests");
    const auto second_result = result.get();
    Expect(second_result.tokens == ExpectedTokens(2, 7),
           "other request stays independent");
    // With `history` the first request waits for a copy in the middle of its
    // own prompt: nobody waits for a token, so the second prompt is not cut.
    Expect(second_result.max_prefill_chunk_tokens == (history ? 7U : 2U) &&
               second_result.prefill_chunks == (history ? 1U : 4U),
           "prefill is bounded only while a request with its prompt read "
           "captures");
    const auto first_result = first.Wait();
    Expect(first_result.tokens == ExpectedTokens(1, 7),
           "captured request resumes exactly");
    const double advance_ms =
        control->first_request_advance_ns.load(std::memory_order_relaxed) / 1e6;
    Expect(advance_ms > 0 && first_result.decode_ms >= advance_ms,
           "async snapshot time must not be subtracted from timed model work");
    auto cached = scheduler->Submit(prompt, 7, 0.0F).Wait();
    Expect(cached.cache_hit && cached.tokens == ExpectedTokens(1, 7),
           "asynchronous capture retains the immutable prompt frontier");
  }
}

// Every request waits for a copy, so the loop sleeps. The timer is set far
// beyond the test: only the end of the copy, or a cancellation, can wake it.
void TestParkedLoopWakesForCopiesAndCancellations() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->multi_token_decode = true;
  control->preview_first_token = true;
  control->supports_batched_advance = true;
  control->batched_multi_token_decode = true;
  std::counting_semaphore<8> entered(0), release(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) < 2) {
      entered.release();
      release.acquire();
    }
  };
  auto scheduler = MakeScheduler(
      control, 2, {}, {.parked_poll_interval = std::chrono::hours{1}});
  auto first = scheduler->Submit({1, 10}, 4, 0.0F);
  auto second = scheduler->Submit({2, 20}, 4, 0.0F);
  const bool captured = entered.try_acquire_for(kTestTimeout) &&
                        entered.try_acquire_for(kTestTimeout);
  // Both sessions copy and the third request is queued behind them. Let the
  // loop fall asleep before the request is cancelled.
  auto third = scheduler->Submit({3, 30}, 4, 0.0F);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  third.Cancel();
  auto cancelled = std::async(std::launch::async, [&] { return third.Wait(); });
  const bool cancel_wakes =
      cancelled.wait_for(kTestTimeout) == std::future_status::ready;
  release.release(2);
  auto finished = std::async(std::launch::async, [&] {
    return std::pair{first.Wait(), second.Wait()};
  });
  const bool copy_wakes =
      finished.wait_for(kTestTimeout) == std::future_status::ready;
  // Shutdown ends both waits, so a failure reports instead of hanging.
  if (!cancel_wakes || !copy_wakes)
    scheduler.reset();
  Expect(captured, "both sessions reach their prompt copy");
  Expect(cancel_wakes, "a cancellation ends the wait of a parked loop");
  Expect(copy_wakes, "a finished copy ends the wait of a parked loop");
  Expect(cancelled.get().cancelled, "the queued request reports cancellation");
  const auto [a, b] = finished.get();
  Expect(a.tokens == ExpectedTokens(1, 4) && b.tokens == ExpectedTokens(2, 4),
         "both captured requests resume exactly");
}

void TestCapturedDecoderResumesBeforeMorePrefill() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->preview_first_token = true;
  control->block_prefill_label = 2;
  std::binary_semaphore entered(0), release(0), finished(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      release.acquire();
      finished.release();
    }
  };
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
  auto first = scheduler->Submit({1, 10}, 3, 0.0F);
  Expect(entered.try_acquire_for(kTestTimeout), "first capture starts");
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26, 27}, 1, 0.0F);
  // Finish the capture while the peer's bounded chunk is still running.
  control->WaitForPrefill(2);
  release.release();
  Expect(finished.try_acquire_for(kTestTimeout), "first capture finishes");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 3),
         "captured request resumes exactly");
  Expect(second.Wait().tokens == ExpectedTokens(2, 1),
         "peer prefill completes");
  const auto events = control->Events();
  const auto position = [&](EventKind kind, TextRunnerToken label,
                            std::size_t occurrence) {
    for (std::size_t index = 0; index < events.size(); ++index)
      if (events[index].kind == kind && events[index].label == label &&
          occurrence-- == 0)
        return index;
    return events.size();
  };
  Expect(
      position(EventKind::kAdvance, 1, 0) < position(EventKind::kPrefill, 2, 1),
      "a request leaving capture decodes before another peer chunk");
}

void TestSkippedDecoderStaysDueWhenCaptureFinishesDuringStep() {
  // The multi-token path also publishes a first-token preview in the step
  // that skips the request: that token is not decode progress either.
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->supports_batched_advance = true;
    control->multi_token_decode = multi;
    control->batched_multi_token_decode = multi;
    control->preview_first_token = multi;
    control->block_advance_label = 3;
    const auto first_prefilled = [&] {
      const std::lock_guard<std::mutex> lock(control->mutex);
      return EventIndex(control->events, EventKind::kPrefill, 1) !=
             control->events.size();
    };
    std::binary_semaphore entered(0), release(0), finished(0);
    std::atomic<bool> capture_blocked{false};
    std::atomic<bool> capture_released{false};
    std::atomic<bool> finished_during_step{false};
    // Block only the first request's prompt capture: it starts in that
    // request's first decode step, so the step skips it.
    control->snapshot_callback = [&] {
      if (first_prefilled() && !capture_blocked.exchange(true)) {
        entered.release();
        (void)release.try_acquire_for(kTestTimeout);
        finished.release();
      }
    };
    // The running decoder advances in that same step. Finish the capture
    // there, so the skipped request leaves the step with it ready.
    control->advance_callback = [&](TextRunnerToken label) {
      if (label != 3 || !first_prefilled() || capture_released.exchange(true))
        return;
      const bool started = entered.try_acquire_for(kTestTimeout);
      release.release();
      const bool done = finished.try_acquire_for(kTestTimeout);
      // Let the capture worker publish its result after the callback.
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      finished_during_step.store(started && done);
    };
    auto scheduler = MakeScheduler(control, 3, {.decode_active_tokens = 2});
    auto running = scheduler->Submit({3}, 40, 0.0F);
    control->WaitForAdvance(3);
    auto first = scheduler->Submit({1, 10}, 3, 0.0F);
    auto second =
        scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26, 27}, 1, 0.0F);
    control->ReleaseAdvance();
    Expect(first.Wait().tokens == ExpectedTokens(1, 3),
           "skipped request resumes exactly");
    Expect(second.Wait().tokens == ExpectedTokens(2, 1),
           "peer prefill completes");
    Expect(running.Wait().tokens == ExpectedTokens(3, 40),
           "running decoder keeps its trajectory");
    Expect(finished_during_step.load(),
           "the capture finishes inside the step that skipped the request");
    const auto events = control->Events();
    Expect(EventIndex(events, EventKind::kAdvance, 1) <
               EventIndex(events, EventKind::kPrefill, 2),
           "a decoder skipped for its capture advances before a peer chunk");
  }
}

void TestCapturesAtCapacityAllowQueuedProgress() {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    for (const std::size_t capacity : {1U, 2U, 4U, 8U}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 4096;
      control->multi_token_decode = multi;
      control->preview_first_token = true;
      control->supports_batched_advance = true;
      control->batched_multi_token_decode = multi;
      std::counting_semaphore<16> entered(0), release(0);
      std::atomic<std::size_t> captures{0};
      control->snapshot_callback = [&] {
        if (captures.fetch_add(1) < capacity) {
          entered.release();
          release.acquire();
        }
      };
      auto scheduler = MakeScheduler(control, capacity);
      std::vector<TextGenerationScheduler::Request> requests;
      for (std::size_t i = 0; i < capacity; ++i) {
        TextGenerationScheduler::RequestMetadata metadata;
        // Exercise captures during prefill as well as after first-token
        // publication, including the single-slot admission deadlock.
        metadata.cache_prefix_tokens = multi && !history ? 1 : 0;
        auto prompt = std::vector<TextRunnerToken>(history ? 2200 : 2, 10);
        prompt.front() = static_cast<TextRunnerToken>(i + 1);
        requests.push_back(
            scheduler->Submit(prompt, 7, 0.0F, {}, false, metadata));
        Expect(entered.try_acquire_for(kTestTimeout),
               "every resident reaches snapshot capture");
      }
      for (std::size_t i = capacity; i < capacity * 2; ++i)
        requests.push_back(scheduler->Submit(
            {static_cast<TextRunnerToken>(i + 1), 10}, 7, 0.0F, {}, false,
            ClientMetadata(std::to_string(i))));
      // Cancellation while a history copy is in flight must release the
      // slot after joining, without publishing an unexecuted prompt suffix.
      if (history)
        requests.front().Cancel();
      release.release(static_cast<std::ptrdiff_t>(capacity));
      auto results = std::async(std::launch::async, [&] {
        for (std::size_t i = 0; i < requests.size(); ++i) {
          const auto result = requests[i].Wait();
          if (history && i == 0)
            Expect(result.cancelled && result.tokens.empty(),
                   "cancellation joins only completed history work");
          else
            Expect(result.tokens ==
                       ExpectedTokens(static_cast<TextRunnerToken>(i + 1), 7),
                   "capture and queued requests retain independent output");
        }
      });
      Expect(results.wait_for(kTestTimeout) == std::future_status::ready,
             "all slots capturing must not deadlock queued admission");
      results.get();
      if (history) {
        auto prompt = std::vector<TextRunnerToken>(2200, 10);
        prompt.front() = 1;
        const auto resumed = scheduler->Submit(prompt, 7, 0.0F).Wait();
        Expect(resumed.cache_hit && resumed.cached_prompt_tokens == 2048 &&
                   resumed.tokens == ExpectedTokens(1, 7),
               "cancelled intermediate capture restores its exact frontier");
      }
    }
  }
}

void TestShutdownCancelsRunnerAcquisition() {
  auto control = std::make_shared<FakeControl>();
  auto pool = std::make_shared<TextRunnerPool>(
      std::make_shared<FakeRunner>(control), 1);
  auto lease = pool->Acquire({1, 10});
  auto scheduler = std::make_unique<TextGenerationScheduler>(pool);
  std::binary_semaphore acquiring(0);
  std::atomic<bool> notified{false};
  auto request = scheduler->Submit({2, 10}, 7, 0.0F, [&] {
    if (!notified.exchange(true))
      acquiring.release();
    return false;
  });
  Expect(acquiring.try_acquire_for(kTestTimeout),
         "request reaches admission with external runner lease");
  auto stopped = std::async(std::launch::async, [&] { scheduler.reset(); });
  const bool completed =
      stopped.wait_for(kTestTimeout) == std::future_status::ready;
  lease = {};
  Expect(completed, "shutdown cancels acquisition of a leased runner");
  stopped.get();
}

void TestStructuredOutputIsPreparedBeforeServing() {
  // The scheduler is created during model loading, before load_completed and
  // before the server listens. The vocabulary is ready when
  // construction returns, and constrained requests reuse it.
  const auto control = std::make_shared<FakeControl>();
  control->structured_output = true;
  std::ostringstream output;
  auto* previous = std::clog.rdbuf(output.rdbuf());
  auto scheduler = MakeScheduler(control, 1);
  std::clog.rdbuf(previous);
  Expect(control->vocabulary_builds == 1,
         "the vocabulary is built before the scheduler admits a request");
  const auto log = output.str();
  Expect(log.find("event=structured_output_prepared vocabulary_tokens=256 "
                  "prepare_ms=") != std::string::npos &&
             log.find(" rss_delta_kib=") != std::string::npos,
         "preparation reports its time and memory");
  const auto grammar = superroc::sampling::JsonConstraint::Compile(
      superroc::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false);
  const auto binding = scheduler->runner().BindConstraint(grammar);
  Expect(binding->vocabulary && control->vocabulary_builds == 1,
         "a constrained request reuses the prepared vocabulary");
  Expect(scheduler->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "a prepared scheduler serves requests");

  // Runners without structured output can still serve ordinary text, but
  // reject an explicit constrained request as before.
  const auto plain = MakeScheduler(std::make_shared<FakeControl>(), 1);
  Expect(plain->runner().PrepareConstraintVocabulary() == 0 &&
             plain->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "unsupported runners retain ordinary text serving");
  std::string error;
  try {
    (void)plain->runner().BindConstraint(grammar);
  } catch (const std::invalid_argument& exception) {
    error = exception.what();
  }
  Expect(error.find("does not support structured output") != std::string::npos,
         "unsupported runners still reject structured output");

  // A supported runner with a broken vocabulary must fail startup.
  const auto broken = std::make_shared<FakeControl>();
  broken->structured_output = true;
  broken->vocabulary_failure = true;
  error.clear();
  try {
    (void)MakeScheduler(broken, 1);
  } catch (const std::runtime_error& exception) {
    error = exception.what();
  }
  Expect(error == "vocabulary build failed",
         "vocabulary build failures stop startup");
}

void TestProgressLoggingIsOptInAndBounded() {
  auto run = [](bool enabled) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    {
      auto scheduler = MakeScheduler(
          control, 1, {}, TextSchedulerPolicy{.log_progress = enabled});
      const auto result =
          scheduler->Submit({7, 70, 71, 72, 73}, 55, 0.0F).Wait();
      Expect(result.tokens.size() == 55,
             "progress logging preserves generated tokens");
    }
    std::clog.rdbuf(previous);
    return output.str();
  };

  Expect(run(false).find("[progress]") == std::string::npos,
         "progress logging is disabled by default");
  const auto output = run(true);
  Expect(output.find("phase=prefill tokens=2/5") != std::string::npos &&
             output.find("phase=prefill tokens=5/5") != std::string::npos,
         "progress logging reports model-owned prefill chunks");
  Expect(output.find("phase=decode tokens=50/55") != std::string::npos &&
             output.find("phase=decode tokens=55/55") != std::string::npos,
         "progress logging reports decode intervals and the final remainder");
}

void TestDrafterWatch() {
  using superroc::server::DrafterWatch;
  const auto step = [](std::size_t tokens, std::size_t drafts,
                       std::size_t right, std::size_t copied = 0,
                       std::size_t copied_right = 0) {
    TextDecodeStep result;
    result.selections.resize(tokens);
    result.draft_tokens = drafts;
    result.draft_accepted_tokens = right;
    result.lookup_tokens = copied;
    result.lookup_accepted_tokens = copied_right;
    return result;
  };
  // How many equal steps pass before the line, 0 for never.
  const auto line_after = [](const TextDecodeStep& each, std::string* text) {
    DrafterWatch watch;
    std::size_t at = 0;
    for (std::size_t count = 1; count <= 2000; ++count) {
      if (const auto line = watch.Observe(each)) {
        Expect(at == 0, "the drafter line is written once");
        at = count;
        *text = *line;
      }
    }
    return at;
  };
  std::string text;
  Expect(line_after(step(1, 0, 0), &text) == DrafterWatch::kFirstTokens &&
             text.find("proposed=0 accepted=0") != std::string::npos,
         "a drafter that offers nothing is reported");
  Expect(line_after(step(4, 3, 0), &text) == 86 &&
             text.find("proposed=258 accepted=0") != std::string::npos,
         "a drafter that is never right is reported");
  Expect(line_after(step(1, 4, 1), &text) == 0,
         "a drafter with one right token is not reported");
  Expect(line_after(step(4, 3, 3, 3, 3), &text) == 0,
         "a reply copied from the text says nothing about the drafter");
  auto grammar = step(4, 3, 3);
  grammar.grammar_tokens = grammar.grammar_accepted_tokens = 3;
  Expect(line_after(grammar, &text) == 0,
         "a reply fixed by a grammar says nothing about the drafter");
  // Beside copies the drafter's own words still count, right or wrong.
  Expect(line_after(step(4, 5, 3, 3, 3), &text) == 128 &&
             text.find("proposed=256 accepted=0") != std::string::npos,
         "wrong drafts beside right copies are reported");
}

// The server writes the line for a loaded drafter, and only then.
void TestSilentDrafterIsLogged() {
  const auto run = [](bool only_from_text) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->drafts_only_from_text = only_from_text;
    control->silent_drafter = true;
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    {
      auto scheduler = MakeScheduler(control, 1);
      // The fake context holds 126 tokens of a reply. The line comes with the
      // third request; the others after it bring no second one.
      std::size_t tokens = 0;
      for (TextRunnerToken last = 70; last < 76; ++last)
        tokens += scheduler->Submit({7, last}, 300, 0.0F).Wait().tokens.size();
      Expect(tokens >= 2 * superroc::server::DrafterWatch::kFirstTokens,
             "the requests are long enough for a second line");
    }
    std::clog.rdbuf(previous);
    std::size_t lines = 0;
    const auto log = output.str();
    for (auto at = log.find("event=drafter_without_effect");
         at != std::string::npos;
         at = log.find("event=drafter_without_effect", at + 1))
      ++lines;
    return lines;
  };
  Expect(run(false) == 1, "a silent drafter gives one warning per server");
  Expect(run(true) == 0, "prompt lookup alone gives none");
}

void TestAdmissionLoggingIsDebugTierOnly() {
  const auto run = [](superroc::server::LogLevel level) {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    const auto previous_level = superroc::server::Logger::Level();
    superroc::server::Logger::SetLevel(level);
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    bool rejected = false;
    {
      auto scheduler = MakeScheduler(control, 1, {},
                                     TextSchedulerPolicy{
                                         .max_pending_requests = 1,
                                         .max_pending_requests_per_client = 1,
                                     });
      auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                      ClientMetadata("active-client"));
      control->WaitForAdvance(1);
      auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                      ClientMetadata("queued-client"));
      try {
        (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                                ClientMetadata("third-client"));
      } catch (const TextGenerationError& error) {
        rejected = error.code() == TextGenerationErrorCode::kQueueFull;
      }
      control->ReleaseAdvance();
      (void)active.Wait();
      (void)queued.Wait();
    }
    std::clog.rdbuf(previous);
    superroc::server::Logger::SetLevel(previous_level);
    Expect(rejected, "admission logging still rejects a full pending queue");
    return output.str();
  };

  Expect(run(superroc::server::LogLevel::kInfo).find("event=admission") ==
             std::string::npos,
         "admission detail is silent at the default level");

  const auto output = run(superroc::server::LogLevel::kDebug);
  Expect(output.find("[DEBUG] [scheduler] event=admitted") != std::string::npos,
         "debug tier records the admission decision");
  Expect(output.find(" client_id=queued-client queued=1") != std::string::npos,
         "admission detail reports the queue depth the request joined");
  Expect(output.find("event=admission_refused reason=queue_full queued=1 "
                     "limit=1 client_id=third-client") != std::string::npos,
         "a refusal names the limit and the rejected client");
}

void TestPromptProgressPrecedesStreamedTokens() {
  using superroc::server::TextGenerationBackend;
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 2;
  auto scheduler = MakeScheduler(control, 1);
  auto run = [&](std::vector<TextRunnerToken> prompt, bool stream,
                 bool report_progress = true) {
    std::vector<TextGenerationBackend::PromptProgress> progress;
    std::size_t tokens = 0;
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = report_progress;
    auto request =
        scheduler->Submit(std::move(prompt), 2, 0.0F, {}, stream, metadata);
    (void)request.Wait(
        [&](std::string_view) {
          ++tokens;
          return true;
        },
        [&](const TextGenerationBackend::PromptProgress& value) {
          Expect(tokens == 0, "prompt progress precedes generated tokens");
          Expect(
              progress.empty() || value.processed >= progress.back().processed,
              "prompt progress never moves backwards");
          progress.push_back(value);
          return true;
        });
    return progress;
  };

  const auto cold = run({7, 70, 71, 72, 73}, true);
  Expect(!cold.empty() && cold.back().total == 5 && cold.back().cache == 0 &&
             cold.back().processed == 5 && cold.back().time_ms >= 0,
         "cold prompt progress ends with the complete prompt");

  const auto cached = run({7, 70, 71, 72, 73, 700, 701, 80}, true);
  Expect(!cached.empty() && cached.back().total == 8 &&
             cached.back().cache == 7 && cached.back().processed == 8,
         "cached prompt progress counts reused tokens as processed");

  Expect(run({9, 90, 91}, false).empty(),
         "buffered requests do not publish prompt progress");
  Expect(run({9, 90, 91}, true, false).empty(),
         "streaming alone does not enable progress publication");
}

void TestStreamStartPrecedesPrefill() {
  using namespace std::chrono_literals;
  const auto submit = [](TextGenerationScheduler& scheduler,
                         std::vector<TextRunnerToken> prompt, bool stream) {
    return scheduler.Submit(std::move(prompt), 2, 0.0F, {}, stream,
                            TextGenerationScheduler::RequestMetadata{});
  };
  {
    // Admission starts a stream while its prompt is still being processed.
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto request = submit(*scheduler, {1, 10, 11}, true);
    std::binary_semaphore started(0);
    std::atomic<int> starts{0};
    std::atomic<int> tokens{0};
    auto consume = std::async(std::launch::async, [&] {
      return request.Wait(
          [&](std::string_view) {
            ++tokens;
            return true;
          },
          {},
          [&] {
            Expect(tokens == 0, "stream start precedes generated tokens");
            ++starts;
            started.release();
            return true;
          });
    });
    control->WaitForPrefill(1);
    Expect(started.try_acquire_for(kTestTimeout),
           "admission starts a stream before prefill completes");
    control->ReleasePrefill();
    Expect(!consume.get().cancelled && tokens > 0 && starts == 1,
           "an admitted stream starts exactly once");
  }
  {
    // A stream waiting behind another request starts after the bound.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler =
        MakeScheduler(control, 1, {}, {.stream_start_delay = 20ms});
    auto active = submit(*scheduler, {1, 10}, true);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    std::atomic<int> starts{0};
    std::binary_semaphore started(0);
    auto consume = std::async(std::launch::async, [&] {
      return queued.Wait({}, {}, [&] {
        Expect(queued.phase() == superroc::server::TextRequestPhase::kQueued,
               "a queued stream starts before admission");
        ++starts;
        started.release();
        return true;
      });
    });
    Expect(started.try_acquire_for(kTestTimeout),
           "a queued stream starts after its bound");
    control->ReleaseAdvance();
    Expect(!active.Wait().cancelled && !consume.get().cancelled && starts == 1,
           "admission after a queued start does not start again");
  }
  {
    // Buffered requests and failures before admission never start.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto active = submit(*scheduler, {1, 10}, false);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    queued.Cancel();
    control->ReleaseAdvance();
    bool started = false;
    Expect(queued.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "a request cancelled while queued never starts");
    Expect(!active.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "buffered requests never start");
  }
}

void TestPromptProgressCancellation() {
  for (const bool callback_throws : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = true;
    auto request =
        scheduler->Submit({1, 10, 11, 12}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    std::binary_semaphore received(0);
    auto consume = std::async(std::launch::async, [&] {
      try {
        const auto result = request.Wait({}, [&](const auto&) {
          received.release();
          if (callback_throws)
            throw std::runtime_error("progress callback failed");
          return false;
        });
        Expect(!callback_throws && result.cancelled,
               "progress callback can cancel before the first token");
      } catch (const std::runtime_error& error) {
        Expect(callback_throws &&
                   std::string_view(error.what()) == "progress callback failed",
               "progress callback exceptions propagate");
      }
    });
    Expect(received.try_acquire_for(kTestTimeout), "initial progress is live");
    request.Cancel();
    control->ReleasePrefill();
    consume.get();
    const auto peer = scheduler->Submit({2, 20}, 2, 0.0F).Wait();
    Expect(!peer.cancelled && peer.completion_tokens == 2,
           "progress cancellation leaves peer state usable");
  }
}

void TestIgnoreEosIsRequestScoped() {
  auto control = std::make_shared<FakeControl>();
  control->eos_after = 0;
  auto scheduler = MakeScheduler(control, 1);
  superroc::sampling::SamplingConfig sampling;
  const auto normal = scheduler->Submit({1}, 4, sampling).Wait();
  Expect(normal.tokens.empty() &&
             normal.finish_reason ==
                 superroc::server::TextGenerationBackend::FinishReason::kStop,
         "normal request stops at EOS");
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.stop_at_eos = false;
  const auto ignored =
      scheduler->Submit({2}, 4, sampling, {}, false, metadata).Wait();
  Expect(ignored.tokens.size() == 4 &&
             ignored.finish_reason ==
                 superroc::server::TextGenerationBackend::FinishReason::kLength,
         "ignore-EOS request reaches its exact token limit");
  const auto restored = scheduler->Submit({3}, 4, sampling).Wait();
  Expect(restored.tokens.empty() &&
             restored.finish_reason ==
                 superroc::server::TextGenerationBackend::FinishReason::kStop,
         "reused runner restores EOS stopping for the next request");
}

void TestEmptyTokenIsPublished() {
  auto control = std::make_shared<FakeControl>();
  control->output_pieces = {""};
  auto scheduler = MakeScheduler(control, 1);
  std::size_t events = 0;
  auto request = scheduler->Submit({1}, 1, 0.0F, {}, true);
  const auto result = request.Wait([&](std::string_view piece) {
    Expect(piece.empty(), "empty token has no text bytes");
    ++events;
    return true;
  });
  Expect(result.tokens.size() == 1 && events == 1,
         "one empty decoded token still has one streaming event");
  Expect(result.max_buffered_output_bytes >= 1,
         "an empty streamed piece still charges the output budget");
}

// The reply's record and its line in the log say what ended the thought.
void TestAnswerWatchIsReported() {
  auto guard = std::make_shared<superroc::sampling::ReasoningLoopGuard>();
  guard->answer = {.times = 2, .gap = 0};
  guard->forced = guard->ends = {5};
  auto control = std::make_shared<FakeControl>();
  control->output_pieces = {"answer: 7.", " answer: 7", ", so"};
  auto texts = std::make_shared<superroc::sampling::TokenTexts>();
  for (int token = 0; token < 100; ++token)
    texts->Add("");
  for (const auto& piece : control->output_pieces)
    texts->Add(piece);
  guard->texts = texts;
  auto scheduler = MakeScheduler(control, 1);
  superroc::sampling::SamplingConfig sampling;
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.token_times = true;
  const auto plain = scheduler->Submit({1}, 3, sampling).Wait();
  sampling.reasoning_loop_guard = guard;
  const auto watched =
      scheduler->Submit({1}, 3, sampling, {}, false, metadata).Wait();
  const auto line = superroc::server::GenerationLogDetails(watched);
  Expect(watched.answer_watch_fired && !watched.loop_guard_fired &&
             line.find(" loop_guard_fired=0 answer_watch_fired=1") !=
                 std::string::npos,
         "a thought that the answer watch ended is reported as such");
  Expect(!plain.answer_watch_fired &&
             superroc::server::GenerationLogDetails(plain).find(
                 " answer_watch_fired=0") != std::string::npos,
         "a request without the watch reports none");
  Expect(plain.token_ms.empty() &&
             watched.token_ms.size() == watched.tokens.size() &&
             std::ranges::is_sorted(watched.token_ms),
         "token times are kept only where they are asked for");
}

void TestDeciderIsReported() {
  auto control = std::make_shared<FakeControl>();
  control->output_pieces.assign(4, "Answer: B." + std::string(200, ' '));
  auto texts = std::make_shared<superroc::sampling::TokenTexts>();
  for (int token = 0; token < 100; ++token)
    texts->Add("");
  for (const auto& piece : control->output_pieces)
    texts->Add(piece);
  auto scheduler = MakeScheduler(control, 1);
  superroc::sampling::SamplingConfig config;
  const auto plain = scheduler->Submit({1}, 4, config).Wait();
  auto guard = std::make_shared<superroc::sampling::ReasoningLoopGuard>();
  guard->forced = guard->ends = {5};
  guard->texts = texts;
  guard->answer = {.times = 2,
                   .gap = 200,
                   .kinds = superroc::sampling::ReasoningAnswerRule::kLetters,
                   .decider = superroc::ReasoningDecider::kObserve,
                   .choices = 2};
  config.reasoning_loop_guard = guard;
  const auto observed = scheduler->Submit({1}, 4, config).Wait();
  const auto line = superroc::server::GenerationLogDetails(observed);
  Expect(observed.text == plain.text && observed.tokens == plain.tokens &&
             !observed.loop_guard_fired && !observed.answer_watch_fired &&
             line.find("decider=observe choice_at=3 choice_closed=0") !=
                 std::string::npos &&
             line.ends_with(" choice_peak=3 choice_changed=0") &&
             superroc::server::GenerationLogDetails(plain).find("decider=") ==
                 std::string::npos,
         "observation reports the decision without changing the reply");
  for (auto mode :
       {superroc::ReasoningDecider::kOff, superroc::ReasoningDecider::kLoops,
        superroc::ReasoningDecider::kClose}) {
    auto result = observed;
    result.decider.mode = mode;
    const auto other = superroc::server::GenerationLogDetails(result);
    Expect(other.find("choice_peak=") == std::string::npos &&
               other.find("choice_changed=") == std::string::npos,
           "only observe logs the choice summary");
  }

  const auto cancel_after = [&](int count) {
    std::atomic<int> advances{0};
    control->advance_callback = [&](TextRunnerToken) { ++advances; };
    auto request = scheduler->Submit({1}, 4, config,
                                     [&] { return advances.load() >= count; });
    auto result = request.Wait();
    control->advance_callback = {};
    using Reason = superroc::server::TextGenerationBackend::FinishReason;
    Expect(result.cancelled && result.finish_reason == Reason::kCancelled,
           "the external stop still determines the finish reason");
    return result;
  };
  for (const int stop_after : {1, 3}) {
    const auto stopped = cancel_after(stop_after);
    Expect(stopped.decider.mode == superroc::ReasoningDecider::kObserve &&
               stopped.decider.choice_at == (stop_after == 1 ? 0u : 3u) &&
               stopped.decider.choice_peak == stop_after &&
               !stopped.decider.choice_closed,
           "cancellation preserves observations from accepted tokens only");
  }
  config.reasoning_loop_guard.reset();
  auto budget = std::make_shared<superroc::sampling::ReasoningBudget>();
  budget->tokens = 2;
  budget->ends = budget->forced = {102};
  config.reasoning_budget = budget;
  const auto stopped = cancel_after(2);
  Expect(stopped.cancelled && stopped.reasoning_budget_fired &&
             stopped.decider.mode == superroc::ReasoningDecider::kOff,
         "an active budget remains visible independently of the decider");
  const auto next = scheduler->Submit({1}, 4, 0.0F).Wait();
  Expect(!next.cancelled && !next.reasoning_budget_fired &&
             next.decider.mode == superroc::ReasoningDecider::kOff &&
             next.tokens == plain.tokens,
         "a following request inherits no reasoning state");
}

// The tokens of a step reach the reader together, and the drained callback
// tells the transport to send behind the last of them. `reply_end` runs on the
// scheduler's thread behind every token, while the step is still open.
void TestStepReachesTheReaderAtOnce() {
  using namespace std::chrono_literals;
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->decode_step_tokens = 4;
  control->incremental_text_is_exact = true;
  control->output_pieces = {"a", "b", "c", "d", "e", "f", "g", "h"};
  auto scheduler = MakeScheduler(control, 1);
  std::atomic<std::size_t> pieces{0};
  std::atomic<std::size_t> drains{0};
  std::size_t published = 0;
  std::vector<std::size_t> early;
  TextRequestMetadata metadata;
  metadata.reply_end = [&](std::string_view) {
    const std::size_t step = published++ / 4;
    // The step before this one leaves while this one is still open.
    for (int wait = 0; wait < 2000 && drains < step; ++wait)
      std::this_thread::sleep_for(1ms);
    // A reader that was woken too early would take the piece now.
    std::this_thread::sleep_for(3ms);
    early.push_back(pieces.load() - step * 4);
    return false;
  };
  auto request = scheduler->Submit({1}, 8, superroc::sampling::SamplingConfig{},
                                   {}, true, metadata);
  std::vector<std::size_t> drained_at;
  request.SetDrainedCallback([&] {
    drained_at.push_back(pieces);
    ++drains;
    return true;
  });
  const auto result = request.Wait([&](std::string_view) {
    ++pieces;
    return true;
  });
  Expect(result.text == "abcdefgh" && pieces == 8,
         "every token still has a callback of its own");
  Expect(early == std::vector<std::size_t>(8, 0),
         "no token of an open step reaches the reader");
  Expect(drained_at == std::vector<std::size_t>{4, 8},
         "the drained callback runs once behind each step");
}

void TestDrainedCallbackEndsTheRequest() {
  const auto start = [](const std::shared_ptr<FakeControl>& control) {
    control->multi_token_decode = true;
    control->output_pieces = {"a", "b", "c", "d", "e", "f"};
    return MakeScheduler(control, 1);
  };
  {
    auto control = std::make_shared<FakeControl>();
    auto scheduler = start(control);
    auto request = scheduler->Submit({1}, 64, 0.0F, {}, true);
    std::size_t calls = 0;
    request.SetDrainedCallback([&] {
      ++calls;
      return false;
    });
    const auto result = request.Wait([](std::string_view) { return true; });
    Expect(result.cancelled && calls == 1 &&
               result.finish_reason == superroc::server::TextGenerationBackend::
                                           FinishReason::kCancelled,
           "a client that left at a flush cancels the request once");
  }
  {
    auto control = std::make_shared<FakeControl>();
    auto scheduler = start(control);
    auto request = scheduler->Submit({1}, 64, 0.0F, {}, true);
    request.SetDrainedCallback(
        []() -> bool { throw std::runtime_error("flush failed"); });
    bool thrown = false;
    try {
      (void)request.Wait([](std::string_view) { return true; });
    } catch (const std::runtime_error& error) {
      thrown = std::string_view(error.what()) == "flush failed";
    }
    Expect(thrown, "a failure in the drained callback reaches the consumer");
  }
  // Two requests at a time: each reader sees whole steps of its own.
  auto control = std::make_shared<FakeControl>();
  auto scheduler = start(control);
  std::vector<std::future<bool>> readers;
  for (int i = 0; i < 4; ++i) {
    readers.push_back(std::async(std::launch::async, [&scheduler, i] {
      auto request = scheduler->Submit({static_cast<TextRunnerToken>(i + 1)}, 6,
                                       0.0F, {}, true);
      std::size_t pieces = 0;
      bool whole = true;
      request.SetDrainedCallback([&] {
        whole = whole && pieces % 3 == 0;
        return true;
      });
      const auto result = request.Wait([&](std::string_view) {
        ++pieces;
        return true;
      });
      return whole && pieces == 6 && !result.cancelled;
    }));
  }
  for (auto& reader : readers)
    Expect(reader.get(), "every reader gets whole steps of its own request");
}

void TestLogprobsCarryThroughScheduler() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  control->output_pieces = {"hello", " world"};
  auto scheduler = MakeScheduler(control, 1);
  superroc::sampling::SamplingConfig sampling;
  sampling.logprobs = true;
  sampling.logprobs_top_n = 2;
  auto request = scheduler->Submit({1}, 2, sampling, {}, true);
  std::vector<superroc::server::TextGenerationBackend::TokenMeta> metas;
  request.SetTokenMetaCallback(
      [&](const superroc::server::TextGenerationBackend::TokenMeta& meta) {
        metas.push_back(meta);
        return true;
      });
  std::string streamed;
  const auto result = request.Wait([&](std::string_view piece) {
    streamed += piece;
    return true;
  });
  Expect(result.tokens == ExpectedTokens(1, 2), "two tokens stream in order");
  Expect(result.token_logprobs.size() == result.tokens.size(),
         "one logprobs report per emitted token");
  for (std::size_t i = 0; i < result.tokens.size(); ++i) {
    Expect(result.token_logprobs[i].token == result.tokens[i] &&
               result.token_logprobs[i].logprob == -0.5 &&
               result.token_logprobs[i].top.size() == 1,
           "the armed runner report rides the result");
  }
  Expect(metas.size() == 2 && metas[0].piece == "hello" &&
             metas[1].piece == " world" && streamed == "hello world",
         "one meta precedes each streamed piece in order");
  // Unarmed requests do no logprobs work: the result vector stays empty and
  // no transport callback fires.
  auto plain = scheduler->Submit({1}, 1, 0.0F, {}, true);
  bool meta_fired = false;
  plain.SetTokenMetaCallback(
      [&](const superroc::server::TextGenerationBackend::TokenMeta&) {
        meta_fired = true;
        return true;
      });
  const auto plain_result = plain.Wait();
  Expect(plain_result.tokens.size() == 1 &&
             plain_result.token_logprobs.empty() && !meta_fired,
         "unarmed requests record no logprobs and fire no metas");
}

// Reports follow the text a stop sequence lets through: a token whose text is
// held back as a possible stop still reports (on an empty piece, ahead of the
// text that releases it), and a token the match swallows whole reports
// nothing, in the stream and in the result.
void TestLogprobsFollowStopSequences() {
  using Meta = superroc::server::TextGenerationBackend::TokenMeta;
  struct Run {
    std::vector<Meta> metas;
    std::vector<std::string> pieces;
    TextGenerationScheduler::Result result;
  };
  const auto run = [](std::vector<std::string> output, std::size_t limit) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->output_pieces = std::move(output);
    auto scheduler = MakeScheduler(control, 1);
    superroc::sampling::SamplingConfig sampling;
    sampling.logprobs = true;
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto request = scheduler->Submit({1}, limit, sampling, {}, true, metadata);
    Run out;
    request.SetTokenMetaCallback([&](const Meta& meta) {
      out.metas.push_back(meta);
      return true;
    });
    out.result = request.Wait([&](std::string_view piece) {
      out.pieces.emplace_back(piece);
      return true;
    });
    return out;
  };
  {
    // "<S" could open the stop, so it waits for "x".
    const auto got = run({"ab", "<S", "x", "cd"}, 4);
    Expect(got.result.text == "ab<Sxcd" && got.result.stop_sequence.empty(),
           "an unmatched stop prefix is released");
    Expect(got.result.token_logprobs.size() == 4 && got.metas.size() == 4,
           "every released token reports, held or not");
    Expect(got.pieces == std::vector<std::string>{"ab", "", "<Sx", "cd"} &&
               got.metas[1].logprobs.text == "<S" &&
               got.metas[2].logprobs.text == "x",
           "a held token reports ahead of the text that releases it");
  }
  {
    const auto got = run({"ab", "<ST", "OP>tail", "later"}, 4);
    Expect(got.result.text == "ab" && got.result.stop_sequence == "<STOP>",
           "the stop sequence ends the text");
    Expect(got.result.token_logprobs.size() == 1 &&
               got.result.token_logprobs[0].text == "ab",
           "tokens the stop sequence swallowed are not in the result");
    Expect(got.metas.size() == 2 && got.pieces.size() == 2 &&
               got.pieces[1].empty() && got.metas[1].logprobs.text == "<ST",
           "the token that completes the stop reports nothing");
  }
  {
    // The first token is cut by the stop: its text before the stop stays.
    const auto got = run({"ab<ST", "OP>"}, 4);
    Expect(got.result.text == "ab" && got.result.token_logprobs.size() == 1 &&
               got.result.token_logprobs[0].text == "ab<ST" &&
               got.metas.size() == 1,
           "a token cut by the stop keeps its report");
  }
}

void TestEarlyFirstTokenFromPromptLogits() {
  const auto make_hooked = [](bool gate) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->incremental_prefill = true;
    control->preview_first_token = true;
    control->call_prompt_logits_hook = true;
    control->block_after_prompt_logits = gate;
    return control;
  };
  {
    auto control = make_hooked(true);
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({7}, 5, 0.0F, {}, true);
    std::mutex piece_mutex;
    std::condition_variable piece_condition;
    bool got_piece = false;
    auto completed = std::async(std::launch::async, [&] {
      return request.Wait([&](std::string_view) {
        const std::lock_guard<std::mutex> lock(piece_mutex);
        got_piece = true;
        piece_condition.notify_all();
        return true;
      });
    });
    {
      std::unique_lock<std::mutex> lock(piece_mutex);
      const bool delivered = piece_condition.wait_for(
          lock, kTestTimeout, [&] { return got_piece; });
      Expect(delivered, "first piece streams while prefill is gated");
    }
    Expect(!control->prefill_returned.load(std::memory_order_relaxed),
           "first piece arrives before the prefill step returns");
    // The step keeps working after the first token is out (a draft model's
    // catch-up, the prompt snapshot). That time is the prompt's tail.
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    control->ReleasePromptLogits();
    Expect(completed.wait_for(kTestTimeout) == std::future_status::ready,
           "gated prompt logits request completes after release");
    const auto result = completed.get();
    Expect(result.tokens == ExpectedTokens(7, 5),
           "gated early first token is not repeated or lost");
    Expect(result.ttft_ms >= 0, "gated request reports first token timing");
    Expect(result.prefill_tail_ms >= 30.0,
           "work after the early first token is reported as the prompt tail");
    Expect(result.prefill_ms <= result.ttft_ms + 1.0,
           "prompt time ends when the first token goes out");
  }
  {
    auto hooked = make_hooked(false);
    const auto with_hook =
        MakeScheduler(hooked, 1)->Submit({7}, 5, 0.0F).Wait();
    auto plain = std::make_shared<FakeControl>();
    plain->multi_token_decode = true;
    plain->incremental_prefill = true;
    plain->preview_first_token = true;
    plain->call_prompt_logits_hook = false;
    const auto without_hook =
        MakeScheduler(plain, 1)->Submit({7}, 5, 0.0F).Wait();
    Expect(with_hook.tokens == without_hook.tokens &&
               with_hook.text == without_hook.text,
           "prompt logits hook preserves tokens and text");
    Expect(without_hook.prefill_tail_ms == 0.0,
           "a prompt whose first token comes from decode has no tail");
  }
  {
    auto control = make_hooked(false);
    control->eos_after = 0;
    auto scheduler = MakeScheduler(control, 1);
    const auto result = scheduler->Submit({7}, 5, 0.0F).Wait();
    Expect(result.tokens.empty() && !result.cancelled,
           "immediate EOS ends normally with no tokens");
  }
  {
    auto control = make_hooked(false);
    auto scheduler =
        MakeScheduler(control, 1, {}, {.max_output_bytes_per_request = 2});
    bool output_limited = false;
    bool returned_before_throw = false;
    try {
      (void)scheduler->Submit({7}, 5, 0.0F, {}, true)
          .Wait([&](std::string_view) { return true; });
    } catch (const TextGenerationError& error) {
      output_limited = error.code() == TextGenerationErrorCode::kOutputLimit;
      returned_before_throw =
          control->prefill_returned.load(std::memory_order_relaxed);
    }
    Expect(output_limited, "tiny output budget fails the first piece");
    Expect(returned_before_throw,
           "output limit surfaces after the prefill step returns");
    const auto next = scheduler->Submit({0}, 2, 0.0F).Wait();
    Expect(!next.cancelled && next.tokens == ExpectedTokens(0, 2),
           "scheduler serves the next request after an output limit");
  }
  {
    auto control = make_hooked(true);
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({7}, 5, 0.0F, {}, true);
    control->WaitForPromptLogits(7);
    request.Cancel();
    control->ReleasePromptLogits();
    const auto result = request.Wait([&](std::string_view) { return true; });
    Expect(result.cancelled, "cancellation during the logits gate is reported");
    control->block_after_prompt_logits = false;
    const auto next = scheduler->Submit({8}, 2, 0.0F).Wait();
    Expect(!next.cancelled && next.tokens == ExpectedTokens(8, 2),
           "scheduler serves the next request after a gate cancellation");
  }
}

TextSchedulerPolicy AsideTestPolicy() {
  TextSchedulerPolicy policy;
  policy.aside_min_remaining_tokens = 4;
  policy.aside_min_progress_tokens = 2;
  policy.aside_ahead_tokens = 2;
  policy.aside_max_short_tokens = 2;
  policy.max_pending_requests = 32;
  policy.max_pending_requests_per_client = 32;
  return policy;
}

std::shared_ptr<FakeControl> AsideControl() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 1;
  control->max_context = 4096;
  control->snapshot_callback = [] {};
  return control;
}

void TestStepAsideShortPassesLong() {
  ::unsetenv("SUPERROC_STEP_ASIDE");
  auto control = AsideControl();
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 1, {}, AsideTestPolicy());
  const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13,
                                                    14, 15, 16, 17, 18};
  auto long_request = scheduler->Submit(long_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto short_request = scheduler->Submit({2, 20}, 1, 0.0F);
  control->ReleasePrefill();
  const auto short_result = short_request.Wait();
  const auto long_result = long_request.Wait();
  Expect(short_result.tokens == ExpectedTokens(2, 1),
         "short side question completes");
  Expect(long_result.tokens == ExpectedTokens(1, 2),
         "paused long prompt keeps its tokens");
  const auto events = control->Events();
  const auto short_advance = EventIndex(events, EventKind::kAdvance, 2);
  const auto long_advance = EventIndex(events, EventKind::kAdvance, 1);
  Expect(short_advance < long_advance,
         "short reply completes before the long first token");
  std::vector<std::size_t> indices;
  for (const auto& event : events) {
    if (event.kind == EventKind::kPrefill && event.label == 1) {
      Expect(event.count == 1, "aside steps read one row");
      indices.push_back(event.index);
    }
  }
  Expect(indices.size() == long_prompt.size(),
         "paused prompt reads its rows once");
  for (std::size_t i = 0; i < indices.size(); ++i)
    Expect(indices[i] == i, "no prompt row of the paused request is repeated");
  Expect(long_result.prefill_tokens == long_prompt.size(),
         "prefill tokens add both visits");
  Expect(!long_result.cache_hit && long_result.cached_prompt_tokens == 0,
         "own pause is not a cache hit");
  auto solo_control = AsideControl();
  auto solo = MakeScheduler(solo_control, 1, {}, AsideTestPolicy());
  const auto solo_result = solo->Submit(long_prompt, 2, 0.0F).Wait();
  Expect(long_result.tokens == solo_result.tokens &&
             long_result.text == solo_result.text,
         "aside reply matches the solo reply word for word");
}

// A server that has run for a while keeps as many saved conversations as it
// may. The paused prompt still gets its place.
void TestStepAsideWithAFullCache() {
  ::unsetenv("SUPERROC_STEP_ASIDE");
  auto control = AsideControl();
  auto scheduler = MakeScheduler(control, 1, {}, AsideTestPolicy());
  for (TextRunnerToken label = 100; label < 400; ++label)
    (void)scheduler->Submit({label, 20, 21}, 1, 0.0F).Wait();
  control->block_prefill_label = 1;
  const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13,
                                                    14, 15, 16, 17, 18};
  auto long_request = scheduler->Submit(long_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto short_request = scheduler->Submit({2, 20}, 1, 0.0F);
  control->ReleasePrefill();
  const auto short_result = short_request.Wait();
  const auto long_result = long_request.Wait();
  Expect(short_result.tokens == ExpectedTokens(2, 1) &&
             long_result.tokens == ExpectedTokens(1, 2),
         "both replies complete beside a full cache");
  const auto events = control->Events();
  Expect(EventIndex(events, EventKind::kAdvance, 2) <
             EventIndex(events, EventKind::kAdvance, 1),
         "a full cache does not hold the short question back");
  Expect(long_result.prefill_tokens == long_prompt.size(),
         "the paused prompt reads its rows once beside a full cache");
}

void TestStepAsideFiveShorts() {
  ::unsetenv("SUPERROC_STEP_ASIDE");
  auto control = AsideControl();
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 1, {}, AsideTestPolicy());
  const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13, 14, 15,
                                                    16, 17, 18, 19, 20, 21, 22};
  auto long_request = scheduler->Submit(long_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  std::vector<TextGenerationScheduler::Request> shorts;
  for (TextRunnerToken label = 2; label <= 6; ++label)
    shorts.push_back(scheduler->Submit({label, 20}, 1, 0.0F));
  control->ReleasePrefill();
  for (auto& short_request : shorts) {
    const auto result = short_request.Wait();
    Expect(!result.cancelled && result.tokens.size() == 1,
           "every short side question finishes");
  }
  const auto long_result = long_request.Wait();
  Expect(long_result.tokens == ExpectedTokens(1, 2),
         "long request is served in the end");
  const auto events = control->Events();
  bool progressed = false;
  const auto first_short = EventIndex(events, EventKind::kAdvance, 2);
  const auto second_short = EventIndex(events, EventKind::kAdvance, 3);
  for (std::size_t i = first_short + 1; i < second_short; ++i) {
    if (events[i].kind == EventKind::kPrefill && events[i].label == 1) {
      progressed = true;
      break;
    }
  }
  if (!progressed) {
    for (std::size_t s = 3; s <= 6 && !progressed; ++s) {
      const auto a = EventIndex(events, EventKind::kAdvance,
                                static_cast<TextRunnerToken>(s));
      const auto b = EventIndex(events, EventKind::kAdvance,
                                static_cast<TextRunnerToken>(s + 1));
      if (b >= events.size())
        continue;
      for (std::size_t i = a + 1; i < b; ++i) {
        if (events[i].kind == EventKind::kPrefill && events[i].label == 1) {
          progressed = true;
          break;
        }
      }
    }
  }
  Expect(progressed, "long prompt progresses between two shorts");
}

void TestStepAsideCancelledWhileAside() {
  ::unsetenv("SUPERROC_STEP_ASIDE");
  auto control = AsideControl();
  control->block_prefill_label = 1;
  control->block_advance_label = 2;
  auto scheduler = MakeScheduler(control, 1, {}, AsideTestPolicy());
  const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13,
                                                    14, 15, 16, 17, 18};
  auto long_request = scheduler->Submit(long_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto short_request = scheduler->Submit({2, 20}, 1, 0.0F);
  control->ReleasePrefill();
  control->WaitForAdvance(2);
  long_request.Cancel();
  control->ReleaseAdvance();
  const auto long_result = long_request.Wait();
  Expect(long_result.cancelled && long_result.tokens.empty(),
         "cancelled pause finishes as cancelled");
  const auto short_result = short_request.Wait();
  Expect(!short_result.cancelled && short_result.tokens == ExpectedTokens(2, 1),
         "short request still completes after the pause is cancelled");
  const auto next = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  Expect(!next.cancelled && next.tokens == ExpectedTokens(7, 2),
         "session is free after a cancelled pause");
}

void TestStepAsideDeadlineWhileAside() {
  ::unsetenv("SUPERROC_STEP_ASIDE");
  auto control = AsideControl();
  control->block_prefill_label = 1;
  control->block_advance_label = 2;
  auto scheduler = MakeScheduler(control, 1, {}, AsideTestPolicy());
  const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13,
                                                    14, 15, 16, 17, 18};
  TextRequestMetadata meta;
  meta.client_id = "deadline-client";
  meta.deadline =
      TextGenerationScheduler::Clock::now() + std::chrono::milliseconds(150);
  meta.request_start = TextGenerationScheduler::Clock::now();
  auto long_request =
      scheduler->Submit(long_prompt, 2, 0.0F, {}, false, std::move(meta));
  control->WaitForPrefill(1);
  auto short_request = scheduler->Submit({2, 20}, 1, 0.0F);
  control->ReleasePrefill();
  control->WaitForAdvance(2);
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  control->ReleaseAdvance();
  bool deadline_reported = false;
  try {
    (void)long_request.Wait();
  } catch (const TextGenerationError& error) {
    deadline_reported =
        error.code() == TextGenerationErrorCode::kDeadlineExceeded;
  }
  Expect(deadline_reported, "deadline while paused ends the paused request");
  const auto short_result = short_request.Wait();
  Expect(!short_result.cancelled && short_result.tokens == ExpectedTokens(2, 1),
         "short request still completes after a deadline");
  const auto next = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  Expect(!next.cancelled && next.tokens == ExpectedTokens(7, 2),
         "session is free after a deadline");
}

void TestStepAsideShutdownWhileAside() {
  ::unsetenv("SUPERROC_STEP_ASIDE");
  auto control = AsideControl();
  control->block_prefill_label = 1;
  control->block_advance_label = 2;
  auto scheduler = MakeScheduler(control, 1, {}, AsideTestPolicy());
  const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13,
                                                    14, 15, 16, 17, 18};
  auto long_request = scheduler->Submit(long_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto short_request = scheduler->Submit({2, 20}, 1, 0.0F);
  control->ReleasePrefill();
  control->WaitForAdvance(2);
  auto stopped = std::async(std::launch::async, [&] { scheduler.reset(); });
  control->ReleaseAdvance();
  (void)long_request;
  (void)short_request;
  Expect(stopped.wait_for(kTestTimeout) == std::future_status::ready,
         "shutdown while paused completes");
  stopped.get();
}

void TestStepAsideCapacityTwoDoesNothing() {
  ::unsetenv("SUPERROC_STEP_ASIDE");
  auto control = AsideControl();
  control->block_prefill_label = 1;
  std::ostringstream output;
  auto* previous = std::clog.rdbuf(output.rdbuf());
  {
    auto scheduler = MakeScheduler(control, 2, {}, AsideTestPolicy());
    const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13,
                                                      14, 15, 16, 17, 18};
    auto long_request = scheduler->Submit(long_prompt, 2, 0.0F);
    control->WaitForPrefill(1);
    auto short_request = scheduler->Submit({2, 20}, 1, 0.0F);
    control->ReleasePrefill();
    Expect(short_request.Wait().tokens == ExpectedTokens(2, 1),
           "capacity two still serves the short request");
    Expect(long_request.Wait().tokens == ExpectedTokens(1, 2),
           "capacity two still serves the long request");
  }
  std::clog.rdbuf(previous);
  Expect(output.str().find("event=prompt_aside") == std::string::npos,
         "capacity two never pauses");
}

void TestStepAsideSwitchOffKeepsOldOrder() {
  ::setenv("SUPERROC_STEP_ASIDE", "0", 1);
  auto control = AsideControl();
  control->block_prefill_label = 1;
  std::ostringstream output;
  auto* previous = std::clog.rdbuf(output.rdbuf());
  TextGenerationScheduler::Result long_result;
  TextGenerationScheduler::Result short_result;
  std::vector<Event> events;
  {
    auto scheduler = MakeScheduler(control, 1, {}, AsideTestPolicy());
    const std::vector<TextRunnerToken> long_prompt = {1,  10, 11, 12, 13,
                                                      14, 15, 16, 17, 18};
    auto long_request = scheduler->Submit(long_prompt, 2, 0.0F);
    control->WaitForPrefill(1);
    auto short_request = scheduler->Submit({2, 20}, 1, 0.0F);
    control->ReleasePrefill();
    long_result = long_request.Wait();
    short_result = short_request.Wait();
    events = control->Events();
  }
  std::clog.rdbuf(previous);
  ::unsetenv("SUPERROC_STEP_ASIDE");
  Expect(long_result.tokens == ExpectedTokens(1, 2) &&
             short_result.tokens == ExpectedTokens(2, 1),
         "switch off keeps replies word for word");
  Expect(output.str().find("event=prompt_aside") == std::string::npos,
         "switch off never pauses");
  const auto long_advance = EventIndex(events, EventKind::kAdvance, 1);
  const auto short_prefill = EventIndex(events, EventKind::kPrefill, 2);
  Expect(long_advance < short_prefill, "switch off keeps the old order");
}

int main() {
  TestPublicationWaitUsesRecentSubstantialPrefill();
  // Log assertions in this binary match the plain "[LEVEL] [component]" text
  // captured from a redirected sink; a TTY stderr would tint the level tag.
  ::setenv("NO_COLOR", "1", 1);
  TestShortStreamPassesAreBounded();
  TestColdAdmissionTurns();
  TestColdTripleAdmission();
  TestWorkerPrefillPair();
  TestMixedPrefillTurns();
  TestColdSharedPrefill();
  TestServerTimeoutKeepsSharedPrefill();
  TestLonePromptLeavesRoomForArrivals();
  TestNextSessionGoesToTheClientWithTheFewest();
  TestParkedLoopWakesForCopiesAndCancellations();
  TestProgressLoggingIsOptInAndBounded();
  TestDrafterWatch();
  TestSilentDrafterIsLogged();
  TestStructuredOutputIsPreparedBeforeServing();
  TestAdmissionLoggingIsDebugTierOnly();
  TestPromptProgressPrecedesStreamedTokens();
  TestStreamStartPrecedesPrefill();
  TestPromptProgressCancellation();
  TestIgnoreEosIsRequestScoped();
  TestEmptyTokenIsPublished();
  TestAnswerWatchIsReported();
  TestDeciderIsReported();
  TestLogprobsCarryThroughScheduler();
  TestLogprobsFollowStopSequences();
  TestEarlyFirstTokenFromPromptLogits();
  TestStopSequenceChunkBoundaries();
  TestStopSequencesSkipReasoning();
  TestStopSequencesPreserveExecutedState();
  TestStopPrefixFlushAndBatchIsolation();
  TestReplyEndKeepsStateBehindTheCall();
  TestReplyEndInConfirmedText();
  TestReplyEndBesideOtherEnds();
  TestLingStopMatchCasesAndHoldBack();
  TestStopSequencesStillRequireExactIncrementalText();
  TestCancellationWithBufferedStopPrefix();
  for (const bool speculative : {false, true}) {
    for (const bool preview : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 256;
      control->multi_token_decode = speculative;
      control->preview_first_token = preview;
      auto scheduler = MakeScheduler(control, 2);
      const auto run = [&](std::size_t limit, std::size_t expected) {
        auto first = scheduler->Submit({1, 10}, limit, 0.0F);
        auto second = scheduler->Submit({2, 20, 30}, limit, 0.0F);
        const auto a = first.Wait();
        const auto b = second.Wait();
        Expect(a.tokens.size() == expected,
               "default/explicit limit respects remaining context");
        Expect(b.tokens.size() == (limit == 0 || limit > 253 ? 253 : limit),
               "concurrent requests have independent context budgets");
        Expect(
            a.finish_reason ==
                superroc::server::TextGenerationBackend::FinishReason::kLength,
            "exhausted context is reported as length");
      };
      run(0, 254);
      run(1000, 254);
      for (std::size_t limit = 1; limit <= 8; ++limit)
        run(limit, limit);
      control->stop_after = 150;
      const auto stopped = scheduler->Submit({3}, 0, 0.0F).Wait();
      Expect(
          stopped.tokens.size() == 150 &&
              stopped.finish_reason ==
                  superroc::server::TextGenerationBackend::FinishReason::kStop,
          "unlimited default passes 128 tokens and still respects EOS");
      for (const auto size : {256, 257}) {
        bool rejected = false;
        try {
          (void)scheduler->Submit(std::vector<TextRunnerToken>(size, 1), 0,
                                  0.0F);
        } catch (const std::length_error& error) {
          // The words that coding programs look for before they shorten a
          // conversation.
          rejected =
              std::string_view(error.what())
                  .starts_with("prompt is too long: " + std::to_string(size) +
                               " tokens > 255 maximum");
        }
        Expect(rejected, "full context is rejected before generation");
      }
    }
  }
  TestCapturedDecoderResumesBeforeMorePrefill();
  TestSkippedDecoderStaysDueWhenCaptureFinishesDuringStep();
  TestCapturesAtCapacityAllowQueuedProgress();
  TestShutdownCancelsRunnerAcquisition();
  TestSnapshotDoesNotBlockOtherRequests();
  TestFirstTokenPrecedesSnapshotAndPreservesBudget();
  TestDecodeBatchKeepsEachFirstTokenPreviewOnce();
  TestPreviewStopSequenceFinishesLikeASoloRun();
  TestFrontierIsCopiedBetweenTurns();
  TestIdlePrefillUsesBulkWorkUnit();
  TestConcurrentSharedPrefixesPrefillOnce();
  TestLeaderCancelledBeforeFollowerIsAdmitted();
  TestParkedFollowerSurvivesLeaderCancellation();
  TestSharedPrefixWaitRequiresSnapshots();
  TestParkedFollowersReserveVisibleSessions();
  TestRetainedHistoryBeatsSharedPrefixWait();
  TestAwaitedCheckpointSurvivesCachePressure();
  TestRunnerCanSkipUnusedFinalAdvance();
  TestRunnerCanReuseExactIncrementalText();
  TestQuotedThoughtEndIsMarked();
  TestStepReachesTheReaderAtOnce();
  TestDrainedCallbackEndsTheRequest();
  TestGenerationTraceRecordsPromptAndOutput();
  TestMultiTokenStepsWithoutDrafts();
  TestMultiTokenDecodePublishesDraftMetricsAndDisablesPrefixReuse();
  TestGrammarTextIsConfirmedWithTheAdvance();
  TestRequestTotalsDoNotNeedAConsumer();
  TestWarmupIsNotCountedInRequestMetrics();
  TestMultiTokenRunnerCanSwitchToBatchedExecution();
  TestModelOwnedBatchMetrics();
  TestBatchFailureIsolation();
  TestBatchedCompletionFailureIsIsolated();
  TestBatchDeviceLossFailsSuccessfulPeers();
  TestSingleFailureIsClassifiedBeforeTheStopCheck();
  TestMultiResidentPrefillUsesBoundedWorkUnits();
  TestArrivalDoesNotWaitForAnotherLongChunk();
  TestLongPrefillsKeepWideFairTurns();
  TestShortArrivalBehindWaitingPrefill();
  for (const bool multi_token : {false, true}) {
    for (const bool batched : {false, true}) {
      if (batched && !multi_token)
        continue;
      TestDecodeActivePrefillIsBounded(multi_token, batched);
      TestPrefillYieldsToEveryDueDecoder(multi_token, batched);
    }
  }
  TestNonIncrementalRunnerFallsBackSafely();
  TestPendingLimitsRejectBeforeStateAdmission();
  TestPendingClientsAreRoundRobinAndIndividuallyBounded();
  TestExpiredQueuedRequestNeverConsumesState();
  TestSlowConsumerOutputIsBoundedAndReclaimed();
  TestCompletedAbandonedStreamReleasesOutputBudget();
  TestCompletedStreamOutlivesScheduler();
  TestGeneratedOutputLimitAppliesWithoutStreaming();
  TestMidGenerationAdmissionAndIsolatedTrajectories();
  TestMidGenerationRequestJoinsNextDecodeBatch();
  TestFifoReplacementAdmissionWithOneSlot();
  TestQueuedAndPrefillCancellation();
  TestSignalEndsWarmupBehindThePass();
  TestServerMetricsAreLive();
  TestMetricsDuringCacheAdmission();
  TestSessionStatesFollowAdmittedRequests();
  TestCancelledStepTime();
  TestDecodeCancellationAndStateReclamation();
  TestFourResidentRequestsMakeProgress();
  TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement();
  TestMissingMemoryIsNamed();
  TestTooComplexSchemaIsRefused();
  TestDeviceLossIsStickyAndReported();
  TestIdleDeviceProbe();
  TestStallMonitor();
  TestPreparationRunsInTurns();
  TestStepAsideShortPassesLong();
  TestStepAsideFiveShorts();
  TestStepAsideWithAFullCache();
  TestStepAsideCancelledWhileAside();
  TestStepAsideDeadlineWhileAside();
  TestStepAsideShutdownWhileAside();
  TestStepAsideCapacityTwoDoesNothing();
  TestStepAsideSwitchOffKeepsOldOrder();
  Expect(
      superroc::server::detail::RequestsProcessing().load() == 0 &&
          superroc::server::detail::RequestsDeferred().load() == 0,
      "all success, failure, cancellation and shutdown paths balance gauges");
  std::cout << "All text generation scheduler tests passed\n";
  return 0;
}
